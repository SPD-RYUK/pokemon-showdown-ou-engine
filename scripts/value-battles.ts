/**
 * 8B.1 fresh paired pilot test: simulator-search with its positional leaf
 * replaced by the GPU-fitted win-probability model (`value-search`), at the
 * same one-turn horizon.
 *
 * Usage: npx tsx scripts/value-battles.ts <modelPath> <outDir>
 *   [--deadline-ms 5000] [--workers 4]
 *
 * Design (frozen before any battle runs):
 * - Same four M7 finals cells: pilot archetypes offense/balance against the
 *   held-out greedy-damage opponents on balance and stall.
 * - Fresh schedule seed 18427; 5 side-swapped pairs per cell per arm.
 * - Two arms on identical paired schedules: incumbent `simulator-search`
 *   (default leaf, unchanged) vs `value-search` (learned leaf). 80 scheduled
 *   battles total (2 arms x 4 cells x 5 pairs x 2 orientations).
 * - One enforced 5s `withDeadline` per decision on the pilot seat of each
 *   arm, positional fallback, per-decision telemetry (source, fallback
 *   reason, latency) appended to `<outDir>/value-latency.jsonl`.
 * - The model file's SHA-256 and the whole run config are frozen to
 *   `<outDir>/value-run-config.json` before the database is opened; a resume
 *   whose model hash, seed, deadline, arms or cells differ is refused.
 * - Teams are validated with the pinned Gen 9 OU validator before scheduling
 *   (and again by the runner per battle). Results go through the single
 *   `ResultsStore` writer in this process. No network, no credentials.
 * - Reporting uses `compareArms` against both frozen manifests per cell and
 *   a pooled paired 95% interval across the 20 pairs (ties already half a
 *   win inside pair scores). Failures are reported separately from losses;
 *   every scheduled battle id appears in the per-batch status counts.
 *
 * Model loading uses the shared training extractor and frozen value trees.
 */
import { extractValueFeatures } from '../src/data/value.js';
import { parseValueModel, predictValueProbability } from '../src/policies/value-model.js';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { validateTeamText } from '../src/engine/validate.js';
import type { Policy } from '../src/engine/types.js';
import { POLICY_FACTORIES, policyVersion } from '../src/policies/index.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { withDeadline } from '../src/policies/deadline.js';
import {
  createValueSearchPolicyFactory,
  normalizeValuePredictor,
  VALUE_SEARCH_POLICY_ID,
  VALUE_SEARCH_VERSION,
  type ValueFeatureExtractor,
  type ValuePredictFn,
} from '../src/policies/value-search.js';
import { SIMULATOR_SEARCH_PRIOR_SHA256 } from '../src/policies/search.js';
import { SIMULATOR_SEARCH_POLICY_ID } from '../src/report/pilot-search-comparison.js';
import { auditPilotTelemetry } from '../src/report/telemetry.js';
import { compareArms, pilotSideFromManifestBattle } from '../src/report/matching.js';
import { finalOpponentDescriptors, type OpponentDescriptor } from '../src/report/pilot-design.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

export const VALUE_BATTLES_SEED = 18427;
export const VALUE_PAIRS_PER_CELL = 5;
export const VALUE_DEADLINE_MS = 5000;
export const VALUE_BATTLE_WORKERS = 4;
export const VALUE_BATTLE_TIMEOUT_MS = 900_000;
const ARCHETYPES = ['offense', 'balance'] as const;
const BATTLE_KIND = 'value-battles-8b1';

export interface ValueBattleArm {
  label: string;
  policyId: string;
  policyVersion: string;
  model: string | null;
}

export interface ValueBattleCell {
  cellId: string;
  archetype: string;
  opponent: OpponentDescriptor;
  experimentId: string;
  incumbentBatchId: string;
  candidateBatchId: string;
  battlesPerArm: number;
}

export interface ValueBattlePlan {
  schemaVersion: 1;
  kind: typeof BATTLE_KIND;
  modelPath: string;
  modelSha256: string;
  searchPriorSha256: string;
  seed: number;
  pairsPerCell: number;
  deadlineMs: number;
  workers: number;
  createdAt: string;
  arms: ValueBattleArm[];
  cells: ValueBattleCell[];
  totalBattles: number;
}

export interface ValueBattlesPlanInput {
  modelPath: string;
  modelSha256: string;
  deadlineMs?: number;
  workers?: number;
  createdAt?: string;
}

export function parseValueBattlesArgs(argv: string[]): {
  modelPath: string;
  outDir: string;
  deadlineMs: number;
  workers: number;
} {
  const positional: string[] = [];
  let deadlineMs = VALUE_DEADLINE_MS;
  let workers = VALUE_BATTLE_WORKERS;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--deadline-ms') {
      const value = argv[++i];
      if (value === undefined) throw new Error('Usage: value-battles.ts <modelPath> <outDir> [--deadline-ms N] [--workers N]');
      deadlineMs = Number(value);
    } else if (arg === '--workers') {
      const value = argv[++i];
      if (value === undefined) throw new Error('Usage: value-battles.ts <modelPath> <outDir> [--deadline-ms N] [--workers N]');
      workers = Number(value);
    } else if (arg.startsWith('--')) {
      throw new Error(`Usage: unknown option ${arg}; value-battles.ts <modelPath> <outDir> [--deadline-ms N] [--workers N]`);
    } else {
      positional.push(arg);
    }
  }
  if (positional.length !== 2) {
    throw new Error('Usage: value-battles.ts <modelPath> <outDir> [--deadline-ms N] [--workers N]');
  }
  if (!Number.isFinite(deadlineMs) || deadlineMs <= 0) throw new Error('--deadline-ms must be a positive number');
  if (!Number.isInteger(workers) || workers <= 0) throw new Error('--workers must be a positive integer');
  return { modelPath: positional[0]!, outDir: positional[1]!, deadlineMs, workers };
}

export function buildValueBattlePlan(
  teams: Record<string, TeamRef>,
  input: ValueBattlesPlanInput,
): ValueBattlePlan {
  const opponents = finalOpponentDescriptors(teams);
  const arms: ValueBattleArm[] = [
    {
      label: SIMULATOR_SEARCH_POLICY_ID,
      policyId: SIMULATOR_SEARCH_POLICY_ID,
      policyVersion: policyVersion(SIMULATOR_SEARCH_POLICY_ID),
      model: null,
    },
    {
      label: VALUE_SEARCH_POLICY_ID,
      policyId: VALUE_SEARCH_POLICY_ID,
      policyVersion: VALUE_SEARCH_VERSION,
      model: input.modelSha256,
    },
  ];
  const cells: ValueBattleCell[] = [];
  for (const archetype of ARCHETYPES) {
    for (const opponent of opponents) {
      const opponentLabel = `${opponent.policyId}-${opponent.teamId}`;
      cells.push({
        cellId: `${archetype}-vs-${opponentLabel}`,
        archetype,
        opponent,
        experimentId: `vb1-final-${archetype}-vs-${opponentLabel}`,
        incumbentBatchId: `vb1-${SIMULATOR_SEARCH_POLICY_ID}__${archetype}__vs__${opponentLabel}`,
        candidateBatchId: `vb1-${VALUE_SEARCH_POLICY_ID}__${archetype}__vs__${opponentLabel}`,
        battlesPerArm: VALUE_PAIRS_PER_CELL * 2,
      });
    }
  }
  return {
    schemaVersion: 1,
    kind: BATTLE_KIND,
    modelPath: input.modelPath,
    modelSha256: input.modelSha256,
    searchPriorSha256: SIMULATOR_SEARCH_PRIOR_SHA256,
    seed: VALUE_BATTLES_SEED,
    pairsPerCell: VALUE_PAIRS_PER_CELL,
    deadlineMs: input.deadlineMs ?? VALUE_DEADLINE_MS,
    workers: input.workers ?? VALUE_BATTLE_WORKERS,
    createdAt: input.createdAt ?? new Date().toISOString(),
    arms,
    cells,
    totalBattles: arms.length * cells.length * VALUE_PAIRS_PER_CELL * 2,
  };
}

function withoutCreatedAt(plan: ValueBattlePlan): Record<string, unknown> {
  const { createdAt: _createdAt, ...rest } = plan;
  return rest as Record<string, unknown>;
}

/** Refuse a resume that differs in any frozen field besides the freeze timestamp. */
export function assertCompatibleValueRunConfig(existing: ValueBattlePlan, desired: ValueBattlePlan): void {
  const a = withoutCreatedAt(existing);
  const b = withoutCreatedAt(desired);
  if (JSON.stringify(a) !== JSON.stringify(b)) {
    const differing = Object.keys(a).filter(key => JSON.stringify(a[key]) !== JSON.stringify(b[key]));
    throw new Error(
      `incompatible value run config: differing fields [${differing.join(', ')}]; refusing to resume`,
    );
  }
}

/** Freeze the plan to disk before evaluation; an existing freeze must match exactly. */
export function freezeValueRunConfig(path: string, plan: ValueBattlePlan): ValueBattlePlan {
  if (existsSync(path)) {
    const existing = JSON.parse(readFileSync(path, 'utf8')) as ValueBattlePlan;
    assertCompatibleValueRunConfig(existing, plan);
    return existing;
  }
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(plan, null, 2)}\n`);
  return plan;
}

export interface ValueTelemetryRecord {
  arm: string;
  battleId: string;
  attempt: number;
  decisionIndex?: number;
  seat: string;
  source: string;
  reason: string | null;
  timedOut: boolean;
  fallbackUsed: boolean;
  latencyMs: number;
  actionId: string;
}

export interface ValueTelemetrySummary {
  officialDecisions: number;
  recordedDecisions: number;
  decisionSources: Record<string, number>;
  fallbacks: number;
  deadlineMisses: number;
  errors: Record<string, number>;
  latency: { decisions: number; medianMs: number; p95Ms: number; maxMs: number };
}

const round2 = (value: number): number => Math.round(value * 100) / 100;

export function summarizeValueTelemetry(
  records: readonly ValueTelemetryRecord[],
  completedAttempts: ReadonlyMap<string, number>,
): ValueTelemetrySummary {
  const official = records.filter(record => completedAttempts.get(`${record.battleId}|${record.seat}`) === record.attempt);
  const sorted = official.map(record => record.latencyMs).sort((x, y) => x - y);
  const median =
    sorted.length === 0 ? 0 : sorted.length % 2 === 1 ? sorted[Math.floor(sorted.length / 2)]! : (sorted[sorted.length / 2 - 1]! + sorted[sorted.length / 2]!) / 2;
  const p95 = sorted.length === 0 ? 0 : sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]!;
  const decisionSources: Record<string, number> = {};
  const errors: Record<string, number> = {};
  for (const record of official) {
    decisionSources[record.source] = (decisionSources[record.source] ?? 0) + 1;
    if (record.reason) errors[record.reason] = (errors[record.reason] ?? 0) + 1;
  }
  return {
    officialDecisions: official.length,
    recordedDecisions: records.length,
    decisionSources,
    fallbacks: official.filter(record => record.fallbackUsed).length,
    deadlineMisses: official.filter(record => record.timedOut).length,
    errors,
    latency: {
      decisions: sorted.length,
      medianMs: round2(median),
      p95Ms: round2(p95),
      maxMs: round2(sorted[sorted.length - 1] ?? 0),
    },
  };
}

export interface ValueModelDeps {
  extractFeatures: ValueFeatureExtractor;
  predict: ValuePredictFn;
  nFeatures?: number;
}

export async function loadProductionValueDeps(modelPath: string): Promise<ValueModelDeps> {
  const model = parseValueModel(JSON.parse(readFileSync(modelPath, 'utf8')));
  return {
    extractFeatures: extractValueFeatures,
    predict: features => predictValueProbability(model, features),
    nFeatures: model.nFeatures,
  };
}

function loadTelemetryRecords(path: string): ValueTelemetryRecord[] {
  if (!existsSync(path)) return [];
  return readFileSync(path, 'utf8')
    .split('\n')
    .filter(line => line.trim().length > 0)
    .map(line => JSON.parse(line) as ValueTelemetryRecord);
}

const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };
const mean = (values: number[]): number => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);

async function main(argv: string[] = process.argv.slice(2)): Promise<number> {
  let parsed: ReturnType<typeof parseValueBattlesArgs>;
  try {
    parsed = parseValueBattlesArgs(argv);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 2;
  }
  const { modelPath, outDir } = parsed;

  let modelSha256: string;
  try {
    modelSha256 = createHash('sha256').update(readFileSync(modelPath)).digest('hex');
  } catch (error) {
    console.error(`cannot read model file ${modelPath}: ${error instanceof Error ? error.message : String(error)}`);
    return 2;
  }

  const teams: Record<string, TeamRef> = {
    offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
    balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
    stall: loadTeamRef('stall', 'data/teams/curated/stall.txt'),
  };
  for (const team of Object.values(teams)) {
    const validation = validateTeamText(team.text, 'gen9ou', team.source);
    if (!validation.legal) {
      console.error(`illegal team ${team.source}: ${validation.problems.join('; ')}`);
      return 2;
    }
  }

  let deps: ValueModelDeps;
  try {
    deps = await loadProductionValueDeps(modelPath);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 2;
  }

  mkdirSync(outDir, { recursive: true });
  const desired = buildValueBattlePlan(teams, {
    modelPath,
    modelSha256,
    deadlineMs: parsed.deadlineMs,
    workers: parsed.workers,
  });
  let plan: ValueBattlePlan;
  try {
    plan = freezeValueRunConfig(join(outDir, 'value-run-config.json'), desired);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 2;
  }

  // Register the candidate in this process so the shared runner creates it by
  // manifest policy id/seed exactly like the incumbent. Cold-process replay
  // registration is supervisor integration.
  POLICY_FACTORIES[VALUE_SEARCH_POLICY_ID] = createValueSearchPolicyFactory(deps);

  const store = new ResultsStore(join(outDir, 'pokeshow.sqlite'));
  const latencyPath = join(outDir, 'value-latency.jsonl');
  const decisionIndex = new Map<string, number>();
  const appendRecord = (record: ValueTelemetryRecord): void => {
    appendFileSync(latencyPath, `${JSON.stringify(record)}\n`);
  };

  const runArm = async (options: {
    batchId: string;
    experimentId: string;
    pilotPolicyId: string;
    pilotTeam: TeamRef;
    opponent: OpponentDescriptor;
    armLabel: string;
  }): Promise<{ batchId: string; manifest: BatchManifest }> => {
    const manifest = buildPairedManifest({
      batchId: options.batchId,
      experimentId: options.experimentId,
      pairs: plan.pairsPerCell,
      baseSeed: plan.seed,
      workers: plan.workers,
      createdAt: plan.createdAt,
      p1: {
        name: 'Pilot',
        team: options.pilotTeam,
        policyId: options.pilotPolicyId,
        policyVersion: policyVersion(options.pilotPolicyId),
      },
      p2: {
        name: 'Opponent',
        team: teams[options.opponent.teamId]!,
        policyId: options.opponent.policyId,
        policyVersion: options.opponent.policyVersion,
      },
    });
    store.saveManifest(manifest);
    store.ensureBattles(manifest);
    await runBatch({
      store,
      manifest,
      workers: plan.workers,
      battleTimeoutMs: VALUE_BATTLE_TIMEOUT_MS,
      retryFailed: true,
      wrapPolicy: (policy: Policy, player, battle, attempt) => {
        const pilotSide = pilotSideFromManifestBattle(battle, policy.id);
        if (player !== pilotSide) return policy;
        return withDeadline(policy, {
          deadlineMs: plan.deadlineMs,
          fallback: positionalHeuristic.create(987654321),
          onDecision: record => {
            const key = `${battle.id}|${player}|${attempt}`;
            const hinted = (policy as { lastSource?: unknown }).lastSource;
            const source = record.fallbackUsed
              ? 'fallback'
              : typeof hinted === 'string'
                ? hinted === 'only-legal'
                  ? 'forced'
                  : hinted
                : record.source;
            const nextIndex = (decisionIndex.get(key) ?? 0) + 1;
            decisionIndex.set(key, nextIndex);
            appendRecord({
              arm: options.armLabel,
              battleId: battle.id,
              attempt,
              decisionIndex: nextIndex,
              seat: player,
              source,
              reason: record.reason,
              timedOut: record.timedOut,
              fallbackUsed: record.fallbackUsed,
              latencyMs: record.latencyMs,
              actionId: record.actionId,
            });
          },
        });
      },
    });
    return { batchId: options.batchId, manifest };
  };

  try {
    interface CellSummary {
      cellId: string;
      archetype: string;
      opponent: OpponentDescriptor;
      candidateBatchId: string;
      incumbentBatchId: string;
      candidateMean: number;
      incumbentMean: number;
      diff: Interval;
      complete: boolean;
      problems: ReturnType<typeof compareArms>['problems'];
      counts: ReturnType<typeof compareArms>['counts'];
    }
    const cells: CellSummary[] = [];
    const pooledDiffs: number[] = [];
    let allComplete = true;

    for (const cell of plan.cells) {
      const incumbent = await runArm({
        batchId: cell.incumbentBatchId,
        experimentId: cell.experimentId,
        pilotPolicyId: SIMULATOR_SEARCH_POLICY_ID,
        pilotTeam: teams[cell.archetype]!,
        opponent: cell.opponent,
        armLabel: SIMULATOR_SEARCH_POLICY_ID,
      });
      const candidate = await runArm({
        batchId: cell.candidateBatchId,
        experimentId: cell.experimentId,
        pilotPolicyId: VALUE_SEARCH_POLICY_ID,
        pilotTeam: teams[cell.archetype]!,
        opponent: cell.opponent,
        armLabel: VALUE_SEARCH_POLICY_ID,
      });
      const comparison = compareArms(store.allBattles(candidate.batchId), store.allBattles(incumbent.batchId), {
        candidateManifest: candidate.manifest,
        incumbentManifest: incumbent.manifest,
        pilotPolicyId: SIMULATOR_SEARCH_POLICY_ID,
        candidatePolicyId: VALUE_SEARCH_POLICY_ID,
      });
      if (!comparison.complete) allComplete = false;
      pooledDiffs.push(...comparison.diffs);
      cells.push({
        cellId: cell.cellId,
        archetype: cell.archetype,
        opponent: cell.opponent,
        candidateBatchId: candidate.batchId,
        incumbentBatchId: incumbent.batchId,
        candidateMean: mean(comparison.pairs.map(pair => pair.candidateScore)),
        incumbentMean: mean(comparison.pairs.map(pair => pair.incumbentScore)),
        diff: unbounded(comparison.diffs),
        complete: comparison.complete,
        problems: comparison.problems,
        counts: comparison.counts,
      });
    }

    const telemetry = loadTelemetryRecords(latencyPath);
    const armSummaries = plan.arms.map(arm => {
      const batchIds = plan.cells.map(cell =>
        arm.policyId === VALUE_SEARCH_POLICY_ID ? cell.candidateBatchId : cell.incumbentBatchId,
      );
      const expected: Array<Parameters<typeof auditPilotTelemetry>[1][number]> = [];
      const completedAttempts = new Map<string, number>();
      const batchStatus: Record<string, ReturnType<ResultsStore['summary']>> = {};
      const failedBattles: Array<{ battleId: string; error: string | null }> = [];
      for (const batchId of batchIds) {
        batchStatus[batchId] = store.summary(batchId);
        const manifest = store.getManifest(batchId)!;
        for (const row of store.allBattles(batchId)) {
          if (row.status !== 'completed') {
            failedBattles.push({ battleId: row.id, error: row.error });
            continue;
          }
          const seat = pilotSideFromManifestBattle(manifest.battles[row.index]!, arm.policyId);
          if (!seat || !row.result) throw new Error('Missing completed pilot transcript ' + row.id);
          expected.push({ battleId: row.id, seat, attempt: row.attempts,
            expectedDecisions: row.result.choices[seat].length + row.result.rejected[seat].length });
          completedAttempts.set(`${row.id}|${seat}`, row.attempts);
        }
      }
      const armRecords = telemetry.filter(record => record.arm === arm.label);
      const audit = auditPilotTelemetry(
        armRecords.map(record => ({ ...record, decisionIndex: record.decisionIndex ?? -1 })), expected,
      );
      if (audit.missing.length || audit.duplicate.length || audit.outOfOrder.length) allComplete = false;
      return {
        label: arm.label,
        policyId: arm.policyId,
        policyVersion: arm.policyVersion,
        model: arm.model,
        audit,
        telemetry: summarizeValueTelemetry(armRecords, completedAttempts),
        batchStatus,
        failedBattles,
      };
    });

    const pooled = unbounded(pooledDiffs);
    const deadlineMisses = armSummaries.reduce((sum, arm) => sum + arm.telemetry.deadlineMisses, 0);
    const promoted = allComplete && pooledDiffs.length === 20 && pooled.lower > 0 && deadlineMisses === 0;
    const report = {
      kind: BATTLE_KIND,
      frozenConfig: plan,
      cells,
      pooled: { diff: pooled, pairs: pooledDiffs.length, promoted },
      arms: armSummaries,
      complete: allComplete && pooledDiffs.length === 20,
      limitations: [
        'one-turn horizon: learned leaf replaces only the positional leaf score after one simultaneous decision',
        'aggregation is worst-plausible-response per sampled world (inherited), not expectation under the 8A reply model',
        'leaf observations are conservative public reconstructions: public event history is bounded and pending forced switches differ from training positions',
        'opponent sets come from the dated search prior; volatile/history carry-over and post-faint replacements keep simulator-search limits',
        '5s per-decision deadline enforced via withDeadline on the pilot seat; opponent seat untimed',
      ],
    };
    writeFileSync(join(outDir, 'value-battles.json'), `${JSON.stringify(report, null, 2)}\n`);

    console.log(`8B.1 value-search vs simulator-search: seed=${plan.seed} cells=${plan.cells.length} battles=${plan.totalBattles}`);
    for (const cell of cells) {
      console.log(
        `${cell.cellId} [${VALUE_SEARCH_POLICY_ID}]: candidate ${cell.candidateMean.toFixed(3)} incumbent ${cell.incumbentMean.toFixed(3)} ` +
          `diff ${cell.diff.mean >= 0 ? '+' : ''}${cell.diff.mean.toFixed(3)} [${cell.diff.lower.toFixed(3)}, ${cell.diff.upper.toFixed(3)}] complete=${cell.complete}`,
      );
    }
    console.log(
      `pooled (${pooledDiffs.length} pairs): diff ${pooled.mean >= 0 ? '+' : ''}${pooled.mean.toFixed(3)} ` +
        `[${pooled.lower.toFixed(3)}, ${pooled.upper.toFixed(3)}] promoted=${promoted}`,
    );
    for (const arm of armSummaries) {
      console.log(
        `${arm.label}: decisions=${arm.telemetry.officialDecisions} sources=${JSON.stringify(arm.telemetry.decisionSources)} ` +
          `fallbacks=${arm.telemetry.fallbacks} deadlineMisses=${arm.telemetry.deadlineMisses} ` +
          `latency median=${arm.telemetry.latency.medianMs}ms p95=${arm.telemetry.latency.p95Ms}ms max=${arm.telemetry.latency.maxMs}ms ` +
          `failedBattles=${arm.failedBattles.length}`,
      );
    }
    console.log(`report ${join(outDir, 'value-battles.json')}`);
    return report.complete ? 0 : 1;
  } finally {
    store.close();
  }
}

export { main as runValueBattlesMain };

const entry = process.argv[1];
if (entry && [entry, resolve(entry)].some(candidate => import.meta.url === pathToFileURL(candidate).href)) {
  main()
    .then(code => {
      process.exitCode = code;
    })
    .catch(error => {
      console.error(error instanceof Error ? error.message : String(error));
      process.exitCode = 2;
    });
}
