/**
 * Section 3 / Task 7 pilot comparison (resubmission design + PPLX arms).
 *
 * Development freezes the incumbent baseline on one common schedule
 * (random-legal on offense, every baseline including self-matchups, scored
 * by scheduled pilot role). Finals reserve greedy-damage on balance and
 * stall. Three arms then run on the SAME frozen teams, opponents, paired
 * seeds and side assignments under the SAME enforced decision deadline:
 *
 *   heuristic  — the frozen local incumbent (positional evaluator)
 *   standard   — PPLX Decider v1.3 (perplexity/pplx-decider-v1.3:free)
 *   flash      — PPLX Decider Flash v1.3 (perplexity/pplx-decider-flash-v1.3:free)
 *
 * A separate disagreement probe queries both models on identical positions
 * (submitting the standard model's action) and records every position where
 * they chose differently, with the full observation/state for replay.
 *
 * `--search-comparison` instead runs the frozen heuristic incumbent vs the
 * static search-oneturn arm vs the simulator-search arm vs the standard
 * Decider on the identical task-4 finals schedule (same experiment ids,
 * seeds, teams and opponents). `--local-only` (only with
 * `--search-comparison`) drops the network Decider arm for a no-network
 * experiment. The disagreement probe is skipped in search mode. The mode
 * and local-only flag are frozen in pilot-run-config.json, so a resume
 * under a different mode is refused.
 *
 * Usage: npm run pilot-compare [-- --deadline-ms 5000]
 *   [-- --search-comparison [--local-only]]
 * (POKESHOW_DB_PATH selects the database; OPENROUTER_API_KEY comes from .env)
 */
import { dirname, join } from 'node:path';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { runBattle } from '../src/engine/battle.js';
import { validateTeamText } from '../src/engine/validate.js';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Policy } from '../src/engine/types.js';
import { policyVersion } from '../src/policies/index.js';
import { fakeDecisionTransport } from '../src/policies/fake-provider.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS } from '../src/policies/evaluate.js';
import {
  PPLX_FLASH_MODEL,
  PPLX_MODEL,
  PplxDeciderClient,
  PplxPolicy,
  buildDecisionState,
  type DecidedResult,
} from '../src/policies/pplx.js';
import { compareArms } from '../src/report/matching.js';
import { buildPilotReport } from '../src/report/pilot-report.js';
import {
  TelemetryRecorder,
  assertCompatibleRunConfigSettings,
  loadOrCreateRunConfig,
  wrapPilotTelemetry,
  type PilotComparisonMode,
  type PilotRunConfig,
} from '../src/report/telemetry.js';
import {
  SIMULATOR_SEARCH_POLICY_ID,
  assertValidPilotComparisonFlags,
  searchComparisonArms,
} from '../src/report/pilot-search-comparison.js';
import {
  BASELINES,
  DEV_TIE_BREAK_RULE,
  devOpponentDescriptor,
  finalOpponentDescriptors,
  scoreByManifestRole,
  selectIncumbent,
  type DevScore,
  type OpponentDescriptor,
} from '../src/report/pilot-design.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

try {
  process.loadEnvFile('.env');
} catch {
  // .env is optional; without a key the Decider arms fall back (and report it).
}

const { values: cliValues } = parseArgs({
  options: { 'deadline-ms': { type: 'string', default: '5000' }, 'fake-provider': { type: 'boolean', default: false }, 'search-comparison': { type: 'boolean', default: false }, 'local-only': { type: 'boolean', default: false }, 'report-only': { type: 'boolean', default: false }, out: { type: 'string' } },
});
const DEADLINE_MS = Number(cliValues['deadline-ms']);
const FAKE_PROVIDER = cliValues['fake-provider'] === true;
const SEARCH_COMPARISON = cliValues['search-comparison'] === true;
const LOCAL_ONLY = cliValues['local-only'] === true;
const MODE: PilotComparisonMode = SEARCH_COMPARISON ? 'search-comparison' : 'default';
if (!Number.isFinite(DEADLINE_MS) || DEADLINE_MS <= 0) {
  console.error('--deadline-ms must be a positive number');
  process.exit(2);
}
try {
  assertValidPilotComparisonFlags({ mode: MODE, localOnly: LOCAL_ONLY, fakeProvider: FAKE_PROVIDER });
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(2);
}
if (SEARCH_COMPARISON && cliValues['report-only'] !== true) {
  // Fail before opening the database or running development battles when
  // this build has no simulator-search policy registered yet.
  try {
    policyVersion(SIMULATOR_SEARCH_POLICY_ID);
  } catch {
    console.error(`--search-comparison requires the ${SIMULATOR_SEARCH_POLICY_ID} policy, which is not registered in this build`);
    process.exit(2);
  }
}

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const OUT_PATH = join(dirname(DB_PATH), 'pilot-compare.json');
const DISAGREEMENTS_PATH = join(dirname(DB_PATH), 'pilot-disagreements.json');
const LATENCY_PATH = join(dirname(DB_PATH), 'pilot-latency.jsonl');
const JOURNAL_PATH = join(dirname(DB_PATH), 'dispatch-journal.jsonl');
const RUN_CONFIG_PATH = join(dirname(DB_PATH), 'pilot-run-config.json');
const CREATED_AT = '2026-12-11T00:00:00.000Z';
const DEV_PAIRS = 10;
const DEV_SEED = 9100;
const FINAL_PAIRS = 10;
const FINAL_SEED = 9300;
const ARCHETYPES = ['offense', 'balance'];
const API_KEY = process.env.OPENROUTER_API_KEY || undefined;

const store = new ResultsStore(DB_PATH);
const teams: Record<string, TeamRef> = {
  offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
  stall: loadTeamRef('stall', 'data/teams/curated/stall.txt'),
};

// Frozen before selection runs (identities recorded in the report).
const DEV_OPPONENT: OpponentDescriptor = devOpponentDescriptor(teams.offense!);
const FINAL_OPPONENTS: OpponentDescriptor[] = finalOpponentDescriptors(teams);

if (cliValues['report-only'] === true) {
  const skeletonPath = join(dirname(DB_PATH), 'pilot-compare.json');
  const skeleton = JSON.parse(readFileSync(skeletonPath, 'utf8')) as {
    development: unknown;
    final: {
      deadlineMs: number;
      arms: Array<{ label: string; policyId: string; model: string | null }>;
      cells: Array<{ archetype: string; opponent: { policyId: string; policyVersion: string; teamId: string; teamHash: string }; armLabel: string; candidateBatchId: string; incumbentBatchId: string }>;
      disagreements?: unknown;
      [key: string]: unknown;
    };
  };
  // A skeleton frozen under a different comparison mode must not be
  // regenerated under this run's flags (legacy skeletons are default mode).
  const skeletonMode = (skeleton.final.mode as PilotComparisonMode | undefined) ?? 'default';
  if (skeletonMode !== MODE || (skeleton.final.localOnly === true) !== LOCAL_ONLY) {
    console.error(
      `incompatible report-only mode: skeleton mode=${skeletonMode} localOnly=${skeleton.final.localOnly === true} requested mode=${MODE} localOnly=${LOCAL_ONLY}; refusing to regenerate`,
    );
    store.close();
    process.exit(2);
  }
  const built = buildPilotReport({
    store,
    arms: skeleton.final.arms,
    cells: skeleton.final.cells,
    latencyPath: LATENCY_PATH,
    journalPath: JOURNAL_PATH,
    deadlineMs: skeleton.final.deadlineMs,
  });
  for (const arm of built.arms) {
    console.log(
      `${arm.label}: complete=${arm.complete} score=${arm.matchScore.toFixed(3)} telemetryAudit=${JSON.stringify(arm.telemetryAudit)} ` +
        `dispatches=${arm.dispatchJournal.dispatches} official=${arm.dispatchJournal.official} abandoned=${arm.dispatchJournal.abandoned} ` +
        `confirmedResponses=${arm.dispatchJournal.confirmedResponses} recordedErrors=${arm.dispatchJournal.recordedErrors} unknown=${arm.dispatchJournal.unknown}`,
    );
  }
  console.log(`overall complete: ${built.complete}`);
  const outPath = cliValues.out ?? join(dirname(DB_PATH), 'pilot-compare-regenerated.json');
  writeFileSync(
    outPath,
    `${JSON.stringify({
      development: skeleton.development,
      final: {
        ...skeleton.final,
        arms: built.arms,
        cells: built.cells,
        complete: built.complete,
        dispatchJournal: built.dispatchJournal,
        disagreements: skeleton.final.disagreements,
      },
    }, null, 2)}\n`,
  );
  console.log(`report ${outPath}`);
  store.close();
  process.exit(built.complete ? 0 : 1);
}

// Refuse an incompatible resume before any battle runs: mode/local-only,
// deadline and provider mode are frozen in the run config. (Arm identities
// are checked again once the incumbent is frozen, below.)
if (existsSync(RUN_CONFIG_PATH)) {
  try {
    const frozen = JSON.parse(readFileSync(RUN_CONFIG_PATH, 'utf8')) as PilotRunConfig;
    assertCompatibleRunConfigSettings(frozen, {
      mode: MODE,
      localOnly: LOCAL_ONLY,
      deadlineMs: DEADLINE_MS,
      fakeProvider: FAKE_PROVIDER,
    });
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    store.close();
    process.exit(2);
  }
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

async function runArm(options: {
  batchId: string;
  experimentId: string;
  pairs: number;
  baseSeed: number;
  pilotPolicyId: string;
  pilotTeam: TeamRef;
  opponent: OpponentDescriptor;
  recorder?: TelemetryRecorder;
  armLabel?: string;
  model?: string | null;
}): Promise<{ batchId: string; manifest: BatchManifest }> {
  const manifest = buildPairedManifest({
    batchId: options.batchId,
    experimentId: options.experimentId,
    pairs: options.pairs,
    baseSeed: options.baseSeed,
    workers: 4,
    createdAt: CREATED_AT,
    p1: { name: 'Pilot', team: options.pilotTeam, policyId: options.pilotPolicyId, policyVersion: policyVersion(options.pilotPolicyId) },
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
    workers: 4,
    // Live Decider battles (long stall games) legitimately exceed 120s of
    // wall time across many 5s decisions; the per-decision deadline is the
    // enforced budget, this is only a whole-battle safety bound.
    battleTimeoutMs: 900_000,
    retryFailed: true,
    wrapPolicy: options.recorder
      ? (policy: Policy, player: 'p1' | 'p2', battle, attempt: number) => {
          let effective = policy;
          if (FAKE_PROVIDER && policy instanceof PplxPolicy) {
            effective = new PplxPolicy({
              id: policy.id,
              version: policy.version,
              rng: new Prng(777),
              client: new PplxDeciderClient({
                apiKey: API_KEY,
                model: policy.model,
                transport: fakeDecisionTransport({
                  delayMs: policy.model === PPLX_MODEL ? 8 : 1,
                  failFirstAttemptForState: true,
                }),
                maxAttempts: 2,
              }),
            });
          }
          return wrapPilotTelemetry({
            policy: effective,
            player,
            battle,
            attempt,
            deadlineMs: DEADLINE_MS,
            fallback: positionalHeuristic.create(987654321),
            recorder: options.recorder!,
            armLabel: options.armLabel!,
            model: options.model ?? null,
          });
        }
      : undefined,
  });
  return { batchId: options.batchId, manifest };
}

// --- Development: every baseline on the identical schedule (including self-policy matchups) ---
const devTable: DevScore[] = [];
for (const baseline of BASELINES) {
  const arm = await runArm({
    batchId: `pc-dev-${baseline}__vs__${DEV_OPPONENT.policyId}`,
    experimentId: `pc-dev-vs-${DEV_OPPONENT.policyId}-${DEV_OPPONENT.teamId}`,
    pairs: DEV_PAIRS,
    baseSeed: DEV_SEED,
    pilotPolicyId: baseline,
    pilotTeam: teams.offense!,
    opponent: DEV_OPPONENT,
  });
  const rows = store.allBattles(arm.batchId);
  const completePairs = new Set<number>();
  const scores: number[] = [];
  let complete = rows.length === DEV_PAIRS * 2;
  const byPair = new Map<number, number[]>();
  for (const row of rows) {
    if (row.status !== 'completed' || !row.result) {
      complete = false;
      continue;
    }
    const battle = arm.manifest.battles[row.index]!;
    const score = scoreByManifestRole(row, battle, baseline);
    scores.push(score);
    const pairIndex = Math.floor(row.index / 2);
    byPair.set(pairIndex, [...(byPair.get(pairIndex) ?? []), score]);
  }
  for (const [pairIndex, values] of byPair) if (values.length === 2) completePairs.add(pairIndex);
  if (completePairs.size !== DEV_PAIRS) complete = false;
  devTable.push({ baseline, meanScore: mean(scores), battles: rows.length, complete });
}

const frozenIncumbent = selectIncumbent(devTable);
if (!frozenIncumbent) {
  writeFileSync(
    OUT_PATH,
    `${JSON.stringify({
      development: { opponent: DEV_OPPONENT, tieBreakRule: DEV_TIE_BREAK_RULE, table: devTable, incumbent: null, error: 'incomplete development coverage' },
      final: { opponents: FINAL_OPPONENTS, deadlineMs: DEADLINE_MS, mode: MODE, localOnly: LOCAL_ONLY },
    }, null, 2)}\n`,
  );
  console.error(`development selection FAILED (incomplete coverage): ${JSON.stringify(devTable)}`);
  store.close();
  process.exit(1);
}

// --- Finals: heuristic incumbent vs standard Decider vs Flash, one frozen schedule ---
// Search mode swaps the candidate set (static search-oneturn, simulator-search,
// standard Decider unless local-only) on the identical schedule: the finals
// loop below keeps the task-4 experiment ids, seeds, teams and opponents.
interface ArmDef {
  label: string;
  policyId: string;
  model: string | null;
}
const ARMS: ArmDef[] = SEARCH_COMPARISON
  ? searchComparisonArms({ incumbentPolicyId: frozenIncumbent, localOnly: LOCAL_ONLY, standardModel: PPLX_MODEL })
  : [
      { label: 'heuristic', policyId: frozenIncumbent, model: null },
      { label: 'standard', policyId: 'pplx-decider', model: PPLX_MODEL },
      { label: 'flash', policyId: 'pplx-decider-flash', model: PPLX_FLASH_MODEL },
    ];
const recorders: Record<string, TelemetryRecorder> = Object.fromEntries(
  ARMS.map(arm => [arm.label, new TelemetryRecorder(LATENCY_PATH, arm.label, JOURNAL_PATH)]),
);
const runConfig: PilotRunConfig = {
  schemaVersion: 1,
  mode: MODE,
  localOnly: LOCAL_ONLY,
  deadlineMs: DEADLINE_MS,
  fakeProvider: FAKE_PROVIDER,
  arms: ARMS.map(arm => ({ label: arm.label, policyId: arm.policyId, policyVersion: policyVersion(arm.policyId), model: arm.model })),
  createdAt: CREATED_AT,
};
try {
  loadOrCreateRunConfig(RUN_CONFIG_PATH, runConfig);
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  store.close();
  process.exit(2);
}

interface CellResult {
  archetype: string;
  opponent: OpponentDescriptor;
  armLabel: string;
  candidateBatchId: string;
  incumbentBatchId: string;
  candidateMean: number;
  incumbentMean: number;
  diff: Interval;
  complete: boolean;
  problems: ReturnType<typeof compareArms>['problems'];
  counts: ReturnType<typeof compareArms>['counts'];
}
const cells: CellResult[] = [];
let allComplete = true;

for (const archetype of ARCHETYPES) {
  for (const opponent of FINAL_OPPONENTS) {
    const opponentLabel = `${opponent.policyId}-${opponent.teamId}`;
    const experimentId = `pc-final-${archetype}-vs-${opponentLabel}`;
    const runs = new Map<string, { batchId: string; manifest: BatchManifest }>();
    for (const arm of ARMS) {
      runs.set(
        arm.label,
        await runArm({
          batchId: `pc-final-${arm.policyId}__${archetype}__vs__${opponentLabel}`,
          experimentId,
          pairs: FINAL_PAIRS,
          baseSeed: FINAL_SEED,
          pilotPolicyId: arm.policyId,
          pilotTeam: teams[archetype]!,
          opponent,
          recorder: recorders[arm.label],
          armLabel: arm.label,
          model: arm.model,
        }),
      );
    }
    const incumbentRun = runs.get('heuristic')!;
    for (const arm of ARMS.filter(candidate => candidate.label !== 'heuristic')) {
      const candidateRun = runs.get(arm.label)!;
      const comparison = compareArms(store.allBattles(candidateRun.batchId), store.allBattles(incumbentRun.batchId), {
        candidateManifest: candidateRun.manifest,
        incumbentManifest: incumbentRun.manifest,
        pilotPolicyId: frozenIncumbent,
        candidatePolicyId: arm.policyId,
      });
      if (!comparison.complete) allComplete = false;
      cells.push({
        archetype,
        opponent,
        armLabel: arm.label,
        candidateBatchId: candidateRun.batchId,
        incumbentBatchId: incumbentRun.batchId,
        candidateMean: mean(comparison.pairs.map(pair => pair.candidateScore)),
        incumbentMean: mean(comparison.pairs.map(pair => pair.incumbentScore)),
        diff: unbounded(comparison.diffs),
        complete: comparison.complete,
        problems: comparison.problems,
        counts: comparison.counts,
      });
    }
  }
}

const built = buildPilotReport({
  store,
  arms: ARMS,
  cells: cells.map(cell => ({
    archetype: cell.archetype,
    opponent: cell.opponent,
    armLabel: cell.armLabel,
    candidateBatchId: cell.candidateBatchId,
    incumbentBatchId: cell.incumbentBatchId,
  })),
  latencyPath: LATENCY_PATH,
  journalPath: JOURNAL_PATH,
  deadlineMs: DEADLINE_MS,
});
const armSummaries = built.arms;
if (!built.complete) allComplete = false;

store.close();

// --- Disagreement probe: standard vs Flash on identical positions ---
// Skipped in search-comparison mode: there is no Flash arm to disagree with.
interface Disagreement {
  battleId: string;
  turn: number;
  player: string;
  standardActionId: string;
  flashActionId: string;
  standardChoice: string;
  flashChoice: string;
  standardProbabilitiesByActionId: Record<string, number>;
  flashProbabilitiesByActionId: Record<string, number>;
  standardLatencyMs: number;
  flashLatencyMs: number;
  state: string;
  observation: unknown;
  legalActions: LegalAction[];
}
const disagreements: Disagreement[] = [];
let comparedDecisions = 0;
let standardFailures = 0;
let flashFailures = 0;

if (!SEARCH_COMPARISON) {
  const standardClient = new PplxDeciderClient({ apiKey: API_KEY, model: PPLX_MODEL, timeoutMs: DEADLINE_MS, transport: FAKE_PROVIDER ? fakeDecisionTransport({ delayMs: 8 }) : undefined });
  const flashClient = new PplxDeciderClient({ apiKey: API_KEY, model: PPLX_FLASH_MODEL, timeoutMs: DEADLINE_MS, transport: FAKE_PROVIDER ? fakeDecisionTransport({ delayMs: 1 }) : undefined });
  const probeSpecs = [
    { id: 'probe-offense-vs-balance', seed: [9201, 1, 2, 3] as [number, number, number, number], opponentTeam: 'balance' },
    { id: 'probe-offense-vs-stall', seed: [9202, 1, 2, 3] as [number, number, number, number], opponentTeam: 'stall' },
    { id: 'probe-balance-vs-stall', seed: [9203, 1, 2, 3] as [number, number, number, number], opponentTeam: 'stall' },
  ];
  for (const spec of probeSpecs) {
    const rng = new Prng(4242);
    const probePolicy: Policy = {
      id: 'disagreement-probe',
      version: '1',
      async choose(observation, legalActions) {
        if (legalActions.length <= 1) return legalActions[0]!;
        const scores = evaluateActions(observation, legalActions, POSITIONAL_WEIGHTS);
        const settle = async (client: PplxDeciderClient): Promise<DecidedResult | null> => {
          try {
            return await client.decide(observation, legalActions, scores);
          } catch {
            return null;
          }
        };
        const [standard, flash] = await Promise.all([settle(standardClient), settle(flashClient)]);
        comparedDecisions++;
        if (!standard) standardFailures++;
        if (!flash) flashFailures++;
        if (standard && flash && standard.action.id !== flash.action.id) {
          disagreements.push({
            battleId: spec.id,
            turn: observation.turn,
            player: observation.player,
            standardActionId: standard.action.id,
            flashActionId: flash.action.id,
            standardChoice: standard.action.choice,
            flashChoice: flash.action.choice,
            standardProbabilitiesByActionId: standard.probabilitiesByActionId,
            flashProbabilitiesByActionId: flash.probabilitiesByActionId,
            standardLatencyMs: Math.round(standard.latencyMs * 100) / 100,
            flashLatencyMs: Math.round(flash.latencyMs * 100) / 100,
            state: buildDecisionState(observation, legalActions, scores),
            observation: { ...observation, history: observation.history.slice(-20) },
            legalActions,
          });
        }
        return standard?.action ?? flash?.action ?? chooseBest(scores, rng);
      },
    };
    const pilotTeamId = spec.id.startsWith('probe-offense') ? 'offense' : 'balance';
    await runBattle({
      id: spec.id,
      format: 'gen9ou',
      seed: spec.seed,
      p1: { name: 'Pilot', team: validateTeamText(teams[pilotTeamId]!.text).team, policy: probePolicy },
      p2: { name: 'Opponent', team: validateTeamText(teams[spec.opponentTeam]!.text).team, policy: positionalHeuristic.create(31) },
    });
  }
  writeFileSync(
    DISAGREEMENTS_PATH,
    `${JSON.stringify({
      generatedAt: new Date().toISOString(),
      models: { standard: PPLX_MODEL, flash: PPLX_FLASH_MODEL },
      deadlineMs: DEADLINE_MS,
      battles: probeSpecs.map(spec => spec.id),
      comparedDecisions,
      standardFailures,
      flashFailures,
      disagreementCount: disagreements.length,
      disagreements,
    }, null, 2)}\n`,
  );
}

const report = {
  development: {
    opponent: DEV_OPPONENT,
    pairs: DEV_PAIRS,
    baseSeed: DEV_SEED,
    tieBreakRule: DEV_TIE_BREAK_RULE,
    table: devTable,
    incumbent: { id: frozenIncumbent, version: policyVersion(frozenIncumbent) },
  },
  final: {
    opponents: FINAL_OPPONENTS,
    archetypes: ARCHETYPES,
    pairsPerCell: FINAL_PAIRS,
    baseSeed: FINAL_SEED,
    deadlineMs: DEADLINE_MS,
    mode: MODE,
    localOnly: LOCAL_ONLY,
    arms: armSummaries,
    cells: built.cells,
    complete: built.complete,
    latencyRecords: LATENCY_PATH,
    telemetryNote: 'per-decision telemetry (battle/SQLite attempt/seat/role/index/policy/model/source/HTTP attempts) is persisted in pilot-latency.jsonl; official aggregates use only each battle\'s completed attempt; HTTP dispatches are journaled before sending in dispatch-journal.jsonl (intent without outcome = unknown, retained in usage totals only)',
    dispatchJournal: built.dispatchJournal,
    disagreements: SEARCH_COMPARISON
      ? null
      : {
          count: disagreements.length,
          comparedDecisions,
          standardFailures,
          flashFailures,
          artifact: DISAGREEMENTS_PATH,
        },
  },
  missingCoverage: ['external competitive validation belongs to a later assignment (internal held-out opponents only)'],
};
writeFileSync(OUT_PATH, `${JSON.stringify(report, null, 2)}\n`);

console.log(
  SEARCH_COMPARISON
    ? `search comparison${LOCAL_ONLY ? ' (local-only)' : ''}: heuristic(${frozenIncumbent}) vs search-oneturn vs simulator-search${LOCAL_ONLY ? '' : ' vs standard Decider'}`
    : `pilot comparison: heuristic(${frozenIncumbent}) vs standard Decider vs Flash Decider`,
);
console.log(
  `development vs ${DEV_OPPONENT.policyId}@${DEV_OPPONENT.policyVersion}/${DEV_OPPONENT.teamId}: ` +
    `${devTable.map(entry => `${entry.baseline}=${entry.meanScore.toFixed(3)}`).join(' ')} -> incumbent ${frozenIncumbent}@${policyVersion(frozenIncumbent)}`,
);
for (const cell of cells) {
  console.log(
    `${cell.archetype} vs ${cell.opponent.policyId}/${cell.opponent.teamId} [${cell.armLabel}]: candidate ${cell.candidateMean.toFixed(3)} incumbent ${cell.incumbentMean.toFixed(3)} ` +
      `diff ${cell.diff.mean >= 0 ? '+' : ''}${cell.diff.mean.toFixed(3)} [${cell.diff.lower.toFixed(3)}, ${cell.diff.upper.toFixed(3)}] complete=${cell.complete}`,
  );
}
for (const arm of armSummaries) {
  console.log(
    `${arm.label} (${arm.policyId}${arm.model ? `, ${arm.model}` : ''}): matchScore=${arm.matchScore.toFixed(3)} ` +
      `diff=${arm.diff ? `${arm.diff.mean >= 0 ? '+' : ''}${arm.diff.mean.toFixed(3)} [${arm.diff.lower.toFixed(3)}, ${arm.diff.upper.toFixed(3)}]` : 'n/a'} ` +
      `median=${arm.latency.allPilot.medianMs}ms p95=${arm.latency.allPilot.p95Ms}ms apiMedian=${arm.latency.apiBacked.medianMs}ms apiP95=${arm.latency.apiBacked.p95Ms}ms decisions=${arm.latency.allPilot.decisions} ` +
      `deadlineMisses=${arm.deadlineMisses} fallbacks=${arm.fallbacks.total} fallbackRate=${(arm.fallbackRate * 100).toFixed(1)}% ` +
      `apiCallsOfficial=${arm.apiCallsOfficial} apiCallsTotal=${arm.apiCallsTotal} cacheHits=${arm.cacheHitsOfficial} promoted=${arm.promoted}`,
  );
}
if (SEARCH_COMPARISON) {
  for (const arm of armSummaries) {
    console.log(`${arm.label} decision sources: ${JSON.stringify(arm.decisionSources)}`);
  }
}
console.log(
  SEARCH_COMPARISON
    ? 'disagreement probe: skipped in search-comparison mode'
    : `disagreement probe: ${disagreements.length} differing positions of ${comparedDecisions} compared (standard failures=${standardFailures}, flash failures=${flashFailures}) -> ${DISAGREEMENTS_PATH}`,
);
console.log(`report ${OUT_PATH}`);

process.exitCode = allComplete ? 0 : 1;
