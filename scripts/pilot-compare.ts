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
 * Usage: npm run pilot-compare [-- --deadline-ms 5000]
 * (POKESHOW_DB_PATH selects the database; OPENROUTER_API_KEY comes from .env)
 */
import { dirname, join } from 'node:path';
import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { runBattle } from '../src/engine/battle.js';
import { validateTeamText } from '../src/engine/validate.js';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Policy } from '../src/engine/types.js';
import { policyVersion } from '../src/policies/index.js';
import { withDeadline } from '../src/policies/deadline.js';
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
  options: { 'deadline-ms': { type: 'string', default: '5000' } },
});
const DEADLINE_MS = Number(cliValues['deadline-ms']);
if (!Number.isFinite(DEADLINE_MS) || DEADLINE_MS <= 0) {
  console.error('--deadline-ms must be a positive number');
  process.exit(2);
}

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const OUT_PATH = join(dirname(DB_PATH), 'pilot-compare.json');
const DISAGREEMENTS_PATH = join(dirname(DB_PATH), 'pilot-disagreements.json');
const LATENCY_PATH = join(dirname(DB_PATH), 'pilot-latency.jsonl');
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

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

function latencySummary(latencies: number[]) {
  const sorted = [...latencies].sort((a, b) => a - b);
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? 0;
  const median = sorted.length === 0 ? 0 : sorted[Math.floor(sorted.length / 2)]!;
  return {
    decisions: sorted.length,
    medianMs: Math.round(median * 100) / 100,
    p95Ms: Math.round(at(0.95) * 100) / 100,
    maxMs: Math.round((sorted[sorted.length - 1] ?? 0) * 100) / 100,
  };
}

interface ArmCollector {
  latencies: number[];
  decisions: number;
  deadlineMisses: number;
  deadlineFallbacks: number;
  /** Fallbacks from deadline wrapper OR the policy's own internal fallback (persisted per decision). */
  persistedFallbacks: number;
  pplxPolicies: PplxPolicy[];
}

/** Load previously persisted per-decision records so a resumed run keeps complete latency/fallback stats. */
const newCollector = (label: string): ArmCollector => {
  const collector: ArmCollector = { latencies: [], decisions: 0, deadlineMisses: 0, deadlineFallbacks: 0, persistedFallbacks: 0, pplxPolicies: [] };
  if (existsSync(LATENCY_PATH)) {
    for (const line of readFileSync(LATENCY_PATH, 'utf8').split('\n')) {
      if (!line.trim()) continue;
      try {
        const record = JSON.parse(line) as { arm: string; latencyMs: number; timedOut: boolean; deadlineFallbackUsed: boolean; fallbackUsed: boolean };
        if (record.arm !== label) continue;
        collector.decisions++;
        collector.latencies.push(record.latencyMs);
        if (record.timedOut) collector.deadlineMisses++;
        if (record.deadlineFallbackUsed) collector.deadlineFallbacks++;
        if (record.fallbackUsed) collector.persistedFallbacks++;
      } catch {
        // skip malformed line
      }
    }
  }
  return collector;
};

async function runArm(options: {
  batchId: string;
  experimentId: string;
  pairs: number;
  baseSeed: number;
  pilotPolicyId: string;
  pilotTeam: TeamRef;
  opponent: OpponentDescriptor;
  collector?: ArmCollector;
  collectorLabel?: string;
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
    wrapPolicy: options.collector
      ? (policy: Policy) => {
          const collector = options.collector!;
          if (policy instanceof PplxPolicy) collector.pplxPolicies.push(policy);
          return withDeadline(policy, {
            deadlineMs: DEADLINE_MS,
            fallback: positionalHeuristic.create(987654321),
            onDecision: record => {
              const internalFallback = policy instanceof PplxPolicy && policy.lastSource === 'fallback';
              const fallbackUsed = record.fallbackUsed || internalFallback;
              collector.decisions++;
              collector.latencies.push(record.latencyMs);
              if (record.timedOut) collector.deadlineMisses++;
              if (record.fallbackUsed) collector.deadlineFallbacks++;
              if (fallbackUsed) collector.persistedFallbacks++;
              appendFileSync(
                LATENCY_PATH,
                `${JSON.stringify({
                  arm: options.collectorLabel ?? 'unknown',
                  latencyMs: record.latencyMs,
                  timedOut: record.timedOut,
                  deadlineFallbackUsed: record.fallbackUsed,
                  fallbackUsed,
                })}\n`,
              );
            },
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
      final: { opponents: FINAL_OPPONENTS, deadlineMs: DEADLINE_MS },
    }, null, 2)}\n`,
  );
  console.error(`development selection FAILED (incomplete coverage): ${JSON.stringify(devTable)}`);
  store.close();
  process.exit(1);
}

// --- Finals: heuristic incumbent vs standard Decider vs Flash, one frozen schedule ---
interface ArmDef {
  label: 'heuristic' | 'standard' | 'flash';
  policyId: string;
  model: string | null;
}
const ARMS: ArmDef[] = [
  { label: 'heuristic', policyId: frozenIncumbent, model: null },
  { label: 'standard', policyId: 'pplx-decider', model: PPLX_MODEL },
  { label: 'flash', policyId: 'pplx-decider-flash', model: PPLX_FLASH_MODEL },
];
const collectors: Record<string, ArmCollector> = Object.fromEntries(ARMS.map(arm => [arm.label, newCollector(arm.label)]));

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
          collector: collectors[arm.label],
          collectorLabel: arm.label,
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

const armSummaries = ARMS.map(arm => {
  const collector = collectors[arm.label]!;
  const internalFallbacks = Math.max(0, collector.persistedFallbacks - collector.deadlineFallbacks);
  const apiCalls = collector.pplxPolicies.reduce((sum, policy) => sum + policy.stats.calls, 0);
  const cacheHits = collector.pplxPolicies.reduce((sum, policy) => sum + policy.stats.cacheHits, 0);
  const totalFallbacks = collector.persistedFallbacks;
  const armCells = cells.filter(cell => cell.armLabel === arm.label);
  if (arm.label === 'heuristic') {
    return {
      label: arm.label,
      policyId: arm.policyId,
      policyVersion: policyVersion(arm.policyId),
      model: arm.model,
      matchScore: mean(cells.filter(cell => cell.armLabel === 'standard').map(cell => cell.incumbentMean)),
      incumbentScore: mean(cells.filter(cell => cell.armLabel === 'standard').map(cell => cell.incumbentMean)),
      diff: null as Interval | null,
      promoted: false,
      complete: allComplete,
      latency: latencySummary(collector.latencies),
      deadlineMs: DEADLINE_MS,
      deadlineMisses: collector.deadlineMisses,
      fallbacks: { deadline: collector.deadlineFallbacks, api: internalFallbacks, total: totalFallbacks },
      fallbackRate: collector.decisions === 0 ? 0 : totalFallbacks / collector.decisions,
      apiCalls,
      cacheHits,
    };
  }
  return {
    label: arm.label,
    policyId: arm.policyId,
    policyVersion: policyVersion(arm.policyId),
    model: arm.model,
    matchScore: mean(armCells.map(cell => cell.candidateMean)),
    incumbentScore: mean(armCells.map(cell => cell.incumbentMean)),
    diff: unbounded([]), // recomputed exactly from stored rows below
    promoted: false,
    complete: armCells.every(cell => cell.complete),
    latency: latencySummary(collector.latencies),
    deadlineMs: DEADLINE_MS,
    deadlineMisses: collector.deadlineMisses,
    fallbacks: { deadline: collector.deadlineFallbacks, api: internalFallbacks, total: totalFallbacks },
    fallbackRate: collector.decisions === 0 ? 0 : totalFallbacks / collector.decisions,
    apiCalls,
    cacheHits,
  };
});

store.close();

// --- Exact pooled intervals recomputed from stored rows + manifests ---
{
  const reopened = new ResultsStore(DB_PATH);
  for (const summary of armSummaries) {
    if (summary.label === 'heuristic') continue;
    const armCells = cells.filter(cell => cell.armLabel === summary.label);
    const diffs: number[] = [];
    let complete = true;
    for (const cell of armCells) {
      const comparison = compareArms(reopened.allBattles(cell.candidateBatchId), reopened.allBattles(cell.incumbentBatchId), {
        candidateManifest: reopened.getManifest(cell.candidateBatchId)!,
        incumbentManifest: reopened.getManifest(cell.incumbentBatchId)!,
        pilotPolicyId: frozenIncumbent,
        candidatePolicyId: summary.policyId,
      });
      diffs.push(...comparison.diffs);
      if (!comparison.complete) complete = false;
    }
    summary.diff = unbounded(diffs);
    summary.complete = complete;
    summary.promoted = complete && summary.diff.lower > 0;
  }
  reopened.close();
}

const overallComplete = armSummaries.filter(arm => arm.label !== 'heuristic').every(arm => arm.complete);
if (!overallComplete) allComplete = false;

// --- Disagreement probe: standard vs Flash on identical positions ---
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

{
  const standardClient = new PplxDeciderClient({ apiKey: API_KEY, model: PPLX_MODEL, timeoutMs: DEADLINE_MS });
  const flashClient = new PplxDeciderClient({ apiKey: API_KEY, model: PPLX_FLASH_MODEL, timeoutMs: DEADLINE_MS });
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
    arms: armSummaries,
    cells,
    complete: allComplete,
    latencyRecords: LATENCY_PATH,
    telemetryNote: 'latency/deadline/fallback counts are persisted per decision in pilot-latency.jsonl and survive resumes; apiCalls/cacheHits cover live policy instances in the reporting process',
    disagreements: {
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

console.log(`pilot comparison: heuristic(${frozenIncumbent}) vs standard Decider vs Flash Decider`);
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
      `median=${arm.latency.medianMs}ms p95=${arm.latency.p95Ms}ms max=${arm.latency.maxMs}ms decisions=${arm.latency.decisions} ` +
      `deadlineMisses=${arm.deadlineMisses} fallbacks=${arm.fallbacks.total} fallbackRate=${(arm.fallbackRate * 100).toFixed(1)}% ` +
      `apiCalls=${arm.apiCalls} cacheHits=${arm.cacheHits} promoted=${arm.promoted}`,
  );
}
console.log(
  `disagreement probe: ${disagreements.length} differing positions of ${comparedDecisions} compared (standard failures=${standardFailures}, flash failures=${flashFailures}) -> ${DISAGREEMENTS_PATH}`,
);
console.log(`report ${OUT_PATH}`);

process.exitCode = allComplete ? 0 : 1;
