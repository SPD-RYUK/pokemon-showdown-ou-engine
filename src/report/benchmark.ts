import type { Policy } from '../engine/types.js';
import { policyVersion } from '../policies/index.js';
import { buildPairedManifest, type TeamRef } from '../schedule/manifest.js';
import { runBatch } from '../schedule/runner.js';
import type { BatchSummary, ResultsStore } from '../storage/sqlite.js';
import { compareArms, pilotScore, type ArmComparison } from './matching.js';
import { pairedInterval, type Interval } from './stats.js';

export { pilotScore };

export interface BenchmarkSpec {
  schemaVersion: 1;
  benchmarkId: string;
  format: string;
  /** The frozen candidate pilot under test. */
  pilotPolicyId: string;
  pilotVersion: string;
  /** The frozen incumbent pilot the candidate must beat. */
  incumbentPolicyId: string;
  incumbentVersion: string;
  /** Held-out opponent pilots. */
  opponentPolicyIds: string[];
  /** Team archetypes, each with the hash of the frozen team text. */
  archetypes: Array<{ id: string; teamHash: string }>;
  pairsPerPairing: number;
  baseSeed: number;
  workers: number;
  /** Declared per-turn decision budget; local runs are measured against it. */
  turnBudgetMs: number;
  frozen: true;
  createdAt: string;
}

export function buildBenchmarkSpec(options: {
  benchmarkId: string;
  pilotPolicyId: string;
  incumbentPolicyId?: string;
  opponentPolicyIds: string[];
  teams: Record<string, TeamRef>;
  pairsPerPairing: number;
  baseSeed: number;
  workers?: number;
  turnBudgetMs?: number;
  format?: string;
  createdAt?: string;
}): BenchmarkSpec {
  const incumbentPolicyId = options.incumbentPolicyId ?? 'greedy-damage';
  if (incumbentPolicyId === options.pilotPolicyId) {
    throw new Error('Benchmark incumbent must differ from the pilot');
  }
  return {
    schemaVersion: 1,
    benchmarkId: options.benchmarkId,
    format: options.format ?? 'gen9ou',
    pilotPolicyId: options.pilotPolicyId,
    pilotVersion: policyVersion(options.pilotPolicyId),
    incumbentPolicyId,
    incumbentVersion: policyVersion(incumbentPolicyId),
    opponentPolicyIds: [...options.opponentPolicyIds],
    archetypes: Object.values(options.teams).map(team => ({ id: team.id, teamHash: team.hash })),
    pairsPerPairing: options.pairsPerPairing,
    baseSeed: options.baseSeed,
    workers: options.workers ?? 2,
    turnBudgetMs: options.turnBudgetMs ?? 5000,
    frozen: true,
    createdAt: options.createdAt ?? new Date().toISOString(),
  };
}

export interface PairingResult {
  archetype: string;
  opponentPolicyId: string;
  candidateBatchId: string;
  incumbentBatchId: string;
  pairs: number;
  battles: number;
  incumbentBattles: number;
  pilotWins: number;
  pilotLosses: number;
  ties: number;
  /** Candidate battle score 0..1 with ties as half a win. */
  score: number;
  candidateScore: number;
  incumbentScore: number;
  /** 95% interval for the per-pair candidate-minus-incumbent score difference. */
  diff: Interval;
  complete: boolean;
  audit: ArmComparison;
  status: BatchSummary;
  incumbentStatus: BatchSummary;
}

export interface LatencyRecord {
  samples: number;
  meanMs: number;
  p95Ms: number;
  maxMs: number;
  overBudget: number;
}

export interface BenchmarkReport {
  spec: BenchmarkSpec;
  generatedAt: string;
  elapsedMs: number;
  pairings: PairingResult[];
  byArchetype: Record<string, { battles: number; score: number; diff: Interval }>;
  byOpponent: Record<string, { battles: number; score: number; diff: Interval }>;
  latency: Record<string, LatencyRecord>;
  missingCoverage: string[];
  promotion: {
    candidate: string;
    incumbent: string;
    lowerBound: number;
    promoted: boolean;
    complete: boolean;
    pairs: number;
  } | null;
}

const UNBOUNDED: Interval = { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

function intervalOrUnbounded(diffs: number[]): Interval {
  return diffs.length > 0 ? pairedInterval(diffs) : UNBOUNDED;
}

function latencySummary(samples: number[], budgetMs: number): LatencyRecord {
  const sorted = [...samples].sort((a, b) => a - b);
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? 0;
  return {
    samples: sorted.length,
    meanMs: sorted.reduce((sum, value) => sum + value, 0) / Math.max(sorted.length, 1),
    p95Ms: at(0.95),
    maxMs: sorted[sorted.length - 1] ?? 0,
    overBudget: sorted.filter(value => value > budgetMs).length,
  };
}

/**
 * Run a frozen benchmark: candidate and incumbent pilots each face every
 * held-out opponent on the same frozen schedule (shared experiment identity,
 * simulator seeds and side assignments). Promotion requires every pairing to
 * match exactly across arms and the pooled paired 95% lower bound above zero.
 */
export async function runBenchmark(options: {
  store: ResultsStore;
  spec: BenchmarkSpec;
  teams: Record<string, TeamRef>;
}): Promise<BenchmarkReport> {
  const { store, spec } = options;
  const started = performance.now();
  const incumbentPolicyId = spec.incumbentPolicyId ?? 'greedy-damage';
  const incumbentVersion = spec.incumbentVersion ?? policyVersion(incumbentPolicyId);

  if (policyVersion(spec.pilotPolicyId) !== spec.pilotVersion) {
    throw new Error(`Pilot ${spec.pilotPolicyId} drifted: spec has ${spec.pilotVersion}, code has ${policyVersion(spec.pilotPolicyId)}`);
  }
  if (policyVersion(incumbentPolicyId) !== incumbentVersion) {
    throw new Error(`Incumbent ${incumbentPolicyId} drifted: spec has ${incumbentVersion}, code has ${policyVersion(incumbentPolicyId)}`);
  }
  for (const archetype of spec.archetypes) {
    const team = options.teams[archetype.id];
    if (!team) throw new Error(`Benchmark team ${archetype.id} was not supplied`);
    if (team.hash !== archetype.teamHash) throw new Error(`Team ${archetype.id} changed since the spec was frozen`);
  }

  const latencySamples = new Map<string, number[]>();
  const wrapPolicy = (policy: Policy): Policy => ({
    id: policy.id,
    version: policy.version,
    async choose(observation, legalActions) {
      const t0 = performance.now();
      const action = await policy.choose(observation, legalActions);
      const elapsed = performance.now() - t0;
      const samples = latencySamples.get(policy.id) ?? [];
      samples.push(elapsed);
      latencySamples.set(policy.id, samples);
      return action;
    },
  });

  const pairings: PairingResult[] = [];

  for (const archetype of spec.archetypes) {
    const team = options.teams[archetype.id]!;
    for (const opponent of spec.opponentPolicyIds) {
      if (opponent === spec.pilotPolicyId || opponent === incumbentPolicyId) {
        throw new Error('Benchmark opponents must differ from both pilot arms');
      }
      const experimentId = `${spec.benchmarkId}:${archetype.id}:vs:${opponent}`;
      const runArm = async (policyId: string, policyVersionText: string, suffix: string) => {
        const batchId = `${spec.benchmarkId}__${archetype.id}__vs__${opponent}__${suffix}`;
        const manifest = buildPairedManifest({
          batchId,
          experimentId,
          pairs: spec.pairsPerPairing,
          baseSeed: spec.baseSeed,
          workers: spec.workers,
          format: spec.format,
          createdAt: spec.createdAt,
          p1: { name: 'Pilot', team, policyId, policyVersion: policyVersionText },
          p2: { name: 'Opponent', team, policyId: opponent, policyVersion: policyVersion(opponent) },
        });
        store.saveManifest(manifest);
        store.ensureBattles(manifest);
        await runBatch({ store, manifest, workers: spec.workers, wrapPolicy });
        return { batchId, manifest };
      };

      const candidateArm = await runArm(spec.pilotPolicyId, spec.pilotVersion, 'cand');
      const incumbentArm = await runArm(incumbentPolicyId, incumbentVersion, 'inc');
      const candidateBatchId = candidateArm.batchId;
      const incumbentBatchId = incumbentArm.batchId;
      const candidateRows = store.allBattles(candidateBatchId);
      const incumbentRows = store.allBattles(incumbentBatchId);
      const audit = compareArms(candidateRows, incumbentRows, {
        candidateManifest: candidateArm.manifest,
        incumbentManifest: incumbentArm.manifest,
        pilotPolicyId: incumbentPolicyId,
        candidatePolicyId: spec.pilotPolicyId,
      });
      const candidateCompleted = candidateRows.filter(row => row.status === 'completed' && row.result);
      const scores = candidateCompleted.map(row => pilotScore(row, spec.pilotPolicyId));
      const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / Math.max(values.length, 1);
      const candidateScore = audit.pairs.length ? mean(audit.pairs.map(pair => pair.candidateScore)) : mean(scores);
      const incumbentScore = audit.pairs.length
        ? mean(audit.pairs.map(pair => pair.incumbentScore))
        : mean(incumbentRows.filter(row => row.status === 'completed' && row.result).map(row => pilotScore(row, incumbentPolicyId)));
      pairings.push({
        archetype: archetype.id,
        opponentPolicyId: opponent,
        candidateBatchId,
        incumbentBatchId,
        pairs: audit.pairs.length,
        battles: candidateRows.length,
        incumbentBattles: incumbentRows.length,
        pilotWins: scores.filter(score => score === 1).length,
        pilotLosses: scores.filter(score => score === 0).length,
        ties: scores.filter(score => score === 0.5).length,
        score: mean(scores),
        candidateScore,
        incumbentScore,
        diff: intervalOrUnbounded(audit.diffs),
        complete: audit.complete,
        audit,
        status: store.summary(candidateBatchId),
        incumbentStatus: store.summary(incumbentBatchId),
      });
    }
  }

  const group = (key: (pairing: PairingResult) => string) => {
    const groups = new Map<string, PairingResult[]>();
    for (const pairing of pairings) {
      const id = key(pairing);
      groups.set(id, [...(groups.get(id) ?? []), pairing]);
    }
    const out: Record<string, { battles: number; score: number; diff: Interval }> = {};
    for (const [id, members] of groups) {
      const diffs = members.flatMap(member => member.audit.diffs);
      const battles = members.reduce((sum, member) => sum + member.battles, 0);
      const weighted = members.reduce((sum, member) => sum + member.candidateScore * member.battles, 0);
      out[id] = { battles, score: battles === 0 ? 0 : weighted / battles, diff: intervalOrUnbounded(diffs) };
    }
    return out;
  };

  const byArchetype = group(pairing => pairing.archetype);
  const byOpponent = group(pairing => pairing.opponentPolicyId);

  let promotion: BenchmarkReport['promotion'] = null;
  if (pairings.length > 0) {
    const allDiffs = pairings.flatMap(pairing => pairing.audit.diffs);
    const overall = intervalOrUnbounded(allDiffs);
    const complete = pairings.every(pairing => pairing.complete);
    promotion = {
      candidate: `${spec.pilotPolicyId}@${spec.pilotVersion}`,
      incumbent: `${incumbentPolicyId}@${incumbentVersion}`,
      lowerBound: overall.lower,
      promoted: complete && overall.lower > 0,
      complete,
      pairs: allDiffs.length,
    };
  }

  return {
    spec,
    generatedAt: new Date().toISOString(),
    elapsedMs: performance.now() - started,
    pairings,
    byArchetype,
    byOpponent,
    latency: Object.fromEntries(
      [...latencySamples.entries()].map(([id, samples]) => [id, latencySummary(samples, spec.turnBudgetMs)]),
    ),
    missingCoverage: [
      'independent opponent (external bot or PPLX) not available in this run',
      'experienced-player challenge series not run',
      'per-turn deadline is recorded and measured, not enforced, in local simulation',
    ],
    promotion,
  };
}
