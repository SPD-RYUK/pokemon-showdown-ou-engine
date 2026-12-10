import type { PlayerId, Policy } from '../engine/types.js';
import { policyVersion } from '../policies/index.js';
import { buildPairedManifest, type TeamRef } from '../schedule/manifest.js';
import { runBatch } from '../schedule/runner.js';
import type { BattleRow, BatchSummary, ResultsStore } from '../storage/sqlite.js';
import { pairedInterval, type Interval } from './stats.js';

export interface BenchmarkSpec {
  schemaVersion: 1;
  benchmarkId: string;
  format: string;
  /** The frozen pilot under test. */
  pilotPolicyId: string;
  pilotVersion: string;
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
  opponentPolicyIds: string[];
  teams: Record<string, TeamRef>;
  pairsPerPairing: number;
  baseSeed: number;
  workers?: number;
  turnBudgetMs?: number;
  format?: string;
  createdAt?: string;
}): BenchmarkSpec {
  return {
    schemaVersion: 1,
    benchmarkId: options.benchmarkId,
    format: options.format ?? 'gen9ou',
    pilotPolicyId: options.pilotPolicyId,
    pilotVersion: policyVersion(options.pilotPolicyId),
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
  batchId: string;
  pairs: number;
  battles: number;
  pilotWins: number;
  pilotLosses: number;
  ties: number;
  /** Pilot battle score 0..1 with ties as half a win. */
  score: number;
  /** 95% interval for the paired mean difference (pilot score - 0.5 per pair). */
  diff: Interval;
  status: BatchSummary;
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
  promotion: { candidate: string; incumbent: string; lowerBound: number; promoted: boolean } | null;
}

function pilotSide(row: BattleRow, pilotId: string): PlayerId {
  if (row.p1.policyId === pilotId) return 'p1';
  if (row.p2.policyId === pilotId) return 'p2';
  throw new Error(`Battle ${row.id} does not include pilot ${pilotId}`);
}

/** Battle score for the pilot: win 1, tie 0.5, loss 0. */
export function pilotScore(row: BattleRow, pilotId: string): number {
  const winner = row.result?.winner ?? null;
  if (winner === 'tie') return 0.5;
  return winner === pilotSide(row, pilotId) ? 1 : 0;
}

/** One difference per seed pair: mean pilot score across both sides minus 0.5. */
function pairDifferences(rows: BattleRow[], pilotId: string): number[] {
  const bySeed = new Map<string, BattleRow[]>();
  for (const row of rows) {
    const key = row.seed.join(',');
    const group = bySeed.get(key) ?? [];
    group.push(row);
    bySeed.set(key, group);
  }
  const diffs: number[] = [];
  for (const group of bySeed.values()) {
    if (group.length !== 2) continue; // incomplete pair
    const mean = group.reduce((sum, row) => sum + pilotScore(row, pilotId), 0) / group.length;
    diffs.push(mean - 0.5);
  }
  return diffs;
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
 * Run a frozen benchmark: every archetype team against every held-out
 * opponent with paired seeds and swapped sides, then decide promotion.
 */
export async function runBenchmark(options: {
  store: ResultsStore;
  spec: BenchmarkSpec;
  teams: Record<string, TeamRef>;
}): Promise<BenchmarkReport> {
  const { store, spec } = options;
  const started = performance.now();

  if (policyVersion(spec.pilotPolicyId) !== spec.pilotVersion) {
    throw new Error(`Pilot ${spec.pilotPolicyId} drifted: spec has ${spec.pilotVersion}, code has ${policyVersion(spec.pilotPolicyId)}`);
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
    choose(observation, legalActions) {
      const t0 = performance.now();
      const action = policy.choose(observation, legalActions);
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
      if (opponent === spec.pilotPolicyId) throw new Error('Benchmark opponents must differ from the pilot');
      const batchId = `${spec.benchmarkId}__${archetype.id}__vs__${opponent}`;
      const manifest = buildPairedManifest({
        batchId,
        pairs: spec.pairsPerPairing,
        baseSeed: spec.baseSeed,
        workers: spec.workers,
        format: spec.format,
        createdAt: spec.createdAt,
        p1: { name: 'Pilot', team, policyId: spec.pilotPolicyId, policyVersion: spec.pilotVersion },
        p2: { name: 'Opponent', team, policyId: opponent, policyVersion: policyVersion(opponent) },
      });
      store.saveManifest(manifest);
      store.ensureBattles(manifest);
      await runBatch({ store, manifest, workers: spec.workers, wrapPolicy });

      const rows = store.completedBattles(batchId);
      const diffs = pairDifferences(rows, spec.pilotPolicyId);
      const scores = rows.map(row => pilotScore(row, spec.pilotPolicyId));
      pairings.push({
        archetype: archetype.id,
        opponentPolicyId: opponent,
        batchId,
        pairs: diffs.length,
        battles: rows.length,
        pilotWins: scores.filter(score => score === 1).length,
        pilotLosses: scores.filter(score => score === 0).length,
        ties: scores.filter(score => score === 0.5).length,
        score: scores.reduce((sum, score) => sum + score, 0) / Math.max(scores.length, 1),
        diff: pairedInterval(diffs),
        status: store.summary(batchId),
      });
    }
  }

  const group = <T>(key: (pairing: PairingResult) => string, rows: (pairing: PairingResult) => BattleRow[]) => {
    const groups = new Map<string, PairingResult[]>();
    for (const pairing of pairings) {
      const id = key(pairing);
      groups.set(id, [...(groups.get(id) ?? []), pairing]);
    }
    const out: Record<string, { battles: number; score: number; diff: Interval }> = {};
    for (const [id, members] of groups) {
      const diffs = members.flatMap(member => pairDifferences(rows(member), spec.pilotPolicyId));
      const battles = members.reduce((sum, member) => sum + member.battles, 0);
      const weighted = members.reduce((sum, member) => sum + member.score * member.battles, 0);
      out[id] = { battles, score: battles === 0 ? 0 : weighted / battles, diff: pairedInterval(diffs) };
    }
    return out;
  };

  const byArchetype = group(
    pairing => pairing.archetype,
    pairing => store.completedBattles(pairing.batchId),
  );
  const byOpponent = group(
    pairing => pairing.opponentPolicyId,
    pairing => store.completedBattles(pairing.batchId),
  );

  let promotion: BenchmarkReport['promotion'] = null;
  const opponents = Object.entries(byOpponent);
  if (opponents.length > 0) {
    // Toughest held-out opponent = lowest paired mean for the pilot.
    const [incumbent, record] = opponents.reduce((worst, entry) => (entry[1].diff.mean < worst[1].diff.mean ? entry : worst));
    promotion = {
      candidate: `${spec.pilotPolicyId}@${spec.pilotVersion}`,
      incumbent,
      lowerBound: record.diff.lower,
      promoted: record.diff.lower > 0,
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
