/**
 * 9C.1 Gen3 matched paired neural screening: two trained checkpoints
 * (`--a`, `--b`) against the frozen `simulator-search` incumbent and raw
 * MCTS, on identical seeds. Supervisor runs this after GPU training
 * produces both ONNX checkpoints; do not run blind.
 *
 * Usage:
 *   npx tsx scripts/gen3-eval.ts --a /path/A/model.onnx --b /path/B/model.onnx \
 *     [--out data/runs/gen3-eval.json] [--pairs 2] [--seed <fresh-seed>] \
 *     [--deadline-ms 5000]
 *
 * Design (frozen here, before any battle; reuses `scripts/neural-eval.ts`):
 * - Schedule: `buildNeuralEvalSchedule` from neural-eval (4 cells:
 *   offense/balance pilots vs held-out greedy-damage balance/stall.
 *   Default 2 side-swapped pairs per cell => 16 slots, 64 battles total).
 *   The same slot object carries the same simulator seed, pilot policy
 *   seed and opponent policy seed into every arm, so arm differences are
 *   paired, not schedule noise. A pair score is the pilot's mean score
 *   over its two orientations (ties = 0.5).
 * - Arms: `gen3-a` / `gen3-b` (teacher-guided MCTS via
 *   `loadOnnxPredictor` + `createTeacherMctsPolicy`, one counted predictor
 *   per checkpoint, SHA-256 of each file recorded), `raw-mcts` (same MCTS,
 *   no neural) and `simulator-search` (frozen incumbent factory).
 * - Every pilot decision runs under one enforced `withDeadline`
 *   (positional fallback, as in neural-eval); latency, deadline misses
 *   and fallbacks are reported per arm (`summarizeLatencies` reused).
 * - Comparisons pool per-pair diffs for each candidate x incumbent
 *   (4 comparisons) with the shared paired 95% interval
 *   (`src/report/stats.ts`). This is screening only: `promoted` is always
 *   false and `promotion` is `none`, whatever the interval says. The
 *   supervisor decides promotion separately.
 * - Failures and no-winner battles are reported separately from losses
 *   and make their (pair, arm) incomplete, excluded from comparisons.
 *
 * No network, no credentials, no deployment, no shared-doc edits. Teams
 * are validated with the pinned Gen 9 OU validator before scheduling.
 * Writes one JSON report to `--out` and prints its summary; exit 1 when
 * any battle failed, else 0.
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import { deriveSeed } from '../src/engine/prng.js';
import type { PlayerId, Policy, Winner } from '../src/engine/types.js';
import { validateTeamFile, type Team } from '../src/engine/validate.js';
import { POLICY_FACTORIES } from '../src/policies/index.js';
import { createMcts } from '../src/policies/mcts.js';
import {
  createTeacherMctsPolicy,
  loadOnnxPredictor,
  type NeuralPredictor,
} from '../src/policies/neural-policy.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { withDeadline, type DeadlineRecord } from '../src/policies/deadline.js';
import { pairedInterval } from '../src/report/stats.js';
import {
  NEURAL_EVAL_DEADLINE_MS,
  NEURAL_EVAL_PAIRS,
  NEURAL_EVAL_SEED,
  buildNeuralEvalSchedule,
  summarizeLatencies,
  type LatencySummary,
  type NeuralEvalSlot,
} from './neural-eval.js';

export { summarizeLatencies };
export type { LatencySummary };

export const GEN3_EVAL_ARMS = ['gen3-a', 'gen3-b', 'raw-mcts', 'simulator-search'] as const;
export type Gen3EvalArm = (typeof GEN3_EVAL_ARMS)[number];

export const GEN3_CANDIDATE_ARMS = ['gen3-a', 'gen3-b'] as const;
export type Gen3CandidateArm = (typeof GEN3_CANDIDATE_ARMS)[number];

export const GEN3_INCUMBENT_ARMS = ['raw-mcts', 'simulator-search'] as const;
export type Gen3IncumbentArm = (typeof GEN3_INCUMBENT_ARMS)[number];

const TEAM_FILES: Record<string, string> = {
  offense: 'data/teams/curated/offense.txt',
  balance: 'data/teams/curated/balance.txt',
  stall: 'data/teams/curated/stall.txt',
};

export interface Gen3EvalConfig {
  a: string;
  b: string;
  out: string;
  seed: number;
  pairs: number;
  deadlineMs: number;
}

export function parseGen3EvalArgs(argv: readonly string[]): Gen3EvalConfig {
  const cfg: Gen3EvalConfig = {
    a: '',
    b: '',
    out: 'data/runs/gen3-eval.json',
    seed: NEURAL_EVAL_SEED,
    pairs: NEURAL_EVAL_PAIRS,
    deadlineMs: NEURAL_EVAL_DEADLINE_MS,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    const value = (): string => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`${arg} needs a value`);
      return v;
    };
    switch (arg) {
      case '--a':
        cfg.a = value();
        break;
      case '--b':
        cfg.b = value();
        break;
      case '--out':
        cfg.out = value();
        break;
      case '--seed': {
        const raw = value();
        const n = Number(raw);
        if (!Number.isInteger(n)) throw new Error(`--seed must be an integer, got "${raw}"`);
        cfg.seed = n;
        break;
      }
      case '--pairs': {
        const raw = value();
        const n = Number(raw);
        if (!Number.isInteger(n) || n <= 0) throw new Error(`--pairs must be a positive integer, got "${raw}"`);
        cfg.pairs = n;
        break;
      }
      case '--deadline-ms': {
        const raw = value();
        const n = Number(raw);
        if (!Number.isFinite(n) || n <= 0) throw new Error(`--deadline-ms must be a positive number, got "${raw}"`);
        cfg.deadlineMs = n;
        break;
      }
      case '--help':
      case '-h':
        throw new Error(
          'Usage: gen3-eval.ts --a <model-a.onnx> --b <model-b.onnx> [--out <report.json>] [--pairs N] [--seed N] [--deadline-ms N]',
        );
      default:
        throw new Error(`Unknown argument "${arg}"`);
    }
  }
  if (!cfg.a) throw new Error('--a <model.onnx> is required (Gen3 checkpoint A)');
  if (!cfg.b) throw new Error('--b <model.onnx> is required (Gen3 checkpoint B)');
  if (resolve(cfg.a) === resolve(cfg.b)) {
    throw new Error('--a and --b must be distinct checkpoint paths (got the same path twice)');
  }
  return cfg;
}

export interface Gen3BattlePlanEntry {
  battleId: string;
  arm: Gen3EvalArm;
  slot: NeuralEvalSlot;
}

/**
 * Matched battle plan over the reused neural-eval schedule: arm-major
 * order, and every arm reuses the identical slot (simulator, pilot and
 * opponent seeds) for a given slotId.
 */
export function buildGen3BattlePlan(input: { seed: number; pairs: number }): Gen3BattlePlanEntry[] {
  const schedule = buildNeuralEvalSchedule(input);
  const plan: Gen3BattlePlanEntry[] = [];
  for (const arm of GEN3_EVAL_ARMS) {
    for (const slot of schedule) {
      plan.push({ battleId: `gen3-eval-${input.seed}-${arm}-${slot.slotId}`, arm, slot });
    }
  }
  return plan;
}

export interface Gen3EvalBattleRecord {
  battleId: string;
  arm: string;
  cellId: string;
  pairIndex: number;
  orientation: number;
  pilotSide: PlayerId;
  status: 'completed' | 'failed' | 'no-winner';
  /** Pilot score for this orientation: win 1 / tie 0.5 / loss 0; null unless completed. */
  pilotScore: number | null;
  turns: number;
}

export interface Gen3EvalComparison {
  candidate: Gen3CandidateArm;
  incumbent: Gen3IncumbentArm;
  n: number;
  diffs: number[];
  mean: number | null;
  lower: number | null;
  upper: number | null;
  /** Screening only: this script never promotes a checkpoint. */
  screening: true;
  promoted: false;
}

export interface Gen3EvalPairScore {
  key: string;
  cellId: string;
  pairIndex: number;
  scores: Partial<Record<Gen3EvalArm, number>>;
}

export interface Gen3EvalSummary {
  pairs: Gen3EvalPairScore[];
  incompletePairs: Array<{ key: string; arm: Gen3EvalArm }>;
  comparisons: Record<string, Gen3EvalComparison>;
}

const pairKey = (cellId: string, pairIndex: number): string => `${cellId}#p${pairIndex}`;

/**
 * Pool per-pair arm scores (mean over both orientations) and compare each
 * Gen3 candidate against each incumbent. Generalized from
 * `summarizeComparisons` in neural-eval (which is hard-coded to a single
 * teacher arm): a (pair, arm) with any missing, failed, null or duplicated
 * orientation is incomplete and excluded from that arm's comparisons.
 * `promoted` stays false and `screening` true on every comparison.
 */
export function summarizeGen3Comparisons(
  records: readonly Gen3EvalBattleRecord[],
): Gen3EvalSummary {
  const byPairArm = new Map<string, Gen3EvalBattleRecord[]>();
  for (const record of records) {
    const key = `${pairKey(record.cellId, record.pairIndex)}:${record.arm}`;
    byPairArm.set(key, [...(byPairArm.get(key) ?? []), record]);
  }
  const incompletePairs: Gen3EvalSummary['incompletePairs'] = [];
  const pairsByKey = new Map<string, Gen3EvalPairScore>();
  for (const [key, group] of [...byPairArm.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
    const arm = group[0]!.arm as Gen3EvalArm;
    const complete =
      group.length === 2 &&
      group.every(r => r.status === 'completed' && r.pilotScore !== null) &&
      new Set(group.map(r => r.orientation)).size === 2;
    const pkey = pairKey(group[0]!.cellId, group[0]!.pairIndex);
    if (!complete) {
      incompletePairs.push({ key: pkey, arm });
      continue;
    }
    const score = group.reduce((sum, r) => sum + r.pilotScore!, 0) / 2;
    const pair = pairsByKey.get(pkey) ?? {
      key: pkey,
      cellId: group[0]!.cellId,
      pairIndex: group[0]!.pairIndex,
      scores: {},
    };
    pair.scores[arm] = score;
    pairsByKey.set(pkey, pair);
  }
  const pairs = [...pairsByKey.values()].sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  const comparisons: Gen3EvalSummary['comparisons'] = {};
  for (const candidate of GEN3_CANDIDATE_ARMS) {
    for (const incumbent of GEN3_INCUMBENT_ARMS) {
      const diffs = pairs
        .filter(p => p.scores[candidate] !== undefined && p.scores[incumbent] !== undefined)
        .map(p => p.scores[candidate]! - p.scores[incumbent]!);
      const name = `${candidate}-vs-${incumbent}`;
      if (diffs.length === 0) {
        comparisons[name] = {
          candidate, incumbent, n: 0, diffs, mean: null, lower: null, upper: null,
          screening: true, promoted: false,
        };
      } else {
        const interval = pairedInterval(diffs);
        comparisons[name] = {
          candidate,
          incumbent,
          n: interval.n,
          diffs,
          mean: interval.mean,
          lower: Number.isFinite(interval.lower) ? interval.lower : null,
          upper: Number.isFinite(interval.upper) ? interval.upper : null,
          screening: true,
          promoted: false,
        };
      }
    }
  }
  return { pairs, incompletePairs, comparisons };
}

function loadTeam(label: string): Team {
  const file = TEAM_FILES[label]!;
  const validation = validateTeamFile(file);
  if (!validation.legal) throw new Error(`Illegal team ${label} (${file}):\n${validation.problems.join('\n')}`);
  return validation.team;
}

function pilotScoreFor(winner: Winner, pilotSide: PlayerId): number {
  if (winner === 'tie') return 0.5;
  return winner === pilotSide ? 1 : 0;
}

async function loadCountedPredictor(
  modelPath: string,
  stats: { calls: number; errors: number },
): Promise<NeuralPredictor> {
  const basePredictor: NeuralPredictor = await loadOnnxPredictor(modelPath);
  return async input => {
    stats.calls++;
    try {
      return await basePredictor(input);
    } catch (error) {
      stats.errors++;
      throw error;
    }
  };
}

export async function main(argv: readonly string[] = process.argv.slice(2)): Promise<number> {
  const cfg = parseGen3EvalArgs(argv);
  const plan = buildGen3BattlePlan({ seed: cfg.seed, pairs: cfg.pairs });
  const teams: Record<string, Team> = {
    offense: loadTeam('offense'),
    balance: loadTeam('balance'),
    stall: loadTeam('stall'),
  };
  const aSha256 = createHash('sha256').update(readFileSync(cfg.a)).digest('hex');
  const bSha256 = createHash('sha256').update(readFileSync(cfg.b)).digest('hex');

  const predictorStats: Record<Gen3CandidateArm, { calls: number; errors: number }> = {
    'gen3-a': { calls: 0, errors: 0 },
    'gen3-b': { calls: 0, errors: 0 },
  };
  const countedPredictors: Record<Gen3CandidateArm, NeuralPredictor> = {
    'gen3-a': await loadCountedPredictor(cfg.a, predictorStats['gen3-a']),
    'gen3-b': await loadCountedPredictor(cfg.b, predictorStats['gen3-b']),
  };

  const armFactories: Record<Gen3EvalArm, (seed: number) => Policy> = {
    'gen3-a': seed => createTeacherMctsPolicy(seed, countedPredictors['gen3-a']),
    'gen3-b': seed => createTeacherMctsPolicy(seed, countedPredictors['gen3-b']),
    'raw-mcts': seed => createMcts(seed),
    'simulator-search': seed => POLICY_FACTORIES['simulator-search']!.create(seed),
  };

  const startedAt = Date.now();
  const records: Gen3EvalBattleRecord[] = [];
  const failures: Array<{ battleId: string; arm: Gen3EvalArm; slotId: string; error: string }> = [];
  const deadlineRecords: Record<Gen3EvalArm, DeadlineRecord[]> = {
    'gen3-a': [],
    'gen3-b': [],
    'raw-mcts': [],
    'simulator-search': [],
  };

  for (const entry of plan) {
    const { arm, slot, battleId } = entry;
    const pilotTeam = teams[slot.pilotTeamLabel]!;
    const opponentTeam = teams[slot.opponentTeamLabel]!;
    const opponent = POLICY_FACTORIES[slot.opponentPolicyId]!.create(slot.opponentPolicySeed);
    const pilotInner = armFactories[arm](slot.pilotPolicySeed);
    const pilot = withDeadline(pilotInner, {
      deadlineMs: cfg.deadlineMs,
      fallback: positionalHeuristic.create(deriveSeed(cfg.seed, slot.slotId, 'fallback')),
      onDecision: record => deadlineRecords[arm].push(record),
    });
    const seats: Record<PlayerId, { name: string; team: Team; policy: Policy }> = {
      p1: { name: 'Alpha', team: pilotTeam, policy: pilot },
      p2: { name: 'Bravo', team: opponentTeam, policy: opponent },
    };
    if (slot.pilotSide === 'p2') {
      seats.p1 = { name: 'Alpha', team: opponentTeam, policy: opponent };
      seats.p2 = { name: 'Bravo', team: pilotTeam, policy: pilot };
    }
    const base = {
      battleId,
      arm,
      cellId: slot.cellId,
      pairIndex: slot.pairIndex,
      orientation: slot.orientation,
      pilotSide: slot.pilotSide,
    };
    try {
      const result = await runBattle({
        id: battleId,
        format: 'gen9ou',
        seed: slot.simSeed,
        p1: seats.p1,
        p2: seats.p2,
      });
      if (result.winner === null) {
        records.push({ ...base, status: 'no-winner', pilotScore: null, turns: result.turns });
      } else {
        records.push({
          ...base,
          status: 'completed',
          pilotScore: pilotScoreFor(result.winner, slot.pilotSide),
          turns: result.turns,
        });
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      failures.push({ battleId, arm, slotId: slot.slotId, error: message });
      records.push({ ...base, status: 'failed', pilotScore: null, turns: 0 });
    }
  }

  const summary = summarizeGen3Comparisons(records);
  const latency = {} as Record<Gen3EvalArm, LatencySummary>;
  for (const arm of GEN3_EVAL_ARMS) {
    latency[arm] = summarizeLatencies(deadlineRecords[arm]);
  }
  const predictors = {
    'gen3-a': { path: cfg.a, sha256: aSha256, ...predictorStats['gen3-a'] },
    'gen3-b': { path: cfg.b, sha256: bSha256, ...predictorStats['gen3-b'] },
  };
  const report = {
    config: {
      ...cfg,
      aSha256,
      bSha256,
      arms: [...GEN3_EVAL_ARMS],
      candidates: [...GEN3_CANDIDATE_ARMS],
      incumbents: [...GEN3_INCUMBENT_ARMS],
      cells: 4,
      screeningOnly: true,
      promotion: 'none',
    },
    scheduledBattles: plan.length,
    records,
    failures,
    latency,
    predictors,
    comparisons: summary.comparisons,
    pairs: summary.pairs,
    incompletePairs: summary.incompletePairs,
    elapsedMs: Date.now() - startedAt,
  };
  mkdirSync(dirname(resolve(cfg.out)), { recursive: true });
  writeFileSync(cfg.out, `${JSON.stringify(report, null, 2)}\n`);
  console.log(
    JSON.stringify(
      {
        out: cfg.out,
        scheduledBattles: report.scheduledBattles,
        completedBattles: records.filter(r => r.status === 'completed').length,
        failedBattles: failures.length,
        noWinnerBattles: records.filter(r => r.status === 'no-winner').length,
        incompletePairs: summary.incompletePairs,
        latency,
        predictors,
        comparisons: summary.comparisons,
        screeningOnly: true,
        promotion: 'none',
        elapsedMs: report.elapsedMs,
      },
      null,
      2,
    ),
  );
  return failures.length > 0 ? 1 : 0;
}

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
