/**
 * 8C.1 teacher evaluation: paired, seeded comparison of teacher-guided
 * MCTS vs raw MCTS vs the frozen `simulator-search` incumbent.
 *
 * Usage (supervisor runs this once ONNX weights exist; do not run blind):
 *   npx tsx scripts/neural-eval.ts --teacher /path/model.onnx \
 *     [--out data/runs/neural-eval.json] [--pairs 2] [--seed 20261212] \
 *     [--deadline-ms 5000]
 *
 * Design (frozen here, before any battle):
 * - Cells: pilot teams offense/balance vs held-out greedy-damage opponents
 *   on balance/stall (the 8B.1 final cells). Default 2 side-swapped pairs
 *   per cell per arm: 3 arms x 4 cells x 2 pairs x 2 orientations = 48
 *   scheduled battles on the pinned simulator.
 * - Pairing: the same slot (cell x pair x orientation) carries the same
 *   simulator seed, pilot policy seed and opponent policy seed in every
 *   arm, so arm differences are paired, not schedule noise. A pair score
 *   is the pilot's mean score over its two orientations (ties = 0.5).
 * - Arms: `teacher-mcts` (ONNX priors/value via `loadOnnxPredictor` +
 *   `createTeacherMctsPolicy`), `raw-mcts` (same MCTS, no neural), and
 *   `simulator-search` (frozen incumbent factory).
 * - Every pilot decision runs under one enforced `withDeadline`
 *   (positional fallback); latency/deadline/fallback telemetry is kept
 *   per arm. Failures and no-winner battles are reported separately from
 *   losses and make their pair incomplete (excluded from comparisons).
 * - Comparisons pool pair diffs (teacher - incumbent) with the shared
 *   paired 95% interval (`src/report/stats.ts`); `promoted` is true only
 *   when the interval's lower bound is above zero (AGENTS promotion rule).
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
import { deriveBattleSeed, deriveSeed } from '../src/engine/prng.js';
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

export const NEURAL_EVAL_SEED = 20261212;
export const NEURAL_EVAL_PAIRS = 2;
export const NEURAL_EVAL_DEADLINE_MS = 5000;

export const NEURAL_EVAL_ARMS = ['teacher-mcts', 'raw-mcts', 'simulator-search'] as const;
export type NeuralEvalArm = (typeof NEURAL_EVAL_ARMS)[number];

const PILOT_TEAMS = ['offense', 'balance'] as const;
const OPPONENT_TEAMS = ['balance', 'stall'] as const;
const OPPONENT_POLICY_ID = 'greedy-damage';
const TEACHER_ARM: NeuralEvalArm = 'teacher-mcts';
const INCUMBENT_ARMS: readonly NeuralEvalArm[] = ['raw-mcts', 'simulator-search'];

const TEAM_FILES: Record<string, string> = {
  offense: 'data/teams/curated/offense.txt',
  balance: 'data/teams/curated/balance.txt',
  stall: 'data/teams/curated/stall.txt',
};

export interface NeuralEvalConfig {
  teacher: string;
  out: string;
  seed: number;
  pairs: number;
  deadlineMs: number;
}

export function parseNeuralEvalArgs(argv: readonly string[]): NeuralEvalConfig {
  const cfg: NeuralEvalConfig = {
    teacher: '',
    out: 'data/runs/neural-eval.json',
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
      case '--teacher':
        cfg.teacher = value();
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
          'Usage: neural-eval.ts --teacher <model.onnx> [--out <report.json>] [--pairs N] [--seed N] [--deadline-ms N]',
        );
      default:
        throw new Error(`Unknown argument "${arg}"`);
    }
  }
  if (!cfg.teacher) throw new Error('--teacher <model.onnx> is required (teacher-guided MCTS arm)');
  return cfg;
}

export interface NeuralEvalSlot {
  slotId: string;
  cellId: string;
  pairIndex: number;
  orientation: 0 | 1;
  pilotSide: PlayerId;
  pilotTeamLabel: string;
  opponentTeamLabel: string;
  opponentPolicyId: string;
  simSeed: [number, number, number, number];
  pilotPolicySeed: number;
  opponentPolicySeed: number;
}

/** Deterministic paired schedule: same slot seeds reused across all arms. */
export function buildNeuralEvalSchedule(input: { seed: number; pairs: number }): NeuralEvalSlot[] {
  if (!Number.isInteger(input.pairs) || input.pairs <= 0) {
    throw new Error(`buildNeuralEvalSchedule: pairs must be a positive integer, got ${input.pairs}`);
  }
  const slots: NeuralEvalSlot[] = [];
  for (const pilotTeamLabel of PILOT_TEAMS) {
    for (const opponentTeamLabel of OPPONENT_TEAMS) {
      const cellId = `${pilotTeamLabel}-vs-${OPPONENT_POLICY_ID}-${opponentTeamLabel}`;
      for (let pairIndex = 0; pairIndex < input.pairs; pairIndex++) {
        for (const orientation of [0, 1] as const) {
          const slotId = `${cellId}-p${pairIndex}-o${orientation}`;
          slots.push({
            slotId,
            cellId,
            pairIndex,
            orientation,
            pilotSide: orientation === 0 ? 'p1' : 'p2',
            pilotTeamLabel,
            opponentTeamLabel,
            opponentPolicyId: OPPONENT_POLICY_ID,
            simSeed: deriveBattleSeed(input.seed, 'neural-eval', slotId),
            pilotPolicySeed: deriveSeed(input.seed, 'neural-eval', slotId, 'pilot'),
            opponentPolicySeed: deriveSeed(input.seed, 'neural-eval', slotId, 'opponent'),
          });
        }
      }
    }
  }
  return slots;
}

export interface NeuralEvalBattleRecord {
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

export interface NeuralEvalComparison {
  candidate: NeuralEvalArm;
  incumbent: NeuralEvalArm;
  n: number;
  diffs: number[];
  mean: number | null;
  lower: number | null;
  upper: number | null;
  promoted: boolean;
}

export interface NeuralEvalPairScore {
  key: string;
  cellId: string;
  pairIndex: number;
  scores: Partial<Record<NeuralEvalArm, number>>;
}

export interface NeuralEvalSummary {
  pairs: NeuralEvalPairScore[];
  incompletePairs: Array<{ key: string; arm: NeuralEvalArm }>;
  comparisons: Record<string, NeuralEvalComparison>;
}

const pairKey = (cellId: string, pairIndex: number): string => `${cellId}#p${pairIndex}`;

/**
 * Pool per-pair arm scores (mean over both orientations) and compare the
 * teacher arm against each incumbent. A (pair, arm) with any missing or
 * failed/null orientation is incomplete and excluded from comparisons.
 */
export function summarizeComparisons(records: readonly NeuralEvalBattleRecord[]): NeuralEvalSummary {
  const byPairArm = new Map<string, NeuralEvalBattleRecord[]>();
  for (const record of records) {
    const key = `${pairKey(record.cellId, record.pairIndex)}:${record.arm}`;
    byPairArm.set(key, [...(byPairArm.get(key) ?? []), record]);
  }
  const incompletePairs: NeuralEvalSummary['incompletePairs'] = [];
  const pairsByKey = new Map<string, NeuralEvalPairScore>();
  for (const [key, group] of [...byPairArm.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
    const arm = group[0]!.arm as NeuralEvalArm;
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
  const comparisons: NeuralEvalSummary['comparisons'] = {};
  for (const incumbent of INCUMBENT_ARMS) {
    const diffs = pairs
      .filter(p => p.scores[TEACHER_ARM] !== undefined && p.scores[incumbent] !== undefined)
      .map(p => p.scores[TEACHER_ARM]! - p.scores[incumbent]!);
    const name = `${TEACHER_ARM}-vs-${incumbent}`;
    if (diffs.length === 0) {
      comparisons[name] = { candidate: TEACHER_ARM, incumbent, n: 0, diffs, mean: null, lower: null, upper: null, promoted: false };
    } else {
      const interval = pairedInterval(diffs);
      comparisons[name] = {
        candidate: TEACHER_ARM,
        incumbent,
        n: interval.n,
        diffs,
        mean: interval.mean,
        lower: Number.isFinite(interval.lower) ? interval.lower : null,
        upper: Number.isFinite(interval.upper) ? interval.upper : null,
        promoted: Number.isFinite(interval.lower) && interval.lower > 0,
      };
    }
  }
  return { pairs, incompletePairs, comparisons };
}

export interface LatencySummary {
  decisions: number;
  misses: number;
  fallbacks: number;
  medianMs: number | null;
  p95Ms: number | null;
  maxMs: number | null;
}

export function summarizeLatencies(records: readonly DeadlineRecord[]): LatencySummary {
  const sorted = records.map(r => r.latencyMs).sort((a, b) => a - b);
  const at = (fraction: number): number | null =>
    sorted.length === 0 ? null : sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * fraction) - 1)]!;
  return {
    decisions: records.length,
    misses: records.filter(r => r.deadlineMissed).length,
    fallbacks: records.filter(r => r.fallbackUsed).length,
    medianMs: at(0.5),
    p95Ms: at(0.95),
    maxMs: sorted.length === 0 ? null : sorted[sorted.length - 1]!,
  };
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

export async function main(argv: readonly string[] = process.argv.slice(2)): Promise<number> {
  const cfg = parseNeuralEvalArgs(argv);
  const schedule = buildNeuralEvalSchedule({ seed: cfg.seed, pairs: cfg.pairs });
  const teams: Record<string, Team> = {
    offense: loadTeam('offense'),
    balance: loadTeam('balance'),
    stall: loadTeam('stall'),
  };
  const teacherSha256 = createHash('sha256').update(readFileSync(cfg.teacher)).digest('hex');

  const teacherCalls = { calls: 0, errors: 0 };
  const basePredictor: NeuralPredictor = await loadOnnxPredictor(cfg.teacher);
  const countedPredictor: NeuralPredictor = async input => {
    teacherCalls.calls++;
    try {
      return await basePredictor(input);
    } catch (error) {
      teacherCalls.errors++;
      throw error;
    }
  };

  const armFactories: Record<NeuralEvalArm, (seed: number) => Policy> = {
    'teacher-mcts': seed => createTeacherMctsPolicy(seed, countedPredictor),
    'raw-mcts': seed => createMcts(seed),
    'simulator-search': seed => POLICY_FACTORIES['simulator-search']!.create(seed),
  };

  const startedAt = Date.now();
  const records: NeuralEvalBattleRecord[] = [];
  const failures: Array<{ battleId: string; arm: NeuralEvalArm; slotId: string; error: string }> = [];
  const deadlineRecords: Record<NeuralEvalArm, DeadlineRecord[]> = {
    'teacher-mcts': [],
    'raw-mcts': [],
    'simulator-search': [],
  };

  for (const arm of NEURAL_EVAL_ARMS) {
    for (const slot of schedule) {
      const battleId = `neural-eval-${cfg.seed}-${arm}-${slot.slotId}`;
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
  }

  const summary = summarizeComparisons(records);
  const latency: Record<NeuralEvalArm, LatencySummary> = {
    'teacher-mcts': summarizeLatencies(deadlineRecords['teacher-mcts']),
    'raw-mcts': summarizeLatencies(deadlineRecords['raw-mcts']),
    'simulator-search': summarizeLatencies(deadlineRecords['simulator-search']),
  };
  const report = {
    config: { ...cfg, teacherSha256, arms: [...NEURAL_EVAL_ARMS], cells: 4 },
    scheduledBattles: NEURAL_EVAL_ARMS.length * schedule.length,
    records,
    failures,
    latency,
    teacherPredictor: { ...teacherCalls },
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
        teacherPredictor: teacherCalls,
        comparisons: summary.comparisons,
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
