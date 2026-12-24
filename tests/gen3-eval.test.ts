import { describe, expect, it } from 'vitest';
import {
  GEN3_CANDIDATE_ARMS,
  GEN3_EVAL_ARMS,
  GEN3_INCUMBENT_ARMS,
  buildGen3BattlePlan,
  parseGen3EvalArgs,
  summarizeGen3Comparisons,
  summarizeLatencies,
  type Gen3EvalBattleRecord,
} from '../scripts/gen3-eval.js';
import { NEURAL_EVAL_SEED, buildNeuralEvalSchedule } from '../scripts/neural-eval.js';
import type { DeadlineRecord } from '../src/policies/deadline.js';

describe('scripts/gen3-eval args', () => {
  it('parses two checkpoint paths with 2-pair / 5000ms defaults', () => {
    const cfg = parseGen3EvalArgs(['--a', '/runs/A/model.onnx', '--b', '/runs/B/model.onnx']);
    expect(cfg.a).toBe('/runs/A/model.onnx');
    expect(cfg.b).toBe('/runs/B/model.onnx');
    expect(cfg.out).toBe('data/runs/gen3-eval.json');
    expect(cfg.pairs).toBe(2);
    expect(cfg.deadlineMs).toBe(5000);
    expect(cfg.seed).toBe(NEURAL_EVAL_SEED);
  });

  it('requires both --a and --b, as distinct paths', () => {
    expect(() => parseGen3EvalArgs([])).toThrow(/--a/);
    expect(() => parseGen3EvalArgs(['--b', '/b.onnx'])).toThrow(/--a/);
    expect(() => parseGen3EvalArgs(['--a', '/a.onnx'])).toThrow(/--b/);
    expect(() => parseGen3EvalArgs(['--a', '/m.onnx', '--b', '/m.onnx'])).toThrow(/distinct/);
    expect(() => parseGen3EvalArgs(['--a', './m.onnx', '--b', 'm.onnx'])).toThrow(/distinct/);
  });

  it('validates numbers and rejects unknown or valueless args', () => {
    const ok = ['--a', '/a.onnx', '--b', '/b.onnx'];
    expect(() => parseGen3EvalArgs([...ok, '--pairs', '0'])).toThrow(/pairs/);
    expect(() => parseGen3EvalArgs([...ok, '--pairs', '1.5'])).toThrow(/pairs/);
    expect(() => parseGen3EvalArgs([...ok, '--seed', '1.5'])).toThrow(/seed/);
    expect(() => parseGen3EvalArgs([...ok, '--deadline-ms', '-1'])).toThrow(/deadline/);
    expect(() => parseGen3EvalArgs([...ok, '--deadline-ms', 'abc'])).toThrow(/deadline/);
    expect(() => parseGen3EvalArgs([...ok, '--nope'])).toThrow(/--nope/);
    expect(() => parseGen3EvalArgs(['--a'])).toThrow(/needs a value/);
    expect(() => parseGen3EvalArgs(['--help'])).toThrow(/Usage/);
  });

  it('accepts an explicit fresh seed, pairs and deadline', () => {
    const cfg = parseGen3EvalArgs([
      '--a', '/a.onnx', '--b', '/b.onnx',
      '--seed', '777001', '--pairs', '3', '--deadline-ms', '2500', '--out', '/tmp/g3.json',
    ]);
    expect(cfg).toMatchObject({ seed: 777001, pairs: 3, deadlineMs: 2500, out: '/tmp/g3.json' });
  });
});

describe('scripts/gen3-eval schedule (matched identical seeds)', () => {
  it('has two candidate arms against raw-mcts and simulator-search incumbents', () => {
    expect(GEN3_EVAL_ARMS).toEqual(['gen3-a', 'gen3-b', 'raw-mcts', 'simulator-search']);
    expect(GEN3_CANDIDATE_ARMS).toEqual(['gen3-a', 'gen3-b']);
    expect(GEN3_INCUMBENT_ARMS).toEqual(['raw-mcts', 'simulator-search']);
    expect(GEN3_CANDIDATE_ARMS.filter(a => (GEN3_INCUMBENT_ARMS as readonly string[]).includes(a))).toEqual([]);
  });

  it('reuses the neural-eval slots and gives every arm the identical slot seeds', () => {
    const plan = buildGen3BattlePlan({ seed: 1234, pairs: 2 });
    // 4 arms x (2 pilot teams x 2 opponent teams x 2 pairs x 2 orientations)
    expect(plan).toHaveLength(64);
    expect(new Set(plan.map(p => p.battleId)).size).toBe(64);
    for (const p of plan) {
      expect(p.battleId).toBe(`gen3-eval-1234-${p.arm}-${p.slot.slotId}`);
    }

    const schedule = buildNeuralEvalSchedule({ seed: 1234, pairs: 2 });
    expect(
      plan.filter(p => p.arm === 'gen3-a').map(p => p.slot.slotId),
    ).toEqual(schedule.map(s => s.slotId));

    const bySlot = new Map<string, typeof plan>();
    for (const p of plan) bySlot.set(p.slot.slotId, [...(bySlot.get(p.slot.slotId) ?? []), p]);
    expect(bySlot.size).toBe(16);
    for (const entries of bySlot.values()) {
      expect(new Set(entries.map(e => e.arm)).size).toBe(GEN3_EVAL_ARMS.length);
      // The matched invariant: same simulator, pilot and opponent seeds in every arm.
      expect(new Set(entries.map(e => JSON.stringify(e.slot.simSeed)))).toHaveLength(1);
      expect(new Set(entries.map(e => e.slot.pilotPolicySeed))).toHaveLength(1);
      expect(new Set(entries.map(e => e.slot.opponentPolicySeed))).toHaveLength(1);
      expect(new Set(entries.map(e => e.slot.pilotSide))).toHaveLength(1);
      expect(new Set(entries.map(e => e.slot.pilotTeamLabel))).toHaveLength(1);
      expect(new Set(entries.map(e => e.slot.opponentTeamLabel))).toHaveLength(1);
    }
  });

  it('is deterministic; a fresh seed changes seeds but not slot shape', () => {
    const a = buildGen3BattlePlan({ seed: 1234, pairs: 2 });
    const b = buildGen3BattlePlan({ seed: 1234, pairs: 2 });
    expect(a).toEqual(b);
    const c = buildGen3BattlePlan({ seed: 99, pairs: 2 });
    expect(c.map(p => p.battleId.replace('gen3-eval-99', 'gen3-eval-1234'))).toEqual(a.map(p => p.battleId));
    expect(c[0]!.slot.simSeed).not.toEqual(a[0]!.slot.simSeed);
    // Side-swapped orientations within a pair carry different sim seeds.
    const pairSlots = a.filter(p => p.arm === 'gen3-a' && p.slot.pairIndex === 0 && p.slot.cellId === a[0]!.slot.cellId);
    expect(pairSlots.map(p => p.slot.pilotSide)).toEqual(['p1', 'p2']);
    expect(pairSlots[0]!.slot.simSeed).not.toEqual(pairSlots[1]!.slot.simSeed);
  });
});

const rec = (
  arm: string,
  cellId: string,
  pairIndex: number,
  s0: number | null,
  s1: number | null,
): Gen3EvalBattleRecord[] =>
  ([0, 1] as const).map(orientation => ({
    battleId: `${arm}-${cellId}-p${pairIndex}-o${orientation}`,
    arm,
    cellId,
    pairIndex,
    orientation,
    pilotSide: (orientation === 0 ? 'p1' : 'p2') as Gen3EvalBattleRecord['pilotSide'],
    status: s0 !== null && s1 !== null ? ('completed' as const) : ('failed' as const),
    pilotScore: orientation === 0 ? s0 : s1,
    turns: 10,
  }));

describe('scripts/gen3-eval comparisons (paired CI, failures excluded, no promotion)', () => {
  const records: Gen3EvalBattleRecord[] = [
    ...rec('gen3-a', 'cellA', 0, 1, 1),
    ...rec('gen3-b', 'cellA', 0, 0, 0),
    ...rec('raw-mcts', 'cellA', 0, 1, 0),
    ...rec('simulator-search', 'cellA', 0, 0.5, 0.5),
    ...rec('gen3-a', 'cellA', 1, 1, 0),
    ...rec('gen3-b', 'cellA', 1, 1, 1),
    ...rec('raw-mcts', 'cellA', 1, 0, 0),
    ...rec('simulator-search', 'cellA', 1, 1, 1),
    // gen3-a pair 2 failed one orientation -> incomplete, excluded everywhere
    ...rec('gen3-a', 'cellA', 2, 1, null),
    ...rec('gen3-b', 'cellA', 2, 1, 1),
    ...rec('raw-mcts', 'cellA', 2, 1, 1),
    ...rec('simulator-search', 'cellA', 2, 0, 0),
  ];

  it('pools two candidates x two incumbents with paired 95% CIs', () => {
    const summary = summarizeGen3Comparisons(records);
    expect(summary.incompletePairs).toEqual([{ key: 'cellA#p2', arm: 'gen3-a' }]);
    expect(summary.pairs.map(p => p.key)).toEqual(['cellA#p0', 'cellA#p1', 'cellA#p2']);
    expect(summary.pairs[0]!.scores).toEqual({
      'gen3-a': 1, 'gen3-b': 0, 'raw-mcts': 0.5, 'simulator-search': 0.5,
    });

    const aVsRaw = summary.comparisons['gen3-a-vs-raw-mcts']!;
    expect(aVsRaw).toMatchObject({ candidate: 'gen3-a', incumbent: 'raw-mcts', n: 2 });
    expect(aVsRaw.diffs).toEqual([0.5, 0.5]);
    expect(aVsRaw.mean).toBeCloseTo(0.5);
    expect(aVsRaw.lower).toBeCloseTo(0.5); // zero variance -> degenerate interval at the mean

    const aVsSim = summary.comparisons['gen3-a-vs-simulator-search']!;
    expect(aVsSim.diffs).toEqual([0.5, -0.5]);
    expect(aVsSim.mean).toBeCloseTo(0);

    // gen3-b is complete on pair 2 (only gen3-a failed there), so its
    // comparisons legitimately pool all three pairs.
    const bVsRaw = summary.comparisons['gen3-b-vs-raw-mcts']!;
    expect(bVsRaw.n).toBe(3);
    expect(bVsRaw.diffs).toEqual([-0.5, 1, 0]);
    expect(bVsRaw.mean).toBeCloseTo(0.5 / 3);

    const bVsSim = summary.comparisons['gen3-b-vs-simulator-search']!;
    expect(bVsSim.n).toBe(3);
    expect(bVsSim.diffs).toEqual([-0.5, 0, 1]);
    expect(bVsSim.mean).toBeCloseTo(0.5 / 3);
  });

  it('never promotes: screening only, even when the CI lower bound clears zero', () => {
    const summary = summarizeGen3Comparisons(records);
    expect(Object.keys(summary.comparisons).sort()).toEqual([
      'gen3-a-vs-raw-mcts',
      'gen3-a-vs-simulator-search',
      'gen3-b-vs-raw-mcts',
      'gen3-b-vs-simulator-search',
    ]);
    for (const comparison of Object.values(summary.comparisons)) {
      expect(comparison.screening).toBe(true);
      expect(comparison.promoted).toBe(false);
    }
    // gen3-a-vs-raw-mcts would pass the AGENTS promotion rule (lower = 0.5 > 0);
    // the screening script must still not promote it.
    expect(summary.comparisons['gen3-a-vs-raw-mcts']!.lower).toBeGreaterThan(0);
    expect(summary.comparisons['gen3-a-vs-raw-mcts']!.promoted).toBe(false);
  });

  it('excludes a pair with a duplicated orientation or a no-winner/null score', () => {
    const polluted: Gen3EvalBattleRecord[] = [
      ...rec('gen3-a', 'cellB', 0, 1, 1),
      ...rec('gen3-b', 'cellB', 0, 1, 0),
      rec('gen3-b', 'cellB', 0, 1, 1)[0]!, // duplicate orientation 0 for gen3-b
      ...rec('raw-mcts', 'cellB', 0, 0, 0),
      ...rec('simulator-search', 'cellB', 0, 0, 0),
    ];
    const noWinner = rec('gen3-a', 'cellC', 0, 1, 1).map((r, i) =>
      i === 1 ? { ...r, status: 'no-winner' as const, pilotScore: null } : r);
    const summary = summarizeGen3Comparisons([
      ...polluted,
      ...noWinner,
      ...rec('gen3-b', 'cellC', 0, 0, 0),
      ...rec('raw-mcts', 'cellC', 0, 0, 0),
      ...rec('simulator-search', 'cellC', 0, 0, 0),
    ]);
    expect(summary.incompletePairs).toContainEqual({ key: 'cellB#p0', arm: 'gen3-b' });
    expect(summary.incompletePairs).toContainEqual({ key: 'cellC#p0', arm: 'gen3-a' });
    // gen3-b cannot diff on cellB#p0; gen3-a cannot diff on cellC#p0.
    expect(summary.comparisons['gen3-b-vs-raw-mcts']!.n).toBe(1);
    expect(summary.comparisons['gen3-b-vs-raw-mcts']!.diffs).toEqual([0]);
    expect(summary.comparisons['gen3-a-vs-raw-mcts']!.n).toBe(1);
    expect(summary.comparisons['gen3-a-vs-raw-mcts']!.diffs).toEqual([1]);
  });

  it('reports empty and single-pair comparisons with null bounds instead of throwing', () => {
    const empty = summarizeGen3Comparisons([]);
    expect(empty.pairs).toEqual([]);
    expect(empty.incompletePairs).toEqual([]);
    for (const comparison of Object.values(empty.comparisons)) {
      expect(comparison).toMatchObject({ n: 0, mean: null, lower: null, upper: null, promoted: false, screening: true });
    }
    const single = summarizeGen3Comparisons([
      ...rec('gen3-a', 'cellA', 0, 1, 1),
      ...rec('gen3-b', 'cellA', 0, 0, 1),
      ...rec('raw-mcts', 'cellA', 0, 0, 0),
      ...rec('simulator-search', 'cellA', 0, 0, 0),
    ]);
    const c = single.comparisons['gen3-a-vs-raw-mcts']!;
    expect(c.n).toBe(1);
    expect(c.mean).toBeCloseTo(1);
    expect(c.lower).toBeNull(); // one pair: unbounded interval, never promotable
    expect(c.upper).toBeNull();
    expect(c.promoted).toBe(false);
  });
});

describe('scripts/gen3-eval latency (reused neural-eval summary)', () => {
  const mk = (latencyMs: number, extra: Partial<{ deadlineMissed: boolean; fallbackUsed: boolean }> = {}): DeadlineRecord => ({
    latencyMs,
    timedOut: extra.deadlineMissed ?? false,
    deadlineMissed: extra.deadlineMissed ?? false,
    reason: extra.deadlineMissed ? 'deadline' : null,
    fallbackUsed: extra.fallbackUsed ?? false,
    source: 'heuristic',
    httpAttempts: 0,
    actionId: 'move:1',
  });

  it('separates deadline misses and fallbacks from latency quantiles', () => {
    const s = summarizeLatencies([
      mk(10), mk(20), mk(30), mk(40, { deadlineMissed: true }), mk(50, { fallbackUsed: true }),
    ]);
    expect(s).toMatchObject({ decisions: 5, misses: 1, fallbacks: 1, maxMs: 50 });
    expect(s.medianMs).toBe(30);
    expect(s.p95Ms).toBeGreaterThanOrEqual(40);
    expect(summarizeLatencies([])).toMatchObject({
      decisions: 0, misses: 0, fallbacks: 0, medianMs: null, p95Ms: null, maxMs: null,
    });
  });
});
