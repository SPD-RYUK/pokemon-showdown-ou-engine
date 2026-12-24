import { describe, expect, it } from 'vitest';
import {
  SETUP_EVAL_OPPONENTS,
  buildSetupEvalSchedule,
  countSetupClicks,
  opponentFor,
  summarizeSetupEval,
  type SetupEvalRecord,
} from '../scripts/setup-eval.js';

describe('setup-eval schedule (paired, side-swapped)', () => {
  it('pairs share sim/policy seeds across arms and orientations, with pilot side swapped', () => {
    const slots = buildSetupEvalSchedule({ seed: 424242, pairs: 2 });
    // 2 arms x 2 opponents x 2 pairs x 2 orientations.
    expect(slots).toHaveLength(16);

    const pair = slots.filter(s => s.opponentId === 'setup' && s.pairIndex === 0);
    expect(pair).toHaveLength(4); // 2 arms x 2 orientations
    expect(new Set(pair.map(s => s.simSeed.join(','))).size).toBe(1);
    expect(new Set(pair.map(s => s.pilotPolicySeed)).size).toBe(1);
    expect(new Set(pair.map(s => s.opponentPolicySeed)).size).toBe(1);
    expect(pair.filter(s => s.arm === 'setup-aware').map(s => s.pilotSide).sort()).toEqual(['p1', 'p2']);
    expect(pair.filter(s => s.arm === 'incumbent').map(s => s.pilotSide).sort()).toEqual(['p1', 'p2']);
  });

  it('different pairs and opponents get different sim seeds', () => {
    const slots = buildSetupEvalSchedule({ seed: 424242, pairs: 2 });
    const seedOf = (opponentId: string, pairIndex: number) =>
      slots.find(s => s.opponentId === opponentId && s.pairIndex === pairIndex)!.simSeed.join(',');
    expect(seedOf('setup', 0)).not.toBe(seedOf('setup', 1));
    expect(seedOf('setup', 0)).not.toBe(seedOf('positional', 0));
  });

  it('rejects non-positive pair counts', () => {
    expect(() => buildSetupEvalSchedule({ seed: 1, pairs: 0 })).toThrow(/pairs/);
  });

  it('schedules the upstream RandomPlayerAI opponent on explicit request only', () => {
    expect(SETUP_EVAL_OPPONENTS).toContain('upstream-random');
    const slots = buildSetupEvalSchedule({ seed: 7, pairs: 6, opponents: ['upstream-random'] });
    // 2 arms x 6 pairs x 2 orientations.
    expect(slots).toHaveLength(24);
    expect(new Set(slots.map(s => s.opponentId))).toEqual(new Set(['upstream-random']));
    // Default schedule stays frozen: upstream-random is not a default opponent.
    const defaults = buildSetupEvalSchedule({ seed: 7, pairs: 1 });
    expect(new Set(defaults.map(s => s.opponentId))).toEqual(new Set(['setup', 'positional']));
  });

  it('upstream-random opponent is the exported night-bench RandomPlayerAI adapter', () => {
    const policy = opponentFor('upstream-random', 99);
    expect(policy.id).toBe('night-showdown-random');
    expect(policy.version).toBe('2.0.0');
  });
});

describe('setup-eval summary', () => {
  function record(partial: Partial<SetupEvalRecord>): SetupEvalRecord {
    return {
      battleId: 'b',
      arm: 'incumbent',
      opponentId: 'setup',
      pairIndex: 0,
      orientation: 0,
      pilotSide: 'p1',
      status: 'completed',
      pilotScore: 0,
      turns: 50,
      ...partial,
    };
  }

  it('averages side swaps first: the paired seed (pairIndex), not the orientation slot, is the CI unit', () => {
    const records: SetupEvalRecord[] = [
      // setup opp, pair0: o0 challenger win / incumbent loss (+1 slot diff),
      // o1 challenger loss / incumbent win (-1 slot diff). Averaging the two
      // orientations within each arm first gives pair means 0.5 vs 0.5 -> one
      // pair diff of 0. Slot-unit counting would wrongly report n=2 here.
      record({ battleId: 'a', arm: 'setup-aware', opponentId: 'upstream-random', pilotScore: 1 }),
      record({ battleId: 'b', arm: 'incumbent', opponentId: 'upstream-random', pilotScore: 0 }),
      record({ battleId: 'c', arm: 'setup-aware', opponentId: 'upstream-random', orientation: 1, pilotSide: 'p2', pilotScore: 0 }),
      record({ battleId: 'd', arm: 'incumbent', opponentId: 'upstream-random', orientation: 1, pilotSide: 'p2', pilotScore: 1 }),
    ];
    const summary = summarizeSetupEval(records);

    const upstream = summary.comparisons['upstream-random']!;
    expect(upstream.n).toBe(1);
    expect(upstream.diffs).toEqual([0]);
    expect(upstream.meanDiff).toBe(0);
    expect(upstream.challengerMean).toBeCloseTo(0.5, 10);
    expect(upstream.incumbentMean).toBeCloseTo(0.5, 10);
    expect(upstream.interval?.n).toBe(1);
    // One pair cannot establish a spread: interval bounds stay null, never promoted.
    expect(upstream.interval?.lower).toBeNull();
    expect(upstream.promoted).toBe(false);
    expect(summary.incompleteSlots).toEqual([]);
  });

  it('computes per-opponent pair-averaged diffs and excludes incomplete pairs', () => {
    const records: SetupEvalRecord[] = [
      // setup opp, pair0 o0: challenger win, incumbent loss
      record({ battleId: 'a', arm: 'setup-aware', pilotScore: 1 }),
      record({ battleId: 'b', arm: 'incumbent', pilotScore: 0 }),
      // setup opp, pair0 o1: challenger tie, incumbent win
      // pair0 means: challenger (1+0.5)/2=0.75, incumbent (0+1)/2=0.5 -> diff 0.25
      record({ battleId: 'c', arm: 'setup-aware', orientation: 1, pilotSide: 'p2', pilotScore: 0.5 }),
      record({ battleId: 'd', arm: 'incumbent', orientation: 1, pilotSide: 'p2', pilotScore: 1 }),
      // setup opp, pair2 o0: both win; o1: challenger win, incumbent loss
      // pair2 means: challenger 1, incumbent 0.5 -> diff 0.5
      record({ battleId: 'e', arm: 'setup-aware', pairIndex: 2, pilotScore: 1 }),
      record({ battleId: 'f', arm: 'incumbent', pairIndex: 2, pilotScore: 1 }),
      record({ battleId: 'g', arm: 'setup-aware', pairIndex: 2, orientation: 1, pilotSide: 'p2', pilotScore: 1 }),
      record({ battleId: 'h', arm: 'incumbent', pairIndex: 2, orientation: 1, pilotSide: 'p2', pilotScore: 0 }),
      // setup opp, pair1 o0: incumbent failed -> whole pair excluded, even
      // though o1 is complete on its own (a pair mean needs both side swaps).
      record({ battleId: 'i', arm: 'setup-aware', pairIndex: 1, pilotScore: 1 }),
      record({ battleId: 'j', arm: 'incumbent', pairIndex: 1, pilotScore: null, status: 'failed' }),
      record({ battleId: 'k', arm: 'setup-aware', pairIndex: 1, orientation: 1, pilotSide: 'p2', pilotScore: 0 }),
      record({ battleId: 'l', arm: 'incumbent', pairIndex: 1, orientation: 1, pilotSide: 'p2', pilotScore: 0 }),
      // positional opp, pair0: o0 both win, o1 both lose -> pair diff 0
      record({ battleId: 'm', arm: 'setup-aware', opponentId: 'positional', pilotScore: 1 }),
      record({ battleId: 'n', arm: 'incumbent', opponentId: 'positional', pilotScore: 1 }),
      record({ battleId: 'o', arm: 'setup-aware', opponentId: 'positional', orientation: 1, pilotSide: 'p2', pilotScore: 0 }),
      record({ battleId: 'p', arm: 'incumbent', opponentId: 'positional', orientation: 1, pilotSide: 'p2', pilotScore: 0 }),
    ];
    const summary = summarizeSetupEval(records);

    const setup = summary.comparisons['setup']!;
    // Two complete paired seeds (pair0, pair2); pair1 excluded as incomplete.
    expect(setup.n).toBe(2);
    expect(setup.diffs).toEqual([0.25, 0.5]);
    expect(setup.meanDiff).toBeCloseTo(0.375, 10);
    expect(setup.challengerMean).toBeCloseTo(0.875, 10);
    expect(setup.incumbentMean).toBeCloseTo(0.5, 10);
    expect(setup.interval?.n).toBe(2);
    expect(setup.promoted).toBe(false);

    const positional = summary.comparisons['positional']!;
    expect(positional.n).toBe(1);
    expect(positional.meanDiff).toBe(0);
    expect(positional.interval?.lower).toBeNull();
    expect(positional.promoted).toBe(false);

    expect(summary.incompleteSlots).toEqual([
      { opponentId: 'setup', pairIndex: 1, orientation: 0 },
    ]);
  });
});

describe('setup click counting from the public log', () => {
  const log = [
    '|turn|12',
    '|move|p1a: Toxapex|Haze|p2a: Clefable',
    '|move|p2a: Clefable|Calm Mind|p2a: Clefable',
    '|move|p2a: Clefable|Moonblast|p1a: Toxapex',
    '|move|p1a: Clefable|Calm Mind|p1a: Clefable',
    '|move|p2a: Clefable|Calm Mind|p2a: Clefable',
  ];

  it('counts setup moves per seat by display name, ignoring other moves', () => {
    expect(countSetupClicks(log, 'p2')).toBe(2);
    expect(countSetupClicks(log, 'p1')).toBe(1);
  });
});
