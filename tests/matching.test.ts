import { describe, expect, it } from 'vitest';
import { compareArms } from '../src/report/matching.js';
import type { BattleRow } from '../src/storage/sqlite.js';

const PILOT = 'positional-heuristic';
const OPPONENT = 'greedy-damage';

function row(
  id: string,
  index: number,
  pilotSide: 'p1' | 'p2',
  winner: string,
  seed: [number, number, number, number] = [1, 2, 3, 4],
  overrides: Partial<BattleRow> = {},
): BattleRow {
  const pilot = { name: 'Pilot', teamId: 'offense', policyId: PILOT, policyVersion: '1.1.0', policySeed: pilotSide === 'p1' ? 11 : 22 };
  const opponent = { name: 'Opponent', teamId: 'balance', policyId: OPPONENT, policyVersion: '1.1.0', policySeed: pilotSide === 'p1' ? 22 : 11 };
  return {
    id,
    batchId: id.split('-')[0]!,
    index,
    matchupId: `m${Math.floor(index / 2)}-o${index % 2}`,
    status: 'completed',
    seed,
    p1: pilotSide === 'p1' ? pilot : opponent,
    p2: pilotSide === 'p1' ? opponent : pilot,
    winner,
    turns: 5,
    result: {
      id,
      format: 'gen9ou',
      seed,
      winner: winner as never,
      turns: 5,
      choices: { p1: [], p2: [] },
      rejected: { p1: [], p2: [] },
      waits: { p1: 0, p2: 0 },
      log: [],
    },
    error: null,
    attempts: 1,
    startedAt: null,
    finishedAt: null,
    ...overrides,
  } as BattleRow;
}

const arm = (prefix: string, winners: string[], pilotPolicy = PILOT): BattleRow[] =>
  winners.map((winner, index) => {
    const pilotSide = index % 2 === 0 ? 'p1' : 'p2';
    const r = row(`${prefix}-${index}`, index, pilotSide, winner, [1, 2, 3, 4]);
    if (pilotPolicy !== PILOT) {
      if (pilotSide === 'p1') r.p1 = { ...r.p1, policyId: pilotPolicy };
      else r.p2 = { ...r.p2, policyId: pilotPolicy };
    }
    return r;
  });

describe('compareArms', () => {
  it('computes one candidate-minus-incumbent score difference per side-swapped pair', () => {
    const incumbent = arm('inc', ['p1', 'p1']); // pilot wins orientation 0, loses orientation 1 => pair score 0.5
    const candidate = arm('chal', ['p1', 'p2'], 'search-oneturn'); // wins both => 1.0

    const comparison = compareArms(candidate, incumbent, { pilotPolicyId: PILOT, candidatePolicyId: 'search-oneturn' });

    expect(comparison.complete).toBe(true);
    expect(comparison.pairs).toEqual([{ pairIndex: 0, candidateScore: 1, incumbentScore: 0.5, diff: 0.5 }]);
    expect(comparison.diffs).toEqual([0.5]);
    expect(comparison.problems).toMatchObject({ missing: [], duplicate: [], failed: [], seedMismatches: [] });
  });

  it('is invariant to row order (shuffled rows give identical results)', () => {
    const incumbent = [...arm('inc', ['p1', 'p1', 'p2', 'p2']), ...arm('x', [])];
    const candidate = arm('chal', ['p1', 'p2', 'p1', 'p2'], 'search-oneturn');
    // Second pair uses a different seed.
    candidate[2] = { ...candidate[2]!, seed: [9, 9, 9, 9] };
    candidate[3] = { ...candidate[3]!, seed: [9, 9, 9, 9] };
    incumbent[2] = { ...incumbent[2]!, seed: [9, 9, 9, 9] };
    incumbent[3] = { ...incumbent[3]!, seed: [9, 9, 9, 9] };

    const ordered = compareArms(candidate, incumbent, { pilotPolicyId: PILOT, candidatePolicyId: 'search-oneturn' });
    const shuffled = compareArms(
      [...candidate].reverse(),
      [...incumbent].reverse(),
      { pilotPolicyId: PILOT, candidatePolicyId: 'search-oneturn' },
    );

    expect(shuffled).toEqual(ordered);
  });

  it('withholds completeness and reports counts when a row is removed', () => {
    const incumbent = arm('inc', ['p1', 'p1', 'p2', 'p2']);
    const candidate = arm('chal', ['p1', 'p2', 'p1', 'p2'], 'search-oneturn');
    candidate[2] = { ...candidate[2]!, seed: [9, 9, 9, 9] };
    candidate[3] = { ...candidate[3]!, seed: [9, 9, 9, 9] };
    incumbent[2] = { ...incumbent[2]!, seed: [9, 9, 9, 9] };
    incumbent[3] = { ...incumbent[3]!, seed: [9, 9, 9, 9] };

    const incomplete = compareArms(candidate.slice(0, 3), incumbent, {
      pilotPolicyId: PILOT,
      candidatePolicyId: 'search-oneturn',
    });

    expect(incomplete.complete).toBe(false);
    expect(incomplete.problems.missing.length).toBeGreaterThan(0);
    expect(incomplete.counts).toMatchObject({ candidateBattles: 3, incumbentBattles: 4, matchedBattles: 6 });
    expect(incomplete.pairs.map(pair => pair.pairIndex)).toEqual([0]);
  });

  it('detects duplicate rows within one arm', () => {
    const incumbent = arm('inc', ['p1', 'p1']);
    const candidate = [...arm('chal', ['p1', 'p2'], 'search-oneturn'), arm('chal', ['p1'], 'search-oneturn')[0]!];

    const comparison = compareArms(candidate, incumbent, { pilotPolicyId: PILOT, candidatePolicyId: 'search-oneturn' });

    expect(comparison.complete).toBe(false);
    expect(comparison.problems.duplicate.length).toBeGreaterThan(0);
  });

  it('detects seed mismatches for the same scheduled matchup', () => {
    const incumbent = arm('inc', ['p1', 'p1']);
    const candidate = arm('chal', ['p1', 'p2'], 'search-oneturn');
    candidate[0] = { ...candidate[0]!, seed: [7, 7, 7, 7] };

    const comparison = compareArms(candidate, incumbent, { pilotPolicyId: PILOT, candidatePolicyId: 'search-oneturn' });

    expect(comparison.complete).toBe(false);
    expect(comparison.problems.seedMismatches.length).toBeGreaterThan(0);
  });

  it('counts ties as half a win in pair scores', () => {
    const incumbent = arm('inc', ['tie', 'tie']);
    const candidate = arm('chal', ['p1', 'p2'], 'search-oneturn');

    const comparison = compareArms(candidate, incumbent, { pilotPolicyId: PILOT, candidatePolicyId: 'search-oneturn' });

    expect(comparison.pairs[0]).toMatchObject({ candidateScore: 1, incumbentScore: 0.5, diff: 0.5 });
  });
});
