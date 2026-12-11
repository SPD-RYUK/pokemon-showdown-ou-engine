import { describe, expect, it } from 'vitest';
import { buildPairedManifest, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { compareArms } from '../src/report/matching.js';
import type { BattleRow } from '../src/storage/sqlite.js';

const team = (id: string): TeamRef => ({ id, text: `${id} team`, hash: `hash-${id}`, source: `${id}.txt` });

function manifestFor(batchId: string, pilotPolicyId: string, pairs: number, experimentId = 'exp-test'): BatchManifest {
  return buildPairedManifest({
    batchId,
    experimentId,
    pairs,
    baseSeed: 42,
    workers: 1,
    createdAt: '2026-01-01T00:00:00.000Z',
    p1: { name: 'Pilot', team: team('offense'), policyId: pilotPolicyId, policyVersion: '1.0.0' },
    p2: { name: 'Opponent', team: team('balance'), policyId: 'greedy-damage', policyVersion: '1.0.0' },
  });
}

/**
 * Rows exactly as stored for a manifest. `winnerFor(battleIndex, pilotSide)`
 * returns the winning slot ('p1' | 'p2' | 'tie').
 */
function rowsFor(
  manifest: BatchManifest,
  winnerFor: (index: number, pilotSide: 'p1' | 'p2') => 'p1' | 'p2' | 'tie',
): BattleRow[] {
  return manifest.battles.map(battle => {
    const pilotSide: 'p1' | 'p2' = battle.p1.name === 'Pilot' ? 'p1' : 'p2';
    const winner = winnerFor(battle.index, pilotSide);
    return {
      id: battle.id,
      batchId: manifest.batchId,
      index: battle.index,
      matchupId: battle.matchupId!,
      status: 'completed',
      seed: battle.seed,
      p1: battle.p1,
      p2: battle.p2,
      winner,
      turns: 5,
      result: {
        id: battle.id,
        format: manifest.format,
        seed: battle.seed,
        winner,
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
    } as BattleRow;
  });
}

const compare = (candidateRows: BattleRow[], incumbentRows: BattleRow[], candidateManifest: BatchManifest, incumbentManifest: BatchManifest) =>
  compareArms(candidateRows, incumbentRows, {
    candidateManifest,
    incumbentManifest,
    pilotPolicyId: 'positional-heuristic',
    candidatePolicyId: 'search-oneturn',
  });

describe('compareArms against frozen manifests', () => {
  it('computes one candidate-minus-incumbent difference per side-swapped pair', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 1);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 1);
    const incumbent = rowsFor(incumbentManifest, (_i, pilotSide) => (pilotSide === 'p1' ? 'p1' : 'p1')); // wins o0, loses o1 → 0.5
    const candidate = rowsFor(candidateManifest, (_i, pilotSide) => pilotSide); // wins both → 1.0

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.complete).toBe(true);
    expect(comparison.pairs).toEqual([{ pairIndex: 0, candidateScore: 1, incumbentScore: 0.5, diff: 0.5 }]);
    expect(comparison.diffs).toEqual([0.5]);
    expect(comparison.counts).toMatchObject({ expectedPairs: 1, completePairs: 1, matchedBattles: 4 });
  });

  it('is invariant to row order', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 3);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 3);
    const incumbent = rowsFor(incumbentManifest, (i, pilotSide) => (i % 3 === 0 ? pilotSide : 'tie'));
    const candidate = rowsFor(candidateManifest, (i, pilotSide) => (i % 2 === 0 ? pilotSide : pilotSide === 'p1' ? 'p2' : 'p1'));

    const ordered = compare(candidate, incumbent, candidateManifest, incumbentManifest);
    const shuffled = compare([...candidate].reverse(), [...incumbent].reverse(), candidateManifest, incumbentManifest);

    expect(shuffled).toEqual(ordered);
    expect(ordered.complete).toBe(true);
  });

  it('withholds completeness when both orientations of one pair are removed from both arms (19 of 20)', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 20);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 20);
    const incumbent = rowsFor(incumbentManifest, (_i, pilotSide) => pilotSide).filter(row => Math.floor(row.index / 2) !== 7);
    const candidate = rowsFor(candidateManifest, (_i, pilotSide) => pilotSide).filter(row => Math.floor(row.index / 2) !== 7);

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.complete).toBe(false);
    expect(comparison.counts).toMatchObject({ expectedPairs: 20, completePairs: 19, candidateBattles: 38, incumbentBattles: 38 });
    expect(comparison.problems.missing).toContain('candidate missing m7-o0');
    expect(comparison.problems.missing).toContain('incumbent missing m7-o1');
  });

  it('fails when one pilot policy seed is altered in both arms (manifests preserved)', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 2);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 2);
    const tamper = (rows: BattleRow[]) =>
      rows.map(row =>
        row.index === 0 ? { ...row, p1: { ...row.p1, policySeed: row.p1.policySeed + 1 } } : row,
      );
    const candidate = tamper(rowsFor(candidateManifest, (_i, s) => s));
    const incumbent = tamper(rowsFor(incumbentManifest, (_i, s) => s));

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.complete).toBe(false);
    expect(comparison.problems.manifestMismatches.some(problem => problem.includes('m0-o0') && problem.includes('policySeed'))).toBe(true);
  });

  it('fails when one opponent policy seed is altered in both arms (manifests preserved)', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 2);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 2);
    const tamper = (rows: BattleRow[]) =>
      rows.map(row =>
        row.index === 1 ? { ...row, p1: { ...row.p1, policySeed: row.p1.policySeed + 1 } } : row,
      );
    // Index 1 is the swapped battle: p1 is the opponent seat.
    const candidate = tamper(rowsFor(candidateManifest, (_i, s) => s));
    const incumbent = tamper(rowsFor(incumbentManifest, (_i, s) => s));

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.complete).toBe(false);
    expect(comparison.problems.manifestMismatches.some(problem => problem.includes('m0-o1') && problem.includes('policySeed'))).toBe(true);
  });

  it('fails when the same simulator seed is altered in both arms (manifests preserved)', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 2);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 2);
    const tamper = (rows: BattleRow[]) =>
      rows.map(row => (row.index === 2 ? { ...row, seed: [9, 9, 9, 9] as BattleRow['seed'] } : row));
    const candidate = tamper(rowsFor(candidateManifest, (_i, s) => s));
    const incumbent = tamper(rowsFor(incumbentManifest, (_i, s) => s));

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.complete).toBe(false);
    expect(comparison.problems.manifestMismatches.some(problem => problem.includes('m1-o0') && problem.includes('seed'))).toBe(true);
  });

  it('fails when the manifests themselves disagree on a seed', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 1);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 1, 'exp-other');
    const candidate = rowsFor(candidateManifest, (_i, s) => s);
    const incumbent = rowsFor(incumbentManifest, (_i, s) => s);

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.complete).toBe(false);
    expect(comparison.problems.manifestMismatches.length).toBeGreaterThan(0);
  });

  it('detects duplicate rows and failed rows', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 1);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 1);
    const candidate = rowsFor(candidateManifest, (_i, s) => s);
    const duplicate = compare([...candidate, candidate[0]!], rowsFor(incumbentManifest, (_i, s) => s), candidateManifest, incumbentManifest);
    expect(duplicate.complete).toBe(false);
    expect(duplicate.problems.duplicate.length).toBeGreaterThan(0);

    const failedRows = rowsFor(candidateManifest, (_i, s) => s).map((row, i) =>
      i === 0 ? { ...row, status: 'failed' as const, result: undefined } : row,
    );
    const failed = compare(failedRows, rowsFor(incumbentManifest, (_i, s) => s), candidateManifest, incumbentManifest);
    expect(failed.complete).toBe(false);
    expect(failed.problems.failed.length).toBeGreaterThan(0);
  });

  it('scores by scheduled pilot role even when both seats share a policy', () => {
    const shared = (batchId: string) =>
      buildPairedManifest({
        batchId,
        experimentId: 'exp-shared',
        pairs: 1,
        baseSeed: 42,
        workers: 1,
        createdAt: '2026-01-01T00:00:00.000Z',
        p1: { name: 'Pilot', team: team('offense'), policyId: 'random-legal', policyVersion: '1.0.0' },
        p2: { name: 'Opponent', team: team('balance'), policyId: 'random-legal', policyVersion: '1.0.0' },
      });
    const incumbentManifest = shared('inc');
    const candidateManifest = shared('chal');
    const incumbent = rowsFor(incumbentManifest, () => 'p1'); // pilot wins o0, loses o1 → 0.5
    const candidate = rowsFor(candidateManifest, (_i, pilotSide) => pilotSide); // pilot wins both → 1.0

    const comparison = compareArms(candidate, incumbent, {
      candidateManifest,
      incumbentManifest,
      pilotPolicyId: 'random-legal',
      candidatePolicyId: 'random-legal',
    });

    expect(comparison.complete).toBe(true);
    expect(comparison.pairs).toEqual([{ pairIndex: 0, candidateScore: 1, incumbentScore: 0.5, diff: 0.5 }]);
  });

  it('counts ties as half a win in pair scores', () => {
    const incumbentManifest = manifestFor('inc', 'positional-heuristic', 1);
    const candidateManifest = manifestFor('chal', 'search-oneturn', 1);
    const incumbent = rowsFor(incumbentManifest, () => 'tie');
    const candidate = rowsFor(candidateManifest, (_i, s) => s);

    const comparison = compare(candidate, incumbent, candidateManifest, incumbentManifest);

    expect(comparison.pairs[0]).toMatchObject({ candidateScore: 1, incumbentScore: 0.5, diff: 0.5 });
  });
});
