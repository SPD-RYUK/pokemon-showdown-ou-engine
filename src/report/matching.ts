import type { PlayerId } from '../engine/types.js';
import type { BattleRow } from '../storage/sqlite.js';

/** Battle score for the pilot: win 1, tie 0.5, loss 0. */
export function pilotScore(row: BattleRow, pilotId: string): number {
  const winner = row.result?.winner ?? null;
  if (winner === 'tie') return 0.5;
  if (row.p1.policyId === pilotId) return winner === 'p1' ? 1 : 0;
  if (row.p2.policyId === pilotId) return winner === 'p2' ? 1 : 0;
  throw new Error(`Battle ${row.id} does not include pilot ${pilotId}`);
}

function pilotSideOf(row: BattleRow, pilotId: string): PlayerId {
  const p1 = row.p1.policyId === pilotId;
  const p2 = row.p2.policyId === pilotId;
  if (p1 && p2) throw new Error(`Battle ${row.id} has ${pilotId} on both sides; matchup is ambiguous`);
  if (p1) return 'p1';
  if (p2) return 'p2';
  throw new Error(`Battle ${row.id} does not include pilot ${pilotId}`);
}

export interface MatchupProblem {
  missing: string[];
  duplicate: string[];
  failed: string[];
  seedMismatches: string[];
}

export interface PairComparison {
  pairIndex: number;
  candidateScore: number;
  incumbentScore: number;
  diff: number;
}

export interface ArmComparison {
  /** True only when every scheduled matchup matched exactly across arms. */
  complete: boolean;
  pairs: PairComparison[];
  /** One candidate-minus-incumbent difference per complete side-swapped pair, in pair order. */
  diffs: number[];
  problems: MatchupProblem;
  counts: {
    candidateBattles: number;
    incumbentBattles: number;
    matchedBattles: number;
    completePairs: number;
    expectedPairs: number;
  };
}

interface KeyedRow {
  row: BattleRow;
  key: string;
  seedlessKey: string;
  pairIndex: number;
  orientation: number;
  score: number;
}

function keyOf(row: BattleRow, pilotId: string): { key: string; seedlessKey: string } {
  const side = pilotSideOf(row, pilotId);
  const opponent = side === 'p1' ? row.p2 : row.p1;
  const seed = row.seed.join(',');
  const rest = `${row.matchupId}|${side}|${opponent.policyId}|${opponent.teamId}`;
  return { key: `${rest}|${seed}`, seedlessKey: rest };
}

function indexArm(
  rows: BattleRow[],
  pilotId: string,
  label: string,
  failures: string[],
  duplicates: string[],
): Map<string, KeyedRow> {
  const map = new Map<string, KeyedRow>();
  for (const row of rows) {
    if (row.status !== 'completed' || !row.result) {
      failures.push(`${label}: ${row.id} (${row.status})`);
      continue;
    }
    const { key, seedlessKey } = keyOf(row, pilotId);
    const existing = map.get(key);
    if (existing) {
      duplicates.push(`${label}: ${key} (${existing.row.id}, ${row.id})`);
      continue;
    }
    map.set(key, {
      row,
      key,
      seedlessKey,
      pairIndex: Math.floor(row.index / 2),
      orientation: row.index % 2,
      score: pilotScore(row, pilotId),
    });
  }
  return map;
}

/**
 * Match candidate-arm rows to incumbent-arm rows by scheduled matchup, seed
 * and side. The pilot's own policy/team is the experimental variable and is
 * not part of the key; opponent identity, side assignment and simulator seed
 * are frozen and must match exactly.
 *
 * Duplicate, missing, failed or seed-mismatched members make the comparison
 * incomplete; callers must withhold promotion in that case.
 */
export function compareArms(
  candidateRows: BattleRow[],
  incumbentRows: BattleRow[],
  options: { pilotPolicyId: string; candidatePolicyId?: string },
): ArmComparison {
  const failed: string[] = [];
  const duplicate: string[] = [];
  const candidate = indexArm(candidateRows, options.candidatePolicyId ?? options.pilotPolicyId, 'candidate', failed, duplicate);
  const incumbent = indexArm(incumbentRows, options.pilotPolicyId, 'incumbent', failed, duplicate);

  const missing: string[] = [];
  for (const key of candidate.keys()) if (!incumbent.has(key)) missing.push(`incumbent missing ${key}`);
  for (const key of incumbent.keys()) if (!candidate.has(key)) missing.push(`candidate missing ${key}`);
  missing.sort();

  const seedMismatches: string[] = [];
  const candidateBySeedless = new Map([...candidate.values()].map(entry => [entry.seedlessKey, entry]));
  const incumbentBySeedless = new Map([...incumbent.values()].map(entry => [entry.seedlessKey, entry]));
  for (const [seedless, entry] of candidateBySeedless) {
    const other = incumbentBySeedless.get(seedless);
    if (other && other.row.seed.join(',') !== entry.row.seed.join(',')) {
      seedMismatches.push(`${seedless}: candidate seed ${entry.row.seed.join(',')} vs incumbent seed ${other.row.seed.join(',')}`);
    }
  }
  seedMismatches.sort();

  const matchedKeys = [...candidate.keys()].filter(key => incumbent.has(key));
  const byPair = new Map<number, { candidate: KeyedRow[]; incumbent: KeyedRow[] }>();
  for (const key of matchedKeys) {
    const cand = candidate.get(key)!;
    const inc = incumbent.get(key)!;
    const group = byPair.get(cand.pairIndex) ?? { candidate: [], incumbent: [] };
    group.candidate.push(cand);
    group.incumbent.push(inc);
    byPair.set(cand.pairIndex, group);
  }

  const allPairIndexes = new Set<number>([
    ...[...candidate.values()].map(entry => entry.pairIndex),
    ...[...incumbent.values()].map(entry => entry.pairIndex),
  ]);
  const pairs: PairComparison[] = [];
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
  for (const pairIndex of [...allPairIndexes].sort((a, b) => a - b)) {
    const group = byPair.get(pairIndex);
    if (!group) continue;
    const orientations = new Set(group.candidate.map(entry => entry.orientation));
    if (group.candidate.length !== 2 || group.incumbent.length !== 2 || orientations.size !== 2) continue;
    const candidateScore = mean(group.candidate.map(entry => entry.score));
    const incumbentScore = mean(group.incumbent.map(entry => entry.score));
    pairs.push({ pairIndex, candidateScore, incumbentScore, diff: candidateScore - incumbentScore });
  }

  const complete =
    failed.length === 0 &&
    duplicate.length === 0 &&
    missing.length === 0 &&
    seedMismatches.length === 0 &&
    pairs.length === allPairIndexes.size &&
    allPairIndexes.size > 0;

  return {
    complete,
    pairs,
    diffs: pairs.map(pair => pair.diff),
    problems: { missing, duplicate, failed, seedMismatches },
    counts: {
      candidateBattles: candidateRows.length,
      incumbentBattles: incumbentRows.length,
      matchedBattles: matchedKeys.length * 2,
      completePairs: pairs.length,
      expectedPairs: allPairIndexes.size,
    },
  };
}
