import type { PlayerId } from '../engine/types.js';
import type { BatchManifest, ScheduledBattle, ScheduledPlayer } from '../schedule/manifest.js';
import type { BattleRow } from '../storage/sqlite.js';

/** Battle score for the pilot: win 1, tie 0.5, loss 0. */
export function pilotScore(row: BattleRow, pilotId: string): number {
  const winner = row.result?.winner ?? null;
  if (winner === 'tie') return 0.5;
  if (row.p1.policyId === pilotId) return winner === 'p1' ? 1 : 0;
  if (row.p2.policyId === pilotId) return winner === 'p2' ? 1 : 0;
  throw new Error(`Battle ${row.id} does not include pilot ${pilotId}`);
}

/** Score from the scheduled pilot side (unambiguous even when both seats share a policy). */
export function scoreByPilotSide(row: BattleRow, pilotSide: PlayerId): number {
  const winner = row.result?.winner ?? null;
  if (winner === 'tie') return 0.5;
  return winner === pilotSide ? 1 : 0;
}

/**
 * Scheduled pilot side for one manifest battle.
 *
 * Experiments name the seats `Pilot`/`Opponent`, which keeps the pilot role
 * identifiable even when both seats run the same policy. Policy id is the
 * fallback for manifests built without role names.
 */
export function pilotSideFromManifestBattle(battle: ScheduledBattle, pilotPolicyId: string): PlayerId | null {
  const named = [battle.p1.name === 'Pilot', battle.p2.name === 'Pilot'];
  if (named[0] !== named[1]) return named[0] ? 'p1' : 'p2';
  const byPolicy = [battle.p1.policyId === pilotPolicyId, battle.p2.policyId === pilotPolicyId];
  if (byPolicy[0] !== byPolicy[1]) return byPolicy[0] ? 'p1' : 'p2';
  return null;
}

export interface MatchupProblems {
  missing: string[];
  duplicate: string[];
  failed: string[];
  seedMismatches: string[];
  manifestMismatches: string[];
}

export interface PairComparison {
  pairIndex: number;
  candidateScore: number;
  incumbentScore: number;
  diff: number;
}

export interface ArmComparison {
  /** True only when every scheduled matchup matched its manifest and counterpart exactly. */
  complete: boolean;
  pairs: PairComparison[];
  /** One candidate-minus-incumbent difference per complete side-swapped pair, in pair order. */
  diffs: number[];
  problems: MatchupProblems;
  counts: {
    candidateBattles: number;
    incumbentBattles: number;
    matchedBattles: number;
    completePairs: number;
    expectedPairs: number;
  };
}

interface ArmData {
  manifest: BatchManifest;
  pilotPolicyId: string;
  byMatchup: Map<string, ScheduledBattle>;
  rowsByMatchup: Map<string, BattleRow>;
}

function teamHash(manifest: BatchManifest, teamId: string): string {
  return manifest.teams[teamId]?.hash ?? `missing:${teamId}`;
}

function pilotSlot(manifest: BatchManifest, battle: ScheduledBattle, pilotPolicyId: string): ScheduledPlayer | null {
  const side = pilotSideFromManifestBattle(battle, pilotPolicyId);
  return side === 'p1' ? battle.p1 : side === 'p2' ? battle.p2 : null;
}

function opponentSlot(manifest: BatchManifest, battle: ScheduledBattle, pilotPolicyId: string): ScheduledPlayer | null {
  const side = pilotSideFromManifestBattle(battle, pilotPolicyId);
  return side === 'p1' ? battle.p2 : side === 'p2' ? battle.p1 : null;
}

function pairIndexOf(battle: ScheduledBattle): number {
  return Math.floor(battle.index / 2);
}

/** Verify both manifests froze the same schedule (pilot policy/team may differ). */
function checkManifestAgreement(candidate: ArmData, incumbent: ArmData, problems: string[]): void {
  const a = candidate.manifest;
  const b = incumbent.manifest;
  if (a.experimentId && b.experimentId && a.experimentId !== b.experimentId) {
    problems.push(`manifest experimentId: candidate=${a.experimentId} incumbent=${b.experimentId}`);
  }
  if (a.format !== b.format) problems.push(`manifest field format: candidate=${a.format} incumbent=${b.format}`);

  const matchups = new Set([...candidate.byMatchup.keys(), ...incumbent.byMatchup.keys()]);
  for (const matchupId of [...matchups].sort()) {
    const candBattle = candidate.byMatchup.get(matchupId);
    const incBattle = incumbent.byMatchup.get(matchupId);
    if (!candBattle || !incBattle) {
      problems.push(`${matchupId} manifest presence: candidate=${!!candBattle} incumbent=${!!incBattle}`);
      continue;
    }
    const check = (field: string, candValue: unknown, incValue: unknown) => {
      if (candValue !== incValue) {
        problems.push(`${matchupId} field ${field}: candidate=${String(candValue)} incumbent=${String(incValue)}`);
      }
    };
    check('seed', candBattle.seed.join(','), incBattle.seed.join(','));
    const candPilot = pilotSlot(a, candBattle, candidate.pilotPolicyId);
    const incPilot = pilotSlot(b, incBattle, incumbent.pilotPolicyId);
    const candOpp = opponentSlot(a, candBattle, candidate.pilotPolicyId);
    const incOpp = opponentSlot(b, incBattle, incumbent.pilotPolicyId);
    check('pilotSide', candPilot ? pilotSideFromManifestBattle(candBattle, candidate.pilotPolicyId) : null,
      incPilot ? pilotSideFromManifestBattle(incBattle, incumbent.pilotPolicyId) : null);
    check('pilotPolicySeed', candPilot?.policySeed, incPilot?.policySeed);
    check('opponentPolicyId', candOpp?.policyId, incOpp?.policyId);
    check('opponentPolicyVersion', candOpp?.policyVersion, incOpp?.policyVersion);
    check('opponentPolicySeed', candOpp?.policySeed, incOpp?.policySeed);
    check('opponentTeamId', candOpp?.teamId, incOpp?.teamId);
    check('opponentTeamHash', candOpp && teamHash(a, candOpp.teamId), incOpp && teamHash(b, incOpp.teamId));
  }
}

/** Verify each observed row against its own arm's frozen manifest battle. */
function checkRowsAgainstManifest(arm: ArmData, label: string, problems: string[]): Map<string, BattleRow> {
  const valid = new Map<string, BattleRow>();
  const seen = new Map<string, string>();
  for (const row of arm.rowsByMatchup.values()) {
    const battle = arm.byMatchup.get(row.matchupId);
    if (!battle) {
      problems.push(`${label} ${row.matchupId} ${row.id} field matchupId: no such scheduled matchup`);
      continue;
    }
    let ok = true;
    const check = (field: string, rowValue: unknown, manifestValue: unknown) => {
      if (rowValue !== manifestValue) {
        problems.push(`${label} ${row.matchupId} ${row.id} field ${field}: row=${String(rowValue)} manifest=${String(manifestValue)}`);
        ok = false;
      }
    };
    check('index', row.index, battle.index);
    check('seed', row.seed.join(','), battle.seed.join(','));
    check('p1.teamId', row.p1.teamId, battle.p1.teamId);
    check('p1.policyId', row.p1.policyId, battle.p1.policyId);
    check('p1.policyVersion', row.p1.policyVersion, battle.p1.policyVersion);
    check('p1.policySeed', row.p1.policySeed, battle.p1.policySeed);
    check('p2.teamId', row.p2.teamId, battle.p2.teamId);
    check('p2.policyId', row.p2.policyId, battle.p2.policyId);
    check('p2.policyVersion', row.p2.policyVersion, battle.p2.policyVersion);
    check('p2.policySeed', row.p2.policySeed, battle.p2.policySeed);
    if (!ok) continue;
    if (seen.has(row.matchupId)) continue; // duplicate already reported by caller
    seen.set(row.matchupId, row.id);
    valid.set(row.matchupId, row);
  }
  return valid;
}

/**
 * Match candidate-arm rows to incumbent-arm rows against both frozen
 * manifests. Expected pairs and orientations come from the manifests, not
 * from whatever rows happen to be present: a matchup removed from both arms
 * still fails the audit. Any manifest disagreement, row-vs-manifest mismatch,
 * duplicate, missing or failed member makes the comparison incomplete.
 */
export function compareArms(
  candidateRows: BattleRow[],
  incumbentRows: BattleRow[],
  options: {
    candidateManifest: BatchManifest;
    incumbentManifest: BatchManifest;
    pilotPolicyId: string;
    candidatePolicyId?: string;
  },
): ArmComparison {
  const candidatePolicyId = options.candidatePolicyId ?? options.pilotPolicyId;
  const problems: MatchupProblems = { missing: [], duplicate: [], failed: [], seedMismatches: [], manifestMismatches: [] };

  const buildArm = (manifest: BatchManifest, pilotPolicyId: string, rows: BattleRow[], label: string): ArmData => {
    const byMatchup = new Map<string, ScheduledBattle>();
    for (const battle of manifest.battles) {
      const matchupId = battle.matchupId ?? `m${Math.floor(battle.index / 2)}-o${battle.index % 2}`;
      byMatchup.set(matchupId, battle);
    }
    const rowsByMatchup = new Map<string, BattleRow>();
    for (const row of rows) {
      if (row.status !== 'completed' || !row.result) {
        problems.failed.push(`${label} ${row.matchupId} ${row.id} (${row.status})`);
        continue;
      }
      if (rowsByMatchup.has(row.matchupId)) {
        problems.duplicate.push(`${label} ${row.matchupId} (${rowsByMatchup.get(row.matchupId)!.id}, ${row.id})`);
        continue;
      }
      rowsByMatchup.set(row.matchupId, row);
    }
    return { manifest, pilotPolicyId, byMatchup, rowsByMatchup };
  };

  const candidate = buildArm(options.candidateManifest, candidatePolicyId, candidateRows, 'candidate');
  const incumbent = buildArm(options.incumbentManifest, options.pilotPolicyId, incumbentRows, 'incumbent');

  checkManifestAgreement(candidate, incumbent, problems.manifestMismatches);
  const candidateValid = checkRowsAgainstManifest(candidate, 'candidate', problems.manifestMismatches);
  const incumbentValid = checkRowsAgainstManifest(incumbent, 'incumbent', problems.manifestMismatches);

  const expectedMatchups = new Set([...candidate.byMatchup.keys(), ...incumbent.byMatchup.keys()]);
  for (const matchupId of [...expectedMatchups].sort()) {
    if (!candidateValid.has(matchupId)) problems.missing.push(`candidate missing ${matchupId}`);
    if (!incumbentValid.has(matchupId)) problems.missing.push(`incumbent missing ${matchupId}`);
  }

  const scoreOf = (arm: ArmData, row: BattleRow): number => {
    const battle = arm.byMatchup.get(row.matchupId)!;
    const side = pilotSideFromManifestBattle(battle, arm.pilotPolicyId);
    if (!side) throw new Error(`Battle ${row.id} manifest ${arm.manifest.batchId} has no identifiable pilot side`);
    return scoreByPilotSide(row, side);
  };

  const expectedPairIndexes = new Set<number>();
  for (const battle of [...candidate.byMatchup.values(), ...incumbent.byMatchup.values()]) {
    expectedPairIndexes.add(pairIndexOf(battle));
  }

  const pairs: PairComparison[] = [];
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
  for (const pairIndex of [...expectedPairIndexes].sort((a, b) => a - b)) {
    const pairMatchups = [...expectedMatchups]
      .map(matchupId => candidate.byMatchup.get(matchupId) ?? incumbent.byMatchup.get(matchupId)!)
      .filter(battle => pairIndexOf(battle) === pairIndex);
    if (pairMatchups.length !== 2) continue;
    const collect = (arm: ArmData, valid: Map<string, BattleRow>) =>
      pairMatchups.map(battle => {
        const matchupId = battle.matchupId ?? `m${pairIndexOf(battle)}-o${battle.index % 2}`;
        const row = valid.get(matchupId);
        return row ? scoreOf(arm, row) : null;
      });
    const candScores = collect(candidate, candidateValid);
    const incScores = collect(incumbent, incumbentValid);
    if (candScores.some(score => score === null) || incScores.some(score => score === null)) continue;
    const candidateScore = mean(candScores as number[]);
    const incumbentScore = mean(incScores as number[]);
    pairs.push({ pairIndex, candidateScore, incumbentScore, diff: candidateScore - incumbentScore });
  }

  const matchedBattles = [...candidateValid.keys()].filter(matchupId => incumbentValid.has(matchupId)).length * 2;
  problems.missing.sort();
  problems.duplicate.sort();
  problems.failed.sort();
  problems.seedMismatches.sort();
  problems.manifestMismatches.sort();

  const complete =
    problems.missing.length === 0 &&
    problems.duplicate.length === 0 &&
    problems.failed.length === 0 &&
    problems.seedMismatches.length === 0 &&
    problems.manifestMismatches.length === 0 &&
    pairs.length === expectedPairIndexes.size &&
    expectedPairIndexes.size > 0;

  return {
    complete,
    pairs,
    diffs: pairs.map(pair => pair.diff),
    problems,
    counts: {
      candidateBattles: candidateRows.length,
      incumbentBattles: incumbentRows.length,
      matchedBattles,
      completePairs: pairs.length,
      expectedPairs: expectedPairIndexes.size,
    },
  };
}
