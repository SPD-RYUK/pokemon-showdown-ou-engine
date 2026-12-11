/**
 * Section 2 team-generation experiment (repaired pairing).
 *
 * Development phase freezes the strongest curated team. Evolutionary search
 * then runs with the pilot frozen. Final phase compares the generated
 * champion against the frozen curated incumbent on a fresh paired schedule
 * (shared experiment identity, seeds and sides), one score difference per
 * side-swapped pair.
 *
 * Usage: npm run team-search   (POKESHOW_DB_PATH selects the database;
 * outputs are written beside it, never over another run's artifacts)
 */
import { dirname, join } from 'node:path';
import { mkdirSync, writeFileSync } from 'node:fs';
import { policyVersion } from '../src/policies/index.js';
import { compareArms, pilotScore } from '../src/report/matching.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore, type BattleRow } from '../src/storage/sqlite.js';
import { defaultPools, evolveTeams, screenTeam, type TeamCandidate } from '../src/team/evolution.js';

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const OUT_DIR = join(dirname(DB_PATH), 'team-search');
const CREATED_AT = '2026-12-11T00:00:00.000Z';
const PILOT = 'positional-heuristic';
const OPPONENT_POLICY = 'greedy-damage';
const POPULATION = 20;
const GENERATIONS = 2;
const SURVIVORS = 4;
const PAIRS_PER_EVALUATION = 2;
const DEV_PAIRS = 4;
const DEV_SEED = 6000;
const FINAL_PAIRS = 20;
const FINAL_SEED = 7777;

const store = new ResultsStore(DB_PATH);
const curated = [
  loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  loadTeamRef('balance', 'data/teams/curated/balance.txt'),
  loadTeamRef('stall', 'data/teams/curated/stall.txt'),
];
const pools = defaultPools();
const searchOpponent = curated[0]!; // offense during search (development data)
const finalOpponent = curated[2]!; // stall: held-out archetype for the final
const devOpponentTeams = [curated[0]!, curated[1]!];
const pilotVersion = policyVersion(PILOT);

function asRef(candidate: TeamCandidate): TeamRef {
  return { id: candidate.id, text: candidate.text, hash: candidate.hash, source: 'generated' };
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

/** Mean pilot score per side-swapped pair, in pair order; incomplete pairs are skipped and counted. */
function pairScoresFromRows(rows: BattleRow[]): { scores: number[]; failed: number } {
  const byPair = new Map<number, number[]>();
  let failed = 0;
  for (const row of rows) {
    if (row.status !== 'completed' || !row.result) {
      failed++;
      continue;
    }
    const pairIndex = Math.floor(row.index / 2);
    byPair.set(pairIndex, [...(byPair.get(pairIndex) ?? []), pilotScore(row, PILOT)]);
  }
  const scores = [...byPair.entries()]
    .filter(([, values]) => values.length === 2)
    .sort(([a], [b]) => a - b)
    .map(([, values]) => mean(values));
  return { scores, failed };
}

async function evaluateVs(
  team: TeamRef,
  opponent: TeamRef,
  options: { batchId: string; experimentId: string; pairs: number; baseSeed: number },
): Promise<{ rows: BattleRow[]; manifest: BatchManifest }> {
  const manifest = buildPairedManifest({
    batchId: options.batchId,
    experimentId: options.experimentId,
    pairs: options.pairs,
    baseSeed: options.baseSeed,
    workers: 2,
    createdAt: CREATED_AT,
    p1: { name: 'Pilot', team, policyId: PILOT, policyVersion: pilotVersion },
    p2: { name: 'Opponent', team: opponent, policyId: OPPONENT_POLICY, policyVersion: policyVersion(OPPONENT_POLICY) },
  });
  store.saveManifest(manifest);
  store.ensureBattles(manifest);
  await runBatch({ store, manifest, workers: 2 });
  return { rows: store.allBattles(options.batchId), manifest };
}

// --- Development: freeze the strongest curated team before any final schedule ---
const devTable: Array<{ teamId: string; meanScore: number; battles: number; complete: boolean }> = [];
for (const team of curated) {
  const scores: number[] = [];
  let battles = 0;
  let complete = true;
  for (const opponentTeam of devOpponentTeams) {
    const { rows } = await evaluateVs(team, opponentTeam, {
      batchId: `ts-dev-${team.id}__vs__${opponentTeam.id}`,
      experimentId: `ts-dev-${team.id}-vs-${opponentTeam.id}`,
      pairs: DEV_PAIRS,
      baseSeed: DEV_SEED,
    });
    battles += rows.length;
    const { scores: pairScores, failed } = pairScoresFromRows(rows);
    scores.push(...pairScores);
    if (failed > 0 || pairScores.length !== DEV_PAIRS) complete = false;
  }
  devTable.push({ teamId: team.id, meanScore: mean(scores), battles, complete });
}
const frozenIncumbent = [...devTable]
  .filter(entry => entry.complete)
  .sort((a, b) => b.meanScore - a.meanScore || a.teamId.localeCompare(b.teamId))[0]!;
const incumbentTeam = curated.find(team => team.id === frozenIncumbent.teamId)!;

const evaluationLog: Array<{ generation: number; candidate: string; score: number; screen: number }> = [];

const result = await evolveTeams({
  seed: 2026,
  populationSize: POPULATION,
  generations: GENERATIONS,
  survivors: SURVIVORS,
  minDistinctMutations: 5,
  initial: curated.map(team => team.text),
  pools,
  evaluate: async (candidate, generation) => {
    const { rows } = await evaluateVs(asRef(candidate), searchOpponent, {
      batchId: `ts-g${generation}-${candidate.id}`,
      experimentId: `ts-g${generation}`,
      pairs: PAIRS_PER_EVALUATION,
      baseSeed: 5000 + generation,
    });
    const { scores } = pairScoresFromRows(rows);
    const screen = screenTeam(candidate.text);
    const score = mean(scores) + screen.score / 1e6; // screen only breaks ties
    evaluationLog.push({ generation, candidate: candidate.id, score, screen: screen.score });
    return score;
  },
});

const champion = result.champion.candidate;
mkdirSync(OUT_DIR, { recursive: true });
writeFileSync(join(OUT_DIR, 'champion.txt'), champion.text);
const championScreen = screenTeam(champion.text);
writeFileSync(
  join(OUT_DIR, 'champion.json'),
  `${JSON.stringify(
    {
      champion: { id: champion.id, hash: champion.hash, pilot: PILOT, pilotVersion, generatedAt: CREATED_AT },
      screen: championScreen,
      searchScore: result.champion.score,
      searchOpponent: searchOpponent.id,
      devSelection: { table: devTable, frozenIncumbentTeamId: frozenIncumbent.teamId },
      generations: result.generations.map(generation => ({
        generation: generation.generation,
        survivors: generation.survivors.map(entry => ({ id: entry.candidate.id, score: entry.score })),
        mutations: generation.mutations.map(mutation => mutation.description),
        failedMutationKinds: generation.failedMutationKinds,
      })),
      evaluationLog,
    },
    null,
    2,
  )}\n`,
);

// --- Final: champion vs frozen incumbent on one fresh paired schedule ---
const championArm = await evaluateVs(asRef(champion), finalOpponent, {
  batchId: `ts-final-${champion.id}`,
  experimentId: 'ts-final',
  pairs: FINAL_PAIRS,
  baseSeed: FINAL_SEED,
});
const incumbentArm = await evaluateVs(incumbentTeam, finalOpponent, {
  batchId: `ts-final-${incumbentTeam.id}`,
  experimentId: 'ts-final',
  pairs: FINAL_PAIRS,
  baseSeed: FINAL_SEED,
});
const comparison = compareArms(championArm.rows, incumbentArm.rows, {
  candidateManifest: championArm.manifest,
  incumbentManifest: incumbentArm.manifest,
  pilotPolicyId: PILOT,
});
const interval = unbounded(comparison.diffs);
const candidateMean = mean(comparison.pairs.map(pair => pair.candidateScore));
const incumbentMean = mean(comparison.pairs.map(pair => pair.incumbentScore));

const decision = {
  pilot: `${PILOT}@${pilotVersion}`,
  devSelection: {
    table: devTable,
    frozenIncumbentTeamId: frozenIncumbent.teamId,
    opponentTeams: devOpponentTeams.map(team => team.id),
    opponentPolicy: OPPONENT_POLICY,
    pairsPerPairing: DEV_PAIRS,
    baseSeed: DEV_SEED,
  },
  final: {
    opponent: { policy: OPPONENT_POLICY, team: finalOpponent.id },
    seeds: { baseSeed: FINAL_SEED, pairs: FINAL_PAIRS },
    experimentId: 'ts-final',
    candidateBatchId: `ts-final-${champion.id}`,
    incumbentBatchId: `ts-final-${incumbentTeam.id}`,
    audit: {
      complete: comparison.complete,
      problems: comparison.problems,
      counts: comparison.counts,
    },
    matchupTable: comparison.pairs.map(pair => ({
      pairIndex: pair.pairIndex,
      candidateScore: pair.candidateScore,
      incumbentScore: pair.incumbentScore,
      diff: pair.diff,
    })),
    champion: { id: champion.id, mean: candidateMean },
    incumbent: { id: incumbentTeam.id, mean: incumbentMean },
    worstOpponentMatchup: {
      opponentTeam: finalOpponent.id,
      opponentPolicy: OPPONENT_POLICY,
      candidateMean,
      incumbentMean,
    },
    pairedDiff: interval,
    promoted: comparison.complete && interval.lower > 0,
  },
};
writeFileSync(join(OUT_DIR, 'decision.json'), `${JSON.stringify(decision, null, 2)}\n`);

console.log(`team search: ${POPULATION} teams x ${GENERATIONS} generations, pilot ${PILOT}@${pilotVersion}`);
console.log(
  `development freeze: ${devTable.map(entry => `${entry.teamId}=${entry.meanScore.toFixed(3)}`).join(' ')} -> incumbent ${frozenIncumbent.teamId}`,
);
for (const generation of result.generations) {
  console.log(
    `  gen ${generation.generation}: best ${generation.survivors[0]!.score.toFixed(3)} ` +
      `survivors ${generation.survivors.map(entry => entry.candidate.id).join(',')} ` +
      `mutations ${generation.mutations.length} (${new Set(generation.mutations.map(m => m.kind)).size} kinds)`,
  );
}
console.log(`champion ${champion.id} screen=${JSON.stringify(championScreen)}`);
console.log(
  `pairing audit: complete=${comparison.complete} pairs=${comparison.counts.completePairs}/${comparison.counts.expectedPairs} ` +
    `matchedBattles=${comparison.counts.matchedBattles} missing=${comparison.problems.missing.length} ` +
    `duplicate=${comparison.problems.duplicate.length} failed=${comparison.problems.failed.length} ` +
    `seedMismatches=${comparison.problems.seedMismatches.length}`,
);
console.log(
  `final vs ${finalOpponent.id}: champion ${candidateMean.toFixed(3)} incumbent ${incumbentTeam.id} ${incumbentMean.toFixed(3)}`,
);
console.log(
  `promotion: ${decision.final.promoted ? 'PROMOTED' : 'NOT PROMOTED'} champion ${champion.id} vs ${incumbentTeam.id} ` +
    `diff ${interval.mean.toFixed(3)} [${interval.lower.toFixed(3)}, ${interval.upper.toFixed(3)}]`,
);

store.close();
process.exitCode = comparison.complete ? 0 : 1;
