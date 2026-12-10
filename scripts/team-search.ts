/**
 * Section 2 team-generation experiment.
 *
 * Evolutionary search over legal teams with the pilot frozen, then an
 * equal-budget comparison of the best generated challenger against the
 * strongest curated team on fresh opponents and seeds.
 *
 * Usage: npm run team-search
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { policyVersion } from '../src/policies/index.js';
import { pilotScore } from '../src/report/benchmark.js';
import { pairedInterval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore, type BattleRow } from '../src/storage/sqlite.js';
import { defaultPools, evolveTeams, screenTeam, type TeamCandidate } from '../src/team/evolution.js';

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const OUT_DIR = 'data/runs/team-search';
const CREATED_AT = '2026-12-11T00:00:00.000Z';
const PILOT = 'positional-heuristic';
const OPPONENT_POLICY = 'greedy-damage';
const POPULATION = 20;
const GENERATIONS = 2;
const SURVIVORS = 4;
const PAIRS_PER_EVALUATION = 2;
const FINAL_PAIRS = 20;

const store = new ResultsStore(DB_PATH);
const curated = [
  loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  loadTeamRef('balance', 'data/teams/curated/balance.txt'),
  loadTeamRef('stall', 'data/teams/curated/stall.txt'),
];
const pools = defaultPools();
const searchOpponent = curated[0]!; // offense during search
const finalOpponent = curated[1]!; // balance on fresh final evaluation
const pilotVersion = policyVersion(PILOT);

function asRef(candidate: TeamCandidate): TeamRef {
  return { id: candidate.id, text: candidate.text, hash: candidate.hash, source: 'generated' };
}

/** Mean pilot score per seed pair for one batch. */
function pairScores(batchId: string): number[] {
  const bySeed = new Map<string, BattleRow[]>();
  for (const row of store.completedBattles(batchId)) {
    const key = row.seed.join(',');
    bySeed.set(key, [...(bySeed.get(key) ?? []), row]);
  }
  return [...bySeed.values()]
    .filter(group => group.length === 2)
    .map(group => group.reduce((sum, row) => sum + pilotScore(row, PILOT), 0) / group.length);
}

async function evaluateVs(
  team: TeamRef,
  opponent: TeamRef,
  options: { batchId: string; pairs: number; baseSeed: number },
): Promise<number[]> {
  const manifest = buildPairedManifest({
    batchId: options.batchId,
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
  return pairScores(options.batchId);
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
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
    const scores = await evaluateVs(asRef(candidate), searchOpponent, {
      batchId: `ts-g${generation}-${candidate.id}`,
      pairs: PAIRS_PER_EVALUATION,
      baseSeed: 5000 + generation,
    });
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

// Equal-budget final evaluation: every finalist gets the same pairs, seeds and
// opponent. Pair k shares the simulator seed across finalists, so team scores
// can be differenced pair by pair.
const finalists: TeamRef[] = [...curated, asRef(champion)];
const finalScores = new Map<string, number[]>();
for (const team of finalists) {
  finalScores.set(
    team.id,
    await evaluateVs(team, finalOpponent, { batchId: `ts-final-${team.id}`, pairs: FINAL_PAIRS, baseSeed: 7777 }),
  );
}

const ranked = [...finalScores.entries()]
  .map(([id, scores]) => ({ id, mean: mean(scores) }))
  .sort((a, b) => b.mean - a.mean);
const bestCurated = ranked.find(entry => entry.id !== champion.id)!;
const championScores = finalScores.get(champion.id)!;
const curatedScores = finalScores.get(bestCurated.id)!;
const pairedDiffs = championScores.map((score, index) => score - (curatedScores[index] ?? 0));
const interval = pairedInterval(pairedDiffs);

const decision = {
  pilot: `${PILOT}@${pilotVersion}`,
  opponent: { policy: OPPONENT_POLICY, team: finalOpponent.id },
  seeds: { baseSeed: 7777, pairs: FINAL_PAIRS },
  finalists: ranked,
  matchupTable: Object.fromEntries(
    finalists.map(team => [
      team.id,
      { pairs: FINAL_PAIRS, battles: FINAL_PAIRS * 2, mean: mean(finalScores.get(team.id)!), pairScores: finalScores.get(team.id) },
    ]),
  ),
  champion: { id: champion.id, mean: mean(championScores) },
  bestCurated: { id: bestCurated.id, mean: bestCurated.mean },
  worstPerformingMatchups: ranked.filter(entry => entry.id !== champion.id).slice(0, 2),
  pairedDiff: interval,
  promoted: interval.lower > 0,
};
writeFileSync(join(OUT_DIR, 'decision.json'), `${JSON.stringify(decision, null, 2)}\n`);

console.log(`team search: ${POPULATION} teams x ${GENERATIONS} generations, pilot ${PILOT}@${pilotVersion}`);
for (const generation of result.generations) {
  console.log(
    `  gen ${generation.generation}: best ${generation.survivors[0]!.score.toFixed(3)} ` +
      `survivors ${generation.survivors.map(entry => entry.candidate.id).join(',')} ` +
      `mutations ${generation.mutations.length} (${new Set(generation.mutations.map(m => m.kind)).size} kinds)`,
  );
}
console.log(`champion ${champion.id} screen=${JSON.stringify(championScreen)}`);
console.log(`final: ${ranked.map(entry => `${entry.id}=${entry.mean.toFixed(3)}`).join(' ')}`);
console.log(
  `promotion: ${decision.promoted ? 'PROMOTED' : 'NOT PROMOTED'} champion ${champion.id} vs ${bestCurated.id} ` +
    `diff ${interval.mean.toFixed(3)} [${interval.lower.toFixed(3)}, ${interval.upper.toFixed(3)}]`,
);

store.close();
