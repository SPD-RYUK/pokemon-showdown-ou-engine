/**
 * Section 3 pilot experiment: positional heuristic vs one-turn search under an
 * equal (and generous) deadline. Same teams, same simulator seeds, same policy
 * seeds per pair; only the policy implementation differs.
 *
 * Usage: npm run pilot-compare
 */
import { deriveSeed } from '../src/engine/prng.js';
import { policyVersion } from '../src/policies/index.js';
import { pilotScore } from '../src/report/benchmark.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore, type BattleRow } from '../src/storage/sqlite.js';

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const CREATED_AT = '2026-12-11T00:00:00.000Z';
const PAIRS = 10;
const BASE_SEED = 9300;
const OPPONENT_POLICY = 'greedy-damage';
const INCUMBENT = 'positional-heuristic';
const CHALLENGER = 'search-oneturn';
const ARCHETYPES = ['offense', 'balance'];
const OPPONENTS = ['greedy-damage', 'random-legal'];

const store = new ResultsStore(DB_PATH);
const teams: Record<string, TeamRef> = {
  offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
};

/** Same policy seeds for every run: the policy is the only changed variable. */
function pinPolicySeeds(manifest: BatchManifest): void {
  for (const battle of manifest.battles) {
    const pair = Math.floor(battle.index / 2);
    battle.p1.policySeed = deriveSeed(manifest.baseSeed, pair, 'slot1');
    battle.p2.policySeed = deriveSeed(manifest.baseSeed, pair, 'slot2');
  }
}

function pairScores(batchId: string, pilotId: string): number[] {
  const bySeed = new Map<string, BattleRow[]>();
  for (const row of store.completedBattles(batchId)) {
    const key = row.seed.join(',');
    bySeed.set(key, [...(bySeed.get(key) ?? []), row]);
  }
  return [...bySeed.values()]
    .filter(group => group.length === 2)
    .map(group => group.reduce((sum, row) => sum + pilotScore(row, pilotId), 0) / group.length);
}

async function runPilot(policyId: string, archetype: string, opponent: string): Promise<number[]> {
  const batchId = `pc-${policyId}__${archetype}__vs__${opponent}`;
  const manifest = buildPairedManifest({
    batchId,
    pairs: PAIRS,
    baseSeed: BASE_SEED,
    workers: 2,
    createdAt: CREATED_AT,
    p1: { name: 'Pilot', team: teams[archetype]!, policyId, policyVersion: policyVersion(policyId) },
    p2: { name: 'Opponent', team: teams[archetype]!, policyId: opponent, policyVersion: policyVersion(opponent) },
  });
  pinPolicySeeds(manifest);
  store.saveManifest(manifest);
  store.ensureBattles(manifest);
  await runBatch({ store, manifest, workers: 2 });
  return pairScores(batchId, policyId);
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const allDiffs: number[] = [];
const rows: Array<{ archetype: string; opponent: string; incumbent: number; challenger: number; diff: Interval }> = [];

for (const archetype of ARCHETYPES) {
  for (const opponent of OPPONENTS) {
    const incumbent = await runPilot(INCUMBENT, archetype, opponent);
    const challenger = await runPilot(CHALLENGER, archetype, opponent);
    const diffs = challenger.map((score, index) => score - (incumbent[index] ?? 0));
    allDiffs.push(...diffs);
    rows.push({ archetype, opponent, incumbent: mean(incumbent), challenger: mean(challenger), diff: pairedInterval(diffs) });
  }
}

const overall = pairedInterval(allDiffs);
console.log(`pilot comparison: ${INCUMBENT}@${policyVersion(INCUMBENT)} vs ${CHALLENGER}@${policyVersion(CHALLENGER)}`);
console.log(`design: ${PAIRS} pairs per cell, ${ARCHETYPES.length * OPPONENTS.length} cells, shared simulator and policy seeds, opponent ${OPPONENT_POLICY} baseline pool`);
for (const row of rows) {
  console.log(
    `${row.archetype} vs ${row.opponent}: incumbent ${row.incumbent.toFixed(3)} challenger ${row.challenger.toFixed(3)} ` +
      `diff ${row.diff.mean >= 0 ? '+' : ''}${row.diff.mean.toFixed(3)} [${row.diff.lower.toFixed(3)}, ${row.diff.upper.toFixed(3)}]`,
  );
}
console.log(
  `overall paired diff ${overall.mean >= 0 ? '+' : ''}${overall.mean.toFixed(3)} [${overall.lower.toFixed(3)}, ${overall.upper.toFixed(3)}] ` +
    `-> ${overall.lower > 0 ? 'KEEP search-oneturn (promoted)' : 'REJECT search-oneturn (no significant gain)'}`,
);
console.log('PPLX arm: not run (no OPENROUTER_API_KEY)');

store.close();
