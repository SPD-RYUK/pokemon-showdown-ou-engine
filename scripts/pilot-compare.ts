/**
 * Section 3 pilot experiment (repaired pairing).
 *
 * Development phase freezes the incumbent pilot (strongest baseline on
 * development matches). Final phase compares the challenger against that
 * incumbent on fresh paired schedules: identical opponent, side assignment,
 * simulator seeds and role-based policy seeds across arms.
 *
 * The challenger `search-oneturn@1.1.0` is, by actual behavior, an
 * item-sampling static-evaluator policy: it samples hypothesized opponent
 * items and averages positional-evaluator scores. It performs no simulator
 * lookahead (that is assignment 7).
 *
 * Usage: npm run pilot-compare   (POKESHOW_DB_PATH selects the database)
 */
import { dirname, join } from 'node:path';
import { writeFileSync } from 'node:fs';
import { policyVersion } from '../src/policies/index.js';
import { compareArms, pilotScore } from '../src/report/matching.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const OUT_PATH = join(dirname(DB_PATH), 'pilot-compare.json');
const CREATED_AT = '2026-12-11T00:00:00.000Z';
const CHALLENGER = 'search-oneturn';
const CHALLENGER_BEHAVIOR =
  'item-sampling static-evaluator averaging over sampled opponent items; no simulator lookahead';
const BASELINES = ['positional-heuristic', 'greedy-damage', 'random-legal'];
const DEV_OPPONENTS = ['greedy-damage', 'random-legal'];
const DEV_PAIRS = 5;
const DEV_SEED = 9100;
const FINAL_PAIRS = 10;
const FINAL_SEED = 9300;
const ARCHETYPES = ['offense', 'balance'];

const store = new ResultsStore(DB_PATH);
const teams: Record<string, TeamRef> = {
  offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
};

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

async function runArm(options: {
  batchId: string;
  experimentId: string;
  pairs: number;
  baseSeed: number;
  pilotPolicyId: string;
  archetype: string;
  opponentPolicyId: string;
}): Promise<string> {
  const manifest = buildPairedManifest({
    batchId: options.batchId,
    experimentId: options.experimentId,
    pairs: options.pairs,
    baseSeed: options.baseSeed,
    workers: 2,
    createdAt: CREATED_AT,
    p1: { name: 'Pilot', team: teams[options.archetype]!, policyId: options.pilotPolicyId, policyVersion: policyVersion(options.pilotPolicyId) },
    p2: { name: 'Opponent', team: teams[options.archetype]!, policyId: options.opponentPolicyId, policyVersion: policyVersion(options.opponentPolicyId) },
  });
  store.saveManifest(manifest);
  store.ensureBattles(manifest);
  await runBatch({ store, manifest, workers: 2 });
  return options.batchId;
}

// --- Development: freeze the incumbent pilot ---
const devTable: Array<{ baseline: string; meanScore: number; battles: number; complete: boolean }> = [];
for (const baseline of BASELINES) {
  const scores: number[] = [];
  let battles = 0;
  let complete = true;
  for (const opponent of DEV_OPPONENTS) {
    if (opponent === baseline) continue;
    const batchId = await runArm({
      batchId: `pc-dev-${baseline}__vs__${opponent}`,
      experimentId: `pc-dev-vs-${opponent}`,
      pairs: DEV_PAIRS,
      baseSeed: DEV_SEED,
      pilotPolicyId: baseline,
      archetype: 'offense',
      opponentPolicyId: opponent,
    });
    const rows = store.allBattles(batchId);
    battles += rows.length;
    for (const row of rows) {
      if (row.status !== 'completed' || !row.result) complete = false;
      else scores.push(pilotScore(row, baseline));
    }
  }
  devTable.push({ baseline, meanScore: mean(scores), battles, complete });
}
const devComplete = devTable.filter(entry => entry.complete);
const frozenIncumbent = [...devComplete]
  .sort((a, b) => b.meanScore - a.meanScore || BASELINES.indexOf(a.baseline) - BASELINES.indexOf(b.baseline))[0]!.baseline;

// --- Final: challenger vs frozen incumbent on fresh paired schedules ---
const finalOpponents = DEV_OPPONENTS.filter(opponent => opponent !== frozenIncumbent);
const cells: Array<{
  archetype: string;
  opponent: string;
  candidateBatchId: string;
  incumbentBatchId: string;
  candidateMean: number;
  incumbentMean: number;
  diff: Interval;
  complete: boolean;
  problems: ReturnType<typeof compareArms>['problems'];
  counts: ReturnType<typeof compareArms>['counts'];
}> = [];
const allDiffs: number[] = [];
let allComplete = true;

for (const archetype of ARCHETYPES) {
  for (const opponent of finalOpponents) {
    const experimentId = `pc-final-${archetype}-vs-${opponent}`;
    const candidateBatch = await runArm({
      batchId: `pc-final-${CHALLENGER}__${archetype}__vs__${opponent}`,
      experimentId,
      pairs: FINAL_PAIRS,
      baseSeed: FINAL_SEED,
      pilotPolicyId: CHALLENGER,
      archetype,
      opponentPolicyId: opponent,
    });
    const incumbentBatch = await runArm({
      batchId: `pc-final-${frozenIncumbent}__${archetype}__vs__${opponent}`,
      experimentId,
      pairs: FINAL_PAIRS,
      baseSeed: FINAL_SEED,
      pilotPolicyId: frozenIncumbent,
      archetype,
      opponentPolicyId: opponent,
    });
    const comparison = compareArms(store.allBattles(candidateBatch), store.allBattles(incumbentBatch), {
      pilotPolicyId: frozenIncumbent,
      candidatePolicyId: CHALLENGER,
    });
    if (!comparison.complete) allComplete = false;
    allDiffs.push(...comparison.diffs);
    cells.push({
      archetype,
      opponent,
      candidateBatchId: candidateBatch,
      incumbentBatchId: incumbentBatch,
      candidateMean: mean(comparison.pairs.map(pair => pair.candidateScore)),
      incumbentMean: mean(comparison.pairs.map(pair => pair.incumbentScore)),
      diff: unbounded(comparison.diffs),
      complete: comparison.complete,
      problems: comparison.problems,
      counts: comparison.counts,
    });
  }
}

const overall = unbounded(allDiffs);
const byOpponent = finalOpponents.map(opponent => {
  const cellList = cells.filter(cell => cell.opponent === opponent);
  return {
    opponent,
    candidateMean: mean(cellList.map(cell => cell.candidateMean)),
    incumbentMean: mean(cellList.map(cell => cell.incumbentMean)),
  };
});
const worstOpponent = [...byOpponent].sort((a, b) => a.candidateMean - b.candidateMean)[0];

const report = {
  challenger: {
    id: CHALLENGER,
    version: policyVersion(CHALLENGER),
    behavior: CHALLENGER_BEHAVIOR,
  },
  incumbent: {
    id: frozenIncumbent,
    version: policyVersion(frozenIncumbent),
    frozenOnDevelopment: devTable,
    complete: devComplete.length === BASELINES.length,
  },
  final: {
    archetypes: ARCHETYPES,
    opponents: finalOpponents,
    pairsPerCell: FINAL_PAIRS,
    baseSeed: FINAL_SEED,
    cells,
    overallDiff: overall,
    complete: allComplete,
    promoted: allComplete && overall.lower > 0,
    worstOpponentMatchup: worstOpponent,
  },
  missingCoverage: ['PPLX arm not run (no OPENROUTER_API_KEY)', 'independent/external opponent not available'],
};
writeFileSync(OUT_PATH, `${JSON.stringify(report, null, 2)}\n`);

console.log(`pilot comparison: ${CHALLENGER}@${policyVersion(CHALLENGER)} (${CHALLENGER_BEHAVIOR})`);
console.log(`development freeze: ${devTable.map(entry => `${entry.baseline}=${entry.meanScore.toFixed(3)}`).join(' ')} -> incumbent ${frozenIncumbent}@${policyVersion(frozenIncumbent)}`);
for (const cell of cells) {
  console.log(
    `${cell.archetype} vs ${cell.opponent}: candidate ${cell.candidateMean.toFixed(3)} incumbent ${cell.incumbentMean.toFixed(3)} ` +
      `diff ${cell.diff.mean >= 0 ? '+' : ''}${cell.diff.mean.toFixed(3)} [${cell.diff.lower.toFixed(3)}, ${cell.diff.upper.toFixed(3)}] ` +
      `audit complete=${cell.complete} matched=${cell.counts.matchedBattles}/${cell.counts.candidateBattles + cell.counts.incumbentBattles} ` +
      `missing=${cell.problems.missing.length} duplicate=${cell.problems.duplicate.length} failed=${cell.problems.failed.length} seedMismatches=${cell.problems.seedMismatches.length}`,
  );
}
console.log(
  `overall paired diff ${overall.mean >= 0 ? '+' : ''}${overall.mean.toFixed(3)} [${overall.lower.toFixed(3)}, ${overall.upper.toFixed(3)}] ` +
    `complete=${allComplete} -> ${allComplete && overall.lower > 0 ? 'KEEP search-oneturn (promoted)' : 'REJECT search-oneturn (no significant gain or incomplete)'}`,
);
console.log(`worst opponent matchup: ${worstOpponent.opponent} candidate=${worstOpponent.candidateMean.toFixed(3)} incumbent=${worstOpponent.incumbentMean.toFixed(3)}`);
console.log('PPLX arm: not run (no OPENROUTER_API_KEY)');
console.log(`report ${OUT_PATH}`);

store.close();
process.exitCode = allComplete ? 0 : 1;
