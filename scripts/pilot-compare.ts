/**
 * Section 3 pilot experiment (resubmission design).
 *
 * Development and final opponent manifests are frozen BEFORE selection:
 * - development: random-legal on offense — every baseline plays the exact
 *   same schedule (same matchups, sides, seeds, sample counts), including
 *   self-policy matchups scored by scheduled pilot role.
 * - finals: greedy-damage on balance and on stall — disjoint from the
 *   development pool in both policy and team identity.
 *
 * Selection fails on incomplete development coverage. The incumbent and the
 * tie-break rule are frozen before any final battle runs. The challenger
 * `search-oneturn` is, by actual behavior, an item-sampling static-evaluator
 * policy (no simulator lookahead; that is assignment 7).
 *
 * Usage: npm run pilot-compare   (POKESHOW_DB_PATH selects the database)
 */
import { dirname, join } from 'node:path';
import { writeFileSync } from 'node:fs';
import { policyVersion } from '../src/policies/index.js';
import { compareArms } from '../src/report/matching.js';
import {
  BASELINES,
  DEV_TIE_BREAK_RULE,
  devOpponentDescriptor,
  finalOpponentDescriptors,
  scoreByManifestRole,
  selectIncumbent,
  type DevScore,
  type OpponentDescriptor,
} from '../src/report/pilot-design.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, loadTeamRef, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const OUT_PATH = join(dirname(DB_PATH), 'pilot-compare.json');
const CREATED_AT = '2026-12-11T00:00:00.000Z';
const CHALLENGER = 'search-oneturn';
const CHALLENGER_BEHAVIOR =
  'item-sampling static-evaluator averaging over sampled opponent items; no simulator lookahead';
const DEV_PAIRS = 10;
const DEV_SEED = 9100;
const FINAL_PAIRS = 10;
const FINAL_SEED = 9300;
const ARCHETYPES = ['offense', 'balance'];

const store = new ResultsStore(DB_PATH);
const teams: Record<string, TeamRef> = {
  offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
  stall: loadTeamRef('stall', 'data/teams/curated/stall.txt'),
};

// Frozen before selection runs (identities recorded in the report).
const DEV_OPPONENT: OpponentDescriptor = devOpponentDescriptor(teams.offense!);
const FINAL_OPPONENTS: OpponentDescriptor[] = finalOpponentDescriptors(teams);

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

async function runArm(options: {
  batchId: string;
  experimentId: string;
  pairs: number;
  baseSeed: number;
  pilotPolicyId: string;
  pilotTeam: TeamRef;
  opponent: OpponentDescriptor;
}): Promise<{ batchId: string; manifest: BatchManifest }> {
  const manifest = buildPairedManifest({
    batchId: options.batchId,
    experimentId: options.experimentId,
    pairs: options.pairs,
    baseSeed: options.baseSeed,
    workers: 2,
    createdAt: CREATED_AT,
    p1: { name: 'Pilot', team: options.pilotTeam, policyId: options.pilotPolicyId, policyVersion: policyVersion(options.pilotPolicyId) },
    p2: {
      name: 'Opponent',
      team: teams[options.opponent.teamId]!,
      policyId: options.opponent.policyId,
      policyVersion: options.opponent.policyVersion,
    },
  });
  store.saveManifest(manifest);
  store.ensureBattles(manifest);
  await runBatch({ store, manifest, workers: 2 });
  return { batchId: options.batchId, manifest };
}

// --- Development: every baseline on the identical schedule (including self-policy matchups) ---
const devTable: DevScore[] = [];
for (const baseline of BASELINES) {
  const arm = await runArm({
    batchId: `pc-dev-${baseline}__vs__${DEV_OPPONENT.policyId}`,
    experimentId: `pc-dev-vs-${DEV_OPPONENT.policyId}-${DEV_OPPONENT.teamId}`,
    pairs: DEV_PAIRS,
    baseSeed: DEV_SEED,
    pilotPolicyId: baseline,
    pilotTeam: teams.offense!,
    opponent: DEV_OPPONENT,
  });
  const rows = store.allBattles(arm.batchId);
  const completePairs = new Set<number>();
  const scores: number[] = [];
  let complete = rows.length === DEV_PAIRS * 2;
  const byPair = new Map<number, number[]>();
  for (const row of rows) {
    if (row.status !== 'completed' || !row.result) {
      complete = false;
      continue;
    }
    const battle = arm.manifest.battles[row.index]!;
    const score = scoreByManifestRole(row, battle, baseline);
    scores.push(score);
    const pairIndex = Math.floor(row.index / 2);
    byPair.set(pairIndex, [...(byPair.get(pairIndex) ?? []), score]);
  }
  for (const [pairIndex, values] of byPair) if (values.length === 2) completePairs.add(pairIndex);
  if (completePairs.size !== DEV_PAIRS) complete = false;
  devTable.push({ baseline, meanScore: mean(scores), battles: rows.length, complete });
}

const frozenIncumbent = selectIncumbent(devTable);
if (!frozenIncumbent) {
  writeFileSync(
    OUT_PATH,
    `${JSON.stringify({
      challenger: { id: CHALLENGER, version: policyVersion(CHALLENGER), behavior: CHALLENGER_BEHAVIOR },
      development: { opponent: DEV_OPPONENT, tieBreakRule: DEV_TIE_BREAK_RULE, table: devTable, incumbent: null, error: 'incomplete development coverage' },
      final: { opponents: FINAL_OPPONENTS },
    }, null, 2)}\n`,
  );
  console.error(`development selection FAILED (incomplete coverage): ${JSON.stringify(devTable)}`);
  store.close();
  process.exit(1);
}

// --- Finals: challenger vs frozen incumbent on fresh paired schedules ---
const cells: Array<{
  archetype: string;
  opponent: OpponentDescriptor;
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
  for (const opponent of FINAL_OPPONENTS) {
    const opponentLabel = `${opponent.policyId}-${opponent.teamId}`;
    const experimentId = `pc-final-${archetype}-vs-${opponentLabel}`;
    const candidate = await runArm({
      batchId: `pc-final-${CHALLENGER}__${archetype}__vs__${opponentLabel}`,
      experimentId,
      pairs: FINAL_PAIRS,
      baseSeed: FINAL_SEED,
      pilotPolicyId: CHALLENGER,
      pilotTeam: teams[archetype]!,
      opponent,
    });
    const incumbent = await runArm({
      batchId: `pc-final-${frozenIncumbent}__${archetype}__vs__${opponentLabel}`,
      experimentId,
      pairs: FINAL_PAIRS,
      baseSeed: FINAL_SEED,
      pilotPolicyId: frozenIncumbent,
      pilotTeam: teams[archetype]!,
      opponent,
    });
    const comparison = compareArms(store.allBattles(candidate.batchId), store.allBattles(incumbent.batchId), {
      candidateManifest: candidate.manifest,
      incumbentManifest: incumbent.manifest,
      pilotPolicyId: frozenIncumbent,
      candidatePolicyId: CHALLENGER,
    });
    if (!comparison.complete) allComplete = false;
    allDiffs.push(...comparison.diffs);
    cells.push({
      archetype,
      opponent,
      candidateBatchId: candidate.batchId,
      incumbentBatchId: incumbent.batchId,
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
const byOpponent = FINAL_OPPONENTS.map(opponent => {
  const cellList = cells.filter(cell => cell.opponent.policyId === opponent.policyId && cell.opponent.teamId === opponent.teamId);
  return {
    opponent,
    candidateMean: mean(cellList.map(cell => cell.candidateMean)),
    incumbentMean: mean(cellList.map(cell => cell.incumbentMean)),
  };
});
const worstOpponent = [...byOpponent].sort((a, b) => a.candidateMean - b.candidateMean)[0]!;

const report = {
  challenger: {
    id: CHALLENGER,
    version: policyVersion(CHALLENGER),
    behavior: CHALLENGER_BEHAVIOR,
  },
  development: {
    opponent: DEV_OPPONENT,
    pairs: DEV_PAIRS,
    baseSeed: DEV_SEED,
    tieBreakRule: DEV_TIE_BREAK_RULE,
    table: devTable,
    incumbent: { id: frozenIncumbent, version: policyVersion(frozenIncumbent) },
  },
  final: {
    opponents: FINAL_OPPONENTS,
    archetypes: ARCHETYPES,
    pairsPerCell: FINAL_PAIRS,
    baseSeed: FINAL_SEED,
    cells,
    overallDiff: overall,
    complete: allComplete,
    promoted: allComplete && overall.lower > 0,
    worstOpponentMatchup: worstOpponent,
  },
  missingCoverage: ['PPLX arm not run (no OPENROUTER_API_KEY)', 'external competitive validation belongs to a later assignment (internal held-out opponents only)'],
};
writeFileSync(OUT_PATH, `${JSON.stringify(report, null, 2)}\n`);

console.log(`pilot comparison: ${CHALLENGER}@${policyVersion(CHALLENGER)} (${CHALLENGER_BEHAVIOR})`);
console.log(
  `development vs ${DEV_OPPONENT.policyId}@${DEV_OPPONENT.policyVersion}/${DEV_OPPONENT.teamId}: ` +
    `${devTable.map(entry => `${entry.baseline}=${entry.meanScore.toFixed(3)}`).join(' ')} -> incumbent ${frozenIncumbent}@${policyVersion(frozenIncumbent)} (${DEV_TIE_BREAK_RULE})`,
);
for (const cell of cells) {
  console.log(
    `${cell.archetype} vs ${cell.opponent.policyId}/${cell.opponent.teamId}: candidate ${cell.candidateMean.toFixed(3)} incumbent ${cell.incumbentMean.toFixed(3)} ` +
      `diff ${cell.diff.mean >= 0 ? '+' : ''}${cell.diff.mean.toFixed(3)} [${cell.diff.lower.toFixed(3)}, ${cell.diff.upper.toFixed(3)}] ` +
      `audit complete=${cell.complete} matched=${cell.counts.matchedBattles}/${cell.counts.candidateBattles + cell.counts.incumbentBattles} ` +
      `missing=${cell.problems.missing.length} duplicate=${cell.problems.duplicate.length} failed=${cell.problems.failed.length} ` +
      `seedMismatches=${cell.problems.seedMismatches.length} manifestMismatches=${cell.problems.manifestMismatches.length}`,
  );
}
console.log(
  `overall paired diff ${overall.mean >= 0 ? '+' : ''}${overall.mean.toFixed(3)} [${overall.lower.toFixed(3)}, ${overall.upper.toFixed(3)}] ` +
    `complete=${allComplete} -> ${allComplete && overall.lower > 0 ? 'KEEP search-oneturn (promoted)' : 'REJECT search-oneturn (no significant gain or incomplete)'}`,
);
console.log(
  `worst opponent matchup: ${worstOpponent.opponent.policyId}/${worstOpponent.opponent.teamId} candidate=${worstOpponent.candidateMean.toFixed(3)} incumbent=${worstOpponent.incumbentMean.toFixed(3)}`,
);
console.log('PPLX arm: not run (no OPENROUTER_API_KEY)');
console.log(`report ${OUT_PATH}`);

store.close();
process.exitCode = allComplete ? 0 : 1;
