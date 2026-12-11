/**
 * Independently recompute the cross-arm pairing audit for one experiment cell
 * from stored database rows. No battles are run.
 *
 * Usage:
 *   npx tsx scripts/audit-pairing.ts <db-path> <candidate-batch> <incumbent-batch> <incumbent-policy> [candidate-policy]
 *
 * Exits 0 only when the comparison is complete (every scheduled matchup
 * matched by matchup id, simulator seed and side, with no duplicate, missing
 * or failed members).
 */
import { compareArms } from '../src/report/matching.js';
import { ResultsStore } from '../src/storage/sqlite.js';

const [dbPath, candidateBatch, incumbentBatch, incumbentPolicy, candidatePolicy] = process.argv.slice(2);
if (!dbPath || !candidateBatch || !incumbentBatch || !incumbentPolicy) {
  console.error(
    'usage: audit-pairing.ts <db-path> <candidate-batch> <incumbent-batch> <incumbent-policy> [candidate-policy]',
  );
  process.exit(2);
}

const store = new ResultsStore(dbPath);
try {
  const comparison = compareArms(store.allBattles(candidateBatch), store.allBattles(incumbentBatch), {
    pilotPolicyId: incumbentPolicy,
    candidatePolicyId: candidatePolicy,
  });
  console.log(
    JSON.stringify(
      {
        candidateBatch,
        incumbentBatch,
        complete: comparison.complete,
        counts: comparison.counts,
        problems: comparison.problems,
        pairs: comparison.pairs.length,
      },
      null,
      2,
    ),
  );
  process.exitCode = comparison.complete ? 0 : 1;
} finally {
  store.close();
}
