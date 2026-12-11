/**
 * Independently recompute the cross-arm pairing audit for one experiment cell
 * from stored database rows AND both frozen manifests. No battles are run.
 *
 * Usage:
 *   npx tsx scripts/audit-pairing.ts <db-path> <candidate-batch> <incumbent-batch> <incumbent-policy> [candidate-policy]
 *
 * Exits 0 only when the comparison is complete (every scheduled matchup in
 * both manifests matched by matchup id, simulator seed and side, with no
 * duplicate, missing, failed or manifest-mismatched members).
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
  const candidateManifest = store.getManifest(candidateBatch);
  const incumbentManifest = store.getManifest(incumbentBatch);
  if (!candidateManifest || !incumbentManifest) {
    console.log(
      JSON.stringify(
        {
          candidateBatch,
          incumbentBatch,
          complete: false,
          problems: {
            missing: [
              ...(!candidateManifest ? [`unknown candidate manifest ${candidateBatch}`] : []),
              ...(!incumbentManifest ? [`unknown incumbent manifest ${incumbentBatch}`] : []),
            ],
            duplicate: [],
            failed: [],
            seedMismatches: [],
            manifestMismatches: [],
          },
        },
        null,
        2,
      ),
    );
    process.exitCode = 1;
  } else {
    const comparison = compareArms(store.allBattles(candidateBatch), store.allBattles(incumbentBatch), {
      candidateManifest,
      incumbentManifest,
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
  }
} finally {
  store.close();
}
