/**
 * Section 1 reliability milestone: 10 batches of 100 battles with curated
 * legal teams, fixed baselines and self-play, then replay every battle and
 * repeat one batch with a single worker.
 *
 * Idempotent: re-running resumes unfinished batches and re-checks the rest.
 * Usage: npm run reliability
 */
import { rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { policyVersion } from '../src/policies/index.js';
import { auditStoredTurns, buildBatchReport } from '../src/report/batch-report.js';
import { replayBatch } from '../src/report/replay.js';
import { buildManifest, loadTeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

const DB_PATH = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
// Worker-check lives next to the main database so a fresh run directory never
// touches another run's artifacts.
const WORKER_CHECK_DB = process.env.POKESHOW_WORKER_CHECK_DB ?? join(dirname(DB_PATH), 'worker-check.sqlite');
const BATTLES_PER_BATCH = 100;
const WORKERS = 2;
const CREATED_AT = '2026-12-11T00:00:00.000Z';

interface BatchSpec {
  batchId: string;
  seed: number;
  p1Policy: string;
  p2Policy: string;
  p1Team: 'offense' | 'balance';
  p2Team: 'offense' | 'balance';
}

const SPECS: BatchSpec[] = [
  { batchId: 'rel-01', seed: 101, p1Policy: 'positional-heuristic', p2Policy: 'greedy-damage', p1Team: 'offense', p2Team: 'balance' },
  { batchId: 'rel-02', seed: 102, p1Policy: 'greedy-damage', p2Policy: 'positional-heuristic', p1Team: 'balance', p2Team: 'offense' },
  { batchId: 'rel-03', seed: 103, p1Policy: 'positional-heuristic', p2Policy: 'random-legal', p1Team: 'offense', p2Team: 'balance' },
  { batchId: 'rel-04', seed: 104, p1Policy: 'random-legal', p2Policy: 'positional-heuristic', p1Team: 'balance', p2Team: 'offense' },
  { batchId: 'rel-05', seed: 105, p1Policy: 'greedy-damage', p2Policy: 'random-legal', p1Team: 'offense', p2Team: 'balance' },
  { batchId: 'rel-06', seed: 106, p1Policy: 'random-legal', p2Policy: 'greedy-damage', p1Team: 'balance', p2Team: 'offense' },
  { batchId: 'rel-07', seed: 107, p1Policy: 'positional-heuristic', p2Policy: 'positional-heuristic', p1Team: 'offense', p2Team: 'balance' },
  { batchId: 'rel-08', seed: 108, p1Policy: 'greedy-damage', p2Policy: 'greedy-damage', p1Team: 'balance', p2Team: 'offense' },
  { batchId: 'rel-09', seed: 109, p1Policy: 'random-legal', p2Policy: 'random-legal', p1Team: 'offense', p2Team: 'balance' },
  { batchId: 'rel-10', seed: 110, p1Policy: 'positional-heuristic', p2Policy: 'greedy-damage', p1Team: 'balance', p2Team: 'offense' },
];

const teams = {
  offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
};

const store = new ResultsStore(DB_PATH);
let failedBatches = 0;

for (const spec of SPECS) {
  const manifest =
    store.getManifest(spec.batchId) ??
    buildManifest({
      batchId: spec.batchId,
      battles: BATTLES_PER_BATCH,
      baseSeed: spec.seed,
      workers: WORKERS,
      createdAt: CREATED_AT,
      p1: {
        name: 'Alpha',
        team: teams[spec.p1Team],
        policyId: spec.p1Policy,
        policyVersion: policyVersion(spec.p1Policy),
      },
      p2: {
        name: 'Bravo',
        team: teams[spec.p2Team],
        policyId: spec.p2Policy,
        policyVersion: policyVersion(spec.p2Policy),
      },
    });

  store.saveManifest(manifest);
  store.ensureBattles(manifest);
  const run = await runBatch({ store, manifest, workers: WORKERS });
  const replay = await replayBatch({ store, manifest, policyRerun: true });
  const turnAudit = auditStoredTurns(store, spec.batchId);
  const report = buildBatchReport(store, spec.batchId);
  const status = report.status;

  const ok =
    status.total === BATTLES_PER_BATCH &&
    status.completed === BATTLES_PER_BATCH &&
    status.failed === 0 &&
    replay.playback.matched === BATTLES_PER_BATCH &&
    replay.playback.issues.length === 0 &&
    replay.playback.failures.length === 0 &&
    replay.policyRerun.matched === BATTLES_PER_BATCH &&
    replay.policyRerun.mismatches.length === 0 &&
    replay.policyRerun.failures.length === 0 &&
    replay.turnAgreement.matched === BATTLES_PER_BATCH &&
    replay.turnAgreement.mismatches.length === 0 &&
    turnAudit.matched === turnAudit.checked;
  if (!ok) failedBatches++;

  console.log(
    `${spec.batchId} ${ok ? 'OK  ' : 'FAIL'} ` +
      `completed=${status.completed}/${status.total} failed=${status.failed} ` +
      `playback=${replay.playback.matched}/${replay.playback.checked} issues=${replay.playback.issues.length} ` +
      `policyRerun=${replay.policyRerun.matched}/${replay.policyRerun.checked} ` +
      `turnAgreement=${replay.turnAgreement.matched}/${replay.turnAgreement.checked} ` +
      `p1wins=${report.outcomes.p1} p2wins=${report.outcomes.p2} ties=${report.outcomes.ties} ` +
      `turns(mean=${report.turns.mean}) rejected=${report.rejectedChoices} waits=${report.waits} ` +
      `newlyRan=${run.completed}/${run.attempted}`,
  );
}

// Worker-count independence: replay one full batch with a single worker in a
// fresh database and compare every accepted choice against the two-worker run.
rmSync(WORKER_CHECK_DB, { force: true });
const reference = store.getManifest('rel-01')!;
const referenceRows = new Map(store.completedBattles('rel-01').map(row => [row.id, row.result!]));
const checkStore = new ResultsStore(WORKER_CHECK_DB);
checkStore.saveManifest(reference);
checkStore.ensureBattles(reference);
await runBatch({ store: checkStore, manifest: reference, workers: 1 });

let workerMismatchIds: string[] = [];
for (const row of checkStore.completedBattles('rel-01')) {
  const expected = referenceRows.get(row.id);
  if (!expected) {
    workerMismatchIds.push(row.id);
    continue;
  }
  const actual = row.result!;
  if (
    actual.winner !== expected.winner ||
    actual.turns !== expected.turns ||
    JSON.stringify(actual.choices) !== JSON.stringify(expected.choices)
  ) {
    workerMismatchIds.push(row.id);
  }
}
const workerSummary = checkStore.summary('rel-01');
checkStore.close();

console.log(
  `worker-check rel-01: 1 worker vs ${WORKERS} workers -> ` +
    `${workerMismatchIds.length === 0 ? 'IDENTICAL' : `${workerMismatchIds.length} MISMATCHES [${workerMismatchIds.join(', ')}]`} ` +
    `(${workerSummary.completed}/${workerSummary.total} completed)`,
);

store.close();
process.exitCode = failedBatches === 0 && workerMismatchIds.length === 0 && workerSummary.completed === 100 ? 0 : 1;
