import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { runBatch } from '../src/schedule/runner.js';
import { buildManifest, loadTeamRef, type BatchManifest } from '../src/schedule/manifest.js';
import { ResultsStore } from '../src/storage/sqlite.js';
import { replayBatch } from '../src/report/replay.js';
import { buildBatchReport } from '../src/report/batch-report.js';

const dirs: string[] = [];
const stores: ResultsStore[] = [];

const dbPath = () => {
  const dir = mkdtempSync(join(tmpdir(), 'pokeshow-'));
  dirs.push(dir);
  return join(dir, 'results.sqlite');
};

afterEach(() => {
  for (const store of stores.splice(0)) store.close();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function setup(
  p1Team = 'data/teams/curated/offense.txt',
  p2Team = 'data/teams/curated/balance.txt',
  battles = 4,
  batchId = `batch-${Math.random().toString(36).slice(2, 8)}`,
) {
  const store = new ResultsStore(dbPath());
  stores.push(store);
  const manifest = buildManifest({
    batchId,
    battles,
    baseSeed: 1234,
    workers: 2,
    p1: { name: 'Alpha', team: loadTeamRef('offense', p1Team), policyId: 'greedy-damage', policyVersion: '1.0.0' },
    p2: { name: 'Bravo', team: loadTeamRef('balance', p2Team), policyId: 'greedy-damage', policyVersion: '1.0.0' },
  });
  store.saveManifest(manifest);
  store.ensureBattles(manifest);
  return { store, manifest };
}

const choicesByBattle = (store: ResultsStore, manifest: BatchManifest) =>
  Object.fromEntries(store.completedBattles(manifest.batchId).map(row => [row.id, row.result!.choices]));

describe('runBatch', () => {
  it('runs a batch and records one final row per scheduled battle', async () => {
    const { store, manifest } = setup();
    const progress: number[] = [];

    const summary = await runBatch({
      store,
      manifest,
      workers: 2,
      onProgress: event => progress.push(event.completed),
    });

    expect(summary).toMatchObject({ attempted: 4, completed: 4, failed: 0 });
    expect(progress).toHaveLength(4);
    expect(store.summary(manifest.batchId)).toMatchObject({ total: 4, completed: 4, failed: 0, scheduled: 0 });
    for (const row of store.completedBattles(manifest.batchId)) {
      expect(row.attempts).toBe(1);
      expect(row.result!.winner).not.toBeNull();
    }
  }, 120_000);

  it('produces identical accepted choices with one and two workers', async () => {
    const one = setup('data/teams/curated/offense.txt', 'data/teams/curated/balance.txt', 4, 'batch-workers');
    await runBatch({ store: one.store, manifest: one.manifest, workers: 1 });
    const two = setup('data/teams/curated/offense.txt', 'data/teams/curated/balance.txt', 4, 'batch-workers');
    await runBatch({ store: two.store, manifest: two.manifest, workers: 2 });

    const a = choicesByBattle(one.store, one.manifest);
    const b = choicesByBattle(two.store, two.manifest);
    expect(Object.keys(b)).toEqual(Object.keys(a));
    for (const id of Object.keys(a)) expect(b[id]).toEqual(a[id]);
  }, 120_000);

  it('resumes an interrupted batch by battle id', async () => {
    const { store, manifest } = setup();

    const first = await runBatch({ store, manifest, workers: 1, maxBattles: 2 });
    expect(first.completed).toBe(2);
    expect(store.summary(manifest.batchId).completed).toBe(2);

    const rest = await runBatch({ store, manifest, workers: 2 });
    expect(rest.completed).toBe(2);
    expect(rest.skipped).toBe(2);
    expect(store.summary(manifest.batchId)).toMatchObject({ total: 4, completed: 4 });
    expect(new Set(store.completedBattles(manifest.batchId).map(row => row.id)).size).toBe(4);
  }, 120_000);

  it('accounts for failures separately from losses', async () => {
    const { store, manifest } = setup('data/teams/fixtures/illegal.txt');

    const summary = await runBatch({ store, manifest, workers: 2 });

    expect(summary).toMatchObject({ attempted: 4, completed: 0, failed: 4 });
    const rows = store.pendingBattles(manifest.batchId, { retryFailed: true });
    expect(rows).toHaveLength(4);
    expect(rows.every(row => row.error?.includes('Illegal team'))).toBe(true);
  }, 120_000);

  it('replays every completed battle exactly', async () => {
    const { store, manifest } = setup();
    await runBatch({ store, manifest, workers: 2 });

    const report = await replayBatch({ store, manifest });

    expect(report.checked).toBe(4);
    expect(report.mismatches).toEqual([]);
    expect(report.failures).toEqual([]);
  }, 120_000);

  it('builds a report that accounts for every scheduled battle', async () => {
    const { store, manifest } = setup();
    await runBatch({ store, manifest, workers: 2 });

    const report = buildBatchReport(store, manifest.batchId);

    expect(report.status).toMatchObject({ total: 4, completed: 4, failed: 0 });
    expect(report.outcomes.p1 + report.outcomes.p2 + report.outcomes.ties).toBe(4);
    expect(report.turns.mean).toBeGreaterThan(0);
    expect(report.byPolicy['greedy-damage']!.battles).toBe(8); // both sides in 4 battles
  }, 120_000);
});
