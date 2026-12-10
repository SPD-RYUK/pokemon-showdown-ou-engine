import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { buildManifest, type TeamRef } from '../src/schedule/manifest.js';
import { ResultsStore } from '../src/storage/sqlite.js';
import type { BattleResult } from '../src/engine/types.js';

const dirs: string[] = [];
const dbPath = () => {
  const dir = mkdtempSync(join(tmpdir(), 'pokeshow-'));
  dirs.push(dir);
  return join(dir, 'results.sqlite');
};

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const team = (id: string): TeamRef => ({ id, text: `${id} team`, hash: `hash-${id}`, source: `${id}.txt` });
const manifest = (batchId = 'batch-a', battles = 4) =>
  buildManifest({
    batchId,
    battles,
    baseSeed: 42,
    workers: 2,
    createdAt: '2026-01-01T00:00:00.000Z',
    p1: { name: 'Alpha', team: team('offense'), policyId: 'positional-heuristic', policyVersion: '1.0.0' },
    p2: { name: 'Bravo', team: team('balance'), policyId: 'greedy-damage', policyVersion: '1.0.0' },
  });

const result = (id: string): BattleResult => ({
  id,
  format: 'gen9ou',
  seed: [1, 2, 3, 4],
  winner: 'p1',
  turns: 12,
  choices: {
    p1: [{ rqid: 1, requestType: 'team', turn: 0, actionId: 'team:1', choice: 'team 1' }],
    p2: [{ rqid: 1, requestType: 'team', turn: 0, actionId: 'team:2', choice: 'team 2' }],
  },
  rejected: { p1: [], p2: [] },
  waits: { p1: 1, p2: 0 },
  log: ['|turn|1', '|win|Alpha'],
});

describe('ResultsStore', () => {
  it('materializes every scheduled battle exactly once', () => {
    const store = new ResultsStore(dbPath());
    const batch = manifest();
    store.saveManifest(batch);
    store.ensureBattles(batch);
    store.ensureBattles(batch);

    expect(store.battleCount(batch.batchId)).toBe(4);
    expect(store.pendingBattles(batch.batchId)).toHaveLength(4);
    expect(store.getManifest(batch.batchId)?.battles).toHaveLength(4);
    store.close();
  });

  it('refuses to overwrite a batch with a different manifest', () => {
    const store = new ResultsStore(dbPath());
    store.saveManifest(manifest('batch-a', 4));

    expect(() => store.saveManifest(manifest('batch-a', 5))).toThrow(/different manifest/);
    store.close();
  });

  it('records results and resumes only unfinished battles', () => {
    const store = new ResultsStore(dbPath());
    const batch = manifest();
    store.saveManifest(batch);
    store.ensureBattles(batch);
    const [first, second, third] = batch.battles;

    store.recordResult(first!.id, result(first!.id));
    store.recordResult(second!.id, result(second!.id));
    store.recordFailure(third!.id, 'simulator exploded');

    expect(store.pendingBattles(batch.batchId).map(b => b.id)).toEqual([batch.battles[3]!.id]);
    expect(store.pendingBattles(batch.batchId, { retryFailed: true })).toHaveLength(2);
    expect(store.summary(batch.batchId)).toMatchObject({
      total: 4,
      completed: 2,
      failed: 1,
      scheduled: 1,
    });
    store.close();
  });

  it('round-trips a completed battle record', () => {
    const store = new ResultsStore(dbPath());
    const batch = manifest();
    store.saveManifest(batch);
    store.ensureBattles(batch);
    const id = batch.battles[0]!.id;
    store.markRunning(id);
    store.recordResult(id, result(id));

    const row = store.getBattle(id);
    expect(row?.status).toBe('completed');
    expect(row?.winner).toBe('p1');
    expect(row?.turns).toBe(12);
    expect(row?.result?.choices.p1[0]!.choice).toBe('team 1');
    expect(row?.attempts).toBe(1);
    store.close();
  });

  it('does not double-record a battle id', () => {
    const store = new ResultsStore(dbPath());
    const batch = manifest();
    store.saveManifest(batch);
    store.ensureBattles(batch);
    const id = batch.battles[0]!.id;
    store.recordResult(id, result(id));

    expect(() => store.recordResult(id, result(id))).toThrow(/already completed/);
    expect(store.summary(batch.batchId).completed).toBe(1);
    store.close();
  });

  it('reopens a database and keeps its records', () => {
    const path = dbPath();
    const batch = manifest();
    const first = new ResultsStore(path);
    first.saveManifest(batch);
    first.ensureBattles(batch);
    first.recordResult(batch.battles[0]!.id, result(batch.battles[0]!.id));
    first.close();

    const second = new ResultsStore(path);
    expect(second.summary(batch.batchId).completed).toBe(1);
    expect(second.pendingBattles(batch.batchId)).toHaveLength(3);
    second.close();
  });
});
