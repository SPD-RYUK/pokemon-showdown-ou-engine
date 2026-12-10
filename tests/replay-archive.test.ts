import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { ReplayArchive, fetchReplayWithCache, type ReplayJson } from '../src/data/replay-archive.js';
import { inferSets } from '../src/data/set-inference.js';

const LOG = [
  '|poke|p1|Great Tusk, M|',
  '|poke|p1|Kingambit, M|',
  '|poke|p2|Gliscor, F|',
  '|poke|p2|Toxapex, F|',
  '|switch|p1a: Great Tusk|Great Tusk, M|371/371',
  '|switch|p2a: Gliscor|Gliscor, F|352/352',
  '|turn|1',
  '|move|p2a: Gliscor|Earthquake|p1a: Great Tusk',
  '|-damage|p1a: Great Tusk|250/371',
  '|move|p1a: Great Tusk|Ice Spinner|p2a: Gliscor',
  '|-item|p2a: Gliscor|Toxic Orb|[from] ability: Frisk',
  '|-damage|p2a: Gliscor|300/352',
  '|-status|p2a: Gliscor|tox',
  '|turn|2',
  '|move|p1a: Great Tusk|Rapid Spin|p2a: Gliscor',
  '|switch|p2a: Toxapex|Toxapex, F|304/304',
  '|move|p1a: Great Tusk|Headlong Rush|p2a: Toxapex',
  '|-damage|p2a: Toxapex|150/304',
  '|win|Alpha',
].join('\n');

const replay = (overrides: Partial<ReplayJson> = {}): ReplayJson => ({
  id: 'gen9ou-1001',
  formatid: 'gen9ou',
  format: '[Gen 9] OU',
  players: ['Alpha', 'Bravo'],
  log: LOG,
  rating: 1650,
  uploadtime: 1_700_000_000,
  ...overrides,
});

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe('ReplayArchive', () => {
  it('keeps provenance and a stable content hash', () => {
    const archive = new ReplayArchive();
    const record = archive.add({ json: replay(), source: 'https://replay.example/1001', retrievedAt: '2026-01-02T00:00:00.000Z' });

    expect(record.id).toBe('gen9ou-1001');
    expect(record.format).toBe('gen9ou');
    expect(record.rating).toBe(1650);
    expect(record.source).toBe('https://replay.example/1001');
    expect(record.retrievedAt).toBe('2026-01-02T00:00:00.000Z');
    expect(record.contentHash).toMatch(/^[0-9a-f]{64}$/);
    expect(record.winner).toBe('Alpha');
  });

  it('deduplicates the same battle and reports the duplicate', () => {
    const archive = new ReplayArchive();
    archive.add({ json: replay(), source: 'a', retrievedAt: 't' });

    expect(() => archive.add({ json: replay(), source: 'b', retrievedAt: 't' })).toThrow(/already imported/);
    expect(archive.all()).toHaveLength(1);
  });

  it('keeps both wins and losses and aggregates coverage', () => {
    const archive = new ReplayArchive();
    archive.add({ json: replay(), source: 'a', retrievedAt: 't' });
    archive.add({ json: replay({ id: 'gen9ou-1002', players: ['Bravo', 'Alpha'], log: LOG.replace('|win|Alpha', '|win|Bravo') }), source: 'b', retrievedAt: 't' });

    const coverage = archive.coverage();

    expect(archive.all()).toHaveLength(2);
    expect(archive.winners()).toMatchObject({ Alpha: 1, Bravo: 1 });
    expect(coverage.replays).toBe(2);
    expect(coverage.pokemonSeen).toBeGreaterThan(0);
    expect(coverage.itemsRevealed).toBeGreaterThan(0);
    expect(coverage.itemUnknown).toBeGreaterThan(0);
    expect(coverage.moveSlotsUnknown).toBeGreaterThan(0);
  });

  it('caches downloads and backs off before retrying', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'replay-cache-'));
    dirs.push(dir);
    let calls = 0;
    const fetcher = (async () => {
      calls++;
      if (calls < 3) throw new Error('429 rate limited');
      return new Response(JSON.stringify(replay()), { status: 200 });
    }) as typeof fetch;
    const sleeps: number[] = [];

    const first = await fetchReplayWithCache('https://replay.example/1001', dir, {
      fetcher,
      sleep: async ms => void sleeps.push(ms),
      backoffMs: 10,
    });
    const second = await fetchReplayWithCache('https://replay.example/1001', dir, {
      fetcher,
      sleep: async ms => void sleeps.push(ms),
      backoffMs: 10,
    });

    expect(first.fromCache).toBe(false);
    expect(second.fromCache).toBe(true);
    expect(calls).toBe(3);
    expect(sleeps).toEqual([10, 20]); // exponential backoff, injectable clock
  });
});

describe('inferSets', () => {
  it('keeps only what the replay revealed and marks the rest unknown', () => {
    const inferred = inferSets(LOG);
    const tusk = inferred.p1.find(set => set.species === 'Great Tusk')!;
    const gliscor = inferred.p2.find(set => set.species === 'Gliscor')!;

    expect(tusk.revealedMoves.sort()).toEqual(['headlongrush', 'icespinner', 'rapidspin']);
    expect(tusk.item).toBeUndefined();
    expect(gliscor.item).toBe('Toxic Orb');
    expect(gliscor.status).toBe('tox');
    expect(inferred.p2.map(set => set.species)).toContain('Toxapex');
    expect(inferred.winner).toBe('Alpha');
  });

  it('reports unknowns and fills them from a prior when one exists', () => {
    const inferred = inferSets(LOG, {
      gliscor: { items: { 'Toxic Orb': 0.9, Leftovers: 0.1 }, moves: { earthquake: 0.7, protect: 0.3 } },
    });
    const gliscor = inferred.p2.find(set => set.species === 'Gliscor')!;
    const tusk = inferred.p1.find(set => set.species === 'Great Tusk')!;

    expect(gliscor.unknowns.find(unknown => unknown.field === 'item')).toBeUndefined(); // item already revealed
    const moveUnknown = gliscor.unknowns.find(unknown => unknown.field === 'move');
    expect(moveUnknown?.candidates.map(candidate => candidate.value)).toContain('protect');
    expect(tusk.unknowns.find(unknown => unknown.field === 'item')?.source).toBe('unknown');
    expect(inferred.coverage.moveSlotsUnknown).toBeGreaterThan(0);
  });
});
