import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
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

const asReplay = (value: unknown): ReplayJson => value as ReplayJson;

describe('ReplayArchive.importReplay', () => {
  it('adds a valid replay and exposes alias provenance', () => {
    const archive = new ReplayArchive();
    const { record, status } = archive.importReplay({
      json: replay(),
      source: 'https://replay.example/1001',
      retrievedAt: '2026-01-02T00:00:00.000Z',
    });

    expect(status).toBe('added');
    expect(record.aliases).toEqual([
      {
        id: 'gen9ou-1001',
        source: 'https://replay.example/1001',
        retrievedAt: '2026-01-02T00:00:00.000Z',
        rating: 1650,
        uploadTime: 1_700_000_000,
      },
    ]);
    expect(record.source).toBe('https://replay.example/1001');
    expect(record.rating).toBe(1650);
    expect(record.uploadTime).toBe(1_700_000_000);
    expect(archive.all()).toEqual([record]);
  });

  it('treats null or missing rating and uploadtime as unknown', () => {
    const archive = new ReplayArchive();
    const nulled = archive.importReplay({
      json: replay({ rating: null, uploadtime: null }),
      source: 'a',
      retrievedAt: 't1',
    });
    expect(nulled.status).toBe('added');
    expect(nulled.record.rating).toBeUndefined();
    expect(nulled.record.uploadTime).toBeUndefined();
    expect(nulled.record.aliases![0]).not.toHaveProperty('rating');
    expect(nulled.record.aliases![0]).not.toHaveProperty('uploadTime');

    const missing = archive.importReplay({
      json: replay({ id: 'gen9ou-1002', rating: undefined, uploadtime: undefined, log: LOG.replace('|win|Alpha', '|win|Bravo'), players: ['Bravo', 'Alpha'] }),
      source: 'b',
      retrievedAt: 't2',
    });
    expect(missing.record.rating).toBeUndefined();
    expect(missing.record.aliases![0]).not.toHaveProperty('rating');
  });

  it('is idempotent for an exact repeat and preserves new provenance as an alias', () => {
    const archive = new ReplayArchive();
    const input = { json: replay(), source: 'a', retrievedAt: 't1' };
    archive.importReplay(input);

    const exact = archive.importReplay(input);
    expect(exact.status).toBe('duplicate');
    expect(exact.record.aliases!).toHaveLength(1);

    const again = archive.importReplay({ json: replay({ rating: null }), source: 'b', retrievedAt: 't2' });
    expect(again.status).toBe('duplicate');
    expect(again.record).toBe(exact.record);
    expect(again.record.aliases!).toHaveLength(2);
    expect(again.record.aliases![1]).toEqual({ id: 'gen9ou-1001', source: 'b', retrievedAt: 't2', uploadTime: 1_700_000_000 });
    // Primary record fields stay with the first import.
    expect(again.record.source).toBe('a');
    expect(again.record.rating).toBe(1650);
    expect(archive.all()).toHaveLength(1);
  });

  it('deduplicates by content hash under a different id and keeps both ids reachable', () => {
    const archive = new ReplayArchive();
    const first = archive.importReplay({ json: replay(), source: 'a', retrievedAt: 't1' });
    const second = archive.importReplay({ json: replay({ id: 'gen9ou-alias' }), source: 'mirror', retrievedAt: 't2' });

    expect(second.status).toBe('duplicate');
    expect(archive.all()).toHaveLength(1);
    expect(second.record.aliases!.map(alias => alias.id)).toEqual(['gen9ou-1001', 'gen9ou-alias']);
    expect(second.record.aliases![1]).toMatchObject({ source: 'mirror', retrievedAt: 't2', rating: 1650, uploadTime: 1_700_000_000 });
    expect(archive.get('gen9ou-alias')).toBe(first.record);
    expect(archive.get('gen9ou-1001')).toBe(first.record);
  });

  it('fails when the same id arrives with different content', () => {
    const archive = new ReplayArchive();
    archive.importReplay({ json: replay(), source: 'a', retrievedAt: 't1' });

    expect(() => archive.importReplay({
      json: replay({ log: LOG.replace('|win|Alpha', '|win|Bravo'), players: ['Bravo', 'Alpha'] }),
      source: 'b',
      retrievedAt: 't2',
    })).toThrow(/different content|conflict/i);
    expect(archive.all()).toHaveLength(1);
    expect(archive.all()[0]!.aliases!).toHaveLength(1);
  });

  it('keeps add() throwing on duplicates without mutating aliases', () => {
    const archive = new ReplayArchive();
    archive.add({ json: replay(), source: 'a', retrievedAt: 't1' });

    expect(() => archive.add({ json: replay({ id: 'gen9ou-other' }), source: 'b', retrievedAt: 't2' })).toThrow(/already imported/);
    expect(() => archive.add({
      json: replay({ log: LOG.replace('|win|Alpha', '|win|Bravo'), players: ['Bravo', 'Alpha'] }),
      source: 'b',
      retrievedAt: 't2',
    })).toThrow(/different content|conflict|already imported/i);
    expect(archive.all()).toHaveLength(1);
    expect(archive.all()[0]!.aliases!).toHaveLength(1);
  });
});

describe('replay validation', () => {
  const attempt = (json: ReplayJson) => () => new ReplayArchive().importReplay({ json, source: 'a', retrievedAt: 't' });

  it('requires positive Gen 9 OU format evidence', () => {
    expect(attempt(replay({ formatid: undefined, format: undefined }))).toThrow(/format/i);
    expect(attempt(replay({ formatid: 'gen8ou' }))).toThrow(/format/i);
    expect(attempt(replay({ formatid: 9 as unknown as string }))).toThrow(/format/i);
    expect(attempt(replay({ format: '[Gen 8] OU' }))).toThrow(/format|conflict/i);
    expect(attempt(replay({ formatid: 'gen9ou', format: '[Gen 8] OU' }))).toThrow(/conflict|format/i);
    // Either field alone is positive evidence.
    expect(() => new ReplayArchive().importReplay({ json: replay({ format: undefined }), source: 'a', retrievedAt: 't' })).not.toThrow();
    expect(() => new ReplayArchive().importReplay({ json: replay({ formatid: undefined }), source: 'a', retrievedAt: 't' })).not.toThrow();
  });

  it('rejects private replays and malformed private flags', () => {
    expect(attempt(replay({ private: 1 }))).toThrow(/private/i);
    expect(attempt(replay({ private: true }))).toThrow(/private/i);
    expect(attempt(replay({ private: 'yes' as unknown as number }))).toThrow(/private/i);
    expect(() => new ReplayArchive().importReplay({ json: replay({ private: 0 }), source: 'a', retrievedAt: 't' })).not.toThrow();
  });

  it('rejects malformed rating and uploadtime metadata', () => {
    expect(attempt(replay({ rating: '1650' as unknown as number }))).toThrow(/rating/i);
    expect(attempt(replay({ rating: -5 }))).toThrow(/rating/i);
    expect(attempt(replay({ rating: Number.NaN }))).toThrow(/rating/i);
    expect(attempt(replay({ uploadtime: 'yesterday' as unknown as number }))).toThrow(/uploadtime/i);
    expect(attempt(replay({ uploadtime: -1 }))).toThrow(/uploadtime/i);
  });

  it('rejects malformed identity and provenance inputs', () => {
    expect(attempt(replay({ id: '' }))).toThrow(/id/i);
    expect(attempt(replay({ id: 42 as unknown as string }))).toThrow(/id/i);
    expect(attempt(asReplay(null))).toThrow(/object/i);
    expect(attempt(asReplay([]))).toThrow(/object/i);
    expect(() => new ReplayArchive().importReplay({ json: replay(), source: ' ', retrievedAt: 't' })).toThrow(/source/i);
    expect(() => new ReplayArchive().importReplay({ json: replay(), source: 'a', retrievedAt: '' })).toThrow(/retrievedAt/i);
  });

  it('rejects malformed players and conflicts with the log', () => {
    expect(attempt(replay({ players: ['Alpha'] }))).toThrow(/players/i);
    expect(attempt(replay({ players: ['Alpha', 'Alpha'] }))).toThrow(/players/i);
    expect(attempt(replay({ players: 'Alpha' as unknown as string[] }))).toThrow(/players/i);
    expect(attempt(replay({ log: LOG.replace('|win|Alpha', '|win|Charlie') }))).toThrow(/win|player|conflict/i);
    const playerLog = ['|player|p1|Zed|avatar', '|player|p2|Bravo|avatar', LOG].join('\n');
    expect(attempt(replay({ log: playerLog }))).toThrow(/conflict|player/i);
  });

  it('validates the battle log', () => {
    expect(attempt(replay({ log: undefined }))).toThrow(/log/i);
    expect(attempt(replay({ log: '' }))).toThrow(/log/i);
    expect(attempt(replay({ log: 'not a battle log' }))).toThrow(/log/i);
    expect(attempt(replay({ log: 42 as unknown as string }))).toThrow(/log/i);
    expect(attempt(replay({ log: '|poke|p1|Great Tusk, M|' }))).toThrow(/log|turn/i);
    expect(attempt(replay({ log: `${LOG}\n|win|Bravo` }))).toThrow(/win|conflict/i);
  });

  it('also validates JSON passed through add()', () => {
    expect(() => new ReplayArchive().add({ json: replay({ formatid: 'gen8ou' }), source: 'a', retrievedAt: 't' })).toThrow(/format/i);
    expect(() => new ReplayArchive().add({ json: replay({ private: 1 }), source: 'a', retrievedAt: 't' })).toThrow(/private/i);
  });
});

describe('fetchReplayWithCache retrieval metadata and rate limits', () => {
  const makeDir = (): string => {
    const dir = mkdtempSync(join(tmpdir(), 'replay-cache-'));
    dirs.push(dir);
    return dir;
  };
  const okReplay = () => new Response(JSON.stringify(replay()), { status: 200 });

  it('honors a 429 Retry-After delay in seconds and stamps retrievedAt', async () => {
    const dir = makeDir();
    let calls = 0;
    const fetcher = (async () => {
      calls++;
      if (calls === 1) return new Response('rate limited', { status: 429, headers: { 'Retry-After': '2' } });
      return okReplay();
    }) as typeof fetch;
    const sleeps: number[] = [];

    const first = await fetchReplayWithCache('https://replay.example/rl', dir, {
      fetcher,
      sleep: async ms => void sleeps.push(ms),
      backoffMs: 10,
      now: () => new Date('2026-01-02T03:04:05.000Z'),
    });

    expect(sleeps).toEqual([2000]);
    expect(first.fromCache).toBe(false);
    expect(first.retrievedAt).toBe('2026-01-02T03:04:05.000Z');

    const second = await fetchReplayWithCache('https://replay.example/rl', dir, {
      fetcher,
      sleep: async ms => void sleeps.push(ms),
      now: () => new Date('2027-01-01T00:00:00.000Z'),
    });
    expect(second.fromCache).toBe(true);
    expect(second.retrievedAt).toBe('2026-01-02T03:04:05.000Z');
    expect(calls).toBe(2);
  });

  it('honors a 429 Retry-After HTTP date', async () => {
    const dir = makeDir();
    const now = new Date('2026-01-02T00:00:00.000Z');
    let calls = 0;
    const fetcher = (async () => {
      calls++;
      if (calls === 1) {
        return new Response('rate limited', {
          status: 429,
          headers: { 'Retry-After': new Date(now.getTime() + 5000).toUTCString() },
        });
      }
      return okReplay();
    }) as typeof fetch;
    const sleeps: number[] = [];

    await fetchReplayWithCache('https://replay.example/rl-date', dir, {
      fetcher,
      sleep: async ms => void sleeps.push(ms),
      now: () => now,
    });

    expect(sleeps).toEqual([5000]);
  });

  it('falls back to exponential backoff for a 429 without Retry-After', async () => {
    const dir = makeDir();
    let calls = 0;
    const fetcher = (async () => {
      calls++;
      if (calls < 3) return new Response('rate limited', { status: 429 });
      return okReplay();
    }) as typeof fetch;
    const sleeps: number[] = [];

    await fetchReplayWithCache('https://replay.example/rl-plain', dir, {
      fetcher,
      sleep: async ms => void sleeps.push(ms),
      backoffMs: 10,
    });

    expect(sleeps).toEqual([10, 20]);
  });

  it('writes the cache atomically and never caches a malformed body', async () => {
    const dir = makeDir();
    const badFetcher = (async () => new Response('not json', { status: 200 })) as typeof fetch;
    await expect(fetchReplayWithCache('https://replay.example/bad', dir, {
      fetcher: badFetcher,
      sleep: async () => undefined,
      retries: 1,
      backoffMs: 1,
    })).rejects.toThrow();
    expect(readdirSync(dir)).toEqual([]);

    const good = await fetchReplayWithCache('https://replay.example/good', dir, {
      fetcher: (async () => okReplay()) as typeof fetch,
      now: () => '2026-01-02T00:00:00.000Z',
    });
    const files = readdirSync(dir);
    expect(files).toHaveLength(1);
    expect(files[0]).not.toContain('.tmp');
    const cached = JSON.parse(readFileSync(join(dir, files[0]!), 'utf8')) as { retrievedAt: string; json: ReplayJson };
    expect(cached.retrievedAt).toBe(good.retrievedAt);
    expect(cached.json.id).toBe('gen9ou-1001');
  });

  it('reads a legacy raw-JSON cache entry and reports a retrievedAt', async () => {
    const dir = makeDir();
    const url = 'https://replay.example/legacy';
    const cachePath = join(dir, `${createHash('sha256').update(url).digest('hex')}.json`);
    writeFileSync(cachePath, JSON.stringify(replay()));
    expect(existsSync(cachePath)).toBe(true);

    const result = await fetchReplayWithCache(url, dir, {
      fetcher: (async () => { throw new Error('must not fetch'); }) as typeof fetch,
    });

    expect(result.fromCache).toBe(true);
    expect(result.json.id).toBe('gen9ou-1001');
    expect(typeof result.retrievedAt).toBe('string');
    expect(result.retrievedAt.length).toBeGreaterThan(0);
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

it('accepts a vacant player slot after disconnect and checks protocol format claims', () => {
  const importLog = (log: string) => new ReplayArchive().importReplay({
    json: replay({ log }), source: 'public fixture', retrievedAt: '2026-01-02T00:00:00Z',
  });
  expect(importLog(LOG + '\n|player|p1|').status).toBe('added');
  expect(() => importLog('|tier|[Gen 9] UU\n' + LOG)).toThrow(/format/);
  expect(() => importLog('|gen|8\n' + LOG)).toThrow(/format/);
  expect(() => new ReplayArchive().importReplay({
    json: replay({ formatid: 'gen9uu' }), source: 'public fixture', retrievedAt: '2026-01-02T00:00:00Z',
  })).toThrow(/format/);
});

it('flags uncertainAttribution and clears conflicting moves when >4 moves appear under one identity', () => {
  const illusionLog = [
    '|poke|p1|Great Tusk|',
    '|poke|p2|Gliscor, M|',
    '|start',
    '|switch|p1a: Great Tusk|Great Tusk|100/100',
    '|switch|p2a: Gliscor|Gliscor, M|100/100',
    '|turn|1',
    '|move|p1a: Great Tusk|Headlong Rush|p2a: Gliscor',
    '|move|p1a: Great Tusk|Ice Spinner|p2a: Gliscor',
    '|move|p1a: Great Tusk|Rapid Spin|p2a: Gliscor',
    '|move|p1a: Great Tusk|Stealth Rock|p2a: Gliscor',
    '|move|p1a: Great Tusk|Close Combat|p2a: Gliscor',
    '|win|Alpha',
  ].join('\n');
  const inferred = inferSets(illusionLog);
  const tusk = inferred.p1.find(s => s.species === 'Great Tusk')!;
  expect(tusk.uncertainAttribution).toBe(true);
  expect(tusk.revealedMoves).toEqual([]);
});
