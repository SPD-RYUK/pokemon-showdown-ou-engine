import { expect, it } from 'vitest';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { importDataset } from '../src/data/import.js';

it('freezes a selection and verifies it on repeat without fetching again', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'metagame-'));
  const input = join(dir, 'selection.json');
  const output = join(dir, 'freeze');
  const log = '|tier|[Gen 9] OU\n|poke|p1|Pikachu|\n|turn|1\n|win|Alice';
  const rows = ['gen9ou-10', 'gen9ou-11'].map(id => ({
    id, source: 'https://example.org/' + id, retrievedAt: '2026-07-01T00:00:00Z',
    json: { id, log, formatid: 'gen9ou', uploadtime: 1781300000 },
  }));
  const selection = { usageMonth: '2026-05', usageWeight: 1695, cutoff: '2026-07-01', minRating: 1700, replays: rows };
  writeFileSync(input, JSON.stringify(selection));
  const usage = { info: { metagame: 'gen9ou', cutoff: 1695 }, data: { Pikachu: { Moves: { tackle: 3 } } } };
  try {
    const manifest = await importDataset(input, output, async () => new Response(JSON.stringify(usage)));
    expect(manifest.counts).toMatchObject({ requested: 2, unique: 1, skipped: 1, failed: 0 });
    expect(await importDataset(input, output, async () => { throw Error('unexpected fetch'); })).toEqual(manifest);
    writeFileSync(join(output, 'battles.jsonl'), readFileSync(join(output, 'battles.jsonl'), 'utf8') + 'tampered');
    await expect(importDataset(input, output)).rejects.toThrow(/checksum/);
    writeFileSync(input, JSON.stringify({ ...selection, minRating: 1500 }));
    await expect(importDataset(input, output)).rejects.toThrow(/selection/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

it('fetches listed IDs through the shared cache and accounts for format rejections', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'metagame-direct-'));
  const input = join(dir, 'select.json');
  const ids = ['gen9ou-10','gen9ou-11'];
  writeFileSync(input, JSON.stringify({
    usageMonth: '2026-01', usageWeight: 1695, cutoff: '2026-04-01', minRating: 1700, replays: ids.map(id => ({id})),
  }));
  let calls = 0;
  const fetcher: typeof fetch = async url => {
    if (String(url).startsWith('https://www.smogon.com/')) {
      return Response.json({ info: { metagame: 'gen9ou', cutoff: 1695 }, data: { Pikachu: { Moves: { tackle: 1 } } } });
    }
    calls++;
    const id = String(url).split('/').pop()!.replace('.json', '');
    return Response.json({ id, formatid: id === ids[0] ? 'gen9ou' : 'gen9uu',
      log: '|poke|p1|Pikachu|\n|turn|1\n|win|A', uploadtime: 1770000000 });
  };
  try {
    const first = await importDataset(input, join(dir, 'first'), fetcher);
    const second = await importDataset(input, join(dir, 'second'), fetcher);
    expect(first.counts).toMatchObject({ fetched: 2, unique: 1, skipped: 1, failed: 0 });
    expect(second.counts).toMatchObject({ fetched: 0, cached: 2, unique: 1, skipped: 1 });
    expect(calls).toBe(2);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
