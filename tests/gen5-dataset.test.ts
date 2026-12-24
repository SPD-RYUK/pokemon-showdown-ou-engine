import { it, expect } from 'vitest';
import { makeExample, partition } from '../scripts/gen5-dataset.js';
import { buildDataset } from '../scripts/gen5-dataset.js';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';

const start = [
  '|tier|[Gen 9] OU',
  '|rated|',
  '|start',
  '|switch|p1a: Private|Pikachu|100/100',
  '|switch|p2a: Other|Dragonite|100/100',
  '|turn|1',
].join('\n');
const log =
  start +
  '\n|-terastallize|p1a: Private|Electric\n|move|p1a: Private|Volt Switch|p2a: Other\n|switch|p1a: Secret|Mew|100/100\n|move|p2a: Other|Struggle|p1a: Secret\n|win|Alice';

it('keeps voluntary pivots, excludes Struggle, never exports personal identifiers or a legal mask', () => {
  const game = makeExample(log);
  expect(game.rows).toHaveLength(1);
  expect(game.rows[0]).toMatchObject({ side: 'p1', turn: 1, move: 'voltswitch', tera: true, switchTo: null });
  expect(JSON.stringify(game)).not.toMatch(/Private|Other|Secret|Alice|mask/);
  expect(game.rows[0]?.x).toEqual(
    makeExample(start + '\n|move|p1a: Private|Splash|p2a: Other\n|win|Bob').rows[0]?.x,
  );
});
it('labels observed switch species and drops called moves', () => {
  const game = makeExample(
    start + '\n|switch|p1a: Secret|Mew, L90|100/100\n|move|p2a: Other|Sleep Talk\n|win|Bob',
  );
  expect(game.rows).toHaveLength(1);
  expect(game.rows[0]).toMatchObject({ move: null, switchTo: 'mew', tera: false });
});
it('holds back the last week of September and refuses October', () => {
  expect(partition(Date.parse('2026-09-23T23:59:59Z') / 1000)).toBe('train');
  expect(partition(Date.parse('2026-09-24T00:00:00Z') / 1000)).toBe('dev');
  expect(() => partition(Date.parse('2026-10-01T00:00:00Z') / 1000)).toThrow();
});
it('quarantines Zoroark preview or a public Illusion reveal from species supervision', () => {
  for (const l of ['|poke|p2|Zoroark-Hisui, M|\n' + log, log + '\n|replace|p1a: Private|Zoroark|100/100']) {
    expect(makeExample(l)).toMatchObject({ illusion: true, rows: [] });
  }
});
it('retains both public player ratings separately from the archive rating', () => {
  expect(makeExample('|player|p1|A|1|1725\n|player|p2|B|1|1528\n' + log).ratings).toEqual([1725, 1528]);
});

it('publishes a verified gzip, withholding the manifest for stale or inconsistent upstream audits', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'reply-dataset-'));
  const hash = (s: Buffer | string) => createHash('sha256').update(s).digest('hex');
  const write = (file: string, x: unknown) => writeFileSync(join(dir, file + '.json'), JSON.stringify(x));
  const other = log.replace('Private', 'Hidden');
  const data =
    [log, other]
      .map((s, i) =>
        JSON.stringify({ log: s, rating: 1730, uploadtime: Date.UTC(2026, 8, i ? 26 : 10) / 1000 }),
      )
      .join('\n') + '\n';
  const expected = hash(data);
  try {
    writeFileSync(join(dir, 'replays.jsonl'), data);
    write('manifest', {
      source: { sha256: 'shard' },
      outputs: { replaysJsonl: { sha256: expected } },
      selection: { selectedCount: 2 },
    });
    write('chronology', {
      selection: expected,
      shard: 'shard',
      counts: { accepted: 2 },
      multipleAliases: 0,
      lowerAliasRatings: 0,
      acceptedHashesSha256: hash([log, other].map((s) => hash('gen9ou\n' + s) + '\n').join('')),
    });
    const all = { rows: 4, cleanRows: 0, riskyRows: 4, cleanSwitchRows: 0, pivotOnlyMoveRows: 2 };
    const labels = { inputSha256: expected, reconciledGames: 2, invalidRecords: 0, strata: { all } };
    write('labels', labels);
    const dest = join(dir, 'ok');
    await buildDataset(dir, dest);
    const bytes = readFileSync(join(dest, 'games.jsonl.gz'));
    expect(JSON.parse(readFileSync(join(dest, 'manifest.json'), 'utf8')).sha256).toBe(hash(bytes));
    const games = gunzipSync(bytes)
      .toString()
      .trim()
      .split('\n')
      .map((x) => JSON.parse(x));
    expect(games.map((g) => g.split)).toEqual(['train', 'dev']);
    expect(games.map((g) => g.rows.length)).toEqual([1, 1]);
    all.pivotOnlyMoveRows = 1;
    write('labels', labels);
    await expect(buildDataset(dir, join(dir, 'bad'))).rejects.toThrow(/label audit/);
    expect(existsSync(join(dir, 'bad', 'manifest.json'))).toBe(false);
    write('labels', { ...labels, inputSha256: 'wrong' });
    await expect(buildDataset(dir, join(dir, 'stale'))).rejects.toThrow(/audits/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
