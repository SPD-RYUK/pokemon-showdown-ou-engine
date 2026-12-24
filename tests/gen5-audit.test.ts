import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const sha256Hex = (data: string | Buffer): string => createHash('sha256').update(data).digest('hex');
const selectionKey = (id: string): string => sha256Hex(Buffer.from(id, 'utf8'));
const epoch = (iso: string): number => Math.floor(Date.parse(iso) / 1000);

const UV_PY = ['run', '--offline', '--no-project', '--with', 'pyarrow', '--python', '3.12', 'python'] as const;

// Keep the Node-only suite usable without the optional parquet toolchain.
const python = ['python3', 'python'].find(cmd =>
  spawnSync(cmd, ['-c', 'import pyarrow'], { timeout: 10000 }).status === 0);
const command = python ?? 'uv';
const prefix = python ? [] : UV_PY;
const available = !!python || spawnSync(command, [...prefix, '-c', 'import pyarrow'], { timeout: 10000 }).status === 0;

function runAudit(args: string[]) {
  return spawnSync(command, [...prefix, 'scripts/gen5-audit.py', ...args], { encoding: 'utf8', timeout: 120_000 });
}

type FixtureRow = {
  id: string;
  log: string;
  rating: number | null;
  uploadtime: number;
  formatid: string;
};

function makeLog(unique: string, overrides: { tier?: boolean; rated?: boolean; win?: boolean; tie?: boolean; turn?: boolean } = {}): string {
  const lines = [
    overrides.tier === false ? '|tier|[Gen 9] LC' : '|tier|[Gen 9] OU',
    '|gen|9',
    ...(overrides.rated === false ? [] : ['|rated|']),
    '|player|p1|Alice|1500',
    '|player|p2|Bob|1500',
    '|poke|p1|Dragonite|Dragonite, L50',
    '|poke|p2|Garchomp|Garchomp, L50',
    ...(overrides.turn === false ? [] : ['|turn|1']),
    `|move|p1|${unique}|p2|100`,
    ...(overrides.tie ? ['|tie|'] : overrides.win === false ? [] : ['|win|Alice']),
  ];
  return lines.join('\n');
}

function eligibleRows(): FixtureRow[] {
  const specs: Array<[string, string, number]> = [
    ['gen9ou-1001', '2026-08-15T12:00:00Z', 1200],
    ['gen9ou-1002', '2026-08-20T12:00:00Z', 1750],
    ['gen9ou-1003', '2026-09-02T12:00:00Z', 1499],
    ['gen9ou-1004', '2026-09-10T12:00:00Z', 1800],
    ['gen9ou-1005', '2026-09-20T12:00:00Z', 1600],
    ['gen9ou-1006', '2026-08-01T00:00:00Z', 1000],
  ];
  return specs.map(([id, iso, rating]) => ({
    id,
    log: makeLog(`move-${id}`),
    rating,
    uploadtime: epoch(iso),
    formatid: 'gen9ou',
  }));
}

function fixtureRows(): FixtureRow[] {
  const eligible = eligibleRows();
  const first = eligible[0]!;
  return [
    ...eligible,
    // exact duplicate id + log
    { ...first },
    // same normalized log (CRLF variant), different id
    { id: 'gen9ou-2001', log: first.log.replace(/\n/g, '\r\n'), rating: 1700, uploadtime: epoch('2026-09-01T00:00:00Z'), formatid: 'gen9ou' },
    // one exclusion per funnel step, otherwise eligible
    { id: 'gen9lc-3001', log: makeLog('move-format'), rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9lc' },
    { id: 'custom-3002', log: makeLog('move-prefix'), rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3003', log: makeLog('move-outside'), rating: 1500, uploadtime: epoch('2026-10-01T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3004', log: makeLog('move-norating'), rating: null, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3005', log: '', rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3006', log: makeLog('move-notier', { tier: false }), rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3007', log: makeLog('move-norated', { rated: false }), rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3008', log: makeLog('move-tie', { win: false, tie: true }), rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
    { id: 'gen9ou-3009', log: makeLog('move-noturn', { turn: false }), rating: 1500, uploadtime: epoch('2026-08-10T00:00:00Z'), formatid: 'gen9ou' },
  ];
}

function writeFixtureParquet(path: string, rows: FixtureRow[]): void {
  const code = `
import json, sys
import pyarrow as pa
import pyarrow.parquet as pq
rows = json.load(open(sys.argv[2]))
table = pa.table({
    "id": pa.array([r["id"] for r in rows], type=pa.string()),
    "log": pa.array([r["log"] for r in rows], type=pa.string()),
    "rating": pa.array([r["rating"] for r in rows], type=pa.float64()),
    "uploadtime": pa.array([r["uploadtime"] for r in rows], type=pa.int64()),
    "formatid": pa.array([r["formatid"] for r in rows], type=pa.string()),
})
pq.write_table(table, sys.argv[1])
`;
  const rowsPath = `${path}.rows.json`;
  writeFileSync(rowsPath, JSON.stringify(rows));
  const result = spawnSync(command, [...prefix, '-c', code, path, rowsPath], { encoding: 'utf8', timeout: 120_000 });
  expect(result.status, `${result.stderr}\n${result.stdout}`).toBe(0);
}

function setupFixture() {
  const dir = mkdtempSync(join(tmpdir(), 'gen5-audit-'));
  const rows = fixtureRows();
  const parquet = join(dir, 'fixture.parquet');
  writeFixtureParquet(parquet, rows);
  const sourceSha256 = sha256Hex(readFileSync(parquet));
  const manifestPath = join(dir, 'source-manifest.json');
  writeFileSync(manifestPath, JSON.stringify({ selection: { sha256: sourceSha256 } }));
  return { dir, rows, parquet, manifestPath, sourceSha256 };
}

const cleanup = (dir: string): void => rmSync(dir, { recursive: true, force: true });

describe.skipIf(!available)('scripts/gen5-audit.py (requires Python + pyarrow)', () => {
  it('exports a deterministic bounded selection with exclusion/coverage manifest', { timeout: 180_000 }, () => {
    const fx = setupFixture();
    try {
      const limit = 4;
      const expected = eligibleRows()
        .map((r) => ({ id: r.id, key: selectionKey(r.id), rating: r.rating as number, uploadtime: r.uploadtime }))
        .sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : a.id < b.id ? -1 : 1))
        .slice(0, limit);

      const runTo = (name: string) => {
        const outDir = join(fx.dir, name);
        const result = runAudit([
          '--parquet', fx.parquet,
          '--manifest', fx.manifestPath,
          '--out-dir', outDir,
          '--limit', String(limit),
          '--batch-size', '3',
        ]);
        expect(result.status, `${result.stderr}\n${result.stdout}`).toBe(0);
        return outDir;
      };

      const out1 = runTo('out1');
      const out2 = runTo('out2');

      const jsonl1 = readFileSync(join(out1, 'replays.jsonl'));
      const jsonl2 = readFileSync(join(out2, 'replays.jsonl'));
      expect(jsonl2.equals(jsonl1)).toBe(true);

      const manifestText1 = readFileSync(join(out1, 'manifest.json'), 'utf8');
      const manifestText2 = readFileSync(join(out2, 'manifest.json'), 'utf8');
      expect(manifestText2).toBe(manifestText1);
      const manifest = JSON.parse(manifestText1) as Record<string, any>;

      const exported = jsonl1.toString('utf8').trim().split('\n').map((l) => JSON.parse(l) as Record<string, unknown>);
      expect(exported.map((r) => r.id)).toEqual(expected.map((r) => r.id));
      for (const row of exported) {
        expect(Object.keys(row)).toEqual(['id', 'log', 'rating', 'uploadtime', 'formatid']);
        expect(row.formatid).toBe('gen9ou');
        expect(typeof row.log).toBe('string');
        expect(row.log as string).toContain('|rated|');
      }
      expect(new Set(exported.map((r) => r.id as string)).size).toBe(limit);

      expect(manifest.source.sha256).toBe(fx.sourceSha256);
      expect(manifest.hashes.replaysJsonlSha256).toBe(sha256Hex(jsonl1));
      expect(manifest.selection).toMatchObject({ limit, selectedCount: limit, eligibleUniqueCount: 6, rule: expect.stringContaining('sha256(id)') });
      expect(manifest.exclusions).toMatchObject({
        totalRows: fx.rows.length,
        excludedFormatid: 1,
        excludedIdPrefix: 1,
        excludedOutsideWindow: 1,
        excludedRating: 1,
        excludedMissingLog: 1,
        excludedLogMarkers: 2,
        excludedTieOrNoWinner: 1,
        excludedMissingTurn: 1,
        duplicateId: 1,
        duplicateContentHash: 1,
        eligibleUnique: 6,
        unselectedEligible: 2,
        selected: limit,
      });
      const months: Record<string, number> = {};
      for (const e of expected) {
        const m = new Date(e.uploadtime * 1000).toISOString().slice(0, 7);
        months[m] = (months[m] ?? 0) + 1;
      }
      expect(manifest.coverage.selected.count).toBe(limit);
      expect(manifest.coverage.selected.uploadtimeByMonth).toEqual(months);
      expect(manifest.coverage.selected.rating.min).toBe(Math.min(...expected.map((e) => e.rating)));
      expect(manifest.coverage.selected.rating.max).toBe(Math.max(...expected.map((e) => e.rating)));
      expect(manifest.coverage.eligible.count).toBe(6);
      expect(existsSync(join(out1, '.gen5-audit.tmp.sqlite'))).toBe(false);
    } finally {
      cleanup(fx.dir);
    }
  });

  it('refuses a parquet whose sha256 does not match the source manifest', { timeout: 180_000 }, () => {
    const fx = setupFixture();
    try {
      writeFileSync(fx.manifestPath, JSON.stringify({ selection: { sha256: '0'.repeat(64) } }));
      const outDir = join(fx.dir, 'out-bad-hash');
      const result = runAudit([
        '--parquet', fx.parquet,
        '--manifest', fx.manifestPath,
        '--out-dir', outDir,
        '--limit', '2',
      ]);
      expect(result.status).not.toBe(0);
      expect(`${result.stderr}\n${result.stdout}`).toMatch(/sha256/i);
      expect(existsSync(join(outDir, 'replays.jsonl'))).toBe(false);
    } finally {
      cleanup(fx.dir);
    }
  });

  it('refuses a limit above the eligible unique count and writes no export', { timeout: 180_000 }, () => {
    const fx = setupFixture();
    try {
      const outDir = join(fx.dir, 'out-too-many');
      const result = runAudit([
        '--parquet', fx.parquet,
        '--manifest', fx.manifestPath,
        '--out-dir', outDir,
        '--limit', '999',
      ]);
      expect(result.status).not.toBe(0);
      expect(`${result.stderr}\n${result.stdout}`).toMatch(/eligible|limit/i);
      expect(existsSync(join(outDir, 'replays.jsonl'))).toBe(false);
    } finally {
      cleanup(fx.dir);
    }
  });
});
