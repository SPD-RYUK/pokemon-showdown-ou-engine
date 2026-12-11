import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { buildBenchmarkSpec, pilotScore, runBenchmark } from '../src/report/benchmark.js';
import { loadTeamRef } from '../src/schedule/manifest.js';
import { ResultsStore, type BattleRow } from '../src/storage/sqlite.js';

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

const teams = () => ({ offense: loadTeamRef('offense', 'data/teams/curated/offense.txt') });

const spec = (overrides: Partial<Parameters<typeof buildBenchmarkSpec>[0]> = {}) =>
  buildBenchmarkSpec({
    benchmarkId: 'bench-test',
    pilotPolicyId: 'positional-heuristic',
    opponentPolicyIds: ['random-legal'],
    teams: teams(),
    pairsPerPairing: 2,
    baseSeed: 77,
    createdAt: '2026-01-01T00:00:00.000Z',
    ...overrides,
  });

describe('runBenchmark', () => {
  it('runs a frozen paired benchmark and reports promotion evidence', async () => {
    const store = new ResultsStore(dbPath());
    stores.push(store);

    const report = await runBenchmark({ store, spec: spec(), teams: teams() });

    expect(report.pairings).toHaveLength(1);
    expect(report.pairings[0]!.battles).toBe(4);
    expect(report.pairings[0]!.incumbentBattles).toBe(4);
    expect(report.pairings[0]!.pairs).toBe(2);
    expect(report.pairings[0]!.diff.n).toBe(2);
    expect(report.pairings[0]!.complete).toBe(true);
    expect(report.pairings[0]!.status).toMatchObject({ total: 4, completed: 4, failed: 0 });
    expect(report.pairings[0]!.incumbentStatus).toMatchObject({ total: 4, completed: 4, failed: 0 });
    expect(report.latency['positional-heuristic']!.samples).toBeGreaterThan(0);
    expect(report.latency['greedy-damage']!.samples).toBeGreaterThan(0);
    expect(report.latency['random-legal']!.samples).toBeGreaterThan(0);
    expect(report.promotion).toMatchObject({
      candidate: 'positional-heuristic@1.1.0',
      incumbent: 'greedy-damage@1.1.0',
      complete: true,
    });
    expect(report.missingCoverage.some(item => item.includes('independent'))).toBe(true);
  }, 120_000);

  it('refuses a team that changed after the spec was frozen', async () => {
    const store = new ResultsStore(dbPath());
    stores.push(store);
    const frozen = spec();
    frozen.archetypes[0]!.teamHash = 'deadbeef';

    await expect(runBenchmark({ store, spec: frozen, teams: teams() })).rejects.toThrow(
      /changed since the spec was frozen/,
    );
  }, 120_000);
});

describe('pilotScore', () => {
  const row = (winner: string, p1Policy: string, p2Policy: string) =>
    ({ id: 'b', p1: { policyId: p1Policy }, p2: { policyId: p2Policy }, result: { winner } }) as unknown as BattleRow;

  it('counts a tie as half a win and maps the pilot side correctly', () => {
    expect(pilotScore(row('tie', 'pilot', 'opp'), 'pilot')).toBe(0.5);
    expect(pilotScore(row('p1', 'pilot', 'opp'), 'pilot')).toBe(1);
    expect(pilotScore(row('p2', 'pilot', 'opp'), 'pilot')).toBe(0);
    expect(pilotScore(row('p1', 'opp', 'pilot'), 'pilot')).toBe(0);
    expect(pilotScore(row('p2', 'opp', 'pilot'), 'pilot')).toBe(1);
  });
});
