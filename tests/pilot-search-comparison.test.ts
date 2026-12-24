import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  SIMULATOR_SEARCH_POLICY_ID,
  STATIC_SEARCH_POLICY_ID,
  assertValidPilotComparisonFlags,
  searchComparisonArms,
} from '../src/report/pilot-search-comparison.js';

const dirs: string[] = [];
const tmp = () => {
  const dir = mkdtempSync(join(tmpdir(), 'pilot-search-'));
  dirs.push(dir);
  return dir;
};
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe('searchComparisonArms', () => {
  it('orders heuristic incumbent, static search, simulator search, then standard Decider', () => {
    const arms = searchComparisonArms({
      incumbentPolicyId: 'positional-heuristic',
      localOnly: false,
      standardModel: 'perplexity/pplx-decider-v1.3:free',
    });

    expect(arms.map(arm => arm.label)).toEqual(['heuristic', 'search-oneturn', 'simulator-search', 'standard']);
    expect(arms.map(arm => arm.policyId)).toEqual([
      'positional-heuristic',
      STATIC_SEARCH_POLICY_ID,
      SIMULATOR_SEARCH_POLICY_ID,
      'pplx-decider',
    ]);
    expect(arms.map(arm => arm.model)).toEqual([null, null, null, 'perplexity/pplx-decider-v1.3:free']);
    expect(STATIC_SEARCH_POLICY_ID).toBe('search-oneturn');
    expect(SIMULATOR_SEARCH_POLICY_ID).toBe('simulator-search');
  });

  it('passes the frozen incumbent policy id through instead of hardcoding positional', () => {
    const arms = searchComparisonArms({
      incumbentPolicyId: 'greedy-damage',
      localOnly: false,
      standardModel: 'm',
    });
    expect(arms[0]).toEqual({ label: 'heuristic', policyId: 'greedy-damage', model: null });
  });

  it('local-only omits the network Decider arm entirely (no flash either)', () => {
    const arms = searchComparisonArms({
      incumbentPolicyId: 'positional-heuristic',
      localOnly: true,
      standardModel: 'perplexity/pplx-decider-v1.3:free',
    });

    expect(arms.map(arm => arm.label)).toEqual(['heuristic', 'search-oneturn', 'simulator-search']);
    expect(arms.every(arm => arm.model === null)).toBe(true);
    expect(arms.map(arm => arm.policyId)).not.toContain('pplx-decider');
    expect(arms.map(arm => arm.policyId)).not.toContain('pplx-decider-flash');
  });
});

describe('assertValidPilotComparisonFlags', () => {
  it('accepts default, search-comparison, and search-comparison + local-only', () => {
    expect(() => assertValidPilotComparisonFlags({ mode: 'default', localOnly: false, fakeProvider: false })).not.toThrow();
    expect(() => assertValidPilotComparisonFlags({ mode: 'search-comparison', localOnly: false, fakeProvider: false })).not.toThrow();
    expect(() => assertValidPilotComparisonFlags({ mode: 'search-comparison', localOnly: true, fakeProvider: false })).not.toThrow();
  });

  it('rejects local-only without search-comparison', () => {
    expect(() =>
      assertValidPilotComparisonFlags({ mode: 'default', localOnly: true, fakeProvider: false }),
    ).toThrow(/--local-only requires --search-comparison/);
  });

  it('rejects local-only combined with the fake provider (it simulates the excluded network arm)', () => {
    expect(() =>
      assertValidPilotComparisonFlags({ mode: 'search-comparison', localOnly: true, fakeProvider: true }),
    ).toThrow(/--local-only.*--fake-provider/);
  });
});

describe('pilot-compare CLI flag validation (no battles run)', () => {
  it('exits 2 for --local-only without --search-comparison before opening the database', () => {
    const dir = tmp();
    const dbPath = join(dir, 'results.sqlite');
    const result = spawnSync(
      process.execPath,
      ['--import', 'tsx', 'scripts/pilot-compare.ts', '--local-only'],
      { cwd: process.cwd(), env: { ...process.env, POKESHOW_DB_PATH: dbPath }, encoding: 'utf8' },
    );

    expect(result.status).toBe(2);
    expect(result.stderr).toContain('--local-only requires --search-comparison');
    expect(existsSync(dbPath)).toBe(false);
  }, 60_000);

  it('exits 2 for --search-comparison --local-only --fake-provider before opening the database', () => {
    const dir = tmp();
    const dbPath = join(dir, 'results.sqlite');
    const result = spawnSync(
      process.execPath,
      ['--import', 'tsx', 'scripts/pilot-compare.ts', '--search-comparison', '--local-only', '--fake-provider'],
      { cwd: process.cwd(), env: { ...process.env, POKESHOW_DB_PATH: dbPath }, encoding: 'utf8' },
    );

    expect(result.status).toBe(2);
    expect(result.stderr).toContain('--local-only');
    expect(existsSync(dbPath)).toBe(false);
  }, 60_000);
});
