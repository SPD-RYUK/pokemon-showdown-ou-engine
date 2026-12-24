import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  roster,
  runPanel,
  scheduleFor,
  transferCells,
  transferRoster,
} from '../scripts/gen5-panel.js';
import { rainArms, replyArms, transferArms } from '../scripts/gen5-reply-panel.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { createMcts } from '../src/policies/mcts.js';
import type { ReplyNet } from '../src/policies/gen5-reply.js';

const dirs: string[] = [];
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

describe('gen5 transfer screen', () => {
  it('validates all 6 independent transfer opponent fixtures as legal Gen 9 OU teams', () => {
    const teams = transferRoster();
    for (const [teamName] of transferCells) {
      expect(teams[teamName]).toBeDefined();
      expect(teams[teamName]!.team).toHaveLength(6);
      expect(teams[teamName]!.sha256).toMatch(/^[0-9a-f]{64}$/);
    }
    // Original roster remains unchanged.
    expect(Object.keys(roster())).not.toContain('transfer-bulky-setup');
  });

  it('preserves existing all/rain schedules while scheduling 6 cells for transfer scope', () => {
    expect(scheduleFor(710901, 1, replyArms, 'all')).toHaveLength(8 * 2 * replyArms.length);
    expect(scheduleFor(710901, 1, rainArms, 'rain')).toHaveLength(2 * 2 * rainArms.length);
    expect(scheduleFor(710901, 1, transferArms, 'transfer')).toHaveLength(6 * 2 * transferArms.length);
  });

  it('flags zero-opportunity setup arm as unevaluable and confirms non-zero eligibility with real setup moves', async () => {
    const baseDir = mkdtempSync(join(tmpdir(), 'gen5-transfer-test-'));
    dirs.push(baseDir);
    const teams = transferRoster();
    const pressure = validateTeamFile('data/teams/fixtures/gen5-pressure.txt');
    teams.pressure = { team: assertLegalTeam(pressure), sha256: 'a'.repeat(64) };

    const makeNet = (setupMoves: string[]): ReplyNet => ({
      head: 'setup',
      setup: new Set(setupMoves),
      predict: () => [0.15, 0.7, 0.1],
    });

    // 1. Empty setup set -> zero eligible decisions -> flagged unevaluable.
    const outEmpty = join(baseDir, 'empty');
    await runPanel(
      outEmpty,
      710901,
      1,
      teams,
      'pressure',
      ['raw', 'setup'] as const,
      'fixture',
      'b'.repeat(64),
      (arm, seed) =>
        createMcts(seed, {
          nodes: 4,
          worlds: 1,
          maxDepth: 2,
          replyNet: arm === 'raw' ? undefined : makeNet([]),
        }),
      { development: 'c'.repeat(64), source: 'd'.repeat(64), parity: 0, scope: 'rain' },
    );
    const emptyReport = JSON.parse(readFileSync(join(outEmpty, 'report.json'), 'utf8'));
    expect(emptyReport.summary.setup.eligibleReplySamples).toBe(0);
    expect(emptyReport.summary.setup.evaluable).toBe(false);
    expect(emptyReport.summary.setup.unevaluableReason).toBe('no-eligible-decisions');
    expect(emptyReport.unevaluableArms).toContain('setup');

    // 2. Real setup moves on transfer-bulky-setup -> non-zero eligibleReplySamples & reweightedSamples!
    const outActive = join(baseDir, 'active');
    const setupMoves = [
      'calmmind',
      'swordsdance',
      'nastyplot',
      'dragondance',
      'bulkup',
      'irondefense',
      'agility',
      'growth',
    ];
    // Run on rain scope with rain overridden to bulky-setup team for a fast 2-game unit test.
    const miniTeams = { ...teams, rain: teams['transfer-bulky-setup']! };
    await runPanel(
      outActive,
      710902,
      1,
      miniTeams,
      'pressure',
      ['raw', 'setup'] as const,
      'fixture',
      'b'.repeat(64),
      (arm, seed) =>
        createMcts(seed, {
          nodes: 4,
          worlds: 1,
          maxDepth: 2,
          replyNet: arm === 'raw' ? undefined : makeNet(setupMoves),
        }),
      { development: 'c'.repeat(64), source: 'd'.repeat(64), parity: 0, scope: 'rain' },
    );
    const activeReport = JSON.parse(readFileSync(join(outActive, 'report.json'), 'utf8'));
    expect(activeReport.summary.setup.eligibleReplySamples).toBeGreaterThan(0);
    expect(activeReport.summary.setup.reweightedSamples).toBeGreaterThan(0);
    expect(activeReport.summary.setup.evaluable).toBe(true);
    expect(activeReport.unevaluableArms).not.toContain('setup');
  }, 60000);
});
