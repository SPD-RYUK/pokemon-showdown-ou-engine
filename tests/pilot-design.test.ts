import { describe, expect, it } from 'vitest';
import {
  devOpponentDescriptor,
  finalOpponentDescriptors,
  scoreByManifestRole,
  selectIncumbent,
  DEV_TIE_BREAK_RULE,
} from '../src/report/pilot-design.js';
import { loadTeamRef, type TeamRef } from '../src/schedule/manifest.js';
import { buildPairedManifest } from '../src/schedule/manifest.js';
import type { BattleRow } from '../src/storage/sqlite.js';

const teams: Record<string, TeamRef> = {
  offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
  balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
  stall: loadTeamRef('stall', 'data/teams/curated/stall.txt'),
};

describe('pilot-compare opponent design', () => {
  it('freezes a development opponent disjoint from the final opponents', () => {
    const dev = devOpponentDescriptor(teams.offense!);
    const finals = finalOpponentDescriptors(teams);

    expect(dev).toMatchObject({ policyId: 'random-legal', teamId: 'offense', teamHash: teams.offense!.hash });
    expect(dev.policyVersion.length).toBeGreaterThan(0);
    expect(finals).toHaveLength(2);
    for (const final of finals) {
      expect(final.policyId).toBe('greedy-damage');
      expect([teams.balance!.hash, teams.stall!.hash]).toContain(final.teamHash);
      // Disjoint pool: neither the policy nor the team identity is reused.
      expect(final.policyId).not.toBe(dev.policyId);
      expect(final.teamHash).not.toBe(dev.teamHash);
    }
  });

  it('selects the incumbent by score then the declared tie-break, and fails on incomplete coverage', () => {
    const tied = [
      { baseline: 'positional-heuristic', meanScore: 1, battles: 20, complete: true },
      { baseline: 'greedy-damage', meanScore: 1, battles: 20, complete: true },
      { baseline: 'random-legal', meanScore: 0, battles: 20, complete: true },
    ];
    expect(selectIncumbent(tied)).toBe('positional-heuristic');
    expect(DEV_TIE_BREAK_RULE).toContain('positional-heuristic');

    const incomplete = tied.map((entry, i) => (i === 0 ? { ...entry, complete: false } : entry));
    expect(selectIncumbent(incomplete)).toBeNull();
  });

  it('scores by scheduled pilot role when both seats share a policy', () => {
    const manifest = buildPairedManifest({
      batchId: 'shared',
      experimentId: 'shared-exp',
      pairs: 1,
      baseSeed: 42,
      workers: 1,
      createdAt: '2026-01-01T00:00:00.000Z',
      p1: { name: 'Pilot', team: teams.offense!, policyId: 'random-legal', policyVersion: '1.0.0' },
      p2: { name: 'Opponent', team: teams.offense!, policyId: 'random-legal', policyVersion: '1.0.0' },
    });
    const mkRow = (index: number, winner: string): BattleRow => {
      const battle = manifest.battles[index]!;
      return {
        id: battle.id, batchId: 'shared', index, matchupId: battle.matchupId!, status: 'completed',
        seed: battle.seed, p1: battle.p1, p2: battle.p2, winner: winner as never, turns: 3,
        result: { id: battle.id, format: 'gen9ou', seed: battle.seed, winner: winner as never, turns: 3, choices: { p1: [], p2: [] }, rejected: { p1: [], p2: [] }, waits: { p1: 0, p2: 0 }, log: [] },
        error: null, attempts: 1, startedAt: null, finishedAt: null,
      } as BattleRow;
    };

    // Orientation 1: pilot seat is p2. Winner p2 scores 1 for the pilot role.
    expect(scoreByManifestRole(mkRow(1, 'p2'), manifest.battles[1]!)).toBe(1);
    expect(scoreByManifestRole(mkRow(1, 'p1'), manifest.battles[1]!)).toBe(0);
    expect(scoreByManifestRole(mkRow(0, 'tie'), manifest.battles[0]!)).toBe(0.5);
  });
});
