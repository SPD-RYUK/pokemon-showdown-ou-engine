import { policyVersion } from '../policies/index.js';
import type { ScheduledBattle, TeamRef } from '../schedule/manifest.js';
import type { BattleRow } from '../storage/sqlite.js';
import { pilotSideFromManifestBattle, scoreByPilotSide } from './matching.js';

/** Frozen identity of one held-out opponent: policy (id + version) and team hash. */
export interface OpponentDescriptor {
  policyId: string;
  policyVersion: string;
  teamId: string;
  teamHash: string;
}

/** Development baselines, in tie-break order. */
export const BASELINES = ['positional-heuristic', 'greedy-damage', 'random-legal'] as const;

export const DEV_TIE_BREAK_RULE =
  'higher mean pilot-role score wins; ties break by baseline order positional-heuristic > greedy-damage > random-legal';

/**
 * Development opponent: random-legal piloting the curated offense team.
 * Every baseline plays exactly this opponent on the same schedule.
 */
export function devOpponentDescriptor(offenseTeam: TeamRef): OpponentDescriptor {
  return {
    policyId: 'random-legal',
    policyVersion: policyVersion('random-legal'),
    teamId: offenseTeam.id,
    teamHash: offenseTeam.hash,
  };
}

/**
 * Final opponents, disjoint from development in both policy and team:
 * greedy-damage on balance and on stall. Neither was in the development pool.
 */
export function finalOpponentDescriptors(teams: Record<string, TeamRef>): OpponentDescriptor[] {
  return ['balance', 'stall'].map(teamId => {
    const team = teams[teamId]!;
    return {
      policyId: 'greedy-damage',
      policyVersion: policyVersion('greedy-damage'),
      teamId: team.id,
      teamHash: team.hash,
    };
  });
}

export interface DevScore {
  baseline: string;
  meanScore: number;
  battles: number;
  complete: boolean;
}

/**
 * Freeze the incumbent from development scores. Returns null when coverage
 * is incomplete for any baseline, so selection fails instead of guessing.
 */
export function selectIncumbent(devTable: DevScore[]): string | null {
  if (devTable.length === 0 || devTable.some(entry => !entry.complete)) return null;
  const order = (baseline: string) => {
    const index = (BASELINES as readonly string[]).indexOf(baseline);
    return index === -1 ? BASELINES.length : index;
  };
  return [...devTable].sort((a, b) => b.meanScore - a.meanScore || order(a.baseline) - order(b.baseline))[0]!.baseline;
}

/** Pilot-role score for one row, using its scheduled manifest battle. */
export function scoreByManifestRole(row: BattleRow, battle: ScheduledBattle, pilotPolicyId = ''): number {
  const side = pilotSideFromManifestBattle(battle, pilotPolicyId);
  if (!side) throw new Error(`Battle ${battle.id} manifest has no identifiable pilot side`);
  return scoreByPilotSide(row, side);
}
