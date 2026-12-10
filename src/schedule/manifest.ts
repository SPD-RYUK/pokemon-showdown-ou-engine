import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { deriveBattleSeed, deriveSeed } from '../engine/prng.js';

export interface TeamRef {
  /** Stable team id used inside a manifest, e.g. `offense`. */
  id: string;
  /** Showdown export text. */
  text: string;
  /** sha256 of the normalized text. */
  hash: string;
  /** Where the team came from (path or URL). */
  source: string;
}

export interface ScheduledPlayer {
  name: string;
  teamId: string;
  policyId: string;
  policyVersion: string;
  /** Independent policy seed, derived from the batch seed. */
  policySeed: number;
}

export interface ScheduledBattle {
  id: string;
  index: number;
  /** Showdown simulator seed. */
  seed: [number, number, number, number];
  p1: ScheduledPlayer;
  p2: ScheduledPlayer;
}

export interface BatchManifest {
  schemaVersion: 1;
  batchId: string;
  format: string;
  baseSeed: number;
  battleCount: number;
  workers: number;
  createdAt: string;
  teams: Record<string, TeamRef>;
  battles: ScheduledBattle[];
}

export interface SideOptions {
  name: string;
  team: TeamRef;
  policyId: string;
  policyVersion: string;
}

export interface BuildManifestOptions {
  batchId: string;
  battles: number;
  baseSeed: number;
  workers: number;
  p1: SideOptions;
  p2: SideOptions;
  format?: string;
  createdAt?: string;
}

/** Stable content hash for a team's Showdown export. */
export function hashTeam(text: string): string {
  const normalized = text.replace(/\r\n/g, '\n').trim();
  return createHash('sha256').update(normalized).digest('hex');
}

export function loadTeamRef(id: string, path: string): TeamRef {
  const text = readFileSync(path, 'utf8');
  return { id, text, hash: hashTeam(text), source: path };
}

/**
 * Build a deterministic schedule. Battle ids depend only on the batch id and
 * position, so an interrupted run resumes by id. Odd battles swap sides so
 * every matchup is played from both perspectives.
 */
export function buildManifest(options: BuildManifestOptions): BatchManifest {
  const format = options.format ?? 'gen9ou';
  const createdAt = options.createdAt ?? new Date().toISOString();
  const teams: Record<string, TeamRef> = {
    [options.p1.team.id]: options.p1.team,
    [options.p2.team.id]: options.p2.team,
  };

  const battles: ScheduledBattle[] = Array.from({ length: options.battles }, (_, index) => {
    const swap = index % 2 === 1;
    const first = swap ? options.p2 : options.p1;
    const second = swap ? options.p1 : options.p2;
    return {
      id: `${options.batchId}-${String(index).padStart(4, '0')}`,
      index,
      seed: deriveBattleSeed(options.baseSeed, options.batchId, index, 'sim'),
      p1: {
        name: first.name,
        teamId: first.team.id,
        policyId: first.policyId,
        policyVersion: first.policyVersion,
        policySeed: deriveSeed(options.baseSeed, options.batchId, index, 'p1-policy'),
      },
      p2: {
        name: second.name,
        teamId: second.team.id,
        policyId: second.policyId,
        policyVersion: second.policyVersion,
        policySeed: deriveSeed(options.baseSeed, options.batchId, index, 'p2-policy'),
      },
    };
  });

  return {
    schemaVersion: 1,
    batchId: options.batchId,
    format,
    baseSeed: options.baseSeed,
    battleCount: options.battles,
    workers: options.workers,
    createdAt,
    teams,
    battles,
  };
}

/**
 * sha256 over the schedule identity of a manifest.
 * Runtime metadata (`createdAt`, `workers`) is excluded so re-running the same
 * batch options is idempotent instead of looking like a different manifest.
 */
export function hashManifest(manifest: BatchManifest): string {
  const { createdAt: _createdAt, workers: _workers, ...identity } = manifest;
  return createHash('sha256').update(JSON.stringify(identity)).digest('hex');
}

export interface BuildPairedManifestOptions {
  batchId: string;
  pairs: number;
  baseSeed: number;
  workers: number;
  p1: SideOptions;
  p2: SideOptions;
  format?: string;
  createdAt?: string;
}

/**
 * Paired schedule for benchmarks: each pair plays the same simulator seed
 * twice with sides swapped, and each policy gets the same policy seed on
 * either side so the pair isolates side/team effects.
 */
export function buildPairedManifest(options: BuildPairedManifestOptions): BatchManifest {
  const format = options.format ?? 'gen9ou';
  const createdAt = options.createdAt ?? new Date().toISOString();
  const teams: Record<string, TeamRef> = {
    [options.p1.team.id]: options.p1.team,
    [options.p2.team.id]: options.p2.team,
  };

  const battles: ScheduledBattle[] = [];
  for (let pair = 0; pair < options.pairs; pair++) {
    const seed = deriveBattleSeed(options.baseSeed, options.batchId, pair, 'pair');
    const policySeed = (side: SideOptions) =>
      deriveSeed(options.baseSeed, options.batchId, pair, 'policy', side.policyId, side.team.id);
    const p1Seed = policySeed(options.p1);
    const p2Seed = policySeed(options.p2);

    for (const swap of [false, true]) {
      const first = swap ? options.p2 : options.p1;
      const second = swap ? options.p1 : options.p2;
      const index = pair * 2 + (swap ? 1 : 0);
      battles.push({
        id: `${options.batchId}-${String(index).padStart(4, '0')}`,
        index,
        seed,
        p1: {
          name: first.name,
          teamId: first.team.id,
          policyId: first.policyId,
          policyVersion: first.policyVersion,
          policySeed: swap ? p2Seed : p1Seed,
        },
        p2: {
          name: second.name,
          teamId: second.team.id,
          policyId: second.policyId,
          policyVersion: second.policyVersion,
          policySeed: swap ? p1Seed : p2Seed,
        },
      });
    }
  }

  return {
    schemaVersion: 1,
    batchId: options.batchId,
    format,
    baseSeed: options.baseSeed,
    battleCount: battles.length,
    workers: options.workers,
    createdAt,
    teams,
    battles,
  };
}
