import { runBattle } from '../engine/battle.js';
import type { BattleConfig, PlayerId, Policy } from '../engine/types.js';
import { validateTeamText, type Team } from '../engine/validate.js';
import { createPolicy } from '../policies/index.js';
import { toScheduledBattle, type ResultsStore } from '../storage/sqlite.js';
import type { BatchManifest, ScheduledBattle } from './manifest.js';

export interface RunProgress {
  battleId: string;
  completed: number;
  failed: number;
  total: number;
}

export interface RunBatchOptions {
  store: ResultsStore;
  manifest: BatchManifest;
  workers?: number;
  /** Stop after this many newly attempted battles (smoke runs, interruption tests). */
  maxBattles?: number;
  battleTimeoutMs?: number;
  retryFailed?: boolean;
  /** Optional transparent policy wrapper (benchmark timing, deadlines, telemetry). */
  wrapPolicy?: (policy: Policy, player: PlayerId, battle: ScheduledBattle, attempt: number) => Policy;
  onProgress?: (progress: RunProgress) => void;
}

export interface RunBatchSummary {
  batchId: string;
  attempted: number;
  completed: number;
  failed: number;
  /** Battles already finished from earlier runs. */
  skipped: number;
}

export const DEFAULT_BATTLE_TIMEOUT_MS = 120_000;

/**
 * Rebuild the exact battle config from a manifest entry.
 * Teams are validated with the pinned Gen 9 OU validator before launch.
 */
export function configForBattle(
  manifest: BatchManifest,
  battle: ScheduledBattle,
  teamCache = new Map<string, Team>(),
  wrapPolicy?: (policy: Policy, player: PlayerId, battle: ScheduledBattle, attempt: number) => Policy,
  attempt = 1,
): BattleConfig {
  const teamFor = (teamId: string): Team => {
    const cached = teamCache.get(teamId);
    if (cached) return cached;
    const ref = manifest.teams[teamId];
    if (!ref) throw new Error(`Manifest ${manifest.batchId} has no team "${teamId}"`);
    const validation = validateTeamText(ref.text, manifest.format, ref.source);
    if (!validation.legal) {
      throw new Error(`Illegal team ${ref.source} (${manifest.format}): ${validation.problems.join('; ')}`);
    }
    teamCache.set(teamId, validation.team);
    return validation.team;
  };

  return {
    id: battle.id,
    format: manifest.format,
    seed: battle.seed,
    p1: {
      name: battle.p1.name,
      team: teamFor(battle.p1.teamId),
      policy: wrapPolicy
        ? wrapPolicy(createPolicy(battle.p1.policyId, battle.p1.policySeed), 'p1', battle, attempt)
        : createPolicy(battle.p1.policyId, battle.p1.policySeed),
    },
    p2: {
      name: battle.p2.name,
      team: teamFor(battle.p2.teamId),
      policy: wrapPolicy
        ? wrapPolicy(createPolicy(battle.p2.policyId, battle.p2.policySeed), 'p2', battle, attempt)
        : createPolicy(battle.p2.policyId, battle.p2.policySeed),
    },
  };
}

async function withTimeout<T>(promise: Promise<T>, ms: number, battleId: string): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Battle ${battleId} timed out after ${ms}ms`)), ms);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/**
 * Run (or resume) every pending battle in a batch.
 *
 * Workers are concurrent battle loops in this process; every finished battle
 * goes through the single ResultsStore writer. Battles are independent and
 * seeded per id, so worker count cannot change choices or outcomes.
 */
export async function runBatch(options: RunBatchOptions): Promise<RunBatchSummary> {
  const { store, manifest } = options;
  const workers = Math.max(1, options.workers ?? manifest.workers);
  const pending = store.pendingBattles(manifest.batchId, { retryFailed: options.retryFailed });
  const queue = options.maxBattles !== undefined ? pending.slice(0, options.maxBattles) : pending;
  const total = queue.length;
  const teamCache = new Map<string, Team>();

  let cursor = 0;
  let completed = 0;
  let failed = 0;

  const worker = async (): Promise<void> => {
    while (true) {
      const row = queue[cursor++];
      if (!row) return;
      const attempt = store.markRunning(row.id);
      try {
        const config = configForBattle(manifest, toScheduledBattle(row), teamCache, options.wrapPolicy, attempt);
        const result = await withTimeout(
          runBattle(config),
          options.battleTimeoutMs ?? DEFAULT_BATTLE_TIMEOUT_MS,
          row.id,
        );
        store.recordResult(row.id, result);
        completed++;
      } catch (error) {
        store.recordFailure(row.id, error instanceof Error ? error.message : String(error));
        failed++;
      }
      options.onProgress?.({ battleId: row.id, completed, failed, total });
    }
  };

  await Promise.all(Array.from({ length: Math.min(workers, Math.max(total, 1)) }, () => worker()));

  return {
    batchId: manifest.batchId,
    attempted: total,
    completed,
    failed,
    skipped: store.battleCount(manifest.batchId) - pending.length,
  };
}
