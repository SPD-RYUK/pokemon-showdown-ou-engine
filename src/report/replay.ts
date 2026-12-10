import { runBattle } from '../engine/battle.js';
import type { Team } from '../engine/validate.js';
import type { BatchManifest } from '../schedule/manifest.js';
import { configForBattle } from '../schedule/runner.js';
import { toScheduledBattle, type ResultsStore } from '../storage/sqlite.js';

export interface ReplayMismatch {
  battleId: string;
  reason: string;
}

export interface ReplayFailure {
  battleId: string;
  error: string;
}

export interface ReplayReport {
  checked: number;
  matched: number;
  mismatches: ReplayMismatch[];
  failures: ReplayFailure[];
}

/**
 * Re-run completed battles from their stored seeds and policies, then compare
 * the accepted choices, winner and turn count against the recorded result.
 */
export async function replayBatch(options: {
  store: ResultsStore;
  manifest: BatchManifest;
  battleIds?: string[];
  limit?: number;
}): Promise<ReplayReport> {
  let rows = options.store.completedBattles(options.manifest.batchId);
  if (options.battleIds) rows = rows.filter(row => options.battleIds!.includes(row.id));
  if (options.limit !== undefined) rows = rows.slice(0, options.limit);

  const report: ReplayReport = { checked: 0, matched: 0, mismatches: [], failures: [] };
  const teamCache = new Map<string, Team>();

  for (const row of rows) {
    report.checked++;
    try {
      const rerun = await runBattle(configForBattle(options.manifest, toScheduledBattle(row), teamCache));
      const expected = row.result!;
      const reasons: string[] = [];
      if (rerun.winner !== expected.winner) reasons.push(`winner ${rerun.winner} != ${expected.winner}`);
      if (rerun.turns !== expected.turns) reasons.push(`turns ${rerun.turns} != ${expected.turns}`);
      if (JSON.stringify(rerun.choices) !== JSON.stringify(expected.choices)) reasons.push('accepted choices differ');
      if (reasons.length > 0) report.mismatches.push({ battleId: row.id, reason: reasons.join('; ') });
      else report.matched++;
    } catch (error) {
      report.failures.push({ battleId: row.id, error: error instanceof Error ? error.message : String(error) });
    }
  }

  return report;
}
