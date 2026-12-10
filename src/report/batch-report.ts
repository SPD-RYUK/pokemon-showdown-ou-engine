import type { BatchSummary, ResultsStore } from '../storage/sqlite.js';
import type { ReplayReport } from './replay.js';

export interface PolicyRecord {
  battles: number;
  wins: number;
  losses: number;
  ties: number;
  winRate: number;
}

export interface BatchReport {
  batchId: string;
  format: string;
  generatedAt: string;
  status: BatchSummary;
  outcomes: { p1: number; p2: number; ties: number; unknown: number };
  byPolicy: Record<string, PolicyRecord>;
  turns: { min: number; max: number; mean: number };
  rejectedChoices: number;
  waits: number;
  failures: Array<{ battleId: string; error: string }>;
  replay?: ReplayReport;
}

function policyRecord(records: Record<string, PolicyRecord>, policyId: string): PolicyRecord {
  records[policyId] ??= { battles: 0, wins: 0, losses: 0, ties: 0, winRate: 0 };
  return records[policyId];
}

/** Aggregate one batch: outcomes, per-policy records, turns, and failures. */
export function buildBatchReport(store: ResultsStore, batchId: string): BatchReport {
  const manifest = store.getManifest(batchId);
  if (!manifest) throw new Error(`Unknown batch ${batchId}`);

  const completed = store.completedBattles(batchId);
  const outcomes = { p1: 0, p2: 0, ties: 0, unknown: 0 };
  const byPolicy: Record<string, PolicyRecord> = {};
  let turnSum = 0;
  let turnCount = 0;
  let minTurns = Number.POSITIVE_INFINITY;
  let maxTurns = 0;
  let rejectedChoices = 0;
  let waits = 0;

  for (const row of completed) {
    const result = row.result!;
    const p1 = policyRecord(byPolicy, row.p1.policyId);
    const p2 = policyRecord(byPolicy, row.p2.policyId);
    p1.battles++;
    p2.battles++;

    if (result.winner === 'p1') {
      outcomes.p1++;
      p1.wins++;
      p2.losses++;
    } else if (result.winner === 'p2') {
      outcomes.p2++;
      p2.wins++;
      p1.losses++;
    } else if (result.winner === 'tie') {
      outcomes.ties++;
      p1.ties++;
      p2.ties++;
    } else {
      outcomes.unknown++;
    }

    turnSum += result.turns;
    turnCount++;
    minTurns = Math.min(minTurns, result.turns);
    maxTurns = Math.max(maxTurns, result.turns);
    rejectedChoices += result.rejected.p1.length + result.rejected.p2.length;
    waits += result.waits.p1 + result.waits.p2;
  }

  for (const record of Object.values(byPolicy)) {
    const decided = record.wins + record.losses + record.ties;
    record.winRate = decided === 0 ? 0 : (record.wins + record.ties * 0.5) / decided;
  }

  const failures = store
    .pendingBattles(batchId, { retryFailed: true })
    .filter(row => row.status === 'failed')
    .map(row => ({ battleId: row.id, error: row.error ?? 'unknown error' }));

  return {
    batchId,
    format: manifest.format,
    generatedAt: new Date().toISOString(),
    status: store.summary(batchId),
    outcomes,
    byPolicy,
    turns: {
      min: turnCount === 0 ? 0 : minTurns,
      max: maxTurns,
      mean: turnCount === 0 ? 0 : Math.round((turnSum / turnCount) * 100) / 100,
    },
    rejectedChoices,
    waits,
    failures,
  };
}
