import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import type { PlayerId, Policy } from '../engine/types.js';
import type { ScheduledBattle } from '../schedule/manifest.js';
import { withDeadline, type DecisionSource } from '../policies/deadline.js';
import { pilotSideFromManifestBattle } from './matching.js';

export type { DecisionSource };

export interface DecisionTelemetryRecord {
  arm: string;
  battleId: string;
  attempt: number;
  seat: PlayerId;
  role: 'pilot' | 'opponent';
  decisionIndex: number;
  policyId: string;
  policyVersion: string;
  model: string | null;
  latencyMs: number;
  timedOut: boolean;
  deadlineMs: number;
  source: DecisionSource;
  httpAttempts: number;
  actionId: string;
}

export interface PilotRunConfig {
  schemaVersion: 1;
  deadlineMs: number;
  fakeProvider: boolean;
  arms: Array<{ label: string; policyId: string; policyVersion: string; model: string | null }>;
  createdAt: string;
}

/** Refuse a resume whose deadline, provider mode or arm identities differ from the frozen config. */
export function assertCompatibleRunConfig(existing: PilotRunConfig, incoming: PilotRunConfig): void {
  if (existing.deadlineMs !== incoming.deadlineMs) {
    throw new Error(
      `incompatible run config: deadlineMs stored=${existing.deadlineMs} requested=${incoming.deadlineMs}; refusing to resume`,
    );
  }
  if (existing.fakeProvider !== incoming.fakeProvider) {
    throw new Error(
      `incompatible run config: fakeProvider stored=${existing.fakeProvider} requested=${incoming.fakeProvider}; refusing to resume`,
    );
  }
  if (JSON.stringify(existing.arms) !== JSON.stringify(incoming.arms)) {
    throw new Error(
      `incompatible run config: arms stored=${JSON.stringify(existing.arms)} requested=${JSON.stringify(incoming.arms)}; refusing to resume`,
    );
  }
}

export function loadOrCreateRunConfig(path: string, desired: PilotRunConfig): PilotRunConfig {
  if (existsSync(path)) {
    const existing = JSON.parse(readFileSync(path, 'utf8')) as PilotRunConfig;
    assertCompatibleRunConfig(existing, desired);
    return existing;
  }
  writeFileSync(path, `${JSON.stringify(desired, null, 2)}\n`);
  return desired;
}

/**
 * Per-arm, append-only decision telemetry (JSONL). Records are loaded on
 * construction so a resumed process continues attempt numbering and decision
 * indexes instead of duplicating or losing earlier decisions. Abandoned
 * attempts stay in the file; official aggregates filter to completed attempts.
 */
export class TelemetryRecorder {
  readonly records: DecisionTelemetryRecord[] = [];
  private readonly maxAttemptByKey = new Map<string, number>();
  private readonly decisionCountByAttempt = new Map<string, number>();

  constructor(
    private readonly filePath: string,
    readonly armLabel: string,
  ) {
    if (existsSync(filePath)) {
      for (const line of readFileSync(filePath, 'utf8').split('\n')) {
        if (!line.trim()) continue;
        let record: DecisionTelemetryRecord;
        try {
          record = JSON.parse(line) as DecisionTelemetryRecord;
        } catch {
          continue;
        }
        if (record.arm !== armLabel) continue;
        this.records.push(record);
        const key = `${record.battleId}|${record.seat}`;
        this.maxAttemptByKey.set(key, Math.max(this.maxAttemptByKey.get(key) ?? 0, record.attempt));
        const attemptKey = `${key}|${record.attempt}`;
        this.decisionCountByAttempt.set(attemptKey, Math.max(this.decisionCountByAttempt.get(attemptKey) ?? 0, record.decisionIndex));
      }
    }
  }

  /** Assign the next attempt number for one battle+seat in this process (continuing any persisted numbering). */
  beginAttempt(battleId: string, seat: PlayerId): number {
    const key = `${battleId}|${seat}`;
    const next = (this.maxAttemptByKey.get(key) ?? 0) + 1;
    this.maxAttemptByKey.set(key, next);
    return next;
  }

  record(input: Omit<DecisionTelemetryRecord, 'decisionIndex'>): DecisionTelemetryRecord {
    const attemptKey = `${input.battleId}|${input.seat}|${input.attempt}`;
    const decisionIndex = (this.decisionCountByAttempt.get(attemptKey) ?? 0) + 1;
    this.decisionCountByAttempt.set(attemptKey, decisionIndex);
    const record: DecisionTelemetryRecord = { ...input, decisionIndex };
    this.records.push(record);
    appendFileSync(this.filePath, `${JSON.stringify(record)}\n`);
    return record;
  }
}

/**
 * Wrap only the pilot seat of one battle with deadline enforcement +
 * telemetry. The opponent seat is returned unchanged and never timed, so
 * pilot statistics cannot be inflated by opponent decisions.
 */
export function wrapPilotTelemetry(options: {
  policy: Policy;
  player: PlayerId;
  battle: ScheduledBattle;
  deadlineMs: number;
  fallback: Policy;
  recorder: TelemetryRecorder;
  armLabel: string;
  model: string | null;
}): Policy {
  const pilotSide = pilotSideFromManifestBattle(options.battle, options.policy.id);
  if (options.player !== pilotSide) return options.policy;

  const attempt = options.recorder.beginAttempt(options.battle.id, options.player);
  return withDeadline(options.policy, {
    deadlineMs: options.deadlineMs,
    fallback: options.fallback,
    onDecision: record => {
      options.recorder.record({
        arm: options.armLabel,
        battleId: options.battle.id,
        attempt,
        seat: options.player,
        role: 'pilot',
        policyId: options.policy.id,
        policyVersion: options.policy.version,
        model: options.model,
        latencyMs: record.latencyMs,
        timedOut: record.timedOut,
        deadlineMs: options.deadlineMs,
        source: record.source,
        httpAttempts: record.httpAttempts,
        actionId: record.actionId,
      });
    },
  });
}

/**
 * Records belonging to the completed attempt of each battle (from the DB's
 * attempt counter). Abandoned-attempt records remain in the full set for
 * provider-usage reconciliation but never enter official aggregates.
 */
export function officialRecords<T extends { battleId: string; seat: string; attempt: number }>(
  records: readonly T[],
  completedAttempts: ReadonlyMap<string, number>,
): T[] {
  return records.filter(record => completedAttempts.get(`${record.battleId}|${record.seat}`) === record.attempt);
}

export interface LatencySummary {
  decisions: number;
  medianMs: number;
  p95Ms: number;
  maxMs: number;
}

function summarizeValues(values: number[]): LatencySummary {
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 0) return { decisions: 0, medianMs: 0, p95Ms: 0, maxMs: 0 };
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]!;
  return {
    decisions: sorted.length,
    medianMs: Math.round(median * 100) / 100,
    p95Ms: Math.round(p95 * 100) / 100,
    maxMs: Math.round(sorted[sorted.length - 1]! * 100) / 100,
  };
}

/** Median/p95 computed separately over all pilot decisions and API-backed (live) pilot decisions. */
export function summarizeLatency(records: ReadonlyArray<{ source: DecisionSource; latencyMs: number }>): {
  allPilot: LatencySummary;
  apiBacked: LatencySummary;
} {
  return {
    allPilot: summarizeValues(records.map(record => record.latencyMs)),
    apiBacked: summarizeValues(records.filter(record => record.source === 'live').map(record => record.latencyMs)),
  };
}
