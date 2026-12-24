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
  deadlineMissed: boolean;
  reason: string | null;
  deadlineMs: number;
  source: DecisionSource;
  httpAttempts: number;
  actionId: string;
}

/** Which pilot comparison a run config froze: the default three Decider arms, or the search comparison. */
export type PilotComparisonMode = 'default' | 'search-comparison';

export interface PilotRunConfig {
  schemaVersion: 1;
  /** Frozen before mode existed configs omit this and count as the default comparison. */
  mode?: PilotComparisonMode;
  /** Search-comparison runs that exclude the network Decider arm omit this as false. */
  localOnly?: boolean;
  deadlineMs: number;
  fakeProvider: boolean;
  arms: Array<{ label: string; policyId: string; policyVersion: string; model: string | null }>;
  createdAt: string;
}

/** Fill the defaults for configs frozen before mode/localOnly were persisted. */
export function normalizePilotRunConfig(config: PilotRunConfig): PilotRunConfig {
  return { mode: 'default', localOnly: false, ...config };
}

/**
 * Refuse a resume whose comparison mode, local-only flag, deadline or
 * provider mode differs from the frozen config. Checked before any battle
 * runs, so an incompatible resume cannot mutate the experiment first.
 */
export function assertCompatibleRunConfigSettings(
  existing: PilotRunConfig,
  incoming: Pick<PilotRunConfig, 'deadlineMs' | 'fakeProvider' | 'mode' | 'localOnly'>,
): void {
  const stored = normalizePilotRunConfig(existing);
  const requested = normalizePilotRunConfig({ ...incoming, schemaVersion: 1, arms: [], createdAt: '' });
  if (stored.mode !== requested.mode) {
    throw new Error(
      `incompatible run config: mode stored=${stored.mode} requested=${requested.mode}; refusing to resume`,
    );
  }
  if (stored.localOnly !== requested.localOnly) {
    throw new Error(
      `incompatible run config: localOnly stored=${stored.localOnly} requested=${requested.localOnly}; refusing to resume`,
    );
  }
  if (stored.deadlineMs !== requested.deadlineMs) {
    throw new Error(
      `incompatible run config: deadlineMs stored=${stored.deadlineMs} requested=${requested.deadlineMs}; refusing to resume`,
    );
  }
  if (stored.fakeProvider !== requested.fakeProvider) {
    throw new Error(
      `incompatible run config: fakeProvider stored=${stored.fakeProvider} requested=${requested.fakeProvider}; refusing to resume`,
    );
  }
}

/** Refuse a resume whose deadline, provider mode or arm identities differ from the frozen config. */
export function assertCompatibleRunConfig(existing: PilotRunConfig, incoming: PilotRunConfig): void {
  assertCompatibleRunConfigSettings(existing, incoming);
  if (JSON.stringify(existing.arms) !== JSON.stringify(incoming.arms)) {
    throw new Error(
      `incompatible run config: arms stored=${JSON.stringify(existing.arms)} requested=${JSON.stringify(incoming.arms)}; refusing to resume`,
    );
  }
}

export function loadOrCreateRunConfig(path: string, desired: PilotRunConfig): PilotRunConfig {
  if (existsSync(path)) {
    const existing = normalizePilotRunConfig(JSON.parse(readFileSync(path, 'utf8')) as PilotRunConfig);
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
  private readonly decisionCountByAttempt = new Map<string, number>();

  constructor(
    private readonly filePath: string,
    readonly armLabel: string,
    private readonly journalPath?: string,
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
        const attemptKey = `${record.battleId}|${record.seat}|${record.attempt}`;
        this.decisionCountByAttempt.set(attemptKey, Math.max(this.decisionCountByAttempt.get(attemptKey) ?? 0, record.decisionIndex));
      }
    }
  }

  /** Next decision index for one (battle, seat, SQLite attempt). */
  peekNextDecisionIndex(battleId: string, seat: PlayerId, attempt: number): number {
    return (this.decisionCountByAttempt.get(`${battleId}|${seat}|${attempt}`) ?? 0) + 1;
  }

  /** Append a dispatch-journal entry (intent or outcome) for HTTP attempt reconciliation. */
  journal(entry: DispatchJournalEntry): void {
    if (!this.journalPath) return;
    appendFileSync(this.journalPath, `${JSON.stringify(entry)}\n`);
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

export interface DispatchJournalEntry {
  dispatchId: string;
  arm?: string;
  battleId?: string;
  attempt?: number;
  seat?: string;
  decisionIndex?: number;
  model: string;
  phase: 'dispatch' | 'outcome';
  outcome?: 'response' | 'error' | 'cancelled';
  status?: number;
  confirmed?: boolean;
  errorCode?: string;
  at: string;
}

export interface DispatchJournalAudit {
  entries: Map<string, { dispatch: DispatchJournalEntry; outcome?: DispatchJournalEntry }>;
  unknown: string[];
  totals: { dispatches: number; confirmed: number; unknown: number; responses: number; errors: number };
}

/**
 * Load the dispatch journal. A dispatch with an intent record but no outcome
 * record (e.g. the process was killed mid-request) is `unknown`: it stays
 * out of official decision statistics and is retained here for usage audit.
 * `confirmed` outcomes are those where a provider response was received.
 */
export function loadDispatchJournal(path: string): DispatchJournalAudit {
  const entries = new Map<string, { dispatch: DispatchJournalEntry; outcome?: DispatchJournalEntry }>();
  if (existsSync(path)) {
    for (const line of readFileSync(path, 'utf8').split('\n')) {
      if (!line.trim()) continue;
      let entry: DispatchJournalEntry;
      try {
        entry = JSON.parse(line) as DispatchJournalEntry;
      } catch {
        continue;
      }
      const existing = entries.get(entry.dispatchId) ?? { dispatch: entry };
      if (entry.phase === 'dispatch') existing.dispatch = entry;
      else existing.outcome = entry;
      entries.set(entry.dispatchId, existing);
    }
  }
  const unknown = [...entries.values()].filter(entry => !entry.outcome).map(entry => entry.dispatch.dispatchId).sort();
  const outcomes = [...entries.values()].map(entry => entry.outcome).filter(Boolean);
  return {
    entries,
    unknown,
    totals: {
      dispatches: entries.size,
      confirmed: outcomes.filter(outcome => outcome!.confirmed).length,
      unknown: unknown.length,
      responses: outcomes.filter(outcome => outcome!.outcome === 'response').length,
      errors: outcomes.filter(outcome => outcome!.outcome === 'error' || outcome!.outcome === 'cancelled').length,
    },
  };
}

export interface PilotTelemetryAudit {
  missing: string[];
  duplicate: string[];
  outOfOrder: string[];
}

/**
 * Flag completed pilot transcripts whose official telemetry is missing,
 * duplicated or out of order, against the expected decision count per battle
 * (accepted + rejected pilot choices from the stored result).
 */
export function auditPilotTelemetry(
  records: ReadonlyArray<{ battleId: string; seat: string; attempt: number; decisionIndex: number }>,
  expected: ReadonlyArray<{ battleId: string; seat: PlayerId; attempt: number; expectedDecisions: number }>,
): PilotTelemetryAudit {
  const missing: string[] = [];
  const duplicate: string[] = [];
  const outOfOrder: string[] = [];
  for (const exp of expected) {
    const mine = records.filter(record => record.battleId === exp.battleId && record.seat === exp.seat && record.attempt === exp.attempt);
    const indexes = mine.map(record => record.decisionIndex);
    if (mine.length < exp.expectedDecisions) missing.push(exp.battleId);
    if (new Set(indexes).size !== indexes.length || mine.length > exp.expectedDecisions) duplicate.push(exp.battleId);
    const inOrder = indexes.every((value, i) => value === i + 1);
    if (!inOrder && mine.length === exp.expectedDecisions && new Set(indexes).size === indexes.length) {
      outOfOrder.push(exp.battleId);
    }
  }
  return { missing: missing.sort(), duplicate: duplicate.sort(), outOfOrder: outOfOrder.sort() };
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
  /** SQLite attempt number assigned by the runner for this battle run. */
  attempt: number;
  deadlineMs: number;
  fallback: Policy;
  recorder: TelemetryRecorder;
  armLabel: string;
  model: string | null;
}): Policy {
  const pilotSide = pilotSideFromManifestBattle(options.battle, options.policy.id);
  if (options.player !== pilotSide) return options.policy;

  const deadlineWrapped = withDeadline(options.policy, {
    deadlineMs: options.deadlineMs,
    fallback: options.fallback,
    onDecision: record => {
      options.recorder.record({
        arm: options.armLabel,
        battleId: options.battle.id,
        attempt: options.attempt,
        seat: options.player,
        role: 'pilot',
        policyId: options.policy.id,
        policyVersion: options.policy.version,
        model: options.model,
        latencyMs: record.latencyMs,
        timedOut: record.timedOut,
        deadlineMissed: record.deadlineMissed,
        reason: record.reason,
        deadlineMs: options.deadlineMs,
        source: record.source,
        httpAttempts: record.httpAttempts,
        actionId: record.actionId,
      });
    },
  });

  const setter = (options.policy as { setDispatchContext?: (ctx: unknown) => void }).setDispatchContext;
  if (typeof setter !== 'function') return deadlineWrapped;
  return {
    id: options.policy.id,
    version: options.policy.version,
    async choose(observation, legalActions, chooseOptions) {
      setter.call(options.policy, {
        battleId: options.battle.id,
        attempt: options.attempt,
        seat: options.player,
        arm: options.armLabel,
        decisionIndex: options.recorder.peekNextDecisionIndex(options.battle.id, options.player, options.attempt),
        journal: (entry: DispatchJournalEntry) => options.recorder.journal(entry),
      });
      return deadlineWrapped.choose(observation, legalActions, chooseOptions);
    },
  };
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
