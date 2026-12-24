import { policyVersion } from '../policies/index.js';
import type { ResultsStore } from '../storage/sqlite.js';
import { compareArms, pilotSideFromManifestBattle } from './matching.js';
import { pairedInterval, type Interval } from './stats.js';
import {
  TelemetryRecorder,
  auditPilotTelemetry,
  loadDispatchJournal,
  officialRecords,
  summarizeLatency,
  type DecisionTelemetryRecord,
  type DispatchJournalAudit,
} from './telemetry.js';

export interface PilotReportArmInput {
  label: string;
  policyId: string;
  model: string | null;
}

export interface PilotReportCellInput {
  archetype: string;
  opponent: { policyId: string; policyVersion: string; teamId: string; teamHash: string };
  armLabel: string;
  candidateBatchId: string;
  incumbentBatchId: string;
}

export interface ArmDispatchStats {
  dispatches: number;
  official: number;
  abandoned: number;
  confirmedResponses: number;
  recordedErrors: number;
  unknown: number;
}

export interface PilotArmSummary {
  label: string;
  policyId: string;
  policyVersion: string;
  model: string | null;
  matchScore: number;
  incumbentScore: number;
  diff: Interval | null;
  promoted: boolean;
  complete: boolean;
  latency: ReturnType<typeof summarizeLatency>;
  deadlineMs: number;
  deadlineMisses: number;
  fallbacks: { deadline: number; api: number; local: number; total: number };
  fallbackRate: number;
  apiCallsOfficial: number;
  apiCallsTotal: number;
  cacheHitsOfficial: number;
  cacheHitsTotal: number;
  officialDecisions: number;
  recordedDecisions: number;
  /** Official decisions by decision source (live, cache, forced, heuristic, search ids, fallback). */
  decisionSources: Record<string, number>;
  telemetryAudit: ReturnType<typeof auditPilotTelemetry>;
  dispatchJournal: ArmDispatchStats;
}

export interface PilotCellSummary extends PilotReportCellInput {
  candidateMean: number;
  incumbentMean: number;
  diff: Interval;
  complete: boolean;
  problems: ReturnType<typeof compareArms>['problems'];
  counts: ReturnType<typeof compareArms>['counts'];
}

interface PilotReport {
  complete: boolean;
  arms: PilotArmSummary[];
  cells: PilotCellSummary[];
  dispatchJournal: { path: string; totals: DispatchJournalAudit['totals']; unknownIds: string[] };
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

function dispatchStatsForArm(
  journal: ReturnType<typeof loadDispatchJournal>,
  armLabel: string,
  completedAttempts: ReadonlyMap<string, number>,
): ArmDispatchStats {
  let dispatches = 0;
  let official = 0;
  let abandoned = 0;
  let confirmedResponses = 0;
  let recordedErrors = 0;
  let unknown = 0;
  for (const entry of journal.entries.values()) {
    if (entry.dispatch.arm !== armLabel) continue;
    dispatches++;
    const key = `${entry.dispatch.battleId}|${entry.dispatch.seat}`;
    if (entry.dispatch.attempt !== undefined && completedAttempts.get(key) === entry.dispatch.attempt) official++;
    else abandoned++;
    if (!entry.outcome) unknown++;
    else if (entry.outcome.outcome === 'response') confirmedResponses++;
    else recordedErrors++;
  }
  return { dispatches, official, abandoned, confirmedResponses, recordedErrors, unknown };
}

/**
 * Build the pilot comparison report aggregation from stored artifacts only:
 * SQLite rows + frozen manifests (pairing), decision telemetry (latency /
 * fallbacks, completed attempts only), and the dispatch journal (HTTP usage).
 * No battles are run. Completeness requires clean pairing **and** clean
 * candidate **and** incumbent telemetry audits.
 */
export function buildPilotReport(options: {
  store: ResultsStore;
  arms: PilotReportArmInput[];
  cells: PilotReportCellInput[];
  latencyPath: string;
  journalPath: string;
  deadlineMs: number;
}): PilotReport {
  const { store } = options;
  const journal = loadDispatchJournal(options.journalPath);

  const cellSummaries: PilotCellSummary[] = options.cells.map(cell => {
    const comparison = compareArms(store.allBattles(cell.candidateBatchId), store.allBattles(cell.incumbentBatchId), {
      candidateManifest: store.getManifest(cell.candidateBatchId)!,
      incumbentManifest: store.getManifest(cell.incumbentBatchId)!,
      pilotPolicyId: options.arms.find(arm => arm.label === 'heuristic')!.policyId,
      candidatePolicyId: options.arms.find(arm => arm.label === cell.armLabel)!.policyId,
    });
    return {
      ...cell,
      candidateMean: mean(comparison.pairs.map(pair => pair.candidateScore)),
      incumbentMean: mean(comparison.pairs.map(pair => pair.incumbentScore)),
      diff: unbounded(comparison.diffs),
      complete: comparison.complete,
      problems: comparison.problems,
      counts: comparison.counts,
    };
  });

  const arms: PilotArmSummary[] = options.arms.map(arm => {
    const batchIds =
      arm.label === 'heuristic'
        ? [...new Set(cellSummaries.map(cell => cell.incumbentBatchId))]
        : cellSummaries.filter(cell => cell.armLabel === arm.label).map(cell => cell.candidateBatchId);
    const completedAttempts = new Map<string, number>();
    const expected: Array<{ battleId: string; seat: 'p1' | 'p2'; attempt: number; expectedDecisions: number }> = [];
    for (const batchId of batchIds) {
      const manifest = store.getManifest(batchId)!;
      for (const row of store.allBattles(batchId)) {
        if (row.status !== 'completed' || !row.result) continue;
        const battle = manifest.battles[row.index]!;
        const seat = pilotSideFromManifestBattle(battle, arm.policyId) ?? (battle.p1.name === 'Pilot' ? 'p1' : 'p2');
        completedAttempts.set(`${row.id}|${seat}`, row.attempts);
        expected.push({
          battleId: row.id,
          seat,
          attempt: row.attempts,
          expectedDecisions: row.result.choices[seat].length + row.result.rejected[seat].length,
        });
      }
    }

    const recorder = new TelemetryRecorder(options.latencyPath, arm.label);
    const records: DecisionTelemetryRecord[] = recorder.records;
    const official = officialRecords(records, completedAttempts);
    const telemetryAudit = auditPilotTelemetry(records, expected);
    const telemetryClean =
      telemetryAudit.missing.length === 0 && telemetryAudit.duplicate.length === 0 && telemetryAudit.outOfOrder.length === 0;
    const armCells = cellSummaries.filter(cell => cell.armLabel === arm.label);
    const fallbacksTotal = official.filter(record => record.source === 'fallback').length;
    const lateFallbacks = official.filter(record => record.source === 'fallback' && record.timedOut).length;
    const otherFallbacks = fallbacksTotal - lateFallbacks;
    const dispatchJournal = dispatchStatsForArm(journal, arm.label, completedAttempts);

    return {
      label: arm.label,
      policyId: arm.policyId,
      policyVersion: policyVersion(arm.policyId),
      model: arm.model,
      matchScore: 0,
      incumbentScore: 0,
      diff: null,
      promoted: false,
      complete: false,
      latency: summarizeLatency(official),
      deadlineMs: options.deadlineMs,
      deadlineMisses: official.filter(record => record.timedOut).length,
      fallbacks: {
        deadline: lateFallbacks,
        api: arm.model ? otherFallbacks : 0,
        local: arm.model ? 0 : otherFallbacks,
        total: fallbacksTotal,
      },
      fallbackRate: official.length === 0 ? 0 : fallbacksTotal / official.length,
      apiCallsOfficial: dispatchJournal.official,
      apiCallsTotal: dispatchJournal.dispatches,
      cacheHitsOfficial: official.filter(record => record.source === 'cache').length,
      cacheHitsTotal: records.filter(record => record.source === 'cache').length,
      officialDecisions: official.length,
      recordedDecisions: records.length,
      decisionSources: official.reduce<Record<string, number>>((counts, record) => {
        counts[record.source] = (counts[record.source] ?? 0) + 1;
        return counts;
      }, {}),
      telemetryAudit,
      dispatchJournal,
    };
  });

  const heuristic = arms.find(arm => arm.label === 'heuristic')!;
  const incumbentTelemetryClean =
    heuristic.telemetryAudit.missing.length === 0 &&
    heuristic.telemetryAudit.duplicate.length === 0 &&
    heuristic.telemetryAudit.outOfOrder.length === 0;
  const allPairingComplete = cellSummaries.every(cell => cell.complete);

  // Scores and intervals per decider arm against the incumbent.
  for (const summary of arms) {
    const armCells = cellSummaries.filter(cell => cell.armLabel === summary.label);
    if (summary.label === 'heuristic') {
      // Each incumbent batch appears once per candidate cell; deduplicate by
      // batch so the score is the incumbent's own mean whichever candidate
      // arms were run (standard Decider, search arms, or local-only search).
      const incumbentByBatch = new Map<string, number>();
      for (const cell of cellSummaries) {
        if (!incumbentByBatch.has(cell.incumbentBatchId)) incumbentByBatch.set(cell.incumbentBatchId, cell.incumbentMean);
      }
      summary.matchScore = mean([...incumbentByBatch.values()]);
      summary.incumbentScore = summary.matchScore;
      summary.diff = null;
      summary.promoted = false;
      summary.complete = incumbentTelemetryClean && allPairingComplete;
      continue;
    }
    summary.matchScore = mean(armCells.map(cell => cell.candidateMean));
    summary.incumbentScore = mean(armCells.map(cell => cell.incumbentMean));
    const pooled: number[] = [];
    let pairingComplete = true;
    for (const cell of armCells) {
      const comparison = compareArms(store.allBattles(cell.candidateBatchId), store.allBattles(cell.incumbentBatchId), {
        candidateManifest: store.getManifest(cell.candidateBatchId)!,
        incumbentManifest: store.getManifest(cell.incumbentBatchId)!,
        pilotPolicyId: heuristic.policyId,
        candidatePolicyId: summary.policyId,
      });
      pooled.push(...comparison.diffs);
      if (!comparison.complete) pairingComplete = false;
    }
    summary.diff = unbounded(pooled);
    const candidateTelemetryClean =
      summary.telemetryAudit.missing.length === 0 &&
      summary.telemetryAudit.duplicate.length === 0 &&
      summary.telemetryAudit.outOfOrder.length === 0;
    summary.complete = pairingComplete && candidateTelemetryClean && incumbentTelemetryClean;
    summary.promoted = summary.complete && summary.diff.lower > 0;
  }

  const complete = arms.filter(arm => arm.label !== 'heuristic').every(arm => arm.complete) && incumbentTelemetryClean;
  return {
    complete,
    arms,
    cells: cellSummaries,
    dispatchJournal: { path: options.journalPath, totals: journal.totals, unknownIds: journal.unknown },
  };
}
