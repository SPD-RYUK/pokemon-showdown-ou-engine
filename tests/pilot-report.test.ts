import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { Policy } from '../src/engine/types.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { buildPilotReport } from '../src/report/pilot-report.js';
import { TelemetryRecorder, wrapPilotTelemetry } from '../src/report/telemetry.js';
import { buildPairedManifest, loadTeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

const dirs: string[] = [];
const stores: ResultsStore[] = [];
const tmp = () => {
  const dir = mkdtempSync(join(tmpdir(), 'pilot-report-'));
  dirs.push(dir);
  return dir;
};
afterEach(() => {
  for (const store of stores.splice(0)) store.close();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const opponent = { policyId: 'greedy-damage', policyVersion: '1.2.0', teamId: 'balance', teamHash: '' };

async function setup() {
  const dir = tmp();
  const store = new ResultsStore(join(dir, 'results.sqlite'));
  stores.push(store);
  const latencyPath = join(dir, 'pilot-latency.jsonl');
  const journalPath = join(dir, 'dispatch-journal.jsonl');
  const balance = loadTeamRef('balance', 'data/teams/curated/balance.txt');
  opponent.teamHash = balance.hash;

  const makeManifest = (batchId: string, policyId: string) =>
    buildPairedManifest({
      batchId,
      experimentId: 'pilot-report-exp',
      pairs: 1,
      baseSeed: 42,
      workers: 1,
      createdAt: '2026-01-01T00:00:00.000Z',
      p1: { name: 'Pilot', team: loadTeamRef('offense', 'data/teams/curated/offense.txt'), policyId, policyVersion: '1.2.0' },
      p2: { name: 'Opponent', team: balance, policyId: 'greedy-damage', policyVersion: '1.2.0' },
    });

  const incumbentManifest = makeManifest('inc-batch', 'positional-heuristic');
  const candidateManifest = makeManifest('cand-batch', 'positional-heuristic');
  const incumbentRecorder = new TelemetryRecorder(latencyPath, 'heuristic', journalPath);
  const candidateRecorder = new TelemetryRecorder(latencyPath, 'standard', journalPath);

  for (const [m, recorder, armLabel] of [
    [incumbentManifest, incumbentRecorder, 'heuristic'],
    [candidateManifest, candidateRecorder, 'standard'],
  ] as const) {
    store.saveManifest(m);
    store.ensureBattles(m);
    await runBatch({
      store,
      manifest: m,
      workers: 1,
      wrapPolicy: (policy: Policy, player: 'p1' | 'p2', battle, attempt: number) =>
        wrapPilotTelemetry({
          policy, player, battle, attempt, deadlineMs: 1000,
          fallback: positionalHeuristic.create(5), recorder, armLabel, model: null,
        }),
    });
  }

  const args = {
    store,
    arms: [
      { label: 'heuristic', policyId: 'positional-heuristic', model: null },
      { label: 'standard', policyId: 'positional-heuristic', model: 'perplexity/pplx-decider-v1.3:free' },
    ],
    cells: [{
      archetype: 'offense',
      opponent: { ...opponent },
      armLabel: 'standard',
      candidateBatchId: 'cand-batch',
      incumbentBatchId: 'inc-batch',
    }],
    latencyPath,
    journalPath,
    deadlineMs: 1000,
  };
  return { dir, store, latencyPath, journalPath, args, incumbentManifest };
}

describe('buildPilotReport completeness', () => {
  it('passes when pairing and both telemetry audits are clean', async () => {
    const { args } = await setup();
    const report = buildPilotReport(args);

    expect(report.complete).toBe(true);
    for (const arm of report.arms) {
      expect(arm.complete).toBe(true);
      expect(arm.telemetryAudit).toEqual({ missing: [], duplicate: [], outOfOrder: [] });
    }
  }, 120_000);

  it('withholds promotion and overall completeness when one incumbent telemetry row is missing', async () => {
    const { args, latencyPath, incumbentManifest } = await setup();
    const lines = readFileSync(latencyPath, 'utf8').split('\n').filter(Boolean);
    const victim = lines.findIndex(line => JSON.parse(line).arm === 'heuristic');
    const victimBattle = JSON.parse(lines[victim]!).battleId as string;
    lines.splice(victim, 1);
    writeFileSync(latencyPath, `${lines.join('\n')}\n`);
    expect(victimBattle).toBe(incumbentManifest.battles[0]!.id);

    const report = buildPilotReport(args);

    expect(report.complete).toBe(false);
    const heuristic = report.arms.find(arm => arm.label === 'heuristic')!;
    const standard = report.arms.find(arm => arm.label === 'standard')!;
    expect(heuristic.telemetryAudit.missing).toEqual([victimBattle]);
    expect(heuristic.complete).toBe(false);
    expect(standard.complete).toBe(false);
    expect(standard.promoted).toBe(false);
  }, 120_000);
});

describe('buildPilotReport dispatch journal aggregation', () => {
  it('classifies dispatches by SQLite completed attempt and outcome, independent of decision telemetry', async () => {
    const { args, journalPath, incumbentManifest } = await setup();
    const battleId = incumbentManifest.battles[0]!.id;
    const entries = [
      // official: attempt 1 = completed attempt for this battle (pilot seat p1 in battle 0 of cand batch? use cand battle id)
      { dispatchId: 'cand-battle#a1#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 1, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'dispatch', at: 't0' },
      { dispatchId: 'cand-battle#a1#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 1, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'outcome', outcome: 'response', status: 500, confirmed: true, at: 't1' },
      // abandoned: attempt 9 is not the completed attempt; has no decision telemetry at all
      { dispatchId: 'cand-battle#a9#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 9, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'dispatch', at: 't0' },
      { dispatchId: 'cand-battle#a9#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 9, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'outcome', outcome: 'error', confirmed: false, at: 't1' },
      // unknown: intent only
      { dispatchId: 'cand-battle#a1#p1#d2#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 1, seat: 'p1', decisionIndex: 2, model: 'm', phase: 'dispatch', at: 't0' },
    ];
    writeFileSync(journalPath, `${entries.map(entry => JSON.stringify(entry)).join('\n')}\n`);
    void battleId;

    const report = buildPilotReport(args);
    const standard = report.arms.find(arm => arm.label === 'standard')!;
    const heuristic = report.arms.find(arm => arm.label === 'heuristic')!;

    expect(standard.dispatchJournal).toEqual({
      dispatches: 3,
      official: 2,
      abandoned: 1,
      confirmedResponses: 1,
      recordedErrors: 1,
      unknown: 1,
    });
    expect(heuristic.dispatchJournal.dispatches).toBe(0);
    // Decision statistics still come from official telemetry only.
    expect(standard.officialDecisions).toBeGreaterThan(0);
    expect(report.complete).toBe(true);
  }, 120_000);
});
