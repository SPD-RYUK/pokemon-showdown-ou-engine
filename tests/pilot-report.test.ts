import { execFileSync } from 'node:child_process';
import { appendFileSync, cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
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

async function setup(options: { candidateLabel?: string; candidatePolicyId?: string; candidateModel?: string | null } = {}) {
  const candidateLabel = options.candidateLabel ?? 'standard';
  const candidatePolicyId = options.candidatePolicyId ?? 'positional-heuristic';
  const candidateModel = options.candidateModel !== undefined ? options.candidateModel : 'perplexity/pplx-decider-v1.3:free';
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
  const candidateManifest = makeManifest('cand-batch', candidatePolicyId);
  const incumbentRecorder = new TelemetryRecorder(latencyPath, 'heuristic', journalPath);
  const candidateRecorder = new TelemetryRecorder(latencyPath, candidateLabel, journalPath);

  for (const [m, recorder, armLabel] of [
    [incumbentManifest, incumbentRecorder, 'heuristic'],
    [candidateManifest, candidateRecorder, candidateLabel],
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
      { label: candidateLabel, policyId: candidatePolicyId, model: candidateModel },
    ],
    cells: [{
      archetype: 'offense',
      opponent: { ...opponent },
      armLabel: candidateLabel,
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
    const { args, journalPath } = await setup();
    const entries = [
      // The pilot completed this battle on attempt 1.
      { dispatchId: 'cand-battle#a1#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 1, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'dispatch', at: 't0' },
      { dispatchId: 'cand-battle#a1#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 1, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'outcome', outcome: 'response', status: 500, confirmed: true, at: 't1' },
      // abandoned: attempt 9 is not the completed attempt; has no decision telemetry at all
      { dispatchId: 'cand-battle#a9#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 9, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'dispatch', at: 't0' },
      { dispatchId: 'cand-battle#a9#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 9, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'outcome', outcome: 'error', confirmed: false, at: 't1' },
      // unknown: intent only
      { dispatchId: 'cand-battle#a1#p1#d2#h1', arm: 'standard', battleId: 'cand-batch-0000', attempt: 1, seat: 'p1', decisionIndex: 2, model: 'm', phase: 'dispatch', at: 't0' },
    ];
    const withDuplicateIntent = [...entries, entries[0]!];
    writeFileSync(journalPath, `${withDuplicateIntent.map(entry => JSON.stringify(entry)).join('\n')}\n`);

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
    expect(standard.apiCallsOfficial).toBe(2);
    expect(standard.apiCallsTotal).toBe(3);
    // Decision statistics still come from official telemetry only.
    expect(standard.officialDecisions).toBeGreaterThan(0);
    expect(report.complete).toBe(true);
  }, 120_000);

  it('regenerates the global dispatch summary from the journal in a report-only copy', async () => {
    const { dir, store, args, journalPath } = await setup();
    const skeletonPath = join(dir, 'pilot-compare.json');
    const skeleton = JSON.stringify({
      development: {},
      final: {
        deadlineMs: args.deadlineMs,
        arms: args.arms,
        cells: args.cells,
        dispatchJournal: {
          path: journalPath,
          totals: { dispatches: 0, confirmed: 0, unknown: 0, responses: 0, errors: 0 },
          unknownIds: [],
        },
      },
    });
    writeFileSync(skeletonPath, skeleton);
    writeFileSync(journalPath, '');
    store.close();

    const copyDir = tmp();
    cpSync(dir, copyDir, { recursive: true });
    const copiedJournalPath = join(copyDir, 'dispatch-journal.jsonl');
    const intent = {
      dispatchId: 'cand-batch-0000#a1#p1#d1#h1', arm: 'standard', battleId: 'cand-batch-0000',
      attempt: 1, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'dispatch', at: 't0',
    };
    appendFileSync(copiedJournalPath, `${JSON.stringify(intent)}\n`);
    execFileSync(process.execPath, ['--import', 'tsx', 'scripts/pilot-compare.ts', '--report-only'], {
      env: { ...process.env, POKESHOW_DB_PATH: join(copyDir, 'results.sqlite') },
    });

    const report = JSON.parse(readFileSync(join(copyDir, 'pilot-compare-regenerated.json'), 'utf8'));
    expect(report.final.complete).toBe(true);
    expect(report.final.dispatchJournal).toEqual({
      path: copiedJournalPath,
      totals: { dispatches: 1, confirmed: 0, unknown: 1, responses: 0, errors: 0 },
      unknownIds: [intent.dispatchId],
    });
    expect(readFileSync(skeletonPath, 'utf8')).toBe(skeleton);
    expect(readFileSync(journalPath, 'utf8')).toBe('');
  }, 120_000);
});

describe('buildPilotReport search-comparison arms (no standard Decider arm)', () => {
  it('scores the incumbent from its own cells and labels search decisions honestly', async () => {
    const { args } = await setup({
      candidateLabel: 'search-oneturn',
      candidatePolicyId: 'search-oneturn',
      candidateModel: null,
    });
    const report = buildPilotReport(args);

    expect(report.complete).toBe(true);
    const heuristic = report.arms.find(arm => arm.label === 'heuristic')!;
    const search = report.arms.find(arm => arm.label === 'search-oneturn')!;
    // Regression: with no 'standard' cell the incumbent score must not collapse to 0.
    expect(heuristic.matchScore).toBe(report.cells[0]!.incumbentMean);
    expect(heuristic.incumbentScore).toBe(heuristic.matchScore);
    expect(search.matchScore).toBe(report.cells[0]!.candidateMean);
    expect(search.complete).toBe(true);
    // Decision sources identify the actual search policy, never the heuristic.
    expect(search.decisionSources['search-oneturn']).toBeGreaterThan(0);
    expect(search.decisionSources['heuristic']).toBeUndefined();
    expect(Object.values(search.decisionSources).reduce((sum, n) => sum + n, 0)).toBe(search.officialDecisions);
    expect(search.fallbacks.total).toBe(0);
    expect(search.deadlineMisses).toBe(0);
    expect(search.apiCallsOfficial).toBe(0);
    expect(search.apiCallsTotal).toBe(0);
    expect(heuristic.decisionSources['heuristic'] ?? heuristic.decisionSources['forced']).toBeGreaterThan(0);
  }, 120_000);
});

it('counts offline search fallback separately from provider fallback', async () => {
  const { args, latencyPath } = await setup({ candidateLabel: 'search-oneturn', candidatePolicyId: 'search-oneturn', candidateModel: null });
  const records = readFileSync(latencyPath, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  const first = records.find(row => row.arm === 'search-oneturn');
  first.source = 'fallback';
  writeFileSync(latencyPath, records.map(row => JSON.stringify(row)).join('\n') + '\n');
  const search = buildPilotReport(args).arms.find(arm => arm.label === 'search-oneturn')!;
  expect(search.fallbacks).toEqual({ deadline: 0, api: 0, local: 1, total: 1 });
});
