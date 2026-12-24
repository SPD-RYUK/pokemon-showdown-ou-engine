import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation, Policy } from '../src/engine/types.js';
import { validateTeamFile } from '../src/engine/validate.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { fakeDecisionTransport } from '../src/policies/fake-provider.js';
import { PplxDeciderClient, PplxPolicy } from '../src/policies/pplx.js';
import { Prng } from '../src/engine/prng.js';
import {
  TelemetryRecorder,
  assertCompatibleRunConfig,
  assertCompatibleRunConfigSettings,
  auditPilotTelemetry,
  loadDispatchJournal,
  officialRecords,
  summarizeLatency,
  wrapPilotTelemetry,
  type PilotRunConfig,
} from '../src/report/telemetry.js';
import { buildPairedManifest, loadTeamRef } from '../src/schedule/manifest.js';
import { ResultsStore } from '../src/storage/sqlite.js';
import { runBatch } from '../src/schedule/runner.js';

const dirs: string[] = [];
const stores: ResultsStore[] = [];
const tmp = () => {
  const dir = mkdtempSync(join(tmpdir(), 'telemetry-'));
  dirs.push(dir);
  return dir;
};
afterEach(() => {
  for (const store of stores.splice(0)) store.close();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const legal: LegalAction[] = [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Move 1', targetIndex: 1 },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Move 2', targetIndex: 2 },
];
const observation = (battleId = 'b1'): Observation =>
  ({
    battleId, turn: 1, player: 'p1', format: 'gen9ou', requestType: 'move',
    self: { active: [], bench: [], roster: [] },
    opponent: { active: [], revealed: [] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } }, history: [],
  }) as Observation;

function manifest(pairs = 1) {
  return buildPairedManifest({
    batchId: 'tele-batch',
    experimentId: 'tele-exp',
    pairs,
    baseSeed: 42,
    workers: 1,
    createdAt: '2026-01-01T00:00:00.000Z',
    p1: { name: 'Pilot', team: loadTeamRef('offense', 'data/teams/curated/offense.txt'), policyId: 'positional-heuristic', policyVersion: '1.2.0' },
    p2: { name: 'Opponent', team: loadTeamRef('balance', 'data/teams/curated/balance.txt'), policyId: 'greedy-damage', policyVersion: '1.2.0' },
  });
}

describe('wrapPilotTelemetry pilot-only attribution', () => {
  it('records only pilot-seat decisions, not both seats (3291 vs 6684 regression)', async () => {
    const dir = tmp();
    const recorder = new TelemetryRecorder(join(dir, 'telemetry.jsonl'), 'heuristic');
    const battle = manifest().battles[0]!;
    const swapped = manifest().battles[1]!;
    const counts = { p1: 0, p2: 0 };
    const counting = (seat: 'p1' | 'p2'): Policy => ({
      id: 'counter', version: '1',
      choose() {
        counts[seat]++;
        return legal[0]!;
      },
    });

    // Battle 0: pilot sits p1. Battle 1 (swapped): pilot sits p2.
    const wrappedP1 = wrapPilotTelemetry({ policy: counting('p1'), player: 'p1', battle, attempt: 1, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder, armLabel: 'heuristic', model: null });
    const wrappedP2opponent = wrapPilotTelemetry({ policy: counting('p2'), player: 'p2', battle, attempt: 1, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder, armLabel: 'heuristic', model: null });
    await wrappedP1.choose(observation(battle.id), legal);
    await wrappedP2opponent.choose({ ...observation(battle.id), player: 'p2' }, legal);

    expect(counts).toEqual({ p1: 1, p2: 1 }); // both policies ran
    expect(recorder.records).toHaveLength(1); // only the pilot decision was timed
    expect(recorder.records[0]).toMatchObject({
      battleId: battle.id, seat: 'p1', role: 'pilot', attempt: 1, decisionIndex: 1, arm: 'heuristic', source: 'heuristic',
    });

    const otherRecorder = new TelemetryRecorder(join(dir, 'telemetry2.jsonl'), 'heuristic');
    const wrappedSwapped = wrapPilotTelemetry({ policy: counting('p2'), player: 'p2', battle: swapped, attempt: 1, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder: otherRecorder, armLabel: 'heuristic', model: null });
    await wrappedSwapped.choose({ ...observation(swapped.id), player: 'p2' }, legal);
    expect(otherRecorder.records[0]).toMatchObject({ battleId: swapped.id, seat: 'p2', role: 'pilot' });
    expect(unused(battle)).toBe(true);
  });

  it('classifies sources: forced for single-action, live/cache for PPLX by lastSource', async () => {
    const dir = tmp();
    const recorder = new TelemetryRecorder(join(dir, 'telemetry.jsonl'), 'standard');
    const battle = manifest().battles[0]!;
    const transport = fakeDecisionTransport({ delayMs: 1 });
    const pplx = new PplxPolicy({ rng: new Prng(3), client: new PplxDeciderClient({ apiKey: 'k', transport }) });
    const wrapped = wrapPilotTelemetry({ policy: pplx, player: 'p1', battle, attempt: 1, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder, armLabel: 'standard', model: 'perplexity/pplx-decider-v1.3:free' });

    await wrapped.choose(observation(battle.id), legal);
    await wrapped.choose(observation(battle.id), [legal[0]!]);

    expect(recorder.records.map(record => record.source)).toEqual(['live', 'forced']);
    expect(recorder.records[0]).toMatchObject({ model: 'perplexity/pplx-decider-v1.3:free', httpAttempts: 1 });
    expect(recorder.records[1]).toMatchObject({ httpAttempts: 0 });
  });

  it('labels static and simulator search decisions with their own source ids, not heuristic', async () => {
    const dir = tmp();
    const battle = manifest().battles[0]!;
    const stub = (id: string): Policy => ({ id, version: '9.9.9', choose: () => legal[0]! });

    for (const [policyId, armLabel] of [['search-oneturn', 'search-oneturn'], ['simulator-search', 'simulator-search']] as const) {
      const recorder = new TelemetryRecorder(join(dir, `${armLabel}.jsonl`), armLabel);
      const wrapped = wrapPilotTelemetry({
        policy: stub(policyId), player: 'p1', battle, attempt: 1, deadlineMs: 1000,
        fallback: positionalHeuristic.create(1), recorder, armLabel, model: null,
      });
      await wrapped.choose(observation(battle.id), legal);
      // A single legal action stays honestly 'forced', never the search source.
      await wrapped.choose(observation(battle.id), [legal[0]!]);

      expect(recorder.records.map(record => record.source)).toEqual([policyId, 'forced']);
      expect(recorder.records[0]).toMatchObject({ policyId, policyVersion: '9.9.9', arm: armLabel, model: null, httpAttempts: 0 });
      expect(recorder.records.map(record => record.source)).not.toContain('heuristic');
    }
  });

  it('counts a slow simulator-search decision as a deadline fallback and miss, not heuristic', async () => {
    const dir = tmp();
    const recorder = new TelemetryRecorder(join(dir, 'sim.jsonl'), 'simulator-search');
    const battle = manifest().battles[0]!;
    const slow: Policy = {
      id: 'simulator-search', version: '9.9.9',
      async choose() {
        await new Promise(resolve => setTimeout(resolve, 30));
        return legal[1]!;
      },
    };
    const wrapped = wrapPilotTelemetry({
      policy: slow, player: 'p1', battle, attempt: 1, deadlineMs: 10,
      fallback: positionalHeuristic.create(1), recorder, armLabel: 'simulator-search', model: null,
    });
    await wrapped.choose(observation(battle.id), legal);

    expect(recorder.records).toHaveLength(1);
    expect(recorder.records[0]).toMatchObject({
      source: 'fallback', timedOut: true, deadlineMissed: true, reason: 'deadline', policyId: 'simulator-search',
    });
  });

  it('counts a failing static search decision as a policy-error fallback, not heuristic', async () => {
    const dir = tmp();
    const recorder = new TelemetryRecorder(join(dir, 'static.jsonl'), 'search-oneturn');
    const battle = manifest().battles[0]!;
    const failing: Policy = {
      id: 'search-oneturn', version: '9.9.9',
      choose() {
        throw new Error('sim blew up');
      },
    };
    const wrapped = wrapPilotTelemetry({
      policy: failing, player: 'p1', battle, attempt: 1, deadlineMs: 1000,
      fallback: positionalHeuristic.create(1), recorder, armLabel: 'search-oneturn', model: null,
    });
    const action = await wrapped.choose(observation(battle.id), legal);

    expect(legal.map(candidate => candidate.id)).toContain(action.id);
    expect(recorder.records[0]).toMatchObject({
      source: 'fallback', timedOut: false, deadlineMissed: false, reason: 'policy-error', policyId: 'search-oneturn',
    });
  });

  it('summarizes all-pilot and API-backed latency separately', () => {
    const records = [
      { source: 'live' as const, latencyMs: 100 },
      { source: 'live' as const, latencyMs: 300 },
      { source: 'forced' as const, latencyMs: 1 },
      { source: 'fallback' as const, latencyMs: 50 },
    ];
    const summary = summarizeLatency(records);
    expect(summary.allPilot).toMatchObject({ decisions: 4, medianMs: 75 });
    expect(summary.apiBacked).toMatchObject({ decisions: 2, medianMs: 200, p95Ms: 300 });
  });
});

describe('official attempt filtering and resume', () => {
  it('official records come only from the completed attempt; abandoned calls stay in totals', () => {
    const records = [
      { battleId: 'b1', seat: 'p1' as const, attempt: 1, httpAttempts: 3, source: 'live' as const, latencyMs: 10 },
      { battleId: 'b1', seat: 'p1' as const, attempt: 2, httpAttempts: 1, source: 'live' as const, latencyMs: 12 },
      { battleId: 'b1', seat: 'p1' as const, attempt: 2, httpAttempts: 0, source: 'forced' as const, latencyMs: 1 },
    ];
    const completed = new Map([['b1|p1', 2]]);
    const official = officialRecords(records, completed);

    expect(official).toHaveLength(2);
    expect(records.reduce((sum, r) => sum + r.httpAttempts, 0)).toBe(4); // total provider usage incl. abandoned
    expect(official.reduce((sum, r) => sum + r.httpAttempts, 0)).toBe(1);
  });

  it('interruption after SQLite starts attempt 1 (no decision rows yet): resume records belong to attempt 2', async () => {
    const dir = tmp();
    const store = new ResultsStore(join(dir, 'results.sqlite'));
    stores.push(store);
    const m = manifest(1);
    store.saveManifest(m);
    store.ensureBattles(m);
    const telemetryPath = join(dir, 'telemetry.jsonl');

    // Simulate the interruption: SQLite has started attempt 1 for the first
    // battle, but the process died before any decision was recorded.
    const firstBattle = m.battles[0]!;
    expect(store.markRunning(firstBattle.id)).toBe(1);
    expect(store.getBattle(firstBattle.id)!.attempts).toBe(1);

    const recorder = new TelemetryRecorder(telemetryPath, 'heuristic');
    const wrapPolicy = (policy: Policy, player: 'p1' | 'p2', battle: typeof m.battles[number], attempt: number) =>
      wrapPilotTelemetry({
        policy,
        player,
        battle,
        attempt,
        deadlineMs: 1000,
        fallback: positionalHeuristic.create(5),
        recorder,
        armLabel: 'heuristic',
        model: null,
      });
    await runBatch({ store, manifest: m, workers: 1, wrapPolicy });
    expect(store.summary(m.batchId)).toMatchObject({ total: 2, completed: 2, failed: 0 });

    const rows = store.allBattles(m.batchId);
    const firstRow = rows.find(row => row.id === firstBattle.id)!;
    expect(firstRow.attempts).toBe(2);
    const firstRecords = recorder.records.filter(record => record.battleId === firstBattle.id);
    expect(firstRecords.length).toBeGreaterThan(0);
    expect(firstRecords.every(record => record.attempt === 2)).toBe(true);

    const completedAttempts = new Map(
      rows.filter(r => r.status === 'completed').map(r => [`${r.id}|${r.p1.name === 'Pilot' ? 'p1' : 'p2'}`, r.attempts]),
    );
    const official = officialRecords(recorder.records, completedAttempts);
    for (const row of rows) {
      const seat = row.p1.name === 'Pilot' ? 'p1' : 'p2';
      const mine = official.filter(record => record.battleId === row.id && record.seat === seat);
      const expected = row.result!.choices[seat].length + row.result!.rejected[seat].length;
      expect(mine.length).toBe(expected);
      const indexes = mine.map(record => record.decisionIndex);
      expect(new Set(indexes).size).toBe(indexes.length);
      expect(indexes).toEqual(Array.from({ length: expected }, (_, i) => i + 1));
    }
    const audit = auditPilotTelemetry(recorder.records, rows.map(row => ({
      battleId: row.id,
      seat: (row.p1.name === 'Pilot' ? 'p1' : 'p2') as 'p1' | 'p2',
      attempt: row.attempts,
      expectedDecisions: row.result!.choices[row.p1.name === 'Pilot' ? 'p1' : 'p2'].length + row.result!.rejected[row.p1.name === 'Pilot' ? 'p1' : 'p2'].length,
    })));
    expect(audit).toEqual({ missing: [], duplicate: [], outOfOrder: [] });
  }, 120_000);

  it('auditPilotTelemetry flags missing, duplicated and out-of-order transcripts', () => {
    const rec = (decisionIndex: number, attempt = 1) => ({
      battleId: 'b1', seat: 'p1' as const, attempt, decisionIndex, arm: 'x', role: 'pilot' as const,
      policyId: 'p', policyVersion: '1', model: null, latencyMs: 1, timedOut: false, deadlineMs: 10,
      source: 'heuristic' as const, httpAttempts: 0, actionId: 'move:1',
    });
    const expected = [{ battleId: 'b1', seat: 'p1' as const, attempt: 1, expectedDecisions: 3 }];

    expect(auditPilotTelemetry([rec(1), rec(2)], expected).missing).toEqual(['b1']);
    expect(auditPilotTelemetry([rec(1), rec(1), rec(2), rec(3)], expected).duplicate).toEqual(['b1']);
    expect(auditPilotTelemetry([rec(2), rec(1), rec(3)], expected).outOfOrder).toEqual(['b1']);
    expect(auditPilotTelemetry([rec(1), rec(2), rec(3)], expected)).toEqual({ missing: [], duplicate: [], outOfOrder: [] });
    // Records from a different attempt do not satisfy the completed attempt.
    expect(auditPilotTelemetry([rec(1, 9), rec(2, 9), rec(3, 9)], expected).missing).toEqual(['b1']);
  });

  it('dispatch journal: intent without outcome is unknown, retained in totals, excluded from official decisions', () => {
    const dir = tmp();
    const journalPath = join(dir, 'dispatch-journal.jsonl');
    const lines = [
      { dispatchId: 'b1#a2#p1#d1#h1', arm: 'standard', battleId: 'b1', attempt: 2, seat: 'p1', decisionIndex: 1, model: 'm', phase: 'dispatch', at: 't0' },
      { dispatchId: 'b1#a2#p1#d2#h1', arm: 'standard', battleId: 'b1', attempt: 2, seat: 'p1', decisionIndex: 2, model: 'm', phase: 'dispatch', at: 't0' },
      { dispatchId: 'b1#a2#p1#d2#h1', arm: 'standard', battleId: 'b1', attempt: 2, seat: 'p1', decisionIndex: 2, model: 'm', phase: 'outcome', outcome: 'response', status: 200, confirmed: true, at: 't1' },
    ];
    writeFileSync(journalPath, lines.map(line => JSON.stringify(line)).join('\n') + '\n');

    const journal = loadDispatchJournal(journalPath);

    expect(journal.totals).toMatchObject({ dispatches: 2, confirmed: 1, unknown: 1, responses: 1, errors: 0 });
    expect(journal.unknown).toEqual(['b1#a2#p1#d1#h1']);
    // The unknown dispatch belongs to no official decision record.
    const official = officialRecords(
      [{ battleId: 'b1', seat: 'p1', attempt: 2, httpAttempts: 1, source: 'live' as const, latencyMs: 5, decisionIndex: 2 }],
      new Map([['b1|p1', 2]]),
    );
    expect(official).toHaveLength(1);
    expect(journal.entries.get('b1#a2#p1#d1#h1')?.outcome).toBeUndefined();
    expect(journal.entries.get('b1#a2#p1#d2#h1')?.outcome).toMatchObject({ outcome: 'response', confirmed: true });
  });

  it('refuses to resume with an incompatible run config', () => {
    const base: PilotRunConfig = {
      schemaVersion: 1,
      deadlineMs: 5000,
      fakeProvider: false,
      arms: [{ label: 'standard', policyId: 'pplx-decider', policyVersion: '1.1.0', model: 'perplexity/pplx-decider-v1.3:free' }],
      createdAt: '2026-01-01T00:00:00.000Z',
    };
    expect(() => assertCompatibleRunConfig(base, { ...base, deadlineMs: 1000 })).toThrow(/deadlineMs/);
    expect(() => assertCompatibleRunConfig(base, { ...base, arms: [] })).toThrow(/arms/);
    expect(() => assertCompatibleRunConfig(base, base)).not.toThrow();
  });

  it('refuses to resume across comparison mode or local-only, while legacy configs count as default', () => {
    const search: PilotRunConfig = {
      schemaVersion: 1,
      mode: 'search-comparison',
      localOnly: true,
      deadlineMs: 5000,
      fakeProvider: false,
      arms: [{ label: 'simulator-search', policyId: 'simulator-search', policyVersion: '1.0.0', model: null }],
      createdAt: '2026-01-01T00:00:00.000Z',
    };
    expect(() => assertCompatibleRunConfig(search, { ...search, mode: 'default' })).toThrow(/mode/);
    expect(() => assertCompatibleRunConfig(search, { ...search, localOnly: false })).toThrow(/localOnly/);
    expect(() => assertCompatibleRunConfig(search, search)).not.toThrow();

    // Settings-only check (used before any battle runs on an incompatible resume).
    expect(() => assertCompatibleRunConfigSettings(search, { ...search, mode: 'default' })).toThrow(/mode/);
    expect(() => assertCompatibleRunConfigSettings(search, { ...search, localOnly: false })).toThrow(/localOnly/);
    const differentArms: PilotRunConfig = { ...search, arms: [] };
    expect(() => assertCompatibleRunConfigSettings(search, differentArms)).not.toThrow();

    // A config frozen before mode existed is the default comparison, non-local.
    const legacy: PilotRunConfig = {
      schemaVersion: 1,
      deadlineMs: 5000,
      fakeProvider: false,
      arms: search.arms,
      createdAt: '2026-01-01T00:00:00.000Z',
    };
    expect(() => assertCompatibleRunConfig(legacy, { ...legacy, mode: 'default', localOnly: false })).not.toThrow();
    expect(() => assertCompatibleRunConfig(legacy, { ...legacy, mode: 'search-comparison', localOnly: true })).toThrow(/mode/);
  });
});

function unused(_value: unknown): boolean {
  return true;
}

describe('fake provider three-arm mini comparison (known counts)', () => {
  it('standard misses a 10ms deadline at 30ms delay; flash retries once then answers live', async () => {
    const dir = tmp();
    const recorderStd = new TelemetryRecorder(join(dir, 'std.jsonl'), 'standard');
    const recorderFlash = new TelemetryRecorder(join(dir, 'flash.jsonl'), 'flash');
    const battle = manifest().battles[0]!;

    const stdTransport = fakeDecisionTransport({ delayMs: 30 });
    const stdPolicy = new PplxPolicy({ rng: new Prng(1), client: new PplxDeciderClient({ apiKey: 'k', transport: stdTransport }) });
    const stdWrapped = wrapPilotTelemetry({
      policy: stdPolicy, player: 'p1', battle, attempt: 1, deadlineMs: 10,
      fallback: positionalHeuristic.create(2), recorder: recorderStd, armLabel: 'standard', model: stdPolicy.model,
    });
    await stdWrapped.choose(observation(battle.id), legal);
    expect(recorderStd.records[0]).toMatchObject({ source: 'fallback', timedOut: true, httpAttempts: 1 });

    const flashTransport = fakeDecisionTransport({ delayMs: 1, failFirstAttemptForState: true });
    const flashPolicy = new PplxPolicy({ rng: new Prng(1), client: new PplxDeciderClient({ apiKey: 'k', transport: flashTransport, sleep: async () => {} }) });
    const flashWrapped = wrapPilotTelemetry({
      policy: flashPolicy, player: 'p1', battle, attempt: 1, deadlineMs: 1000,
      fallback: positionalHeuristic.create(2), recorder: recorderFlash, armLabel: 'flash', model: flashPolicy.model,
    });
    const action = await flashWrapped.choose(observation(battle.id), legal);
    expect(action.id).toBe('move:1');
    expect(recorderFlash.records[0]).toMatchObject({ source: 'live', httpAttempts: 2, timedOut: false });
  });
});
