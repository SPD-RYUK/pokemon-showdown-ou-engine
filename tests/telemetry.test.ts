import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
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
    const wrappedP1 = wrapPilotTelemetry({ policy: counting('p1'), player: 'p1', battle, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder, armLabel: 'heuristic', model: null });
    const wrappedP2opponent = wrapPilotTelemetry({ policy: counting('p2'), player: 'p2', battle, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder, armLabel: 'heuristic', model: null });
    await wrappedP1.choose(observation(battle.id), legal);
    await wrappedP2opponent.choose({ ...observation(battle.id), player: 'p2' }, legal);

    expect(counts).toEqual({ p1: 1, p2: 1 }); // both policies ran
    expect(recorder.records).toHaveLength(1); // only the pilot decision was timed
    expect(recorder.records[0]).toMatchObject({
      battleId: battle.id, seat: 'p1', role: 'pilot', attempt: 1, decisionIndex: 1, arm: 'heuristic', source: 'heuristic',
    });

    const otherRecorder = new TelemetryRecorder(join(dir, 'telemetry2.jsonl'), 'heuristic');
    const wrappedSwapped = wrapPilotTelemetry({ policy: counting('p2'), player: 'p2', battle: swapped, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder: otherRecorder, armLabel: 'heuristic', model: null });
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
    const wrapped = wrapPilotTelemetry({ policy: pplx, player: 'p1', battle, deadlineMs: 1000, fallback: positionalHeuristic.create(1), recorder, armLabel: 'standard', model: 'perplexity/pplx-decider-v1.3:free' });

    await wrapped.choose(observation(battle.id), legal);
    await wrapped.choose(observation(battle.id), [legal[0]!]);

    expect(recorder.records.map(record => record.source)).toEqual(['live', 'forced']);
    expect(recorder.records[0]).toMatchObject({ model: 'perplexity/pplx-decider-v1.3:free', httpAttempts: 1 });
    expect(recorder.records[1]).toMatchObject({ httpAttempts: 0 });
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

  it('interrupt mid-battle then resume: no duplicate official decisions, no lost abandoned calls', async () => {
    const dir = tmp();
    const store = new ResultsStore(join(dir, 'results.sqlite'));
    stores.push(store);
    const m = manifest(1);
    store.saveManifest(m);
    store.ensureBattles(m);
    const telemetryPath = join(dir, 'telemetry.jsonl');

    const makeWrap = (recorder: TelemetryRecorder) => (policy: Policy, player: 'p1' | 'p2', battle: typeof m.battles[number]) => {
      const inner = wrapPilotTelemetry({
        policy,
        player,
        battle,
        deadlineMs: 1000,
        fallback: positionalHeuristic.create(5),
        recorder,
        armLabel: 'heuristic',
        model: null,
      });
      return {
        id: inner.id,
        version: inner.version,
        async choose(obs: Observation, legalActions: LegalAction[]) {
          await new Promise(resolve => setTimeout(resolve, 5));
          return inner.choose(obs, legalActions);
        },
      } as Policy;
    };

    // Attempt 1: battle timeout kills it mid-flight (after a few decisions).
    const recorder1 = new TelemetryRecorder(telemetryPath, 'heuristic');
    await runBatch({ store, manifest: m, workers: 1, battleTimeoutMs: 25, wrapPolicy: makeWrap(recorder1) });
    expect(store.summary(m.batchId).failed).toBeGreaterThanOrEqual(1);

    // Resume in a fresh recorder (new process equivalent): completed attempt 2.
    const recorder2 = new TelemetryRecorder(telemetryPath, 'heuristic');
    await runBatch({ store, manifest: m, workers: 1, retryFailed: true, wrapPolicy: makeWrap(recorder2) });
    expect(store.summary(m.batchId).completed).toBe(2);

    const all = recorder2.records;
    const rows = store.allBattles(m.batchId);
    const completedAttempts = new Map(rows.filter(r => r.status === 'completed').map(r => [`${r.id}|${r.p1.name === 'Pilot' ? 'p1' : 'p2'}`, r.attempts]));
    const official = officialRecords(all, completedAttempts);
    for (const row of rows) {
      const seat = row.p1.name === 'Pilot' ? 'p1' : 'p2';
      const mine = official.filter(record => record.battleId === row.id && record.seat === seat);
      const expected = row.result!.choices[seat].length + row.result!.rejected[seat].length;
      expect(mine.length).toBe(expected);
      const indexes = mine.map(record => record.decisionIndex);
      expect(new Set(indexes).size).toBe(indexes.length); // no duplicates
    }
    // Abandoned attempt records are retained on disk (the timed-out battle
    // may keep writing briefly after its timeout in this process).
    const fileLines = readFileSync(telemetryPath, 'utf8').split('\n').filter(Boolean).length;
    expect(fileLines).toBeGreaterThanOrEqual(all.length);
    expect(all.some(record => record.attempt === 1)).toBe(true);
  }, 120_000);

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
      policy: stdPolicy, player: 'p1', battle, deadlineMs: 10,
      fallback: positionalHeuristic.create(2), recorder: recorderStd, armLabel: 'standard', model: stdPolicy.model,
    });
    await stdWrapped.choose(observation(battle.id), legal);
    expect(recorderStd.records[0]).toMatchObject({ source: 'fallback', timedOut: true, httpAttempts: 1 });

    const flashTransport = fakeDecisionTransport({ delayMs: 1, failFirstAttemptForState: true });
    const flashPolicy = new PplxPolicy({ rng: new Prng(1), client: new PplxDeciderClient({ apiKey: 'k', transport: flashTransport, sleep: async () => {} }) });
    const flashWrapped = wrapPilotTelemetry({
      policy: flashPolicy, player: 'p1', battle, deadlineMs: 1000,
      fallback: positionalHeuristic.create(2), recorder: recorderFlash, armLabel: 'flash', model: flashPolicy.model,
    });
    const action = await flashWrapped.choose(observation(battle.id), legal);
    expect(action.id).toBe('move:1');
    expect(recorderFlash.records[0]).toMatchObject({ source: 'live', httpAttempts: 2, timedOut: false });
  });
});
