import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { finalTurnFromLog, parseTurnLine, playbackBattle, runBattle } from '../src/engine/battle.js';
import type { BattleResult } from '../src/engine/types.js';
import { validateTeamFile } from '../src/engine/validate.js';
import { createPolicy } from '../src/policies/index.js';
import { buildBatchReport, auditStoredTurns } from '../src/report/batch-report.js';
import { replayBatch } from '../src/report/replay.js';
import { buildManifest, loadTeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore } from '../src/storage/sqlite.js';

describe('turn parsing', () => {
  it.each([1, 9, 10, 16, 100])('parses the complete numeric field of |turn|%i', turn => {
    expect(parseTurnLine(`|turn|${turn}`)).toBe(turn);
  });

  it('ignores non-turn lines', () => {
    expect(parseTurnLine('|win|Alpha')).toBeNull();
    expect(parseTurnLine('')).toBeNull();
  });

  it('reads the final turn marker from a public log (historical fixture rel-01-0000)', () => {
    const log = ['|turn|1', '|turn|9', '|turn|10', '|turn|16', '|win|Alpha'];
    expect(finalTurnFromLog(log)).toBe(16);
    expect(finalTurnFromLog([])).toBe(0);
  });
});

describe('runBattle turn counts', () => {
  it('agrees with the final raw |turn| marker on a multi-digit battle', async () => {
    const result = await runBattle({
      id: 'turns-long',
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'A', team: validateTeamFile('data/teams/curated/stall.txt').team, policy: createPolicy('greedy-damage', 1) },
      p2: { name: 'B', team: validateTeamFile('data/teams/curated/stall.txt').team, policy: createPolicy('greedy-damage', 2) },
    });

    expect(finalTurnFromLog(result.log)).toBeGreaterThan(9);
    expect(result.turns).toBe(finalTurnFromLog(result.log));
  }, 120_000);
});

describe('playbackBattle (recorded choices, no policy)', () => {
  async function recordedBattle(): Promise<BattleResult> {
    return runBattle({
      id: 'playback-src',
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'A', team: validateTeamFile('data/teams/curated/offense.txt').team, policy: createPolicy('greedy-damage', 11) },
      p2: { name: 'B', team: validateTeamFile('data/teams/curated/balance.txt').team, policy: createPolicy('greedy-damage', 22) },
    });
  }

  it('reproduces winner and turns from stored choices alone', async () => {
    const recorded = await recordedBattle();
    const played = await playbackBattle({
      id: 'playback-src',
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'A', team: validateTeamFile('data/teams/curated/offense.txt').team, choices: recorded.choices.p1 },
      p2: { name: 'B', team: validateTeamFile('data/teams/curated/balance.txt').team, choices: recorded.choices.p2 },
    });

    expect(played.issues).toEqual([]);
    expect(played.winner).toBe(recorded.winner);
    expect(played.turns).toBe(recorded.turns);
  }, 120_000);

  it('detects a truncated transcript as a missing choice at its position', async () => {
    const recorded = await recordedBattle();
    const truncated = recorded.choices.p1.slice(0, -1);
    const played = await playbackBattle({
      id: 'playback-src',
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'A', team: validateTeamFile('data/teams/curated/offense.txt').team, choices: truncated },
      p2: { name: 'B', team: validateTeamFile('data/teams/curated/balance.txt').team, choices: recorded.choices.p2 },
    });

    expect(played.issues.some(issue => issue.player === 'p1' && issue.kind === 'missing' && issue.position === truncated.length)).toBe(true);
  }, 120_000);

  it('detects an illegal stored choice', async () => {
    const recorded = await recordedBattle();
    const tampered = recorded.choices.p2.map((choice, index) =>
      index === 1 ? { ...choice, choice: 'move 99', actionId: 'move:99' } : choice,
    );
    const played = await playbackBattle({
      id: 'playback-src',
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'A', team: validateTeamFile('data/teams/curated/offense.txt').team, choices: recorded.choices.p1 },
      p2: { name: 'B', team: validateTeamFile('data/teams/curated/balance.txt').team, choices: tampered },
    });

    expect(played.issues.some(issue => issue.player === 'p2' && issue.kind === 'illegal' && issue.position === 1)).toBe(true);
  }, 120_000);

  it('detects unused choices left after the terminal result', async () => {
    const recorded = await recordedBattle();
    const padded = [
      ...recorded.choices.p1,
      { rqid: 9999, requestType: 'move' as const, turn: recorded.turns, actionId: 'move:1', choice: 'move 1' },
    ];
    const played = await playbackBattle({
      id: 'playback-src',
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'A', team: validateTeamFile('data/teams/curated/offense.txt').team, choices: padded },
      p2: { name: 'B', team: validateTeamFile('data/teams/curated/balance.txt').team, choices: recorded.choices.p2 },
    });

    expect(played.issues.some(issue => issue.player === 'p1' && issue.kind === 'unused' && issue.position === padded.length - 1)).toBe(true);
  }, 120_000);
});

describe('replayBatch separation of checks', () => {
  const dirs: string[] = [];
  const stores: ResultsStore[] = [];
  afterEach(() => {
    for (const store of stores.splice(0)) store.close();
    for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
  });

  it('plays back even when the original policy is unavailable, and reports turn agreement separately', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'pokeshow-replay-'));
    dirs.push(dir);
    const store = new ResultsStore(join(dir, 'results.sqlite'));
    stores.push(store);
    const manifest = buildManifest({
      batchId: 'playback-batch',
      battles: 1,
      baseSeed: 5,
      workers: 1,
      createdAt: '2026-01-01T00:00:00.000Z',
      p1: { name: 'Alpha', team: loadTeamRef('offense', 'data/teams/curated/offense.txt'), policyId: 'removed-policy', policyVersion: '9.9.9' },
      p2: { name: 'Bravo', team: loadTeamRef('balance', 'data/teams/curated/balance.txt'), policyId: 'removed-policy', policyVersion: '9.9.9' },
    });
    store.saveManifest(manifest);
    store.ensureBattles(manifest);

    // Record a battle directly (as if an older policy produced it).
    const recorded = await runBattle({
      id: manifest.battles[0]!.id,
      format: 'gen9ou',
      seed: manifest.battles[0]!.seed,
      p1: { name: 'Alpha', team: validateTeamFile('data/teams/curated/offense.txt').team, policy: createPolicy('greedy-damage', 1) },
      p2: { name: 'Bravo', team: validateTeamFile('data/teams/curated/balance.txt').team, policy: createPolicy('greedy-damage', 2) },
    });
    store.markRunning(recorded.id);
    store.recordResult(recorded.id, recorded);

    const report = await replayBatch({ store, manifest });

    expect(report.playback.checked).toBe(1);
    expect(report.playback.matched).toBe(1);
    expect(report.playback.issues).toEqual([]);
    expect(report.turnAgreement).toMatchObject({ checked: 1, matched: 1, mismatches: [] });
    // Policy rerun is a distinct check and was not requested here.
    expect(report.policyRerun.checked).toBe(0);
  }, 120_000);

  it('flags stored-turn disagreement in turnAgreement without failing playback', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'pokeshow-replay2-'));
    dirs.push(dir);
    const store = new ResultsStore(join(dir, 'results.sqlite'));
    stores.push(store);
    const manifest = buildManifest({
      batchId: 'legacy-batch',
      battles: 1,
      baseSeed: 5,
      workers: 1,
      createdAt: '2026-01-01T00:00:00.000Z',
      p1: { name: 'Alpha', team: loadTeamRef('offense', 'data/teams/curated/offense.txt'), policyId: 'greedy-damage', policyVersion: '1.0.0' },
      p2: { name: 'Bravo', team: loadTeamRef('balance', 'data/teams/curated/balance.txt'), policyId: 'greedy-damage', policyVersion: '1.0.0' },
    });
    store.saveManifest(manifest);
    store.ensureBattles(manifest);
    const recorded = await runBattle({
      id: manifest.battles[0]!.id,
      format: 'gen9ou',
      seed: manifest.battles[0]!.seed,
      p1: { name: 'Alpha', team: validateTeamFile('data/teams/curated/offense.txt').team, policy: createPolicy('greedy-damage', 1) },
      p2: { name: 'Bravo', team: validateTeamFile('data/teams/curated/balance.txt').team, policy: createPolicy('greedy-damage', 2) },
    });
    // Simulate the legacy slice(7) corruption.
    const legacy = { ...recorded, turns: recorded.turns >= 10 ? Number(String(recorded.turns).slice(1)) : recorded.turns };
    store.markRunning(recorded.id);
    store.recordResult(recorded.id, legacy);

    const report = await replayBatch({ store, manifest, policyRerun: true });

    expect(report.playback.matched).toBe(1);
    expect(report.policyRerun.checked).toBe(1);
    if (legacy.turns !== recorded.turns) {
      expect(report.turnAgreement.mismatches).toEqual([
        expect.objectContaining({ battleId: recorded.id, storedTurns: legacy.turns, logTurns: recorded.turns }),
      ]);
    }
    // The standalone audit reads the same stored evidence independently.
    const audit = auditStoredTurns(store, 'legacy-batch');
    expect(audit.checked).toBe(1);
    expect(audit.mismatches).toEqual(report.turnAgreement.mismatches);
  }, 120_000);
});
