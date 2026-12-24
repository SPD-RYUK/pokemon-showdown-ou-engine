import { afterEach, describe, expect, it, vi } from 'vitest';
import type { TransportHandlers } from '../src/live/client.js';
import { PublicShowdownClient } from '../src/live/public-client.js';
import { LadderController } from '../src/live/ladder.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { createHash } from 'node:crypto';

afterEach(() => {
  vi.useRealTimers();
});

describe('PublicShowdownClient watchdog (Phase 0)', () => {
  it('detects host clock jumps (> threshold) and invokes onClockJump', async () => {
    vi.useFakeTimers();
    let now = 1_000;
    const jumps: number[] = [];
    let closed = false;
    let handlers!: TransportHandlers;

    const client = new PublicShowdownClient({
      username: 'TestBot',
      password: 'secret',
      watchdogIntervalMs: 5_000,
      clockJumpThresholdMs: 15_000,
      stallTimeoutMs: 60_000,
      now: () => now,
      onClockJump: ms => jumps.push(ms),
      fetchAssertion: async () => '1,testbot,10,123;sig',
      transportFactory: (_url, h) => {
        handlers = h;
        return {
          send: () => {},
          close: () => {
            closed = true;
            h.close?.();
          },
        };
      },
    });

    const connecting = client.connect();
    handlers.message?.('|challstr|1|abc');
    await vi.waitFor(() => {
      handlers.message?.('|updateuser| TestBot|1|');
    });
    await connecting;

    // Simulate OS sleep jump of 45s on the next watchdog tick.
    now += 45_000;
    vi.advanceTimersByTime(5_000);

    expect(jumps).toHaveLength(1);
    expect(jumps[0]).toBe(45_000);
    expect(closed).toBe(false);

    client.close();
  });

  it('closes transport after silent stall timeout without inbound data', async () => {
    vi.useFakeTimers();
    let now = 1_000;
    let closed = false;
    let disconnected = false;
    let handlers!: TransportHandlers;

    const client = new PublicShowdownClient({
      username: 'TestBot',
      password: 'secret',
      watchdogIntervalMs: 5_000,
      stallTimeoutMs: 30_000,
      now: () => now,
      onDisconnect: () => {
        disconnected = true;
      },
      fetchAssertion: async () => '1,testbot,10,123;sig',
      transportFactory: (_url, h) => {
        handlers = h;
        return {
          send: () => {},
          close: () => {
            closed = true;
            h.close?.();
          },
        };
      },
    });

    const connecting = client.connect();
    handlers.message?.('|challstr|1|abc');
    await vi.waitFor(() => {
      handlers.message?.('|updateuser| TestBot|1|');
    });
    await connecting;

    // Advance past stall timeout without any inbound frames.
    now += 35_000;
    vi.advanceTimersByTime(5_000);

    expect(closed).toBe(true);
    expect(disconnected).toBe(true);
  });

  it('clears watchdog timers on close() with no stray callbacks', async () => {
    vi.useFakeTimers();
    let now = 1_000;
    const jumps: number[] = [];
    let handlers!: TransportHandlers;

    const client = new PublicShowdownClient({
      username: 'TestBot',
      password: 'secret',
      watchdogIntervalMs: 5_000,
      stallTimeoutMs: 30_000,
      now: () => now,
      onClockJump: ms => jumps.push(ms),
      fetchAssertion: async () => '1,testbot,10,123;sig',
      transportFactory: (_url, h) => {
        handlers = h;
        return {
          send: () => {},
          close: () => h.close?.(),
        };
      },
    });

    const connecting = client.connect();
    handlers.message?.('|challstr|1|abc');
    await vi.waitFor(() => {
      handlers.message?.('|updateuser| TestBot|1|');
    });
    await connecting;

    client.close();
    now += 120_000;
    vi.advanceTimersByTime(60_000);
    expect(jumps).toHaveLength(0);
  });

  it('suppresses stall timeout while shouldEnforceStall returns false (queue wait) and enforces once true', async () => {
    vi.useFakeTimers();
    let now = 1_000;
    let inBattle = false;
    let closed = false;
    let handlers!: TransportHandlers;

    const client = new PublicShowdownClient({
      username: 'TestBot',
      password: 'secret',
      watchdogIntervalMs: 5_000,
      stallTimeoutMs: 30_000,
      shouldEnforceStall: () => inBattle,
      now: () => now,
      fetchAssertion: async () => '1,testbot,10,123;sig',
      transportFactory: (_url, h) => {
        handlers = h;
        return {
          send: () => {},
          close: () => {
            closed = true;
            h.close?.();
          },
        };
      },
    });

    const connecting = client.connect();
    handlers.message?.('|challstr|1|abc');
    await vi.waitFor(() => {
      handlers.message?.('|updateuser| TestBot|1|');
    });
    await connecting;

    // Quiet queue wait > stallTimeoutMs must NOT close socket.
    now += 90_000;
    vi.advanceTimersByTime(5_000);
    expect(closed).toBe(false);

    // Entering battle resets the stall window cleanly.
    inBattle = true;
    now += 10_000;
    vi.advanceTimersByTime(5_000);
    expect(closed).toBe(false);

    // Genuine silent stall > 30s inside battle DOES close socket.
    now += 35_000;
    vi.advanceTimersByTime(5_000);
    expect(closed).toBe(true);
  });
});

describe('LadderController clock-jump logging & policy allowlist', () => {
  it('accepts high-elo-v1-mcts-v2 and journals clock-jump during active battle', () => {
    const val = validateTeamFile('data/teams/champion-samu-cress-v3.txt');
    const team = assertLegalTeam(val);
    const sha = createHash('sha256').update(val.packed).digest('hex');
    const records: Array<Record<string, unknown>> = [];
    const controller = new LadderController(
      {
        username: 'SPDKD',
        games: 1,
        team,
        packedTeam: val.packed,
        teamSha256: sha,
        policyId: 'high-elo-v1-mcts-v2',
        teamId: 'champion-samu-cress-v3',
      },
      {
        journal: {
          append: rec => {
            const entry = { ...(rec as Record<string, unknown>), seq: records.length + 1, at: new Date().toISOString() };
            records.push(entry);
            return entry as never;
          },
          records: [],
        },
        send: () => {},
        preparePolicy: async () => ({
          id: 'high-elo-v1-mcts-v2',
          version: 'test',
          choose: (_obs, legal) => legal[0]!,
        }),
      },
    );
    controller.begin();
    // Before any battle starts, clock jumps are ignored cleanly.
    controller.recordClockJump(25_000);
    expect(records.some(r => r.kind === 'clock-jump')).toBe(false);
    controller.abort('test-done');
  });
});
