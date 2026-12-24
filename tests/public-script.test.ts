import { describe, expect, it, vi } from 'vitest';
import {
  parsePublicMatchArgs,
  runPublicMatch,
} from '../scripts/public-match.js';
import type { Transport } from '../src/live/client.js';
import type { LegalAction, Policy } from '../src/engine/types.js';

const PASSWORD = 'sentinel-password-NEVER-LOG';
const tick = async (ms = 0) => {
  await new Promise(resolve => setTimeout(resolve, ms));
  await new Promise(resolve => setTimeout(resolve, 0));
};

describe('public-match CLI parsing', () => {
  it('defaults to dry-run with simulator-search, balance and gen9ou', () => {
    const options = parsePublicMatchArgs(['--opponent', 'Alice']);
    expect(options.dryRun).toBe(true);
    expect(options.live).toBe(false);
    expect(options.opponent).toBe('Alice');
    expect(options.allowlist).toEqual(['Alice']);
    expect(options.policyId).toBe('simulator-search');
    expect(options.teamId).toBe('balance');
    expect(options.format).toBe('gen9ou');
  });

  it('refuses policy/team/format overrides away from the pinned slice', () => {
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--policy', 'positional-heuristic'])).toThrow(/simulator-search/i);
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--team', 'offense'])).toThrow(/balance/i);
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--format', 'gen9ratedou'])).toThrow(/gen9ou/i);
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--ladder'])).toThrow(/unknown/i);
  });

  it('requires an opponent (dry-run still needs an explicit target)', () => {
    expect(() => parsePublicMatchArgs([])).toThrow(/opponent/i);
  });

  it('live requires both --live and --confirm-single-challenge', () => {
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--live'])).toThrow(/confirm/i);
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--confirm-single-challenge'])).toThrow(/live|dry/i);
    const options = parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge']);
    expect(options.dryRun).toBe(false);
    expect(options.live).toBe(true);
  });

  it('rejects an allowlist that is not exactly the single opponent', () => {
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--allowlist', 'Bob'])).toThrow(/allowlist/i);
    expect(() => parsePublicMatchArgs(['--opponent', 'Alice', '--allowlist', 'Alice,Bob'])).toThrow(/allowlist/i);
  });
});

describe('runPublicMatch', () => {
  it('dry-run default: validates balance, plans one friendly challenge, sends nothing, leaks no secret', async () => {
    const transportFactory = vi.fn();
    const summary = await runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice']),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      { transportFactory: transportFactory as never },
    );
    expect(summary).toMatchObject({
      mode: 'dry-run',
      format: 'gen9ou',
      policyId: 'simulator-search',
      teamId: 'balance',
      opponent: 'Alice',
      state: 'planned',
      challengeCount: 0,
      sentCount: 0,
    });
    expect(summary.plannedActions).toHaveLength(2);
    expect(summary.plannedActions[0]).toContain('/utm');
    expect(summary.plannedActions[1]).toBe('|/challenge Alice, gen9ou');
    expect(JSON.stringify(summary)).not.toContain(PASSWORD);
    // The packed team itself is not echoed in the public summary.
    expect(JSON.stringify(summary)).not.toContain('Gliscor|');
    expect(transportFactory).not.toHaveBeenCalled();
  });

  it('live without credentials refuses before any transport is created', async () => {
    const transportFactory = vi.fn();
    await expect(runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge']),
      {},
      { transportFactory: transportFactory as never },
    )).rejects.toThrow(/credentials|SHOWDOWN_PUBLIC/i);
    expect(transportFactory).not.toHaveBeenCalled();
  });

  it('live refuses when the opponent is the bot itself', async () => {
    const transportFactory = vi.fn();
    await expect(runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'mybot', '--live', '--confirm-single-challenge']),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      { transportFactory: transportFactory as never },
    )).rejects.toThrow(/itself|self/i);
    expect(transportFactory).not.toHaveBeenCalled();
  });

  it('live with mock transport/fetch sends one challenge, times out once, cancels once, closes — no retry, no ladder', async () => {
    const sent: string[] = [];
    let handlersRef: { message?: (data: string) => void; close?: () => void } = {};
    const transport: Transport = {
      send: data => sent.push(data),
      close: () => handlersRef.close?.(),
    };
    const transportFactory = vi.fn((_url: string, handlers: typeof handlersRef) => {
      handlersRef = handlers;
      return transport;
    });
    const fetchFn = vi.fn(async () => ({
      ok: true,
      status: 200,
      text: async () => ']{"assertion":"assert123"}',
    }));
    const running = runPublicMatch(
      parsePublicMatchArgs([
        '--opponent', 'Alice',
        '--live', '--confirm-single-challenge',
        '--timeout-ms', '300',
      ]),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      {
        transportFactory: transportFactory as never,
        fetchFn: fetchFn as never,
        createPolicy: ((id: string) => ({
          id,
          version: 'test',
          choose: (_obs: unknown, actions: Array<{ id: string }>) => actions[0],
        })) as never,
      },
    );
    await tick(10);
    handlersRef.message?.('|challstr|4|abc123challenge');
    await tick(10);
    handlersRef.message?.('|updateuser|MyBot|1|0|{}');
    const summary = await running;

    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(transportFactory).toHaveBeenCalledTimes(1);
    const challenges = sent.filter(line => line.includes('/challenge '));
    expect(challenges).toEqual(['|/challenge Alice, gen9ou']);
    expect(sent.some(line => line.includes('/utm '))).toBe(true);
    expect(sent.join('\n')).not.toMatch(/\/search|\/ladder|rated/i);
    expect(sent.filter(line => line.includes('/cancelchallenge'))).toHaveLength(1);
    expect(summary).toMatchObject({
      mode: 'live',
      outcome: 'timeout',
      state: 'cancelled',
      challengeCount: 1,
    });
    expect(JSON.stringify(summary)).not.toContain(PASSWORD);
    expect(JSON.stringify(summary)).not.toContain('assert123');
  });
});

const scriptMoveRequest = {
  rqid: 1,
  active: [{
    moves: [
      { move: 'Tackle', id: 'tackle', pp: 10, maxpp: 10, target: 'normal' },
      { move: 'Splash', id: 'splash', pp: 10, maxpp: 10, target: 'self' },
    ],
    canTerastallize: false,
  }],
  side: {
    id: 'p1',
    name: 'MyBot',
    pokemon: [
      { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '371/371', active: true, stats: { atk: 361, def: 298, spa: 127, spd: 143, spe: 300 }, moves: ['tackle', 'splash'] },
      { ident: 'p1: Kingambit', details: 'Kingambit', condition: '341/341', active: false, stats: { atk: 405, def: 277, spa: 140, spd: 206, spe: 199 }, moves: ['kowtowcleave'] },
    ],
  },
};

function liveHarness() {
  const sent: string[] = [];
  let handlersRef: { message?: (data: string) => void; close?: () => void } = {};
  const transport: Transport = {
    send: data => sent.push(data),
    close: () => handlersRef.close?.(),
  };
  const transportFactory = vi.fn((_url: string, handlers: typeof handlersRef) => {
    handlersRef = handlers;
    return transport;
  });
  const fetchFn = vi.fn(async () => ({
    ok: true,
    status: 200,
    text: async () => ']{"assertion":"assert123"}',
  }));
  const handlers = () => handlersRef;
  return { sent, transportFactory, fetchFn, handlers };
}

async function loginHarness(handlersRef: { message?: (data: string) => void }) {
  handlersRef.message?.('|challstr|4|abc123challenge');
  await tick(10);
  handlersRef.message?.('|updateuser|MyBot|1|0|{}');
  await tick(10);
}

function fakeWorkerPolicy(chooseImpl: Policy['choose']) {
  const close = vi.fn(async () => {});
  const policy = { id: 'simulator-search', version: 'fake-worker', choose: chooseImpl, close };
  return { policy, close };
}

describe('runPublicMatch persistent worker primary (9A.1 follow-up)', () => {
  it('dry-run and missing-credentials paths never create a worker or a transport', async () => {
    const createWorkerPolicy = vi.fn(async () => fakeWorkerPolicy((_o: unknown, a: LegalAction[]) => a[0]!).policy);
    const transportFactory = vi.fn();
    const dry = await runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice']),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      { transportFactory: transportFactory as never, createWorkerPolicy: createWorkerPolicy as never },
    );
    expect(dry.mode).toBe('dry-run');
    expect(dry.workerPolicy).toBe(false);
    await expect(runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge']),
      {},
      { transportFactory: transportFactory as never, createWorkerPolicy: createWorkerPolicy as never },
    )).rejects.toThrow(/credentials/i);
    expect(createWorkerPolicy).not.toHaveBeenCalled();
    expect(transportFactory).not.toHaveBeenCalled();
  });

  it('live mode creates the persistent simulator-search worker once before connecting and closes it once on win', async () => {
    const { sent, transportFactory, fetchFn, handlers } = liveHarness();
    const { policy, close } = fakeWorkerPolicy(async (_o: unknown, a: LegalAction[]) => a[0]!);
    const createWorkerPolicy = vi.fn(async (_id: string, _seed: number) => policy);
    const createPolicy = vi.fn((_id: string, _seed: number) => ({
      id: _id, version: 'test',
      choose: (_obs: unknown, actions: LegalAction[]) => actions[0]!,
    }));
    const running = runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge', '--timeout-ms', '5000']),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      {
        transportFactory: transportFactory as never,
        fetchFn: fetchFn as never,
        createWorkerPolicy: createWorkerPolicy as never,
        createPolicy: createPolicy as never,
      },
    );
    await tick(10);
    await loginHarness(handlers());
    handlers().message?.('>battle-gen9ou-7\n|init|battle');
    handlers().message?.(`>battle-gen9ou-7\n|request|${JSON.stringify(scriptMoveRequest)}`);
    await tick(30);
    expect(sent.filter(l => l.includes('/choose'))).toHaveLength(1);
    handlers().message?.('>battle-gen9ou-7\n|win|MyBot');
    const summary = await running;
    expect(createWorkerPolicy).toHaveBeenCalledTimes(1);
    expect(createWorkerPolicy).toHaveBeenCalledWith('simulator-search', 1);
    expect(createPolicy).not.toHaveBeenCalledWith('simulator-search', expect.anything());
    expect(close).toHaveBeenCalledTimes(1);
    expect(transportFactory).toHaveBeenCalledTimes(1);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(sent.filter(l => l.includes('/challenge '))).toEqual(['|/challenge Alice, gen9ou']);
    expect(summary).toMatchObject({
      mode: 'live', outcome: 'ended', state: 'ended', workerPolicy: true,
      fallbackCount: 0, missedDeadlineCount: 0, challengeCount: 1,
    });
    expect(JSON.stringify(summary)).not.toContain(PASSWORD);
    expect(JSON.stringify(summary)).not.toContain('assert123');
  });

  it('blocked worker primary: hard deadline falls back locally, main thread responsive, worker closed', async () => {
    const { sent, transportFactory, fetchFn, handlers } = liveHarness();
    const { policy, close } = fakeWorkerPolicy(() => new Promise<never>(() => {}));
    const createWorkerPolicy = vi.fn(async (_id: string, _seed: number) => policy);
    const running = runPublicMatch(
      parsePublicMatchArgs([
        '--opponent', 'Alice', '--live', '--confirm-single-challenge',
        '--timeout-ms', '5000', '--deadline-ms', '80',
      ]),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      {
        transportFactory: transportFactory as never,
        fetchFn: fetchFn as never,
        createWorkerPolicy: createWorkerPolicy as never,
        createPolicy: ((_id: string) => ({
          id: _id, version: 'test',
          choose: (_o: unknown, a: LegalAction[]) => a[0]!,
        })) as never,
      },
    );
    await tick(10);
    await loginHarness(handlers());
    handlers().message?.('>battle-gen9ou-7\n|init|battle');
    const t0 = performance.now();
    handlers().message?.(`>battle-gen9ou-7\n|request|${JSON.stringify(scriptMoveRequest)}`);
    let chooseAt = -1;
    for (let i = 0; i < 200 && chooseAt < 0; i++) {
      await tick(10);
      if (sent.some(l => l.includes('/choose'))) chooseAt = performance.now();
    }
    expect(chooseAt).toBeGreaterThan(0);
    expect(chooseAt - t0).toBeLessThan(3000);
    handlers().message?.('>battle-gen9ou-7\n|win|MyBot');
    const summary = await running;
    expect(summary).toMatchObject({ mode: 'live', outcome: 'ended', workerPolicy: true });
    expect(summary.fallbackCount).toBeGreaterThanOrEqual(1);
    expect(summary.missedDeadlineCount).toBeGreaterThanOrEqual(1);
    expect(close).toHaveBeenCalledTimes(1);
    expect(transportFactory).toHaveBeenCalledTimes(1);
  }, 20000);

  it('worker creation failure fails closed before any transport, with a redacted generic error', async () => {
    const transportFactory = vi.fn();
    const fetchFn = vi.fn();
    const createWorkerPolicy = vi.fn(async () => { throw new Error(`spawn boom ${PASSWORD}`); });
    let message = '';
    try {
      await runPublicMatch(
        parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge']),
        { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
        {
          transportFactory: transportFactory as never,
          fetchFn: fetchFn as never,
          createWorkerPolicy: createWorkerPolicy as never,
        },
      );
    } catch (error) {
      message = String(error);
    }
    expect(message).toMatch(/worker policy/i);
    expect(message).not.toContain(PASSWORD);
    expect(transportFactory).not.toHaveBeenCalled();
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it('disconnect mid-battle fails closed: no choice after disconnect, worker closed once, no reconnect', async () => {
    const { sent, transportFactory, fetchFn, handlers } = liveHarness();
    const { policy, close } = fakeWorkerPolicy(() => new Promise<never>(() => {}));
    const createWorkerPolicy = vi.fn(async (_id: string, _seed: number) => policy);
    const running = runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge', '--timeout-ms', '5000']),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      {
        transportFactory: transportFactory as never,
        fetchFn: fetchFn as never,
        createWorkerPolicy: createWorkerPolicy as never,
        createPolicy: ((_id: string) => ({
          id: _id, version: 'test',
          choose: (_o: unknown, a: LegalAction[]) => a[0]!,
        })) as never,
      },
    );
    await tick(10);
    await loginHarness(handlers());
    handlers().message?.('>battle-gen9ou-7\n|init|battle');
    handlers().message?.(`>battle-gen9ou-7\n|request|${JSON.stringify(scriptMoveRequest)}`);
    await tick(30);
    expect(sent.filter(l => l.includes('/choose'))).toHaveLength(0);
    handlers().close?.();
    const summary = await running;
    expect(summary).toMatchObject({ mode: 'live', outcome: 'failed', state: 'failed', workerPolicy: true });
    await tick(120);
    expect(sent.filter(l => l.includes('/choose'))).toHaveLength(0);
    expect(close).toHaveBeenCalledTimes(1);
    expect(transportFactory).toHaveBeenCalledTimes(1);
    expect(sent.join('\n')).not.toMatch(/\/search|\/ladder|rated/i);
  });

  it('disconnect before login rejects, sends no challenge, closes the worker once', async () => {
    const { sent, transportFactory, fetchFn, handlers } = liveHarness();
    const { policy, close } = fakeWorkerPolicy(async (_o: unknown, a: LegalAction[]) => a[0]!);
    const createWorkerPolicy = vi.fn(async (_id: string, _seed: number) => policy);
    const running = runPublicMatch(
      parsePublicMatchArgs(['--opponent', 'Alice', '--live', '--confirm-single-challenge', '--timeout-ms', '5000']),
      { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD },
      {
        transportFactory: transportFactory as never,
        fetchFn: fetchFn as never,
        createWorkerPolicy: createWorkerPolicy as never,
      },
    );
    const expectation = expect(running).rejects.toThrow(/closed/i);
    await tick(10);
    handlers().close?.();
    await expectation;
    expect(sent.filter(l => l.includes('/challenge '))).toHaveLength(0);
    expect(close).toHaveBeenCalledTimes(1);
    expect(transportFactory).toHaveBeenCalledTimes(1);
  });
});
