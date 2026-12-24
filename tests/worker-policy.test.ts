import { afterEach, describe, expect, it } from 'vitest';
import type { LegalAction, Observation } from '../src/engine/types.js';
import { createWorkerPolicy, type WorkerPolicy } from '../src/live/worker-policy.js';
import { createPolicy } from '../src/policies/index.js';

const legal: LegalAction[] = [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Move 1', targetIndex: 1 },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Move 2', targetIndex: 2 },
  { id: 'move:3', kind: 'move', choice: 'move 3', label: 'Move 3', targetIndex: 3 },
  { id: 'move:4', kind: 'move', choice: 'move 4', label: 'Move 4', targetIndex: 4 },
];

const observation = (): Observation =>
  ({
    battleId: 'worker-policy-test',
    turn: 1,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [], bench: [], roster: [] },
    opponent: { active: [], revealed: [] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  }) as Observation;

const sleep = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));

const open: WorkerPolicy[] = [];

async function make(
  policyId: string,
  seed: number,
  options?: { firstDecisionDelayMs?: number },
): Promise<WorkerPolicy> {
  const policy = await createWorkerPolicy(policyId, seed, options);
  open.push(policy);
  return policy;
}

afterEach(async () => {
  await Promise.all(open.splice(0).map(policy => policy.close().catch(() => {})));
});

describe('createWorkerPolicy', () => {
  it('is ready on return and preserves the policy instance/PRNG sequence (sequential and concurrent)', async () => {
    const policy = await make('random-legal', 42);
    const direct = createPolicy('random-legal', 42);

    expect(policy.id).toBe(direct.id);
    expect(policy.version).toBe(direct.version);

    for (let i = 0; i < 5; i++) {
      const expected = await direct.choose(observation(), legal);
      const actual = await policy.choose(observation(), legal);
      expect(actual.id).toBe(expected.id);
    }

    const expectedConcurrent: string[] = [];
    for (let i = 0; i < 3; i++) {
      expectedConcurrent.push((await direct.choose(observation(), legal)).id);
    }
    const actualConcurrent = await Promise.all([
      policy.choose(observation(), legal),
      policy.choose(observation(), legal),
      policy.choose(observation(), legal),
    ]);
    expect(actualConcurrent.map(action => action.id)).toEqual(expectedConcurrent);
  });

  it('blocks only inside the worker on the first call, leaving the main thread responsive', async () => {
    const policy = await make('random-legal', 7, { firstDecisionDelayMs: 400 });
    const events: string[] = [];

    const started = performance.now();
    const pending = Promise.resolve(policy.choose(observation(), legal)).then(action => {
      events.push('choose');
      return action;
    });

    await sleep(25);
    events.push('timer');

    const action = await pending;
    const elapsed = performance.now() - started;

    expect(legal.some(candidate => candidate.id === action.id)).toBe(true);
    expect(events).toEqual(['timer', 'choose']);
    expect(elapsed).toBeGreaterThanOrEqual(350);

    // The harness delay applies to the first call only.
    const secondStarted = performance.now();
    await policy.choose(observation(), legal);
    expect(performance.now() - secondStarted).toBeLessThan(200);
  });

  it('rejects promptly on abort, suppresses the late result, and preserves PRNG order', async () => {
    const policy = await make('random-legal', 99, { firstDecisionDelayMs: 300 });
    const direct = createPolicy('random-legal', 99);
    await direct.choose(observation(), legal); // consumed by the aborted in-flight call in the worker
    const expectedSecond = await direct.choose(observation(), legal);

    const controller = new AbortController();
    const started = performance.now();
    const pending = policy.choose(observation(), legal, { signal: controller.signal });
    const assertion = expect(pending).rejects.toMatchObject({ name: 'AbortError' });

    await sleep(30);
    controller.abort();
    await assertion;
    expect(performance.now() - started).toBeLessThan(250);

    const action = await policy.choose(observation(), legal);
    expect(action.id).toBe(expectedSecond.id);
  });

  it('rejects an already-aborted signal without consuming PRNG state', async () => {
    const policy = await make('random-legal', 5);
    const direct = createPolicy('random-legal', 5);
    const expectedFirst = await direct.choose(observation(), legal);

    const controller = new AbortController();
    controller.abort();

    await expect(policy.choose(observation(), legal, { signal: controller.signal })).rejects.toMatchObject({
      name: 'AbortError',
    });
    const action = await policy.choose(observation(), legal);
    expect(action.id).toBe(expectedFirst.id);
  });

  it('close() rejects in-flight and future calls, is idempotent, and interrupts a blocked worker', async () => {
    const policy = await make('random-legal', 3, { firstDecisionDelayMs: 1500 });

    const pending = policy.choose(observation(), legal);
    const assertion = expect(pending).rejects.toThrow(/closed/);

    await sleep(40);
    const started = performance.now();
    await policy.close();
    expect(performance.now() - started).toBeLessThan(1000);

    await assertion;
    await expect(policy.choose(observation(), legal)).rejects.toThrow(/closed/);
    await expect(policy.close()).resolves.toBeUndefined();
  });

  it('propagates a per-call policy error and keeps the worker usable', async () => {
    const policy = await make('random-legal', 11);
    const direct = createPolicy('random-legal', 11);
    const expectedFirst = await direct.choose(observation(), legal);

    await expect(policy.choose(observation(), [])).rejects.toThrow(/non-empty/);

    const action = await policy.choose(observation(), legal);
    expect(action.id).toBe(expectedFirst.id);
  });

  it('rejects creation for an unknown policy and for invalid options', async () => {
    await expect(createWorkerPolicy('no-such-policy', 1)).rejects.toThrow(/Unknown policy/);
    await expect(createWorkerPolicy('random-legal', 1, { firstDecisionDelayMs: -1 })).rejects.toThrow(
      /firstDecisionDelayMs/,
    );
  });
});
