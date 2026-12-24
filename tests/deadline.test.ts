import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, Policy } from '../src/engine/types.js';
import { withDeadline } from '../src/policies/deadline.js';
import { positionalHeuristic } from '../src/policies/positional.js';

const legal: LegalAction[] = [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Move 1', targetIndex: 1 },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Move 2', targetIndex: 2 },
];

const observation = (): Observation =>
  ({
    battleId: 'deadline-test',
    turn: 1,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [], bench: [], roster: [] },
    opponent: { active: [], revealed: [] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  }) as Observation;

const fallback = () => positionalHeuristic.create(1);

describe('withDeadline absolute budget (controlled clock)', () => {
  it('(a) synchronous work before the Promise consumes the budget: only the remainder is left for I/O', async () => {
    let nowMs = 0;
    const records: Array<{ timedOut: boolean; deadlineMissed: boolean; reason: string | null; latencyMs: number }> = [];
    const policy: Policy = {
      id: 'sync-then-io', version: '1',
      async choose() {
        nowMs += 30; // synchronous work before returning the Promise
        await new Promise(resolve => setTimeout(resolve, 25));
        return legal[1]!;
      },
    };
    const wrapped = withDeadline(policy, {
      deadlineMs: 50,
      fallback: fallback(),
      now: () => nowMs,
      onDecision: record => records.push(record),
    });

    await wrapped.choose(observation(), legal);

    // Only ~20ms remained for the 25ms I/O, so this must miss.
    expect(wrapped.stats).toMatchObject({ decisions: 1, misses: 1, fallbacks: 1 });
    expect(records[0]!.timedOut).toBe(true);
  });

  it('(b) immediate policy failure plus an 80ms fallback records both the failure and the missed deadline', async () => {
    let nowMs = 0;
    const records: Array<{ timedOut: boolean; deadlineMissed: boolean; reason: string | null; latencyMs: number; source: string }> = [];
    const failing: Policy = {
      id: 'failing', version: '1',
      choose() {
        throw new Error('boom');
      },
    };
    const slowFallback: Policy = {
      id: 'slow-fallback', version: '1',
      choose() {
        nowMs += 80;
        return legal[0]!;
      },
    };
    const wrapped = withDeadline(failing, {
      deadlineMs: 50,
      fallback: slowFallback,
      now: () => nowMs,
      onDecision: record => records.push(record),
    });

    const action = await wrapped.choose(observation(), legal);

    expect(action.id).toBe('move:1');
    expect(records).toHaveLength(1);
    expect(records[0]!.reason).toBe('policy-error');
    expect(records[0]!.timedOut).toBe(true);
    expect(records[0]!.deadlineMissed).toBe(true);
    expect(records[0]!.latencyMs).toBeGreaterThanOrEqual(80);
    expect(wrapped.stats).toMatchObject({ decisions: 1, misses: 1, fallbacks: 1 });
  });
});

describe('withDeadline', () => {
  it('passes through a fast async policy decision', async () => {
    const fast: Policy = {
      id: 'fast', version: '1',
      async choose() {
        return legal[1]!;
      },
    };
    const wrapped = withDeadline(fast, { deadlineMs: 1000, fallback: fallback() });

    const action = await wrapped.choose(observation(), legal);

    expect(action.id).toBe('move:2');
    expect(wrapped.stats).toMatchObject({ decisions: 1, misses: 0, fallbacks: 0 });
    expect(wrapped.stats.latencies[0]).toBeLessThan(1000);
  });

  it('falls back when an async policy misses the deadline and discards its late result', async () => {
    const slow: Policy = {
      id: 'slow', version: '1',
      async choose() {
        await new Promise(resolve => setTimeout(resolve, 60));
        return legal[1]!;
      },
    };
    const wrapped = withDeadline(slow, { deadlineMs: 5, fallback: fallback() });

    const action = await wrapped.choose(observation(), legal);

    expect(legal.map(candidate => candidate.id)).toContain(action.id);
    expect(wrapped.stats).toMatchObject({ decisions: 1, misses: 1, fallbacks: 1 });
  });

  it('measures a synchronous policy that exceeds the deadline and falls back', async () => {
    const busy: Policy = {
      id: 'busy', version: '1',
      choose() {
        const start = performance.now();
        while (performance.now() - start < 20) {
          // busy-wait past the 1ms deadline
        }
        return legal[1]!;
      },
    };
    const wrapped = withDeadline(busy, { deadlineMs: 1, fallback: fallback() });

    const action = await wrapped.choose(observation(), legal);

    expect(wrapped.stats).toMatchObject({ decisions: 1, misses: 1, fallbacks: 1 });
    expect(action.id).toBeDefined();
  });

  it('rejects an async policy whose synchronous work alone blows the deadline (blocked event loop)', async () => {
    const records: Array<{ latencyMs: number; timedOut: boolean; fallbackUsed: boolean }> = [];
    const blocked: Policy = {
      id: 'blocked', version: '1',
      async choose() {
        const start = performance.now();
        while (performance.now() - start < 30) {
          // Synchronous work before the first await blocks the event loop,
          // so no timer can fire during it.
        }
        return legal[1]!;
      },
    };
    const wrapped = withDeadline(blocked, {
      deadlineMs: 5,
      fallback: fallback(),
      onDecision: record => records.push(record),
    });

    await wrapped.choose(observation(), legal);

    expect(wrapped.stats).toMatchObject({ decisions: 1, misses: 1, fallbacks: 1 });
    expect(records).toHaveLength(1);
    expect(records[0]!.timedOut).toBe(true);
    expect(records[0]!.latencyMs).toBeGreaterThanOrEqual(30); // honest submission latency incl. blocked time
  });

  it('validates the fallback result against the legal actions', async () => {
    const badFallback: Policy = {
      id: 'bad', version: '1',
      choose: () => ({ id: 'move:99', kind: 'move', choice: 'move 99', label: 'Nope' }) as LegalAction,
    };
    const slow: Policy = {
      id: 'slow', version: '1',
      async choose() {
        await new Promise(resolve => setTimeout(resolve, 30));
        return legal[0]!;
      },
    };
    const wrapped = withDeadline(slow, { deadlineMs: 1, fallback: badFallback });

    const action = await wrapped.choose(observation(), legal);

    expect(action.id).toBe('move:1'); // first legal replaces the invalid fallback
  });
});

it('attributes a simulator-search decision delegated to its positional heuristic', async () => {
  const sources: string[] = [];
  const pilot = { id: 'simulator-search', version: '1', lastSource: 'heuristic', choose: () => legal[0]! };
  await withDeadline(pilot, { deadlineMs: 5000, fallback: fallback(), onDecision: r => sources.push(r.source) }).choose(observation(), legal);
  expect(sources).toEqual(['heuristic']);
});
