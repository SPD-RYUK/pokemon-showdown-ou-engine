import { it, expect } from 'vitest';
import { schedule, compare, arms } from '../scripts/gen5-panel.js';
import { auditCoverage, confirmationPairs } from '../scripts/gen5-panel-audit.js';
import { observe } from '../scripts/gen5-panel.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

it('freezes 8 cells × 4 side-swapped pairs across all five arms', () => {
  const plan = schedule(42, 4);
  expect(plan).toHaveLength(320);
  expect(new Set(plan.map((r) => r.id)).size).toBe(320);
  const pair = plan.filter((x) => x.pair === plan[0]!.pair);
  expect(pair).toHaveLength(10);
  expect(new Set(pair.map((x) => JSON.stringify([x.seed, x.pilotSeed, x.opponentSeed]))).size).toBe(1);
  expect(new Set(pair.map((x) => x.side)).size).toBe(2);
  expect(schedule(42, 4)).toEqual(plan);
});
it('counts pairs once, refuses missing, failed, repeated or mis-seeded games', () => {
  const plan = schedule(42, 1);
  const records = plan.map((s) => ({ ...s, score: s.arm === arms[0] ? 0.5 : 1 }));
  expect(compare(plan, records)?.[arms[1]]).toMatchObject({ n: 8, mean: 0.5 });
  expect(compare(plan, records.slice(1))).toBeNull();
  for (const bad of [{ score: null }, { pilotSeed: 1 }, { side: 'invalid' }, { id: records[1]!.id }])
    expect(compare(plan, [{ ...records[0]!, ...bad }, ...records.slice(1)] as typeof records)).toBeNull();
});

it('verifies actual placement and rejects missing or duplicated decision transcripts', () => {
  const root = schedule(5, 1).find((s) => s.arm === 'root-only')!;
  const counts = { neural: 0, unsupported: 0, errors: 0, skipped: 0 };
  const decision = {
    request: 'move',
    coverage: { root: { ...counts, neural: 1 }, leaf: counts, byRequestType: {} },
    latencyMs: 30,
    origin: 'mcts',
    simulations: 8,
    nodes: 9,
    fallbackUsed: false,
    deadlineMissed: false,
    actionId: 'move:1',
  };
  const entry = { id: root.id, records: [decision] };
  expect(auditCoverage([root], [entry], 8)['root-only'].root).toBe(1);
  expect(() => auditCoverage([root], [], 8)).toThrow();
  expect(() => auditCoverage([root], [entry, entry], 8)).toThrow();
  expect(() => auditCoverage([root], [{ ...entry, records: [] }], 8)).toThrow();
  expect(() =>
    auditCoverage(
      [root],
      [
        {
          ...entry,
          records: [{ ...decision, coverage: { ...decision.coverage, leaf: { ...counts, neural: 1 } } }],
        },
      ],
      8,
    ),
  ).toThrow();
});
it('sizes confirmation by paired differences rather than treating both sides independently', () => {
  expect(confirmationPairs([0.5, -0.5], 0.05)).toBe(1568);
  expect(confirmationPairs([0, 0], 0.05)).toBeNull();
});
it('rejects a plan missing one orientation even if all provided rows scored', () => {
  const plan = schedule(42, 1).slice(1);
  expect(
    compare(
      plan,
      plan.map((s) => ({ ...s, score: 1 })),
    ),
  ).toBeNull();
});

it('retires an interrupted asynchronous policy so the next turn cannot share its mutable state', async () => {
  const { observation, actions } = buildWitnessScenario();
  let calls = 0;
  const { policy } = observe(
    {
      id: 'slow',
      version: 'test',
      async choose() {
        calls++;
        await new Promise((resolve) => setTimeout(resolve, 35));
        return actions[0]!;
      },
    },
    1,
    5,
  );
  await expect(policy.choose(observation, actions)).rejects.toThrow(/deadline/);
  await expect(policy.choose(observation, actions)).rejects.toThrow(/retired/);
  expect(calls).toBe(1);
});
it('records count-based coverage by request, distinguishing move fallback from planned preview', () => {
  const inc = schedule(1, 1)[0]!;
  const decision = {
    request: 'move',
    origin: 'heuristic',
    simulations: 0,
    nodes: 0,
    coverage: null,
    latencyMs: 1,
    deadlineMissed: false,
    fallbackUsed: false,
    actionId: 'switch:2',
  };
  const transcript = { id: inc.id, records: [{ ...decision, request: 'team' }, decision] };
  expect(auditCoverage([inc], [transcript], 8).incumbent.unplannedFallback).toBe(1);
  expect(() => auditCoverage([inc], [transcript], 8, new Map([[inc.id, 3]]))).toThrow(/count/);
});
