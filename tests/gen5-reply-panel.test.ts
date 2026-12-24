import { expect, it } from 'vitest';
import { scheduleFor, compareFor, observe } from '../scripts/gen5-panel.js';
import { replyArms, qualify } from '../scripts/gen5-reply-panel.js';
import { createMcts } from '../src/policies/mcts.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

it('pairs raw and reply search on both sides, including the frozen counterplay arm', () => {
  const plan = scheduleFor(710701, 1, replyArms);
  expect(plan).toHaveLength(48);
  const games = plan.map((s) => ({ ...s, score: s.arm === 'reply' ? 1 : 0 }));
  expect(compareFor(plan, games, replyArms)?.reply).toMatchObject({ n: 8, mean: 1 });
  expect(compareFor(plan, games.slice(1), replyArms)).toBeNull();
  expect(
    compareFor(
      plan,
      games.map((s, i) => (i ? s : { ...s, seed: [1, 2, 3, 4] })),
      replyArms,
    ),
  ).toBeNull();
});
it('requires development evidence bound to the actual checkpoint and corpus', () => {
  const heads = ['switch', 'setup', 'tera'].map((name) => ({
    name,
    vsFrequency: { upper: -0.001, n: 6235 },
  }));
  const r = {
    sha256: 'source',
    checkpoint: 'hash',
    parity: 1e-7,
    dev: { games: 6235, rows: 274018 },
    excluded: 26,
    network: { heads, vsFrozen: { upper: -0.001, n: 6235 } },
  };
  expect(qualify(r, 'hash', 'source')).toBe(true);
  for (const bad of [
    { checkpoint: 'stale' },
    { parity: 1 },
    { sha256: 'bad' },
    { network: { heads, vsFrozen: { upper: 0.0001, n: 6235 } } },
    { network: { ...r.network, heads: [] } },
  ])
    expect(qualify({ ...r, ...bad }, 'hash', 'source')).toBe(false);
});
it('attributes actual reply samples to each pilot decision', async () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  const m = createMcts(42, {
    nodes: 8,
    showdown: { sampleOpponentTeams: () => fixedWorlds },
    replyNet: { setup: new Set(), predict: () => [0.4, 0.1, 0.1] },
  });
  const o = observe(m, 42);
  const history = [
    '|poke|p1|Pikachu, M|',
    '|poke|p2|Eevee, F|',
    '|start',
    '|switch|p1a: P|Pikachu, M|100/100',
    '|switch|p2a: E|Eevee, F|100/100',
    '|turn|1',
  ];
  await o.policy.choose({ ...observation, turn: 1, history }, actions);
  await o.policy.choose({ ...observation, history: [] }, actions);
  expect(o.records[0].replySamples).toBeGreaterThan(0);
  expect(o.records[1].replySamples).toBe(0);
});

import { verifyPlayback } from '../scripts/gen5-panel.js';
import { roster } from '../scripts/gen5-panel.js';
import { runBattle } from '../src/engine/battle.js';
import { positionalHeuristic } from '../src/policies/positional.js';
it('withholds a result on turn, winner or choice transcript disagreement', async () => {
  const teams = roster();
  const seat = (name: string) => ({ name, team: teams[name].team, policy: positionalHeuristic.create(17) });
  const battle = {
    id: 'verify',
    format: 'gen9ou' as const,
    seed: [1, 2, 3, 4] as [number, number, number, number],
    p1: seat('offense'),
    p2: seat('balance'),
  };
  const result = await runBattle(battle);
  await expect(verifyPlayback(battle, result)).resolves.toBeUndefined();
  await expect(verifyPlayback(battle, { ...result, turns: result.turns + 1 })).rejects.toThrow(/playback/);
  await expect(verifyPlayback(battle, { ...result, winner: null })).rejects.toThrow(/playback/);
  await expect(
    verifyPlayback(battle, { ...result, choices: { ...result.choices, p1: result.choices.p1.slice(1) } }),
  ).rejects.toThrow();
});
