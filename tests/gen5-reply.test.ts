import { it, expect } from 'vitest';
import { loadReplyNet, blendReplies, blendRepliesDetailed } from '../src/policies/gen5-reply.js';
import { REPLIES_FEATURE_NAMES, publicReplyFeatures } from '../src/data/replies.js';
import type { Observation, LegalAction } from '../src/engine/types.js';
it('rejects stale, malformed and numerically divergent exports', () => {
  const config = {
    version: 'gen5-reply-mlp-v1',
    width: 78,
    features: REPLIES_FEATURE_NAMES,
    data: 'a'.repeat(64),
    source: 'b'.repeat(64),
    setup: ['calmmind'],
  };
  const zeros = (n: number) => Array(n).fill(0);
  const layers = [128, 64, 3].map((n, i) => ({ w: Array(n).fill(zeros([78, 128, 64][i])), b: zeros(n) }));
  const model = {
    config,
    layers,
    parity: { x: Array(64).fill(zeros(78)), y: Array(64).fill([0.5, 0.5, 0.5]) },
  };
  expect(loadReplyNet(model, config).predict(zeros(78))).toEqual([0.5, 0.5, 0.5]);
  expect(() => loadReplyNet(model, { ...config, data: 'c'.repeat(64) })).toThrow();
  layers[2].b[0] = 1;
  expect(() => loadReplyNet(model, config)).toThrow(/parity/);
  layers[2].b.pop();
  expect(() => loadReplyNet(model, config)).toThrow();
});
it('keeps legal support and leaves forced replacements unchanged', () => {
  const a = [
    { kind: 'switch' },
    { kind: 'move', moveId: 'calmmind' },
    { kind: 'move', moveId: 'surf', tera: true },
  ] as LegalAction[];
  const mix = blendReplies(a, [1, 3, 2], [0.9, 0.05, 0.01], new Set(['calmmind']));
  expect(mix[0]).toBeGreaterThan(mix[1]);
  expect(mix.every((n) => n > 0)).toBe(true);
  expect(blendReplies(a.slice(0, 1), [1], [0, 0, 0], new Set())).toEqual([1]);
  const noSetup = blendRepliesDetailed(
    [
      { kind: 'move', moveId: 'surf' },
      { kind: 'move', moveId: 'icebeam' },
    ] as LegalAction[],
    [3, 3],
    [0.2, 0.5, 0.1],
    new Set(['calmmind']),
    'setup',
  );
  expect(noSetup.eligible).toBe(false);
  expect(noSetup.reweighted).toBe(false);
  const withSetup = blendRepliesDetailed(a, [1, 3, 2], [0.2, 0.6, 0.1], new Set(['calmmind']), 'setup');
  expect(withSetup.eligible).toBe(true);
  expect(withSetup.reweighted).toBe(true);
});
it('uses only the complete visible turn prefix', () => {
  const history = [
    '|poke|p1|Pikachu, M|',
    '|poke|p2|Eevee, F|',
    '|start',
    '|switch|p1a: P|Pikachu, M|100/100',
    '|switch|p2a: E|Eevee, F|100/100',
    '|turn|1',
  ];
  const obs = { history, turn: 1, requestType: 'move', player: 'p1' } as Observation;
  expect(publicReplyFeatures(obs)).toHaveLength(78);
  expect(publicReplyFeatures({ ...obs, history: history.slice(3) })).toBeNull();
  expect(publicReplyFeatures({ ...obs, history: [...history, '|move|p2a: E|Tackle|p1a: P'] })).toBeNull();
});

import { createMcts, ShowdownMctsAdapter } from '../src/policies/mcts.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';
it('predicts once across all sampled worlds and abstains with truncated history', async () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  let calls = 0;
  const m = createMcts(4, {
    nodes: 8,
    worlds: 2,
    backend: new ShowdownMctsAdapter({ sampleOpponentTeams: () => fixedWorlds }),
    replyNet: {
      setup: new Set(),
      predict: () => {
        calls++;
        return [0.6, 0.1, 0.1];
      },
    },
  });
  const history = [
    '|poke|p1|Pikachu, M|',
    '|poke|p2|Eevee, F|',
    '|start',
    '|switch|p1a: P|Pikachu, M|100/100',
    '|switch|p2a: E|Eevee, F|100/100',
    '|turn|1',
  ];
  await m.choose({ ...observation, turn: 1, history }, actions);
  expect(calls).toBe(1);
  expect(m.lastReplySamples).toBeGreaterThan(0);
  expect(m.lastEligibleReplySamples).toBeGreaterThan(0);
  await m.choose({ ...observation, history: [] }, actions);
  expect(calls).toBe(1);
  expect(m.lastReplySamples).toBe(0);
  expect(m.lastEligibleReplySamples).toBe(0);
});
import { runBattle } from '../src/engine/battle.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { extractReplyRows } from '../src/data/replies.js';
it('matches replay features from both private Showdown streams', async () => {
  const features = new Map<string, number[] | null>();
  const seat = (name: string) => ({
    name,
    team: assertLegalTeam(validateTeamFile('data/teams/fixtures/gen5-' + name + '.txt')),
    policy: {
      id: 'first',
      version: '1',
      choose(o: Observation, a: LegalAction[]) {
        if (o.requestType === 'move')
          features.set(o.turn + (o.player === 'p1' ? 'p2' : 'p1'), publicReplyFeatures(o));
        return a[0];
      },
    },
  });
  const game = await runBattle({
    id: 'test',
    format: 'gen9ou',
    seed: [1, 2, 3, 4],
    p1: seat('pressure'),
    p2: seat('hazards'),
  });
  const { rows } = extractReplyRows(game.log.join('\n'), { battleHash: 'test', samples: 0, prior: {} });
  expect(rows.length).toBeGreaterThan(20);
  for (const row of rows) expect(features.get(row.turn + row.side)).toEqual(row.x.map(Math.fround));
});
