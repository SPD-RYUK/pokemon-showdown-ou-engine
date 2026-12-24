import { expect, it } from 'vitest';
import { runBattle } from '../src/engine/battle.js';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, Policy } from '../src/engine/types.js';
import { validateTeamFile } from '../src/engine/validate.js';
import { createPolicy } from '../src/policies/index.js';
import { sampleOpponentTeams } from '../src/policies/search-sets.js';

async function firstMove(item: string) {
  const offense = validateTeamFile('data/teams/curated/offense.txt').team;
  const balance = validateTeamFile('data/teams/curated/balance.txt').team;
  balance[0]!.item = item;
  let decision: { observation: Observation; actions: LegalAction[] } | undefined;
  const capture: Policy = {
    id: 'visible-capture', version: '1',
    choose(observation, actions) {
      if (!decision && observation.requestType === 'move') decision = structuredClone({ observation, actions });
      return actions[0]!;
    },
  };
  const other = createPolicy('random-legal', 12);
  const opposingPilot: Policy = { ...other, id: other.id, version: other.version,
    choose: (obs, actions) => obs.requestType === 'team' ? actions[0]! : other.choose(obs, actions),
  };
  await runBattle({
    id: 'counterfactual-item', format: 'gen9ou', seed: [1, 2, 3, 4],
    p1: { name: 'A', team: offense, policy: capture },
    p2: { name: 'B', team: balance, policy: opposingPilot },
  });
  if (!decision) throw Error('missing move request');
  return decision;
}

it('gets identical search inputs, sampled teams and moves across actual unrevealed held-item changes', async () => {
  const a = await firstMove('Choice Scarf');
  const b = await firstMove('Choice Specs');
  expect(a.observation.opponent.active[0]?.species).toBe('Gliscor');
  expect(a).toEqual(b);
  expect(sampleOpponentTeams(a.observation, new Prng(777), 2))
    .toEqual(sampleOpponentTeams(b.observation, new Prng(777), 2));
  const choose = (fixture: typeof a) => createPolicy('simulator-search', 777).choose(fixture.observation, fixture.actions);
  expect(await choose(a)).toEqual(await choose(b));
}, 30000);
