import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { runBattle } from '../src/engine/battle.js';
import { Prng } from '../src/engine/prng.js';
import type { Observation, ObservedPokemon, Policy } from '../src/engine/types.js';
import { validateTeamText } from '../src/engine/validate.js';
import { OpponentBelief, updateItemBelief } from '../src/policies/hidden-info.js';
import { OneTurnSearchPolicy } from '../src/policies/search.js';

const opponent = (overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident: 'p2: Dragapult',
  species: 'Dragapult',
  level: 100,
  gender: '',
  hpPercent: 100,
  hpText: '300/300',
  status: '',
  fainted: false,
  active: true,
  boosts: {},
  revealedMoves: [],
  terastallized: false,
  ...overrides,
});

describe('item belief', () => {
  it('hand-checked Scarf evidence: weak speed gap stays uncertain, large gap flips the belief', () => {
    const prior = { 'Choice Scarf': 0.5, 'Heavy-Duty Boots': 0.5 };
    const weak = updateItemBelief(prior, [{ kind: 'speed', movedFirst: true, ourSpeed: 250, opponent: opponent() }]);
    const strong = updateItemBelief(prior, [{ kind: 'speed', movedFirst: true, ourSpeed: 420, opponent: opponent() }]);

    expect(weak['Choice Scarf']).toBeGreaterThan(0.3);
    expect(weak['Choice Scarf']).toBeLessThan(0.7);
    expect(strong['Choice Scarf']).toBeGreaterThan(0.8);
    expect(strong['Choice Scarf']).toBeGreaterThan(weak['Choice Scarf']!);
  });

  it('zero Stealth Rock damage on a grounded Pokemon strongly favors Boots', () => {
    const posterior = updateItemBelief(
      { 'Choice Scarf': 0.5, 'Heavy-Duty Boots': 0.5 },
      [{ kind: 'hazard', hazard: 'stealthrock', damagePercent: 0, expectedPercent: 25, grounded: true }],
    );

    expect(posterior['Heavy-Duty Boots']).toBeGreaterThan(0.95);
  });

  it('samples deterministically and only from the posterior support', () => {
    const belief = new OpponentBelief('Dragapult', { 'Choice Scarf': 0.9, 'Heavy-Duty Boots': 0.1 });

    const a = belief.sampleWorlds(10, new Prng(3));
    const b = belief.sampleWorlds(10, new Prng(3));

    expect(a).toEqual(b);
    expect(a.every(world => ['Choice Scarf', 'Heavy-Duty Boots'].includes(world.opponentItem))).toBe(true);
  });
});

describe('hidden-information isolation', () => {
  const offense = () => {
    const validation = validateTeamText(readFileSync('data/teams/curated/offense.txt', 'utf8'));
    if (!validation.legal) throw new Error(validation.problems.join('\n'));
    return validation.team;
  };

  const runWithHiddenItem = async (item: string) => {
    const balanceText = readFileSync('data/teams/curated/balance.txt', 'utf8').replace('Dragapult @ Leftovers', `Dragapult @ ${item}`);
    const balance = validateTeamText(balanceText);
    if (!balance.legal) throw new Error(balance.problems.join('\n'));

    const observations: Observation[] = [];
    const choices: string[] = [];
    const inner = new OneTurnSearchPolicy(new Prng(42));
    const spy: Policy = {
      id: 'spy',
      version: '1',
      choose(observation, actions) {
        observations.push(structuredClone(observation));
        const action = inner.choose(observation, actions);
        choices.push(action.id);
        return action;
      },
    };

    await runBattle({
      id: 'isolation',
      format: 'gen9ou',
      seed: [11, 22, 33, 44],
      p1: { name: 'Alpha', team: offense(), policy: spy },
      p2: { name: 'Bravo', team: balance.team, policy: new OneTurnSearchPolicy(new Prng(7)) },
    });
    return { observations, choices };
  };

  it('changing an unrevealed item keeps the visible history, sampled worlds and selected actions identical', async () => {
    const lefties = await runWithHiddenItem('Leftovers');
    const specs = await runWithHiddenItem('Choice Specs');

    const a = lefties.observations.map(observation => JSON.stringify(observation));
    const b = specs.observations.map(observation => JSON.stringify(observation));
    let prefix = 0;
    while (prefix < Math.min(a.length, b.length) && a[prefix] === b[prefix]) prefix++;

    // At least team preview plus a decision, all byte-identical.
    expect(prefix).toBeGreaterThanOrEqual(2);
    expect(specs.choices.slice(0, prefix)).toEqual(lefties.choices.slice(0, prefix));
    // The unrevealed item never appears in the shared prefix.
    for (const observation of lefties.observations.slice(0, prefix)) {
      for (const mon of observation.opponent.revealed) expect(mon.item).toBeUndefined();
    }
  }, 120_000);
});
