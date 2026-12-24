import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS } from '../src/policies/evaluate.js';
import { createPolicy, policyVersion } from '../src/policies/index.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import { sampleOpponentTeams } from '../src/policies/search-sets.js';
import {
  SIMULATOR_SEARCH_PRIOR,
  SimulatorSearchPolicy,
  type SearchTrace,
} from '../src/policies/search.js';
import { buildWitnessScenario, runWitness } from '../scripts/simulator-search-witness.js';

type SampledWorlds = ReturnType<typeof sampleOpponentTeams>;

function ownMon(partial: Partial<ObservedPokemon> & { species: string }): ObservedPokemon {
  return {
    ident: `p1: ${partial.species}`,
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
    ...partial,
  };
}

function foeMon(partial: Partial<ObservedPokemon> & { species: string }): ObservedPokemon {
  return {
    ident: `p2: ${partial.species}`,
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
    ...partial,
  };
}

function obsWith(self: ObservedPokemon[], opponent: ObservedPokemon[]): Observation {
  return {
    battleId: 'sim-search-test',
    turn: 3,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: self.filter(m => m.active), bench: self.filter(m => !m.active), roster: self },
    opponent: { active: opponent.filter(m => m.active), revealed: opponent },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  };
}

/** The static positional choice (evaluate + seeded tie-break), synchronously. */
function positionalChoice(observation: Observation, actions: LegalAction[], seed: number): LegalAction {
  return chooseBest(evaluateActions(observation, actions, POSITIONAL_WEIGHTS), new Prng(seed));
}

const moveAction = (n: number, id: string): LegalAction => ({
  id: `move:${n}`,
  kind: 'move',
  choice: `move ${n}`,
  label: id,
  moveId: id,
  targetIndex: n,
});

describe('simulator-search registry', () => {
  it('registers a distinct policy id and preserves search-oneturn id/version', () => {
    const sim = createPolicy('simulator-search', 5);
    expect(sim.id).toBe('simulator-search');
    expect(policyVersion('search-oneturn')).toBe('1.2.0');
    expect(policyVersion('simulator-search')).not.toBe(policyVersion('search-oneturn'));
    expect(sim.version).toBe(policyVersion('simulator-search'));
  });
});

describe('handchecked reversal (witness scenario)', () => {
  it('static positional attacks but simulator search switches, with real counterfactual transitions', () => {
    const result = runWitness();
    expect(result.staticChoiceId).toBe('move:1');
    expect(result.searchChoiceId).toBe('switch:2');
    expect(result.attackBranchHasOutrage).toBe(false);
    expect(result.attackBranchSelfFainted).toBe(1);

    const attack = result.trace.branches.find(b => b.actionId === 'move:1' && b.valid);
    expect(attack).toBeDefined();
    expect(attack!.logLines.some(line => line.includes('Ice Punch'))).toBe(true);
    expect(attack!.logLines.some(line => line.startsWith('|faint|p1a:'))).toBe(true);

    const switchBranch = result.trace.branches.find(b => b.actionId === 'switch:2' && b.valid);
    expect(switchBranch).toBeDefined();
    expect(switchBranch!.selfFaintedDelta).toBe(0);
    expect(switchBranch!.selfHpTotalPercent).toBeGreaterThan(100);
    expect(result.trace.source).toBe('simulator-search');
  });

  it('the same position viewed from p2 still searches with the pilot in the p1 seat', async () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const asP2: Observation = {
      ...observation,
      player: 'p2',
      self: {
        active: observation.self.active,
        bench: observation.self.bench,
        roster: observation.self.roster.map(m => ({ ...m, ident: m.ident.replace('p1:', 'p2:') })),
      },
      opponent: {
        active: observation.opponent.active,
        revealed: observation.opponent.revealed.map(m => ({ ...m, ident: m.ident.replace('p2:', 'p1:') })),
      },
    };
    const policy = new SimulatorSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
    });
    const chosen = await policy.choose(asP2, actions);
    expect(chosen.id).toBe('switch:2');
    expect(policy.lastSource).toBe('simulator-search');
  });
});

describe('invalid transitions are never credited', () => {
  it('an action whose search choice is rejected scores invalid and is never chosen', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const bogus: LegalAction = {
      id: 'switch:9',
      kind: 'switch',
      choice: 'switch 9',
      label: 'Switch to missing mon',
      targetIndex: 9,
    };
    const policy = new SimulatorSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      searchChoice: (obs, action) => (action.id === 'switch:9' ? 'switch 9' : action.choice),
    });
    const trace: SearchTrace = policy.explain(observation, [...actions, bogus]);
    const row = trace.actions.find(r => r.action.id === 'switch:9')!;
    expect(row.score).toBeNull();
    expect(row.validBranches).toBe(0);
    expect(trace.chosen.id).not.toBe('switch:9');
    expect(trace.branches.filter(b => b.actionId === 'switch:9').every(b => !b.valid)).toBe(true);
  });

  it('when every search transition is invalid the policy falls back and hints fallback', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const policy = new SimulatorSearchPolicy(new Prng(1), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      searchChoice: () => 'move 99',
    });
    const trace = policy.explain(observation, actions);
    expect(trace.source).toBe('fallback');
    expect(policy.lastSource).toBe('fallback');
    const expected = positionalChoice(observation, actions, 1);
    expect(trace.chosen.id).toBe(expected.id);
    expect(trace.actions.every(r => r.score === null)).toBe(true);
  });
});

describe('bounded branches, shared worlds and cheap reconstruction', () => {
  it('builds each world once, branches within bounds, and is deterministic per seed', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    let builds = 0;
    const policy = new SimulatorSearchPolicy(new Prng(42), {
      samples: 2,
      sampleOpponentTeams: () => [...structuredClone(fixedWorlds), ...structuredClone(fixedWorlds)],
      buildSearchPosition: (obs, sets, seed) => {
        builds++;
        return buildSearchPosition(obs, sets, seed);
      },
    });
    const trace = policy.explain(observation, actions);
    expect(policy.lastSource).toBe('simulator-search');
    // One reconstruction per world; branches clone it instead of rebuilding.
    expect(builds).toBe(2);
    expect(trace.worlds).toHaveLength(2);
    for (const row of trace.actions) {
      expect(row.totalBranches).toBeLessThanOrEqual(3 * trace.worlds.length);
    }
    // The same sim seed is reused for every action inside a world (common random numbers).
    for (const world of trace.worlds) {
      const branchWorldSeeds = trace.branches.filter(b => b.world === world.index).map(b => b.worldSeed.join(','));
      expect(new Set(branchWorldSeeds).size).toBe(1);
    }

    const again = new SimulatorSearchPolicy(new Prng(42), {
      samples: 2,
      sampleOpponentTeams: () => [...structuredClone(fixedWorlds), ...structuredClone(fixedWorlds)],
    }).explain(observation, actions);
    expect(again.chosen.id).toBe(trace.chosen.id);
    expect(again.actions.map(r => r.score)).toEqual(trace.actions.map(r => r.score));
  });
});

describe('opponent switch responses', () => {
  it('includes a revealed bench counter-switch when it meaningfully reduces damage taken', () => {
    const weavile = ownMon({
      species: 'Weavile',
      active: true,
      hp: 320,
      maxHp: 320,
      hpText: '320/320',
      moves: ['icepunch', 'knockoff', 'lowkick', 'suckerpunch'],
      revealedMoves: ['icepunch', 'knockoff', 'lowkick', 'suckerpunch'],
      item: 'Life Orb',
      ability: 'Pressure',
      stats: { atk: 339, def: 207, spa: 205, spd: 207, spe: 383 },
    });
    const dragonite = foeMon({ species: 'Dragonite', active: true, revealedMoves: ['outrage'] });
    const heatran = foeMon({ species: 'Heatran', revealedMoves: ['magmastorm'] });
    const observation = obsWith([weavile], [dragonite, heatran]);
    const actions = [moveAction(1, 'icepunch'), moveAction(2, 'knockoff')];
    const worlds: SampledWorlds = [
      [
        {
          name: 'Dragonite',
          species: 'Dragonite',
          item: 'Leftovers',
          ability: 'Multiscale',
          moves: ['Outrage', 'Earthquake', 'Roost', 'Dragon Dance'],
          evs: { hp: 252, atk: 252, spe: 4 },
          ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
          nature: 'Adamant',
          gender: 'M',
          level: 100,
        },
        {
          name: 'Heatran',
          species: 'Heatran',
          item: 'Leftovers',
          ability: 'Flash Fire',
          moves: ['Magma Storm', 'Flash Cannon', 'Earth Power', 'Protect'],
          evs: { hp: 252, def: 252, spd: 4 },
          ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
          nature: 'Impish',
          gender: 'F',
          level: 100,
        },
      ],
    ];
    const policy = new SimulatorSearchPolicy(new Prng(3), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(worlds),
    });
    const trace = policy.explain(observation, actions);
    const icePunchBranches = trace.branches.filter(b => b.actionId === 'move:1' && b.valid);
    const switchBranch = icePunchBranches.find(b => b.opponentChoice.startsWith('switch'));
    expect(switchBranch).toBeDefined();
    const stayBranch = icePunchBranches.find(b => b.opponentChoice.startsWith('move'));
    expect(stayBranch).toBeDefined();
    expect(switchBranch!.oppHpTotalPercent).toBeGreaterThan(stayBranch!.oppHpTotalPercent);
  });

  it('does not offer switches to unrevealed placeholder bench slots', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const trace = new SimulatorSearchPolicy(new Prng(777), {
      samples: 2,
      sampleOpponentTeams: () => [...structuredClone(fixedWorlds), ...structuredClone(fixedWorlds)],
    }).explain(observation, actions);
    const switchResponses = trace.branches.filter(b => b.opponentChoice.startsWith('switch'));
    expect(switchResponses).toHaveLength(0);
  });
});

describe('belief wiring, hidden items and lastSource hints', () => {
  it('passes the observation, shared RNG, world count and dated species prior to the sampler', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    expect(SIMULATOR_SEARCH_PRIOR).toBeTypeOf('object');
    expect(Object.keys(SIMULATOR_SEARCH_PRIOR as object)).toContain('weavile');

    const calls: Array<{ samples: number; prior: unknown }> = [];
    const policy = new SimulatorSearchPolicy(new Prng(777), {
      samples: 2,
      sampleOpponentTeams: (_obs, _rng, samples, prior) => {
        calls.push({ samples, prior });
        return structuredClone(fixedWorlds) as SampledWorlds;
      },
    });
    policy.explain(observation, actions);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.samples).toBe(2);
    expect(calls[0]!.prior).toBe(SIMULATOR_SEARCH_PRIOR);
  });

  it('is deterministic across counterfactual hidden items: identical observations give identical traces', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    // The pilot observation carries no opponent item field; swapping the true
    // hidden item cannot change inputs the policy ever receives.
    const run = () =>
      new SimulatorSearchPolicy(new Prng(777), {
        samples: 2,
        sampleOpponentTeams: () => [...structuredClone(fixedWorlds), ...structuredClone(fixedWorlds)],
      }).explain(structuredClone(observation), actions);
    const a = run();
    const b = run();
    expect(b.chosen.id).toBe(a.chosen.id);
    expect(b.actions.map(r => r.score)).toEqual(a.actions.map(r => r.score));
    expect(b.branches.map(branch => branch.score)).toEqual(a.branches.map(branch => branch.score));
  });

  it('hints only-legal for a single choice without sampling, heuristic at preview and forced switch', async () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    let samplerCalls = 0;
    const policy = new SimulatorSearchPolicy(new Prng(5), {
      samples: 1,
      sampleOpponentTeams: () => {
        samplerCalls++;
        return structuredClone(fixedWorlds);
      },
    });
    const single = await policy.choose(observation, [actions[0]!]);
    expect(single.id).toBe(actions[0]!.id);
    expect(policy.lastSource).toBe('only-legal');
    expect(samplerCalls).toBe(0);

    const previewObs: Observation = { ...observation, requestType: 'team' };
    const previewActions: LegalAction[] = [
      { id: 'team:1', kind: 'team', choice: 'team 1', label: 'Lead Dragonite', targetIndex: 1 },
      { id: 'team:2', kind: 'team', choice: 'team 2', label: 'Lead Heatran', targetIndex: 2 },
    ];
    const previewPolicy = new SimulatorSearchPolicy(new Prng(5), {
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
    });
    const previewChosen = await previewPolicy.choose(previewObs, previewActions);
    expect(previewChosen.id).toBe(positionalChoice(previewObs, previewActions, 5).id);
    expect(previewPolicy.lastSource).toBe('heuristic');

    const forcedObs: Observation = { ...observation, requestType: 'switch' };
    const forcedActions: LegalAction[] = [actions[4]!];
    const forcedPolicy = new SimulatorSearchPolicy(new Prng(5));
    // A forced switch with one option is only-legal; with a second bench slot it stays heuristic.
    await forcedPolicy.choose(forcedObs, forcedActions);
    expect(forcedPolicy.lastSource).toBe('only-legal');
    const twoSwitch: LegalAction[] = [
      actions[4]!,
      { id: 'switch:1', kind: 'switch', choice: 'switch 1', label: 'Switch to Dragonite', targetIndex: 1 },
    ];
    const heuristicPolicy = new SimulatorSearchPolicy(new Prng(5));
    await heuristicPolicy.choose(forcedObs, twoSwitch);
    expect(heuristicPolicy.lastSource).toBe('heuristic');
  });
});

it('stops a rollout at the first decision boundary after both sides submit', () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  const pilot = new SimulatorSearchPolicy(new Prng(20261211), { samples: 1, sampleOpponentTeams: () => fixedWorlds });
  const trace = pilot.explain(observation, actions);
  const branches = trace.branches.filter(branch => branch.valid);
  expect(branches.length).toBeGreaterThan(0);
  for (const branch of branches) {
    const moves = branch.logLines.filter(line => line.startsWith('|move|'));
    expect(moves.length).toBeLessThanOrEqual(2);
    const faint = branch.logLines.findIndex(line => line.startsWith('|faint|p1a:'));
    if (faint >= 0) expect(branch.logLines.slice(faint + 1).some(line => line.startsWith('|switch|p1a:'))).toBe(false);
  }
});

it('uses a Gen 9 OU legal sampled team for the hand-checked reversal', async () => {
  const { default: showdown } = await import('pokemon-showdown');
  const { fixedWorlds } = buildWitnessScenario();
  for (const team of fixedWorlds) expect(new showdown.TeamValidator('gen9ou').validateTeam(team) ?? []).toEqual([]);
});

it('ranks responses against the same switch target with either observation roster order', () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  observation.self.roster.forEach((mon, i) => { mon.requestSlot = i + 1; });
  const explain = () => new SimulatorSearchPolicy(new Prng(19), { samples: 1, sampleOpponentTeams: () => fixedWorlds }).explain(observation, actions);
  const responses = () => explain().branches.filter(branch => branch.actionId === 'switch:2').map(branch => branch.opponentChoice);
  const original = responses();
  observation.self.roster.reverse();
  expect(responses()).toEqual(original);
});

it('uses physically attainable private stats for the witness pilot', async () => {
  const { default: showdown } = await import('pokemon-showdown');
  const { observation, fixedWorlds } = buildWitnessScenario();
  const team = showdown.Teams.import(observation.self.roster.map((mon, i) => [
    mon.species + ' @ ' + mon.item, 'Ability: ' + mon.ability,
    i ? 'EVs: 252 HP / 252 Def / 4 SpD' : 'EVs: 252 HP / 252 Atk / 4 Spe',
    i ? 'Bold Nature' : 'Adamant Nature', ...(mon.moves ?? []).map(id => '- ' + id),
  ].join('\n')).join('\n\n'))!;
  expect(new showdown.TeamValidator('gen9ou').validateTeam(team) ?? []).toEqual([]);
  const battle = new showdown.Battle({ formatid: 'gen9ou' });
  try {
    battle.setPlayer('p1', { name: 'Pilot', team });
    battle.setPlayer('p2', { name: 'Foe', team: fixedWorlds[0]! });
    expect(observation.self.roster.map(mon => [mon.maxHp, mon.stats]))
      .toEqual(battle.p1.pokemon.map(mon => [mon.maxhp, mon.storedStats]));
  } finally { battle.destroy(); }
});
