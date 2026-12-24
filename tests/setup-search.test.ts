import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, ObservedPokemon, Policy } from '../src/engine/types.js';
import {
  SETUP_BOOST_WEIGHT,
  SimulatorSearchPolicy,
  hasSetupHeadroom,
  simulatorSearch,
  type SearchTrace,
} from '../src/policies/search.js';
import {
  SETUP_SEARCH_POLICY_ID,
  SETUP_SEARCH_VERSION,
  SetupAwareSimulatorSearchPolicy,
  setupSimulatorSearch,
} from '../src/policies/setup-search.js';
import { SetupOpponentPolicy } from '../src/policies/setup-opponent.js';
import type { sampleOpponentTeams } from '../src/policies/search-sets.js';

type SampledWorlds = ReturnType<typeof sampleOpponentTeams>;

function toxapex(boosts: Record<string, number> = {}): ObservedPokemon {
  return {
    ident: 'p1: Toxapex',
    species: 'Toxapex',
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: true,
    boosts,
    revealedMoves: [],
    terastallized: false,
    moves: ['surf', 'recover', 'haze', 'toxicspikes'],
    item: 'Black Sludge',
    ability: 'Regenerator',
    stats: { atk: 156, def: 315, spa: 143, spd: 207, spe: 104 },
  };
}

function garganacl(): ObservedPokemon {
  return {
    ident: 'p1: Garganacl',
    species: 'Garganacl',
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
    moves: ['saltcure', 'recover', 'stealthrock', 'protect'],
    item: 'Leftovers',
    ability: 'Purifying Salt',
  };
}

function clefable(boosts: Record<string, number> = {}): ObservedPokemon {
  return {
    ident: 'p2: Clefable',
    species: 'Clefable',
    level: 100,
    gender: 'F',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: true,
    boosts,
    revealedMoves: ['moonblast', 'knockoff', 'calmmind', 'moonlight'],
    terastallized: false,
  };
}

function observation(oppBoosts: Record<string, number> = {}): Observation {
  const self = [toxapex(), garganacl()];
  const opponent = [clefable(oppBoosts)];
  return {
    battleId: 'setup-search-test',
    turn: 20,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: self.filter(m => m.active), bench: self.filter(m => !m.active), roster: self },
    opponent: { active: opponent.filter(m => m.active), revealed: opponent },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  };
}

const moveAction = (n: number, id: string): LegalAction => ({
  id: `move:${n}`,
  kind: 'move',
  choice: `move ${n}`,
  label: id,
  moveId: id,
  targetIndex: n,
});

const ACTIONS: LegalAction[] = [
  moveAction(1, 'surf'),
  moveAction(2, 'recover'),
  moveAction(3, 'haze'),
  moveAction(4, 'toxicspikes'),
];

/** One sampled world: Clefable (Moonblast / Knock Off / Calm Mind / Moonlight) + bench. */
const WORLDS: SampledWorlds = [
  [
    {
      name: 'Clefable',
      species: 'Clefable',
      item: 'Leftovers',
      ability: 'Magic Guard',
      moves: ['Moonblast', 'Knock Off', 'Calm Mind', 'Moonlight'],
      evs: { hp: 252, def: 252, spd: 4 },
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      nature: 'Bold',
      gender: 'F',
      level: 100,
    },
    {
      name: 'Slowking',
      species: 'Slowking',
      item: 'Leftovers',
      ability: 'Regenerator',
      moves: ['Scald', 'Future Sight', 'Slack Off', 'Flamethrower'],
      evs: { hp: 252, def: 4, spd: 252 },
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      nature: 'Calm',
      gender: 'F',
      level: 100,
    },
  ],
];

function explain(policy: SimulatorSearchPolicy, oppBoosts: Record<string, number> = {}): SearchTrace {
  return policy.explain(observation(oppBoosts), ACTIONS);
}

function opponentChoices(trace: SearchTrace, actionId: string): string[] {
  return [...new Set(trace.branches.filter(b => b.actionId === actionId && b.valid).map(b => b.opponentChoice))].sort();
}

describe('setup-aware opponent replies (9D.1, night-audit mechanism)', () => {
  it('frozen incumbent default never models Calm Mind when two damaging replies exist', () => {
    const trace = explain(
      new SimulatorSearchPolicy(new Prng(7), {
        samples: 1,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    // Clefable's damaging replies are move 1 (Moonblast) and move 2 (Knock Off);
    // Calm Mind is move 3 in the sampled set.
    expect(opponentChoices(trace, 'move:1')).toEqual(['move 1', 'move 2']);
    expect(trace.branches.some(b => b.logLines.some(line => line.includes('Calm Mind')))).toBe(false);
  });

  it('opt-in challenger models the Calm Mind reply even alongside two damaging moves', () => {
    const trace = explain(
      new SetupAwareSimulatorSearchPolicy(new Prng(7), {
        samples: 1,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    expect(opponentChoices(trace, 'move:1')).toContain('move 3');
    const calmMindBranch = trace.branches.find(
      b => b.actionId === 'move:1' && b.opponentChoice === 'move 3' && b.valid,
    );
    expect(calmMindBranch).toBeDefined();
    expect(calmMindBranch!.logLines.some(line => line.includes('Calm Mind'))).toBe(true);
  });

  it('does not spend a reply slot on setup the opponent has already reached (+2)', () => {
    const trace = explain(
      new SetupAwareSimulatorSearchPolicy(new Prng(7), {
        samples: 1,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
      { spa: 2, spd: 2 },
    );
    expect(opponentChoices(trace, 'move:1')).not.toContain('move 3');
  });

  it('stays bounded: at most 4 responses per candidate per world', () => {
    const trace = explain(
      new SetupAwareSimulatorSearchPolicy(new Prng(7), {
        samples: 1,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    for (const row of trace.actions) {
      expect(row.totalBranches).toBeLessThanOrEqual(4);
    }
  });
});

describe('setup-aware leaf pricing', () => {
  it('prices a +1 spa boost above the incumbent 3/level: Calm Mind branch drops by the weight delta', () => {
    const challenger = explain(
      new SetupAwareSimulatorSearchPolicy(new Prng(7), {
        samples: 1,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    const incumbentWeight = explain(
      new SetupAwareSimulatorSearchPolicy(new Prng(7), {
        samples: 1,
        boostWeight: 3,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    const a = challenger.branches.find(b => b.actionId === 'move:2' && b.opponentChoice === 'move 3' && b.valid)!;
    const b = incumbentWeight.branches.find(
      br => br.actionId === 'move:2' && br.opponentChoice === 'move 3' && br.valid,
    )!;
    expect(a).toBeDefined();
    expect(b).toBeDefined();
    // Identical mechanics, only the boost weight differs: Calm Mind gives spa+1,
    // which the leaf counts once, so the score delta is exactly the weight delta.
    expect(b.score! - a.score!).toBeCloseTo(SETUP_BOOST_WEIGHT - 3, 6);
  });

  it('exposes headroom only below +2 on primary boosts', () => {
    expect(hasSetupHeadroom('calmmind', {})).toBe(true);
    expect(hasSetupHeadroom('calmmind', { spa: 1, spd: 1 })).toBe(true);
    expect(hasSetupHeadroom('calmmind', { spa: 2, spd: 2 })).toBe(false);
    expect(hasSetupHeadroom('swordsdance', { spa: 2 })).toBe(true);
    expect(hasSetupHeadroom('moonblast', {})).toBe(false);
    expect(hasSetupHeadroom('haze', {})).toBe(false);
  });
});

describe('frozen incumbent invariance', () => {
  it('default options and explicit setupAware:false produce identical traces and choice', () => {
    const base = explain(
      new SimulatorSearchPolicy(new Prng(11), {
        samples: 1,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    const explicit = explain(
      new SimulatorSearchPolicy(new Prng(11), {
        samples: 1,
        setupAware: false,
        sampleOpponentTeams: () => structuredClone(WORLDS),
      }),
    );
    expect(explicit.chosen.id).toBe(base.chosen.id);
    expect(explicit.actions.map(r => r.score)).toEqual(base.actions.map(r => r.score));
    expect(explicit.branches.map(b => [b.actionId, b.opponentChoice, b.valid, b.score])).toEqual(
      base.branches.map(b => [b.actionId, b.opponentChoice, b.valid, b.score]),
    );
  });

  it('keeps the registered incumbent id/version unchanged and gives the challenger its own', () => {
    expect(simulatorSearch.id).toBe('simulator-search');
    expect(simulatorSearch.version).toBe('1.0.0');
    expect(setupSimulatorSearch.id).toBe(SETUP_SEARCH_POLICY_ID);
    expect(setupSimulatorSearch.version).toBe(SETUP_SEARCH_VERSION);
    expect(SETUP_SEARCH_POLICY_ID).not.toBe(simulatorSearch.id);
    const challenger = setupSimulatorSearch.create(5);
    expect(challenger.id).toBe(SETUP_SEARCH_POLICY_ID);
    expect(challenger.version).toBe(SETUP_SEARCH_VERSION);
    const incumbent = simulatorSearch.create(5);
    expect(incumbent.id).toBe('simulator-search');
    expect(incumbent.version).toBe('1.0.0');
  });
});

describe('greedy setup opponent (evaluation harness)', () => {
  const fallbackStub: Policy = {
    id: 'stub-fallback',
    version: '0',
    choose: (_obs, legalActions) => legalActions[0]!,
  };

  function opponentObs(active: ObservedPokemon): Observation {
    return {
      battleId: 'setup-opponent-test',
      turn: 5,
      player: 'p2',
      format: 'gen9ou',
      requestType: 'move',
      self: { active: [active], bench: [], roster: [active] },
      opponent: { active: [toxapex()], revealed: [toxapex()] },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: [],
    };
  }

  const clefActions: LegalAction[] = [
    moveAction(1, 'moonblast'),
    moveAction(2, 'knockoff'),
    moveAction(3, 'moonlight'),
    moveAction(4, 'calmmind'),
  ];

  it('clicks Calm Mind on a healthy unboosted Clefable', async () => {
    const policy = new SetupOpponentPolicy(fallbackStub);
    const active = { ...clefable(), ident: 'p2: Clefable' };
    expect((await policy.choose(opponentObs(active), clefActions)).id).toBe('move:4');
  });

  it('stops setting up at +2 and delegates to the fallback policy', async () => {
    const policy = new SetupOpponentPolicy(fallbackStub);
    const active = clefable({ spa: 2, spd: 2 });
    expect((await policy.choose(opponentObs(active), clefActions)).id).toBe('move:1');
  });

  it('does not set up on a badly damaged active', async () => {
    const policy = new SetupOpponentPolicy(fallbackStub);
    const active = { ...clefable(), hpPercent: 25, hpText: '25/100' };
    expect((await policy.choose(opponentObs(active), clefActions)).id).toBe('move:1');
  });

  it('clicks Swords Dance when that is the legal setup move', async () => {
    const policy = new SetupOpponentPolicy(fallbackStub);
    const dragonite: ObservedPokemon = {
      ...clefable(),
      species: 'Dragonite',
      ident: 'p2: Dragonite',
      boosts: {},
    };
    const actions = [moveAction(1, 'outrage'), moveAction(2, 'swordsdance'), moveAction(3, 'roost')];
    expect((await policy.choose(opponentObs(dragonite), actions)).id).toBe('move:2');
  });

  it('delegates when no setup move is legal or the request is not a move request', async () => {
    const policy = new SetupOpponentPolicy(fallbackStub);
    const active = clefable();
    const noSetup = [moveAction(1, 'moonblast'), moveAction(2, 'knockoff')];
    expect((await policy.choose(opponentObs(active), noSetup)).id).toBe('move:1');
    const forced = { ...opponentObs(active), requestType: 'switch' as const };
    const switchAction: LegalAction = { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'x', targetIndex: 2 };
    expect((await policy.choose(forced, [switchAction])).id).toBe('switch:2');
  });
});
