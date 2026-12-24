import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { createMcts, type SimulationAdapter } from '../src/policies/mcts.js';
import { tacticalPositionValue, tacticalPositionValueV2 } from '../src/policies/tactical-leaf.js';
import { CHAMPION_LADDER_SPECS, isChampionLadderPolicy } from '../src/policies/champion-mcts.js';

function mon(overrides: Partial<ObservedPokemon> & { species: string }): ObservedPokemon {
  return {
    ident: `p1a: ${overrides.species}`,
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
    ...overrides,
  };
}

function baseObs(overrides: Partial<Observation> = {}): Observation {
  const selfAct = mon({
    species: 'Great Tusk',
    active: true,
    moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'],
    item: 'Heavy-Duty Boots',
  });
  const oppAct = mon({
    ident: 'p2a: Kingambit',
    species: 'Kingambit',
    active: true,
  });
  return {
    battleId: 'test',
    turn: 5,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [selfAct], bench: [], roster: [selfAct] },
    opponent: { active: [oppAct], revealed: [oppAct] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
    ...overrides,
  };
}

describe('tacticalPositionValueV2', () => {
  it('penalizes +2 opponent setup super-linearly vs +1', () => {
    const o0 = baseObs({
      opponent: { active: [mon({ ident: 'p2a: Kingambit', species: 'Kingambit', active: true, boosts: {} })], revealed: [mon({ ident: 'p2a: Kingambit', species: 'Kingambit', active: true, boosts: {} })] },
    });
    const o1 = baseObs({
      opponent: { active: [mon({ ident: 'p2a: Kingambit', species: 'Kingambit', active: true, boosts: { atk: 1 } })], revealed: [mon({ ident: 'p2a: Kingambit', species: 'Kingambit', active: true, boosts: { atk: 1 } })] },
    });
    const o2 = baseObs({
      opponent: { active: [mon({ ident: 'p2a: Kingambit', species: 'Kingambit', active: true, boosts: { atk: 2 } })], revealed: [mon({ ident: 'p2a: Kingambit', species: 'Kingambit', active: true, boosts: { atk: 2 } })] },
    });

    const v0 = tacticalPositionValueV2(o0);
    const v1 = tacticalPositionValueV2(o1);
    const v2 = tacticalPositionValueV2(o2);
    expect(v1).toBeLessThan(v0);
    expect(v2).toBeLessThan(v1);
    // Super-linear: drop from +1 to +2 is strictly steeper than 0 to +1.
    expect(v1 - v2).toBeGreaterThan(v0 - v1);
    // Frozen v1 remains strictly different / untouched.
    expect(typeof tacticalPositionValue(o2)).toBe('number');
  });

  it('suppresses self offensive boost bonus against Unaware Dondozo', () => {
    const selfBoosted = mon({
      species: 'Dragonite',
      active: true,
      boosts: { atk: 2 },
      moves: ['earthquake', 'extremespeed', 'dragondance', 'roost'],
    });
    const dondozo = mon({ ident: 'p2a: Dondozo', species: 'Dondozo', active: true });
    const selfClean = { ...selfBoosted, boosts: {} };
    const vBoosted = tacticalPositionValueV2(baseObs({
      self: { active: [selfBoosted], bench: [], roster: [selfBoosted] },
      opponent: { active: [dondozo], revealed: [dondozo] },
    }));
    const vClean = tacticalPositionValueV2(baseObs({
      self: { active: [selfClean], bench: [], roster: [selfClean] },
      opponent: { active: [dondozo], revealed: [dondozo] },
    }));
    // Against Unaware Dondozo, +2 Atk should give zero extra boost score.
    expect(Math.abs(vBoosted - vClean)).toBeLessThan(1e-6);
  });
});

describe('MctsPolicy Phase 1 opt-in upgrades', () => {
  it('respects maxSearchMs while completing at least 1 sim per world', () => {
    const fakeState = { step: 0 };
    const selfLegal: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'A', moveId: 'earthquake' },
      { id: 'move:2', kind: 'move', choice: 'move 2', label: 'B', moveId: 'icespinner' },
    ];
    const oppLegal: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'X', moveId: 'bodypress' },
    ];
    const obs = baseObs();
    const adapter: SimulationAdapter<typeof fakeState> = {
      createBranch: () => ({ step: 0 }),
      legalActions: () => selfLegal,
      opponentActions: () => oppLegal,
      decisionKind: () => 'simultaneous',
      step: s => ({ step: s.step + 1 }),
      terminalValue: s => (s.step >= 3 ? 0.2 : null),
      evaluateState: () => {
        const end = performance.now() + 8;
        while (performance.now() < end) {
          // tiny deterministic work
        }
        return 0.1;
      },
      observation: () => obs,
    };

    const mcts = createMcts(42, {
      worlds: 2,
      nodes: 100,
      maxDepth: 3,
      maxSearchMs: 15,
      adapter,
    });
    const chosen = mcts.choose(obs, selfLegal);
    expect(chosen).toBeDefined();
    expect(mcts.lastSource).toBe('mcts');
    expect(mcts.lastSimulations).toBeGreaterThanOrEqual(2);
    expect(mcts.lastSimulations).toBeLessThan(100);
  });

  it('smartLeadAndSwitch avoids leading Great Tusk into Ribombee/Ogerpon-Wellspring', async () => {
    const tusk = mon({ species: 'Great Tusk', requestSlot: 1, moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], item: 'Heavy-Duty Boots' });
    const ghold = mon({ species: 'Gholdengo', requestSlot: 2, moves: ['makeitrain', 'shadowball', 'trick', 'thunderwave'], item: 'Choice Scarf' });
    const samu = mon({ species: 'Samurott-Hisui', requestSlot: 3, moves: ['ceaselessedge', 'knockoff', 'flipturn', 'suckerpunch'], item: 'Assault Vest' });
    const opp = [
      mon({ ident: 'p2: Ribombee', species: 'Ribombee' }),
      mon({ ident: 'p2: Ogerpon-Wellspring', species: 'Ogerpon-Wellspring' }),
      mon({ ident: 'p2: Samurott-Hisui', species: 'Samurott-Hisui' }),
    ];
    const obs = baseObs({
      turn: 0,
      requestType: 'team',
      self: { active: [], bench: [tusk, ghold, samu], roster: [tusk, ghold, samu] },
      opponent: { active: [], revealed: opp },
    });
    const legal: LegalAction[] = [
      { id: 'team:1', kind: 'team', choice: 'team 123', label: 'Great Tusk', targetIndex: 1 },
      { id: 'team:2', kind: 'team', choice: 'team 213', label: 'Gholdengo', targetIndex: 2 },
      { id: 'team:3', kind: 'team', choice: 'team 312', label: 'Samurott-Hisui', targetIndex: 3 },
    ];
    const mcts = createMcts(7, { smartLeadAndSwitch: true });
    const chosen = await mcts.choose(obs, legal);
    expect(chosen.id).not.toBe('team:1');
  });

  it('smartLeadAndSwitch preserves Multiscale Dragon Dance Dragonite off Turn 0 lead', async () => {
    const dnite = mon({ species: 'Dragonite', requestSlot: 1, ability: 'Multiscale', moves: ['dragondance', 'extremespeed', 'earthquake', 'roost'], item: 'Heavy-Duty Boots' });
    const tusk = mon({ species: 'Great Tusk', requestSlot: 2, moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], item: 'Heavy-Duty Boots' });
    const opp = [
      mon({ ident: 'p2: Great Tusk', species: 'Great Tusk' }),
      mon({ ident: 'p2: Gholdengo', species: 'Gholdengo' }),
    ];
    const obs = baseObs({
      turn: 0,
      requestType: 'team',
      self: { active: [], bench: [dnite, tusk], roster: [dnite, tusk] },
      opponent: { active: [], revealed: opp },
    });
    const legal: LegalAction[] = [
      { id: 'team:1', kind: 'team', choice: 'team 12', label: 'Dragonite', targetIndex: 1 },
      { id: 'team:2', kind: 'team', choice: 'team 21', label: 'Great Tusk', targetIndex: 2 },
    ];
    const mcts = createMcts(11, { smartLeadAndSwitch: true });
    const chosen = await mcts.choose(obs, legal);
    expect(chosen.id).toBe('team:2');
  });

  it('registers high-elo-v1-mcts-v2 champion spec without altering high-elo-v1-mcts128', () => {
    expect(isChampionLadderPolicy('high-elo-v1-mcts128')).toBe(true);
    expect(isChampionLadderPolicy('high-elo-v1-mcts-v2')).toBe(true);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts128'].worlds).toBe(4);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts128'].nodes).toBe(128);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts128'].neuralValueWeight).toBe(1.0);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].worlds).toBe(4);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].nodes).toBe(384);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].maxDepth).toBe(4);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].neuralValueWeight).toBe(1.0);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].opponentSetupPrior).toBe(true);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].smartLeadAndSwitch).toBe(true);
  });
});
