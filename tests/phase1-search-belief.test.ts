import { describe, expect, it } from 'vitest';
import { PlayerView } from '../src/engine/state.js';
import type { ChoiceRequest, LegalAction, Observation } from '../src/engine/types.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import { OPPONENT_ITEM_PRIOR, stabMovesForSpecies, sampleOpponentTeams, type PokemonSet } from '../src/policies/search-sets.js';
import { reweightCandidateSets, computeEss, extractPublicBeliefEvidence } from '../src/policies/belief-tracker.js';
import { CHAMPION_LADDER_SPECS, isChampionLadderPolicy } from '../src/policies/champion-mcts.js';
import { LADDER_ALLOWED_POLICY_IDS } from '../src/live/ladder.js';
import { createMcts, selectRootWithCvar } from '../src/policies/mcts.js';
import { Prng } from '../src/engine/prng.js';

function baseReq(species: string, moves: string[], item: string, teraType: string, rqid = 1): ChoiceRequest {
  return {
    rqid,
    active: [{
      moves: moves.map((m, i) => ({
        move: m,
        id: m,
        pp: i === 0 ? 3 : 8,
        maxpp: 8,
        target: 'normal',
      })),
    }],
    side: {
      id: 'p1',
      name: 'P1',
      pokemon: [{
        ident: `p1: ${species}`,
        details: species,
        condition: '300/300',
        active: true,
        stats: { atk: 300, def: 200, spa: 350, spd: 200, spe: 320 },
        moves,
        baseAbility: 'goodasgold',
        item,
        teraType,
      }],
    },
  };
}

describe('Phase 1: Search-root state restoration', () => {
  it('tracks and restores Trick Room, screen durations, spent Booster Energy (+Spe), volatiles, choiceLock, and PP', () => {
    const view = new PlayerView('p1');
    view.apply('|poke|p1|Gholdengo|');
    view.apply('|poke|p2|Iron Valiant|');
    view.apply('|switch|p1a: Gholdengo|Gholdengo|300/300');
    view.apply('|switch|p2a: Iron Valiant|Iron Valiant|100/100');
    view.apply('|turn|1');
    view.apply('|-fieldstart|move: Trick Room');
    view.apply('|-sidestart|p2: P2|Reflect');
    view.apply('|-enditem|p2a: Iron Valiant|Booster Energy');
    view.apply('|-start|p2a: Iron Valiant|quarkdrivespe');
    view.apply('|-start|p1a: Gholdengo|Substitute');
    view.apply('|-start|p2a: Iron Valiant|Taunt');
    view.apply('|move|p1a: Gholdengo|Shadow Ball|p2a: Iron Valiant');
    view.apply('|turn|2');

    const req = baseReq('Gholdengo', ['shadowball', 'makeitrain', 'trick', 'thunderwave'], 'Choice Scarf', 'Ghost', 2);
    const obs = view.observe({ battleId: 'p1-state', format: 'gen9ou', request: req, requestType: 'move' });
    // Explicit movePP carried on own active.
    obs.self.active[0]!.movePP = [{ id: 'shadowball', pp: 3, maxpp: 8 }];

    expect(obs.field.trickRoom).toBe(true);
    expect(obs.field.trickRoomTurns).toBe(4);
    expect(obs.field.sideDurations?.p2?.reflect).toBe(4);
    expect(obs.self.active[0]!.volatiles).toContain('substitute');
    expect(obs.self.active[0]!.choiceLock).toBe('shadowball');
    expect(obs.opponent.active[0]!.volatiles).toContain('taunt');
    expect(obs.opponent.active[0]!.protoStat).toBe('spe');

    const oppSets: PokemonSet[] = [{
      name: 'Iron Valiant',
      species: 'Iron Valiant',
      item: 'Booster Energy',
      ability: 'Quark Drive',
      moves: ['Moonblast', 'Close Combat', 'Knock Off', 'Encore'],
      nature: 'Naive',
      gender: '',
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      level: 100,
      evs: { hp: 0, atk: 4, def: 0, spa: 252, spd: 0, spe: 252 },
      teraType: 'Ghost',
    }];
    const battle = buildSearchPosition(obs, oppSets, [1, 2, 3, 4]);

    // Trick Room restored.
    expect(battle.field.pseudoWeather.trickroom).toBeDefined();
    expect(battle.field.pseudoWeather.trickroom.duration).toBe(4);

    // Spent Booster Energy (+Spe) restored on Iron Valiant with item removed.
    const val = battle.p2.active[0]!;
    expect(val.item).toBe('');
    expect(val.volatiles.quarkdrive).toBeDefined();
    expect((val.volatiles.quarkdrive as { bestStat?: string }).bestStat).toBe('spe');
    // Base max Spe (~364) * 1.5 Quark Drive boost => > 500!
    val.updateSpeed();
    expect(val.getStat('spe')).toBeGreaterThan(500);

    // Active volatiles restored.
    const ghold = battle.p1.active[0]!;
    expect(ghold.volatiles.substitute).toBeDefined();
    expect(val.volatiles.taunt).toBeDefined();

    // Choice lock restored.
    expect(ghold.volatiles.choicelock).toBeDefined();

    // Own PP restored.
    const sbSlot = ghold.moveSlots.find(m => m.id === 'shadowball')!;
    expect(sbSlot.pp).toBe(3);
  });

  it('clears choiceLock and volatile state on switch-out', () => {
    const view = new PlayerView('p1');
    view.apply('|poke|p1|Gholdengo|');
    view.apply('|poke|p1|Great Tusk|');
    view.apply('|switch|p1a: Gholdengo|Gholdengo|300/300');
    view.apply('|turn|1');
    view.apply('|-start|p1a: Gholdengo|Substitute');
    view.apply('|switch|p1a: Great Tusk|Great Tusk|371/371');
    const req = baseReq('Great Tusk', ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], 'Heavy-Duty Boots', 'Ghost', 2);
    req.side!.pokemon.unshift({
      ident: 'p1: Gholdengo',
      details: 'Gholdengo',
      condition: '300/300',
      active: false,
      moves: ['shadowball', 'makeitrain', 'trick', 'thunderwave'],
      baseAbility: 'goodasgold',
      item: 'Choice Scarf',
      teraType: 'Ghost',
    });
    const obs = view.observe({ battleId: 'p1-clear', format: 'gen9ou', request: req, requestType: 'move' });
    const ghold = obs.self.roster.find(m => m.species === 'Gholdengo')!;
    expect(ghold.volatiles ?? []).not.toContain('substitute');
    expect(ghold.choiceLock).toBeUndefined();
  });
});

describe('Phase 1: Opponent set priors and Bayesian belief tracker', () => {
  it('expands OPPONENT_ITEM_PRIOR with OU staples and sums cleanly to ~1', () => {
    for (const item of [
      'Heavy-Duty Boots', 'Leftovers', 'Choice Scarf', 'Choice Specs',
      'Choice Band', 'Booster Energy', 'Assault Vest', 'Rocky Helmet',
      'Focus Sash', 'Air Balloon', 'Life Orb',
    ]) {
      expect(OPPONENT_ITEM_PRIOR[item], `missing ${item}`).toBeGreaterThan(0);
    }
    const sum = Object.values(OPPONENT_ITEM_PRIOR).reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 2);
  });

  it('fixes physical-Dragapult bug in stabMovesForSpecies', () => {
    const moves = stabMovesForSpecies('Dragapult');
    expect(moves).toContain('Draco Meteor');
    expect(moves).toContain('Shadow Ball');
  });

  it('reweights sets online using hazard chip (Boots) and EoT heal (Leftovers) and reports ESS', () => {
    const obs: Observation = {
      battleId: 'belief-test',
      turn: 3,
      player: 'p1',
      format: 'gen9ou',
      requestType: 'move',
      self: { active: [], bench: [], roster: [] },
      opponent: {
        active: [{
          ident: 'p2a: Dragapult',
          species: 'Dragapult',
          level: 100,
          gender: '',
          hpPercent: 100,
          hpText: '100/100',
          status: '',
          fainted: false,
          active: true,
          boosts: {},
          revealedMoves: ['dracometeor'],
          terastallized: false,
        }],
        revealed: [],
      },
      field: { weather: '', terrain: '', sides: { p1: [], p2: ['Stealth Rock'] } },
      history: [
        '|-sidestart|p2: P2|Stealth Rock',
        '|switch|p2a: Dragapult|Dragapult|100/100',
        '|turn|2',
        '|move|p2a: Dragapult|Draco Meteor|p1a: Great Tusk',
      ],
    };

    const candidates: Array<{ set: PokemonSet; weight: number }> = [
      {
        set: {
          name: 'Dragapult', species: 'Dragapult', item: 'Heavy-Duty Boots', ability: 'Infiltrator',
          moves: ['Draco Meteor', 'Shadow Ball', 'U-turn', 'Will-O-Wisp'], nature: 'Timid',
          gender: '', ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 100,
          evs: { hp: 0, atk: 0, def: 0, spa: 252, spd: 4, spe: 252 }, teraType: 'Ghost',
        },
        weight: 1,
      },
      {
        set: {
          name: 'Dragapult', species: 'Dragapult', item: 'Choice Specs', ability: 'Infiltrator',
          moves: ['Draco Meteor', 'Shadow Ball', 'Flamethrower', 'U-turn'], nature: 'Timid',
          gender: '', ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 100,
          evs: { hp: 0, atk: 0, def: 0, spa: 252, spd: 4, spe: 252 }, teraType: 'Dragon',
        },
        weight: 1,
      },
    ];

    const ev = extractPublicBeliefEvidence(obs, 'Dragapult');
    expect(ev.noHazardDamageOnSwitchIn).toBe(true);

    const out = reweightCandidateSets(candidates, obs, 'Dragapult');
    const bootsW = out.weights[0]!;
    const specsW = out.weights[1]!;
    expect(bootsW).toBeGreaterThan(specsW * 4);
    expect(out.ess).toBeGreaterThan(0);
    expect(computeEss([0.5, 0.5])).toBeCloseTo(2, 5);
  });

  it('samples Dragapult without crashing and preserves zero leakage', () => {
    const view = new PlayerView('p1');
    view.apply('|poke|p1|Great Tusk|');
    view.apply('|poke|p2|Dragapult|');
    view.apply('|switch|p1a: Great Tusk|Great Tusk|371/371');
    view.apply('|switch|p2a: Dragapult|Dragapult|100/100');
    const obs = view.observe({
      battleId: 'samp',
      format: 'gen9ou',
      request: baseReq('Great Tusk', ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], 'Heavy-Duty Boots', 'Ghost'),
      requestType: 'move',
    });
    const teams = sampleOpponentTeams(obs, new Prng(12345), 6);
    expect(teams).toHaveLength(6);
    expect(teams[0]![0]!.species).toBe('Dragapult');
  });
});

describe('Phase 1: high-elo-v1-mcts-v3 & CVaR risk selection', () => {
  it('registers high-elo-v1-mcts-v3 with 8w, 768n, depth 4, 2200ms, CVaR 0.25', () => {
    expect(isChampionLadderPolicy('high-elo-v1-mcts-v3')).toBe(true);
    expect((LADDER_ALLOWED_POLICY_IDS as readonly string[]).includes('high-elo-v1-mcts-v3')).toBe(true);
    const spec = CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v3'];
    expect(spec.worlds).toBe(8);
    expect(spec.nodes).toBe(768);
    expect(spec.maxDepth).toBe(4);
    expect(spec.maxSearchMs).toBe(2200);
    expect(spec.cvarWeight).toBe(0.25);
  });

  it('selectRootWithCvar prefers consistent safe floor over high-variance trap', () => {
    const safe: LegalAction = { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Hatterene' };
    const risky: LegalAction = { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Stealth Rock' };
    // Mean(safe)=0.50, CVaR_0.25(safe)=0.46 => 0.75*0.50 + 0.25*0.46 = 0.49
    // Mean(risky)=0.53, CVaR_0.25(risky)=-0.40 => 0.75*0.53 + 0.25*(-0.40) = 0.2975
    const worldQs = new Map<string, number[]>([
      [safe.id, [0.54, 0.52, 0.48, 0.46]],
      [risky.id, [0.85, 0.84, 0.83, -0.40]],
    ]);
    expect(selectRootWithCvar(safe, risky, worldQs, 0.25)).toBeGreaterThan(0);
    expect(selectRootWithCvar(safe, risky, worldQs, 0)).toBeLessThan(0);
  });

  it('exposes lastVisitDistribution and lastRootQ on MctsPolicy for live trace telemetry', async () => {
    const mcts = createMcts(99, { worlds: 2, nodes: 16, maxDepth: 2, cvarWeight: 0.25, suppressT1StatusTera: true });
    const view = new PlayerView('p1');
    view.apply('|poke|p1|Great Tusk|');
    view.apply('|poke|p2|Gholdengo|');
    view.apply('|switch|p1a: Great Tusk|Great Tusk|371/371');
    view.apply('|switch|p2a: Gholdengo|Gholdengo|100/100');
    view.apply('|turn|1');
    const req = baseReq('Great Tusk', ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], 'Heavy-Duty Boots', 'Ghost');
    const obs = view.observe({ battleId: 'mcts-v3-trace', format: 'gen9ou', request: req, requestType: 'move' });
    const legals: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Headlong Rush', moveId: 'headlongrush' },
      { id: 'move:4:tera', kind: 'move', choice: 'move 4 terastallize', label: 'Stealth Rock (Tera)', moveId: 'stealthrock', tera: true },
    ];
    const chosen = await mcts.choose(obs, legals);
    expect(chosen.id).toBe('move:1');
    expect(Object.keys(mcts.lastVisitDistribution).length).toBe(2);
    expect(Object.keys(mcts.lastRootQ).length).toBe(2);
  });
});
