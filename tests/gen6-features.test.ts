import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { GEN6_PAD_ID, GEN6_UNK_ID, getGen6Vocab, lookupId } from '../src/policies/gen6-vocab.js';
import {
  GEN6_ACTION_FLOAT_DIM,
  GEN6_ACTION_ID_DIM,
  GEN6_ENTITY_COUNT,
  GEN6_ENTITY_FLOAT_DIM,
  GEN6_ENTITY_ID_DIM,
  GEN6_GLOBAL_FLOAT_DIM,
  encodeGen6Observation,
} from '../src/policies/gen6-features.js';

function mon(species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon {
  return {
    ident: `p1a: ${species}`,
    species,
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

describe('Gen6 discrete vocab and encoder invariants', () => {
  it('builds deterministic Dex-ordered vocab with PAD=0 and UNK=1', () => {
    const v1 = getGen6Vocab();
    const v2 = getGen6Vocab();
    expect(v1.hash).toBe(v2.hash);
    expect(GEN6_PAD_ID).toBe(0);
    expect(GEN6_UNK_ID).toBe(1);
    expect(lookupId(v1.species, 'Dragapult')).toBeGreaterThan(1);
    expect(lookupId(v1.moves, 'Draco Meteor')).toBeGreaterThan(1);
    expect(lookupId(v1.items, 'Choice Specs')).toBeGreaterThan(1);
    expect(lookupId(v1.abilities, 'Infiltrator')).toBeGreaterThan(1);
    expect(lookupId(v1.teraTypes, 'Fairy')).toBeGreaterThan(1);
    expect(lookupId(v1.items, undefined)).toBe(GEN6_UNK_ID);
  });

  it('produces bit-identical tensors when hidden opponent fields mutate (zero leakage)', () => {
    const makeObs = (secret: Partial<ObservedPokemon>): Observation => {
      const own = mon('Great Tusk', {
        active: true, requestSlot: 1, moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'],
        item: 'Heavy-Duty Boots', ability: 'Protosynthesis', teraType: 'Ghost',
        stats: { atk: 361, def: 298, spa: 127, spd: 142, spe: 299 },
      });
      const bench = mon('Hatterene', {
        requestSlot: 2, moves: ['psyshock', 'drainingkiss', 'nuzzle', 'psychicnoise'],
        item: 'Assault Vest', ability: 'Magic Bounce', teraType: 'Flying',
      });
      const opp = mon('Dragapult', { ident: 'p2a: Dragapult', active: true, revealedMoves: [], ...secret });
      return {
        battleId: 'leak-test', turn: 1, player: 'p1', format: 'gen9ou', requestType: 'move',
        self: { active: [own], bench: [bench], roster: [own, bench] },
        opponent: { active: [opp], revealed: [opp] },
        field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
        history: [],
      };
    };
    const legals: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Headlong Rush', moveId: 'headlongrush' },
      { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Hatterene', targetIndex: 2 },
    ];
    const clean = encodeGen6Observation(makeObs({}), legals, { rating: 1850 });
    const poisoned = encodeGen6Observation(
      makeObs({
        moves: ['dracometeor', 'shadowball', 'uturn', 'flamethrower'],
        item: 'Choice Specs',
        ability: 'Infiltrator',
        teraType: 'Dragon',
        stats: { atk: 276, def: 186, spa: 328, spd: 186, spe: 383 },
      }),
      legals,
      { rating: 1850 },
    );
    expect(Array.from(poisoned.entityIds)).toEqual(Array.from(clean.entityIds));
    expect(Array.from(poisoned.entityFloats)).toEqual(Array.from(clean.entityFloats));
    expect(Array.from(poisoned.globalFloats)).toEqual(Array.from(clean.globalFloats));
    expect(Array.from(poisoned.actionIds)).toEqual(Array.from(clean.actionIds));
    expect(Array.from(poisoned.actionFloats)).toEqual(Array.from(clean.actionFloats));
  });

  it('sets truthful knownMask, real trickRoom, target_tera_type_id, and switch 0x immunities', () => {
    const v = getGen6Vocab();
    const own = mon('Great Tusk', {
      active: true, requestSlot: 1, moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'],
      item: 'Heavy-Duty Boots', ability: 'Protosynthesis', teraType: 'Ghost',
    });
    const hatt = mon('Hatterene', {
      requestSlot: 2, moves: ['psyshock', 'drainingkiss', 'nuzzle', 'psychicnoise'],
      item: 'Assault Vest', ability: 'Magic Bounce', teraType: 'Flying',
    });
    const opp = mon('Dragapult', {
      ident: 'p2a: Dragapult', active: true, terastallized: true, teraType: 'Fairy',
    });
    const obs: Observation = {
      battleId: 'feat-test', turn: 3, player: 'p1', format: 'gen9ou', requestType: 'move',
      self: { active: [own], bench: [hatt], roster: [own, hatt] },
      opponent: { active: [opp], revealed: [opp] },
      field: { weather: '', terrain: '', trickRoom: true, trickRoomTurns: 4, sides: { p1: ['Stealth Rock'], p2: [] } },
      history: [],
    };
    const legals: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Headlong Rush', moveId: 'headlongrush' },
      { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Hatterene', targetIndex: 2 },
    ];
    const enc = encodeGen6Observation(obs, legals, { rating: 1850 });

    expect(enc.entityIds.length).toBe(GEN6_ENTITY_COUNT * GEN6_ENTITY_ID_DIM);
    expect(enc.entityFloats.length).toBe(GEN6_ENTITY_COUNT * GEN6_ENTITY_FLOAT_DIM);
    expect(enc.globalFloats.length).toBe(GEN6_GLOBAL_FLOAT_DIM);
    expect(enc.actionIds.length).toBe(2 * GEN6_ACTION_ID_DIM);
    expect(enc.actionFloats.length).toBe(2 * GEN6_ACTION_FLOAT_DIM);

    // Truthful knownMask: own slot 0 == 1.0, opp slot 6 < 1.0 (only tera revealed).
    expect(enc.entityFloats[0 * GEN6_ENTITY_FLOAT_DIM + 6]).toBe(1);
    expect(enc.entityFloats[6 * GEN6_ENTITY_FLOAT_DIM + 6]).toBeLessThan(0.5);

    // Real trickRoom + ratingBand.
    expect(enc.globalFloats[11]).toBe(1);
    expect(enc.globalFloats[12]).toBeCloseTo(0.8, 5);
    expect(enc.globalFloats[31]).toBeCloseTo(0.7, 5); // (1850-1500)/500

    // target_tera_type_id on move action matches Fairy.
    expect(enc.actionIds[0 * GEN6_ACTION_ID_DIM + 2]).toBe(lookupId(v.teraTypes, 'Fairy'));

    // Switch to Hatterene (Psychic/Fairy) vs terastallized Fairy Dragapult preserves AV flag & finite hazards.
    expect(enc.actionFloats[1 * GEN6_ACTION_FLOAT_DIM + 49]).toBe(1); // hasAssaultVest
    expect(enc.actionFloats[1 * GEN6_ACTION_FLOAT_DIM + 47]).toBeCloseTo(0.125, 4); // SR chip

    // Check explicit 0x immunity against non-Tera Dragapult (Dragon type).
    const oppDragon = mon('Dragapult', { ident: 'p2a: Dragapult', active: true });
    const enc2 = encodeGen6Observation({ ...obs, opponent: { active: [oppDragon], revealed: [oppDragon] } }, legals);
    expect(enc2.actionFloats[1 * GEN6_ACTION_FLOAT_DIM + 54]).toBe(1); // hasImmunityToOpp (Fairy immune to Dragon!)
    expect(enc2.actionFloats[1 * GEN6_ACTION_FLOAT_DIM + 52]).toBe(-1); // minDefEff = 0x scaled to -1
  });

  it('keeps action encodings permutation-consistent when legal action order is reversed', () => {
    const own = mon('Great Tusk', { active: true, requestSlot: 1, moves: ['headlongrush', 'icespinner'], item: 'Heavy-Duty Boots' });
    const bench = mon('Gholdengo', { requestSlot: 2, moves: ['shadowball', 'makeitrain'], item: 'Choice Scarf' });
    const opp = mon('Gholdengo', { ident: 'p2a: Gholdengo', active: true });
    const obs: Observation = {
      battleId: 'perm', turn: 2, player: 'p1', format: 'gen9ou', requestType: 'move',
      self: { active: [own], bench: [bench], roster: [own, bench] },
      opponent: { active: [opp], revealed: [opp] },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: [],
    };
    const a: LegalAction = { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Headlong Rush', moveId: 'headlongrush' };
    const b: LegalAction = { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Gholdengo', targetIndex: 2 };
    const e1 = encodeGen6Observation(obs, [a, b]);
    const e2 = encodeGen6Observation(obs, [b, a]);

    expect(Array.from(e1.actionIds.slice(0, GEN6_ACTION_ID_DIM))).toEqual(
      Array.from(e2.actionIds.slice(GEN6_ACTION_ID_DIM, 2 * GEN6_ACTION_ID_DIM)),
    );
    expect(Array.from(e1.actionFloats.slice(0, GEN6_ACTION_FLOAT_DIM))).toEqual(
      Array.from(e2.actionFloats.slice(GEN6_ACTION_FLOAT_DIM, 2 * GEN6_ACTION_FLOAT_DIM)),
    );
  });
});
