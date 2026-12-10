import { describe, expect, it } from 'vitest';
import { estimateMoveDamage, typeMultiplier } from '../src/policies/damage.js';
import type { FieldObservation, ObservedPokemon } from '../src/engine/types.js';

const mon = (species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident: `p1: ${species}`,
  species,
  level: 100,
  gender: '',
  hpPercent: 100,
  hpText: '100/100',
  status: '',
  fainted: false,
  active: true,
  boosts: {},
  revealedMoves: [],
  terastallized: false,
  ...overrides,
});

const field: FieldObservation = { weather: '', terrain: '', sides: { p1: [], p2: [] } };

describe('typeMultiplier', () => {
  it('handles super effective, resisted, neutral and immune matchups', () => {
    expect(typeMultiplier('Ice', ['Dragon', 'Flying'])).toBe(4);
    expect(typeMultiplier('Ice', ['Water'])).toBe(0.5);
    expect(typeMultiplier('Ice', ['Normal'])).toBe(1);
    expect(typeMultiplier('Ground', ['Flying'])).toBe(0);
    expect(typeMultiplier('Normal', ['Ghost'])).toBe(0);
  });
});

describe('estimateMoveDamage', () => {
  it('is deterministic for identical inputs', () => {
    const params = {
      attacker: mon('Weavile'),
      defender: mon('Dragonite'),
      moveId: 'icebeam',
      field,
    };
    expect(estimateMoveDamage(params)).toEqual(estimateMoveDamage(params));
  });

  it('estimates more damage on a weaker matchup than a stronger one', () => {
    const attacker = mon('Weavile');
    const vsQuadWeak = estimateMoveDamage({ attacker, defender: mon('Dragonite'), moveId: 'icebeam', field });
    const vsResist = estimateMoveDamage({ attacker, defender: mon('Toxapex'), moveId: 'icebeam', field });
    const vsImmune = estimateMoveDamage({ attacker, defender: mon('Corviknight'), moveId: 'earthquake', field });

    expect(vsQuadWeak.percent).toBeGreaterThan(vsResist.percent);
    expect(vsImmune.percent).toBe(0);
    expect(vsImmune.koProb).toBe(0);
  });

  it('raises KO probability as the defender gets weaker', () => {
    const attacker = mon('Weavile');
    const healthy = estimateMoveDamage({ attacker, defender: mon('Blissey'), moveId: 'icebeam', field });
    const nearlyDead = estimateMoveDamage({
      attacker,
      defender: mon('Blissey', { hpPercent: 5, hpText: '36/714' }),
      moveId: 'icebeam',
      field,
    });

    expect(healthy.koProb).toBeLessThan(1);
    expect(nearlyDead.koProb).toBeGreaterThan(healthy.koProb);
    expect(nearlyDead.koProb).toBe(1);
  });

  it('counts Terastallization STAB when the tera type matches the move', () => {
    const attacker = mon('Great Tusk', { teraType: 'Ice' });
    const plain = estimateMoveDamage({ attacker, defender: mon('Dragonite'), moveId: 'icebeam', field });
    const tera = estimateMoveDamage({ attacker, defender: mon('Dragonite'), moveId: 'icebeam', field, tera: true });

    expect(tera.percent).toBeGreaterThan(plain.percent);
  });

  it('does nothing for status moves', () => {
    const result = estimateMoveDamage({ attacker: mon('Clefable'), defender: mon('Dragonite'), moveId: 'calmmind', field });
    expect(result.percent).toBe(0);
    expect(result.koProb).toBe(0);
  });
});
