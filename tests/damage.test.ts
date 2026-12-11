import { describe, expect, it } from 'vitest';
import {
  estimatedMaxHp,
  estimateMoveDamage,
  remainingHpEstimate,
  typeMultiplier,
} from '../src/policies/damage.js';
import { policyVersion } from '../src/policies/index.js';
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

describe('public HP percentages vs exact own HP', () => {
  it('estimates an opponent max HP of 400 for Corviknight (base 98, invested), so 100 damage is 25%', () => {
    const opponent = mon('Corviknight', { hpPercent: 50, hpText: '50/100' });

    expect(estimatedMaxHp(opponent)).toBe(400);
    expect(remainingHpEstimate(opponent)).toBe(200);
    expect(remainingHpEstimate(opponent) - 100).toBe(100);
    expect((100 / estimatedMaxHp(opponent)) * 100).toBe(25);
  });

  it('uses exact stats HP when the request provides it (own side)', () => {
    const own = mon('Corviknight', {
      hpPercent: 50,
      hpText: '200/400',
      stats: { hp: 400, atk: 100, def: 100, spa: 100, spd: 100, spe: 100 },
    });

    expect(estimatedMaxHp(own)).toBe(400);
    expect(remainingHpEstimate(own)).toBe(200);
  });

  it('does not treat the percentage denominator 100 as an opponent max HP', () => {
    const attacker = mon('Weavile');
    const byPercent = estimateMoveDamage({
      attacker,
      defender: mon('Dragonite', { hpPercent: 50, hpText: '50/100' }),
      moveId: 'icebeam',
      field,
    });
    const byExactText = estimateMoveDamage({
      attacker,
      defender: mon('Dragonite', { hpPercent: 50, hpText: '161/323' }),
      moveId: 'icebeam',
      field,
    });

    // Dragonite estimated max (invested) is 386 if invested, and the public
    // denominator must not change the estimate at all.
    expect(byPercent.percent).toBe(byExactText.percent);
    expect(byPercent.percent).toBeLessThan(100);
  });
});

describe('Tera STAB against pinned Showdown fixture ratios', () => {
  // Defender with exact stats so only the STAB multiplier varies.
  const defender = mon('Blissey', {
    stats: { hp: 651, atk: 50, def: 50, spa: 50, spd: 255, spe: 50 },
  });
  const attacker = (species: string, teraType: string, overrides: Partial<ObservedPokemon> = {}) =>
    mon(species, {
      teraType,
      stats: { hp: 300, atk: 200, def: 200, spa: 300, spd: 200, spe: 200 },
      ...overrides,
    });

  it('matching original and Tera type gets 2x STAB on the activation turn', () => {
    const plain = estimateMoveDamage({ attacker: attacker('Pikachu', 'Electric'), defender, moveId: 'thunderbolt', field });
    const tera = estimateMoveDamage({ attacker: attacker('Pikachu', 'Electric'), defender, moveId: 'thunderbolt', field, tera: true });

    expect(plain.percent).toBeGreaterThan(0);
    expect(tera.percent / plain.percent).toBeCloseTo(2 / 1.5, 6);
  });

  it('matching original and Tera type keeps 2x STAB on a subsequent turn', () => {
    const plain = estimateMoveDamage({ attacker: attacker('Pikachu', 'Electric'), defender, moveId: 'thunderbolt', field });
    const subsequent = estimateMoveDamage({
      attacker: attacker('Pikachu', 'Electric', { terastallized: true }),
      defender,
      moveId: 'thunderbolt',
      field,
    });

    expect(subsequent.percent / plain.percent).toBeCloseTo(2 / 1.5, 6);
  });

  it('newly acquired Tera type gets 1.5x STAB on activation and subsequent turns', () => {
    const plain = estimateMoveDamage({ attacker: attacker('Greninja', 'Fire'), defender, moveId: 'flamethrower', field });
    const activation = estimateMoveDamage({ attacker: attacker('Greninja', 'Fire'), defender, moveId: 'flamethrower', field, tera: true });
    const subsequent = estimateMoveDamage({
      attacker: attacker('Greninja', 'Fire', { terastallized: true }),
      defender,
      moveId: 'flamethrower',
      field,
    });

    expect(plain.percent).toBeGreaterThan(0);
    expect(activation.percent / plain.percent).toBeCloseTo(1.5, 6);
    expect(subsequent.percent / plain.percent).toBeCloseTo(1.5, 6);
  });

  it('retained original STAB still applies after Terastallization to a different type', () => {
    const plain = estimateMoveDamage({ attacker: attacker('Greninja', 'Fire'), defender, moveId: 'hydropump', field });
    const activation = estimateMoveDamage({ attacker: attacker('Greninja', 'Fire'), defender, moveId: 'hydropump', field, tera: true });
    const subsequent = estimateMoveDamage({
      attacker: attacker('Greninja', 'Fire', { terastallized: true }),
      defender,
      moveId: 'hydropump',
      field,
    });

    expect(activation.percent).toBeCloseTo(plain.percent, 6);
    expect(subsequent.percent).toBeCloseTo(plain.percent, 6);
  });

  it('bumped the versions of policies whose evaluator changed', () => {
    expect(policyVersion('greedy-damage')).toBe('1.2.0');
    expect(policyVersion('positional-heuristic')).toBe('1.2.0');
    expect(policyVersion('search-oneturn')).toBe('1.2.0');
    expect(policyVersion('random-legal')).toBe('1.0.0');
  });

  it('treats a private exact denominator of 100 as a real maximum, unlike a public percentage', () => {
    const exact100 = mon('Corviknight', { hpPercent: 50, hpText: '50/100', hp: 50, maxHp: 100 });
    const pub = mon('Corviknight', { hpPercent: 50, hpText: '50/100' });

    expect(estimatedMaxHp(exact100)).toBe(100);
    expect(remainingHpEstimate(exact100)).toBe(50);
    expect(estimatedMaxHp(pub)).toBe(400);
    expect(remainingHpEstimate(pub)).toBe(200);
  });

  it('retains exact maximum HP for a fainted own Pokemon with zero current HP', () => {
    const fainted = mon('Corviknight', { hpPercent: 0, hpText: '0 fnt', hp: 0, maxHp: 337 });

    expect(estimatedMaxHp(fainted)).toBe(337);
    expect(remainingHpEstimate(fainted)).toBe(0);
  });
});
