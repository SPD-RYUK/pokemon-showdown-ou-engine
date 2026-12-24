import { describe, expect, it } from 'vitest';
import { parseUsage } from '../src/data/usage.js';
import { inferSets } from '../src/data/set-inference.js';

// Representative excerpt of a real Smogon chaos file
// (smogon.com/stats/<month>/chaos/gen9ou-1825.json): capitalized per-species
// fields, lower-case id keys inside each weighted-count map, sentinel
// `nothing` in Items and `""` in Moves for empty slots.
const CHAOS = {
  info: {
    metagame: 'gen9ou',
    cutoff: 1825.0,
    'cutoff deviation': 0,
    'team type': null,
    'number of battles': 1086636,
  },
  data: {
    'Great Tusk': {
      'Raw count': 619002,
      'Viability Ceiling': [34983, 91, 81, 63],
      Abilities: { protosynthesis: 3369.0175009901504 },
      Items: {
        heavydutyboots: 600,
        boosterenergy: 200,
        leftovers: 200,
        nothing: 1000,
      },
      Spreads: {
        'Jolly:0/252/0/0/4/252': 500,
        'Jolly:252/4/0/0/0/252': 300,
        'Impish:252/0/252/0/0/4': 200,
        'Adamant:0/252/4/0/0/252': 0,
      },
      Moves: {
        earthquake: 400,
        icespinner: 300,
        rapidspin: 200,
        stealthrock: 100,
        knockoff: 0,
        '': 1000,
      },
      'Tera Types': { ground: 50, steel: 30, water: 20 },
      Happiness: { '255': 3369.0175, '0': 0 },
      Teammates: { Clefable: 113.6, Dragapult: 689.9 },
      'Checks and Counters': { Corviknight: [57.24, 0.664, 0.062] },
      usage: 0.3026791,
    },
    Kingambit: {
      'Raw count': 467656,
      Abilities: { supremeoverlord: 80, defiant: 15, pressure: 5 },
      Items: { leftovers: 750, blackglasses: 250 },
      Spreads: {
        'Adamant:0/252/4/0/0/252': 75,
        'Adamant:252/252/0/0/4/0': 25,
      },
      Moves: { suckerpunch: 400, kowtowcleave: 300, swordsdance: 200, ironhead: 100 },
      'Tera Types': { ghost: 60, dark: 40 },
    },
    'Ogerpon-Wellspring': {
      'Raw count': 120000,
      Abilities: { defiant: 100 },
      Items: { heavydutyboots: 60, leftovers: 40 },
      // No "Tera Types" field, as in older monthly chaos files.
      Spreads: { 'Jolly:252/0/4/0/0/252': 100 },
      Moves: { powerwhip: 60, knockoff: 40 },
    },
    Ditto: {
      'Raw count': 5000,
      Abilities: { imposter: 100 },
      Items: { nothing: 100 },
      Spreads: { 'Serious:0/0/0/0/0/0': 0 },
      Moves: { transform: 100, '': 300 },
      'Tera Types': { normal: 0 },
    },
  },
};

const rawOf = (data: unknown, info: unknown = { metagame: 'gen9ou' }): string =>
  JSON.stringify({ info, data });

const sum = (distribution: Record<string, number>): number =>
  Object.values(distribution).reduce((total, value) => total + value, 0);

describe('parseUsage', () => {
  it('converts a representative chaos file to the normalized prior keyed by species id', () => {
    const prior = parseUsage(JSON.stringify(CHAOS));

    expect(Object.keys(prior)).toEqual(['greattusk', 'kingambit', 'ogerponwellspring', 'ditto']);

    const greatTusk = prior.greattusk!;
    expect(greatTusk.abilities).toEqual({ protosynthesis: 1 });

    // Sentinel `nothing` carries half the raw item mass; the remaining
    // candidates are renormalized conditional on holding a real item.
    expect(greatTusk.items).not.toHaveProperty('nothing');
    expect(Object.keys(greatTusk.items!)).toEqual(['heavydutyboots', 'boosterenergy', 'leftovers']);
    expect(greatTusk.items!.heavydutyboots).toBeCloseTo(0.6);
    expect(greatTusk.items!.boosterenergy).toBeCloseTo(0.2);
    expect(greatTusk.items!.leftovers).toBeCloseTo(0.2);

    // Empty-slot `""` move and the zero-weight knockoff are dropped.
    expect(Object.keys(greatTusk.moves!)).not.toContain('');
    expect(Object.keys(greatTusk.moves!)).toEqual(['earthquake', 'icespinner', 'rapidspin', 'stealthrock']);
    expect(greatTusk.moves!.earthquake).toBeCloseTo(0.4);
    expect(greatTusk.moves!.icespinner).toBeCloseTo(0.3);
    expect(greatTusk.moves!.rapidspin).toBeCloseTo(0.2);
    expect(greatTusk.moves!.stealthrock).toBeCloseTo(0.1);

    expect(greatTusk.tera).toEqual({ ground: 0.5, steel: 0.3, water: 0.2 });

    expect(greatTusk.evs).toEqual([
      { value: 'Jolly:0/252/0/0/4/252', probability: 0.5 },
      { value: 'Jolly:252/4/0/0/0/252', probability: 0.3 },
      { value: 'Impish:252/0/252/0/0/4', probability: 0.2 },
    ]);

    const kingambit = prior.kingambit!;
    expect(kingambit.abilities!.supremeoverlord).toBeCloseTo(0.8);
    expect(kingambit.abilities!.defiant).toBeCloseTo(0.15);
    expect(kingambit.abilities!.pressure).toBeCloseTo(0.05);
    expect(kingambit.items!.leftovers).toBeCloseTo(0.75);
    expect(kingambit.tera).toEqual({ ghost: 0.6, dark: 0.4 });
    expect(kingambit.evs!.map(spread => spread.value)).toEqual([
      'Adamant:0/252/4/0/0/252',
      'Adamant:252/252/0/0/4/0',
    ]);
  });

  it('normalizes every emitted distribution to sum to 1', () => {
    const prior = parseUsage(JSON.stringify(CHAOS));

    for (const entry of Object.values(prior)) {
      for (const distribution of [entry.items, entry.abilities, entry.moves, entry.tera]) {
        if (distribution) expect(sum(distribution)).toBeCloseTo(1);
      }
      if (entry.evs) {
        expect(entry.evs.reduce((total, spread) => total + spread.probability, 0)).toBeCloseTo(1);
        for (const spread of entry.evs) expect(spread.probability).toBeGreaterThan(0);
      }
    }
  });

  it('omits a missing field instead of inventing a distribution for it', () => {
    const prior = parseUsage(JSON.stringify(CHAOS));

    const ogerpon = prior.ogerponwellspring!;
    expect(ogerpon.tera).toBeUndefined();
    expect(ogerpon.items!.heavydutyboots).toBeCloseTo(0.6);
    expect(ogerpon.evs).toEqual([{ value: 'Jolly:252/0/4/0/0/252', probability: 1 }]);
  });

  it('omits distributions left with no mass after filtering, keeping the species', () => {
    const prior = parseUsage(JSON.stringify(CHAOS));

    // Ditto: items are only the `nothing` sentinel, spreads/tera are all zero,
    // and three of four move slots are empty.
    expect(prior.ditto).toEqual({
      abilities: { imposter: 1 },
      moves: { transform: 1 },
    });
    expect(parseUsage(rawOf({ Pikachu: {} })).pikachu).toEqual({});
    expect(parseUsage(rawOf({}))).toEqual({});
  });

  it('keeps a tiny positive tail instead of truncating low-probability candidates', () => {
    const prior = parseUsage(rawOf({
      'Great Tusk': { Items: { leftovers: 9999, lifeorb: 1 } },
    }));

    expect(prior.greattusk!.items!.lifeorb).toBeCloseTo(0.0001);
    expect(prior.greattusk!.items!.leftovers).toBeCloseTo(0.9999);
  });

  it('normalizes inner keys to ids and merges aliases of the same candidate', () => {
    const prior = parseUsage(rawOf({
      'Great Tusk': {
        Items: { 'Heavy-Duty Boots': 25, heavydutyboots: 25, Leftovers: 50, nothing: 900 },
        Moves: { Earthquake: 75, 'Stealth Rock': 25 },
      },
    }));

    expect(prior.greattusk!.items).toEqual({ heavydutyboots: 0.5, leftovers: 0.5 });
    expect(prior.greattusk!.moves).toEqual({ earthquake: 0.75, stealthrock: 0.25 });
  });

  it('ignores fields outside the prior, whatever shape they have', () => {
    const prior = parseUsage(rawOf({
      'Great Tusk': {
        Items: { leftovers: 10 },
        Teammates: 'not-a-distribution',
        'Checks and Counters': [1, 2, 3],
        Happiness: null,
      },
    }));

    expect(prior.greattusk).toEqual({ items: { leftovers: 1 } });
  });

  it('feeds the existing set-inference consumer through species-id lookup', () => {
    const prior = parseUsage(JSON.stringify(CHAOS));
    const log = [
      '|poke|p2|Great Tusk, M|',
      '|switch|p2a: Great Tusk|Great Tusk, M|371/371',
      '|turn|1',
      '|move|p2a: Great Tusk|Rapid Spin|p1a: Great Tusk',
      '|win|Alpha',
    ].join('\n');

    const inferred = inferSets(log, prior);
    const greatTusk = inferred.p2.find(set => set.species === 'Great Tusk')!;

    const itemUnknown = greatTusk.unknowns.find(unknown => unknown.field === 'item')!;
    expect(itemUnknown.source).toBe('usage-prior');
    expect(itemUnknown.candidates[0]).toEqual({ value: 'heavydutyboots', probability: 0.6 });

    const moveUnknown = greatTusk.unknowns.find(unknown => unknown.field === 'move')!;
    expect(moveUnknown.candidates.map(candidate => candidate.value)).not.toContain('rapidspin');
    expect(moveUnknown.candidates.map(candidate => candidate.value)).not.toContain('');

    const teraUnknown = greatTusk.unknowns.find(unknown => unknown.field === 'tera')!;
    expect(teraUnknown.source).toBe('usage-prior');
    expect(teraUnknown.candidates[0]).toEqual({ value: 'ground', probability: 0.5 });
  });

  it('rejects anything whose info.metagame is not gen9ou', () => {
    expect(() => parseUsage(rawOf({}, { metagame: 'gen8ou' }))).toThrow(/gen9ou/);
    expect(() => parseUsage(rawOf({}, {}))).toThrow(/gen9ou/);
    expect(() => parseUsage(rawOf({}, null))).toThrow(/gen9ou/);
    expect(() => parseUsage(JSON.stringify({ data: {} }))).toThrow(/gen9ou/);
    expect(() => parseUsage(rawOf({}, { metagame: 9 }))).toThrow(/gen9ou/);
  });

  it('rejects malformed JSON and non-object documents', () => {
    expect(() => parseUsage('{not json')).toThrow(/JSON/);
    expect(() => parseUsage('')).toThrow(/JSON/);
    expect(() => parseUsage('[]')).toThrow(/info|data/);
    expect(() => parseUsage('null')).toThrow(/info|data/);
    expect(() => parseUsage('42')).toThrow(/info|data/);
    expect(() => parseUsage('"gen9ou"')).toThrow(/info|data/);
  });

  it('rejects a missing or non-object data map', () => {
    expect(() => parseUsage(JSON.stringify({ info: { metagame: 'gen9ou' } }))).toThrow(/data/);
    expect(() => parseUsage(rawOf(null))).toThrow(/data/);
    expect(() => parseUsage(rawOf([]))).toThrow(/data/);
    expect(() => parseUsage(rawOf('Great Tusk'))).toThrow(/data/);
  });

  it('rejects malformed species entries', () => {
    expect(() => parseUsage(rawOf({ 'Great Tusk': 42 }))).toThrow(/Great Tusk/);
    expect(() => parseUsage(rawOf({ 'Great Tusk': null }))).toThrow(/Great Tusk/);
    expect(() => parseUsage(rawOf({ 'Great Tusk': [] }))).toThrow(/Great Tusk/);
    expect(() => parseUsage(rawOf({ '': {} }))).toThrow(/species/);
    expect(() => parseUsage(rawOf({ '   ': {} }))).toThrow(/species/);
  });

  it('rejects species names that normalize to the same species id', () => {
    const data = { 'Great Tusk': {}, 'great-tusk': {} };
    expect(() => parseUsage(rawOf(data))).toThrow(/greattusk/);
  });

  it('rejects consumed fields that are present but not weight maps', () => {
    for (const field of ['Items', 'Abilities', 'Moves', 'Tera Types', 'Spreads'] as const) {
      expect(() => parseUsage(rawOf({ 'Great Tusk': { [field]: [] } }))).toThrow(new RegExp(field));
      expect(() => parseUsage(rawOf({ 'Great Tusk': { [field]: null } }))).toThrow(new RegExp(field));
      expect(() => parseUsage(rawOf({ 'Great Tusk': { [field]: 'leftovers' } }))).toThrow(new RegExp(field));
    }
  });

  it('rejects negative, non-numeric, and non-finite weights', () => {
    for (const weight of [-1, '50', null, true, [50]] as const) {
      expect(() => parseUsage(rawOf({ 'Great Tusk': { Items: { leftovers: weight } } }))).toThrow(/leftovers/);
    }
    // JSON numbers such as 1e999 parse to Infinity in JavaScript.
    const infinite = '{"info":{"metagame":"gen9ou"},"data":{"Great Tusk":{"Items":{"leftovers":1e999}}}}';
    expect(() => parseUsage(infinite)).toThrow(/leftovers/);
  });

  it('rejects malformed EV spread keys', () => {
    const malformed = [
      'Jolly:252/4/0/0/0',
      'Jolly:252/4/0/0/0/252/4',
      '252/4/0/0/0/252',
      ':252/4/0/0/0/252',
      'Jolly:252/4/0/0/0/-4',
      'Jolly:252/4/0/0/0/1.5',
      'Jolly:252/4/0/0/0/fast',
      'Jolly;',
      '',
    ];
    for (const spread of malformed) {
      expect(() => parseUsage(rawOf({ 'Great Tusk': { Spreads: { [spread]: 10 } } }))).toThrow(/spread/i);
    }
  });

  it('rejects an empty key outside the sentinel fields', () => {
    expect(() => parseUsage(rawOf({ 'Great Tusk': { Abilities: { '': 10 } } }))).toThrow(/Abilities/);
    expect(() => parseUsage(rawOf({ 'Great Tusk': { 'Tera Types': { '': 10 } } }))).toThrow(/Tera Types/);
  });
});
