import { describe, expect, it } from 'vitest';
import Showdown from 'pokemon-showdown';
import { Prng } from '../src/engine/prng.js';
import type { Observation, ObservedPokemon } from '../src/engine/types.js';
import type { UsagePrior } from '../src/data/usage.js';
import {
  SEARCH_SETS_MAX_CACHE_ENTRIES,
  SEARCH_SETS_MAX_SAMPLES,
  sampleOpponentTeams,
  searchSetsCacheStats,
  type PokemonSet,
} from '../src/policies/search-sets.js';

const { Dex, TeamValidator } = Showdown;

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');

const mon = (species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident: `p2: ${species}`,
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

const obs = (revealed: ObservedPokemon[], history: string[] = []): Observation => ({
  battleId: 'search-sets-test',
  turn: 3,
  player: 'p1',
  format: 'gen9ou',
  requestType: 'move',
  self: { active: [], bench: [], roster: [] },
  opponent: { active: revealed.slice(0, 1), revealed },
  field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
  history,
});

const validator = new TeamValidator('gen9ou');
const legalProblems = (team: PokemonSet[]): string[] => validator.validateTeam(team) ?? [];

const moveIds = (set: PokemonSet): string[] => set.moves.map(toId);
const fraction = (samples: PokemonSet[][], pick: (set: PokemonSet) => boolean): number =>
  samples.length === 0 ? 0 : samples.filter(team => pick(team[0]!)).length / samples.length;

const deepFreeze = <T>(value: T): T => {
  if (value && typeof value === 'object') {
    for (const child of Object.values(value)) deepFreeze(child);
    Object.freeze(value);
  }
  return value;
};

describe('sampleOpponentTeams', () => {
  it('preserves every hard observation: moves, ability, item and tera', () => {
    const dragapult = mon('Dragapult', {
      revealedMoves: ['dracometeor', 'uturn'],
      revealedAbility: 'Infiltrator',
      revealedItem: 'Choice Specs',
      terastallized: true,
      teraType: 'Ghost',
    });

    const samples = sampleOpponentTeams(obs([dragapult]), new Prng(42), 16);

    expect(samples).toHaveLength(16);
    for (const team of samples) {
      expect(team).toHaveLength(6);
      const set = team[0]!;
      expect(toId(set.species)).toBe('dragapult');
      expect(moveIds(set)).toEqual(expect.arrayContaining(['dracometeor', 'uturn']));
      expect(new Set(moveIds(set)).size).toBe(set.moves.length);
      expect(set.moves.length).toBeLessThanOrEqual(4);
      expect(toId(set.ability)).toBe('infiltrator');
      expect(toId(set.item)).toBe('choicespecs');
      expect(set.teraType).toBe('Ghost');
      expect(set.level).toBe(100);
      expect(legalProblems(team)).toEqual([]);
    }
  });

  it('returns teams in obs.opponent.revealed order with one set per revealed mon', () => {
    const revealed = [mon('Great Tusk'), mon('Dragapult'), mon('Corviknight')];

    const samples = sampleOpponentTeams(obs(revealed), new Prng(7), 8);

    expect(samples).toHaveLength(8);
    for (const team of samples) {
      expect(team).toHaveLength(6);
      expect(team.slice(0, 3).map(set => toId(set.species))).toEqual(['greattusk', 'dragapult', 'corviknight']);
      // Padding slots use species outside the revealed list, so the
      // whole sampled team still satisfies the Species Clause.
      const placeholderSpecies = team.slice(3).map(set => toId(set.species));
      expect(new Set(placeholderSpecies).size).toBe(placeholderSpecies.length);
      for (const species of placeholderSpecies) {
        expect(['greattusk', 'dragapult', 'corviknight']).not.toContain(species);
      }
      expect(legalProblems(team)).toEqual([]);
    }
  });

  it('is deterministic for a fixed seed and independent of cache warm-up order', () => {
    const observation = obs([
      mon('Dragapult', { revealedMoves: ['uturn'] }),
      mon('Garchomp', { revealedMoves: ['earthquake'] }),
    ]);

    const first = sampleOpponentTeams(observation, new Prng(1234), 12);
    // Warm the caches with other seeds/species, then replay the original seed.
    sampleOpponentTeams(obs([mon('Toxapex'), mon('Weavile')]), new Prng(99), 12);
    sampleOpponentTeams(observation, new Prng(5), 12);
    const replayed = sampleOpponentTeams(observation, new Prng(1234), 12);
    const differentSeed = sampleOpponentTeams(observation, new Prng(4321), 12);

    expect(replayed).toEqual(first);
    expect(differentSeed).not.toEqual(first);
  });

  it('samples only Showdown-legal joint sets for species outside the curated teams', () => {
    const gen9 = Dex.mod('gen9');
    const revealed = [mon('Garchomp'), mon('Weavile'), mon('Dragonite')];

    const samples = sampleOpponentTeams(obs(revealed), new Prng(2026), 16);

    for (const team of samples) {
      expect(legalProblems(team)).toEqual([]);
      for (const set of team) {
        const species = gen9.species.get(set.species);
        expect(species.exists).toBe(true);
        expect(Object.values(species.abilities).map(toId)).toContain(toId(set.ability));
        const pool = gen9.species.getMovePool(species.id);
        for (const moveId of moveIds(set)) expect(pool.has(moveId as never)).toBe(true);
        expect(set.moves.length).toBeGreaterThanOrEqual(1);
        expect(set.moves.length).toBeLessThanOrEqual(4);
        const evTotal = (Object.values(set.evs) as number[]).reduce((sum, value) => sum + value, 0);
        expect(evTotal).toBeGreaterThanOrEqual(1);
        expect(evTotal).toBeLessThanOrEqual(510);
        expect(gen9.natures.get(set.nature).exists).toBe(true);
        expect(set.teraType).toBeDefined();
        expect(gen9.types.get(set.teraType!).exists).toBe(true);
      }
    }
  });

  it('reweights joint candidates from revealed evidence (Hex points at the Leftovers set)', () => {
    const withHex = sampleOpponentTeams(
      obs([mon('Dragapult', { revealedMoves: ['hex'] })]),
      new Prng(7),
      48,
    );
    const noEvidence = sampleOpponentTeams(obs([mon('Dragapult')]), new Prng(7), 48);

    const hexLeftovers = fraction(withHex, set => toId(set.item) === 'leftovers');
    const bareLeftovers = fraction(noEvidence, set => toId(set.item) === 'leftovers');
    // After removing the legacy 20x curated-3-team bias (Phase 1), revealed Hex still strongly
    // shifts posterior mass toward the matching Leftovers template without crushing Boots/Specs.
    expect(hexLeftovers).toBeGreaterThanOrEqual(0.45);
    expect(hexLeftovers).toBeGreaterThan(bareLeftovers + 0.15);
    for (const team of withHex) expect(moveIds(team[0]!)).toContain('hex');
  });

  it('keeps ability/item pairs jointly compatible (Poison Heal needs its orb)', () => {
    const gliscor = mon('Gliscor', {
      revealedAbility: 'Poison Heal',
      revealedMoves: ['earthquake', 'toxic'],
    });

    const samples = sampleOpponentTeams(obs([gliscor]), new Prng(31), 32);

    for (const team of samples) {
      const set = team[0]!;
      expect(toId(set.ability)).toBe('poisonheal');
      expect(['toxicorb', 'flameorb']).toContain(toId(set.item));
      expect(moveIds(set)).toEqual(expect.arrayContaining(['earthquake', 'toxic']));
      expect(legalProblems(team)).toEqual([]);
    }
  });

  it('updates weights from visible history signals, not only structured fields', () => {
    const history = [
      '|switch|p2a: Dragapult|Dragapult, L100|300/300',
      '|move|p2a: Dragapult|Hex|p1a: Great Tusk',
      '|-damage|p2a: Dragapult|270/300|[from] item: Life Orb',
      '|move|p2a: Dragapult|Hex|p1a: Great Tusk',
      '|-damage|p2a: Dragapult|240/300|[from] item: Life Orb',
    ];

    const samples = sampleOpponentTeams(obs([mon('Dragapult')], history), new Prng(11), 48);

    expect(fraction(samples, set => toId(set.item) === 'lifeorb')).toBeGreaterThanOrEqual(0.6);
    for (const team of samples) expect(moveIds(team[0]!)).toContain('hex');
  });

  it('reads public evidence from history lines (ability and terastallization)', () => {
    const history = [
      '|-ability|p2a: Dragapult|Cursed Body|[from] move: Frisk',
      '|-terastallize|p2a: Dragapult|Fairy',
    ];

    const samples = sampleOpponentTeams(obs([mon('Dragapult')], history), new Prng(3), 16);

    for (const team of samples) {
      expect(toId(team[0]!.ability)).toBe('cursedbody');
      expect(team[0]!.teraType).toBe('Fairy');
    }
  });

  it('uses an injected training-only prior without mutating it', () => {
    const prior: UsagePrior = {
      dragapult: {
        items: { choicespecs: 0.85, heavydutyboots: 0.15 },
        abilities: { infiltrator: 0.9, clearbody: 0.1 },
        moves: { dracometeor: 0.95, shadowball: 0.9, uturn: 0.8, thunderbolt: 0.7, hex: 0.1 },
        tera: { ghost: 0.8, fairy: 0.2 },
        evs: [{ value: 'Timid:0/0/0/252/4/252', probability: 1 }],
      },
    };
    deepFreeze(prior);

    const samples = sampleOpponentTeams(obs([mon('Dragapult')]), new Prng(17), 48, prior);

    expect(fraction(samples, set => toId(set.item) === 'choicespecs')).toBeGreaterThanOrEqual(0.6);
    const dracoShare = fraction(samples, set => moveIds(set).includes('dracometeor'));
    expect(dracoShare).toBeGreaterThanOrEqual(0.6);
  });

  it('never reads the hidden fields of an opponent observation', () => {
    const visible = mon('Dragapult', { revealedMoves: ['uturn'] });
    const peekedSpecs = mon('Dragapult', {
      revealedMoves: ['uturn'],
      item: 'Choice Specs',
      ability: 'Levitate',
      moves: ['hex'],
      teraType: 'Fire',
    });
    const peekedOrb = mon('Dragapult', {
      revealedMoves: ['uturn'],
      item: 'Life Orb',
      ability: 'Cursed Body',
      moves: ['dracometeor'],
      teraType: 'Water',
    });

    const base = sampleOpponentTeams(obs([visible]), new Prng(99), 16);
    expect(sampleOpponentTeams(obs([peekedSpecs]), new Prng(99), 16)).toEqual(base);
    expect(sampleOpponentTeams(obs([peekedOrb]), new Prng(99), 16)).toEqual(base);
  });

  it('bounds work: clamps sample counts and handles empty/unknown inputs', () => {
    const observation = obs([mon('Dragapult')]);
    const rng = () => new Prng(1);

    expect(sampleOpponentTeams(observation, rng(), 0)).toEqual([]);
    expect(sampleOpponentTeams(observation, rng(), -3)).toEqual([]);
    expect(sampleOpponentTeams(observation, rng(), 2.9)).toHaveLength(2);
    expect(sampleOpponentTeams(observation, rng(), 100_000)).toHaveLength(SEARCH_SETS_MAX_SAMPLES);
    const padded = sampleOpponentTeams(obs([]), rng(), 3);
    expect(padded).toHaveLength(3);
    for (const team of padded) {
      expect(team).toHaveLength(6);
      expect(new Set(team.map(set => toId(set.species))).size).toBe(6);
      expect(legalProblems(team)).toEqual([]);
    }

    const mystery = mon('Zzznotamon', {
      revealedMoves: ['tackle'],
      revealedAbility: 'Run Away',
      revealedItem: 'Leftovers',
    });
    const samples = sampleOpponentTeams(obs([mystery]), new Prng(2), 4);
    expect(samples).toHaveLength(4);
    for (const team of samples) {
      expect(team[0]!.species).toBe('Zzznotamon');
      expect(moveIds(team[0]!)).toContain('tackle');
      expect(toId(team[0]!.ability)).toBe('runaway');
      expect(toId(team[0]!.item)).toBe('leftovers');
    }
  });

  it('preserves even an over-long revealed movelist verbatim instead of dropping evidence', () => {
    const dragapult = mon('Dragapult', {
      revealedMoves: ['dracometeor', 'shadowball', 'uturn', 'thunderbolt', 'hex'],
    });

    const samples = sampleOpponentTeams(obs([dragapult]), new Prng(8), 4);

    for (const team of samples) {
      expect(moveIds(team[0]!)).toEqual(
        expect.arrayContaining(['dracometeor', 'shadowball', 'uturn', 'thunderbolt', 'hex']),
      );
    }
  });

  it('keeps its caches bounded', () => {
    const stats = searchSetsCacheStats();
    expect(stats.candidatePools).toBeLessThanOrEqual(SEARCH_SETS_MAX_CACHE_ENTRIES);
    expect(stats.speciesInfo).toBeLessThanOrEqual(SEARCH_SETS_MAX_CACHE_ENTRIES);
  });
});
