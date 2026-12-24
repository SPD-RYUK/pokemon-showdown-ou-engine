import { describe, expect, it } from 'vitest';
import { inferSets } from '../src/data/set-inference.js';

// Spectator-format logs: |poke| lists preview species, while every later
// event identifies a Pokemon by nickname (p1a: <nick>). PlayerView keys
// preview by species and switch-ins by nickname, so these logs used to
// hallucinate a phantom preview slot per nicknamed Pokemon.
const log = (...lines: string[]) => lines.join('\n');

describe('inferSets nickname/preview coverage', () => {
  it('merges nicknamed switch-ins into their preview slots instead of doubling the roster', () => {
    const inferred = inferSets(log(
      '|poke|p1|Garchomp, L100, M|',
      '|poke|p1|Dragonite, L100, F|',
      '|poke|p1|Lucario, L100, M|',
      '|poke|p2|Gliscor, L100, F|',
      '|poke|p2|Toxapex, L100, F|',
      '|poke|p2|Kingambit, L100, M|',
      '|switch|p1a: Chomper|Garchomp, L100, M|100/100',
      '|switch|p2a: Glide|Gliscor, L100, F|100/100',
      '|turn|1',
      '|move|p1a: Chomper|Earthquake|p2a: Glide',
      '|move|p2a: Glide|Protect|p1a: Chomper',
      '|switch|p1a: Aura|Lucario, L100, M|100/100',
      '|move|p1a: Aura|Close Combat|p2a: Glide',
      '|switch|p2a: Spiky|Toxapex, L100, F|100/100',
      '|move|p2a: Spiky|Baneful Bunker|p1a: Aura',
      '|win|Alpha',
    ));

    expect(inferred.p1.map(set => set.species)).toEqual(['Garchomp', 'Dragonite', 'Lucario']);
    expect(inferred.p2.map(set => set.species)).toEqual(['Gliscor', 'Toxapex', 'Kingambit']);
    expect(inferred.coverage.pokemonSeen).toBe(6);
    expect(inferred.p1.find(set => set.species === 'Garchomp')!.revealedMoves).toEqual(['earthquake']);
    expect(inferred.p1.find(set => set.species === 'Lucario')!.revealedMoves).toEqual(['closecombat']);
    expect(inferred.p2.find(set => set.species === 'Gliscor')!.revealedMoves).toEqual(['protect']);
    expect(inferred.p2.find(set => set.species === 'Toxapex')!.revealedMoves).toEqual(['banefulbunker']);
    // Preview-only Pokemon are observed roster members with nothing revealed.
    const dragonite = inferred.p1.find(set => set.species === 'Dragonite')!;
    expect(dragonite.revealedMoves).toEqual([]);
    expect(dragonite.nickname).toBeUndefined();
  });

  it('accumulates reveals across switch-out and re-entry under the same nickname+species', () => {
    const inferred = inferSets(log(
      '|poke|p1|Garchomp, L100, M|',
      '|poke|p1|Lucario, L100, M|',
      '|poke|p2|Gliscor, L100, F|',
      '|switch|p1a: Chomper|Garchomp, L100, M|100/100',
      '|switch|p2a: Gliscor|Gliscor, L100, F|100/100',
      '|move|p1a: Chomper|Earthquake|p2a: Gliscor',
      '|switch|p1a: Aura|Lucario, L100, M|100/100',
      '|move|p1a: Aura|Close Combat|p2a: Gliscor',
      '|switch|p1a: Chomper|Garchomp, L100, M|87/100',
      '|move|p1a: Chomper|Outrage|p2a: Gliscor',
      '|-status|p1a: Chomper|par',
      '|win|Alpha',
    ));

    expect(inferred.p1).toHaveLength(2);
    const garchomp = inferred.p1.find(set => set.species === 'Garchomp')!;
    expect(garchomp.revealedMoves.sort()).toEqual(['earthquake', 'outrage']);
    expect(garchomp.nickname).toBe('Chomper');
    expect(garchomp.status).toBe('par');
    expect(garchomp.hpPercent).toBe(87);
    expect(inferred.coverage.pokemonSeen).toBe(3);
  });

  it('attributes swapped same-nickname collisions to the species bound at switch-in', () => {
    const inferred = inferSets(log(
      '|poke|p1|Garchomp, L100, M|',
      '|poke|p1|Dragonite, L100, F|',
      '|poke|p1|Lucario, L100, M|',
      '|poke|p2|Gliscor, L100, F|',
      '|poke|p2|Toxapex, L100, F|',
      '|switch|p1a: Buddy|Garchomp, L100, M|100/100',
      '|switch|p2a: Gliscor|Gliscor, L100, F|100/100',
      '|move|p1a: Buddy|Earthquake|p2a: Gliscor',
      '|-item|p1a: Buddy|Leftovers|[from] ability: Frisk',
      '|switch|p1a: Buddy|Dragonite, L100, F|100/100',
      '|move|p1a: Buddy|Dragon Claw|p2a: Gliscor',
      '|-ability|p1a: Buddy|Multiscale|[from] move: Stealth Rock',
      '|-item|p1a: Buddy|Life Orb|[from] ability: Frisk',
      '|-terastallize|p1a: Buddy|Fire',
      '|switch|p1a: Aura|Lucario, L100, M|100/100',
      '|switch|p1a: Buddy|Garchomp, L100, M|80/100',
      '|move|p1a: Buddy|Outrage|p2a: Gliscor',
      '|win|Alpha',
    ));

    expect(inferred.p1.map(set => set.species)).toEqual(['Garchomp', 'Dragonite', 'Lucario']);
    const garchomp = inferred.p1.find(set => set.species === 'Garchomp')!;
    const dragonite = inferred.p1.find(set => set.species === 'Dragonite')!;
    expect(garchomp.revealedMoves.sort()).toEqual(['earthquake', 'outrage']);
    expect(garchomp.item).toBe('Leftovers');
    expect(garchomp.ability).toBeUndefined();
    expect(garchomp.teraType).toBeUndefined();
    expect(dragonite.revealedMoves).toEqual(['dragonclaw']);
    expect(dragonite.item).toBe('Life Orb');
    expect(dragonite.ability).toBe('Multiscale');
    expect(dragonite.teraType).toBe('Fire');
    expect(inferred.coverage.pokemonSeen).toBe(5);
    expect(inferred.coverage.itemsRevealed).toBe(2);
    expect(inferred.coverage.abilitiesRevealed).toBe(1);
    expect(inferred.coverage.teraRevealed).toBe(1);
    expect(inferred.coverage.itemUnknown).toBe(3);
  });

  it('distinguishes known tera from unknown tera in sets, unknowns, and coverage', () => {
    const inferred = inferSets(log(
      '|poke|p1|Garchomp, L100, M|',
      '|poke|p1|Lucario, L100, M|',
      '|poke|p2|Gliscor, L100, F|',
      '|switch|p1a: Chomper|Garchomp, L100, M|100/100',
      '|switch|p2a: Glide|Gliscor, L100, F|100/100',
      '|-terastallize|p1a: Chomper|Ground',
      '|move|p1a: Chomper|Earthquake|p2a: Glide',
      '|win|Alpha',
    ), {
      lucario: { tera: { Steel: 0.6, Fighting: 0.4 } },
      gliscor: { tera: { Ground: 1 } },
    });

    const garchomp = inferred.p1.find(set => set.species === 'Garchomp')!;
    const lucario = inferred.p1.find(set => set.species === 'Lucario')!;
    const gliscor = inferred.p2.find(set => set.species === 'Gliscor')!;
    expect(garchomp.teraType).toBe('Ground');
    expect(garchomp.unknowns.find(unknown => unknown.field === 'tera')).toBeUndefined();
    expect(lucario.teraType).toBeUndefined();
    expect(lucario.unknowns.find(unknown => unknown.field === 'tera')).toMatchObject({
      source: 'usage-prior',
      candidates: [
        { value: 'Steel', probability: 0.6 },
        { value: 'Fighting', probability: 0.4 },
      ],
    });
    expect(gliscor.teraType).toBeUndefined();
    expect(gliscor.unknowns.find(unknown => unknown.field === 'tera')?.candidates).toEqual([
      { value: 'Ground', probability: 1 },
    ]);
    expect(inferred.coverage.teraRevealed).toBe(1);
    expect(inferred.coverage.pokemonSeen).toBe(3);
  });

  it('keeps doubles positions independent when one slot switches', () => {
    const inferred = inferSets(log(
      '|poke|p1|Great Tusk, L100, M|',
      '|poke|p1|Kingambit, L100, M|',
      '|poke|p1|Toxapex, L100, F|',
      '|poke|p2|Gliscor, L100, F|',
      '|poke|p2|Tyranitar, L100, M|',
      '|poke|p2|Corviknight, L100, F|',
      '|switch|p1a: Tusker|Great Tusk, L100, M|100/100',
      '|switch|p1b: King|Kingambit, L100, M|100/100',
      '|switch|p2a: Glide|Gliscor, L100, F|100/100',
      '|switch|p2b: Rocky|Tyranitar, L100, M|100/100',
      '|move|p1b: King|Sucker Punch|p2a: Glide',
      '|move|p1a: Tusker|Earthquake|p2b: Rocky',
      '|switch|p1a: Spiky|Toxapex, L100, F|100/100',
      '|move|p1b: King|Iron Head|p2a: Glide',
      '|move|p1a: Spiky|Recover|p1b: King',
      '|win|Alpha',
    ));

    expect(inferred.p1.map(set => set.species)).toEqual(['Great Tusk', 'Kingambit', 'Toxapex']);
    expect(inferred.p2.map(set => set.species)).toEqual(['Gliscor', 'Tyranitar', 'Corviknight']);
    expect(inferred.p1.find(set => set.species === 'Kingambit')!.revealedMoves.sort()).toEqual(['ironhead', 'suckerpunch']);
    expect(inferred.p1.find(set => set.species === 'Great Tusk')!.revealedMoves).toEqual(['earthquake']);
    expect(inferred.p1.find(set => set.species === 'Toxapex')!.revealedMoves).toEqual(['recover']);
    expect(inferred.coverage.pokemonSeen).toBe(6);
  });

  it('binds doubled preview entries of one species to distinct nickname slots', () => {
    const inferred = inferSets(log(
      '|poke|p1|Pikachu, L100, M|',
      '|poke|p1|Pikachu, L100, F|',
      '|poke|p1|Bulbasaur, L100, F|',
      '|poke|p2|Eevee, L100, M|',
      '|switch|p1a: Sparky|Pikachu, L100, M|100/100',
      '|switch|p2a: Eevee|Eevee, L100, M|100/100',
      '|move|p1a: Sparky|Thunderbolt|p2a: Eevee',
      '|switch|p1a: Bulby|Bulbasaur, L100, F|100/100',
      '|switch|p1a: Zap|Pikachu, L100, F|100/100',
      '|move|p1a: Zap|Quick Attack|p2a: Eevee',
      '|switch|p1a: Sparky|Pikachu, L100, M|90/100',
      '|move|p1a: Sparky|Volt Tackle|p2a: Eevee',
      '|win|Alpha',
    ));

    const pikachus = inferred.p1.filter(set => set.species === 'Pikachu');
    expect(inferred.p1).toHaveLength(3);
    expect(pikachus).toHaveLength(2);
    expect(pikachus.find(set => set.nickname === 'Sparky')!.revealedMoves.sort()).toEqual(['thunderbolt', 'volttackle']);
    expect(pikachus.find(set => set.nickname === 'Zap')!.revealedMoves).toEqual(['quickattack']);
    expect(inferred.coverage.pokemonSeen).toBe(4);
  });

  it('migrates reveals to the true species when Illusion breaks via replace', () => {
    const inferred = inferSets(log(
      '|poke|p1|Garchomp, L100, M|',
      '|poke|p1|Zoroark, L100, F|',
      '|poke|p1|Lucario, L100, M|',
      '|poke|p2|Gliscor, L100, F|',
      '|switch|p1a: Fox|Garchomp, L100, M|100/100',
      '|switch|p2a: Glide|Gliscor, L100, F|100/100',
      '|move|p1a: Fox|Sludge Bomb|p2a: Glide',
      '|-item|p1a: Fox|Life Orb|[from] ability: Frisk',
      '|-damage|p1a: Fox|80/100',
      '|replace|p1a: Fox|Zoroark, L100, F|80/100',
      '|move|p1a: Fox|Dark Pulse|p2a: Glide',
      '|win|Alpha',
    ));

    expect(inferred.p1.map(set => set.species).sort()).toEqual(['Garchomp', 'Lucario', 'Zoroark']);
    const zoroark = inferred.p1.find(set => set.species === 'Zoroark')!;
    const garchomp = inferred.p1.find(set => set.species === 'Garchomp')!;
    expect(zoroark.revealedMoves.sort()).toEqual(['darkpulse', 'sludgebomb']);
    expect(zoroark.item).toBe('Life Orb');
    expect(zoroark.nickname).toBe('Fox');
    // The disguised-as teammate never actually appeared: preview-only, no reveals.
    expect(garchomp.revealedMoves).toEqual([]);
    expect(garchomp.item).toBeUndefined();
    expect(garchomp.nickname).toBeUndefined();
    expect(inferred.coverage.pokemonSeen).toBe(4);
    expect(inferred.coverage.itemsRevealed).toBe(1);
  });

  it('keeps an unrevealed Illusion as one slot under the disguise (documented limit)', () => {
    const inferred = inferSets(log(
      '|poke|p1|Garchomp, L100, M|',
      '|poke|p1|Zoroark, L100, F|',
      '|poke|p2|Gliscor, L100, F|',
      '|switch|p1a: Fox|Garchomp, L100, M|100/100',
      '|switch|p2a: Glide|Gliscor, L100, F|100/100',
      '|move|p1a: Fox|Sludge Bomb|p2a: Glide',
      '|win|Alpha',
    ));

    // No |replace| ever reveals the truth, so the spectator log cannot
    // identify this slot beyond its disguise; it must still count once.
    expect(inferred.p1).toHaveLength(2);
    expect(inferred.coverage.pokemonSeen).toBe(3);
    expect(inferred.p1.filter(set => set.species === 'Garchomp')).toHaveLength(1);
  });

  it('keeps mega/forme detailschange on one slot with accumulated reveals', () => {
    const inferred = inferSets(log(
      '|poke|p1|Charizard, L100, M|',
      '|poke|p2|Gliscor, L100, F|',
      '|switch|p1a: Liz|Charizard, L100, M|100/100',
      '|switch|p2a: Glide|Gliscor, L100, F|100/100',
      '|move|p1a: Liz|Flamethrower|p2a: Glide',
      '|-mega|p1a: Liz|Mega Charizard X|Charizardite X',
      '|detailschange|p1a: Liz|Mega Charizard X, L100, M|100/100',
      '|move|p1a: Liz|Dragon Claw|p2a: Glide',
      '|win|Alpha',
    ));

    expect(inferred.p1).toHaveLength(1);
    const mega = inferred.p1[0]!;
    expect(mega.species).toBe('Mega Charizard X');
    expect(mega.revealedMoves.sort()).toEqual(['dragonclaw', 'flamethrower']);
    expect(inferred.coverage.pokemonSeen).toBe(2);
  });

  it('counts only switch-ins in a no-preview fragment and flags ident-only species as uncertain', () => {
    const fragOnly = inferSets(log(
      '|switch|p1a: Mystery|Pikachu, L100, M|100/100',
      '|switch|p2a: Eevee|Eevee, L100, M|100/100',
      '|move|p1a: Mystery|Thunderbolt|p2a: Eevee',
      '|win|Alpha',
    ));
    expect(fragOnly.p1.map(set => set.species)).toEqual(['Pikachu']);
    expect(fragOnly.coverage.pokemonSeen).toBe(2);

    const identOnly = inferSets(log(
      '|move|p1a: Mystery|Thunderbolt|p2a: Eevee',
      '|move|p2a: Eevee|Quick Attack|p1a: Mystery',
      '|win|Alpha',
    ));
    const mystery = identOnly.p1.find(set => set.nickname === 'Mystery')!;
    expect(mystery.species).toBe('Mystery');
    expect(mystery.uncertainAttribution).toBe(true);
    expect(mystery.revealedMoves).toEqual(['thunderbolt']);

    const confirmed = inferSets(log(
      '|move|p1a: Mystery|Thunderbolt|p2a: Eevee',
      '|switch|p1a: Mystery|Pikachu, L100, M|100/100',
      '|move|p1a: Mystery|Quick Attack|p2a: Eevee',
      '|win|Alpha',
    ));
    expect(confirmed.p1).toHaveLength(1);
    expect(confirmed.p1[0]!.species).toBe('Pikachu');
    expect(confirmed.p1[0]!.uncertainAttribution).toBeUndefined();
    expect(confirmed.p1[0]!.revealedMoves.sort()).toEqual(['quickattack', 'thunderbolt']);
  });

  it('does not credit copied moves to a transformed Ditto', () => {
    const inferred = inferSets(log(
      '|poke|p1|Ditto, L100|',
      '|poke|p2|Mew, L100|',
      '|switch|p2a: Mew|Mew, L100|100/100',
      '|move|p2a: Mew|Psychic|p1a: Blob',
      '|switch|p1a: Blob|Ditto, L100|100/100',
      '|move|p1a: Blob|Transform|p2a: Mew',
      '|-transform|p1a: Blob|p2a: Mew|[from] ability: Imposter',
      '|move|p1a: Blob|Psychic|p2a: Mew',
      '|win|Alpha',
    ));

    const ditto = inferred.p1.find(set => set.species === 'Ditto')!;
    const mew = inferred.p2.find(set => set.species === 'Mew')!;
    expect(ditto.revealedMoves).toEqual(['transform']);
    expect(ditto.uncertainAttribution).toBe(true);
    expect(mew.revealedMoves).toEqual(['psychic']);
    expect(inferred.coverage.movesRevealed).toBe(2);
  });

  it('preserves unnicknamed logs where nickname equals species', () => {
    const inferred = inferSets(log(
      '|poke|p1|Great Tusk, M|',
      '|poke|p1|Kingambit, M|',
      '|poke|p2|Gliscor, F|',
      '|poke|p2|Toxapex, F|',
      '|switch|p1a: Great Tusk|Great Tusk, M|371/371',
      '|switch|p2a: Gliscor|Gliscor, F|352/352',
      '|turn|1',
      '|move|p2a: Gliscor|Earthquake|p1a: Great Tusk',
      '|move|p1a: Great Tusk|Ice Spinner|p2a: Gliscor',
      '|-item|p2a: Gliscor|Toxic Orb|[from] ability: Frisk',
      '|switch|p2a: Toxapex|Toxapex, F|304/304',
      '|move|p1a: Great Tusk|Rapid Spin|p2a: Toxapex',
      '|win|Alpha',
    ));

    expect(inferred.p1.map(set => set.species)).toEqual(['Great Tusk', 'Kingambit']);
    expect(inferred.p2.map(set => set.species)).toEqual(['Gliscor', 'Toxapex']);
    expect(inferred.p1.find(set => set.species === 'Great Tusk')!.revealedMoves.sort()).toEqual(['icespinner', 'rapidspin']);
    expect(inferred.p2.find(set => set.species === 'Gliscor')!.item).toBe('Toxic Orb');
    expect(inferred.coverage.pokemonSeen).toBe(4);
  });
});

it('keeps silent benched forme resets on the already fainted slot', () => {
  const result = inferSets(['|poke|p1|Ogerpon-Wellspring, F|', '|switch|p1a: Ivy|Ogerpon-Wellspring, F|100/100',
    '|-terastallize|p1a: Ivy|Water', '|detailschange|p1a: Ivy|Ogerpon-Wellspring-Tera, F, tera:Water',
    '|faint|p1a: Ivy', '|detailschange|p1: Ivy|Ogerpon-Wellspring, F|[silent]'].join('\n'));
  expect(result.p1.map(mon => mon.species)).toEqual(['Ogerpon-Wellspring']);
  expect(result.p1[0]?.hpPercent).toBe(0);
});

it('uses the effect holder for public item evidence and ignores called moves', () => {
  const { p1, p2 } = inferSets(['|switch|p1a: A|Dragonite|100/100','|switch|p2a: B|Corviknight|100/100',
    '|-damage|p1a: A|84/100|[from] item: Rocky Helmet|[of] p2a: B',
    '|move|p1a: A|Earthquake|p2a: B|[from] move: Metronome'].join('\n'));
  expect(p2[0]?.item).toBe('Rocky Helmet');
  expect(p1[0]?.item).toBeUndefined();
  expect(p1[0]?.revealedMoves).toEqual([]);
});

it('retains earlier teammate reveals when a later stint ends in an Illusion break', () => {
  const { p1 } = inferSets(['|poke|p1|Thundurus-Therian|','|poke|p1|Zoroark-Hisui|','|poke|p1|Pikachu|',
    '|switch|p1a: Bolt|Thundurus-Therian|100/100','|move|p1a: Bolt|Thunderbolt|p2a: Other',
    '|switch|p1a: Mouse|Pikachu|100/100','|switch|p1a: Bolt|Thundurus-Therian|100/100',
    '|move|p1a: Bolt|Shadow Ball|p2a: Other','|-damage|p1a: Bolt|0 fnt',
    '|replace|p1a: Fox|Zoroark-Hisui','|faint|p1a: Fox','|switch|p1a: Bolt|Thundurus-Therian|91/100'].join('\n'));
  expect(p1).toHaveLength(3);
  expect(p1.find(x => x.species === 'Thundurus-Therian')?.revealedMoves).toEqual(['thunderbolt']);
  expect(p1.find(x => x.species === 'Zoroark-Hisui')?.revealedMoves).toEqual(['shadowball']);
});

it('withholds ambiguous moves when an unbroken disguise shows five moves on one slot', () => {
  const log = ['|poke|p1|Garganacl|', '|poke|p1|Zoroark-Hisui|', '|switch|p1a: Salt|Garganacl|100/100',
    ...['Bitter Malice', 'U-turn', 'Iron Defense', 'Salt Cure', 'Body Press'].map(move => '|move|p1a: Salt|' + move + '|p2a: Target')];
  const set = inferSets(log.join('\n')).p1[0]!;
  expect(set.uncertainAttribution).toBe(true);
  expect(set.revealedMoves).toEqual([]);
  expect(set.unknowns.some(field => field.field === 'move')).toBe(true);
});
