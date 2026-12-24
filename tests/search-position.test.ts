import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { validateTeamText } from '../src/engine/validate.js';
import { buildSearchPosition, searchChoice, type SearchBattle } from '../src/policies/search-position.js';

const SEED: [number, number, number, number] = [11, 22, 33, 44];

function ownMon(overrides: Partial<ObservedPokemon> = {}): ObservedPokemon {
  return {
    ident: 'p2: Great Tusk',
    species: 'Great Tusk',
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '371/371',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
    ...overrides,
  };
}

/**
 * Observation order (roster) is [Gholdengo, Great Tusk, Kingambit].
 * Great Tusk is active, so the search battle must lead with Great Tusk
 * while switch indices stay in observation order. The pilot is p2 in the
 * original battle and must be normalized to p1 in the search battle.
 */
function makeObservation(): Observation {
  const gholdengo = ownMon({
    ident: 'p2: Gholdengo',
    species: 'Gholdengo',
    hpPercent: 64,
    hpText: '200/315',
    hp: 200,
    maxHp: 315,
    teraType: 'Fighting',
    moves: ['makeitrain', 'shadowball', 'nastyplot', 'recover'],
    item: 'airballoon',
    ability: 'goodasgold',
    stats: { atk: 140, def: 226, spa: 365, spd: 219, spe: 293 },
  });
  const greatTusk = ownMon({
    ident: 'p2: Great Tusk',
    active: true,
    hpPercent: 81,
    hpText: '300/371',
    hp: 300,
    maxHp: 371,
    boosts: { atk: 1, spe: 2 },
    teraType: 'Ground',
    terastallized: true,
    moves: ['headlongrush', 'closecombat', 'rapidspin', 'icespinner'],
    item: 'heavydutyboots',
    ability: 'protosynthesis',
    stats: { atk: 361, def: 298, spa: 127, spd: 143, spe: 300 },
  });
  const kingambit = ownMon({
    ident: 'p2: Kingambit',
    species: 'Kingambit',
    hpPercent: 0,
    hpText: '0 fnt',
    fainted: true,
    hp: 0,
    maxHp: 341,
    teraType: 'Dark',
    moves: ['kowtowcleave', 'suckerpunch', 'swordsdance', 'lowkick'],
    item: 'blackglasses',
    ability: 'supremeoverlord',
    stats: { atk: 405, def: 277, spa: 140, spd: 206, spe: 199 },
  });

  const dragapult: ObservedPokemon = {
    ident: 'p1: Dragapult',
    species: 'Dragapult',
    level: 100,
    gender: 'M',
    hpPercent: 50,
    hpText: '50/100',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: ['dracometeor', 'uturn'],
    terastallized: false,
  };
  const toxapex: ObservedPokemon = {
    ident: 'p1: Toxapex',
    species: 'Toxapex',
    level: 100,
    gender: 'M',
    hpPercent: 75,
    hpText: '75/100',
    status: 'tox',
    fainted: false,
    active: true,
    boosts: { def: 1 },
    revealedMoves: ['scald', 'toxic'],
    revealedAbility: 'Regenerator',
    terastallized: false,
  };

  return {
    battleId: 'search-position-test',
    turn: 7,
    player: 'p2',
    format: 'gen9ou',
    requestType: 'move',
    self: {
      active: [greatTusk],
      bench: [gholdengo, kingambit],
      roster: [gholdengo, greatTusk, kingambit],
    },
    opponent: { active: [toxapex], revealed: [dragapult, toxapex] },
    field: {
      weather: 'RainDance',
      terrain: 'Electric Terrain',
      // Original-player keys: p2 is the pilot, p1 is the opponent.
      sides: { p1: ['Spikes', 'Spikes'], p2: ['Stealth Rock'] },
    },
    history: [],
  };
}

const OPPONENT_TEXT = [
  'Dragapult @ Choice Specs',
  'Ability: Infiltrator',
  'Tera Type: Ghost',
  'EVs: 252 SpA / 4 SpD / 252 Spe',
  'Timid Nature',
  '- Draco Meteor',
  '- Shadow Ball',
  '- U-turn',
  '- Thunderbolt',
  '',
  'Toxapex @ Black Sludge',
  'Ability: Regenerator',
  'Tera Type: Poison',
  'EVs: 252 HP / 252 Def / 4 SpD',
  'Bold Nature',
  '- Toxic',
  '- Recover',
  '- Scald',
  '- Haze',
].join('\n');

function opponentSets() {
  return validateTeamText(OPPONENT_TEXT).team;
}

const action = (overrides: Partial<LegalAction>): LegalAction => ({
  id: 'move:1',
  kind: 'move',
  choice: 'move 1',
  label: 'Move',
  ...overrides,
});

describe('buildSearchPosition', () => {
  it('normalizes the pilot to p1, leads with each active, and restores the position', () => {
    const obs = makeObservation();
    const battle: SearchBattle = buildSearchPosition(obs, opponentSets(), SEED);

    expect(battle.turn).toBe(7);
    expect(String(battle.prngSeed)).toBe(SEED.join(','));

    // Pilot (originally p2) is p1; active Great Tusk was observation index 2.
    expect(battle.p1.active[0]?.species.name).toBe('Great Tusk');
    expect(battle.p1.pokemon.map(mon => mon.species.name)).toEqual([
      'Great Tusk',
      'Gholdengo',
      'Kingambit',
    ]);
    // Opponent active Toxapex leads its side.
    expect(battle.p2.active[0]?.species.name).toBe('Toxapex');
    expect(battle.p2.pokemon.map(mon => mon.species.name)).toEqual(['Toxapex', 'Dragapult']);

    const tusk = battle.p1.active[0]!;
    expect(tusk.hp).toBe(300);
    expect(tusk.maxhp).toBe(371);
    expect(tusk.storedStats).toMatchObject({ atk: 361, def: 298, spa: 127, spd: 143, spe: 300 });
    expect(tusk.boosts.atk).toBe(1);
    expect(tusk.boosts.spe).toBe(2);
    expect(tusk.item).toBe('heavydutyboots');
    expect(tusk.moves).toEqual(['headlongrush', 'closecombat', 'rapidspin', 'icespinner']);
    // Already Terastallized: pure Ground typing and tera is spent.
    expect(tusk.terastallized).toBe('Ground');
    expect(tusk.getTypes()).toEqual(['Ground']);
    expect(tusk.canTerastallize).toBeFalsy();

    const gholdengo = battle.p1.pokemon[1]!;
    expect(gholdengo.hp).toBe(200);
    expect(gholdengo.maxhp).toBe(315);
    expect(gholdengo.item).toBe('airballoon');
    expect(gholdengo.ability).toBe('goodasgold');

    const fainted = battle.p1.pokemon[2]!;
    expect(fainted.hp).toBe(0);
    expect(fainted.fainted).toBe(true);
    expect(battle.p1.pokemonLeft).toBe(2);

    const toxapex = battle.p2.active[0]!;
    expect(toxapex.hp).toBe(Math.round((toxapex.maxhp * 75) / 100));
    expect(toxapex.status).toBe('tox');
    expect(toxapex.boosts.def).toBe(1);
    expect(toxapex.item).toBe('blacksludge');

    const dragapult = battle.p2.pokemon[1]!;
    expect(dragapult.hp).toBe(Math.round((dragapult.maxhp * 50) / 100));
    expect(dragapult.item).toBe('choicespecs');
    expect(dragapult.moves).toContain('dracometeor');

    expect(battle.field.weather).toBe('raindance');
    expect(battle.field.terrain).toBe('electricterrain');
    // Pilot's Stealth Rock (original p2 side) lands on battle p1's side.
    expect(battle.p1.getSideCondition('stealthrock')).toBeTruthy();
    // Two entries in the observation restore two Spikes layers.
    expect(battle.p2.getSideConditionData('spikes').layers).toBe(2);
  });

  it('plays deterministically from the same seed and isolates the caller data', () => {
    const obs = makeObservation();
    const sets = opponentSets();
    const obsSnapshot = structuredClone(obs);
    const setsSnapshot = structuredClone(sets);

    const first = buildSearchPosition(obs, sets, SEED);
    const second = buildSearchPosition(obs, sets, SEED);
    const choice = searchChoice(
      obs,
      action({ id: 'move:1', moveId: 'headlongrush', targetIndex: 1 }),
    );
    expect(choice).toBe('move 1');

    first.makeChoices(choice, 'move 1');
    second.makeChoices(choice, 'move 1');
    // Showdown stamps wall time even in seeded games. Retain marker positions
    // and compare every battle event verbatim, including split/private events.
    const stableLog = (lines: readonly string[]) =>
      lines.map(line => line.replace(/^\|t:\|\d+$/, '|t:|'));
    expect(stableLog(first.log)).toEqual(stableLog(second.log));
    expect(first.p2.active[0]?.hp).toBe(second.p2.active[0]?.hp);

    // Mutating a built battle must not leak back into the inputs.
    first.p1.active[0]!.hp = 1;
    first.p2.team[0]!.moves.push('Splash');
    expect(obs).toEqual(obsSnapshot);
    expect(sets).toEqual(setsSnapshot);

    // Mutating the caller's sets after building must not leak into a battle.
    sets[0]!.moves.push('Splash');
    expect(second.p2.team[0]!.moves).not.toContain('Splash');
  });

  it('reconstructs battle-only formes and regresses them on switch-out', () => {
    const palafinHero = ownMon({
      ident: 'p2: Palafin',
      species: 'Palafin-Hero',
      hpPercent: 100,
      hpText: '341/341',
      active: true,
      boosts: {},
      teraType: 'Water',
      moves: ['jetpunch', 'wavecrash', 'icepunch', 'closecombat'],
      item: 'choiceband',
      ability: 'zerotohero',
    });
    const gholdengo = ownMon({
      ident: 'p2: Gholdengo',
      species: 'Gholdengo',
      moves: ['makeitrain', 'shadowball', 'nastyplot', 'recover'],
      item: 'airballoon',
      ability: 'goodasgold',
      teraType: 'Fighting',
    });
    const oppPalafinHero: ObservedPokemon = {
      ident: 'p1: Palafin',
      species: 'Palafin-Hero',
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
    };
    const oppDragapult: ObservedPokemon = {
      ...oppPalafinHero,
      ident: 'p1: Dragapult',
      species: 'Dragapult',
      active: false,
      revealedMoves: ['dracometeor'],
    };
    const obs: Observation = {
      battleId: 'forme-test',
      turn: 3,
      player: 'p2',
      format: 'gen9ou',
      requestType: 'move',
      self: { active: [palafinHero], bench: [gholdengo], roster: [palafinHero, gholdengo] },
      opponent: { active: [oppPalafinHero], revealed: [oppDragapult, oppPalafinHero] },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: [],
    };
    // Opponent sets name the base species; the revealed forme must win.
    const sets = validateTeamText(
      [
        'Dragapult @ Choice Specs',
        'Ability: Infiltrator',
        'Tera Type: Ghost',
        '- Draco Meteor',
        '- Shadow Ball',
        '',
        'Palafin @ Choice Band',
        'Ability: Zero to Hero',
        'Tera Type: Water',
        'EVs: 252 Atk / 252 Spe',
        'Adamant Nature',
        '- Jet Punch',
        '- Wave Crash',
      ].join('\n'),
    ).team;

    const battle = buildSearchPosition(obs, sets, SEED);
    expect(battle.p1.active[0]?.species.name).toBe('Palafin-Hero');
    // Zero HP EVs and no observed stats: Hero base Attack 160 at level 100.
    expect(battle.p1.active[0]?.storedStats.atk).toBe(356);
    expect(battle.p2.active[0]?.species.name).toBe('Palafin-Hero');
    expect(battle.p2.active[0]!.storedStats.atk).toBeGreaterThan(400);

    battle.makeChoices('switch 2', 'move 1');
    // Showdown swaps the incoming Pokemon into slot 0; Palafin regressed on the bench.
    expect(battle.p1.active[0]?.species.name).toBe('Gholdengo');
    expect(battle.p1.pokemon.find(mon => mon.name === 'Palafin')?.species.name).toBe('Palafin');
  });

  it('pads missing opponent sets from the revealed species and moves', () => {
    const obs = makeObservation();
    const battle = buildSearchPosition(obs, [], SEED);
    expect(battle.p2.pokemon.map(mon => mon.species.name)).toEqual(['Toxapex', 'Dragapult']);
    expect(battle.p2.pokemon[0]?.moves).toEqual(expect.arrayContaining(['scald', 'toxic']));
    expect(battle.p2.pokemon[1]?.moves).toEqual(expect.arrayContaining(['dracometeor', 'uturn']));
  });

  it('keeps supplied sets beyond the revealed list as full-HP bench slots', () => {
    const obs = makeObservation();
    const sets = [
      ...opponentSets(),
      ...validateTeamText(
        ['Slowking @ Leftovers', 'Ability: Regenerator', 'Tera Type: Water', '- Scald', '- Slack Off'].join('\n'),
      ).team,
    ];
    const battle = buildSearchPosition(obs, sets, SEED);
    // Revealed order is [Dragapult, Toxapex]; the extra set trails the bench.
    expect(battle.p2.pokemon.map(mon => mon.species.name)).toEqual([
      'Toxapex',
      'Dragapult',
      'Slowking',
    ]);
    const slowking = battle.p2.pokemon[2]!;
    expect(slowking.hp).toBe(slowking.maxhp);
    expect(battle.p2.pokemonLeft).toBe(3);
  });

  it('accepts partial sampled sets (no name/ivs, partial EVs)', () => {
    const obs = makeObservation();
    const battle = buildSearchPosition(
      obs,
      [
        { species: 'Dragapult', item: 'Choice Specs', ability: 'Infiltrator', moves: ['Draco Meteor', 'Shadow Ball'], evs: { spa: 252, spe: 252 }, nature: 'Timid', level: 100 },
        { species: 'Toxapex', item: 'Black Sludge', ability: 'Regenerator', moves: ['Toxic', 'Recover', 'Scald', 'Haze'], evs: { hp: 252, def: 252 }, nature: 'Bold', level: 100 },
      ],
      SEED,
    );
    expect(battle.p2.active[0]?.species.name).toBe('Toxapex');
    expect(battle.p2.pokemon.map(mon => mon.species.name)).toEqual(['Toxapex', 'Dragapult']);
    expect(battle.p2.active[0]?.item).toBe('blacksludge');
  });
});

describe('searchChoice', () => {
  it('maps switch indices from observation order to battle order', () => {
    const obs = makeObservation();
    // Roster order: Gholdengo(1), Great Tusk(2, active), Kingambit(3).
    // Battle order: Great Tusk(1), Gholdengo(2), Kingambit(3).
    expect(
      searchChoice(obs, action({ id: 'switch:1', kind: 'switch', choice: 'switch 1', targetIndex: 1 })),
    ).toBe('switch 2');
    expect(
      searchChoice(obs, action({ id: 'switch:2', kind: 'switch', choice: 'switch 2', targetIndex: 2 })),
    ).toBe('switch 1');
    expect(
      searchChoice(obs, action({ id: 'switch:3', kind: 'switch', choice: 'switch 3', targetIndex: 3 })),
    ).toBe('switch 3');
  });

  it('translates moves by moveId and preserves Terastallization', () => {
    const obs = makeObservation();
    expect(
      searchChoice(obs, action({ id: 'move:1', moveId: 'icespinner', targetIndex: 1 })),
    ).toBe('move 4');
    expect(
      searchChoice(
        obs,
        action({ id: 'move:2:tera', moveId: 'closecombat', targetIndex: 2, tera: true }),
      ),
    ).toBe('move 2 terastallize');
    // Struggle-style actions carry no moveId: fall back to the move index.
    expect(searchChoice(obs, action({ id: 'move:struggle', targetIndex: 1 }))).toBe('move 1');
  });

  it('matches move names against moveId', () => {
    const obs = makeObservation();
    const tusk = obs.self.roster[1]!;
    tusk.moves = ['Headlong Rush', 'Close Combat', 'Rapid Spin', 'Ice Spinner'];
    expect(
      searchChoice(obs, action({ id: 'move:9', moveId: 'rapidspin', targetIndex: 9 })),
    ).toBe('move 3');
  });

  it('falls back to active+bench order when the roster is empty', () => {
    const obs = makeObservation();
    obs.self.roster = [];
    // Canonical order becomes [Great Tusk(active), Gholdengo, Kingambit],
    // which is already the battle order.
    expect(
      searchChoice(obs, action({ id: 'switch:2', kind: 'switch', choice: 'switch 2', targetIndex: 2 })),
    ).toBe('switch 2');
    expect(
      searchChoice(obs, action({ id: 'switch:1', kind: 'switch', choice: 'switch 1', targetIndex: 1 })),
    ).toBe('switch 1');
  });
});

it('resolves a request switch slot after a bench reorder and removes a consumed opponent item', () => {
  const obs = makeObservation();
  // Current server slots: active Great Tusk, fainted Kingambit, healthy Gholdengo.
  const [gholdengo, tusk, gambit] = obs.self.roster;
  gholdengo!.requestSlot = 3;
  tusk!.requestSlot = 1;
  gambit!.requestSlot = 2;
  obs.opponent.active[0]!.itemRemoved = true;
  const battle = buildSearchPosition(obs, opponentSets(), SEED);
  try {
    const choice = searchChoice(obs, action({ kind: 'switch', choice: 'switch 3', id: 'switch:3', targetIndex: 3 }));
    expect(battle.p2.active[0]?.item).toBe('');
    expect(battle.choose('p1', choice)).toBe(true);
    expect(battle.p1.choice.actions[0]?.target?.species.name).toBe('Gholdengo');
  } finally {
    battle.destroy();
  }
});
