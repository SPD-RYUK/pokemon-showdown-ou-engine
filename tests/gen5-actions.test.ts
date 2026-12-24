import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { GEN5_ACTION_NAMES, encodeGen5Action } from '../src/policies/gen5-actions.js';

const col = (row: readonly number[], name: string): number => {
  const index = GEN5_ACTION_NAMES.indexOf(name);
  if (index < 0) throw new Error(`unknown feature ${name}`);
  return row[index]!;
};

const mon = (ident: string, species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident,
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
});

const own = (species: string, slot: number, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon =>
  mon(`p1: ${species}`, species, { requestSlot: slot, ...overrides });

const moveAction = (moveId: string, slot: number, tera = false): LegalAction => ({
  id: `move:${slot}${tera ? ':tera' : ''}`,
  kind: 'move',
  choice: `move ${slot}${tera ? ' terastallize' : ''}`,
  label: moveId,
  moveId,
  targetIndex: slot,
  ...(tera ? { tera: true } : {}),
});

const switchAction = (slot: number, kind: 'switch' | 'team' = 'switch'): LegalAction => ({
  id: `${kind}:${slot}`,
  kind,
  choice: `${kind} ${slot}`,
  label: `Switch ${slot}`,
  targetIndex: slot,
});

const dragapultStats = { atk: 339, def: 186, spa: 236, spd: 186, spe: 421 };

function baseObservation(overrides: {
  roster?: ObservedPokemon[];
  opponent?: ObservedPokemon | null;
  sides?: { p1: string[]; p2: string[] };
} = {}): Observation {
  const active = own('Dragapult', 1, {
    active: true,
    stats: dragapultStats,
    hp: 317,
    maxHp: 317,
    moves: ['dragondarts', 'uturn', 'willowisp', 'shadowball'],
    item: 'choiceband',
    teraType: 'Normal',
  });
  const roster = overrides.roster ?? [
    active,
    own('Great Tusk', 2, { stats: { atk: 361, def: 299, spa: 127, spd: 141, spe: 289 }, hp: 300, maxHp: 371, hpPercent: 81 }),
    own('Volcarona', 3, { stats: { atk: 156, def: 166, spa: 369, spd: 309, spe: 299 }, item: 'leftovers' }),
    own('Corviknight', 4, { stats: { atk: 271, def: 339, spa: 146, spd: 207, spe: 170 }, item: 'heavydutyboots' }),
    own('Hatterene', 5, { stats: { atk: 216, def: 226, spa: 386, spd: 256, spe: 96 } }),
  ];
  const opponent =
    overrides.opponent === undefined
      ? mon('p2: Gholdengo', 'Gholdengo', { active: true, revealedMoves: ['shadowball'] })
      : overrides.opponent;
  return {
    battleId: 'gen5-actions-test',
    turn: 4,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: roster.filter(m => m.active), bench: roster.filter(m => !m.active), roster },
    opponent: { active: opponent ? [opponent] : [], revealed: opponent ? [opponent] : [] },
    field: { weather: '', terrain: '', sides: overrides.sides ?? { p1: [], p2: [] } },
    history: [],
  };
}

describe('Gen5 action schema', () => {
  it('has unique names, fixed width and finite values for every action kind', () => {
    expect(new Set(GEN5_ACTION_NAMES).size).toBe(GEN5_ACTION_NAMES.length);
    const obs = baseObservation();
    const actions: LegalAction[] = [
      moveAction('dragondarts', 1),
      moveAction('uturn', 2, true),
      { id: 'move:struggle', kind: 'move', choice: 'move 1', label: 'Struggle', targetIndex: 1 },
      switchAction(3),
      switchAction(2, 'team'),
      { id: 'wait', kind: 'wait', choice: '', label: 'Wait' },
    ];
    for (const action of actions) {
      const row = encodeGen5Action(obs, action);
      expect(row).toHaveLength(GEN5_ACTION_NAMES.length);
      expect(row.every(Number.isFinite)).toBe(true);
    }
  });

  it('names no slot or label inputs and prefixes identity features with id_', () => {
    for (const name of GEN5_ACTION_NAMES) {
      expect(name).not.toMatch(/slot|label|index|choice/);
    }
    const identity = GEN5_ACTION_NAMES.filter(name => name.startsWith('id_'));
    expect(identity).toEqual(expect.arrayContaining(['id_move_num', 'id_species_num']));
    expect(GEN5_ACTION_NAMES.some(name => /num$/.test(name) && !name.startsWith('id_'))).toBe(false);
  });
});

describe('Gen5 move semantics', () => {
  const obs = baseObservation();
  const row = (moveId: string, tera = false) => encodeGen5Action(obs, moveAction(moveId, 1, tera));

  it('marks move roles from the pinned Dex', () => {
    expect(col(row('recover'), 'move_heal_frac')).toBeCloseTo(0.5);
    expect(col(row('drainpunch'), 'move_drain_frac')).toBeCloseTo(0.5);
    expect(col(row('swordsdance'), 'move_setup')).toBeGreaterThan(0);
    expect(col(row('closecombat'), 'move_self_drop')).toBeGreaterThan(0);
    expect(col(row('stealthrock'), 'move_hazard_set')).toBe(1);
    expect(col(row('rapidspin'), 'move_hazard_remove')).toBe(1);
    expect(col(row('uturn'), 'move_pivot')).toBe(1);
    expect(col(row('protect'), 'move_protect')).toBe(1);
    expect(col(row('outrage'), 'move_lock')).toBe(1);
    expect(col(row('willowisp'), 'move_status_inflict')).toBe(1);
    expect(col(row('knockoff'), 'move_item_removal')).toBe(1);
    expect(col(row('dragontail'), 'move_force_switch')).toBe(1);
    expect(col(row('extremespeed'), 'move_priority_scaled')).toBeGreaterThan(0);
    expect(col(row('uturn'), 'move_contact')).toBe(1);
    expect(col(row('shadowball'), 'move_cat_special')).toBe(1);
    expect(col(row('recover'), 'move_cat_status')).toBe(1);
    expect(col(row('dragondarts'), 'move_stab')).toBe(1);
    // Own held Choice Band locks every move.
    expect(col(row('shadowball'), 'move_item_locks')).toBe(1);
    // Current PP is not in an observation.
    expect(col(row('shadowball'), 'mask_pp_current_unknown')).toBe(1);
    expect(col(row('shadowball'), 'id_move_num')).not.toBe(col(row('dragondarts'), 'id_move_num'));
  });

  it('encodes type matchup against the visible opponent active', () => {
    // Gholdengo is Steel/Ghost: Shadow Ball is super effective, Dragon Darts resisted.
    expect(col(row('shadowball'), 'move_eff_log2_scaled')).toBeGreaterThan(0);
    expect(col(row('dragondarts'), 'move_eff_log2_scaled')).toBeLessThan(0);
    const normal = encodeGen5Action(obs, moveAction('bodyslam', 1));
    expect(col(normal, 'move_immune')).toBe(1);
    expect(col(normal, 'dmg_max_frac')).toBe(0);
  });

  it('gives a damage interval and KO proxy, with an unknown mask where the estimate is unsupported', () => {
    const healthy = row('shadowball');
    expect(col(healthy, 'mask_dmg_unknown')).toBe(0);
    expect(col(healthy, 'dmg_max_frac')).toBeGreaterThan(col(healthy, 'dmg_min_frac'));
    expect(col(healthy, 'dmg_min_frac')).toBeGreaterThan(0);

    const weak = baseObservation({
      opponent: mon('p2: Gholdengo', 'Gholdengo', { active: true, hpPercent: 1, hpText: '1/100' }),
    });
    expect(col(encodeGen5Action(weak, moveAction('shadowball', 1)), 'dmg_ko_prob')).toBe(1);
    expect(col(row('lowkick'), 'mask_dmg_unknown')).toBe(1);
    expect(col(row('recover'), 'mask_dmg_unknown')).toBe(0);

    const noOpponent = baseObservation({ opponent: null });
    const blind = encodeGen5Action(noOpponent, moveAction('shadowball', 1));
    expect(col(blind, 'mask_opp_active')).toBe(0);
    expect(col(blind, 'mask_dmg_unknown')).toBe(1);
    expect(col(blind, 'dmg_ko_prob')).toBe(0);
  });

  it('encodes Tera resource and the Tera type change', () => {
    const plain = row('facade');
    const tera = row('facade', true);
    expect(col(plain, 'is_tera')).toBe(0);
    expect(col(tera, 'is_tera')).toBe(1);
    expect(col(plain, 'move_stab')).toBe(0);
    expect(col(tera, 'move_stab')).toBe(1);
    expect(col(tera, 'own_tera_used')).toBe(0);
    expect(col(tera, 'mask_opp_tera_unknown')).toBe(1);
    // Tera Normal removes Dragapult's Ghost weakness to Gholdengo's STAB.
    expect(col(tera, 'def_opp_stab_eff_log2_scaled')).toBeLessThan(col(plain, 'def_opp_stab_eff_log2_scaled'));
  });

  it('encodes speed from own exact stats against an opponent range', () => {
    const fast = row('shadowball');
    expect(col(fast, 'speed_faster_than_opp_min')).toBe(1);
    expect(col(fast, 'speed_faster_than_opp_max')).toBe(1);
    expect(col(fast, 'mask_opp_speed_estimated')).toBe(1);
    const tailwind = baseObservation({ sides: { p1: [], p2: ['Tailwind'] } });
    const slowed = encodeGen5Action(tailwind, moveAction('shadowball', 1));
    expect(col(slowed, 'speed_faster_than_opp_min')).toBe(1);
    expect(col(slowed, 'speed_faster_than_opp_max')).toBe(0);
  });
});

describe('Gen5 switch semantics', () => {
  it('prices hazards on entry with type, grounding and known boots', () => {
    const obs = baseObservation({ sides: { p1: ['Stealth Rock', 'Spikes'], p2: [] } });
    const tusk = encodeGen5Action(obs, switchAction(2));
    const volcarona = encodeGen5Action(obs, switchAction(3));
    const corviknight = encodeGen5Action(obs, switchAction(4));
    expect(col(tusk, 'entry_rocks_frac')).toBeCloseTo(0.03125);
    expect(col(volcarona, 'entry_rocks_frac')).toBeCloseTo(0.5);
    expect(col(corviknight, 'entry_rocks_frac')).toBe(0);
    expect(col(tusk, 'entry_spikes')).toBe(1);
    expect(col(volcarona, 'entry_spikes')).toBe(1);
    expect(col(corviknight, 'entry_spikes')).toBe(0);
    expect(col(tusk, 'mask_spikes_layers_unknown')).toBe(1);
    expect(col(tusk, 'incoming_hp_frac')).toBeCloseTo(0.81);
    expect(col(tusk, 'kind_switch')).toBe(1);
    expect(col(tusk, 'id_species_num')).not.toBe(col(volcarona, 'id_species_num'));
  });

  it('encodes defensive and offensive matchups for the incoming Pokemon', () => {
    const obs = baseObservation();
    const tusk = encodeGen5Action(obs, switchAction(2));
    const hatterene = encodeGen5Action(obs, switchAction(5));
    // Gholdengo's Steel and Ghost STABs are both super effective on Psychic/Fairy Hatterene.
    expect(col(hatterene, 'def_opp_stab_eff_log2_scaled')).toBeGreaterThan(col(tusk, 'def_opp_stab_eff_log2_scaled'));
    expect(col(hatterene, 'def_revealed_max_dmg_frac')).toBeGreaterThan(col(tusk, 'def_revealed_max_dmg_frac'));
    expect(col(tusk, 'mask_opp_moves_unknown')).toBe(0);
    expect(col(tusk, 'def_revealed_max_dmg_frac')).toBeGreaterThan(0);
    // Great Tusk's Ground STAB hits Gholdengo super effectively.
    expect(col(tusk, 'off_best_stab_eff_log2_scaled')).toBeGreaterThan(0);
  });

  it('masks an unresolvable switch target instead of guessing', () => {
    const row = encodeGen5Action(baseObservation(), switchAction(6));
    expect(col(row, 'mask_actor_known')).toBe(0);
    expect(row.every(Number.isFinite)).toBe(true);
  });
});

describe('Gen5 slot invariance', () => {
  it('gives the same row for the same move in a different request slot', () => {
    const obs = baseObservation();
    expect(encodeGen5Action(obs, moveAction('shadowball', 1))).toEqual(
      encodeGen5Action(obs, moveAction('shadowball', 4)),
    );
  });

  it('gives the same row for the same Pokemon after reordering request slots and roster', () => {
    const first = baseObservation();
    const reordered = first.self.roster.map(m => ({ ...m }));
    const slotOf: Record<string, number> = { Dragapult: 4, 'Great Tusk': 3, Volcarona: 1, Corviknight: 2, Hatterene: 5 };
    for (const m of reordered) m.requestSlot = slotOf[m.species]!;
    reordered.reverse();
    const second = baseObservation({ roster: reordered });
    for (const species of ['Great Tusk', 'Volcarona', 'Corviknight', 'Hatterene']) {
      const a = encodeGen5Action(first, switchAction(first.self.roster.find(m => m.species === species)!.requestSlot!));
      const b = encodeGen5Action(second, switchAction(slotOf[species]!));
      expect(b).toEqual(a);
    }
    expect(encodeGen5Action(second, moveAction('shadowball', 2))).toEqual(
      encodeGen5Action(first, moveAction('shadowball', 4)),
    );
  });

  it('resolves slotless synthetic states by position', () => {
    const obs = baseObservation();
    const slotless = obs.self.roster.map(({ requestSlot: _slot, ...rest }) => rest as ObservedPokemon);
    const synthetic = baseObservation({ roster: slotless });
    expect(encodeGen5Action(synthetic, switchAction(2))).toEqual(encodeGen5Action(obs, switchAction(2)));
  });
});

describe('Gen5 leakage', () => {
  it('ignores hidden opponent fields and unrevealed Tera type', () => {
    const publicObs = baseObservation();
    const leaked = baseObservation({
      opponent: mon('p2: Gholdengo', 'Gholdengo', {
        active: true,
        revealedMoves: ['shadowball'],
        moves: ['makeitrain', 'shadowball', 'nastyplot', 'recover'],
        item: 'choicescarf',
        ability: 'goodasgold',
        stats: { hp: 999, atk: 999, def: 999, spa: 999, spd: 999, spe: 999 },
        hp: 1,
        maxHp: 999,
        requestSlot: 1,
        teraType: 'Fairy',
      }),
    });
    const actions = [moveAction('shadowball', 1), moveAction('facade', 2, true), switchAction(2), switchAction(5)];
    for (const action of actions) {
      expect(encodeGen5Action(leaked, action)).toEqual(encodeGen5Action(publicObs, action));
    }
  });

  it('ignores action id, choice and label text', () => {
    const obs = baseObservation();
    const base = moveAction('shadowball', 1);
    const renamed: LegalAction = { ...base, id: 'x', choice: 'move 3', label: 'Make It Rain (Tera Steel)' };
    expect(encodeGen5Action(obs, renamed)).toEqual(encodeGen5Action(obs, base));
  });

  it('reads public reveals: a revealed scarf flips the unknown-item mask', () => {
    const unknown = encodeGen5Action(baseObservation(), moveAction('shadowball', 1));
    const revealed = encodeGen5Action(
      baseObservation({
        opponent: mon('p2: Gholdengo', 'Gholdengo', { active: true, revealedItem: 'Choice Scarf' }),
      }),
      moveAction('shadowball', 1),
    );
    expect(col(unknown, 'mask_opp_item_unknown')).toBe(1);
    expect(col(revealed, 'mask_opp_item_unknown')).toBe(0);
    expect(col(revealed, 'speed_faster_than_opp_max')).toBe(0);
  });
});

it('uses exact own PP only if request slot and move identity agree, and encodes own Tera type', () => {
  const obs = baseObservation();
  obs.self.active[0]!.movePP = [{id:'shadowball',pp:1,maxpp:24}];
  const row = encodeGen5Action(obs, moveAction('shadowball',1,true));
  expect(col(row,'move_pp_fraction')).toBeCloseTo(1/24);
  expect(col(row,'mask_pp_current_unknown')).toBe(0);
  expect(col(row,'actor_tera_normal')).toBe(1);
  expect(col(encodeGen5Action(obs,moveAction('uturn',1)),'mask_pp_current_unknown')).toBe(1);
});

it('does not charge entry damage against known Magic Guard', () => {
  const obs = baseObservation({sides:{p1:['stealthrock','spikes'],p2:[]}});
  const target = obs.self.roster.find(x => x.requestSlot === 2)!;
  target.ability = 'magicguard';
  const row = encodeGen5Action(obs,switchAction(2));
  expect(col(row,'entry_rocks_frac')).toBe(0);
  expect(col(row,'entry_spikes')).toBe(0);
});

it('uses the transformed Tera Blast type and stronger offensive stat', () => {
  const obs = baseObservation();
  obs.self.active[0]!.teraType = 'Fire';
  const row = encodeGen5Action(obs, moveAction('terablast', 1, true));
  expect(col(row,'move_type_fire')).toBe(1);
  expect(col(row,'move_cat_physical')).toBe(1);
  expect(col(row,'move_immune')).toBe(0);
  expect(col(row,'dmg_max_frac')).toBeGreaterThan(0);
});

it('does not assume a stackable hazard is full from presence alone', () => {
  const obs = baseObservation({sides:{p1:[],p2:['Spikes','Stealth Rock']}});
  expect(col(encodeGen5Action(obs,moveAction('spikes',1)),'move_hazard_redundant')).toBe(0);
  expect(col(encodeGen5Action(obs,moveAction('stealthrock',1)),'move_hazard_redundant')).toBe(1);
});
