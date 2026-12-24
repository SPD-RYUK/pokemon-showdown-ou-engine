import Showdown from 'pokemon-showdown';
import type { LegalAction, Observation, ObservedPokemon } from '../engine/types.js';
import {
  boostMultiplier,
  estimateMoveDamage,
  estimateProfileDamage,
  estimateStat,
  statValue,
  typeMultiplier,
  typesOf,
} from './damage.js';

const { Dex } = Showdown;

/**
 * Opt-in Gen5 C.1 minimal action encoder (GEN5_RESEARCH.md, section C).
 * Not wired into any pilot.
 *
 * One fixed-width, finite row per legal action. Inputs: the pinned Showdown
 * Dex, the LegalAction's kind/moveId/tera flag, the acting player's own
 * request-derived state and public opponent state. The encoder ignores
 * request slots, `targetIndex` positions, action ids, choice strings and
 * labels. A switch target resolves by `requestSlot` and is then described
 * by its content. Opponent Pokemon pass through `publicView`, so hidden
 * sets, stats, exact HP and an unrevealed Tera type cannot reach a feature.
 *
 * Identity features start with `id_`. Drop them to measure collisions
 * between semantically identical candidates.
 *
 * Documented limits (proxies, not simulator results):
 * - Damage uses `estimateMoveDamage`: own stats are exact. Opponent defence
 *   assumes 0 EVs and a neutral nature; opponent attack assumes 252 EVs. It
 *   ignores items, abilities, crits, screens, terrain and opponent Tera
 *   unless public. Rolls are 85-100%. Variable or fixed damage (Low Kick,
 *   Seismic Toss, Struggle) sets `mask_dmg_unknown` and zero damage.
 * - The KO proxy compares that interval against the public HP percentage.
 *   Accuracy is folded into the interval.
 * - Opponent speed is a range: 0 EV with a -Spe nature up to 252 EV with a
 *   +Spe nature. Public boosts, paralysis, Tailwind and a revealed Choice
 *   Scarf apply. An unrevealed Scarf and Trick Room are not modelled
 *   (Trick Room is not tracked in observations).
 * - Use current PP only from the matching private request slot, else mask it.
 * - Side conditions are presence-only, so Spikes layers are unknown
 *   (`mask_spikes_layers_unknown`).
 * - Status moves heal by Dex `heal`; other `heal`-flagged status moves are
 *   given 0.5. Hazard removal and item removal use fixed id lists.
 * - Species with alternate forms can share a Dex number in `id_species_num`.
 */

const TYPES = [
  'Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Fighting', 'Poison', 'Ground',
  'Flying', 'Psychic', 'Bug', 'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy',
] as const;

const HAZARD_SET = new Set(['stealthrock', 'spikes', 'toxicspikes', 'stickyweb']);
const HAZARD_REMOVE = new Set(['rapidspin', 'defog', 'courtchange', 'mortalspin', 'tidyup']);
const ITEM_REMOVAL = new Set(['knockoff', 'trick', 'switcheroo', 'thief', 'covet', 'corrosivegas']);
const HAZARD_CONDITION: Record<string, string> = {
  stealthrock: 'stealthrock',
  spikes: 'spikes',
  toxicspikes: 'toxicspikes',
  stickyweb: 'stickyweb',
};

export const GEN5_ACTION_NAMES: readonly string[] = [
  'kind_move',
  'kind_switch',
  'kind_team',
  'kind_wait',
  'is_struggle',
  'is_tera',
  // identity
  'id_move_num',
  'id_species_num',
  // masks for unknown information
  'mask_actor_known',
  'mask_opp_active',
  'mask_opp_item_unknown',
  'mask_opp_ability_unknown',
  'mask_opp_tera_unknown',
  'mask_opp_moves_unknown',
  'mask_opp_speed_estimated',
  'mask_dmg_unknown',
  'mask_pp_current_unknown',
  'mask_spikes_layers_unknown',
  // move semantics
  'move_cat_physical',
  'move_cat_special',
  'move_cat_status',
  'move_bp_scaled',
  'move_bp_variable',
  'move_priority_scaled',
  'move_accuracy',
  'move_never_miss',
  'move_max_pp_scaled',
  'move_pp_fraction',
  ...[...TYPES, 'Stellar'].map(type => `actor_tera_${type.toLowerCase()}`),
  'move_stab',
  'move_contact',
  'move_pivot',
  'move_force_switch',
  'move_lock',
  'move_recharge',
  'move_item_locks',
  'move_heal_frac',
  'move_drain_frac',
  'move_recoil_frac',
  'move_selfdestruct',
  'move_setup',
  'move_self_drop',
  'move_status_inflict',
  'move_hazard_set',
  'move_hazard_redundant',
  'move_hazard_remove',
  'move_hazard_remove_value',
  'move_protect',
  'move_item_removal',
  'move_opp_screen',
  ...TYPES.map(type => `move_type_${type.toLowerCase()}`),
  // matchup and damage proxy
  'move_eff_log2_scaled',
  'move_immune',
  'dmg_min_frac',
  'dmg_max_frac',
  'dmg_ko_prob',
  'def_opp_stab_eff_log2_scaled',
  'def_revealed_max_dmg_frac',
  'off_best_stab_eff_log2_scaled',
  'off_best_known_move_dmg_frac',
  'pool_off_stab_eff_mean',
  'pool_def_stab_eff_mean',
  // incoming Pokemon (switch / team)
  'incoming_hp_frac',
  'incoming_status_severity',
  ...TYPES.map(type => `incoming_type_${type.toLowerCase()}`),
  'entry_rocks_frac',
  'entry_spikes',
  'entry_toxic_spikes',
  'entry_sticky_web',
  // speed
  'speed_actor_scaled',
  'speed_faster_than_opp_min',
  'speed_faster_than_opp_max',
  // resources
  'own_tera_used',
  'opp_tera_used',
  'own_alive_frac',
  'opp_revealed_moves_frac',
];

const toId = (value: string | undefined): string => (value ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
const clip = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
const finite = (v: number): number => (Number.isFinite(v) ? v : 0);
const flag = (b: unknown): number => (b ? 1 : 0);

function effScaled(eff: number): number {
  if (eff <= 0) return -1;
  return clip(Math.log2(eff) / 2, -1, 1);
}

function statusSeverity(mon: ObservedPokemon | undefined): number {
  switch (toId(mon?.status)) {
    case 'slp':
    case 'frz':
      return 1;
    case 'par':
    case 'tox':
      return 0.8;
    case 'psn':
    case 'brn':
      return 0.6;
    default:
      return 0;
  }
}

/** The opponent as a player may see it: public fields only. */
function publicView(mon: ObservedPokemon): ObservedPokemon {
  const view: ObservedPokemon = {
    ident: mon.ident,
    species: mon.species,
    level: mon.level,
    gender: mon.gender,
    hpPercent: mon.hpPercent,
    hpText: mon.hpText,
    status: mon.status,
    fainted: mon.fainted,
    active: mon.active,
    boosts: { ...mon.boosts },
    revealedMoves: [...mon.revealedMoves],
    terastallized: mon.terastallized,
  };
  if (mon.revealedItem) view.revealedItem = mon.revealedItem;
  if (mon.itemRemoved) view.itemRemoved = true;
  if (mon.revealedAbility) view.revealedAbility = mon.revealedAbility;
  if (mon.terastallized && mon.teraType) view.teraType = mon.teraType;
  return view;
}

/** Held item id visible to this player, '' when absent or unknown. */
function heldItem(mon: ObservedPokemon, ownSide: boolean): string {
  if (mon.itemRemoved) return '';
  return toId(ownSide ? (mon.item ?? mon.revealedItem) : mon.revealedItem);
}

function resolveIncoming(observation: Observation, action: LegalAction): ObservedPokemon | undefined {
  if (action.targetIndex === undefined) return undefined;
  const roster = observation.self.roster;
  if (roster.some(mon => mon.requestSlot !== undefined)) {
    return roster.find(mon => mon.requestSlot === action.targetIndex);
  }
  // Slotless synthetic branch states are built in side order.
  return roster[action.targetIndex - 1];
}

function stabTypes(mon: ObservedPokemon): string[] {
  return [...Dex.species.get(mon.species).types];
}

/** Best type multiplier of any `attackTypes` entry into `defenderTypes`. */
function bestEff(attackTypes: readonly string[], defenderTypes: string[]): number {
  let best = 0;
  for (const type of attackTypes) best = Math.max(best, typeMultiplier(type, defenderTypes));
  return best;
}

function effectiveSpeed(stat: number, mon: ObservedPokemon, item: string, tailwind: boolean): number {
  let speed = stat * boostMultiplier(clip(mon.boosts.spe ?? 0, -6, 6));
  if (toId(mon.status) === 'par') speed *= 0.5;
  if (item === 'choicescarf') speed *= 1.5;
  if (tailwind) speed *= 2;
  return speed;
}

function sideHas(observation: Observation, player: string, condition: string): boolean {
  const side = observation.field.sides[player as 'p1' | 'p2'] ?? [];
  return side.some(name => toId(name) === condition);
}

function selfBoosts(move: ReturnType<typeof Dex.moves.get>): Record<string, number> {
  const total: Record<string, number> = {};
  const add = (boosts: Record<string, number> | undefined | null) => {
    for (const [stat, value] of Object.entries(boosts ?? {})) total[stat] = (total[stat] ?? 0) + (value ?? 0);
  };
  if (move.target === 'self') add(move.boosts as Record<string, number> | undefined);
  add(move.self?.boosts as Record<string, number> | undefined);
  const secondary = move.secondary;
  if (secondary && secondary.chance === 100) add(secondary.self?.boosts as Record<string, number> | undefined);
  return total;
}

export function encodeGen5Action(observation: Observation, action: LegalAction): number[] {
  const f: Record<string, number> = {};
  const me = observation.player;
  const foe = me === 'p1' ? 'p2' : 'p1';
  const isMove = action.kind === 'move';
  const isSwitch = action.kind === 'switch' || action.kind === 'team';
  const tera = isMove && action.tera === true;

  f.kind_move = flag(isMove);
  f.kind_switch = flag(action.kind === 'switch');
  f.kind_team = flag(action.kind === 'team');
  f.kind_wait = flag(action.kind === 'wait' || action.kind === 'pass');
  f.is_tera = flag(tera);

  const rawOpp = observation.opponent.active.find(mon => !mon.fainted && mon.hpPercent > 0);
  const opp = rawOpp ? publicView(rawOpp) : undefined;
  const pool = observation.opponent.revealed.filter(mon => !mon.fainted).map(publicView);
  const actor = isMove ? observation.self.active[0] : isSwitch ? resolveIncoming(observation, action) : undefined;

  if (actor?.teraType) f[`actor_tera_${toId(actor.teraType)}`] = 1;
  f.mask_actor_known = flag(actor);
  f.mask_opp_active = flag(opp);
  if (opp) {
    f.mask_opp_item_unknown = flag(!opp.revealedItem && !opp.itemRemoved);
    f.mask_opp_ability_unknown = flag(!opp.revealedAbility);
    f.mask_opp_tera_unknown = flag(!opp.terastallized);
    f.mask_opp_speed_estimated = 1;
    f.opp_revealed_moves_frac = clip(opp.revealedMoves.length / 4, 0, 1);
  }
  f.own_tera_used = flag(observation.self.roster.some(mon => mon.terastallized));
  f.opp_tera_used = flag(observation.opponent.revealed.some(mon => mon.terastallized));
  const roster = observation.self.roster;
  f.own_alive_frac = roster.length ? roster.filter(mon => !mon.fainted).length / 6 : 0;

  const actorTypes = actor ? typesOf(actor, tera) : [];

  // Defensive and offensive type matchups for whichever Pokemon acts.
  if (actor && opp) {
    f.def_opp_stab_eff_log2_scaled = effScaled(bestEff(typesOf(opp), actorTypes));
    f.off_best_stab_eff_log2_scaled = effScaled(bestEff(actorTypes, typesOf(opp)));
    const defender: ObservedPokemon = tera ? { ...actor, terastallized: true } : actor;
    let revealedMax = 0;
    let anyDamaging = false;
    for (const moveId of opp.revealedMoves) {
      const move = Dex.moves.get(moveId);
      if (!move.exists || move.category === 'Status') continue;
      anyDamaging = true;
      const estimate = estimateMoveDamage({ attacker: opp, defender, moveId, field: observation.field });
      revealedMax = Math.max(revealedMax, estimate.maxPercent);
    }
    f.mask_opp_moves_unknown = flag(!anyDamaging);
    f.def_revealed_max_dmg_frac = clip(revealedMax / 100, 0, 2);
  } else if (opp) {
    f.mask_opp_moves_unknown = 1;
  }
  if (actor && pool.length) {
    let off = 0;
    let def = 0;
    for (const other of pool) {
      off += effScaled(bestEff(actorTypes, typesOf(other)));
      def += effScaled(bestEff(stabTypes(other), actorTypes));
    }
    f.pool_off_stab_eff_mean = off / pool.length;
    f.pool_def_stab_eff_mean = def / pool.length;
  }

  // Speed: own exact stat against the public opponent range.
  if (actor) {
    const ownItem = heldItem(actor, true);
    const ownTailwind = sideHas(observation, me, 'tailwind');
    const speedSource = isSwitch ? { ...actor, boosts: {} } : actor;
    const ownSpeed = effectiveSpeed(estimateStat(speedSource, 'spe', true), speedSource, ownItem, ownTailwind);
    f.speed_actor_scaled = clip(ownSpeed / 500, 0, 4);
    if (opp) {
      const base = Dex.species.get(opp.species).baseStats.spe;
      const level = opp.level || 100;
      const oppItem = heldItem(opp, false);
      const oppTailwind = sideHas(observation, foe, 'tailwind');
      const minSpeed = effectiveSpeed(Math.floor(statValue(base, level, 0, false) * 0.9), opp, oppItem, oppTailwind);
      const maxSpeed = effectiveSpeed(Math.floor(statValue(base, level, 252, false) * 1.1), opp, oppItem, oppTailwind);
      f.speed_faster_than_opp_min = flag(ownSpeed > minSpeed);
      f.speed_faster_than_opp_max = flag(ownSpeed > maxSpeed);
    }
  }

  if (isMove) encodeMove(f, observation, action, actor, opp, tera, me, foe);
  if (isSwitch && actor) encodeIncoming(f, observation, actor, opp, me);

  return GEN5_ACTION_NAMES.map(name => finite(f[name] ?? 0));
}

function encodeMove(
  f: Record<string, number>,
  observation: Observation,
  action: LegalAction,
  actor: ObservedPokemon | undefined,
  opp: ObservedPokemon | undefined,
  tera: boolean,
  me: string,
  foe: string,
): void {
  f.mask_pp_current_unknown = 1;
  const move = action.moveId ? Dex.moves.get(action.moveId) : undefined;
  if (!move || !move.exists) {
    f.is_struggle = flag(!action.moveId);
    f.mask_dmg_unknown = 1;
    return;
  }
  f.id_move_num = move.num / 1000;
  const pp = actor?.movePP?.[(action.targetIndex ?? 0) - 1];
  if (pp && toId(pp.id) === move.id && Number.isInteger(pp.pp) && Number.isInteger(pp.maxpp) &&
      pp.maxpp > 0 && pp.pp >= 0 && pp.pp <= pp.maxpp) {
    f.mask_pp_current_unknown = 0;
    f.move_pp_fraction = pp.pp / pp.maxpp;
  }
  const blast = move.id === 'terablast' && actor && (tera || actor.terastallized);
  const type = blast ? actor.teraType ?? move.type : move.type;
  const physicalBlast = blast && estimateStat(actor, 'atk', true) * boostMultiplier(actor.boosts.atk ?? 0) >
    estimateStat(actor, 'spa', true) * boostMultiplier(actor.boosts.spa ?? 0);
  const category = physicalBlast ? 'Physical' : move.category;
  f.move_cat_physical = flag(category === 'Physical');
  f.move_cat_special = flag(category === 'Special');
  f.move_cat_status = flag(category === 'Status');
  const variable = category !== 'Status' && (move.basePower <= 0 || (move.id !== 'terablast' && Boolean(move.basePowerCallback)));
  f.move_bp_scaled = clip(move.basePower / 150, 0, 2);
  f.move_bp_variable = flag(variable);
  f.move_priority_scaled = clip(move.priority / 5, -1, 1);
  f.move_never_miss = flag(move.accuracy === true);
  f.move_accuracy = move.accuracy === true ? 1 : move.accuracy / 100;
  f.move_max_pp_scaled = (move.noPPBoosts ? move.pp : Math.floor((move.pp * 8) / 5)) / 64;
  f.move_contact = flag(move.flags.contact);
  f.move_pivot = flag(move.selfSwitch);
  f.move_force_switch = flag(move.forceSwitch);
  f.move_lock = flag(move.self?.volatileStatus === 'lockedmove');
  f.move_recharge = flag(move.flags.recharge);
  f.move_selfdestruct = flag(move.selfdestruct);
  f.move_protect = flag(move.stallingMove);
  f.move_status_inflict = flag(move.status);
  f.move_item_removal = flag(ITEM_REMOVAL.has(move.id));
  if (move.heal) f.move_heal_frac = move.heal[0] / move.heal[1];
  else if (category === 'Status' && move.flags.heal) f.move_heal_frac = 0.5;
  if (move.drain) f.move_drain_frac = move.drain[0] / move.drain[1];
  if (move.recoil) f.move_recoil_frac = move.recoil[0] / move.recoil[1];
  else if (move.mindBlownRecoil) f.move_recoil_frac = 0.5;

  const boosts = selfBoosts(move);
  let up = 0;
  let down = 0;
  for (const value of Object.values(boosts)) {
    if (value > 0) up += value;
    else down -= value;
  }
  f.move_setup = clip(up / 6, 0, 1);
  f.move_self_drop = clip(down / 6, 0, 1);

  const hazard = move.sideCondition ? toId(move.sideCondition) : '';
  if (HAZARD_SET.has(hazard)) {
    f.move_hazard_set = 1;
    const present = sideHas(observation, foe, HAZARD_CONDITION[hazard]!);
    const stackable = hazard === 'spikes' || hazard === 'toxicspikes';
    f.move_hazard_redundant = flag(present && !stackable);
    if (stackable && present) f.mask_spikes_layers_unknown = 1;
  }
  if (HAZARD_REMOVE.has(move.id)) {
    f.move_hazard_remove = 1;
    const own = Object.values(HAZARD_CONDITION).filter(condition => sideHas(observation, me, condition)).length;
    f.move_hazard_remove_value = own / 4;
  }
  if (category === 'Physical') {
    f.move_opp_screen = flag(sideHas(observation, foe, 'reflect') || sideHas(observation, foe, 'auroraveil'));
  } else if (category === 'Special') {
    f.move_opp_screen = flag(sideHas(observation, foe, 'lightscreen') || sideHas(observation, foe, 'auroraveil'));
  }
  const typeIndex = TYPES.indexOf(type as (typeof TYPES)[number]);
  if (typeIndex >= 0) f[`move_type_${TYPES[typeIndex]!.toLowerCase()}`] = 1;

  if (actor) {
    const effectiveTera = tera || actor.terastallized ? actor.teraType : undefined;
    f.move_stab = flag(stabTypes(actor).includes(type) || effectiveTera === type);
    const item = heldItem(actor, true);
    f.move_item_locks = flag(item.startsWith('choice'));
  }

  if (!actor || !opp) {
    f.mask_dmg_unknown = flag(category !== 'Status');
    return;
  }
  const eff = typeMultiplier(type, typesOf(opp));
  if (category !== 'Status') {
    f.move_eff_log2_scaled = effScaled(eff);
    f.move_immune = flag(eff === 0);
  }
  if (variable || (blast && (!actor.teraType || type === 'Stellar'))) {
    f.mask_dmg_unknown = 1;
    return;
  }
  const estimate = estimateProfileDamage({
    attacker: actor, defender: opp, field: observation.field, tera,
    profile: { type, category, basePower: move.basePower, accuracy: f.move_accuracy! * 100,
      multihit: move.multihit as number | [number, number] | undefined },
  });
  f.dmg_min_frac = clip(estimate.minPercent / 100, 0, 2);
  f.dmg_max_frac = clip(estimate.maxPercent / 100, 0, 2);
  f.dmg_ko_prob = estimate.koProb;
}

function encodeIncoming(
  f: Record<string, number>,
  observation: Observation,
  incoming: ObservedPokemon,
  opp: ObservedPokemon | undefined,
  me: string,
): void {
  const species = Dex.species.get(incoming.species);
  if (species.exists) f.id_species_num = species.num / 1100;
  f.incoming_hp_frac = clip(incoming.hpPercent / 100, 0, 1);
  f.incoming_status_severity = statusSeverity(incoming);
  const types = typesOf(incoming);
  for (const type of types) {
    if ((TYPES as readonly string[]).includes(type)) f[`incoming_type_${type.toLowerCase()}`] = 1;
  }

  const item = heldItem(incoming, true);
  const boots = item === 'heavydutyboots';
  const grounded = !types.includes('Flying') && toId(incoming.ability) !== 'levitate' && item !== 'airballoon';
  const takesDamage = !boots && toId(incoming.ability) !== 'magicguard';
  if (takesDamage && sideHas(observation, me, 'stealthrock')) f.entry_rocks_frac = typeMultiplier('Rock', types) / 8;
  if (sideHas(observation, me, 'spikes')) {
    f.mask_spikes_layers_unknown = 1;
    f.entry_spikes = flag(takesDamage && grounded);
  }
  if (sideHas(observation, me, 'toxicspikes')) {
    const immune = types.includes('Poison') || types.includes('Steel') || Boolean(toId(incoming.status));
    f.entry_toxic_spikes = flag(!boots && grounded && !immune);
  }
  if (sideHas(observation, me, 'stickyweb')) f.entry_sticky_web = flag(!boots && grounded);

  if (opp) {
    let best = 0;
    for (const moveId of incoming.moves ?? []) {
      const move = Dex.moves.get(moveId);
      if (!move.exists || move.category === 'Status' || move.basePower <= 0 || move.basePowerCallback) continue;
      const estimate = estimateMoveDamage({ attacker: incoming, defender: opp, moveId, field: observation.field });
      best = Math.max(best, estimate.maxPercent);
    }
    f.off_best_known_move_dmg_frac = clip(best / 100, 0, 2);
  }
}
