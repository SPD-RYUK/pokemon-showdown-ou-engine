import Showdown from 'pokemon-showdown';
import type { FieldObservation, ObservedPokemon } from '../engine/types.js';

const { Dex } = Showdown;

export type StatId = 'hp' | 'atk' | 'def' | 'spa' | 'spd' | 'spe';

const LEVEL = 100;

/** Gen 9 stat formula with IV 31 and no nature, so estimates are monotone. */
export function statValue(base: number, level: number, ev: number, isHp: boolean): number {
  const iv = 31;
  const core = Math.floor(((2 * base + iv + Math.floor(ev / 4)) * level) / 100);
  return isHp ? core + level + 10 : core + 5;
}

function baseStats(species: string): Record<StatId, number> {
  const stats = Dex.species.get(species).baseStats;
  return { hp: stats.hp, atk: stats.atk, def: stats.def, spa: stats.spa, spd: stats.spd, spe: stats.spe };
}

/**
 * A stat for a Pokemon. Own-team stats come from the request; opponents are
 * estimated from base stats (attackers assumed invested, defenders assumed
 * uninvested) so hidden EVs never leak into a policy.
 */
export function estimateStat(mon: ObservedPokemon, stat: StatId, invested: boolean): number {
  const known = mon.stats?.[stat];
  if (known) return known;
  return statValue(baseStats(mon.species)[stat], mon.level || LEVEL, invested ? 252 : 0, stat === 'hp');
}

/**
 * Estimated maximum HP for a Pokemon from visible inputs only.
 *
 * Own-side request stats are exact. Opponent public conditions are
 * percentages (`50/100`): the denominator is not a max HP, so it is ignored
 * and the species formula (invested) is used instead.
 */
export function estimatedMaxHp(mon: ObservedPokemon): number {
  if (mon.maxHp !== undefined) return mon.maxHp;
  const known = mon.stats?.hp;
  if (known) return known;
  return estimateStat(mon, 'hp', true);
}

/** Estimated remaining HP: exact numerator when known, else estimated max scaled by the visible HP percentage. */
export function remainingHpEstimate(mon: ObservedPokemon): number {
  if (mon.hp !== undefined) return mon.hp;
  const percent = Math.max(0, Math.min(100, mon.hpPercent));
  return (estimatedMaxHp(mon) * percent) / 100;
}

function boostMultiplier(boost = 0): number {
  return boost >= 0 ? (2 + boost) / 2 : 2 / (2 - boost);
}

export { boostMultiplier };

export function typesOf(mon: ObservedPokemon, tera = false): string[] {
  if ((tera || mon.terastallized) && mon.teraType) return [mon.teraType];
  return [...Dex.species.get(mon.species).types];
}

/** Damage multiplier from the type chart, including immunities. */
export function typeMultiplier(moveType: string, defenderTypes: string[]): number {
  if (!Dex.getImmunity(moveType, defenderTypes)) return 0;
  return Math.pow(2, Dex.getEffectiveness(moveType, defenderTypes));
}

/**
 * STAB multiplier with Terastallization, per pinned Showdown mechanics:
 * matching both original and Tera type is 2x; a move matching either the
 * original types (retained after Terastallizing) or the Tera type is 1.5x.
 */
function stabMultiplier(originalTypes: readonly string[], moveType: string, effectiveTeraType?: string): number {
  const originalStab = originalTypes.includes(moveType);
  const teraStab = effectiveTeraType !== undefined && effectiveTeraType === moveType;
  if (originalStab && teraStab) return 2;
  if (originalStab || teraStab) return 1.5;
  return 1;
}

export interface DamageEstimate {
  /** Expected damage as a percentage of the defender's max HP (average roll, accuracy-weighted). */
  percent: number;
  /** Best-roll damage percentage. */
  maxPercent: number;
  /** Worst-roll damage percentage. */
  minPercent: number;
  /** Probability the move KOs the defender right now, in 0..1. */
  koProb: number;
  typeMultiplier: number;
}

const ZERO: DamageEstimate = { percent: 0, maxPercent: 0, minPercent: 0, koProb: 0, typeMultiplier: 0 };

export interface MoveProfile {
  type: string;
  basePower: number;
  category: 'Physical' | 'Special' | 'Status';
  accuracy: number;
  multihit?: number | [number, number];
}

/**
 * Heuristic single-move damage estimate for policy scoring (not the simulator).
 * Takes a move profile so callers can also price an assumed/unknown move.
 */
export function estimateProfileDamage(params: {
  attacker: ObservedPokemon;
  defender: ObservedPokemon;
  profile: MoveProfile;
  field: FieldObservation;
  tera?: boolean;
}): DamageEstimate {
  const { profile } = params;
  if (profile.category === 'Status' || profile.basePower <= 0) return ZERO;

  const physical = profile.category === 'Physical';
  const attackStat = physical ? 'atk' : 'spa';
  const defenseStat = physical ? 'def' : 'spd';

  let attack = estimateStat(params.attacker, attackStat, true) *
    boostMultiplier(params.attacker.boosts[attackStat] ?? 0);
  if (physical && params.attacker.status === 'brn') attack *= 0.5;
  const defense = estimateStat(params.defender, defenseStat, false) *
    boostMultiplier(params.defender.boosts[defenseStat] ?? 0);

  const level = params.attacker.level || LEVEL;
  const base = Math.floor((Math.floor(((2 * level) / 5 + 2) * profile.basePower * attack) / defense) / 50) + 2;

  const effectiveness = typeMultiplier(profile.type, typesOf(params.defender));
  if (effectiveness === 0) return { ...ZERO, typeMultiplier: 0 };

  const effectiveTeraType = params.tera || params.attacker.terastallized ? params.attacker.teraType : undefined;
  const originalTypes = Dex.species.get(params.attacker.species).types;
  const stab = stabMultiplier(originalTypes, profile.type, effectiveTeraType);

  let weather = 1;
  if (['RainDance', 'PrimordialSea'].includes(params.field.weather)) {
    if (profile.type === 'Water') weather = 1.5;
    if (profile.type === 'Fire') weather = 0.5;
  } else if (['SunnyDay', 'DesolateLand'].includes(params.field.weather)) {
    if (profile.type === 'Fire') weather = 1.5;
    if (profile.type === 'Water') weather = 0.5;
  }

  const hits = Array.isArray(profile.multihit)
    ? (profile.multihit[0] + profile.multihit[1]) / 2
    : (profile.multihit ?? 1);
  const raw = base * stab * effectiveness * weather * hits * (profile.accuracy / 100);

  const hp = estimatedMaxHp(params.defender);
  const maxPercent = (raw / hp) * 100;
  const minPercent = maxPercent * 0.85;
  const remaining = params.defender.hpPercent;

  let koProb: number;
  if (maxPercent <= 0) koProb = 0;
  else if (remaining <= minPercent) koProb = 1;
  else if (remaining >= maxPercent) koProb = 0;
  else koProb = (maxPercent - remaining) / (maxPercent - minPercent);

  return {
    percent: maxPercent * 0.925,
    maxPercent,
    minPercent,
    koProb: Math.max(0, Math.min(1, koProb)),
    typeMultiplier: effectiveness,
  };
}

export function estimateMoveDamage(params: {
  attacker: ObservedPokemon;
  defender: ObservedPokemon;
  moveId: string;
  field: FieldObservation;
  tera?: boolean;
}): DamageEstimate {
  const move = Dex.moves.get(params.moveId);
  if (!move.exists) return ZERO;
  return estimateProfileDamage({
    attacker: params.attacker,
    defender: params.defender,
    field: params.field,
    tera: params.tera,
    profile: {
      type: move.type,
      basePower: move.basePower,
      category: move.category,
      accuracy: move.accuracy === true ? 100 : move.accuracy,
      multihit: move.multihit as number | [number, number] | undefined,
    },
  });
}
