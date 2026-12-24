import Showdown from 'pokemon-showdown';
import type { Observation, ObservedPokemon } from '../engine/types.js';
import { estimateMoveDamage, estimateStat } from './damage.js';

const { Dex } = Showdown;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

const HAZARD_WEIGHTS: Record<string, number> = {
  stealthrock: 14,
  spikes: 10,
  toxicspikes: 8,
  stickyweb: 10,
};

function statusPenalty(mon: ObservedPokemon): number {
  if (mon.fainted || !mon.status) return 0;
  const sp = Dex.species.get(mon.species);
  const atk = sp?.baseStats?.atk ?? 80;
  const spa = sp?.baseStats?.spa ?? 80;
  const spe = sp?.baseStats?.spe ?? 80;
  // Poison Heal Gliscor/Breloom benefits from poison/toxic
  const abId = (mon.ability ?? mon.revealedAbility ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
  if (abId === 'poisonheal' && (mon.status === 'tox' || mon.status === 'psn')) return -6;
  if (mon.status === 'slp') return 22;
  if (mon.status === 'frz') return 26;
  if (mon.status === 'brn') return atk >= spa ? 20 : 8;
  if (mon.status === 'par') return spe >= 85 ? 18 : 10;
  if (mon.status === 'tox') return 14;
  if (mon.status === 'psn') return 8;
  return 6;
}

function boostScore(mon: ObservedPokemon | undefined): number {
  if (!mon || mon.fainted || mon.hpPercent <= 0) return 0;
  const hpScale = clamp(mon.hpPercent / 100, 0.2, 1.0);
  const b = mon.boosts ?? {};
  let s = 0;
  for (const stat of ['atk', 'spa', 'spe'] as const) {
    const v = b[stat] ?? 0;
    s += v > 0 ? v * 15 : v * 8;
  }
  for (const stat of ['def', 'spd'] as const) {
    const v = b[stat] ?? 0;
    s += v > 0 ? v * 10 : v * 7;
  }
  return s * hpScale;
}

function sideHazardPenalty(sideConditions: readonly string[], aliveCount: number): number {
  if (aliveCount <= 1) return 0;
  const scale = clamp((aliveCount - 1) / 5, 0.2, 1.0);
  let pen = 0;
  for (const rawKey of sideConditions) {
    const key = rawKey.toLowerCase().replace(/[^a-z0-9]/g, '');
    const w = HAZARD_WEIGHTS[key] ?? 0;
    if (w > 0) pen += w;
  }
  return pen * scale;
}

function screenBonus(sideConditions: readonly string[]): number {
  let b = 0;
  for (const rawKey of sideConditions) {
    const key = rawKey.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (key === 'auroraveil') b += 18;
    else if (key === 'reflect' || key === 'lightscreen') b += 10;
    else if (key === 'tailwind') b += 12;
  }
  return b;
}

/**
 * Smooth, non-saturating, strictly player-visible tactical position evaluator in (-0.98, +0.98).
 *
 * Unlike `heuristicPositionValue` (which only checks raw HP% + fainted count and
 * hard-clamps to +-1.0 at a 2-Pokemon lead, wiping out search gradients), this
 * scores alive material, HP%, unrevealed opponent health (assuming 100% HP for
 * unseen slots), status conditions, entry hazards, active stat boosts, screens,
 * Tera availability, and active 1v1 speed/damage pressure, then maps cleanly via tanh.
 */
export function tacticalPositionValue(observation: Observation): number {
  const selfRoster = observation.self.roster;
  const oppRevealed = observation.opponent.revealed;

  let selfAlive = 0;
  let selfHp = 0;
  let selfStatusPen = 0;
  let selfUsedTera = false;
  for (const m of selfRoster) {
    if (m.terastallized) selfUsedTera = true;
    if (!m.fainted && m.hpPercent > 0) {
      selfAlive++;
      selfHp += clamp(m.hpPercent, 0, 100);
      selfStatusPen += statusPenalty(m);
    }
  }

  let oppFainted = 0;
  let oppHp = 0;
  let oppStatusPen = 0;
  let oppUsedTera = false;
  for (const m of oppRevealed) {
    if (m.terastallized) oppUsedTera = true;
    if (m.fainted || m.hpPercent <= 0) {
      oppFainted++;
    } else {
      oppHp += clamp(m.hpPercent, 0, 100);
      oppStatusPen += statusPenalty(m);
    }
  }
  // Assume unrevealed opponent team members (out of 6) are alive at 100% HP (no hidden leakage).
  const oppUnseen = Math.max(0, 6 - oppRevealed.length);
  const oppAlive = Math.max(0, 6 - oppFainted);
  oppHp += oppUnseen * 100;

  if (selfAlive === 0 && oppAlive === 0) return 0;
  if (oppAlive === 0) return 0.99;
  if (selfAlive === 0) return -0.99;

  const oppSide = observation.player === 'p1' ? 'p2' : 'p1';
  const selfCond = observation.field.sides[observation.player] ?? [];
  const oppCond = observation.field.sides[oppSide] ?? [];

  const materialScore = 65 * (selfAlive - oppAlive);
  const hpScore = 0.85 * (selfHp - oppHp);
  const statusScore = oppStatusPen - selfStatusPen;
  const hazardScore = sideHazardPenalty(oppCond, oppAlive) - sideHazardPenalty(selfCond, selfAlive);
  const boostDiff = boostScore(observation.self.active[0]) - boostScore(observation.opponent.active[0]);
  const screenDiff = screenBonus(selfCond) - screenBonus(oppCond);
  const teraDiff = (selfUsedTera ? 0 : 8) - (oppUsedTera ? 0 : 8);

  // Active 1v1 immediate threat/matchup edge (strictly public/self-known moves only)
  let matchupScore = 0;
  const selfAct = observation.self.active[0];
  const oppAct = observation.opponent.active[0];
  if (selfAct && oppAct && !selfAct.fainted && !oppAct.fainted) {
    const selfMoves = selfAct.moves ?? selfAct.revealedMoves ?? [];
    let bestSelfDmg = 0;
    for (const mv of selfMoves) {
      try {
        const d = estimateMoveDamage({ attacker: selfAct, defender: oppAct, moveId: mv, field: observation.field }).percent;
        if (Number.isFinite(d) && d > bestSelfDmg) bestSelfDmg = d;
      } catch {
        // ignore unknown move
      }
    }
    let bestOppDmg = 0;
    for (const mv of oppAct.revealedMoves ?? []) {
      try {
        const d = estimateMoveDamage({ attacker: oppAct, defender: selfAct, moveId: mv, field: observation.field }).percent;
        if (Number.isFinite(d) && d > bestOppDmg) bestOppDmg = d;
      } catch {
        // ignore unknown move
      }
    }
    const selfSpe = estimateStat(selfAct, 'spe', false);
    const oppSpe = estimateStat(oppAct, 'spe', true);
    const speedEdge = selfSpe > oppSpe ? 1 : selfSpe < oppSpe ? -1 : 0;
    const selfThreatensKo = bestSelfDmg >= oppAct.hpPercent;
    const oppThreatensKo = bestOppDmg >= selfAct.hpPercent;
    if (selfThreatensKo && (!oppThreatensKo || speedEdge > 0)) matchupScore += 18;
    else if (oppThreatensKo && (!selfThreatensKo || speedEdge < 0)) matchupScore -= 18;
    else matchupScore += clamp((bestSelfDmg - bestOppDmg) * 0.15, -12, 12) + speedEdge * 3;
  }

  const raw = materialScore + hpScore + statusScore + hazardScore + boostDiff + screenDiff + teraDiff + matchupScore;
  // Scale 220 maps a 1-Pokemon + modest HP lead (~110 pts) to ~+0.46, 2-Pokemon lead (~220 pts) to ~+0.76,
  // preserving crisp search gradients all the way to actual terminal KOs (+1.0 / -1.0).
  return 0.98 * Math.tanh(raw / 220);
}

const UNAWARE_SPECIES = new Set(['dondozo', 'clodsire', 'skeledirge', 'clefable', 'quagsire']);
const NON_UNAWARE_ABILITIES = new Set([
  'oblivious',
  'waterveil',
  'poisonpoint',
  'waterabsorb',
  'blaze',
  'magicguard',
  'cutecharm',
  'damp',
]);

function isLikelyUnaware(mon: ObservedPokemon | undefined): boolean {
  if (!mon || mon.fainted) return false;
  const spId = mon.species.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (!UNAWARE_SPECIES.has(spId)) return false;
  const abId = (mon.revealedAbility ?? mon.ability ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
  if (!abId) return true;
  if (abId === 'unaware') return true;
  return !NON_UNAWARE_ABILITIES.has(abId);
}

function boostScoreV2(
  mon: ObservedPokemon | undefined,
  isOpponent: boolean,
  suppressSelfOffensive: boolean,
): number {
  if (!mon || mon.fainted || mon.hpPercent <= 0) return 0;
  const hpScale = isOpponent && mon.hpPercent >= 35
    ? clamp(mon.hpPercent / 85, 0.55, 1.0)
    : clamp(mon.hpPercent / 100, 0.2, 1.0);
  const b = mon.boosts ?? {};
  let s = 0;
  for (const stat of ['atk', 'spa', 'spe'] as const) {
    const v = b[stat] ?? 0;
    if (v > 0) {
      if (!isOpponent && suppressSelfOffensive && (stat === 'atk' || stat === 'spa')) continue;
      if (isOpponent && mon.hpPercent >= 35) {
        // Super-linear penalty so +2 SD Kingambit / +2 CM Valiant / +3 Curse Dondozo
        // trigger urgent defensive/check lines instead of looking harmless.
        s += 15 * v + 12 * v * Math.max(0, v - 1);
      } else {
        s += v * 15;
      }
    } else if (v < 0) {
      s += v * 8;
    }
  }
  for (const stat of ['def', 'spd'] as const) {
    const v = b[stat] ?? 0;
    if (v > 0) {
      if (isOpponent && mon.hpPercent >= 35) {
        s += 12 * v + 8 * v * Math.max(0, v - 1);
      } else {
        s += v * 10;
      }
    } else if (v < 0) {
      s += v * 7;
    }
  }
  return s * hpScale;
}

/**
 * Enhanced Phase 1 tactical evaluator in (-0.98, +0.98).
 *
 * Preserves `tacticalPositionValue` untouched for frozen `high-elo-v1-mcts128`,
 * while adding:
 * - super-linear opponent setup threat penalties when HP >= 35%,
 * - Unaware ability suppression of self offensive boosts,
 * - win-condition / Multiscale / Choice Scarf preservation, and
 * - panic-Tera damping when already far behind at low HP.
 */
export function tacticalPositionValueV2(observation: Observation): number {
  const selfRoster = observation.self.roster;
  const oppRevealed = observation.opponent.revealed;

  let selfAlive = 0;
  let selfHp = 0;
  let selfStatusPen = 0;
  let selfUsedTera = false;
  let preserveBonus = 0;
  for (const m of selfRoster) {
    if (m.terastallized) selfUsedTera = true;
    if (!m.fainted && m.hpPercent > 0) {
      selfAlive++;
      selfHp += clamp(m.hpPercent, 0, 100);
      selfStatusPen += statusPenalty(m);
    }
  }

  let oppFainted = 0;
  let oppHp = 0;
  let oppStatusPen = 0;
  let oppUsedTera = false;
  for (const m of oppRevealed) {
    if (m.terastallized) oppUsedTera = true;
    if (m.fainted || m.hpPercent <= 0) {
      oppFainted++;
    } else {
      oppHp += clamp(m.hpPercent, 0, 100);
      oppStatusPen += statusPenalty(m);
    }
  }
  const oppUnseen = Math.max(0, 6 - oppRevealed.length);
  const oppAlive = Math.max(0, 6 - oppFainted);
  oppHp += oppUnseen * 100;

  if (selfAlive === 0 && oppAlive === 0) return 0;
  if (oppAlive === 0) return 0.99;
  if (selfAlive === 0) return -0.99;

  if (oppAlive >= 3) {
    for (const m of selfRoster) {
      if (m.fainted || m.hpPercent <= 0) continue;
      const abId = (m.ability ?? m.revealedAbility ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
      const itemId = (m.item ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
      if (abId === 'multiscale' && m.hpPercent >= 95) preserveBonus += 6;
      else if (itemId === 'choicescarf' && m.hpPercent >= 50) preserveBonus += 6;
    }
  }

  const oppSide = observation.player === 'p1' ? 'p2' : 'p1';
  const selfCond = observation.field.sides[observation.player] ?? [];
  const oppCond = observation.field.sides[oppSide] ?? [];

  const selfAct = observation.self.active[0];
  const oppAct = observation.opponent.active[0];
  const suppressSelfOff = isLikelyUnaware(oppAct);

  const materialScore = 65 * (selfAlive - oppAlive);
  const hpScore = 0.85 * (selfHp - oppHp);
  const statusScore = oppStatusPen - selfStatusPen;
  const hazardScore = sideHazardPenalty(oppCond, oppAlive) - sideHazardPenalty(selfCond, selfAlive);
  const boostDiff =
    boostScoreV2(selfAct, false, suppressSelfOff) - boostScoreV2(oppAct, true, false);
  const screenDiff = screenBonus(selfCond) - screenBonus(oppCond);

  // Discourage useless panic Tera when already down >= 3 mons with a low-HP active.
  let selfTeraBonus = selfUsedTera ? 0 : 8;
  if (selfUsedTera && oppAlive - selfAlive >= 3 && selfAct && selfAct.hpPercent < 30) {
    selfTeraBonus = -8;
  }
  const teraDiff = selfTeraBonus - (oppUsedTera ? 0 : 8);

  let matchupScore = 0;
  if (selfAct && oppAct && !selfAct.fainted && !oppAct.fainted) {
    const selfMoves = selfAct.moves ?? selfAct.revealedMoves ?? [];
    const effectiveSelfAct = suppressSelfOff
      ? { ...selfAct, boosts: { ...selfAct.boosts, atk: 0, spa: 0 } }
      : selfAct;
    let bestSelfDmg = 0;
    for (const mv of selfMoves) {
      try {
        const d = estimateMoveDamage({ attacker: effectiveSelfAct, defender: oppAct, moveId: mv, field: observation.field }).percent;
        if (Number.isFinite(d) && d > bestSelfDmg) bestSelfDmg = d;
      } catch {
        // ignore unknown move
      }
    }
    let bestOppDmg = 0;
    for (const mv of oppAct.revealedMoves ?? []) {
      try {
        const d = estimateMoveDamage({ attacker: oppAct, defender: selfAct, moveId: mv, field: observation.field }).percent;
        if (Number.isFinite(d) && d > bestOppDmg) bestOppDmg = d;
      } catch {
        // ignore unknown move
      }
    }
    const selfSpe = estimateStat(selfAct, 'spe', false);
    const oppSpe = estimateStat(oppAct, 'spe', true);
    const speedEdge = selfSpe > oppSpe ? 1 : selfSpe < oppSpe ? -1 : 0;
    const selfThreatensKo = bestSelfDmg >= oppAct.hpPercent;
    const oppThreatensKo = bestOppDmg >= selfAct.hpPercent;
    if (selfThreatensKo && (!oppThreatensKo || speedEdge > 0)) matchupScore += 18;
    else if (oppThreatensKo && (!selfThreatensKo || speedEdge < 0)) matchupScore -= 18;
    else matchupScore += clamp((bestSelfDmg - bestOppDmg) * 0.15, -12, 12) + speedEdge * 3;
  }

  const raw =
    materialScore +
    hpScore +
    statusScore +
    hazardScore +
    boostDiff +
    screenDiff +
    teraDiff +
    matchupScore +
    preserveBonus;
  return 0.98 * Math.tanh(raw / 220);
}
