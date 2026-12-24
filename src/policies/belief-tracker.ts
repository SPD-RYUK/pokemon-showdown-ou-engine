/**
 * Phase 1: Bayesian Opponent Set Belief Tracker (strictly zero hidden leakage).
 *
 * Reweights candidate PokemonSets using ONLY public battle evidence observed
 * up to the current decision point:
 *   1. Hard consistency (revealed moves, items, item removal, ability, Tera).
 *   2. Hazard entry checks (0% damage on Stealth Rock/Spikes => Boots / Magic Guard / Balloon).
 *   3. End-of-turn item ticks (Leftovers heal, Black Sludge, Life Orb recoil, Rocky Helmet).
 *   4. Speed-ordering bounds (who moved first in equal-priority move brackets).
 *   5. Effective Sample Size (ESS) monitoring with soft marginal fallback if ESS collapses.
 */
import Showdown from 'pokemon-showdown';
import type { Observation, ObservedPokemon } from '../engine/types.js';
import type { PokemonSet } from './search-sets.js';

const { Dex } = Showdown;

const toId = (s: string): string => s.toLowerCase().replace(/[^a-z0-9]/g, '');

export interface PublicBeliefEvidence {
  speciesId: string;
  revealedMoves: Set<string>;
  revealedItem?: string;
  itemRemoved: boolean;
  revealedAbility?: string;
  revealedTera?: string;
  /** Opponent switched into active Stealth Rock / Spikes and stayed at 100% (or took no hazard damage). */
  noHazardDamageOnSwitchIn: boolean;
  tookHazardDamage: boolean;
  sawLeftoversHeal: boolean;
  sawLifeOrbRecoil: boolean;
  sawRockyHelmetChip: boolean;
  sawBoosterEnergy: boolean;
  sawFocusSash: boolean;
  sawAirBalloon: boolean;
  /** Confirmed strictly faster than a given speed threshold (from equal-priority turn order). */
  minSpeedBound: number | null;
  /** Confirmed strictly slower than a given speed threshold. */
  maxSpeedBound: number | null;
}

export interface ReweightedBeliefResult {
  weights: number[];
  ess: number;
  fallbackSoftened: boolean;
  topSets: Array<{ item: string; ability: string; teraType: string; weight: number }>;
}

/** Effective Sample Size: (sum w)^2 / sum(w^2). */
export function computeEss(weights: readonly number[]): number {
  let sum = 0;
  let sumSq = 0;
  for (const w of weights) {
    if (!Number.isFinite(w) || w <= 0) continue;
    sum += w;
    sumSq += w * w;
  }
  if (sum <= 0 || sumSq <= 0) return 0;
  return (sum * sum) / sumSq;
}

function estimateSetSpeed(set: PokemonSet): number {
  const sp = Dex.species.get(set.species);
  if (!sp.exists) return 100;
  const base = sp.baseStats.spe;
  const ev = set.evs?.spe ?? 0;
  const iv = set.ivs?.spe ?? 31;
  const level = set.level ?? 100;
  let stat = Math.floor(((2 * base + iv + Math.floor(ev / 4)) * level) / 100) + 5;
  const nature = set.nature ? Dex.natures.get(set.nature) : null;
  if (nature?.exists) {
    if (nature.plus === 'spe') stat = Math.floor(stat * 1.1);
    else if (nature.minus === 'spe') stat = Math.floor(stat * 0.9);
  }
  const itemId = toId(set.item ?? '');
  if (itemId === 'choicescarf') stat = Math.floor(stat * 1.5);
  return stat;
}

function monMatches(lineSpecies: string, targetId: string): boolean {
  const sid = toId(lineSpecies);
  return sid === targetId || sid.startsWith(targetId) || targetId.startsWith(sid);
}

/** Extract strictly public belief signals for one opponent species from Observation + history. */
export function extractPublicBeliefEvidence(obs: Observation, species: string): PublicBeliefEvidence {
  const targetId = toId(species);
  const oppSide = obs.player === 'p1' ? 'p2' : 'p1';
  const selfSide = obs.player;
  const oppMon: ObservedPokemon | undefined =
    obs.opponent.active.find(m => toId(m.species) === targetId) ??
    obs.opponent.revealed.find(m => toId(m.species) === targetId);

  const ev: PublicBeliefEvidence = {
    speciesId: targetId,
    revealedMoves: new Set((oppMon?.revealedMoves ?? []).map(toId).filter(Boolean)),
    revealedItem: oppMon?.revealedItem,
    itemRemoved: Boolean(oppMon?.itemRemoved),
    revealedAbility: oppMon?.revealedAbility,
    revealedTera: oppMon?.terastallized ? oppMon.teraType : undefined,
    noHazardDamageOnSwitchIn: false,
    tookHazardDamage: false,
    sawLeftoversHeal: false,
    sawLifeOrbRecoil: false,
    sawRockyHelmetChip: false,
    sawBoosterEnergy: false,
    sawFocusSash: false,
    sawAirBalloon: false,
    minSpeedBound: null,
    maxSpeedBound: null,
  };

  let hazardsActiveOnOpp = (obs.field.sides[oppSide] ?? []).some(c =>
    ['stealthrock', 'spikes', 'toxicspikes'].includes(toId(c)),
  );
  let lastOppSwitchHp: number | null = null;
  let lastOppSwitchLineIdx = -999;

  // Track turn-order comparisons against our own known-speed active mon.
  let ownActiveSpecies = '';
  const selfSpeedBySpecies = new Map<string, number>();
  for (const m of obs.self.roster ?? []) {
    const s = m.stats?.spe;
    if (typeof s === 'number' && Number.isFinite(s) && s > 0) {
      let eff = s;
      if (toId(m.item ?? '') === 'choicescarf' && !m.itemRemoved) eff = Math.floor(eff * 1.5);
      selfSpeedBySpecies.set(toId(m.species), eff);
    }
  }
  const trickRoom = Boolean(obs.field.trickRoom);
  let turnMoves: Array<{ side: string; moveId: string; species: string }> = [];

  const history = obs.history ?? [];
  for (let i = 0; i < history.length; i++) {
    const line = history[i]!;
    if (!line.startsWith('|')) continue;
    const parts = line.split('|');
    const tag = parts[1] ?? '';

    if (tag === '-sidestart' && (parts[2] ?? '').startsWith(oppSide)) {
      const cond = toId((parts[3] ?? '').replace(/^move:\s*/i, ''));
      if (cond === 'stealthrock' || cond === 'spikes') hazardsActiveOnOpp = true;
    } else if (tag === '-sideend' && (parts[2] ?? '').startsWith(oppSide)) {
      const cond = toId((parts[3] ?? '').replace(/^move:\s*/i, ''));
      if (cond === 'stealthrock' || cond === 'spikes') hazardsActiveOnOpp = false;
    } else if (tag === 'turn') {
      // Flush equal-priority turn-order observation from previous turn.
      if (!trickRoom && turnMoves.length === 2 && ownActiveSpecies) {
        const first = turnMoves[0]!;
        const second = turnMoves[1]!;
        const m1 = Dex.moves.get(first.moveId);
        const m2 = Dex.moves.get(second.moveId);
        if (m1.exists && m2.exists && (m1.priority ?? 0) === (m2.priority ?? 0)) {
          const ownSpe = selfSpeedBySpecies.get(ownActiveSpecies);
          if (ownSpe !== undefined) {
            if (first.side === oppSide && monMatches(first.species, targetId) && second.side === selfSide) {
              ev.minSpeedBound = ev.minSpeedBound === null ? ownSpe : Math.max(ev.minSpeedBound, ownSpe);
            } else if (first.side === selfSide && second.side === oppSide && monMatches(second.species, targetId)) {
              ev.maxSpeedBound = ev.maxSpeedBound === null ? ownSpe : Math.min(ev.maxSpeedBound, ownSpe);
            }
          }
        }
      }
      turnMoves = [];
    } else if (tag === 'switch' || tag === 'drag') {
      const ident = parts[2] ?? '';
      const sp = (parts[3] ?? '').split(',')[0] ?? '';
      const cond = parts[4] ?? '';
      if (ident.startsWith(selfSide)) {
        ownActiveSpecies = toId(sp);
      } else if (ident.startsWith(oppSide) && monMatches(sp, targetId)) {
        const hp = Number((cond.split('/')[0] ?? '').trim());
        lastOppSwitchHp = Number.isFinite(hp) ? hp : null;
        lastOppSwitchLineIdx = i;
        if (hazardsActiveOnOpp && lastOppSwitchHp === 100) {
          ev.noHazardDamageOnSwitchIn = true;
        }
      }
    } else if (tag === 'move') {
      const ident = parts[2] ?? '';
      const side = ident.slice(0, 2);
      const sp = ident.includes(': ') ? ident.slice(ident.indexOf(': ') + 2) : ident;
      const moveId = toId(parts[3] ?? '');
      if (side === oppSide && monMatches(sp, targetId) && moveId) {
        ev.revealedMoves.add(moveId);
      }
      turnMoves.push({ side, moveId, species: sp });
    } else if (tag === '-damage') {
      const ident = parts[2] ?? '';
      const sp = ident.includes(': ') ? ident.slice(ident.indexOf(': ') + 2) : ident;
      const from = parts[4] ?? '';
      if (ident.startsWith(oppSide) && monMatches(sp, targetId)) {
        if (i - lastOppSwitchLineIdx <= 2 && /Stealth Rock|Spikes/i.test(from)) {
          ev.tookHazardDamage = true;
          ev.noHazardDamageOnSwitchIn = false;
        }
        if (/Life Orb/i.test(from)) ev.sawLifeOrbRecoil = true;
      } else if (ident.startsWith(selfSide) && /Rocky Helmet/i.test(from)) {
        ev.sawRockyHelmetChip = true;
      }
    } else if (tag === '-heal') {
      const ident = parts[2] ?? '';
      const sp = ident.includes(': ') ? ident.slice(ident.indexOf(': ') + 2) : ident;
      const from = parts[4] ?? '';
      if (ident.startsWith(oppSide) && monMatches(sp, targetId) && /Leftovers/i.test(from)) {
        ev.sawLeftoversHeal = true;
      }
    } else if (tag === '-enditem') {
      const ident = parts[2] ?? '';
      const sp = ident.includes(': ') ? ident.slice(ident.indexOf(': ') + 2) : ident;
      const item = toId(parts[3] ?? '');
      if (ident.startsWith(oppSide) && monMatches(sp, targetId)) {
        if (item === 'boosterenergy') ev.sawBoosterEnergy = true;
        else if (item === 'focussash') ev.sawFocusSash = true;
        else if (item === 'airballoon') ev.sawAirBalloon = true;
      }
    } else if (tag === '-item') {
      const ident = parts[2] ?? '';
      const sp = ident.includes(': ') ? ident.slice(ident.indexOf(': ') + 2) : ident;
      const item = toId(parts[3] ?? '');
      if (ident.startsWith(oppSide) && monMatches(sp, targetId) && item === 'airballoon') {
        ev.sawAirBalloon = true;
      }
    }
  }

  return ev;
}

/**
 * Reweight a candidate pool for one opponent species using extracted public
 * Bayesian likelihood factors. Falls back to softened marginal weights if ESS
 * collapses below `minEss` (default 1.5).
 */
export function reweightCandidateSets(
  candidates: ReadonlyArray<{ set: PokemonSet; weight: number }>,
  obs: Observation,
  species: string,
  minEss = 1.5,
): ReweightedBeliefResult {
  if (candidates.length === 0) {
    return { weights: [], ess: 0, fallbackSoftened: false, topSets: [] };
  }
  const ev = extractPublicBeliefEvidence(obs, species);
  const rawWeights: number[] = [];

  for (const cand of candidates) {
    const s = cand.set;
    let w = Number.isFinite(cand.weight) && cand.weight > 0 ? cand.weight : 1e-6;
    const itemId = toId(s.item ?? '');
    const abId = toId(s.ability ?? '');
    const moveIds = new Set((s.moves ?? []).map(toId));

    // Hard revealed-move consistency.
    for (const m of ev.revealedMoves) {
      if (!moveIds.has(m)) w *= 0.02;
    }
    // Hard revealed-item / ability / Tera consistency.
    if (ev.revealedItem && !ev.itemRemoved && itemId !== toId(ev.revealedItem)) w *= 0.03;
    if (ev.revealedAbility && abId !== toId(ev.revealedAbility)) w *= 0.03;
    if (ev.revealedTera && toId(s.teraType ?? '') !== toId(ev.revealedTera)) w *= 0.05;

    // Hazard-chip likelihood (Heavy-Duty Boots / Magic Guard / Levitate+Balloon).
    if (ev.noHazardDamageOnSwitchIn) {
      if (itemId === 'heavydutyboots' || abId === 'magicguard') w *= 6.0;
      else w *= 0.12;
    } else if (ev.tookHazardDamage) {
      if (itemId === 'heavydutyboots' || abId === 'magicguard') w *= 0.05;
    }

    // End-of-turn / contact item ticks.
    if (ev.sawLeftoversHeal) w *= itemId === 'leftovers' ? 8.0 : 0.05;
    if (ev.sawLifeOrbRecoil) w *= itemId === 'lifeorb' ? 8.0 : 0.05;
    if (ev.sawBoosterEnergy) w *= itemId === 'boosterenergy' ? 8.0 : 0.1;
    if (ev.sawFocusSash) w *= itemId === 'focussash' ? 8.0 : 0.05;
    if (ev.sawAirBalloon) w *= itemId === 'airballoon' ? 8.0 : 0.05;

    // Speed-ordering likelihood (conservative margin for speed ties / Scarf).
    const estSpe = estimateSetSpeed(s);
    if (ev.minSpeedBound !== null && estSpe + 5 < ev.minSpeedBound) {
      w *= 0.15;
    }
    if (ev.maxSpeedBound !== null && estSpe - 5 > ev.maxSpeedBound) {
      w *= 0.15;
    }

    rawWeights.push(w);
  }

  let sum = rawWeights.reduce((a, b) => a + b, 0);
  if (sum <= 0) {
    const u = 1 / candidates.length;
    return {
      weights: candidates.map(() => u),
      ess: candidates.length,
      fallbackSoftened: true,
      topSets: [],
    };
  }
  let norm = rawWeights.map(w => w / sum);
  let ess = computeEss(norm);
  let fallbackSoftened = false;

  // If ESS collapses below threshold, gently mix with prior marginals to avoid brittle overconfidence.
  if (candidates.length >= 2 && ess < minEss) {
    const priorSum = candidates.reduce((a, c) => a + Math.max(0, c.weight), 0) || candidates.length;
    norm = norm.map((p, i) => 0.75 * p + 0.25 * (Math.max(0, candidates[i]!.weight) / priorSum));
    sum = norm.reduce((a, b) => a + b, 0);
    norm = norm.map(w => w / sum);
    ess = computeEss(norm);
    fallbackSoftened = true;
  }

  const topSets = candidates
    .map((c, i) => ({
      item: c.set.item ?? '',
      ability: c.set.ability ?? '',
      teraType: c.set.teraType ?? '',
      weight: +(norm[i] ?? 0).toFixed(3),
    }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 3);

  return { weights: norm, ess: +ess.toFixed(2), fallbackSoftened, topSets };
}
