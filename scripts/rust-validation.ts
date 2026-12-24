/**
 * M8A follow-up / 8B.2 Rust differential validation (ENGINE_REPAIR_PLAN 8A
 * evidence, section 8B Rust rollout experiment).
 *
 * Expands the 8A feasibility trial from 10 targeted fixtures to a seeded,
 * stratified differential campaign at scale:
 *  - 10,000 seeded positions (default) sampled across early/mid/end phases
 *    with varying HP, statuses, hazards, boosts, pre-Tera / Tera actions,
 *    item removal, switch actions, abilities (via the three curated teams)
 *    and a forced-switch stratum. Both engines receive identical states and
 *    joint actions: Showdown via a real Battle mutated through its public
 *    object surface, poke-engine via the serialized state string built from
 *    the same descriptor. Per-field outcomes must lie inside the Rust
 *    branch envelope (existential check over damage/crit/accuracy branches).
 *  - Stochastic distributions compared with matched expectations on a
 *    stratified subset: Rust branch-weighted expected score (and faint
 *    probability) vs the mean of repeated seeded Showdown samples.
 *  - Multi-turn resync chains (poke state rebuilt from the Showdown summary
 *    each turn) plus a full-battle throughput probe on both engines with
 *    unsupported positions routed to Showdown fallback accounting.
 *
 * This is a measurement harness only. It quantifies coverage and
 * mismatches and fails closed (any deterministic mismatch, or coverage
 * below half supported, refuses promotion and routes to Showdown). No
 * production code is touched and nothing is routed to Rust in production.
 *
 * Rerun:
 *   cargo build --release --locked --manifest-path rust/Cargo.toml
 *   npx tsx scripts/rust-validation.ts --out data/runs/m8b-rust
 *   npx tsx scripts/rust-validation.ts --quick --out data/runs/m8b-rust-quick
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, arch, platform } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import {
  UnsupportedPositionError,
  actionId,
  applyShowdownTurn,
  battleSeed,
  buildShowdownBattle,
  pokeId,
  primaryBranch,
  runRustTasks,
  scoreSummary,
  setsToPokeState,
  showdownChoiceFor,
  showdownSummary,
  type PokeSideSummary,
  type PokeSummary,
  type RustAction,
  type RustBranch,
  type SdBattle,
  type TrialSet,
} from './rust-trial.js';

const { Dex, Teams } = Showdown;

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const CURATED_TEAMS = ['balance', 'offense', 'stall'];

// ---------------------------------------------------------------------------
// Seeded sampling of differential positions
// ---------------------------------------------------------------------------

export type Phase = 'early' | 'mid' | 'end';

export interface HazardSet {
  stealthrock: number;
  spikes: number;
  toxicspikes: number;
  stickyweb: number;
}

export interface BoostSet {
  atk: number;
  def: number;
  spa: number;
  spd: number;
  spe: number;
  accuracy: number;
  evasion: number;
}

export interface ValidationPosition {
  index: number;
  id: string;
  seed: number;
  phase: Phase;
  p1Team: number;
  p2Team: number;
  /** Permutations into the pool teams; slot 0 is the active slot. */
  p1Order: number[];
  p2Order: number[];
  hpFractions: [number[], number[]];
  /** Poke-engine status names (BURN, TOXIC, ...) or null per ordered slot. */
  statuses: [(string | null)[], (string | null)[]];
  hazards: [HazardSet, HazardSet];
  boosts: [BoostSet, BoostSet];
  /** Ordered slot that starts terastallized, or null. At most one per side. */
  preTera: [number | null, number | null];
  /** Ordered slots whose item was removed before the turn. */
  itemless: [number[], number[]];
  s1: RustAction;
  s2: RustAction;
  forcedSwitch: boolean;
  forcedSide: 0 | 1 | null;
  /** Ordered bench slot the forced side must switch in. */
  forcedTarget: number | null;
  features: string[];
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Rng = () => number;

const randInt = (rng: Rng, lo: number, hiInclusive: number): number =>
  lo + Math.floor(rng() * (hiInclusive - lo + 1));

const pick = <T>(rng: Rng, values: readonly T[]): T =>
  values[Math.floor(rng() * values.length)]!;

const chance = (rng: Rng, p: number): boolean => rng() < p;

const moveCache = new Map<string, { basePower: number; category: string }>();
function moveInfo(name: string): { basePower: number; category: string } {
  const cached = moveCache.get(name);
  if (cached) return cached;
  const move = Dex.moves.get(name) as unknown as { exists?: boolean; basePower?: number; category?: string };
  const info = move.exists === false
    ? { basePower: 0, category: '' }
    : { basePower: move.basePower ?? 0, category: move.category ?? '' };
  moveCache.set(name, info);
  return info;
}

function orderedOf(sets: TrialSet[], order: number[]): TrialSet[] {
  return order.map(i => sets[i]!);
}

export function orderedSetsForPosition(
  pos: ValidationPosition, teams: TrialSet[][],
): { p1: TrialSet[]; p2: TrialSet[] } {
  return {
    p1: orderedOf(teams[pos.p1Team]!, pos.p1Order),
    p2: orderedOf(teams[pos.p2Team]!, pos.p2Order),
  };
}

function leadFirstOrder(rng: Rng, size = 6): number[] {
  const lead = randInt(rng, 0, size - 1);
  const order = [lead];
  for (let i = 0; i < size; i++) if (i !== lead) order.push(i);
  return order;
}

const STATUS_POOL: readonly string[] = ['BURN', 'BURN', 'TOXIC', 'TOXIC', 'POISON', 'PARALYZE', 'PARALYZE'];
const BOOST_STATS = ['atk', 'def', 'spa', 'spd', 'spe'] as const;
const BOOST_VALUES = [-3, -2, -2, -1, -1, 1, 1, 2, 2, 3];

function sampleSide(
  rng: Rng,
  setsOrdered: TrialSet[],
  opts: {
    phase: Phase;
    faintedCount: number;
    isForcedDefender: boolean;
    isForcedAttacker: boolean;
  },
): {
  hpFractions: number[];
  statuses: (string | null)[];
  hazards: HazardSet;
  boosts: BoostSet;
  preTera: number | null;
  itemless: number[];
} {
  const { phase, faintedCount, isForcedDefender, isForcedAttacker } = opts;
  // Fainted slots are bench slots (never the active) except the forced
  // defender whose active is already fainted.
  const benchSlots = [1, 2, 3, 4, 5];
  const faintedBench = new Set<number>();
  const benchFaintedTarget = isForcedDefender ? Math.min(faintedCount, 1) : faintedCount;
  while (faintedBench.size < benchFaintedTarget && benchFaintedTarget > 0) {
    faintedBench.add(pick(rng, benchSlots));
  }
  const hpRange: [number, number] = phase === 'early' ? [0.55, 1] : phase === 'mid' ? [0.2, 1] : [0.08, 0.9];
  const hpFractions = setsOrdered.map((_, slot) => {
    if (slot === 0 && isForcedDefender) return 0.03 + rng() * 0.09;
    if (faintedBench.has(slot)) return 0;
    let lo = hpRange[0];
    let hi = hpRange[1];
    if (slot === 0 && isForcedAttacker) { lo = 0.6; hi = 1; }
    if (slot === 0 && !isForcedDefender) lo = Math.max(lo, 0.15);
    if (isForcedDefender && slot > 0) { lo = Math.max(lo, 0.35); }
    return lo + rng() * (hi - lo);
  });
  // The forced side must keep at least two living bench slots (one is the
  // forced replacement target).
  if (isForcedDefender) {
    hpFractions[1] = Math.max(hpFractions[1]!, 0.4);
    hpFractions[2] = Math.max(hpFractions[2]!, 0.4);
  }
  let preTera: number | null = null;
  if (chance(rng, 0.13)) {
    const aliveSlots = hpFractions.map((f, i) => (f > 0 ? i : -1)).filter(i => i >= 0);
    preTera = chance(rng, 0.75) && hpFractions[0]! > 0 ? 0 : pick(rng, aliveSlots.length ? aliveSlots : [0]);
  }
  // Type-immunity filter: a status a Pokemon is type- (or Purifying Salt)
  // immune to can never coexist with it, on either engine. Effective type
  // uses the pre-Tera type when the slot starts terastallized.
  const statusImmune = (set: TrialSet, slot: number, status: string): boolean => {
    if (pokeId(set.ability ?? '') === 'PURIFYINGSALT') return true;
    const species = Dex.species.get(set.species ?? set.name ?? '');
    const types = preTera === slot
      ? [set.teraType ?? species.types?.[0] ?? 'Normal']
      : (species.types ?? []);
    const upper = types.map(t => pokeId(t));
    if (status === 'BURN') return upper.includes('FIRE');
    if (status === 'PARALYZE') return upper.includes('ELECTRIC');
    if (status === 'POISON' || status === 'TOXIC') return upper.includes('POISON') || upper.includes('STEEL');
    return false;
  };
  const statuses = setsOrdered.map((set, slot) => {
    if (hpFractions[slot]! <= 0) return null;
    if (slot === 0 && isForcedDefender) return null;
    let status: string | null = null;
    if (slot === 0 && chance(rng, 0.04)) status = pick(rng, ['SLEEP', 'FREEZE'] as const);
    else if (chance(rng, 0.15)) status = pick(rng, STATUS_POOL);
    if (status && !statusImmune(set, slot, status)) return status;
    return null;
  });
  const hazards: HazardSet = {
    stealthrock: chance(rng, 0.5) ? 1 : 0,
    spikes: pick(rng, [0, 0, 0, 0, 1, 1, 2, 2, 3] as const),
    toxicspikes: pick(rng, [0, 0, 0, 0, 0, 1, 1, 2] as const),
    stickyweb: chance(rng, 0.2) ? 1 : 0,
  };
  const boosts: BoostSet = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0, accuracy: 0, evasion: 0 };
  if (chance(rng, 0.55)) {
    const first = pick(rng, BOOST_STATS);
    boosts[first] = pick(rng, BOOST_VALUES);
    if (chance(rng, 0.35)) {
      const second = pick(rng, BOOST_STATS.filter(s => s !== first));
      boosts[second] = pick(rng, BOOST_VALUES);
    }
    if (chance(rng, 0.08)) boosts.accuracy = pick(rng, [-2, -1, 1, 2] as const);
    if (chance(rng, 0.08)) boosts.evasion = pick(rng, [-2, -1, 1, 2] as const);
  }
  const itemless: number[] = [];
  setsOrdered.forEach((set, slot) => {
    if (set.item && chance(rng, 0.05)) itemless.push(slot);
  });
  return { hpFractions, statuses, hazards, boosts, preTera, itemless };
}

function damagingSlot(rng: Rng, set: TrialSet, preferNonDamaging = false): number {
  const moves = set.moves ?? [];
  const damaging = moves
    .map((name, i) => ({ name, i, info: moveInfo(name) }))
    .filter(entry => entry.info.basePower > 0);
  const nonDamaging = moves
    .map((name, i) => ({ name, i, info: moveInfo(name) }))
    .filter(entry => entry.info.basePower <= 0);
  if (preferNonDamaging && nonDamaging.length) return pick(rng, nonDamaging).i;
  if (damaging.length) {
    const maxPower = Math.max(...damaging.map(entry => entry.info.basePower));
    const best = damaging.filter(entry => entry.info.basePower === maxPower);
    return pick(rng, best).i;
  }
  return randInt(rng, 0, Math.max(0, moves.length - 1));
}

function randomMoveSlot(rng: Rng, set: TrialSet): number {
  const moves = set.moves ?? [];
  if (moves.length === 0) return 0;
  if (chance(rng, 0.7)) {
    const damaging = moves.map((name, i) => ({ name, i })).filter(entry => moveInfo(entry.name).basePower > 0);
    if (damaging.length) return pick(rng, damaging).i;
  }
  return randInt(rng, 0, moves.length - 1);
}

type ActionKind = 'move' | 'switchMove' | 'moveSwitch' | 'tera' | 'switchSwitch' | 'forcedPre';
const KIND_CYCLE: ActionKind[] = [
  'move', 'move', 'move', 'move', 'move', 'move',
  'switchMove', 'moveSwitch', 'tera', 'switchSwitch', 'move', 'switchMove',
];

export function sampleValidationPositions(opts: {
  count: number;
  seedBase: number;
  teams: TrialSet[][];
}): ValidationPosition[] {
  const { count, seedBase, teams } = opts;
  const rng = mulberry32((seedBase ^ 0x9e3779b9) >>> 0);
  const positions: ValidationPosition[] = [];
  for (let index = 0; index < count; index++) {
    const phase: Phase = index % 3 === 0 ? 'early' : index % 3 === 1 ? 'mid' : 'end';
    const forcedSwitch = index % 12 === 11;
    const p1Team = randInt(rng, 0, teams.length - 1);
    const p2Team = randInt(rng, 0, teams.length - 1);
    const p1Order = leadFirstOrder(rng);
    const p2Order = leadFirstOrder(rng);
    const p1Sets = orderedOf(teams[p1Team]!, p1Order);
    const p2Sets = orderedOf(teams[p2Team]!, p2Order);

    const forcedSide: 0 | 1 | null = forcedSwitch ? (chance(rng, 0.5) ? 0 : 1) : null;
    const totalFainted = phase === 'early'
      ? (chance(rng, 0.5) ? 0 : 1)
      : phase === 'mid'
        ? randInt(rng, 2, 4)
        : randInt(rng, 4, 8);
    let p1Fainted = randInt(rng, 0, Math.min(totalFainted, 4));
    let p2Fainted = totalFainted - p1Fainted;
    if (p2Fainted > 4) { p1Fainted += p2Fainted - 4; p2Fainted = 4; }
    if (forcedSwitch) {
      // The forced defender's fainted active counts toward its total.
      if (forcedSide === 0) p1Fainted = Math.max(1, p1Fainted);
      else p2Fainted = Math.max(1, p2Fainted);
    }

    const sideP1 = sampleSide(rng, p1Sets, {
      phase,
      faintedCount: p1Fainted,
      isForcedDefender: forcedSide === 0,
      isForcedAttacker: forcedSide === 1,
    });
    const sideP2 = sampleSide(rng, p2Sets, {
      phase,
      faintedCount: p2Fainted,
      isForcedDefender: forcedSide === 1,
      isForcedAttacker: forcedSide === 0,
    });

    const aliveBench = (fractions: number[]): number[] =>
      fractions.map((f, i) => (f > 0 && i !== 0 ? i : -1)).filter(i => i >= 0);

    let kind: ActionKind = forcedSwitch ? 'forcedPre' : KIND_CYCLE[index % KIND_CYCLE.length]!;
    let s1: RustAction;
    let s2: RustAction;
    const move = (set: TrialSet): RustAction => ({ kind: 'move', index: randomMoveSlot(rng, set) });
    if (kind === 'forcedPre') {
      const attackerSide = forcedSide === 0 ? 1 : 0;
      const attackerSets = attackerSide === 0 ? p1Sets : p2Sets;
      const defenderSets = attackerSide === 0 ? p2Sets : p1Sets;
      const atkAction: RustAction = { kind: 'move', index: damagingSlot(rng, attackerSets[0]!) };
      const defAction: RustAction = { kind: 'move', index: damagingSlot(rng, defenderSets[0]!, true) };
      s1 = attackerSide === 0 ? atkAction : defAction;
      s2 = attackerSide === 0 ? defAction : atkAction;
    } else if (kind === 'switchMove' || kind === 'switchSwitch') {
      const targets1 = aliveBench(sideP1.hpFractions);
      const targets2 = aliveBench(sideP2.hpFractions);
      if (!targets1.length || (kind === 'switchSwitch' && !targets2.length)) {
        s1 = move(p1Sets[0]!);
        s2 = move(p2Sets[0]!);
      } else {
        s1 = { kind: 'switch', index: pick(rng, targets1) };
        s2 = kind === 'switchSwitch'
          ? { kind: 'switch', index: pick(rng, targets2) }
          : move(p2Sets[0]!);
      }
    } else if (kind === 'moveSwitch') {
      const targets = aliveBench(sideP2.hpFractions);
      if (!targets.length) { s1 = move(p1Sets[0]!); s2 = move(p2Sets[0]!); }
      else { s1 = move(p1Sets[0]!); s2 = { kind: 'switch', index: pick(rng, targets) }; }
    } else if (kind === 'tera') {
      const eligible: (0 | 1)[] = [];
      if (sideP1.preTera === null) eligible.push(0);
      if (sideP2.preTera === null) eligible.push(1);
      if (!eligible.length) { s1 = move(p1Sets[0]!); s2 = move(p2Sets[0]!); }
      else {
        const teraSide = pick(rng, eligible);
        const teraAction = (set: TrialSet): RustAction => ({ kind: 'moveTera', index: randomMoveSlot(rng, set) });
        s1 = teraSide === 0 ? teraAction(p1Sets[0]!) : move(p1Sets[0]!);
        s2 = teraSide === 1 ? teraAction(p2Sets[0]!) : move(p2Sets[0]!);
      }
    } else {
      s1 = move(p1Sets[0]!);
      s2 = move(p2Sets[0]!);
    }

    const forcedTarget = forcedSwitch
      ? pick(rng, aliveBench((forcedSide === 0 ? sideP1 : sideP2).hpFractions))
      : null;

    const features: string[] = [];
    const anyStatus = [...sideP1.statuses, ...sideP2.statuses].some(s => s !== null);
    const anyHazards = [sideP1.hazards, sideP2.hazards].some(h =>
      h.stealthrock + h.spikes + h.toxicspikes + h.stickyweb > 0);
    const anyBoosts = [sideP1.boosts, sideP2.boosts].some(b => Object.values(b).some(v => v !== 0));
    if (anyStatus) features.push('status');
    if (anyHazards) features.push('hazards');
    if (anyBoosts) features.push('boosts');
    if (sideP1.preTera !== null || sideP2.preTera !== null) features.push('preTera');
    if (s1.kind === 'moveTera' || s2.kind === 'moveTera') features.push('teraAction');
    if (sideP1.itemless.length || sideP2.itemless.length) features.push('itemless');
    if (s1.kind === 'switch' || s2.kind === 'switch') features.push('switchAction');
    if (forcedSwitch) features.push('forcedSwitch');
    if ([...sideP1.hpFractions, ...sideP2.hpFractions].some(f => f === 0)) features.push('fainted');

    positions.push({
      index,
      id: `m8b-${seedBase}-${index}`,
      seed: randInt(rng, 0, 0x7fffffff),
      phase,
      p1Team,
      p2Team,
      p1Order,
      p2Order,
      hpFractions: [sideP1.hpFractions, sideP2.hpFractions],
      statuses: [sideP1.statuses, sideP2.statuses],
      hazards: [sideP1.hazards, sideP2.hazards],
      boosts: [sideP1.boosts, sideP2.boosts],
      preTera: [sideP1.preTera, sideP2.preTera],
      itemless: [sideP1.itemless, sideP2.itemless],
      s1: s1!,
      s2: s2!,
      forcedSwitch,
      forcedSide,
      forcedTarget,
      features,
    });
  }
  return positions;
}

// ---------------------------------------------------------------------------
// Poke-engine state construction from a descriptor
// ---------------------------------------------------------------------------

const SIDE_CONDITION_INDEX = {
  auroraVeil: 0,
  craftyShield: 1,
  healingWish: 2,
  lightScreen: 3,
  luckyChant: 4,
  lunarDance: 5,
  matBlock: 6,
  mist: 7,
  protect: 8,
  quickGuard: 9,
  reflect: 10,
  safeguard: 11,
  spikes: 12,
  stealthrock: 13,
  stickyweb: 14,
  tailwind: 15,
  toxicCount: 16,
  toxicspikes: 17,
  wideGuard: 18,
} as const;

function hazardsToConditionArray(hazards: HazardSet): number[] {
  const values = Array.from({ length: 19 }, () => 0);
  values[SIDE_CONDITION_INDEX.spikes] = hazards.spikes;
  values[SIDE_CONDITION_INDEX.stealthrock] = hazards.stealthrock;
  values[SIDE_CONDITION_INDEX.stickyweb] = hazards.stickyweb;
  values[SIDE_CONDITION_INDEX.toxicspikes] = hazards.toxicspikes;
  return values;
}

function splitPokeState(state: string): string[] {
  const sections = state.split('/');
  if (sections.length !== 6) throw new Error(`poke state has ${sections.length} sections, expected 6`);
  return sections;
}

/** Side-string field indices (see poke-engine Side::serialize). */
const SIDE_FIELD = {
  activeIndex: 6,
  conditions: 7,
  atkBoost: 11,
  defBoost: 12,
  spaBoost: 13,
  spdBoost: 14,
  speBoost: 15,
  accBoost: 16,
  evaBoost: 17,
  forceSwitch: 22,
} as const;

/** Pokemon field indices (see poke-engine Pokemon::serialize). */
const MON_FIELD = {
  hp: 6,
  maxhp: 7,
  ability: 8,
  baseAbility: 9,
  item: 10,
  status: 18,
  sleepTurns: 20,
  terastallized: 27,
  teraType: 28,
} as const;

export function buildPokeStateForPosition(
  pos: ValidationPosition, p1: TrialSet[], p2: TrialSet[],
): string {
  const base = setsToPokeState(p1, p2);
  const sections = splitPokeState(base);
  for (const sideIdx of [0, 1] as const) {
    const fields = sections[sideIdx]!.split('=');
    for (let slot = 0; slot < 6; slot++) {
      const mon = fields[slot]!.split(',');
      const maxhp = Number(mon[MON_FIELD.maxhp]);
      const frac = pos.hpFractions[sideIdx][slot]!;
      let hp = Math.round(frac * maxhp);
      if (frac > 0 && hp < 1) hp = 1;
      mon[MON_FIELD.hp] = String(Math.min(maxhp, Math.max(0, hp)));
      const status = pos.statuses[sideIdx][slot];
      if (status) {
        mon[MON_FIELD.status] = status;
        if (status === 'SLEEP') mon[MON_FIELD.sleepTurns] = '0';
      }
      if (pos.itemless[sideIdx].includes(slot)) mon[MON_FIELD.item] = 'NONE';
      if (pos.preTera[sideIdx] === slot) mon[MON_FIELD.terastallized] = 'true';
      fields[slot] = mon.join(',');
    }
    fields[SIDE_FIELD.conditions] = hazardsToConditionArray(pos.hazards[sideIdx]).join(';');
    const boosts = pos.boosts[sideIdx];
    fields[SIDE_FIELD.atkBoost] = String(boosts.atk);
    fields[SIDE_FIELD.defBoost] = String(boosts.def);
    fields[SIDE_FIELD.spaBoost] = String(boosts.spa);
    fields[SIDE_FIELD.spdBoost] = String(boosts.spd);
    fields[SIDE_FIELD.speBoost] = String(boosts.spe);
    fields[SIDE_FIELD.accBoost] = String(boosts.accuracy);
    fields[SIDE_FIELD.evaBoost] = String(boosts.evasion);
    sections[sideIdx] = fields.join('=');
  }
  return sections.join('/');
}

// ---------------------------------------------------------------------------
// Intended-summary verification (both engines must echo the descriptor)
// ---------------------------------------------------------------------------

function expectedTypes(set: TrialSet, terastallized: boolean): string[] {
  const species = Dex.species.get(set.species ?? set.name ?? '');
  const teraType = set.teraType ?? species.types?.[0] ?? 'Normal';
  if (terastallized) return [pokeId(teraType), 'TYPELESS'];
  const types = (species.types ?? []).map(t => pokeId(t));
  while (types.length < 2) types.push('TYPELESS');
  return types.slice(0, 2);
}

export function verifySummaryAgainstPosition(
  summary: PokeSummary,
  pos: ValidationPosition,
  p1: TrialSet[],
  p2: TrialSet[],
): string[] {
  const problems: string[] = [];
  const ordered = [p1, p2];
  const labels = ['p1', 'p2'] as const;
  for (const sideIdx of [0, 1] as const) {
    const side = summary.sides[sideIdx]!;
    const sets = ordered[sideIdx]!;
    if (side.activeIndex !== 0) problems.push(`${labels[sideIdx]}.activeIndex: expected 0 got ${side.activeIndex}`);
    sets.forEach((set, slot) => {
      const mon = side.pokemon[slot];
      const label = `${labels[sideIdx]}.slot${slot}`;
      if (!mon) { problems.push(`${label}: missing`); return; }
      const expectedSpecies = pokeId(set.species ?? set.name ?? '');
      if (mon.species !== expectedSpecies) problems.push(`${label}.species: expected ${expectedSpecies} got ${mon.species}`);
      const frac = pos.hpFractions[sideIdx][slot]!;
      let expectedHp = Math.round(frac * mon.maxhp);
      if (frac > 0 && expectedHp < 1) expectedHp = 1;
      if (mon.hp !== expectedHp) problems.push(`${label}.hp: expected ${expectedHp} got ${mon.hp}`);
      const expectedStatus = pos.statuses[sideIdx][slot] ?? 'NONE';
      if (mon.status !== expectedStatus) problems.push(`${label}.status: expected ${expectedStatus} got ${mon.status}`);
      const expectedItem = pos.itemless[sideIdx].includes(slot)
        ? 'NONE'
        : (set.item ? pokeId(set.item) : 'NONE');
      if (mon.item !== expectedItem) problems.push(`${label}.item: expected ${expectedItem} got ${mon.item}`);
      const species = Dex.species.get(set.species ?? set.name ?? '');
      const expectedAbility = pokeId(set.ability ?? species.abilities?.['0'] ?? '');
      if (mon.ability !== expectedAbility) problems.push(`${label}.ability: expected ${expectedAbility} got ${mon.ability}`);
      const terastallized = pos.preTera[sideIdx] === slot;
      if (mon.terastallized !== terastallized) problems.push(`${label}.terastallized: expected ${terastallized} got ${mon.terastallized}`);
      const expectedTeraType = pokeId(set.teraType ?? species.types?.[0] ?? 'Normal');
      if (mon.teraType !== expectedTeraType) problems.push(`${label}.teraType: expected ${expectedTeraType} got ${mon.teraType}`);
      const expectedTypesList = expectedTypes(set, terastallized);
      if (JSON.stringify(mon.types) !== JSON.stringify(expectedTypesList)) {
        problems.push(`${label}.types: expected ${expectedTypesList.join('/')} got ${mon.types.join('/')}`);
      }
    });
    const hazards = pos.hazards[sideIdx];
    const conditionChecks: [string, number][] = [
      ['stealthrock', hazards.stealthrock],
      ['spikes', hazards.spikes],
      ['toxicspikes', hazards.toxicspikes],
      ['stickyweb', hazards.stickyweb],
    ];
    for (const [key, expected] of conditionChecks) {
      const got = side.sideConditions[key] ?? 0;
      if (got !== expected) problems.push(`${labels[sideIdx]}.sideConditions.${key}: expected ${expected} got ${got}`);
    }
    const boosts = pos.boosts[sideIdx];
    for (const stat of ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'] as const) {
      const got = side.boosts[stat] ?? 0;
      if (got !== boosts[stat]) problems.push(`${labels[sideIdx]}.boosts.${stat}: expected ${boosts[stat]} got ${got}`);
    }
  }
  return problems;
}

// ---------------------------------------------------------------------------
// Showdown-side mutation of a freshly built battle to match a descriptor
// ---------------------------------------------------------------------------

const POKE_TO_SHOWDOWN_STATUS: Record<string, string> = {
  BURN: 'brn',
  SLEEP: 'slp',
  FREEZE: 'frz',
  PARALYZE: 'par',
  POISON: 'psn',
  TOXIC: 'tox',
};

interface SdPokemonLike {
  hp: number;
  maxhp: number;
  fainted?: boolean;
  status: string;
  statusState?: { time?: number; stage?: number };
  item: string;
  ability: string;
  species: { name: string };
  teraType?: string;
  terastallized?: unknown;
  moves: string[];
  boosts: Record<string, number>;
  setStatus: (status: string) => boolean;
  volatiles?: Record<string, unknown>;
}

function deriveSetsFromBattle(battle: SdBattle): [TrialSet[], TrialSet[]] {
  const sides = battle.sides.map(side => side.pokemon.map(pokemon => {
    const p = pokemon as unknown as SdPokemonLike;
    return {
      species: p.species.name,
      ability: p.ability,
      item: p.item,
      teraType: p.teraType,
      moves: [...p.moves],
    } satisfies TrialSet;
  }));
  return [sides[0]!, sides[1]!];
}

/**
 * Mutate a fresh Showdown battle (ordered leads from the descriptor) to the
 * descriptor state, then verify the echo. Returns verification problems;
 * an empty array means the battle now represents the descriptor exactly
 * (as far as the shared summary surface can tell).
 */
export function applyPositionToShowdown(battle: SdBattle, pos: ValidationPosition): string[] {
  const derived = deriveSetsFromBattle(battle);
  for (const sideIdx of [0, 1] as const) {
    const side = battle.sides[sideIdx]!;
    const conditions = side.sideConditions as unknown as Record<string, { id: string; layers: number }>;
    const hazards = pos.hazards[sideIdx];
    if (hazards.stealthrock > 0) conditions.stealthrock = { id: 'stealthrock', layers: hazards.stealthrock };
    if (hazards.spikes > 0) conditions.spikes = { id: 'spikes', layers: hazards.spikes };
    if (hazards.toxicspikes > 0) conditions.toxicspikes = { id: 'toxicspikes', layers: hazards.toxicspikes };
    if (hazards.stickyweb > 0) conditions.stickyweb = { id: 'stickyweb', layers: hazards.stickyweb };
    side.pokemon.forEach((pokemon, slot) => {
      const p = pokemon as unknown as SdPokemonLike;
      const frac = pos.hpFractions[sideIdx][slot]!;
      let hp = Math.round(frac * p.maxhp);
      if (frac > 0 && hp < 1) hp = 1;
      p.hp = Math.min(p.maxhp, Math.max(0, hp));
      // A teleported hp=0 slot must also be marked fainted: Showdown's
      // drag/pivot/switch targeting keys off `fainted`, while poke-engine
      // keys off hp<=0. Leaving fainted=false makes Showdown drag in a
      // "fainted" bench mon poke-engine correctly excludes (m8b idx218).
      p.fainted = p.hp <= 0;
      if (slot === 0) {
        const boosts = pos.boosts[sideIdx];
        p.boosts.atk = boosts.atk;
        p.boosts.def = boosts.def;
        p.boosts.spa = boosts.spa;
        p.boosts.spd = boosts.spd;
        p.boosts.spe = boosts.spe;
        p.boosts.accuracy = boosts.accuracy;
        p.boosts.evasion = boosts.evasion;
      }
      if (pos.itemless[sideIdx].includes(slot)) p.item = '';
      if (pos.preTera[sideIdx] === slot) {
        const set = derived[sideIdx][slot]!;
        p.terastallized = (set.teraType ?? 'Normal') as string;
      }
      const status = pos.statuses[sideIdx][slot];
      if (status && p.hp > 0) {
        const code = POKE_TO_SHOWDOWN_STATUS[status];
        if (code) {
          try {
            p.setStatus(code);
          } catch { /* verification below reports the failure */ }
          if (code === 'slp' && p.statusState) p.statusState.time = 3;
        }
      }
    });
  }
  return verifySummaryAgainstPosition(showdownSummary(battle), pos, derived[0]!, derived[1]!);
}

// ---------------------------------------------------------------------------
// Differential comparison: Showdown outcome inside the Rust branch envelope
// ---------------------------------------------------------------------------

export interface SummaryMismatch {
  field: string;
  showdown: unknown;
  rust: unknown;
}

export interface SummaryComparison {
  ok: boolean;
  mismatches: SummaryMismatch[];
}

export function compareSummaries(args: {
  position: ValidationPosition;
  showdown: PokeSummary;
  branches: { percentage: number; state: PokeSummary }[];
}): SummaryComparison {
  const mismatches: SummaryMismatch[] = [];
  const states = args.branches.filter(b => b.percentage > 0).map(b => b.state);
  if (!states.length) {
    return { ok: false, mismatches: [{ field: 'branches', showdown: 'present', rust: 'none' }] };
  }
  const labels = ['p1', 'p2'] as const;
  const inSet = (values: unknown[], candidate: unknown): boolean =>
    values.some(v => JSON.stringify(v) === JSON.stringify(candidate));
  // Showdown reorders side.pokemon after switches (active first), while
  // poke-engine keeps team order. Align Showdown slots to Rust slots by
  // species identity (unique within a curated side; queue handles dupes).
  for (const sideIdx of [0, 1] as const) {
    const label = labels[sideIdx];
    const sdSide = args.showdown.sides[sideIdx]!;
    const rustSpecies = states[0]!.sides[sideIdx]!.pokemon.map(mon => mon.species);
    const sdSpecies = sdSide.pokemon.map(mon => mon.species);
    const speciesSetMatches =
      [...sdSpecies].sort().join('|') === [...rustSpecies].sort().join('|');
    if (!speciesSetMatches) {
      mismatches.push({
        field: `${label}.speciesSet`,
        showdown: [...sdSpecies].sort(),
        rust: [...new Set(rustSpecies)].sort(),
      });
    } else {
      const sdQueue = new Map<string, number[]>();
      sdSide.pokemon.forEach((mon, idx) => {
        const queue = sdQueue.get(mon.species) ?? [];
        queue.push(idx);
        sdQueue.set(mon.species, queue);
      });
      for (let slot = 0; slot < 6; slot++) {
        const sdSlot = sdQueue.get(rustSpecies[slot]!)?.shift();
        if (sdSlot === undefined) continue;
        const sdMon = sdSide.pokemon[sdSlot]!;
        const field = `${label}.slot${slot}`;
        const hpValues = states.map(s => s.sides[sideIdx]!.pokemon[slot]!.hp);
        const tolerance = 2 + Math.round(sdMon.maxhp * 0.005);
        if (sdMon.hp < Math.min(...hpValues) - tolerance || sdMon.hp > Math.max(...hpValues) + tolerance) {
          mismatches.push({ field: `${field}.hp`, showdown: sdMon.hp, rust: { min: Math.min(...hpValues), max: Math.max(...hpValues) } });
        }
        // Fainted Showdown pokemon carry status FNT; poke keeps NONE. A
        // fainted slot's status is not decision-relevant, so skip it.
        if (sdMon.hp > 0) {
          const statusValues = states.map(s => s.sides[sideIdx]!.pokemon[slot]!.status);
          if (!inSet(statusValues, sdMon.status)) {
            mismatches.push({ field: `${field}.status`, showdown: sdMon.status, rust: [...new Set(statusValues)] });
          }
        }
        const itemValues = states.map(s => s.sides[sideIdx]!.pokemon[slot]!.item);
        // Booster Energy is consumed at Showdown entry (item already gone
        // when the identical set is built there) while poke-engine keeps
        // the item in a teleported state. Treat that pair as equivalent;
        // its stat-boost effect is still compared through HP outcomes.
        const itemMatches = itemValues.some(v => v === sdMon.item || (sdMon.item === 'NONE' && v === 'BOOSTERENERGY'));
        if (!itemMatches) {
          mismatches.push({ field: `${field}.item`, showdown: sdMon.item, rust: [...new Set(itemValues)] });
        }
        // Showdown clears terastallized (and therefore effective types) when
        // a pokemon faints; poke-engine keeps both. Skip for fainted slots.
        if (sdMon.hp > 0) {
          const teraValues = states.map(s => s.sides[sideIdx]!.pokemon[slot]!.terastallized);
          if (!inSet(teraValues, sdMon.terastallized)) {
            mismatches.push({ field: `${field}.terastallized`, showdown: sdMon.terastallized, rust: [...new Set(teraValues)] });
          }
          const typeValues = states.map(s => s.sides[sideIdx]!.pokemon[slot]!.types.join('/'));
          if (!inSet(typeValues, sdMon.types.join('/'))) {
            mismatches.push({ field: `${field}.types`, showdown: sdMon.types, rust: [...new Set(typeValues)] });
          }
        }
        const abilityValues = states.map(s => s.sides[sideIdx]!.pokemon[slot]!.ability);
        if (!inSet(abilityValues, sdMon.ability)) {
          mismatches.push({ field: `${field}.ability`, showdown: sdMon.ability, rust: [...new Set(abilityValues)] });
        }
      }
    }
    const activeSpecies = states.map(s => {
      const side = s.sides[sideIdx]!;
      return side.pokemon[side.activeIndex]?.species ?? 'NONE';
    });
    const sdActiveMon = sdSide.pokemon[sdSide.activeIndex];
    const sdActive = sdActiveMon?.species ?? 'NONE';
    if (!inSet(activeSpecies, sdActive)) {
      mismatches.push({ field: `${label}.activeSpecies`, showdown: sdActive, rust: [...new Set(activeSpecies)] });
    }
    for (const key of ['stealthrock', 'spikes', 'toxicspikes', 'stickyweb', 'reflect', 'lightscreen', 'auroraVeil', 'tailwind']) {
      const values = states.map(s => s.sides[sideIdx]!.sideConditions[key] ?? 0);
      const sdValue = sdSide.sideConditions[key] ?? 0;
      if (!inSet(values, sdValue)) {
        mismatches.push({ field: `${label}.sideConditions.${key}`, showdown: sdValue, rust: [...new Set(values)] });
      }
    }
    // Boosts belong to the active slot. Skip when the Showdown active has
    // fainted (pending replacement; reset timing differs by representation)
    // and compare only against branches with the same active species.
    if (sdActiveMon && sdActiveMon.hp > 0) {
      const sameActiveStates = states.filter((s, i) => activeSpecies[i] === sdActive);
      if (sameActiveStates.length) {
        for (const stat of ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion']) {
          const values = sameActiveStates.map(s => s.sides[sideIdx]!.boosts[stat] ?? 0);
          const sdValue = sdSide.boosts[stat] ?? 0;
          if (!inSet(values, sdValue)) {
            mismatches.push({ field: `${label}.boosts.${stat}`, showdown: sdValue, rust: [...new Set(values)] });
          }
        }
      }
    }
  }
  if (args.showdown.winner !== null) {
    const winners = states.map(s => s.winner);
    if (!inSet(winners, args.showdown.winner)) {
      mismatches.push({ field: 'winner', showdown: args.showdown.winner, rust: [...new Set(winners)] });
    }
  }
  return { ok: mismatches.length === 0, mismatches };
}

export function hasJointBranchMatch(args: {
  position: ValidationPosition;
  showdown: PokeSummary;
  branches: { percentage: number; state: PokeSummary }[];
}): boolean {
  return args.branches.some(
    b =>
      b.percentage > 0 &&
      compareSummaries({ position: args.position, showdown: args.showdown, branches: [b] }).ok,
  );
}

// ---------------------------------------------------------------------------
// Matched-expectation comparison for the stochastic subset
// ---------------------------------------------------------------------------

export interface ExpectationComparison {
  mean: number;
  sd: number;
  se: number;
  diff: number;
  tolerance: number;
  z: number;
  pass: boolean;
  n: number;
}

export function compareExpectations(rustExpected: number, samples: number[], floor: number): ExpectationComparison {
  const n = samples.length;
  const mean = n > 0 ? samples.reduce((a, b) => a + b, 0) / n : 0;
  const variance = n > 1
    ? samples.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (n - 1)
    : 0;
  const sd = Math.sqrt(variance);
  const se = n > 0 ? sd / Math.sqrt(n) : 0;
  const diff = Math.abs(mean - rustExpected);
  const tolerance = Math.max(floor, 3 * se);
  const z = se > 0 ? diff / se : (diff === 0 ? 0 : Number.POSITIVE_INFINITY);
  return { mean, sd, se, diff, tolerance, z, pass: diff <= tolerance, n };
}

// ---------------------------------------------------------------------------
// Aggregation
// ---------------------------------------------------------------------------

export interface PositionOutcome {
  id: string;
  phase: Phase;
  status: 'pass' | 'mismatch' | 'unsupported';
  jointOk?: boolean;
  features: string[];
  mismatchFields: string[];
  unsupportedReason?: string;
}

export interface ValidationSummaryCounts {
  total: number;
  pass: number;
  mismatch: number;
  unsupported: number;
  supportedRate: number;
  byPhase: Record<Phase, number>;
  features: Record<string, number>;
  actionKinds: Record<string, number>;
  mismatchFields: Record<string, number>;
  mismatchFieldGroups: Record<string, number>;
  unsupportedReasons: Record<string, number>;
  failClosed: boolean;
  failClosedReasons: string[];
  productionRouting: 'none';
}

export function summarizeValidation(
  positions: ValidationPosition[],
  outcomes: PositionOutcome[],
): ValidationSummaryCounts {
  const byPhase: Record<Phase, number> = { early: 0, mid: 0, end: 0 };
  let pass = 0;
  let mismatch = 0;
  let unsupported = 0;
  const mismatchFields: Record<string, number> = {};
  const mismatchFieldGroups: Record<string, number> = {};
  const unsupportedReasons: Record<string, number> = {};
  for (const outcome of outcomes) {
    byPhase[outcome.phase] = (byPhase[outcome.phase] ?? 0) + 1;
    if (outcome.status === 'pass') pass++;
    else if (outcome.status === 'mismatch') mismatch++;
    else unsupported++;
    for (const field of outcome.mismatchFields) {
      mismatchFields[field] = (mismatchFields[field] ?? 0) + 1;
      const group = field.replace(/slot\d+/g, 'slotN');
      mismatchFieldGroups[group] = (mismatchFieldGroups[group] ?? 0) + 1;
    }
    if (outcome.unsupportedReason) {
      const reason = outcome.unsupportedReason.split(':')[0]!;
      unsupportedReasons[reason] = (unsupportedReasons[reason] ?? 0) + 1;
    }
  }
  const features: Record<string, number> = {};
  const featureKeys = ['status', 'hazards', 'boosts', 'preTera', 'teraAction', 'itemless', 'switchAction', 'forcedSwitch', 'fainted'];
  for (const pos of positions) {
    for (const key of featureKeys) {
      if (pos.features.includes(key)) features[key] = (features[key] ?? 0) + 1;
    }
  }
  const actionKinds: Record<string, number> = {};
  for (const pos of positions) {
    for (const action of [pos.s1, pos.s2]) {
      actionKinds[action.kind] = (actionKinds[action.kind] ?? 0) + 1;
    }
  }
  const total = outcomes.length;
  const supportedRate = total > 0 ? (pass + mismatch) / total : 0;
  const failClosedReasons: string[] = [];
  if (mismatch > 0) failClosedReasons.push(`${mismatch} deterministic mismatches`);
  if (supportedRate < 0.5) failClosedReasons.push(`supported rate ${(supportedRate * 100).toFixed(1)}% below 50%`);
  return {
    total,
    pass,
    mismatch,
    unsupported,
    supportedRate,
    byPhase,
    features,
    actionKinds,
    mismatchFields,
    mismatchFieldGroups,
    unsupportedReasons,
    failClosed: failClosedReasons.length > 0,
    failClosedReasons,
    productionRouting: 'none',
  };
}

// ---------------------------------------------------------------------------
// Campaign driver
// ---------------------------------------------------------------------------

export interface RunValidationOptions {
  binaryPath: string;
  spikesPatched?: boolean;
  positions?: number;
  seedBase?: number;
  quick?: boolean;
  stochasticSubset?: number;
  stochasticRepeats?: number;
  multiTurnChains?: number;
  multiTurnTurns?: number;
  fullBattles?: number;
  chunkSize?: number;
}

export interface ValidationReport {
  meta: Record<string, unknown>;
  coverage: Record<string, unknown>;
  stochastic: Record<string, unknown>;
  multiTurn: Record<string, unknown>;
  fullBattle: Record<string, unknown>;
  mismatchesSample: SummaryMismatch[];
  verdict: Record<string, unknown>;
  timings: Record<string, unknown>;
  limitations: string[];
}

function loadCuratedTeams(): TrialSet[][] {
  return CURATED_TEAMS.map(name => {
    const text = readFileSync(join(ROOT, `data/teams/curated/${name}.txt`), 'utf8');
    const team = Teams.import(text);
    if (!team || team.length !== 6) throw new Error(`curated team ${name} failed to load`);
    return team as TrialSet[];
  });
}

function outcomeBase(pos: ValidationPosition): Omit<PositionOutcome, 'status' | 'mismatchFields'> {
  return { id: pos.id, phase: pos.phase, features: pos.features };
}

/**
 * Booster Energy is consumed at Showdown entry (activating Protosynthesis /
 * Quark Drive) while a teleported poke-engine state still holds the item
 * unactivated, so active-slot Booster Energy positions cannot be made
 * identical by construction. They route to the unsupported fallback.
 */
function hasActiveBoosterEnergy(p1: TrialSet[], p2: TrialSet[]): boolean {
  return pokeId(p1[0]?.item ?? '') === 'BOOSTERENERGY' || pokeId(p2[0]?.item ?? '') === 'BOOSTERENERGY';
}

/** Pivot moves (U-turn, Whirlwind, ...) leave Showdown awaiting a switch
 * choice while poke-engine completes the pivot inside the step. The turn
 * is not jointly complete, so it cannot be compared. */
function isPivotPending(battle: SdBattle, sdSummary: PokeSummary): boolean {
  if (battle.requestState !== 'switch') return false;
  const activesAlive = sdSummary.sides.every(side => (side.pokemon[side.activeIndex]?.hp ?? 0) > 0);
  return activesAlive;
}

/**
 * After a main (non-forced) turn, Showdown may still await a switch choice:
 * 'pivot' when both actives are alive (pivot/drag-out pending) or 'faint'
 * when an active fainted and Showdown awaits its replacement while
 * poke-engine branches over the replacement choices inside the step.
 * Either way the turn is not jointly complete and cannot be compared
 * (m8b idx218-class main-turn faint pending was previously compared).
 */
export function pendingSwitchAfterTurn(
  battle: SdBattle, sdSummary: PokeSummary,
): 'pivot' | 'faint' | null {
  if (battle.requestState !== 'switch') return null;
  return isPivotPending(battle, sdSummary) ? 'pivot' : 'faint';
}

/** Moves leaving the user (or the target, for drag moves) to be switched. */
const PIVOT_OR_DRAG_MOVES = new Set([
  'UTURN', 'VOLTSWITCH', 'FLIPTURN', 'TELEPORT',
  'ROAR', 'WHIRLWIND', 'DRAGONTAIL', 'CIRCLETHROW',
]);

/**
 * In the forced-switch stratum the sampled pair is the KO turn. When the
 * attacker's killing move is itself a pivot/drag move, Showdown awaits
 * two switches (attacker pivot first, then the faint replacement) and
 * refuses the forced-side choice ("not your turn"), while poke-engine
 * completes only the forced replacement in the replacement step. Such
 * positions are dual-pending and route to unsupported (m8b idx203).
 */
export function forcedAttackerPivotPending(
  pos: ValidationPosition, p1: TrialSet[], p2: TrialSet[],
): boolean {
  if (!pos.forcedSwitch || pos.forcedSide === null) return false;
  const attackerSide = 1 - pos.forcedSide;
  const action = attackerSide === 0 ? pos.s1 : pos.s2;
  if (action.kind !== 'move' && action.kind !== 'moveTera') return false;
  const moveName = (attackerSide === 0 ? p1 : p2)[0]?.moves?.[action.index];
  return moveName !== undefined && PIVOT_OR_DRAG_MOVES.has(pokeId(moveName));
}

/**
 * Distinct branch worlds in which the forced defender fainted and the
 * attacker is alive. Every distinct serialized world needs its own
 * replacement step: collapsing to the highest-percentage branch drops
 * legitimate worlds (e.g. both speed-tie orders at 50/50) and manufactures
 * mismatches against the seeded Showdown tie-break (m8b idx839: Defog-first
 * clears hazards, so the replacement enters at full HP).
 */
export function forcedFaintReplacementBranches(
  branches: RustBranch[], forcedSide: 0 | 1,
): RustBranch[] {
  const seen = new Set<string>();
  const selected: RustBranch[] = [];
  for (const branch of branches) {
    const side = branch.state.sides[forcedSide]!;
    const other = branch.state.sides[1 - forcedSide]!;
    if (side.pokemon[0]!.hp > 0) continue;
    if ((other.pokemon[other.activeIndex]?.hp ?? 0) <= 0) continue;
    if (seen.has(branch.serialized)) continue;
    seen.add(branch.serialized);
    selected.push(branch);
  }
  return selected;
}

interface RetainedBranches {
  posIndex: number;
  branches: RustBranch[];
  preHpP2Slot0: number;
  preHpP1Slot0: number;
}

const moveAction = (index: number): RustAction => ({ kind: 'move', index });
const switchAction = (index: number): RustAction => ({ kind: 'switch', index });
const noneAction: RustAction = { kind: 'none', index: -1 };

async function runChunkedTasks(
  binaryPath: string,
  tasks: { id: string; type: string; state: string; [key: string]: unknown }[],
  chunkSize: number,
): Promise<Map<string, Record<string, any>>> {
  const results = new Map<string, Record<string, any>>();
  for (let i = 0; i < tasks.length; i += chunkSize) {
    const chunk = tasks.slice(i, i + chunkSize);
    if (!chunk.length) continue;
    const { results: part } = await runRustTasks(binaryPath, chunk as never);
    for (const [key, value] of part) results.set(key, value);
  }
  return results;
}

function actionInOptions(action: RustAction, options: RustAction[] | undefined): boolean {
  if (!options) return false;
  const wanted = actionId(action);
  return options.some(option => actionId(option) === wanted);
}

/** Resync builder for multi-turn chains: poke string from a Showdown summary. */
const templateCache = new Map<string, string>();
function freshTemplate(p1: TrialSet[], p2: TrialSet[]): string {
  const key = [...p1, ...p2].map(s => pokeId(s.species ?? s.name ?? '')).join('|');
  const hit = templateCache.get(key);
  if (hit) return hit;
  const state = setsToPokeState(p1, p2);
  templateCache.set(key, state);
  return state;
}

function pokeStateFromShowdownSummary(
  summary: PokeSummary, p1: TrialSet[], p2: TrialSet[],
): string | null {
  // Weather/terrain/trick room and long screens cannot be represented by
  // the fresh template; the caller stops the chain on those instead.
  const sections = splitPokeState(freshTemplate(p1, p2));
  for (const sideIdx of [0, 1] as const) {
    const fields = sections[sideIdx]!.split('=');
    const side = summary.sides[sideIdx]!;
    for (let slot = 0; slot < 6; slot++) {
      const mon = side.pokemon[slot]!;
      const fieldsMon = fields[slot]!.split(',');
      fieldsMon[MON_FIELD.hp] = String(mon.hp);
      fieldsMon[MON_FIELD.maxhp] = String(mon.maxhp);
      fieldsMon[MON_FIELD.status] = mon.status;
      fieldsMon[MON_FIELD.item] = mon.item;
      fieldsMon[MON_FIELD.ability] = mon.ability;
      fieldsMon[MON_FIELD.baseAbility] = mon.ability;
      fieldsMon[MON_FIELD.terastallized] = mon.terastallized ? 'true' : 'false';
      fieldsMon[MON_FIELD.teraType] = mon.teraType;
      fields[slot] = fieldsMon.join(',');
    }
    fields[SIDE_FIELD.activeIndex] = String(side.activeIndex);
    const conditions = Array.from({ length: 19 }, () => 0);
    conditions[SIDE_CONDITION_INDEX.spikes] = side.sideConditions.spikes ?? 0;
    conditions[SIDE_CONDITION_INDEX.stealthrock] = side.sideConditions.stealthrock ?? 0;
    conditions[SIDE_CONDITION_INDEX.stickyweb] = side.sideConditions.stickyweb ?? 0;
    conditions[SIDE_CONDITION_INDEX.toxicspikes] = side.sideConditions.toxicspikes ?? 0;
    fields[SIDE_FIELD.conditions] = conditions.join(';');
    fields[SIDE_FIELD.atkBoost] = String(side.boosts.atk ?? 0);
    fields[SIDE_FIELD.defBoost] = String(side.boosts.def ?? 0);
    fields[SIDE_FIELD.spaBoost] = String(side.boosts.spa ?? 0);
    fields[SIDE_FIELD.spdBoost] = String(side.boosts.spd ?? 0);
    fields[SIDE_FIELD.speBoost] = String(side.boosts.spe ?? 0);
    fields[SIDE_FIELD.accBoost] = String(side.boosts.accuracy ?? 0);
    fields[SIDE_FIELD.evaBoost] = String(side.boosts.evasion ?? 0);
    fields[SIDE_FIELD.forceSwitch] = 'false';
    sections[sideIdx] = fields.join('=');
  }
  return sections.join('/');
}

function chainMoveSlot(summary: PokeSummary, sideIdx: 0 | 1, preferDamaging: boolean, rng: Rng): number {
  const side = summary.sides[sideIdx]!;
  const active = side.pokemon[side.activeIndex]!;
  const realMoves = active.moves
    .map((name, i) => ({ name, i }))
    .filter(entry => entry.name !== 'NONE');
  if (!realMoves.length) return 0;
  if (preferDamaging) {
    const damaging = realMoves.filter(entry => moveInfo(entry.name).basePower > 0);
    if (damaging.length) return pick(rng, damaging).i;
  }
  return pick(rng, realMoves).i;
}

function firstAliveBench(summary: PokeSideSummary): number | null {
  const found = summary.pokemon.findIndex((mon, i) => i !== summary.activeIndex && mon.hp > 0);
  return found >= 0 ? found : null;
}

function hasVolatile(battle: SdBattle): boolean {
  for (const side of battle.sides) {
    for (const pokemon of side.pokemon) {
      const volatiles = (pokemon as unknown as SdPokemonLike).volatiles;
      if (volatiles && Object.keys(volatiles).length > 0) return true;
    }
  }
  const any = battle as unknown as { weatherID?: string; pseudoWeather?: Record<string, unknown> };
  if (any.weatherID && any.weatherID !== '') return true;
  if (any.pseudoWeather && Object.keys(any.pseudoWeather).length > 0) return true;
  return false;
}

function hasLongScreens(summary: PokeSummary): boolean {
  for (const side of summary.sides) {
    const sc = side.sideConditions;
    if ((sc.reflect ?? 0) > 0 || (sc.lightscreen ?? 0) > 0 || (sc.auroraVeil ?? 0) > 0 || (sc.tailwind ?? 0) > 0) return true;
  }
  return false;
}

interface ChainState {
  pos: ValidationPosition;
  battle: SdBattle;
  p1: TrialSet[];
  p2: TrialSet[];
  stopped: string | null;
}

async function runMultiTurnChains(
  binaryPath: string,
  chains: ChainState[],
  turns: number,
  seedBase: number,
): Promise<Record<string, unknown>> {
  let turnsCompared = 0;
  let turnsPassed = 0;
  let turnsMismatch = 0;
  const stopped: Record<string, number> = {};
  let active = chains.filter(chain => !chain.stopped);
  for (let round = 0; round < turns; round++) {
    const next: ChainState[] = [];
    const tasks: { id: string; type: string; state: string; s1: RustAction; s2: RustAction; branchOnDamage: boolean }[] = [];
    const actionsByChain = new Map<ChainState, { s1: RustAction; s2: RustAction }>();
    for (const chain of active) {
      const { battle, pos } = chain;
      if ((battle as unknown as { winner?: string }).winner || battle.requestState !== 'move') {
        chain.stopped = battle.requestState === 'switch' ? 'switch-request' : 'ended';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      if (hasVolatile(battle)) {
        chain.stopped = 'volatile-unsupported';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      const summary = showdownSummary(battle);
      if (hasLongScreens(summary)) {
        chain.stopped = 'screens-unsupported';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      const rng = mulberry32((seedBase ^ (pos.index * 131 + round * 1009)) >>> 0);
      let s1: RustAction;
      let s2: RustAction;
      const pattern = (pos.index + round) % 4;
      if (pattern === 1) {
        const target = firstAliveBench(summary.sides[0]);
        s1 = target !== null ? switchAction(target) : moveAction(chainMoveSlot(summary, 0, true, rng));
        s2 = moveAction(chainMoveSlot(summary, 1, true, rng));
      } else if (pattern === 2) {
        const teraUsed = summary.sides.some(side => side.pokemon.some(mon => mon.terastallized));
        if (!teraUsed && chance(rng, 1)) {
          s1 = moveAction(chainMoveSlot(summary, 0, true, rng));
          s2 = { kind: 'moveTera', index: chainMoveSlot(summary, 1, true, rng) };
        } else {
          s1 = moveAction(chainMoveSlot(summary, 0, true, rng));
          s2 = moveAction(chainMoveSlot(summary, 1, true, rng));
        }
      } else if (pattern === 3) {
        s1 = moveAction(chainMoveSlot(summary, 0, false, rng));
        s2 = moveAction(chainMoveSlot(summary, 1, false, rng));
      } else {
        s1 = moveAction(chainMoveSlot(summary, 0, true, rng));
        s2 = moveAction(chainMoveSlot(summary, 1, true, rng));
      }
      const pokeState = pokeStateFromShowdownSummary(summary, chain.p1, chain.p2);
      if (!pokeState) {
        chain.stopped = 'resync-unsupported';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      actionsByChain.set(chain, { s1, s2 });
      tasks.push({ id: `chain-${pos.index}-${round}`, type: 'step', state: pokeState, s1, s2, branchOnDamage: true });
      next.push(chain);
    }
    if (!tasks.length) break;
    const results = await runRustTasks(binaryPath, tasks as never);
    for (const chain of next) {
      const roundIndex = round;
      const actions = actionsByChain.get(chain)!;
      const rustResult = results.results.get(`chain-${chain.pos.index}-${roundIndex}`);
      const branches = (rustResult?.branches as RustBranch[] | undefined) ?? [];
      const sd = applyShowdownTurn(chain.battle, actions.s1, actions.s2);
      if (!branches.length || rustResult?.error) {
        chain.stopped = 'poke-step-error';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      if (!sd.valid) {
        chain.stopped = 'showdown-rejected';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      if (isPivotPending(chain.battle, sd.summary)) {
        chain.stopped = 'pivot-switch-pending';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
        continue;
      }
      turnsCompared++;
      const comparison = compareSummaries({ position: chain.pos, showdown: sd.summary, branches });
      if (comparison.ok) turnsPassed++;
      else {
        turnsMismatch++;
        chain.stopped = 'deterministic-mismatch';
        stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
      }
    }
    active = next.filter(chain => !chain.stopped);
    if (!active.length) break;
  }
  for (const chain of active) {
    chain.stopped = chain.stopped ?? 'completed-turns';
    stopped[chain.stopped] = (stopped[chain.stopped] ?? 0) + 1;
  }
  return {
    chains: chains.length,
    turnsRequested: turns,
    turnsCompared,
    turnsPassed,
    turnsMismatch,
    stopped,
  };
}

// ---------------------------------------------------------------------------
// Full-battle throughput probe
// ---------------------------------------------------------------------------

function sdPolicyChoice(battle: SdBattle, sideIdx: 0 | 1, rng: Rng, teraUsed: Set<number>): string {
  const side = battle.sides[sideIdx]!;
  const active = side.active[0] as unknown as SdPokemonLike & { moves: string[] };
  const bench = side.pokemon
    .map((pokemon, i) => ({ pokemon: pokemon as unknown as SdPokemonLike, i }))
    .filter(entry => entry.i !== side.pokemon.indexOf(active as never) && entry.pokemon.hp > 0);
  if (chance(rng, 0.12) && bench.length) {
    const target = pick(rng, bench);
    return `switch ${target.i + 1}`;
  }
  const moveSlots = active.moves.map((name, i) => ({ name, i }));
  const damaging = moveSlots.filter(entry => moveInfo(entry.name).basePower > 0);
  const pool = damaging.length && chance(rng, 0.8) ? damaging : moveSlots;
  const chosen = pool.length ? pick(rng, pool) : { i: 0 };
  const sideTeraUsed = teraUsed.has(sideIdx) || side.pokemon.some(p => Boolean((p as unknown as SdPokemonLike).terastallized));
  if (!sideTeraUsed && chance(rng, 0.06)) {
    teraUsed.add(sideIdx);
    return `move ${chosen.i + 1} terastallize`;
  }
  return `move ${chosen.i + 1}`;
}

function playShowdownBattle(
  p1: TrialSet[], p2: TrialSet[], seed: [number, number, number, number], maxTurns: number,
): { winner: string | null; turns: number; completed: boolean; wallMs: number } {
  const started = performance.now();
  const battle = buildShowdownBattle(p1, p2, seed);
  const teraUsed = new Set<number>();
  let turns = 0;
  let iterations = 0;
  while (turns < maxTurns && iterations < maxTurns * 20 + 100) {
    iterations++;
    const winner = (battle as unknown as { winner?: string }).winner;
    if (winner) break;
    if (battle.requestState === 'teampreview') {
      battle.makeChoices('team 1', 'team 1');
      continue;
    }
    const switchSideIdx = battle.sides.findIndex(side =>
      (side as unknown as { requestState?: string }).requestState === 'switch');
    if (battle.requestState === 'switch' && switchSideIdx >= 0) {
      const side = battle.sides[switchSideIdx]!;
      const benchIdx = side.pokemon.findIndex(pokemon => (pokemon as unknown as SdPokemonLike).hp > 0 && !pokemon.isActive);
      if (benchIdx < 0) break;
      const accepted = battle.choose(switchSideIdx === 0 ? 'p1' : 'p2', `switch ${benchIdx + 1}`);
      if (!accepted) break;
      continue;
    }
    const rng = mulberry32((seed[0] ^ (turns * 2654435761)) >>> 0);
    battle.choose('p1', sdPolicyChoice(battle, 0, rng, teraUsed));
    battle.choose('p2', sdPolicyChoice(battle, 1, rng, teraUsed));
    turns++;
  }
  const winner = (battle as unknown as { winner?: string }).winner ?? null;
  return { winner: winner ?? null, turns, completed: Boolean(winner), wallMs: performance.now() - started };
}

interface RustBattleState {
  id: number;
  p1: TrialSet[];
  p2: TrialSet[];
  state: string;
  summary: PokeSummary;
  speciesSignature: string;
  turns: number;
  done: boolean;
  winner: string | null;
  fallbackReason: string | null;
  teraUsed: [boolean, boolean];
}

function rustPolicyChoice(
  summary: PokeSummary,
  sideIdx: 0 | 1,
  options: RustAction[],
  rng: Rng,
  teraUsed: boolean,
): RustAction {
  void summary;
  const switches = options.filter(a => a.kind === 'switch');
  const moves = options.filter(a => a.kind === 'move');
  const teraMoves = options.filter(a => a.kind === 'moveTera');
  const sideSummary = summary.sides[sideIdx]!;
  const aliveSwitches = switches.filter(a => (sideSummary.pokemon[a.index]?.hp ?? 0) > 0);
  if (options.length && options.every(a => a.kind === 'switch')) {
    return aliveSwitches[0] ?? switches[0]!;
  }
  if (options.some(a => a.kind === 'none')) return noneAction;
  if (chance(rng, 0.12) && aliveSwitches.length) return pick(rng, aliveSwitches);
  if (!teraUsed && teraMoves.length && chance(rng, 0.06)) return pick(rng, teraMoves);
  if (moves.length) {
    const active = sideSummary.pokemon[sideSummary.activeIndex]!;
    const damaging = moves.filter(a => moveInfo(active.moves[a.index] ?? '').basePower > 0);
    return pick(rng, damaging.length ? damaging : moves);
  }
  return options[0] ?? noneAction;
}

async function runFullBattleProbe(
  binaryPath: string,
  teams: TrialSet[][],
  opts: { battles: number; seedBase: number; maxTurns: number },
): Promise<Record<string, unknown>> {
  const { battles, seedBase, maxTurns } = opts;
  // Showdown arm.
  const sdStarted = performance.now();
  const sdCpuStart = process.cpuUsage();
  const sdResults: { winner: string | null; turns: number; completed: boolean }[] = [];
  let sdWallMs = 0;
  for (let i = 0; i < battles; i++) {
    const p1 = teams[i % teams.length]!;
    const p2 = teams[(i + 1) % teams.length]!;
    const result = playShowdownBattle(p1, p2, battleSeed(seedBase, 700000 + i), maxTurns);
    sdWallMs += result.wallMs;
    sdResults.push(result);
  }
  const sdWallTotal = performance.now() - sdStarted;
  const sdCpuMs = cpuDeltaMs(sdCpuStart);
  const sdTurns = sdResults.reduce((sum, r) => sum + r.turns, 0);

  // Rust arm, round-batched across battles.
  const rustStarted = performance.now();
  const rustCpuStart = process.cpuUsage();
  const rustBattles: RustBattleState[] = [];
  const summaryTasks: { id: string; type: string; state: string }[] = [];
  for (let i = 0; i < battles; i++) {
    const p1 = teams[i % teams.length]!;
    const p2 = teams[(i + 1) % teams.length]!;
    const state = setsToPokeState(p1, p2);
    summaryTasks.push({ id: `fb-init-${i}`, type: 'summary', state });
    rustBattles.push({
      id: i,
      p1,
      p2,
      state,
      summary: null as unknown as PokeSummary,
      speciesSignature: '',
      turns: 0,
      done: false,
      winner: null,
      fallbackReason: null,
      teraUsed: [false, false],
    });
  }
  const initResults = await runRustTasks(binaryPath, summaryTasks as never);
  for (const battle of rustBattles) {
    const result = initResults.results.get(`fb-init-${battle.id}`);
    if (!result || result.error || !result.state) {
      battle.done = true;
      battle.fallbackReason = 'initial-summary-error';
      continue;
    }
    battle.summary = result.state as PokeSummary;
    battle.speciesSignature = battle.summary.sides
      .flatMap(side => side.pokemon.map(mon => mon.species))
      .join(',');
  }
  let rounds = 0;
  while (rounds < maxTurns && rustBattles.some(b => !b.done)) {
    rounds++;
    const live = rustBattles.filter(b => !b.done);
    const optionTasks = live.map(b => ({ id: `fb-opt-${b.id}-${rounds}`, type: 'options', state: b.state }));
    const optionResults = await runRustTasks(binaryPath, optionTasks as never);
    const stepTasks: { id: string; type: string; state: string; s1: RustAction; s2: RustAction; branchOnDamage: boolean }[] = [];
    const chosenByBattle = new Map<number, { s1: RustAction; s2: RustAction }>();
    for (const battle of live) {
      const opt = optionResults.results.get(`fb-opt-${battle.id}-${rounds}`);
      const s1Options = opt?.s1 as RustAction[] | undefined;
      const s2Options = opt?.s2 as RustAction[] | undefined;
      if (opt?.error || !s1Options || !s2Options) {
        battle.done = true;
        battle.fallbackReason = 'options-error';
        continue;
      }
      const rng = mulberry32((seedBase ^ battle.id * 97 ^ rounds * 7919) >>> 0);
      const s1 = rustPolicyChoice(battle.summary, 0, s1Options, rng, battle.teraUsed[0]!);
      const s2 = rustPolicyChoice(battle.summary, 1, s2Options, rng, battle.teraUsed[1]!);
      if (s1.kind === 'moveTera') battle.teraUsed[0] = true;
      if (s2.kind === 'moveTera') battle.teraUsed[1] = true;
      if (s1.kind === 'none' && s2.kind === 'none') {
        battle.done = true;
        battle.fallbackReason = 'no-progress';
        continue;
      }
      chosenByBattle.set(battle.id, { s1, s2 });
      stepTasks.push({
        id: `fb-step-${battle.id}-${rounds}`, type: 'step', state: battle.state, s1, s2, branchOnDamage: true,
      });
    }
    if (!stepTasks.length) break;
    const stepResults = await runRustTasks(binaryPath, stepTasks as never);
    for (const battle of live) {
      if (battle.done || !chosenByBattle.has(battle.id)) continue;
      const result = stepResults.results.get(`fb-step-${battle.id}-${rounds}`);
      const branches = result?.branches as RustBranch[] | undefined;
      if (result?.error || !branches?.length) {
        battle.done = true;
        battle.fallbackReason = 'step-error';
        continue;
      }
      const branch = primaryBranch(branches);
      const signature = branch.state.sides.flatMap(side => side.pokemon.map(mon => mon.species)).join(',');
      if (signature !== battle.speciesSignature) {
        battle.done = true;
        battle.fallbackReason = 'species-echo';
        continue;
      }
      battle.state = branch.serialized;
      battle.summary = branch.state;
      battle.turns++;
      if (branch.state.winner) {
        const loserIdx = branch.state.winner === 'p1' ? 1 : 0;
        const loserAlive = branch.state.sides[loserIdx]!.pokemon.some(mon => mon.hp > 0);
        if (loserAlive) {
          battle.done = true;
          battle.fallbackReason = 'winner-inconsistent';
          continue;
        }
        battle.done = true;
        battle.winner = branch.state.winner;
      }
    }
  }
  for (const battle of rustBattles) {
    if (!battle.done) {
      battle.done = true;
      battle.fallbackReason = battle.fallbackReason ?? 'max-turns';
    }
  }
  const rustWallTotal = performance.now() - rustStarted;
  const rustCpuMs = cpuDeltaMs(rustCpuStart);
  const rustTurns = rustBattles.reduce((sum, b) => sum + b.turns, 0);
  const completed = rustBattles.filter(b => b.winner !== null).length;
  const fallbackReasons: Record<string, number> = {};
  for (const b of rustBattles) {
    if (b.fallbackReason && !(b.winner !== null && b.fallbackReason === 'max-turns')) {
      fallbackReasons[b.fallbackReason] = (fallbackReasons[b.fallbackReason] ?? 0) + 1;
    }
  }
  let winnerAgreementCount = 0;
  let winnerCompared = 0;
  rustBattles.forEach((battle, i) => {
    const sd = sdResults[i];
    if (battle.winner !== null && sd?.completed) {
      winnerCompared++;
      if (battle.winner === sd.winner) winnerAgreementCount++;
    }
  });
  return {
    battles: rustBattles.map(b => ({
      id: b.id,
      winner: b.winner,
      completed: b.winner !== null,
      turns: b.turns,
      fallbackReason: b.winner !== null ? null : b.fallbackReason,
    })),
    showdown: {
      battles: sdResults.length,
      completed: sdResults.filter(r => r.completed).length,
      turns: sdTurns,
      wallMs: round1(sdWallTotal),
      nodeCpuMs: round1(sdCpuMs),
      turnsPerSecond: sdWallTotal > 0 ? round1(sdTurns / (sdWallTotal / 1000)) : 0,
      turnsPerHour: sdWallTotal > 0 ? round1(sdTurns / (sdWallTotal / 3_600_000)) : 0,
      perBattleWallMs: round1(sdWallMs),
    },
    rust: {
      battles: rustBattles.length,
      completed,
      fallbackBattles: rustBattles.filter(b => b.winner === null).length,
      fallbackReasons,
      turns: rustTurns,
      wallMs: round1(rustWallTotal),
      nodeCpuMs: round1(rustCpuMs),
      turnsPerSecond: rustWallTotal > 0 ? round1(rustTurns / (rustWallTotal / 1000)) : 0,
      turnsPerHour: rustWallTotal > 0 ? round1(rustTurns / (rustWallTotal / 3_600_000)) : 0,
      note: 'Rust arm steps the primary (highest-percentage) branch each turn and spawns the batch binary per round; turnsPerSecond includes round spawn/IPC. Node CPU excludes child CPU.',
    },
    winnerAgreement: {
      compared: winnerCompared,
      agree: winnerAgreementCount,
      note: 'Descriptive only: primary-branch stepping vs single-sample Showdown outcomes diverge stochastically even for a correct engine.',
    },
  };
}

function cpuDeltaMs(before: { user: number; system: number }): number {
  const after = process.cpuUsage();
  return Math.max(0, (after.user - before.user) + (after.system - before.system)) / 1000;
}

const round1 = (value: number): number => Math.round(value * 10) / 10;

export async function runRustValidation(opts: RunValidationOptions): Promise<ValidationReport> {
  const startedAll = performance.now();
  const quick = opts.quick ?? false;
  const positionsCount = opts.positions ?? (quick ? 240 : 10000);
  const seedBase = opts.seedBase ?? 20261212;
  const stochasticSubset = opts.stochasticSubset ?? (quick ? 24 : 120);
  const stochasticRepeats = opts.stochasticRepeats ?? (quick ? 8 : 16);
  const multiTurnChainsCount = opts.multiTurnChains ?? (quick ? 12 : 40);
  const multiTurnTurns = opts.multiTurnTurns ?? 5;
  const fullBattlesCount = opts.fullBattles ?? (quick ? 6 : 24);
  const chunkSize = opts.chunkSize ?? 1000;

  const teams = loadCuratedTeams();
  const positions = sampleValidationPositions({ count: positionsCount, seedBase, teams });
  const outcomes = new Array<PositionOutcome>(positionsCount);
  const mismatchSample: (SummaryMismatch & { positionId: string })[] = [];
  // Retain branches for a candidate pool (first 60 non-forced per phase) for
  // the stochastic subset; serialized states are dropped to bound memory.
  const retained = new Map<number, RetainedBranches>();
  const retainedPerPhase: Record<Phase, number> = { early: 0, mid: 0, end: 0 };

  const mainStarted = performance.now();
  for (let chunkStart = 0; chunkStart < positions.length; chunkStart += chunkSize) {
    const chunk = positions.slice(chunkStart, chunkStart + chunkSize);
    type Prepared = {
      pos: ValidationPosition;
      p1: TrialSet[];
      p2: TrialSet[];
      pokeState: string | null;
      preHp: [number, number];
    };
    const prepared: Prepared[] = [];
    const summaryTasks: { id: string; type: string; state: string }[] = [];
    for (const pos of chunk) {
      const { p1, p2 } = orderedSetsForPosition(pos, teams);
      let pokeState: string | null = null;
      let preHp: [number, number] = [0, 0];
      try {
        pokeState = buildPokeStateForPosition(pos, p1, p2);
        const sections = splitPokeState(pokeState);
        for (const sideIdx of [0, 1] as const) {
          const mon = sections[sideIdx]!.split('=')[0]!.split(',');
          preHp[sideIdx] = Number(mon[MON_FIELD.hp]);
        }
      } catch (error) {
        const reason = error instanceof UnsupportedPositionError
          ? `converter-unsupported: ${error.message}`
          : `converter-error: ${error instanceof Error ? error.message : String(error)}`;
        outcomes[pos.index] = { ...outcomeBase(pos), status: 'unsupported', mismatchFields: [], unsupportedReason: reason };
      }
      prepared.push({ pos, p1, p2, pokeState, preHp });
      if (pokeState) summaryTasks.push({ id: `sum-${pos.index}`, type: 'summary', state: pokeState });
    }

    const echoResults = await runChunkedTasks(opts.binaryPath, summaryTasks, chunkSize);
    const echoOk: Prepared[] = [];
    for (const entry of prepared) {
      if (!entry.pokeState) continue;
      const pos = entry.pos;
      const result = echoResults.get(`sum-${pos.index}`);
      if (!result || result.error || !result.state) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `poke-summary-error: ${String(result?.error ?? 'no result')}`,
        };
        continue;
      }
      const problems = verifySummaryAgainstPosition(result.state as PokeSummary, pos, entry.p1, entry.p2);
      if (problems.length) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `poke-echo: ${problems[0]}`,
        };
        continue;
      }
      echoOk.push(entry);
    }

    const optionTasks = echoOk.map(entry => ({
      id: `opt-${entry.pos.index}`, type: 'options', state: entry.pokeState!,
    }));
    const optionResults = await runChunkedTasks(opts.binaryPath, optionTasks, chunkSize);
    const stepReady: Prepared[] = [];
    for (const entry of echoOk) {
      const pos = entry.pos;
      const opt = optionResults.get(`opt-${pos.index}`);
      if (!opt || opt.error) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `poke-options-error: ${String(opt?.error ?? 'no result')}`,
        };
        continue;
      }
      const s1Ok = actionInOptions(pos.s1, opt.s1 as RustAction[] | undefined);
      const s2Ok = actionInOptions(pos.s2, opt.s2 as RustAction[] | undefined);
      if (!s1Ok || !s2Ok) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `action-not-in-poke-options: s1=${actionId(pos.s1)}:${s1Ok} s2=${actionId(pos.s2)}:${s2Ok}`,
        };
        continue;
      }
      stepReady.push(entry);
    }

    const stepTasks = stepReady.map(entry => ({
      id: `step-${entry.pos.index}`,
      type: 'step',
      state: entry.pokeState!,
      s1: entry.pos.s1,
      s2: entry.pos.s2,
      branchOnDamage: true,
    }));
    const stepResults = await runChunkedTasks(opts.binaryPath, stepTasks, chunkSize);

    // Forced-switch replacements need a second step round after the KO turn.
    const forcedReplacementTasks: { id: string; type: string; state: string; s1: RustAction; s2: RustAction; branchOnDamage: boolean }[] = [];
    const forcedReplacementPosition = new Map<string, number>();
    const forcedSdBattles = new Map<number, SdBattle>();

    for (const entry of stepReady) {
      const pos = entry.pos;
      const battle = buildShowdownBattle(entry.p1, entry.p2, battleSeed(seedBase, pos.index * 7 + 1));
      const setupProblems = applyPositionToShowdown(battle, pos);
      if (setupProblems.length) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `showdown-setup: ${setupProblems[0]}`,
        };
        continue;
      }
      const stepResult = stepResults.get(`step-${pos.index}`);
      const branches = (stepResult?.branches as RustBranch[] | undefined) ?? [];
      if (hasActiveBoosterEnergy(entry.p1, entry.p2)) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: 'booster-energy-entry: active Booster Energy cannot be made identical by teleport construction',
        };
        continue;
      }
      const retainCandidate = !pos.forcedSwitch && retainedPerPhase[pos.phase] < 60 && branches.length > 0;
      if (retainCandidate) {
        retainedPerPhase[pos.phase]++;
        retained.set(pos.index, {
          posIndex: pos.index,
          branches: branches.map(b => ({ percentage: b.percentage, score: b.score, state: b.state, serialized: '' })),
          preHpP1Slot0: entry.preHp[0],
          preHpP2Slot0: entry.preHp[1],
        });
      }
      if (!branches.length || stepResult?.error) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `poke-step-error: ${String(stepResult?.error ?? 'no branches')}`,
        };
        continue;
      }

      if (!pos.forcedSwitch) {
        const sd = applyShowdownTurn(battle, pos.s1, pos.s2);
        if (!sd.valid) {
          outcomes[pos.index] = {
            ...outcomeBase(pos), status: 'mismatch', mismatchFields: ['choice-acceptance'],
            unsupportedReason: `showdown-rejected: ${sd.error}`,
          };
          if (mismatchSample.length < 200) {
            mismatchSample.push({ positionId: pos.id, field: 'choice-acceptance', showdown: sd.error ?? 'rejected', rust: 'accepted (in poke options)' });
          }
          continue;
        }
        const pendingSwitch = pendingSwitchAfterTurn(battle, sd.summary);
        if (pendingSwitch) {
          outcomes[pos.index] = {
            ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
            unsupportedReason: pendingSwitch === 'pivot'
              ? 'pivot-switch-pending: Showdown awaits the pivot switch choice poke-engine completes inside the step'
              : 'switch-pending-after-turn: Showdown awaits a replacement switch poke-engine branches inside the step',
          };
          continue;
        }
        const comparison = compareSummaries({ position: pos, showdown: sd.summary, branches });
        const jointOk = comparison.ok ? hasJointBranchMatch({ position: pos, showdown: sd.summary, branches }) : false;
        outcomes[pos.index] = {
          ...outcomeBase(pos),
          status: comparison.ok ? 'pass' : 'mismatch',
          jointOk,
          mismatchFields: comparison.mismatches.map(m => m.field),
        };
        if (!comparison.ok) {
          for (const m of comparison.mismatches) {
            if (mismatchSample.length < 200) {
              mismatchSample.push({ positionId: pos.id, field: m.field, showdown: m.showdown, rust: m.rust });
            }
          }
        }
        continue;
      }

      // Forced-switch stratum: the sampled pair is the KO turn; both engines
      // must reach a pending-replacement state, then the replacement switch.
      const forcedSide = pos.forcedSide!;
      const sdPre = applyShowdownTurn(battle, pos.s1, pos.s2);
      if (!sdPre.valid) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `forced-construction-rejected: ${sdPre.error}`,
        };
        continue;
      }
      const sdFainted = sdPre.summary.sides[forcedSide]!.pokemon[0]!.hp <= 0;
      const sdPending = battle.requestState === 'switch';
      const attackerAlive = sdPre.summary.sides[1 - forcedSide]!.pokemon[0]!.hp > 0;
      if (!sdFainted || !sdPending || !attackerAlive) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: `forced-construction-failed: fainted=${sdFainted} pending=${sdPending} attackerAlive=${attackerAlive}`,
        };
        continue;
      }
      if (forcedAttackerPivotPending(pos, entry.p1, entry.p2)) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
          unsupportedReason: 'forced-pivot-pending: attacker pivot/drag move leaves both sides awaiting switches (attacker first); poke-engine completes only the forced replacement here',
        };
        continue;
      }
      const faintBranches = forcedFaintReplacementBranches(branches, forcedSide);
      if (!faintBranches.length) {
        outcomes[pos.index] = {
          ...outcomeBase(pos), status: 'mismatch', mismatchFields: ['forcedSwitch.faintBranch'],
        };
        if (mismatchSample.length < 200) {
          mismatchSample.push({ positionId: pos.id, field: 'forcedSwitch.faintBranch', showdown: 'defender fainted, replacement pending', rust: 'no fainting branch' });
        }
        continue;
      }
      forcedSdBattles.set(pos.index, battle);
      const replacement: RustAction = switchAction(pos.forcedTarget!);
      const partner: RustAction = noneAction;
      faintBranches.forEach((faintBranch, branchIdx) => {
        const taskId = `repl-${pos.index}-${branchIdx}`;
        forcedReplacementPosition.set(taskId, pos.index);
        forcedReplacementTasks.push({
          id: taskId,
          type: 'step',
          state: faintBranch.serialized,
          s1: forcedSide === 0 ? replacement : partner,
          s2: forcedSide === 1 ? replacement : partner,
          branchOnDamage: true,
        });
      });
    }

    if (forcedReplacementTasks.length) {
      const replResults = await runChunkedTasks(opts.binaryPath, forcedReplacementTasks, chunkSize);
      const replTasksByPosition = new Map<number, string[]>();
      for (const task of forcedReplacementTasks) {
        const posIndex = forcedReplacementPosition.get(task.id)!;
        const taskIds = replTasksByPosition.get(posIndex) ?? [];
        taskIds.push(task.id);
        replTasksByPosition.set(posIndex, taskIds);
      }
      for (const [posIndex, taskIds] of replTasksByPosition) {
        const pos = positions[posIndex]!;
        const battle = forcedSdBattles.get(posIndex)!;
        const forcedSide = pos.forcedSide!;
        const player = forcedSide === 0 ? 'p1' : 'p2';
        const choiceOk = battle.choose(player, showdownChoiceFor(switchAction(pos.forcedTarget!)));
        if (!choiceOk) {
          // Never compare against a stale pre-switch summary: a rejected
          // choice (e.g. dual-pending pivot above) is unsupported, not a
          // deterministic mismatch.
          const choiceError = (battle.sides[forcedSide]!.choice as { error?: string } | undefined)?.error;
          outcomes[posIndex] = {
            ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
            unsupportedReason: `forced-replacement-choice-rejected: ${choiceError ?? showdownChoiceFor(switchAction(pos.forcedTarget!))}`,
          };
          continue;
        }
        const sdSummary = showdownSummary(battle);
        const branches: RustBranch[] = [];
        let stepError: string | null = null;
        for (const taskId of taskIds) {
          const result = replResults.get(taskId);
          const taskBranches = (result?.branches as RustBranch[] | undefined) ?? [];
          if (!taskBranches.length || result?.error) {
            stepError = String(result?.error ?? 'no branches');
            break;
          }
          branches.push(...taskBranches);
        }
        if (stepError !== null) {
          outcomes[posIndex] = {
            ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
            unsupportedReason: `forced-replacement-step-error: ${stepError}`,
          };
          continue;
        }
        const comparison = compareSummaries({ position: pos, showdown: sdSummary, branches });
        const jointOk = comparison.ok ? hasJointBranchMatch({ position: pos, showdown: sdSummary, branches }) : false;
        outcomes[posIndex] = {
          ...outcomeBase(pos),
          status: comparison.ok ? 'pass' : 'mismatch',
          jointOk,
          mismatchFields: comparison.mismatches.map(m => m.field),
        };
        if (!comparison.ok) {
          for (const m of comparison.mismatches) {
            if (mismatchSample.length < 200) {
              mismatchSample.push({ positionId: pos.id, field: m.field, showdown: m.showdown, rust: m.rust });
            }
          }
        }
      }
    }
  }
  const mainWallMs = performance.now() - mainStarted;

  for (let i = 0; i < outcomes.length; i++) {
    if (!outcomes[i]) {
      const pos = positions[i]!;
      outcomes[i] = {
        ...outcomeBase(pos), status: 'unsupported', mismatchFields: [],
        unsupportedReason: 'internal-no-outcome',
      };
    }
  }
  const summary = summarizeValidation(positions, outcomes);
  // Post-hoc diagnostics for suspected divergence classes. These do not
  // change outcomes; they quantify how mismatches concentrate.
  const diagnostics = {
    note: 'Suspected-class tags computed from descriptors vs outcomes; classes overlap.',
    spikesLayer2PlusSwitchIn: { positions: 0, mismatch: 0 },
    toxicOrbInvolved: { positions: 0, mismatch: 0 },
    freezeActive: { positions: 0, mismatch: 0 },
    sleepActive: { positions: 0, mismatch: 0 },
    boosterActive: { positions: 0, mismatch: 0 },
  };
  positions.forEach((pos, i) => {
    const outcome = outcomes[i]!;
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    const involved = (label: keyof typeof diagnostics, condition: boolean) => {
      if (!condition) return;
      const bucket = diagnostics[label] as { positions: number; mismatch: number };
      bucket.positions++;
      if (outcome.status === 'mismatch') bucket.mismatch++;
    };
    const spikesSuspect =
      (pos.hazards[0].spikes >= 2 && pos.s1.kind === 'switch') ||
      (pos.hazards[1].spikes >= 2 && pos.s2.kind === 'switch');
    involved('spikesLayer2PlusSwitchIn', spikesSuspect);
    const orbInvolved = [...p1, ...p2].some(set => pokeId(set.item ?? '') === 'TOXICORB');
    involved('toxicOrbInvolved', orbInvolved);
    involved('freezeActive', pos.statuses[0][0] === 'FREEZE' || pos.statuses[1][0] === 'FREEZE');
    involved('sleepActive', pos.statuses[0][0] === 'SLEEP' || pos.statuses[1][0] === 'SLEEP');
    involved('boosterActive', hasActiveBoosterEnergy(p1, p2));
  });
  const activeAbilities: Record<string, number> = {};
  const activeItems: Record<string, number> = {};
  for (const pos of positions) {
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    for (const sets of [p1, p2]) {
      const lead = sets[0]!;
      const ability = pokeId(lead.ability ?? '');
      if (ability) activeAbilities[ability] = (activeAbilities[ability] ?? 0) + 1;
      const item = pokeId(lead.item ?? '') || 'NONE';
      activeItems[item] = (activeItems[item] ?? 0) + 1;
    }
  }

  // Stochastic subset: matched expectations against repeated Showdown samples.
  const stochasticStarted = performance.now();
  const stochasticResults: Record<string, unknown>[] = [];
  const selected: RetainedBranches[] = [];
  for (const phase of ['early', 'mid', 'end'] as Phase[]) {
    const perPhase = Math.ceil(stochasticSubset / 3);
    const candidates = [...retained.values()]
      .filter(entry => positions[entry.posIndex]!.phase === phase)
      .sort((a, b) => a.posIndex - b.posIndex)
      .slice(0, perPhase);
    selected.push(...candidates);
  }
  let setupFailures = 0;
  for (const entry of selected) {
    const pos = positions[entry.posIndex]!;
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    const totalPct = entry.branches.reduce((sum, b) => sum + b.percentage, 0);
    const rustExpectedScore = totalPct > 0
      ? entry.branches.reduce((sum, b) => sum + (b.percentage / totalPct) * b.score, 0)
      : 0;
    const rustFaintProb = totalPct > 0
      ? entry.branches.reduce((sum, b) => sum + (b.percentage / totalPct) * (b.state.sides[1]!.pokemon[0]!.hp <= 0 ? 1 : 0), 0)
      : 0;
    const rustExpectedLossP2 = totalPct > 0
      ? entry.branches.reduce((sum, b) => {
        const loss = Math.max(0, entry.preHpP2Slot0 - Math.max(0, b.state.sides[1]!.pokemon[0]!.hp));
        return sum + (b.percentage / totalPct) * loss;
      }, 0)
      : 0;
    const scores: number[] = [];
    const faintSamples: number[] = [];
    const lossSamples: number[] = [];
    for (let rep = 0; rep < stochasticRepeats; rep++) {
      const battle = buildShowdownBattle(p1, p2, battleSeed(seedBase, 900000 + pos.index * 100 + rep));
      const problems = applyPositionToShowdown(battle, pos);
      if (problems.length) { setupFailures++; continue; }
      const preSummary = showdownSummary(battle);
      const sd = applyShowdownTurn(battle, pos.s1, pos.s2);
      if (!sd.valid) continue;
      scores.push(scoreSummary(sd.summary));
      // Species-keyed: Showdown reorders side.pokemon after switches.
      const preSpecies = preSummary.sides[1]!.pokemon[0]!.species;
      const postMon = sd.summary.sides[1]!.pokemon.find(mon => mon.species === preSpecies);
      faintSamples.push(postMon && postMon.hp <= 0 ? 1 : 0);
      lossSamples.push(Math.max(0, preSummary.sides[1]!.pokemon[0]!.hp - Math.max(0, postMon?.hp ?? 0)));
    }
    const scoreCmp = compareExpectations(rustExpectedScore, scores, 5);
    const faintCmp = compareExpectations(rustFaintProb, faintSamples, 0.05);
    const lossMaxhp = entry.branches[0]?.state.sides[1]!.pokemon[0]!.maxhp ?? 400;
    const lossCmp = compareExpectations(rustExpectedLossP2, lossSamples, Math.max(2, 0.02 * lossMaxhp));
    stochasticResults.push({
      positionId: pos.id,
      phase: pos.phase,
      features: pos.features,
      action: { s1: actionId(pos.s1), s2: actionId(pos.s2) },
      repeats: scores.length,
      rustExpectedScore: round1(rustExpectedScore),
      showdownMeanScore: round1(scoreCmp.mean),
      scoreDiff: round1(scoreCmp.diff),
      scoreTolerance: round1(scoreCmp.tolerance),
      scoreZ: Number.isFinite(scoreCmp.z) ? round1(scoreCmp.z) : String(scoreCmp.z),
      scorePass: scoreCmp.pass,
      rustFaintProbP2Slot0: Math.round(rustFaintProb * 1000) / 1000,
      showdownFaintRateP2Slot0: faintSamples.length ? Math.round(faintCmp.mean * 1000) / 1000 : null,
      faintPass: faintCmp.pass,
      rustExpectedLossP2Slot0: round1(rustExpectedLossP2),
      showdownMeanLossP2Slot0: round1(lossCmp.mean),
      lossPass: lossCmp.pass,
      pass: scoreCmp.pass && faintCmp.pass && lossCmp.pass,
    });
  }
  const stochasticPassed = stochasticResults.filter(r => r.pass === true).length;
  const stochastic = {
    subset: stochasticResults.length,
    subsetRequested: stochasticSubset,
    repeatsPerPosition: stochasticRepeats,
    setupFailures,
    passed: stochasticPassed,
    failed: stochasticResults.length - stochasticPassed,
    passRate: stochasticResults.length ? Math.round((stochasticPassed / stochasticResults.length) * 1000) / 1000 : 0,
    wallMs: round1(performance.now() - stochasticStarted),
    method: 'Rust branch-weighted expectation vs mean of repeated seeded Showdown rebuilds of the identical descriptor; tolerance max(floor, 3*SE) per metric (score floor 5, faint-rate floor 0.05, HP-loss floor 2). Different RNG streams make per-seed pairing meaningless; expectations are the matched estimator.',
    results: stochasticResults,
  };

  // Multi-turn resync chains.
  const multiStarted = performance.now();
  const chainStates: ChainState[] = [];
  {
    let needed = multiTurnChainsCount;
    for (const pos of positions) {
      if (needed <= 0) break;
      if (pos.forcedSwitch) continue;
      const { p1, p2 } = orderedSetsForPosition(pos, teams);
      const battle = buildShowdownBattle(p1, p2, battleSeed(seedBase, 800000 + pos.index));
      const problems = applyPositionToShowdown(battle, pos);
      const stoppedReason = problems.length
        ? 'setup-unsupported'
        : hasActiveBoosterEnergy(p1, p2) ? 'booster-energy-entry' : null;
      chainStates.push({ pos, battle, p1, p2, stopped: stoppedReason });
      needed--;
    }
  }
  const multiTurn = {
    ...(await runMultiTurnChains(opts.binaryPath, chainStates, multiTurnTurns, seedBase)),
    wallMs: round1(performance.now() - multiStarted),
    method: 'Each turn the poke state is rebuilt from the live Showdown summary (resync), both engines step the same joint action, and deterministic fields must stay inside the poke branch envelope. Chains stop on volatiles/screens/weather, switch requests, engine errors or a deterministic mismatch.',
  };

  // Full-battle throughput probe.
  const fullStarted = performance.now();
  const fullBattle = await runFullBattleProbe(opts.binaryPath, teams, {
    battles: fullBattlesCount,
    seedBase,
    maxTurns: 250,
  });
  const fullBattleWallMs = performance.now() - fullStarted;
  void fullBattleWallMs;

  const multiMismatch = typeof (multiTurn as Record<string, unknown>).turnsMismatch === 'number'
    ? ((multiTurn as Record<string, unknown>).turnsMismatch as number)
    : 0;
  const failClosed = summary.failClosed || multiMismatch > 0;
  const reasons = [...summary.failClosedReasons];
  if (multiMismatch > 0) reasons.push(`${multiMismatch} multi-turn deterministic mismatches`);
  reasons.push(`stochastic subset pass rate ${(stochastic.passRate as number) * 100}% (${stochasticPassed}/${stochasticResults.length})`);
  const verdict = {
    promotion: 'refused' as const,
    failClosed,
    failClosedReasons: reasons,
    productionRouting: 'none' as const,
    recommendation: failClosed
      ? `Fail closed: ${reasons.join('; ')}. Route every position to Showdown; do not scale Rust beyond this measurement probe. No production routing is enabled by this validation.`
      : `No deterministic mismatch in the supported sample, but promotion remains refused: this probe does not establish equivalent training labels, full-battle label agreement, or end-to-end gain at production budgets. Route unsupported positions to Showdown; any scaling decision needs a supervisor-owned equal-budget benchmark on the validated mechanics subset.`,
    scaleRustOnlyIf: 'supervisor review of this report: zero deterministic mismatches on supported mechanics, stochastic expectations matched on the stratified subset, and an equal-budget end-to-end gain that justifies conversion/fallback cost (ENGINE_REPAIR_PLAN 8A/8B)',
  };

  let showdownVersion = 'unknown';
  try {
    const pkg = JSON.parse(readFileSync(join(ROOT, 'node_modules/pokemon-showdown/package.json'), 'utf8')) as { version?: string };
    showdownVersion = pkg.version ?? 'unknown';
  } catch { /* recorded as unknown */ }
  let gitCommit: string | null = null;
  try {
    gitCommit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch { gitCommit = null; }

  const totalWallMs = performance.now() - startedAll;
  return {
    meta: {
      generatedAt: new Date().toISOString(),
      seedBase,
      positions: positionsCount,
      quick,
      stochasticSubset,
      stochasticRepeats,
      multiTurnChains: multiTurnChainsCount,
      multiTurnTurns,
      fullBattles: fullBattlesCount,
      pokeEngine: '=0.0.48',
      pokeEngineFeatures: ['gen9', 'terastallization'],
      pokeAdapterTasks: ['options', 'step', 'decide', 'damage', 'summary'],
      showdownVersion,
      node: process.version,
      platform: platform(),
      arch: arch(),
      cpu: cpus()[0]?.model ?? 'unknown',
      cpuCount: cpus().length,
      gitCommit,
      binaryPath: opts.binaryPath,
      spikesPatched: opts.spikesPatched ?? false,
      productionRouting: 'none',
      rerunCommand: opts.spikesPatched
        ? `npx tsx scripts/rust-spikes-patch.ts && npx tsx scripts/rust-validation.ts --bin ${opts.binaryPath} --positions ${positionsCount} --seed ${seedBase} --out data/runs/m8b-rust-patched`
        : quick
          ? 'cargo build --release --locked --manifest-path rust/Cargo.toml && npx tsx scripts/rust-validation.ts --quick --out data/runs/m8b-rust-quick'
          : `cargo build --release --locked --manifest-path rust/Cargo.toml && npx tsx scripts/rust-validation.ts --positions ${positionsCount} --out data/runs/m8b-rust`,
    },
    coverage: {
      ...summary,
      diagnostics,
      activeLeadAbilities: activeAbilities,
      activeLeadItems: activeItems,
      topMismatchFieldGroups: Object.entries(summary.mismatchFieldGroups)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 25)
        .map(([field, count]) => ({ field, count })),
      forcedSwitchOutcome: (() => {
        const forced = positions.filter(p => p.forcedSwitch).length;
        const forcedPass = outcomes.filter((o, i) => positions[i]!.forcedSwitch && o?.status === 'pass').length;
        const forcedMismatch = outcomes.filter((o, i) => positions[i]!.forcedSwitch && o?.status === 'mismatch').length;
        const forcedUnsupported = outcomes.filter((o, i) => positions[i]!.forcedSwitch && o?.status === 'unsupported').length;
        return { sampled: forced, pass: forcedPass, mismatch: forcedMismatch, unsupported: forcedUnsupported };
      })(),
      jointOutcome: (() => {
        const supported = outcomes.filter(o => o && o.status !== 'unsupported');
        const jointPass = supported.filter(o => o.jointOk === true).length;
        const existentialPassOnly = supported.filter(o => o.status === 'pass' && o.jointOk !== true).length;
        return {
          supported: supported.length,
          jointPass,
          existentialPassOnly,
          jointPassRate: supported.length ? Math.round((jointPass / supported.length) * 1000) / 1000 : 0,
        };
      })(),
    },
    stochastic,
    multiTurn,
    fullBattle,
    mismatchesSample: mismatchSample,
    verdict,
    timings: {
      totalWallMs: round1(totalWallMs),
      mainWallMs: round1(mainWallMs),
      stochasticWallMs: stochastic.wallMs,
      multiTurnWallMs: multiTurn.wallMs,
      fullBattleWallMs: round1(fullBattleWallMs),
      positionsPerSecond: mainWallMs > 0 ? round1(positionsCount / (mainWallMs / 1000)) : 0,
    },
    limitations: [
      'Main positions are synthetic perturbations of fresh curated-team battles (HP/status/hazards/boosts/Tera/itemless applied identically to both engines), not organic replay snapshots; volatiles (substitute, choice lock, screens, weather, terrain, trick room) are not represented in the 1-turn sample and stop multi-turn chains when they appear.',
      'Per-position comparison is a per-field existential check against the Rust branch envelope, not joint-outcome equality; a Showdown outcome assembled from different branches per field can pass each field while no single branch matches jointly.',
      'Stochastic expectations use rebuilt Showdown battles with fresh seeds per repeat (matched expectations), because the two engines RNG streams cannot be paired per-seed; tolerance is max(floor, 3*SE) per metric.',
      'Coverage is limited to the three curated teams (18 sets): their species, abilities, items and moves only. Moves/abilities/items outside those sets are unmeasured.',
      'The full-battle Rust arm steps the primary branch each turn (spawn-per-round batch adapter), so winner agreement with Showdown is descriptive; primary-branch divergence is expected even for a correct engine. Its CPU figure is Node CPU only (child CPU excluded); wall time includes spawn/IPC per round.',
      'Forced-switch positions are constructed by weakening the defender and playing a KO turn on the sampled pair; constructions where the defender survives or the attacker faints first are counted unsupported, not mismatches.',
      'Active-slot Booster Energy positions are counted unsupported: Showdown consumes the item and activates Protosynthesis/Quark Drive at entry, while a teleported poke-engine state still holds the item unactivated, so the states cannot be made identical by construction. Bench Booster Energy item presence alone is normalized in comparison (its stat effect remains compared through HP).',
      'Pivot moves (U-turn, Volt Switch, Flip Turn, Teleport, Roar, Whirlwind, Dragon Tail) are counted unsupported when they leave Showdown awaiting a switch choice, because poke-engine completes the pivot inside its step. Fainted slots skip status/terastallized/types comparison (Showdown clears them on faint; poke-engine keeps them).',
      'No production routing: unsupported or mismatched positions fail closed to Showdown and this harness never feeds production policies.',
      ...(opts.spikesPatched
        ? ['Spikes lab patch applied for this run only: the genx switch-in formula is patched to Showdown [1/8, 1/6, 1/4] in the ignored rust/target/spikes-patch tree (scripts/rust-spikes-patch.ts); the locked baseline binary, rust/Cargo.toml and rust/Cargo.lock are unchanged. The gen2/gen3 copies in the staged crate are unpatched and are not compiled by the gen9/terastallization build.']
        : ['Investigate these potential causes of divergence. spikes switch-in damage in poke-engine 0.0.48 genx is maxhp*layers/8 (37.5% at 3 layers, 25% at 2) vs Showdown [1/8, 1/6, 1/4]; see coverage.diagnostics.spikesLayer2PlusSwitchIn for the quantified overlap with mismatches. Check Toxic Orb and Poison Heal residual ordering in isolated fixtures before attributing mismatches.']),
    ],
  };
}

function summaryMarkdown(report: ValidationReport): string {
  const cov = report.coverage as unknown as ValidationSummaryCounts & {
    topMismatchFieldGroups: { field: string; count: number }[];
    forcedSwitchOutcome: Record<string, number>;
    activeLeadAbilities: Record<string, number>;
  };
  const stoch = report.stochastic as unknown as { subset: number; repeatsPerPosition: number; passed: number; passRate: number; setupFailures: number };
  const multi = report.multiTurn as unknown as { chains: number; turnsCompared: number; turnsPassed: number; turnsMismatch: number; stopped: Record<string, number> };
  const full = report.fullBattle as unknown as {
    showdown: { battles: number; completed: number; turns: number; turnsPerSecond: number };
    rust: { battles: number; completed: number; fallbackBattles: number; turns: number; turnsPerSecond: number; fallbackReasons: Record<string, number> };
    winnerAgreement: { compared: number; agree: number };
  };
  const timings = report.timings as unknown as { totalWallMs: number; positionsPerSecond: number };
  const pct = (n: number, d: number): string => (d > 0 ? `${((n / d) * 100).toFixed(1)}%` : 'n/a');
  const lines: string[] = [];
  lines.push('# M8B Rust differential validation (8B.2)');
  lines.push('');
  lines.push(`- Generated: ${String(report.meta.generatedAt)}`);
  lines.push(`- poke-engine: ${String(report.meta.pokeEngine)} (features gen9, terastallization); pokemon-showdown: ${String(report.meta.showdownVersion)}`);
  lines.push(`- Host: ${String(report.meta.cpu)} (${String(report.meta.platform)}/${String(report.meta.arch)}), node ${String(report.meta.node)}`);
  lines.push(`- Rerun: \`${String(report.meta.rerunCommand)}\``);
  lines.push(`- Production routing: none. Promotion: refused. Fail closed: ${String(report.verdict.failClosed)} (${(report.verdict.failClosedReasons as string[]).join('; ')})`);
  lines.push('');
  lines.push('## Coverage (seeded positions, both engines on identical states/actions)');
  lines.push('');
  lines.push(`- Positions: ${cov.total} (early ${cov.byPhase.early}, mid ${cov.byPhase.mid}, end ${cov.byPhase.end}); wall ${timings.totalWallMs}ms (${timings.positionsPerSecond} positions/s main loop)`);
  lines.push(`- Pass ${cov.pass} (${pct(cov.pass, cov.total)}), deterministic mismatch ${cov.mismatch} (${pct(cov.mismatch, cov.total)}), unsupported ${cov.unsupported} (${pct(cov.unsupported, cov.total)}); supported rate ${pct(Math.round(cov.supportedRate * cov.total), cov.total)}`);
  lines.push(`- Features: ${Object.entries(cov.features).map(([k, v]) => `${k}=${v}`).join(', ')}`);
  lines.push(`- Action kinds (per side): ${Object.entries(cov.actionKinds).map(([k, v]) => `${k}=${v}`).join(', ')}`);
  lines.push(`- Forced-switch stratum: sampled=${cov.forcedSwitchOutcome.sampled} pass=${cov.forcedSwitchOutcome.pass} mismatch=${cov.forcedSwitchOutcome.mismatch} unsupported=${cov.forcedSwitchOutcome.unsupported}`);
  const diag = (report.coverage as unknown as { diagnostics?: Record<string, { positions: number; mismatch: number }> }).diagnostics;
  if (diag) {
    lines.push(`- Suspected-class diagnostics: ${Object.entries(diag).filter(([k]) => k !== 'note').map(([k, v]) => `${k}=${v.mismatch}/${v.positions} mismatch`).join(', ')}`);
    if (report.meta.spikesPatched) {
      lines.push('- Spikes lab patch applied for this run: genx switch-in damage patched to Showdown [1/8, 1/6, 1/4] in the ignored rust/target/spikes-patch tree; the locked baseline binary is unchanged (see diagnostics for the patched overlap).');
    } else {
      lines.push(`- Known poke-engine spikes divergence: poke-engine applies maxhp*layers/8 switch-in damage (37.5% at 3 layers) vs Showdown [1/8, 1/6, 1/4] (25%); layers>=2 switch-ins diverge deterministically (see diagnostics).`);
    }
  }
  lines.push(`- Distinct lead abilities: ${Object.keys(cov.activeLeadAbilities ?? {}).length}`);
  lines.push('');
  lines.push('### Unsupported reasons (top)');
  lines.push('');
  const unsupported = Object.entries(cov.unsupportedReasons).sort((a, b) => b[1] - a[1]).slice(0, 12);
  if (unsupported.length) for (const [reason, count] of unsupported) lines.push(`- ${reason}: ${count}`);
  else lines.push('- none');
  lines.push('');
  lines.push('### Mismatch fields (grouped, top)');
  lines.push('');
  if (cov.topMismatchFieldGroups?.length) {
    for (const entry of cov.topMismatchFieldGroups) lines.push(`- ${entry.field}: ${entry.count}`);
  } else lines.push('- none');
  lines.push('');
  lines.push('## Stochastic subset (matched expectations)');
  lines.push('');
  lines.push(`- Subset ${stoch.subset} positions x ${stoch.repeatsPerPosition} Showdown repeats (setup failures ${stoch.setupFailures}); passed ${stoch.passed} (${pct(stoch.passed, stoch.subset)}). Rust branch-weighted expectations vs Showdown sample means at max(floor, 3*SE).`);
  lines.push('');
  lines.push('## Multi-turn resync chains');
  lines.push('');
  lines.push(`- Chains ${multi.chains}; turns compared ${multi.turnsCompared} (passed ${multi.turnsPassed}, deterministic mismatch ${multi.turnsMismatch}); stopped: ${Object.entries(multi.stopped).map(([k, v]) => `${k}=${v}`).join(', ') || 'none'}`);
  lines.push('');
  lines.push('## Full-battle throughput probe');
  lines.push('');
  lines.push(`- Showdown: ${full.showdown.completed}/${full.showdown.battles} battles completed, ${full.showdown.turns} turns, ${full.showdown.turnsPerSecond} turns/s wall.`);
  lines.push(`- Rust (primary-branch stepping, spawn per round): ${full.rust.completed}/${full.rust.battles} completed, ${full.rust.fallbackBattles} fallback/stopped (${Object.entries(full.rust.fallbackReasons).map(([k, v]) => `${k}=${v}`).join(', ') || 'none'}), ${full.rust.turns} genuine turns, ${full.rust.turnsPerSecond} turns/s wall.`);
  lines.push(`- Winner agreement (both completed): ${full.winnerAgreement.agree}/${full.winnerAgreement.compared} (descriptive only; primary-branch divergence is expected).`);
  lines.push('');
  lines.push('## Verdict');
  lines.push('');
  lines.push(String(report.verdict.recommendation));
  lines.push('');
  lines.push('## Limitations');
  lines.push('');
  for (const limitation of report.limitations) lines.push(`- ${limitation}`);
  lines.push('');
  lines.push('Aggregate counts, a sample of mismatches, stochastic results and timings are in report.json.');
  return `${lines.join('\n')}\n`;
}

export interface ParsedRustValidationArgs {
  quick: boolean;
  noBuild: boolean;
  outDir: string;
  binaryPath: string;
  spikesPatched: boolean;
  positions: number | undefined;
  seedBase: number | undefined;
}

export function parseRustValidationArgs(argv: string[]): ParsedRustValidationArgs {
  let quick = false;
  let noBuild = false;
  let outDir = join(ROOT, 'data/runs/m8b-rust');
  let binaryPath = join(ROOT, 'rust/target/release/pokeshow-rust-trial');
  let positions: number | undefined;
  let seedBase: number | undefined;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--quick') quick = true;
    else if (arg === '--no-build') noBuild = true;
    else if (arg === '--out' || arg === '--positions' || arg === '--seed' || arg === '--bin') {
      const value = argv[i + 1] ?? '';
      if (arg === '--bin') {
        if (!value) throw new Error('--bin requires a binary path');
        binaryPath = resolve(ROOT, value);
        // An explicit binary (e.g. the spikes lab build) replaces the default
        // locked baseline build; build it separately (scripts/rust-spikes-patch.ts).
        noBuild = true;
      } else if (arg === '--out') outDir = value ? resolve(ROOT, value) : outDir;
      else if (arg === '--positions') positions = value ? Number(value) : undefined;
      else seedBase = value ? Number(value) : undefined;
      i++;
    }
  }
  return {
    quick,
    noBuild,
    outDir,
    binaryPath,
    spikesPatched: binaryPath.split(sep).includes('spikes-patch'),
    positions,
    seedBase,
  };
}

async function main(argv: string[]): Promise<void> {
  const parsed = parseRustValidationArgs(argv);
  if (!parsed.noBuild) {
    execFileSync('cargo', ['build', '--release', '--locked', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], { stdio: 'inherit' });
  }
  const report = await runRustValidation({
    binaryPath: parsed.binaryPath,
    spikesPatched: parsed.spikesPatched,
    quick: parsed.quick,
    positions: parsed.positions,
    seedBase: parsed.seedBase,
  });
  mkdirSync(parsed.outDir, { recursive: true });
  writeFileSync(join(parsed.outDir, 'report.json'), `${JSON.stringify(report, null, 2)}\n`);
  writeFileSync(join(parsed.outDir, 'summary.md'), summaryMarkdown(report));
  const cov = report.coverage as unknown as ValidationSummaryCounts;
  console.log(`positions: ${cov.total} pass=${cov.pass} mismatch=${cov.mismatch} unsupported=${cov.unsupported} failClosed=${report.verdict.failClosed}`);
  const stoch = report.stochastic as unknown as { passed: number; subset: number };
  console.log(`stochastic: ${stoch.passed}/${stoch.subset} passed`);
  const full = report.fullBattle as unknown as { rust: { completed: number; battles: number; turnsPerSecond: number } };
  console.log(`full-battle rust: ${full.rust.completed}/${full.rust.battles} completed, ${full.rust.turnsPerSecond} turns/s`);
  console.log(`report: ${join(parsed.outDir, 'report.json')}`);
  if (!existsSync(parsed.binaryPath)) throw new Error(`rust binary missing at ${parsed.binaryPath}`);
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  main(process.argv.slice(2)).catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
