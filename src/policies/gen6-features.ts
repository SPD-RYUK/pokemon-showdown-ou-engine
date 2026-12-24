/**
 * Gen6-BeliefSeqEntityNet Feature Encoder (`gen6-entity-v1`).
 *
 * Fixes every verified Gen5 encoder bug:
 *   1. Discrete `nn.Embedding` IDs (species, item, ability, Tera, 4 moves) —
 *      explicit PAD (0) and UNKNOWN (1) with ZERO prior-fill hallucinations.
 *   2. Truthful `knownMask` (never hardcoded `true` for hidden opponent slots).
 *   3. Real `trickRoom` + turn durations + `ratingBand` conditioning (live = 1850+).
 *   4. `target_tera_type_id` attached directly to every action row.
 *   5. Fixed switch action features: real `0x` immunities (`hasImmunityToOpp`,
 *      `minDefEff`), hazard entry damage, Boots / AV / Leftovers, speed & KO proxies.
 *   6. Wired damage/KO/speed interval math from `src/policies/damage.ts`.
 *   7. Strict zero hidden opponent leakage (only `revealed*` / public fields read).
 */
import Showdown from 'pokemon-showdown';
import { dedupeRoster, baseSpeciesKey } from '../data/roster.js';
import type { LegalAction, Observation, ObservedPokemon, PlayerId } from '../engine/types.js';
import { estimateMoveDamage, estimateStat, typeMultiplier, typesOf } from './damage.js';
import { GEN6_PAD_ID, GEN6_TYPES, GEN6_UNK_ID, getGen6Vocab, lookupId } from './gen6-vocab.js';

const { Dex } = Showdown;

export const GEN6_SCHEMA_VERSION = 'gen6-entity-v1';
export const GEN6_ENTITY_COUNT = 12;
export const GEN6_ENTITY_ID_DIM = 8; // [species, item, ability, teraType, move0..3]
export const GEN6_ENTITY_FLOAT_DIM = 52;
export const GEN6_GLOBAL_FLOAT_DIM = 48;
export const GEN6_ACTION_ID_DIM = 4; // [moveId, targetSpeciesId, targetTeraTypeId, itemId]
export const GEN6_ACTION_FLOAT_DIM = 64;
export const GEN6_MAX_ACTIONS = 16;

const TYPE_INDEX = new Map<string, number>(GEN6_TYPES.map((t, i) => [t.toLowerCase(), i]));
const STATUS_LIST = ['brn', 'par', 'psn', 'tox', 'slp', 'frz'] as const;
const WEATHER_LIST = ['sunnyday', 'raindance', 'sandstorm', 'snow', 'snowscape'] as const;
const TERRAIN_LIST = ['electricterrain', 'grassyterrain', 'mistyterrain', 'psychicterrain'] as const;

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);
const RECOVERY_MOVES = new Set(
  'recover roost moonlight softboiled rest wish slackoff morningsun synthesis shoreup strengthsap painSplit'.toLowerCase().split(' '),
);
const PIVOT_MOVES = new Set(
  'uturn voltswitch flipturn partingShot teleport chillyreception batonpass shedtail'.toLowerCase().split(' '),
);
const HAZARD_SET = new Set(['stealthrock', 'spikes', 'toxicspikes', 'stickyweb', 'ceaselessedge', 'stoneaxe']);
const HAZARD_REMOVE = new Set(['rapidspin', 'defog', 'courtchange', 'mortalspin', 'tidyup']);
const ITEM_REMOVE = new Set(['knockoff', 'trick', 'switcheroo', 'thief', 'covet', 'corrosivegas']);
const PROTECT_MOVES = new Set(['protect', 'detect', 'kingsshield', 'banefulbunker', 'spikyshield', 'obstruct', 'silktrap', 'burningbulwark']);

const toId = (v: string | undefined | null): string => (v ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
const clip = (x: number, lo: number, hi: number) => (Number.isFinite(x) ? Math.max(lo, Math.min(hi, x)) : 0);

function effScaled(eff: number): number {
  if (eff <= 0) return -1;
  return clip(Math.log2(eff) / 2, -1, 1);
}

function effectiveTypesOf(mon: ObservedPokemon): string[] {
  if (mon.terastallized && mon.teraType) return [mon.teraType];
  return typesOf(mon);
}

function hazardEntryFraction(mon: ObservedPokemon, sideConds: readonly string[]): number {
  const itemId = toId(mon.item ?? (mon.itemRemoved ? '' : mon.revealedItem));
  if (itemId === 'heavydutyboots') return 0;
  const abId = toId(mon.ability ?? mon.revealedAbility);
  if (abId === 'magicguard') return 0;
  const types = effectiveTypesOf(mon);
  const grounded = !types.includes('Flying') && abId !== 'levitate' && itemId !== 'airballoon';
  let dmg = 0;
  let spikes = 0;
  for (const raw of sideConds) {
    const cid = toId(raw);
    if (cid === 'stealthrock') {
      const rockEff = typeMultiplier('Rock', types);
      dmg += 0.125 * rockEff;
    } else if (cid === 'spikes') spikes++;
  }
  if (grounded && spikes > 0) {
    const table = [0, 1 / 8, 1 / 6, 1 / 4];
    dmg += table[Math.min(3, spikes)]!;
  }
  return clip(dmg, 0, 1);
}

function writeEntity(
  mon: ObservedPokemon | undefined,
  isOwn: boolean,
  ids: Int32Array,
  idOff: number,
  floats: Float32Array,
  flOff: number,
): void {
  const vocab = getGen6Vocab();
  if (!mon) {
    // PAD entity: all IDs = 0, floats = 0.
    return;
  }
  const spId = toId(mon.species);
  if (!spId || spId === 'none') return;

  const dexSp = Dex.species.get(mon.species);
  const alive = !mon.fainted && mon.hpPercent > 0;
  const hpFrac = alive
    ? mon.hp !== undefined && mon.maxHp && mon.maxHp > 0
      ? clip(mon.hp / mon.maxHp, 0, 1)
      : clip(mon.hpPercent / 100, 0, 1)
    : 0;

  // Strict zero hidden-opponent leakage: never read `mon.item`/`mon.ability`/`mon.moves`/`mon.teraType` (unless terastallized) on opponent!
  const knownItem = isOwn
    ? mon.itemRemoved ? '' : (mon.item ?? mon.revealedItem)
    : mon.itemRemoved ? '' : mon.revealedItem;
  const knownAbility = isOwn ? (mon.ability ?? mon.revealedAbility) : mon.revealedAbility;
  const knownTera = isOwn ? mon.teraType : mon.terastallized ? mon.teraType : undefined;
  const knownMoves = isOwn
    ? (mon.moves?.length ? mon.moves : mon.revealedMoves ?? [])
    : (mon.revealedMoves ?? []);

  ids[idOff + 0] = lookupId(vocab.species, spId);
  ids[idOff + 1] = mon.itemRemoved ? GEN6_PAD_ID : knownItem ? lookupId(vocab.items, knownItem) : GEN6_UNK_ID;
  ids[idOff + 2] = knownAbility ? lookupId(vocab.abilities, knownAbility) : GEN6_UNK_ID;
  ids[idOff + 3] = knownTera ? lookupId(vocab.teraTypes, knownTera) : GEN6_UNK_ID;
  for (let m = 0; m < 4; m++) {
    const mv = knownMoves[m];
    ids[idOff + 4 + m] = mv ? lookupId(vocab.moves, mv) : GEN6_UNK_ID;
  }

  // Truthful knownMask: 1.0 when own or fully revealed; proportional fraction otherwise.
  const revealedFields =
    (knownItem || mon.itemRemoved ? 1 : 0) +
    (knownAbility ? 1 : 0) +
    (knownTera ? 1 : 0) +
    Math.min(4, knownMoves.length) / 4;
  const knownMask = isOwn ? 1.0 : clip(revealedFields / 4, 0, 1);

  floats[flOff + 0] = 1; // present
  floats[flOff + 1] = isOwn ? 1 : 0;
  floats[flOff + 2] = mon.active ? 1 : 0;
  floats[flOff + 3] = alive ? 1 : 0;
  floats[flOff + 4] = hpFrac;
  floats[flOff + 5] = mon.terastallized ? 1 : 0;
  floats[flOff + 6] = knownMask;
  floats[flOff + 7] = mon.itemRemoved ? 1 : 0;

  const st = toId(mon.status);
  const si = STATUS_LIST.indexOf(st as (typeof STATUS_LIST)[number]);
  if (si >= 0) floats[flOff + 8 + si] = 1;

  for (const t of effectiveTypesOf(mon)) {
    const ti = TYPE_INDEX.get(toId(t));
    if (ti !== undefined) floats[flOff + 14 + ti] = 1;
  }

  const b = mon.boosts ?? {};
  floats[flOff + 32] = clip((b.atk ?? 0) / 6, -1, 1);
  floats[flOff + 33] = clip((b.def ?? 0) / 6, -1, 1);
  floats[flOff + 34] = clip((b.spa ?? 0) / 6, -1, 1);
  floats[flOff + 35] = clip((b.spd ?? 0) / 6, -1, 1);
  floats[flOff + 36] = clip((b.spe ?? 0) / 6, -1, 1);

  if (dexSp.exists) {
    floats[flOff + 37] = clip(dexSp.baseStats.hp / 200, 0, 1.5);
    floats[flOff + 38] = clip(dexSp.baseStats.atk / 200, 0, 1.5);
    floats[flOff + 39] = clip(dexSp.baseStats.def / 200, 0, 1.5);
    floats[flOff + 40] = clip(dexSp.baseStats.spa / 200, 0, 1.5);
    floats[flOff + 41] = clip(dexSp.baseStats.spd / 200, 0, 1.5);
    floats[flOff + 42] = clip(dexSp.baseStats.spe / 200, 0, 1.5);
  }

  floats[flOff + 43] = clip(knownMoves.length / 4, 0, 1);
  floats[flOff + 44] = knownItem || mon.itemRemoved ? 1 : 0;
  floats[flOff + 45] = knownAbility ? 1 : 0;
  floats[flOff + 46] = knownTera ? 1 : 0;

  const vols = new Set((mon.volatiles ?? []).map(toId));
  floats[flOff + 47] = vols.has('substitute') ? 1 : 0;
  floats[flOff + 48] = vols.has('encore') ? 1 : 0;
  floats[flOff + 49] = vols.has('taunt') ? 1 : 0;
  floats[flOff + 50] = vols.has('saltcure') || vols.has('leechseed') || vols.has('yawn') ? 1 : 0;
  floats[flOff + 51] = mon.protoStat ? 1 : 0;
}

function writeSideGlobals(
  conds: readonly string[],
  out: Float32Array,
  off: number,
  extraFlag: number,
): void {
  const has = (k: string) => (conds.some(c => toId(c) === k) ? 1 : 0);
  const count = (k: string) => conds.filter(c => toId(c) === k).length;
  out[off + 0] = has('stealthrock');
  out[off + 1] = clip(count('spikes') / 3, 0, 1);
  out[off + 2] = clip(count('toxicspikes') / 2, 0, 1);
  out[off + 3] = has('stickyweb');
  out[off + 4] = has('reflect');
  out[off + 5] = has('lightscreen');
  out[off + 6] = has('auroraveil');
  out[off + 7] = has('tailwind');
  out[off + 8] = extraFlag;
}

function safeMoveDmg(
  attacker: ObservedPokemon,
  defender: ObservedPokemon,
  moveId: string,
  field: Observation['field'],
): { min: number; max: number } {
  try {
    const res = estimateMoveDamage({ attacker, defender, moveId, field });
    const mid = Number.isFinite(res.percent) ? clip(res.percent / 100, 0, 2) : 0;
    return { min: mid * 0.85, max: mid };
  } catch {
    return { min: 0, max: 0 };
  }
}

export interface Gen6EncodedDecision {
  entityIds: Int32Array;     // [12 * 8]
  entityFloats: Float32Array; // [12 * 52]
  globalFloats: Float32Array; // [48]
  actionIds: Int32Array;      // [numActions * 4]
  actionFloats: Float32Array; // [numActions * 64]
  mask: Float32Array;         // [numActions]
  numActions: number;
}

export interface Gen6EncodeOptions {
  /** Rating conditioning in Elo (default 1850 for live play). */
  rating?: number;
}

export function encodeGen6Observation(
  obs: Observation,
  legalActions: readonly LegalAction[],
  opts: Gen6EncodeOptions = {},
): Gen6EncodedDecision {
  const vocab = getGen6Vocab();
  const entityIds = new Int32Array(GEN6_ENTITY_COUNT * GEN6_ENTITY_ID_DIM);
  const entityFloats = new Float32Array(GEN6_ENTITY_COUNT * GEN6_ENTITY_FLOAT_DIM);
  const globalFloats = new Float32Array(GEN6_GLOBAL_FLOAT_DIM);
  const numActions = legalActions.length;
  const actionIds = new Int32Array(numActions * GEN6_ACTION_ID_DIM);
  const actionFloats = new Float32Array(numActions * GEN6_ACTION_FLOAT_DIM);
  const mask = new Float32Array(numActions).fill(1);

  const ownRaw = dedupeRoster(
    obs.self.roster.length > 0 ? obs.self.roster : [...obs.self.active, ...obs.self.bench],
  );
  const ownActive = ownRaw.find(m => m.active) ?? obs.self.active[0];
  for (let i = 0; i < 6; i++) {
    writeEntity(
      ownRaw[i],
      true,
      entityIds,
      i * GEN6_ENTITY_ID_DIM,
      entityFloats,
      i * GEN6_ENTITY_FLOAT_DIM,
    );
  }

  const oppDeduped = dedupeRoster(obs.opponent.revealed);
  const oppActive = oppDeduped.find(m => m.active) ?? obs.opponent.active[0];
  const oppOrdered: ObservedPokemon[] = [];
  if (oppActive) oppOrdered.push(oppActive);
  for (const r of oppDeduped) {
    if (oppActive && (r.ident === oppActive.ident || baseSpeciesKey(r.species) === baseSpeciesKey(oppActive.species))) {
      continue;
    }
    oppOrdered.push(r);
  }
  for (let i = 0; i < 6; i++) {
    writeEntity(
      oppOrdered[i],
      false,
      entityIds,
      (6 + i) * GEN6_ENTITY_ID_DIM,
      entityFloats,
      (6 + i) * GEN6_ENTITY_FLOAT_DIM,
    );
  }

  // Global features with real trickRoom + ratingBand.
  const weatherId = toId(obs.field.weather);
  const wi = WEATHER_LIST.indexOf(weatherId as (typeof WEATHER_LIST)[number]);
  if (wi >= 0) globalFloats[wi] = 1;
  globalFloats[5] = clip((obs.field.weatherTurns ?? 0) / 5, 0, 1);

  const terrainId = toId(obs.field.terrain);
  const ti = TERRAIN_LIST.indexOf(terrainId as (typeof TERRAIN_LIST)[number]);
  if (ti >= 0) globalFloats[6 + ti] = 1;
  globalFloats[10] = clip((obs.field.terrainTurns ?? 0) / 5, 0, 1);

  globalFloats[11] = obs.field.trickRoom ? 1 : 0;
  globalFloats[12] = clip((obs.field.trickRoomTurns ?? 0) / 5, 0, 1);

  const oppId: PlayerId = obs.player === 'p1' ? 'p2' : 'p1';
  writeSideGlobals(obs.field.sides[obs.player] ?? [], globalFloats, 13, obs.requestType === 'switch' ? 1 : 0);
  writeSideGlobals(obs.field.sides[oppId] ?? [], globalFloats, 22, obs.requestType === 'team' ? 1 : 0);

  const rating = opts.rating ?? 1850;
  globalFloats[31] = clip((rating - 1500) / 500, 0, 1);
  globalFloats[32] = clip(obs.turn / 40, 0, 1);

  const ownAlive = ownRaw.filter(m => !m.fainted && m.hpPercent > 0);
  const oppAlive = oppOrdered.filter(m => !m.fainted && m.hpPercent > 0);
  globalFloats[33] = ownRaw.some(m => m.terastallized) ? 0 : 1;
  globalFloats[34] = oppOrdered.some(m => m.terastallized) ? 0 : 1;
  globalFloats[35] = clip(ownAlive.length / 6, 0, 1);
  globalFloats[36] = clip((6 - oppOrdered.filter(m => m.fainted || m.hpPercent <= 0).length) / 6, 0, 1);
  globalFloats[37] = ownRaw.length ? ownRaw.reduce((s, m) => s + clip(m.hpPercent / 100, 0, 1), 0) / 6 : 0;
  globalFloats[38] = oppOrdered.length ? oppOrdered.reduce((s, m) => s + clip(m.hpPercent / 100, 0, 1), 0) / 6 : 0;

  const oppTypes = oppActive ? effectiveTypesOf(oppActive) : [];
  const oppSpe = oppActive ? estimateStat(oppActive, 'spe', true) : 0;
  const ownSideConds = obs.field.sides[obs.player] ?? [];
  const trickRoom = Boolean(obs.field.trickRoom);

  for (let i = 0; i < numActions; i++) {
    const action = legalActions[i]!;
    const idOff = i * GEN6_ACTION_ID_DIM;
    const flOff = i * GEN6_ACTION_FLOAT_DIM;

    actionFloats[flOff + 0] = action.kind === 'move' ? 1 : 0;
    actionFloats[flOff + 1] = action.kind === 'switch' ? 1 : 0;
    actionFloats[flOff + 2] = action.kind === 'team' ? 1 : 0;
    actionFloats[flOff + 3] = action.tera ? 1 : 0;

    if (action.kind === 'move' && action.moveId && ownActive) {
      const mid = toId(action.moveId);
      const mv = Dex.moves.get(mid);
      const ownItem = ownActive.itemRemoved ? '' : (ownActive.item ?? '');
      const oppTera = oppActive && oppActive.terastallized ? oppActive.teraType : undefined;

      actionIds[idOff + 0] = lookupId(vocab.moves, mid);
      actionIds[idOff + 1] = oppActive ? lookupId(vocab.species, oppActive.species) : GEN6_UNK_ID;
      actionIds[idOff + 2] = oppTera ? lookupId(vocab.teraTypes, oppTera) : GEN6_UNK_ID;
      actionIds[idOff + 3] = ownItem ? lookupId(vocab.items, ownItem) : GEN6_UNK_ID;

      const moveType = mv.exists ? mv.type : 'Normal';
      const bp = mv.exists ? (mv.basePower ?? 0) : 0;
      const isPhys = mv.exists && mv.category === 'Physical';
      const isSpec = mv.exists && mv.category === 'Special';
      const isStat = mv.exists && mv.category === 'Status';
      const ownTypes = action.tera && ownActive.teraType ? [ownActive.teraType] : effectiveTypesOf(ownActive);
      const ownSpe = estimateStat(ownActive, 'spe', false);

      actionFloats[flOff + 4] = clip(bp / 150, 0, 1.5);
      actionFloats[flOff + 5] = isPhys ? 1 : 0;
      actionFloats[flOff + 6] = isSpec ? 1 : 0;
      actionFloats[flOff + 7] = isStat ? 1 : 0;
      actionFloats[flOff + 8] = mv.exists ? clip((mv.priority ?? 0) / 5, -1, 1) : 0;
      actionFloats[flOff + 9] = mv.exists ? (mv.accuracy === true ? 1 : clip((mv.accuracy ?? 100) / 100, 0, 1)) : 1;
      actionFloats[flOff + 10] = ownTypes.includes(moveType) ? 1 : 0;

      const eff = oppTypes.length > 0 && !isStat ? typeMultiplier(moveType, oppTypes) : 1;
      actionFloats[flOff + 11] = effScaled(eff);
      actionFloats[flOff + 12] = !isStat && eff === 0 ? 1 : 0;
      actionFloats[flOff + 13] = PIVOT_MOVES.has(mid) ? 1 : 0;
      actionFloats[flOff + 14] = SETUP_MOVES.has(mid) ? 1 : 0;
      actionFloats[flOff + 15] = RECOVERY_MOVES.has(mid) ? 1 : 0;
      actionFloats[flOff + 16] = HAZARD_SET.has(mid) ? 1 : 0;
      actionFloats[flOff + 17] = HAZARD_REMOVE.has(mid) ? 1 : 0;
      actionFloats[flOff + 18] = ITEM_REMOVE.has(mid) ? 1 : 0;
      actionFloats[flOff + 19] = PROTECT_MOVES.has(mid) ? 1 : 0;
      actionFloats[flOff + 20] = mv.exists && mv.status ? 1 : 0;

      const ppRec = ownActive.movePP?.find(p => toId(p.id) === mid);
      actionFloats[flOff + 21] = ppRec && ppRec.maxpp > 0 ? clip(ppRec.pp / ppRec.maxpp, 0, 1) : 1;

      if (oppActive && !isStat) {
        const dmg = safeMoveDmg(ownActive, oppActive, mid, obs.field);
        const oppHpFrac = clip(oppActive.hpPercent / 100, 0, 1);
        actionFloats[flOff + 22] = dmg.min;
        actionFloats[flOff + 23] = dmg.max;
        actionFloats[flOff + 24] = dmg.min >= oppHpFrac ? 1 : dmg.max >= oppHpFrac ? 0.5 : 0;
      }
      const outspeeds = trickRoom ? ownSpe < oppSpe : ownSpe > oppSpe;
      actionFloats[flOff + 25] = oppActive ? (outspeeds ? 1 : 0) : 0;

      const mti = TYPE_INDEX.get(toId(moveType));
      if (mti !== undefined) actionFloats[flOff + 26 + mti] = 1;
    } else if (action.kind === 'switch' || action.kind === 'team') {
      const target =
        (action.targetIndex !== undefined
          ? ownRaw.find(m => m.requestSlot === action.targetIndex) ?? ownRaw[action.targetIndex - 1]
          : undefined) ?? ownRaw[0];
      if (!target) continue;
      const tItem = target.itemRemoved ? '' : (target.item ?? '');
      const tTera = target.teraType;
      actionIds[idOff + 0] = GEN6_PAD_ID;
      actionIds[idOff + 1] = lookupId(vocab.species, target.species);
      actionIds[idOff + 2] = tTera ? lookupId(vocab.teraTypes, tTera) : GEN6_UNK_ID;
      actionIds[idOff + 3] = tItem ? lookupId(vocab.items, tItem) : GEN6_UNK_ID;

      const tTypes = effectiveTypesOf(target);
      for (const t of tTypes) {
        const mti = TYPE_INDEX.get(toId(t));
        if (mti !== undefined) actionFloats[flOff + 26 + mti] = 1;
      }

      const hpFrac = !target.fainted && target.hpPercent > 0 ? clip(target.hpPercent / 100, 0, 1) : 0;
      const hazDmg = action.kind === 'switch' ? hazardEntryFraction(target, ownSideConds) : 0;
      const itemId = toId(tItem);

      actionFloats[flOff + 44] = hpFrac;
      actionFloats[flOff + 45] = !target.fainted && target.hpPercent > 0 ? 1 : 0;
      actionFloats[flOff + 46] = target.status && target.status !== 'none' && target.status !== 'fnt' ? 1 : 0;
      actionFloats[flOff + 47] = hazDmg;
      actionFloats[flOff + 48] = itemId === 'heavydutyboots' ? 1 : 0;
      actionFloats[flOff + 49] = itemId === 'assaultvest' ? 1 : 0;
      actionFloats[flOff + 50] = itemId === 'leftovers' ? 1 : 0;

      if (oppTypes.length > 0 && tTypes.length > 0) {
        let bestOff = 0;
        for (const t of tTypes) bestOff = Math.max(bestOff, typeMultiplier(t, oppTypes));
        let minDef = Infinity;
        let maxDef = 0;
        let hasImmune = 0;
        let hasResist = 0;
        for (const ot of oppTypes) {
          const eff = typeMultiplier(ot, tTypes);
          if (eff < minDef) minDef = eff;
          if (eff > maxDef) maxDef = eff;
          if (eff === 0) hasImmune = 1;
          else if (eff <= 0.5) hasResist = 1;
        }
        if (!Number.isFinite(minDef)) minDef = 1;
        actionFloats[flOff + 51] = effScaled(bestOff);
        actionFloats[flOff + 52] = effScaled(minDef);
        actionFloats[flOff + 53] = effScaled(maxDef);
        actionFloats[flOff + 54] = hasImmune; // Explicitly preserves 0x immunities!
        actionFloats[flOff + 55] = hasResist;
      }

      if (oppActive) {
        let maxOppDmg = 0;
        for (const om of oppActive.revealedMoves ?? []) {
          const d = safeMoveDmg(oppActive, target, om, obs.field);
          if (d.max > maxOppDmg) maxOppDmg = d.max;
        }
        const tSpe = estimateStat(target, 'spe', false);
        const faster = trickRoom ? tSpe < oppSpe : tSpe > oppSpe;
        actionFloats[flOff + 56] = maxOppDmg * 0.85;
        actionFloats[flOff + 57] = maxOppDmg;
        actionFloats[flOff + 58] = faster ? 1 : 0;
        actionFloats[flOff + 60] = maxOppDmg >= Math.max(0.01, hpFrac - hazDmg) ? 1 : 0;
      }
      actionFloats[flOff + 59] = action.kind === 'team' ? 1 : 0;
      actionFloats[flOff + 62] = ownAlive.length ? clip(ownAlive.length / 6, 0, 1) : 0;
    }
  }

  return {
    entityIds,
    entityFloats,
    globalFloats,
    actionIds,
    actionFloats,
    mask,
    numActions,
  };
}
