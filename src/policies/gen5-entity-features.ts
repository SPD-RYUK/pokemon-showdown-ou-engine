import Showdown from 'pokemon-showdown';
import { baseSpeciesKey, dedupeRoster } from '../data/roster.js';
import type { LegalAction, Observation, ObservedPokemon, PlayerId } from '../engine/types.js';
import { typeMultiplier } from './damage.js';

const { Dex } = Showdown;

export const GEN5_ENTITY_SCHEMA_VERSION = 'gen5-entity-v2';
export const ENTITY_COUNT = 12;
export const ENTITY_DIM = 42;
export const GLOBAL_DIM = 42;
export const ACTION_DIM = 42;

const TYPES = [
  'Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Fighting', 'Poison', 'Ground',
  'Flying', 'Psychic', 'Bug', 'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy',
] as const;

const TYPE_INDEX = new Map<string, number>(TYPES.map((t, i) => [t.toLowerCase(), i]));

const STATUS_KEYS = ['brn', 'par', 'psn', 'tox', 'slp', 'frz'] as const;
const STATUS_INDEX = new Map<string, number>(STATUS_KEYS.map((s, i) => [s, i]));

const SETUP_MOVES = new Set([
  'calmmind', 'swordsdance', 'nastyplot', 'dragondance', 'quiverdance', 'bulkup',
  'coil', 'shellsmash', 'workup', 'tailglow', 'victorydance', 'bellydrum',
  'irondefense', 'agility', 'tidyup', 'growth', 'shiftgear', 'clangoroussoul',
  'filletaway', 'noretreat', 'curse',
]);

const PIVOT_MOVES = new Set([
  'uturn', 'voltswitch', 'flipturn', 'partingshot', 'chillyreception',
  'teleport', 'shedtail', 'batonpass',
]);

const RECOVERY_MOVES = new Set([
  'recover', 'roost', 'softboiled', 'slackoff', 'milkdrink', 'moonlight',
  'morningsun', 'synthesis', 'shoreup', 'wish', 'rest', 'strengthsap',
  'drainpunch', 'gigadrain', 'hornleech', 'leechlife', 'bitterblade', 'matchagotcha',
]);

const HAZARD_SET_MOVES = new Set(['stealthrock', 'spikes', 'toxicspikes', 'stickyweb', 'ceaselessedge', 'stoneaxe']);
const HAZARD_REMOVE_MOVES = new Set(['rapidspin', 'defog', 'courtchange', 'mortalspin', 'tidyup']);
const PROTECT_MOVES = new Set(['protect', 'detect', 'kingsshield', 'spikyshield', 'banefulbunker', 'silktrap', 'burningbulwark', 'endure']);
const CHOICE_ITEMS = new Set(['choiceband', 'choicespecs', 'choicescarf']);
const BOOTS_OR_LEFTIES = new Set(['heavydutyboots', 'leftovers', 'blacksludge']);

const toId = (value: string | undefined | null): string =>
  (value ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');

const clip = (v: number, lo: number, hi: number): number =>
  Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : 0;

function effScaled(eff: number): number {
  if (!Number.isFinite(eff) || eff <= 0) return -1;
  return clip(Math.log2(eff) / 2, -1, 1);
}

interface NormalizedEntity {
  present: boolean;
  speciesId: string;
  isOwn: boolean;
  isActive: boolean;
  alive: boolean;
  hpFrac: number;
  terastallized: boolean;
  knownMask: boolean;
  status: string;
  effectiveTypes: string[];
  itemId: string;
  revealedMoves: string[];
}

interface NormalizedSideGlobal {
  stealthRock: number;
  spikes: number;
  toxicSpikes: number;
  stickyWeb: number;
  reflect: number;
  lightScreen: number;
  auroraVeil: number;
  tailwind: number;
  forceSwitch: number;
  boosts: [number, number, number, number, number];
}

interface NormalizedGlobal {
  weather: string;
  weatherActive: boolean;
  terrain: string;
  terrainActive: boolean;
  trickRoom: boolean;
  own: NormalizedSideGlobal;
  opp: NormalizedSideGlobal;
}

function emptyEntity(isOwn: boolean): NormalizedEntity {
  return {
    present: false,
    speciesId: '',
    isOwn,
    isActive: false,
    alive: false,
    hpFrac: 0,
    terastallized: false,
    knownMask: false,
    status: '',
    effectiveTypes: [],
    itemId: '',
    revealedMoves: [],
  };
}

function writeEntityFeatures(ent: NormalizedEntity, out: Float32Array, offset: number): void {
  if (!ent.present) return;
  out[offset + 0] = 1;
  out[offset + 1] = ent.isOwn ? 1 : 0;
  out[offset + 2] = ent.isActive ? 1 : 0;
  out[offset + 3] = ent.alive ? 1 : 0;
  out[offset + 4] = clip(ent.hpFrac, 0, 1);
  out[offset + 5] = ent.terastallized ? 1 : 0;
  out[offset + 6] = ent.knownMask ? 1 : 0;

  const stIdx = STATUS_INDEX.get(ent.status);
  if (stIdx !== undefined) out[offset + 7 + stIdx] = 1;

  for (const t of ent.effectiveTypes) {
    const ti = TYPE_INDEX.get(toId(t));
    if (ti !== undefined) out[offset + 13 + ti] = 1;
  }

  const sp = Dex.species.get(ent.speciesId);
  if (sp.exists) {
    out[offset + 31] = clip(sp.baseStats.hp / 200, 0, 2);
    out[offset + 32] = clip(sp.baseStats.atk / 200, 0, 2);
    out[offset + 33] = clip(sp.baseStats.def / 200, 0, 2);
    out[offset + 34] = clip(sp.baseStats.spa / 200, 0, 2);
    out[offset + 35] = clip(sp.baseStats.spd / 200, 0, 2);
    out[offset + 36] = clip(sp.baseStats.spe / 200, 0, 2);
  }

  const item = toId(ent.itemId);
  out[offset + 37] = item && item !== 'none' ? 1 : 0;
  out[offset + 38] = CHOICE_ITEMS.has(item) ? 1 : 0;
  out[offset + 39] = BOOTS_OR_LEFTIES.has(item) ? 1 : 0;
  out[offset + 40] = ent.revealedMoves.some(m => RECOVERY_MOVES.has(toId(m))) ? 1 : 0;
  out[offset + 41] = ent.revealedMoves.some(m => SETUP_MOVES.has(toId(m))) ? 1 : 0;
}

function writeGlobalFeatures(g: NormalizedGlobal, out: Float32Array): void {
  const w = toId(g.weather);
  if (w === 'sun' || w === 'sunnyday' || w === 'harshsun' || w === 'desolateland') out[0] = 1;
  else if (w === 'rain' || w === 'raindance' || w === 'heavyrain' || w === 'primordialsea') out[1] = 1;
  else if (w === 'sand' || w === 'sandstorm') out[2] = 1;
  else if (w === 'snow' || w === 'snowscape' || w === 'hail') out[3] = 1;
  else out[4] = 1;
  out[5] = g.weatherActive ? 1 : 0;

  const tr = toId(g.terrain);
  if (tr.startsWith('electric')) out[6] = 1;
  else if (tr.startsWith('grassy')) out[7] = 1;
  else if (tr.startsWith('misty')) out[8] = 1;
  else if (tr.startsWith('psychic')) out[9] = 1;
  else out[10] = 1;
  out[11] = g.terrainActive ? 1 : 0;

  out[12] = g.trickRoom ? 1 : 0;
  out[13] = 0;

  const writeSide = (s: NormalizedSideGlobal, base: number) => {
    out[base + 0] = clip(s.stealthRock, 0, 1);
    out[base + 1] = clip(s.spikes / 3, 0, 1);
    out[base + 2] = clip(s.toxicSpikes / 2, 0, 1);
    out[base + 3] = clip(s.stickyWeb, 0, 1);
    out[base + 4] = clip(s.reflect, 0, 1);
    out[base + 5] = clip(s.lightScreen, 0, 1);
    out[base + 6] = clip(s.auroraVeil, 0, 1);
    out[base + 7] = clip(s.tailwind, 0, 1);
    out[base + 8] = clip(s.forceSwitch, 0, 1);
    for (let i = 0; i < 5; i++) {
      out[base + 9 + i] = clip((s.boosts[i] ?? 0) / 6, -1, 1);
    }
  };

  writeSide(g.own, 14);
  writeSide(g.opp, 28);
}

function effectiveTypesFor(speciesId: string, terastallized: boolean, teraType?: string): string[] {
  if (terastallized && teraType) {
    const tid = toId(teraType);
    if (tid && tid !== 'typeless' && tid !== 'none') return [teraType];
  }
  const sp = Dex.species.get(speciesId);
  return sp.exists ? [...sp.types] : ['Normal'];
}

function writeMoveActionFeatures(
  params: {
    moveId: string;
    isTera: boolean;
    actorSpecies: string;
    actorTerastallized: boolean;
    actorTeraType?: string;
    oppActiveTypes: string[];
  },
  out: Float32Array,
  offset: number,
): void {
  const mid = toId(params.moveId);
  const move = Dex.moves.get(mid);
  const moveType = move.exists ? move.type : 'Normal';
  const cat = move.exists ? move.category : 'Status';
  const actorOrigTypes = Dex.species.get(params.actorSpecies).types ?? [];
  const actorCurrTypes = effectiveTypesFor(
    params.actorSpecies,
    params.actorTerastallized || params.isTera,
    params.actorTeraType,
  );
  const isStab = actorOrigTypes.includes(moveType) || actorCurrTypes.includes(moveType);

  out[offset + 0] = 1;
  out[offset + 1] = params.isTera ? 1 : 0;
  out[offset + 2] = 0;

  out[offset + 3] = cat === 'Physical' ? 1 : 0;
  out[offset + 4] = cat === 'Special' ? 1 : 0;
  out[offset + 5] = cat === 'Status' ? 1 : 0;

  out[offset + 6] = clip((move.exists ? move.basePower : 0) / 150, 0, 2);
  out[offset + 7] = clip((move.exists ? move.priority : 0) / 5, -1, 1);
  out[offset + 8] =
    move.exists && move.accuracy === true
      ? 1
      : clip((move.exists && typeof move.accuracy === 'number' ? move.accuracy : 100) / 100, 0, 1);
  out[offset + 9] = isStab ? 1 : 0;
  out[offset + 10] = SETUP_MOVES.has(mid) ? 1 : 0;
  out[offset + 11] = PIVOT_MOVES.has(mid) ? 1 : 0;
  out[offset + 12] = RECOVERY_MOVES.has(mid) ? 1 : 0;
  out[offset + 13] = HAZARD_SET_MOVES.has(mid) ? 1 : 0;
  out[offset + 14] = HAZARD_REMOVE_MOVES.has(mid) ? 1 : 0;
  out[offset + 15] = PROTECT_MOVES.has(mid) ? 1 : 0;
  out[offset + 16] = move.exists && (move.status || (move.secondary && move.secondary.status)) ? 1 : 0;

  if (cat === 'Status' || params.oppActiveTypes.length === 0) {
    out[offset + 17] = 0;
    out[offset + 18] = 0;
  } else {
    const eff = typeMultiplier(moveType, params.oppActiveTypes);
    out[offset + 17] = effScaled(eff);
    out[offset + 18] = eff === 0 ? 1 : 0;
  }

  const ti = TYPE_INDEX.get(toId(moveType));
  if (ti !== undefined) out[offset + 19 + ti] = 1;
}

function writeSwitchActionFeatures(
  params: {
    target: NormalizedEntity;
    oppActiveTypes: string[];
  },
  out: Float32Array,
  offset: number,
): void {
  const { target, oppActiveTypes } = params;
  out[offset + 0] = 0;
  out[offset + 1] = 0;
  out[offset + 2] = 1;

  for (const t of target.effectiveTypes) {
    const ti = TYPE_INDEX.get(toId(t));
    if (ti !== undefined) out[offset + 19 + ti] = 1;
  }

  out[offset + 37] = clip(target.hpFrac, 0, 1);
  out[offset + 38] = target.alive ? 1 : 0;
  out[offset + 39] = target.status && target.status !== 'none' && target.status !== 'fnt' ? 1 : 0;

  if (oppActiveTypes.length > 0 && target.effectiveTypes.length > 0) {
    let bestOff = 0;
    for (const t of target.effectiveTypes) {
      bestOff = Math.max(bestOff, typeMultiplier(t, oppActiveTypes));
    }
    let worstDef = 0;
    for (const ot of oppActiveTypes) {
      worstDef = Math.max(worstDef, typeMultiplier(ot, target.effectiveTypes));
    }
    out[offset + 40] = effScaled(bestOff);
    out[offset + 41] = effScaled(worstDef);
  }
}

// ---------------------------------------------------------------------------
// 1. Live Showdown Observation Encoder (Zero hidden opponent leakage)
// ---------------------------------------------------------------------------

function normalizeObservedPokemon(mon: ObservedPokemon, isOwn: boolean): NormalizedEntity {
  const speciesId = toId(mon.species);
  if (!speciesId || speciesId === 'none') return emptyEntity(isOwn);
  const alive = !mon.fainted && mon.hpPercent > 0;
  const hpFrac = alive
    ? mon.hp !== undefined && mon.maxHp && mon.maxHp > 0
      ? mon.hp / mon.maxHp
      : mon.hpPercent / 100
    : 0;
  const effectiveTypes = effectiveTypesFor(
    speciesId,
    Boolean(mon.terastallized),
    mon.terastallized ? mon.teraType : undefined,
  );
  const itemId = isOwn
    ? toId(mon.item ?? (mon.itemRemoved ? '' : mon.revealedItem))
    : mon.itemRemoved
      ? ''
      : toId(mon.revealedItem);
  const revealedMoves = isOwn ? (mon.moves ?? mon.revealedMoves ?? []) : (mon.revealedMoves ?? []);
  return {
    present: true,
    speciesId,
    isOwn,
    isActive: Boolean(mon.active),
    alive,
    hpFrac: clip(hpFrac, 0, 1),
    terastallized: Boolean(mon.terastallized),
    knownMask: true,
    status: toId(mon.status),
    effectiveTypes,
    itemId,
    revealedMoves,
  };
}

function sideConditionsFromObs(
  conds: readonly string[],
  active: ObservedPokemon | undefined,
  forceSwitch: boolean,
): NormalizedSideGlobal {
  const has = (k: string) => (conds.some(c => toId(c) === k) ? 1 : 0);
  const count = (k: string) => conds.filter(c => toId(c) === k).length;
  const b = active?.boosts ?? {};
  return {
    stealthRock: has('stealthrock'),
    spikes: count('spikes'),
    toxicSpikes: count('toxicspikes'),
    stickyWeb: has('stickyweb'),
    reflect: has('reflect'),
    lightScreen: has('lightscreen'),
    auroraVeil: has('auroraveil'),
    tailwind: has('tailwind'),
    forceSwitch: forceSwitch ? 1 : 0,
    boosts: [b.atk ?? 0, b.def ?? 0, b.spa ?? 0, b.spd ?? 0, b.spe ?? 0],
  };
}

export interface EncodedShowdownDecision {
  entities: Float32Array;
  global: Float32Array;
  actions: Float32Array;
  mask: Float32Array;
  numActions: number;
}

export function encodeShowdownObservation(
  obs: Observation,
  legalActions: readonly LegalAction[],
): EncodedShowdownDecision {
  const entities = new Float32Array(ENTITY_COUNT * ENTITY_DIM);
  const global = new Float32Array(GLOBAL_DIM);
  const numActions = legalActions.length;
  const actions = new Float32Array(numActions * ACTION_DIM);
  const mask = new Float32Array(numActions).fill(1);

  const ownRaw = dedupeRoster(
    obs.self.roster.length > 0 ? obs.self.roster : [...obs.self.active, ...obs.self.bench],
  );
  const ownEntities: NormalizedEntity[] = [];
  for (let i = 0; i < 6; i++) {
    const mon = ownRaw[i];
    const ent = mon ? normalizeObservedPokemon(mon, true) : emptyEntity(true);
    ownEntities.push(ent);
    writeEntityFeatures(ent, entities, i * ENTITY_DIM);
  }

  // Opponent side uses ONLY public active/revealed observations (never hidden roster).
  const oppDeduped = dedupeRoster(obs.opponent.revealed);
  const oppActive = oppDeduped.find(m => m.active) ?? obs.opponent.active[0];
  const oppRevealed: ObservedPokemon[] = [];
  if (oppActive) oppRevealed.push(oppActive);
  for (const r of oppDeduped) {
    if (
      oppActive &&
      (r.ident === oppActive.ident || baseSpeciesKey(r.species) === baseSpeciesKey(oppActive.species))
    ) {
      continue;
    }
    oppRevealed.push(r);
  }
  for (let i = 0; i < 6; i++) {
    const mon = oppRevealed[i];
    const ent = mon ? normalizeObservedPokemon(mon, false) : emptyEntity(false);
    if (i === 0 && oppActive && ent.present) ent.isActive = true;
    writeEntityFeatures(ent, entities, (6 + i) * ENTITY_DIM);
  }

  const oppId: PlayerId = obs.player === 'p1' ? 'p2' : 'p1';
  const ownActive = ownRaw.find(m => m.active) ?? obs.self.active[0];
  const weatherId = toId(obs.field.weather);
  const terrainId = toId(obs.field.terrain);
  writeGlobalFeatures(
    {
      weather: obs.field.weather,
      weatherActive: Boolean(weatherId && weatherId !== 'none'),
      terrain: obs.field.terrain,
      terrainActive: Boolean(terrainId && terrainId !== 'none'),
      trickRoom: false,
      own: sideConditionsFromObs(obs.field.sides[obs.player] ?? [], ownActive, obs.requestType === 'switch'),
      opp: sideConditionsFromObs(obs.field.sides[oppId] ?? [], oppActive, false),
    },
    global,
  );

  const oppActiveTypes = oppActive
    ? effectiveTypesFor(
        toId(oppActive.species),
        Boolean(oppActive.terastallized),
        oppActive.terastallized ? oppActive.teraType : undefined,
      )
    : [];

  const ownActiveEnt = ownEntities.find(e => e.isActive) ?? ownEntities[0]!;
  for (let i = 0; i < numActions; i++) {
    const act = legalActions[i]!;
    const offset = i * ACTION_DIM;
    if (act.kind === 'move') {
      writeMoveActionFeatures(
        {
          moveId: act.moveId ?? act.choice.replace(/^move\s+/i, '').split(/\s+/)[0] ?? '',
          isTera: Boolean(act.tera),
          actorSpecies: ownActiveEnt.speciesId,
          actorTerastallized: ownActiveEnt.terastallized,
          actorTeraType: ownActive?.teraType,
          oppActiveTypes,
        },
        actions,
        offset,
      );
    } else if (act.kind === 'switch') {
      const slot = act.targetIndex;
      const mon =
        slot !== undefined
          ? (ownRaw.find(m => m.requestSlot === slot) ?? ownRaw[slot - 1])
          : undefined;
      const targetEnt = mon ? normalizeObservedPokemon(mon, true) : emptyEntity(true);
      writeSwitchActionFeatures({ target: targetEnt, oppActiveTypes }, actions, offset);
    }
  }

  return { entities, global, actions, mask, numActions };
}

// ---------------------------------------------------------------------------
// 2. Qualified Rust Datagen Row Encoder (gen5-rust-entity-v1 -> gen5-entity-v1)
// ---------------------------------------------------------------------------

export interface RustEntityJson {
  species: string;
  isOwn: boolean;
  isActive: boolean;
  alive: boolean;
  hpFrac: number;
  knownMask?: boolean;
  status: string;
  item: string;
  ability: string;
  terastallized: boolean;
  teraType: string;
  types: [string, string];
  moves: string[];
}

export interface RustSideGlobalJson {
  stealthRock: number;
  spikes: number;
  toxicSpikes: number;
  stickyWeb: number;
  reflect: number;
  lightScreen: number;
  auroraVeil: number;
  tailwind: number;
  boosts: number[];
  forceSwitch: boolean;
}

export interface RustActionJson {
  action: {
    kind: string;
    index?: number;
    moveId?: string;
    tera?: boolean;
    teraType?: string;
    species?: string;
    hpFrac?: number;
  };
  prob: number;
  q: number;
  visits: number;
}

export interface RustDatagenRowJson {
  schemaVersion: string;
  engineTag: string;
  trajectoryQualified?: boolean;
  searchTargetQualified?: boolean;
  contaminationReason?: string | null;
  termination?: 'natural' | 'truncated' | 'aborted';
  seed: number;
  turn: number;
  side: 'p1' | 'p2';
  global: {
    weather: string;
    weatherActive?: boolean;
    weatherTurns?: number;
    terrain: string;
    terrainActive?: boolean;
    terrainTurns?: number;
    trickRoom: boolean;
    trickRoomTurns?: number;
    own: RustSideGlobalJson;
    opp: RustSideGlobalJson;
  };
  entities: RustEntityJson[];
  legalActions: RustActionJson[];
  rootValue: number;
  terminalOutcome: number;
}

export interface EncodedTrainingRow {
  entities: Float32Array;
  global: Float32Array;
  actions: Float32Array;
  policyTarget: Float32Array;
  numActions: number;
  valueTarget: number;
  rootValue: number;
  terminalOutcome: number;
}

function normalizeRustEntity(e: RustEntityJson): NormalizedEntity {
  const speciesId = toId(e.species);
  if (!speciesId || speciesId === 'none') return emptyEntity(Boolean(e.isOwn));
  const status = toId(e.status) === 'none' ? '' : toId(e.status);
  const effectiveTypes = effectiveTypesFor(speciesId, Boolean(e.terastallized), e.teraType);
  return {
    present: true,
    speciesId,
    isOwn: Boolean(e.isOwn),
    isActive: Boolean(e.isActive),
    alive: Boolean(e.alive),
    hpFrac: clip(e.hpFrac, 0, 1),
    terastallized: Boolean(e.terastallized),
    knownMask: e.knownMask !== undefined ? Boolean(e.knownMask) : Boolean(e.isOwn),
    status: status === 'burn' ? 'brn' : status === 'paralyze' ? 'par' : status === 'poison' ? 'psn' : status === 'toxic' ? 'tox' : status === 'sleep' ? 'slp' : status === 'freeze' ? 'frz' : status,
    effectiveTypes,
    itemId: toId(e.item),
    revealedMoves: (e.moves ?? []).filter(m => toId(m) && toId(m) !== 'none'),
  };
}

function sideFromRust(s: RustSideGlobalJson): NormalizedSideGlobal {
  return {
    stealthRock: s.stealthRock > 0 ? 1 : 0,
    spikes: s.spikes,
    toxicSpikes: s.toxicSpikes,
    stickyWeb: s.stickyWeb > 0 ? 1 : 0,
    reflect: s.reflect > 0 ? 1 : 0,
    lightScreen: s.lightScreen > 0 ? 1 : 0,
    auroraVeil: s.auroraVeil > 0 ? 1 : 0,
    tailwind: s.tailwind > 0 ? 1 : 0,
    forceSwitch: s.forceSwitch ? 1 : 0,
    boosts: [
      s.boosts[0] ?? 0,
      s.boosts[1] ?? 0,
      s.boosts[2] ?? 0,
      s.boosts[3] ?? 0,
      s.boosts[4] ?? 0,
    ],
  };
}

export function encodeRustEntityRow(row: RustDatagenRowJson): EncodedTrainingRow {
  const entities = new Float32Array(ENTITY_COUNT * ENTITY_DIM);
  const global = new Float32Array(GLOBAL_DIM);
  const numActions = row.legalActions.length;
  const actions = new Float32Array(numActions * ACTION_DIM);
  const policyTarget = new Float32Array(numActions);

  const normalizedEntities: NormalizedEntity[] = [];
  for (let i = 0; i < ENTITY_COUNT; i++) {
    const raw = row.entities[i];
    const ent = raw ? normalizeRustEntity(raw) : emptyEntity(i < 6);
    normalizedEntities.push(ent);
    writeEntityFeatures(ent, entities, i * ENTITY_DIM);
  }

  const wId = toId(row.global.weather);
  const tId = toId(row.global.terrain);
  writeGlobalFeatures(
    {
      weather: row.global.weather,
      weatherActive: row.global.weatherActive !== undefined ? Boolean(row.global.weatherActive) : Boolean(wId && wId !== 'none'),
      terrain: row.global.terrain,
      terrainActive: row.global.terrainActive !== undefined ? Boolean(row.global.terrainActive) : Boolean(tId && tId !== 'none'),
      trickRoom: Boolean(row.global.trickRoom),
      own: sideFromRust(row.global.own),
      opp: sideFromRust(row.global.opp),
    },
    global,
  );

  const ownActive = normalizedEntities.find(e => e.isOwn && e.isActive) ?? normalizedEntities[0]!;
  const ownActiveRaw = row.entities.find(e => e.isOwn && e.isActive) ?? row.entities[0];
  const oppActive = normalizedEntities.find(e => !e.isOwn && e.isActive) ?? normalizedEntities[6]!;
  const oppActiveTypes = oppActive.present ? oppActive.effectiveTypes : [];

  let probSum = 0;
  for (let i = 0; i < numActions; i++) {
    const entry = row.legalActions[i]!;
    const offset = i * ACTION_DIM;
    const act = entry.action;
    if (act.kind === 'move' || act.kind === 'moveTera') {
      writeMoveActionFeatures(
        {
          moveId: act.moveId ?? '',
          isTera: act.kind === 'moveTera' || Boolean(act.tera),
          actorSpecies: ownActive.speciesId,
          actorTerastallized: ownActive.terastallized,
          actorTeraType: act.teraType ?? ownActiveRaw?.teraType,
          oppActiveTypes,
        },
        actions,
        offset,
      );
    } else if (act.kind === 'switch') {
      const wantSpecies = toId(act.species);
      const target =
        normalizedEntities.find(e => e.isOwn && e.speciesId === wantSpecies) ?? emptyEntity(true);
      writeSwitchActionFeatures({ target, oppActiveTypes }, actions, offset);
    }
    const p = Number.isFinite(entry.prob) && entry.prob > 0 ? entry.prob : 0;
    policyTarget[i] = p;
    probSum += p;
  }

  if (probSum > 0) {
    for (let i = 0; i < numActions; i++) policyTarget[i] = policyTarget[i]! / probSum;
  } else if (numActions > 0) {
    policyTarget.fill(1 / numActions);
  }

  const rootValue = clip(row.rootValue, 0, 1);
  const terminalOutcome = clip(row.terminalOutcome, 0, 1);
  const valueTarget = clip(0.5 * terminalOutcome + 0.5 * rootValue, 0, 1);

  return {
    entities,
    global,
    actions,
    policyTarget,
    numActions,
    valueTarget,
    rootValue,
    terminalOutcome,
  };
}
