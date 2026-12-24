import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import Showdown from 'pokemon-showdown';
import { Prng } from '../engine/prng.js';
import type { Observation, ObservedPokemon } from '../engine/types.js';
import type { Team } from '../engine/validate.js';
import type { UsagePrior } from '../data/usage.js';
import { reweightCandidateSets } from './belief-tracker.js';

// Showdown is CJS: under Node ESM only the default export carries its API.
const { Dex, Teams, TeamValidator } = Showdown;

/** One Pokemon set in a sampled opponent team. */
export type PokemonSet = Team[number];

export type OpponentItemPrior = Record<string, number>;

/**
 * Generic OU item prior for unrevealed opponent Pokemon. This is a prior over
 * plausible items, never a peek at the actual held item: a revealed item is
 * always fixed, an unrevealed one is drawn from this distribution with the
 * caller's seeded RNG.
 */
export const OPPONENT_ITEM_PRIOR: OpponentItemPrior = {
  'Heavy-Duty Boots': 0.24,
  Leftovers: 0.18,
  'Choice Scarf': 0.10,
  'Choice Specs': 0.09,
  'Choice Band': 0.07,
  'Booster Energy': 0.08,
  'Assault Vest': 0.06,
  'Rocky Helmet': 0.06,
  'Focus Sash': 0.04,
  'Air Balloon': 0.04,
  'Life Orb': 0.04,
};

export const SEARCH_SETS_VERSION = '1.0.0';
/** Hard cap on teams returned by one call, so per-decision work stays bounded. */
export const SEARCH_SETS_MAX_SAMPLES = 256;
/** Hard cap on each module cache; the oldest entry is evicted first. */
export const SEARCH_SETS_MAX_CACHE_ENTRIES = 256;

/**
 * Where the default candidate weights come from. By default the sampler
 * lazily loads the frozen compact prior at
 * `data/metagame/2026-09-10/search-prior.json` (top candidates of the
 * Smogon chaos gen9ou-1695 August 2026 usage file, whose month precedes
 * the 2026-10-01 evaluation cutoff) and combines it with a verbatim
 * snapshot of the committed curated teams. When that file is absent it
 * falls back to the curated snapshot plus Showdown-derived candidates.
 * No battle database and no evaluation partition is ever read here.
 */
export const SEARCH_SETS_PRIOR_META = Object.freeze({
  id: 'search-sets-curated-snapshot-2026-09-10',
  version: SEARCH_SETS_VERSION,
  kind: 'frozen-search-prior+curated-teams',
  datedPrior: 'smogon-chaos-gen9ou-2026-08 (training-only; month precedes the 2026-10-01 cutoff)',
  cutoff: '2026-10-01',
  defaultPriorPath: 'data/metagame/2026-09-10/search-prior.json',
});

export interface SampleOpponentTeamsOptions {
  /** Training-only dated prior; never mutated. Overrides the frozen file. */
  prior?: UsagePrior;
  /** Generic item distribution support for unrevealed items. */
  itemPrior?: OpponentItemPrior;
}

/** Environment override for the default prior path; empty disables loading. */
const DEFAULT_PRIOR_ENV = 'SEARCH_SETS_PRIOR_PATH';
const DEFAULT_PRIOR_RELATIVE = join('data', 'metagame', '2026-09-10', 'search-prior.json');

let loadedDefaultPrior: UsagePrior | undefined | null = null;

function parseFrozenPrior(raw: string): UsagePrior | undefined {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return undefined;
    const species = (parsed as { species?: unknown }).species;
    if (!species || typeof species !== 'object' || Array.isArray(species)) return undefined;
    return species as UsagePrior;
  } catch {
    return undefined;
  }
}

/**
 * The frozen default prior, loaded once on first use (or `undefined`
 * when the file is absent/invalid or explicitly disabled via an empty
 * `SEARCH_SETS_PRIOR_PATH`). Callers may pass their own training-only
 * prior to `sampleOpponentTeams` instead.
 */
export function searchSetsDefaultPrior(): UsagePrior | undefined {
  if (loadedDefaultPrior !== null) return loadedDefaultPrior;
  const fromEnv = process.env[DEFAULT_PRIOR_ENV];
  if (fromEnv === '') {
    loadedDefaultPrior = undefined;
    return loadedDefaultPrior;
  }
  const candidates: string[] = [];
  if (fromEnv) candidates.push(fromEnv);
  candidates.push(join(process.cwd(), DEFAULT_PRIOR_RELATIVE));
  for (const relative of ['../../', '../../../']) {
    try {
      candidates.push(fileURLToPath(new URL(`${relative}${DEFAULT_PRIOR_RELATIVE}`, import.meta.url)));
    } catch {
      // Non-file module URL; the cwd candidate above still applies.
    }
  }
  for (const path of [...new Set(candidates)]) {
    try {
      const parsed = parseFrozenPrior(readFileSync(path, 'utf8'));
      if (parsed) {
        loadedDefaultPrior = parsed;
        return loadedDefaultPrior;
      }
    } catch {
      // Missing file: try the next candidate / fall back to curated sets.
    }
  }
  loadedDefaultPrior = undefined;
  return loadedDefaultPrior;
}

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');

function dexForFormat(format: string) {
  const mod = /^gen\d+/.exec(format)?.[0] ?? 'gen9';
  try {
    return Dex.mod(mod);
  } catch {
    return Dex.mod('gen9');
  }
}

/** Strong STAB move (by name) per type, chosen for the attacker's stat profile. */
const STAB_TEMPLATES: Record<string, { physical: string; special: string }> = {
  Normal: { physical: 'Double-Edge', special: 'Hyper Voice' },
  Fire: { physical: 'Flare Blitz', special: 'Flamethrower' },
  Water: { physical: 'Liquidation', special: 'Surf' },
  Grass: { physical: 'Wood Hammer', special: 'Energy Ball' },
  Electric: { physical: 'Wild Charge', special: 'Thunderbolt' },
  Psychic: { physical: 'Zen Headbutt', special: 'Psychic' },
  Ice: { physical: 'Ice Punch', special: 'Ice Beam' },
  Dragon: { physical: 'Dragon Claw', special: 'Draco Meteor' },
  Dark: { physical: 'Knock Off', special: 'Dark Pulse' },
  Steel: { physical: 'Iron Head', special: 'Flash Cannon' },
  Fairy: { physical: 'Play Rough', special: 'Moonblast' },
  Fighting: { physical: 'Close Combat', special: 'Aura Sphere' },
  Poison: { physical: 'Poison Jab', secondary: undefined, special: 'Sludge Bomb' } as never,
  Ground: { physical: 'Earthquake', special: 'Earth Power' },
  Rock: { physical: 'Stone Edge', special: 'Power Gem' },
  Bug: { physical: 'X-Scissor', special: 'Bug Buzz' },
  Ghost: { physical: 'Shadow Claw', special: 'Shadow Ball' },
  Flying: { physical: 'Brave Bird', special: 'Hurricane' },
};

/** Species whose standard OU sets skew special despite base Atk >= SpA. */
const SPECIAL_STAB_OVERRIDES = new Set([
  'dragapult', 'ironvaliant', 'enamorus', 'greninja', 'kyurem',
  'hydreigon', 'ragingbolt', 'darkrai', 'gholdengo', 'zapdos', 'moltres',
]);

/** Plausible STAB moves for a species, physical or special by its OU profile/base stats. */
export function stabMovesForSpecies(species: string): string[] {
  const dexSpecies = dexForFormat('gen9ou').species.get(species);
  if (!dexSpecies.exists) return [];
  const pool = new Set([...dexForFormat('gen9ou').species.getMovePool(dexSpecies.id)].map(id => String(id)));
  const physical =
    SPECIAL_STAB_OVERRIDES.has(dexSpecies.id)
      ? false
      : dexSpecies.baseStats.atk >= dexSpecies.baseStats.spa;
  const moves: string[] = [];
  for (const type of dexSpecies.types) {
    const template = STAB_TEMPLATES[type];
    if (!template) continue;
    const chosen = physical ? template.physical : template.special;
    if (chosen && pool.has(toId(chosen))) moves.push(chosen);
  }
  return moves.slice(0, 2);
}

/** Fill a plausible moveset: revealed moves first, then STAB templates. */
export function plausibleMoves(species: string, revealedMoves: readonly string[]): string[] {
  const chosen: string[] = [];
  const seen = new Set<string>();
  for (const move of [...revealedMoves, ...stabMovesForSpecies(species)]) {
    const id = toId(move);
    if (!id || seen.has(id)) continue;
    seen.add(id);
    chosen.push(move);
    if (chosen.length >= 4) break;
  }
  return chosen;
}

// ---------------------------------------------------------------------------
// Visible evidence
// ---------------------------------------------------------------------------

const MAX_HISTORY_LINES = 240;
const MAX_CANDIDATES_PER_MON = 40;
const MAX_SYNTH_VALIDATIONS = 48;
const MAX_RANKED_MOVES = 36;

interface MonEvidence {
  speciesRaw: string;
  speciesId: string;
  level: number;
  gender: string;
  /** Hard move ids, in first-observed order. */
  moveIds: string[];
  /** Move id -> verbatim observed string (id or display name as seen). */
  moveVerbatim: Map<string, string>;
  ability?: string;
  item?: string;
  /** Hard Tera evidence only: a public reveal (terastallization). */
  teraType?: string;
  itemSignals: Map<string, number>;
  abilitySignals: Map<string, number>;
}

function collectEvidence(mon: ObservedPokemon, history: readonly string[]): MonEvidence {
  const speciesId = toId(mon.species);
  const evidence: MonEvidence = {
    speciesRaw: mon.species,
    speciesId,
    level: mon.level > 0 ? Math.floor(mon.level) : 100,
    gender: mon.gender === 'M' || mon.gender === 'F' ? mon.gender : '',
    moveIds: [],
    moveVerbatim: new Map(),
    itemSignals: new Map(),
    abilitySignals: new Map(),
  };
  const noteMove = (raw: string) => {
    const id = toId(raw);
    if (!id || evidence.moveIds.includes(id)) return;
    evidence.moveIds.push(id);
    evidence.moveVerbatim.set(id, raw);
  };

  // Only player-visible fields: revealed* (plus a public Tera reveal).
  // mon.item / mon.ability / mon.moves are own-side request data and are
  // deliberately never read for an opponent.
  for (const raw of mon.revealedMoves ?? []) noteMove(raw);
  if (mon.revealedAbility?.trim()) evidence.ability = mon.revealedAbility;
  if (mon.revealedItem?.trim()) evidence.item = mon.revealedItem;
  if (mon.terastallized && mon.teraType) evidence.teraType = mon.teraType;

  const matches = (ident: string): boolean => {
    if (!ident) return false;
    if (mon.ident && ident === mon.ident) return true;
    const suffix = ident.split(': ')[1] ?? ident;
    return speciesId.length > 0 && toId(suffix) === speciesId;
  };
  const bump = (map: Map<string, number>, key: string) => map.set(key, (map.get(key) ?? 0) + 1);

  // Public protocol lines carry the same evidence (and item/ability
  // signals such as Life Orb recoil) for hand-built observations.
  for (const line of history.slice(-MAX_HISTORY_LINES)) {
    const parts = line.split('|');
    const kind = parts[1] ?? '';
    const ident = parts[2] ?? '';
    if (!matches(ident)) continue;
    const field = parts[3] ?? '';
    switch (kind) {
      case 'move':
        if (field) noteMove(field);
        break;
      case '-ability':
        if (field) {
          evidence.ability ??= field;
          bump(evidence.abilitySignals, field);
        }
        break;
      case '-item':
      case '-enditem':
        if (field) {
          evidence.item ??= field;
          bump(evidence.itemSignals, field);
        }
        break;
      case '-terastallize':
        if (field) evidence.teraType = field;
        break;
      default:
        for (const part of parts.slice(3)) {
          const item = /^\[from\] item: (.+)$/.exec(part);
          if (item) bump(evidence.itemSignals, item[1]!);
          const ability = /^\[from\] ability: (.+)$/.exec(part);
          if (ability) bump(evidence.abilitySignals, ability[1]!);
        }
    }
  }
  return evidence;
}

// ---------------------------------------------------------------------------
// Showdown species data (cached, deterministic)
// ---------------------------------------------------------------------------

type Validator = InstanceType<typeof TeamValidator>;
const validators = new Map<string, Validator>();
function validatorFor(format: string): Validator {
  let validator = validators.get(format);
  if (!validator) {
    try {
      validator = new TeamValidator(format);
    } catch {
      validator = new TeamValidator('gen9ou');
    }
    validators.set(format, validator);
  }
  return validator;
}

// Verbatim snapshot of data/teams/curated/{offense,balance,stall}.txt.
const CURATED_TEAMS: readonly string[] = [
  `Great Tusk @ Heavy-Duty Boots
Ability: Protosynthesis
Tera Type: Ground
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Headlong Rush
- Close Combat
- Rapid Spin
- Ice Spinner

Kingambit @ Black Glasses
Ability: Supreme Overlord
Tera Type: Dark
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Kowtow Cleave
- Sucker Punch
- Swords Dance
- Low Kick

Gholdengo @ Air Balloon
Ability: Good as Gold
Tera Type: Fighting
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Make It Rain
- Shadow Ball
- Nasty Plot
- Recover

Dragapult @ Choice Specs
Ability: Infiltrator
Tera Type: Ghost
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Draco Meteor
- Shadow Ball
- U-turn
- Thunderbolt

Raging Bolt @ Booster Energy
Ability: Protosynthesis
Tera Type: Electric
EVs: 252 SpA / 4 SpD / 252 Spe
Modest Nature
- Thunderclap
- Draco Meteor
- Thunderbolt
- Calm Mind

Iron Valiant @ Booster Energy
Ability: Quark Drive
Tera Type: Fairy
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Close Combat
- Spirit Break
- Swords Dance
- Encore
`,
  `Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 244 HP / 252 Def / 12 SpD
Impish Nature
- Earthquake
- Toxic
- Protect
- Spikes

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Moonblast
- Knock Off
- Moonlight
- Calm Mind

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Surf
- Recover
- Haze
- Toxic Spikes

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect

Dragapult @ Leftovers
Ability: Infiltrator
Tera Type: Fairy
EVs: 252 HP / 4 SpA / 252 Spe
Timid Nature
- Hex
- Will-O-Wisp
- Dragon Darts
- U-turn
`,
  `Dondozo @ Leftovers
Ability: Unaware
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Wave Crash
- Rest
- Sleep Talk
- Curse

Blissey @ Heavy-Duty Boots
Ability: Natural Cure
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Seismic Toss
- Soft-Boiled
- Calm Mind
- Shadow Ball

Clodsire @ Leftovers
Ability: Water Absorb
Tera Type: Poison
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Earthquake
- Toxic
- Recover
- Stealth Rock

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Surf
- Recover
- Haze
- Toxic Spikes

Skarmory @ Leftovers
Ability: Sturdy
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- Roost
- Spikes
- Whirlwind
`,
];

interface RankedMove {
  id: string;
  type: string;
  category: string;
  basePower: number;
  score: number;
}

interface SpeciesInfo {
  exists: boolean;
  canonicalName: string;
  abilities: string[];
  types: string[];
  movePool: Set<string>;
  ranked: RankedMove[];
}

const BANNED_MOVES = new Set(['spore']); // Sleep Moves Clause in gen9ou singles
const SETUP_MOVES = new Set(['swordsdance', 'dragondance', 'nastyplot', 'calmmind', 'quiverdance', 'shellsmash', 'curse', 'bulkup', 'victorydance', 'filletaway']);
const RECOVERY_MOVES = new Set(['recover', 'roost', 'slackoff', 'softboiled', 'milkdrink', 'moonlight', 'morningsun', 'synthesis', 'rest', 'shoreup', 'lifedew']);
const HAZARD_MOVES = new Set(['stealthrock', 'spikes', 'toxicspikes', 'stickyweb']);
const STATUS_MOVES = new Set(['toxic', 'willowisp', 'thunderwave', 'leechseed', 'taunt', 'haze', 'perishsong', 'encore', 'trick', 'switcheroo', 'yawn', 'rapidspin', 'defog', 'courtchange', 'knockoff']);
const PIVOT_MOVES = new Set(['uturn', 'voltswitch', 'flipturn', 'chillyreception', 'teleport', 'shedtail', 'partingshot']);

const speciesInfoCache = new Map<string, SpeciesInfo>();
let curatedCache: Map<string, PokemonSet[]> | null = null;

function curatedBySpecies(): Map<string, PokemonSet[]> {
  if (curatedCache) return curatedCache;
  const bySpecies = new Map<string, PokemonSet[]>();
  for (const text of CURATED_TEAMS) {
    for (const set of Teams.import(text) ?? []) {
      const key = toId(set.species);
      const list = bySpecies.get(key) ?? [];
      list.push(set);
      bySpecies.set(key, list);
    }
  }
  curatedCache = bySpecies;
  return curatedCache;
}

function speciesInfo(rawSpecies: string, format: string): SpeciesInfo {
  const key = toId(rawSpecies);
  const cached = speciesInfoCache.get(key);
  if (cached) {
    speciesInfoCache.delete(key);
    speciesInfoCache.set(key, cached);
    return cached;
  }
  const dex = dexForFormat(format);
  const species = dex.species.get(rawSpecies);
  const exists = species.exists;
  let movePool = new Set<string>();
  try {
    movePool = new Set([...dex.species.getMovePool(species.id)].map(id => String(id)));
  } catch {
    movePool = new Set();
  }
  const curatedMoves = new Set<string>();
  for (const set of curatedBySpecies().get(key) ?? []) {
    for (const move of set.moves) curatedMoves.add(toId(move));
  }
  const types = exists ? [...species.types] : [];
  const ranked: RankedMove[] = [];
  if (exists) {
    for (const moveId of movePool) {
      if (BANNED_MOVES.has(moveId)) continue;
      const move = dex.moves.get(moveId);
      if (!move.exists) continue;
      let score = 0;
      if (types.includes(move.type)) score += 30;
      if (move.category !== 'Status') score += Math.min(move.basePower, 120) / 4;
      if (move.priority > 0) score += 12;
      if (SETUP_MOVES.has(moveId)) score += 22;
      if (RECOVERY_MOVES.has(moveId)) score += 20;
      if (HAZARD_MOVES.has(moveId)) score += 24;
      if (STATUS_MOVES.has(moveId)) score += 14;
      if (PIVOT_MOVES.has(moveId)) score += 16;
      if (move.drain) score += 8;
      if (curatedMoves.has(moveId)) score += 50;
      ranked.push({ id: moveId, type: move.type, category: move.category, basePower: move.basePower, score });
    }
    ranked.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  }
  const info: SpeciesInfo = {
    exists,
    canonicalName: exists ? species.name : rawSpecies,
    abilities: exists
      ? [...new Set(Object.values(species.abilities).filter((a): a is string => typeof a === 'string' && a.length > 0))]
      : [],
    types,
    movePool,
    ranked: ranked.slice(0, MAX_RANKED_MOVES),
  };
  speciesInfoCache.set(key, info);
  if (speciesInfoCache.size > SEARCH_SETS_MAX_CACHE_ENTRIES) {
    const oldest = speciesInfoCache.keys().next().value;
    if (oldest !== undefined) speciesInfoCache.delete(oldest);
  }
  return info;
}

// ---------------------------------------------------------------------------
// Candidate construction
// ---------------------------------------------------------------------------

interface SpreadTemplate {
  nature: string;
  evs: Partial<Record<'hp' | 'atk' | 'def' | 'spa' | 'spd' | 'spe', number>>;
  weight: number;
}

const GENERIC_SPREADS: readonly SpreadTemplate[] = [
  { nature: 'Jolly', evs: { atk: 252, spd: 4, spe: 252 }, weight: 3 },
  { nature: 'Timid', evs: { spa: 252, spd: 4, spe: 252 }, weight: 3 },
  { nature: 'Impish', evs: { hp: 252, def: 252, spd: 4 }, weight: 2 },
  { nature: 'Adamant', evs: { atk: 252, def: 4, spe: 252 }, weight: 2 },
  { nature: 'Modest', evs: { spa: 252, spd: 4, spe: 252 }, weight: 2 },
  { nature: 'Bold', evs: { hp: 252, def: 252, spd: 4 }, weight: 1 },
];

const STAT_KEYS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'] as const;

function fullEvs(partial: SpreadTemplate['evs'] | PokemonSet['evs']): PokemonSet['evs'] {
  const evs = {} as PokemonSet['evs'];
  for (const key of STAT_KEYS) {
    const value = Math.max(0, Math.min(252, Math.floor(partial?.[key] ?? 0)));
    evs[key] = Number.isFinite(value) ? value : 0;
  }
  return evs;
}

function signalFactor(evidence: MonEvidence, item: string, ability: string): number {
  let factor = 1;
  for (const [signal, count] of evidence.itemSignals) {
    const capped = Math.min(count, 3);
    factor *= toId(signal) === toId(item) ? Math.pow(10, capped) : Math.pow(0.12, capped);
  }
  for (const [signal, count] of evidence.abilitySignals) {
    const capped = Math.min(count, 2);
    factor *= toId(signal) === toId(ability) ? Math.pow(8, capped) : Math.pow(0.35, capped);
  }
  return Math.max(1e-4, Math.min(1e4, factor));
}

function priorProb(distribution: Record<string, number> | undefined, value: string): number {
  return distribution?.[toId(value)] ?? 0;
}

function topEntries(distribution: Record<string, number> | undefined, limit: number): string[] {
  if (!distribution) return [];
  return Object.entries(distribution)
    .filter(([, p]) => Number.isFinite(p) && p > 0)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .slice(0, limit)
    .map(([key]) => key);
}

function parsePriorSpread(value: string): { nature: string; evs: SpreadTemplate['evs'] } | undefined {
  const colon = value.indexOf(':');
  if (colon <= 0) return undefined;
  const stats = value.slice(colon + 1).split('/');
  if (stats.length !== 6) return undefined;
  const evs: SpreadTemplate['evs'] = {};
  let total = 0;
  for (const [index, key] of STAT_KEYS.entries()) {
    const parsed = Number(stats[index]);
    if (!Number.isFinite(parsed)) return undefined;
    const clamped = Math.max(0, Math.min(252, Math.floor(parsed)));
    if (clamped > 0) evs[key] = clamped;
    total += clamped;
  }
  if (total <= 0 || total > 510) return undefined;
  return { nature: value.slice(0, colon).trim(), evs };
}

function finalizeSet(
  format: string,
  evidence: MonEvidence,
  info: SpeciesInfo,
  fields: { item: string; ability: string; moveIds: string[]; nature: string; evs: SpreadTemplate['evs'] | PokemonSet['evs']; teraType: string },
): PokemonSet {
  const dex = dexForFormat(format);
  const speciesName = info.exists ? info.canonicalName : evidence.speciesRaw;
  let nature = fields.nature;
  if (!nature || !dex.natures.get(nature).exists) nature = 'Serious';
  return {
    name: speciesName,
    species: speciesName,
    item: fields.item,
    ability: fields.ability,
    // Hard moves keep their verbatim observed form; filled moves use the
    // Dex display name. Showdown accepts both ids and names.
    moves: fields.moveIds.map(id => evidence.moveVerbatim.get(id) ?? dex.moves.get(id).name),
    nature,
    gender: evidence.gender,
    evs: fullEvs(fields.evs),
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
    level: evidence.level,
    teraType: fields.teraType,
  };
}

function mergeMoves(hard: readonly string[], fill: readonly string[]): string[] {
  const out: string[] = [];
  for (const id of [...hard, ...fill]) {
    if (id && !out.includes(id)) out.push(id);
  }
  return hard.length > 4 ? [...hard] : out.slice(0, 4);
}

interface Candidate {
  set: PokemonSet;
  weight: number;
}

function coherenceFactor(item: string, moveIds: readonly string[]): number {
  const itemId = toId(item);
  let factor = 1;
  if (['choiceband', 'choicespecs', 'choicescarf'].includes(itemId) && moveIds.some(id => SETUP_MOVES.has(id))) factor *= 0.5;
  if (itemId === 'assaultvest' && moveIds.some(id => STATUS_MOVES.has(id) || RECOVERY_MOVES.has(id))) factor *= 0.4;
  return factor;
}

/** Bounded prior adjustment for curated templates: nudges, never crushes joint evidence. */
function boundedPriorFactor(entry: NonNullable<ReturnType<typeof entryFor>> | undefined, item: string, ability: string, teraType: string): number {
  if (!entry) return 1;
  const field = (p: number) => (0.35 + p) / 0.7;
  return field(priorProb(entry.items, item)) * field(priorProb(entry.abilities, ability)) * field(priorProb(entry.tera, teraType));
}

function entryFor(prior: UsagePrior | undefined, speciesId: string) {
  return prior?.[speciesId];
}

interface BuildContext {
  format: string;
  /** Species entry from an explicitly injected UsagePrior, if any. */
  injectedEntry: ReturnType<typeof entryFor>;
  /** Species entry from the frozen default prior, if any. */
  frozenEntry: ReturnType<typeof entryFor>;
  itemPrior: OpponentItemPrior;
}

function buildCandidates(evidence: MonEvidence, info: SpeciesInfo, ctx: BuildContext): Candidate[] {
  const { format } = ctx;
  const dex = dexForFormat(format);
  const validator = validatorFor(format);
  const speciesEntry = ctx.injectedEntry ?? ctx.frozenEntry;
  const candidates: Candidate[] = [];
  const seen = new Set<string>();

  const addCandidate = (set: PokemonSet, weight: number): boolean => {
    if (!Number.isFinite(weight) || weight <= 0) return false;
    const key = JSON.stringify([set.species, set.item, set.ability, set.moves, set.nature, set.evs, set.teraType]);
    if (seen.has(key)) return false;
    seen.add(key);
    const problems = validator.validateTeam([set]) ?? [];
    if (problems.length > 0) return false;
    candidates.push({ set, weight });
    return true;
  };

  // 1) Curated joint templates, patched only where hard evidence differs.
  for (const template of curatedBySpecies().get(evidence.speciesId) ?? []) {
    const templateMoveIds = template.moves.map(toId);
    const item = evidence.item ?? template.item;
    const ability = evidence.ability ?? template.ability;
    const itemForAbility = toId(ability) === 'poisonheal' && !evidence.item && !['toxicorb', 'flameorb'].includes(toId(item))
      ? 'Toxic Orb'
      : item;
    const teraType = evidence.teraType ?? template.teraType ?? info.types[0] ?? 'Normal';
    const exact =
      (!evidence.ability || toId(template.ability) === toId(evidence.ability)) &&
      (!evidence.item || toId(template.item) === toId(evidence.item)) &&
      (!evidence.teraType || toId(template.teraType ?? '') === toId(evidence.teraType)) &&
      evidence.moveIds.every(id => templateMoveIds.includes(id)) &&
      itemForAbility === template.item;
    // Balanced exact-template weight (reduced from legacy 20x bias so dated priors & Bayesian evidence lead).
    let weight = exact ? 8.0 : 1.5;
    weight *= boundedPriorFactor(speciesEntry, itemForAbility, ability, teraType);
    weight *= signalFactor(evidence, itemForAbility, ability);
    weight *= coherenceFactor(itemForAbility, mergeMoves(evidence.moveIds, templateMoveIds));
    addCandidate(finalizeSet(format, evidence, info, {
      item: itemForAbility,
      ability,
      moveIds: mergeMoves(evidence.moveIds, templateMoveIds),
      nature: template.nature,
      evs: template.evs,
      teraType,
    }), weight);
    if (candidates.length >= MAX_CANDIDATES_PER_MON) return candidates;
  }

  // 2) Synthesized joint candidates from Showdown legality (+ dated prior).
  const hard = evidence.moveIds;
  const priorMoveIds = speciesEntry
    ? topEntries(speciesEntry.moves, 12).filter(id => info.movePool.has(id) || hard.includes(id))
    : [];
  const rankedIds = info.ranked.map(move => move.id);
  const stabIds = info.ranked.filter(move => info.types.includes(move.type) && move.category !== 'Status').map(move => move.id);
  const utilityIds = info.ranked
    .filter(move => SETUP_MOVES.has(move.id) || RECOVERY_MOVES.has(move.id) || HAZARD_MOVES.has(move.id) || STATUS_MOVES.has(move.id))
    .map(move => move.id);
  const orderedFill = priorMoveIds.length > 0
    ? [...priorMoveIds, ...rankedIds.filter(id => !priorMoveIds.includes(id))]
    : rankedIds;
  const moveVariants = [
    mergeMoves(hard, orderedFill),
    mergeMoves(hard, [...stabIds, ...orderedFill.filter(id => !stabIds.includes(id))]),
    mergeMoves(hard, [...utilityIds, ...orderedFill.filter(id => !utilityIds.includes(id))]),
  ].filter((variant, index, all) => variant.length > 0 && all.findIndex(other => other.join(',') === variant.join(',')) === index);

  const signalAbilities = [...evidence.abilitySignals.keys()].filter(name => dex.abilities.get(name).exists);
  const abilityOptions = [...new Set([
    ...(evidence.ability ? [evidence.ability] : []),
    ...signalAbilities,
    ...(speciesEntry
      ? topEntries(speciesEntry.abilities, 2).map(id => dex.abilities.get(id).name).filter(Boolean)
      : info.abilities.slice(0, 3)),
  ])].slice(0, evidence.ability ? 1 : 4);

  const supportItems = Object.entries(ctx.itemPrior)
    .filter(([, p]) => Number.isFinite(p) && p > 0)
    .map(([name]) => name)
    .filter(name => dex.items.get(name).exists);
  const signalItems = [...evidence.itemSignals.keys()].filter(name => dex.items.get(name).exists);
  const itemOptions = [...new Set([
    ...(evidence.item ? [evidence.item] : []),
    ...signalItems,
    ...(ctx.injectedEntry
      ? topEntries(ctx.injectedEntry.items, 3).map(id => dex.items.get(id).name).filter(Boolean)
      : []),
    ...supportItems,
  ])].slice(0, evidence.item ? 1 : 8);

  const teraOptions = [...new Set([
    ...(evidence.teraType ? [evidence.teraType] : []),
    ...(speciesEntry && !evidence.teraType
      ? topEntries(speciesEntry.tera, 2).map(id => dex.types.get(id).name).filter(Boolean)
      : []),
    ...(!evidence.teraType && !speciesEntry ? [...info.types, 'Water', 'Fairy'] : []),
  ])].slice(0, evidence.teraType ? 1 : 4);
  const effectiveTeraOptions = teraOptions.length > 0 ? teraOptions : [info.types[0] ?? 'Normal'];

  const spreadOptions: Array<{ nature: string; evs: SpreadTemplate['evs']; weight: number }> = speciesEntry?.evs?.length
    ? speciesEntry.evs.slice(0, 2).flatMap(entry => {
        const parsed = parsePriorSpread(entry.value);
        return parsed && dex.natures.get(parsed.nature).exists
          ? [{ ...parsed, weight: Math.max(0.01, entry.probability) }]
          : [];
      })
    : [...GENERIC_SPREADS].slice(0, 4).map(spread => ({ nature: spread.nature, evs: spread.evs, weight: spread.weight }));
  const effectiveSpreads = spreadOptions.length > 0
    ? spreadOptions
    : GENERIC_SPREADS.slice(0, 2).map(spread => ({ nature: spread.nature, evs: spread.evs, weight: spread.weight }));

  interface Combo {
    item: string;
    ability: string;
    teraType: string;
    nature: string;
    evs: SpreadTemplate['evs'];
    moveIds: string[];
    weight: number;
  }
  const combos: Combo[] = [];
  for (const [variantIndex, moveIds] of moveVariants.entries()) {
    for (const ability of abilityOptions) {
      for (const item of itemOptions) {
        if (toId(ability) === 'poisonheal' && !evidence.item && !['toxicorb', 'flameorb'].includes(toId(item))) continue;
        if (toId(item) === 'boosterenergy' && !['protosynthesis', 'quarkdrive'].includes(toId(ability))) continue;
        if (toId(item) === 'blacksludge' && !info.types.includes('Poison')) continue;
        for (const teraType of effectiveTeraOptions) {
          for (const spread of effectiveSpreads) {
            let weight: number;
            if (ctx.injectedEntry) {
              let moveFactor = 1;
              for (const id of moveIds) {
                if (!hard.includes(id)) moveFactor *= priorProb(ctx.injectedEntry.moves, id) + 0.02;
              }
              weight = 8 *
                (priorProb(ctx.injectedEntry.items, item) + 0.05) *
                (priorProb(ctx.injectedEntry.abilities, ability) + 0.05) *
                (priorProb(ctx.injectedEntry.tera, teraType) + 0.05) *
                (spread.weight + 0.05) *
                moveFactor;
            } else {
              const genericItem = ctx.itemPrior[item] ?? Object.entries(ctx.itemPrior).find(([name]) => toId(name) === toId(item))?.[1] ?? 0.05;
              const frozenItemFactor = ctx.frozenEntry ? priorProb(ctx.frozenEntry.items, item) + 0.05 : 1;
              const frozenAbilityFactor = ctx.frozenEntry ? priorProb(ctx.frozenEntry.abilities, ability) + 0.05 : 1;
              const frozenTeraFactor = ctx.frozenEntry ? priorProb(ctx.frozenEntry.tera, teraType) + 0.05 : 1;
              weight = genericItem * frozenItemFactor * frozenAbilityFactor * frozenTeraFactor *
                (spread.weight / 3) * (variantIndex === 0 ? 1 : variantIndex === 1 ? 0.8 : 0.65);
            }
            weight *= signalFactor(evidence, item, ability);
            weight *= coherenceFactor(item, moveIds);
            combos.push({ item, ability, teraType, nature: spread.nature, evs: spread.evs, moveIds, weight });
          }
        }
      }
    }
  }
  combos.sort((a, b) =>
    b.weight - a.weight ||
    (a.item < b.item ? -1 : a.item > b.item ? 1 : 0) ||
    (a.ability < b.ability ? -1 : a.ability > b.ability ? 1 : 0) ||
    (a.moveIds.join(',') < b.moveIds.join(',') ? -1 : a.moveIds.join(',') > b.moveIds.join(',') ? 1 : 0));

  // Greedy shortlist with a per-item cap keeps the pool joint but diverse;
  // validation work is capped per pool build and then cached.
  const perItem = new Map<string, number>();
  let validations = 0;
  for (const combo of combos) {
    if (candidates.length >= MAX_CANDIDATES_PER_MON || validations >= MAX_SYNTH_VALIDATIONS) break;
    const itemCount = perItem.get(toId(combo.item)) ?? 0;
    if (itemCount >= 8) continue;
    const added = addCandidate(finalizeSet(format, evidence, info, combo), combo.weight);
    validations++;
    if (added) perItem.set(toId(combo.item), itemCount + 1);
  }

  // 3) Preservation fallback: hard evidence wins even if no legal
  // candidate exists (unknown species, illegal revealed combo, ...).
  if (candidates.length === 0) {
    const fallbackMoves = hard.length > 0 ? hard : rankedIds.slice(0, 4);
    candidates.push({
      set: finalizeSet(format, evidence, info, {
        item: evidence.item ?? 'Leftovers',
        ability: evidence.ability ?? info.abilities[0] ?? 'Run Away',
        moveIds: fallbackMoves.length > 0 ? fallbackMoves : ['tackle'],
        nature: 'Bold',
        evs: { hp: 252, def: 252, spd: 4 },
        teraType: evidence.teraType ?? info.types[0] ?? 'Normal',
      }),
      weight: 1,
    });
  }
  return candidates;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

interface CandidatePool {
  candidates: Candidate[];
  totalWeight: number;
}

const poolCache = new Map<string, CandidatePool>();
const objectIds = new WeakMap<object, number>();
let nextObjectId = 1;

function objectCacheId(value: object | undefined): number {
  if (!value) return 0;
  let id = objectIds.get(value);
  if (id === undefined) {
    id = nextObjectId++;
    objectIds.set(value, id);
  }
  return id;
}

interface ResolvedPriors {
  usagePrior?: UsagePrior;
  usageIsInjected: boolean;
  itemPrior: OpponentItemPrior;
}

function poolFor(
  mon: ObservedPokemon,
  history: readonly string[],
  format: string,
  resolved: ResolvedPriors,
): { pool: CandidatePool; evidence: MonEvidence } {
  const evidence = collectEvidence(mon, history);
  const info = speciesInfo(evidence.speciesRaw, format);
  const effectivePrior = resolved.usagePrior ?? searchSetsDefaultPrior();
  const key = JSON.stringify([
    format,
    resolved.usageIsInjected ? objectCacheId(resolved.usagePrior) : -1,
    objectCacheId(effectivePrior),
    objectCacheId(resolved.itemPrior),
    evidence.speciesId,
    evidence.moveIds,
    toId(evidence.ability ?? ''),
    toId(evidence.item ?? ''),
    toId(evidence.teraType ?? ''),
    [...evidence.itemSignals.entries()].sort(),
    [...evidence.abilitySignals.entries()].sort(),
  ]);
  const cached = poolCache.get(key);
  if (cached) {
    poolCache.delete(key);
    poolCache.set(key, cached);
    return { pool: cached, evidence };
  }
  const candidates = buildCandidates(evidence, info, {
    format,
    injectedEntry: resolved.usageIsInjected ? entryFor(resolved.usagePrior, evidence.speciesId) : undefined,
    frozenEntry: entryFor(effectivePrior, evidence.speciesId),
    itemPrior: resolved.itemPrior,
  });
  const pool: CandidatePool = {
    candidates,
    totalWeight: candidates.reduce((sum, candidate) => sum + candidate.weight, 0),
  };
  poolCache.set(key, pool);
  if (poolCache.size > SEARCH_SETS_MAX_CACHE_ENTRIES) {
    const oldest = poolCache.keys().next().value;
    if (oldest !== undefined) poolCache.delete(oldest);
  }
  return { pool, evidence };
}

function cloneSet(set: PokemonSet, evidence: MonEvidence): PokemonSet {
  return {
    ...set,
    moves: [...set.moves],
    evs: { ...set.evs },
    ivs: { ...set.ivs },
    level: evidence.level,
    gender: evidence.gender || set.gender,
  };
}

function pickCandidate(pool: CandidatePool, rng: Prng): Candidate {
  const roll = rng.float() * pool.totalWeight;
  let accumulated = 0;
  for (const candidate of pool.candidates) {
    accumulated += candidate.weight;
    if (roll < accumulated) return candidate;
  }
  return pool.candidates[pool.candidates.length - 1]!;
}

function clampSamples(samples: number): number {
  if (!Number.isFinite(samples) || samples <= 0) return 0;
  return Math.min(SEARCH_SETS_MAX_SAMPLES, Math.floor(samples));
}

/** Generic OU threats used only to pad unrevealed team slots to six. */
const PLACEHOLDER_POOL = ['Garchomp', 'Great Tusk', 'Slowking', 'Corviknight', 'Dragapult', 'Weavile', 'Heatran', 'Clefable'] as const;

function placeholderMon(species: string): ObservedPokemon {
  return {
    ident: `p2: ${species}`,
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
  };
}

function resolvePriors(arg: OpponentItemPrior | UsagePrior | SampleOpponentTeamsOptions | undefined): ResolvedPriors {
  const base: ResolvedPriors = { usageIsInjected: false, itemPrior: OPPONENT_ITEM_PRIOR };
  if (!arg || typeof arg !== 'object') return base;
  const record = arg as Record<string, unknown>;
  if ('prior' in record || 'itemPrior' in record) {
    const options = arg as SampleOpponentTeamsOptions;
    return {
      usagePrior: options.prior,
      usageIsInjected: options.prior !== undefined,
      itemPrior: options.itemPrior ?? OPPONENT_ITEM_PRIOR,
    };
  }
  const values = Object.values(record);
  if (values.length > 0 && values.every(value => typeof value === 'number')) {
    return { ...base, itemPrior: arg as OpponentItemPrior };
  }
  return { usagePrior: arg as UsagePrior, usageIsInjected: true, itemPrior: OPPONENT_ITEM_PRIOR };
}

/**
 * Sample complete opponent teams consistent with everything the player
 * has publicly observed. Revealed Pokemon come first, in
 * `obs.opponent.revealed` order; teams are padded to six with generic
 * legal placeholders so hypothetical positions are complete. Hard
 * evidence (revealed moves/ability/item and a public Tera reveal) is
 * preserved in every sample; remaining fields are drawn from joint
 * curated/frozen-prior candidates reweighted by that evidence. Exactly
 * one `rng.float()` is consumed per set per sample, so a fixed seed
 * reproduces the same teams regardless of cache warm-up.
 */
export function sampleOpponentTeams(
  observation: Observation,
  rng: Prng,
  samples: number,
  priorOrOptions?: OpponentItemPrior | UsagePrior | SampleOpponentTeamsOptions,
): PokemonSet[][] {
  const count = clampSamples(samples);
  if (count === 0) return [];
  const revealed = observation.opponent?.revealed ?? [];
  const format = observation.format || 'gen9ou';
  const history = observation.history ?? [];
  const resolved = resolvePriors(priorOrOptions);

  const shown = revealed.length > 6 ? revealed : revealed.slice(0, 6);
  const slots = shown.map(mon => {
    const baseSlot = poolFor(mon, history, format, resolved);
    if (history.length > 0 && baseSlot.pool.candidates.length > 1) {
      const rw = reweightCandidateSets(baseSlot.pool.candidates, observation, mon.species);
      const reweightedCandidates = baseSlot.pool.candidates.map((c, idx) => ({
        set: c.set,
        weight: rw.weights[idx] ?? c.weight,
      }));
      return {
        evidence: baseSlot.evidence,
        pool: {
          candidates: reweightedCandidates,
          totalWeight: reweightedCandidates.reduce((s, c) => s + c.weight, 0),
        },
      };
    }
    return baseSlot;
  });
  const usedSpecies = new Set(shown.map(mon => toId(mon.species)));
  const placeholderSpecies = PLACEHOLDER_POOL.filter(species => !usedSpecies.has(toId(species)));
  const placeholderPools = placeholderSpecies.map(species => poolFor(placeholderMon(species), [], format, resolved));

  const teams: PokemonSet[][] = [];
  for (let i = 0; i < count; i++) {
    const team = slots.map(({ pool, evidence }) => cloneSet(pickCandidate(pool, rng).set, evidence));
    const needed = revealed.length > 6 ? 0 : Math.max(0, 6 - team.length);
    if (needed > 0 && placeholderPools.length > 0) {
      const start = i % placeholderPools.length;
      for (let k = 0; k < needed; k++) {
        const placeholder = placeholderPools[(start + k) % placeholderPools.length]!;
        team.push(cloneSet(pickCandidate(placeholder.pool, rng).set, placeholder.evidence));
      }
    }
    teams.push(team);
  }
  return teams;
}

/** Cache sizes for diagnostics; both are capped at `SEARCH_SETS_MAX_CACHE_ENTRIES`. */
export function searchSetsCacheStats(): { candidatePools: number; speciesInfo: number } {
  return { candidatePools: poolCache.size, speciesInfo: speciesInfoCache.size };
}
