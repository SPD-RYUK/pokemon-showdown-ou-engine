import Showdown from 'pokemon-showdown';
import type { LegalAction, Observation, ObservedPokemon, PlayerId } from '../engine/types.js';
import type { Team } from '../engine/validate.js';

const { Battle, Dex, Pokemon } = Showdown;

/** Synchronous official simulator battle rebuilt for one-ply search. */
export type SearchBattle = InstanceType<typeof Battle>;

type BattlePokemon = InstanceType<typeof Pokemon>;
type ShowdownSet = Team[number];
type StatId = 'hp' | 'atk' | 'def' | 'spa' | 'spd' | 'spe';
type NonHpStat = Exclude<StatId, 'hp'>;

/**
 * A sampled opponent set. Fields beyond `species`/`moves` may be omitted
 * (sampled worlds are built field-by-field); missing values are filled from
 * the revealed observation or species defaults at build time.
 */
export interface PokemonSet {
  name?: string;
  species?: string;
  item?: string;
  ability?: string;
  moves?: string[];
  nature?: string;
  gender?: string;
  evs?: Partial<Record<StatId, number>>;
  ivs?: Partial<Record<StatId, number>>;
  level?: number;
  shiny?: boolean;
  happiness?: number;
  pokeball?: string;
  hpType?: string;
  dynamaxLevel?: number;
  gigantamax?: boolean;
  teraType?: string;
}

const STATS: StatId[] = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const NON_HP_STATS: NonHpStat[] = ['atk', 'def', 'spa', 'spd', 'spe'];
const BOOST_STATS = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'] as const;
type BoostStat = (typeof BOOST_STATS)[number];

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
const clamp = (value: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, value));
const isFiniteNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

function resolveSpeciesName(...candidates: Array<string | undefined>): string {
  for (const candidate of candidates) {
    if (candidate && Dex.species.get(candidate).exists) return Dex.species.get(candidate).name;
  }
  throw new Error(
    `buildSearchPosition: unknown species (${candidates.filter(Boolean).join(', ') || 'none'})`,
  );
}

/** Species to construct the set with; battle-only formes are applied after switch-in. */
function constructionSpeciesName(desiredName: string): string {
  const species = Dex.species.get(desiredName);
  return species.battleOnly ? species.baseSpecies : species.name;
}

function defaultAbility(speciesName: string): string {
  const abilities = Dex.species.get(speciesName).abilities;
  return abilities['0'] ?? Object.values(abilities)[0] ?? '';
}

function nicknameFromIdent(ident: string | undefined): string {
  if (!ident) return '';
  const colon = ident.indexOf(':');
  if (colon < 0) return '';
  const part = ident.slice(colon + 1).trim();
  return part && !Dex.species.get(part).exists ? part : '';
}

function isValidMoveToken(token: string): boolean {
  if (Dex.moves.get(token).exists) return true;
  const id = toId(token);
  return id.startsWith('hiddenpower') && Dex.moves.get('hiddenpower').exists;
}

/** Valid, de-duplicated move tokens (original spelling kept), capped at four. */
function validMoves(moves: readonly string[] | undefined, limit = 4): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of moves ?? []) {
    const token = typeof raw === 'string' ? raw.trim() : '';
    if (!token || !isValidMoveToken(token)) continue;
    const id = toId(token);
    if (seen.has(id)) continue;
    seen.add(id);
    out.push(token);
    if (out.length >= limit) break;
  }
  return out;
}

function fullStats(
  values: Partial<Record<StatId, number>> | undefined,
  fallback: number,
  max: number,
): Record<StatId, number> {
  const out = {} as Record<StatId, number>;
  for (const stat of STATS) {
    const value = values?.[stat];
    out[stat] = isFiniteNumber(value) ? clamp(Math.trunc(value), 0, max) : fallback;
  }
  return out;
}

/** Gen 9 stat formula (IV 31 assumed) used only to invert observed private stats. */
function predictedStat(
  base: number,
  level: number,
  ev: number,
  isHp: boolean,
  natureMod: number,
): number {
  const core = Math.floor(((2 * base + 31 + Math.floor(ev / 4)) * level) / 100);
  const raw = isHp ? core + level + 10 : core + 5;
  return isHp ? raw : Math.floor(raw * natureMod + 1e-9);
}

/**
 * Invert exact private stats into EVs/nature. IVs are unobserved (assumed
 * 31) and several EV/nature pairs can round to the same stats, so this is
 * approximate; when private stats are visible the built battle's stored
 * stats are overwritten with them exactly (see restorePokemon).
 */
function deriveEvs(mon: ObservedPokemon, speciesName: string): { evs: Record<StatId, number>; nature: string } {
  const level = mon.level && mon.level > 0 ? Math.trunc(mon.level) : 100;
  const baseStats = Dex.species.get(speciesName).baseStats;
  const evs: Record<StatId, number> = { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };

  if (isFiniteNumber(mon.maxHp)) {
    let bestEv = 0;
    let bestError = Number.POSITIVE_INFINITY;
    for (let ev = 0; ev <= 252; ev += 4) {
      const error = Math.abs(predictedStat(baseStats.hp, level, ev, true, 1) - mon.maxHp);
      if (error < bestError) {
        bestError = error;
        bestEv = ev;
      }
    }
    evs.hp = bestEv;
  }

  const observed = NON_HP_STATS.filter(stat => isFiniteNumber(mon.stats?.[stat]));
  if (observed.length === 0) return { evs, nature: '' };

  const candidates = Dex.natures.all();
  const neutralFirst = [...candidates.filter(n => !n.plus), ...candidates.filter(n => n.plus)];
  let bestNature = '';
  let bestEvs = { ...evs };
  let bestError = Number.POSITIVE_INFINITY;
  for (const nature of neutralFirst) {
    const trial: Record<StatId, number> = { ...evs };
    let error = 0;
    for (const stat of observed) {
      const mod = nature.plus === stat ? 1.1 : nature.minus === stat ? 0.9 : 1;
      const target = mon.stats![stat]!;
      let bestEv = 0;
      let bestStatError = Number.POSITIVE_INFINITY;
      for (let ev = 0; ev <= 252; ev += 4) {
        const statError = Math.abs(predictedStat(baseStats[stat], level, ev, false, mod) - target);
        if (statError < bestStatError) {
          bestStatError = statError;
          bestEv = ev;
        }
      }
      trial[stat] = bestEv;
      error += bestStatError;
    }
    if (error < bestError) {
      bestError = error;
      bestNature = nature.name;
      bestEvs = trial;
    }
  }
  return { evs: bestEvs, nature: bestNature };
}

function ownSet(mon: ObservedPokemon): ShowdownSet {
  const desired = resolveSpeciesName(mon.species);
  const construction = constructionSpeciesName(desired);
  const { evs, nature } = deriveEvs(mon, desired);
  const moves = validMoves(mon.moves?.length ? mon.moves : mon.revealedMoves);
  return {
    name: nicknameFromIdent(mon.ident) || Dex.species.get(construction).baseSpecies,
    species: construction,
    item: mon.item !== undefined && mon.item !== null ? String(mon.item) : mon.revealedItem ?? '',
    ability: mon.ability || mon.revealedAbility || defaultAbility(construction),
    moves: moves.length ? moves : ['Struggle'],
    nature,
    gender: mon.gender || '',
    evs,
    ivs: fullStats(undefined, 31, 31),
    level: mon.level && mon.level > 0 ? Math.trunc(mon.level) : 100,
    teraType: mon.teraType || Dex.species.get(desired).types[0],
  };
}

function opponentSet(input: PokemonSet, revealed: ObservedPokemon | undefined): ShowdownSet {
  // Fresh normalized object: caller arrays/objects are never retained.
  const raw: PokemonSet = input ?? {};
  const desired = resolveSpeciesName(
    revealed?.species,
    typeof raw.species === 'string' ? raw.species : undefined,
  );
  const construction = constructionSpeciesName(desired);

  const moves = validMoves(Array.isArray(raw.moves) ? raw.moves.map(String) : undefined);
  if (revealed) {
    const revealedIds = revealed.revealedMoves.map(toId);
    for (const move of revealed.revealedMoves) {
      if (!isValidMoveToken(move)) continue;
      if (moves.some(candidate => toId(candidate) === toId(move))) continue;
      if (moves.length < 4) {
        moves.push(move);
      } else {
        const replaceAt = moves.findLastIndex(candidate => !revealedIds.includes(toId(candidate)));
        if (replaceAt >= 0) moves[replaceAt] = move;
      }
    }
  }

  const item = revealed?.itemRemoved
    ? ''
    : typeof raw.item === 'string' && raw.item
      ? raw.item
      : raw.item === ''
        ? ''
        : revealed?.revealedItem ?? '';

  const set: ShowdownSet = {
    name:
      typeof raw.name === 'string' && raw.name
        ? raw.name
        : nicknameFromIdent(revealed?.ident) || Dex.species.get(construction).baseSpecies,
    species: construction,
    item,
    ability:
      typeof raw.ability === 'string' && raw.ability
        ? raw.ability
        : revealed?.revealedAbility || defaultAbility(construction),
    moves: moves.length ? moves : ['Struggle'],
    nature: typeof raw.nature === 'string' ? raw.nature : '',
    gender: typeof raw.gender === 'string' && raw.gender ? raw.gender : revealed?.gender || '',
    evs: fullStats(raw.evs, 0, 255),
    ivs: fullStats(raw.ivs, 31, 31),
    level: isFiniteNumber(raw.level) && raw.level > 0 ? Math.trunc(raw.level) : revealed?.level || 100,
    teraType:
      typeof raw.teraType === 'string' && raw.teraType
        ? raw.teraType
        : revealed?.teraType || Dex.species.get(desired).types[0],
  };
  if (typeof raw.shiny === 'boolean') set.shiny = raw.shiny;
  if (isFiniteNumber(raw.happiness)) set.happiness = raw.happiness;
  if (typeof raw.pokeball === 'string') set.pokeball = raw.pokeball;
  if (typeof raw.hpType === 'string') set.hpType = raw.hpType;
  if (isFiniteNumber(raw.dynamaxLevel)) set.dynamaxLevel = raw.dynamaxLevel;
  if (typeof raw.gigantamax === 'boolean') set.gigantamax = raw.gigantamax;
  return set;
}

function selfCanonical(obs: Observation): ObservedPokemon[] {
  return obs.self.roster?.length ? [...obs.self.roster] : [...obs.self.active, ...obs.self.bench];
}

function isActiveEntry(entry: ObservedPokemon, activeList: readonly ObservedPokemon[]): boolean {
  return (
    entry.active ||
    activeList.includes(entry) ||
    activeList.some(candidate => candidate.ident === entry.ident && candidate.species === entry.species)
  );
}

function battleOrderOf(
  entries: ObservedPokemon[],
  activeList: readonly ObservedPokemon[],
): ObservedPokemon[] {
  const actives = entries.filter(entry => isActiveEntry(entry, activeList));
  const rest = entries.filter(entry => !actives.includes(entry));
  return [...actives, ...rest];
}

function selfOrders(obs: Observation): { canonical: ObservedPokemon[]; battleOrder: ObservedPokemon[] } {
  const canonical = selfCanonical(obs);
  return { canonical, battleOrder: battleOrderOf(canonical, obs.self.active) };
}

function formatIdOf(format: string | undefined): string {
  if (format) {
    const dexFormat = Dex.formats.get(format);
    if (dexFormat.exists) return dexFormat.id;
    const id = toId(format);
    if (id) return id;
  }
  return 'gen9ou';
}

function normalizeStatus(entry: ObservedPokemon): string {
  let raw = (entry.status ?? '').trim().toLowerCase();
  if (!raw || raw === 'fnt' || raw === 'none') {
    const token = (entry.hpText ?? '').split(/\s+/)[1]?.toLowerCase() ?? '';
    if (!token || token === 'fnt') return '';
    raw = token;
  }
  const synonyms: Record<string, string> = {
    par: 'par', paralysis: 'par', paralyzed: 'par', paralysed: 'par',
    brn: 'brn', burn: 'brn', burned: 'brn', burnt: 'brn',
    psn: 'psn', poison: 'psn', poisoned: 'psn',
    tox: 'tox', badlypoisoned: 'tox',
    slp: 'slp', sleep: 'slp', asleep: 'slp',
    frz: 'frz', freeze: 'frz', frozen: 'frz',
    fnt: '',
  };
  if (raw in synonyms) return synonyms[raw]!;
  const condition = Dex.conditions.get(raw);
  return condition.exists ? condition.id : '';
}

function restorePokemon(battle: SearchBattle, mon: BattlePokemon, entry: ObservedPokemon, isOwn: boolean): void {
  if (entry.itemRemoved) {
    try {
      mon.clearItem();
    } catch {
      mon.item = '';
    }
  }

  // Battle-only formes (Palafin-Hero, Aegislash-Blade, ...) are applied as a
  // non-permanent forme change so switch-out regression behaves normally.
  try {
    const desired = Dex.species.get(entry.species);
    if (desired.exists && desired.battleOnly && mon.species.name !== desired.name) {
      mon.formeChange(desired.name, null, false);
    }
  } catch {
    // Keep the constructed (base) forme if the change is rejected.
  }

  if (isOwn && entry.stats) {
    for (const stat of NON_HP_STATS) {
      const value = entry.stats[stat];
      if (!isFiniteNumber(value)) continue;
      mon.storedStats[stat] = value;
      mon.baseStoredStats[stat] = value;
      if (mon.modifiedStats) mon.modifiedStats[stat] = value;
    }
  }

  if (entry.terastallized) {
    const teraType = entry.teraType || mon.teraType;
    if (teraType) mon.terastallized = teraType;
  }

  const fainted = entry.fainted || (entry.hpText ?? '').includes('fnt') || entry.hpPercent <= 0;

  let targetMax = mon.maxhp;
  if (isFiniteNumber(entry.maxHp) && entry.maxHp > 0) targetMax = Math.trunc(entry.maxHp);
  if (targetMax !== mon.maxhp) {
    mon.maxhp = targetMax;
    mon.baseMaxhp = targetMax;
  }

  let targetHp: number;
  if (fainted) {
    targetHp = 0;
  } else if (isFiniteNumber(entry.hp)) {
    targetHp = clamp(Math.trunc(entry.hp), 0, targetMax);
  } else {
    const percent = clamp(isFiniteNumber(entry.hpPercent) ? entry.hpPercent : 100, 0, 100);
    targetHp = clamp(Math.round((targetMax * percent) / 100), 0, targetMax);
    if (targetHp < 1 && percent > 0) targetHp = 1;
  }
  mon.hp = targetHp;

  if (!fainted && targetHp > 0) {
    const status = normalizeStatus(entry);
    if (status && mon.status !== status) {
      try {
        mon.setStatus(status, null, null, true);
      } catch {
        // Fall through to direct assignment below.
      }
      if (mon.status !== status) {
        mon.status = status as typeof mon.status;
        try {
          mon.statusState = battle.initEffectState({ id: status } as never);
        } catch {
          // The status id alone carries the mechanics search needs.
        }
      }
    }
  }

  mon.clearBoosts();
  const boosts: Partial<Record<BoostStat, number>> = {};
  for (const stat of BOOST_STATS) {
    const value = entry.boosts?.[stat];
    if (isFiniteNumber(value)) boosts[stat] = clamp(Math.trunc(value), -6, 6);
  }
  if (Object.keys(boosts).length > 0) mon.setBoost(boosts);

  if (fainted || targetHp <= 0) {
    mon.hp = 0;
    mon.fainted = true;
    mon.status = 'fnt' as typeof mon.status;
    mon.isActive = false;
  } else {
    // Restore active volatiles (Substitute, Taunt, Encore, Salt Cure, Leech Seed, Yawn, Heal Block).
    for (const v of entry.volatiles ?? []) {
      const vid = toId(v);
      if (!vid || vid === 'protosynthesis' || vid === 'quarkdrive') continue;
      if (vid === 'encore' && entry.encoredMove) {
        mon.volatiles.encore = battle.initEffectState({
          id: 'encore',
          move: toId(entry.encoredMove),
          duration: 3,
          target: mon,
        } as never);
      } else {
        mon.volatiles[vid] = battle.initEffectState({ id: vid, target: mon } as never);
      }
    }
    // Restore spent Booster Energy Protosynthesis / Quark Drive stat boost!
    if (entry.protoStat) {
      const abId = toId(mon.ability || entry.revealedAbility || '');
      const protoId =
        abId === 'quarkdrive' || (entry.volatiles ?? []).includes('quarkdrive')
          ? 'quarkdrive'
          : abId === 'protosynthesis' || (entry.volatiles ?? []).includes('protosynthesis')
            ? 'protosynthesis'
            : '';
      if (protoId) {
        mon.volatiles[protoId] = battle.initEffectState({
          id: protoId,
          bestStat: entry.protoStat,
          fromBooster: entry.itemRemoved ?? false,
          target: mon,
        } as never);
      }
    }
    // Restore Choice lock volatile.
    if (entry.choiceLock) {
      const lockMove = toId(entry.choiceLock);
      if (lockMove) {
        mon.volatiles.choicelock = battle.initEffectState({
          id: 'choicelock',
          move: lockMove,
          target: mon,
        } as never);
      }
    }
    // Restore exact own move PP when supplied.
    if (isOwn && entry.movePP?.length) {
      for (const ppInfo of entry.movePP) {
        const slot = mon.moveSlots.find(m => m.id === toId(ppInfo.id));
        if (slot) {
          slot.pp = clamp(Math.trunc(ppInfo.pp), 0, ppInfo.maxpp || slot.maxpp);
          if (ppInfo.maxpp > 0) slot.maxpp = Math.trunc(ppInfo.maxpp);
        }
      }
    }
  }

  try {
    mon.updateSpeed();
  } catch {
    // Speed is recomputed at the next turn boundary regardless.
  }
}

function restoreSideConditions(battle: SearchBattle, obs: Observation): void {
  for (const original of ['p1', 'p2'] as PlayerId[]) {
    const side = original === obs.player ? battle.p1 : battle.p2;
    const list = obs.field?.sides?.[original] ?? [];
    const counts = new Map<string, { name: string; count: number }>();
    for (const rawEntry of list) {
      const name = String(rawEntry).replace(/^\s*move:\s*/i, '').trim();
      if (!name) continue;
      const id = toId(name);
      const existing = counts.get(id);
      if (existing) existing.count += 1;
      else counts.set(id, { name, count: 1 });
    }
    for (const [id, { name, count }] of counts) {
      const times = id === 'spikes' || id === 'toxicspikes' ? count : 1;
      for (let i = 0; i < times; i++) {
        try {
          side.addSideCondition(name, 'debug');
        } catch {
          break;
        }
      }
      const dur = obs.field?.sideDurations?.[original]?.[id];
      if (isFiniteNumber(dur) && dur > 0 && side.sideConditions[id]) {
        side.sideConditions[id].duration = Math.trunc(dur);
      }
    }
  }
}

function restoreField(battle: SearchBattle, obs: Observation): void {
  const field = obs.field;
  if (!field) return;

  const weather = (field.weather ?? '').trim();
  if (weather && weather.toLowerCase() !== 'none') {
    try {
      battle.field.setWeather(weather, 'debug');
      if (isFiniteNumber(field.weatherTurns) && field.weatherTurns > 0 && battle.field.weatherState) {
        battle.field.weatherState.duration = Math.trunc(field.weatherTurns);
      }
    } catch {
      // Unknown weather is skipped rather than failing the build.
    }
  } else if (battle.field.weather) {
    try {
      battle.field.clearWeather();
    } catch {
      // Preview switch-in weather with no observed weather: leave it.
    }
  }

  const terrain = (field.terrain ?? '').trim();
  if (terrain && terrain.toLowerCase() !== 'none') {
    try {
      battle.field.setTerrain(terrain, 'debug');
      if (isFiniteNumber(field.terrainTurns) && field.terrainTurns > 0 && battle.field.terrainState) {
        battle.field.terrainState.duration = Math.trunc(field.terrainTurns);
      }
    } catch {
      // Unknown terrain is skipped rather than failing the build.
    }
  } else if (battle.field.terrain) {
    try {
      battle.field.clearTerrain();
    } catch {
      // Preview switch-in terrain with no observed terrain: leave it.
    }
  }

  if (field.trickRoom) {
    try {
      battle.field.addPseudoWeather('trickroom', 'debug');
      if (isFiniteNumber(field.trickRoomTurns) && field.trickRoomTurns > 0 && battle.field.pseudoWeather.trickroom) {
        battle.field.pseudoWeather.trickroom.duration = Math.trunc(field.trickRoomTurns);
      }
    } catch {
      // Skip if simulator rejects Trick Room pseudo-weather.
    }
  }

  restoreSideConditions(battle, obs);
}

function finishSide(
  battle: SearchBattle,
  sideId: 'p1' | 'p2',
  entries: ReadonlyArray<ObservedPokemon | undefined>,
): void {
  const side = sideId === 'p1' ? battle.p1 : battle.p2;
  if (entries.some(entry => entry?.terastallized)) {
    for (const mon of side.pokemon) mon.canTerastallize = null;
  }
  const alive = side.pokemon.filter(mon => !mon.fainted).length;
  side.pokemonLeft = alive;
  side.totalFainted = side.pokemon.length - alive;
}

/**
 * Rebuild a synchronous Showdown battle from a player observation, with the
 * observing pilot normalized into the p1 seat and the opponent in p2.
 *
 * `opponentSets[i]` is the sampled set for `obs.opponent.revealed[i]`.
 * Sets beyond the revealed list are kept as unrevealed bench slots at full
 * HP (sampled worlds pad to six); missing sets are padded from the revealed
 * species/moves. Both sides are reordered so the observed active leads;
 * use {@link searchChoice} to translate observation-order actions into this
 * battle's choice strings.
 *
 * Approximations (the observation carries no more than this):
 * - Move PP, volatiles (confusion, substitute, Encore, ...), active-turn
 *   counts, choice locks, and ability/item activation state (e.g. spent
 *   Booster Energy) are not restored; search starts from fresh turn state.
 * - Status counters, weather/terrain/screen durations, and Spikes layers
 *   beyond duplicated side entries in the observation start fresh.
 * - Trick Room and other pseudo-weather are not part of Observation.
 * - Own EVs/nature are inverted from private stats assuming IV 31; when
 *   private stats are visible, stored stats are overwritten exactly.
 * - A fainted active Pokemon becomes a fainted lead; there is no public
 *   mid-turn force-switch snapshot, so positions are faithful for
 *   move-request observations.
 * - Transformed/Illusion state and copied moves are not reconstructed.
 *
 * The observation and opponent sets are never mutated, and the returned
 * battle shares no mutable data with them.
 */
export function buildSearchPosition(
  obs: Observation,
  opponentSets: PokemonSet[],
  seed: [number, number, number, number],
): SearchBattle {
  const { canonical: ownCanonical, battleOrder: ownBattleOrder } = selfOrders(obs);
  if (ownBattleOrder.length === 0) {
    throw new Error('buildSearchPosition: observation has no self Pokemon');
  }
  const ownSets = ownBattleOrder.map(entry => ownSet(entry));

  const revealed = obs.opponent.revealed?.length ? obs.opponent.revealed : obs.opponent.active ?? [];
  const supplied = opponentSets ?? [];

  interface OppSlot {
    revealed?: ObservedPokemon;
    raw?: PokemonSet;
  }
  const revealedSlots: OppSlot[] = revealed.map((entry, index) => ({ revealed: entry, raw: supplied[index] }));
  const extraSlots: OppSlot[] = supplied.slice(revealed.length).map(raw => ({ raw }));
  if (revealedSlots.length === 0 && extraSlots.length === 0) {
    throw new Error('buildSearchPosition: no opponent sets and no revealed opponent Pokemon');
  }
  const slotByEntry = new Map<ObservedPokemon, OppSlot>(
    revealedSlots.map(slot => [slot.revealed!, slot] as const),
  );
  const orderedRevealed = battleOrderOf(revealed, obs.opponent.active ?? []);
  const oppSlots: OppSlot[] = [
    ...orderedRevealed.map(entry => slotByEntry.get(entry)!),
    ...extraSlots,
  ];
  const oppSets = oppSlots.map(slot => opponentSet(slot.raw ?? {}, slot.revealed));

  const battleSeed: `${number},${number},${number},${number}` = `${seed[0]},${seed[1]},${seed[2]},${seed[3]}`;
  const battle = new Battle({ formatid: formatIdOf(obs.format), seed: battleSeed });
  battle.setPlayer('p1', { name: 'p1', team: ownSets });
  battle.setPlayer('p2', { name: 'p2', team: oppSets });
  if (battle.requestState === 'teampreview') {
    battle.makeChoices('team 1', 'team 1');
  }

  restoreField(battle, obs);

  const ownMonByEntry = new Map<ObservedPokemon, BattlePokemon>();
  ownBattleOrder.forEach((entry, index) => ownMonByEntry.set(entry, battle.p1.pokemon[index]!));
  for (const entry of ownCanonical) {
    const mon = ownMonByEntry.get(entry);
    if (mon) restorePokemon(battle, mon, entry, true);
  }
  finishSide(battle, 'p1', ownCanonical);

  oppSlots.forEach((slot, index) => {
    if (slot.revealed) restorePokemon(battle, battle.p2.pokemon[index]!, slot.revealed, false);
  });
  finishSide(battle, 'p2', oppSlots.map(slot => slot.revealed));

  if (isFiniteNumber(obs.turn) && obs.turn >= 0) {
    battle.turn = Math.trunc(obs.turn);
  }
  return battle;
}

function actionIndex(action: LegalAction): number | undefined {
  if (isFiniteNumber(action.targetIndex) && action.targetIndex > 0) {
    return Math.trunc(action.targetIndex);
  }
  const match = /^(?:move|switch|team):(\d+)/.exec(action.id ?? '');
  return match ? Number(match[1]) : undefined;
}

function mappedTeamIndex(obs: Observation, action: LegalAction): number {
  const target = actionIndex(action);
  if (target === undefined) return 1;
  const { canonical, battleOrder } = selfOrders(obs);
  const entry = canonical.find(candidate => candidate.requestSlot === target) ?? canonical[target - 1];
  if (!entry) return target;
  const battleIndex = battleOrder.indexOf(entry);
  return battleIndex >= 0 ? battleIndex + 1 : target;
}

/**
 * Translate an observation-order legal action into the choice string for
 * the search battle built by {@link buildSearchPosition} (pilot is p1).
 * Switch/team indices are mapped from observation (roster) order into the
 * battle's active-first order; moves are found by `moveId` in the active
 * Pokemon's observed moves.
 */
export function searchChoice(obs: Observation, action: LegalAction): string {
  switch (action.kind) {
    case 'move': {
      const { canonical } = selfOrders(obs);
      const active =
        obs.self.active[0] ??
        canonical.find(entry => isActiveEntry(entry, obs.self.active)) ??
        canonical[0];
      const moves = active?.moves?.length ? active.moves : active?.revealedMoves ?? [];
      let index = -1;
      if (action.moveId) {
        const wanted = toId(action.moveId);
        index = moves.findIndex(move => toId(move) === wanted);
      }
      const n = index >= 0 ? index + 1 : actionIndex(action) ?? 1;
      const tera = action.tera || /\bterastallize\b/i.test(action.choice ?? '');
      return `move ${n}${tera ? ' terastallize' : ''}`;
    }
    case 'switch':
      return `switch ${mappedTeamIndex(obs, action)}`;
    case 'team':
      return `team ${mappedTeamIndex(obs, action)}`;
    case 'wait':
      return action.choice ?? '';
    case 'pass':
      return action.choice?.trim() ? action.choice : 'pass';
    default:
      return action.choice || '';
  }
}
