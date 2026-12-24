import Showdown from 'pokemon-showdown';
import type { ObservedPokemon } from '../engine/types.js';

const { Dex } = Showdown;

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');

/**
 * Canonical base-species key using Showdown's Dex (handles forme aliases like
 * `Ogerpon-*`, `Rotom-Heat`, `Braviary-Hisui`, `Dudunsparce-Three-Segment`
 * without collapsing distinct hyphenated species like `Chi-Yu` or `Ting-Lu`).
 */
export function baseSpeciesKey(species: string): string {
  const clean = species.replace(/-\*$/, '');
  const dexSpecies = Dex.species.get(clean);
  return toId(dexSpecies.exists ? dexSpecies.baseSpecies : clean);
}

function identSuffix(mon: ObservedPokemon): string {
  const idx = mon.ident.indexOf(':');
  return idx >= 0 ? mon.ident.slice(idx + 1).trim() : mon.ident;
}

function hasObservedActivity(mon: ObservedPokemon): boolean {
  return (
    mon.hpPercent < 100 ||
    mon.status !== '' ||
    mon.revealedMoves.length > 0 ||
    mon.terastallized ||
    mon.revealedItem !== undefined ||
    mon.revealedAbility !== undefined ||
    mon.itemRemoved === true
  );
}

/**
 * Deduplicate a `PlayerView` roster that may contain both a `|poke|` preview
 * phantom (keyed by full species or wildcard forme `Species-*`) and the real
 * battle entry (keyed by nickname, base forme ident, or private `requestSlot`).
 *
 * Guarantees at most one entry per base species (up to 6 in Gen 9 OU),
 * never overwrites a real damaged/fainted/active entry with a healthy preview
 * phantom, and merges revealed moves, item, ability, and Tera state.
 */
export function dedupeRoster(mons: readonly ObservedPokemon[]): ObservedPokemon[] {
  const groups = new Map<string, ObservedPokemon[]>();
  for (const mon of mons) {
    const key = baseSpeciesKey(mon.species);
    if (!key) continue;
    const group = groups.get(key);
    if (group) group.push(mon);
    else groups.set(key, [mon]);
  }

  const out: ObservedPokemon[] = [];
  for (const group of groups.values()) {
    if (group.length === 1) {
      out.push(group[0]!);
      continue;
    }

    // 1. Private requestSlot entries are authoritative on the player's own side.
    const requestKeyed = group.filter(m => m.requestSlot !== undefined);
    // 2. Otherwise prefer switch-in entries (ident suffix != species, e.g. nickname or forme ident).
    const switchKeyed = group.filter(m => identSuffix(m) !== m.species);
    // 3. Otherwise prefer concrete forme entries over `Species-*` preview wildcards.
    const nonWildcard = group.filter(m => !m.species.endsWith('-*'));

    const pool =
      requestKeyed.length > 0
        ? requestKeyed
        : switchKeyed.length > 0
          ? switchKeyed
          : nonWildcard.length > 0
            ? nonWildcard
            : group;

    const base =
      pool.find(m => m.active) ??
      pool.find(m => m.fainted) ??
      pool.find(hasObservedActivity) ??
      pool[0]!;

    const revealedMoves = new Set<string>();
    for (const m of group) {
      for (const mv of m.revealedMoves) revealedMoves.add(mv);
    }
    const revealedItem = base.revealedItem ?? group.find(m => m.revealedItem)?.revealedItem;
    const itemRemoved = base.itemRemoved ?? group.find(m => m.itemRemoved !== undefined)?.itemRemoved;
    const revealedAbility = base.revealedAbility ?? group.find(m => m.revealedAbility)?.revealedAbility;
    const terastallized = base.terastallized || group.some(m => m.terastallized);
    const teraType = base.teraType ?? group.find(m => m.teraType)?.teraType;

    out.push({
      ...base,
      revealedMoves: [...revealedMoves],
      ...(revealedItem !== undefined ? { revealedItem } : {}),
      ...(itemRemoved !== undefined ? { itemRemoved } : {}),
      ...(revealedAbility !== undefined ? { revealedAbility } : {}),
      terastallized,
      ...(teraType !== undefined ? { teraType } : {}),
    });
  }

  return out;
}
