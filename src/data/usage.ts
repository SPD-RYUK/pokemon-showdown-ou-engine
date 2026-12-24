import type { UsagePrior, UsagePriorEntry } from './set-inference.js';

export type { UsagePrior, UsagePriorEntry } from './set-inference.js';

const NO_ITEM = new Set(['', 'nothing', 'noitem']);
const NO_MOVE = new Set(['', 'nothing', 'nomove']);
const NO_SENTINEL = new Set<string>();
const SPREAD_KEY = /^([^:]+):(\d+(?:\/\d+){5})$/;

function fail(message: string): never {
  throw new Error(`Invalid Smogon usage data: ${message}`);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function toId(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function weightOf(species: string, field: string, key: string, value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    fail(`species "${species}" ${field}["${key}"] must be a finite non-negative number`);
  }
  return value;
}

/**
 * Renormalize one weighted-count map to probabilities. Sentinel keys and
 * exact-zero entries carry no candidate; every positive tail entry is kept.
 * Returns undefined when nothing remains, so callers omit the field and
 * downstream inference reports the value as unknown rather than confident.
 */
function distribution(
  species: string,
  field: string,
  raw: unknown,
  sentinels: ReadonlySet<string>,
): Record<string, number> | undefined {
  if (raw === undefined) return undefined;
  if (!isRecord(raw)) fail(`species "${species}" ${field} must be an object of weighted counts`);

  const weights = new Map<string, number>();
  for (const [key, value] of Object.entries(raw)) {
    const weight = weightOf(species, field, key, value);
    const id = toId(key);
    if (sentinels.has(id)) continue;
    if (!id) fail(`species "${species}" ${field} has an empty candidate key`);
    if (weight === 0) continue;
    weights.set(id, (weights.get(id) ?? 0) + weight);
  }

  const total = [...weights.values()].reduce((sum, weight) => sum + weight, 0);
  if (total <= 0) return undefined;

  const result: Record<string, number> = {};
  const sorted = [...weights.entries()].sort((a, b) =>
    b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  for (const [id, weight] of sorted) result[id] = weight / total;
  return result;
}

/** Spreads keys are `Nature:HP/Atk/Def/SpA/SpD/Spe`; keep the key as the value. */
function spreads(
  species: string,
  raw: unknown,
): Array<{ value: string; probability: number }> | undefined {
  if (raw === undefined) return undefined;
  if (!isRecord(raw)) fail(`species "${species}" Spreads must be an object of weighted counts`);

  const weights = new Map<string, number>();
  for (const [key, value] of Object.entries(raw)) {
    const weight = weightOf(species, 'Spreads', key, value);
    const match = SPREAD_KEY.exec(key.trim());
    if (!match || !match[1]!.trim()) {
      fail(`species "${species}" has a malformed spread "${key}" (expected "Nature:HP/Atk/Def/SpA/SpD/Spe")`);
    }
    if (weight === 0) continue;
    const spread = `${match[1]!.trim()}:${match[2]}`;
    weights.set(spread, (weights.get(spread) ?? 0) + weight);
  }

  const total = [...weights.values()].reduce((sum, weight) => sum + weight, 0);
  if (total <= 0) return undefined;

  return [...weights.entries()]
    .map(([value, weight]) => ({ value, probability: weight / total }))
    .sort((a, b) =>
      b.probability - a.probability || (a.value < b.value ? -1 : a.value > b.value ? 1 : 0));
}

/**
 * Parse a Smogon chaos Gen 9 OU statistics file (the monthly
 * `chaos/gen9ou-*.json` documents) into the normalized `UsagePrior` consumed
 * by set inference: species-id keys, id-keyed item/ability/move/tera
 * distributions summing to 1, and EV spreads as `{value, probability}`.
 *
 * Items `nothing` and empty move slots are placeholders, not candidates, so
 * they are filtered before renormalizing the remaining candidates. A field
 * absent from the file (older files have no `Tera Types`) or left with no
 * mass is omitted, preserving that field as unknown downstream. Fields
 * outside the prior (teammates, checks and counters, happiness, raw counts)
 * are ignored.
 */
export function parseUsage(raw: string): UsagePrior {
  if (typeof raw !== 'string') fail('expected a JSON string');

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    throw new Error(`Invalid Smogon usage JSON: ${error instanceof Error ? error.message : String(error)}`);
  }
  if (!isRecord(parsed)) fail('expected an object with info and data');

  const info = parsed.info;
  if (!isRecord(info) || info.metagame !== 'gen9ou') {
    fail(`expected info.metagame "gen9ou", got ${isRecord(info) ? JSON.stringify(info.metagame) : 'no info object'}`);
  }

  const data = parsed.data;
  if (!isRecord(data)) fail('data must be an object keyed by species name');

  const prior: UsagePrior = {};
  const seen = new Set<string>();
  for (const [name, entry] of Object.entries(data)) {
    const speciesId = toId(name);
    if (!speciesId) fail(`species name "${name}" does not normalize to a species id`);
    if (seen.has(speciesId)) fail(`duplicate species id "${speciesId}" from species "${name}"`);
    seen.add(speciesId);
    if (!isRecord(entry)) fail(`species "${name}" must be an object`);

    const converted: UsagePriorEntry = {};
    const items = distribution(name, 'Items', entry.Items, NO_ITEM);
    if (items) converted.items = items;
    const abilities = distribution(name, 'Abilities', entry.Abilities, NO_SENTINEL);
    if (abilities) converted.abilities = abilities;
    const moves = distribution(name, 'Moves', entry.Moves, NO_MOVE);
    if (moves) converted.moves = moves;
    const tera = distribution(name, 'Tera Types', entry['Tera Types'], NO_SENTINEL);
    if (tera) converted.tera = tera;
    const evs = spreads(name, entry.Spreads);
    if (evs) converted.evs = evs;

    prior[speciesId] = converted;
  }
  return prior;
}
