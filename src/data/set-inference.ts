import { PlayerView } from '../engine/state.js';
import type { ObservedPokemon, PlayerId } from '../engine/types.js';

export interface UsagePriorEntry {
  items?: Record<string, number>;
  abilities?: Record<string, number>;
  moves?: Record<string, number>;
  tera?: Record<string, number>;
  evs?: Array<{ value: string; probability: number }>;
}

/** Per-species distributions over the things a replay does not reveal. */
export type UsagePrior = Record<string, UsagePriorEntry>;

export interface UnknownEstimate {
  field: 'item' | 'ability' | 'move' | 'evs' | 'tera';
  candidates: Array<{ value: string; probability: number }>;
  /** Where the distribution came from: `usage-prior` or `unknown`. */
  source: string;
}

export interface InferredSet {
  species: string;
  revealedMoves: string[];
  item?: string;
  ability?: string;
  teraType?: string;
  status: string;
  hpPercent: number;
  unknowns: UnknownEstimate[];
}

export interface InferenceCoverage {
  pokemonSeen: number;
  itemsRevealed: number;
  abilitiesRevealed: number;
  movesRevealed: number;
  teraRevealed: number;
  itemUnknown: number;
  abilityUnknown: number;
  moveSlotsUnknown: number;
  evsUnknown: number;
}

export interface InferredReplay {
  p1: InferredSet[];
  p2: InferredSet[];
  winner: string | null;
  coverage: InferenceCoverage;
}

function toId(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function distribution(values: Record<string, number> | undefined, exclude: Set<string>): Array<{ value: string; probability: number }> {
  if (!values) return [];
  const entries = Object.entries(values).filter(([value]) => !exclude.has(toId(value)));
  const total = entries.reduce((sum, [, weight]) => sum + weight, 0);
  if (total <= 0) return [];
  return entries
    .map(([value, weight]) => ({ value, probability: weight / total }))
    .sort((a, b) => b.probability - a.probability);
}

function emptyCoverage(): InferenceCoverage {
  return {
    pokemonSeen: 0,
    itemsRevealed: 0,
    abilitiesRevealed: 0,
    movesRevealed: 0,
    teraRevealed: 0,
    itemUnknown: 0,
    abilityUnknown: 0,
    moveSlotsUnknown: 0,
    evsUnknown: 0,
  };
}

function inferSet(mon: ObservedPokemon, prior: UsagePrior): InferredSet {
  const entry = prior[toId(mon.species)];
  const revealed = new Set(mon.revealedMoves.map(toId));
  const unknowns: UnknownEstimate[] = [];

  if (mon.revealedItem) {
    // Item is known; nothing to estimate.
  } else {
    const candidates = distribution(entry?.items, new Set());
    unknowns.push({ field: 'item', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  if (!mon.revealedAbility) {
    const candidates = distribution(entry?.abilities, new Set());
    unknowns.push({ field: 'ability', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  const missingMoveSlots = Math.max(0, 4 - revealed.size);
  if (missingMoveSlots > 0) {
    const candidates = distribution(entry?.moves, revealed);
    unknowns.push({ field: 'move', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  if (!mon.terastallized) {
    const candidates = distribution(entry?.tera, new Set());
    unknowns.push({ field: 'tera', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  const evs = entry?.evs ?? [];
  unknowns.push({ field: 'evs', candidates: evs, source: evs.length ? 'usage-prior' : 'unknown' });

  return {
    species: mon.species,
    revealedMoves: mon.revealedMoves,
    ...(mon.revealedItem ? { item: mon.revealedItem } : {}),
    ...(mon.revealedAbility ? { ability: mon.revealedAbility } : {}),
    ...(mon.teraType ? { teraType: mon.teraType } : {}),
    status: mon.status,
    hpPercent: mon.hpPercent,
    unknowns,
  };
}

/**
 * Reconstruct what a replay actually reveals for both sides.
 *
 * Species at preview are observed; unrevealed items, abilities, moves, Tera
 * types and EV spreads stay unknown and are only distributed when a prior
 * (usage statistics or compatible published sets) is supplied.
 */
export function inferSets(log: string, prior: UsagePrior = {}): InferredReplay {
  const view = new PlayerView('p1');
  let winner: string | null = null;
  for (const line of log.split('\n')) {
    if (!line) continue;
    if (line.startsWith('|win|')) winner = line.slice(5);
    view.apply(line);
  }

  const build = (player: PlayerId): InferredSet[] => view.snapshot(player).map(mon => inferSet(mon, prior));
  const p1 = build('p1');
  const p2 = build('p2');

  const coverage = emptyCoverage();
  for (const set of [...p1, ...p2]) {
    coverage.pokemonSeen++;
    if (set.item) coverage.itemsRevealed++;
    else coverage.itemUnknown++;
    if (set.ability) coverage.abilitiesRevealed++;
    else coverage.abilityUnknown++;
    coverage.movesRevealed += set.revealedMoves.length;
    coverage.moveSlotsUnknown += Math.max(0, 4 - set.revealedMoves.length);
    if (set.teraType) coverage.teraRevealed++;
    coverage.evsUnknown++;
  }

  return { p1, p2, winner, coverage };
}
