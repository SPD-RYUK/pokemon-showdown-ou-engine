import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import Showdown from 'pokemon-showdown';
import { Prng } from '../engine/prng.js';
import { validateTeamText, type Team } from '../engine/validate.js';
import { hashTeam } from '../schedule/manifest.js';
import { typeMultiplier } from '../policies/damage.js';

const { Dex, Teams } = Showdown;

export type TeamSet = Team[number];

export interface MutationPools {
  moves: string[];
  items: string[];
  teraTypes: string[];
  /** Known-legal full sets; teammate mutations swap one in. */
  teammates: TeamSet[];
}

export type MutationKind = 'move' | 'item' | 'evs' | 'tera' | 'teammate';
export const MUTATION_KINDS: MutationKind[] = ['move', 'item', 'evs', 'tera', 'teammate'];

export interface Mutation {
  kind: MutationKind;
  description: string;
}

export interface TeamCandidate {
  id: string;
  text: string;
  hash: string;
}

const STAT_IDS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'] as const;

function toId(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function candidateFromText(text: string): TeamCandidate {
  const hash = hashTeam(text);
  return { id: hash.slice(0, 12), text, hash };
}

function applyMutation(
  text: string,
  kind: MutationKind,
  rng: Prng,
  pools: MutationPools,
): { text: string; mutation: Mutation } | null {
  const team = Teams.import(text);
  if (!team || team.length === 0) return null;
  const index = rng.int(team.length);
  const set = team[index]!;

  switch (kind) {
    case 'move': {
      const current = new Set(set.moves.map(toId));
      const candidates = pools.moves.filter(move => !current.has(toId(move)));
      if (candidates.length === 0 || set.moves.length === 0) return null;
      const slot = rng.int(set.moves.length);
      const move = rng.pick(candidates);
      const description = `${set.species}: moveslot ${slot + 1} ${set.moves[slot]} -> ${move}`;
      set.moves[slot] = move;
      return { text: Teams.export(team), mutation: { kind, description } };
    }
    case 'item': {
      const candidates = pools.items.filter(item => toId(item) !== toId(set.item));
      if (candidates.length === 0) return null;
      const item = rng.pick(candidates);
      const description = `${set.species}: ${set.item || 'no item'} -> ${item}`;
      set.item = item;
      return { text: Teams.export(team), mutation: { kind, description } };
    }
    case 'evs': {
      const evs = set.evs as Record<string, number>;
      const donors = STAT_IDS.filter(stat => (evs[stat] ?? 0) >= 4);
      const receivers = STAT_IDS.filter(stat => (evs[stat] ?? 0) <= 248);
      if (donors.length === 0 || receivers.length === 0) return null;
      const from = rng.pick(donors);
      const to = rng.pick(receivers.filter(stat => stat !== from));
      if (!to) return null;
      evs[from] = (evs[from] ?? 0) - 4;
      evs[to] = (evs[to] ?? 0) + 4;
      return {
        text: Teams.export(team),
        mutation: { kind, description: `${set.species}: 4 EVs ${from} -> ${to}` },
      };
    }
    case 'tera': {
      const candidates = pools.teraTypes.filter(type => type !== set.teraType);
      if (candidates.length === 0) return null;
      const teraType = rng.pick(candidates);
      const description = `${set.species}: Tera ${set.teraType ?? 'default'} -> ${teraType}`;
      set.teraType = teraType;
      return { text: Teams.export(team), mutation: { kind, description } };
    }
    case 'teammate': {
      const present = new Set(team.map(member => toId(member.species)));
      const candidates = pools.teammates.filter(member => !present.has(toId(member.species)));
      if (candidates.length === 0) return null;
      const replacement = structuredClone(rng.pick(candidates));
      const description = `${set.species} -> ${replacement.species}`;
      team[index] = replacement;
      return { text: Teams.export(team), mutation: { kind, description } };
    }
  }
}

/**
 * Mutate one competitive choice at a time and keep the result only if the
 * pinned validator accepts it. Retries with fresh choices on rejection.
 */
export function mutateTeam(
  text: string,
  rng: Prng,
  pools: MutationPools,
  options: { format?: string; kind?: MutationKind; attempts?: number } = {},
): { text: string; mutation: Mutation } {
  const format = options.format ?? 'gen9ou';
  const attempts = options.attempts ?? 30;
  for (let attempt = 0; attempt < attempts; attempt++) {
    const kind = options.kind ?? rng.pick(MUTATION_KINDS);
    const mutated = applyMutation(text, kind, rng, pools);
    if (!mutated) continue;
    if (validateTeamText(mutated.text, format).legal) return mutated;
  }
  throw new Error(`No legal ${options.kind ?? 'random'} mutation found after ${attempts} attempts`);
}

export interface TeamFeatures {
  coverage: number;
  speedControl: number;
  hazards: number;
  hazardRemoval: number;
  defensiveSynergy: number;
  score: number;
}

const HAZARD_MOVES = new Set(['stealthrock', 'spikes', 'toxicspikes', 'stickyweb']);
const REMOVAL_MOVES = new Set(['rapidspin', 'defog', 'mortalspin', 'tidyup', 'courtchange']);
const SPEED_SETUP = new Set(['dragondance', 'quiverdance', 'agility', 'shellsmash', 'shiftgear', 'victorydance']);

/** Cheap pre-filter: coverage, speed control, hazards, removal, defensive synergy. */
export function screenTeam(text: string): TeamFeatures {
  const team = Teams.import(text) ?? [];
  const attackTypes = new Set<string>();
  let speedControl = 0;
  let hazards = 0;
  let hazardRemoval = 0;

  for (const set of team) {
    const moves = set.moves.map(move => Dex.moves.get(move));
    for (const move of moves) if (move.basePower > 0) attackTypes.add(move.type);
    if (moves.some(move => move.priority > 0) || moves.some(move => SPEED_SETUP.has(move.id))) speedControl++;
    if (moves.some(move => HAZARD_MOVES.has(move.id) || (move.sideCondition && HAZARD_MOVES.has(move.sideCondition)))) hazards++;
    if (moves.some(move => REMOVAL_MOVES.has(move.id))) hazardRemoval++;
  }

  const allTypes = Dex.types.all().map(type => type.name);
  let covered = 0;
  for (const type of allTypes) {
    const multipliers = team.map(set => typeMultiplier(type, [...Dex.species.get(set.species).types]));
    if (multipliers.some(multiplier => multiplier <= 0.5)) covered++;
  }
  const defensiveSynergy = allTypes.length === 0 ? 0 : covered / allTypes.length;

  const coverage = attackTypes.size;
  const score =
    coverage * 1.5 + speedControl * 4 + hazards * 2 + hazardRemoval * 2 + defensiveSynergy * 12;

  return { coverage, speedControl, hazards, hazardRemoval, defensiveSynergy, score };
}

/** Pools derived from the committed curated teams, so every seed is legal. */
export function defaultPools(directory = 'data/teams/curated'): MutationPools {
  const moves = new Set<string>();
  const items = new Set<string>();
  const teraTypes = new Set<string>();
  const teammates: TeamSet[] = [];

  for (const file of readdirSync(directory).filter(name => name.endsWith('.txt'))) {
    const text = readFileSync(join(directory, file), 'utf8');
    const validation = validateTeamText(text);
    if (!validation.legal) throw new Error(`Curated team ${file} is illegal: ${validation.problems.join('; ')}`);
    for (const set of validation.team) {
      teammates.push(set);
      for (const move of set.moves) moves.add(move);
      if (set.item) items.add(set.item);
      if (set.teraType) teraTypes.add(set.teraType);
    }
  }

  for (const move of ['earthquake', 'icebeam', 'stealthrock', 'rapidspin', 'moonblast', 'suckerpunch', 'thunderbolt', 'toxic', 'recover', 'uturn']) moves.add(move);
  for (const item of ['Leftovers', 'Heavy-Duty Boots', 'Choice Scarf', 'Choice Specs', 'Choice Band', 'Black Sludge', 'Life Orb', 'Assault Vest', 'Air Balloon']) items.add(item);
  for (const tera of ['Fairy', 'Steel', 'Water', 'Ghost', 'Fighting', 'Dragon', 'Normal', 'Ground']) teraTypes.add(tera);

  return { moves: [...moves], items: [...items], teraTypes: [...teraTypes], teammates };
}

export interface EvaluatedCandidate {
  candidate: TeamCandidate;
  score: number;
}

export interface EvolutionGeneration {
  generation: number;
  evaluated: EvaluatedCandidate[];
  survivors: EvaluatedCandidate[];
  mutations: Mutation[];
  failedMutationKinds: MutationKind[];
}

export interface EvolutionResult {
  generations: EvolutionGeneration[];
  champion: EvaluatedCandidate;
  archive: TeamCandidate[];
}

export interface EvolutionOptions {
  seed: number;
  populationSize: number;
  generations: number;
  survivors: number;
  /** Minimum distinct mutation kinds to test per generation. */
  minDistinctMutations: number;
  initial: string[];
  pools: MutationPools;
  evaluate: (candidate: TeamCandidate, generation: number) => Promise<number>;
  archive?: TeamCandidate[];
  format?: string;
}

/**
 * Evolutionary team search: evaluate a population, keep the best few, refill
 * with archive entries and single-choice mutations of survivors.
 */
export async function evolveTeams(options: EvolutionOptions): Promise<EvolutionResult> {
  const format = options.format ?? 'gen9ou';
  const rng = new Prng(options.seed);
  const archive = new Map<string, TeamCandidate>((options.archive ?? []).map(entry => [entry.hash, entry]));
  const population = new Map<string, TeamCandidate>();

  for (const text of options.initial) {
    const validation = validateTeamText(text, format);
    if (!validation.legal) throw new Error(`Initial team is illegal: ${validation.problems.join('; ')}`);
    const candidate = candidateFromText(text);
    population.set(candidate.hash, candidate);
  }

  let seedAttempts = 0;
  while (population.size < options.populationSize && seedAttempts++ < options.populationSize * 50) {
    try {
      const mutated = mutateTeam(rng.pick([...population.values()]).text, rng, options.pools, { format });
      const candidate = candidateFromText(mutated.text);
      population.set(candidate.hash, candidate);
    } catch {
      // try another mutation
    }
  }
  if (population.size < options.populationSize) {
    throw new Error(`Could only seed ${population.size}/${options.populationSize} teams`);
  }

  const generations: EvolutionGeneration[] = [];
  let champion: EvaluatedCandidate | null = null;

  for (let generation = 0; generation < options.generations; generation++) {
    const evaluated: EvaluatedCandidate[] = [];
    for (const candidate of population.values()) {
      evaluated.push({ candidate, score: await options.evaluate(candidate, generation) });
    }
    evaluated.sort((a, b) => b.score - a.score || a.candidate.hash.localeCompare(b.candidate.hash));
    const survivors = evaluated.slice(0, Math.min(options.survivors, evaluated.length));
    for (const survivor of survivors) archive.set(survivor.candidate.hash, survivor.candidate);
    champion = survivors[0]!;

    const mutations: Mutation[] = [];
    const failedMutationKinds: MutationKind[] = [];
    const next = new Map<string, TeamCandidate>(survivors.map(survivor => [survivor.candidate.hash, survivor.candidate]));
    for (const entry of archive.values()) {
      if (next.size >= options.populationSize) break;
      next.set(entry.hash, entry);
    }

    const forced = MUTATION_KINDS.slice(0, options.minDistinctMutations);
    for (const kind of forced) {
      if (next.size >= options.populationSize) break;
      try {
        const mutated = mutateTeam(rng.pick(survivors).candidate.text, rng, options.pools, { format, kind, attempts: 40 });
        mutations.push(mutated.mutation);
        const candidate = candidateFromText(mutated.text);
        next.set(candidate.hash, candidate);
      } catch {
        failedMutationKinds.push(kind);
      }
    }

    let fillAttempts = 0;
    while (next.size < options.populationSize && fillAttempts++ < options.populationSize * 40) {
      try {
        const mutated = mutateTeam(rng.pick(survivors).candidate.text, rng, options.pools, { format });
        mutations.push(mutated.mutation);
        const candidate = candidateFromText(mutated.text);
        next.set(candidate.hash, candidate);
      } catch {
        // try another mutation
      }
    }

    generations.push({ generation, evaluated, survivors, mutations, failedMutationKinds });
    population.clear();
    for (const [hash, candidate] of next) population.set(hash, candidate);
  }

  if (!champion) throw new Error('Evolution finished without a champion');
  return { generations, champion, archive: [...archive.values()] };
}
