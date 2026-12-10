import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import { validateTeamText } from '../src/engine/validate.js';
import {
  defaultPools,
  evolveTeams,
  mutateTeam,
  screenTeam,
  MUTATION_KINDS,
} from '../src/team/evolution.js';

const offense = readFileSync('data/teams/curated/offense.txt', 'utf8');
const balance = readFileSync('data/teams/curated/balance.txt', 'utf8');
const pools = defaultPools();

describe('mutateTeam', () => {
  it('changes exactly one documented competitive choice and stays legal', () => {
    const first = mutateTeam(offense, new Prng(42), pools);
    const second = mutateTeam(offense, new Prng(42), pools);

    expect(first).toEqual(second); // deterministic per seed
    expect(first.text).not.toBe(offense);
    expect(MUTATION_KINDS).toContain(first.mutation.kind);
    expect(first.mutation.description.length).toBeGreaterThan(0);
    expect(validateTeamText(first.text).legal).toBe(true);
  });

  it('can produce a legal mutation of every kind', () => {
    for (const kind of MUTATION_KINDS) {
      const result = mutateTeam(offense, new Prng(1), pools, { kind, attempts: 60 });
      expect(result.mutation.kind).toBe(kind);
      expect(validateTeamText(result.text).legal).toBe(true);
    }
  }, 60_000);
});

describe('screenTeam', () => {
  it('scores a real team with finite, meaningful features', () => {
    const offenseFeatures = screenTeam(offense);
    const stallFeatures = screenTeam(readFileSync('data/teams/curated/stall.txt', 'utf8'));

    expect(offenseFeatures.coverage).toBeGreaterThan(0);
    expect(offenseFeatures.score).toBeGreaterThan(0);
    expect(stallFeatures.hazardRemoval).toBeGreaterThan(0);
    for (const value of Object.values(stallFeatures)) expect(Number.isFinite(value)).toBe(true);
  });
});

describe('evolveTeams', () => {
  const evaluate = async (candidate: { hash: string }) => (parseInt(candidate.hash.slice(0, 4), 16) % 1000) / 1000;

  it('evaluates a population, keeps survivors and tests five distinct mutations per generation', async () => {
    const result = await evolveTeams({
      seed: 7,
      populationSize: 8,
      generations: 2,
      survivors: 3,
      minDistinctMutations: 5,
      initial: [offense, balance],
      pools,
      evaluate,
    });

    expect(result.generations).toHaveLength(2);
    expect(result.generations[0]!.evaluated).toHaveLength(8);
    expect(result.generations[0]!.survivors).toHaveLength(3);
    expect(new Set(result.generations[0]!.mutations.map(mutation => mutation.kind)).size).toBeGreaterThanOrEqual(5);
    expect(result.generations[1]!.evaluated).toHaveLength(8);
    expect(result.champion.score).toBe(Math.max(...result.generations[1]!.evaluated.map(entry => entry.score)));
    expect(result.archive.length).toBeGreaterThanOrEqual(3);
  }, 120_000);

  it('is deterministic for the same seed and evaluator', async () => {
    const options = {
      seed: 11,
      populationSize: 6,
      generations: 2,
      survivors: 2,
      minDistinctMutations: 3,
      initial: [offense],
      pools,
      evaluate,
    };
    const a = await evolveTeams(options);
    const b = await evolveTeams(options);

    expect(b.champion.candidate.hash).toBe(a.champion.candidate.hash);
    expect(b.generations.map(generation => generation.survivors.map(entry => entry.candidate.hash))).toEqual(
      a.generations.map(generation => generation.survivors.map(entry => entry.candidate.hash)),
    );
  }, 120_000);
});
