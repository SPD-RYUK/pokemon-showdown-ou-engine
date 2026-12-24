import type { Policy, PolicyFactory } from '../engine/types.js';
import { greedyDamage } from './greedy.js';
import { pplxDecider, pplxDeciderFlash } from './pplx.js';
import { positionalHeuristic } from './positional.js';
import { randomLegal } from './random-legal.js';
import { searchOneTurn, simulatorSearch } from './search.js';

/** Every registered pilot, keyed by stable policy id. */
export const POLICY_FACTORIES: Record<string, PolicyFactory> = {
  [randomLegal.id]: randomLegal,
  [greedyDamage.id]: greedyDamage,
  [positionalHeuristic.id]: positionalHeuristic,
  [searchOneTurn.id]: searchOneTurn,
  [simulatorSearch.id]: simulatorSearch,
  [pplxDecider.id]: pplxDecider,
  [pplxDeciderFlash.id]: pplxDeciderFlash,
};

export function createPolicy(id: string, seed: number): Policy {
  const factory = POLICY_FACTORIES[id];
  if (!factory) {
    throw new Error(`Unknown policy "${id}". Known: ${Object.keys(POLICY_FACTORIES).join(', ')}`);
  }
  return factory.create(seed);
}

export function policyVersion(id: string): string {
  const factory = POLICY_FACTORIES[id];
  if (!factory) throw new Error(`Unknown policy "${id}"`);
  return factory.version;
}

export { greedyDamage, positionalHeuristic, randomLegal, searchOneTurn, simulatorSearch, pplxDecider, pplxDeciderFlash };
