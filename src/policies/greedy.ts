import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy, PolicyFactory } from '../engine/types.js';
import { chooseBest, evaluateActions, GREEDY_WEIGHTS } from './evaluate.js';

/** Races damage: always takes the highest expected damage / KO chance line. */
export class GreedyDamagePolicy implements Policy {
  readonly id = 'greedy-damage';
  readonly version = '1.2.0';

  constructor(private readonly rng: Prng) {}

  choose(observation: Observation, legalActions: LegalAction[]): LegalAction {
    return chooseBest(evaluateActions(observation, legalActions, GREEDY_WEIGHTS), this.rng);
  }
}

export const greedyDamage: PolicyFactory = {
  id: 'greedy-damage',
  version: '1.2.0',
  create(seed: number): Policy {
    return new GreedyDamagePolicy(new Prng(seed));
  },
};
