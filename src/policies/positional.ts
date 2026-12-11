import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy, PolicyFactory } from '../engine/types.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS, type EvaluatorWeights } from './evaluate.js';

/** Weighted positional heuristic: offense, speed, hazards, status, setup and switch risk. */
export class PositionalPolicy implements Policy {
  readonly id = 'positional-heuristic';
  readonly version = '1.1.0';

  constructor(
    private readonly rng: Prng,
    private readonly weights: EvaluatorWeights = POSITIONAL_WEIGHTS,
  ) {}

  choose(observation: Observation, legalActions: LegalAction[]): LegalAction {
    return chooseBest(evaluateActions(observation, legalActions, this.weights), this.rng);
  }
}

export const positionalHeuristic: PolicyFactory = {
  id: 'positional-heuristic',
  version: '1.1.0',
  create(seed: number): Policy {
    return new PositionalPolicy(new Prng(seed));
  },
};
