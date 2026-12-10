import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy, PolicyFactory } from '../engine/types.js';

/** Uniformly random over the legal action list, from a seeded PRNG. */
export class RandomLegalPolicy implements Policy {
  readonly id = 'random-legal';
  readonly version = '1.0.0';

  constructor(private readonly rng: Prng) {}

  choose(_observation: Observation, legalActions: LegalAction[]): LegalAction {
    return this.rng.pick(legalActions);
  }
}

export const randomLegal: PolicyFactory = {
  id: 'random-legal',
  version: '1.0.0',
  create(seed: number): Policy {
    return new RandomLegalPolicy(new Prng(seed));
  },
};
