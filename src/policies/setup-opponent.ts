import type { LegalAction, Observation, Policy, PolicyFactory } from '../engine/types.js';
import { positionalHeuristic } from './positional.js';
import { hasSetupHeadroom } from './search.js';

/** Setup is only greedy-clicked above this HP threshold; below it, play normally. */
export const SETUP_OPPONENT_MIN_HP_PERCENT = 40;

/**
 * Greedy setup opponent for the 9D.1 evaluation harness: on a healthy move
 * request it clicks its first legal setup move whose primary boosts are
 * still below +2 (Calm Mind, Swords Dance, Dragon Dance, ...); otherwise it
 * delegates every decision to the fallback policy (positional by default).
 *
 * This is a deterministic harness opponent, not a pilot candidate: it exists
 * to reproduce the night-audit failure mode (free setup turns swept the
 * incumbent) on demand instead of relying on a uniform-random opponent
 * clicking Calm Mind by chance. It never switches or Terastallizes unless
 * the fallback policy does.
 */
export class SetupOpponentPolicy implements Policy {
  readonly id = 'setup-greedy';
  readonly version = '1.0.0';

  /** Decisions where this policy itself chose the setup move. */
  setupDecisions = 0;

  constructor(private readonly fallback: Policy) {}

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (observation.requestType === 'move') {
      const active = observation.self.active[0];
      if (active && !active.fainted && active.hpPercent > SETUP_OPPONENT_MIN_HP_PERCENT) {
        const setup = legalActions.find(
          action =>
            action.kind === 'move' &&
            !action.tera &&
            action.moveId !== undefined &&
            hasSetupHeadroom(action.moveId, active.boosts),
        );
        if (setup) {
          this.setupDecisions++;
          return setup;
        }
      }
    }
    return this.fallback.choose(observation, legalActions);
  }
}

export const setupGreedy: PolicyFactory = {
  id: 'setup-greedy',
  version: '1.0.0',
  create(seed: number): Policy {
    return new SetupOpponentPolicy(positionalHeuristic.create(seed));
  },
};
