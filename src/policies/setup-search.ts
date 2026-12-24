import { Prng } from '../engine/prng.js';
import type { Policy, PolicyFactory } from '../engine/types.js';
import {
  SETUP_BOOST_WEIGHT,
  SimulatorSearchPolicy,
  type SimulatorSearchOptions,
} from './search.js';

/**
 * 9D.1 setup-aware simulator-search challenger (opt-in; not registered in
 * `POLICY_FACTORIES` and never the default pilot).
 *
 * Night audit (`data/runs/night-audit.md`): one-turn worst-case search never
 * modelled the opponent's Calm Mind when two damaging replies existed, and
 * priced boosts at 3/level, so Hazes/Protects/switches looked safe while
 * boosts compounded to a sweep. This challenger changes exactly two things
 * in the inherited search, nothing else:
 *
 * 1. Replies (`setupAware`): the opponent's setup move is always a plausible
 *    response while its primary boosts are below +2 — up to 4 bounded
 *    responses per candidate/world instead of 3.
 * 2. Leaf (`boostWeight = SETUP_BOOST_WEIGHT = 12`): an active boost level is
 *    priced at 12 HP-points instead of 3, a linear proxy for damage/bulk
 *    compounding over later turns. Still one-turn; no multi-turn rollout.
 *
 * Everything upstream (sampled worlds, common random numbers, worst-reply
 * aggregation, positional fallback/tie-breaks) and the frozen incumbent
 * (`simulator-search@1.0.0`, default options) are unchanged. `lastSource`
 * stays `'simulator-search'`; identity is carried by id/version.
 */
export const SETUP_SEARCH_POLICY_ID = 'setup-simulator-search';
export const SETUP_SEARCH_VERSION = '1.0.0';

export class SetupAwareSimulatorSearchPolicy extends SimulatorSearchPolicy {
  override readonly id = SETUP_SEARCH_POLICY_ID;
  override readonly version = SETUP_SEARCH_VERSION;

  constructor(rng: Prng, options: SimulatorSearchOptions = {}) {
    super(rng, {
      ...options,
      setupAware: true,
      boostWeight: options.boostWeight ?? SETUP_BOOST_WEIGHT,
    });
  }
}

export const setupSimulatorSearch: PolicyFactory = {
  id: SETUP_SEARCH_POLICY_ID,
  version: SETUP_SEARCH_VERSION,
  create(seed: number): Policy {
    return new SetupAwareSimulatorSearchPolicy(new Prng(seed));
  },
};
