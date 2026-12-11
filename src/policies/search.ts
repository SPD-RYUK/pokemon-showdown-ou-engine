import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, ObservedPokemon, Policy, PolicyFactory } from '../engine/types.js';
import { estimateStat } from './damage.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS, type ActionScore, type EvaluatorWeights } from './evaluate.js';
import {
  CHOICE_SCARF,
  HEAVY_DUTY_BOOTS,
  OpponentBelief,
  type HiddenWorld,
  type ItemDistribution,
} from './hidden-info.js';

export const DEFAULT_ITEM_PRIOR: ItemDistribution = {
  [HEAVY_DUTY_BOOTS]: 0.35,
  [CHOICE_SCARF]: 0.1,
  Leftovers: 0.3,
  'Assault Vest': 0.1,
  'Life Orb': 0.15,
};

/** Apply one hypothesized item to an observed opponent without touching reality. */
function withItem(mon: ObservedPokemon, item: string): ObservedPokemon {
  const stats: Record<string, number> = { ...(mon.stats ?? {}) };
  stats.spe = estimateStat(mon, 'spe', true) * (item === CHOICE_SCARF ? 1.5 : 1);
  if (item === 'Choice Band') stats.atk = estimateStat(mon, 'atk', true) * 1.5;
  if (item === 'Choice Specs') stats.spa = estimateStat(mon, 'spa', true) * 1.5;
  if (item === 'Life Orb') {
    stats.atk = estimateStat(mon, 'atk', true) * 1.3;
    stats.spa = estimateStat(mon, 'spa', true) * 1.3;
  }
  if (item === 'Assault Vest') stats.spd = estimateStat(mon, 'spd', true) * 1.5;
  return { ...mon, stats };
}

/**
 * Sample opponent worlds consistent with what the player has observed.
 * The actual hidden item is never an input.
 */
export function searchWorlds(
  observation: Observation,
  rng: Prng,
  samples: number,
  prior: ItemDistribution = DEFAULT_ITEM_PRIOR,
): HiddenWorld[] {
  const opponent = observation.opponent.active[0];
  if (!opponent) return [{ opponentItem: 'unknown', probability: 1 }];
  const belief = new OpponentBelief(
    opponent.species,
    opponent.revealedItem ? { [opponent.revealedItem]: 1 } : prior,
  );
  return belief.sampleWorlds(samples, rng);
}

/**
 * One-turn lookahead over sampled opponent sets.
 *
 * Every candidate action is scored in every sampled world with the positional
 * evaluator, then the probability-weighted aggregate picks once.
 */
export class OneTurnSearchPolicy implements Policy {
  readonly id = 'search-oneturn';
  readonly version = '1.1.0';

  constructor(
    private readonly rng: Prng,
    private readonly samples = 8,
    private readonly weights: EvaluatorWeights = POSITIONAL_WEIGHTS,
    private readonly prior: ItemDistribution = DEFAULT_ITEM_PRIOR,
  ) {}

  choose(observation: Observation, legalActions: LegalAction[]): LegalAction {
    const opponent = observation.opponent.active[0];
    if (!opponent) {
      return chooseBest(evaluateActions(observation, legalActions, this.weights), this.rng);
    }

    const worlds = searchWorlds(observation, this.rng, this.samples, this.prior);
    const totals = new Map<string, number>();
    for (const world of worlds) {
      const modified: Observation = {
        ...observation,
        opponent: { ...observation.opponent, active: [withItem(opponent, world.opponentItem)] },
      };
      for (const score of evaluateActions(modified, legalActions, this.weights)) {
        totals.set(score.action.id, (totals.get(score.action.id) ?? 0) + score.score * world.probability);
      }
    }

    const aggregate: ActionScore[] = legalActions.map(action => ({
      action,
      score: totals.get(action.id) ?? 0,
      damagePercent: 0,
      koProb: 0,
      strategicValue: 0,
      risk: 0,
    }));
    return chooseBest(aggregate, this.rng);
  }
}

export const searchOneTurn: PolicyFactory = {
  id: 'search-oneturn',
  version: '1.1.0',
  create(seed: number): Policy {
    return new OneTurnSearchPolicy(new Prng(seed));
  },
};
