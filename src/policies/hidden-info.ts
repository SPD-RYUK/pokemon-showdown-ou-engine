import { Prng } from '../engine/prng.js';
import type { ObservedPokemon } from '../engine/types.js';
import { estimateStat } from './damage.js';

export type ItemDistribution = Record<string, number>;

export const CHOICE_SCARF = 'Choice Scarf';
export const HEAVY_DUTY_BOOTS = 'Heavy-Duty Boots';

function normalize(distribution: ItemDistribution): ItemDistribution {
  const total = Object.values(distribution).reduce((sum, value) => sum + Math.max(0, value), 0);
  if (total <= 0) throw new Error('Item distribution has no mass');
  return Object.fromEntries(Object.entries(distribution).map(([item, value]) => [item, Math.max(0, value) / total]));
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export interface SpeedEvidence {
  kind: 'speed';
  /** True when the opponent moved before us this turn. */
  movedFirst: boolean;
  /** Our effective speed for the comparison. */
  ourSpeed: number;
  opponent: ObservedPokemon;
}

export interface HazardEvidence {
  kind: 'hazard';
  hazard: 'stealthrock' | 'spikes';
  /** Observed damage as a percentage of max HP (0 when nothing happened).
   * Beware: 0 is also "no observation", so only pass this when entry is visible. */
  damagePercent: number;
  /** Damage expected without an item. */
  expectedPercent: number;
  grounded: boolean;
}

export type ItemEvidence = SpeedEvidence | HazardEvidence;

function itemSpeedMultiplier(item: string): number {
  return item === CHOICE_SCARF ? 1.5 : 1;
}

function itemHazardMultiplier(item: string): number {
  return item === HEAVY_DUTY_BOOTS ? 0 : 1;
}

/** How likely this evidence is if the opponent held `item`. */
export function likelihood(evidence: ItemEvidence, item: string): number {
  if (evidence.kind === 'speed') {
    const speed = estimateStat(evidence.opponent, 'spe', true) * itemSpeedMultiplier(item);
    const chanceToMoveFirst = sigmoid((speed - evidence.ourSpeed) / 20);
    const probability = evidence.movedFirst ? chanceToMoveFirst : 1 - chanceToMoveFirst;
    return Math.max(0.01, Math.min(0.99, probability));
  }

  if (!evidence.grounded) return 1;
  const expected = evidence.expectedPercent * itemHazardMultiplier(item);
  const sigma = Math.max(2, evidence.expectedPercent * 0.1);
  return Math.exp(-((evidence.damagePercent - expected) ** 2) / (2 * sigma * sigma));
}

/** Bayes update over items from observable evidence only. */
export function updateItemBelief(prior: ItemDistribution, evidence: ItemEvidence[]): ItemDistribution {
  const posterior: ItemDistribution = {};
  let total = 0;
  for (const [item, probability] of Object.entries(prior)) {
    const weight = evidence.reduce((product, itemEvidence) => product * likelihood(itemEvidence, item), probability);
    posterior[item] = weight;
    total += weight;
  }
  return total <= 0 ? normalize(prior) : normalize(posterior);
}

export interface HiddenWorld {
  opponentItem: string;
  probability: number;
}

/** One opponent's item belief. It never receives the actual hidden item. */
export class OpponentBelief {
  private distribution: ItemDistribution;

  constructor(readonly species: string, prior: ItemDistribution) {
    this.distribution = normalize(prior);
  }

  observe(evidence: ItemEvidence): void {
    this.distribution = updateItemBelief(this.distribution, [evidence]);
  }

  posterior(): ItemDistribution {
    return { ...this.distribution };
  }

  /** Sample `count` worlds (with replacement) from the posterior. */
  sampleWorlds(count: number, rng: Prng): HiddenWorld[] {
    const entries = Object.entries(this.distribution).filter(([, probability]) => probability > 0);
    const worlds: HiddenWorld[] = [];
    for (let i = 0; i < count; i++) {
      let roll = rng.float();
      let item = entries[entries.length - 1]![0];
      for (const [candidate, probability] of entries) {
        roll -= probability;
        if (roll <= 0) {
          item = candidate;
          break;
        }
      }
      worlds.push({ opponentItem: item, probability: this.distribution[item] ?? 0 });
    }
    return worlds;
  }
}
