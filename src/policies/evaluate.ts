import Showdown from 'pokemon-showdown';
import { Prng } from '../engine/prng.js';
import type { FieldObservation, LegalAction, Observation, ObservedPokemon, PlayerId } from '../engine/types.js';
import { boostMultiplier, estimateMoveDamage, estimateProfileDamage, estimateStat, typeMultiplier, typesOf } from './damage.js';

const { Dex } = Showdown;

/**
 * Weights of the positional evaluator. Every term is in the same score space,
 * so a policy is just a named weight vector over the same features.
 */
export interface EvaluatorWeights {
  /** Per percentage point of expected damage. */
  damage: number;
  /** Per unit of KO probability (0..1). */
  ko: number;
  /** Speed advantage, -1..1. */
  speed: number;
  /** Per priority bracket when the move likely KOs. */
  priority: number;
  hazardSet: number;
  hazardClear: number;
  status: number;
  setup: number;
  heal: number;
  protect: number;
  /** Per 100% of incoming damage on the chosen line. */
  switchRisk: number;
  /** Per 100% of expected damage dealt by the switched-in Pokemon. */
  switchMatchup: number;
  /** Per 100% HP difference between the bench mon and the active mon. */
  preserve: number;
  teraCost: number;
}

/** Pure damage racing: highest expected damage, then highest KO chance. */
export const GREEDY_WEIGHTS: EvaluatorWeights = {
  damage: 1,
  ko: 100,
  speed: 0,
  priority: 0,
  hazardSet: 0,
  hazardClear: 0,
  status: 0,
  setup: 0,
  heal: 0,
  protect: 0,
  switchRisk: 0,
  switchMatchup: 0,
  preserve: 0,
  teraCost: 0,
};

/** First-pass competitive heuristic: offense plus defensive positioning. */
export const POSITIONAL_WEIGHTS: EvaluatorWeights = {
  damage: 1,
  ko: 80,
  speed: 12,
  priority: 10,
  hazardSet: 22,
  hazardClear: 14,
  status: 14,
  setup: 12,
  heal: 16,
  protect: 5,
  switchRisk: 0.9,
  switchMatchup: 0.8,
  preserve: 20,
  teraCost: 4,
};

export interface ActionScore {
  action: LegalAction;
  score: number;
  damagePercent: number;
  koProb: number;
  /** Heuristic upside of the action, 0..100. */
  strategicValue: number;
  /** Heuristic downside/risk of the action, 0..100. */
  risk: number;
}

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));

function opponentSide(player: PlayerId): PlayerId {
  return player === 'p1' ? 'p2' : 'p1';
}

const ZERO_ESTIMATE = { percent: 0, maxPercent: 0, minPercent: 0, koProb: 0, typeMultiplier: 0 };

/** Best known move from `attacker` into `defender`; assumes STAB if nothing is revealed. */
function bestDamage(attacker: ObservedPokemon, defender: ObservedPokemon | undefined, field: FieldObservation) {
  if (!defender) return ZERO_ESTIMATE;
  const moves = attacker.moves ?? attacker.revealedMoves;
  let best = ZERO_ESTIMATE;
  for (const moveId of moves) {
    const estimate = estimateMoveDamage({ attacker, defender, moveId, field });
    if (estimate.percent > best.percent) best = estimate;
  }
  return best;
}

/** Damage the opponent could deal to `defender`, from revealed moves or assumed STAB. */
function assumedThreat(opponent: ObservedPokemon | undefined, defender: ObservedPokemon, field: FieldObservation) {
  if (!opponent) return ZERO_ESTIMATE;
  let best = ZERO_ESTIMATE;
  for (const moveId of opponent.revealedMoves) {
    const estimate = estimateMoveDamage({ attacker: opponent, defender, moveId, field });
    if (estimate.percent > best.percent) best = estimate;
  }
  if (opponent.revealedMoves.length > 0) return best;

  const species = Dex.species.get(opponent.species);
  const category = species.baseStats.atk >= species.baseStats.spa ? 'Physical' : 'Special';
  for (const type of species.types) {
    const estimate = estimateProfileDamage({
      attacker: opponent,
      defender,
      field,
      profile: { type, basePower: 80, category, accuracy: 100 },
    });
    if (estimate.percent > best.percent) best = estimate;
  }
  return best;
}

function speedAdvantage(attacker: ObservedPokemon, defender: ObservedPokemon | undefined): number {
  if (!defender) return 0;
  let mine = estimateStat(attacker, 'spe', true) * boostMultiplier(attacker.boosts.spe ?? 0);
  let theirs = estimateStat(defender, 'spe', true) * boostMultiplier(defender.boosts.spe ?? 0);
  if (attacker.status === 'par') mine *= 0.5;
  if (defender.status === 'par') theirs *= 0.5;
  return clamp((mine - theirs) / Math.max(mine, theirs, 1), -1, 1);
}

function entryHazardPercent(mon: ObservedPokemon, sideConditions: string[]): number {
  const ids = sideConditions.map(condition => Dex.toID(condition));
  let total = 0;
  if (ids.includes('stealthrock')) total += (typeMultiplier('Rock', typesOf(mon)) * 100) / 4;
  const grounded = !typesOf(mon).includes('Flying');
  if (grounded && ids.includes('spikes')) total += 12.5;
  if (grounded && ids.includes('toxicspikes')) total += 6;
  if (grounded && ids.includes('stickyweb')) total += 6;
  return total;
}

function zeroScore(action: LegalAction): ActionScore {
  return { action, score: 0, damagePercent: 0, koProb: 0, strategicValue: 0, risk: 0 };
}

/**
 * Score every legal action from one observation.
 *
 * The same feature extraction backs every policy; only the weight vector
 * changes, so experiments can attribute a result to one weight or one model.
 */
export function evaluateActions(
  observation: Observation,
  actions: LegalAction[],
  weights: EvaluatorWeights,
): ActionScore[] {
  const field = observation.field;
  const selfActive = observation.self.active[0];
  const opponentActive = observation.opponent.active[0];
  const mySide = observation.player;
  const enemySide = opponentSide(mySide);

  const evaluateMove = (action: LegalAction): ActionScore => {
    const move = Dex.moves.get(action.moveId ?? '');
    if (!selfActive || !move.exists) return zeroScore(action);

    const damage = opponentActive
      ? estimateMoveDamage({ attacker: selfActive, defender: opponentActive, moveId: move.id, field, tera: action.tera })
      : ZERO_ESTIMATE;
    const incoming = assumedThreat(opponentActive, selfActive, field);
    const risk = clamp(incoming.percent, 0, 100);

    let value = weights.damage * Math.min(damage.percent, 100) + weights.ko * damage.koProb;
    value += weights.speed * speedAdvantage(selfActive, opponentActive);
    if (move.priority > 0 && damage.koProb > 0.4) value += weights.priority * move.priority;

    if (move.sideCondition) {
      const already = field.sides[enemySide].some(condition => Dex.toID(condition) === Dex.toID(move.sideCondition!));
      value += weights.hazardSet * (already ? 0.15 : 1);
    }
    if (['defog', 'rapidspin', 'mortalspin', 'tidyup', 'courtchange'].includes(move.id)) {
      if (field.sides[mySide].length > 0) value += weights.hazardClear;
      if (move.id === 'defog' && field.sides[enemySide].length > 0) value += weights.hazardClear * 0.6;
    }
    if (move.status) value += weights.status * (opponentActive && opponentActive.status === '' ? 1 : 0.1);
    if (move.boosts && move.target === 'self') {
      const gained = Object.values(move.boosts as Record<string, number>).reduce((sum, boost) => sum + (boost ?? 0), 0);
      const safety = Math.max(0, 1 - incoming.koProb);
      value += weights.setup * Math.min(gained, 3) * safety * (selfActive.hpPercent > 50 ? 1 : 0.3);
    }
    if (move.heal || move.drain) {
      const fraction = (move.heal ?? move.drain)!;
      const healRatio = fraction[0] / fraction[1];
      value += weights.heal * ((100 - selfActive.hpPercent) / 100) * healRatio * (move.heal ? 1 : 0.5);
    }
    if (move.stallingMove || ['protect', 'detect', 'banefulbunker', 'silktrap', 'spikyshield', 'kingsshield', 'obstruct'].includes(move.id)) {
      const pressure = field.sides[enemySide].length > 0 || selfActive.status !== '' ? 1 : 0.5;
      value += weights.protect * pressure * (incoming.percent > 25 ? 0.6 : 1);
    }
    if (move.selfSwitch && incoming.koProb > 0.4) value += weights.preserve * incoming.koProb * 0.5;
    if (action.tera) value -= weights.teraCost;

    const score = value - weights.switchRisk * (risk / 100) * 20;
    return {
      action,
      score,
      damagePercent: damage.percent,
      koProb: damage.koProb,
      strategicValue: clamp(value, 0, 100),
      risk,
    };
  };

  const evaluateSwitch = (action: LegalAction): ActionScore => {
    const target = observation.self.roster[(action.targetIndex ?? 1) - 1];
    if (!target) return zeroScore(action);
    const incoming = assumedThreat(opponentActive, target, field);
    const offense = bestDamage(target, opponentActive, field);
    const activeHp = selfActive?.hpPercent ?? 100;
    const preserve = (target.hpPercent - activeHp) / 100;
    const hazards = entryHazardPercent(target, field.sides[mySide]);

    const value =
      weights.switchMatchup * (offense.percent / 100) -
      weights.switchRisk * ((incoming.percent + hazards) / 100) +
      weights.preserve * preserve;

    return {
      action,
      score: value,
      damagePercent: offense.percent,
      koProb: offense.koProb,
      strategicValue: clamp(offense.percent, 0, 100),
      risk: clamp(incoming.percent, 0, 100),
    };
  };

  const evaluateTeam = (action: LegalAction): ActionScore => {
    const candidate = observation.self.roster[(action.targetIndex ?? 1) - 1] ?? selfActive;
    const opponents = observation.opponent.revealed;
    if (!candidate || opponents.length === 0) return zeroScore(action);

    let offense = 0;
    let defense = 0;
    for (const opponent of opponents) {
      offense += bestDamage(candidate, opponent, field).percent;
      defense += assumedThreat(opponent, candidate, field).percent;
    }
    offense /= opponents.length;
    defense /= opponents.length;
    const value = weights.switchMatchup * (offense / 100) - weights.switchRisk * (defense / 100);

    return {
      action,
      score: value,
      damagePercent: offense,
      koProb: 0,
      strategicValue: clamp(offense, 0, 100),
      risk: clamp(defense, 0, 100),
    };
  };

  return actions.map(action => {
    if (action.kind === 'wait' || action.kind === 'pass') return zeroScore(action);
    if (action.kind === 'team') return evaluateTeam(action);
    if (action.kind === 'switch') return evaluateSwitch(action);
    return evaluateMove(action);
  });
}

/** Highest score wins; exact ties are broken by the policy's seeded PRNG. */
export function chooseBest(scores: ActionScore[], rng: Prng): LegalAction {
  if (scores.length === 0) throw new Error('chooseBest needs at least one action');
  const best = Math.max(...scores.map(score => score.score));
  const tied = scores.filter(score => Math.abs(score.score - best) < 1e-9).map(score => score.action);
  return rng.pick(tied);
}
