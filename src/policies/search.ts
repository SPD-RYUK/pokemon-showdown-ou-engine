import Showdown from 'pokemon-showdown';
import { enumerateActions } from '../engine/actions.js';
import { deriveBattleSeed, Prng } from '../engine/prng.js';
import type {
  ChoiceRequest,
  LegalAction,
  Observation,
  ObservedPokemon,
  Policy,
  PolicyFactory,
} from '../engine/types.js';
import { estimateMoveDamage, estimateStat } from './damage.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS, type ActionScore, type EvaluatorWeights } from './evaluate.js';
import {
  CHOICE_SCARF,
  HEAVY_DUTY_BOOTS,
  OpponentBelief,
  type HiddenWorld,
  type ItemDistribution,
} from './hidden-info.js';
import { buildSearchPosition, searchChoice } from './search-position.js';
import { sampleOpponentTeams } from './search-sets.js';
import searchPriorData from '../../data/metagame/2026-09-10/search-prior.json' with { type: 'json' };

const { Battle: ShowdownBattle, Dex } = Showdown;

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
  readonly version = '1.2.0';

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
  version: '1.2.0',
  create(seed: number): Policy {
    return new OneTurnSearchPolicy(new Prng(seed));
  },
};

// ---------------------------------------------------------------------------
// Simulator search: advance candidate and opponent actions through a real
// Showdown Battle reconstructed from the observation and sampled worlds.
//
// Contracts (supplied by the position and belief workers):
// - `buildSearchPosition(obs, opponentSets, seed)` returns a Showdown Battle
//   ready at a move request, with the pilot always in the p1 seat.
// - `searchChoice(obs, action)` returns the p1-seat choice string for an
//   action inside that battle.
// - `sampleOpponentTeams(obs, rng, samples, prior)` returns complete sampled
//   opponent teams. It is called once per decision with this policy's RNG, so
//   every candidate action is evaluated in the same sampled worlds.
//
// Approximation, stated explicitly: this is a one-turn search, not a full
// game solve. Reconstructed positions cannot carry every volatile, choice
// lock, screen duration or trick-room state from the real battle; opponent
// sets come from the dated species prior below rather than the hidden truth;
// opponent responses are restricted to a bounded plausible set (the best two
// damaging or utility moves against the candidate's resulting active, plus a
// revealed bench counter-switch when it meaningfully reduces damage taken)
// and scored at their worst inside that set; each world uses one shared
// simulator seed across actions (common random numbers); replacements after
// a faint are not advanced. Invalid transitions are detected and excluded -
// never credited - and a candidate with no valid branch in a usable world
// cannot be chosen while a valid alternative exists.
// ---------------------------------------------------------------------------

/** Provenance hash of the dated prior file used for sampled opponent sets. */
export const SIMULATOR_SEARCH_PRIOR_SHA256: string =
  (searchPriorData as { sourceSha256?: string }).sourceSha256 ?? '';

/** The `species` field of the compact dated prior (2026-09-10 metagame freeze). */
export const SIMULATOR_SEARCH_PRIOR = (searchPriorData as { species: unknown }).species as Parameters<
  typeof sampleOpponentTeams
>[3];

/** Battle type returned by the position worker's builder. */
export type SearchBattle = ReturnType<typeof buildSearchPosition>;
export type SampledOpponentTeams = ReturnType<typeof sampleOpponentTeams>;
export type SearchBattleSeed = Parameters<typeof buildSearchPosition>[2];

/**
 * Source of the most recent decision, for deadline/telemetry classification.
 * `'value-search'` is set only by the value-search subclass layered on this
 * policy (see `src/policies/value-search.ts`); the default policy never sets it.
 */
export type SimulatorSearchSource = 'simulator-search' | 'value-search' | 'heuristic' | 'fallback' | 'only-legal';

/** Context handed to an injected leaf scorer for one resolved branch. */
export interface SearchLeafContext {
  branchLines?: readonly string[];
  /** The player-visible observation at the root of the search. */
  observation: Observation;
  /** The candidate action being scored. */
  action: LegalAction;
  /** The plausible opponent response choice string used in this branch. */
  opponentChoice: string;
  worldIndex: number;
  worldSeed: readonly number[];
}

/**
 * Optional leaf scorer hook: scores one resolved branch battle (pilot in the
 * p1 seat) in place of the default positional `scoreBattle`. The value must
 * be finite; a throw or a non-finite return invalidates the branch instead of
 * crediting it. Scores remain aggregated exactly as before (worst plausible
 * response per world, mean across usable worlds).
 */
export type SearchLeafScorer = (battle: SearchBattle, context: SearchLeafContext) => number;

export interface SimulatorSearchOptions {
  /** Sampled worlds per decision (default 2, clamped to 1..4). */
  samples?: number;
  sampleOpponentTeams?: typeof sampleOpponentTeams;
  buildSearchPosition?: typeof buildSearchPosition;
  searchChoice?: typeof searchChoice;
  prior?: Parameters<typeof sampleOpponentTeams>[3];
  /** Optional leaf scorer replacing the default positional leaf score. */
  leafScorer?: SearchLeafScorer;
  /**
   * Opt-in setup-aware replies (default false; the frozen incumbent never
   * sets it): always model the opponent's best setup move as a plausible
   * reply, even when two damaging replies exist. See `SETUP_PRIMARY_BOOSTS`.
   */
  setupAware?: boolean;
  /**
   * Leaf weight per active boost level (default 3, or `SETUP_BOOST_WEIGHT`
   * when `setupAware` is set). Must be finite and >= 0.
   */
  boostWeight?: number;
}

/** Incumbent leaf price per active boost level, unchanged for default search. */
export const DEFAULT_BOOST_WEIGHT = 3;

/**
 * Challenger leaf price per active boost level: a setup level compounds on
 * every later turn (damage and bulk multipliers), so the 9D.1 challenger
 * prices it at ~4x the incumbent weight while remaining far below a faint (50).
 */
export const SETUP_BOOST_WEIGHT = 12;

/**
 * Primary (offensive/speed) boosts granted by each setup move. A setup reply
 * is only modelled while some primary boost is below +2 (`hasSetupHeadroom`):
 * past that the opponent is better off attacking with what it built.
 */
export const SETUP_PRIMARY_BOOSTS: Readonly<Record<string, readonly string[]>> = {
  calmmind: ['spa'],
  swordsdance: ['atk'],
  nastyplot: ['spa'],
  dragondance: ['atk', 'spe'],
  quiverdance: ['spa', 'spe'],
  bulkup: ['atk'],
  coil: ['atk', 'spe'],
  shellsmash: ['atk', 'spa', 'spe'],
  workup: ['atk', 'spa'],
  tailglow: ['spa', 'spe'],
  victorydance: ['atk', 'spe'],
};

/** Move ids that are pure setup (no immediate damage) for the challenger/opponents. */
export const SETUP_MOVE_IDS: ReadonlySet<string> = new Set(Object.keys(SETUP_PRIMARY_BOOSTS));

/** True when `moveId` is a setup move whose primary boosts are still below +2. */
export function hasSetupHeadroom(moveId: string, boosts: Record<string, number>): boolean {
  const primary = SETUP_PRIMARY_BOOSTS[moveId.toLowerCase().replace(/[^a-z0-9]/g, '')];
  if (!primary) return false;
  return primary.some(stat => (boosts[stat] ?? 0) < 2);
}

export interface SearchBranchTrace {
  world: number;
  worldSeed: readonly number[];
  actionId: string;
  opponentChoice: string;
  valid: boolean;
  error?: string;
  score: number | null;
  /** Score returned by an injected leaf scorer, when one was used. */
  leafScore?: number;
  selfHpTotalPercent: number;
  oppHpTotalPercent: number;
  selfFaintedDelta: number;
  oppFaintedDelta: number;
  logLines: string[];
}

export interface SearchActionTrace {
  action: LegalAction;
  /** Mean over usable worlds of the worst plausible response score; null when invalid. */
  score: number | null;
  validBranches: number;
  totalBranches: number;
}

export interface SearchWorldTrace {
  index: number;
  seed: SearchBattleSeed;
}

export interface SearchTrace {
  chosen: LegalAction;
  source: SimulatorSearchSource;
  /** Why the positional evaluator decided instead, when it did. */
  fallbackReason: string | null;
  worlds: SearchWorldTrace[];
  actions: SearchActionTrace[];
  branches: SearchBranchTrace[];
}

const MAX_RESPONSES = 3;
/** Setup-aware challengers may add the setup reply on top of the incumbent set. */
const MAX_SETUP_RESPONSES = 4;
const WIN_SCORE = 5000;
const FAINT_VALUE = 50;
const HAZARD_VALUES: Record<string, number> = {
  stealthrock: 8,
  spikes: 6,
  toxicspikes: 5,
  stickyweb: 5,
};
const UTILITY_MOVE_IDS = new Set([
  'toxic',
  'willowisp',
  'thunderwave',
  'stealthrock',
  'spikes',
  'toxicspikes',
  'stickyweb',
  'defog',
  'rapidspin',
  'mortalspin',
  'swordsdance',
  'dragondance',
  'nastyplot',
  'calmmind',
  'bulkup',
  'quiverdance',
  'shellsmash',
  'curse',
]);

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');

type SimPokemon = SearchBattle['sides'][number]['pokemon'][number];

function pokemonToObserved(pokemon: SimPokemon, active: boolean): ObservedPokemon {
  const boosts: Record<string, number> = {};
  for (const [stat, value] of Object.entries(pokemon.boosts as Record<string, unknown>)) {
    if (typeof value === 'number') boosts[stat] = value;
  }
  return {
    ident: `search:${pokemon.species.name}`,
    species: pokemon.species.name,
    level: pokemon.level,
    gender: pokemon.gender || '',
    hpPercent: pokemon.maxhp > 0 ? Math.max(0, Math.min(100, (pokemon.hp / pokemon.maxhp) * 100)) : 0,
    hpText: `${pokemon.hp}/${pokemon.maxhp}`,
    status: pokemon.status || '',
    fainted: pokemon.fainted || pokemon.hp <= 0,
    active,
    boosts,
    revealedMoves: [...pokemon.moves],
    moves: [...pokemon.moves],
    terastallized: Boolean(pokemon.terastallized),
    teraType: pokemon.terastallized ?? pokemon.teraType,
    stats: { ...pokemon.storedStats },
  };
}

interface SideStats {
  hpTotalPercent: number;
  fainted: number;
  statused: number;
  hazardValue: number;
  activeBoostValue: number;
}

function sideStats(side: SearchBattle['sides'][number]): SideStats {
  let hpTotalPercent = 0;
  let fainted = 0;
  let statused = 0;
  for (const pokemon of side.pokemon) {
    const percent = pokemon.maxhp > 0 ? Math.max(0, Math.min(100, (pokemon.hp / pokemon.maxhp) * 100)) : 0;
    hpTotalPercent += percent;
    if (pokemon.fainted || pokemon.hp <= 0) fainted++;
    else if (pokemon.status) statused++;
  }
  let hazardValue = 0;
  for (const id of Object.keys(side.sideConditions)) {
    hazardValue += HAZARD_VALUES[id] ?? 0;
  }
  let activeBoostValue = 0;
  const active = side.active[0];
  if (active && !active.fainted) {
    const boosts = active.boosts as Record<string, number>;
    for (const stat of ['atk', 'spa', 'spe']) {
      activeBoostValue += Math.max(0, boosts[stat] ?? 0);
    }
    activeBoostValue -= Math.max(0, -(boosts.def ?? 0)) + Math.max(0, -(boosts.spd ?? 0));
  }
  return { hpTotalPercent, fainted, statused, hazardValue, activeBoostValue };
}

function scoreBattle(
  battle: SearchBattle,
  boostWeight: number = DEFAULT_BOOST_WEIGHT,
): { score: number; self: SideStats; opponent: SideStats } {
  const self = sideStats(battle.sides[0]);
  const opponent = sideStats(battle.sides[1]);
  let score =
    self.hpTotalPercent -
    opponent.hpTotalPercent +
    FAINT_VALUE * (opponent.fainted - self.fainted) +
    6 * (opponent.statused - self.statused) +
    (opponent.hazardValue - self.hazardValue) +
    boostWeight * (self.activeBoostValue - opponent.activeBoostValue);
  if (battle.ended && battle.winner) {
    score += battle.winner === 'p1' ? WIN_SCORE : battle.winner === 'p2' ? -WIN_SCORE : 0;
  }
  return { score, self, opponent };
}

function samePosition(a: SearchBattle, b: SearchBattle): boolean {
  try {
    if (a.turn !== b.turn || a.requestState !== b.requestState) return false;
    const actives = (battle: SearchBattle) =>
      battle.sides.map(side => side.active[0]?.species.id ?? '').join('/');
    return actives(a) === actives(b);
  } catch {
    return false;
  }
}

/**
 * One-turn simulator search over sampled opponent worlds.
 *
 * Worlds and the simulator seed per world are drawn once per decision and
 * shared across every candidate action (common random numbers). Each world
 * is reconstructed once with `buildSearchPosition` and cloned per branch
 * (Showdown JSON serialization/deserialization, deep-copied per clone);
 * when cloning is unavailable the world is rebuilt per branch with the same
 * seed. Branches advance with two seat-scoped `choose` calls; a rejected choice, a
 * thrown simulator error, or a turn that does not resolve marks the branch
 * invalid and it contributes nothing.
 */
export class SimulatorSearchPolicy implements Policy {
  // Widened to `string` so subclasses (value-search) can override id/version.
  readonly id: string = 'simulator-search';
  readonly version: string = '1.0.0';

  /** Source of the most recent decision (see `SimulatorSearchSource`). */
  lastSource: SimulatorSearchSource | null = null;

  private readonly samples: number;
  private readonly sampler: typeof sampleOpponentTeams;
  private readonly builder: typeof buildSearchPosition;
  private readonly choiceFor: typeof searchChoice;
  private readonly prior: Parameters<typeof sampleOpponentTeams>[3];
  private readonly leafScorer: SearchLeafScorer | null;
  private readonly setupAware: boolean;
  private readonly boostWeight: number;

  constructor(
    private readonly rng: Prng,
    options: SimulatorSearchOptions = {},
  ) {
    this.samples = Math.min(4, Math.max(1, Math.floor(options.samples ?? 2)));
    this.sampler = options.sampleOpponentTeams ?? sampleOpponentTeams;
    this.builder = options.buildSearchPosition ?? buildSearchPosition;
    this.choiceFor = options.searchChoice ?? searchChoice;
    this.prior = options.prior ?? SIMULATOR_SEARCH_PRIOR;
    this.leafScorer = options.leafScorer ?? null;
    this.setupAware = options.setupAware ?? false;
    const boostWeight = options.boostWeight ?? (this.setupAware ? SETUP_BOOST_WEIGHT : DEFAULT_BOOST_WEIGHT);
    if (!Number.isFinite(boostWeight) || boostWeight < 0) {
      throw new Error(`boostWeight must be finite and >= 0, got ${String(boostWeight)}`);
    }
    this.boostWeight = boostWeight;
  }

  choose(observation: Observation, legalActions: LegalAction[]): LegalAction {
    return this.explain(observation, legalActions).chosen;
  }

  /** Decide and return the inspectable trace behind the decision. */
  explain(observation: Observation, legalActions: LegalAction[]): SearchTrace {
    if (legalActions.length === 0) throw new Error('SimulatorSearchPolicy needs at least one legal action');
    const positional = evaluateActions(observation, legalActions, POSITIONAL_WEIGHTS);
    const emptyRows = (): SearchActionTrace[] =>
      legalActions.map(action => ({ action, score: null, validBranches: 0, totalBranches: 0 }));

    const fallback = (reason: string, source: SimulatorSearchSource, trace?: Partial<SearchTrace>): SearchTrace => {
      this.lastSource = source;
      return {
        chosen: chooseBest(positional, this.rng),
        source,
        fallbackReason: reason,
        worlds: trace?.worlds ?? [],
        actions: trace?.actions ?? emptyRows(),
        branches: trace?.branches ?? [],
      };
    };

    if (legalActions.length === 1) {
      this.lastSource = 'only-legal';
      return {
        chosen: legalActions[0]!,
        source: 'only-legal',
        fallbackReason: 'only-legal',
        worlds: [],
        actions: emptyRows(),
        branches: [],
      };
    }

    if (observation.requestType !== 'move') return fallback('non-move-request', 'heuristic');
    if (!observation.self.active[0] || !observation.opponent.active[0]) {
      return fallback('missing-active', 'heuristic');
    }

    const sampled = this.sampler(observation, this.rng, this.samples, this.prior);
    if (!sampled || sampled.length === 0) return fallback('no-sampled-worlds', 'fallback');

    const branches: SearchBranchTrace[] = [];
    const worlds: SearchWorldTrace[] = [];
    const perWorldScores = new Map<string, Map<string, number | null>>();
    let usableWorlds = 0;

    sampled.forEach((opponentSets, worldIndex) => {
      const worldSeed = deriveBattleSeed(this.rng.next(), 'simulator-search', worldIndex);
      worlds.push({ index: worldIndex, seed: worldSeed });
      const worldScores = new Map<string, number | null>();
      perWorldScores.set(String(worldIndex), worldScores);

      let base: SearchBattle;
      try {
        base = this.builder(observation, opponentSets, worldSeed);
      } catch {
        return; // Unusable world: recorded in the trace, contributes no branches.
      }
      const baseSelf = sideStats(base.sides[0]);
      const baseOpponent = sideStats(base.sides[1]);

      let template: unknown = null;
      try {
        template = base.toJSON() as unknown;
      } catch {
        template = null;
      }
      const cloneBattle = (): SearchBattle => {
        if (template !== null) {
          try {
            const clone = ShowdownBattle.fromJSON(structuredClone(template) as never) as SearchBattle;
            if (samePosition(clone, base)) return clone;
          } catch {
            // Fall through to a same-seed rebuild.
          }
        }
        return this.builder(observation, opponentSets, worldSeed);
      };

      const responsesByAction = this.opponentResponses(observation, base, legalActions);
      if (!responsesByAction) return; // World cannot produce a move request: unusable.

      let worldHasValid = false;
      for (const action of legalActions) {
        let ourChoice = '';
        try {
          ourChoice = this.choiceFor(observation, action);
        } catch {
          ourChoice = '';
        }
        const responses = responsesByAction.get(action.id) ?? [];
        const effectiveResponses = responses.length > 0 ? responses : [''];
        const validScores: number[] = [];

        for (const opponentChoice of effectiveResponses) {
          const branch: SearchBranchTrace = {
            world: worldIndex,
            worldSeed,
            actionId: action.id,
            opponentChoice,
            valid: false,
            score: null,
            selfHpTotalPercent: 0,
            oppHpTotalPercent: 0,
            selfFaintedDelta: 0,
            oppFaintedDelta: 0,
            logLines: [],
          };
          const invalid = (error: string): void => {
            branch.error = error;
            branches.push(branch);
          };
          if (!ourChoice) {
            invalid('searchChoice failed');
            continue;
          }
          if (!opponentChoice) {
            invalid('no plausible opponent response');
            continue;
          }

          let battle: SearchBattle;
          try {
            battle = cloneBattle();
          } catch (error) {
            invalid(`clone/rebuild failed: ${error instanceof Error ? error.message : String(error)}`);
            continue;
          }
          const turnBefore = battle.turn;
          const logStart = battle.log.length;
          let rejected: string | null = null;
          try {
            const okP1 = battle.choose('p1', ourChoice);
            const errorP1 = battle.sides[0].choice?.error;
            const okP2 = battle.choose('p2', opponentChoice);
            const errorP2 = battle.sides[1].choice?.error;
            if (!okP1 || errorP1) rejected = `p1 choice rejected: ${errorP1 ?? ourChoice}`;
            else if (!okP2 || errorP2) rejected = `p2 choice rejected: ${errorP2 ?? opponentChoice}`;
            // The second accepted choice already commits the turn in Showdown.
          } catch (error) {
            rejected = `simulator threw: ${error instanceof Error ? error.message : String(error)}`;
          }
          branch.logLines = battle.log.slice(logStart).filter(line => line.length > 0);
          if (rejected) {
            invalid(rejected);
            continue;
          }
          const resolved = battle.turn > turnBefore || battle.ended || battle.requestState !== 'move';
          if (!resolved) {
            invalid('turn did not resolve');
            continue;
          }
          const scored = scoreBattle(battle, this.boostWeight);
          let leafScore = scored.score;
          if (this.leafScorer) {
            try {
              const value = this.leafScorer(battle, {
                observation,
                action,
                opponentChoice,
                worldIndex,
                worldSeed,
                branchLines: branch.logLines,
              });
              if (!Number.isFinite(value)) throw new Error(`leaf scorer returned non-finite score ${String(value)}`);
              leafScore = value;
            } catch (error) {
              invalid(`leaf scorer failed: ${error instanceof Error ? error.message : String(error)}`);
              continue;
            }
            branch.leafScore = leafScore;
          }
          branch.valid = true;
          branch.score = leafScore;
          branch.selfHpTotalPercent = scored.self.hpTotalPercent;
          branch.oppHpTotalPercent = scored.opponent.hpTotalPercent;
          branch.selfFaintedDelta = scored.self.fainted - baseSelf.fainted;
          branch.oppFaintedDelta = scored.opponent.fainted - baseOpponent.fainted;
          branches.push(branch);
          validScores.push(leafScore);
          worldHasValid = true;
        }
        worldScores.set(action.id, validScores.length > 0 ? Math.min(...validScores) : null);
      }
      if (worldHasValid) usableWorlds++;
    });

    if (usableWorlds === 0) {
      return fallback('all-invalid', 'fallback', { worlds, branches });
    }

    const positionalScore = new Map(positional.map(row => [row.action.id, row.score]));
    const rows: SearchActionTrace[] = legalActions.map(action => {
      let score: number | null = null;
      const perWorld: Array<number | null> = [];
      for (const world of worlds) {
        perWorld.push(perWorldScores.get(String(world.index))?.get(action.id) ?? null);
      }
      // A candidate must be valid in every usable world; mean over usable worlds.
      let sum = 0;
      let counted = 0;
      let invalidSomewhere = false;
      worlds.forEach((world, i) => {
        const worldUsable = branches.some(b => b.world === world.index && b.valid);
        if (!worldUsable) return;
        const worldScore = perWorld[i] ?? null;
        if (worldScore === null) {
          invalidSomewhere = true;
          return;
        }
        sum += worldScore;
        counted++;
      });
      if (!invalidSomewhere && counted > 0) score = sum / counted;
      const own = branches.filter(b => b.actionId === action.id);
      return {
        action,
        score,
        validBranches: own.filter(b => b.valid).length,
        totalBranches: own.length,
      };
    });

    let best: SearchActionTrace | undefined;
    for (const row of rows) {
      if (row.score === null) continue;
      if (!best || best.score === null) {
        best = row;
        continue;
      }
      if (row.score > best.score + 1e-9) {
        best = row;
        continue;
      }
      if (Math.abs(row.score - best.score) <= 1e-9) {
        const mine = positionalScore.get(row.action.id) ?? 0;
        const theirs = positionalScore.get(best.action.id) ?? 0;
        if (mine > theirs) best = row;
      }
    }
    if (!best) return fallback('all-invalid', 'fallback', { worlds, actions: rows, branches });

    this.lastSource = 'simulator-search';
    return { chosen: best.action, source: 'simulator-search', fallbackReason: null, worlds, actions: rows, branches };
  }

  /**
   * Bounded plausible opponent responses per candidate action, read from the
   * reconstructed battle's p2 request: up to two moves (best damaging, then
   * the next damaging or a utility move) plus one revealed bench
   * counter-switch when it meaningfully reduces the damage our candidate
   * move would deal. The opt-in setup-aware mode additionally always models
   * the opponent's setup move (bounded at 4 responses). Returns null when
   * the base battle is not at a move request (the world is then unusable).
   */
  private opponentResponses(
    observation: Observation,
    base: SearchBattle,
    legalActions: LegalAction[],
  ): Map<string, string[]> | null {
    if (base.requestState !== 'move') return null;
    const requests = base.getRequests('move') as unknown as Array<ChoiceRequest | undefined>;
    const opponentRequest = requests[1];
    if (!opponentRequest) return null;
    const opponentActions = enumerateActions(opponentRequest).filter(
      action => (action.kind === 'move' && !action.tera) || action.kind === 'switch',
    );
    const opponentMoves = opponentActions.filter(action => action.kind === 'move');
    const opponentActive = base.sides[1].active[0];
    const ourActive = base.sides[0].active[0];
    if (!opponentActive || !ourActive) return null;
    const opponentActiveObs = pokemonToObserved(opponentActive, true);
    const ourActiveObs = pokemonToObserved(ourActive, true);

    const revealedBenchSpecies = new Set(
      observation.opponent.revealed.filter(mon => !mon.fainted && !mon.active).map(mon => toId(mon.species)),
    );
    const benchByRequestIndex = new Map<number, ObservedPokemon>();

    for (const action of opponentActions) {
      if (action.kind !== 'switch' || action.targetIndex === undefined) continue;
      const pokemon = base.sides[1].pokemon[action.targetIndex - 1];
      if (pokemon) benchByRequestIndex.set(action.targetIndex, pokemonToObserved(pokemon, false));
    }

    const result = new Map<string, string[]>();
    for (const action of legalActions) {
      const targetObs =
        action.kind === 'switch' && action.targetIndex !== undefined
          ? (observation.self.roster.find(mon => mon.requestSlot === action.targetIndex) ?? observation.self.roster[action.targetIndex - 1] ?? ourActiveObs)
          : ourActiveObs;
      const ranked = opponentMoves
        .map(move => ({
          move,
          percent: move.moveId
            ? estimateMoveDamage({
                attacker: opponentActiveObs,
                defender: targetObs,
                moveId: move.moveId,
                field: observation.field,
              }).percent
            : 0,
        }))
        .sort((a, b) => b.percent - a.percent || (a.move.targetIndex ?? 0) - (b.move.targetIndex ?? 0));

      const responses: LegalAction[] = [];
      const damaging = ranked.filter(entry => entry.percent > 0);
      if (damaging[0]) responses.push(damaging[0].move);
      if (this.setupAware) {
        // 9D.1: the incumbent only models a utility/setup reply when fewer
        // than two damaging moves exist, so Calm Mind is invisible against
        // e.g. Moonblast + Knock Off. The challenger always models the
        // opponent's setup move (while it still has headroom) as a reply.
        const oppBoosts = opponentActive.boosts as Record<string, number>;
        const setup = opponentMoves.find(
          move => move.moveId !== undefined && hasSetupHeadroom(move.moveId, oppBoosts),
        );
        if (setup && !responses.includes(setup)) responses.push(setup);
      }
      if (damaging[1]) responses.push(damaging[1].move);
      if (responses.length < 2) {
        const utility = opponentMoves.find(
          move =>
            move.moveId !== undefined &&
            !responses.includes(move) &&
            (UTILITY_MOVE_IDS.has(move.moveId) || Dex.moves.get(move.moveId).category === 'Status'),
        );
        if (utility) responses.push(utility);
      }

      if (action.kind === 'move' && action.moveId) {
        const staying = estimateMoveDamage({
          attacker: ourActiveObs,
          defender: opponentActiveObs,
          moveId: action.moveId,
          field: observation.field,
          tera: action.tera,
        }).percent;
        if (staying > 0) {
          let bestSwitch: { action: LegalAction; damage: number } | null = null;
          for (const switchAction of opponentActions) {
            if (switchAction.kind !== 'switch' || switchAction.targetIndex === undefined) continue;
            const benchObs = benchByRequestIndex.get(switchAction.targetIndex);
            if (!benchObs || !revealedBenchSpecies.has(toId(benchObs.species))) continue;
            const damage = estimateMoveDamage({
              attacker: ourActiveObs,
              defender: benchObs,
              moveId: action.moveId,
              field: observation.field,
              tera: action.tera,
            }).percent;
            if (!bestSwitch || damage < bestSwitch.damage) bestSwitch = { action: switchAction, damage };
          }
          if (bestSwitch && bestSwitch.damage < staying * 0.6) responses.push(bestSwitch.action);
        }
      }
      result.set(
        action.id,
        responses.slice(0, this.setupAware ? MAX_SETUP_RESPONSES : MAX_RESPONSES).map(move => move.choice),
      );
    }
    return result;
  }
}

export const simulatorSearch: PolicyFactory = {
  id: 'simulator-search',
  version: '1.0.0',
  create(seed: number): Policy {
    return new SimulatorSearchPolicy(new Prng(seed));
  },
};
