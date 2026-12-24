import { Prng } from '../engine/prng.js';
import type { FieldObservation, LegalAction, Observation, ObservedPokemon, Policy, PolicyFactory, PlayerId } from '../engine/types.js';
export { extractValueFeatures as extractSharedValueFeatures } from '../data/value.js';
import {
  SimulatorSearchPolicy,
  type SearchBattle,
  type SearchLeafContext,
  type SearchLeafScorer,
  type SearchTrace,
  type SimulatorSearchOptions,
} from './search.js';

/**
 * 8B.1 value-search: the simulator-search one-turn horizon with the positional
 * leaf evaluator replaced by a learned win-probability model.
 *
 * Everything upstream of the leaf is inherited unchanged from
 * `SimulatorSearchPolicy`: the same sampled opponent worlds (dated prior),
 * the same reconstructed Showdown branch per candidate/opponent response,
 * common random numbers per world, worst-plausible-response aggregation
 * within a world, mean across usable worlds, positional tie-breaking, and the
 * positional fallback when no branch is valid.
 *
 * The leaf scorer receives the resolved branch battle, rebuilds a
 * *public* observation from it, runs the shared feature extractor verbatim,
 * and returns the model's win probability for the pilot seat. Terminal
 * branches short-circuit (win 1, loss 0, tie/no winner 0.5) without calling
 * the model.
 *
 * Limitations (stated, not hidden):
 * - One-turn horizon only. The value model estimates the position after one
 *   simultaneous decision; deeper tactics beyond that horizon are invisible.
 * - Aggregation inherits simulator-search's worst-case-over-plausible-replies
 *   rule. A win probability averaged under the 8A reply model would be less
 *   pessimistic; that substitution is not made here.
 * - Public reconstruction matches the training snapshot semantics
 *   (`PlayerView.snapshot(..., own=false)` for both sides): revealed moves
 *   are public uses only (root history plus branch-turn `|move|` lines,
 *   which affect revealed-move counts), item and ability reveals use public events, and no private fields enter. Sampled hidden
 *   sets, stats, items and bench members of the sampled world never enter.
 *   Root history is capped (see `PlayerView`), so in very long battles
 *   early public move uses can be missing from the leaf counts.
 * - The reconstructed battle itself carries the usual simulator-search
 *   approximations (no volatiles/history carry-over, forced replacements
 *   after a faint are not advanced, opponent sets from the dated prior).
 * - A leaf that lands on a pending forced-switch request is scored with the
 *   same model, although the model was trained on pre-decision move states.
 * - Model outputs are clamped to [0, 1]; non-finite outputs invalidate the
 *   branch (and, if every branch fails, the decision falls back positionally
 *   with source `fallback`), so a broken model degrades visibly, never silently.
 */

export const VALUE_SEARCH_POLICY_ID = 'value-search';
export const VALUE_SEARCH_VERSION = '1.0.0';

/**
 * Shared feature extraction. In production the driver passes the exact
 * extractor from `src/data/value.ts` here; this module never transforms,
 * scales or reorders its output.
 */
export type ValueFeatureExtractor = (observation: Observation) => readonly number[];

/** Predicts P(pilot eventually wins) from shared features. */
export type ValuePredictFn = (features: readonly number[]) => number;

/** Object-shaped predictors accepted from a model module, normalized once. */
export interface ValuePredictorLike {
  predictWinProbability?: ValuePredictFn;
  predict?: ValuePredictFn;
  score?: ValuePredictFn;
}

export interface ValueScorerOptions {
  /** Exact shared extractor (e.g. `src/data/value.ts`). Output is passed through untouched. */
  extractFeatures: ValueFeatureExtractor;
  /** Predictor function or object exposing predictWinProbability/predict/score. */
  predict: ValuePredictFn | ValuePredictorLike;
  /** Frozen feature count of the model, when known. A mismatch is an error, never a resize. */
  nFeatures?: number;
  /** Override the public reconstruction (training/diagnostics); defaults to `battleToPublicObservation`. */
  reconstructObservation?: (battle: SearchBattle, root: Observation, context: SearchLeafContext) => Observation;
}

export function normalizeValuePredictor(predict: ValuePredictFn | ValuePredictorLike): ValuePredictFn {
  if (typeof predict === 'function') return predict;
  for (const name of ['predictWinProbability', 'predict', 'score'] as const) {
    const fn = predict[name];
    if (typeof fn === 'function') return fn.bind(predict);
  }
  throw new Error('value predictor must be a function or expose predictWinProbability/predict/score');
}

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');

type SimPokemon = SearchBattle['sides'][number]['pokemon'][number];

function boostsOf(pokemon: SimPokemon): Record<string, number> {
  const boosts: Record<string, number> = {};
  for (const [stat, value] of Object.entries(pokemon.boosts as Record<string, unknown>)) {
    if (typeof value === 'number') boosts[stat] = value;
  }
  return boosts;
}

function publicFields(pokemon: SimPokemon, active: boolean) {
  const rawPercent = pokemon.maxhp > 0 ? Math.max(0, Math.min(100, (pokemon.hp / pokemon.maxhp) * 100)) : 0;
  // PlayerView public snapshots round HP percent to one decimal.
  const hpPercent = Math.round(rawPercent * 10) / 10;
  return {
    species: pokemon.species.name,
    level: pokemon.level,
    gender: pokemon.gender || '',
    hpPercent,
    hpText: `${Math.round(hpPercent)}/100${pokemon.status ? ` ${pokemon.status}` : ''}`,
    status: pokemon.status || '',
    fainted: pokemon.fainted || pokemon.hp <= 0,
    active,
    boosts: boostsOf(pokemon),
    terastallized: Boolean(pokemon.terastallized),
  };
}

/** Resolve nicknames independently for each side, including mirror matches. */
function publicEvidence(mon: SimPokemon, template: ObservedPokemon | undefined,
  root: Observation, own: boolean, branchLines: readonly string[]) {
  const moves = new Set(own ? [] : template?.revealedMoves ?? []);
  let revealedItem = own ? undefined : template?.revealedItem;
  let revealedAbility = own ? undefined : template?.revealedAbility;
  let itemRemoved = own ? undefined : template?.itemRemoved;
  const collect = (lines: readonly string[], seat: string, nickname: string) => {
    for (const line of lines) {
      const [, tag, ident, name] = line.split('|');
      if (!name || !ident?.startsWith(seat) || toId(ident.split(': ')[1] ?? '') !== toId(nickname)) continue;
      if (tag === 'move') moves.add(toId(name));
      if (tag === '-ability') revealedAbility = name;
      if (tag === '-item' || tag === '-enditem') {
        revealedItem = name;
        itemRemoved = tag === '-enditem';
      }
    }
  };
  if (own) collect(root.history, root.player, template?.ident.split(': ')[1] ?? mon.name);
  collect(branchLines, own ? 'p1' : 'p2', mon.name);
  return {revealedMoves: [...moves], revealedItem, revealedAbility, itemRemoved};
}

export class UnsupportedIllusion extends Error {
  constructor() { super('Illusion prevents safe public reconstruction'); }
}

/**
 * Rebuild the pilot's public observation at a resolved branch.
 *
 * The reconstructed battle seats the pilot as p1 (`buildSearchPosition`
 * contract); the result keeps the root observation's `player` identity and
 * remaps field sides accordingly. Both rosters use training snapshot
 * semantics: HP/status/boosts/fainted from the branch, species from the
 * public rosters (root templates matched by position, plus whatever is
 * active at the leaf), revealed moves from public uses, revealed
 * item/ability only from the root, and a publicly held item that is gone
 * in the branch battle reported as removed. No private fields are copied.
 */
export function battleToPublicObservation(battle: SearchBattle, root: Observation, branchLines: readonly string[] = []): Observation {
  const [selfSide, opponentSide] = battle.sides;
  if (!selfSide || !opponentSide) throw new Error('cannot reconstruct observation: branch battle has fewer than two sides');
  const pilotSeat: PlayerId = root.player;
  const opponentSeat: PlayerId = pilotSeat === 'p1' ? 'p2' : 'p1';

  const selfActivePokemon = selfSide.active[0];
  const opponentActivePokemon = opponentSide.active[0];
  // Simulator internals know the concealed species. Never expose it to a
  // public feature encoder before Showdown resolves the disguise.
  if (opponentActivePokemon?.illusion) throw new UnsupportedIllusion();

  // Snapshot(`own=false`) semantics for both sides, exactly as training:
  // no private moves/items/abilities/stats/exact HP leak into leaf features.
  const selfRoster: ObservedPokemon[] = selfSide.pokemon.map(pokemon => {
    const template = root.self.roster.find(m => toId(m.species) === pokemon.species.id);
    const fields = publicFields(pokemon, pokemon === selfActivePokemon);
    return {
      ident: template?.ident ?? `p1: ${fields.species}`,
      ...fields,
      ...publicEvidence(pokemon, template, root, true, branchLines),
      teraType: fields.terastallized ? (pokemon.terastallized ?? undefined) : undefined,
    };
  });

  const revealedTemplates = new Map<string, ObservedPokemon>();
  for (const mon of root.opponent.revealed) {
    const key = toId(mon.species);
    if (!revealedTemplates.has(key)) revealedTemplates.set(key, mon);
  }
  const opponentRevealed: ObservedPokemon[] = [];
  for (const pokemon of opponentSide.pokemon) {
    const template = revealedTemplates.get(pokemon.species.id);
    const isActive = pokemon === opponentActivePokemon;
    if (!template && !isActive) continue; // Sampled, never publicly revealed: excluded.
    const fields = publicFields(pokemon, isActive);
    opponentRevealed.push({
      ident: template?.ident ?? `p2: ${fields.species}`,
      ...fields,
      ...publicEvidence(pokemon, template, root, false, branchLines),
      teraType: fields.terastallized ? pokemon.terastallized ?? undefined : undefined,
    });
  }

  const sideConditions = (side: SearchBattle['sides'][number]): string[] => Object.keys(side.sideConditions);
  const sides: Record<PlayerId, string[]> = {
    [pilotSeat]: sideConditions(selfSide),
    [opponentSeat]: sideConditions(opponentSide),
  } as Record<PlayerId, string[]>;

  const requestState = battle.requestState;
  const requestType: Observation['requestType'] =
    requestState === 'switch' ? 'switch' : requestState === 'move' ? 'move' : root.requestType;

  return {
    battleId: root.battleId,
    turn: battle.turn,
    player: root.player,
    format: root.format,
    requestType,
    self: {
      active: selfRoster.filter(mon => mon.active),
      bench: selfRoster.filter(mon => !mon.active),
      roster: selfRoster,
    },
    opponent: {
      active: opponentRevealed.filter(mon => mon.active),
      revealed: opponentRevealed,
    },
    field: {
      weather: String(battle.field?.weather ?? ''),
      terrain: String(battle.field?.terrain ?? ''),
      sides,
    },
    history: [...root.history],
  };
}

// ---------------------------------------------------------------------------
/** Build the search leaf scorer from the shared extractor and a win-probability predictor. */
export function createValueLeafScorer(options: ValueScorerOptions): SearchLeafScorer {
  const predict = normalizeValuePredictor(options.predict);
  const reconstruct = options.reconstructObservation ?? ((battle, root, ctx) => battleToPublicObservation(battle, root, ctx.branchLines));
  return (battle, context) => {
    if (battle.ended) {
      if (battle.winner === 'p1') return 1;
      if (battle.winner === 'p2') return 0;
      return 0.5;
    }
    const observation = reconstruct(battle, context.observation, context);
    const features = options.extractFeatures(observation);
    if (!features || typeof features.length !== 'number') {
      throw new Error('value feature extractor must return a numeric array');
    }
    if (options.nFeatures !== undefined && features.length !== options.nFeatures) {
      throw new Error(
        `value feature length ${features.length} does not match frozen model nFeatures ${options.nFeatures}`,
      );
    }
    for (let i = 0; i < features.length; i++) {
      if (!Number.isFinite(features[i])) throw new Error(`value feature ${i} must be finite`);
    }
    const probability = predict(features);
    if (!Number.isFinite(probability)) {
      throw new Error(`value predictor returned non-finite probability ${String(probability)}`);
    }
    return Math.max(0, Math.min(1, probability));
  };
}

export interface ValueSearchOptions extends SimulatorSearchOptions, ValueScorerOptions {}

/**
 * One-turn simulator search with a learned leaf value. Policy id/version are
 * distinct from the incumbent so telemetry and manifests record the actual
 * pilot; the source hint is `'value-search'` on model-decided turns.
 */
export class ValueSearchPolicy extends SimulatorSearchPolicy {
  override readonly id = VALUE_SEARCH_POLICY_ID;
  override readonly version = VALUE_SEARCH_VERSION;

  /** Trace of the most recent decision, when it was produced by `explain`/`choose`. */
  lastTrace: SearchTrace | null = null;

  constructor(rng: Prng, options: ValueSearchOptions) {
    const { extractFeatures, predict, nFeatures, reconstructObservation, ...simulatorOptions } = options;
    super(rng, {
      ...simulatorOptions,
      leafScorer: createValueLeafScorer({ extractFeatures, predict, nFeatures, reconstructObservation }),
    });
  }

  override explain(observation: Observation, legalActions: LegalAction[]): SearchTrace {
    const trace = super.explain(observation, legalActions);
    if (trace.source === 'simulator-search') {
      this.lastSource = 'value-search';
      const relabeled: SearchTrace = { ...trace, source: 'value-search' };
      this.lastTrace = relabeled;
      return relabeled;
    }
    this.lastTrace = trace;
    return trace;
  }
}

export interface ValuePolicyFactoryOptions extends ValueScorerOptions, SimulatorSearchOptions {}

/** Factory for drivers that create policies by seed (registry/runner integration). */
export function createValueSearchPolicyFactory(options: ValuePolicyFactoryOptions): PolicyFactory {
  return {
    id: VALUE_SEARCH_POLICY_ID,
    version: VALUE_SEARCH_VERSION,
    create(seed: number): Policy {
      return new ValueSearchPolicy(new Prng(seed), options);
    },
  };
}
