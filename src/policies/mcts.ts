import { blendRepliesDetailed, type ReplyNet } from './gen5-reply.js';
import { publicReplyFeatures } from '../data/replies.js';
import Showdown from 'pokemon-showdown';
import { enumerateActions } from '../engine/actions.js';
import { deriveBattleSeed, Prng } from '../engine/prng.js';
import type { ChoiceRequest, LegalAction, Observation, ObservedPokemon, Policy, PolicyFactory } from '../engine/types.js';
import { estimateMoveDamage, estimateStat } from './damage.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS, type EvaluatorWeights } from './evaluate.js';
import { buildSearchPosition, searchChoice, type SearchBattle } from './search-position.js';
import { sampleOpponentTeams } from './search-sets.js';
import { SIMULATOR_SEARCH_PRIOR } from './search.js';
import { battleToPublicObservation, UnsupportedIllusion } from './value-search.js';

const { Battle: ShowdownBattle, Dex: ShowdownDex } = Showdown;

const OPP_SETUP_MOVES = new Set([
  'swordsdance', 'calmmind', 'nastyplot', 'dragondance', 'quiverdance',
  'bulkup', 'irondefense', 'curse', 'bellydrum', 'shellsmash', 'coil',
  'agility', 'shiftgear', 'growth', 'workup', 'substitute', 'tidyup',
  'tailglow', 'victorydance',
]);
const OPP_SCREEN_HAZARD_MOVES = new Set([
  'auroraveil', 'reflect', 'lightscreen', 'stickyweb', 'spikes',
  'stealthrock', 'toxicspikes', 'ceaselessedge',
]);
const OPP_DISRUPTION_RECOVERY_MOVES = new Set([
  'encore', 'trick', 'taunt', 'recover', 'roost', 'moonlight',
  'softboiled', 'rest', 'wish', 'protect', 'slackoff', 'morningsun',
  'synthesis', 'shoreup', 'strengthsap',
]);

function countConsecutiveSelfSwitches(observation: Observation): number {
  const prefix = `|switch|${observation.player}`;
  const movePrefix = `|move|${observation.player}`;
  let streak = 0;
  for (let i = observation.history.length - 1; i >= 0; i--) {
    const line = observation.history[i]!;
    if (line.startsWith(movePrefix)) break;
    if (line.startsWith(prefix)) {
      streak++;
      if (streak >= 4) break;
    }
  }
  return streak;
}

function getTypesOf(mon: ObservedPokemon): string[] {
  if (mon.terastallized && mon.teraType) return [mon.teraType];
  const sp = ShowdownDex.species.get(mon.species);
  return sp?.types?.length ? [...sp.types] : ['Normal'];
}

function maxTypeEffectiveness(attackTypes: string[], defendTypes: string[]): number {
  let best = 0;
  for (const at of attackTypes) {
    let eff = 1;
    for (const dt of defendTypes) {
      const chart = ShowdownDex.types.get(dt);
      const dmgTaken = chart?.damageTaken?.[at] ?? 0;
      if (dmgTaken === 1) eff *= 2;
      else if (dmgTaken === 2) eff *= 0.5;
      else if (dmgTaken === 3) eff *= 0;
    }
    if (eff > best) best = eff;
  }
  return best;
}

function hazardEntryPercent(mon: ObservedPokemon, sideConditions: readonly string[]): number {
  const itemId = (mon.item ?? mon.revealedItem ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
  if (itemId === 'heavydutyboots') return 0;
  const types = getTypesOf(mon);
  const abId = (mon.ability ?? mon.revealedAbility ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const grounded = !types.includes('Flying') && abId !== 'levitate';
  let dmg = 0;
  for (const rawKey of sideConditions) {
    const key = rawKey.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (key === 'stealthrock') {
      let rockMult = 1;
      for (const dt of types) {
        const dtInfo = ShowdownDex.types.get(dt)?.damageTaken?.Rock ?? 0;
        if (dtInfo === 1) rockMult *= 2;
        else if (dtInfo === 2) rockMult *= 0.5;
      }
      dmg += 12.5 * rockMult;
    } else if (key === 'spikes' && grounded) {
      dmg += 12.5;
    } else if (key === 'toxicspikes' && grounded && !types.includes('Poison') && !types.includes('Steel')) {
      dmg += 10;
    } else if (key === 'stickyweb' && grounded) {
      dmg += 8;
    }
  }
  return dmg;
}

function scoreLeadCandidate(
  mon: ObservedPokemon,
  oppRoster: readonly ObservedPokemon[],
  field: Observation['field'],
): number {
  const selfTypes = getTypesOf(mon);
  const selfMoves = mon.moves ?? mon.revealedMoves ?? [];
  const selfSpe = estimateStat(mon, 'spe', false);
  let leadBonus = 0;
  for (const m of selfMoves) {
    const id = m.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (id === 'stealthrock') leadBonus = Math.max(leadBonus, 6);
    else if (id === 'uturn' || id === 'voltswitch') leadBonus = Math.max(leadBonus, 4);
    else if (id === 'spikes' || id === 'ceaselessedge' || id === 'flipturn') leadBonus = Math.max(leadBonus, 2);
  }
  let total = leadBonus;
  // Light preference for Boots openers; do not give Assault Vest a Turn-0 lead bonus.
  const itemId = (mon.item ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
  if (itemId === 'heavydutyboots') total += 3;
  // Penalize Choice-locked wallbreakers on Turn 0 (risk of Will-O-Wisp / immunity / hazard punish).
  if (itemId === 'choiceband' || itemId === 'choicespecs') total -= 10;

  // Preserve late-game setup wincons (e.g. Multiscale Dragon Dance Dragonite, Calm Mind Cresselia) off Turn 0.
  const LEAD_SETUP_WINCONS = new Set([
    'dragondance', 'calmmind', 'swordsdance', 'nastyplot',
    'quiverdance', 'shellsmash', 'bellydrum', 'irondefense',
  ]);
  const isSetupWincon = selfMoves.some(m => LEAD_SETUP_WINCONS.has(m.toLowerCase().replace(/[^a-z0-9]/g, '')));
  if (isSetupWincon) total -= 14;
  const abId = (mon.ability ?? mon.revealedAbility ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
  if (abId === 'multiscale') total -= 6;

  // Reward Magic Bounce (e.g. Hatterene) when opponent roster brings hazard/webs setters.
  const HAZARD_LEAD_SPECIES = new Set(['ribombee', 'glimmora', 'tinglu', 'samurotthisui', 'araquanid', 'skarmory']);
  if (abId === 'magicbounce' && oppRoster.some(o => HAZARD_LEAD_SPECIES.has(o.species.toLowerCase().replace(/[^a-z0-9]/g, '')))) {
    total += 16;
  }

  if (oppRoster.length === 0) return total;

  let worstLoss = 0;
  for (const opp of oppRoster) {
    const oppTypes = getTypesOf(opp);
    const oppSpe = estimateStat(opp, 'spe', true);
    const oppId = opp.species.toLowerCase().replace(/[^a-z0-9]/g, '');
    let bestSelfDmg = 0;
    for (const mv of selfMoves) {
      try {
        const d = estimateMoveDamage({ attacker: mon, defender: opp, moveId: mv, field }).percent;
        if (Number.isFinite(d) && d > bestSelfDmg) bestSelfDmg = d;
      } catch {
        // ignore
      }
    }
    const oppThreat = maxTypeEffectiveness(oppTypes, selfTypes);
    const faster = oppSpe >= selfSpe;
    // Penalize fast super-effective threats that blow up our lead on Turn 1
    // (e.g. Ribombee Moonblast vs Great Tusk, Meowscarada/Darkrai Knock Off vs Gholdengo).
    let match = (bestSelfDmg - 45) * 0.25;
    if (oppThreat >= 4) match -= faster ? 45 : 25;
    else if (oppThreat >= 2) match -= faster ? 26 : 12;
    else if (oppThreat <= 0.5) match += 12;
    if (
      (oppId === 'meowscarada' || oppId === 'darkrai' || oppId === 'kingambit') &&
      selfTypes.includes('Ghost')
    ) {
      match -= 30;
    }
    if (
      (oppId === 'ribombee' || oppId === 'ogerponwellspring' || oppId === 'samurotthisui' || oppId === 'meowscarada') &&
      selfTypes.includes('Ground') &&
      selfTypes.includes('Fighting')
    ) {
      match -= 30;
    }
    // High-Elo special nuke / burn lead threats (Block 4-9 forensics).
    if ((oppId === 'dragapult' || oppId === 'ragingbolt') && selfTypes.includes('Ground') && selfTypes.includes('Fighting')) {
      match -= 32;
    }
    if (oppId === 'dragapult' && abId === 'multiscale') {
      match -= 22;
    }
    if (oppId === 'landorustherian' && selfTypes.includes('Ground') && oppTypes.includes('Flying')) {
      match -= 12;
    }
    total += match / oppRoster.length;
    if (match < worstLoss) worstLoss = match;
  }
  // Minimax cushion so we don't pick a lead that autoloses to one likely opener.
  return total + worstLoss * 0.35;
}

function scoreSwitchCandidate(
  mon: ObservedPokemon,
  oppActive: ObservedPokemon | undefined,
  observation: Observation,
): number {
  if (mon.fainted || mon.hpPercent <= 0) return -1e6;
  const selfCond = observation.field.sides[observation.player] ?? [];
  const hazDmg = hazardEntryPercent(mon, selfCond);
  const effHp = mon.hpPercent - hazDmg;
  if (effHp <= 0) return -500 + effHp;

  let score = effHp * 0.45 - (mon.status ? 10 : 0);
  if (!oppActive || oppActive.fainted) return score;

  const selfMoves = mon.moves ?? mon.revealedMoves ?? [];
  let bestSelfDmg = 0;
  for (const mv of selfMoves) {
    try {
      const d = estimateMoveDamage({ attacker: mon, defender: oppActive, moveId: mv, field: observation.field }).percent;
      if (Number.isFinite(d) && d > bestSelfDmg) bestSelfDmg = d;
    } catch {
      // ignore
    }
  }
  let bestOppDmg = 0;
  for (const mv of oppActive.revealedMoves ?? []) {
    try {
      const d = estimateMoveDamage({ attacker: oppActive, defender: mon, moveId: mv, field: observation.field }).percent;
      if (Number.isFinite(d) && d > bestOppDmg) bestOppDmg = d;
    } catch {
      // ignore
    }
  }
  const oppTypes = getTypesOf(oppActive);
  const selfTypes = getTypesOf(mon);
  const typeThreat = maxTypeEffectiveness(oppTypes, selfTypes);
  const selfSpe = estimateStat(mon, 'spe', false);
  const oppSpe = estimateStat(oppActive, 'spe', true);
  const faster = selfSpe > oppSpe;

  // Prefer switch-ins that survive incoming hits and threaten the opponent back.
  if (bestOppDmg >= effHp) score -= 90;
  else score -= bestOppDmg * 0.85;
  if (bestSelfDmg >= oppActive.hpPercent && faster) score += 65;
  else score += Math.min(110, bestSelfDmg) * 0.55;
  if (typeThreat >= 4) score -= 35;
  else if (typeThreat >= 2) score -= 18;
  else if (typeThreat <= 0.5) score += 16;
  if (faster) score += 12;
  // Bonus for bringing a healthy Scarf/priority revenge killer against boosted threats.
  const oppBoosts = oppActive.boosts ?? {};
  const totalOppBoost = (oppBoosts.atk ?? 0) + (oppBoosts.spa ?? 0) + (oppBoosts.spe ?? 0);
  if (totalOppBoost >= 2 && bestSelfDmg >= oppActive.hpPercent && faster) score += 40;
  return score;
}

/**
 * 8B.3 — Monte Carlo tree search over simultaneous decisions.
 *
 * One PUCT tree serves every backend behind {@link SimulationAdapter}:
 * seeded branch creation in sampled hidden worlds, legal actions for both
 * seats, simultaneous choices, forced switches and terminal results all go
 * through the adapter. The default adapter rebuilds positions in pinned
 * Showdown (`buildSearchPosition`, pilot in the p1 seat) and clones the
 * battle per branch; swapping in a deterministic test backend changes only
 * the injected adapter, never this search code.
 *
 * Search shape: budget `nodes` simulations (default 48), each expanding at
 * most one new node, depth at most `maxDepth` plies beyond the root
 * (default 3). Tree edges are joint (self action, opponent action) pairs,
 * so simultaneous moves and forced switches branch faithfully. The
 * opponent action along a simulation is sampled from a kind-weighted prior
 * (moves weigh more than switches); self actions follow PUCT with priors
 * from the neural evaluator when present, else a softmax over the
 * positional evaluator. Leaves are valued by the neural value head when
 * present, else the adapter's `evaluateState`, else a public-HP heuristic.
 * Terminal states score +1 / 0 / -1 from the pilot's seat.
 *
 * Root worlds: `worlds` branches are sampled once per decision (default 2,
 * seeded) and shared across simulations round-robin, mirroring the
 * incumbent's common-random-worlds rule. The root is shared (its legal
 * actions are the passed-in list for every world), but each joint edge
 * holds one child slot per world: a simulation only descends into,
 * evaluates, and bans edges in its own world, so no child state, legal
 * list, or prior determinization leaks across worlds. Root visits and
 * values aggregate the per-world slots. Invalid steps (rejected choices,
 * simulator errors) ban that joint edge in that world only and are
 * never credited.
 *
 * Fallbacks: a single legal action returns directly. When no branch can be
 * built (e.g. a team-preview or forced-switch root, which the faithful
 * Showdown position builder does not support) or no simulation completes,
 * the positional evaluator decides. In every case `lastVisits` holds one
 * entry per legal action id passed to `choose`: completed root visits after
 * a search, or a single forced visit on the fallback choice.
 *
 * Neural contract (8C.1): an optional evaluator consumes one batch
 * `x [B,F]`, `actions [B,N,A]`, `mask float [B,N]` (1 = legal; this policy
 * only encodes legal candidates, so the mask is all ones) and returns
 * `policy [B,N]` probabilities plus `value [B,1]`. A synchronous evaluator
 * keeps `choose` synchronous; a promise-returning one (e.g. an async ONNX
 * session wrapper) makes `choose` return a promise, which the Policy
 * interface already permits. Invalid neural output falls back to the
 * heuristic leaf and records `lastNeuralError`; it never crashes a choice.
 * The built-in feature encoder is a placeholder for the trained 8C.1
 * encoder, which should be injected via `neuralEncoder`.
 *
 * Neural placement (Gen 5 A): `neuralMode` selects where the evaluator is
 * consulted: `root-only` (root priors; heuristic leaves), `leaf-only`
 * (neural leaf value/priors), `leaf-value-only` (heuristic priors throughout)
 * or `both` (default).
 * A state the encoder cannot represent (no live, unfainted active on
 * either side, no deciding legal action, or an encoder `supports` veto)
 * never reaches the evaluator: it takes the heuristic path and is counted
 * in `lastNeuralCoverage` by position (root/leaf) and request type, apart
 * from evaluator errors and mode skips. A promise-returning evaluator is
 * detected at its first call in any mode; the search then continues
 * asynchronously with the same PRNG draw order as the synchronous path.
 */

export const MCTS_POLICY_ID = 'mcts';
export const MCTS_POLICY_VERSION = '1.0.0';
export const DEFAULT_MCTS_NODES = 48;
export const DEFAULT_MCTS_DEPTH = 3;

export type MctsDecisionKind = 'simultaneous' | 'self' | 'opponent' | 'terminal';
export type MctsSource = 'mcts' | 'heuristic' | 'only-legal' | 'fallback';

/** Sentinel passed to `step` for the seat that has no decision at a node. */
export const MCTS_PASS_ACTION: LegalAction = { id: '', kind: 'pass', choice: '', label: '' };

const clamp = (value: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, value));

/**
 * Interchangeable simulation backend. Implementations own all
 * simulator-specific state: `step` must not mutate its parent state, and
 * the root state returned by `createBranch` must accept the exact
 * `legalActions` passed to `choose` as its self actions.
 */
export interface SimulationAdapter<S = unknown> {
  /** Seeded branch creation: one fresh root state in one sampled hidden world. */
  createBranch(observation: Observation, legalActions: LegalAction[], rng: Prng, seed: number): S;
  /** Self legal actions at a non-root state (empty when terminal). */
  legalActions(state: S): LegalAction[];
  /** Opponent legal actions at a state (empty/wait when not deciding). */
  opponentActions(state: S): LegalAction[];
  /** Apply one simultaneous decision; returns the next decision boundary. */
  step(state: S, selfAction: LegalAction, opponentAction: LegalAction): S;
  /** Player-visible observation at a state, from the pilot's perspective. */
  observation(state: S): Observation;
  /** +1 pilot win, 0 tie, -1 loss from the pilot's seat; null when live. */
  terminalValue(state: S): number | null;
  /** Optional: which seats decide at this state. Derived from legal lists when omitted. */
  decisionKind?(state: S): MctsDecisionKind;
  /** Optional positional leaf value in [-1, 1]; heuristic over `observation` when omitted. */
  evaluateState?(state: S): number;
}

// ---------------------------------------------------------------------------
// Neural ONNX contract
// ---------------------------------------------------------------------------

export interface OnnxPolicyValueBatch {
  /** State features, [B, F]. */
  x: Float32Array;
  /** Per-candidate action features, [B, N, A]. */
  actions: Float32Array;
  /** Legal mask, float [B, N], 1 = legal. */
  mask: Float32Array;
  batch: number;
  features: number;
  candidates: number;
  actionFeatures: number;
}

export interface OnnxPolicyValueOutput {
  /** Action probabilities, [B, N]. */
  policy: Float32Array | readonly number[];
  /** Position value from the pilot's perspective, [B, 1], in [-1, 1]. */
  value: Float32Array | readonly number[];
}

export type NeuralPolicyValueEvaluator = (
  batch: OnnxPolicyValueBatch,
) => OnnxPolicyValueOutput | Promise<OnnxPolicyValueOutput>;

/** Function or session-like object (`evaluate`/`run`/`predict`/`infer`) wrapping one ONNX graph. */
export type NeuralEvaluatorLike =
  | NeuralPolicyValueEvaluator
  | {
      evaluate?: NeuralPolicyValueEvaluator;
      run?: NeuralPolicyValueEvaluator;
      predict?: NeuralPolicyValueEvaluator;
      infer?: NeuralPolicyValueEvaluator;
    };

export interface NeuralFeatureEncoder {
  encodeState(observation: Observation): readonly number[];
  encodeAction(observation: Observation, action: LegalAction): readonly number[];
  /** Optional veto: false routes the state to the counted heuristic fallback. */
  supports?(observation: Observation, legalActions: readonly LegalAction[]): boolean;
}

export type MctsNeuralMode = 'root-only' | 'leaf-only' | 'leaf-value-only' | 'both';
export const MCTS_NEURAL_MODES: readonly MctsNeuralMode[] = ['root-only', 'leaf-only', 'leaf-value-only', 'both'];

/** Per-bucket neural accounting; every non-neural entry used the heuristic. */
export interface MctsNeuralCounts {
  neural: number;
  unsupported: number;
  errors: number;
  /** Disabled for this position by `neuralMode`. */
  skipped: number;
}

export interface MctsNeuralCoverage {
  root: MctsNeuralCounts;
  leaf: MctsNeuralCounts;
  /** Root and leaf counts keyed by the evaluated observation's request type. */
  byRequestType: Record<string, MctsNeuralCounts>;
}

const emptyCounts = (): MctsNeuralCounts => ({ neural: 0, unsupported: 0, errors: 0, skipped: 0 });
const emptyCoverage = (): MctsNeuralCoverage => ({ root: emptyCounts(), leaf: emptyCounts(), byRequestType: {} });

/** Mirrors the trained encoder's domain: live, unfainted actives on both sides and a real decision. */
function neuralSupports(
  observation: Observation,
  legalActions: readonly LegalAction[],
  encoder: NeuralFeatureEncoder | null,
): boolean {
  // A pivot can leave both actives healthy while a replacement is pending.
  if (observation.requestType !== 'move') return false;
  const live = (mon: Observation['self']['active'][number] | undefined): boolean =>
    mon !== undefined && !mon.fainted && mon.hpPercent > 0;
  if (!live(observation.self.active[0]) || !live(observation.opponent.active[0])) return false;
  if (!decides(legalActions)) return false;
  if (encoder?.supports) {
    try {
      return encoder.supports(observation, legalActions) === true;
    } catch {
      return false;
    }
  }
  return true;
}

function normalizeNeuralEvaluator(input: NeuralEvaluatorLike): NeuralPolicyValueEvaluator {
  if (typeof input === 'function') return input;
  for (const name of ['evaluate', 'run', 'predict', 'infer'] as const) {
    const fn = input[name];
    if (typeof fn === 'function') return batch => fn.call(input, batch);
  }
  throw new Error('neural evaluator must be a function or expose evaluate/run/predict/infer');
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

export interface ShowdownMctsAdapterOptions {
  sampleOpponentTeams?: typeof sampleOpponentTeams;
  buildSearchPosition?: typeof buildSearchPosition;
  searchChoice?: typeof searchChoice;
  prior?: Parameters<typeof sampleOpponentTeams>[3];
  /** Optional custom public-state leaf evaluator in [-1, 1] (e.g. legacy XGBoost value model). */
  evaluateObservation?: (observation: Observation) => number;
}

export interface MctsOptions {
  /** Offline only. Applied to simultaneous root replies on a complete public prefix. */
  replyNet?: ReplyNet;
  /** Offline only. Async or sync observation-based reply predictor returning [pSwitch, pSetup, pTera]. */
  replyFromObservation?: {
    predict: (observation: Observation) => Promise<number[] | null> | number[] | null;
    setup: ReadonlySet<string>;
    head?: ReplyNet['head'];
  };
  /** Simulation budget (default 48). Alias: `simulations`. */
  nodes?: number;
  simulations?: number;
  /** Max plies beyond the root (default 3). Alias: `depth`. */
  maxDepth?: number;
  depth?: number;
  /** PUCT exploration constant (default 1.25). */
  exploration?: number;
  /** Sampled root worlds per decision (default 2). */
  worlds?: number;
  /** Interchangeable simulation backend. Aliases: `adapter`, `simulationBackend`. */
  backend?: SimulationAdapter<any>;
  adapter?: SimulationAdapter<any>;
  simulationBackend?: SimulationAdapter<any>;
  /** Neural policy/value evaluator (ONNX contract above). Aliases: `neuralEvaluator`, `onnx`. */
  neural?: NeuralEvaluatorLike;
  neuralEvaluator?: NeuralEvaluatorLike;
  onnx?: NeuralEvaluatorLike;
  /** Feature encoder for the neural evaluator; built-in placeholder when omitted. */
  neuralEncoder?: NeuralFeatureEncoder;
  /** Where the neural evaluator is consulted (default `both`). */
  neuralMode?: MctsNeuralMode;
  /**
   * Blend weight on neural leaf value in [0, 1] when `neuralMode` evaluates leaves
   * (default 1.0 = pure neural value; 0.0 = pure adapter/heuristic leaf value while
   * still using neural leaf priors; 0.5 = 50/50 blend).
   */
  neuralValueWeight?: number;
  /**
   * When true, weight opponent responses in each sampled world by simulated damage
   * across all moves present in that sampled world (not just publicly revealed moves),
   * eliminating optimism bias in tree rollouts without leaking hidden truth.
   */
  tacticalOpponentPrior?: boolean;
  /**
   * When true, assign realistic threat weights to opponent setup, screen, hazard,
   * and disruption moves across all tree depths whenever our active does not
   * threaten an immediate OHKO.
   */
  opponentSetupPrior?: boolean;
  /**
   * Optional anytime wall-clock search budget in ms. After completing at least
   * one simulation per root world, the search stops cleanly and returns the best
   * root action evaluated so far.
   */
  maxSearchMs?: number;
  /**
   * When true, use matchup/hazard-aware selectors for team preview (`team`) and
   * forced switch (`switch`) roots that `ShowdownMctsAdapter` cannot simulate.
   */
  smartLeadAndSwitch?: boolean;
  /**
   * Optional root Q-value penalty applied to non-forced switch actions when the
   * recent public history shows consecutive self switches without attacking.
   */
  repetitionPenalty?: number;
  /** Weight on CVaR_0.25 worst-world score at root: (1-w)*E[Q] + w*CVaR_0.25[Q] (default 0). */
  cvarWeight?: number;
  /** Suppress wasting Tera on non-damaging status moves on Turn 0-1 (default false). */
  suppressT1StatusTera?: boolean;
  /** Seeded tiebreak among near-tied roots (dQ <= 0.015) on Turns 0-3 (default false). */
  antiFarmTiebreak?: boolean;
  /** Positional weights for heuristic priors/leaves/fallbacks. */
  weights?: EvaluatorWeights;
  /** Showdown adapter passthroughs, used only with the default backend. */
  showdown?: ShowdownMctsAdapterOptions;
}

// ---------------------------------------------------------------------------
// Heuristic leaf value / priors (shared by sync, async and fallback paths)
// ---------------------------------------------------------------------------

/** Public-position value in [-1, 1]: summed HP% and alive-count differentials. */
export function heuristicPositionValue(observation: Observation): number {
  const hpTotal = (mons: Observation['self']['roster']): number =>
    mons.reduce((sum, mon) => sum + (mon.fainted ? 0 : Math.max(0, mon.hpPercent)), 0);
  const alive = (mons: Observation['self']['roster']): number => mons.filter(mon => !mon.fainted).length;
  const value =
    0.5 * ((hpTotal(observation.self.roster) - hpTotal(observation.opponent.revealed)) / 600) +
    0.5 * (alive(observation.self.roster) - alive(observation.opponent.revealed));
  return clamp(value, -1, 1);
}

function uniformPriors(actions: LegalAction[]): Map<string, number> {
  return new Map(actions.map(action => [action.id, actions.length > 0 ? 1 / actions.length : 0]));
}

function heuristicPriors(
  observation: Observation,
  actions: LegalAction[],
  weights: EvaluatorWeights,
): Map<string, number> {
  if (actions.length === 0) return new Map();
  try {
    const scores = evaluateActions(observation, actions, weights);
    const max = Math.max(...scores.map(score => score.score));
    const raw = scores.map(score => Math.exp(clamp((score.score - max) / 50, -30, 0)));
    const total = raw.reduce((sum, n) => sum + n, 0) || 1;
    const priors = new Map<string, number>();
    actions.forEach((action, index) => {
      priors.set(action.id, 0.8 * ((raw[index] ?? 0) / total) + 0.2 / actions.length);
    });
    return priors;
  } catch {
    return uniformPriors(actions);
  }
}

function decides(actions: readonly LegalAction[]): boolean {
  return actions.some(action => action.id !== '' && action.kind !== 'wait');
}

// ---------------------------------------------------------------------------
// Tree
// ---------------------------------------------------------------------------

// Invariant: only the root is shared across worlds (its legal/priors are
// preset to the passed-in root values). Every non-root node is created for
// exactly one world slot, so its state/legal/priors belong to that world.
interface MctsNode<S> {
  state: S | null;
  depth: number;
  visits: number;
  valueSum: number;
  legal: LegalAction[] | null;
  priors: Map<string, number> | null;
  children: Map<string, Map<number, MctsNode<S>>>;
  childSelf: Map<string, string>;
  failedEdgesByWorld: Map<number, Set<string>>;
}

function newNode<S>(state: S | null, depth: number): MctsNode<S> {
  return {
    state,
    depth,
    visits: 0,
    valueSum: 0,
    legal: null,
    priors: null,
    children: new Map(),
    childSelf: new Map(),
    failedEdgesByWorld: new Map(),
  };
}

interface LeafEvaluation {
  value: number;
  priors: Map<string, number> | null;
  legal: LegalAction[];
}

interface Selection<S> {
  path: MctsNode<S>[];
  leaf: MctsNode<S>;
  leafState: S;
  failed: boolean;
}

function isThenable(value: unknown): value is PromiseLike<unknown> {
  return (
    value !== null &&
    (typeof value === 'object' || typeof value === 'function') &&
    typeof (value as { then?: unknown }).then === 'function'
  );
}

export class MctsPolicy implements Policy {
  readonly id = MCTS_POLICY_ID;
  readonly version = MCTS_POLICY_VERSION;
  readonly nodes: number;
  readonly maxDepth: number;
  readonly exploration: number;
  readonly worldCount: number;
  readonly neuralMode: MctsNeuralMode;
  readonly neuralValueWeight: number;
  readonly tacticalOpponentPrior: boolean;
  readonly opponentSetupPrior: boolean;
  readonly maxSearchMs?: number;
  readonly smartLeadAndSwitch: boolean;
  readonly repetitionPenalty: number;
  readonly cvarWeight: number;
  readonly suppressT1StatusTera: boolean;
  readonly antiFarmTiebreak: boolean;

  /** Root visits per legal action id from the most recent `choose`. */
  lastVisits: Record<string, number> = {};
  lastVisitDistribution: Record<string, number> = {};
  lastRootQ: Record<string, number> = {};
  lastSimulations = 0;
  lastNodes = 0;
  lastDepthReached = 0;
  lastSource: MctsSource | null = null;
  lastNeuralError: string | null = null;
  /** Neural use and counted heuristic fallbacks from the most recent `choose`. */
  lastNeuralCoverage: MctsNeuralCoverage = emptyCoverage();

  private readonly replyNet?: ReplyNet;
  private readonly replyFromObservation?: MctsOptions['replyFromObservation'];
  private replyProbabilities: number[] | null = null;
  lastReplySamples = 0;
  lastEligibleReplySamples = 0;
  lastReweightedSamples = 0;
  private readonly adapter: SimulationAdapter<any>;
  private readonly neural: NeuralPolicyValueEvaluator | null;
  private readonly neuralEncoder: NeuralFeatureEncoder | null;
  private readonly weights: EvaluatorWeights;

  constructor(
    private readonly rng: Prng,
    options: MctsOptions = {},
  ) {
    const nodes = Math.floor(options.nodes ?? options.simulations ?? DEFAULT_MCTS_NODES);
    if (!Number.isFinite(nodes) || nodes <= 0) throw new RangeError(`MCTS needs a positive node budget, got ${String(nodes)}`);
    const maxDepth = Math.floor(options.maxDepth ?? options.depth ?? DEFAULT_MCTS_DEPTH);
    if (!Number.isFinite(maxDepth) || maxDepth < 0) throw new RangeError(`MCTS depth must be >= 0, got ${String(maxDepth)}`);
    const exploration = options.exploration ?? 1.25;
    if (!Number.isFinite(exploration) || exploration < 0) throw new RangeError(`exploration must be >= 0, got ${String(exploration)}`);
    const worlds = Math.floor(options.worlds ?? 2);
    if (!Number.isFinite(worlds) || worlds < 1) throw new RangeError(`worlds must be >= 1, got ${String(worlds)}`);
    const neuralMode = options.neuralMode ?? 'both';
    if (!MCTS_NEURAL_MODES.includes(neuralMode)) {
      throw new RangeError(`neuralMode must be one of ${MCTS_NEURAL_MODES.join(', ')}, got ${String(neuralMode)}`);
    }
    this.neuralMode = neuralMode;
    const nvw = options.neuralValueWeight ?? 1.0;
    if (!Number.isFinite(nvw) || nvw < 0 || nvw > 1) {
      throw new RangeError(`neuralValueWeight must be in [0, 1], got ${String(nvw)}`);
    }
    this.neuralValueWeight = nvw;
    this.tacticalOpponentPrior = options.tacticalOpponentPrior ?? false;
    this.opponentSetupPrior = options.opponentSetupPrior ?? false;
    this.maxSearchMs = options.maxSearchMs;
    this.smartLeadAndSwitch = options.smartLeadAndSwitch ?? false;
    this.repetitionPenalty = Math.max(0, options.repetitionPenalty ?? 0);
    const cw = options.cvarWeight ?? 0;
    this.cvarWeight = Number.isFinite(cw) ? Math.min(1, Math.max(0, cw)) : 0;
    this.suppressT1StatusTera = options.suppressT1StatusTera ?? false;
    this.antiFarmTiebreak = options.antiFarmTiebreak ?? false;

    this.nodes = nodes;
    this.maxDepth = maxDepth;
    this.exploration = exploration;
    this.worldCount = worlds;
    this.adapter = options.backend ?? options.adapter ?? options.simulationBackend ?? new ShowdownMctsAdapter(options.showdown ?? {});
    const neuralInput = options.neural ?? options.neuralEvaluator ?? options.onnx ?? null;
    this.neural = neuralInput ? normalizeNeuralEvaluator(neuralInput) : null;
    this.neuralEncoder = options.neuralEncoder ?? null;
    this.replyNet = options.replyNet;
    this.replyFromObservation = options.replyFromObservation;
    this.weights = options.weights ?? POSITIONAL_WEIGHTS;
  }

  choose(
    observation: Observation,
    legalActions: LegalAction[],
    options?: { signal?: AbortSignal },
  ): LegalAction | Promise<LegalAction> {
    if (legalActions.length === 0) throw new Error('MCTS policy needs at least one legal action');
    this.lastVisits = Object.fromEntries(legalActions.map(action => [action.id, 0]));
    this.lastVisitDistribution = {};
    this.lastRootQ = {};
    this.lastReplySamples = 0;
    this.lastEligibleReplySamples = 0;
    this.lastReweightedSamples = 0;
    this.replyProbabilities = null;
    this.lastSimulations = 0;
    this.lastNodes = 1;
    this.lastDepthReached = 0;
    this.lastNeuralError = null;
    this.lastNeuralCoverage = emptyCoverage();

    if (legalActions.length === 1) {
      this.lastVisits[legalActions[0]!.id] = 1;
      this.lastSource = 'only-legal';
      return legalActions[0]!;
    }

    if (this.smartLeadAndSwitch && (observation.requestType === 'team' || observation.requestType === 'switch')) {
      return this.chooseSmartLeadOrSwitch(observation, legalActions);
    }

    const searchStart = performance.now();
    const signal = options?.signal;

    const finishStart = (): LegalAction | Promise<LegalAction> => {
      let worlds: unknown[] = [];
      try {
        for (let index = 0; index < this.worldCount; index++) {
          worlds.push(this.adapter.createBranch(observation, legalActions, this.rng, this.rng.next()));
        }
      } catch {
        worlds = [];
      }
      if (worlds.length === 0) return this.finishFallback(observation, legalActions, 'heuristic');

      const rootPriors = this.neuralRootPriors(observation, legalActions);
      if (isThenable(rootPriors)) {
        return Promise.resolve(rootPriors).then(priors =>
          this.search(worlds, observation, legalActions, priors, searchStart, signal),
        );
      }
      return this.search(worlds, observation, legalActions, rootPriors, searchStart, signal);
    };

    if (this.replyFromObservation) {
      try {
        const res = this.replyFromObservation.predict(observation);
        if (isThenable(res)) {
          return Promise.resolve(res).then(
            probs => {
              this.replyProbabilities = probs;
              return finishStart();
            },
            () => finishStart(),
          );
        }
        this.replyProbabilities = res;
      } catch {
        this.replyProbabilities = null;
      }
    } else if (this.replyNet) {
      const x = publicReplyFeatures(observation);
      if (x) this.replyProbabilities = this.replyNet.predict(x);
    }
    return finishStart();
  }

  private chooseSmartLeadOrSwitch(observation: Observation, legalActions: LegalAction[]): LegalAction {
    const scored: Array<{ action: LegalAction; score: number }> = [];
    for (const action of legalActions) {
      let mon: ObservedPokemon | undefined;
      if (action.targetIndex !== undefined) {
        mon = observation.self.roster.find(m => m.requestSlot === action.targetIndex)
          ?? observation.self.roster[action.targetIndex - 1];
      }
      if (!mon) {
        scored.push({ action, score: -1e5 });
        continue;
      }
      const score =
        observation.requestType === 'team'
          ? scoreLeadCandidate(mon, observation.opponent.revealed, observation.field)
          : scoreSwitchCandidate(mon, observation.opponent.active[0], observation);
      scored.push({ action, score });
    }
    let bestScore = -Infinity;
    for (const s of scored) if (s.score > bestScore) bestScore = s.score;
    const best = scored.filter(s => Math.abs(s.score - bestScore) <= 1e-6).map(s => s.action);
    const chosen = best.length > 0 ? this.rng.pick(best) : this.rng.pick(legalActions);
    this.lastVisits = Object.fromEntries(legalActions.map(action => [action.id, action.id === chosen.id ? 1 : 0]));
    this.lastSource = 'heuristic';
    return chosen;
  }

  // -- search drivers -------------------------------------------------------

  private search(
    worlds: unknown[],
    observation: Observation,
    legalActions: LegalAction[],
    rootPriors: Map<string, number> | null,
    searchStart: number,
    signal?: AbortSignal,
  ): LegalAction | Promise<LegalAction> {
    const root = newNode<unknown>(null, 0);
    root.legal = legalActions;
    const basePriors = rootPriors ?? heuristicPriors(observation, legalActions, this.weights);
    if (this.suppressT1StatusTera && observation.turn <= 1) {
      let sum = 0;
      const adj = new Map<string, number>();
      for (const action of legalActions) {
        let p = basePriors.get(action.id) ?? 0;
        if (action.tera && action.moveId) {
          const mv = ShowdownDex.moves.get(action.moveId);
          if (mv.exists && mv.category === 'Status') p *= 0.05;
        }
        adj.set(action.id, p);
        sum += p;
      }
      if (sum > 0) {
        for (const [k, v] of adj) adj.set(k, v / sum);
        root.priors = adj;
      } else {
        root.priors = basePriors;
      }
    } else {
      root.priors = basePriors;
    }
    return this.continueSearch(root, worlds, observation, legalActions, 0, searchStart, signal);
  }

  /** Runs simulations synchronously until a leaf evaluation returns a promise, then continues after it. */
  private continueSearch(
    root: MctsNode<unknown>,
    worlds: unknown[],
    observation: Observation,
    legalActions: LegalAction[],
    start: number,
    searchStart: number,
    signal?: AbortSignal,
  ): LegalAction | Promise<LegalAction> {
    for (let simulation = start; simulation < this.nodes; simulation++) {
      if (simulation >= worlds.length) {
        if (signal?.aborted) break;
        if (this.maxSearchMs !== undefined && performance.now() - searchStart >= this.maxSearchMs) break;
      }
      const worldIndex = simulation % worlds.length;
      const selection = this.selectAndExpand(root, worlds[worldIndex]!, legalActions, worldIndex);
      if (selection.failed) continue;
      const evaluation = this.evaluateLeaf(selection.leafState);
      if (isThenable(evaluation)) {
        return Promise.resolve(evaluation).then(resolved => {
          this.commitSimulation(selection, resolved);
          return this.continueSearch(root, worlds, observation, legalActions, simulation + 1, searchStart, signal);
        });
      }
      this.commitSimulation(selection, evaluation);
    }
    return this.finishSearch(root, observation, legalActions);
  }

  private commitSimulation(selection: Selection<unknown>, evaluation: LeafEvaluation): void {
    this.attachLeaf(selection.leaf, evaluation);
    this.backpropagate(selection.path, evaluation.value);
    this.lastSimulations++;
  }

  private finishSearch(root: MctsNode<unknown>, observation: Observation, legalActions: LegalAction[]): LegalAction {
    if (this.lastSimulations === 0) return this.finishFallback(observation, legalActions, 'fallback');
    const visits = new Map<string, number>(legalActions.map(action => [action.id, 0]));
    const values = new Map<string, number>();
    const worldQsByAction = new Map<string, number[]>();
    const worldAgg = new Map<string, Map<number, { v: number; s: number }>>();
    for (const [key, slots] of root.children) {
      const selfId = root.childSelf.get(key)!;
      let perWorld = worldAgg.get(selfId);
      if (!perWorld) {
        perWorld = new Map();
        worldAgg.set(selfId, perWorld);
      }
      for (const [worldIdx, child] of slots) {
        visits.set(selfId, (visits.get(selfId) ?? 0) + child.visits);
        values.set(selfId, (values.get(selfId) ?? 0) + child.valueSum);
        if (child.visits > 0) {
          const agg = perWorld.get(worldIdx) ?? { v: 0, s: 0 };
          agg.v += child.visits;
          agg.s += child.valueSum;
          perWorld.set(worldIdx, agg);
        }
      }
    }
    for (const [selfId, perWorld] of worldAgg) {
      worldQsByAction.set(
        selfId,
        [...perWorld.values()].filter(x => x.v > 0).map(x => x.s / x.v),
      );
    }

    let totalVisits = 0;
    for (const action of legalActions) {
      const v = visits.get(action.id) ?? 0;
      this.lastVisits[action.id] = v;
      totalVisits += v;
    }
    if (totalVisits === 0) {
      return this.finishFallback(observation, legalActions, 'fallback');
    }

    const switchStreak =
      this.repetitionPenalty > 0 && observation.requestType === 'move'
        ? countConsecutiveSelfSwitches(observation)
        : 0;
    const dampSwitches = switchStreak >= 2;
    const selfActive = observation.self.active[0];
    const hasSubActive = Boolean(selfActive?.volatiles?.includes('substitute'));
    const recentSubCount = observation.history
      .slice(-12)
      .filter(l => l.startsWith(`|move|${observation.player}`) && /\|Substitute(\||$)/i.test(l)).length;
    const isSubSpam = (action: LegalAction) =>
      this.repetitionPenalty > 0 &&
      action.kind === 'move' &&
      action.moveId === 'substitute' &&
      (hasSubActive || recentSubCount >= 1);
    const isT1StatusTera = (action: LegalAction) => {
      if (!this.suppressT1StatusTera || observation.turn > 1 || !action.tera || !action.moveId) return false;
      const mv = ShowdownDex.moves.get(action.moveId);
      return mv.exists && mv.category === 'Status';
    };

    const meanQ = (action: LegalAction): number => {
      const n = visits.get(action.id) ?? 0;
      let base = n > 0 ? (values.get(action.id) ?? 0) / n : 0;
      if (this.cvarWeight > 0) {
        const wqs = worldQsByAction.get(action.id) ?? [];
        if (wqs.length > 0) {
          base = cvarScore(wqs, this.cvarWeight);
        }
      }
      if (dampSwitches && action.kind === 'switch') base -= this.repetitionPenalty;
      if (isSubSpam(action)) base -= 0.25;
      if (isT1StatusTera(action)) base -= 0.35;
      return base;
    };

    for (const action of legalActions) {
      const v = visits.get(action.id) ?? 0;
      this.lastVisitDistribution[action.id] = +(v / totalVisits).toFixed(4);
      this.lastRootQ[action.id] = +(meanQ(action)).toFixed(4);
    }

    const prior = (action: LegalAction): number => root.priors?.get(action.id) ?? 0;
    if (this.cvarWeight > 0) {
      const scored = legalActions
        .filter(a => (visits.get(a.id) ?? 0) > 0)
        .map(action => ({ action, q: meanQ(action), v: visits.get(action.id) ?? 0, p: prior(action) }))
        .sort((a, b) => b.q - a.q || b.v - a.v || b.p - a.p);
      const topQ = scored[0]!.q;
      if (this.antiFarmTiebreak && observation.turn <= 3) {
        const nearTied = scored.filter(s => topQ - s.q <= 0.015).map(s => s.action);
        this.lastSource = 'mcts';
        return this.rng.pick(nearTied);
      }
      this.lastSource = 'mcts';
      return scored[0]!.action;
    }

    let best: LegalAction[] = [];
    for (const action of legalActions) {
      const incumbent = best[0];
      if (!incumbent) {
        best = [action];
        continue;
      }
      const cmp = compareRoot(action, incumbent, visits, meanQ, prior);
      if (cmp > 0) best = [action];
      else if (cmp === 0) best.push(action);
    }
    this.lastSource = 'mcts';
    return this.rng.pick(best);
  }

  private finishFallback(observation: Observation, legalActions: LegalAction[], source: MctsSource): LegalAction {
    let chosen: LegalAction;
    try {
      chosen = chooseBest(evaluateActions(observation, legalActions, this.weights), this.rng);
    } catch {
      chosen = this.rng.pick(legalActions);
    }
    this.lastVisits = Object.fromEntries(legalActions.map(action => [action.id, action.id === chosen.id ? 1 : 0]));
    this.lastSource = source;
    return chosen;
  }

  // -- selection / expansion --------------------------------------------------

  private selectAndExpand(
    root: MctsNode<unknown>,
    rootState: unknown,
    rootLegal: LegalAction[],
    worldIndex: number,
  ): Selection<unknown> {
    const path: MctsNode<unknown>[] = [root];
    let node = root;
    let state = rootState;
    for (;;) {
      if (this.adapter.terminalValue(state) !== null || node.depth >= this.maxDepth) {
        return { path, leaf: node, leafState: state, failed: false };
      }
      const kind = this.kindFor(state, node === root, rootLegal);
      if (kind === 'terminal') return { path, leaf: node, leafState: state, failed: false };

      const selfActions = node === root ? rootLegal : this.legalFor(node, state);
      const opponentActions =
        kind === 'simultaneous' || kind === 'opponent' ? this.adapter.opponentActions(state) : [];
      if (kind !== 'opponent' && selfActions.length === 0) {
        return { path, leaf: node, leafState: state, failed: false };
      }
      if (node.priors === null) {
        node.priors =
          node === root
            ? uniformPriors(rootLegal)
            : this.heuristicLeaf(state).priors ?? uniformPriors(selfActions);
      }

      const selfAction =
        kind === 'opponent' ? MCTS_PASS_ACTION : this.pickSelfAction(node, selfActions, opponentActions, kind, worldIndex);
      // Stuck in this world (every joint edge failed): credit nothing.
      if (selfAction === null) return { path, leaf: node, leafState: state, failed: true };
      const opponentAction = this.pickOpponentAction(node, selfAction, opponentActions, kind, state, worldIndex);
      if (opponentAction === null && kind !== 'self') {
        return { path, leaf: node, leafState: state, failed: true };
      }

      const edgeKey = `${selfAction.id}\u0000${(opponentAction ?? MCTS_PASS_ACTION).id}`;
      const slots = node.children.get(edgeKey);
      const existing = slots?.get(worldIndex);
      if (existing) {
        path.push(existing);
        node = existing;
        state = existing.state!;
        this.lastDepthReached = Math.max(this.lastDepthReached, node.depth);
        continue;
      }

      let nextState: unknown;
      try {
        nextState = this.adapter.step(state, selfAction, opponentAction ?? MCTS_PASS_ACTION);
      } catch {
        this.failedEdgesFor(node, worldIndex).add(edgeKey);
        return { path, leaf: node, leafState: state, failed: true };
      }
      const child = newNode(nextState, node.depth + 1);
      if (slots) slots.set(worldIndex, child);
      else node.children.set(edgeKey, new Map([[worldIndex, child]]));
      node.childSelf.set(edgeKey, selfAction.id);
      this.lastNodes++;
      this.lastDepthReached = Math.max(this.lastDepthReached, child.depth);
      path.push(child);
      return { path, leaf: child, leafState: nextState, failed: false };
    }
  }

  private pickSelfAction(
    node: MctsNode<unknown>,
    selfActions: LegalAction[],
    opponentActions: LegalAction[],
    kind: MctsDecisionKind,
    worldIndex: number,
  ): LegalAction | null {
    const failedEdges = this.failedEdgesFor(node, worldIndex);
    const available = selfActions.filter(action => {
      if (kind === 'self') return !failedEdges.has(`${action.id}\u0000`);
      return opponentActions.some(opp => !failedEdges.has(`${action.id}\u0000${opp.id}`));
    });
    if (available.length === 0) return null;

    const visitsByAction = new Map<string, number>();
    const valueByAction = new Map<string, number>();
    for (const [key, slots] of node.children) {
      const selfId = node.childSelf.get(key)!;
      for (const child of slots.values()) {
        visitsByAction.set(selfId, (visitsByAction.get(selfId) ?? 0) + child.visits);
        valueByAction.set(selfId, (valueByAction.get(selfId) ?? 0) + child.valueSum);
      }
    }
    let best: LegalAction[] = [];
    let bestScore = -Infinity;
    for (const action of available) {
      const visits = visitsByAction.get(action.id) ?? 0;
      const q = visits > 0 ? (valueByAction.get(action.id) ?? 0) / visits : 0;
      const prior = node.priors?.get(action.id) ?? 1 / available.length;
      const score = q + (this.exploration * prior * Math.sqrt(Math.max(1, node.visits))) / (1 + visits);
      if (score > bestScore + 1e-12) {
        bestScore = score;
        best = [action];
      } else if (Math.abs(score - bestScore) <= 1e-12) {
        best.push(action);
      }
    }
    return this.rng.pick(best);
  }

  private pickOpponentAction(
    node: MctsNode<unknown>,
    selfAction: LegalAction,
    opponentActions: LegalAction[],
    kind: MctsDecisionKind,
    state: unknown,
    worldIndex: number,
  ): LegalAction | null {
    if (kind === 'self') return MCTS_PASS_ACTION;
    const failedEdges = this.failedEdgesFor(node, worldIndex);
    const options = opponentActions.filter(opp => !failedEdges.has(`${selfAction.id}\u0000${opp.id}`));
    if (options.length === 0) return null;
    // Revealed-info opponent prior: moves the opponent has publicly used get
    // extra weight by estimated damage into our active. Unrevealed sampled
    // moves keep the base kind weight, so no hidden set leaks into sampling.
    let revealedDamage = new Map<string, number>();
    let selfThreatensOhko = false;
    let oppHpPercent = 100;
    try {
      const observation = this.adapter.observation(state);
      const opponentActive = observation.opponent.active[0];
      const selfActive = observation.self.active[0];
      if (opponentActive && selfActive) {
        oppHpPercent = opponentActive.hpPercent;
        const candidateMoves = this.tacticalOpponentPrior
          ? new Set([
              ...opponentActive.revealedMoves,
              ...options.filter(o => o.kind === 'move' && o.moveId).map(o => o.moveId!),
            ])
          : new Set(opponentActive.revealedMoves);
        for (const moveId of candidateMoves) {
          const percent = estimateMoveDamage({
            attacker: opponentActive,
            defender: selfActive,
            moveId,
            field: observation.field,
          }).percent;
          revealedDamage.set(
            moveId.toLowerCase().replace(/[^a-z0-9]/g, ''),
            Math.min(150, Math.max(0, percent)),
          );
        }
        if (this.opponentSetupPrior) {
          let bestSelfDmg = 0;
          for (const mv of selfActive.moves ?? selfActive.revealedMoves ?? []) {
            try {
              const d = estimateMoveDamage({
                attacker: selfActive,
                defender: opponentActive,
                moveId: mv,
                field: observation.field,
              }).percent;
              if (Number.isFinite(d) && d > bestSelfDmg) bestSelfDmg = d;
            } catch {
              // ignore unknown move
            }
          }
          selfThreatensOhko = bestSelfDmg >= oppHpPercent;
        }
      }
    } catch {
      revealedDamage = new Map();
    }
    let weights = options.map(action => {
      const base = action.kind === 'move' ? (action.tera ? 1.5 : 3) : 1;
      const moveIdNorm = action.moveId ? action.moveId.toLowerCase().replace(/[^a-z0-9]/g, '') : '';
      const damage = moveIdNorm ? (revealedDamage.get(moveIdNorm) ?? 0) : 0;
      if (this.opponentSetupPrior && action.kind === 'move' && moveIdNorm) {
        if (OPP_SETUP_MOVES.has(moveIdNorm)) {
          if (!selfThreatensOhko || oppHpPercent >= 99) {
            return base + (oppHpPercent >= 50 ? 14 : 6);
          }
        } else if (OPP_SCREEN_HAZARD_MOVES.has(moveIdNorm)) {
          if (!selfThreatensOhko || oppHpPercent >= 99) return base + 12;
        } else if (OPP_DISRUPTION_RECOVERY_MOVES.has(moveIdNorm)) {
          if (!selfThreatensOhko) return base + 8;
        }
      }
      if (this.tacticalOpponentPrior) {
        // Sharpen opponent simulation towards actual threats (KO/high-damage moves)
        return base + (damage / 8) + (damage >= 85 ? 8 : 0);
      }
      return base + damage / 15;
    });
    const activeReply = this.replyFromObservation ?? this.replyNet;
    if (node.depth === 0 && kind === 'simultaneous' && activeReply && this.replyProbabilities) {
      const blended = blendRepliesDetailed(options, weights, this.replyProbabilities, activeReply.setup, activeReply.head);
      if (blended.eligible) this.lastEligibleReplySamples++;
      if (blended.reweighted) this.lastReweightedSamples++;
      weights = blended.weights;
      this.lastReplySamples++;
    }
    const total = weights.reduce((sum, n) => sum + n, 0);
    let draw = this.rng.float() * total;
    for (let index = 0; index < options.length; index++) {
      draw -= weights[index]!;
      if (draw <= 0) return options[index]!;
    }
    return options[options.length - 1]!;
  }

  private kindFor(state: unknown, isRoot: boolean, rootLegal: LegalAction[]): MctsDecisionKind {
    if (this.adapter.terminalValue(state) !== null) return 'terminal';
    if (this.adapter.decisionKind) {
      const kind = this.adapter.decisionKind(state);
      if (kind === 'simultaneous' || kind === 'self' || kind === 'opponent' || kind === 'terminal') return kind;
    }
    const selfDecides = decides(isRoot ? rootLegal : this.adapter.legalActions(state));
    const oppDecides = decides(this.adapter.opponentActions(state));
    if (selfDecides && oppDecides) return 'simultaneous';
    if (selfDecides) return 'self';
    if (oppDecides) return 'opponent';
    return 'terminal';
  }

  private failedEdgesFor(node: MctsNode<unknown>, worldIndex: number): Set<string> {
    let failed = node.failedEdgesByWorld.get(worldIndex);
    if (!failed) {
      failed = new Set();
      node.failedEdgesByWorld.set(worldIndex, failed);
    }
    return failed;
  }

  private legalFor(node: MctsNode<unknown>, state: unknown): LegalAction[] {
    if (node.legal === null) node.legal = this.adapter.legalActions(state);
    return node.legal;
  }

  private attachLeaf(node: MctsNode<unknown>, evaluation: LeafEvaluation): void {
    if (node.legal === null) node.legal = evaluation.legal;
    if (node.priors === null && evaluation.priors !== null) node.priors = evaluation.priors;
  }

  private backpropagate(path: readonly MctsNode<unknown>[], value: number): void {
    for (const node of path) {
      node.visits++;
      node.valueSum += value;
    }
  }

  // -- leaf evaluation --------------------------------------------------------

  private countNeural(position: 'root' | 'leaf', requestType: string, outcome: keyof MctsNeuralCounts): void {
    this.lastNeuralCoverage[position][outcome]++;
    const bucket = (this.lastNeuralCoverage.byRequestType[requestType] ??= emptyCounts());
    bucket[outcome]++;
  }

  private neuralError(position: 'root' | 'leaf', requestType: string, error: unknown): void {
    this.lastNeuralError = error instanceof Error ? error.message : String(error);
    this.countNeural(position, requestType, 'errors');
  }

  /** Root priors from the evaluator, or null for heuristic priors (counted). */
  private neuralRootPriors(
    observation: Observation,
    legalActions: LegalAction[],
  ): Map<string, number> | null | PromiseLike<Map<string, number> | null> {
    if (!this.neural) return null;
    const requestType = observation.requestType;
    if (this.neuralMode === 'leaf-only' || this.neuralMode === 'leaf-value-only') {
      this.countNeural('root', requestType, 'skipped');
      return null;
    }
    if (!neuralSupports(observation, legalActions, this.neuralEncoder)) {
      this.countNeural('root', requestType, 'unsupported');
      return null;
    }
    const accept = (output: OnnxPolicyValueOutput): Map<string, number> | null => {
      try {
        const priors = this.parseNeuralOutput(output, legalActions).priors;
        this.countNeural('root', requestType, 'neural');
        return priors;
      } catch (error) {
        this.neuralError('root', requestType, error);
        return null;
      }
    };
    let output: OnnxPolicyValueOutput | PromiseLike<OnnxPolicyValueOutput>;
    try {
      output = this.neural(this.encodeBatch(observation, legalActions));
    } catch (error) {
      this.neuralError('root', requestType, error);
      return null;
    }
    if (isThenable(output)) {
      return Promise.resolve(output).then(accept, error => {
        this.neuralError('root', requestType, error);
        return null;
      });
    }
    return accept(output);
  }

  private evaluateLeaf(state: unknown): LeafEvaluation | PromiseLike<LeafEvaluation> {
    const terminal = this.adapterTerminal(state);
    if (terminal !== null) return { value: terminal, priors: null, legal: [] };
    if (!this.neural) return this.heuristicLeaf(state);

    let observation: Observation;
    let legal: LegalAction[];
    try {
      observation = this.adapter.observation(state);
      legal = this.adapter.legalActions(state);
    } catch (error) {
      if (error instanceof UnsupportedIllusion) this.countNeural('leaf', 'illusion', 'unsupported');
      else this.neuralError('leaf', 'unknown', error);
      return this.heuristicLeaf(state);
    }
    const requestType = observation.requestType;
    if (this.neuralMode === 'root-only') {
      this.countNeural('leaf', requestType, 'skipped');
      return this.heuristicLeaf(state);
    }
    if (!neuralSupports(observation, legal, this.neuralEncoder)) {
      this.countNeural('leaf', requestType, 'unsupported');
      return this.heuristicLeaf(state);
    }
    const accept = (output: OnnxPolicyValueOutput): LeafEvaluation => {
      try {
        const parsed = this.parseNeuralOutput(output, legal);
        this.countNeural('leaf', requestType, 'neural');
        // Isolate the scalar value contribution without using policy logits for expansion.
        const priors = this.neuralMode === 'leaf-value-only'
          ? heuristicPriors(observation, legal, this.weights) : parsed.priors;
        let leafValue = parsed.value;
        if (this.neuralValueWeight < 1.0) {
          const fallbackVal = this.adapter.evaluateState
            ? clamp(this.adapter.evaluateState(state), -1, 1)
            : heuristicPositionValue(observation);
          leafValue = clamp(
            this.neuralValueWeight * parsed.value + (1 - this.neuralValueWeight) * fallbackVal,
            -1,
            1,
          );
        }
        return { value: leafValue, priors, legal };
      } catch (error) {
        this.neuralError('leaf', requestType, error);
        return this.heuristicLeaf(state);
      }
    };
    let output: OnnxPolicyValueOutput | PromiseLike<OnnxPolicyValueOutput>;
    try {
      output = this.neural(this.encodeBatch(observation, legal));
    } catch (error) {
      this.neuralError('leaf', requestType, error);
      return this.heuristicLeaf(state);
    }
    if (isThenable(output)) {
      return Promise.resolve(output).then(accept, error => {
        this.neuralError('leaf', requestType, error);
        return this.heuristicLeaf(state);
      });
    }
    return accept(output);
  }

  private adapterTerminal(state: unknown): number | null {
    try {
      const value = this.adapter.terminalValue(state);
      return value === null ? null : clamp(value, -1, 1);
    } catch {
      return null;
    }
  }

  private heuristicLeaf(state: unknown): LeafEvaluation {
    let observation: Observation | null = null;
    try {
      observation = this.adapter.observation(state);
    } catch {
      observation = null;
    }
    let legal: LegalAction[] = [];
    try {
      legal = this.adapter.legalActions(state);
    } catch {
      legal = [];
    }
    if (this.adapter.evaluateState) {
      try {
        const value = this.adapter.evaluateState(state);
        if (Number.isFinite(value)) {
          return {
            value: clamp(value, -1, 1),
            priors: observation ? heuristicPriors(observation, legal, this.weights) : uniformPriors(legal),
            legal,
          };
        }
      } catch {
        // Fall through to the observation heuristic.
      }
    }
    return {
      value: observation ? heuristicPositionValue(observation) : 0,
      priors: observation ? heuristicPriors(observation, legal, this.weights) : uniformPriors(legal),
      legal,
    };
  }

  // -- neural batching --------------------------------------------------------

  private encodeBatch(observation: Observation, legalActions: LegalAction[]): OnnxPolicyValueBatch {
    const encoder = this.neuralEncoder ?? defaultNeuralEncoder(observation, legalActions, this.weights);
    const stateFeatures = [...encoder.encodeState(observation)];
    if (stateFeatures.length === 0 || !stateFeatures.every(Number.isFinite)) {
      throw new Error('neural state encoder must return non-empty finite features');
    }
    const perAction = legalActions.map(action => [...encoder.encodeAction(observation, action)]);
    const actionFeatures = perAction[0]?.length ?? 0;
    if (actionFeatures === 0 || !perAction.every(row => row.length === actionFeatures && row.every(Number.isFinite))) {
      throw new Error('neural action encoder must return same-length non-empty finite features');
    }
    const actions = new Float32Array(perAction.length * actionFeatures);
    perAction.forEach((row, index) => actions.set(row, index * actionFeatures));
    return {
      x: Float32Array.from(stateFeatures),
      actions,
      mask: new Float32Array(legalActions.length).fill(1),
      batch: 1,
      features: stateFeatures.length,
      candidates: legalActions.length,
      actionFeatures,
    };
  }

  private parseNeuralOutput(
    output: OnnxPolicyValueOutput,
    legalActions: LegalAction[],
  ): { priors: Map<string, number>; value: number } {
    const policy = [...output.policy];
    if (policy.length !== legalActions.length) {
      throw new Error(`neural policy length ${policy.length} != candidates ${legalActions.length}`);
    }
    if (!policy.every(value => Number.isFinite(value) && value >= 0)) {
      throw new Error('neural policy must be finite and non-negative');
    }
    const total = policy.reduce((sum, n) => sum + n, 0);
    if (total <= 0) throw new Error('neural policy sums to zero');
    const value = output.value[0];
    if (value === undefined || !Number.isFinite(value)) throw new Error('neural value must be finite');
    return {
      priors: new Map(legalActions.map((action, index) => [action.id, (policy[index] ?? 0) / total])),
      value: clamp(value, -1, 1),
    };
  }
}

/** Compute (1 - cvarWeight) * E[Q] + cvarWeight * CVaR_alpha[Q] (alpha = 0.25). */
export function cvarScore(worldQs: readonly number[], cvarWeight: number, alpha = 0.25): number {
  if (worldQs.length === 0) return 0;
  const mean = worldQs.reduce((s, q) => s + q, 0) / worldQs.length;
  if (cvarWeight <= 0) return mean;
  const sorted = [...worldQs].sort((a, b) => a - b);
  const tailCount = Math.max(1, Math.ceil(sorted.length * alpha));
  let tailSum = 0;
  for (let i = 0; i < tailCount; i++) tailSum += sorted[i]!;
  const cvar = tailSum / tailCount;
  return (1 - cvarWeight) * mean + cvarWeight * cvar;
}

/** Compare two root actions by risk-adjusted CVaR score across sampled worlds. */
export function selectRootWithCvar(
  a: LegalAction,
  b: LegalAction,
  worldQs: ReadonlyMap<string, readonly number[]>,
  cvarWeight: number,
  alpha = 0.25,
): number {
  return cvarScore(worldQs.get(a.id) ?? [], cvarWeight, alpha) - cvarScore(worldQs.get(b.id) ?? [], cvarWeight, alpha);
}

function compareRoot(
  a: LegalAction,
  b: LegalAction,
  visits: Map<string, number>,
  meanQ: (action: LegalAction) => number,
  prior: (action: LegalAction) => number,
): number {
  const visitDiff = (visits.get(a.id) ?? 0) - (visits.get(b.id) ?? 0);
  if (visitDiff !== 0) return visitDiff;
  const qDiff = meanQ(a) - meanQ(b);
  if (Math.abs(qDiff) > 1e-12) return qDiff;
  return prior(a) - prior(b);
}

/** Placeholder encoder pending the trained 8C.1 encoder: HP/alive state, kind/tera/score per action. */
function defaultNeuralEncoder(
  observation: Observation,
  legalActions: LegalAction[],
  weights: EvaluatorWeights,
): NeuralFeatureEncoder {
  let scores = new Map<string, number>();
  try {
    scores = new Map(evaluateActions(observation, legalActions, weights).map(score => [score.action.id, score.score]));
  } catch {
    scores = new Map();
  }
  return {
    encodeState: obs => [
      clamp((obs.self.active[0]?.hpPercent ?? 0) / 100, 0, 1),
      clamp((obs.opponent.active[0]?.hpPercent ?? 0) / 100, 0, 1),
      obs.self.roster.filter(mon => !mon.fainted).length / 6,
      obs.opponent.revealed.filter(mon => !mon.fainted).length / 6,
      clamp(obs.turn / 100, 0, 2),
      clamp(heuristicPositionValue(obs), -1, 1),
    ],
    encodeAction: (_obs, action) => [
      action.kind === 'move' ? 1 : 0,
      action.kind === 'switch' ? 1 : 0,
      action.tera ? 1 : 0,
      clamp((scores.get(action.id) ?? 0) / 100, -2, 2),
    ],
  };
}

// ---------------------------------------------------------------------------
// Showdown backend (default adapter; all simulator state stays inside it)
// ---------------------------------------------------------------------------

export interface ShowdownMctsState {
  battle: SearchBattle;
  rootObservation: Observation;
  rootChoices: ReadonlyMap<string, string> | null;
  isRoot: boolean;
  /**
   * Public protocol lines produced since the root in this branch only:
   * secret halves of `|split|` pairs and wall-clock markers are dropped.
   */
  branchLines: readonly string[];
  /** A masked entry can leave ambiguous bench evidence after switching out. */
  ambiguousIdentity?: boolean;
}

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');

/** Keep only spectator-visible lines: drop the private half of each split pair and `|t:|` markers. */
export function publicBranchLines(lines: readonly string[]): string[] {
  const out: string[] = [];
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index]!;
    if (line.startsWith('|split|')) {
      index++; // the next line is the side-private copy; the public copy follows it
      continue;
    }
    if (line.length === 0 || line.startsWith('|t:|')) continue;
    out.push(line);
  }
  return out;
}

const ENTRY_TAGS = new Set(['switch', 'drag', 'replace']);

/**
 * Add opponent Pokemon that entered publicly in this branch but are not
 * active now and were not revealed at the root (e.g. switched in and back
 * out). Species, level and gender come from the public entry line, never
 * the sampled set; moves, item and ability only from branch protocol tags.
 */
function withBranchRevealedOpponents(
  observation: Observation,
  battle: SearchBattle,
  branchLines: readonly string[],
): Observation {
  const opponentSide = battle.sides[1];
  if (!opponentSide || branchLines.length === 0) return observation;
  const known = new Set(observation.opponent.revealed.map(mon => toId(mon.species)));
  const added: ObservedPokemon[] = [];
  for (const pokemon of opponentSide.pokemon) {
    const nickname = toId(pokemon.name);
    const mine = (ident: string | undefined): boolean =>
      ident !== undefined && ident.startsWith('p2') && toId(ident.split(': ')[1] ?? '') === nickname;
    let details: string | undefined;
    const moves = new Set<string>();
    let revealedItem: string | undefined;
    let revealedAbility: string | undefined;
    let itemRemoved: boolean | undefined;
    for (const line of branchLines) {
      const [, tag = '', ident, name] = line.split('|');
      if (!mine(ident)) continue;
      if (ENTRY_TAGS.has(tag)) details = name;
      else if (tag === 'move' && name) moves.add(toId(name));
      else if (tag === '-ability' && name) revealedAbility = name;
      else if ((tag === '-item' || tag === '-enditem') && name) {
        revealedItem = name;
        itemRemoved = tag === '-enditem';
      }
    }
    if (details === undefined) continue;
    const parts = details.split(',').map(part => part.trim());
    const species = parts[0] ?? '';
    if (!species || known.has(toId(species)) || known.has(pokemon.species.id)) continue;
    const level = Number(parts.find(part => /^L\d+$/.test(part))?.slice(1) ?? 100);
    const gender = parts.find(part => part === 'M' || part === 'F') ?? '';
    const rawPercent = pokemon.maxhp > 0 ? clamp((pokemon.hp / pokemon.maxhp) * 100, 0, 100) : 0;
    const hpPercent = Math.round(rawPercent * 10) / 10;
    const terastallized = Boolean(pokemon.terastallized);
    known.add(toId(species));
    added.push({
      ident: `p2: ${pokemon.name}`,
      species,
      level,
      gender,
      hpPercent,
      hpText: `${Math.round(hpPercent)}/100${pokemon.status ? ` ${pokemon.status}` : ''}`,
      status: pokemon.status || '',
      fainted: pokemon.fainted || pokemon.hp <= 0,
      active: false,
      boosts: {},
      revealedMoves: [...moves],
      revealedItem,
      revealedAbility,
      itemRemoved,
      terastallized,
      teraType: terastallized ? (pokemon.terastallized ?? undefined) : undefined,
    });
  }
  if (added.length === 0) return observation;
  return { ...observation, opponent: { ...observation.opponent, revealed: [...observation.opponent.revealed, ...added] } };
}

interface ShowdownSideInfo {
  kind: MctsDecisionKind;
  self: LegalAction[];
  opponent: LegalAction[];
}

/**
 * Pinned-Showdown adapter. Root branches are rebuilt from the observation
 * in a freshly sampled opponent world; deeper states clone the parent
 * battle, so sibling branches never share mutable simulator state. Only
 * move-request roots are supported (the faithful position builder's
 * contract); forced switches arising after a faint are handled as
 * self/opponent decision nodes inside the tree.
 */
export class ShowdownMctsAdapter implements SimulationAdapter<ShowdownMctsState> {
  private readonly sampler: typeof sampleOpponentTeams;
  private readonly builder: typeof buildSearchPosition;
  private readonly choiceFor: typeof searchChoice;
  private readonly prior: Parameters<typeof sampleOpponentTeams>[3];
  private readonly customEvaluate?: (observation: Observation) => number;
  private readonly cache = new WeakMap<ShowdownMctsState, ShowdownSideInfo>();

  constructor(options: ShowdownMctsAdapterOptions = {}) {
    this.sampler = options.sampleOpponentTeams ?? sampleOpponentTeams;
    this.builder = options.buildSearchPosition ?? buildSearchPosition;
    this.choiceFor = options.searchChoice ?? searchChoice;
    this.prior = options.prior ?? SIMULATOR_SEARCH_PRIOR;
    this.customEvaluate = options.evaluateObservation;
  }

  createBranch(observation: Observation, legalActions: LegalAction[], rng: Prng, seed: number): ShowdownMctsState {
    if (observation.requestType !== 'move') {
      throw new Error(`Showdown MCTS adapter supports move-request roots only, got ${observation.requestType}`);
    }
    const sampled = this.sampler(observation, rng, 1, this.prior);
    const sets = sampled?.[0];
    if (!sets) throw new Error('Showdown MCTS adapter sampled no opponent world');
    const battle = this.builder(observation, sets, deriveBattleSeed(seed, 'mcts'));
    const rootChoices = new Map(legalActions.map(action => [action.id, this.choiceFor(observation, action)]));
    return { battle, rootObservation: observation, rootChoices, isRoot: true, branchLines: [] };
  }

  legalActions(state: ShowdownMctsState): LegalAction[] {
    return this.info(state).self;
  }

  opponentActions(state: ShowdownMctsState): LegalAction[] {
    return this.info(state).opponent;
  }

  decisionKind(state: ShowdownMctsState): MctsDecisionKind {
    return this.info(state).kind;
  }

  terminalValue(state: ShowdownMctsState): number | null {
    if (!state.battle.ended) return null;
    if (state.battle.winner === 'p1') return 1;
    if (state.battle.winner === 'p2') return -1;
    return 0;
  }

  evaluateState(state: ShowdownMctsState): number {
    if (this.customEvaluate) {
      try {
        const v = this.customEvaluate(this.observation(state));
        if (Number.isFinite(v)) return clamp(v, -1, 1);
      } catch {
        // fall through to heuristic sideScore
      }
    }
    const sideScore = (side: SearchBattle['sides'][number]): { hp: number; fainted: number } => {
      let hp = 0;
      let fainted = 0;
      for (const pokemon of side.pokemon) {
        if (pokemon.fainted || pokemon.hp <= 0) fainted++;
        else if (pokemon.maxhp > 0) hp += (pokemon.hp / pokemon.maxhp) * 100;
      }
      return { hp, fainted };
    };
    const self = sideScore(state.battle.sides[0]!);
    const opponent = sideScore(state.battle.sides[1]!);
    return clamp(0.5 * ((self.hp - opponent.hp) / 600) + 0.5 * (opponent.fainted - self.fainted), -1, 1);
  }

  observation(state: ShowdownMctsState): Observation {
    if (state.ambiguousIdentity) throw new UnsupportedIllusion();
    const base = battleToPublicObservation(state.battle, state.rootObservation, state.branchLines);
    return withBranchRevealedOpponents(base, state.battle, state.branchLines);
  }

  step(state: ShowdownMctsState, selfAction: LegalAction, opponentAction: LegalAction): ShowdownMctsState {
    const info = this.info(state);
    if (info.kind === 'terminal') throw new Error('cannot step a terminal Showdown state');
    const battle = this.cloneBattle(state.battle);
    const logStart = battle.log.length;
    if (info.kind === 'simultaneous' || info.kind === 'self') {
      const choice = state.isRoot ? (state.rootChoices?.get(selfAction.id) ?? selfAction.choice) : selfAction.choice;
      this.applyChoice(battle, 'p1', choice);
    }
    if (info.kind === 'simultaneous' || info.kind === 'opponent') {
      this.applyChoice(battle, 'p2', opponentAction.choice);
    }
    const lines = publicBranchLines(battle.log.slice(logStart));
    return {
      battle,
      rootObservation: state.rootObservation,
      rootChoices: null,
      isRoot: false,
      branchLines: [...state.branchLines, ...lines],
      ambiguousIdentity: state.ambiguousIdentity || Boolean(battle.sides[1]?.active[0]?.illusion)
        || lines.some(line => line.startsWith('|replace|p2')),
    };
  }

  private applyChoice(battle: SearchBattle, seat: 'p1' | 'p2', choice: string): void {
    const ok = battle.choose(seat, choice);
    const error = battle.sides[seat === 'p1' ? 0 : 1]?.choice?.error;
    if (!ok || error) throw new Error(`Showdown choice rejected for ${seat}: ${error ?? choice}`);
  }

  private cloneBattle(battle: SearchBattle): SearchBattle {
    const clone = ShowdownBattle.fromJSON(structuredClone(battle.toJSON()) as never) as SearchBattle;
    const actives = (candidate: SearchBattle): string =>
      candidate.sides.map(side => side.active[0]?.species.id ?? '').join('/');
    if (clone.turn !== battle.turn || clone.requestState !== battle.requestState || actives(clone) !== actives(battle)) {
      throw new Error('Showdown clone does not match its parent position');
    }
    return clone;
  }

  private info(state: ShowdownMctsState): ShowdownSideInfo {
    const cached = this.cache.get(state);
    if (cached) return cached;
    const computed = this.computeInfo(state);
    this.cache.set(state, computed);
    return computed;
  }

  private computeInfo(state: ShowdownMctsState): ShowdownSideInfo {
    const battle = state.battle;
    if (battle.ended || battle.requestState === 'teampreview') {
      return { kind: 'terminal', self: [], opponent: [] };
    }
    let requests: Array<ChoiceRequest | undefined> = [];
    try {
      const getter = battle as unknown as { getRequests(requestState: string): unknown };
      requests = getter.getRequests(battle.requestState) as Array<ChoiceRequest | undefined>;
    } catch {
      requests = [];
    }
    const sideActions = (request: ChoiceRequest | undefined): LegalAction[] => {
      if (!request) return [];
      try {
        return enumerateActions(request);
      } catch {
        return [];
      }
    };
    const self = sideActions(requests[0]);
    const opponent = sideActions(requests[1]);
    const selfDecides = decides(self);
    const oppDecides = decides(opponent);
    const kind: MctsDecisionKind =
      selfDecides && oppDecides
        ? 'simultaneous'
        : selfDecides
          ? 'self'
          : oppDecides
            ? 'opponent'
            : 'terminal';
    return { kind, self: kind === 'terminal' ? [] : self, opponent: kind === 'terminal' ? [] : opponent };
  }
}

export function createShowdownMctsAdapter(options: ShowdownMctsAdapterOptions = {}): ShowdownMctsAdapter {
  return new ShowdownMctsAdapter(options);
}

/** Create the interchangeable MCTS pilot. `seed` owns all of its randomness. */
export function createMcts(seed: number, options: MctsOptions = {}): MctsPolicy {
  return new MctsPolicy(new Prng(seed), options);
}

export const mcts: PolicyFactory = {
  id: MCTS_POLICY_ID,
  version: MCTS_POLICY_VERSION,
  create(seed: number): Policy {
    return createMcts(seed);
  },
};
