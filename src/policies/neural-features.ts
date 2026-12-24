import Showdown from 'pokemon-showdown';
import { extractValueFeatures, VALUE_FEATURE_NAMES } from '../data/value.js';
import type { LegalAction, Observation, ObservedPokemon } from '../engine/types.js';
import { typesOf, typeMultiplier } from './damage.js';

const { Dex } = Showdown;

/**
 * Fixed-dimension encoders for the 8C.2/3 neural rows (contract:
 * `data/runs/night-interface.md`).
 *
 * State: the 46 VALUE_FEATURE_NAMES from 8B.1, via `extractValueFeatures`.
 * Action: 14 features per legal action, computed only from the acting
 * player's observation (own request + public events) and the LegalAction
 * itself — never hidden opponent sets/items/EVs.
 */
export const NEURAL_FEATURE_NAMES: readonly string[] = VALUE_FEATURE_NAMES;
export const NEURAL_STATE_DIM = VALUE_FEATURE_NAMES.length;

export const ACTION_FEATURE_NAMES: readonly string[] = [
  'kind_move',
  'kind_switch',
  'kind_team',
  'kind_wait',
  'move_slot_scaled',
  'switch_slot_scaled',
  'is_tera',
  'move_type_eff_log2_scaled',
  'move_stab',
  'target_hp_frac',
  'target_status_severity',
  'target_fainted',
  'target_boost_pos_scaled',
  'is_struggle',
];
export const ACTION_DIM = ACTION_FEATURE_NAMES.length;

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
const clip = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const finite = (v: number): number => (Number.isFinite(v) ? v : 0);

function statusSeverity(mon: ObservedPokemon | null | undefined): number {
  if (!mon) return 0;
  switch (toId(mon.status)) {
    case 'slp':
    case 'frz':
      return 1;
    case 'par':
    case 'tox':
      return 0.8;
    case 'psn':
    case 'brn':
      return 0.6;
    default:
      return 0;
  }
}

function boostPosScaled(mon: ObservedPokemon | null | undefined): number {
  if (!mon) return 0;
  let sum = 0;
  for (const b of ['atk', 'def', 'spa', 'spd', 'spe', 'acc', 'eva']) {
    sum += Math.max(0, clip(mon.boosts[b] ?? 0, -6, 6));
  }
  return clip(sum / 12, 0, 1);
}

/**
 * State features for one decision, or null when undefined (no live active
 * on either side — team preview, forced switch after a faint, …). Callers
 * skip such decisions instead of fabricating features.
 */
export function encodeStateFeatures(observation: Observation): number[] | null {
  const selfActive = observation.self.active[0];
  const oppActive = observation.opponent.active[0];
  if (!selfActive || !oppActive) return null;
  if (selfActive.fainted || oppActive.fainted) return null;
  if (selfActive.hpPercent <= 0 || oppActive.hpPercent <= 0) return null;
  try {
    const x = extractValueFeatures(observation);
    return x.length === NEURAL_STATE_DIM && x.every(Number.isFinite) ? x : null;
  } catch {
    return null;
  }
}

function moveTypeEffLog2Scaled(observation: Observation, action: LegalAction): number {
  if (!action.moveId) return 0;
  const oppActive = observation.opponent.active[0];
  if (!oppActive) return 0;
  const move = Dex.moves.get(action.moveId);
  if (!move.exists) return 0;
  const eff = typeMultiplier(move.type, typesOf(oppActive));
  if (eff <= 0) return -1;
  return clip(Math.log2(eff) / 3, -1, 1);
}

function moveStab(observation: Observation, action: LegalAction): number {
  if (!action.moveId) return 0;
  const selfActive = observation.self.active[0];
  if (!selfActive) return 0;
  const move = Dex.moves.get(action.moveId);
  if (!move.exists) return 0;
  return typesOf(selfActive).includes(move.type) ? 1 : 0;
}

/** The Pokemon a switch/team action brings in; the active Pokemon for moves. */
function targetMon(observation: Observation, action: LegalAction): ObservedPokemon | undefined {
  if (action.kind === 'switch' || action.kind === 'team') {
    if (action.targetIndex === undefined) return undefined;
    const roster = observation.self.roster;
    // Roster order is insertion order, not request order: `targetIndex` is a
    // 1-based request slot, so resolve by `requestSlot` when slots are present.
    if (roster.some(mon => mon.requestSlot !== undefined)) {
      return roster.find(mon => mon.requestSlot === action.targetIndex);
    }
    // Slotless synthetic branch states carry no requestSlot; their roster is
    // built in side order, so position is the only available mapping.
    return roster[action.targetIndex - 1];
  }
  return observation.self.active[0];
}

export function encodeActionFeatures(observation: Observation, action: LegalAction): number[] {
  const target = targetMon(observation, action);
  const byName: Record<string, number> = {
    kind_move: action.kind === 'move' ? 1 : 0,
    kind_switch: action.kind === 'switch' ? 1 : 0,
    kind_team: action.kind === 'team' ? 1 : 0,
    kind_wait: action.kind === 'wait' || action.kind === 'pass' ? 1 : 0,
    move_slot_scaled: action.kind === 'move' ? clip((action.targetIndex ?? 0) / 4, 0, 1) : 0,
    switch_slot_scaled:
      action.kind === 'switch' || action.kind === 'team'
        ? clip((action.targetIndex ?? 0) / 6, 0, 1)
        : 0,
    is_tera: action.tera ? 1 : 0,
    move_type_eff_log2_scaled: moveTypeEffLog2Scaled(observation, action),
    move_stab: moveStab(observation, action),
    target_hp_frac: target ? clip(target.hpPercent / 100, 0, 1) : 0,
    target_status_severity: statusSeverity(target),
    target_fainted: target?.fainted ? 1 : 0,
    target_boost_pos_scaled: boostPosScaled(target),
    is_struggle: action.kind === 'move' && !action.moveId ? 1 : 0,
  };
  return ACTION_FEATURE_NAMES.map(name => finite(byName[name] ?? 0));
}

export function encodeActions(observation: Observation, legalActions: readonly LegalAction[]): number[][] {
  return legalActions.map(action => encodeActionFeatures(observation, action));
}

/**
 * Structural adapter for the concurrent MCTS worker's `NeuralFeatureEncoder`
 * (`encodeState`/`encodeAction` returning plain arrays). Unlike rollout
 * rows, an MCTS leaf encoder must always return an array, so states with
 * no live active fall back to zeros here — rollout emission still skips
 * those decisions (see `encodeStateFeatures`).
 */
export const neuralFeatureEncoder = {
  encodeState(observation: Observation): number[] {
    return encodeStateFeatures(observation) ?? new Array(NEURAL_STATE_DIM).fill(0);
  },
  encodeAction(observation: Observation, action: LegalAction): number[] {
    return encodeActionFeatures(observation, action);
  },
};
