import { createHash } from 'node:crypto';
import Showdown from 'pokemon-showdown';

// Showdown is CJS: under Node ESM only the default export carries its API.
const { Dex } = Showdown;

/** Model envelope version produced by the Kaggle XGBoost export. */
export const REPLY_MODEL_VERSION = 'reply-v1' as const;
/** Laplace pseudo-count (per class) for the smoothed global switch frequency. */
export const DEFAULT_SWITCH_LAPLACE_ALPHA = 1;
/** Pseudo-rows of global prior shrunk into each species switch frequency. */
export const DEFAULT_SPECIES_PRIOR_COUNT = 10;
/** Total uniform-mixture mass spread over the move universe for conditional move smoothing. */
export const DEFAULT_MOVE_SMOOTHING_BETA = 0.01;
/** Probabilities are clipped to this range before taking logarithms. */
export const LOG_LOSS_EPSILON = 1e-15;

export interface XgbTreeNode {
  id?: number;
  nodeid?: number;
  leaf?: number;
  split?: string;
  split_condition?: number | string;
  yes?: number;
  no?: number;
  missing?: number;
  children?: XgbTreeNode[];
}

export interface ReplyModel {
  version: typeof REPLY_MODEL_VERSION;
  /** SHA-256 hex of the exact train.jsonl bytes the trees were trained on. */
  trainSha256: string;
  nFeatures: number;
  /** Parsed `get_dump(dump_format="json")` trees (string entries are parsed too). */
  trees: XgbTreeNode[];
}

export interface ReplyRow {
  battleHash: string;
  turn: number;
  side: string;
  x: number[];
  /** 1 = voluntary switch, 0 = a move was used. */
  y: 0 | 1;
  moveId: string | null;
  species: string;
  /** Conditional-on-moving move probabilities keyed by move id. */
  moveProbs: Record<string, number>;
}

export interface ReplyBaselines {
  globalSwitchProbability: number;
  speciesSwitchProbabilities: Record<string, number>;
  speciesCounts: Record<string, { rows: number; switches: number; probability: number }>;
  trainRows: number;
  trainSwitches: number;
}

export interface ReplyClassifierScore {
  jointLogLoss: number;
  switchLogLoss: number | null;
  conditionalMoveLogLoss: number | null;
  rows: number;
  switches: number;
  moves: number;
}

export interface ReplyScoreReport {
  version: typeof REPLY_MODEL_VERSION;
  trainSha256: string;
  nFeatures: number;
  nTrees: number;
  train: { rows: number; switches: number; moves: number };
  evaluation: { rows: number; switches: number; moves: number };
  parameters: {
    switchLaplaceAlpha: number;
    speciesPriorCount: number;
    moveSmoothingBeta: number;
    probabilityEpsilon: number;
  };
  moveUniverseSize: number;
  baselines: ReplyBaselines;
  classifiers: { model: ReplyClassifierScore; global: ReplyClassifierScore; species: ReplyClassifierScore };
  jointLogLoss: { model: number; global: number; species: number };
  modelJointLogLoss: number;
  globalJointLogLoss: number;
  speciesJointLogLoss: number;
  /** Shared across classifiers by construction; null when evaluation has no move rows. */
  conditionalMoveLogLoss: number | null;
  moveProbsSharedAcrossClassifiers: true;
}

export interface ScoreRepliesOptions {
  trainRows: ReplyRow[];
  evaluationRows: ReplyRow[];
  model: ReplyModel;
  moveUniverse?: string[];
  switchLaplaceAlpha?: number;
  speciesPriorCount?: number;
  moveSmoothingBeta?: number;
  /** When set, must equal model.trainSha256 (SHA-256 of the train file bytes). */
  computedTrainSha256?: string;
}

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

const isFiniteNumber = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v);

function nodeIdOf(node: XgbTreeNode, fallback: number): number {
  return node.id ?? node.nodeid ?? fallback;
}

function parseTreeEntry(entry: unknown, treeIndex: number): XgbTreeNode {
  let parsed: unknown = entry;
  if (typeof entry === 'string') {
    try {
      parsed = JSON.parse(entry);
    } catch {
      throw new Error(`trees[${treeIndex}] is not valid JSON`);
    }
  }
  if (!isRecord(parsed)) throw new Error(`trees[${treeIndex}] must be a tree node object`);
  return parsed as XgbTreeNode;
}

function validateNode(node: XgbTreeNode, nFeatures: number, path: string, depth: number): void {
  if (depth > 512) throw new Error(`${path}: tree exceeds maximum depth`);
  if (node.leaf !== undefined) {
    if (!isFiniteNumber(node.leaf)) throw new Error(`${path}: leaf must be a finite number`);
    return;
  }
  if (typeof node.split !== 'string' || !/^f\d+$/.test(node.split)) {
    throw new Error(`${path}: split must be a feature name like "f0"`);
  }
  const featureIndex = Number(node.split.slice(1));
  if (featureIndex >= nFeatures) {
    throw new Error(`${path}: split ${node.split} is out of range for nFeatures=${nFeatures}`);
  }
  const condition = typeof node.split_condition === 'string'
    ? Number(node.split_condition) : node.split_condition;
  if (!isFiniteNumber(condition) || condition === undefined) {
    throw new Error(`${path}: split_condition must be a finite number`);
  }
  if (!Array.isArray(node.children) || node.children.length < 2) {
    throw new Error(`${path}: internal node must have at least 2 children`);
  }
  const childIds = new Set(node.children.map((child, i) => {
    if (!isRecord(child)) throw new Error(`${path}: child ${i} must be a tree node object`);
    const id = (child as XgbTreeNode).id ?? (child as XgbTreeNode).nodeid;
    if (id !== undefined && (!Number.isInteger(id) || id < 0)) {
      throw new Error(`${path}: child ${i} id must be a non-negative integer`);
    }
    return nodeIdOf(child as XgbTreeNode, i);
  }));
  for (const field of ['yes', 'no', 'missing'] as const) {
    const target = node[field];
    if (target !== undefined) {
      if (!Number.isInteger(target) || !childIds.has(target)) {
        throw new Error(`${path}: ${field} branch ${String(target)} does not reference a child`);
      }
    }
  }
  node.children.forEach((child, i) => validateNode(child, nFeatures, `${path}.children[${i}]`, depth + 1));
}

/** Validate an unknown value as a reply-v1 model envelope plus XGBoost trees. */
export function parseReplyModel(raw: unknown): ReplyModel {
  if (!isRecord(raw)) throw new Error('reply model must be a JSON object');
  if (raw.version !== REPLY_MODEL_VERSION) {
    throw new Error(`reply model version must be "${REPLY_MODEL_VERSION}", got ${JSON.stringify(raw.version)}`);
  }
  if (typeof raw.trainSha256 !== 'string' || !/^[0-9a-fA-F]{64}$/.test(raw.trainSha256)) {
    throw new Error('trainSha256 must be a 64-character SHA-256 hex string');
  }
  if (!Number.isInteger(raw.nFeatures) || (raw.nFeatures as number) < 1) {
    throw new Error('nFeatures must be a positive integer');
  }
  const nFeatures = raw.nFeatures as number;
  if (!Array.isArray(raw.trees)) throw new Error('trees must be an array');
  const trees = raw.trees.map((entry, i) => {
    const tree = parseTreeEntry(entry, i);
    validateNode(tree, nFeatures, `trees[${i}]`, 0);
    return tree;
  });
  return {
    version: REPLY_MODEL_VERSION,
    trainSha256: raw.trainSha256.toLowerCase(),
    nFeatures,
    trees,
  };
}

/** Alias kept for callers that phrase model loading as validation. */
export const validateReplyModel = parseReplyModel;

function sigmoid(margin: number): number {
  if (margin >= 0) return 1 / (1 + Math.exp(-margin));
  const e = Math.exp(margin);
  return e / (1 + e);
}

function leafValue(tree: XgbTreeNode, x: readonly number[]): number {
  let node = tree;
  for (let steps = 0; steps < 10000; steps++) {
    if (node.leaf !== undefined) return node.leaf;
    const featureIndex = Number(String(node.split).slice(1));
    const value = x[featureIndex];
    const condition = Number(node.split_condition);
    const children = node.children ?? [];
    const branchTo = (target: number | undefined, fallbackIndex: number): XgbTreeNode => {
      if (target !== undefined) {
        const found = children.find((child, i) => nodeIdOf(child, i) === target);
        if (found) return found;
      }
      return children[fallbackIndex] as XgbTreeNode;
    };
    if (value === undefined || Number.isNaN(value)) {
      node = branchTo(node.missing, 0);
    } else if (Math.fround(value) < Math.fround(condition)) {
      node = branchTo(node.yes, 0);
    } else {
      node = branchTo(node.no, 1);
    }
  }
  throw new Error('tree traversal exceeded maximum steps');
}

/**
 * XGBoost binary-logistic inference. base_score is fixed at 0.5, whose logit is
 * 0, so the margin is the sum of leaf values over all trees.
 */
export function predictSwitchProbability(model: ReplyModel, x: readonly number[]): number {
  const features = [...x];
  if (features.length !== model.nFeatures) {
    throw new Error(`x length ${features.length} does not match model nFeatures ${model.nFeatures}`);
  }
  for (let i = 0; i < features.length; i++) {
    if (!isFiniteNumber(features[i])) throw new Error(`x[${i}] must be finite`);
  }
  let margin = 0;
  for (const tree of model.trees) margin += leafValue(tree, features);
  return sigmoid(margin);
}

/** Alias for {@link predictSwitchProbability}. */
export const predictReplySwitchProbability = predictSwitchProbability;

export function sha256Hex(data: string | Uint8Array): string {
  return createHash('sha256').update(data).digest('hex');
}

let cachedGen9Moves: string[] | undefined;

/** Unique move ids of the full Gen 9 dex, in dex order (unseen moves included). */
export function gen9MoveUniverse(): string[] {
  if (!cachedGen9Moves) {
    const ids = Dex.mod('gen9').moves.all().map(move => move.id);
    cachedGen9Moves = [...new Set(ids)];
  }
  return [...cachedGen9Moves];
}

/** Validate one row object and return a normalized copy. */
export function validateReplyRow(raw: unknown, label = 'row'): ReplyRow {
  if (!isRecord(raw)) throw new Error(`${label}: row must be an object`);
  if (typeof raw.battleHash !== 'string' || raw.battleHash.length === 0) {
    throw new Error(`${label}: battleHash must be a non-empty string`);
  }
  if (!Number.isInteger(raw.turn) || (raw.turn as number) < 0) {
    throw new Error(`${label}: turn must be a non-negative integer`);
  }
  if (typeof raw.side !== 'string' || raw.side.length === 0) {
    throw new Error(`${label}: side must be a non-empty string`);
  }
  if (!Array.isArray(raw.x) || !raw.x.every(isFiniteNumber)) {
    throw new Error(`${label}: x must be an array of finite numbers`);
  }
  if (raw.y !== 0 && raw.y !== 1) throw new Error(`${label}: y must be 0 or 1`);
  const y = raw.y as 0 | 1;
  let moveId: string | null;
  if (y === 1) {
    if (raw.moveId !== null && raw.moveId !== undefined) {
      throw new Error(`${label}: moveId must be null when y=1 (voluntary switch)`);
    }
    moveId = null;
  } else {
    if (typeof raw.moveId !== 'string' || raw.moveId.length === 0) {
      throw new Error(`${label}: moveId must be a non-empty string when y=0`);
    }
    moveId = raw.moveId;
  }
  if (typeof raw.species !== 'string' || raw.species.length === 0) {
    throw new Error(`${label}: species must be a non-empty string`);
  }
  if (!isRecord(raw.moveProbs) || Object.keys(raw.moveProbs).length === 0) {
    throw new Error(`${label}: moveProbs must be a non-empty object`);
  }
  const moveProbs: Record<string, number> = {};
  let sum = 0;
  for (const [key, value] of Object.entries(raw.moveProbs)) {
    if (key.length === 0 || !isFiniteNumber(value) || value < 0) {
      throw new Error(`${label}: moveProbs values must be finite and non-negative`);
    }
    moveProbs[key] = value;
    sum += value;
  }
  if (!Number.isFinite(sum) || sum <= 0) {
    throw new Error(`${label}: moveProbs must sum to a positive finite value`);
  }
  return {
    battleHash: raw.battleHash,
    turn: raw.turn as number,
    side: raw.side,
    x: [...(raw.x as number[])],
    y,
    moveId,
    species: raw.species,
    moveProbs,
  };
}

/** Parse JSONL text (blank lines skipped) into validated rows. */
export function parseReplyRows(text: string, label = 'rows'): ReplyRow[] {
  const rows: ReplyRow[] = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim().length === 0) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(lines[i]);
    } catch {
      throw new Error(`${label}:${i + 1}: invalid JSON`);
    }
    rows.push(validateReplyRow(parsed, `${label}:${i + 1}`));
  }
  return rows;
}

function checkSmoothingParams(alpha: number, priorCount: number, beta: number): void {
  if (!Number.isFinite(alpha) || alpha < 0) throw new Error('switchLaplaceAlpha must be finite and >= 0');
  if (!Number.isFinite(priorCount) || priorCount < 0) throw new Error('speciesPriorCount must be finite and >= 0');
  if (!Number.isFinite(beta) || beta < 0 || beta >= 1) throw new Error('moveSmoothingBeta must be in [0, 1)');
}

/**
 * Smoothed training switch frequencies. Global: Laplace
 * (switches + alpha) / (rows + 2*alpha). Species: shrunk toward the global
 * rate, (switches_s + priorCount * p_global) / (rows_s + priorCount), so an
 * unseen species falls back to the global rate.
 */
export function fitReplyBaselines(
  trainRows: ReplyRow[],
  options: { switchLaplaceAlpha?: number; speciesPriorCount?: number } = {},
): ReplyBaselines {
  const alpha = options.switchLaplaceAlpha ?? DEFAULT_SWITCH_LAPLACE_ALPHA;
  const priorCount = options.speciesPriorCount ?? DEFAULT_SPECIES_PRIOR_COUNT;
  if (!Number.isFinite(alpha) || alpha < 0) throw new Error('switchLaplaceAlpha must be finite and >= 0');
  if (!Number.isFinite(priorCount) || priorCount < 0) throw new Error('speciesPriorCount must be finite and >= 0');
  const switches = trainRows.filter(r => r.y === 1).length;
  const global = (switches + alpha) / (trainRows.length + 2 * alpha);
  const counts = new Map<string, { rows: number; switches: number }>();
  for (const r of trainRows) {
    const entry = counts.get(r.species) ?? { rows: 0, switches: 0 };
    entry.rows += 1;
    if (r.y === 1) entry.switches += 1;
    counts.set(r.species, entry);
  }
  const speciesSwitchProbabilities: Record<string, number> = {};
  const speciesCounts: ReplyBaselines['speciesCounts'] = {};
  for (const [species, entry] of counts) {
    const probability = (entry.switches + priorCount * global) / (entry.rows + priorCount);
    speciesSwitchProbabilities[species] = probability;
    speciesCounts[species] = { ...entry, probability };
  }
  return {
    globalSwitchProbability: global,
    speciesSwitchProbabilities,
    speciesCounts,
    trainRows: trainRows.length,
    trainSwitches: switches,
  };
}

/** Alias for {@link fitReplyBaselines}. */
export const computeReplyBaselines = fitReplyBaselines;

export function speciesSwitchProbability(baselines: ReplyBaselines, species: string): number {
  return baselines.speciesSwitchProbabilities[species] ?? baselines.globalSwitchProbability;
}

/**
 * Conditional-on-moving probability of an exact move. moveProbs are
 * renormalized over the effective universe (the given universe plus any move
 * id in moveProbs and the target move), then mixed with a uniform
 * distribution over that universe: (1 - beta) * r_m + beta / |U|. The beta
 * mass guarantees unseen dex moves a positive probability.
 */
export function conditionalMoveProbability(
  moveProbs: Record<string, number>,
  moveId: string,
  moveUniverse: string[],
  moveSmoothingBeta: number = DEFAULT_MOVE_SMOOTHING_BETA,
): number {
  if (typeof moveId !== 'string' || moveId.length === 0) throw new Error('moveId must be a non-empty string');
  if (!Number.isFinite(moveSmoothingBeta) || moveSmoothingBeta < 0 || moveSmoothingBeta >= 1) {
    throw new Error('moveSmoothingBeta must be in [0, 1)');
  }
  const universe = [...new Set([...moveUniverse, moveId, ...Object.keys(moveProbs)])]
    .filter(id => id.length > 0);
  if (universe.length === 0) throw new Error('move universe must be non-empty');
  let total = 0;
  for (const id of universe) {
    const value = moveProbs[id] ?? 0;
    if (!isFiniteNumber(value) || value < 0) throw new Error('moveProbs values must be finite and non-negative');
    total += value;
  }
  if (total <= 0) return 1 / universe.length;
  const raw = (moveProbs[moveId] ?? 0) / total;
  return (1 - moveSmoothingBeta) * raw + moveSmoothingBeta / universe.length;
}

const clipProbability = (p: number): number =>
  Math.min(Math.max(p, LOG_LOSS_EPSILON), 1 - LOG_LOSS_EPSILON);

function decisionKey(row: ReplyRow): string {
  return `${row.battleHash}\u0000${row.turn}\u0000${row.side}`;
}

function validateSplits(train: ReplyRow[], evaluation: ReplyRow[], nFeatures: number): void {
  if (train.length === 0) throw new Error('train rows must be non-empty');
  if (evaluation.length === 0) throw new Error('evaluation rows must be non-empty');
  for (const [label, rows] of [['train', train], ['evaluation', evaluation]] as const) {
    const seen = new Set<string>();
    for (const r of rows) {
      if (r.x.length !== nFeatures) {
        throw new Error(`${label} row x length ${r.x.length} does not match model nFeatures ${nFeatures}`);
      }
      const key = decisionKey(r);
      if (seen.has(key)) throw new Error(`duplicate decision ${r.battleHash} turn ${r.turn} side ${r.side} in ${label} split`);
      seen.add(key);
    }
  }
  const trainHashes = new Set(train.map(r => r.battleHash));
  for (const r of evaluation) {
    if (trainHashes.has(r.battleHash)) {
      throw new Error(`train and evaluation splits must be disjoint; overlapping battleHash ${r.battleHash}`);
    }
  }
}

/**
 * Held-out scoring. For each evaluation row the joint outcome is "switch"
 * (y=1) or the exact move used (y=0):
 *   P(switch) = p_switch,  P(move m) = (1 - p_switch) * p_cond(m)
 * p_cond is derived from the row's moveProbs and is shared unchanged across
 * the model, global-frequency and species-frequency classifiers, so joint
 * log-loss differences come only from p_switch.
 */
export function scoreReplies(options: ScoreRepliesOptions): ReplyScoreReport {
  const model = parseReplyModel(options.model);
  const alpha = options.switchLaplaceAlpha ?? DEFAULT_SWITCH_LAPLACE_ALPHA;
  const priorCount = options.speciesPriorCount ?? DEFAULT_SPECIES_PRIOR_COUNT;
  const beta = options.moveSmoothingBeta ?? DEFAULT_MOVE_SMOOTHING_BETA;
  checkSmoothingParams(alpha, priorCount, beta);
  if (options.computedTrainSha256 !== undefined
    && options.computedTrainSha256.toLowerCase() !== model.trainSha256) {
    throw new Error(
      `train hash mismatch: model trainSha256 ${model.trainSha256} != computed ${options.computedTrainSha256.toLowerCase()}`,
    );
  }
  const train = options.trainRows.map((r, i) => validateReplyRow(r, `train[${i}]`));
  const evaluation = options.evaluationRows.map((r, i) => validateReplyRow(r, `evaluation[${i}]`));
  validateSplits(train, evaluation, model.nFeatures);

  const universeSet = new Set(options.moveUniverse ?? gen9MoveUniverse());
  for (const r of evaluation) {
    for (const key of Object.keys(r.moveProbs)) universeSet.add(key);
    if (r.moveId) universeSet.add(r.moveId);
  }
  const universe = [...universeSet].filter(id => id.length > 0);
  if (universe.length === 0) throw new Error('move universe must be non-empty');

  const baselines = fitReplyBaselines(train, { switchLaplaceAlpha: alpha, speciesPriorCount: priorCount });

  const accumulators = {
    model: { joint: 0, switchLoss: 0 },
    global: { joint: 0, switchLoss: 0 },
    species: { joint: 0, switchLoss: 0 },
  };
  let conditionalSum = 0;
  let switches = 0;
  let moves = 0;

  for (const r of evaluation) {
    const pCond = r.y === 0 && r.moveId
      ? conditionalMoveProbability(r.moveProbs, r.moveId, universe, beta)
      : null;
    if (r.y === 1) switches += 1; else { moves += 1; conditionalSum += -Math.log(clipProbability(pCond as number)); }
    const probs = {
      model: predictSwitchProbability(model, r.x),
      global: baselines.globalSwitchProbability,
      species: speciesSwitchProbability(baselines, r.species),
    };
    for (const name of Object.keys(probs) as Array<keyof typeof probs>) {
      const pSwitch = probs[name];
      const jointP = r.y === 1 ? pSwitch : (1 - pSwitch) * (pCond as number);
      accumulators[name].joint += -Math.log(clipProbability(jointP));
      accumulators[name].switchLoss += -Math.log(clipProbability(r.y === 1 ? pSwitch : 1 - pSwitch));
    }
  }

  const finish = (acc: { joint: number; switchLoss: number }): ReplyClassifierScore => ({
    jointLogLoss: acc.joint / evaluation.length,
    switchLogLoss: acc.switchLoss / evaluation.length,
    conditionalMoveLogLoss: moves > 0 ? conditionalSum / moves : null,
    rows: evaluation.length,
    switches,
    moves,
  });
  const classifiers = {
    model: finish(accumulators.model),
    global: finish(accumulators.global),
    species: finish(accumulators.species),
  };
  const trainSwitches = train.filter(r => r.y === 1).length;

  return {
    version: REPLY_MODEL_VERSION,
    trainSha256: model.trainSha256,
    nFeatures: model.nFeatures,
    nTrees: model.trees.length,
    train: { rows: train.length, switches: trainSwitches, moves: train.length - trainSwitches },
    evaluation: { rows: evaluation.length, switches, moves },
    parameters: {
      switchLaplaceAlpha: alpha,
      speciesPriorCount: priorCount,
      moveSmoothingBeta: beta,
      probabilityEpsilon: LOG_LOSS_EPSILON,
    },
    moveUniverseSize: universe.length,
    baselines,
    classifiers,
    jointLogLoss: {
      model: classifiers.model.jointLogLoss,
      global: classifiers.global.jointLogLoss,
      species: classifiers.species.jointLogLoss,
    },
    modelJointLogLoss: classifiers.model.jointLogLoss,
    globalJointLogLoss: classifiers.global.jointLogLoss,
    speciesJointLogLoss: classifiers.species.jointLogLoss,
    conditionalMoveLogLoss: moves > 0 ? conditionalSum / moves : null,
    moveProbsSharedAcrossClassifiers: true,
  };
}

/** Parse train/evaluation JSONL text, verify the train hash against the model, and score. */
export function scoreReplyJsonl(input: {
  trainText: string;
  evaluationText: string;
  model: ReplyModel | unknown;
  moveUniverse?: string[];
  switchLaplaceAlpha?: number;
  speciesPriorCount?: number;
  moveSmoothingBeta?: number;
}): ReplyScoreReport {
  const model = parseReplyModel(input.model);
  const computedTrainSha256 = sha256Hex(input.trainText);
  if (computedTrainSha256 !== model.trainSha256) {
    throw new Error(
      `train hash mismatch: model trainSha256 ${model.trainSha256} != sha256(train.jsonl) ${computedTrainSha256}`,
    );
  }
  return scoreReplies({
    trainRows: parseReplyRows(input.trainText, 'train.jsonl'),
    evaluationRows: parseReplyRows(input.evaluationText, 'evaluation.jsonl'),
    model,
    moveUniverse: input.moveUniverse,
    switchLaplaceAlpha: input.switchLaplaceAlpha,
    speciesPriorCount: input.speciesPriorCount,
    moveSmoothingBeta: input.moveSmoothingBeta,
    computedTrainSha256,
  });
}
