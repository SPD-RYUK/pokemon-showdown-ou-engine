import {
  LOG_LOSS_EPSILON,
  REPLY_MODEL_VERSION,
  parseReplyModel,
  predictSwitchProbability,
  sha256Hex,
  type ReplyModel,
  type XgbTreeNode,
} from './reply-model.js';

/** Model envelope version produced by the Kaggle XGBoost export for 8B. */
export const VALUE_MODEL_VERSION = 'value-v1' as const;
/** Maximum tolerated absolute error against the Kaggle parity predictions. */
export const VALUE_PARITY_TOLERANCE = 1e-6;
/** Default number of equal-width calibration bins over [0, 1]. */
export const DEFAULT_CALIBRATION_BINS = 10;
/** Default paired-bootstrap replicates (resampling battles, not rows). */
export const DEFAULT_BOOTSTRAP_REPLICATES = 2000;
/** Default bootstrap PRNG seed; scores are reproducible for a given seed. */
export const DEFAULT_BOOTSTRAP_SEED = 42;

export { sha256Hex };

/**
 * A value-v1 model is byte-for-byte the 8A reply-v1 envelope (trainSha256,
 * nFeatures, XGBoost trees) with only the version string changed, so parsing
 * and inference delegate to the reply implementation after an explicit
 * version conversion guarded on value-v1.
 */
export interface ValueModel {
  version: typeof VALUE_MODEL_VERSION;
  /** SHA-256 hex of the exact train.jsonl bytes the trees were trained on. */
  trainSha256: string;
  nFeatures: number;
  trees: XgbTreeNode[];
}

/** One pre-decision position from either player's perspective. */
export interface ValueRow {
  battleHash: string;
  turn: number;
  side: string;
  x: number[];
  /** Actual outcome from this side's perspective: 1 win, 0 loss, 0.5 tie. */
  y: 0 | 0.5 | 1;
  /** Existing heuristic estimate of this side's win probability, in [0, 1]. */
  heuristic: number;
}

export interface CalibrationBin {
  bin: number;
  lower: number;
  upper: number;
  count: number;
  meanPredicted: number | null;
  meanObserved: number | null;
}

export interface BootstrapDifference {
  /** Metric difference (model minus baseline); negative means the model is better. */
  estimate: number;
  ci95: [number, number];
}

export interface ValueScoreReport {
  version: typeof VALUE_MODEL_VERSION;
  trainSha256: string;
  nFeatures: number;
  nTrees: number;
  train: { rows: number; battles: number; wins: number; losses: number; ties: number };
  evaluation: { rows: number; battles: number; wins: number; losses: number; ties: number };
  parameters: {
    probabilityEpsilon: number;
    calibrationBins: number;
    bootstrapReplicates: number;
    bootstrapSeed: number;
  };
  metrics: {
    model: { brierScore: number; logLoss: number };
    constant: { brierScore: number; logLoss: number };
    heuristic: { brierScore: number; logLoss: number };
  };
  brierScore: { model: number; constant: number; heuristic: number };
  logLoss: { model: number; constant: number; heuristic: number };
  calibration: { ece: number; bins: CalibrationBin[] };
  bootstrap: {
    unit: 'battleHash';
    battles: number;
    replicates: number;
    seed: number;
    confidenceLevel: 0.95;
    differences: {
      logLossModelMinusConstant: BootstrapDifference;
      logLossModelMinusHeuristic: BootstrapDifference;
      brierScoreModelMinusConstant: BootstrapDifference;
      brierScoreModelMinusHeuristic: BootstrapDifference;
    };
  };
}

export interface ScoreValuesOptions {
  trainRows: ValueRow[];
  evaluationRows: ValueRow[];
  model: ValueModel | unknown;
  /** When set, must equal model.trainSha256 (SHA-256 of the train file bytes). */
  computedTrainSha256?: string;
  calibrationBins?: number;
  bootstrapReplicates?: number;
  bootstrapSeed?: number;
}

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

const isFiniteNumber = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v);

function assertValueVersion(version: unknown): void {
  if (version !== VALUE_MODEL_VERSION) {
    throw new Error(`value model version must be "${VALUE_MODEL_VERSION}", got ${JSON.stringify(version)}`);
  }
}

/** Explicit value-v1 -> reply-v1 conversion after the version guard. */
function toReplyModel(model: ValueModel): ReplyModel {
  if (!isRecord(model)) throw new Error('value model must be a JSON object');
  assertValueVersion(model.version);
  return { ...model, version: REPLY_MODEL_VERSION };
}

/** Validate an unknown value as a value-v1 model envelope plus XGBoost trees. */
export function parseValueModel(raw: unknown): ValueModel {
  if (!isRecord(raw)) throw new Error('value model must be a JSON object');
  assertValueVersion(raw.version);
  const parsed = parseReplyModel({ ...raw, version: REPLY_MODEL_VERSION });
  return {
    version: VALUE_MODEL_VERSION,
    trainSha256: parsed.trainSha256,
    nFeatures: parsed.nFeatures,
    trees: parsed.trees,
  };
}

/**
 * XGBoost binary-logistic win-probability inference for a parsed value-v1
 * model: sum of leaf values over all trees (base_score 0.5 has logit 0)
 * passed through the sigmoid. Reuses the 8A reply inference unchanged.
 */
export function predictValueProbability(model: ValueModel, x: readonly number[]): number {
  return predictSwitchProbability(toReplyModel(model), x);
}

/** Alias for {@link predictValueProbability}. */
export const predictWinProbability = predictValueProbability;

/** Validate one row object and return a normalized copy. */
export function validateValueRow(raw: unknown, label = 'row'): ValueRow {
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
  if (raw.y !== 0 && raw.y !== 0.5 && raw.y !== 1) {
    throw new Error(`${label}: y must be 0, 0.5 or 1`);
  }
  if (!isFiniteNumber(raw.heuristic) || raw.heuristic < 0 || raw.heuristic > 1) {
    throw new Error(`${label}: heuristic must be a finite probability in [0, 1]`);
  }
  return {
    battleHash: raw.battleHash,
    turn: raw.turn as number,
    side: raw.side,
    x: [...(raw.x as number[])],
    y: raw.y as 0 | 0.5 | 1,
    heuristic: raw.heuristic,
  };
}

/** Parse JSONL text (blank lines skipped) into validated rows. */
export function parseValueRows(text: string, label = 'rows'): ValueRow[] {
  const rows: ValueRow[] = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim().length === 0) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(lines[i]);
    } catch {
      throw new Error(`${label}:${i + 1}: invalid JSON`);
    }
    rows.push(validateValueRow(parsed, `${label}:${i + 1}`));
  }
  return rows;
}

/**
 * Check the Kaggle reference predictions for the first min(64, train rows)
 * training rows. Returns the maximum absolute error, or null when no
 * references are supplied (and none are required). Throws on a missing,
 * over-long or non-finite reference set, or an error above the tolerance.
 */
export function checkValueParity(
  model: ValueModel | unknown,
  trainRows: ValueRow[],
  references: number[],
  options: { require?: boolean } = {},
): number | null {
  const parsed = parseValueModel(model);
  const rows = trainRows.map((r, i) => validateValueRow(r, `train[${i}]`));
  if (!Array.isArray(references)) throw new Error('parity predictions must be an array');
  const expected = Math.min(64, rows.length);
  if (options.require && references.length !== expected) {
    throw new Error(`Missing Kaggle parity predictions: expected ${expected}, got ${references.length}`);
  }
  if (references.length > expected) {
    throw new Error(`parity predictions length ${references.length} exceeds the first ${expected} train rows`);
  }
  for (let i = 0; i < references.length; i++) {
    if (!isFiniteNumber(references[i])) throw new Error(`parity predictions[${i}] must be finite`);
  }
  if (references.length === 0) return null;
  let maxError = 0;
  for (let i = 0; i < references.length; i++) {
    const error = Math.abs(references[i]! - predictValueProbability(parsed, rows[i]!.x));
    if (error > maxError) maxError = error;
  }
  if (!(maxError <= VALUE_PARITY_TOLERANCE)) {
    throw new Error(`Kaggle parity failure: max error ${maxError} exceeds ${VALUE_PARITY_TOLERANCE}`);
  }
  return maxError;
}

function decisionKey(row: ValueRow): string {
  return `${row.battleHash}\u0000${row.turn}\u0000${row.side}`;
}

function validateSplits(train: ValueRow[], evaluation: ValueRow[], nFeatures: number): void {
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

const clipProbability = (p: number): number =>
  Math.min(Math.max(p, LOG_LOSS_EPSILON), 1 - LOG_LOSS_EPSILON);

const brierTerm = (p: number, y: number): number => (p - y) ** 2;

const logLossTerm = (p: number, y: number): number =>
  -(y * Math.log(clipProbability(p)) + (1 - y) * Math.log(clipProbability(1 - p)));

function outcomeCounts(rows: ValueRow[]): { rows: number; battles: number; wins: number; losses: number; ties: number } {
  let wins = 0;
  let losses = 0;
  let ties = 0;
  const battles = new Set<string>();
  for (const r of rows) {
    battles.add(r.battleHash);
    if (r.y === 1) wins += 1;
    else if (r.y === 0) losses += 1;
    else ties += 1;
  }
  return { rows: rows.length, battles: battles.size, wins, losses, ties };
}

/** Deterministic mulberry32 PRNG for the paired bootstrap. */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface BattleTotals {
  rows: number;
  modelLogLoss: number;
  constantLogLoss: number;
  heuristicLogLoss: number;
  modelBrier: number;
  constantBrier: number;
  heuristicBrier: number;
}

function quantile(sorted: number[], q: number): number {
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

function bootstrapDifference(
  battles: BattleTotals[],
  estimate: number,
  modelField: 'modelLogLoss' | 'modelBrier',
  baseField: 'constantLogLoss' | 'heuristicLogLoss' | 'constantBrier' | 'heuristicBrier',
  replicates: number,
  rng: () => number,
): BootstrapDifference {
  const diffs: number[] = [];
  for (let r = 0; r < replicates; r++) {
    let rows = 0;
    let modelSum = 0;
    let baseSum = 0;
    for (let i = 0; i < battles.length; i++) {
      const battle = battles[Math.floor(rng() * battles.length)]!;
      rows += battle.rows;
      modelSum += battle[modelField];
      baseSum += battle[baseField];
    }
    diffs.push((modelSum - baseSum) / rows);
  }
  diffs.sort((a, b) => a - b);
  return { estimate, ci95: [quantile(diffs, 0.025), quantile(diffs, 0.975)] };
}

/**
 * Held-out scoring on the evaluation split. The model is compared with the
 * constant 0.5 baseline and with each row's heuristic probability by Brier
 * score and log loss (ties y=0.5 contribute the fractional-label terms).
 * Calibration is reported in equal-width bins with the expected calibration
 * error, and uncertainty comes from a paired bootstrap that resamples whole
 * battles so both perspectives of a battle move together.
 */
export function scoreValues(options: ScoreValuesOptions): ValueScoreReport {
  const model = parseValueModel(options.model);
  const calibrationBins = options.calibrationBins ?? DEFAULT_CALIBRATION_BINS;
  const bootstrapReplicates = options.bootstrapReplicates ?? DEFAULT_BOOTSTRAP_REPLICATES;
  const bootstrapSeed = options.bootstrapSeed ?? DEFAULT_BOOTSTRAP_SEED;
  if (!Number.isInteger(calibrationBins) || calibrationBins < 1 || calibrationBins > 100) {
    throw new Error('calibrationBins must be a positive integer no greater than 100');
  }
  if (!Number.isInteger(bootstrapReplicates) || bootstrapReplicates < 1) {
    throw new Error('bootstrapReplicates must be a positive integer');
  }
  if (!Number.isInteger(bootstrapSeed)) {
    throw new Error('bootstrapSeed must be an integer');
  }
  if (options.computedTrainSha256 !== undefined
    && options.computedTrainSha256.toLowerCase() !== model.trainSha256) {
    throw new Error(
      `train hash mismatch: model trainSha256 ${model.trainSha256} != computed ${options.computedTrainSha256.toLowerCase()}`,
    );
  }
  const train = options.trainRows.map((r, i) => validateValueRow(r, `train[${i}]`));
  const evaluation = options.evaluationRows.map((r, i) => validateValueRow(r, `evaluation[${i}]`));
  validateSplits(train, evaluation, model.nFeatures);

  const sums = {
    modelLogLoss: 0, constantLogLoss: 0, heuristicLogLoss: 0,
    modelBrier: 0, constantBrier: 0, heuristicBrier: 0,
  };
  const byBattle = new Map<string, BattleTotals>();
  const bins: CalibrationBin[] = Array.from({ length: calibrationBins }, (_, bin) => ({
    bin,
    lower: bin / calibrationBins,
    upper: (bin + 1) / calibrationBins,
    count: 0,
    meanPredicted: null,
    meanObserved: null,
  }));
  const binPredictedSums = new Array<number>(calibrationBins).fill(0);
  const binObservedSums = new Array<number>(calibrationBins).fill(0);

  for (const r of evaluation) {
    const pModel = predictValueProbability(model, r.x);
    const terms = {
      modelLogLoss: logLossTerm(pModel, r.y),
      constantLogLoss: logLossTerm(0.5, r.y),
      heuristicLogLoss: logLossTerm(clipProbability(r.heuristic), r.y),
      modelBrier: brierTerm(pModel, r.y),
      constantBrier: brierTerm(0.5, r.y),
      heuristicBrier: brierTerm(r.heuristic, r.y),
    };
    for (const key of Object.keys(terms) as Array<keyof typeof terms>) sums[key] += terms[key];

    let battle = byBattle.get(r.battleHash);
    if (!battle) {
      battle = {
        rows: 0, modelLogLoss: 0, constantLogLoss: 0, heuristicLogLoss: 0,
        modelBrier: 0, constantBrier: 0, heuristicBrier: 0,
      };
      byBattle.set(r.battleHash, battle);
    }
    battle.rows += 1;
    battle.modelLogLoss += terms.modelLogLoss;
    battle.constantLogLoss += terms.constantLogLoss;
    battle.heuristicLogLoss += terms.heuristicLogLoss;
    battle.modelBrier += terms.modelBrier;
    battle.constantBrier += terms.constantBrier;
    battle.heuristicBrier += terms.heuristicBrier;

    const bin = Math.min(calibrationBins - 1, Math.floor(pModel * calibrationBins));
    bins[bin]!.count += 1;
    binPredictedSums[bin]! += pModel;
    binObservedSums[bin]! += r.y;
  }

  let ece = 0;
  for (const bin of bins) {
    if (bin.count === 0) continue;
    bin.meanPredicted = binPredictedSums[bin.bin]! / bin.count;
    bin.meanObserved = binObservedSums[bin.bin]! / bin.count;
    ece += (bin.count / evaluation.length) * Math.abs(bin.meanPredicted - bin.meanObserved);
  }

  const metrics = {
    model: {
      brierScore: sums.modelBrier / evaluation.length,
      logLoss: sums.modelLogLoss / evaluation.length,
    },
    constant: {
      brierScore: sums.constantBrier / evaluation.length,
      logLoss: sums.constantLogLoss / evaluation.length,
    },
    heuristic: {
      brierScore: sums.heuristicBrier / evaluation.length,
      logLoss: sums.heuristicLogLoss / evaluation.length,
    },
  };

  const battles = [...byBattle.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([, totals]) => totals);
  const rng = mulberry32(bootstrapSeed);
  const differences = {
    logLossModelMinusConstant: bootstrapDifference(
      battles, metrics.model.logLoss - metrics.constant.logLoss,
      'modelLogLoss', 'constantLogLoss', bootstrapReplicates, rng,
    ),
    logLossModelMinusHeuristic: bootstrapDifference(
      battles, metrics.model.logLoss - metrics.heuristic.logLoss,
      'modelLogLoss', 'heuristicLogLoss', bootstrapReplicates, rng,
    ),
    brierScoreModelMinusConstant: bootstrapDifference(
      battles, metrics.model.brierScore - metrics.constant.brierScore,
      'modelBrier', 'constantBrier', bootstrapReplicates, rng,
    ),
    brierScoreModelMinusHeuristic: bootstrapDifference(
      battles, metrics.model.brierScore - metrics.heuristic.brierScore,
      'modelBrier', 'heuristicBrier', bootstrapReplicates, rng,
    ),
  };

  return {
    version: VALUE_MODEL_VERSION,
    trainSha256: model.trainSha256,
    nFeatures: model.nFeatures,
    nTrees: model.trees.length,
    train: outcomeCounts(train),
    evaluation: outcomeCounts(evaluation),
    parameters: {
      probabilityEpsilon: LOG_LOSS_EPSILON,
      calibrationBins,
      bootstrapReplicates,
      bootstrapSeed,
    },
    metrics,
    brierScore: {
      model: metrics.model.brierScore,
      constant: metrics.constant.brierScore,
      heuristic: metrics.heuristic.brierScore,
    },
    logLoss: {
      model: metrics.model.logLoss,
      constant: metrics.constant.logLoss,
      heuristic: metrics.heuristic.logLoss,
    },
    calibration: { ece, bins },
    bootstrap: {
      unit: 'battleHash',
      battles: battles.length,
      replicates: bootstrapReplicates,
      seed: bootstrapSeed,
      confidenceLevel: 0.95,
      differences,
    },
  };
}

/** Parse train/evaluation JSONL text, verify the train hash against the model, and score. */
export function scoreValueJsonl(input: {
  trainText: string;
  evaluationText: string;
  model: ValueModel | unknown;
  calibrationBins?: number;
  bootstrapReplicates?: number;
  bootstrapSeed?: number;
}): ValueScoreReport {
  const model = parseValueModel(input.model);
  const computedTrainSha256 = sha256Hex(input.trainText);
  if (computedTrainSha256 !== model.trainSha256) {
    throw new Error(
      `train hash mismatch: model trainSha256 ${model.trainSha256} != sha256(train.jsonl) ${computedTrainSha256}`,
    );
  }
  return scoreValues({
    trainRows: parseValueRows(input.trainText, 'train.jsonl'),
    evaluationRows: parseValueRows(input.evaluationText, 'evaluation.jsonl'),
    model,
    computedTrainSha256,
    calibrationBins: input.calibrationBins,
    bootstrapReplicates: input.bootstrapReplicates,
    bootstrapSeed: input.bootstrapSeed,
  });
}
