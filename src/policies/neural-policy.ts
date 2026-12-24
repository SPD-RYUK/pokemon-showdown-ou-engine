import { existsSync } from 'node:fs';
import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy } from '../engine/types.js';
import { createMcts, type MctsOptions, type MctsPolicy } from './mcts.js';
import {
  ACTION_DIM,
  NEURAL_STATE_DIM,
  encodeActions,
  encodeStateFeatures,
  neuralFeatureEncoder,
} from './neural-features.js';
import { randomLegal } from './random-legal.js';

/**
 * ONNX neural challenger (8C.1 inference side).
 *
 * Contract (`data/runs/night-interface.md`): inputs `x` float32 [B,46],
 * `actions` float32 [B,N,14], `mask` float32 [B,N] (1=legal); outputs
 * `policy` probabilities [B,N], `value` [B,1] in [0,1]. The loader also
 * accepts positional input/output order as a fallback, but exported models
 * must use the contract names.
 */

export const NEURAL_POLICY_ID = 'neural';
export const NEURAL_POLICY_VERSION = '1.0.0';

export interface NeuralPredictInput {
  x: number[];
  actions: number[][];
  mask: number[];
}

export interface NeuralPredictOutput {
  policy: number[];
  value: number;
}

export type NeuralPredictor = (input: NeuralPredictInput) => Promise<NeuralPredictOutput> | NeuralPredictOutput;

export interface PackedNeuralInputs {
  xData: Float32Array;
  xDims: [number, number];
  actionsData: Float32Array;
  actionsDims: [number, number, number];
  maskData: Float32Array;
  maskDims: [number, number];
}

/**
 * Pack one decision as B=1 tensors per the ONNX contract. The mask defaults
 * to all-ones (every candidate legal); callers with illegal/padded
 * candidates must pass it explicitly so the model sees the real mask.
 */
export function packNeuralInputs(
  x: readonly number[],
  actions: readonly (readonly number[])[],
  mask?: readonly number[],
): PackedNeuralInputs {
  if (x.length !== NEURAL_STATE_DIM) {
    throw new Error(`packNeuralInputs: x must have ${NEURAL_STATE_DIM} features, got ${x.length}`);
  }
  const n = actions.length;
  if (mask !== undefined && mask.length !== n) {
    throw new Error(`packNeuralInputs: mask must have ${n} entries (one per action), got ${mask.length}`);
  }
  const actionsData = new Float32Array(n * ACTION_DIM);
  actions.forEach((row, i) => {
    if (row.length !== ACTION_DIM) {
      throw new Error(`packNeuralInputs: action ${i} must have ${ACTION_DIM} features, got ${row.length}`);
    }
    actionsData.set(row, i * ACTION_DIM);
  });
  return {
    xData: Float32Array.from(x),
    xDims: [1, NEURAL_STATE_DIM],
    actionsData,
    actionsDims: [1, n, ACTION_DIM],
    maskData: mask ? Float32Array.from(mask) : new Float32Array(n).fill(1),
    maskDims: [1, n],
  };
}

/**
 * Zero masked entries, clamp negatives/non-finite to 0, renormalize.
 * Throws when no positive legal mass remains (caller falls back).
 */
export function normalizeMaskedPolicy(raw: readonly number[], mask: readonly number[]): number[] {
  if (raw.length !== mask.length) {
    throw new Error(`normalizeMaskedPolicy: policy length ${raw.length} != mask length ${mask.length}`);
  }
  const out = raw.map((v, i) => {
    if (mask[i] === 0) return 0;
    return Number.isFinite(v) && v > 0 ? v : 0;
  });
  const sum = out.reduce((s, v) => s + v, 0);
  if (!(sum > 0)) throw new Error('normalizeMaskedPolicy: no positive legal probability mass');
  return out.map(v => v / sum);
}

export interface NeuralPolicyOptions {
  /** Legal fallback used on any inference/validation failure. */
  fallback?: Policy;
  /** Sample from policy probabilities instead of argmax when > 0 (temperature). */
  temperature?: number;
}

export class NeuralPolicy implements Policy {
  readonly id = NEURAL_POLICY_ID;
  readonly version = NEURAL_POLICY_VERSION;
  /** Value probability from the most recent successful inference, if any. */
  lastValue: number | null = null;
  /** Masked, renormalized policy probabilities from the last inference. */
  lastPolicy: number[] | null = null;
  /** Count of decisions served by the fallback policy. */
  fallbackCount = 0;

  private readonly fallbackPolicy: Policy;

  constructor(
    private readonly predictor: NeuralPredictor,
    private readonly rng: Prng,
    private readonly options: NeuralPolicyOptions = {},
  ) {
    this.fallbackPolicy = options.fallback ?? randomLegal.create(rng.next());
  }

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length === 0) throw new Error('NeuralPolicy: no legal actions');
    const fallbackPolicy = this.fallbackPolicy;
    const useFallback = async (): Promise<LegalAction> => {
      this.fallbackCount++;
      const chosen = await fallbackPolicy.choose(observation, legalActions);
      const legal = legalActions.find(a => a.id === chosen.id) ?? legalActions[0]!;
      return legal;
    };

    const x = encodeStateFeatures(observation);
    const actions = encodeActions(observation, legalActions);
    if (!x) return useFallback();

    let output: NeuralPredictOutput;
    try {
      output = await this.predictor({ x, actions, mask: legalActions.map(() => 1) });
    } catch {
      return useFallback();
    }

    let probs: number[];
    try {
      if (!Array.isArray(output.policy) || output.policy.length !== legalActions.length) {
        throw new Error('bad policy length');
      }
      probs = normalizeMaskedPolicy(output.policy, legalActions.map(() => 1));
    } catch {
      return useFallback();
    }

    this.lastPolicy = probs;
    this.lastValue =
      typeof output.value === 'number' && Number.isFinite(output.value)
        ? Math.min(1, Math.max(0, output.value))
        : null;

    const temperature = this.options.temperature ?? 0;
    if (temperature > 0) {
      const scaled = probs.map(p => (p > 0 ? Math.pow(p, 1 / temperature) : 0));
      const sum = scaled.reduce((s, v) => s + v, 0);
      if (sum > 0) {
        let r = this.rng.float() * sum;
        for (let i = 0; i < scaled.length; i++) {
          r -= scaled[i]!;
          if (r <= 0) return legalActions[i]!;
        }
      }
    }

    let best = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i]! > probs[best]!) best = i;
    }
    // Seeded tie-break among exact-max entries (pure wrt inputs + own PRNG).
    const tied = probs.map((p, i) => (p === probs[best] ? i : -1)).filter(i => i >= 0);
    const pick = tied.length > 1 ? tied[this.rng.int(tied.length)]! : best;
    return legalActions[pick]!;
  }
}

export function createNeuralPolicy(
  seed: number,
  predictor: NeuralPredictor,
  options: NeuralPolicyOptions = {},
): NeuralPolicy {
  return new NeuralPolicy(predictor, new Prng(seed), options);
}

// ---------------------------------------------------------------------------
// ONNX loading via onnxruntime-node (dynamically imported so fake-predictor
// tests and non-neural runs never need the native binding).
// ---------------------------------------------------------------------------

interface OrtTensorLike {
  data: Float32Array | ArrayLike<number>;
}
interface OrtSessionLike {
  inputNames: string[];
  outputNames: string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>;
}
interface OrtModuleLike {
  Tensor: new (type: string, data: Float32Array, dims: number[]) => unknown;
  InferenceSession: { create(path: string): Promise<OrtSessionLike> };
}

function pickNames(available: readonly string[], wanted: readonly string[], label: string): string[] {
  if (wanted.every(name => available.includes(name))) return [...wanted];
  if (available.length === wanted.length) return [...available]; // positional fallback
  throw new Error(
    `ONNX ${label} names [${available.join(', ')}] do not match contract [${wanted.join(', ')}]`,
  );
}

export async function loadOnnxPredictor(modelPath: string): Promise<NeuralPredictor> {
  if (!existsSync(modelPath)) {
    throw new Error(`ONNX model not found (ENOENT): ${modelPath}`);
  }
  let ort: OrtModuleLike;
  try {
    const specifier = 'onnxruntime-node';
    ort = (await import(/* @vite-ignore */ specifier)) as OrtModuleLike;
  } catch (error) {
    throw new Error(
      `onnxruntime-node is not installed; supervisor installs deps before neural rollout (model ${modelPath}): ${String(error)}`,
    );
  }
  const session = await ort.InferenceSession.create(modelPath);
  const [xName, actionsName, maskName] = pickNames(session.inputNames, ['x', 'actions', 'mask'], 'input');
  const [policyName, valueName] = pickNames(session.outputNames, ['policy', 'value'], 'output');

  return async (input: NeuralPredictInput): Promise<NeuralPredictOutput> => {
    const packed = packNeuralInputs(input.x, input.actions, input.mask);
    const feeds: Record<string, unknown> = {
      [xName!]: new ort.Tensor('float32', packed.xData, packed.xDims),
      [actionsName!]: new ort.Tensor('float32', packed.actionsData, packed.actionsDims),
      [maskName!]: new ort.Tensor('float32', packed.maskData, packed.maskDims),
    };
    const out = await session.run(feeds);
    const policyTensor = out[policyName!];
    const valueTensor = out[valueName!];
    if (!policyTensor || !valueTensor) throw new Error('ONNX session missing policy/value outputs');
    const policy = Array.from(policyTensor.data as ArrayLike<number>, Number);
    // Apply the caller's mask here too: a padded/masked model output must
    // never leak probability onto illegal actions.
    const masked = normalizeMaskedPolicy(policy.slice(0, input.mask.length), input.mask);
    const rawValue = Number(Array.from(valueTensor.data as ArrayLike<number>)[0]);
    return { policy: masked, value: rawValue };
  };
}

export async function createOnnxNeuralPolicy(
  seed: number,
  modelPath: string,
  options: NeuralPolicyOptions = {},
): Promise<NeuralPolicy> {
  const predictor = await loadOnnxPredictor(modelPath);
  return createNeuralPolicy(seed, predictor, options);
}

// ---------------------------------------------------------------------------
// Adapter for the concurrent MCTS neural evaluator (src/policies/mcts.ts):
// its batch carries Float32Array x/actions/mask plus shape fields, and its
// value output is in [-1, 1] (pilot perspective), unlike this module's
// probability value in [0, 1] — hence the 2p-1 mapping here.
// ---------------------------------------------------------------------------

export interface OnnxBatchLike {
  x: Float32Array;
  actions: Float32Array;
  mask: Float32Array;
  batch: number;
  features: number;
  candidates: number;
  actionFeatures: number;
}

export function createMctsNeuralEvaluator(
  predictor: NeuralPredictor,
): (batch: OnnxBatchLike) => Promise<{ policy: Float32Array; value: Float32Array }> {
  return async batch => {
    const { batch: B, features: F, candidates: N, actionFeatures: A } = batch;
    const policy = new Float32Array(B * N);
    const value = new Float32Array(B);
    for (let b = 0; b < B; b++) {
      const x = Array.from(batch.x.subarray(b * F, (b + 1) * F));
      const mask = Array.from(batch.mask.subarray(b * N, (b + 1) * N));
      const actions: number[][] = [];
      for (let n = 0; n < N; n++) {
        actions.push(Array.from(batch.actions.subarray((b * N + n) * A, (b * N + n + 1) * A)));
      }
      const out = await predictor({ x, actions, mask });
      const probs = normalizeMaskedPolicy(out.policy, mask);
      policy.set(probs, b * N);
      const p = Math.min(1, Math.max(0, out.value));
      value[b] = 2 * p - 1;
    }
    return { policy, value };
  };
}

/**
 * Teacher-guided MCTS: the 8B.3 search with neural priors/value from an
 * ONNX predictor, encoded with the fixed 46/14 `neuralFeatureEncoder`
 * (never the MCTS placeholder dims, which the packed contract rejects).
 * Extra `options` (backend, node/depth budgets) pass through; the neural
 * evaluator and encoder always win so the contract dims cannot drift.
 */
export function createTeacherMctsPolicy(
  seed: number,
  predictor: NeuralPredictor,
  options: MctsOptions = {},
): MctsPolicy {
  return createMcts(seed, {
    ...options,
    neural: createMctsNeuralEvaluator(predictor),
    neuralEncoder: neuralFeatureEncoder,
  });
}
