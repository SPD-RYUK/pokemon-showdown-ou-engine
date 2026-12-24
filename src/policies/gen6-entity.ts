/**
 * Gen6-BeliefSeqEntityNet CPU ONNX Runtime loader, parity verifier & MCTS bridge.
 *
 * Uses single-thread ORT execution for deterministic low-latency worker calls.
 */
import { existsSync, readFileSync } from 'node:fs';
import {
  GEN6_ACTION_FLOAT_DIM,
  GEN6_ACTION_ID_DIM,
  GEN6_ENTITY_COUNT,
  GEN6_ENTITY_FLOAT_DIM,
  GEN6_ENTITY_ID_DIM,
  GEN6_GLOBAL_FLOAT_DIM,
  encodeGen6Observation,
  type Gen6EncodedDecision,
} from './gen6-features.js';
import type { LegalAction, Observation } from '../engine/types.js';
import type { NeuralFeatureEncoder, NeuralPolicyValueEvaluator } from './mcts.js';

export interface Gen6Output {
  policy: number[];
  value: number;
  reply: [number, number, number];
}

export type Gen6Predictor = (input: Gen6EncodedDecision) => Promise<Gen6Output>;

interface OrtTensorLike {
  data: Float32Array | ArrayLike<number>;
}
interface OrtSessionLike {
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>;
}
interface OrtModuleLike {
  Tensor: new (type: string, data: Float32Array | BigInt64Array, dims: number[]) => unknown;
  InferenceSession: { create(path: string, opts?: { intraOpNumThreads?: number; interOpNumThreads?: number }): Promise<OrtSessionLike> };
}

function i32ToBigInt64(arr: Int32Array): BigInt64Array {
  const out = new BigInt64Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = BigInt(arr[i]!);
  return out;
}

export async function loadGen6Onnx(
  modelPath: string,
  opts: { intraOpNumThreads?: number; interOpNumThreads?: number } = { intraOpNumThreads: 1, interOpNumThreads: 1 },
): Promise<Gen6Predictor> {
  if (!existsSync(modelPath)) {
    throw new Error(`Gen6 ONNX model not found: ${modelPath}`);
  }
  const spec = 'onnxruntime-node';
  const ort = (await import(/* @vite-ignore */ spec)) as OrtModuleLike;
  const session = await ort.InferenceSession.create(modelPath, opts);

  return async (input: Gen6EncodedDecision): Promise<Gen6Output> => {
    const n = input.numActions;
    const feeds = {
      entity_ids: new ort.Tensor('int64', i32ToBigInt64(input.entityIds), [1, GEN6_ENTITY_COUNT, GEN6_ENTITY_ID_DIM]),
      entity_floats: new ort.Tensor('float32', input.entityFloats, [1, GEN6_ENTITY_COUNT, GEN6_ENTITY_FLOAT_DIM]),
      global_floats: new ort.Tensor('float32', input.globalFloats, [1, GEN6_GLOBAL_FLOAT_DIM]),
      action_ids: new ort.Tensor('int64', i32ToBigInt64(input.actionIds), [1, n, GEN6_ACTION_ID_DIM]),
      action_floats: new ort.Tensor('float32', input.actionFloats, [1, n, GEN6_ACTION_FLOAT_DIM]),
      mask: new ort.Tensor('float32', input.mask, [1, n]),
    };
    const out = await session.run(feeds);
    const pData = out.policy!.data;
    const vData = out.value!.data;
    const rData = out.reply!.data;
    const policy = Array.from({ length: n }, (_, i) => Number(pData[i] ?? 0));
    const value = Number(vData[0] ?? 0.5);
    const reply: [number, number, number] = [Number(rData[0] ?? 0), Number(rData[1] ?? 0), Number(rData[2] ?? 0)];
    return { policy, value, reply };
  };
}

/** Verify CPU ONNX Runtime predictions match PyTorch parity fixtures within `maxTol`. */
export async function verifyGen6Parity(
  modelPath: string,
  parityPath: string,
  maxTol = 1e-4,
): Promise<{ checked: number; maxPolicyDiff: number; maxValueDiff: number; maxReplyDiff: number; passed: boolean }> {
  const doc = JSON.parse(readFileSync(parityPath, 'utf8')) as {
    fixtures: Array<{
      numActions: number;
      entityIds: number[];
      entityFloats: number[];
      globalFloats: number[];
      actionIds: number[];
      actionFloats: number[];
      mask: number[];
      policy: number[];
      value: number;
      reply: number[];
    }>;
  };
  const pred = await loadGen6Onnx(modelPath);
  let maxPolicyDiff = 0;
  let maxValueDiff = 0;
  let maxReplyDiff = 0;

  for (const fx of doc.fixtures) {
    const out = await pred({
      numActions: fx.numActions,
      entityIds: Int32Array.from(fx.entityIds),
      entityFloats: Float32Array.from(fx.entityFloats),
      globalFloats: Float32Array.from(fx.globalFloats),
      actionIds: Int32Array.from(fx.actionIds),
      actionFloats: Float32Array.from(fx.actionFloats),
      mask: Float32Array.from(fx.mask),
    });
    for (let i = 0; i < fx.numActions; i++) {
      maxPolicyDiff = Math.max(maxPolicyDiff, Math.abs(out.policy[i]! - fx.policy[i]!));
    }
    maxValueDiff = Math.max(maxValueDiff, Math.abs(out.value - fx.value));
    for (let i = 0; i < 3; i++) {
      maxReplyDiff = Math.max(maxReplyDiff, Math.abs(out.reply[i]! - fx.reply[i]!));
    }
  }
  const passed = maxPolicyDiff <= maxTol && maxValueDiff <= maxTol && maxReplyDiff <= maxTol;
  return { checked: doc.fixtures.length, maxPolicyDiff, maxValueDiff, maxReplyDiff, passed };
}

/**
 * Bridge Gen6Predictor into MCTS. Since MCTS's generic encoder interface is
 * float-only, we pack the int32 IDs losslessly inside the Float32Array (all
 * vocab IDs < 2000 << 2^24 exact integer precision in float32).
 */
export function makeGen6MctsBridge(predictor: Gen6Predictor, rating = 1850): {
  encoder: NeuralFeatureEncoder;
  evaluator: NeuralPolicyValueEvaluator;
} {
  const ENT_ID_N = GEN6_ENTITY_COUNT * GEN6_ENTITY_ID_DIM;
  const ENT_FL_N = GEN6_ENTITY_COUNT * GEN6_ENTITY_FLOAT_DIM;
  const STATE_DIM = ENT_ID_N + ENT_FL_N + GEN6_GLOBAL_FLOAT_DIM;
  const ACT_STRIDE = GEN6_ACTION_ID_DIM + GEN6_ACTION_FLOAT_DIM;
  const DUMMY: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle' }];

  const encoder: NeuralFeatureEncoder = {
    encodeState(obs: Observation): readonly number[] {
      const enc = encodeGen6Observation(obs, DUMMY, { rating });
      const out = new Float32Array(STATE_DIM);
      for (let i = 0; i < ENT_ID_N; i++) out[i] = enc.entityIds[i]!;
      out.set(enc.entityFloats, ENT_ID_N);
      out.set(enc.globalFloats, ENT_ID_N + ENT_FL_N);
      return Array.from(out);
    },
    encodeAction(obs: Observation, action: LegalAction): readonly number[] {
      const enc = encodeGen6Observation(obs, [action], { rating });
      const out = new Float32Array(ACT_STRIDE);
      for (let i = 0; i < GEN6_ACTION_ID_DIM; i++) out[i] = enc.actionIds[i]!;
      out.set(enc.actionFloats.subarray(0, GEN6_ACTION_FLOAT_DIM), GEN6_ACTION_ID_DIM);
      return Array.from(out);
    },
  };

  const evaluator: NeuralPolicyValueEvaluator = async batch => {
    const n = batch.candidates;
    const entityIds = new Int32Array(ENT_ID_N);
    for (let i = 0; i < ENT_ID_N; i++) entityIds[i] = Math.round(batch.x[i] ?? 0);
    const entityFloats = new Float32Array(batch.x.subarray(ENT_ID_N, ENT_ID_N + ENT_FL_N));
    const globalFloats = new Float32Array(batch.x.subarray(ENT_ID_N + ENT_FL_N, STATE_DIM));

    const actionIds = new Int32Array(n * GEN6_ACTION_ID_DIM);
    const actionFloats = new Float32Array(n * GEN6_ACTION_FLOAT_DIM);
    for (let a = 0; a < n; a++) {
      const src = a * ACT_STRIDE;
      for (let k = 0; k < GEN6_ACTION_ID_DIM; k++) actionIds[a * GEN6_ACTION_ID_DIM + k] = Math.round(batch.actions[src + k] ?? 0);
      actionFloats.set(
        batch.actions.subarray(src + GEN6_ACTION_ID_DIM, src + ACT_STRIDE),
        a * GEN6_ACTION_FLOAT_DIM,
      );
    }

    const out = await predictor({
      entityIds,
      entityFloats,
      globalFloats,
      actionIds,
      actionFloats,
      mask: new Float32Array(batch.mask.subarray(0, n)),
      numActions: n,
    });
    return {
      policy: Float32Array.from(out.policy),
      value: Float32Array.from([2 * out.value - 1]),
    };
  };

  return { encoder, evaluator };
}

const GEN6_SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

export function makeGen6ReplyHook(predictor: Gen6Predictor, rating = 1850) {
  const dummy: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle' }];
  return {
    setup: GEN6_SETUP_MOVES,
    predict: async (obs: Observation): Promise<number[] | null> => {
      if (!obs.self.active[0] || !obs.opponent.active[0]) return null;
      const enc = encodeGen6Observation(obs, dummy, { rating });
      const out = await predictor(enc);
      return out.reply ? [out.reply[0], out.reply[1], out.reply[2]] : null;
    },
  };
}
