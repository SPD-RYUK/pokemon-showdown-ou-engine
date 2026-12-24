import { existsSync, readFileSync } from 'node:fs';
import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy } from '../engine/types.js';
import {
  ACTION_DIM,
  ENTITY_COUNT,
  ENTITY_DIM,
  GLOBAL_DIM,
  encodeShowdownObservation,
} from './gen5-entity-features.js';
import { normalizeMaskedPolicy } from './neural-policy.js';
import { positionalHeuristic } from './positional.js';

export const GEN5_ENTITY_POLICY_ID = 'gen5-entity';
export const GEN5_ENTITY_POLICY_VERSION = '1.0.0';

export interface Gen5EntityInput {
  entities: Float32Array;
  global: Float32Array;
  actions: Float32Array;
  mask: Float32Array;
  numActions: number;
}

export interface Gen5EntityOutput {
  policy: number[];
  value: number;
  reply?: [number, number, number];
}

export type Gen5EntityPredictor = (
  input: Gen5EntityInput,
) => Promise<Gen5EntityOutput> | Gen5EntityOutput;

interface OrtTensorLike {
  data: Float32Array | ArrayLike<number>;
}
interface OrtSessionLike {
  inputNames: string[];
  outputNames: string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>;
}
interface OrtSessionOptionsLike {
  intraOpNumThreads?: number;
  interOpNumThreads?: number;
}
interface OrtModuleLike {
  Tensor: new (type: string, data: Float32Array, dims: number[]) => unknown;
  InferenceSession: { create(path: string, options?: OrtSessionOptionsLike): Promise<OrtSessionLike> };
}

function pickNames(available: readonly string[], wanted: readonly string[], label: string): string[] {
  if (wanted.every(name => available.includes(name))) return [...wanted];
  if (available.length === wanted.length) return [...available];
  throw new Error(
    `ONNX ${label} names [${available.join(', ')}] do not match contract [${wanted.join(', ')}]`,
  );
}

export interface Gen5EntityDims {
  entityDim?: number;
  globalDim?: number;
  actionDim?: number;
}

export async function loadGen5EntityOnnx(
  modelPath: string,
  sessionOptions?: OrtSessionOptionsLike,
  dims?: Gen5EntityDims,
): Promise<Gen5EntityPredictor> {
  if (!existsSync(modelPath)) {
    throw new Error(`ONNX model not found (ENOENT): ${modelPath}`);
  }
  const entDim = dims?.entityDim ?? ENTITY_DIM;
  const globDim = dims?.globalDim ?? GLOBAL_DIM;
  const actDim = dims?.actionDim ?? ACTION_DIM;
  const specifier = 'onnxruntime-node';
  const ort = (await import(/* @vite-ignore */ specifier)) as OrtModuleLike;
  const envThreads = process.env.ORT_INTRA_THREADS ? Number(process.env.ORT_INTRA_THREADS) : undefined;
  const opts: OrtSessionOptionsLike | undefined =
    sessionOptions ??
    (envThreads && Number.isFinite(envThreads) && envThreads > 0
      ? { intraOpNumThreads: envThreads, interOpNumThreads: 1 }
      : undefined);
  const session = opts
    ? await ort.InferenceSession.create(modelPath, opts)
    : await ort.InferenceSession.create(modelPath);
  const [entitiesName, globalName, actionsName, maskName] = pickNames(
    session.inputNames,
    ['entities', 'global_state', 'actions', 'mask'],
    'input',
  );
  const [policyName, valueName] = pickNames(session.outputNames, ['policy', 'value'], 'output');
  const replyName = session.outputNames.includes('reply') ? 'reply' : null;

  return async (input: Gen5EntityInput): Promise<Gen5EntityOutput> => {
    const n = input.numActions;
    if (input.entities.length !== ENTITY_COUNT * entDim) {
      throw new Error(`entities length ${input.entities.length} != ${ENTITY_COUNT * entDim}`);
    }
    if (input.global.length !== globDim) {
      throw new Error(`global length ${input.global.length} != ${globDim}`);
    }
    if (input.actions.length !== n * actDim) {
      throw new Error(`actions length ${input.actions.length} != ${n * actDim}`);
    }
    if (input.mask.length !== n) {
      throw new Error(`mask length ${input.mask.length} != ${n}`);
    }

    const feeds: Record<string, unknown> = {
      [entitiesName!]: new ort.Tensor('float32', input.entities, [1, ENTITY_COUNT, entDim]),
      [globalName!]: new ort.Tensor('float32', input.global, [1, globDim]),
      [actionsName!]: new ort.Tensor('float32', input.actions, [1, n, actDim]),
      [maskName!]: new ort.Tensor('float32', input.mask, [1, n]),
    };
    const out = await session.run(feeds);
    const policyTensor = out[policyName!];
    const valueTensor = out[valueName!];
    if (!policyTensor || !valueTensor) {
      throw new Error('ONNX session missing policy/value outputs');
    }

    const rawPolicy = Array.from(policyTensor.data as ArrayLike<number>, Number);
    const masked = normalizeMaskedPolicy(rawPolicy.slice(0, n), Array.from(input.mask));
    const rawValue = Number(Array.from(valueTensor.data as ArrayLike<number>)[0]);
    const value = Number.isFinite(rawValue) ? Math.min(1, Math.max(0, rawValue)) : 0.5;
    let reply: [number, number, number] | undefined;
    if (replyName && out[replyName]) {
      const rr = Array.from(out[replyName]!.data as ArrayLike<number>, Number);
      if (rr.length >= 3 && rr.slice(0, 3).every(Number.isFinite)) {
        reply = [
          Math.min(1, Math.max(0, rr[0]!)),
          Math.min(1, Math.max(0, rr[1]!)),
          Math.min(1, Math.max(0, rr[2]!)),
        ];
      }
    }
    return reply ? { policy: masked, value, reply } : { policy: masked, value };
  };
}

export interface Gen5EntityPolicyOptions {
  fallback?: Policy;
  temperature?: number;
}

export class Gen5EntityPolicy implements Policy {
  readonly id = GEN5_ENTITY_POLICY_ID;
  readonly version = GEN5_ENTITY_POLICY_VERSION;

  lastValue: number | null = null;
  lastPolicy: number[] | null = null;
  lastSource: 'gen5-entity' | 'heuristic' | 'fallback' | 'only-legal' | null = null;
  fallbackCount = 0;

  private readonly rng: Prng;
  private readonly fallbackPolicy: Policy;
  private readonly temperature: number;

  constructor(
    private readonly predictor: Gen5EntityPredictor,
    seed: number,
    options: Gen5EntityPolicyOptions = {},
  ) {
    this.rng = new Prng(seed);
    this.fallbackPolicy = options.fallback ?? positionalHeuristic.create(seed ^ 0x9e37);
    this.temperature = options.temperature ?? 0;
  }

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length === 0) throw new Error('Gen5EntityPolicy: no legal actions');
    this.lastPolicy = null;
    this.lastValue = null;

    if (legalActions.length === 1) {
      this.lastSource = 'only-legal';
      return legalActions[0]!;
    }
    if (
      observation.requestType === 'team' ||
      observation.requestType === 'wait' ||
      !observation.opponent.active[0]
    ) {
      this.lastSource = 'heuristic';
      return await this.fallbackPolicy.choose(observation, legalActions);
    }

    const useFallback = async (): Promise<LegalAction> => {
      this.fallbackCount++;
      this.lastSource = 'fallback';
      const chosen = await this.fallbackPolicy.choose(observation, legalActions);
      return legalActions.find(a => a.id === chosen.id) ?? legalActions[0]!;
    };

    try {
      const encoded = encodeShowdownObservation(observation, legalActions);
      const out = await this.predictor(encoded);
      if (!Array.isArray(out.policy) || out.policy.length !== legalActions.length) {
        return await useFallback();
      }
      const probs = normalizeMaskedPolicy(out.policy, Array.from(encoded.mask));
      this.lastPolicy = probs;
      this.lastValue = Number.isFinite(out.value) ? Math.min(1, Math.max(0, out.value)) : null;
      this.lastSource = 'gen5-entity';

      if (this.temperature > 0) {
        const scaled = probs.map(p => (p > 0 ? Math.pow(p, 1 / this.temperature) : 0));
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
      const tied = probs.map((p, i) => (p === probs[best] ? i : -1)).filter(i => i >= 0);
      const pick = tied.length > 1 ? tied[this.rng.int(tied.length)]! : best;
      return legalActions[pick]!;
    } catch {
      return await useFallback();
    }
  }
}

export async function createGen5EntityPolicy(
  seed: number,
  modelPath: string,
  options: Gen5EntityPolicyOptions = {},
): Promise<Gen5EntityPolicy> {
  const predictor = await loadGen5EntityOnnx(modelPath);
  return new Gen5EntityPolicy(predictor, seed, options);
}

export interface Gen5EntityParityCase {
  tag?: string;
  entities: number[][];
  global: number[];
  actions: number[][];
  mask: number[];
  policy: number[];
  value: number;
  reply?: number[];
}

export interface Gen5EntityParityReport {
  ok: boolean;
  cases: number;
  tolerance: number;
  maxPolicyError: number;
  maxValueError: number;
  maxReplyError: number;
  maxIllegalActionMass: number;
  maxError: number;
  byTag: Record<string, { count: number; maxError: number }>;
}

export async function verifyGen5EntityParity(
  modelPath: string,
  parityPath: string,
  tolerance = 1e-5,
  dims?: Gen5EntityDims,
): Promise<Gen5EntityParityReport> {
  const entDim = dims?.entityDim ?? ENTITY_DIM;
  const actDim = dims?.actionDim ?? ACTION_DIM;
  const predictor = await loadGen5EntityOnnx(modelPath, undefined, dims);
  const raw = JSON.parse(readFileSync(parityPath, 'utf8')) as {
    cases: Gen5EntityParityCase[];
  };
  let maxPolicyError = 0;
  let maxValueError = 0;
  let maxReplyError = 0;
  let maxIllegalActionMass = 0;
  const byTag: Record<string, { count: number; maxError: number }> = {};

  for (const c of raw.cases) {
    const n = c.actions.length;
    const entities = new Float32Array(ENTITY_COUNT * entDim);
    for (let i = 0; i < ENTITY_COUNT; i++) {
      const row = c.entities[i] ?? [];
      entities.set(row, i * entDim);
    }
    const global = Float32Array.from(c.global);
    const actions = new Float32Array(n * actDim);
    for (let i = 0; i < n; i++) {
      actions.set(c.actions[i] ?? [], i * actDim);
    }
    const mask = Float32Array.from(c.mask);
    const out = await predictor({ entities, global, actions, mask, numActions: n });
    let caseMaxErr = 0;
    let illegalMass = 0;
    for (let i = 0; i < n; i++) {
      const p = out.policy[i] ?? 0;
      const err = Math.abs(p - (c.policy[i] ?? 0));
      if (err > maxPolicyError) maxPolicyError = err;
      if (err > caseMaxErr) caseMaxErr = err;
      if ((c.mask[i] ?? 0) < 0.5) illegalMass += p;
    }
    if (illegalMass > maxIllegalActionMass) maxIllegalActionMass = illegalMass;
    const vErr = Math.abs(out.value - c.value);
    if (vErr > maxValueError) maxValueError = vErr;
    if (vErr > caseMaxErr) caseMaxErr = vErr;

    if (c.reply && out.reply) {
      for (let i = 0; i < 3; i++) {
        const rErr = Math.abs((out.reply[i] ?? 0) - (c.reply[i] ?? 0));
        if (rErr > maxReplyError) maxReplyError = rErr;
        if (rErr > caseMaxErr) caseMaxErr = rErr;
      }
    }

    const tag = c.tag ?? 'default';
    const prev = byTag[tag] ?? { count: 0, maxError: 0 };
    prev.count++;
    prev.maxError = Math.max(prev.maxError, caseMaxErr);
    byTag[tag] = prev;
  }

  const maxError = Math.max(maxPolicyError, maxValueError, maxReplyError);
  return {
    ok: maxError <= tolerance && maxIllegalActionMass <= 1e-6,
    cases: raw.cases.length,
    tolerance,
    maxPolicyError,
    maxValueError,
    maxReplyError,
    maxIllegalActionMass,
    maxError,
    byTag,
  };
}
