import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Neural ONNX parity CLI (8C.1): runs a trained policy/value model under
 * onnxruntime-node and compares it against torch-recorded parity fixtures.
 *
 * Usage:
 *   npx tsx scripts/neural-parity.ts <model.onnx> <parity.json>
 *       [--tolerance <number>] [--report <path>]
 *
 * ONNX contract:
 *   inputs:  x float32 [B,F], actions float32 [B,N,A], mask float32 [B,N] (1 = legal)
 *   outputs: policy float32 [B,N] probabilities, value float32 [B,1]
 *
 * Fixtures JSON: { version: 1, trainSha256?, tolerance?,
 *                  cases: [{ x, actions, policy, value }] }
 * Cases are padded to the largest legal-action count in one batched run.
 */

export const NEURAL_PARITY_USAGE =
  'usage: npx tsx scripts/neural-parity.ts <model.onnx> <parity.json> [--tolerance <number>] [--report <path>]';
export const NEURAL_PARITY_DEFAULT_TOLERANCE = 1e-5;
export const NEURAL_POLICY_SUM_TOLERANCE = 1e-4;

export interface NeuralParityCase {
  x: number[];
  actions: number[][];
  policy: number[];
  value: number;
}

export interface NeuralParityFixtures {
  version: 1;
  trainSha256?: string;
  tolerance?: number;
  cases: NeuralParityCase[];
}

export interface NeuralBatchDims {
  batch: number;
  features: number;
  maxActions: number;
  actionFeatures: number;
}

export interface NeuralParityMetrics {
  cases: number;
  tolerance: number;
  maxPolicyError: number;
  maxValueError: number;
  maxError: number;
  maxPolicySumError: number;
  maxPaddedPolicy: number;
}

export class NeuralParityError extends Error {
  readonly metrics?: NeuralParityMetrics;

  constructor(message: string, metrics?: NeuralParityMetrics) {
    super(message);
    this.name = 'NeuralParityError';
    this.metrics = metrics;
  }
}

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);
const isFiniteNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function checkNumberArray(values: unknown, label: string): number[] {
  if (!Array.isArray(values) || values.length === 0 || !values.every(isFiniteNumber)) {
    throw new NeuralParityError(`${label} must be a non-empty array of finite numbers`);
  }
  return [...values];
}

export function parseNeuralParityFixtures(text: string): {
  fixtures: NeuralParityFixtures;
  nFeatures: number;
  nActionFeatures: number;
} {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (error) {
    throw new NeuralParityError(
      `parity fixtures: invalid JSON (${error instanceof Error ? error.message : String(error)})`,
    );
  }
  if (!isRecord(raw)) throw new NeuralParityError('parity fixtures must be a JSON object');
  if (raw.version !== 1) {
    throw new NeuralParityError(`unsupported parity fixtures version ${String(raw.version)} (expected 1)`);
  }
  if (!Array.isArray(raw.cases) || raw.cases.length === 0) {
    throw new NeuralParityError('parity fixtures cases must be a non-empty array');
  }
  if (raw.tolerance !== undefined && (!isFiniteNumber(raw.tolerance) || raw.tolerance <= 0)) {
    throw new NeuralParityError('parity fixtures tolerance must be a positive finite number');
  }
  if (raw.trainSha256 !== undefined && typeof raw.trainSha256 !== 'string') {
    throw new NeuralParityError('parity fixtures trainSha256 must be a string');
  }

  let nFeatures: number | undefined;
  let nActionFeatures: number | undefined;
  const cases: NeuralParityCase[] = raw.cases.map((entry, index) => {
    if (!isRecord(entry)) throw new NeuralParityError(`case ${index}: expected an object`);
    const x = checkNumberArray(entry.x, `case ${index}: x`);
    if (nFeatures === undefined) nFeatures = x.length;
    else if (x.length !== nFeatures) {
      throw new NeuralParityError(`case ${index}: x length ${x.length} != ${nFeatures}`);
    }
    if (!Array.isArray(entry.actions) || entry.actions.length === 0) {
      throw new NeuralParityError(`case ${index}: actions must be a non-empty array`);
    }
    const actions = entry.actions.map((action, actionIndex) =>
      checkNumberArray(action, `case ${index}: actions[${actionIndex}]`),
    );
    for (const action of actions) {
      if (nActionFeatures === undefined) nActionFeatures = action.length;
      else if (action.length !== nActionFeatures) {
        throw new NeuralParityError(
          `case ${index}: actions feature length ${action.length} != ${nActionFeatures}`,
        );
      }
    }
    const policy = checkNumberArray(entry.policy, `case ${index}: policy`);
    if (policy.length !== actions.length) {
      throw new NeuralParityError(
        `case ${index}: policy length ${policy.length} != actions length ${actions.length}`,
      );
    }
    if (policy.some((p) => p < 0)) {
      throw new NeuralParityError(`case ${index}: policy entries must be >= 0`);
    }
    if (!isFiniteNumber(entry.value) || entry.value < 0 || entry.value > 1) {
      throw new NeuralParityError(`case ${index}: value must be a finite number in [0, 1]`);
    }
    return { x, actions, policy, value: entry.value };
  });

  const fixtures: NeuralParityFixtures = {
    version: 1,
    ...(typeof raw.trainSha256 === 'string' ? { trainSha256: raw.trainSha256 } : {}),
    ...(isFiniteNumber(raw.tolerance) ? { tolerance: raw.tolerance } : {}),
    cases,
  };
  return { fixtures, nFeatures: nFeatures!, nActionFeatures: nActionFeatures! };
}

export function padNeuralBatch(cases: NeuralParityCase[]): {
  x: Float32Array;
  actions: Float32Array;
  mask: Float32Array;
  dims: NeuralBatchDims;
} {
  if (cases.length === 0) throw new NeuralParityError('cannot pad an empty batch of cases');
  const features = cases[0].x.length;
  const actionFeatures = cases[0].actions[0]?.length ?? 0;
  const maxActions = Math.max(...cases.map((c) => c.actions.length));
  const x = new Float32Array(cases.length * features);
  const actions = new Float32Array(cases.length * maxActions * actionFeatures);
  const mask = new Float32Array(cases.length * maxActions);
  cases.forEach((testCase, i) => {
    if (testCase.x.length !== features) {
      throw new NeuralParityError(`case ${i}: x length ${testCase.x.length} != ${features}`);
    }
    testCase.x.forEach((v, j) => {
      x[i * features + j] = v;
    });
    testCase.actions.forEach((action, j) => {
      if (action.length !== actionFeatures) {
        throw new NeuralParityError(`case ${i}: actions feature length ${action.length} != ${actionFeatures}`);
      }
      action.forEach((v, k) => {
        actions[(i * maxActions + j) * actionFeatures + k] = v;
      });
      mask[i * maxActions + j] = 1;
    });
  });
  return {
    x,
    actions,
    mask,
    dims: { batch: cases.length, features, maxActions, actionFeatures },
  };
}

export function checkNeuralOutputs(
  cases: NeuralParityCase[],
  outputs: { policy: ArrayLike<number>; value: ArrayLike<number> },
  dims: NeuralBatchDims,
  tolerance: number,
): NeuralParityMetrics {
  if (dims.batch !== cases.length) {
    throw new NeuralParityError(`batch size ${dims.batch} != cases ${cases.length}`);
  }
  if (outputs.policy.length !== dims.batch * dims.maxActions) {
    throw new NeuralParityError(
      `policy output length ${outputs.policy.length} != batch*maxActions ${dims.batch * dims.maxActions}`,
    );
  }
  if (outputs.value.length !== dims.batch) {
    throw new NeuralParityError(`value output length ${outputs.value.length} != batch ${dims.batch}`);
  }

  let maxPolicyError = 0;
  let maxValueError = 0;
  let maxPaddedPolicy = 0;
  let maxPolicySumError = 0;
  cases.forEach((testCase, i) => {
    let sum = 0;
    for (let j = 0; j < dims.maxActions; j++) {
      const p = outputs.policy[i * dims.maxActions + j];
      if (!Number.isFinite(p)) {
        throw new NeuralParityError(`policy[${i}][${j}] must be finite`);
      }
      if (j < testCase.policy.length) {
        sum += p;
        maxPolicyError = Math.max(maxPolicyError, Math.abs(p - testCase.policy[j]));
      } else {
        maxPaddedPolicy = Math.max(maxPaddedPolicy, Math.abs(p));
      }
    }
    maxPolicySumError = Math.max(maxPolicySumError, Math.abs(sum - 1));
    const v = outputs.value[i];
    if (!Number.isFinite(v)) throw new NeuralParityError(`value[${i}] must be finite`);
    if (v < -1e-6 || v > 1 + 1e-6) {
      throw new NeuralParityError(`value[${i}] ${v} is outside [0, 1]`);
    }
    maxValueError = Math.max(maxValueError, Math.abs(v - testCase.value));
  });

  const metrics: NeuralParityMetrics = {
    cases: cases.length,
    tolerance,
    maxPolicyError,
    maxValueError,
    maxError: Math.max(maxPolicyError, maxValueError),
    maxPolicySumError,
    maxPaddedPolicy,
  };
  if (maxPaddedPolicy > tolerance) {
    throw new NeuralParityError(
      `neural parity failure: padded policy ${maxPaddedPolicy} exceeds tolerance ${tolerance} (mask failure)`,
      metrics,
    );
  }
  if (maxPolicySumError > NEURAL_POLICY_SUM_TOLERANCE) {
    throw new NeuralParityError(
      `neural parity failure: policy row sum error ${maxPolicySumError} exceeds ${NEURAL_POLICY_SUM_TOLERANCE}`,
      metrics,
    );
  }
  if (metrics.maxError > tolerance) {
    throw new NeuralParityError(
      `neural parity failure: max error ${metrics.maxError} exceeds tolerance ${tolerance}`,
      metrics,
    );
  }
  return metrics;
}

interface CliArgs {
  modelPath: string;
  fixturesPath: string;
  tolerance?: number;
  reportPath?: string;
}

function parseCliArgs(argv: string[]): CliArgs {
  const positionals: string[] = [];
  let tolerance: number | undefined;
  let reportPath: string | undefined;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--tolerance') {
      const value = Number(argv[++i]);
      if (!Number.isFinite(value) || value <= 0) throw new NeuralParityError(NEURAL_PARITY_USAGE);
      tolerance = value;
    } else if (arg === '--report') {
      reportPath = argv[++i];
      if (!reportPath) throw new NeuralParityError(NEURAL_PARITY_USAGE);
    } else if (arg.startsWith('--')) {
      throw new NeuralParityError(NEURAL_PARITY_USAGE);
    } else {
      positionals.push(arg);
    }
  }
  if (positionals.length !== 2) throw new NeuralParityError(NEURAL_PARITY_USAGE);
  return { modelPath: positionals[0], fixturesPath: positionals[1], tolerance, reportPath };
}

function writeReport(
  reportPath: string,
  pass: boolean,
  args: CliArgs,
  metrics: NeuralParityMetrics | undefined,
  trainSha256: string | null,
  error?: string,
): void {
  const report = {
    pass,
    ...(error ? { error } : {}),
    model: args.modelPath,
    fixtures: args.fixturesPath,
    trainSha256,
    cases: metrics?.cases ?? null,
    tolerance: metrics?.tolerance ?? null,
    maxError: metrics?.maxError ?? null,
    maxPolicyError: metrics?.maxPolicyError ?? null,
    maxValueError: metrics?.maxValueError ?? null,
    maxPolicySumError: metrics?.maxPolicySumError ?? null,
    maxPaddedPolicy: metrics?.maxPaddedPolicy ?? null,
  };
  const reportDir = dirname(reportPath);
  if (reportDir && reportDir !== '.') mkdirSync(reportDir, { recursive: true });
  writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n');
}

export async function main(argv: string[]): Promise<void> {
  const args = parseCliArgs(argv);
  let trainSha256: string | null = null;
  try {
    if (!existsSync(args.modelPath)) throw new NeuralParityError(`model not found: ${args.modelPath}`);
    const { fixtures } = parseNeuralParityFixtures(readFileSync(args.fixturesPath, 'utf8'));
    trainSha256 = fixtures.trainSha256 ?? null;
    const tolerance = args.tolerance ?? fixtures.tolerance ?? NEURAL_PARITY_DEFAULT_TOLERANCE;

    const ort = await import('onnxruntime-node');
    const session = await ort.InferenceSession.create(args.modelPath);
    for (const name of ['x', 'actions', 'mask']) {
      if (!session.inputNames.includes(name)) {
        throw new NeuralParityError(`model is missing input '${name}' (has ${session.inputNames.join(', ')})`);
      }
    }
    for (const name of ['policy', 'value']) {
      if (!session.outputNames.includes(name)) {
        throw new NeuralParityError(`model is missing output '${name}' (has ${session.outputNames.join(', ')})`);
      }
    }

    const batch = padNeuralBatch(fixtures.cases);
    const results = await session.run({
      x: new ort.Tensor('float32', batch.x, [batch.dims.batch, batch.dims.features]),
      actions: new ort.Tensor('float32', batch.actions, [
        batch.dims.batch,
        batch.dims.maxActions,
        batch.dims.actionFeatures,
      ]),
      mask: new ort.Tensor('float32', batch.mask, [batch.dims.batch, batch.dims.maxActions]),
    });
    const policyTensor = results.policy;
    const valueTensor = results.value;
    if (!policyTensor || !valueTensor) throw new NeuralParityError('model returned no policy/value outputs');
    const policyDims = policyTensor.dims.join('x');
    if (policyTensor.dims.length !== 2 || policyTensor.dims[0] !== batch.dims.batch || policyTensor.dims[1] !== batch.dims.maxActions) {
      throw new NeuralParityError(`unexpected policy shape [${policyDims}]`);
    }
    if (valueTensor.dims.length !== 2 || valueTensor.dims[0] !== batch.dims.batch || valueTensor.dims[1] !== 1) {
      throw new NeuralParityError(`unexpected value shape [${valueTensor.dims.join('x')}]`);
    }

    const metrics = checkNeuralOutputs(
      fixtures.cases,
      {
        policy: policyTensor.data as unknown as ArrayLike<number>,
        value: valueTensor.data as unknown as ArrayLike<number>,
      },
      batch.dims,
      tolerance,
    );
    if (args.reportPath) writeReport(args.reportPath, true, args, metrics, trainSha256);
    console.log(
      `neural parity cases=${metrics.cases} maxError=${metrics.maxError} tolerance=${metrics.tolerance}`,
    );
  } catch (error) {
    if (args.reportPath && error instanceof NeuralParityError && error.metrics) {
      writeReport(args.reportPath, false, args, error.metrics, trainSha256, error.message);
    }
    throw error;
  }
}

const entryPoint = process.argv[1];
const isDirectRun =
  entryPoint !== undefined &&
  (resolve(entryPoint) === resolve(fileURLToPath(import.meta.url)) || entryPoint.endsWith('neural-parity.ts'));
if (isDirectRun) {
  main(process.argv.slice(2)).catch((error: unknown) => {
    const message = error instanceof Error ? error.message : String(error);
    console.error(`neural-parity: ${message}`);
    process.exit(message.startsWith('usage:') ? 2 : 1);
  });
}
