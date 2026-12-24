import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  checkNeuralOutputs,
  padNeuralBatch,
  parseNeuralParityFixtures,
} from '../scripts/neural-parity.js';

// --- Minimal hand-built ONNX model (opset 12) for end-to-end CLI tests -------
// Contract: x[B,2], actions[B,N,3], mask[B,N] -> policy[B,N], value[B,1].
//   policy = masked_softmax(actions @ Wa + x @ Wx)
//   value  = sigmoid(x @ Wv + bv)
// Building the model here keeps the parity CLI testable without python
// torch/onnx; the expectations below mirror these exact weights in float64.
const WX = [0.3, -0.2];
const WA = [1, 0, -1];
const WV = [0.7, 0.1];
const BV = 0.05;

function varint(value: number): number[] {
  let n = value >>> 0;
  const out: number[] = [];
  do {
    let byte = n & 0x7f;
    n = n >>> 7;
    if (n > 0) byte |= 0x80;
    out.push(byte);
  } while (n > 0);
  return out;
}
const tag = (field: number, wire: number) => varint((field << 3) | wire);
const vfield = (field: number, value: number): number[] => [...tag(field, 0), ...varint(value)];
function sfield(field: number, payload: string | number[] | Buffer): number[] {
  const bytes = typeof payload === 'string' ? [...Buffer.from(payload, 'utf8')] : [...payload];
  return [...tag(field, 2), ...varint(bytes.length), ...bytes];
}
function tensorProto(name: string, dims: number[], data: number[]): number[] {
  const raw: number[] = [];
  for (const v of data) {
    const buf = Buffer.alloc(4);
    buf.writeFloatLE(v, 0);
    raw.push(...buf);
  }
  const packedDims = dims.flatMap((d) => varint(d));
  return [
    ...tag(1, 2),
    ...varint(packedDims.length),
    ...packedDims,
    ...vfield(2, 1),
    ...sfield(8, name),
    ...sfield(9, raw),
  ];
}
function valueInfo(name: string, shape: Array<number | string>): number[] {
  const dims: number[] = [];
  for (const d of shape) dims.push(...sfield(1, typeof d === 'string' ? sfield(2, d) : vfield(1, d)));
  const tensorType = [...vfield(1, 1), ...sfield(2, dims)];
  const typeProto = sfield(1, tensorType);
  return [...sfield(1, name), ...sfield(2, typeProto)];
}
const attrInt = (name: string, v: number) => [...sfield(1, name), ...vfield(20, 2), ...vfield(3, v)];
const attrInts = (name: string, vals: number[]) => {
  const packed = vals.flatMap((v) => varint(v));
  return [...sfield(1, name), ...vfield(20, 7), ...tag(8, 2), ...varint(packed.length), ...packed];
};
function node(op: string, inputs: string[], outputs: string[], attrs: number[][] = []): number[] {
  return [
    ...inputs.flatMap((i) => sfield(1, i)),
    ...outputs.flatMap((o) => sfield(2, o)),
    ...sfield(4, op),
    ...attrs.flatMap((a) => sfield(5, a)),
  ];
}

function tinyModelBytes(): Buffer {
  const nodes = [
    node('MatMul', ['x', 'Wx'], ['xt']),
    node('Mul', ['actions', 'Wa'], ['aprod']),
    node('ReduceSum', ['aprod'], ['ascores'], [attrInts('axes', [2]), attrInt('keepdims', 0)]),
    node('Add', ['ascores', 'xt'], ['logits0']),
    node('Sub', ['mask', 'one'], ['m1']),
    node('Mul', ['m1', 'big'], ['pen']),
    node('Add', ['logits0', 'pen'], ['logits']),
    node('Softmax', ['logits'], ['policy'], [attrInt('axis', 1)]),
    node('MatMul', ['x', 'Wv'], ['v0']),
    node('Add', ['v0', 'bv'], ['v1']),
    node('Sigmoid', ['v1'], ['value']),
  ];
  const initializers = [
    tensorProto('Wx', [2, 1], WX),
    tensorProto('Wa', [1, 1, 3], WA),
    tensorProto('Wv', [2, 1], WV),
    tensorProto('bv', [1], [BV]),
    tensorProto('one', [1], [1]),
    tensorProto('big', [1], [10000]),
  ];
  const graphBytes = [
    ...nodes.flatMap((n) => sfield(1, n)),
    ...sfield(2, 'tiny'),
    ...initializers.flatMap((t) => sfield(5, t)),
    ...sfield(11, valueInfo('x', ['B', 2])),
    ...sfield(11, valueInfo('actions', ['B', 'N', 3])),
    ...sfield(11, valueInfo('mask', ['B', 'N'])),
    ...sfield(12, valueInfo('policy', ['B', 'N'])),
    ...sfield(12, valueInfo('value', ['B', 1])),
  ];
  const model = [
    ...vfield(1, 8),
    ...sfield(2, 'neural-parity-test'),
    ...sfield(7, graphBytes),
    ...sfield(8, vfield(2, 12)),
  ];
  return Buffer.from(model);
}

function expected(case_: { x: number[]; actions: number[][] }): { policy: number[]; value: number } {
  const xt = case_.x.reduce((sum, v, i) => sum + v * WX[i], 0);
  const logits = case_.actions.map((a) => a.reduce((sum, v, i) => sum + v * WA[i], 0) + xt);
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b, 0);
  const pre = case_.x.reduce((sum, v, i) => sum + v * WV[i], 0) + BV;
  return { policy: exps.map((v) => v / total), value: 1 / (1 + Math.exp(-pre)) };
}

const rawCases: Array<{ x: number[]; actions: number[][] }> = [
  { x: [1, 2], actions: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] },
  { x: [0, -1], actions: [[0, 0, 1]] },
  { x: [-0.5, 0.25], actions: [[1, 1, 0], [0, 2, -1]] },
];

function fixturesText(corrupt = false): string {
  const cases = rawCases.map((c) => {
    const exp = expected(c);
    const policy = corrupt ? exp.policy.map((p, i) => (i === 0 ? p + 0.1 : p)) : exp.policy;
    return { x: c.x, actions: c.actions, policy, value: exp.value };
  });
  return JSON.stringify({ version: 1, tolerance: 1e-5, cases });
}

function runCli(args: string[]) {
  return spawnSync('npx', ['tsx', 'scripts/neural-parity.ts', ...args], {
    encoding: 'utf8',
    timeout: 120_000,
  });
}

function withTempDir<T>(fn: (dir: string) => T): T {
  const dir = mkdtempSync(join(tmpdir(), 'neural-parity-'));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

describe('parseNeuralParityFixtures', () => {
  it('accepts well-formed fixtures and reports feature widths', () => {
    const parsed = parseNeuralParityFixtures(fixturesText());
    expect(parsed.nFeatures).toBe(2);
    expect(parsed.nActionFeatures).toBe(3);
    expect(parsed.fixtures.cases).toHaveLength(3);
    expect(parsed.fixtures.tolerance).toBe(1e-5);
  });

  it('rejects wrong version, empty cases, ragged widths, and bad expectations', () => {
    expect(() => parseNeuralParityFixtures('{"version":2,"cases":[]}')).toThrow(/version/);
    expect(() => parseNeuralParityFixtures('{"version":1,"cases":[]}')).toThrow(/cases/);
    const good = JSON.parse(fixturesText()) as { cases: Array<Record<string, unknown>> };
    const raggedX = structuredClone(good);
    (raggedX.cases[1].x as number[]) = [1, 2, 3];
    expect(() => parseNeuralParityFixtures(JSON.stringify(raggedX))).toThrow(/x/);
    const raggedActions = structuredClone(good);
    (raggedActions.cases[1].actions as number[][]) = [[1, 0]];
    expect(() => parseNeuralParityFixtures(JSON.stringify(raggedActions))).toThrow(/actions/);
    const badPolicy = structuredClone(good);
    (badPolicy.cases[0].policy as number[]) = [0.5];
    expect(() => parseNeuralParityFixtures(JSON.stringify(badPolicy))).toThrow(/policy/);
    const badValue = structuredClone(good);
    badValue.cases[0].value = 1.5;
    expect(() => parseNeuralParityFixtures(JSON.stringify(badValue))).toThrow(/value/);
    const negativePolicy = structuredClone(good);
    (negativePolicy.cases[0].policy as number[])[0] = -0.1;
    expect(() => parseNeuralParityFixtures(JSON.stringify(negativePolicy))).toThrow(/policy/);
  });
});

describe('padNeuralBatch', () => {
  it('pads actions to the max legal count and masks padded slots to zero', () => {
    const { cases } = parseNeuralParityFixtures(fixturesText()).fixtures;
    const batch = padNeuralBatch(cases);
    expect(batch.dims).toEqual({ batch: 3, features: 2, maxActions: 3, actionFeatures: 3 });
    expect(Array.from(batch.mask)).toEqual([1, 1, 1, 1, 0, 0, 1, 1, 0]);
    // Second case (N=1) padded action rows are all zero: flat offsets 12..17.
    expect(Array.from(batch.actions.slice(12, 18))).toEqual([0, 0, 0, 0, 0, 0]);
    expect(Array.from(batch.x)).toEqual([1, 2, 0, -1, -0.5, 0.25]);
  });
});

describe('checkNeuralOutputs', () => {
  const { cases } = parseNeuralParityFixtures(fixturesText()).fixtures;
  const batch = padNeuralBatch(cases);

  function fakeOutputs(scaleBadPolicy = false) {
    const policy = new Float32Array(batch.dims.batch * batch.dims.maxActions);
    const value = new Float32Array(batch.dims.batch);
    cases.forEach((c, i) => {
      const exp = expected(c);
      exp.policy.forEach((p, j) => {
        policy[i * batch.dims.maxActions + j] = scaleBadPolicy && i === 0 && j === 0 ? p + 0.1 : p;
      });
      value[i] = exp.value;
    });
    return { policy, value };
  }

  it('passes outputs matching expectations within tolerance', () => {
    const metrics = checkNeuralOutputs(cases, fakeOutputs(), batch.dims, 1e-5);
    expect(metrics.maxError).toBeLessThan(1e-6);
    expect(metrics.maxPaddedPolicy).toBe(0);
  });

  it('fails when a policy entry exceeds tolerance', () => {
    expect(() => checkNeuralOutputs(cases, fakeOutputs(true), batch.dims, 1e-5)).toThrow(/parity/);
  });

  it('fails when a padded slot carries probability', () => {
    const outputs = fakeOutputs();
    outputs.policy[4] = 0.5; // case 1 has N=1; offset 4 is a padded slot in row 1
    expect(() => checkNeuralOutputs(cases, outputs, batch.dims, 1e-5)).toThrow(/padded|mask/);
  });

  it('fails when a policy row does not sum to one', () => {
    const outputs = fakeOutputs();
    outputs.policy[0] *= 0.5;
    outputs.policy[1] *= 0.5;
    outputs.policy[2] *= 0.5;
    expect(() => checkNeuralOutputs(cases, outputs, batch.dims, 1)).toThrow(/sum/);
  });

  it('fails when value leaves [0, 1]', () => {
    const outputs = fakeOutputs();
    outputs.value[0] = 1.2;
    expect(() => checkNeuralOutputs(cases, outputs, batch.dims, 1)).toThrow(/value/);
  });
});

describe('neural-parity CLI', () => {
  it('prints usage and exits nonzero without arguments', () => {
    const result = runCli([]);
    expect(result.status).not.toBe(0);
    expect(result.stderr).toMatch(/usage/i);
  });

  it('fails cleanly for a missing model file', () => {
    withTempDir((dir) => {
      const fixtures = join(dir, 'parity.json');
      writeFileSync(fixtures, fixturesText());
      const result = runCli([join(dir, 'absent.onnx'), fixtures]);
      expect(result.status).not.toBe(0);
      expect(result.stderr).toMatch(/neural-parity/);
    });
  });

  it('verifies a real ONNX model end-to-end and writes a passing report', () => {
    withTempDir((dir) => {
      const model = join(dir, 'tiny.onnx');
      const fixtures = join(dir, 'parity.json');
      const report = join(dir, 'report.json');
      writeFileSync(model, tinyModelBytes());
      writeFileSync(fixtures, fixturesText());
      const result = runCli([model, fixtures, '--report', report]);
      expect(result.stderr).toBe('');
      expect(result.status).toBe(0);
      expect(result.stdout).toMatch(/neural parity/);
      expect(result.stdout).toMatch(/cases=3/);
      const parsed = JSON.parse(readFileSync(report, 'utf8')) as Record<string, unknown>;
      expect(parsed.pass).toBe(true);
      expect(parsed.cases).toBe(3);
      expect(parsed.maxError as number).toBeLessThan(1e-5);
    });
  });

  it('exits nonzero and reports pass=false when expectations are corrupted', () => {
    withTempDir((dir) => {
      const model = join(dir, 'tiny.onnx');
      const fixtures = join(dir, 'parity.json');
      const report = join(dir, 'report.json');
      writeFileSync(model, tinyModelBytes());
      writeFileSync(fixtures, fixturesText(true));
      const result = runCli([model, fixtures, '--report', report]);
      expect(result.status).not.toBe(0);
      expect(result.stderr).toMatch(/parity/);
      const parsed = JSON.parse(readFileSync(report, 'utf8')) as Record<string, unknown>;
      expect(parsed.pass).toBe(false);
      expect(typeof parsed.error).toBe('string');
    });
  });
});
