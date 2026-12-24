import { isDeepStrictEqual } from 'node:util';
import { REPLIES_FEATURE_NAMES } from '../data/replies.js';
import type { LegalAction } from '../engine/types.js';

type Layer = { w: number[][]; b: number[] };
export type ReplyHead = 'switch' | 'setup' | 'tera';
export type ReplyNet = { head?: ReplyHead; predict: (x: number[]) => number[]; setup: ReadonlySet<string> };
function vector(v: unknown, n: number): asserts v is number[] {
  if (!Array.isArray(v) || v.length !== n || !v.every(Number.isFinite)) throw Error('invalid reply vector');
}
export function loadReplyNet(raw: unknown, expected: unknown) {
  const model = raw as {
    config: {
      version: string;
      features: string[];
      width: number;
      source: string;
      data: string;
      setup: string[];
    };
    layers: Layer[];
    parity: { x: number[][]; y: number[][] };
  };
  const c = model.config;
  if (
    !isDeepStrictEqual(c, expected) ||
    c.version !== 'gen5-reply-mlp-v1' ||
    c.width !== 78 ||
    !isDeepStrictEqual(c.features, REPLIES_FEATURE_NAMES) ||
    ![c.data, c.source].every((h) => /^[0-9a-f]{64}$/.test(h)) ||
    !Array.isArray(c.setup) ||
    !c.setup.length ||
    !c.setup.every((s) => typeof s === 'string')
  )
    throw Error('invalid reply config');
  const dims = [78, 128, 64, 3];
  if (!Array.isArray(model.layers) || model.layers.length !== 3) throw Error('invalid layers');
  for (const [i, l] of model.layers.entries()) {
    vector(l.b, dims[i + 1]);
    if (!Array.isArray(l.w) || l.w.length !== l.b.length) throw Error('invalid matrix');
    for (const row of l.w) vector(row, dims[i]);
  }
  function predict(x: number[]) {
    vector(x, 78);
    for (const [i, l] of model.layers.entries()) {
      x = l.w.map((row, j) => {
        let a = l.b[j];
        for (let k = 0; k < x.length; k++) a += row[k] * x[k];
        if (!Number.isFinite(a)) throw Error('invalid activation');
        return i === 2 ? 1 / (1 + Math.exp(-a)) : Math.max(0, a);
      });
    }
    return x;
  }
  const { x, y } = model.parity;
  if (!Array.isArray(x) || !Array.isArray(y) || x.length !== 64 || y.length !== 64)
    throw Error('missing parity');
  let maxError = 0;
  for (let i = 0; i < 64; i++) {
    vector(y[i], 3);
    predict(x[i]).forEach((p, j) => (maxError = Math.max(maxError, Math.abs(p - y[i][j]))));
  }
  if (maxError > 1e-5) throw Error('reply parity mismatch');
  return { predict, setup: new Set(c.setup), maxError };
}

export interface BlendRepliesResult {
  weights: number[];
  eligible: boolean;
  reweighted: boolean;
}

// Preserve half of the sampler's relative weight at each binary split.
// Setup and Tera can coincide, so these are soft adjustments, not a joint distribution.
export function blendRepliesDetailed(
  actions: LegalAction[],
  base: number[],
  p: number[],
  setup: ReadonlySet<string>,
  head?: ReplyHead,
): BlendRepliesResult {
  vector(p, 3);
  if (p.some((v) => v < 0 || v > 1)) throw Error('invalid probabilities');
  const weights = base.slice();
  if (!actions.some((a) => a.kind === 'move')) return { weights, eligible: false, reweighted: false };
  let eligible = false;
  for (const [k, test] of [
    (a: LegalAction) => setup.has(a.moveId ?? ''),
    (a: LegalAction) => !!a.tera,
    (a: LegalAction) => a.kind === 'switch',
  ].entries()) {
    // Setup and Tera are marginal estimates. Condition on staying in even
    // for single-head runs, but leave total move and switch mass unchanged.
    if (head && head !== ['setup', 'tera', 'switch'][k]) continue;
    const group = actions.map((a, i) => ({ i, a })).filter(({ a }) => k === 2 || a.kind === 'move');
    let yes = 0,
      no = 0;
    for (const { a, i } of group)
      if (test(a)) yes += weights[i];
      else no += weights[i];
    if (!yes || !no) continue;
    eligible = true;
    const target = k === 2 ? p[0] : Math.min(1, p[k + 1] / Math.max(1e-6, 1 - p[0]));
    for (const { a, i } of group)
      weights[i] *= 0.5 + 0.5 * (yes + no) * (test(a) ? target / yes : (1 - target) / no);
  }
  const reweighted = weights.some((w, i) => Math.abs(w - base[i]!) > 1e-10);
  return { weights, eligible, reweighted };
}

export function blendReplies(
  actions: LegalAction[],
  base: number[],
  p: number[],
  setup: ReadonlySet<string>,
  head?: ReplyHead,
) {
  return blendRepliesDetailed(actions, base, p, setup, head).weights;
}
