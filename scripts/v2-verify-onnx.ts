/**
 * Section 5: Model Export Verification (320+ diverse ONNX parity fixtures +
 * candidate permutation invariance + local inference & neural-MCTS latency).
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/v2-verify-onnx.ts <out.json>
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import {
  ACTION_DIM,
  ENTITY_COUNT,
  ENTITY_DIM,
  GLOBAL_DIM,
  encodeShowdownObservation,
} from '../src/policies/gen5-entity-features.js';
import {
  loadGen5EntityOnnx,
  verifyGen5EntityParity,
  type Gen5EntityParityCase,
  type Gen5EntityPredictor,
} from '../src/policies/gen5-entity.js';
import { createMcts, type NeuralFeatureEncoder, type NeuralPolicyValueEvaluator } from '../src/policies/mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';

const pct = (xs: number[], p: number) => {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return +(s[Math.min(s.length - 1, Math.floor(s.length * p))] ?? 0).toFixed(3);
};

export function makeEntityMctsBridge(predictor: Gen5EntityPredictor): {
  encoder: NeuralFeatureEncoder;
  evaluator: NeuralPolicyValueEvaluator;
} {
  const STATE_DIM = ENTITY_COUNT * ENTITY_DIM + GLOBAL_DIM;
  const encoder: NeuralFeatureEncoder = {
    encodeState(obs: Observation): readonly number[] {
      const dummy: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle' }];
      const enc = encodeShowdownObservation(obs, dummy);
      const out = new Float32Array(STATE_DIM);
      out.set(enc.entities, 0);
      out.set(enc.global, ENTITY_COUNT * ENTITY_DIM);
      return Array.from(out);
    },
    encodeAction(obs: Observation, action: LegalAction): readonly number[] {
      const enc = encodeShowdownObservation(obs, [action]);
      return Array.from(enc.actions.subarray(0, ACTION_DIM));
    },
  };

  const evaluator: NeuralPolicyValueEvaluator = async (batch) => {
    const n = batch.candidates;
    const entities = batch.x.subarray(0, ENTITY_COUNT * ENTITY_DIM);
    const global = batch.x.subarray(ENTITY_COUNT * ENTITY_DIM, STATE_DIM);
    const out = await predictor({
      entities: new Float32Array(entities),
      global: new Float32Array(global),
      actions: new Float32Array(batch.actions.subarray(0, n * ACTION_DIM)),
      mask: new Float32Array(batch.mask.subarray(0, n)),
      numActions: n,
    });
    // Convert [0, 1] win probability to [-1, +1] MCTS value convention
    return {
      policy: Float32Array.from(out.policy),
      value: Float32Array.from([2 * out.value - 1]),
    };
  };

  return { encoder, evaluator };
}

async function checkPermutationInvariance(modelPath: string, parityPath: string) {
  const predictor = await loadGen5EntityOnnx(modelPath);
  const raw = JSON.parse(readFileSync(parityPath, 'utf8')) as { cases: Gen5EntityParityCase[] };
  const origs = raw.cases.filter(c => c.tag === 'perm_orig');
  const shufs = raw.cases.filter(c => c.tag === 'perm_shuffled');
  const pairs = Math.min(origs.length, shufs.length);
  let maxSortedPolicyDiff = 0;
  let maxValueDiff = 0;
  let maxReplyDiff = 0;

  for (let k = 0; k < pairs; k++) {
    const runOne = async (c: Gen5EntityParityCase) => {
      const n = c.actions.length;
      const entities = new Float32Array(ENTITY_COUNT * ENTITY_DIM);
      for (let i = 0; i < ENTITY_COUNT; i++) entities.set(c.entities[i] ?? [], i * ENTITY_DIM);
      const actions = new Float32Array(n * ACTION_DIM);
      for (let i = 0; i < n; i++) actions.set(c.actions[i] ?? [], i * ACTION_DIM);
      return predictor({
        entities,
        global: Float32Array.from(c.global),
        actions,
        mask: Float32Array.from(c.mask),
        numActions: n,
      });
    };
    const a = await runOne(origs[k]!);
    const b = await runOne(shufs[k]!);
    const pa = [...a.policy].sort((x, y) => x - y);
    const pb = [...b.policy].sort((x, y) => x - y);
    for (let i = 0; i < pa.length; i++) {
      maxSortedPolicyDiff = Math.max(maxSortedPolicyDiff, Math.abs(pa[i]! - pb[i]!));
    }
    maxValueDiff = Math.max(maxValueDiff, Math.abs(a.value - b.value));
    if (a.reply && b.reply) {
      for (let i = 0; i < 3; i++) {
        maxReplyDiff = Math.max(maxReplyDiff, Math.abs(a.reply[i]! - b.reply[i]!));
      }
    }
  }
  return {
    pairsChecked: pairs,
    maxSortedPolicyDiff,
    maxValueDiff,
    maxReplyDiff,
    passed: maxSortedPolicyDiff <= 1e-5 && maxValueDiff <= 1e-5 && maxReplyDiff <= 1e-5,
  };
}

async function captureRoots(target = 32) {
  const t1 = assertLegalTeam(validateTeamFile('data/teams/fixtures/gen5-transfer-fast-offense.txt'));
  const t2 = assertLegalTeam(validateTeamFile('data/teams/fixtures/gen5-transfer-bulky-setup.txt'));
  const roots: Array<{ obs: Observation; legal: LegalAction[] }> = [];
  for (let g = 0; g < 8 && roots.length < target; g++) {
    const wrap = (inner: Policy): Policy => ({
      id: inner.id,
      version: inner.version,
      choose(obs, legal) {
        if (roots.length < target && obs.requestType === 'move' && legal.length >= 4 && obs.opponent.active[0]) {
          roots.push({ obs: structuredClone(obs), legal: structuredClone(legal) });
        }
        return inner.choose(obs, legal);
      },
    });
    await runBattle({
      id: `lat-cap-${g}`,
      format: 'gen9ou',
      seed: [4401 + g, 4501 + g, 4601 + g, 4701 + g],
      p1: { name: 'P1', team: g % 2 === 0 ? t1 : t2, policy: wrap(positionalHeuristic.create(100 + g)) },
      p2: { name: 'P2', team: g % 2 === 0 ? t2 : t1, policy: wrap(positionalHeuristic.create(200 + g)) },
    });
  }
  return roots;
}

async function benchmarkLatency(modelPath: string, roots: Array<{ obs: Observation; legal: LegalAction[] }>) {
  const predictor = await loadGen5EntityOnnx(modelPath);
  // Warmup
  for (let i = 0; i < 3; i++) {
    const enc = encodeShowdownObservation(roots[0]!.obs, roots[0]!.legal);
    await predictor(enc);
  }

  // Raw ONNX single-decision latency + trained policy non-uniformity check
  const rawLat: number[] = [];
  let nonUniformCount = 0;
  let maxEntropyDiff = 0;
  for (const r of roots) {
    const t0 = performance.now();
    const enc = encodeShowdownObservation(r.obs, r.legal);
    const out = await predictor(enc);
    rawLat.push(performance.now() - t0);
    const unif = 1 / r.legal.length;
    const maxDev = Math.max(...out.policy.map(p => Math.abs(p - unif)));
    if (maxDev > 0.05) nonUniformCount++;
    maxEntropyDiff = Math.max(maxEntropyDiff, maxDev);
  }

  // Full neural-guided MCTS (4 worlds x 64 nodes) latency on first 12 roots
  const { encoder, evaluator } = makeEntityMctsBridge(predictor);
  const mcts = createMcts(710991, {
    worlds: 4,
    nodes: 64,
    maxDepth: 3,
    neural: evaluator,
    neuralEncoder: encoder,
    neuralMode: 'both',
  });
  const mctsLat: number[] = [];
  for (const r of roots.slice(0, 12)) {
    const t0 = performance.now();
    await mcts.choose(r.obs, r.legal);
    mctsLat.push(performance.now() - t0);
  }

  return {
    rawInference: {
      decisions: rawLat.length,
      meanMs: +(rawLat.reduce((a, b) => a + b, 0) / rawLat.length).toFixed(3),
      p50Ms: pct(rawLat, 0.5),
      p95Ms: pct(rawLat, 0.95),
      nonUniformDecisions: nonUniformCount,
      maxDevFromUniform: +maxEntropyDiff.toFixed(4),
    },
    neuralMcts64: {
      decisions: mctsLat.length,
      meanMs: +(mctsLat.reduce((a, b) => a + b, 0) / mctsLat.length).toFixed(2),
      p50Ms: pct(mctsLat, 0.5),
      p95Ms: pct(mctsLat, 0.95),
    },
  };
}

async function main() {
  const outPath = process.argv[2] ?? 'data/runs/v2-verification/onnx-parity-latency.json';
  const models = [
    { name: 'v2-human', dir: 'data/models/gen5-entity-v2-human-v2', onnx: 'gen5-entity-v2-human.onnx' },
    { name: 'v2-search-A', dir: 'data/models/gen5-entity-v2-search-A', onnx: 'gen5-entity-v2-search-A.onnx' },
    { name: 'v2-search-B', dir: 'data/models/gen5-entity-v2-search-B', onnx: 'gen5-entity-v2-search-B.onnx' },
  ];

  const roots = await captureRoots(32);
  const results: Record<string, unknown> = {};

  for (const m of models) {
    const modelPath = join(m.dir, m.onnx);
    const parityPath = join(m.dir, 'parity.json');
    if (!existsSync(modelPath) || !existsSync(parityPath)) {
      results[m.name] = { error: `Missing ${modelPath} or ${parityPath}` };
      continue;
    }
    const parity = await verifyGen5EntityParity(modelPath, parityPath, 1e-5);
    const perm = await checkPermutationInvariance(modelPath, parityPath);
    const latency = await benchmarkLatency(modelPath, roots);
    results[m.name] = { modelPath, parity, permutationInvariance: perm, latency };
  }

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(results, null, 2));
  console.log(JSON.stringify(results, null, 2));
}

if (process.argv[1]?.endsWith('v2-verify-onnx.ts')) {
  main().catch(err => {
    console.error(err);
    process.exit(1);
  });
}
