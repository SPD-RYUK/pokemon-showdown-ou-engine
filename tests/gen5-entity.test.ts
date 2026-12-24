import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { LegalAction, Observation } from '../src/engine/types.js';
import {
  ACTION_DIM,
  ENTITY_COUNT,
  ENTITY_DIM,
  GLOBAL_DIM,
  encodeRustEntityRow,
  encodeShowdownObservation,
  type RustDatagenRowJson,
} from '../src/policies/gen5-entity-features.js';
import {
  Gen5EntityPolicy,
  loadGen5EntityOnnx,
  verifyGen5EntityParity,
  type Gen5EntityPredictor,
} from '../src/policies/gen5-entity.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  RustMctsPolicy,
  battleToPokeState,
  createRustMctsPolicy,
} from '../src/policies/rust-mcts.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import { runRustTasks } from '../scripts/rust-trial.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

const ROOT = join(import.meta.dirname, '..');
const MODEL_PATH = join(ROOT, 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx');
const PARITY_PATH = join(ROOT, 'data/models/gen5-entity-high-elo-v1/parity.json');
const policiesToClose: RustMctsPolicy[] = [];

afterEach(async () => {
  for (const p of policiesToClose.splice(0)) {
    await p.close();
  }
});

describe('Gen5EntityNet feature encoder, policy, and RustMcts integration', () => {
  it('encodes finite Showdown tensors with zero hidden opponent leakage', () => {
    const { observation, actions } = buildWitnessScenario();
    const enc1 = encodeShowdownObservation(observation, actions);

    expect(enc1.entities.length).toBe(ENTITY_COUNT * ENTITY_DIM);
    expect(enc1.global.length).toBe(GLOBAL_DIM);
    expect(enc1.actions.length).toBe(actions.length * ACTION_DIM);
    expect(enc1.mask.length).toBe(actions.length);
    for (const arr of [enc1.entities, enc1.global, enc1.actions, enc1.mask]) {
      for (let i = 0; i < arr.length; i++) {
        expect(Number.isFinite(arr[i]!)).toBe(true);
      }
    }

    // Mutate hidden opponent fields (item, ability, moves, unrevealed teraType).
    const mutated: Observation = {
      ...observation,
      opponent: {
        ...observation.opponent,
        active: observation.opponent.active.map(m => ({
          ...m,
          terastallized: false,
          teraType: 'Fire',
          item: 'Choice Specs',
          ability: 'Levitate',
          moves: ['secretmove1', 'secretmove2'],
        })),
        revealed: observation.opponent.revealed.map(m => ({
          ...m,
          terastallized: false,
          teraType: 'Ghost',
          item: 'Life Orb',
          ability: 'Magic Guard',
          moves: ['secretmove3'],
        })),
      },
    };
    const enc2 = encodeShowdownObservation(mutated, actions);
    expect(Array.from(enc2.entities)).toEqual(Array.from(enc1.entities));
    expect(Array.from(enc2.global)).toEqual(Array.from(enc1.global));
    expect(Array.from(enc2.actions)).toEqual(Array.from(enc1.actions));
  });

  it('aligns Rust datagen rows with Showdown observations', async () => {
    const { observation, fixedWorlds, actions } = buildWitnessScenario();
    const battle = buildSearchPosition(observation, fixedWorlds[0]!, [1, 2, 3, 4]);
    const stateStr = battleToPokeState(battle);
    expect(stateStr).not.toBeNull();

    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'dg', type: 'datagen', state: stateStr!, seed: 42, iterations: 32, maxTurns: 3 },
    ]);
    const res = results.get('dg')!;
    expect(res.error).toBeUndefined();
    const rows = res.rows as RustDatagenRowJson[];
    expect(rows.length).toBeGreaterThan(0);

    const firstP1 = rows.find(r => r.side === 'p1' && r.turn === 1)!;
    expect(firstP1).toBeDefined();
    const rustEnc = encodeRustEntityRow(firstP1);
    const sdEnc = encodeShowdownObservation(observation, actions);

    expect(rustEnc.entities.length).toBe(ENTITY_COUNT * ENTITY_DIM);
    expect(rustEnc.global.length).toBe(GLOBAL_DIM);
    expect(rustEnc.numActions).toBe(firstP1.legalActions.length);
    const probSum = rustEnc.policyTarget.reduce((s, v) => s + v, 0);
    expect(probSum).toBeCloseTo(1, 5);
    expect(rustEnc.valueTarget).toBeGreaterThanOrEqual(0);
    expect(rustEnc.valueTarget).toBeLessThanOrEqual(1);

    // Active own entity is present & active in both encodings.
    expect(firstP1.trajectoryQualified).toBe(true);
    expect(rustEnc.entities[0]).toBe(1);
    expect(sdEnc.entities[0]).toBe(1);
  });

  it('is invariant to candidate action ordering in Gen5EntityPolicy', async () => {
    const { observation, actions } = buildWitnessScenario();
    expect(actions.length).toBeGreaterThanOrEqual(2);

    // Deterministic permutation-equivariant mock predictor scoring action[6] (bp/150) + action[2]*0.5.
    const predictor: Gen5EntityPredictor = input => {
      const scores: number[] = [];
      for (let i = 0; i < input.numActions; i++) {
        const bp = input.actions[i * ACTION_DIM + 6] ?? 0;
        const isSwitch = input.actions[i * ACTION_DIM + 2] ?? 0;
        scores.push(Math.exp(bp + 0.5 * isSwitch));
      }
      const sum = scores.reduce((s, v) => s + v, 0);
      return { policy: scores.map(s => s / sum), value: 0.6 };
    };

    const p1 = new Gen5EntityPolicy(predictor, 101);
    const p2 = new Gen5EntityPolicy(predictor, 101);
    const reversed: LegalAction[] = [...actions].reverse();

    const c1 = await p1.choose(observation, actions);
    const c2 = await p2.choose(observation, reversed);
    expect(c2.id).toBe(c1.id);
  });

  it('blends Gen5EntityPredictor into RustMctsPolicy and degrades gracefully on neural error', async () => {
    const { observation, actions } = buildWitnessScenario();

    let calls = 0;
    const goodPredictor: Gen5EntityPredictor = input => {
      calls++;
      return {
        policy: new Array(input.numActions).fill(1 / input.numActions),
        value: 0.55,
      };
    };

    const blended = createRustMctsPolicy(710921, {
      binaryPath: DEFAULT_RUST_CUSTOM_BIN,
      worlds: 2,
      iterations: 64,
      entityPredictor: goodPredictor,
      entityPriorWeight: 0.25,
    });
    policiesToClose.push(blended);

    const chosen = await blended.choose(observation, actions);
    expect(actions.some(a => a.id === chosen.id)).toBe(true);
    expect(calls).toBe(1);
    expect(blended.lastSource).toBe('rust-mcts');
    expect(blended.lastNeuralUsed).toBe(true);

    // Failing neural predictor should degrade to pure rust-mcts, NOT heuristic fallback.
    const brokenPredictor: Gen5EntityPredictor = () => {
      throw new Error('simulated onnx error');
    };
    const resilient = createRustMctsPolicy(710921, {
      binaryPath: DEFAULT_RUST_CUSTOM_BIN,
      worlds: 2,
      iterations: 64,
      entityPredictor: brokenPredictor,
      entityPriorWeight: 0.25,
    });
    policiesToClose.push(resilient);

    const chosenResilient = await resilient.choose(observation, actions);
    expect(actions.some(a => a.id === chosenResilient.id)).toBe(true);
    expect(resilient.lastSource).toBe('rust-mcts');
    expect(resilient.lastNeuralUsed).toBe(false);
    expect(resilient.lastFallbacks).toBe(0);
  });

  const hasTrainedModel = existsSync(MODEL_PATH) && existsSync(PARITY_PATH);
  it.skipIf(!hasTrainedModel)(
    'passes real ONNX CPU parity (<= 1e-5), action-order invariance, and bench-entity invariance',
    async () => {
      const parity = await verifyGen5EntityParity(MODEL_PATH, PARITY_PATH, 1e-5);
      expect(parity.ok).toBe(true);
      expect(parity.maxError).toBeLessThanOrEqual(1e-5);

      const predictor = await loadGen5EntityOnnx(MODEL_PATH);
      const { observation, actions } = buildWitnessScenario();
      const encA = encodeShowdownObservation(observation, actions);
      const outA = await predictor(encA);

      // Permute action order.
      const reversed = [...actions].reverse();
      const encRev = encodeShowdownObservation(observation, reversed);
      const outRev = await predictor(encRev);
      for (let i = 0; i < actions.length; i++) {
        expect(outRev.policy[actions.length - 1 - i]).toBeCloseTo(outA.policy[i]!, 5);
      }
      expect(outRev.value).toBeCloseTo(outA.value, 5);

      // Permute bench slots (indices 1..5 in own team) keeping active slot 0.
      const benchPermuted = new Float32Array(encA.entities);
      const slot1 = benchPermuted.slice(1 * ENTITY_DIM, 2 * ENTITY_DIM);
      const slot2 = benchPermuted.slice(2 * ENTITY_DIM, 3 * ENTITY_DIM);
      benchPermuted.set(slot2, 1 * ENTITY_DIM);
      benchPermuted.set(slot1, 2 * ENTITY_DIM);
      const outPerm = await predictor({ ...encA, entities: benchPermuted });
      for (let i = 0; i < actions.length; i++) {
        expect(outPerm.policy[i]).toBeCloseTo(outA.policy[i]!, 5);
      }
      expect(outPerm.value).toBeCloseTo(outA.value, 5);
    },
  );
});
