import { readFileSync } from 'node:fs';
import type { UsagePrior } from '../data/usage.js';
import type { LegalAction, Observation, Policy } from '../engine/types.js';
import {
  ACTION_DIM,
  ENTITY_COUNT,
  ENTITY_DIM,
  GLOBAL_DIM,
  encodeShowdownObservation,
} from './gen5-entity-features.js';
import { loadGen5EntityOnnx, type Gen5EntityPredictor } from './gen5-entity.js';
import { loadGen6Onnx, makeGen6MctsBridge, makeGen6ReplyHook } from './gen6-entity.js';
import {
  createMcts,
  type NeuralFeatureEncoder,
  type NeuralPolicyValueEvaluator,
} from './mcts.js';
import {
  V3_ACTION_DIM,
  V3_ENTITY_COUNT,
  V3_ENTITY_DIM,
  V3_GLOBAL_DIM,
  encodeShowdownObservationV3,
} from './gen5-entity-v3-features.js';
import { createRustMctsPolicy } from './rust-mcts.js';
import { tacticalPositionValue, tacticalPositionValueV2 } from './tactical-leaf.js';

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

export const CHAMPION_PRIOR_PATH = 'data/metagame/2026-11/search-prior-1825.json';

export interface ChampionLadderSpec {
  id:
    | 'high-elo-v1-mcts128'
    | 'high-elo-v1-mcts-v2'
    | 'high-elo-v1-mcts-v3'
    | 'high-elo-v1-mcts-v3-rootonly'
    | 'high-elo-v1-rust-hybrid'
    | 'samu-rl-v2-rust-hybrid'
    | 'high-elo-v1-rust-rerank'
    | 'gen5-v3-mcts-v2'
    | 'gen5-v3-rust-hybrid'
    | 'gen6a-entity-v1-raw'
    | 'gen6a-entity-v1-mcts-v2'
    | 'gen6a-entity-v1-mcts-v3'
    | 'gen6a-entity-v1-rootonly'
    | 'gen6b-entity-v1-raw'
    | 'gen6b-entity-v1-mcts-v2'
    | 'gen6b-entity-v1-mcts-v3'
    | 'gen6b-entity-v1-rootonly';
  version: string;
  modelPath: string;
  priorPath: string;
  worlds: number;
  nodes: number;
  maxDepth: number;
  neuralValueWeight: number;
  maxSearchMs?: number;
  opponentSetupPrior?: boolean;
  smartLeadAndSwitch?: boolean;
  repetitionPenalty?: number;
  useTacticalLeafV2?: boolean;
  neuralMode?: 'both' | 'root-only' | 'leaf-only' | 'leaf-value-only';
  cvarWeight?: number;
  suppressT1StatusTera?: boolean;
  antiFarmTiebreak?: boolean;
  rustHybrid?: boolean;
  rustRerank?: boolean;
  entityPriorWeight?: number;
  schemaV3?: boolean;
  schemaGen6?: boolean;
  gen6Rating?: number;
}

export const CHAMPION_LADDER_SPECS: Record<ChampionLadderSpec['id'], ChampionLadderSpec> = {
  'high-elo-v1-mcts128': {
    id: 'high-elo-v1-mcts128',
    version: 'gen5-high-elo-v1-mcts128-4w',
    modelPath: 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 4,
    nodes: 128,
    maxDepth: 3,
    neuralValueWeight: 1.0,
  },
  'high-elo-v1-mcts-v2': {
    id: 'high-elo-v1-mcts-v2',
    version: 'gen5-high-elo-v1-mcts-v2-4w',
    modelPath: 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 4,
    nodes: 384,
    maxDepth: 4,
    maxSearchMs: 1200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
  },
  'high-elo-v1-mcts-v3': {
    id: 'high-elo-v1-mcts-v3',
    version: 'gen5-high-elo-v1-mcts-v3-8w-cvar',
    modelPath: 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 768,
    maxDepth: 4,
    maxSearchMs: 2200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    cvarWeight: 0.25,
    suppressT1StatusTera: true,
    antiFarmTiebreak: true,
  },
  'high-elo-v1-mcts-v3-rootonly': {
    id: 'high-elo-v1-mcts-v3-rootonly',
    version: 'gen5-high-elo-v1-mcts-v3-rootonly-8w-cvar',
    modelPath: 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 768,
    maxDepth: 4,
    maxSearchMs: 2200,
    neuralMode: 'root-only',
    neuralValueWeight: 0.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    cvarWeight: 0.25,
    suppressT1StatusTera: true,
    antiFarmTiebreak: true,
  },
  'high-elo-v1-rust-hybrid': {
    id: 'high-elo-v1-rust-hybrid',
    version: 'gen5-high-elo-v1-rust-hybrid-8w',
    modelPath: 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 2500,
    maxDepth: 8,
    maxSearchMs: 200,
    neuralValueWeight: 1.0,
    rustHybrid: true,
    entityPriorWeight: 0.45,
  },
  'samu-rl-v2-rust-hybrid': {
    id: 'samu-rl-v2-rust-hybrid',
    version: 'gen5-samu-rl-v2-rust-hybrid-8w',
    modelPath: 'data/models/gen5-entity-samu-rl-v2/gen5-entity-samu-rl-v2.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 2500,
    maxDepth: 8,
    maxSearchMs: 200,
    neuralValueWeight: 1.0,
    rustHybrid: true,
    entityPriorWeight: 0.45,
  },
  'high-elo-v1-rust-rerank': {
    id: 'high-elo-v1-rust-rerank',
    version: 'gen5-high-elo-v1-rust-rerank-4w',
    modelPath: 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 4,
    nodes: 320,
    maxDepth: 4,
    maxSearchMs: 1100,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    rustRerank: true,
  },
  'gen5-v3-mcts-v2': {
    id: 'gen5-v3-mcts-v2',
    version: 'gen5-entity-v3-mcts-v2-4w',
    modelPath: 'data/models/gen5-entity-v3/gen5-entity-v3.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 4,
    nodes: 384,
    maxDepth: 4,
    maxSearchMs: 1200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    schemaV3: true,
  },
  'gen5-v3-rust-hybrid': {
    id: 'gen5-v3-rust-hybrid',
    version: 'gen5-entity-v3-rust-hybrid-8w',
    modelPath: 'data/models/gen5-entity-v3/gen5-entity-v3.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 2500,
    maxDepth: 8,
    maxSearchMs: 200,
    neuralValueWeight: 1.0,
    rustHybrid: true,
    entityPriorWeight: 0.45,
    schemaV3: true,
  },
  'gen6a-entity-v1-raw': {
    id: 'gen6a-entity-v1-raw',
    version: 'gen6a-entity-v1-raw',
    modelPath: 'data/models/gen6a-entity-v1/gen6a-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 1,
    nodes: 0,
    maxDepth: 0,
    neuralValueWeight: 1.0,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6a-entity-v1-mcts-v2': {
    id: 'gen6a-entity-v1-mcts-v2',
    version: 'gen6a-entity-v1-mcts-v2-4w',
    modelPath: 'data/models/gen6a-entity-v1/gen6a-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 4,
    nodes: 384,
    maxDepth: 4,
    maxSearchMs: 1200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6a-entity-v1-mcts-v3': {
    id: 'gen6a-entity-v1-mcts-v3',
    version: 'gen6a-entity-v1-mcts-v3-8w-cvar',
    modelPath: 'data/models/gen6a-entity-v1/gen6a-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 768,
    maxDepth: 4,
    maxSearchMs: 2200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    cvarWeight: 0.25,
    suppressT1StatusTera: true,
    antiFarmTiebreak: true,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6a-entity-v1-rootonly': {
    id: 'gen6a-entity-v1-rootonly',
    version: 'gen6a-entity-v1-rootonly-8w-cvar',
    modelPath: 'data/models/gen6a-entity-v1/gen6a-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 768,
    maxDepth: 4,
    maxSearchMs: 2200,
    neuralMode: 'root-only',
    neuralValueWeight: 0.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    cvarWeight: 0.25,
    suppressT1StatusTera: true,
    antiFarmTiebreak: true,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6b-entity-v1-raw': {
    id: 'gen6b-entity-v1-raw',
    version: 'gen6b-entity-v1-raw',
    modelPath: 'data/models/gen6b-entity-v1/gen6b-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 1,
    nodes: 0,
    maxDepth: 0,
    neuralValueWeight: 1.0,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6b-entity-v1-mcts-v2': {
    id: 'gen6b-entity-v1-mcts-v2',
    version: 'gen6b-entity-v1-mcts-v2-4w',
    modelPath: 'data/models/gen6b-entity-v1/gen6b-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 4,
    nodes: 384,
    maxDepth: 4,
    maxSearchMs: 1200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6b-entity-v1-mcts-v3': {
    id: 'gen6b-entity-v1-mcts-v3',
    version: 'gen6b-entity-v1-mcts-v3-8w-cvar',
    modelPath: 'data/models/gen6b-entity-v1/gen6b-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 768,
    maxDepth: 4,
    maxSearchMs: 2200,
    neuralValueWeight: 1.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    cvarWeight: 0.25,
    suppressT1StatusTera: true,
    antiFarmTiebreak: true,
    schemaGen6: true,
    gen6Rating: 1850,
  },
  'gen6b-entity-v1-rootonly': {
    id: 'gen6b-entity-v1-rootonly',
    version: 'gen6b-entity-v1-rootonly-8w-cvar',
    modelPath: 'data/models/gen6b-entity-v1/gen6b-entity-v1.onnx',
    priorPath: CHAMPION_PRIOR_PATH,
    worlds: 8,
    nodes: 768,
    maxDepth: 4,
    maxSearchMs: 2200,
    neuralMode: 'root-only',
    neuralValueWeight: 0.0,
    opponentSetupPrior: true,
    smartLeadAndSwitch: true,
    repetitionPenalty: 0.04,
    useTacticalLeafV2: true,
    cvarWeight: 0.25,
    suppressT1StatusTera: true,
    antiFarmTiebreak: true,
    schemaGen6: true,
    gen6Rating: 1850,
  },
};

export function isChampionLadderPolicy(id: string): id is ChampionLadderSpec['id'] {
  return Object.prototype.hasOwnProperty.call(CHAMPION_LADDER_SPECS, id);
}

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
    return {
      policy: Float32Array.from(out.policy),
      value: Float32Array.from([2 * out.value - 1]),
    };
  };

  return { encoder, evaluator };
}

export function makeEntityV3MctsBridge(predictor: Gen5EntityPredictor): {
  encoder: NeuralFeatureEncoder;
  evaluator: NeuralPolicyValueEvaluator;
} {
  const STATE_DIM = V3_ENTITY_COUNT * V3_ENTITY_DIM + V3_GLOBAL_DIM;
  const encoder: NeuralFeatureEncoder = {
    encodeState(obs: Observation): readonly number[] {
      const dummy: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle' }];
      const enc = encodeShowdownObservationV3(obs, dummy);
      const out = new Float32Array(STATE_DIM);
      out.set(enc.entities, 0);
      out.set(enc.global, V3_ENTITY_COUNT * V3_ENTITY_DIM);
      return Array.from(out);
    },
    encodeAction(obs: Observation, action: LegalAction): readonly number[] {
      const enc = encodeShowdownObservationV3(obs, [action]);
      return Array.from(enc.actions.subarray(0, V3_ACTION_DIM));
    },
  };

  const evaluator: NeuralPolicyValueEvaluator = async (batch) => {
    const n = batch.candidates;
    const entities = batch.x.subarray(0, V3_ENTITY_COUNT * V3_ENTITY_DIM);
    const global = batch.x.subarray(V3_ENTITY_COUNT * V3_ENTITY_DIM, STATE_DIM);
    const out = await predictor({
      entities: new Float32Array(entities),
      global: new Float32Array(global),
      actions: new Float32Array(batch.actions.subarray(0, n * V3_ACTION_DIM)),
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

export function makeNeuralReplyHook(predictor: Gen5EntityPredictor, schemaV3 = false) {
  const dummy: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle' }];
  return {
    setup: SETUP_MOVES,
    predict: async (obs: Observation): Promise<number[] | null> => {
      if (!obs.self.active[0] || !obs.opponent.active[0]) return null;
      const enc = schemaV3 ? encodeShowdownObservationV3(obs, dummy) : encodeShowdownObservation(obs, dummy);
      const out = await predictor(enc);
      return out.reply ? [out.reply[0], out.reply[1], out.reply[2]] : null;
    },
  };
}

let cachedPrior: { path: string; species: UsagePrior } | null = null;
function loadPrior(path: string): UsagePrior {
  if (cachedPrior?.path === path) return cachedPrior.species;
  const species = (JSON.parse(readFileSync(path, 'utf8')) as { species: UsagePrior }).species;
  cachedPrior = { path, species };
  return species;
}

/**
 * Instantiates a verified Gen 9 OU neural-guided MCTS champion policy for live
 * ladder or offline evaluation. Uses single-thread ORT execution for predictable
 * worker latency.
 */
export async function createChampionLadderPolicy(
  id: ChampionLadderSpec['id'],
  seed: number,
): Promise<Policy & { close?: () => Promise<void> }> {
  const spec = CHAMPION_LADDER_SPECS[id];
  const prior = loadPrior(spec.priorPath);

  if (spec.schemaGen6) {
    const rating = spec.gen6Rating ?? 1850;
    const predictor = await loadGen6Onnx(spec.modelPath, { intraOpNumThreads: 1, interOpNumThreads: 1 });
    if (spec.nodes <= 0) {
      const { encodeGen6Observation } = await import('./gen6-features.js');
      return {
        id: spec.id,
        version: spec.version,
        async choose(observation, legalActions) {
          if (legalActions.length <= 1) return legalActions[0]!;
          const enc = encodeGen6Observation(observation, legalActions, { rating });
          const out = await predictor(enc);
          let bestIdx = 0;
          let bestProb = -Infinity;
          for (let i = 0; i < legalActions.length; i++) {
            const p = out.policy[i] ?? -Infinity;
            if (p > bestProb) {
              bestProb = p;
              bestIdx = i;
            }
          }
          return legalActions[bestIdx]!;
        },
      };
    }
    const bridge = makeGen6MctsBridge(predictor, rating);
    const mcts = createMcts(seed, {
      worlds: spec.worlds,
      nodes: spec.nodes,
      maxDepth: spec.maxDepth,
      maxSearchMs: spec.maxSearchMs,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: spec.neuralMode ?? 'both',
      neuralValueWeight: spec.neuralValueWeight,
      tacticalOpponentPrior: true,
      opponentSetupPrior: spec.opponentSetupPrior ?? false,
      smartLeadAndSwitch: spec.smartLeadAndSwitch ?? false,
      repetitionPenalty: spec.repetitionPenalty ?? 0,
      cvarWeight: spec.cvarWeight ?? 0,
      suppressT1StatusTera: spec.suppressT1StatusTera ?? false,
      antiFarmTiebreak: spec.antiFarmTiebreak ?? false,
      replyFromObservation: makeGen6ReplyHook(predictor, rating),
      showdown: {
        prior,
        evaluateObservation: spec.useTacticalLeafV2 ? tacticalPositionValueV2 : tacticalPositionValue,
      },
    });
    return {
      id: spec.id,
      version: spec.version,
      get lastSource() { return mcts.lastSource; },
      get lastVisitDistribution() { return mcts.lastVisitDistribution; },
      get lastRootQ() { return mcts.lastRootQ; },
      get lastSimulations() { return mcts.lastSimulations; },
      choose: (observation, legalActions, options) => mcts.choose(observation, legalActions, options),
    } as Policy & { close?: () => Promise<void> };
  }

  const dims = spec.schemaV3
    ? { entityDim: V3_ENTITY_DIM, globalDim: V3_GLOBAL_DIM, actionDim: V3_ACTION_DIM }
    : undefined;
  const predictor = await loadGen5EntityOnnx(
    spec.modelPath,
    { intraOpNumThreads: 1, interOpNumThreads: 1 },
    dims,
  );
  const bridge = spec.schemaV3 ? makeEntityV3MctsBridge(predictor) : makeEntityMctsBridge(predictor);

  if (spec.rustRerank) {
    const rustScout = createRustMctsPolicy(seed ^ 0x9e3779b9, {
      worlds: 8,
      iterations: 2500,
      maxTimeMs: 150,
      batchTimeoutMs: 1500,
      prior,
      entityPredictor: predictor,
      entityPriorWeight: 0.45,
      encodeObservation: spec.schemaV3 ? encodeShowdownObservationV3 : encodeShowdownObservation,
    });
    const confirmMcts = createMcts(seed, {
      worlds: spec.worlds,
      nodes: spec.nodes,
      maxDepth: spec.maxDepth,
      maxSearchMs: spec.maxSearchMs,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: 'both',
      neuralValueWeight: spec.neuralValueWeight,
      tacticalOpponentPrior: true,
      opponentSetupPrior: spec.opponentSetupPrior ?? true,
      smartLeadAndSwitch: spec.smartLeadAndSwitch ?? true,
      repetitionPenalty: spec.repetitionPenalty ?? 0.04,
      replyFromObservation: makeNeuralReplyHook(predictor, Boolean(spec.schemaV3)),
      showdown: {
        prior,
        evaluateObservation: tacticalPositionValueV2,
      },
    });
    return {
      id: spec.id,
      version: spec.version,
      async choose(observation, legalActions, options) {
        if (legalActions.length <= 1) return legalActions[0]!;
        if (
          observation.requestType !== 'move' ||
          legalActions.length <= 4 ||
          !observation.self.active[0] ||
          !observation.opponent.active[0]
        ) {
          return confirmMcts.choose(observation, legalActions, options);
        }

        const [rustRes, neuralRes] = await Promise.allSettled([
          rustScout.choose(observation, legalActions),
          predictor(
            spec.schemaV3
              ? encodeShowdownObservationV3(observation, legalActions)
              : encodeShowdownObservation(observation, legalActions),
          ),
        ]);

        const selectedIds: string[] = [];
        const addId = (id: string) => {
          if (!selectedIds.includes(id)) selectedIds.push(id);
        };

        if (rustRes.status === 'fulfilled' && rustScout.lastSource === 'rust-mcts') {
          const dist = rustScout.lastVisitDistribution;
          const topRust = [...legalActions]
            .sort((a, b) => (dist[b.id] ?? 0) - (dist[a.id] ?? 0))
            .slice(0, 2);
          for (const a of topRust) addId(a.id);
        }

        let bestTeraId: string | null = null;
        let bestTeraProb = 0;
        if (neuralRes.status === 'fulfilled' && Array.isArray(neuralRes.value.policy)) {
          const probs = neuralRes.value.policy;
          const ranked = legalActions
            .map((action, idx) => ({ action, prob: Number(probs[idx] ?? 0) }))
            .sort((a, b) => b.prob - a.prob);
          for (const item of ranked.slice(0, 2)) addId(item.action.id);
          for (const item of ranked) {
            if (item.action.tera) {
              bestTeraId = item.action.id;
              bestTeraProb = item.prob;
              break;
            }
          }
        }

        // Guarantee high-probability Tera options stay in the pruned confirmation set.
        if (bestTeraId && bestTeraProb >= 0.12 && !selectedIds.includes(bestTeraId)) {
          if (selectedIds.length >= 4) selectedIds[3] = bestTeraId;
          else selectedIds.push(bestTeraId);
        }

        const pruned = legalActions.filter(a => selectedIds.slice(0, 4).includes(a.id));
        return confirmMcts.choose(
          observation,
          pruned.length >= 2 ? pruned : legalActions,
          options,
        );
      },
      close: () => rustScout.close(),
    };
  }

  if (spec.rustHybrid) {
    const v2 = CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'];
    const fallbackMcts = createMcts(seed ^ 0x517cc1b7, {
      worlds: v2.worlds,
      nodes: v2.nodes,
      maxDepth: v2.maxDepth,
      maxSearchMs: v2.maxSearchMs,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: 'both',
      neuralValueWeight: v2.neuralValueWeight,
      tacticalOpponentPrior: true,
      opponentSetupPrior: v2.opponentSetupPrior ?? true,
      smartLeadAndSwitch: v2.smartLeadAndSwitch ?? true,
      repetitionPenalty: v2.repetitionPenalty ?? 0.04,
      replyFromObservation: makeNeuralReplyHook(predictor, Boolean(spec.schemaV3)),
      showdown: {
        prior,
        evaluateObservation: tacticalPositionValueV2,
      },
    });
    const rustPolicy = createRustMctsPolicy(seed, {
      worlds: spec.worlds,
      iterations: spec.nodes,
      maxTimeMs: spec.maxSearchMs ?? 200,
      batchTimeoutMs: 2500,
      prior,
      entityPredictor: predictor,
      entityPriorWeight: spec.entityPriorWeight ?? 0.45,
      encodeObservation: spec.schemaV3 ? encodeShowdownObservationV3 : encodeShowdownObservation,
      fallback: fallbackMcts,
    });
    return {
      id: spec.id,
      version: spec.version,
      choose: (observation, legalActions) => rustPolicy.choose(observation, legalActions),
      close: () => rustPolicy.close(),
    };
  }

  const mcts = createMcts(seed, {
    worlds: spec.worlds,
    nodes: spec.nodes,
    maxDepth: spec.maxDepth,
    maxSearchMs: spec.maxSearchMs,
    neural: bridge.evaluator,
    neuralEncoder: bridge.encoder,
    neuralMode: spec.neuralMode ?? 'both',
    neuralValueWeight: spec.neuralValueWeight,
    tacticalOpponentPrior: true,
    opponentSetupPrior: spec.opponentSetupPrior ?? false,
    smartLeadAndSwitch: spec.smartLeadAndSwitch ?? false,
    repetitionPenalty: spec.repetitionPenalty ?? 0,
    cvarWeight: spec.cvarWeight ?? 0,
    suppressT1StatusTera: spec.suppressT1StatusTera ?? false,
    antiFarmTiebreak: spec.antiFarmTiebreak ?? false,
    replyFromObservation: makeNeuralReplyHook(predictor, Boolean(spec.schemaV3)),
    showdown: {
      prior,
      evaluateObservation: spec.useTacticalLeafV2 ? tacticalPositionValueV2 : tacticalPositionValue,
    },
  });
  return {
    id: spec.id,
    version: spec.version,
    get lastSource() { return mcts.lastSource; },
    get lastVisitDistribution() { return mcts.lastVisitDistribution; },
    get lastRootQ() { return mcts.lastRootQ; },
    get lastSimulations() { return mcts.lastSimulations; },
    choose: (observation, legalActions, options) => mcts.choose(observation, legalActions, options),
  } as Policy & { close?: () => Promise<void> };
}
