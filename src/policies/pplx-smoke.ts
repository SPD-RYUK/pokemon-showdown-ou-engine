import { runBattle } from '../engine/battle.js';
import { Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy } from '../engine/types.js';
import { validateTeamFile } from '../engine/validate.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS } from './evaluate.js';
import { createPolicy } from './index.js';
import {
  DecisionError,
  PplxDeciderClient,
  type DecisionTransport,
} from './pplx.js';

export interface PplxSmokeReport {
  model: string;
  valid: boolean;
  fallbackUsed: boolean;
  chosenAction: { id: string; choice: string; label: string } | null;
  latencyMs: number;
  calls: number;
  cacheHits: number;
  reason: string | null;
  probabilitiesByActionId?: Record<string, number>;
  responseModel?: string;
  usage?: { inputTokens?: number; outputTokens?: number; cost?: number };
  fixture: { seed: [number, number, number, number]; legalActions: number };
}

export interface PplxSmokeOptions {
  apiKey?: string;
  model?: string;
  timeoutMs?: number;
  seed?: [number, number, number, number];
  clientOptions?: {
    transport?: DecisionTransport;
    maxAttempts?: number;
    sleep?: (ms: number) => Promise<void>;
  };
}

/**
 * One-decision live check: capture the first move decision of a fixed-seed
 * battle, ask PPLX Decider once, and validate its choice against the legal
 * actions. The check counts as passing only when OpenRouter returns a valid
 * choice; otherwise the positional fallback action is reported with
 * `valid: false`. The API key never appears in the report.
 */
export async function runPplxSmoke(options: PplxSmokeOptions = {}): Promise<PplxSmokeReport> {
  const seed = options.seed ?? [11, 22, 33, 44];
  let captured: { observation: Observation; legal: LegalAction[] } | null = null;
  const inner = createPolicy('positional-heuristic', 11);
  const capturing: Policy = {
    id: 'capture',
    version: '1',
    choose(observation, actions) {
      if (!captured && observation.requestType === 'move' && actions.length > 1) {
        captured = { observation: structuredClone(observation), legal: structuredClone(actions) };
      }
      return inner.choose(observation, actions);
    },
  };

  await runBattle({
    id: 'pplx-smoke-fixture',
    format: 'gen9ou',
    seed,
    p1: { name: 'Alpha', team: validateTeamFile('data/teams/curated/offense.txt').team, policy: capturing },
    p2: { name: 'Bravo', team: validateTeamFile('data/teams/curated/balance.txt').team, policy: createPolicy('greedy-damage', 22) },
  });

  if (!captured) throw new Error('Smoke fixture produced no move decision');

  const { observation, legal } = captured as { observation: Observation; legal: LegalAction[] };
  const client = new PplxDeciderClient({
    apiKey: options.apiKey ?? process.env.OPENROUTER_API_KEY,
    model: options.model,
    timeoutMs: options.timeoutMs,
    transport: options.clientOptions?.transport,
    maxAttempts: options.clientOptions?.maxAttempts,
    sleep: options.clientOptions?.sleep,
  });
  const scores = evaluateActions(observation, legal, POSITIONAL_WEIGHTS);
  const fallback = chooseBest(scores, new Prng(99));

  try {
    const result = await client.decide(observation, legal, scores);
    return {
      model: client.model,
      valid: true,
      fallbackUsed: false,
      chosenAction: { id: result.action.id, choice: result.action.choice, label: result.action.label },
      latencyMs: Math.round(result.latencyMs * 100) / 100,
      calls: client.stats.calls,
      cacheHits: client.stats.cacheHits,
      reason: null,
      probabilitiesByActionId: result.probabilitiesByActionId,
      responseModel: result.responseModel,
      usage: result.usage,
      fixture: { seed, legalActions: legal.length },
    };
  } catch (error) {
    return {
      model: client.model,
      valid: false,
      fallbackUsed: true,
      chosenAction: { id: fallback.id, choice: fallback.choice, label: fallback.label },
      latencyMs: Math.round((client.stats.lastLatencyMs ?? 0) * 100) / 100,
      calls: client.stats.calls,
      cacheHits: client.stats.cacheHits,
      reason: error instanceof DecisionError ? error.code : 'error',
      fixture: { seed, legalActions: legal.length },
    };
  }
}
