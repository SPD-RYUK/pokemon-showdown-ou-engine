import type { LegalAction, Observation, Policy } from '../engine/types.js';

export interface DeadlineStats {
  decisions: number;
  misses: number;
  fallbacks: number;
  latencies: number[];
}

export interface DeadlineRecord {
  latencyMs: number;
  timedOut: boolean;
  fallbackUsed: boolean;
}

export type DeadlinePolicy = Policy & { readonly deadlineMs: number; readonly stats: DeadlineStats };

const TIMEOUT = Symbol('deadline-timeout');

/**
 * Enforce one shared per-decision deadline around any policy.
 *
 * Async policies are raced against the deadline: a late result is discarded
 * and the local fallback is submitted instead. Synchronous policies cannot
 * be preempted, so their elapsed time is measured and the fallback replaces
 * an over-deadline result. Every decision records latency, misses and
 * fallback use for reporting.
 */
export function withDeadline(
  policy: Policy,
  options: {
    deadlineMs: number;
    fallback: Policy;
    onDecision?: (record: DeadlineRecord) => void;
  },
): DeadlinePolicy {
  const stats: DeadlineStats = { decisions: 0, misses: 0, fallbacks: 0, latencies: [] };

  const choose = async (observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> => {
    stats.decisions++;
    const started = performance.now();
    let timedOut = false;
    let failed = false;
    let result: LegalAction | null = null;

    try {
      const maybe = policy.choose(observation, legalActions);
      if (maybe instanceof Promise) {
        let timer: NodeJS.Timeout | undefined;
        const timeout = new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(TIMEOUT), options.deadlineMs);
        });
        try {
          result = await Promise.race([maybe, timeout]);
        } catch (error) {
          void maybe.catch(() => {});
          if (error === TIMEOUT) timedOut = true;
          else failed = true;
        } finally {
          if (timer) clearTimeout(timer);
        }
      } else {
        result = maybe;
        if (performance.now() - started > options.deadlineMs) timedOut = true;
      }
    } catch {
      failed = true;
    }

    const latencyMs = performance.now() - started;
    let fallbackUsed = false;
    let action: LegalAction;
    const legalResult = result ? legalActions.find(candidate => candidate.id === result.id) : undefined;
    if (timedOut || failed || !legalResult) {
      if (timedOut) stats.misses++;
      stats.fallbacks++;
      fallbackUsed = true;
      const fallbackResult = await options.fallback.choose(observation, legalActions);
      action = legalActions.find(candidate => candidate.id === fallbackResult.id) ?? legalActions[0]!;
    } else {
      action = legalResult;
    }

    stats.latencies.push(latencyMs);
    options.onDecision?.({ latencyMs, timedOut, fallbackUsed });
    return action;
  };

  return {
    id: policy.id,
    version: policy.version,
    deadlineMs: options.deadlineMs,
    stats,
    choose,
  };
}
