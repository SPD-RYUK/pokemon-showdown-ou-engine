import type { LegalAction, Observation, Policy } from '../engine/types.js';

export type DecisionSource = 'live' | 'cache' | 'forced' | 'heuristic' | 'fallback';

export interface DeadlineStats {
  decisions: number;
  misses: number;
  fallbacks: number;
  latencies: number[];
}

export interface DeadlineRecord {
  /** Entry-to-submission latency, including fallback time. */
  latencyMs: number;
  timedOut: boolean;
  fallbackUsed: boolean;
  source: DecisionSource;
  /** HTTP attempts made by the wrapped policy during this decision. */
  httpAttempts: number;
  actionId: string;
}

export type DeadlinePolicy = Policy & { readonly deadlineMs: number; readonly stats: DeadlineStats };

const TIMEOUT = Symbol('deadline-timeout');

interface SourceHintedPolicy {
  lastSource?: unknown;
  lastFromCache?: unknown;
  stats?: { calls?: unknown };
}

function httpAttemptsOf(policy: Policy): number {
  const hinted = policy as SourceHintedPolicy & { apiCalls?: unknown };
  if (typeof hinted.apiCalls === 'number') return hinted.apiCalls;
  const calls = hinted.stats?.calls;
  return typeof calls === 'number' ? calls : 0;
}

function classifySource(policy: Policy, legalActions: LegalAction[], fallbackUsed: boolean): DecisionSource {
  if (fallbackUsed) return 'fallback';
  if (legalActions.length <= 1) return 'forced';
  const hinted = policy as SourceHintedPolicy;
  if (hinted.lastSource === 'fallback') return 'fallback';
  if (hinted.lastSource === 'only-legal') return 'forced';
  if (hinted.lastSource === 'pplx') return hinted.lastFromCache ? 'cache' : 'live';
  return 'heuristic';
}

/**
 * Enforce one shared per-decision deadline, measured from entry to submission.
 *
 * The budget starts before the policy is invoked. Async policies are raced
 * against it and receive an AbortSignal so cancellable work (e.g. PPLX HTTP
 * retries) stops instead of starting another attempt; results that arrive
 * after the deadline — including synchronous work that blocked the event loop
 * before returning — are discarded and the fallback is submitted exactly
 * once. Synchronous policies cannot be preempted, so their elapsed time is
 * checked before accepting the result and the blocked time is honestly
 * recorded in the submission latency.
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
    const controller = new AbortController();
    let timedOut = false;
    let failed = false;
    let result: LegalAction | null = null;
    const callsBefore = httpAttemptsOf(policy);

    try {
      const maybe = policy.choose(observation, legalActions, { signal: controller.signal });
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
        // Synchronous work inside an async policy can finish before any
        // timer fires yet still blow the budget; check elapsed honestly.
        if (!timedOut && performance.now() - started > options.deadlineMs) timedOut = true;
      } else {
        result = maybe;
        if (performance.now() - started > options.deadlineMs) timedOut = true;
      }
    } catch {
      failed = true;
    }

    if (timedOut || failed) controller.abort();

    let fallbackUsed = false;
    let action: LegalAction;
    const legalResult = result && !timedOut && !failed ? legalActions.find(candidate => candidate.id === result.id) : undefined;
    if (timedOut || failed || !legalResult) {
      if (timedOut) stats.misses++;
      stats.fallbacks++;
      fallbackUsed = true;
      const fallbackResult = await options.fallback.choose(observation, legalActions);
      action = legalActions.find(candidate => candidate.id === fallbackResult.id) ?? legalActions[0]!;
    } else {
      action = legalResult;
    }

    const latencyMs = performance.now() - started;
    stats.latencies.push(latencyMs);
    options.onDecision?.({
      latencyMs,
      timedOut,
      fallbackUsed,
      source: classifySource(policy, legalActions, fallbackUsed),
      httpAttempts: Math.max(0, httpAttemptsOf(policy) - callsBefore),
      actionId: action.id,
    });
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
