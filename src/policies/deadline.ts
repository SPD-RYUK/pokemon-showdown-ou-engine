import type { LegalAction, Observation, Policy } from '../engine/types.js';

export type DecisionSource =
  | 'live'
  | 'cache'
  | 'forced'
  | 'heuristic'
  | 'search-oneturn'
  | 'simulator-search'
  | 'fallback';

export type FallbackReason = 'deadline' | 'policy-error' | 'invalid-result';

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
  /** True when the final submission itself missed the absolute deadline. */
  deadlineMissed: boolean;
  /** Why the fallback was used, recorded separately from deadline compliance. */
  reason: FallbackReason | null;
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
  apiCalls?: unknown;
}

function httpAttemptsOf(policy: Policy): number {
  const hinted = policy as SourceHintedPolicy;
  if (typeof hinted.apiCalls === 'number') return hinted.apiCalls;
  const calls = hinted.stats?.calls;
  return typeof calls === 'number' ? calls : 0;
}

function classifySource(policy: Policy, legalActions: LegalAction[], fallbackUsed: boolean): DecisionSource {
  if (fallbackUsed) return 'fallback';
  if (legalActions.length <= 1) return 'forced';
  const hinted = policy as SourceHintedPolicy;
  if (hinted.lastSource === 'heuristic') return 'heuristic';
  if (hinted.lastSource === 'fallback') return 'fallback';
  if (hinted.lastSource === 'only-legal') return 'forced';
  if (hinted.lastSource === 'pplx') return hinted.lastFromCache ? 'cache' : 'live';
  if (hinted.lastSource === 'search-oneturn' || hinted.lastSource === 'simulator-search') return hinted.lastSource;
  // Search arms are neither the positional heuristic nor a provider call:
  // record their own policy id as the source. An internal fallback hint
  // (handled above) still wins, so fallback counts stay honest.
  if (policy.id === 'search-oneturn' || policy.id === 'simulator-search') return policy.id;
  return 'heuristic';
}

/**
 * Enforce one absolute per-decision deadline, measured from entry to submission.
 *
 * The expiry instant is computed before the policy is invoked. An async
 * policy that burns part of the budget in synchronous work before returning
 * its Promise gets only the remaining time in the race. Cancellation is
 * propagated via AbortSignal so retrying clients stop instead of starting
 * another attempt. When the final action is ready — including fallback time
 * — elapsed time is checked again: a submission past expiry is recorded as a
 * deadline miss even when the fallback reason was a policy failure.
 */
export function withDeadline(
  policy: Policy,
  options: {
    deadlineMs: number;
    fallback: Policy;
    now?: () => number;
    onDecision?: (record: DeadlineRecord) => void;
  },
): DeadlinePolicy {
  const stats: DeadlineStats = { decisions: 0, misses: 0, fallbacks: 0, latencies: [] };
  const now = options.now ?? (() => performance.now());

  const choose = async (observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> => {
    stats.decisions++;
    const started = now();
    const expiry = started + options.deadlineMs;
    const controller = new AbortController();
    let timedOut = false;
    let failed = false;
    let result: LegalAction | null = null;
    const callsBefore = httpAttemptsOf(policy);

    try {
      const maybe = policy.choose(observation, legalActions, { signal: controller.signal });
      if (maybe instanceof Promise) {
        const remaining = expiry - now();
        if (remaining <= 0) {
          timedOut = true;
          void maybe.catch(() => {});
        } else {
          let timer: NodeJS.Timeout | undefined;
          const timeout = new Promise<never>((_, reject) => {
            timer = setTimeout(() => reject(TIMEOUT), remaining);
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
        }
        if (!timedOut && now() > expiry) timedOut = true;
      } else {
        result = maybe;
        if (now() > expiry) timedOut = true;
      }
    } catch {
      failed = true;
    }

    if (timedOut || failed) controller.abort();

    const legalResult =
      result && !timedOut && !failed ? legalActions.find(candidate => candidate.id === result.id) : undefined;
    let reason: FallbackReason | null = null;
    let fallbackUsed = false;
    let action: LegalAction;
    if (timedOut || failed || !legalResult) {
      reason = failed ? 'policy-error' : timedOut ? 'deadline' : 'invalid-result';
      stats.fallbacks++;
      fallbackUsed = true;
      const fallbackResult = await options.fallback.choose(observation, legalActions);
      action = legalActions.find(candidate => candidate.id === fallbackResult.id) ?? legalActions[0]!;
    } else {
      action = legalResult;
    }

    // Final submission check: fallback time counts toward the same budget.
    const latencyMs = now() - started;
    const deadlineMissed = timedOut || latencyMs > options.deadlineMs;
    if (deadlineMissed && !timedOut) {
      timedOut = true;
      reason = reason ?? 'deadline';
    }
    if (deadlineMissed) stats.misses++;

    stats.latencies.push(latencyMs);
    options.onDecision?.({
      latencyMs,
      timedOut,
      deadlineMissed,
      reason,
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
