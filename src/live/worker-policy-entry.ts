import { parentPort, workerData } from 'node:worker_threads';
import type { Policy } from '../engine/types.js';
import { createChampionLadderPolicy, isChampionLadderPolicy } from '../policies/champion-mcts.js';
import { createPolicy } from '../policies/index.js';
import type {
  MainToWorkerMessage,
  WorkerInitData,
  WorkerToMainMessage,
} from './worker-policy.js';

function errorInfo(error: unknown): { message: string; name: string } {
  if (error && typeof error === 'object' && 'message' in error) {
    const named = error as { message: unknown; name?: unknown };
    return {
      message: String(named.message),
      name: typeof named.name === 'string' && named.name ? named.name : 'Error',
    };
  }
  return { message: String(error), name: 'Error' };
}

/** Deterministic CPU block used only by the first-decision harness delay. */
function blockCpu(ms: number): void {
  const end = performance.now() + ms;
  while (performance.now() < end) {
    // Busy-wait: the caller measures main-thread responsiveness, so this
    // must saturate the worker rather than sleeping.
  }
}

if (!parentPort) {
  throw new Error('worker-policy-entry must run inside a worker thread');
}

const port: typeof parentPort = parentPort;
const post = (message: WorkerToMainMessage): void => {
  try {
    port.postMessage(message);
  } catch {
    // Main thread is gone; there is nobody left to report to.
  }
};

const init = workerData as WorkerInitData | undefined;
if (
  !init ||
  typeof init.policyId !== 'string' ||
  init.policyId.length === 0 ||
  typeof init.seed !== 'number' ||
  !Number.isFinite(init.seed)
) {
  post({ type: 'fatal', message: 'Worker policy received invalid init data', name: 'TypeError' });
} else {
  const firstDecisionDelayMs =
    typeof init.firstDecisionDelayMs === 'number' && Number.isFinite(init.firstDecisionDelayMs)
      ? Math.max(0, init.firstDecisionDelayMs)
      : 0;

  let policy: Policy | null = null;
  try {
    policy = isChampionLadderPolicy(init.policyId)
      ? await createChampionLadderPolicy(init.policyId, init.seed)
      : createPolicy(init.policyId, init.seed);
  } catch (error) {
    post({ type: 'fatal', ...errorInfo(error) });
  }

  if (policy) {
    const activePolicy: Policy = policy;
    // One instance for the life of the worker: its seeded PRNG state carries
    // across decisions exactly as it would in-process.
    let isFirstDecision = true;
    const controllers = new Map<number, AbortController>();

    const handleChoose = async (message: Extract<MainToWorkerMessage, { type: 'choose' }>): Promise<void> => {
      const controller = new AbortController();
      controllers.set(message.requestId, controller);
      try {
        if (isFirstDecision) {
          isFirstDecision = false;
          if (firstDecisionDelayMs > 0) blockCpu(firstDecisionDelayMs);
        }
        const action = await activePolicy.choose(message.observation, message.legalActions, {
          signal: controller.signal,
        });
        const p = activePolicy as Policy & {
          lastSource?: string | null;
          lastVisitDistribution?: Record<string, number>;
          lastRootQ?: Record<string, number>;
          lastBeliefTopSets?: Record<string, unknown>;
        };
        const rootStats: Record<string, unknown> = {};
        if (p.lastSource) rootStats.source = p.lastSource;
        if (p.lastVisitDistribution && Object.keys(p.lastVisitDistribution).length > 0) {
          rootStats.visitDistribution = p.lastVisitDistribution;
        }
        if (p.lastRootQ && Object.keys(p.lastRootQ).length > 0) {
          rootStats.rootQ = p.lastRootQ;
        }
        if (p.lastBeliefTopSets && Object.keys(p.lastBeliefTopSets).length > 0) {
          rootStats.beliefTopSets = p.lastBeliefTopSets;
        }
        post({
          type: 'result',
          requestId: message.requestId,
          action,
          ...(Object.keys(rootStats).length > 0 ? { rootStats } : {}),
        });
      } catch (error) {
        post({ type: 'error', requestId: message.requestId, ...errorInfo(error) });
      } finally {
        controllers.delete(message.requestId);
      }
    };

    port.on('message', (message: MainToWorkerMessage) => {
      if (message.type === 'cancel') {
        controllers.get(message.requestId)?.abort();
        return;
      }
      void handleChoose(message);
    });

    post({ type: 'ready', id: activePolicy.id, version: activePolicy.version });
  }
}
