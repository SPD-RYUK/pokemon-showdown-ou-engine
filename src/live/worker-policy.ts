import { Worker } from 'node:worker_threads';
import type { LegalAction, Observation, Policy } from '../engine/types.js';

export interface WorkerPolicyOptions {
  /**
   * Harness-only deterministic CPU block inside the worker, applied only to
   * its first decision. The main thread stays responsive while it runs.
   */
  firstDecisionDelayMs?: number;
}

export type WorkerPolicy = Policy & { close(): Promise<void> };

/** Configuration handed to the worker thread via `workerData`. */
export interface WorkerInitData {
  policyId: string;
  seed: number;
  firstDecisionDelayMs: number;
}

export type MainToWorkerMessage =
  | { type: 'choose'; requestId: number; observation: Observation; legalActions: LegalAction[] }
  | { type: 'cancel'; requestId: number };

export type WorkerToMainMessage =
  | { type: 'ready'; id: string; version: string }
  | { type: 'result'; requestId: number; action: LegalAction; rootStats?: Record<string, unknown> }
  | { type: 'error'; requestId: number; message: string; name: string }
  | { type: 'fatal'; message: string; name: string };

const closedError = () => new Error('Worker policy is closed');

function abortReason(signal: AbortSignal): unknown {
  try {
    return signal.reason;
  } catch {
    const error = new Error('Worker policy decision aborted');
    error.name = 'AbortError';
    return error;
  }
}

interface PendingTask {
  requestId: number;
  observation: Observation;
  legalActions: LegalAction[];
  resolve: (action: LegalAction) => void;
  reject: (error: unknown) => void;
  signal?: AbortSignal;
  onAbort?: () => void;
  settled: boolean;
}

/**
 * Main-thread handle for one policy instance living in a worker thread.
 *
 * Decisions are sent strictly one at a time, preserving the worker policy's
 * instance and PRNG order. Aborting a queued decision drops it before it is
 * sent; aborting the in-flight decision rejects immediately and cancels the
 * worker-side work where the policy observes the signal, while a result that
 * still arrives afterwards is suppressed (a synchronously blocked worker
 * cannot be interrupted, but its late result never reaches the caller).
 */
class WorkerHandle {
  id = '';
  version = '';
  lastSource: string | null = null;
  lastVisitDistribution: Record<string, number> | undefined;
  lastRootQ: Record<string, number> | undefined;
  lastBeliefTopSets: Record<string, unknown> | undefined;

  private readonly worker: Worker;
  private readonly queue: PendingTask[] = [];
  private active: PendingTask | null = null;
  private nextRequestId = 1;
  private failure: Error | null = null;
  private exited = false;
  private closing = false;
  private closePromise: Promise<void> | null = null;
  private readySettled = false;
  private readonly readyPromise: Promise<void>;
  private readyResolve: () => void = () => {};
  private readyReject: (error: unknown) => void = () => {};

  constructor(init: WorkerInitData) {
    const isSource = new URL(import.meta.url).pathname.endsWith('.ts');
    const entry = new URL(isSource ? './worker-policy-entry.ts' : './worker-policy-entry.js', import.meta.url);
    this.worker = new Worker(entry, {
      workerData: init,
      // A `.ts` entry needs the tsx loader registered inside the worker;
      // a compiled `.js` entry runs on plain Node.
      execArgv: isSource ? ['--import', import.meta.resolve('tsx')] : [],
    });
    this.readyPromise = new Promise<void>((resolve, reject) => {
      this.readyResolve = resolve;
      this.readyReject = reject;
    });
    // Creation failures are delivered through waitReady(); keep the promise
    // handled if a caller only ever observes close().
    this.readyPromise.catch(() => {});

    this.worker.on('message', (message: WorkerToMainMessage) => this.onMessage(message));
    this.worker.on('error', (error: Error) => {
      if (!this.closing) this.fail(error instanceof Error ? error : new Error(String(error)));
    });
    this.worker.on('exit', code => {
      this.exited = true;
      if (this.closing) return;
      this.fail(new Error(`Worker policy exited unexpectedly (exit code ${code})`));
    });
  }

  waitReady(): Promise<void> {
    return this.readyPromise;
  }

  choose(
    observation: Observation,
    legalActions: LegalAction[],
    options?: { signal?: AbortSignal },
  ): Promise<LegalAction> {
    return new Promise<LegalAction>((resolve, reject) => {
      if (this.closing) {
        reject(closedError());
        return;
      }
      if (this.failure) {
        reject(this.failure);
        return;
      }
      if (this.exited) {
        reject(new Error('Worker policy exited unexpectedly'));
        return;
      }
      const signal = options?.signal;
      if (signal?.aborted) {
        reject(abortReason(signal));
        return;
      }
      const task: PendingTask = {
        requestId: this.nextRequestId++,
        observation,
        legalActions,
        resolve,
        reject,
        signal,
        settled: false,
      };
      if (signal) {
        task.onAbort = () => this.handleAbort(task);
        signal.addEventListener('abort', task.onAbort, { once: true });
      }
      this.queue.push(task);
      this.pump();
    });
  }

  close(): Promise<void> {
    if (this.closePromise) return this.closePromise;
    this.closing = true;
    const error = closedError();
    for (const task of this.queue.splice(0)) this.rejectTask(task, error);
    if (this.active) this.rejectTask(this.active, error);

    this.closePromise = (async () => {
      try {
        await this.worker.terminate();
      } catch {
        // Termination is best-effort during shutdown; the handle is closed
        // regardless and no further messages are accepted.
      }
      this.exited = true;
      if (this.active) {
        this.detach(this.active);
        this.active = null;
      }
      if (!this.readySettled) {
        this.readySettled = true;
        this.readyReject(error);
      }
    })();
    return this.closePromise;
  }

  private onMessage(message: WorkerToMainMessage): void {
    if (!message || typeof message !== 'object' || typeof message.type !== 'string') return;
    switch (message.type) {
      case 'ready': {
        this.id = message.id;
        this.version = message.version;
        if (!this.readySettled) {
          this.readySettled = true;
          this.readyResolve();
        }
        return;
      }
      case 'fatal': {
        const error = new Error(message.message);
        error.name = message.name || 'Error';
        this.fail(error);
        return;
      }
      case 'result': {
        const task = this.active;
        if (!task || task.requestId !== message.requestId) return; // late/stale result: suppress
        this.active = null;
        if (message.rootStats) {
          this.lastSource = typeof message.rootStats.source === 'string' ? message.rootStats.source : null;
          this.lastVisitDistribution = message.rootStats.visitDistribution as Record<string, number> | undefined;
          this.lastRootQ = message.rootStats.rootQ as Record<string, number> | undefined;
          this.lastBeliefTopSets = message.rootStats.beliefTopSets as Record<string, unknown> | undefined;
        } else {
          this.lastSource = null;
          this.lastVisitDistribution = undefined;
          this.lastRootQ = undefined;
          this.lastBeliefTopSets = undefined;
        }
        if (!task.settled) {
          const action = task.legalActions.find(candidate => candidate.id === message.action?.id);
          if (action) this.resolveTask(task, action);
          else {
            this.rejectTask(
              task,
              new Error(
                `Worker policy "${this.id}" returned a non-legal action "${message.action?.id}"`,
              ),
            );
          }
        }
        this.pump();
        return;
      }
      case 'error': {
        const task = this.active;
        if (!task || task.requestId !== message.requestId) return; // late/stale error: suppress
        this.active = null;
        if (!task.settled) {
          const error = new Error(message.message);
          error.name = message.name || 'Error';
          this.rejectTask(task, error);
        }
        this.pump();
        return;
      }
      default:
        return;
    }
  }

  private pump(): void {
    if (this.active || this.closing || this.failure || this.exited) return;
    while (this.queue.length > 0) {
      const task = this.queue.shift()!;
      if (task.settled) continue;
      this.active = task;
      try {
        const message: MainToWorkerMessage = {
          type: 'choose',
          requestId: task.requestId,
          observation: task.observation,
          legalActions: task.legalActions,
        };
        this.worker.postMessage(message);
      } catch (error) {
        this.active = null;
        this.rejectTask(task, error instanceof Error ? error : new Error(String(error)));
        continue;
      }
      break;
    }
  }

  private handleAbort(task: PendingTask): void {
    if (task.settled) return;
    if (this.active === task) {
      // Let an async worker policy stop; if it is synchronously blocked the
      // cancel is processed afterwards and the late result is suppressed by
      // the settled check in onMessage.
      try {
        this.worker.postMessage({ type: 'cancel', requestId: task.requestId } satisfies MainToWorkerMessage);
      } catch {
        // Worker already gone; the abort rejection below still lands.
      }
      this.rejectTask(task, abortReason(task.signal!));
      return;
    }
    const index = this.queue.indexOf(task);
    if (index >= 0) this.queue.splice(index, 1);
    this.rejectTask(task, abortReason(task.signal!));
  }

  private fail(error: Error): void {
    if (this.failure) return;
    this.failure = error;
    if (!this.readySettled) {
      this.readySettled = true;
      this.readyReject(error);
    }
    for (const task of this.queue.splice(0)) this.rejectTask(task, error);
    if (this.active) {
      this.rejectTask(this.active, error);
      this.active = null;
    }
  }

  private detach(task: PendingTask): void {
    if (task.signal && task.onAbort) {
      task.signal.removeEventListener('abort', task.onAbort);
      task.onAbort = undefined;
    }
  }

  private resolveTask(task: PendingTask, action: LegalAction): void {
    if (task.settled) return;
    task.settled = true;
    this.detach(task);
    task.resolve(action);
  }

  private rejectTask(task: PendingTask, error: unknown): void {
    if (task.settled) return;
    task.settled = true;
    this.detach(task);
    task.reject(error);
  }
}

/**
 * Create a policy instance inside a worker thread and return a handle to it
 * behind the shared `Policy` interface. Resolves only once the worker has
 * constructed the policy and reported ready; a creation failure (for
 * example an unknown policy id) rejects and leaves no worker behind.
 */
export async function createWorkerPolicy(
  policyId: string,
  seed: number,
  options: WorkerPolicyOptions = {},
): Promise<WorkerPolicy> {
  if (typeof policyId !== 'string' || policyId.length === 0) {
    throw new TypeError('policyId must be a non-empty string');
  }
  if (!Number.isFinite(seed)) {
    throw new TypeError(`seed must be a finite number, got ${seed}`);
  }
  const firstDecisionDelayMs = options.firstDecisionDelayMs ?? 0;
  if (!Number.isFinite(firstDecisionDelayMs) || firstDecisionDelayMs < 0) {
    throw new TypeError(
      `firstDecisionDelayMs must be a finite number >= 0, got ${options.firstDecisionDelayMs}`,
    );
  }

  const handle = new WorkerHandle({ policyId, seed, firstDecisionDelayMs });
  try {
    await handle.waitReady();
  } catch (error) {
    await handle.close().catch(() => {});
    throw error;
  }

  return {
    id: handle.id,
    version: handle.version,
    get lastSource() { return handle.lastSource; },
    get lastVisitDistribution() { return handle.lastVisitDistribution; },
    get lastRootQ() { return handle.lastRootQ; },
    get lastBeliefTopSets() { return handle.lastBeliefTopSets; },
    choose: (observation, legalActions, chooseOptions) =>
      handle.choose(observation, legalActions, chooseOptions),
    close: () => handle.close(),
  } as WorkerPolicy;
}
