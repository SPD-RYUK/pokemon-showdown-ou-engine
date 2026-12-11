import { createHash } from 'node:crypto';
import type { DecisionTransport } from './pplx.js';

/**
 * Deterministic in-process Decisions transport for offline verification.
 *
 * Always answers with the first candidate (probability 1), optionally
 * failing the first attempt for each distinct state with HTTP 500 so retry
 * counting is exercised. Delays are real (setTimeout) and abort-aware, so
 * deadline races behave as they would against the live API.
 */
export function fakeDecisionTransport(options: {
  delayMs: number;
  failFirstAttemptForState?: boolean;
  model?: string;
}): DecisionTransport {
  const attempts = new Map<string, number>();

  const wait = (ms: number, signal: AbortSignal) =>
    new Promise<void>((resolve, reject) => {
      if (signal.aborted) {
        reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
        return;
      }
      const timer = setTimeout(resolve, ms);
      signal.addEventListener(
        'abort',
        () => {
          clearTimeout(timer);
          reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
        },
        { once: true },
      );
    });

  return async request => {
    const body = JSON.parse(request.body) as {
      model?: string;
      questions: { best_action: { criteria: Record<string, string> } };
    };
    const hash = createHash('sha256').update(request.body).digest('hex');
    const attempt = (attempts.get(hash) ?? 0) + 1;
    attempts.set(hash, attempt);

    await wait(options.delayMs, request.signal);

    if (options.failFirstAttemptForState && attempt === 1) {
      return { status: 500, json: { error: 'fake transient failure' } };
    }

    const keys = Object.keys(body.questions.best_action.criteria);
    const probabilities = Object.fromEntries(keys.map((key, i) => [key, i === 0 ? 1 : 0]));
    return {
      status: 200,
      json: {
        id: 'fake-decision',
        model: options.model ?? body.model ?? 'fake',
        provider: 'fake',
        answers: {
          best_action: { type: 'choice', choice: keys[0]!, probabilities, confidence: 1 },
        },
        usage: { input_tokens: 1, output_tokens: 0, cost: 0 },
      },
    };
  };
}
