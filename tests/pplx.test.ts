import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import {
  PplxDeciderClient,
  PplxPolicy,
  buildDecisionState,
  type DecisionHttpRequest,
  type DecisionTransport,
} from '../src/policies/pplx.js';
import { runPplxSmoke } from '../src/policies/pplx-smoke.js';

const mon = (species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident: `p1: ${species}`,
  species,
  level: 100,
  gender: '',
  hpPercent: 100,
  hpText: '100/100',
  status: '',
  fainted: false,
  active: true,
  boosts: {},
  revealedMoves: [],
  terastallized: false,
  ...overrides,
});

const observation = (): Observation => ({
  battleId: 'pplx-test',
  turn: 3,
  player: 'p1',
  format: 'gen9ou',
  requestType: 'move',
  self: {
    active: [mon('Great Tusk', { moves: ['headlongrush', 'rapidspin'], stats: { hp: 371, atk: 361, def: 298, spa: 127, spd: 143, spe: 300 } })],
    bench: [mon('Kingambit', { active: false })],
    roster: [],
  },
  opponent: {
    active: [mon('Gholdengo', { hpPercent: 80, hpText: '80/100', revealedMoves: ['shadowball'] })],
    revealed: [],
  },
  field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
  history: [],
});

const legal: LegalAction[] = [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Headlong Rush', moveId: 'headlongrush', targetIndex: 1 },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Rapid Spin', moveId: 'rapidspin', targetIndex: 2 },
  { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Switch to Kingambit', targetIndex: 2 },
];

const validBody = (choice = 'a1', probabilities: Record<string, number> = { a0: 0.2, a1: 0.5, a2: 0.3 }) => ({
  id: 'gen-dec-test',
  model: 'perplexity/pplx-decider-v1.3:free',
  provider: 'Perplexity',
  answers: {
    best_action: { type: 'choice', choice, probabilities, confidence: probabilities[choice] },
  },
  usage: { input_tokens: 10, output_tokens: 0, cost: 0 },
});

function recorder(handler: (req: DecisionHttpRequest) => Promise<{ status: number; json: unknown }>) {
  const requests: DecisionHttpRequest[] = [];
  const transport: DecisionTransport = async req => {
    requests.push(req);
    return handler(req);
  };
  return { requests, transport };
}

const policy = (transport: DecisionTransport, apiKey: string | undefined = 'test-key') =>
  new PplxPolicy({
    rng: new Prng(7),
    client: new PplxDeciderClient({ apiKey, transport, sleep: async () => {} }),
  });

describe('PplxDeciderClient (fake transport)', () => {
  it('maps a valid choice back to the legal action and sends candidate keys', async () => {
    const { requests, transport } = recorder(async () => ({ status: 200, json: validBody('a1') }));
    const pplx = policy(transport);

    const action = await pplx.choose(observation(), legal);

    expect(action.id).toBe('move:2');
    expect(pplx.stats).toMatchObject({ calls: 1, cacheHits: 0, fallbacks: 0, successes: 1 });
    expect(pplx.stats.lastLatencyMs).toBeGreaterThanOrEqual(0);
    const body = JSON.parse(requests[0]!.body) as { model: string; questions: { best_action: { criteria: Record<string, string> } } };
    expect(body.model).toBe('perplexity/pplx-decider-v1.3:free');
    expect(Object.keys(body.questions.best_action.criteria)).toEqual(['a0', 'a1', 'a2']);
    expect(requests[0]!.headers.Authorization).toBe('Bearer test-key');
  });

  it('caches by model/state/candidates: second identical decision is a hit', async () => {
    const { requests, transport } = recorder(async () => ({ status: 200, json: validBody('a0', { a0: 0.7, a1: 0.2, a2: 0.1 }) }));
    const pplx = policy(transport);

    const first = await pplx.choose(observation(), legal);
    const second = await pplx.choose(observation(), legal);

    expect(second.id).toBe(first.id);
    expect(requests).toHaveLength(1);
    expect(pplx.stats).toMatchObject({ calls: 1, cacheHits: 1, successes: 2 });
  });

  it('falls back when the returned choice is not a legal candidate', async () => {
    const { transport } = recorder(async () => ({ status: 200, json: validBody('a9', { a9: 1 }) }));
    const pplx = policy(transport);

    const action = await pplx.choose(observation(), legal);

    expect(legal.map(candidate => candidate.id)).toContain(action.id);
    expect(pplx.stats.fallbacks).toBe(1);
    expect(pplx.stats.lastReason).toBeTruthy();
  });

  it('falls back on malformed probability vectors', async () => {
    const cases: Array<Record<string, number>> = [
      { a0: 0.2, a1: 0.5 }, // missing candidate
      { a0: 0.2, a1: 0.5, a2: 0.3, a3: 0.1 }, // unknown key (and bad sum)
      { a0: 0.2, a1: 0.9, a2: 0.3 }, // sum != 1
      { a0: -0.1, a1: 0.6, a2: 0.5 }, // negative
      { a0: 0.2, a1: Number.NaN, a2: 0.3 }, // non-finite
    ];
    for (const probabilities of cases) {
      const { transport } = recorder(async () => ({ status: 200, json: validBody('a1', probabilities) }));
      const pplx = policy(transport);
      const action = await pplx.choose(observation(), legal);
      expect(legal.map(candidate => candidate.id)).toContain(action.id);
      expect(pplx.stats.fallbacks).toBe(1);
      expect(pplx.stats.successes).toBe(0);
    }
  });

  it('accepts a tied argmax when the returned choice is one of the maxima', async () => {
    const { transport } = recorder(async () => ({
      status: 200,
      json: validBody('a1', { a0: 0.5, a1: 0.5, a2: 0 }),
    }));
    const pplx = policy(transport);

    const action = await pplx.choose(observation(), legal);

    expect(action.id).toBe('move:2');
    expect(pplx.stats).toMatchObject({ fallbacks: 0, successes: 1 });
  });

  it('accepts provider-rounded probabilities whose sum is within rounding tolerance of 1', async () => {
    // 13 candidates rounded to 3 decimals can sum to ~0.994 legitimately.
    const manyLegal: LegalAction[] = Array.from({ length: 13 }, (_, i) => ({
      id: `move:${i + 1}`, kind: 'move', choice: `move ${i + 1}`, label: `Move ${i + 1}`, moveId: 'tackle', targetIndex: i + 1,
    }));
    const probabilities: Record<string, number> = { a0: 0.2 };
    for (let i = 1; i < 13; i++) probabilities[`a${i}`] = 0.0662; // sum = 0.2 + 12*0.0662 = 0.9944
    const { transport } = recorder(async () => ({ status: 200, json: validBody('a0', probabilities) }));
    const pplx = policy(transport);

    const action = await pplx.choose(observation(), manyLegal);

    expect(action.id).toBe('move:1');
    expect(pplx.stats).toMatchObject({ fallbacks: 0, successes: 1 });
  });

  it('falls back when choice disagrees with the argmax probability', async () => {
    const { transport } = recorder(async () => ({ status: 200, json: validBody('a0', { a0: 0.1, a1: 0.8, a2: 0.1 }) }));
    const pplx = policy(transport);

    await pplx.choose(observation(), legal);

    expect(pplx.stats.fallbacks).toBe(1);
  });

  it('falls back on refusal, HTTP errors and timeouts', async () => {
    const refusal = recorder(async () => ({
      status: 200,
      json: { answers: { best_action: { type: 'refusal' } }, usage: {}, model: 'x' },
    }));
    const p1 = policy(refusal.transport);
    await p1.choose(observation(), legal);
    expect(p1.stats).toMatchObject({ fallbacks: 1, successes: 0 });

    const http = recorder(async () => ({ status: 500, json: { error: 'boom' } }));
    const p2 = new PplxPolicy({
      rng: new Prng(7),
      client: new PplxDeciderClient({ apiKey: 'k', transport: http.transport, maxAttempts: 1, sleep: async () => {} }),
    });
    await p2.choose(observation(), legal);
    expect(p2.stats.fallbacks).toBe(1);
    expect(p2.stats.lastReason).toContain('http');

    const slow: DecisionTransport = async req => {
      await new Promise((resolve, reject) => {
        const timer = setTimeout(resolve, 60);
        req.signal.addEventListener('abort', () => {
          clearTimeout(timer);
          reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
        });
      });
      return { status: 200, json: validBody() };
    };
    const p3 = new PplxPolicy({
      rng: new Prng(7),
      client: new PplxDeciderClient({ apiKey: 'k', transport: slow, timeoutMs: 5, maxAttempts: 1, sleep: async () => {} }),
    });
    await p3.choose(observation(), legal);
    expect(p3.stats.fallbacks).toBe(1);
    expect(p3.stats.lastReason).toContain('timeout');
  });

  it('falls back without any API call when no key is configured', async () => {
    const { requests, transport } = recorder(async () => ({ status: 200, json: validBody() }));
    const pplx = policy(transport, '');

    const action = await pplx.choose(observation(), legal);

    expect(legal.map(candidate => candidate.id)).toContain(action.id);
    expect(requests).toHaveLength(0);
    expect(pplx.stats).toMatchObject({ calls: 0, fallbacks: 1 });
    expect(pplx.stats.lastReason).toBe('no-api-key');
  });

  it('never leaks the API key into reports or error reasons', async () => {
    const secret = 'sk-or-secret-do-not-print';
    const { transport } = recorder(async () => ({ status: 500, json: { error: `echo ${secret}` } }));
    const pplx = new PplxPolicy({
      rng: new Prng(7),
      client: new PplxDeciderClient({ apiKey: secret, transport, maxAttempts: 1, sleep: async () => {} }),
    });

    await pplx.choose(observation(), legal);

    expect(JSON.stringify(pplx.stats)).not.toContain(secret);
  });

  it('propagates cancellation into retry backoff: no further attempt starts', async () => {
    let calls = 0;
    const transport: DecisionTransport = async () => {
      calls++;
      return { status: 500, json: { error: 'transient' } };
    };
    const client = new PplxDeciderClient({ apiKey: 'k', transport, maxAttempts: 5 });
    const controller = new AbortController();
    const started = performance.now();
    const abortTimer = setTimeout(() => controller.abort(), 30);

    await expect(client.decide(observation(), legal, undefined, { signal: controller.signal })).rejects.toMatchObject({
      code: 'cancelled',
    });
    clearTimeout(abortTimer);

    expect(calls).toBe(1);
    expect(performance.now() - started).toBeLessThan(200);
  });

  it('journals a provider response outcome once, even when retry backoff is cancelled', async () => {
    const { mkdtempSync, readFileSync, rmSync } = await import('node:fs');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { appendFileSync } = await import('node:fs');
    const { loadDispatchJournal } = await import('../src/report/telemetry.js');
    const dir = mkdtempSync(join(tmpdir(), 'pplx-journal-'));
    try {
      const journalPath = join(dir, 'dispatch-journal.jsonl');
      const transport: DecisionTransport = async () => ({ status: 500, json: { error: 'transient' } });
      const client = new PplxDeciderClient({ apiKey: 'k', transport, maxAttempts: 5 });
      const controller = new AbortController();
      const abortTimer = setTimeout(() => controller.abort(), 30);
      await expect(
        client.decide(observation(), legal, undefined, {
          signal: controller.signal,
          dispatch: {
            battleId: 'b1', attempt: 1, seat: 'p1', decisionIndex: 1, arm: 'standard',
            journal: entry => appendFileSync(journalPath, `${JSON.stringify(entry)}\n`),
          },
        }),
      ).rejects.toMatchObject({ code: 'cancelled' });
      clearTimeout(abortTimer);

      const journal = loadDispatchJournal(journalPath);
      expect(journal.totals).toMatchObject({ dispatches: 1, confirmed: 1, unknown: 0, responses: 1, errors: 0 });
      const lines = readFileSync(journalPath, 'utf8').split('\n').filter(Boolean);
      expect(lines).toHaveLength(2); // exactly one intent + one outcome
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('short-circuits wait and single-action decisions without calling the API', async () => {
    const { requests, transport } = recorder(async () => ({ status: 200, json: validBody() }));
    const pplx = policy(transport);

    expect((await pplx.choose(observation(), [legal[0]!])).id).toBe('move:1');
    expect(requests).toHaveLength(0);
  });

  it('builds state from player-visible information only', () => {
    const state = buildDecisionState(observation(), legal);
    const parsed = JSON.parse(state) as { opponent_active: Array<Record<string, unknown>> };

    expect(state).not.toContain('Leftovers'); // opponent item not revealed anywhere in the fixture
    expect(parsed.opponent_active[0]!.revealedMoves).toEqual(['shadowball']);
    expect(JSON.stringify(parsed)).not.toContain('secret');
  });
});

describe('PplxPolicy in a real battle (fake transport)', () => {
  it('completes a battle with async decisions and no fallbacks', async () => {
    const { runBattle } = await import('../src/engine/battle.js');
    const { validateTeamFile } = await import('../src/engine/validate.js');
    const adaptive: DecisionTransport = async req => {
      const body = JSON.parse(req.body) as { questions: { best_action: { criteria: Record<string, string> } } };
      const keys = Object.keys(body.questions.best_action.criteria);
      const probabilities = Object.fromEntries(keys.map((key, i) => [key, i === 0 ? 1 : 0]));
      return {
        status: 200,
        json: {
          model: 'perplexity/pplx-decider-v1.3:free',
          answers: { best_action: { type: 'choice', choice: keys[0]!, probabilities, confidence: 1 } },
          usage: { input_tokens: 1, output_tokens: 0, cost: 0 },
        },
      };
    };
    const pplx = policy(adaptive);
    const { createPolicy } = await import('../src/policies/index.js');

    const result = await runBattle({
      id: 'pplx-battle',
      format: 'gen9ou',
      seed: [5, 6, 7, 8],
      p1: { name: 'Alpha', team: validateTeamFile('data/teams/curated/offense.txt').team, policy: pplx },
      p2: { name: 'Bravo', team: validateTeamFile('data/teams/curated/balance.txt').team, policy: createPolicy('greedy-damage', 3) },
    });

    expect(result.winner).not.toBeNull();
    expect(pplx.stats.successes).toBeGreaterThan(0);
    expect(pplx.stats.fallbacks).toBe(0);
    expect(result.rejected.p1).toEqual([]);
  }, 120_000);
});

describe('runPplxSmoke (fake transport)', () => {
  it('reports a valid live-equivalent choice with no fallback', async () => {
    const { transport } = recorder(async () => ({ status: 200, json: validBody('a0', { a0: 0.6, a1: 0.2, a2: 0.2, a3: 0 }) }));
    // Capture legal count varies by fixture; use a transport that echoes argmax over whatever keys arrive.
    const adaptive: DecisionTransport = async req => {
      const body = JSON.parse(req.body) as { questions: { best_action: { criteria: Record<string, string> } } };
      const keys = Object.keys(body.questions.best_action.criteria);
      const probabilities = Object.fromEntries(keys.map((key, i) => [key, i === 0 ? 1 : 0]));
      const response = await transport(req).catch(() => ({ status: 200, json: validBody(keys[0]!, probabilities) }));
      return response.status === 200 ? { status: 200, json: validBody(keys[0]!, probabilities) } : response;
    };
    void adaptive;

    const report = await runPplxSmoke({
      apiKey: 'test-key',
      clientOptions: { transport: adaptive, sleep: async () => {} },
    });

    expect(report.model).toBe('perplexity/pplx-decider-v1.3:free');
    expect(report.valid).toBe(true);
    expect(report.fallbackUsed).toBe(false);
    expect(report.chosenAction).not.toBeNull();
    expect(report.latencyMs).toBeGreaterThanOrEqual(0);
    expect(JSON.stringify(report)).not.toContain('test-key');
  }, 120_000);

  it('reports fallback and valid=false when the API cannot answer', async () => {
    const failing: DecisionTransport = async () => ({ status: 503, json: { error: 'down' } });
    const report = await runPplxSmoke({
      apiKey: 'test-key',
      clientOptions: { transport: failing, maxAttempts: 1, sleep: async () => {} },
    });

    expect(report.valid).toBe(false);
    expect(report.fallbackUsed).toBe(true);
    expect(report.chosenAction).not.toBeNull();
  }, 120_000);
});
