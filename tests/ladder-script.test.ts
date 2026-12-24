import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { parseLadderArgs, runLadder } from '../scripts/ladder.js';
import type { Transport } from '../src/live/client.js';
import { createWorkerPolicy } from '../src/live/worker-policy.js';
import type { Policy } from '../src/engine/types.js';

const PASSWORD = 'sentinel-password-NEVER-LOG';
const ENV = { SHOWDOWN_PUBLIC_USERNAME: 'MyBot', SHOWDOWN_PUBLIC_PASSWORD: PASSWORD };
const ROOM = 'battle-gen9ou-2000000001';
const tick = async (ms = 0) => {
  await new Promise(resolve => setTimeout(resolve, ms));
  for (let i = 0; i < 5; i++) await new Promise(resolve => setTimeout(resolve, 0));
};

function harness(accountType = '10') {
  const sent: string[] = [];
  let handlers: { message?: (data: string) => void; close?: () => void } = {};
  const transport: Transport = { send: data => sent.push(data), close: () => handlers.close?.() };
  const transportFactory = vi.fn((_url: string, h: typeof handlers) => { handlers = h; return transport; });
  const fetchFn = vi.fn(async () => ({ ok: true, status: 200, text: async () => `]{"assertion":"abc123challenge,mybot,${accountType},1,localhost;assert123"}` }));
  const closed: number[] = [];
  const createPrimaryPolicy = vi.fn(async (game: number) => {
    const policy: Policy & { close(): Promise<void> } = {
      id: 'simulator-search',
      version: 'frozen-test',
      choose: (_o, actions) => actions[0]!,
      close: async () => { closed.push(game); },
    };
    return policy;
  });
  return { sent, transportFactory, fetchFn, createPrimaryPolicy, closed, push: (data: string) => handlers.message?.(data) };
}

const dirs: string[] = [];
afterEach(() => { for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true }); });
function freshDir() {
  const dir = mkdtempSync(join(tmpdir(), 'ladder-script-'));
  dirs.push(dir);
  return dir;
}

describe('ladder CLI parsing', () => {
  it('defaults to a network-free dry run of one gen9ou game', () => {
    const options = parseLadderArgs([]);
    expect(options).toMatchObject({ mode: 'dry-run', games: 1, format: 'gen9ou', policyId: 'simulator-search', teamId: 'balance' });
  });

  it('live needs explicit rated-ladder confirmation and a named bot account', () => {
    expect(() => parseLadderArgs(['--live'])).toThrow(/confirm-rated-ladder/);
    expect(() => parseLadderArgs(['--live', '--confirm-rated-ladder'])).toThrow(/bot-account/);
    expect(() => parseLadderArgs(['--live', '--confirm-rated-ladder', '--bot-account', 'MyBot'])).toThrow(/journal|resume/);
    expect(parseLadderArgs(['--live', '--confirm-rated-ladder', '--bot-account', 'MyBot', '--journal', 'x.jsonl']).mode).toBe('live');
    expect(() => parseLadderArgs(['--confirm-rated-ladder'])).toThrow(/--live/);
  });

  it('refuses mixed modes, suspect formats, challenges and overrides', () => {
    expect(() => parseLadderArgs(['--login-only', '--live'])).toThrow(/login-only/);
    expect(() => parseLadderArgs(['--format', 'gen9oususpecttest'])).toThrow(/gen9ou/);
    expect(() => parseLadderArgs(['--policy', 'positional-heuristic'])).toThrow(/simulator-search/);
    expect(() => parseLadderArgs(['--team', 'stall'])).toThrow(/balance/);
    expect(() => parseLadderArgs(['--challenge', 'Alice'])).toThrow(/unknown/i);
    expect(() => parseLadderArgs(['--games', '0'])).toThrow(/games/);
  });
});

describe('runLadder', () => {
  it('dry run validates balance and plans without any transport', async () => {
    const h = harness();
    const summary = await runLadder(parseLadderArgs(['--games', '2']), ENV, { transportFactory: h.transportFactory as never });
    expect(summary.mode).toBe('dry-run');
    expect(summary.plannedActions).toEqual(['|/utm <balance-packed-team>', '|/search gen9ou', '/timer on']);
    expect(summary.teamSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(h.transportFactory).not.toHaveBeenCalled();
    expect(JSON.stringify(summary)).not.toContain(PASSWORD);
  });

  it('login-only authenticates, reports the group and sends nothing but /trn', async () => {
    const h = harness();
    const running = runLadder(parseLadderArgs(['--login-only', '--sync-ms', '200']), ENV, {
      transportFactory: h.transportFactory as never, fetchFn: h.fetchFn as never,
    });
    await tick(5);
    h.push('|challstr|4|abc123challenge');
    await tick(5);
    h.push('|updateuser| MyBot|1|1|{}\n|updatesearch|{"searching":[],"games":null}');
    const summary = await running;
    expect(summary).toMatchObject({ mode: 'login-only', userid: 'mybot', group: ' ', botAccount: true, searchStateObserved: true, searching: [], games: [] });
    expect(h.sent).toHaveLength(1);
    expect(h.sent[0]).toMatch(/^\|\/trn MyBot,0,/);
    expect(JSON.stringify(summary)).not.toContain(PASSWORD);
    expect(JSON.stringify(summary)).not.toContain('assert123');
  });

  it('live without credentials or with a mismatched bot account refuses before any transport', async () => {
    const h = harness();
    const dir = freshDir();
    const args = ['--live', '--confirm-rated-ladder', '--bot-account', 'MyBot', '--journal', join(dir, 'j.jsonl')];
    await expect(runLadder(parseLadderArgs(args), {}, { transportFactory: h.transportFactory as never })).rejects.toThrow(/SHOWDOWN_PUBLIC/);
    const other = ['--live', '--confirm-rated-ladder', '--bot-account', 'OtherBot', '--journal', join(dir, 'j2.jsonl')];
    await expect(runLadder(parseLadderArgs(other), ENV, { transportFactory: h.transportFactory as never })).rejects.toThrow(/bot-account/);
    expect(h.transportFactory).not.toHaveBeenCalled();
  });

  it('live mock: one rated game, durable redacted journal, then resume refuses to replay a finished run', async () => {
    const h = harness();
    const dir = freshDir();
    const journal = join(dir, 'run', 'journal.jsonl');
    const args = ['--live', '--confirm-rated-ladder', '--bot-account', 'MyBot', '--journal', journal, '--settle-ms', '20'];
    const running = runLadder(parseLadderArgs(args), ENV, {
      transportFactory: h.transportFactory as never,
      fetchFn: h.fetchFn as never,
      createPrimaryPolicy: h.createPrimaryPolicy,
    });
    await tick(5);
    h.push('|challstr|4|abc123challenge');
    await tick(5);
    h.push('|updateuser| MyBot|1|1|{}\n|updatesearch|{"searching":[],"games":null}');
    await tick(5);
    h.push('|updatesearch|{"searching":["gen9ou"],"games":null}');
    h.push(`>${ROOM}-privatepw\n|init|battle\n|player|p1|MyBot|1|1500\n|player|p2|Opp|2|1490\n|tier|[Gen 9] OU\n|rated|\n|start|\n|turn|1`);
    h.push(`>${ROOM}\n|move|p2a: Nickname|Calm Mind|p2a: Nickname\n|c|Other|secret-chat`);
    h.push(`>${ROOM}\n|win|MyBot`);
    const summary = await running;

    expect(summary).toMatchObject({ mode: 'live', state: 'done', reason: 'complete', results: { win: 1, loss: 0, tie: 0 } });
    expect(h.sent.filter(s => s.includes('/search'))).toEqual(['|/search gen9ou']);
    expect(h.sent.some(s => /\/(challenge|accept)/.test(s))).toBe(false);
    expect(h.sent).toContain(`${ROOM}-privatepw|/timer on`);
    expect(h.closed).toEqual([0]);
    expect(existsSync(journal)).toBe(true);
    const text = readFileSync(journal, 'utf8');
    expect(text).toContain('Calm Mind');
    expect(text).not.toContain('Nickname');
    expect(text).not.toContain('secret-chat');
    expect(text).not.toContain(PASSWORD);
    expect(text).not.toContain('assert123');
    expect(text).not.toContain('Gliscor|');
    expect(text).toContain('"type":"result"');
    expect(JSON.stringify(summary)).not.toContain(PASSWORD);

    const h2 = harness();
    const resume = ['--live', '--confirm-rated-ladder', '--bot-account', 'MyBot', '--resume', journal];
    await expect(runLadder(parseLadderArgs(resume), ENV, {
      transportFactory: h2.transportFactory as never, createPrimaryPolicy: h2.createPrimaryPolicy,
    })).rejects.toThrow(/already complete/);
    expect(h2.transportFactory).not.toHaveBeenCalled();
  });

  it('live refuses a non-bot account after login and queues nothing', async () => {
    const h = harness('2');
    const dir = freshDir();
    const args = ['--live', '--confirm-rated-ladder', '--bot-account', 'MyBot', '--journal', join(dir, 'j.jsonl')];
    const running = runLadder(parseLadderArgs(args), ENV, {
      transportFactory: h.transportFactory as never, fetchFn: h.fetchFn as never, createPrimaryPolicy: h.createPrimaryPolicy,
    });
    await tick(5);
    h.push('|challstr|4|abc123challenge');
    await tick(5);
    h.push('|updateuser|*MyBot|1|1|{}\n|updatesearch|{"searching":[],"games":null}');
    const summary = await running;
    expect(summary).toMatchObject({ state: 'failed', reason: 'not-bot-account' });
    expect(h.sent.filter(s => !s.startsWith('|/trn '))).toEqual([]);
  });

  it('dry-run supports promoted high-elo-v1-mcts128 + champion-samu-cress-v3 and loads cleanly in worker thread', async () => {
    const h = harness();
    const options = parseLadderArgs(['--policy', 'high-elo-v1-mcts128', '--team', 'champion-samu-cress-v3', '--games', '3']);
    expect(options).toMatchObject({ mode: 'dry-run', policyId: 'high-elo-v1-mcts128', teamId: 'champion-samu-cress-v3', games: 3 });
    const summary = await runLadder(options, ENV, { transportFactory: h.transportFactory as never });
    expect(summary).toMatchObject({
      mode: 'dry-run',
      policyId: 'high-elo-v1-mcts128',
      teamId: 'champion-samu-cress-v3',
      games: 3,
      plannedActions: ['|/utm <champion-samu-cress-v3-packed-team>', '|/search gen9ou', '/timer on'],
    });
    expect(h.transportFactory).not.toHaveBeenCalled();

    if (existsSync('data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx')) {
      const worker = await createWorkerPolicy('high-elo-v1-mcts128', 1);
      try {
        expect(worker.id).toBe('high-elo-v1-mcts128');
        expect(worker.version).toBe('gen5-high-elo-v1-mcts128-4w');
      } finally {
        await worker.close();
      }
    }
  }, 15_000);
});
