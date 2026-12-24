import { mkdtempSync, readFileSync, rmSync, writeFileSync, appendFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  LadderController,
  assertLadderCommand,
  ladderConfigHash,
  parseUpdateSearch,
  parseUpdateUser,
  planLadderGame,
  validateLadderConfig,
  type LadderConfig,
} from '../src/live/ladder.js';
import {
  createMemoryJournal,
  openFileJournal,
  readJournalFile,
  summarizeLadderJournal,
  type JournalRecord,
} from '../src/live/ladder-journal.js';
import type { Policy } from '../src/engine/types.js';

const PASSWORD = 'sentinel-password-NEVER-LOG';
const PACKED = 'Gliscor||toxicorb|poisonheal|PACKEDTEAM]Kingambit||';
const ROOM = 'battle-gen9ou-2000000001';
const ROOM2 = 'battle-gen9ou-2000000002';

const flush = async () => {
  for (let i = 0; i < 5; i++) await new Promise(resolve => setTimeout(resolve, 0));
};

function baseConfig(overrides: Partial<LadderConfig> = {}): LadderConfig {
  return {
    username: 'MyBot',
    games: 1,
    team: [{ species: 'Gliscor' }] as never,
    packedTeam: PACKED,
    teamSha256: 'a'.repeat(64),
    seed: 7,
    deadlineMs: 5000,
    maxQueueMs: 60000,
    syncTimeoutMs: 5000,
    settleMs: 50,
    ...overrides,
  };
}

interface FakeBot { lines: string[]; reconnected: number; disconnected: number }

function harness(overrides: Partial<LadderConfig> = {}, initial: JournalRecord[] = []) {
  const sent: Array<{ room: string; text: string; journalLength: number }> = [];
  const journal = createMemoryJournal({ secrets: [PASSWORD, PACKED], initial });
  const timers: Array<{ fn: () => void; ms: number; cancelled: boolean }> = [];
  const bots: FakeBot[] = [];
  const policies: Array<{ game: number; closed: number }> = [];
  const config = baseConfig(overrides);
  const controller = new LadderController(config, {
    send: (room, text) => { sent.push({ room, text, journalLength: journal.records.length }); },
    journal,
    secrets: [PASSWORD],
    preparePolicy: async game => {
      const record = { game, closed: 0 };
      policies.push(record);
      const policy: Policy & { close(): Promise<void> } = {
        id: 'simulator-search',
        version: 'frozen-test',
        choose: (_o, actions) => actions[0]!,
        close: async () => { record.closed++; },
      };
      return policy;
    },
    createFallback: () => ({ id: 'positional-heuristic', version: 't', choose: (_o, a) => a[0]! }),
    battleBotFactory: () => {
      const bot: FakeBot & { onLine(l: string): void; onDisconnect(): void; onReconnect(): void; stats: object } = {
        lines: [], reconnected: 0, disconnected: 0,
        onLine(line) { bot.lines.push(line); },
        onDisconnect() { bot.disconnected++; },
        onReconnect() { bot.reconnected++; },
        stats: { decisions: 3, fallbacks: 0, missedDeadline: 0, rejected: 0, waits: 0, stale: 0, cancelled: 0 },
      };
      bots.push(bot);
      return bot;
    },
    schedule: (fn, ms) => {
      const timer = { fn, ms, cancelled: false };
      timers.push(timer);
      return () => { timer.cancelled = true; };
    },
  });
  const fire = (ms: number) => {
    for (const timer of timers.filter(t => t.ms === ms && !t.cancelled)) {
      timer.cancelled = true;
      timer.fn();
    }
  };
  const texts = () => sent.map(s => (s.room ? `${s.room}|${s.text}` : s.text));
  const login = (name = '*MyBot', bot = true) => controller.handleIdentity(parseUpdateUser(`|updateuser|${name}|1|1|{}`)!, bot);
  const search = (searching: string[], games: Record<string, string> | null = null) =>
    controller.handleLine('', `|updatesearch|${JSON.stringify({ searching, games })}`);
  return { controller, journal, sent, texts, timers, fire, bots, policies, login, search };
}

function battleOpen(h: ReturnType<typeof harness>, room = ROOM, tier = '[Gen 9] OU', rated = true) {
  for (const line of [
    '|init|battle',
    '|title|MyBot vs. Opp',
    '|player|p1|MyBot|1|1500',
    '|player|p2|Opp|2|1490',
    `|tier|${tier}`,
    ...(rated ? ['|rated|'] : []),
    '|start|',
    '|turn|1',
  ]) h.controller.handleLine(room, line);
}

describe('ladder config validation', () => {
  it('pins gen9ou, simulator-search and balance, and bounds games', () => {
    expect(validateLadderConfig(baseConfig()).format).toBe('gen9ou');
    expect(() => validateLadderConfig(baseConfig({ format: 'gen9oususpecttest' }))).toThrow(/gen9ou/);
    expect(() => validateLadderConfig(baseConfig({ format: 'gen9ubers' }))).toThrow(/gen9ou/);
    expect(() => validateLadderConfig(baseConfig({ policyId: 'positional-heuristic' }))).toThrow(/simulator-search/);
    expect(() => validateLadderConfig(baseConfig({ teamId: 'offense' }))).toThrow(/balance/);
    expect(() => validateLadderConfig(baseConfig({ games: 0 }))).toThrow(/games/);
    expect(() => validateLadderConfig(baseConfig({ games: 1.5 }))).toThrow(/games/);
    expect(() => validateLadderConfig(baseConfig({ packedTeam: '' }))).toThrow(/team/);
  });

  it('config hash is stable and changes with frozen inputs', () => {
    const a = ladderConfigHash(validateLadderConfig(baseConfig()));
    expect(ladderConfigHash(validateLadderConfig(baseConfig()))).toBe(a);
    expect(ladderConfigHash(validateLadderConfig(baseConfig({ teamSha256: 'b'.repeat(64) })))).not.toBe(a);
    expect(ladderConfigHash(validateLadderConfig(baseConfig({ seed: 8 })))).not.toBe(a);
    expect(ladderConfigHash(validateLadderConfig(baseConfig({ deadlineMs: 4000 })))).not.toBe(a);
  });

  it('dry-run plan is utm, search gen9ou, timer on — no challenge', () => {
    const plan = planLadderGame(validateLadderConfig(baseConfig()));
    expect(plan.map(s => s.text)).toEqual([`|/utm ${PACKED}`, '|/search gen9ou', '/timer on']);
  });
});

describe('protocol parsing', () => {
  it('parses identity group, status suffix and named flag', () => {
    expect(parseUpdateUser('|updateuser|*MyBot@!|1|1|{}')).toEqual({ name: 'MyBot', userid: 'mybot', group: '*', named: true });
    expect(parseUpdateUser('|updateuser| MyBot|1|1|{}')).toMatchObject({ group: ' ', userid: 'mybot' });
    expect(parseUpdateUser('|updateuser| Guest 123|0|1|{}')).toMatchObject({ named: false });
    expect(parseUpdateUser('|updatesearch|{}')).toBeNull();
  });

  it('parses search state', () => {
    expect(parseUpdateSearch('|updatesearch|{"searching":["gen9ou"],"games":null}')).toEqual({ searching: ['gen9ou'], games: [] });
    expect(parseUpdateSearch(`|updatesearch|{"searching":[],"games":{"${ROOM}":"[Gen 9] OU"}}`)).toEqual({ searching: [], games: [ROOM] });
    expect(parseUpdateSearch('|updatesearch|not json')).toBeNull();
  });
});

describe('command guard', () => {
  const ctx = { packedTeam: PACKED, format: 'gen9ou', currentRoom: ROOM };
  it('allows only ladder queue, cancel, join, timer, leave and choose', () => {
    expect(() => assertLadderCommand('', `|/utm ${PACKED}`, ctx)).not.toThrow();
    expect(() => assertLadderCommand('', '|/search gen9ou', ctx)).not.toThrow();
    expect(() => assertLadderCommand('', '|/cancelsearch', ctx)).not.toThrow();
    expect(() => assertLadderCommand('', `|/join ${ROOM}`, ctx)).not.toThrow();
    expect(() => assertLadderCommand(ROOM, '/timer on', ctx)).not.toThrow();
    expect(() => assertLadderCommand(ROOM, '/choose move 1|3', ctx)).not.toThrow();
    expect(() => assertLadderCommand(ROOM, '/leave', ctx)).not.toThrow();
  });
  it('refuses challenges, accepts, other formats, other teams and foreign rooms', () => {
    for (const [room, text] of [
      ['', '|/challenge Alice, gen9ou'],
      ['', '|/accept Alice'],
      ['', '|/search gen9oususpecttest'],
      ['', '|/search gen9ubers'],
      ['', '|/utm Other|||'],
      ['', `|/join ${ROOM2}`],
      [ROOM2, '/choose move 1|3'],
      [ROOM, '/forfeit'],
      [ROOM, '/timer off'],
      ['', '|/pm Alice, hi'],
    ] as const) {
      expect(() => assertLadderCommand(room, text, ctx), text).toThrow();
    }
  });
});

describe('LadderController', () => {
  it('refuses to queue without the signed bot designation, sending nothing', async () => {
    const h = harness();
    h.controller.begin();
    h.login(' MyBot', false);
    h.search([]);
    await flush();
    expect(h.sent).toHaveLength(0);
    expect(h.controller.state).toBe('failed');
    expect(h.journal.records.some(r => r.type === 'failed' && r.reason === 'not-bot-account')).toBe(true);
  });

  it('refuses an identity for a different user', async () => {
    const h = harness();
    h.controller.begin();
    h.login('*OtherBot');
    await flush();
    expect(h.sent).toHaveLength(0);
    expect(h.controller.state).toBe('failed');
  });

  it('allows empty search status immediately before a battle room arrives', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.search(['gen9ou']);
    h.search([]);
    expect(h.controller.state).toBe('queued');
    h.search([], { [ROOM]: "[Gen 9] OU" });
    h.controller.handleLine(ROOM + "-privatepw", "|turn|2");
    expect(h.journal.records.some(r => r.type === "foreign-room")).toBe(false);
    h.fire(10000);
    expect(h.controller.state).toBe('battling');
    expect(h.texts().filter(s => s === '|/search gen9ou')).toHaveLength(1);
  });

  it('stops when a confirmed search disappears without a matching room', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.search(['gen9ou']);
    h.search([]);
    h.fire(10000);
    expect(await h.controller.done).toMatchObject({state: 'failed', reason: 'search-dropped'});
    expect(h.texts().filter(s => s === '|/search gen9ou')).toHaveLength(1);
  });

  it('waits for server search state, journals intent before queueing, plays exactly one game', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    await flush();
    expect(h.sent).toHaveLength(0);
    h.search([]);
    await flush();
    expect(h.texts()).toEqual([`|/utm ${PACKED}`, '|/search gen9ou']);
    const intentIndex = h.journal.records.findIndex(r => r.type === 'queue-intent');
    expect(intentIndex).toBeGreaterThanOrEqual(0);
    expect(h.sent[0]!.journalLength).toBeGreaterThan(intentIndex);
    h.search(['gen9ou']);
    expect(h.controller.state).toBe('queued');

    h.search([], { [ROOM]: '[Gen 9] OU' });
    battleOpen(h);
    expect(h.controller.state).toBe('battling');
    expect(h.texts()).toContain(`${ROOM}|/timer on`);
    expect(h.bots).toHaveLength(1);
    expect(h.bots[0]!.lines).toContain('|turn|1');
    h.controller.handleLine(ROOM, '|inactive|Battle timer is ON: inactive players will automatically lose when time\'s up.');
    h.controller.handleLine(ROOM, '|turn|2');
    h.controller.handleLine(ROOM, '|win|MyBot');
    h.controller.handleLine(ROOM, '|raw|MyBot\'s rating: 1500 &rarr; <strong>1521</strong><br />(+21 for winning)');
    await flush();

    const result = h.journal.records.find(r => r.type === 'result')!;
    expect(result).toMatchObject({ game: 0, room: ROOM, outcome: 'win', turns: 2, rated: true, tier: '[Gen 9] OU', opponent: 'opp' });
    expect(result.rating).toBe('MyBot\'s rating: 1500 → 1521 (+21 for winning)');
    expect(h.journal.records.some(r => r.type === 'timer')).toBe(true);
    expect(h.texts()).toContain(`${ROOM}|/leave`);
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(1);
    expect(h.policies).toEqual([{ game: 0, closed: 1 }]);
    expect(h.controller.state).toBe('done');
    expect(await h.controller.done).toMatchObject({ state: 'done', reason: 'complete', results: { win: 1, loss: 0, tie: 0 } });
  });

  it('queues the next game only after the previous result (one at a time)', async () => {
    const h = harness({ games: 2 });
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.search(['gen9ou']);
    battleOpen(h);
    // A stray updatesearch during the battle must not trigger another search.
    h.search([], { [ROOM]: '[Gen 9] OU' });
    await flush();
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(1);
    h.controller.handleLine(ROOM, '|win|Opp');
    h.fire(50);
    await flush();
    expect(h.journal.records.find(r => r.type === 'result')).toMatchObject({ outcome: 'loss' });
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(2);
    h.search(['gen9ou']);
    battleOpen(h, ROOM2);
    h.controller.handleLine(ROOM2, '|tie');
    h.fire(50);
    await flush();
    expect(await h.controller.done).toMatchObject({ reason: 'complete', results: { win: 0, loss: 1, tie: 1 } });
    expect(h.policies.map(p => p.game)).toEqual([0, 1]);
  });

  it('cancels the search once on queue timeout and stops after the server confirms', async () => {
    const h = harness({ games: 3 });
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.search(['gen9ou']);
    h.fire(60000);
    h.fire(60000);
    expect(h.texts().filter(t => t === '|/cancelsearch')).toHaveLength(1);
    expect(h.controller.state).toBe('cancelling');
    h.search([]);
    await flush();
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(1);
    expect(await h.controller.done).toMatchObject({ state: 'done', reason: 'queue-timeout' });
    expect(h.journal.records.some(r => r.type === 'cancel-confirmed')).toBe(true);
    expect(h.policies[0]!.closed).toBe(1);
  });

  it('plays a battle that started while the cancel was in flight, then stops', async () => {
    const h = harness({ games: 3 });
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.controller.requestStop('operator');
    expect(h.texts()).toContain('|/cancelsearch');
    battleOpen(h);
    expect(h.controller.state).toBe('battling');
    h.controller.handleLine(ROOM, '|win|MyBot');
    h.fire(50);
    await flush();
    expect(await h.controller.done).toMatchObject({ reason: 'operator', results: { win: 1 } });
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(1);
  });

  it('ignores inbound challenges and never sends a challenge command', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.controller.handleLine('', '|updatechallenges|{"challengesFrom":{"alice":"gen9ou"},"challengeTo":null}');
    expect(h.texts().some(t => /challenge|accept|reject/.test(t))).toBe(false);
    expect(h.journal.records.some(r => r.type === 'challenge-ignored')).toBe(true);
  });

  it('flags a suspect or unrated battle and stops after it', async () => {
    const h = harness({ games: 3 });
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    battleOpen(h, ROOM, '[Gen 9] OU Suspect Test', false);
    h.controller.handleLine(ROOM, '|win|MyBot');
    h.fire(50);
    await flush();
    const anomalies = h.journal.records.filter(r => r.type === 'battle-anomaly').map(r => r.reason);
    expect(anomalies).toEqual(expect.arrayContaining(['tier', 'unrated']));
    expect(await h.controller.done).toMatchObject({ reason: 'anomaly' });
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(1);
  });

  it('ignores battle rooms that were not produced by its own search', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.controller.handleLine(ROOM2, '|init|battle');
    expect(h.bots).toHaveLength(0);
    expect(h.journal.records.some(r => r.type === 'foreign-room')).toBe(true);
  });

  it('fails closed when identity changes after authentication', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.search(['gen9ou']);
    h.controller.handleIdentity(parseUpdateUser('|updateuser| Guest 9|0|1|{}')!);
    expect(h.controller.state).toBe('failed');
    expect(h.texts().filter(t => t === '|/cancelsearch')).toHaveLength(1);
  });

  it('fails closed when no server search state arrives', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.fire(5000);
    await flush();
    expect(h.sent).toHaveLength(0);
    expect(await h.controller.done).toMatchObject({ state: 'failed', reason: 'no-search-state' });
  });

  it('journals a disconnect mid-battle so a resume can account for it', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    battleOpen(h);
    h.controller.handleDisconnect();
    expect(h.bots[0]!.disconnected).toBe(1);
    const resume = summarizeLadderJournal(h.journal.records);
    expect(resume.pending).toEqual({ game: 0, phase: 'battle', room: ROOM });
    expect(resume.gamesStarted).toBe(1);
  });

  it('never writes the password or packed team to telemetry', async () => {
    const h = harness();
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    h.controller.handleLine('', `|popup|bad ${PASSWORD} ${PACKED}`);
    const text = JSON.stringify(h.journal.records);
    expect(text).not.toContain(PASSWORD);
    expect(text).not.toContain(PACKED);
  });

  it('fails closed on battle-idle-timeout when no battle lines arrive and resets on activity', async () => {
    const h = harness({ battleIdleTimeoutMs: 1000 });
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    battleOpen(h);
    // Activity cancels the prior timer and schedules a fresh watchdog.
    h.fire(600);
    h.controller.handleLine(ROOM, '|turn|1');
    expect(h.controller.state).toBe('battling');
    // Silence reaching battleIdleTimeoutMs fails closed.
    h.fire(1000);
    await flush();
    expect(await h.controller.done).toMatchObject({ state: 'failed', reason: 'battle-idle-timeout' });
    expect(h.journal.records.some(r => r.type === 'failed' && r.reason === 'battle-idle-timeout')).toBe(true);
  });
});

describe('ladder resume', () => {
  function priorRun(extra: Array<Record<string, unknown>>, overrides: Partial<LadderConfig> = {}): JournalRecord[] {
    const hash = ladderConfigHash(validateLadderConfig(baseConfig(overrides)));
    const journal = createMemoryJournal();
    journal.append({ type: 'run', configHash: hash });
    for (const event of extra) journal.append(event as never);
    return [...journal.records];
  }

  it('refuses a resume whose frozen config differs', () => {
    const h = harness({ seed: 99 }, priorRun([]));
    expect(() => h.controller.begin()).toThrow(/config/i);
  });

  it('adopts a still-active search instead of queueing twice', async () => {
    const h = harness({}, priorRun([{ type: 'queue-intent', game: 0 }, { type: 'queue-sent', game: 0 }]));
    h.controller.begin();
    h.login();
    h.search(['gen9ou']);
    await flush();
    expect(h.texts().some(t => t.includes('/search'))).toBe(false);
    expect(h.controller.state).toBe('queued');
    expect(h.journal.records.some(r => r.type === 'queue-adopted')).toBe(true);
  });

  it('never queues over an unexplained active search', async () => {
    const h = harness({}, priorRun([]));
    h.controller.begin();
    h.login();
    h.search(['gen9ou']);
    await flush();
    expect(h.sent).toHaveLength(0);
    expect(await h.controller.done).toMatchObject({ state: 'failed', reason: 'unexpected-search' });
  });

  it('routes the private wire address without recording it and follows a same-game rename', async () => {
    const h = harness({ games: 1 }, priorRun([
      { type: 'queue-intent', game: 0 },
      { type: 'battle-start', game: 0, room: ROOM },
    ]));
    h.controller.begin();
    h.login();
    h.search([], { [ROOM + '-privatepw']: '[Gen 9] OU' });
    await flush();
    expect(h.texts()).toContain(`|/join ${ROOM}-privatepw`);
    h.controller.handleLine(ROOM + '-privatepw', `|noinit|rename|${ROOM}-newpw|title`);
    h.controller.handleLine(ROOM + '-newpw', '|win|MyBot');
    h.fire(50);
    await flush();
    expect(h.texts()).toContain(ROOM + '-newpw|/leave');
    expect(JSON.stringify(h.journal.records)).not.toMatch(/privatepw|newpw/);
    expect((await h.controller.done).results.win).toBe(1);
  });

  it('rejoins its own active battle without queueing', async () => {
    const h = harness({}, priorRun([
      { type: 'queue-intent', game: 0 },
      { type: 'battle-start', game: 0, room: ROOM },
    ]));
    h.controller.begin();
    h.login();
    h.search([], { [ROOM]: '[Gen 9] OU' });
    await flush();
    expect(h.texts()).toEqual([`|/join ${ROOM}`]);
    expect(h.bots[0]!.reconnected).toBe(1);
    h.controller.handleLine(ROOM, '|win|MyBot');
    h.fire(50);
    await flush();
    expect(await h.controller.done).toMatchObject({ reason: 'complete', results: { win: 1 } });
  });

  it('records an unknown result for a battle that ended while away and counts it', async () => {
    const h = harness({ games: 1 }, priorRun([
      { type: 'queue-intent', game: 0 },
      { type: 'battle-start', game: 0, room: ROOM },
    ]));
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    expect(h.sent).toHaveLength(0);
    expect(h.journal.records.some(r => r.type === 'abandoned' && r.reason === 'result-unknown-after-resume')).toBe(true);
    expect(await h.controller.done).toMatchObject({ reason: 'complete' });
  });

  it('re-queues a lapsed search exactly once', async () => {
    const h = harness({}, priorRun([{ type: 'queue-intent', game: 0 }]));
    h.controller.begin();
    h.login();
    h.search([]);
    await flush();
    expect(h.texts().filter(t => t.includes('/search'))).toHaveLength(1);
    expect(h.journal.records.some(r => r.type === 'queue-lapsed')).toBe(true);
  });

  it('refuses to rejoin a game the journal does not own', async () => {
    const h = harness({}, priorRun([]));
    h.controller.begin();
    h.login();
    h.search([], { [ROOM2]: '[Gen 9] OU' });
    await flush();
    expect(h.sent).toHaveLength(0);
    expect(await h.controller.done).toMatchObject({ state: 'failed', reason: 'unknown-active-game' });
  });
});

describe('file journal', () => {
  const dirs: string[] = [];
  afterEach(() => { for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true }); });

  it('appends durably, redacts and tolerates a torn final line', () => {
    const dir = mkdtempSync(join(tmpdir(), 'ladder-journal-'));
    dirs.push(dir);
    const path = join(dir, 'sub', 'journal.jsonl');
    const journal = openFileJournal(path, { secrets: [PASSWORD] });
    journal.append({ type: 'run', configHash: 'h', note: PASSWORD });
    journal.append({ type: 'queue-intent', game: 0 });
    appendFileSync(path, '{"type":"queue-se');
    const records = readJournalFile(path);
    expect(records.map(r => r.type)).toEqual(['run', 'queue-intent']);
    expect(readFileSync(path, 'utf8')).not.toContain(PASSWORD);
    const reopened = openFileJournal(path, { secrets: [PASSWORD] });
    reopened.append({ type: 'queue-lapsed', game: 0 });
    expect(readJournalFile(path).map(r => r.seq)).toEqual([1, 2, 3]);
  });

  it('refuses a corrupt journal body', () => {
    const dir = mkdtempSync(join(tmpdir(), 'ladder-journal-'));
    dirs.push(dir);
    const path = join(dir, 'journal.jsonl');
    writeFileSync(path, 'garbage\n{"seq":1,"type":"run"}\n');
    expect(() => readJournalFile(path)).toThrow(/corrupt/i);
  });
});

void vi;

it('replaces only the recovered abandoned outcome on resume', () => {
  const j = createMemoryJournal();
  j.append({type:'abandoned', game: 1, room: ROOM});
  j.append({type:'abandoned', game: 2, room: ROOM2});
  j.append({type:'result', game: 1, room: ROOM, recovered: true, outcome: 'win'});
  expect(summarizeLadderJournal(j.records).results).toMatchObject({win: 1, unknown: 1});
});
