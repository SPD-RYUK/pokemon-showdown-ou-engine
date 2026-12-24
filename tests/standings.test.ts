import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildStandings,
  cleanRatingText,
  fetchProfileSnapshot,
  formatStandings,
  parseProfileSnapshot,
  parseRatingChange,
  parseStandingsArgs,
  parseStandingsJournalText,
  runStandings,
  standingsProfileUrl,
  summarizeStandings,
} from '../scripts/standings.js';

const SECRET = 'sentinel-secret-NEVER-LOG';
const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function journalText(records: Record<string, unknown>[]): string {
  return (
    records.map((r, i) => JSON.stringify({ seq: i + 1, at: '2026-12-12T00:00:00.000Z', ...r })).join('\n') +
    '\n'
  );
}

function summarize(texts: string[]) {
  return summarizeStandings(
    texts.map((text, i) => ({ source: `j${i}.jsonl`, text })),
  );
}

function writeJournal(name: string, text: string): string {
  const dir = mkdtempSync(join(tmpdir(), 'standings-'));
  dirs.push(dir);
  const path = join(dir, name);
  writeFileSync(path, text);
  return path;
}

describe('rating parsing', () => {
  it('parses a unicode-arrow rating line with an explicit delta', () => {
    expect(parseRatingChange("MyBot's rating: 1500 → 1521 (+21 for winning)")).toEqual({
      before: 1500,
      after: 1521,
      delta: 21,
    });
    expect(parseRatingChange('MyBot\'s rating: 1521 → 1505 (-16 for losing)')).toEqual({
      before: 1521,
      after: 1505,
      delta: -16,
    });
  });

  it('parses html entities, tags and numeric arrows in a raw rating line', () => {
    const raw =
      'A&amp;B&#39;s rating: 1500 &rarr; <strong>1521</strong><br />(+21 for winning)';
    expect(cleanRatingText(raw)).toContain('1500 → 1521 (+21 for winning)');
    expect(parseRatingChange(raw)).toEqual({ before: 1500, after: 1521, delta: 21 });
    expect(parseRatingChange('Bot&#x2192;1521 &#8594; 1505 (&#8722;16 for losing)')).toEqual({
      before: 1521,
      after: 1505,
      delta: -16,
    });
  });

  it('infers the delta when none is printed and accepts an ascii arrow', () => {
    expect(parseRatingChange("Bot's rating: 1400 -> 1412")).toEqual({
      before: 1400,
      after: 1412,
      delta: 12,
    });
    expect(parseRatingChange("Bot's rating: 1500 → 1500 (±0 for tying)")).toEqual({
      before: 1500,
      after: 1500,
      delta: 0,
    });
    expect(parseRatingChange(null)).toBeNull();
    expect(parseRatingChange('no numbers here')).toBeNull();
    expect(parseRatingChange(1500)).toBeNull();
  });
});

describe('journal aggregation', () => {
  it('separates completed, unknown and failed games and ignores stop summaries', () => {
    const report = summarize([
      journalText([
        { type: 'battle-start', game: 0, room: 'battle-gen9ou-1' },
        {
          type: 'result', game: 0, room: 'battle-gen9ou-1', outcome: 'win', opponent: 'opp',
          turns: 10, rating: "Bot's rating: 1500 → 1521 (+21 for winning)",
        },
        { type: 'battle-start', game: 1, room: 'battle-gen9ou-2' },
        {
          type: 'result', game: 1, room: 'battle-gen9ou-2', outcome: 'loss', opponent: 'opp2',
          turns: 20, rating: "Bot's rating: 1521 → 1505 (-16 for losing)",
        },
        { type: 'battle-start', game: 2, room: 'battle-gen9ou-3' },
        { type: 'abandoned', game: 2, room: 'battle-gen9ou-3', reason: 'room-closed' },
        { type: 'result', game: 3, outcome: 'unknown' },
        { type: 'battle-start', game: 4, room: 'battle-gen9ou-5' },
        { type: 'failed', reason: 'hard-timeout', game: 4, room: 'battle-gen9ou-5' },
        { type: 'stop', reason: 'complete', gamesStarted: 5, results: { win: 99, loss: 99, tie: 99, unknown: 99 } },
      ]),
    ]);
    expect(report).toMatchObject({
      completed: 2,
      wins: 1,
      losses: 1,
      ties: 0,
      unknownResults: 1,
      abandoned: 1,
      failedEvents: 1,
      // game 4 started but never reached result/abandoned; failed is not terminal here
      incompleteStarted: 1,
      unknown: 3,
    });
    expect(report.incompleteGames).toEqual([4]);
    expect(report.failedReasons).toEqual(['hard-timeout']);
    expect(report.rating).toMatchObject({ parsed: 2, missing: 0, unparsed: 0, first: 1500, last: 1505, deltaTotal: 5, peak: 1521, trough: 1500 });
    expect(report.turns).toMatchObject({ games: 2, total: 30, average: 15, min: 10, max: 20 });
  });

  it('tracks elo, opponents and policy stats over completed games only', () => {
    const report = summarize([
      journalText([
        {
          type: 'result', game: 0, outcome: 'tie', opponent: 'opp', turns: 30,
          rating: "Bot's rating: 1500 → 1500 (±0 for tying)",
          stats: { decisions: 10, fallbacks: 2, missedDeadline: 0, rejected: 1, waits: 0, stale: 0, cancelled: 0 },
        },
        { type: 'result', game: 1, outcome: 'win', opponent: 'opp', turns: 12, rating: null },
        { type: 'result', game: 2, outcome: 'win', opponent: 'other', turns: 12, rating: 'unparseable rating text' },
      ]),
    ]);
    expect(report.rating.parsed).toBe(1);
    expect(report.rating.missing).toBe(1);
    expect(report.rating.unparsed).toBe(1);
    expect(report.policyStats).toMatchObject({ decisions: 10, fallbacks: 2, rejected: 1 });
    expect(report.opponents).toEqual([
      { opponent: 'opp', completed: 2, wins: 1, losses: 0, ties: 1, eloDelta: 0 },
      { opponent: 'other', completed: 1, wins: 1, losses: 0, ties: 0, eloDelta: 0 },
    ]);
    expect(report.scoreRate).toBeCloseTo((2 + 0.5) / 3);
  });

  it('breaks metrics down by side, propagating side from battle-start, unknown when absent', () => {
    const report = summarize([
      journalText([
        { type: 'battle-start', game: 0, room: 'r0', side: 'p1' },
        { type: 'result', game: 0, outcome: 'win', turns: 10, rating: "Bot's rating: 1500 → 1510 (+10 for winning)" },
        { type: 'result', game: 1, outcome: 'loss', side: 'player2', turns: 8, rating: "Bot's rating: 1510 → 1500 (-10 for losing)" },
        { type: 'result', game: 2, outcome: 'tie', turns: 9 },
        { type: 'abandoned', game: 3, side: 'p2', reason: 'room-closed' },
      ]),
    ]);
    expect(report.sides.p1).toMatchObject({ completed: 1, wins: 1, ratingGames: 1, eloDelta: 10 });
    expect(report.sides.p2).toMatchObject({ completed: 1, losses: 1, unknown: 1, eloDelta: -10 });
    expect(report.sides.unknown).toMatchObject({ completed: 1, ties: 1 });
  });

  it('lists timeout anomalies and excludes non-timeout anomalies', () => {
    const report = summarize([
      journalText([
        { type: 'timer', game: 0, room: 'r0', kind: 'inactive', text: 'Battle timer is ON: inactive players will lose.' },
        { type: 'battle-anomaly', game: 0, room: 'r0', reason: 'tier' },
        { type: 'battle-anomaly', game: 1, room: 'r1', reason: 'queue-timeout' },
        {
          type: 'result', game: 2, outcome: 'loss', anomalies: ['unrated', 'inactive-timeout'],
          stats: { decisions: 5, fallbacks: 0, missedDeadline: 2, rejected: 0, waits: 0, stale: 0, cancelled: 0 },
        },
        { type: 'stop-request', reason: 'queue-timeout', state: 'queued' },
        { type: 'stop-request', reason: 'operator', state: 'ready' },
      ]),
    ]);
    expect(report.anomalyTotal).toBe(4); // 2 battle-anomaly records + 2 on the result
    const details = report.timeoutAnomalies.map(a => a.detail);
    expect(details.join('\n')).toContain('inactive');
    expect(details.join('\n')).toContain('queue-timeout');
    expect(details.join('\n')).toContain('missedDeadline=2');
    expect(details.join('\n')).not.toContain('tier');
    expect(details.join('\n')).not.toContain('operator');
    expect(report.timeoutAnomalies).toHaveLength(4); // battle-anomaly queue-timeout, inactive-timeout, missedDeadline, stop-request queue-timeout
  });

  it('tolerates blank lines, corrupt lines and a torn tail without leaking raw fields', () => {
    const text =
      '\n' +
      JSON.stringify({ seq: 1, at: '2026-12-12T00:00:00.000Z', type: 'result', game: 0, outcome: 'win', password: SECRET, rating: "Bot's rating: 1500 → 1501 (+1 for winning)" }) +
      '\nnot json\n' +
      '{"seq":3,"type":"resu';
    const parsed = parseStandingsJournalText(text, 'j.jsonl');
    expect(parsed.records).toHaveLength(1);
    expect(parsed.issues.map(i => i.reason)).toEqual(['invalid-json', 'torn-tail']);
    const report = summarizeStandings([{ source: 'j.jsonl', text }]);
    expect(report.completed).toBe(1);
    expect(report.parseIssues).toHaveLength(2);
    expect(JSON.stringify(report)).not.toContain(SECRET);
    expect(formatStandings(report)).not.toContain(SECRET);
    expect(formatStandings(report)).not.toContain('not json');
  });
});

describe('multi-file standings and formatting', () => {
  it('aggregates across files, keeps per-file counts and formats a summary', () => {
    const a = writeJournal('a.jsonl', journalText([
      { type: 'result', game: 0, outcome: 'win', opponent: 'opp', turns: 10, rating: "Bot's rating: 1500 → 1521 (+21 for winning)" },
    ]));
    const b = writeJournal('b.jsonl', journalText([
      { type: 'battle-start', game: 1, room: 'r1', side: 'p2' },
      { type: 'result', game: 1, outcome: 'loss', opponent: 'opp', turns: 14, rating: "Bot's rating: 1521 → 1505 (-16 for losing)" },
    ]));
    const report = buildStandings([a, b]);
    expect(report.files).toHaveLength(2);
    expect(report.files.map(f => f.completed)).toEqual([1, 1]);
    expect(report).toMatchObject({ completed: 2, wins: 1, losses: 1, rating: { first: 1500, last: 1505, deltaTotal: 5 } });
    const formatted = formatStandings(report);
    expect(formatted).toContain('Completed: 2');
    expect(formatted).toContain('1500');
    expect(formatted).toContain('p2');
  });

  it('requires at least one journal file', async () => {
    expect(() => buildStandings([])).toThrow(/at least one/i);
    await expect(runStandings(parseStandingsArgs([]))).rejects.toThrow(/at least one/i);
  });
});

describe('args parsing', () => {
  it('accepts positional files, repeated --journal, --profile, --format and --json', () => {
    const options = parseStandingsArgs(['a.jsonl', 'b.jsonl', '--journal', 'c.jsonl', '--profile', 'My Bot', '--format', 'gen9ou', '--json']);
    expect(options.files).toEqual(['a.jsonl', 'b.jsonl', 'c.jsonl']);
    expect(options).toMatchObject({ profile: 'My Bot', format: 'gen9ou', json: true, help: false });
    expect(parseStandingsArgs(['--help']).help).toBe(true);
  });

  it('refuses unknown flags and missing values', () => {
    expect(() => parseStandingsArgs(['--bogus'])).toThrow(/unknown/i);
    expect(() => parseStandingsArgs(['--profile'])).toThrow(/--profile/);
    expect(() => parseStandingsArgs(['--journal'])).toThrow(/--journal/);
    expect(() => parseStandingsArgs(['--profile', ''])).toThrow(/--profile/);
  });
});

describe('optional official profile snapshot', () => {
  it('parses rating and rank from the official .json ratings shape', () => {
    const snapshot = parseProfileSnapshot(
      { userid: 'mybot', ratings: { gen9ou: { rating: 1521.5, rd: 45, sigma: 0.36, gxe: 70.2, rank: 1234 } } },
      'MyBot',
      'gen9ou',
    );
    expect(snapshot).toMatchObject({ username: 'mybot', format: 'gen9ou', rating: 1521.5, rank: 1234, rd: 45 });
    expect(standingsProfileUrl('My Bot')).toBe('https://pokemonshowdown.com/users/My%20Bot.json');
  });

  it('fetches only when explicitly requested through runStandings', async () => {
    const path = writeJournal('j.jsonl', journalText([{ type: 'result', game: 0, outcome: 'win' }]));
    const fetchFn = vi.fn(async (_url: string, init: { method: string; credentials: string }) => {
      expect(init.method).toBe('GET');
      expect(init.credentials).toBe('omit');
      return {
        ok: true,
        status: 200,
        json: async () => ({ userid: 'mybot', ratings: { gen9ou: { rating: 1600, rank: 42 } } }),
      };
    });

    const offline = await runStandings(parseStandingsArgs([path]), { fetchFn: fetchFn as never });
    expect(fetchFn).not.toHaveBeenCalled();
    expect(offline.profile).toBeNull();

    const online = await runStandings(parseStandingsArgs([path, '--profile', 'MyBot']), { fetchFn: fetchFn as never });
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(String(fetchFn.mock.calls[0]![0])).toContain('/users/MyBot.json');
    expect(online.profile).toMatchObject({ rating: 1600, rank: 42 });
    expect(formatStandings(online)).toContain('1600');
  });

  it('reports a profile failure without losing the offline standings', async () => {
    const path = writeJournal('j.jsonl', journalText([{ type: 'result', game: 0, outcome: 'win' }]));
    const fetchFn = vi.fn(async () => ({ ok: false, status: 404, json: async () => ({}) }));
    const report = await runStandings(parseStandingsArgs([path, '--profile', 'Ghost']), { fetchFn: fetchFn as never });
    expect(report.completed).toBe(1);
    expect(report.profile).toBeNull();
    expect(report.profileError).toMatch(/404/);
    await expect(fetchProfileSnapshot('Ghost', fetchFn as never)).rejects.toThrow(/404/);
  });
});

it('reconciles a recovered terminal result only for its own game and room', () => {
  const stats = summarize([journalText([
    { type: 'abandoned', game: 1, room: 'battle-gen9ou-100' },
    { type: 'abandoned', game: 2, room: 'battle-gen9ou-101' },
    { type: 'result', game: 1, room: 'battle-gen9ou-100', recovered: true, outcome: 'win' },
  ])]);
  expect(stats.unknown).toBe(1);
});

it('reads the live Elo field independently of Glicko rating', () => {
  expect(parseProfileSnapshot({ratings:{gen9ou:{elo:'1000', rating:1450}}}, 'bot').rating).toBe(1000);
});

it('scopes game numbers per journal so later batches with unresolved game 1 stay incomplete', () => {
  const report = summarizeStandings([
    {
      source: 'batch-1.jsonl',
      text: journalText([
        { type: 'battle-start', game: 1, room: 'battle-gen9ou-100', side: 'p1' },
        { type: 'result', game: 1, room: 'battle-gen9ou-100', outcome: 'win' },
      ]),
    },
    {
      source: 'batch-6.jsonl',
      text: journalText([
        { type: 'battle-start', game: 1, room: 'battle-gen9ou-600' },
      ]),
    },
  ]);
  expect(report.completed).toBe(1);
  expect(report.startedGames).toBe(2);
  expect(report.incompleteStarted).toBe(1);
  expect(report.incompleteGames).toEqual([1]);
  expect(report.unknown).toBe(1);
});

it('does not leak side attribution across journals with the same game number', () => {
  const report = summarizeStandings([
    {
      source: 'batch-1.jsonl',
      text: journalText([
        { type: 'battle-start', game: 1, room: 'battle-gen9ou-100', side: 'p1' },
        { type: 'result', game: 1, room: 'battle-gen9ou-100', outcome: 'win' },
      ]),
    },
    {
      source: 'batch-2.jsonl',
      text: journalText([
        { type: 'result', game: 1, room: 'battle-gen9ou-200', outcome: 'loss' },
      ]),
    },
  ]);
  expect(report.sides.p1.completed).toBe(1);
  expect(report.sides.unknown.completed).toBe(1);
});
