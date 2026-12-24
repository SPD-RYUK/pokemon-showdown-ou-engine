import { hasRecoveredResult } from '../src/live/ladder-journal.js';
/**
 * Offline ladder standings from existing ladder journal JSONL files.
 *
 * Reads one or more journals written by `ladder-journal.ts` (one JSON
 * object per line: `type`, `seq`, `at`, plus per-event fields) and prints
 * a deterministic report. No network, environment or credentials are read
 * unless `--profile <username>` is explicitly given, which fetches the
 * official public `.json` profile snapshot for that username only.
 *
 * Definitions: completed = `result` records with outcome win/loss/tie;
 * unknown = abandoned records + results with any other outcome + battles
 * that started but never reached a result/abandoned record; failed =
 * `failed` records. Rating deltas are parsed from the public rating text
 * (unicode arrows, HTML entities/tags and an optional signed delta).
 * Per-side metrics use a `side` field (`p1`/`p2`, also `player1`/`player2`)
 * when a journal records one, propagated from battle-start to its result;
 * games without one fall into the `unknown` side bucket. Timeout anomalies
 * list every `timer` record plus timeout/timer/inactive/deadline mentions
 * in anomalies, battle anomalies and stop/fail reasons, and results whose
 * policy stats report missed deadlines.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export interface RatingChange {
  before: number;
  after: number;
  delta: number;
}

export interface StandingsRecord {
  type: string;
  seq?: unknown;
  at?: unknown;
  game?: unknown;
  room?: unknown;
  [key: string]: unknown;
}

export interface ParseIssue {
  source: string;
  line: number;
  reason: 'invalid-json' | 'invalid-record' | 'torn-tail';
}

export interface ParsedJournal {
  source: string;
  records: StandingsRecord[];
  issues: ParseIssue[];
}

export type StandingsSourceInput =
  | { source: string; text: string }
  | { source: string; records: readonly StandingsRecord[]; issues?: ParseIssue[] };

export interface TurnSummary {
  games: number;
  total: number;
  average: number | null;
  min: number | null;
  max: number | null;
}

export interface BotStatsTotals {
  decisions: number;
  fallbacks: number;
  missedDeadline: number;
  rejected: number;
  waits: number;
  stale: number;
  cancelled: number;
}

export interface SideMetrics {
  completed: number;
  wins: number;
  losses: number;
  ties: number;
  unknown: number;
  abandoned: number;
  ratingGames: number;
  eloDelta: number;
  turns: TurnSummary;
  stats: BotStatsTotals;
}

export interface TimeoutAnomaly {
  source: string;
  seq: number | null;
  at: string | null;
  game: number | null;
  room: string | null;
  type: string;
  detail: string;
}

export interface ProfileSnapshot {
  username: string;
  format: string;
  rating: number | null;
  rank: number | null;
  rd: number | null;
  sigma: number | null;
  gxe: number | null;
}

export interface StandingsFileSummary {
  source: string;
  records: number;
  completed: number;
  abandoned: number;
  failedEvents: number;
  parseIssues: number;
}

export interface StandingsReport {
  format: string;
  files: StandingsFileSummary[];
  records: number;
  parseIssues: ParseIssue[];
  completed: number;
  wins: number;
  losses: number;
  ties: number;
  decisive: number;
  winRateDecisive: number | null;
  scoreRate: number | null;
  unknown: number;
  unknownResults: number;
  abandoned: number;
  incompleteStarted: number;
  incompleteGames: number[];
  startedGames: number;
  failedEvents: number;
  failedReasons: string[];
  rating: {
    parsed: number;
    missing: number;
    unparsed: number;
    first: number | null;
    last: number | null;
    deltaTotal: number;
    averageDelta: number | null;
    peak: number | null;
    trough: number | null;
    byOutcome: Record<'win' | 'loss' | 'tie', { games: number; delta: number }>;
  };
  turns: TurnSummary;
  policyStats: BotStatsTotals;
  sides: Record<'p1' | 'p2' | 'unknown', SideMetrics>;
  opponents: Array<{
    opponent: string;
    completed: number;
    wins: number;
    losses: number;
    ties: number;
    eloDelta: number;
  }>;
  anomalyTotal: number;
  timeoutAnomalies: TimeoutAnomaly[];
  profile: ProfileSnapshot | null;
  profileError: string | null;
}

export interface StandingsOptions {
  files: string[];
  profile: string | null;
  format: string;
  json: boolean;
  help: boolean;
}

export interface StandingsFetchResponse {
  ok: boolean;
  status: number;
  json?: () => Promise<unknown>;
  text?: () => Promise<string>;
}

export type StandingsFetchFn = (
  url: string,
  init: { method: string; headers: Record<string, string>; redirect: string; credentials: string },
) => Promise<StandingsFetchResponse>;

export const STANDINGS_USAGE = `Usage: npx tsx scripts/standings.ts <journal.jsonl> [more.jsonl ...] [options]

Offline ladder standings from one or more ladder journal JSONL files
(ladder-journal.ts format). No network or credentials are used by default.

Options:
  --journal <path>     journal file (repeatable; positional paths also work)
  --profile <name>     also fetch the official public .json profile snapshot
                       for <name> (read-only; the only network path)
  --format <id>        ladder format for the profile lookup (default gen9ou)
  --json               print the report as JSON instead of text
  -h, --help`;

const STAT_KEYS = ['decisions', 'fallbacks', 'missedDeadline', 'rejected', 'waits', 'stale', 'cancelled'] as const;
const TIMEOUT_RE = /timeout|timed\s*out|timer|inactive|deadline/i;

const NAMED_ENTITIES: Record<string, string> = {
  rarr: '→',
  uarr: '↑',
  darr: '↓',
  harr: '↔',
  minus: '-',
  ndash: '–',
  mdash: '—',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
  hellip: '…',
};

export function cleanRatingText(input: string): string {
  let text = input.replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]*>/g, ' ');
  text = text.replace(/&#x([0-9a-f]+);/gi, (_m, hex: string) => {
    const code = Number.parseInt(hex, 16);
    return Number.isFinite(code) ? String.fromCodePoint(code) : '';
  });
  text = text.replace(/&#(\d+);/g, (_m, dec: string) => {
    const code = Number(dec);
    return Number.isFinite(code) ? String.fromCodePoint(code) : '';
  });
  text = text.replace(/&([a-z]+);/gi, (m, name: string) => NAMED_ENTITIES[name.toLowerCase()] ?? m);
  // Decode &amp; last so "&amp;rarr;" stays literal text, not an arrow.
  text = text.replace(/&amp;/gi, '&');
  return text.replace(/[−]/g, '-').replace(/\s+/g, ' ').trim();
}

function parseNumberToken(token: string): number {
  return Number(token.replace(/,/g, ''));
}

export function parseRatingChange(input: unknown): RatingChange | null {
  if (typeof input !== 'string' || !input.trim()) return null;
  const text = cleanRatingText(input);
  const match =
    /(\d[\d,]*(?:\.\d+)?)\s*(?:→|⟶|➔|⇒|->)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*\(\s*([+\-±])\s*(\d+(?:\.\d+)?))?/.exec(text);
  if (!match) return null;
  const before = parseNumberToken(match[1]!);
  const after = parseNumberToken(match[2]!);
  if (!Number.isFinite(before) || !Number.isFinite(after)) return null;
  let delta = after - before;
  if (match[3] !== undefined && match[4] !== undefined) {
    const magnitude = parseNumberToken(match[4]);
    if (Number.isFinite(magnitude)) {
      if (match[3] === '±') delta = magnitude === 0 ? 0 : after - before;
      else delta = match[3] === '-' ? -magnitude : magnitude;
    }
  }
  return { before, after, delta: Object.is(delta, -0) ? 0 : delta };
}

export function parseStandingsJournalText(text: string, source = 'journal'): ParsedJournal {
  const records: StandingsRecord[] = [];
  const issues: ParseIssue[] = [];
  const lines = text.split('\n');
  const unterminatedTail = text.length > 0 && !text.endsWith('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    if (!line.trim()) continue;
    let value: unknown;
    try {
      value = JSON.parse(line);
    } catch {
      issues.push({
        source,
        line: i + 1,
        reason: unterminatedTail && i === lines.length - 1 ? 'torn-tail' : 'invalid-json',
      });
      continue;
    }
    if (
      typeof value !== 'object' ||
      value === null ||
      Array.isArray(value) ||
      typeof (value as StandingsRecord).type !== 'string'
    ) {
      issues.push({ source, line: i + 1, reason: 'invalid-record' });
      continue;
    }
    records.push(value as StandingsRecord);
  }
  return { source, records, issues };
}

function finiteNumber(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'string' && value.trim()) {
    const n = Number(value.replace(/,/g, ''));
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function stringField(record: StandingsRecord, key: string): string | null {
  const v = record[key];
  return typeof v === 'string' && v.trim() ? v : null;
}

function normalizeSide(value: unknown): 'p1' | 'p2' | null {
  if (typeof value !== 'string') return null;
  const key = value.trim().toLowerCase().replace(/[\s_-]+/g, '');
  if (key === 'p1' || key === 'player1' || key === '1') return 'p1';
  if (key === 'p2' || key === 'player2' || key === '2') return 'p2';
  return null;
}

function sideOf(record: StandingsRecord): 'p1' | 'p2' | null {
  const stats = record.stats;
  const statsSide =
    typeof stats === 'object' && stats !== null ? (stats as Record<string, unknown>).side : undefined;
  return (
    normalizeSide(record.side) ??
    normalizeSide(record.playerSide) ??
    normalizeSide(record.ourSide) ??
    normalizeSide(record.botSide) ??
    normalizeSide(record.sideId) ??
    normalizeSide(statsSide)
  );
}

function emptyStats(): BotStatsTotals {
  return { decisions: 0, fallbacks: 0, missedDeadline: 0, rejected: 0, waits: 0, stale: 0, cancelled: 0 };
}

function addStats(target: BotStatsTotals, stats: unknown): void {
  if (typeof stats !== 'object' || stats === null) return;
  const obj = stats as Record<string, unknown>;
  for (const key of STAT_KEYS) {
    const n = finiteNumber(obj[key]);
    if (n !== null) target[key] += n;
  }
}

function missedDeadlineOf(stats: unknown): number {
  if (typeof stats !== 'object' || stats === null) return 0;
  return finiteNumber((stats as Record<string, unknown>).missedDeadline) ?? 0;
}

interface TurnAccumulator {
  games: number;
  total: number;
  min: number | null;
  max: number | null;
}

function emptyTurns(): TurnAccumulator {
  return { games: 0, total: 0, min: null, max: null };
}

function addTurns(acc: TurnAccumulator, turns: number | null): void {
  if (turns === null) return;
  acc.games++;
  acc.total += turns;
  acc.min = acc.min === null ? turns : Math.min(acc.min, turns);
  acc.max = acc.max === null ? turns : Math.max(acc.max, turns);
}

function finishTurns(acc: TurnAccumulator): TurnSummary {
  return {
    games: acc.games,
    total: acc.total,
    average: acc.games > 0 ? acc.total / acc.games : null,
    min: acc.min,
    max: acc.max,
  };
}

function emptySide(): SideMetrics & { turnAcc: TurnAccumulator } {
  return {
    completed: 0,
    wins: 0,
    losses: 0,
    ties: 0,
    unknown: 0,
    abandoned: 0,
    ratingGames: 0,
    eloDelta: 0,
    turns: { games: 0, total: 0, average: null, min: null, max: null },
    turnAcc: emptyTurns(),
    stats: emptyStats(),
  };
}

function truncate(text: string, max = 160): string {
  const collapsed = text.replace(/\s+/g, ' ').trim();
  return collapsed.length > max ? `${collapsed.slice(0, max - 1)}…` : collapsed;
}

export function summarizeStandings(
  inputs: readonly StandingsSourceInput[],
  options: { format?: string } = {},
): StandingsReport {
  const parsed: ParsedJournal[] = inputs.map(input => {
    if ('text' in input) return parseStandingsJournalText(input.text, input.source);
    return { source: input.source, records: [...input.records], issues: input.issues ?? [] };
  });

  const gameKey = (journalIndex: number, game: number): string => `${journalIndex}:${game}`;
  const sideByGame = new Map<string, 'p1' | 'p2'>();
  const sideByRoom = new Map<string, 'p1' | 'p2'>();
  for (const [journalIndex, journal] of parsed.entries()) {
    for (const record of journal.records) {
      const side = sideOf(record);
      if (!side) continue;
      const game = finiteNumber(record.game);
      if (game !== null) {
        const key = gameKey(journalIndex, game);
        if (!sideByGame.has(key)) sideByGame.set(key, side);
      }
      const room = stringField(record, 'room');
      if (room && !sideByRoom.has(room)) sideByRoom.set(room, side);
    }
  }

  const files: StandingsFileSummary[] = [];
  const parseIssues: ParseIssue[] = parsed.flatMap(j => j.issues);
  let completed = 0;
  let wins = 0;
  let losses = 0;
  let ties = 0;
  let unknownResults = 0;
  let abandoned = 0;
  let failedEvents = 0;
  const failedReasons: string[] = [];
  let anomalyTotal = 0;
  const timeoutAnomalies: TimeoutAnomaly[] = [];
  const policyStats = emptyStats();
  const turnsAcc = emptyTurns();
  const sides: Record<'p1' | 'p2' | 'unknown', ReturnType<typeof emptySide>> = {
    p1: emptySide(),
    p2: emptySide(),
    unknown: emptySide(),
  };
  const rating = {
    parsed: 0,
    missing: 0,
    unparsed: 0,
    first: null as number | null,
    last: null as number | null,
    deltaTotal: 0,
    peak: null as number | null,
    trough: null as number | null,
    byOutcome: {
      win: { games: 0, delta: 0 },
      loss: { games: 0, delta: 0 },
      tie: { games: 0, delta: 0 },
    },
  };
  const opponents = new Map<
    string,
    { opponent: string; completed: number; wins: number; losses: number; ties: number; eloDelta: number }
  >();
  const started: Array<{ journalIndex: number; game: number | null; room: string | null }> = [];
  const terminalGames = new Set<string>();
  const terminalRooms = new Set<string>();

  const pushTimeout = (
    source: string,
    record: StandingsRecord,
    detail: string,
  ): void => {
    timeoutAnomalies.push({
      source,
      seq: finiteNumber(record.seq),
      at: stringField(record, 'at'),
      game: finiteNumber(record.game),
      room: stringField(record, 'room'),
      type: record.type,
      detail: truncate(detail),
    });
  };

  const resolveSide = (journalIndex: number, record: StandingsRecord): 'p1' | 'p2' | 'unknown' => {
    const direct = sideOf(record);
    if (direct) return direct;
    const game = finiteNumber(record.game);
    if (game !== null) {
      const key = gameKey(journalIndex, game);
      if (sideByGame.has(key)) return sideByGame.get(key)!;
    }
    const room = stringField(record, 'room');
    if (room && sideByRoom.has(room)) return sideByRoom.get(room)!;
    return 'unknown';
  };

  for (const [journalIndex, journal] of parsed.entries()) {
    const file: StandingsFileSummary = {
      source: journal.source,
      records: journal.records.length,
      completed: 0,
      abandoned: 0,
      failedEvents: 0,
      parseIssues: journal.issues.length,
    };
    for (const record of journal.records) {
      const game = finiteNumber(record.game);
      const room = stringField(record, 'room');
      const markTerminal = (): void => {
        if (game !== null) terminalGames.add(gameKey(journalIndex, game));
        if (room) terminalRooms.add(room);
      };
      switch (record.type) {
        case 'battle-start':
        case 'battle-rejoin':
          started.push({ journalIndex, game, room });
          break;
        case 'result': {
          markTerminal();
          const outcomeRaw = typeof record.outcome === 'string' ? record.outcome.toLowerCase() : '';
          const anomalies = Array.isArray(record.anomalies) ? record.anomalies : [];
          anomalyTotal += anomalies.length;
          for (const anomaly of anomalies) {
            if (typeof anomaly === 'string' && TIMEOUT_RE.test(anomaly)) {
              pushTimeout(journal.source, record, `anomaly: ${anomaly}`);
            }
          }
          const missed = missedDeadlineOf(record.stats);
          if (missed > 0) pushTimeout(journal.source, record, `missedDeadline=${missed}`);
          const side = sides[resolveSide(journalIndex, record)];
          if (outcomeRaw === 'win' || outcomeRaw === 'loss' || outcomeRaw === 'tie') {
            completed++;
            file.completed++;
            if (outcomeRaw === 'win') wins++;
            else if (outcomeRaw === 'loss') losses++;
            else ties++;
            side.completed++;
            if (outcomeRaw === 'win') side.wins++;
            else if (outcomeRaw === 'loss') side.losses++;
            else side.ties++;
            const turns = finiteNumber(record.turns);
            addTurns(turnsAcc, turns);
            addTurns(side.turnAcc, turns);
            addStats(policyStats, record.stats);
            addStats(side.stats, record.stats);
            const opponentName = stringField(record, 'opponent') ?? '(unknown opponent)';
            const opp = opponents.get(opponentName) ?? {
              opponent: opponentName,
              completed: 0,
              wins: 0,
              losses: 0,
              ties: 0,
              eloDelta: 0,
            };
            opp.completed++;
            if (outcomeRaw === 'win') opp.wins++;
            else if (outcomeRaw === 'loss') opp.losses++;
            else opp.ties++;
            const ratingValue = record.rating;
            if (ratingValue === null || ratingValue === undefined || ratingValue === '') {
              rating.missing++;
            } else {
              const change = parseRatingChange(ratingValue);
              if (!change) {
                rating.unparsed++;
              } else {
                rating.parsed++;
                if (rating.first === null) rating.first = change.before;
                rating.last = change.after;
                rating.deltaTotal += change.delta;
                rating.peak = rating.peak === null ? Math.max(change.before, change.after) : Math.max(rating.peak, change.before, change.after);
                rating.trough = rating.trough === null ? Math.min(change.before, change.after) : Math.min(rating.trough, change.before, change.after);
                rating.byOutcome[outcomeRaw].games++;
                rating.byOutcome[outcomeRaw].delta += change.delta;
                side.ratingGames++;
                side.eloDelta += change.delta;
                opp.eloDelta += change.delta;
              }
            }
            opponents.set(opponentName, opp);
          } else {
            unknownResults++;
            side.unknown++;
          }
          break;
        }
        case 'abandoned': {
          if (hasRecoveredResult(journal.records, record)) break;
          markTerminal();
          abandoned++;
          file.abandoned++;
          const side = sides[resolveSide(journalIndex, record)];
          side.unknown++;
          side.abandoned++;
          const reason = stringField(record, 'reason');
          if (reason && TIMEOUT_RE.test(reason)) pushTimeout(journal.source, record, `abandoned: ${reason}`);
          break;
        }
        case 'failed': {
          failedEvents++;
          file.failedEvents++;
          const reason = stringField(record, 'reason');
          if (reason) {
            if (!failedReasons.includes(reason)) failedReasons.push(reason);
            if (TIMEOUT_RE.test(reason)) pushTimeout(journal.source, record, `failed: ${reason}`);
          }
          break;
        }
        case 'timer': {
          const kind = stringField(record, 'kind') ?? 'timer';
          const text = stringField(record, 'text') ?? '';
          if (/^(?:Time left:|Battle timer is (?:ON|OFF)\b)/i.test(text)) break;
          pushTimeout(journal.source, record, text ? `${kind}: ${text}` : kind);
          break;
        }
        case 'battle-anomaly': {
          anomalyTotal++;
          const reason = stringField(record, 'reason') ?? '';
          if (reason && TIMEOUT_RE.test(reason)) {
            pushTimeout(journal.source, record, `battle-anomaly: ${reason}`);
          }
          break;
        }
        case 'stop-request':
        case 'stop': {
          const reason = stringField(record, 'reason');
          if (reason && TIMEOUT_RE.test(reason)) {
            pushTimeout(journal.source, record, `${record.type}: ${reason}`);
          }
          break;
        }
        default:
          break;
      }
    }
    files.push(file);
  }

  const incomplete = started.filter(entry => {
    if (entry.game !== null && terminalGames.has(gameKey(entry.journalIndex, entry.game))) return false;
    if (entry.room && terminalRooms.has(entry.room)) return false;
    return true;
  });

  const sideReport: StandingsReport['sides'] = {
    p1: { ...sides.p1, turns: finishTurns(sides.p1.turnAcc) },
    p2: { ...sides.p2, turns: finishTurns(sides.p2.turnAcc) },
    unknown: { ...sides.unknown, turns: finishTurns(sides.unknown.turnAcc) },
  };
  // Drop the internal accumulator from the public side objects.
  for (const side of [sideReport.p1, sideReport.p2, sideReport.unknown] as unknown as Array<Record<string, unknown>>) {
    delete side.turnAcc;
  }

  const decisive = wins + losses;
  const totalRecords = parsed.reduce((sum, j) => sum + j.records.length, 0);
  return {
    format: options.format ?? 'gen9ou',
    files,
    records: totalRecords,
    parseIssues,
    completed,
    wins,
    losses,
    ties,
    decisive,
    winRateDecisive: decisive > 0 ? wins / decisive : null,
    scoreRate: completed > 0 ? (wins + ties * 0.5) / completed : null,
    unknown: abandoned + unknownResults + incomplete.length,
    unknownResults,
    abandoned,
    incompleteStarted: incomplete.length,
    incompleteGames: incomplete.map(e => e.game).filter((g): g is number => g !== null),
    startedGames: started.length,
    failedEvents,
    failedReasons,
    rating: {
      ...rating,
      averageDelta: rating.parsed > 0 ? rating.deltaTotal / rating.parsed : null,
    },
    turns: finishTurns(turnsAcc),
    policyStats,
    sides: sideReport,
    opponents: [...opponents.values()].sort(
      (a, b) => b.completed - a.completed || a.opponent.localeCompare(b.opponent),
    ),
    anomalyTotal,
    timeoutAnomalies,
    profile: null,
    profileError: null,
  };
}

export function buildStandings(paths: readonly string[], options: { format?: string } = {}): StandingsReport {
  if (paths.length === 0) throw new Error('At least one ladder journal file is required');
  const inputs = paths.map(path => ({ source: path, text: readFileSync(path, 'utf8') }));
  return summarizeStandings(inputs, options);
}

function fmtSigned(n: number): string {
  return n > 0 ? `+${n}` : `${n}`;
}

function fmtRate(rate: number | null): string {
  return rate === null ? 'n/a' : `${(rate * 100).toFixed(1)}%`;
}

function fmtNum(n: number | null): string {
  if (n === null) return 'n/a';
  return Number.isInteger(n) ? `${n}` : `${Number(n.toFixed(2))}`;
}

export function formatStandings(report: StandingsReport): string {
  const lines: string[] = [];
  lines.push('Ladder standings (offline)');
  lines.push(
    `Files: ${report.files.length} (${report.records} records, ${report.parseIssues.length} parse issues)`,
  );
  lines.push(
    `Completed: ${report.completed} (win ${report.wins}, loss ${report.losses}, tie ${report.ties})` +
      (report.completed > 0
        ? ` score ${fmtRate(report.scoreRate)} (${report.wins}+0.5*${report.ties})/${report.completed}; decisive win rate ${fmtRate(report.winRateDecisive)}`
        : ''),
  );
  lines.push(
    `Unknown: ${report.unknown} (abandoned ${report.abandoned}, unknown results ${report.unknownResults}, incomplete started ${report.incompleteStarted})`,
  );
  lines.push(
    `Failed events: ${report.failedEvents}` +
      (report.failedReasons.length ? ` (${report.failedReasons.join(', ')})` : ''),
  );
  const r = report.rating;
  if (r.parsed > 0) {
    lines.push(
      `Elo: ${r.first} → ${r.last} (${fmtSigned(r.deltaTotal)}) from ${r.parsed} parsed games ` +
        `(missing ${r.missing}, unparsed ${r.unparsed}, avg ${fmtSigned(Number(fmtNum(r.averageDelta)))}, peak ${r.peak}, trough ${r.trough})`,
    );
  } else {
    lines.push(`Elo: no parsed rating changes (missing ${r.missing}, unparsed ${r.unparsed})`);
  }
  if (report.turns.games > 0) {
    lines.push(
      `Turns: avg ${fmtNum(report.turns.average)} over ${report.turns.games} completed games (min ${report.turns.min}, max ${report.turns.max})`,
    );
  }
  for (const key of ['p1', 'p2', 'unknown'] as const) {
    const s = report.sides[key];
    lines.push(
      `Side ${key}: completed ${s.completed} (win ${s.wins}, loss ${s.losses}, tie ${s.ties}), unknown ${s.unknown}, elo ${fmtSigned(s.eloDelta)} from ${s.ratingGames} parsed games`,
    );
  }
  const p = report.policyStats;
  lines.push(
    `Policy stats: decisions ${p.decisions}, fallbacks ${p.fallbacks}, missedDeadline ${p.missedDeadline}, rejected ${p.rejected}, waits ${p.waits}, stale ${p.stale}, cancelled ${p.cancelled}`,
  );
  lines.push(`Timeout anomalies: ${report.timeoutAnomalies.length}`);
  if (report.timeoutAnomalies.length === 0) {
    lines.push('  (none)');
  } else {
    for (const anomaly of report.timeoutAnomalies) {
      const where = [
        anomaly.game !== null ? `game ${anomaly.game}` : null,
        anomaly.room ? `room ${anomaly.room}` : null,
        anomaly.seq !== null ? `seq ${anomaly.seq}` : null,
      ]
        .filter(Boolean)
        .join(' ');
      lines.push(`  - ${where ? `${where} ` : ''}(${anomaly.type}) ${anomaly.detail}`);
    }
  }
  if (report.parseIssues.length > 0) {
    lines.push(`Parse issues: ${report.parseIssues.map(i => `${i.source}:${i.line} ${i.reason}`).join(', ')}`);
  }
  if (report.profile) {
    lines.push(
      `Profile (${report.profile.format}): rating ${report.profile.rating ?? 'n/a'}, rank ${report.profile.rank ?? 'n/a'}` +
        (report.profile.rd !== null ? `, rd ${fmtNum(report.profile.rd)}` : ''),
    );
  } else if (report.profileError) {
    lines.push(`Profile: unavailable (${report.profileError})`);
  }
  return lines.join('\n');
}

function takeValue(argv: string[], i: number, flag: string): string {
  const value = argv[i + 1];
  if (value === undefined || value.startsWith('--')) throw new Error(`Missing value for ${flag}`);
  return value;
}

export function parseStandingsArgs(argv: string[]): StandingsOptions {
  const options: StandingsOptions = {
    files: [],
    profile: null,
    format: 'gen9ou',
    json: false,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '-h' || arg === '--help') options.help = true;
    else if (arg === '--json') options.json = true;
    else if (arg === '--journal') options.files.push(takeValue(argv, i++, arg));
    else if (arg === '--profile') {
      const value = takeValue(argv, i++, arg);
      if (!value.trim()) throw new Error('Invalid --profile: username must not be empty');
      options.profile = value.trim();
    } else if (arg === '--format') {
      const value = takeValue(argv, i++, arg);
      if (!value.trim()) throw new Error('Invalid --format: format must not be empty');
      options.format = value.trim();
    } else if (arg.startsWith('-')) throw new Error(`Unknown argument ${arg}`);
    else options.files.push(arg);
  }
  return options;
}

export function standingsProfileUrl(username: string): string {
  const trimmed = username.trim();
  if (!trimmed) throw new Error('Invalid profile username');
  return `https://pokemonshowdown.com/users/${encodeURIComponent(trimmed)}.json`;
}

function normalizeFormatKey(format: string): string {
  return format.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function profileField(source: Record<string, unknown>, key: string): number | null {
  return finiteNumber(source[key]);
}

export function parseProfileSnapshot(data: unknown, username: string, format = 'gen9ou'): ProfileSnapshot {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) {
    throw new Error('Invalid profile response');
  }
  const obj = data as Record<string, unknown>;
  const fmtKey = normalizeFormatKey(format);
  let entry: Record<string, unknown> | null = null;
  const ratings = obj.ratings;
  if (typeof ratings === 'object' && ratings !== null && !Array.isArray(ratings)) {
    for (const [key, value] of Object.entries(ratings as Record<string, unknown>)) {
      if (normalizeFormatKey(key) === fmtKey && typeof value === 'object' && value !== null) {
        entry = value as Record<string, unknown>;
        break;
      }
    }
  }
  if (!entry) {
    const direct = obj[format];
    if (typeof direct === 'object' && direct !== null) entry = direct as Record<string, unknown>;
  }
  if (!entry && Array.isArray(obj.ladder)) {
    for (const item of obj.ladder) {
      if (typeof item !== 'object' || item === null) continue;
      const candidate = item as Record<string, unknown>;
      const id = [candidate.format, candidate.id, candidate.formatid, candidate.name]
        .filter((v): v is string => typeof v === 'string')
        .map(normalizeFormatKey);
      if (id.includes(fmtKey)) {
        entry = candidate;
        break;
      }
    }
  }
  if (!entry && finiteNumber(obj.rating) !== null) entry = obj;
  const rating = entry ? profileField(entry, 'elo') ?? profileField(entry, 'rating') ?? profileField(obj, 'rating') : profileField(obj, 'rating');
  const rank = entry
    ? profileField(entry, 'rank') ?? profileField(entry, 'position') ?? profileField(obj, 'rank')
    : profileField(obj, 'rank');
  return {
    username: typeof obj.userid === 'string' && obj.userid ? obj.userid : username.trim(),
    format,
    rating,
    rank,
    rd: entry ? profileField(entry, 'rd') : null,
    sigma: entry ? profileField(entry, 'sigma') : null,
    gxe: entry ? profileField(entry, 'gxe') : null,
  };
}

async function readProfileBody(response: StandingsFetchResponse): Promise<unknown> {
  if (typeof response.json === 'function') {
    try {
      return await response.json();
    } catch {
      if (typeof response.text !== 'function') throw new Error('Invalid profile response');
    }
  }
  if (typeof response.text === 'function') {
    let text = (await response.text()).trim();
    if (text.startsWith(']')) text = text.slice(1).trim();
    if (text.startsWith('for(;;);')) text = text.slice('for(;;);'.length).trim();
    try {
      return JSON.parse(text) as unknown;
    } catch {
      throw new Error('Invalid profile response');
    }
  }
  throw new Error('Invalid profile response');
}

const defaultFetch: StandingsFetchFn = (url, init) =>
  fetch(url, init as RequestInit) as Promise<StandingsFetchResponse>;

export async function fetchProfileSnapshot(
  username: string,
  fetchFn: StandingsFetchFn = defaultFetch,
  format = 'gen9ou',
): Promise<ProfileSnapshot> {
  const response = await fetchFn(standingsProfileUrl(username), {
    method: 'GET',
    headers: { accept: 'application/json' },
    redirect: 'follow',
    credentials: 'omit',
  });
  if (!response.ok) throw new Error(`Profile fetch failed (HTTP ${response.status})`);
  return parseProfileSnapshot(await readProfileBody(response), username, format);
}

export async function runStandings(
  options: StandingsOptions,
  deps: { fetchFn?: StandingsFetchFn } = {},
): Promise<StandingsReport> {
  const report = buildStandings(options.files, { format: options.format });
  if (!options.profile) return report;
  try {
    const profile = await fetchProfileSnapshot(options.profile, deps.fetchFn, options.format);
    return { ...report, profile, profileError: null };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { ...report, profile: null, profileError: message.slice(0, 200) };
  }
}

async function main(): Promise<void> {
  let options: StandingsOptions;
  try {
    options = parseStandingsArgs(process.argv.slice(2));
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    console.error(STANDINGS_USAGE);
    process.exitCode = 2;
    return;
  }
  if (options.help) {
    console.log(STANDINGS_USAGE);
    return;
  }
  try {
    const report = await runStandings(options);
    console.log(options.json ? JSON.stringify(report, null, 2) : formatStandings(report));
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  }
}

const invokedAsScript = (() => {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return import.meta.url === pathToFileURL(resolve(entry)).href;
  } catch {
    return false;
  }
})();

if (invokedAsScript) {
  await main();
}
