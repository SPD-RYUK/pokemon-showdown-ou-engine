/**
 * Durable, redacted ladder telemetry (M9 rated ladder driver).
 *
 * One JSON object per line, fsynced before the caller acts on it, so a
 * queue intent is on disk before `/search` leaves the process. Every line
 * passes through secret redaction (password, packed team) before writing.
 * A torn final line from a crash is dropped on read and truncated on
 * reopen; any other unparsable line refuses the journal.
 */
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, truncateSync, writeSync } from 'node:fs';
import { dirname } from 'node:path';
import { redactSecrets } from './public-login.js';

export type LadderEventType =
  | 'run' | 'login' | 'sync'
  | 'queue-intent' | 'queue-sent' | 'queue-confirmed' | 'queue-adopted' | 'queue-lapsed'
  | 'cancel-intent' | 'cancel-confirmed'
  | 'battle-start' | 'battle-rejoin' | 'battle-anomaly' | 'timer' | 'result' | 'abandoned'
  | 'challenge-ignored' | 'foreign-room' | 'popup'
  | 'stop-request' | 'stop' | 'failed' | 'disconnected';

export interface LadderEvent {
  type: LadderEventType;
  game?: number;
  room?: string;
  [key: string]: unknown;
}

export interface JournalRecord extends LadderEvent {
  seq: number;
  at: string;
}

export interface LadderJournal {
  readonly records: readonly JournalRecord[];
  append(event: LadderEvent): JournalRecord;
}

export interface JournalOptions {
  /** Strings that must never reach disk (password, packed team). */
  secrets?: readonly string[];
  now?: () => Date;
}

/**
 * Append one sanitized, redacted decision trace line to `<traceDir>/<room>.jsonl`.
 * Used strictly when `--trace-dir` is enabled on live runs.
 */
export function appendSanitizedTraceLine(
  traceDir: string,
  room: string,
  record: Record<string, unknown>,
  secrets: readonly string[] = [],
): void {
  const safeRoom = room.replace(/[^a-zA-Z0-9_-]/g, '');
  if (!safeRoom) return;
  const path = `${traceDir}/${safeRoom}.jsonl`;
  mkdirSync(dirname(path), { recursive: true });
  const line = `${redactSecrets(JSON.stringify(record), secrets)}\n`;
  const fd = openSync(path, 'a', 0o600);
  try {
    writeSync(fd, line);
  } finally {
    closeSync(fd);
  }
}

function redactRecord(record: JournalRecord, secrets: readonly string[]): JournalRecord {
  return JSON.parse(redactSecrets(JSON.stringify(record), secrets)) as JournalRecord;
}

class Journal implements LadderJournal {
  private readonly list: JournalRecord[];
  private readonly secrets: string[];

  constructor(
    initial: readonly JournalRecord[],
    private readonly options: JournalOptions,
    private readonly write: (line: string) => void,
  ) {
    this.list = [...initial];
    this.secrets = [...(options.secrets ?? [])].filter(Boolean);
  }

  get records(): readonly JournalRecord[] {
    return this.list;
  }

  addSecret(secret: string): void {
    if (secret) this.secrets.push(secret);
  }

  append(event: LadderEvent): JournalRecord {
    const seq = (this.list.at(-1)?.seq ?? 0) + 1;
    const at = (this.options.now?.() ?? new Date()).toISOString();
    const record = redactRecord({ ...event, seq, at }, this.secrets);
    this.write(`${JSON.stringify(record)}\n`);
    this.list.push(record);
    return record;
  }
}

export function createMemoryJournal(options: JournalOptions & { initial?: readonly JournalRecord[] } = {}): LadderJournal {
  return new Journal(options.initial ?? [], options, () => {});
}

function parseJournalText(text: string): { records: JournalRecord[]; validBytes: number } {
  const records: JournalRecord[] = [];
  let offset = 0;
  while (offset < text.length) {
    const newline = text.indexOf('\n', offset);
    if (newline === -1) break; // torn tail: never committed
    const line = text.slice(offset, newline);
    offset = newline + 1;
    if (!line.trim()) continue;
    let record: JournalRecord;
    try {
      record = JSON.parse(line) as JournalRecord;
    } catch {
      throw new Error('Ladder journal is corrupt');
    }
    if (typeof record !== 'object' || record === null || typeof record.type !== 'string' || typeof record.seq !== 'number') {
      throw new Error('Ladder journal is corrupt');
    }
    records.push(record);
  }
  return { records, validBytes: Buffer.byteLength(text.slice(0, offset)) };
}

export function readJournalFile(path: string): JournalRecord[] {
  return parseJournalText(readFileSync(path, 'utf8')).records;
}

/** Opens (or creates) an append-only journal; each append is fsynced. */
export function openFileJournal(path: string, options: JournalOptions = {}): LadderJournal & { path: string } {
  mkdirSync(dirname(path), { recursive: true });
  let initial: JournalRecord[] = [];
  if (existsSync(path)) {
    const text = readFileSync(path, 'utf8');
    const parsed = parseJournalText(text);
    initial = parsed.records;
    if (parsed.validBytes !== Buffer.byteLength(text)) truncateSync(path, parsed.validBytes);
  }
  const journal = new Journal(initial, options, line => {
    const fd = openSync(path, 'a', 0o600);
    try {
      writeSync(fd, line);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
  });
  return Object.assign(journal, { path });
}

export interface LadderResumeState {
  configHash: string | null;
  /** Games whose battle started (results, abandoned and the pending one). */
  gamesStarted: number;
  results: { win: number; loss: number; tie: number; unknown: number };
  pending: null | { game: number; phase: 'queue' } | { game: number; phase: 'battle'; room: string };
  /** Every battle room this journal has owned. */
  rooms: string[];
}

/** A late terminal event supersedes only the same abandoned room, without rewriting history. */
export function hasRecoveredResult(records: readonly Record<string, unknown>[], entry: Record<string, unknown>): boolean {
  return typeof entry.room === 'string' && typeof entry.game === 'number' && records.some(r =>
    r.type === 'result' && r.recovered === true && r.game === entry.game && r.room === entry.room &&
    Number(r.seq) > Number(entry.seq) && ['win', 'loss', 'tie'].includes(String(r.outcome)));
}

export function summarizeLadderJournal(records: readonly JournalRecord[]): LadderResumeState {
  const state: LadderResumeState = {
    configHash: null,
    gamesStarted: 0,
    results: { win: 0, loss: 0, tie: 0, unknown: 0 },
    pending: null,
    rooms: [],
  };
  for (const record of records) {
    const game = typeof record.game === 'number' ? record.game : -1;
    switch (record.type) {
      case 'run':
        if (state.configHash === null && typeof record.configHash === 'string') state.configHash = record.configHash;
        break;
      case 'queue-intent':
        state.pending = { game, phase: 'queue' };
        break;
      case 'queue-lapsed':
      case 'cancel-confirmed':
        if (state.pending?.phase === 'queue') state.pending = null;
        break;
      case 'battle-start':
      case 'battle-rejoin':
        if (typeof record.room === 'string') {
          state.pending = { game, phase: 'battle', room: record.room };
          if (!state.rooms.includes(record.room)) state.rooms.push(record.room);
        }
        state.gamesStarted = Math.max(state.gamesStarted, game + 1);
        break;
      case 'result': {
        const outcome = record.outcome;
        if (outcome === 'win' || outcome === 'loss' || outcome === 'tie') state.results[outcome]++;
        state.pending = null;
        break;
      }
      case 'abandoned':
        if (hasRecoveredResult(records, record)) break;
        state.results.unknown++;
        state.pending = null;
        break;
      default:
        break;
    }
  }
  return state;
}
