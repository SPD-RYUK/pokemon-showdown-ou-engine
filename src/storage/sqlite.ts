import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { BattleResult } from '../engine/types.js';
import { hashManifest, type BatchManifest, type ScheduledBattle, type ScheduledPlayer } from '../schedule/manifest.js';

const SCHEMA = `
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS runs (
  batch_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  format TEXT NOT NULL,
  manifest_json TEXT NOT NULL,
  manifest_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS battles (
  id TEXT PRIMARY KEY,
  batch_id TEXT NOT NULL REFERENCES runs(batch_id),
  index_no INTEGER NOT NULL,
  matchup_id TEXT,
  status TEXT NOT NULL CHECK (status IN ('scheduled', 'running', 'completed', 'failed')),
  seed_json TEXT NOT NULL,
  p1_json TEXT NOT NULL,
  p2_json TEXT NOT NULL,
  winner TEXT,
  turns INTEGER,
  choices_json TEXT,
  rejected_json TEXT,
  waits_json TEXT,
  error TEXT,
  log TEXT,
  attempts INTEGER NOT NULL DEFAULT 0,
  started_at TEXT,
  finished_at TEXT,
  UNIQUE (batch_id, index_no)
);

CREATE INDEX IF NOT EXISTS battles_batch_status ON battles(batch_id, status);
`;

export type BattleStatus = 'scheduled' | 'running' | 'completed' | 'failed';

export interface BattleRow {
  id: string;
  batchId: string;
  index: number;
  /** Frozen schedule identity (`m<pair>-o<orientation>` for paired schedules). */
  matchupId: string;
  status: BattleStatus;
  seed: [number, number, number, number];
  p1: ScheduledPlayer;
  p2: ScheduledPlayer;
  winner: string | null;
  turns: number | null;
  result?: BattleResult;
  error: string | null;
  attempts: number;
  startedAt: string | null;
  finishedAt: string | null;
}

export interface BatchSummary {
  total: number;
  scheduled: number;
  running: number;
  completed: number;
  failed: number;
}

interface BattleDbRow {
  id: string;
  batch_id: string;
  index_no: number;
  matchup_id: string | null;
  status: BattleStatus;
  seed_json: string;
  p1_json: string;
  p2_json: string;
  winner: string | null;
  turns: number | null;
  choices_json: string | null;
  rejected_json: string | null;
  waits_json: string | null;
  error: string | null;
  log: string | null;
  attempts: number;
  started_at: string | null;
  finished_at: string | null;
}

function now(): string {
  return new Date().toISOString();
}

/** Paired-schedule matchup identity derived from schedule position. */
export function derivedMatchupId(index: number): string {
  return `m${Math.floor(index / 2)}-o${index % 2}`;
}

/**
 * SQLite results store. One instance per process is the single writer;
 * workers hand finished battles to it instead of opening their own handles.
 */
export class ResultsStore {
  private readonly db: DatabaseSync;
  private closed = false;

  constructor(path: string) {
    mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path);
    this.db.exec(SCHEMA);
    // Migrate databases created before matchup ids were persisted.
    const columns = this.db.prepare('PRAGMA table_info(battles)').all() as unknown as Array<{ name: string }>;
    if (!columns.some(column => column.name === 'matchup_id')) {
      this.db.exec('ALTER TABLE battles ADD COLUMN matchup_id TEXT');
    }
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.db.close();
  }

  saveManifest(manifest: BatchManifest): void {
    const hash = hashManifest(manifest);
    const existing = this.db
      .prepare('SELECT manifest_hash FROM runs WHERE batch_id = ?')
      .get(manifest.batchId) as { manifest_hash: string } | undefined;
    if (existing) {
      if (existing.manifest_hash !== hash) {
        throw new Error(`Batch ${manifest.batchId} already exists with a different manifest; use a new batch id`);
      }
      return;
    }
    this.db
      .prepare('INSERT INTO runs (batch_id, created_at, format, manifest_json, manifest_hash) VALUES (?, ?, ?, ?, ?)')
      .run(manifest.batchId, manifest.createdAt, manifest.format, JSON.stringify(manifest), hash);
  }

  getManifest(batchId: string): BatchManifest | null {
    const row = this.db.prepare('SELECT manifest_json FROM runs WHERE batch_id = ?').get(batchId) as
      | { manifest_json: string }
      | undefined;
    return row ? (JSON.parse(row.manifest_json) as BatchManifest) : null;
  }

  /** Insert one row per scheduled battle; idempotent so resume is safe. */
  ensureBattles(manifest: BatchManifest): void {
    const insert = this.db.prepare(
      'INSERT OR IGNORE INTO battles (id, batch_id, index_no, matchup_id, status, seed_json, p1_json, p2_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
    );
    this.db.exec('BEGIN');
    try {
      for (const battle of manifest.battles) {
        insert.run(
          battle.id,
          manifest.batchId,
          battle.index,
          battle.matchupId ?? derivedMatchupId(battle.index),
          'scheduled',
          JSON.stringify(battle.seed),
          JSON.stringify(battle.p1),
          JSON.stringify(battle.p2),
        );
      }
      this.db.exec('COMMIT');
    } catch (error) {
      this.db.exec('ROLLBACK');
      throw error;
    }
  }

  battleCount(batchId: string): number {
    const row = this.db.prepare('SELECT COUNT(*) AS n FROM battles WHERE batch_id = ?').get(batchId) as { n: number };
    return row.n;
  }

  /** Battles that still need a run, in schedule order. */
  pendingBattles(batchId: string, options: { retryFailed?: boolean } = {}): BattleRow[] {
    const statuses = options.retryFailed ? ['scheduled', 'running', 'failed'] : ['scheduled', 'running'];
    const placeholders = statuses.map(() => '?').join(', ');
    const rows = this.db
      .prepare(`SELECT * FROM battles WHERE batch_id = ? AND status IN (${placeholders}) ORDER BY index_no`)
      .all(batchId, ...statuses) as unknown as BattleDbRow[];
    return rows.map(row => this.toBattleRow(row));
  }

  getBattle(id: string): BattleRow | null {
    const row = this.db.prepare('SELECT * FROM battles WHERE id = ?').get(id) as unknown as BattleDbRow | undefined;
    return row ? this.toBattleRow(row) : null;
  }

  completedBattles(batchId: string): BattleRow[] {
    const rows = this.db
      .prepare("SELECT * FROM battles WHERE batch_id = ? AND status = 'completed' ORDER BY index_no")
      .all(batchId) as unknown as BattleDbRow[];
    return rows.map(row => this.toBattleRow(row));
  }

  /** Every battle row in a batch, regardless of status, in schedule order. */
  allBattles(batchId: string): BattleRow[] {
    const rows = this.db
      .prepare('SELECT * FROM battles WHERE batch_id = ? ORDER BY index_no')
      .all(batchId) as unknown as BattleDbRow[];
    return rows.map(row => this.toBattleRow(row));
  }

  /** Mark a battle running and return its (incremented) SQLite attempt number. */
  markRunning(id: string): number {
    const row = this.db.prepare('SELECT status FROM battles WHERE id = ?').get(id) as { status: BattleStatus } | undefined;
    if (!row) throw new Error(`Unknown battle ${id}`);
    if (row.status === 'completed') throw new Error(`Battle ${id} is already completed`);
    const updated = this.db
      .prepare("UPDATE battles SET status = 'running', attempts = attempts + 1, started_at = ? WHERE id = ? RETURNING attempts")
      .get(now(), id) as { attempts: number };
    return updated.attempts;
  }

  recordResult(id: string, result: BattleResult): void {
    const row = this.db.prepare('SELECT status FROM battles WHERE id = ?').get(id) as { status: BattleStatus } | undefined;
    if (!row) throw new Error(`Unknown battle ${id}`);
    if (row.status === 'completed') throw new Error(`Battle ${id} is already completed`);
    this.db
      .prepare(
        `UPDATE battles SET status = 'completed', winner = ?, turns = ?, choices_json = ?, rejected_json = ?,
         waits_json = ?, log = ?, error = NULL, finished_at = ? WHERE id = ?`,
      )
      .run(
        result.winner,
        result.turns,
        JSON.stringify(result.choices),
        JSON.stringify(result.rejected),
        JSON.stringify(result.waits),
        result.log.join('\n'),
        now(),
        id,
      );
  }

  recordFailure(id: string, error: string): void {
    this.db
      .prepare("UPDATE battles SET status = 'failed', error = ?, finished_at = ? WHERE id = ?")
      .run(error, now(), id);
  }

  summary(batchId: string): BatchSummary {
    const rows = this.db
      .prepare('SELECT status, COUNT(*) AS n FROM battles WHERE batch_id = ? GROUP BY status')
      .all(batchId) as unknown as Array<{ status: BattleStatus; n: number }>;
    const summary: BatchSummary = { total: 0, scheduled: 0, running: 0, completed: 0, failed: 0 };
    for (const row of rows) {
      summary[row.status] = row.n;
      summary.total += row.n;
    }
    return summary;
  }

  private toBattleRow(row: BattleDbRow): BattleRow {
    const battleRow: BattleRow = {
      id: row.id,
      batchId: row.batch_id,
      index: row.index_no,
      matchupId: row.matchup_id ?? derivedMatchupId(row.index_no),
      status: row.status,
      seed: JSON.parse(row.seed_json) as [number, number, number, number],
      p1: JSON.parse(row.p1_json) as ScheduledPlayer,
      p2: JSON.parse(row.p2_json) as ScheduledPlayer,
      winner: row.winner,
      turns: row.turns,
      error: row.error,
      attempts: row.attempts,
      startedAt: row.started_at,
      finishedAt: row.finished_at,
    };
    if (row.status === 'completed') {
      battleRow.result = {
        id: row.id,
        format: (this.db.prepare('SELECT format FROM runs WHERE batch_id = ?').get(row.batch_id) as { format: string }).format,
        seed: battleRow.seed,
        winner: (row.winner as BattleResult['winner']) ?? null,
        turns: row.turns ?? 0,
        choices: JSON.parse(row.choices_json ?? '{"p1":[],"p2":[]}') as BattleResult['choices'],
        rejected: JSON.parse(row.rejected_json ?? '{"p1":[],"p2":[]}') as BattleResult['rejected'],
        waits: JSON.parse(row.waits_json ?? '{"p1":0,"p2":0}') as BattleResult['waits'],
        log: row.log ? row.log.split('\n') : [],
      };
    }
    return battleRow;
  }
}

/** Rebuild a scheduled battle from a stored row (used by the runner and replay). */
export function toScheduledBattle(row: BattleRow): ScheduledBattle {
  return { id: row.id, index: row.index, matchupId: row.matchupId, seed: row.seed, p1: row.p1, p2: row.p2 };
}
