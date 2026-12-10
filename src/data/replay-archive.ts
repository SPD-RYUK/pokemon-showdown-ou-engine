import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { inferSets, type InferredReplay, type UsagePrior } from './set-inference.js';

/** Subset of the public Showdown replay JSON shape. */
export interface ReplayJson {
  id?: string;
  formatid?: string;
  format?: string;
  players?: string[];
  log?: string;
  rating?: number;
  uploadtime?: number;
  private?: number;
  [key: string]: unknown;
}

export interface ReplayRecord {
  id: string;
  format: string;
  players: [string, string] | null;
  rating?: number;
  uploadTime?: number;
  log: string;
  contentHash: string;
  source: string;
  retrievedAt: string;
  winner: string | null;
}

export interface ReplayCoverage {
  replays: number;
  pokemonSeen: number;
  itemsRevealed: number;
  abilitiesRevealed: number;
  movesRevealed: number;
  teraRevealed: number;
  itemUnknown: number;
  abilityUnknown: number;
  moveSlotsUnknown: number;
  evsUnknown: number;
}

function hashReplay(log: string, format: string): string {
  return createHash('sha256').update(`${format}\n${log.replace(/\r\n/g, '\n')}`).digest('hex');
}

function winnerOf(log: string): string | null {
  for (const line of log.split('\n')) if (line.startsWith('|win|')) return line.slice(5);
  return null;
}

/**
 * Deduplicated replay archive with provenance.
 *
 * Every record keeps its source, retrieval date, format, rating metadata when
 * available, and a content hash. Both wins and losses are stored: coverage is
 * a property of who chose to publish, not of the winner.
 */
export class ReplayArchive {
  private readonly records = new Map<string, ReplayRecord>();

  add(input: { json?: ReplayJson; log?: string; format?: string; source: string; retrievedAt: string }): ReplayRecord {
    const json = input.json ?? {};
    const log = input.log ?? (typeof json.log === 'string' ? json.log : '');
    if (!log) throw new Error('Replay has no battle log');
    const format = input.format ?? json.formatid ?? 'gen9ou';
    const contentHash = hashReplay(log, format);
    const id = json.id ?? contentHash.slice(0, 16);
    if (this.records.has(id)) throw new Error(`Replay ${id} already imported`);

    const players = Array.isArray(json.players) && json.players.length === 2
      ? ([json.players[0], json.players[1]] as [string, string])
      : null;
    const record: ReplayRecord = {
      id,
      format,
      players,
      log,
      contentHash,
      source: input.source,
      retrievedAt: input.retrievedAt,
      winner: winnerOf(log),
      ...(json.rating !== undefined ? { rating: json.rating } : {}),
      ...(json.uploadtime !== undefined ? { uploadTime: json.uploadtime } : {}),
    };
    this.records.set(id, record);
    return record;
  }

  all(): ReplayRecord[] {
    return [...this.records.values()];
  }

  get(id: string): ReplayRecord | undefined {
    return this.records.get(id);
  }

  /** Win counts per player, proving the archive keeps both wins and losses. */
  winners(): Record<string, number> {
    const counts: Record<string, number> = {};
    for (const record of this.records.values()) {
      if (!record.winner) continue;
      counts[record.winner] = (counts[record.winner] ?? 0) + 1;
    }
    return counts;
  }

  inferred(prior: UsagePrior = {}): InferredReplay[] {
    return this.all().map(record => inferSets(record.log, prior));
  }

  /** Aggregate what the archive reveals vs what remains unknown. */
  coverage(prior: UsagePrior = {}): ReplayCoverage {
    const total: ReplayCoverage = {
      replays: 0,
      pokemonSeen: 0,
      itemsRevealed: 0,
      abilitiesRevealed: 0,
      movesRevealed: 0,
      teraRevealed: 0,
      itemUnknown: 0,
      abilityUnknown: 0,
      moveSlotsUnknown: 0,
      evsUnknown: 0,
    };
    for (const inferred of this.inferred(prior)) {
      total.replays++;
      for (const key of Object.keys(total) as Array<keyof ReplayCoverage>) {
        if (key === 'replays') continue;
        total[key] += inferred.coverage[key];
      }
    }
    return total;
  }
}

export interface FetchReplayOptions {
  fetcher?: typeof fetch;
  sleep?: (ms: number) => Promise<void>;
  retries?: number;
  backoffMs?: number;
}

/**
 * Download one replay JSON with an on-disk cache and exponential backoff.
 * The fetch and clock are injectable so rate-limit behavior is testable.
 */
export async function fetchReplayWithCache(
  url: string,
  cacheDir: string,
  options: FetchReplayOptions = {},
): Promise<{ json: ReplayJson; fromCache: boolean }> {
  mkdirSync(cacheDir, { recursive: true });
  const cachePath = join(cacheDir, `${createHash('sha256').update(url).digest('hex')}.json`);
  if (existsSync(cachePath)) {
    return { json: JSON.parse(readFileSync(cachePath, 'utf8')) as ReplayJson, fromCache: true };
  }

  const fetcher = options.fetcher ?? fetch;
  const sleep = options.sleep ?? ((ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms)));
  const retries = options.retries ?? 3;
  const backoffMs = options.backoffMs ?? 1000;

  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const response = await fetcher(url);
      if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
      const json = (await response.json()) as ReplayJson;
      writeFileSync(cachePath, JSON.stringify(json));
      return { json, fromCache: false };
    } catch (error) {
      lastError = error;
      if (attempt < retries) await sleep(backoffMs * 2 ** attempt);
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}
