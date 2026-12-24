import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { inferSets, type InferredReplay, type UsagePrior } from './set-inference.js';

/** Subset of the public Showdown replay JSON shape. */
export interface ReplayJson {
  id?: string;
  formatid?: string;
  format?: string;
  players?: string[];
  log?: string;
  rating?: number | null;
  uploadtime?: number | null;
  private?: number | boolean;
  [key: string]: unknown;
}

/** Provenance for one import of a battle; several aliases may share one record. */
export interface ReplayAlias {
  id: string;
  source: string;
  retrievedAt: string;
  rating?: number;
  /** Epoch seconds from Showdown `uploadtime`; imports always emit a number. */
  uploadTime?: number | string;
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
  /** Import provenance; always present on archive-emitted records. */
  aliases?: ReplayAlias[];
}

export interface ImportReplayInput {
  json: ReplayJson;
  source: string;
  retrievedAt: string;
}

export interface ImportReplayResult {
  record: ReplayRecord;
  status: 'added' | 'duplicate';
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

const GEN9OU_ID = 'gen9ou';
const GEN9OU_DISPLAY = '[gen 9] ou';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hashReplay(log: string, format: string): string {
  return createHash('sha256').update(`${format}\n${log.replace(/\r\n/g, '\n')}`).digest('hex');
}

function canonicalFormatId(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.trim().toLowerCase() !== GEN9OU_ID) {
    throw new Error(`Replay format conflict: expected positive ${GEN9OU_ID} evidence in ${field}`);
  }
  return GEN9OU_ID;
}

function canonicalFormatDisplay(value: unknown): string {
  const normalized = typeof value === 'string' ? value.trim().replace(/\s+/g, ' ').toLowerCase() : '';
  if (normalized !== GEN9OU_DISPLAY) {
    throw new Error(`Replay format conflict: expected positive ${GEN9OU_ID} evidence in format`);
  }
  return GEN9OU_ID;
}

/**
 * Resolve the format from every format claim present. At least one claim is
 * required when `requireEvidence` is set; every present claim must be Gen 9 OU.
 */
function resolveFormat(
  json: ReplayJson | undefined,
  explicitFormat: string | undefined,
  requireEvidence: boolean,
): string {
  const claims: string[] = [];
  if (explicitFormat !== undefined) claims.push(canonicalFormatId(explicitFormat, 'format'));
  if (json) {
    if (json.formatid !== undefined) claims.push(canonicalFormatId(json.formatid, 'formatid'));
    if (json.format !== undefined) claims.push(canonicalFormatDisplay(json.format));
  }
  if (claims.length === 0) {
    if (requireEvidence) {
      throw new Error(`Replay format conflict: no positive ${GEN9OU_ID} format evidence in formatid or format`);
    }
    return GEN9OU_ID;
  }
  return claims[0]!;
}

/** Null or missing rating/uploadtime is unknown metadata, not malformed metadata. */
function optionalMetadataNumber(value: unknown, field: 'rating' | 'uploadtime'): number | undefined {
  if (value === undefined || value === null) return undefined;
  const valid = typeof value === 'number'
    && Number.isFinite(value)
    && (field === 'rating' ? value > 0 : value >= 0);
  if (!valid) throw new Error(`Malformed replay ${field} metadata`);
  return value;
}

function validatePrivate(value: unknown): void {
  if (value === undefined) return;
  if (value === 0 || value === false) return;
  if (value === 1 || value === true) throw new Error('Replay is private; only public replays are archived');
  throw new Error('Malformed replay private metadata');
}

function validatePlayers(value: unknown): [string, string] | null {
  if (value === undefined || value === null) return null;
  if (!Array.isArray(value) || value.length !== 2
    || value.some(player => typeof player !== 'string' || player.trim() === '')) {
    throw new Error('Malformed replay players metadata');
  }
  const players = [value[0] as string, value[1] as string] as [string, string];
  if (players[0] === players[1]) throw new Error('Malformed replay players metadata: duplicate player');
  return players;
}

interface ParsedLog {
  winner: string | null;
  playerNames: Map<string, string>;
}

function validateLog(rawLog: unknown): ParsedLog {
  if (rawLog === undefined || rawLog === '') throw new Error('Replay has no battle log');
  if (typeof rawLog !== 'string') throw new Error('Replay log must be a string');

  let battleEvidence = 0;
  let turns = 0;
  const wins: string[] = [];
  let tie = false;
  const playerNames = new Map<string, string>();

  for (const rawLine of rawLog.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    if (line.trim() === '') continue;
    if (!line.startsWith('|')) throw new Error('Malformed replay log: battle lines must start with |');
    if (/^\|(?:poke|switch)\|p[12]/.test(line)) battleEvidence++;
    if (/^\|turn\|\d+/.test(line)) turns++;
    if (line.startsWith('|win|')) wins.push(line.slice(5));
    if (line.startsWith('|tie|')) tie = true;
    if (line.startsWith('|tier|')) canonicalFormatDisplay(line.slice(6));
    if (line.startsWith('|gen|') && line !== '|gen|9') throw Error('Replay format conflict: expected generation 9');
    if (line.startsWith('|player|')) {
      const fields = line.split('|');
      const side = fields[2];
      const name = fields[3];
      if (name === '' && (side === 'p1' || side === 'p2')) continue; // disconnected seat
      if (!side || !name) throw new Error('Malformed replay log: bad player line');
      const prior = playerNames.get(side);
      if (prior !== undefined && prior !== name) {
        throw new Error('Replay log conflict: conflicting player lines');
      }
      playerNames.set(side, name);
    }
  }

  if (battleEvidence === 0 || turns === 0) {
    throw new Error('Malformed replay log: poke/switch and turn lines are required battle evidence');
  }
  if (wins.length > 1) throw new Error('Replay log conflict: multiple win lines');
  if (wins.length === 1 && tie) throw new Error('Replay log conflict: both win and tie lines');
  const winner = wins[0] ?? null;
  if (winner !== null && playerNames.size > 0 && ![...playerNames.values()].includes(winner)) {
    throw new Error('Replay log conflict: winner is not a listed player');
  }
  return { winner, playerNames };
}

function sameAlias(a: ReplayAlias, b: ReplayAlias): boolean {
  return a.id === b.id
    && a.source === b.source
    && a.retrievedAt === b.retrievedAt
    && a.rating === b.rating
    && a.uploadTime === b.uploadTime;
}

/**
 * Deduplicated replay archive with provenance.
 *
 * Every record keeps its source, retrieval date, format, rating metadata when
 * available, and a content hash. Both wins and losses are stored: coverage is
 * a property of who chose to publish, not of the winner.
 *
 * Identity is the content hash: one record per distinct battle log, with one
 * alias per import provenance. A replay id bound to different content is a
 * conflict, never a silent overwrite.
 */
export class ReplayArchive {
  private readonly byHash = new Map<string, ReplayRecord>();
  private readonly byId = new Map<string, ReplayRecord>();

  private ingest(
    input: { json?: ReplayJson; log?: string; format?: string; source: string; retrievedAt: string },
    options: { requireJsonEvidence: boolean; allowDuplicate: boolean },
  ): ImportReplayResult {
    if (typeof input.source !== 'string' || input.source.trim() === '') {
      throw new Error('Replay source is required');
    }
    if (typeof input.retrievedAt !== 'string' || input.retrievedAt.trim() === '') {
      throw new Error('Replay retrievedAt is required');
    }

    const jsonProvided = input.json !== undefined;
    if (options.requireJsonEvidence && !jsonProvided) throw new Error('Replay JSON must be an object');
    if (jsonProvided && !isPlainObject(input.json)) throw new Error('Replay JSON must be an object');
    const json: ReplayJson = jsonProvided ? input.json! : {};

    if (input.log !== undefined && typeof json.log === 'string'
      && input.log.replace(/\r\n/g, '\n') !== json.log.replace(/\r\n/g, '\n')) {
      throw new Error('Replay log conflict: supplied log differs from JSON log');
    }
    const rawLog: unknown = input.log ?? json.log;
    const parsedLog = validateLog(rawLog);
    const log = rawLog as string;

    const format = resolveFormat(jsonProvided ? json : undefined, input.format, options.requireJsonEvidence);
    if (jsonProvided) validatePrivate(json.private);
    const rating = jsonProvided ? optionalMetadataNumber(json.rating, 'rating') : undefined;
    const uploadTime = jsonProvided ? optionalMetadataNumber(json.uploadtime, 'uploadtime') : undefined;
    const players = jsonProvided ? validatePlayers(json.players) : null;

    let id: string | undefined;
    if (jsonProvided && json.id !== undefined && json.id !== null) {
      if (typeof json.id !== 'string' || json.id.trim() === '') throw new Error('Malformed replay id metadata');
      id = json.id.trim();
    }

    if (players) {
      if (parsedLog.winner !== null && !players.includes(parsedLog.winner)) {
        throw new Error('Replay players conflict: log winner is not a listed player');
      }
      for (const [index, side] of ['p1', 'p2'].entries()) {
        const logName = parsedLog.playerNames.get(side);
        if (logName !== undefined && logName !== players[index]) {
          throw new Error('Replay players conflict: log player lines disagree with players metadata');
        }
      }
    }

    const contentHash = hashReplay(log, format);
    const candidateId = id ?? contentHash.slice(0, 16);
    const alias: ReplayAlias = {
      id: candidateId,
      source: input.source,
      retrievedAt: input.retrievedAt,
      ...(rating !== undefined ? { rating } : {}),
      ...(uploadTime !== undefined ? { uploadTime } : {}),
    };

    const hashOwner = this.byHash.get(contentHash);
    const idOwner = this.byId.get(candidateId);
    if (idOwner && idOwner !== hashOwner) {
      throw new Error(`Replay id conflict: ${candidateId} already exists with different content`);
    }
    if (hashOwner) {
      if (!options.allowDuplicate) throw new Error(`Replay ${candidateId} already imported`);
      const aliases = hashOwner.aliases ??= [];
      if (!aliases.some(existing => sameAlias(existing, alias))) {
        aliases.push(alias);
      }
      this.byId.set(candidateId, hashOwner);
      return { record: hashOwner, status: 'duplicate' };
    }

    const record: ReplayRecord = {
      id: candidateId,
      format,
      players,
      log,
      contentHash,
      source: input.source,
      retrievedAt: input.retrievedAt,
      winner: parsedLog.winner,
      aliases: [alias],
      ...(rating !== undefined ? { rating } : {}),
      ...(uploadTime !== undefined ? { uploadTime } : {}),
    };
    this.byHash.set(contentHash, record);
    this.byId.set(candidateId, record);
    return { record, status: 'added' };
  }

  add(input: { json?: ReplayJson; log?: string; format?: string; source: string; retrievedAt: string }): ReplayRecord {
    return this.ingest(input, { requireJsonEvidence: false, allowDuplicate: false }).record;
  }

  /**
   * Idempotent import of one public Gen 9 OU replay JSON. Re-importing the
   * same battle returns the existing record with status 'duplicate' and
   * preserves the new provenance as an alias; the same id with different
   * content throws.
   */
  importReplay(input: ImportReplayInput): ImportReplayResult {
    return this.ingest(
      { json: input?.json, source: input?.source, retrievedAt: input?.retrievedAt },
      { requireJsonEvidence: true, allowDuplicate: true },
    );
  }

  all(): ReplayRecord[] {
    return [...this.byHash.values()];
  }

  get(id: string): ReplayRecord | undefined {
    return this.byId.get(id);
  }

  /** Win counts per player, proving the archive keeps both wins and losses. */
  winners(): Record<string, number> {
    const counts: Record<string, number> = {};
    for (const record of this.byHash.values()) {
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
  now?: () => string | Date | number;
}

export interface FetchReplayResult {
  json: ReplayJson;
  fromCache: boolean;
  retrievedAt: string;
}

interface RateLimitError extends Error {
  retryAfterMs?: number;
}

function resolveNow(options: FetchReplayOptions): { iso: string; ms: number } {
  if (!options.now) {
    const date = new Date();
    return { iso: date.toISOString(), ms: date.getTime() };
  }
  const value = options.now();
  if (typeof value === 'string') {
    const ms = Date.parse(value);
    return { iso: value, ms: Number.isNaN(ms) ? Date.now() : ms };
  }
  const date = value instanceof Date ? value : new Date(value);
  return { iso: date.toISOString(), ms: date.getTime() };
}

function parseRetryAfter(value: unknown, nowMs: number): number | undefined {
  if (typeof value === 'number' && Number.isFinite(value) && value >= 0) return Math.round(value * 1000);
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  if (/^\d+(\.\d+)?$/.test(trimmed)) return Math.round(Number.parseFloat(trimmed) * 1000);
  const at = Date.parse(trimmed);
  if (Number.isNaN(at)) return undefined;
  return Math.max(0, at - nowMs);
}

function headerRetryAfterMs(headers: unknown, nowMs: number): number | undefined {
  const getter = (headers as { get?: unknown } | null)?.get;
  if (typeof getter !== 'function') return undefined;
  const value = (getter as (name: string) => unknown).call(headers, 'retry-after')
    ?? (getter as (name: string) => unknown).call(headers, 'Retry-After');
  return parseRetryAfter(value, nowMs);
}

function retryAfterMsFromError(error: unknown, nowMs: number): number | undefined {
  if (!isPlainObject(error) && !(error instanceof Error)) return undefined;
  const candidate = error as Record<string, unknown>;
  if (typeof candidate.retryAfterMs === 'number' && Number.isFinite(candidate.retryAfterMs) && candidate.retryAfterMs >= 0) {
    return candidate.retryAfterMs;
  }
  const fromField = parseRetryAfter(candidate.retryAfter, nowMs);
  if (fromField !== undefined) return fromField;
  return headerRetryAfterMs(candidate.headers, nowMs);
}

function readCache(cachePath: string): FetchReplayResult | null {
  if (!existsSync(cachePath)) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(cachePath, 'utf8')) as unknown;
  } catch {
    return null;
  }
  if (!isPlainObject(parsed)) return null;
  // Current envelope: { retrievedAt, json }. Legacy entries are the raw replay JSON.
  if (isPlainObject(parsed.json) && typeof parsed.retrievedAt === 'string' && !('log' in parsed)) {
    return { json: parsed.json as ReplayJson, fromCache: true, retrievedAt: parsed.retrievedAt };
  }
  let retrievedAt: string;
  try {
    retrievedAt = statSync(cachePath).mtime.toISOString();
  } catch {
    retrievedAt = new Date().toISOString();
  }
  return { json: parsed as ReplayJson, fromCache: true, retrievedAt };
}

let tempCounter = 0;

function writeCacheAtomically(cachePath: string, payload: { retrievedAt: string; json: ReplayJson }): void {
  const tempPath = `${cachePath}.${process.pid}.${++tempCounter}.tmp`;
  writeFileSync(tempPath, JSON.stringify(payload));
  try {
    renameSync(tempPath, cachePath);
  } catch (error) {
    try { unlinkSync(tempPath); } catch { /* temp already gone */ }
    throw error;
  }
}

/**
 * Download one replay JSON with an on-disk cache and exponential backoff.
 * The fetch and clock are injectable so rate-limit behavior is testable.
 *
 * A 429 response uses its Retry-After header (seconds or HTTP date) when
 * present and exponential backoff otherwise. Successful downloads are cached
 * atomically (temp file plus rename) in an envelope carrying the retrieval
 * stamp; a cache hit returns the stamp recorded at download time.
 */
export async function fetchReplayWithCache(
  url: string,
  cacheDir: string,
  options: FetchReplayOptions = {},
): Promise<FetchReplayResult> {
  mkdirSync(cacheDir, { recursive: true });
  const cachePath = join(cacheDir, `${createHash('sha256').update(url).digest('hex')}.json`);
  const cached = readCache(cachePath);
  if (cached) return cached;

  const fetcher = options.fetcher ?? fetch;
  const sleep = options.sleep ?? ((ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms)));
  const retries = Math.max(0, Math.floor(options.retries ?? 3));
  const backoffMs = options.backoffMs ?? 1000;

  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const response = await fetcher(url);
      if (response.status === 429) {
        const error = new Error(`HTTP 429 for ${url}`) as RateLimitError;
        error.retryAfterMs = headerRetryAfterMs(response.headers, resolveNow(options).ms);
        throw error;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
      const parsed: unknown = await response.json();
      if (!isPlainObject(parsed)) throw new Error(`Malformed replay JSON from ${url}`);
      const json = parsed as ReplayJson;
      const retrievedAt = resolveNow(options).iso;
      writeCacheAtomically(cachePath, { retrievedAt, json });
      return { json, fromCache: false, retrievedAt };
    } catch (error) {
      lastError = error;
      if (attempt < retries) {
        const retryAfterMs = retryAfterMsFromError(error, resolveNow(options).ms);
        await sleep(retryAfterMs ?? backoffMs * 2 ** attempt);
      }
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}
