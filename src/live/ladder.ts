/**
 * M9 official-server Gen 9 OU rated ladder controller.
 *
 * One game at a time: the frozen simulator-search policy (prepared per game,
 * in live use a persistent worker) is ready before `/search gen9ou` is
 * sent, and the next search waits for the previous result. Nothing is sent
 * until the server reports the authenticated identity with a bot assertion
 * (type 10) and a post-login `|updatesearch|` shows the account's search state.
 * Every queue intent is journaled before the command leaves, and a resume
 * reconciles the journal with the server's search state: an active search
 * is adopted, an owned active battle is rejoined, and nothing is ever queued
 * over an unexplained search or game. Every outgoing frame passes a command
 * allowlist: no challenges, no accepts, no other formats, no forfeits.
 */
import { createHash } from 'node:crypto';
import type { Policy } from '../engine/types.js';
import type { Team } from '../engine/validate.js';
import { BattleBot, type BattleBotStats } from './battle-bot.js';
import { normalizeUserid, redactSecrets } from './public-login.js';
import { appendSanitizedTraceLine, summarizeLadderJournal, type LadderJournal, type LadderResumeState } from './ladder-journal.js';
import { createPolicy } from '../policies/index.js';

export const LADDER_FORMAT = 'gen9ou';
export const LADDER_TIER = '[Gen 9] OU';
export const LADDER_POLICY_ID = 'simulator-search';
export const LADDER_TEAM_ID = 'balance';
/** Phase 0 active ladder anchor (only policy that climbed decisively at >=1370 Elo). */
export const LADDER_ANCHOR_POLICY_ID = 'high-elo-v1-mcts-v2';
export const LADDER_ANCHOR_TEAM_ID = 'champion-samu-cress-v3';
/** Retired from new live rotation pending Phase 1/2/3 verification. */
export const LADDER_RETIRED_POLICY_IDS = [
  'high-elo-v1-rust-hybrid',
  'samu-rl-v2-rust-hybrid',
  'high-elo-v1-rust-rerank',
  'gen5-v3-rust-hybrid',
] as const;
export const LADDER_RETIRED_TEAM_IDS = [
  'champion-tuskhatt-v4',
] as const;
export const LADDER_ALLOWED_POLICY_IDS = [
  LADDER_POLICY_ID,
  'high-elo-v1-mcts128',
  'high-elo-v1-mcts-v2',
  'high-elo-v1-mcts-v3',
  'high-elo-v1-mcts-v3-rootonly',
  'high-elo-v1-rust-hybrid',
  'samu-rl-v2-rust-hybrid',
  'high-elo-v1-rust-rerank',
  'gen5-v3-mcts-v2',
  'gen5-v3-rust-hybrid',
] as const;
export const LADDER_ALLOWED_TEAM_IDS = [
  LADDER_TEAM_ID,
  'champion-samu-cress-v3',
  'champion-tuskhatt-v4',
] as const;
export const LADDER_FALLBACK_POLICY_ID = 'positional-heuristic';

export const LADDER_MAX_GAMES = 50;
const LADDER_ROOM_RE = /^battle-gen9ou-\d+(?:-[a-z0-9]+)?$/;
const MAX_TIMER_EVENTS_PER_GAME = 100;

export interface LadderConfig {
  username: string;
  games: number;
  team: Team;
  packedTeam: string;
  teamSha256: string;
  format?: string;
  policyId?: string;
  teamId?: string;
  seed?: number;
  deadlineMs?: number;
  maxQueueMs?: number;
  syncTimeoutMs?: number;
  /** Wait after `|win|` for the rating line before journaling the result. */
  settleMs?: number;
  /** Fail closed if an active battle receives no room lines for this long. */
  battleIdleTimeoutMs?: number;
  /** Opt-in directory for sanitized per-decision JSONL traces (excluded from configHash). */
  traceDir?: string | null;
}

export interface NormalizedLadderConfig {
  username: string;
  userid: string;
  games: number;
  team: Team;
  packedTeam: string;
  teamSha256: string;
  format: string;
  policyId: string;
  teamId: string;
  seed: number;
  deadlineMs: number;
  maxQueueMs: number;
  syncTimeoutMs: number;
  settleMs: number;
  battleIdleTimeoutMs: number;
  traceDir: string | null;
}

function positive(value: number, label: string): number {
  if (!Number.isFinite(value) || value <= 0) throw new Error(`Invalid ladder ${label}`);
  return value;
}

export function validateLadderConfig(config: LadderConfig): NormalizedLadderConfig {
  const format = config.format ?? LADDER_FORMAT;
  if (format !== LADDER_FORMAT) throw new Error(`Ladder format must be ${LADDER_FORMAT} (no suspect tests or other ladders)`);
  const policyId = config.policyId ?? LADDER_POLICY_ID;
  if (!(LADDER_ALLOWED_POLICY_IDS as readonly string[]).includes(policyId)) {
    throw new Error(`Ladder policy must be one of the frozen policies (${LADDER_ALLOWED_POLICY_IDS.join(', ')})`);
  }
  const teamId = config.teamId ?? LADDER_TEAM_ID;
  if (!(LADDER_ALLOWED_TEAM_IDS as readonly string[]).includes(teamId)) {
    throw new Error(`Ladder team must be one of the frozen teams (${LADDER_ALLOWED_TEAM_IDS.join(', ')})`);
  }
  const userid = normalizeUserid(config.username);
  if (!userid || /[\s|,]/.test(config.username.trim())) throw new Error('Invalid ladder username');
  if (!Number.isInteger(config.games) || config.games < 1 || config.games > LADDER_MAX_GAMES) {
    throw new Error(`Ladder games must be an integer from 1 to ${LADDER_MAX_GAMES}`);
  }
  if (!config.team?.length || !config.packedTeam) throw new Error('Ladder requires a validated packed team');
  if (!/^[0-9a-f]{64}$/.test(config.teamSha256)) throw new Error('Ladder requires the team SHA-256');
  const seed = config.seed ?? 1;
  if (!Number.isFinite(seed)) throw new Error('Invalid ladder seed');
  return {
    username: config.username.trim(),
    userid,
    games: config.games,
    team: config.team,
    packedTeam: config.packedTeam,
    teamSha256: config.teamSha256,
    format,
    policyId,
    teamId,
    seed,
    deadlineMs: positive(config.deadlineMs ?? 10000, 'deadline'),
    maxQueueMs: positive(config.maxQueueMs ?? 300000, 'queue timeout'),
    syncTimeoutMs: positive(config.syncTimeoutMs ?? 10000, 'sync timeout'),
    settleMs: positive(config.settleMs ?? 3000, 'settle time'),
    battleIdleTimeoutMs: positive(config.battleIdleTimeoutMs ?? 300000, 'battle idle timeout'),
    traceDir: config.traceDir ?? null,
  };
}

/** Hash of every frozen input a resume must match. */
export function ladderConfigHash(config: NormalizedLadderConfig): string {
  const frozen = {
    userid: config.userid,
    games: config.games,
    teamSha256: config.teamSha256,
    format: config.format,
    policyId: config.policyId,
    teamId: config.teamId,
    seed: config.seed,
    deadlineMs: config.deadlineMs,
    maxQueueMs: config.maxQueueMs,
  };
  return createHash('sha256').update(JSON.stringify(frozen)).digest('hex');
}

export interface PlanStep {
  room: string;
  text: string;
}

export function planLadderGame(config: NormalizedLadderConfig): PlanStep[] {
  return [
    { room: '', text: `|/utm ${config.packedTeam}` },
    { room: '', text: `|/search ${config.format}` },
    { room: '<battle-room>', text: '/timer on' },
  ];
}

export interface ServerIdentity {
  name: string;
  userid: string;
  /** Leading group symbol (' ' for a regular user, '*' for the bot group). */
  group: string;
  named: boolean;
}

/** `|updateuser|<group><name>[@<status>]|<named>|<avatar>|<settings>` */
export function parseUpdateUser(line: string): ServerIdentity | null {
  if (!line.startsWith('|updateuser|')) return null;
  const [, , raw = '', named] = line.split('|');
  let name = raw;
  let group = ' ';
  if (name && !/^[a-z0-9]/i.test(name)) {
    group = name[0]!;
    name = name.slice(1);
  }
  const at = name.indexOf('@');
  if (at >= 0) name = name.slice(0, at);
  name = name.trim();
  return { name, userid: normalizeUserid(name), group, named: named === '1' };
}

export interface SearchState {
  searching: string[];
  games: string[];
}

export function parseUpdateSearch(line: string): SearchState | null {
  if (!line.startsWith('|updatesearch|')) return null;
  try {
    const data = JSON.parse(line.slice('|updatesearch|'.length)) as { searching?: unknown; games?: unknown };
    const searching = Array.isArray(data.searching) ? data.searching.filter((s): s is string => typeof s === 'string') : [];
    const games = data.games && typeof data.games === 'object' ? Object.keys(data.games as object) : [];
    return { searching, games };
  } catch {
    return null;
  }
}

export interface CommandContext {
  packedTeam: string;
  format: string;
  currentRoom: string | null;
}

/** Throws unless the frame is one of the ladder driver's allowed commands. */
export function assertLadderCommand(room: string, text: string, ctx: CommandContext): void {
  if (/[\r\n]/.test(text)) throw new Error('Refusing a multi-line ladder command');
  if (room === '') {
    if (text === `|/utm ${ctx.packedTeam}`) return;
    if (text === `|/search ${ctx.format}` && ctx.format === LADDER_FORMAT) return;
    if (text === '|/cancelsearch') return;
    if (ctx.currentRoom && LADDER_ROOM_RE.test(ctx.currentRoom) && text === `|/join ${ctx.currentRoom}`) return;
    throw new Error('Refusing a global command outside the ladder allowlist');
  }
  if (room !== ctx.currentRoom || !LADDER_ROOM_RE.test(room)) throw new Error('Refusing a command for a room the ladder does not own');
  if (text === '/timer on' || text === '/leave') return;
  if (/^\/choose [^|]+(?:\|\d+)?$/.test(text)) return;
  throw new Error('Refusing a battle command outside the ladder allowlist');
}

export type CloseablePolicy = Policy & { close?: () => Promise<void> | void };

export interface LadderBotLike {
  onLine(line: string): void;
  onDisconnect?: () => void;
  onReconnect?: () => void;
  stats?: BattleBotStats | object;
}

export type LadderBotFactory = (
  room: string,
  send: (text: string) => void,
  team: Team,
  policy: Policy,
  options: {
    deadlineMs: number;
    fallback: Policy;
    format: string;
    sendTeam: boolean;
    onDecisionTrace?: (trace: import('./battle-bot.js').DecisionTraceRecord) => void;
  },
) => LadderBotLike;

export interface LadderControllerDeps {
  send: (room: string, text: string) => void;
  journal: LadderJournal;
  /** Frozen primary for one game, ready before the search is sent. */
  preparePolicy: (game: number) => Promise<CloseablePolicy>;
  createFallback?: (seed: number) => Policy;
  battleBotFactory?: LadderBotFactory;
  schedule?: (fn: () => void, ms: number) => () => void;
  secrets?: readonly string[];
}

export type LadderState =
  | 'new' | 'awaiting-identity' | 'syncing' | 'ready' | 'preparing'
  | 'queued' | 'cancelling' | 'battling' | 'settling' | 'done' | 'failed';

export interface LadderOutcome {
  state: 'done' | 'failed';
  reason: string;
  gamesStarted: number;
  results: { win: number; loss: number; tie: number; unknown: number };
}

interface BattleRecord {
  game: number;
  room: string;
  rejoin: boolean;
  tier: string | null;
  rated: boolean;
  turns: number;
  opponent: string | null;
  oppRatingBefore: number | null;
  oppRatingAfter: number | null;
  leadSpecies: { p1: string | null; p2: string | null };
  firstTeraTurn: { p1: number | null; p2: number | null };
  timerEvents: number;
  outcome: 'win' | 'loss' | 'tie' | null;
  rating: string | null;
  anomalies: string[];
  buffer: string[];
  actions: string[];
}

function parseRatingChange(text: string): { before: number; after: number } | null {
  const m = /rating:\s*(\d+)\s*(?:→|->)\s*(\d+)/i.exec(text);
  if (!m) return null;
  const before = Number(m[1]);
  const after = Number(m[2]);
  if (!Number.isFinite(before) || !Number.isFinite(after)) return null;
  return { before, after };
}

function cleanRaw(html: string): string {
  return html
    .replace(/<br\s*\/?>/gi, ' ')
    .replace(/<[^>]*>/g, '')
    .replace(/&rarr;/g, '→')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim();
}

export class LadderController {
  readonly config: NormalizedLadderConfig;
  readonly configHash: string;
  readonly done: Promise<LadderOutcome>;
  private resolveDone!: (outcome: LadderOutcome) => void;
  private _state: LadderState = 'new';
  private resume: LadderResumeState | null = null;
  private gamesStarted = 0;
  private results = { win: 0, loss: 0, tie: 0, unknown: 0 };
  private queuedGame = -1;
  private queueConfirmed = false;
  private cancelRoomWait: (() => void) | null = null;
  private cancelSent = false;
  private stopReason: string | null = null;
  private anomalyStop = false;
  private currentRoom: string | null = null;
  private battle: BattleRecord | null = null;
  private bot: LadderBotLike | null = null;
  private policyPromise: Promise<CloseablePolicy> | null = null;
  private policy: CloseablePolicy | null = null;
  private readonly foreignRooms = new Set<string>();
  private readonly finishedRooms = new Set<string>();
  private readonly challengeSignatures = new Set<string>();
  private cancelQueueTimer: (() => void) | null = null;
  private cancelSyncTimer: (() => void) | null = null;
  private cancelSettleTimer: (() => void) | null = null;
  private cancelBattleIdleTimer: (() => void) | null = null;
  private readonly secrets: string[];

  constructor(config: LadderConfig, private readonly deps: LadderControllerDeps) {
    this.config = validateLadderConfig(config);
    this.configHash = ladderConfigHash(this.config);
    this.secrets = [...(deps.secrets ?? []), this.config.packedTeam].filter(Boolean);
    this.done = new Promise(resolve => { this.resolveDone = resolve; });
  }

  get state(): LadderState {
    return this._state;
  }

  /** Reads the journal, refuses a mismatched resume and records this run. */
  begin(): LadderResumeState {
    if (this._state !== 'new') throw new Error('Ladder controller already started');
    const resume = summarizeLadderJournal(this.deps.journal.records);
    if (resume.configHash !== null && resume.configHash !== this.configHash) {
      throw new Error('Ladder resume refused: frozen config differs from the journal');
    }
    if (resume.gamesStarted >= this.config.games && resume.pending === null) {
      throw new Error('Ladder run is already complete');
    }
    this.resume = resume;
    this.gamesStarted = resume.gamesStarted;
    this.results = { ...resume.results };
    this.deps.journal.append({
      type: 'run',
      configHash: this.configHash,
      resumed: resume.configHash !== null,
      format: this.config.format,
      policyId: this.config.policyId,
      teamId: this.config.teamId,
      teamSha256: this.config.teamSha256,
      games: this.config.games,
      gamesStarted: resume.gamesStarted,
      pending: resume.pending,
    });
    this._state = 'awaiting-identity';
    return resume;
  }

  handleIdentity(identity: ServerIdentity, botAccount = false): void {
    if (this.isTerminal()) return;
    if (this._state === 'new') return;
    if (this._state !== 'awaiting-identity') {
      if (!identity.named || identity.userid !== this.config.userid || !botAccount) {
        this.fail('identity-changed');
      }
      return;
    }
    if (!identity.named) return;
    if (identity.userid !== this.config.userid) {
      this.fail('identity-mismatch');
      return;
    }
    if (!botAccount) {
      this.fail('not-bot-account');
      return;
    }
    this.deps.journal.append({ type: 'login', userid: identity.userid, group: identity.group });
    this._state = 'syncing';
    this.cancelSyncTimer = this.schedule(() => {
      if (this._state === 'syncing') this.fail('no-search-state');
    }, this.config.syncTimeoutMs);
  }

  // The access suffix can change after matchmaking. Only the numeric
  // battle identity belongs in the durable journal.
  private readonly wireRooms = new Map<string, string>();

  private rememberRoom(room: string): string {
    const base = /^(battle-gen9ou-\d+)-[a-z0-9]+$/.exec(room)?.[1];
    if (!base) return room;
    this.wireRooms.set(base, room);
    return base;
  }

  handleLine(room: string, line: string): void {
    room = this.rememberRoom(room);
    if (room && room === this.currentRoom && line.startsWith('|noinit|rename|')) {
      const target = line.split('|')[3] ?? '';
      if (target === room) this.wireRooms.delete(room);
      else if (this.rememberRoom(target) !== room) this.fail('unexpected-room-rename');
      return;
    }
    if (this.isTerminal()) return;
    if (room === '') {
      this.handleGlobal(line);
      return;
    }
    if (!room.startsWith('battle-')) return;
    if (room === this.currentRoom) {
      this.handleBattleLine(line);
      return;
    }
    if (this.finishedRooms.has(room)) return;
    if ((this._state === 'queued' || this._state === 'cancelling') && LADDER_ROOM_RE.test(room) && !this.currentRoom) {
      this.startBattle(room, this.queuedGame, false);
      this.handleBattleLine(line);
      return;
    }
    if (!this.foreignRooms.has(room)) {
      this.foreignRooms.add(room);
      this.deps.journal.append({ type: 'foreign-room', room, state: this._state });
    }
  }

  handleDisconnect(): void {
    if (this.isTerminal()) return;
    try {
      this.bot?.onDisconnect?.();
    } catch {
      // Best-effort cancel of in-flight decisions.
    }
    this.deps.journal.append({ type: 'disconnected', state: this._state, game: this.battle?.game, room: this.currentRoom ?? undefined });
    this.terminate('failed', 'disconnected');
  }

  recordClockJump(jumpMs: number): void {
    if (this.isTerminal()) return;
    const battle = this.battle;
    if (!battle) return;
    this.deps.journal.append({
      type: 'timer',
      game: battle.game,
      room: battle.room,
      kind: 'clock-jump',
      text: `Host clock jump ${Math.round(jumpMs)}ms`,
    });
  }

  /** Stop after the current game; a pending search is cancelled. */
  requestStop(reason: string): void {
    if (this.isTerminal()) return;
    if (this.stopReason === null) {
      this.stopReason = reason;
      this.deps.journal.append({ type: 'stop-request', reason, state: this._state });
    }
    switch (this._state) {
      case 'new':
      case 'awaiting-identity':
      case 'syncing':
      case 'ready':
      case 'preparing':
        this.finish(this.stopReason);
        return;
      case 'queued':
        this.cancelSearch();
        return;
      default:
        return;
    }
  }

  /** Fail closed immediately (login failure, hard timeout, second interrupt). */
  abort(reason: string): void {
    this.fail(reason);
  }

  summary(): LadderOutcome {
    return { state: this._state === 'failed' ? 'failed' : 'done', reason: this.stopReason ?? '', gamesStarted: this.gamesStarted, results: { ...this.results } };
  }

  private isTerminal(): boolean {
    return this._state === 'done' || this._state === 'failed';
  }

  private schedule(fn: () => void, ms: number): () => void {
    if (this.deps.schedule) return this.deps.schedule(fn, ms);
    const handle = setTimeout(fn, ms);
    return () => clearTimeout(handle);
  }

  private redact(text: string): string {
    return redactSecrets(text, this.secrets).slice(0, 300);
  }

  private emit(room: string, text: string): void {
    assertLadderCommand(room, text, { packedTeam: this.config.packedTeam, format: this.config.format, currentRoom: this.currentRoom });
    const current = this.currentRoom;
    if (!room && current && text === `|/join ${current}`) {
      text = `|/join ${this.wireRooms.get(current) ?? current}`;
    }
    this.deps.send(this.wireRooms.get(room) ?? room, text);
  }

  private handleGlobal(line: string): void {
    const search = parseUpdateSearch(line);
    if (search) {
      this.handleSearch(search);
      return;
    }
    if (line.startsWith('|updatechallenges|')) {
      let data: { challengesFrom?: Record<string, string> | null; challengeTo?: unknown };
      try {
        data = JSON.parse(line.slice('|updatechallenges|'.length)) as typeof data;
      } catch {
        return;
      }
      if (data.challengeTo) {
        this.fail('unexpected-outgoing-challenge');
        return;
      }
      const from = Object.keys(data.challengesFrom ?? {}).sort();
      const signature = from.join(',');
      if (from.length > 0 && !this.challengeSignatures.has(signature)) {
        this.challengeSignatures.add(signature);
        this.deps.journal.append({ type: 'challenge-ignored', count: from.length });
      }
      return;
    }
    if (line.startsWith('|popup|')) {
      this.deps.journal.append({ type: 'popup', state: this._state, text: this.redact(line.slice('|popup|'.length)) });
      if (this._state === 'preparing' || this._state === 'queued' || this._state === 'cancelling') this.fail('server-popup');
    }
  }

  private handleSearch(search: SearchState): void {
    const games = search.games.filter(room => room.startsWith('battle-')).map(room => this.rememberRoom(room));
    const searchingFormat = search.searching.includes(this.config.format);
    switch (this._state) {
      case 'syncing':
        this.sync(search, games);
        return;
      case 'queued':
        if (games.length > 0 && !this.currentRoom) {
          this.adoptGameRoom(games);
          return;
        }
        if (searchingFormat) {
          this.cancelRoomWait?.();
          this.cancelRoomWait = null;
          if (this.queueConfirmed) return;
          this.queueConfirmed = true;
          this.deps.journal.append({ type: 'queue-confirmed', game: this.queuedGame });
        } else if (this.queueConfirmed && !this.cancelRoomWait) {
          // Matchmaking can clear the queue before it announces the room.
          this.cancelRoomWait = this.schedule(() => {
            if (this._state === 'queued') this.fail('search-dropped');
          }, 10000);
        }
        return;
      case 'cancelling':
        if (games.length > 0 && !this.currentRoom) {
          this.adoptGameRoom(games);
          return;
        }
        if (!searchingFormat) {
          this.deps.journal.append({ type: 'cancel-confirmed', game: this.queuedGame });
          this.queuedGame = -1;
          this.releasePolicy();
          this.finish(this.stopReason ?? 'cancelled');
        }
        return;
      default:
        return;
    }
  }

  private adoptGameRoom(games: string[]): void {
    const room = games.find(r => LADDER_ROOM_RE.test(r));
    if (games.length !== 1 || !room) {
      this.fail('unexpected-active-game');
      return;
    }
    this.startBattle(room, this.queuedGame, false);
  }

  private sync(search: SearchState, games: string[]): void {
    this.cancelSyncTimer?.();
    const resume = this.resume!;
    this.deps.journal.append({ type: 'sync', searching: search.searching, games });
    const pending = resume.pending;
    if (games.length > 0) {
      const room = games[0]!;
      if (games.length > 1 || !LADDER_ROOM_RE.test(room)) {
        this.fail('unknown-active-game');
        return;
      }
      if (pending?.phase === 'battle' && pending.room === room) {
        this.startBattle(room, pending.game, true);
        return;
      }
      if (pending?.phase === 'queue' && !resume.rooms.includes(room)) {
        this.startBattle(room, pending.game, true);
        return;
      }
      this.fail('unknown-active-game');
      return;
    }
    if (search.searching.length > 0) {
      if (pending?.phase === 'queue' && search.searching.length === 1 && search.searching[0] === this.config.format) {
        this.deps.journal.append({ type: 'queue-adopted', game: pending.game });
        this.queuedGame = pending.game;
        this.queueConfirmed = true;
        this.ensurePolicy(pending.game);
        this._state = 'queued';
        this.cancelQueueTimer = this.schedule(() => this.requestStop('queue-timeout'), this.config.maxQueueMs);
        return;
      }
      this.fail('unexpected-search');
      return;
    }
    if (pending?.phase === 'battle') {
      this.deps.journal.append({ type: 'abandoned', game: pending.game, room: pending.room, reason: 'result-unknown-after-resume' });
      this.results.unknown++;
    } else if (pending?.phase === 'queue') {
      this.deps.journal.append({ type: 'queue-lapsed', game: pending.game });
    }
    this._state = 'ready';
    this.advance();
  }

  private advance(): void {
    if (this._state !== 'ready') return;
    if (this.stopReason !== null) return this.finish(this.stopReason);
    if (this.anomalyStop) return this.finish('anomaly');
    if (this.gamesStarted >= this.config.games) return this.finish('complete');
    const game = this.gamesStarted;
    this._state = 'preparing';
    this.ensurePolicy(game)
      .then(() => {
        if (this._state === 'preparing') this.queue(game);
      })
      .catch(() => {
        if (!this.isTerminal()) this.fail('policy-unavailable');
      });
  }

  private ensurePolicy(game: number): Promise<CloseablePolicy> {
    if (!this.policyPromise) {
      const promise = this.deps.preparePolicy(game);
      this.policyPromise = promise;
      promise.then(policy => {
        if (this.policyPromise === promise) this.policy = policy;
      }, () => {});
    }
    return this.policyPromise;
  }

  private releasePolicy(): void {
    const promise = this.policyPromise;
    this.policyPromise = null;
    this.policy = null;
    promise?.then(policy => policy.close?.()).catch(() => {});
  }

  private queue(game: number): void {
    this.deps.journal.append({ type: 'queue-intent', game });
    this.queuedGame = game;
    this.queueConfirmed = false;
    this.cancelSent = false;
    this._state = 'queued';
    this.emit('', `|/utm ${this.config.packedTeam}`);
    this.emit('', `|/search ${this.config.format}`);
    this.deps.journal.append({ type: 'queue-sent', game });
    this.cancelQueueTimer = this.schedule(() => this.requestStop('queue-timeout'), this.config.maxQueueMs);
  }

  private cancelSearch(): void {
    if (this.cancelSent) return;
    this.cancelSent = true;
    this.cancelRoomWait?.();
    this.cancelRoomWait = null;
    this.cancelQueueTimer?.();
    this.deps.journal.append({ type: 'cancel-intent', game: this.queuedGame, reason: this.stopReason });
    this._state = 'cancelling';
    this.emit('', '|/cancelsearch');
  }

  private startBattle(room: string, game: number, rejoin: boolean): void {
    this.cancelRoomWait?.();
    this.cancelRoomWait = null;
    this.cancelQueueTimer?.();
    this.currentRoom = room;
    this.gamesStarted = Math.max(this.gamesStarted, game + 1);
    this.battle = {
      game, room, rejoin, tier: null, rated: false, turns: 0, opponent: null,
      oppRatingBefore: null, oppRatingAfter: null,
      leadSpecies: { p1: null, p2: null },
      firstTeraTurn: { p1: null, p2: null },
      timerEvents: 0, outcome: null, rating: null, anomalies: [], buffer: [], actions: [],
    };
    this.deps.journal.append({ type: rejoin ? 'battle-rejoin' : 'battle-start', game, room });
    this._state = 'battling';
    this.resetBattleIdleTimer();
    if (rejoin) this.emit('', `|/join ${room}`);
    else this.emit(room, '/timer on');
    const battle = this.battle;
    if (this.policy && this.policyPromise) {
      this.bot = this.createBot(room, this.policy);
      if (rejoin) this.bot.onReconnect?.();
      return;
    }
    this.ensurePolicy(game)
      .then(policy => {
        if (this.battle !== battle || this._state !== 'battling' && this._state !== 'settling') return;
        this.bot = this.createBot(room, policy);
        if (rejoin) this.bot.onReconnect?.();
        for (const line of battle.buffer.splice(0)) this.bot.onLine(line);
      })
      .catch(err => {
        if (!this.isTerminal()) {
          const detail = err instanceof Error ? this.redact(err.message) : undefined;
          this.fail('policy-unavailable', detail);
        }
      });
  }

  private resetBattleIdleTimer(): void {
    this.cancelBattleIdleTimer?.();
    this.cancelBattleIdleTimer = this.schedule(() => {
      if (this._state === 'battling') this.fail('battle-idle-timeout');
    }, this.config.battleIdleTimeoutMs);
  }

  private createBot(room: string, policy: Policy): LadderBotLike {
    const seed = this.config.seed + (this.battle?.game ?? 0);
    const fallback = this.deps.createFallback?.(seed ^ 0x5eed) ?? createPolicy(LADDER_FALLBACK_POLICY_ID, seed ^ 0x5eed);
    const factory: LadderBotFactory = this.deps.battleBotFactory ??
      ((r, send, team, primary, opts) => new BattleBot(r, send, team, primary, opts));
    return factory(room, text => this.emit(room, text), this.config.team, policy, {
      deadlineMs: this.config.deadlineMs,
      fallback,
      format: this.config.format,
      sendTeam: false,
      onDecisionTrace: this.config.traceDir
        ? trace => appendSanitizedTraceLine(this.config.traceDir!, room, {
            game: this.battle?.game ?? null,
            room,
            ...trace,
          }, this.secrets)
        : undefined,
    });
  }

  private anomaly(reason: string): void {
    const battle = this.battle!;
    if (battle.anomalies.includes(reason)) return;
    battle.anomalies.push(reason);
    this.anomalyStop = true;
    this.deps.journal.append({ type: 'battle-anomaly', game: battle.game, room: battle.room, reason });
  }

  private handleBattleLine(line: string): void {
    const battle = this.battle;
    if (!battle) return;
    if (this._state === 'settling') {
      this.captureRating(line);
      return;
    }
    if (this._state !== 'battling') return;
    this.resetBattleIdleTimer();
    const parts = line.split('|');
    const kind = parts[1] ?? '';
    // Public move trace for offline review. Omit nicknames, chat and requests.
    const side = parts[2]?.match(/^p[12]/)?.[0];
    if (side && ['move', 'switch', 'drag', 'faint', '-terastallize'].includes(kind)) {
      const detail = kind === 'faint' ? '' : (parts[3] ?? '').split(',')[0]!.slice(0, 64);
      battle.actions.push(this.redact([battle.turns, side, kind, detail].join(' ')));
      if ((kind === 'switch' || kind === 'drag') && (side === 'p1' || side === 'p2') && battle.leadSpecies[side] === null && detail) {
        battle.leadSpecies[side] = detail;
      }
      if (kind === '-terastallize' && (side === 'p1' || side === 'p2') && battle.firstTeraTurn[side] === null) {
        battle.firstTeraTurn[side] = battle.turns;
      }
    }
    if (kind === 'player' && parts[3]) {
      const userid = normalizeUserid(parts[3]);
      if (userid && userid !== this.config.userid) {
        battle.opponent = userid;
        const elo = Number(parts[5]);
        if (parts[5] && Number.isFinite(elo) && elo > 0) battle.oppRatingBefore = elo;
      }
    } else if (kind === 'tier') {
      battle.tier = parts.slice(2).join('|');
      if (battle.tier !== LADDER_TIER) this.anomaly('tier');
    } else if (kind === 'rated') {
      battle.rated = true;
    } else if (kind === 'start') {
      if (!battle.rated) this.anomaly('unrated');
    } else if (kind === 'turn') {
      const turn = Number(parts[2]);
      if (Number.isInteger(turn)) battle.turns = Math.max(battle.turns, turn);
    } else if (kind === 'inactive' || kind === 'inactiveoff') {
      if (battle.timerEvents < MAX_TIMER_EVENTS_PER_GAME) {
        battle.timerEvents++;
        this.deps.journal.append({ type: 'timer', game: battle.game, room: battle.room, kind, text: this.redact(parts.slice(2).join('|')) });
      }
    }
    if (this.bot) this.bot.onLine(line);
    else battle.buffer.push(line);
    if (kind === 'win' || kind === 'tie') {
      this.cancelBattleIdleTimer?.();
      this.cancelBattleIdleTimer = null;
      battle.outcome = kind === 'tie' ? 'tie' : normalizeUserid(parts.slice(2).join('|')) === this.config.userid ? 'win' : 'loss';
      this._state = 'settling';
      this.cancelSettleTimer = this.schedule(() => this.finalizeBattle(), this.config.settleMs);
    } else if (kind === 'deinit' || kind === 'noinit') {
      this.cancelBattleIdleTimer?.();
      this.cancelBattleIdleTimer = null;
      this.deps.journal.append({ type: 'abandoned', game: battle.game, room: battle.room, reason: 'room-closed' });
      this.results.unknown++;
      this.anomalyStop = true;
      this.closeBattle(false);
    }
  }

  private captureRating(line: string): void {
    const battle = this.battle;
    if (!battle) return;
    if (!line.startsWith('|raw|')) return;
    const text = cleanRaw(line.slice('|raw|'.length));
    const marker = text.indexOf("'s rating:");
    if (marker <= 0) return;
    const who = normalizeUserid(text.slice(0, marker));
    if (who === this.config.userid) {
      battle.rating = this.redact(text);
    } else if (battle.opponent && who === battle.opponent) {
      const parsed = parseRatingChange(text);
      if (parsed) {
        battle.oppRatingBefore ??= parsed.before;
        battle.oppRatingAfter = parsed.after;
      }
    }
    if (battle.rating !== null && (battle.oppRatingAfter !== null || !battle.opponent)) {
      this.finalizeBattle();
    } else if (battle.rating !== null) {
      queueMicrotask(() => {
        if (this.battle === battle && this._state === 'settling') this.finalizeBattle();
      });
    }
  }

  private finalizeBattle(): void {
    if (this._state !== 'settling' || !this.battle) return;
    this.cancelSettleTimer?.();
    const battle = this.battle;
    const outcome = battle.outcome!;
    this.results[outcome]++;
    this.deps.journal.append({
      type: 'result',
      game: battle.game,
      room: battle.room,
      outcome,
      opponent: battle.opponent,
      oppRatingBefore: battle.oppRatingBefore,
      oppRatingAfter: battle.oppRatingAfter,
      leadSpecies: battle.leadSpecies,
      firstTeraTurn: battle.firstTeraTurn,
      turns: battle.turns,
      actions: battle.actions,
      rated: battle.rated,
      tier: battle.tier,
      rating: battle.rating,
      rejoin: battle.rejoin,
      anomalies: battle.anomalies,
      policyVersion: this.policy?.version ?? null,
      stats: this.bot?.stats ?? null,
    });
    this.closeBattle(true);
  }

  private closeBattle(leave: boolean): void {
    this.cancelBattleIdleTimer?.();
    this.cancelBattleIdleTimer = null;
    const room = this.currentRoom;
    if (leave && room) {
      try {
        this.emit(room, '/leave');
      } catch {
        // Leaving is courtesy; the result is already journaled.
      }
    }
    if (room) this.finishedRooms.add(room);
    this.currentRoom = null;
    this.battle = null;
    this.bot = null;
    this.queuedGame = -1;
    this.releasePolicy();
    this._state = 'ready';
    this.advance();
  }

  private finish(reason: string): void {
    this.deps.journal.append({ type: 'stop', reason, gamesStarted: this.gamesStarted, results: { ...this.results } });
    this.terminate('done', reason);
  }

  private fail(reason: string, detail?: string): void {
    if (this.isTerminal()) return;
    if ((this._state === 'queued' || this._state === 'preparing') && !this.cancelSent && this.queuedGame >= 0) {
      this.cancelSent = true;
      try {
        this.emit('', '|/cancelsearch');
      } catch {
        // Best effort while failing closed.
      }
    }
    try {
      this.bot?.onDisconnect?.();
    } catch {
      // Best effort.
    }
    this.deps.journal.append({
      type: 'failed',
      reason,
      ...(detail ? { detail } : {}),
      state: this._state,
      game: this.battle?.game,
      room: this.currentRoom ?? undefined,
    });
    this.terminate('failed', reason);
  }

  private terminate(state: 'done' | 'failed', reason: string): void {
    this.cancelRoomWait?.();
    this.cancelRoomWait = null;
    this.cancelQueueTimer?.();
    this.cancelSyncTimer?.();
    this.cancelSettleTimer?.();
    this.cancelBattleIdleTimer?.();
    this.cancelBattleIdleTimer = null;
    this.releasePolicy();
    this._state = state;
    this.resolveDone({ state, reason, gamesStarted: this.gamesStarted, results: { ...this.results } });
  }
}
