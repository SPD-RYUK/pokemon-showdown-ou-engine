import Showdown from 'pokemon-showdown';
import type { Policy } from '../engine/types.js';
import type { Team } from '../engine/validate.js';
import { BattleBot, type BattleBotStats } from './battle-bot.js';
import { normalizeUserid } from './public-login.js';
import { createPolicy } from '../policies/index.js';

const { Teams } = Showdown;

export const PUBLIC_CHALLENGE_FORMAT = 'gen9ou';
export const PUBLIC_CHALLENGE_POLICY_ID = 'simulator-search';
export const PUBLIC_CHALLENGE_TEAM_ID = 'balance';
export const PUBLIC_CHALLENGE_FALLBACK_POLICY_ID = 'positional-heuristic';

export interface PublicChallengeConfig {
  username: string;
  opponent: string;
  /** Must normalize to exactly [opponent] — one explicit allowlisted user. */
  allowlist: readonly string[];
  team: Team;
  packedTeam?: string;
  format?: string;
  policyId?: string;
  teamId?: string;
  /** Default true: start() only plans and sends nothing. */
  dryRun?: boolean;
  /** Must be true for a live challenge; default false. */
  enabled?: boolean;
  deadlineMs?: number;
  seed?: number;
}

export interface NormalizedPublicChallengeConfig {
  username: string;
  opponent: string;
  opponentUserid: string;
  allowlistUserids: string[];
  team: Team;
  packedTeam: string;
  format: string;
  policyId: string;
  teamId: string;
  dryRun: boolean;
  enabled: boolean;
  deadlineMs: number;
  seed: number;
}

export interface BattleBotLike {
  onLine(line: string): void;
  onDisconnect?: () => void;
  stats?: BattleBotStats;
}

/** A policy that can be shut down, e.g. a persistent worker-policy handle. */
export type CloseablePolicy = Policy & { close?: () => Promise<void> | void };

export type BattleBotFactory = (
  room: string,
  send: (text: string) => void,
  team: Team,
  policy: Policy,
  options: {
    deadlineMs: number;
    fallback: Policy;
    format: string;
    sendTeam: boolean;
  },
) => BattleBotLike;

export interface PublicChallengeDeps {
  send: (room: string, text: string) => void;
  createPolicy?: (id: string, seed: number) => Policy;
  battleBotFactory?: BattleBotFactory;
  /**
   * Pre-created primary policy (in live mode: the persistent worker-policy
   * for simulator-search, created before connecting so its synchronous
   * search never blocks the socket thread). Its id must be the pinned
   * policy id. When supplied, createPolicy is used only for the fallback.
   */
  primaryPolicy?: CloseablePolicy;
  /** When true, close() terminates the primary policy exactly once. */
  ownsPrimaryPolicy?: boolean;
}

export type PublicChallengeState = 'idle' | 'planned' | 'challenged' | 'battling' | 'ended' | 'failed' | 'cancelled';

export interface ChallengePlanStep {
  room: string;
  text: string;
}

function assertPlainUsername(value: string, label: string): string {
  const trimmed = value.trim();
  if (!trimmed || /[\s|,]/.test(trimmed) || normalizeUserid(trimmed).length === 0) {
    throw new Error(`Invalid ${label} for public challenge`);
  }
  return trimmed;
}

/**
 * Fail-closed validation. Runs before any traffic: exactly one allowlisted
 * opponent (never the bot itself), unrated gen9ou only, the pinned
 * simulator-search policy and balance team only.
 */
export function validatePublicChallengeConfig(config: PublicChallengeConfig): NormalizedPublicChallengeConfig {
  const format = config.format ?? PUBLIC_CHALLENGE_FORMAT;
  if (format !== PUBLIC_CHALLENGE_FORMAT) {
    throw new Error(`Public friendly challenge format must be ${PUBLIC_CHALLENGE_FORMAT} (unrated, no ladder)`);
  }
  const policyId = config.policyId ?? PUBLIC_CHALLENGE_POLICY_ID;
  if (policyId !== PUBLIC_CHALLENGE_POLICY_ID) {
    throw new Error(`Public challenge policy must be ${PUBLIC_CHALLENGE_POLICY_ID}`);
  }
  const teamId = config.teamId ?? PUBLIC_CHALLENGE_TEAM_ID;
  if (teamId !== PUBLIC_CHALLENGE_TEAM_ID) {
    throw new Error(`Public challenge team must be ${PUBLIC_CHALLENGE_TEAM_ID}`);
  }
  const username = assertPlainUsername(config.username, 'username');
  const opponent = assertPlainUsername(config.opponent, 'opponent');
  const opponentUserid = normalizeUserid(opponent);
  if (opponentUserid === normalizeUserid(username)) {
    throw new Error('Public challenge opponent must not be the bot itself');
  }
  const allowlistUserids = [...new Set(config.allowlist.map(name => normalizeUserid(assertPlainUsername(name, 'allowlist entry'))))];
  if (allowlistUserids.length !== 1 || allowlistUserids[0] !== opponentUserid) {
    throw new Error('Public challenge allowlist must contain exactly the single opponent');
  }
  if (!config.team || config.team.length === 0) throw new Error('Public challenge requires a validated team');
  const packedTeam = config.packedTeam ?? Teams.pack(config.team);
  if (!packedTeam) throw new Error('Public challenge requires a packed team');
  if (config.packedTeam !== undefined && config.packedTeam !== Teams.pack(config.team)) {
    throw new Error('Public challenge packed team must match the validated team');
  }
  const deadlineMs = config.deadlineMs ?? 10000;
  if (!Number.isFinite(deadlineMs) || deadlineMs <= 0) throw new Error('Invalid challenge deadline');
  return {
    username,
    opponent,
    opponentUserid,
    allowlistUserids,
    team: config.team,
    packedTeam,
    format,
    policyId,
    teamId,
    dryRun: config.dryRun ?? true,
    enabled: config.enabled ?? false,
    deadlineMs,
    seed: config.seed ?? 1,
  };
}

export function buildChallengePlan(config: PublicChallengeConfig): ChallengePlanStep[] {
  const normalized = validatePublicChallengeConfig(config);
  return [
    { room: '', text: `|/utm ${normalized.packedTeam}` },
    { room: '', text: `|/challenge ${normalized.opponent}, ${normalized.format}` },
  ];
}

/**
 * Explicit, single, allowlisted unrated friendly challenge controller.
 *
 * Dry-run by default: `start()` records a plan and sends nothing. Live mode
 * requires `enabled: true` in addition to `dryRun: false`, sends
 * `/utm` + one `/challenge <opponent>, gen9ou`, and can never send a second
 * challenge, accept an inbound challenge, or start a ladder search. The
 * battle itself is piloted by simulator-search through the existing
 * BattleBot, with a fast positional fallback inside its deadline. In live
 * mode the caller injects a pre-created persistent worker policy as the
 * primary (see primaryPolicy) so the synchronous search runs off the
 * socket thread and the BattleBot deadline race can fall back on time;
 * close() then terminates that worker exactly once.
 */
export class PublicChallengeController {
  readonly config: NormalizedPublicChallengeConfig;
  private _state: PublicChallengeState = 'idle';
  private _challengeCount = 0;
  private _roomId: string | null = null;
  private _result: string | null = null;
  private bot: BattleBotLike | null = null;
  private cancelSent = false;
  private primaryInstance: CloseablePolicy | null = null;
  private closePromise: Promise<void> | null = null;

  constructor(
    config: PublicChallengeConfig,
    private readonly deps: PublicChallengeDeps,
  ) {
    this.config = validatePublicChallengeConfig(config);
    if (deps.primaryPolicy && deps.primaryPolicy.id !== this.config.policyId) {
      throw new Error(`Injected primary policy must be ${this.config.policyId} for the public friendly challenge`);
    }
  }

  get state(): PublicChallengeState {
    return this._state;
  }

  get challengeCount(): number {
    return this._challengeCount;
  }

  get roomId(): string | null {
    return this._roomId;
  }

  get result(): string | null {
    return this._result;
  }

  get battleStats(): BattleBotStats | null {
    return this.bot?.stats ?? null;
  }

  plan(): ChallengePlanStep[] {
    return [
      { room: '', text: `|/utm ${this.config.packedTeam}` },
      { room: '', text: `|/challenge ${this.config.opponent}, ${this.config.format}` },
    ];
  }

  start(): { sent: boolean; dryRun: boolean; actions: ChallengePlanStep[] } {
    if (this._state !== 'idle') {
      throw new Error('Public challenge already started: single challenge only');
    }
    const actions = this.plan();
    if (this.config.dryRun) {
      this._state = 'planned';
      return { sent: false, dryRun: true, actions };
    }
    if (!this.config.enabled) {
      throw new Error('Live public challenge requires enabled=true (explicit opt-in); refusing to send');
    }
    for (const step of actions) this.assertFriendlyOnly(step.text);
    for (const step of actions) this.deps.send(step.room, step.text);
    this._challengeCount = 1;
    this._state = 'challenged';
    return { sent: true, dryRun: false, actions };
  }

  /** Cancel a pending challenge exactly once. No-op before start is sent or in battle. */
  cancel(): boolean {
    if (this._state === 'planned' || this._state === 'idle') {
      this._state = 'cancelled';
      return false;
    }
    if (this._state !== 'challenged' || this.cancelSent) return false;
    this.cancelSent = true;
    this.deps.send('', `|/cancelchallenge ${this.config.opponent}`);
    this._state = 'cancelled';
    return true;
  }

  /**
   * Connection dropped: cancel any in-flight decision inside the battle
   * bot (nothing further is submitted) and fail closed. Terminal states
   * are preserved. Returns true when this transitioned the challenge.
   */
  handleDisconnect(): boolean {
    try {
      this.bot?.onDisconnect?.();
    } catch {
      // A failing bot cancel must not resurrect the challenge below.
    }
    if (this._state === 'challenged' || this._state === 'battling') {
      this._state = 'failed';
      return true;
    }
    return false;
  }

  /**
   * Clean shutdown, idempotent: cancels in-flight bot work and, when this
   * controller owns the primary policy (live worker mode), terminates it
   * exactly once — even if no battle was ever started. An ended battle
   * keeps its `ended` state; other non-terminal states fail closed
   * (idle/planned become cancelled). Shutdown errors are swallowed so a
   * failing terminate cannot mask the caller's outcome.
   */
  close(): Promise<void> {
    if (this.closePromise) return this.closePromise;
    this.closePromise = (async () => {
      try {
        this.bot?.onDisconnect?.();
      } catch {
        // Best-effort bot cancel during shutdown.
      }
      if (this._state === 'challenged' || this._state === 'battling') {
        this._state = 'failed';
      } else if (this._state === 'idle' || this._state === 'planned') {
        this._state = 'cancelled';
      }
      if (this.deps.ownsPrimaryPolicy) {
        const owned = this.primaryInstance ?? this.deps.primaryPolicy ?? null;
        try {
          await owned?.close?.();
        } catch {
          // Worker termination is best-effort; the handle is closed regardless.
        }
      }
    })();
    return this.closePromise;
  }

  handleLine(room: string, line: string): void {
    if (this._state === 'ended' || this._state === 'failed' || this._state === 'cancelled') return;
    if (room === '') {
      this.handleGlobalLine(line);
      return;
    }
    if (!room.startsWith('battle-')) return;
    if (this._state !== 'challenged' && this._state !== 'battling') return;
    if (!this.bot) {
      this._roomId = room;
      this.bot = this.createBot(room);
      this._state = 'battling';
    } else if (this._roomId !== room) {
      this._state = 'failed';
      return;
    }
    this.bot.onLine(line);
    if (line.startsWith('|win|') || line.startsWith('|tie')) {
      this._result = line;
      this._state = 'ended';
    }
  }

  private handleGlobalLine(line: string): void {
    if (line.startsWith('|updatechallenges|')) {
      let data: { challengeTo?: { to?: string; format?: string } | null };
      try {
        data = JSON.parse(line.slice('|updatechallenges|'.length)) as typeof data;
      } catch {
        return;
      }
      const to = data.challengeTo;
      if (to && (normalizeUserid(to.to ?? '') !== this.config.opponentUserid || to.format !== this.config.format)) {
        // Unexpected target/format: fail closed locally. Never accept or
        // redirect a challenge, and never send another one.
        if (this._state === 'challenged') this._state = 'failed';
      }
      // Inbound challenges (challengesFrom) are deliberately never accepted.
      return;
    }
    if (line.startsWith('|popup|') && this._state === 'challenged') {
      this._state = 'failed';
    }
  }

  private createBot(room: string): BattleBotLike {
    const createPolicy = this.deps.createPolicy ?? ((id: string, seed: number) => createPolicyDefault(id, seed));
    const injected = this.deps.primaryPolicy ?? null;
    const policy: CloseablePolicy = injected ?? createPolicy(this.config.policyId, this.config.seed);
    this.primaryInstance = policy;
    const fallback = createPolicy(PUBLIC_CHALLENGE_FALLBACK_POLICY_ID, this.config.seed ^ 0x5eed);
    const factory: BattleBotFactory = this.deps.battleBotFactory ??
      ((r, send, team, primary, opts) => new BattleBot(r, send, team, primary, opts));
    return factory(
      room,
      text => this.deps.send(room, text),
      this.config.team,
      policy,
      {
        deadlineMs: this.config.deadlineMs,
        fallback,
        format: this.config.format,
        sendTeam: false,
      },
    );
  }

  private assertFriendlyOnly(text: string): void {
    if (/\/(search|ladder)\b|rated/i.test(text)) {
      throw new Error('Refusing to send a ladder/rated command from the public friendly controller');
    }
  }
}

function createPolicyDefault(id: string, seed: number): Policy {
  return createPolicy(id, seed);
}
