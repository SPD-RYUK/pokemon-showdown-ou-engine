import Showdown from 'pokemon-showdown';
import { enumerateActions, requestType } from '../engine/actions.js';
import { PlayerView } from '../engine/state.js';
import type { ChoiceRequest, LegalAction, PlayerId, Policy } from '../engine/types.js';
import type { Team } from '../engine/validate.js';
import { createPolicy } from '../policies/index.js';

const { Teams } = Showdown;

export interface BattleBotStats {
  decisions: number;
  fallbacks: number;
  missedDeadline: number;
  rejected: number;
  waits: number;
  stale: number;
}

export interface BattleBotOptions {
  deadlineMs?: number;
  fallback?: Policy;
  format?: string;
  /** Send /utm at team preview. Off when the team was already set at challenge time. */
  sendTeam?: boolean;
}

/**
 * Drives one side of a live Showdown battle room through the same Policy
 * interface used offline: private request -> Observation -> choose() -> /choose.
 *
 * Handles stale requests (same rqid), rejected choices (retry without the
 * rejected action) and a deadline-triggered local fallback.
 */
export class BattleBot {
  readonly stats: BattleBotStats = {
    decisions: 0,
    fallbacks: 0,
    missedDeadline: 0,
    rejected: 0,
    waits: 0,
    stale: 0,
  };
  view: PlayerView | null = null;

  private readonly deadlineMs: number;
  private readonly fallback: Policy;
  private readonly format: string;
  private readonly sendTeam: boolean;
  private teamSent = false;
  private lastRqid = -1;
  private pending: { rqid: number; request: ChoiceRequest; legal: LegalAction[]; action: LegalAction } | null = null;
  private buffer: string[] = [];

  constructor(
    private readonly room: string,
    private readonly send: (text: string) => void,
    private readonly team: Team,
    private readonly policy: Policy,
    options: BattleBotOptions = {},
  ) {
    this.deadlineMs = options.deadlineMs ?? 5000;
    this.fallback = options.fallback ?? createPolicy('random-legal', 0x5eed);
    this.format = options.format ?? 'gen9ou';
    this.sendTeam = options.sendTeam ?? false;
  }

  /** Feed one battle-room protocol line. */
  onLine(line: string): void {
    if (line.startsWith('|request|')) {
      this.handleRequest(JSON.parse(line.slice(9)) as ChoiceRequest);
      return;
    }
    if (line.startsWith('|error|')) {
      this.handleError(line.slice(7));
      return;
    }
    if (this.view) this.view.apply(line);
    else this.buffer.push(line);
  }

  /** After a reconnect the room log is replayed; rebuild state but never re-answer old requests. */
  onReconnect(): void {
    this.pending = null;
    this.view = null;
    this.buffer = [];
  }

  private ensureView(player: PlayerId): void {
    if (this.view) return;
    this.view = new PlayerView(player);
    for (const line of this.buffer) this.view.apply(line);
    this.buffer = [];
  }

  private handleRequest(request: ChoiceRequest): void {
    const player = (request.side?.id ?? 'p1') as PlayerId;
    this.ensureView(player);

    if (request.wait) {
      this.stats.waits++;
      return;
    }
    const rqid = request.rqid ?? -1;
    if (rqid >= 0 && rqid <= this.lastRqid) {
      this.stats.stale++;
      return;
    }
    if (this.pending && this.pending.rqid === rqid) {
      this.stats.stale++;
      return;
    }
    if (this.sendTeam && requestType(request) === 'team' && !this.teamSent) {
      this.send(`|/utm ${Teams.pack(this.team)}`);
      this.teamSent = true;
    }
    this.decide(request, enumerateActions(request), rqid);
  }

  private decide(request: ChoiceRequest, legal: LegalAction[], rqid: number): void {
    if (!this.view) throw new Error('BattleBot has no view');
    const observation = this.view.observe({
      battleId: this.room,
      format: this.format,
      request,
      requestType: requestType(request),
    });

    const started = performance.now();
    const chosenResult = this.policy.choose(observation, legal);
    let action: LegalAction;
    if (chosenResult instanceof Promise) {
      // Async policies (e.g. PPLX) cannot block this synchronous adapter:
      // discard the late result and submit the local fallback now. Deadline
      // enforcement for async work belongs to the live-adapter repair (task 5).
      void chosenResult.catch(() => {});
      this.stats.missedDeadline++;
      this.stats.fallbacks++;
      action = this.syncFallback(observation, legal);
    } else {
      const elapsed = performance.now() - started;
      action = legal.find(candidate => candidate.id === chosenResult.id) ?? legal[0]!;
      if (!legal.some(candidate => candidate.id === chosenResult.id)) this.stats.rejected++;
      if (elapsed > this.deadlineMs) {
        this.stats.missedDeadline++;
        this.stats.fallbacks++;
        action = this.syncFallback(observation, legal);
      }
    }

    this.pending = { rqid, request, legal, action };
    this.lastRqid = Math.max(this.lastRqid, rqid);
    this.send(action.choice);
    this.stats.decisions++;
  }

  private syncFallback(observation: import('../engine/types.js').Observation, legal: LegalAction[]): LegalAction {
    const result = this.fallback.choose(observation, legal);
    if (result instanceof Promise) {
      void result.catch(() => {});
      return legal[0]!;
    }
    return legal.find(candidate => candidate.id === result.id) ?? result;
  }

  private handleError(message: string): void {
    this.stats.rejected++;
    const pending = this.pending;
    if (!pending) return;
    this.pending = null;
    const remaining = pending.legal.filter(action => action.id !== pending.action.id);
    if (remaining.length === 0) {
      void message;
      return;
    }
    this.decide(pending.request, remaining, pending.rqid);
  }
}
