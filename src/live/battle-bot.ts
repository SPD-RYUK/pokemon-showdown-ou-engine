import { isDeepStrictEqual } from 'node:util';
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
  cancelled: number;
}

export interface DecisionTraceRecord {
  at: string;
  turn: number;
  rqid: number;
  requestType: string;
  visiblePrefix: string[];
  request: Record<string, unknown>;
  legalActions: LegalAction[];
  chosenId: string;
  chosenChoice: string;
  isFallback: boolean;
  timedOut: boolean;
  latencyMs: number;
  rootStats?: Record<string, unknown>;
}

const PUBLIC_TRACE_LINE_KINDS = new Set([
  'poke', 'start', 'turn', 'switch', 'drag', 'replace', 'move', 'cant', 'faint',
  '-damage', '-heal', '-status', '-curestatus', '-boost', '-unboost', '-setboost',
  '-weather', '-fieldstart', '-fieldend', '-sidestart', '-sideend', '-item', '-enditem',
  '-ability', '-terastallize', '-activate', '-start', '-end', '-singleturn', '-transform',
  '-formechange', '-detailschange', 'detailschange', '-crit', '-supereffective', '-resisted',
  '-immune', '-miss', '-fail', '-sethp', '-swapboost', '-clearallboost', '-clearboost',
  '-clearpositiveboost', '-copyboost', '-invertboost', '-swapsideconditions',
]);

function isSafePublicTraceLine(line: string): boolean {
  if (!line.startsWith('|')) return false;
  const kind = line.split('|')[1] ?? '';
  return PUBLIC_TRACE_LINE_KINDS.has(kind);
}

function sanitizeTraceRequest(request: ChoiceRequest): Record<string, unknown> {
  const out: Record<string, unknown> = {
    rqid: request.rqid ?? -1,
    requestType: requestType(request),
  };
  if (request.active) {
    out.active = request.active.map(slot => ({
      trapped: slot.trapped ?? false,
      maybeTrapped: slot.maybeTrapped ?? false,
      canTerastallize: slot.canTerastallize ?? null,
      moves: (slot.moves ?? []).map(m => ({
        id: m.id,
        move: m.move,
        pp: m.pp,
        maxpp: m.maxpp,
        disabled: m.disabled ?? false,
      })),
    }));
  }
  if (request.forceSwitch) out.forceSwitch = request.forceSwitch;
  if (request.teamPreview) out.teamPreview = request.teamPreview;
  if (request.side) {
    out.side = {
      id: request.side.id,
      pokemon: request.side.pokemon.map(p => ({
        species: (p.details ?? '').split(',')[0]!.trim(),
        condition: p.condition,
        active: p.active,
        stats: p.stats,
        moves: p.moves,
        baseAbility: p.baseAbility,
        item: p.item,
        teraType: p.teraType ?? null,
        terastallized: p.terastallized ?? null,
      })),
    };
  }
  return out;
}

function extractPolicyRootStats(policy: Policy): Record<string, unknown> | undefined {
  const anyPolicy = policy as Policy & {
    lastVisitDistribution?: Record<string, number>;
    lastRootQ?: Record<string, number>;
    lastBeliefTopSets?: Record<string, unknown>;
    lastSource?: string | null;
  };
  const stats: Record<string, unknown> = {};
  if (anyPolicy.lastSource !== undefined && anyPolicy.lastSource !== null) {
    stats.source = anyPolicy.lastSource;
  }
  if (anyPolicy.lastVisitDistribution && Object.keys(anyPolicy.lastVisitDistribution).length > 0) {
    stats.visitDistribution = anyPolicy.lastVisitDistribution;
  }
  if (anyPolicy.lastRootQ && Object.keys(anyPolicy.lastRootQ).length > 0) {
    stats.rootQ = anyPolicy.lastRootQ;
  }
  if (anyPolicy.lastBeliefTopSets && Object.keys(anyPolicy.lastBeliefTopSets).length > 0) {
    stats.beliefTopSets = anyPolicy.lastBeliefTopSets;
  }
  return Object.keys(stats).length > 0 ? stats : undefined;
}

export interface BattleBotOptions {
  deadlineMs?: number;
  /** Time reserved after the policy budget for fallback + transmission. */
  transmissionReserveMs?: number;
  fallback?: Policy;
  format?: string;
  /** Send /utm at team preview. Off when the team was already set at challenge time. */
  sendTeam?: boolean;
  now?: () => number;
  /** Opt-in callback receiving sanitized per-decision traces (no chat, auth, or nicknames). */
  onDecisionTrace?: (trace: DecisionTraceRecord) => void;
}

interface PendingDecision {
  rqid: number;
  request: ChoiceRequest;
  legal: LegalAction[];
  action: LegalAction | null;
  turn: number;
  state: 'inflight' | 'sent';
  rejectedIds: Set<string>;
}

const TIMEOUT = Symbol('battlebot-deadline');

/**
 * Drives one side of a live Showdown battle room through the same Policy
 * interface used offline: private request -> Observation -> choose() -> /choose.
 *
 * One absolute deadline runs from request entry (before observation building
 * or legal enumeration) to submission, minus a transmission reserve. Async
 * policies race against the remaining budget and receive an AbortSignal;
 * late or superseded work is cancelled and discarded, and exactly one
 * validated legal action (policy or local fallback) is submitted per
 * decision. On reconnect the replayed request is deferred to the end of its
 * synchronous frame: a same-frame `|sentchoice|` acknowledges it (no
 * resend), its absence means it is still outstanding (resubmit once), and
 * older rqids are discarded.
 */
export class BattleBot {
  readonly stats: BattleBotStats = {
    decisions: 0,
    fallbacks: 0,
    missedDeadline: 0,
    rejected: 0,
    waits: 0,
    stale: 0,
    cancelled: 0,
  };
  view: PlayerView | null = null;

  private readonly deadlineMs: number;
  private readonly transmissionReserveMs: number;
  private readonly fallback: Policy;
  private readonly format: string;
  private readonly sendTeam: boolean;
  private readonly now: () => number;
  private readonly onDecisionTrace?: (trace: DecisionTraceRecord) => void;
  private readonly visiblePrefix: string[] = [];
  private teamSent = false;
  private lastRqid = -1;
  private pending: PendingDecision | null = null;
  private buffer: string[] = [];
  private decisionSeq = 0;
  private inFlight: { token: number; controller: AbortController } | null = null;
  private replaying = false;
  private frameAckChoice: string | null = null;
  private deferred: { request: ChoiceRequest; entry: number; rejectedIds: Set<string> } | null = null;
  private deferredScheduled = false;
  private awaitingCorrection = false;
  private ended = false;

  constructor(
    private readonly room: string,
    private readonly send: (text: string) => void,
    private readonly team: Team,
    private readonly policy: Policy,
    options: BattleBotOptions = {},
  ) {
    this.deadlineMs = options.deadlineMs ?? 5000;
    this.transmissionReserveMs = options.transmissionReserveMs ?? 25;
    this.fallback = options.fallback ?? createPolicy('random-legal', 0x5eed);
    this.format = options.format ?? 'gen9ou';
    this.sendTeam = options.sendTeam ?? false;
    this.now = options.now ?? (() => performance.now());
    this.onDecisionTrace = options.onDecisionTrace;
  }

  /** Feed one battle-room protocol line. */
  onLine(line: string): void {
    if (line.startsWith('|request|')) {
      this.handleRequest(JSON.parse(line.slice(9)) as ChoiceRequest | null);
      return;
    }
    if (line.startsWith('|error|')) {
      this.handleError(line.slice(7));
      return;
    }
    if (line.startsWith('|sentchoice|')) {
      // Pinned server sends `|sentchoice|<choice>` (no slot) right after the
      // request in the same frame when that choice was already submitted.
      if (this.replaying && this.frameAckChoice === null) {
        this.frameAckChoice = line.split('|').slice(2).join('|');
      }
    }
    if (line.startsWith('|win|') || line.startsWith('|tie|') || line === '|tie') {
      this.ended = true;
      this.cancelInFlight();
      this.pending = null;
      this.deferred = null;
      this.awaitingCorrection = false;
    }
    if (this.onDecisionTrace && isSafePublicTraceLine(line)) {
      this.visiblePrefix.push(line);
      if (this.visiblePrefix.length > 250) this.visiblePrefix.shift();
    }
    if (this.view) this.view.apply(line);
    else this.buffer.push(line);
  }

  /** After a reconnect the room log is replayed; rebuild state but never re-answer old requests. */
  onReconnect(): void {
    this.cancelInFlight();
    this.pending = null;
    this.view = null;
    this.buffer = [];
    this.visiblePrefix.length = 0;
    this.awaitingCorrection = false;
    this.ended = false;
    this.deferred = null;
    this.frameAckChoice = null;
    this.replaying = true;
  }

  /** Connection dropped: cancel in-flight policy work; nothing is submitted. */
  onDisconnect(): void {
    this.cancelInFlight();
    this.pending = null;
    this.awaitingCorrection = false;
    this.replaying = false;
    this.deferred = null;
    this.frameAckChoice = null;
  }

  private cancelInFlight(): void {
    if (!this.inFlight) return;
    this.inFlight.controller.abort();
    this.stats.cancelled++;
    this.inFlight = null;
    this.decisionSeq++;
  }

  private ensureView(player: PlayerId): void {
    if (this.view) return;
    this.view = new PlayerView(player);
    for (const line of this.buffer) this.view.apply(line);
    this.buffer = [];
  }

  private handleRequest(request: ChoiceRequest | null): void {
    const entry = this.now();
    if (this.ended) return;
    const rqid = request?.rqid ?? -1;
    if (rqid >= 0 && rqid < Math.max(this.lastRqid, this.pending?.rqid ?? -1, this.deferred?.request.rqid ?? -1)) {
      this.stats.stale++;
      return;
    }
    if (!request || request.wait) {
      this.stats.waits++;
      this.cancelInFlight();
      this.deferred = null;
      this.pending = null;
      this.frameAckChoice = null;
      this.awaitingCorrection = false;
      return;
    }
    const player = request.side?.id ?? 'p1';
    this.ensureView(player as PlayerId);

    const isCorrection =
      this.awaitingCorrection && this.pending !== null && !isDeepStrictEqual(this.pending.request, request);
    const rejectedCarry = isCorrection ? new Set(this.pending!.rejectedIds) : new Set<string>();

    if (this.replaying && !isCorrection) {
      // Defer to the end of this synchronous frame (microtask): a same-frame
      // |sentchoice| after the request acknowledges it; its absence means
      // the choice is still outstanding and must be submitted once.
      this.deferred = { request, entry, rejectedIds: rejectedCarry };
      if (!this.deferredScheduled) {
        this.deferredScheduled = true;
        queueMicrotask(() => this.flushDeferred());
      }
      return;
    }
    this.replaying = false;
    this.frameAckChoice = null;

    if (rqid >= 0) {
      if (
        !isCorrection &&
        (rqid <= this.lastRqid || (this.pending?.rqid === rqid && this.pending.state === 'inflight'))
      ) {
        this.stats.stale++;
        return;
      }
    } else if (
      this.pending &&
      this.pending.rqid === -1 &&
      this.pending.turn === this.view!.turn &&
      isDeepStrictEqual(this.pending.request, request)
    ) {
      // Identical unnumbered request redelivered at the same decision
      // boundary: a duplicate, not a new decision. Distinct requests
      // (different contents, e.g. a forced switch in the same turn) and
      // identical requests on a later turn are answered normally.
      this.stats.stale++;
      return;
    }

    this.awaitingCorrection = false;
    this.cancelInFlight();

    if (this.sendTeam && requestType(request) === 'team' && !this.teamSent) {
      this.send(`/utm ${Teams.pack(this.team)}`);
      this.teamSent = true;
    }
    const legal = enumerateActions(request).filter(action => !rejectedCarry.has(action.id));
    void this.startDecision(request, legal, rqid, rejectedCarry, entry).catch(() => {});
  }

  private flushDeferred(): void {
    this.deferredScheduled = false;
    const deferred = this.deferred;
    this.deferred = null;
    this.replaying = false;
    if (!deferred || this.ended) {
      this.frameAckChoice = null;
      return;
    }
    const { request, entry, rejectedIds } = deferred;
    const rqid = request.rqid ?? -1;

    if (rqid >= 0 && rqid < this.lastRqid) {
      this.stats.stale++;
      this.frameAckChoice = null;
      return;
    }
    if (this.frameAckChoice !== null) {
      // Acknowledged in the same frame: reconstruct the sent pending
      // decision and suppress any resend.
      const legal = enumerateActions(request);
      const action = legal.find(candidate => candidate.choice === this.frameAckChoice) ?? null;
      this.pending = {
        rqid,
        request,
        legal,
        action,
        turn: this.view?.turn ?? 0,
        state: 'sent',
        rejectedIds,
      };
      if (rqid >= 0) this.lastRqid = Math.max(this.lastRqid, rqid);
      this.frameAckChoice = null;
      this.stats.stale++;
      return;
    }
    this.frameAckChoice = null;
    this.cancelInFlight();
    if (this.sendTeam && requestType(request) === 'team' && !this.teamSent) {
      this.send(`/utm ${Teams.pack(this.team)}`);
      this.teamSent = true;
    }
    const legal = enumerateActions(request).filter(action => !rejectedIds.has(action.id));
    void this.startDecision(request, legal, rqid, rejectedIds, entry).catch(() => {});
  }

  private async startDecision(
    request: ChoiceRequest,
    legal: LegalAction[],
    rqid: number,
    rejectedIds: Set<string>,
    entry: number,
  ): Promise<void> {
    if (!this.view || legal.length === 0) return;
    const token = ++this.decisionSeq;
    const controller = new AbortController();
    this.inFlight = { token, controller };
    const pending: PendingDecision = {
      rqid,
      request,
      legal,
      action: null,
      turn: this.view.turn,
      state: 'inflight',
      rejectedIds,
    };
    this.pending = pending;

    const observation = this.view.observe({
      battleId: this.room,
      format: this.format,
      request,
      requestType: requestType(request),
    });

    const budgetEnd = entry + this.deadlineMs - this.transmissionReserveMs;
    let timedOut = false;
    let failed = false;
    let result: LegalAction | null = null;

    try {
      if (this.now() > budgetEnd) {
        timedOut = true;
      } else {
        const maybe = this.policy.choose(observation, legal, { signal: controller.signal });
        if (maybe instanceof Promise) {
          const remaining = budgetEnd - this.now();
          if (remaining <= 0) {
            timedOut = true;
            void maybe.catch(() => {});
          } else {
            let timer: NodeJS.Timeout | undefined;
            const timeout = new Promise<never>((_, reject) => {
              timer = setTimeout(() => reject(TIMEOUT), remaining);
            });
            try {
              result = await Promise.race([maybe, timeout]);
            } catch (error) {
              void maybe.catch(() => {});
              if (error === TIMEOUT) timedOut = true;
              else failed = true;
            } finally {
              if (timer) clearTimeout(timer);
            }
          }
          if (!timedOut && this.now() > budgetEnd) timedOut = true;
        } else {
          result = maybe;
          if (this.now() > budgetEnd) timedOut = true;
        }
      }
    } catch {
      failed = true;
    }

    // Superseded, disconnected, or reconnected while awaiting: discard.
    if (token !== this.decisionSeq || this.inFlight?.token !== token) return;
    if (timedOut || failed) controller.abort();

    const usable =
      result && !timedOut && !failed && legal.some(candidate => candidate.id === result.id) && !rejectedIds.has(result.id);
    let action: LegalAction;
    let isFallback = false;
    if (usable && result) {
      action = legal.find(candidate => candidate.id === result.id)!;
    } else {
      if (timedOut) this.stats.missedDeadline++;
      isFallback = true;
      action = this.syncFallback(observation, legal);
    }

    if (this.onDecisionTrace) {
      try {
        this.onDecisionTrace({
          at: new Date().toISOString(),
          turn: pending.turn,
          rqid: pending.rqid,
          requestType: requestType(pending.request),
          visiblePrefix: [...this.visiblePrefix],
          request: sanitizeTraceRequest(pending.request),
          legalActions: pending.legal,
          chosenId: action.id,
          chosenChoice: action.choice,
          isFallback,
          timedOut,
          latencyMs: +(this.now() - entry).toFixed(2),
          rootStats: isFallback ? undefined : extractPolicyRootStats(this.policy),
        });
      } catch {
        // Trace logging must never break live play.
      }
    }

    this.submitOnce(token, pending, action, isFallback);
  }

  private submitOnce(token: number, pending: PendingDecision, action: LegalAction, isFallback: boolean): void {
    if (token !== this.decisionSeq || pending.state === 'sent') return;
    pending.state = 'sent';
    pending.action = action;
    if (this.inFlight?.token === token) this.inFlight = null;
    if (isFallback) this.stats.fallbacks++;
    try {
      // Room-scoped command text (the client adds `room|`): the pinned server
      // parses `/choose <choice>|<rqid>` in room-battle.js; without the
      // command token the payload is plain chat and never advances the battle.
      // Requests without an rqid omit the suffix (server skips the rqid check).
      this.send(
        pending.rqid >= 0 ? `/choose ${action.choice}|${pending.rqid}` : `/choose ${action.choice}`,
      );
    } catch {
      // Dropped after the local choice but before/at the socket write: the
      // decision never landed, so leave it outstanding for reconnect replay
      // instead of recording it as sent.
      this.pending = null;
      return;
    }
    if (pending.rqid >= 0) this.lastRqid = Math.max(this.lastRqid, pending.rqid);
    this.stats.decisions++;
  }

  private syncFallback(observation: import('../engine/types.js').Observation, legal: LegalAction[]): LegalAction {
    const result = this.fallback.choose(observation, legal);
    if (result instanceof Promise) {
      void result.catch(() => {});
      return legal[0]!;
    }
    return legal.find(candidate => candidate.id === result.id) ?? legal[0]!;
  }

  private handleError(message: string): void {
    this.stats.rejected++;
    const pending = this.pending;
    if (!pending?.action) return;
    pending.rejectedIds.add(pending.action.id);

    if (message.startsWith('[Unavailable choice]')) {
      // The simulator sends an updated (corrected) request next; wait for it
      // and answer that request once instead of retrying the stale one. The
      // rejected action stays excluded from the corrected decision's legal set.
      this.awaitingCorrection = true;
      return;
    }

    // [Invalid choice]: no updated request follows; retry this same decision
    // immediately without the rejected action.
    const remaining = pending.legal.filter(
      action => action.id !== pending.action!.id && !pending.rejectedIds.has(action.id),
    );
    if (remaining.length === 0) return;
    void this.startDecision(pending.request, remaining, pending.rqid, pending.rejectedIds, this.now()).catch(
      () => {},
    );
  }
}
