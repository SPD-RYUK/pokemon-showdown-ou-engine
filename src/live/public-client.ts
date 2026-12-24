import { webSocketTransport, type Transport, type TransportFactory } from './client.js';
import {
  assertPinnedPublicLoginUrl,
  assertPinnedPublicWsUrl,
  assertValidUsername,
  buildTrnLine,
  fetchPasswordAssertion,
  normalizeUserid,
  parseChallstr,
  redactSecrets,
  PUBLIC_LOGIN_URL,
  PUBLIC_WS_URL,
  type AssertionFetcher,
} from './public-login.js';

export interface PublicShowdownClientOptions {
  username: string;
  password: string;
  /** Pinned to PUBLIC_WS_URL when supplied. No other host is accepted. */
  wsUrl?: string;
  /** Pinned to PUBLIC_LOGIN_URL when supplied. */
  loginUrl?: string;
  transportFactory?: TransportFactory;
  fetchAssertion?: AssertionFetcher;
  onLogin?: () => void;
  onDisconnect?: () => void;
  onRoomLine?: (room: string, line: string) => void;
  /** Optional watchdog tick interval in ms (0 = disabled, default 0 for unit tests). */
  watchdogIntervalMs?: number;
  /** Wall-clock jump threshold in ms treated as host sleep/freeze (default 15_000). */
  clockJumpThresholdMs?: number;
  /** Close transport if no inbound frame arrives for this many wall-clock ms (0 = disabled). */
  stallTimeoutMs?: number;
  /** Optional predicate to gate stall enforcement (e.g. only while actively battling). */
  shouldEnforceStall?: () => boolean;
  /** Invoked when wall clock jumps forward by more than `clockJumpThresholdMs`. */
  onClockJump?: (jumpMs: number) => void;
  /** Wall-clock provider (defaults to `Date.now`). */
  now?: () => number;
}

/**
 * Password-login public client with no reconnect and no retries.
 *
 * On `|challstr|` it fetches one assertion from the pinned login endpoint
 * and sends `|/trn` exactly once — the guest (`name,0,`) form is never sent.
 * Any failure (assertion fetch, name taken, unexpected user, disconnect)
 * fails the pending `connect()` and closes; nothing is retried automatically.
 */
export class PublicShowdownClient {
  readonly battleRooms = new Set<string>();
  private readonly username: string;
  private password: string;
  private readonly wsUrl: string;
  private readonly loginUrl: string;
  private transport: Transport | null = null;
  private assertion: string | null = null;
  private intentionalClose = false;
  private terminal = false;
  private connectCalled = false;
  private loginAttemptStarted = false;
  private disconnectReported = false;
  private finishLogin: (() => void) | null = null;
  private failLogin: ((error: Error) => void) | null = null;
  private _loggedIn = false;
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private lastTickWallMs = 0;
  private lastInboundWallMs = 0;
  private readonly now: () => number;
  private readonly watchdogIntervalMs: number;
  private readonly clockJumpThresholdMs: number;
  private readonly stallTimeoutMs: number;

  constructor(private readonly options: PublicShowdownClientOptions) {
    this.username = assertValidUsername(options.username);
    if (!options.password) throw new Error('Public Showdown password is required');
    this.password = options.password;
    this.wsUrl = assertPinnedPublicWsUrl(options.wsUrl ?? PUBLIC_WS_URL);
    this.loginUrl = assertPinnedPublicLoginUrl(options.loginUrl ?? PUBLIC_LOGIN_URL);
    this.now = options.now ?? (() => Date.now());
    this.clockJumpThresholdMs = options.clockJumpThresholdMs ?? 15_000;
    this.stallTimeoutMs = options.stallTimeoutMs ?? 0;
    const requestedInterval = options.watchdogIntervalMs ?? 0;
    this.watchdogIntervalMs =
      requestedInterval > 0 ? requestedInterval : this.stallTimeoutMs > 0 ? 5_000 : 0;
  }

  get name(): string {
    return this.username;
  }

  get loggedIn(): boolean {
    return this._loggedIn;
  }

  connect(): Promise<void> {
    if (this.connectCalled) throw new Error('PublicShowdownClient connects only once (no reconnect)');
    this.connectCalled = true;
    this.terminal = false;
    return new Promise<void>((resolve, reject) => {
      this.finishLogin = resolve;
      this.failLogin = reject;
      const factory = this.options.transportFactory ?? webSocketTransport;
      try {
        this.lastInboundWallMs = this.now();
        this.lastTickWallMs = this.lastInboundWallMs;
        this.transport = factory(this.wsUrl, {
          message: data => this.handleData(data),
          close: () => this.handleClose(),
        });
        this.startWatchdog();
      } catch {
        this.stopWatchdog();
        this.finishLogin = null;
        this.failLogin = null;
        reject(new Error('Public Showdown connection failed'));
      }
    });
  }

  private handleData(data: string): void {
    if (this.terminal) return;
    this.lastInboundWallMs = this.now();
    let room = '';
    for (const line of data.split('\n')) {
      if (!line) continue;
      if (line.startsWith('>')) {
        room = line.slice(1);
        if (room.startsWith('battle-')) this.battleRooms.add(room);
        continue;
      }
      if (line.startsWith('|challstr|')) {
        this.startPasswordLogin(line);
        continue;
      }
      if (line.startsWith('|nametaken|')) {
        this.fail(new Error('Showdown name taken'));
        continue;
      }
      if (line.startsWith('|updateuser|')) {
        const [, , userName, named] = line.split('|');
        if (named === '1') {
          if (!userName || normalizeUserid(userName) !== normalizeUserid(this.username)) {
            this.fail(new Error('Login completed for an unexpected Showdown user'));
            continue;
          }
          if (!this._loggedIn) {
            this._loggedIn = true;
            const finish = this.finishLogin;
            this.finishLogin = null;
            this.failLogin = null;
            finish?.();
            this.options.onLogin?.();
          }
        }
        continue;
      }
      this.options.onRoomLine?.(room, this.redact(line));
    }
  }

  private startPasswordLogin(line: string): void {
    if (this.loginAttemptStarted || this.intentionalClose) return;
    this.loginAttemptStarted = true;
    let challstr: string;
    try {
      challstr = parseChallstr(line).challstr;
    } catch {
      this.fail(new Error('Public Showdown login failed'));
      return;
    }
    const fetcher: AssertionFetcher = this.options.fetchAssertion ??
      (request => fetchPasswordAssertion(request, { loginUrl: this.loginUrl }));
    void fetcher({ username: this.username, password: this.password, challstr })
      .then(assertion => {
        if (this.intentionalClose || this.terminal || !this.transport) return;
        this.assertion = assertion;
        try {
          this.transport.send(buildTrnLine(this.username, assertion));
        } catch {
          this.fail(new Error('Public Showdown login failed'));
        }
      })
      .catch(() => {
        this.fail(new Error('Public Showdown login failed'));
      });
  }

  private startWatchdog(): void {
    this.stopWatchdog();
    if (this.watchdogIntervalMs <= 0) return;
    this.lastTickWallMs = this.now();
    this.watchdogTimer = setInterval(() => this.checkWatchdog(), this.watchdogIntervalMs);
    this.watchdogTimer.unref?.();
  }

  private stopWatchdog(): void {
    if (this.watchdogTimer !== null) {
      clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  private checkWatchdog(): void {
    if (this.terminal || this.intentionalClose) {
      this.stopWatchdog();
      return;
    }
    const now = this.now();
    const tickDelta = now - this.lastTickWallMs;
    this.lastTickWallMs = now;
    if (tickDelta > this.clockJumpThresholdMs) {
      this.options.onClockJump?.(tickDelta);
    }
    if (this.stallTimeoutMs > 0) {
      const enforce = this.options.shouldEnforceStall ? this.options.shouldEnforceStall() : true;
      if (!enforce) {
        this.lastInboundWallMs = now;
      } else if (now - this.lastInboundWallMs > this.stallTimeoutMs) {
        this.stopWatchdog();
        const transport = this.transport;
        if (transport) {
          try {
            transport.close();
          } catch {
            // handleClose will run if the transport already closed.
          }
        }
        if (this.transport !== null) {
          this.handleClose();
        }
      }
    }
  }

  private fail(error: Error): void {
    this.stopWatchdog();
    const reject = this.failLogin;
    this.finishLogin = null;
    this.failLogin = null;
    this._loggedIn = false;
    if (reject) reject(new Error(redactSecrets(error.message, this.secrets())));
    this.transport?.close();
  }

  private handleClose(): void {
    this.stopWatchdog();
    const wasLoggedIn = this._loggedIn;
    this._loggedIn = false;
    this.transport = null;
    this.terminal = true;
    const reject = this.failLogin;
    this.finishLogin = null;
    this.failLogin = null;
    if (reject && !this.intentionalClose) {
      reject(new Error('Public Showdown connection closed before login'));
    }
    this.clearSecrets();
    if (wasLoggedIn && !this.intentionalClose && !this.disconnectReported) {
      this.disconnectReported = true;
      this.options.onDisconnect?.();
    }
  }

  private clearSecrets(): void {
    this.assertion = null;
    this.password = '';
  }

  private secrets(): string[] {
    return this.assertion ? [this.password, this.assertion] : [this.password];
  }

  private redact(text: string): string {
    return redactSecrets(text, this.secrets());
  }

  send(room: string, text: string): void {
    if (!this.transport) throw new Error('Not connected');
    const frame = room ? `${room}|${text}` : text;
    if (redactSecrets(frame, this.secrets()) !== frame) {
      throw new Error('Refusing to send a line containing a secret');
    }
    this.transport.send(frame);
  }

  close(): void {
    this.intentionalClose = true;
    this.terminal = true;
    this.stopWatchdog();
    const reject = this.failLogin;
    this.finishLogin = null;
    this.failLogin = null;
    if (reject) reject(new Error('Public Showdown connection closed before login'));
    this._loggedIn = false;
    const transport = this.transport;
    this.transport = null;
    this.clearSecrets();
    transport?.close();
  }
}
