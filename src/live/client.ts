export interface TransportHandlers {
  open?: () => void;
  message?: (data: string) => void;
  close?: () => void;
}

export interface Transport {
  send(data: string): void;
  close(): void;
}

export type TransportFactory = (url: string, handlers: TransportHandlers) => Transport;

/** Real WebSocket transport (Node 22+ has a global WebSocket). */
export const webSocketTransport: TransportFactory = (url, handlers) => {
  const socket = new WebSocket(url);
  socket.addEventListener('open', () => handlers.open?.());
  socket.addEventListener('message', event => handlers.message?.(String(event.data)));
  socket.addEventListener('close', () => handlers.close?.());
  return {
    send: data => socket.send(data),
    close: () => socket.close(),
  };
};

export interface ShowdownClientOptions {
  url: string;
  name: string;
  transportFactory?: TransportFactory;
  /** One protocol line at a time, with its room id (`''` = global/lobby). */
  onRoomLine?: (room: string, line: string) => void;
  /** Called after login and after every successful reconnect. */
  onLogin?: () => void;
  onDisconnect?: () => void;
  reconnectAttempts?: number;
  reconnectDelayMs?: number;
  sleep?: (ms: number) => Promise<void>;
}

/**
 * Minimal Showdown protocol client: login, room tracking, reconnect.
 *
 * The transport is injectable so the protocol logic is testable without a
 * server, while the real deployment uses a WebSocket.
 */
export class ShowdownClient {
  private transport: Transport | null = null;
  private intentionalClose = false;
  private loggedIn = false;
  private reconnecting = false;
  private loginWaiters: Array<() => void> = [];
  readonly battleRooms = new Set<string>();

  constructor(private readonly options: ShowdownClientOptions) {}

  get name(): string {
    return this.options.name;
  }

  connect(): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      const factory = this.options.transportFactory ?? webSocketTransport;
      let settled = false;
      this.loginWaiters.push(() => {
        settled = true;
        resolve();
      });
      this.transport = factory(this.options.url, {
        open: () => {},
        message: data => this.handleData(data),
        close: () => {
          if (!this.loggedIn && !settled) reject(new Error(`Connection to ${this.options.url} closed before login`));
          this.handleClose();
        },
      });
    });
  }

  private handleData(data: string): void {
    let room = '';
    for (const line of data.split('\n')) {
      if (!line) continue;
      if (line.startsWith('>')) {
        room = line.slice(1);
        if (room.startsWith('battle-')) this.battleRooms.add(room);
        continue;
      }
      if (line.startsWith('|challstr|')) {
        this.transport?.send(`|/trn ${this.options.name},0,`);
        continue;
      }
      if (line.startsWith('|updateuser|')) {
        const [, , userName, named] = line.split('|');
        if (named === '1') {
          this.loggedIn = true;
          const waiters = this.loginWaiters.splice(0);
          for (const waiter of waiters) waiter();
          this.options.onLogin?.();
          for (const battleRoom of this.battleRooms) this.send('', `|/join ${battleRoom}`);
          if (userName && userName.trim() !== this.options.name) {
            console.warn(`[client] logged in as "${userName}", expected "${this.options.name}"`);
          }
        }
        continue;
      }
      this.options.onRoomLine?.(room, line);
    }
  }

  private handleClose(): void {
    this.transport = null;
    this.loggedIn = false;
    if (this.intentionalClose) {
      this.options.onDisconnect?.();
      return;
    }
    void this.reconnect();
  }

  private async reconnect(): Promise<void> {
    if (this.reconnecting) return;
    this.reconnecting = true;
    const attempts = this.options.reconnectAttempts ?? 5;
    const sleep = this.options.sleep ?? ((ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms)));
    for (let attempt = 0; attempt < attempts; attempt++) {
      await sleep((this.options.reconnectDelayMs ?? 500) * 2 ** attempt);
      try {
        await this.connect();
        this.reconnecting = false;
        return;
      } catch {
        // retry
      }
    }
    this.reconnecting = false;
    this.options.onDisconnect?.();
  }

  /** Force a dropped connection (used to validate reconnect handling). */
  dropConnection(): void {
    this.transport?.close();
  }

  send(room: string, text: string): void {
    if (!this.transport) throw new Error('Not connected');
    this.transport.send(room ? `${room}|${text}` : text);
  }

  join(room: string): void {
    this.send('', `|/join ${room}`);
  }

  close(): void {
    this.intentionalClose = true;
    this.transport?.close();
  }
}
