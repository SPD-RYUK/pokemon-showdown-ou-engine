import { describe, expect, it, vi } from 'vitest';
import { PublicShowdownClient } from '../src/live/public-client.js';
import type { Transport, TransportHandlers } from '../src/live/client.js';
import type { PasswordLoginRequest } from '../src/live/public-login.js';

const PASSWORD = 'sentinel-password-NEVER-LOG';
const tick = async (ms = 0) => {
  await new Promise(resolve => setTimeout(resolve, ms));
  await new Promise(resolve => setTimeout(resolve, 0));
};

class FakeTransport implements Transport {
  readonly sent: string[] = [];
  handlers: TransportHandlers = {};
  send(data: string): void {
    this.sent.push(data);
  }
  close(): void {
    this.handlers.close?.();
  }
  receive(data: string): void {
    this.handlers.message?.(data);
  }
}

function setup(options: {
  fetchAssertion?: (req: PasswordLoginRequest) => Promise<string>;
  onRoomLine?: (room: string, line: string) => void;
  onDisconnect?: () => void;
} = {}) {
  const transport = new FakeTransport();
  const transportFactory = vi.fn((_url: string, handlers: TransportHandlers) => {
    transport.handlers = handlers;
    return transport;
  });
  const fetchAssertion =
    options.fetchAssertion ??
    vi.fn(async (_req: PasswordLoginRequest) => 'assert123');
  const client = new PublicShowdownClient({
    username: 'MyBot',
    password: PASSWORD,
    transportFactory,
    fetchAssertion,
    onRoomLine: options.onRoomLine,
    onDisconnect: options.onDisconnect,
  });
  return { client, transport, transportFactory, fetchAssertion };
}

describe('PublicShowdownClient password login', () => {
  it('answers challstr with exactly one password assertion /trn and resolves on named updateuser', async () => {
    const { client, transport, fetchAssertion } = setup();
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    expect(fetchAssertion).toHaveBeenCalledTimes(1);
    expect(fetchAssertion).toHaveBeenCalledWith(
      expect.objectContaining({ username: 'MyBot', password: PASSWORD, challstr: '4|abc123challenge' }),
    );
    expect(transport.sent).toEqual(['|/trn MyBot,0,assert123']);
    // A repeated challstr must not trigger a second login attempt.
    transport.receive('|challstr|4|otherchallenge');
    await tick(10);
    expect(fetchAssertion).toHaveBeenCalledTimes(1);
    expect(transport.sent).toEqual(['|/trn MyBot,0,assert123']);

    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    expect(client.loggedIn).toBe(true);
    client.close();
  });

  it('never sends a guest /trn before the assertion arrives', async () => {
    let resolveAssertion!: (value: string) => void;
    const { client, transport } = setup({
      fetchAssertion: () => new Promise<string>(resolve => { resolveAssertion = resolve; }),
    });
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    expect(transport.sent).toEqual([]);
    resolveAssertion('assert123');
    await tick(10);
    expect(transport.sent).toEqual(['|/trn MyBot,0,assert123']);
    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    client.close();
  });

  it('fails closed with no retry and no secret in the error when assertion fetch fails', async () => {
    const fetchAssertion = vi.fn(async () => {
      throw new Error(`login boom ${PASSWORD}`);
    });
    const { client, transport } = setup({ fetchAssertion });
    const connected = client.connect();
    // Attach a handler before the rejection settles.
    const expectation = expect(connected).rejects.toThrow(/login/i);
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    await expectation;
    expect(fetchAssertion).toHaveBeenCalledTimes(1);
    expect(transport.sent).toEqual([]);
    expect(client.loggedIn).toBe(false);
  });

  it('rejects a named updateuser for a different username', async () => {
    const { client, transport } = setup();
    const connected = client.connect();
    const expectation = expect(connected).rejects.toThrow(/unexpected/i);
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|updateuser|SomeoneElse|1|0|{}');
    await expectation;
    client.close();
  });

  it('fails on nametaken without retrying', async () => {
    const { client, transport, fetchAssertion } = setup();
    const connected = client.connect();
    const expectation = expect(connected).rejects.toThrow(/name taken/i);
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|nametaken|MyBot|taken');
    await expectation;
    expect(fetchAssertion).toHaveBeenCalledTimes(1);
    client.close();
  });

  it('does not auto-reconnect after an unexpected drop and reports disconnect once', async () => {
    const onDisconnect = vi.fn();
    const { client, transport, transportFactory } = setup({ onDisconnect });
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    transport.close();
    await tick(20);
    expect(onDisconnect).toHaveBeenCalledTimes(1);
    expect(transportFactory).toHaveBeenCalledTimes(1);
    expect(client.loggedIn).toBe(false);
  });

  it('refuses to send a line containing the password or assertion', async () => {
    const { client, transport } = setup();
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    expect(() => client.send('', `/challenge ${PASSWORD}, gen9ou`)).toThrow(/secret/i);
    expect(() => client.send('', '|/challenge assert123, gen9ou')).toThrow(/secret/i);
    expect(transport.sent).toEqual(['|/trn MyBot,0,assert123']);
    client.send('', '|/challenge Alice, gen9ou');
    expect(transport.sent.at(-1)).toBe('|/challenge Alice, gen9ou');
    client.close();
  });

  it('redacts secrets from forwarded room lines', async () => {
    const seen: string[] = [];
    const { client, transport } = setup({ onRoomLine: (_room, line) => seen.push(line) });
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    transport.receive(`>lobby\n|pm|Alice|MyBot|leak ${PASSWORD} and assert123`);
    expect(seen.join('\n')).not.toContain(PASSWORD);
    expect(seen.join('\n')).not.toContain('assert123');
    expect(seen.join('\n')).toContain('[REDACTED]');
    client.close();
  });

  it('refuses to send a frame whose room or encoded text carries a secret', async () => {
    const { client, transport } = setup();
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    const encoded = new URLSearchParams([['x', PASSWORD]]).toString().slice(2);
    expect(() => client.send(PASSWORD, '|/challenge Alice, gen9ou')).toThrow(/secret/i);
    expect(() => client.send('', `|/challenge ${encoded}, gen9ou`)).toThrow(/secret/i);
    expect(transport.sent).toEqual(['|/trn MyBot,0,assert123']);
    client.close();
  });

  it('ignores all late lines after an unexpected disconnect (fail closed, no login, no forwarding)', async () => {
    const onRoomLine = vi.fn();
    const { client, transport, fetchAssertion } = setup({ onRoomLine });
    const connected = client.connect();
    const expectation = expect(connected).rejects.toThrow(/closed before login/i);
    transport.close();
    await expectation;
    transport.receive('|challstr|4|latechallenge');
    transport.receive(`>lobby\n|pm|Alice|MyBot|leak ${PASSWORD}`);
    await tick(20);
    expect(fetchAssertion).not.toHaveBeenCalled();
    expect(transport.sent).toEqual([]);
    expect(onRoomLine).not.toHaveBeenCalled();
    expect(client.loggedIn).toBe(false);
  });

  it('ignores late lines after intentional close', async () => {
    const onRoomLine = vi.fn();
    const { client, transport } = setup({ onRoomLine });
    const connected = client.connect();
    transport.receive('|challstr|4|abc123challenge');
    await tick(10);
    transport.receive('|updateuser|MyBot|1|0|{}');
    await connected;
    client.close();
    transport.receive(`>battle-gen9ou-1\n|win|Mallory`);
    await tick(10);
    expect(onRoomLine).not.toHaveBeenCalledWith('battle-gen9ou-1', '|win|Mallory');
    expect(() => client.send('', '|/challenge Alice, gen9ou')).toThrow(/Not connected/);
  });

  it('rejects unpinned endpoints at construction without creating a transport', () => {
    const transportFactory = vi.fn();
    expect(() => new PublicShowdownClient({
      username: 'MyBot',
      password: PASSWORD,
      wsUrl: 'ws://sim3.psim.us/showdown/websocket',
      transportFactory: transportFactory as never,
    })).toThrow(/pinned/i);
    expect(transportFactory).not.toHaveBeenCalled();
  });
});
