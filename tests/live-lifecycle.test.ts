import { describe, expect, it } from 'vitest';
import type { LegalAction, Policy } from '../src/engine/types.js';
import { validateTeamFile } from '../src/engine/validate.js';
import { BattleBot } from '../src/live/battle-bot.js';
import { ShowdownClient, type Transport, type TransportHandlers } from '../src/live/client.js';
import { randomLegal } from '../src/policies/random-legal.js';

const ROOM = 'battle-gen9ou-1';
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

const legal = (overrides: Partial<LegalAction> = {}): LegalAction[] => [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle', moveId: 'tackle', targetIndex: 1, ...overrides },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Splash', moveId: 'splash', targetIndex: 2 },
  { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Switch', targetIndex: 2 },
];

function moveRequest(rqid?: number, activeExtra: Record<string, unknown> = {}) {
  const request: Record<string, unknown> = {
    active: [
      {
        moves: [
          { move: 'Tackle', id: 'tackle', pp: 10, maxpp: 10, target: 'normal' },
          { move: 'Splash', id: 'splash', pp: 10, maxpp: 10, target: 'self' },
        ],
        canTerastallize: false,
        ...activeExtra,
      },
    ],
    side: {
      id: 'p1',
      name: 'BotA',
      pokemon: [
        { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '371/371', active: true, stats: { atk: 361, def: 298, spa: 127, spd: 143, spe: 300 }, moves: ['tackle', 'splash'] },
        { ident: 'p1: Kingambit', details: 'Kingambit', condition: '341/341', active: false, stats: { atk: 405, def: 277, spa: 140, spd: 206, spe: 199 }, moves: ['kowtowcleave'] },
      ],
    },
  };
  if (rqid !== undefined) request.rqid = rqid;
  return request;
}

async function setup(policy: Policy, options: { deadlineMs?: number; transmissionReserveMs?: number } = {}) {
  const transport = new FakeTransport();
  let botRef: BattleBot | null = null;
  const client = new ShowdownClient({
    url: 'ws://fake/showdown/websocket',
    name: 'BotA',
    transportFactory: (_url, handlers) => {
      transport.handlers = handlers;
      return transport;
    },
    sleep: async () => {},
    onRoomLine: (room, line) => {
      if (room === ROOM) botRef?.onLine(line);
    },
  });
  const connected = client.connect();
  transport.receive('|challstr|test|challenge');
  transport.receive('|updateuser| BotA|1|0|{}');
  await connected;

  const bot = new BattleBot(
    ROOM,
    text => client.send(ROOM, text),
    validateTeamFile('data/teams/curated/offense.txt').team,
    policy,
    {
      deadlineMs: options.deadlineMs ?? 1000,
      transmissionReserveMs: options.transmissionReserveMs ?? 25,
      fallback: {
        id: 'test-fallback', version: '1',
        choose: (_obs, actions) => actions[0]!,
      },
    },
  );
  botRef = bot;
  const feed = (lines: string[]) => transport.receive(`>${ROOM}\n${lines.join('\n')}`);
  const chooses = () => transport.sent.filter(message => message.includes('/choose'));
  return { transport, bot, feed, chooses };
}

const delayPolicy = (ms: number, pick: (actions: LegalAction[]) => LegalAction, observed?: { aborted: boolean }) => {
  const policy: Policy = {
    id: 'delayed', version: '1',
    async choose(_obs, actions, opts) {
      const signal = opts?.signal;
      signal?.addEventListener('abort', () => {
        if (observed) observed.aborted = true;
      });
      await new Promise(resolve => setTimeout(resolve, ms));
      if (observed) observed.aborted = signal?.aborted ?? observed.aborted;
      return pick(actions);
    },
  };
  return policy;
};

describe('BattleBot deadline and lifecycle', () => {
  it('submits a timely async policy result exactly once', async () => {
    const { bot, feed, chooses } = await setup(delayPolicy(10, actions => actions[1]!), { deadlineMs: 1000 });

    feed([`|request|${JSON.stringify(moveRequest(1))}`]);
    await tick(60);

    expect(chooses()).toEqual([`${ROOM}|/choose move 2|1`]);
    expect(bot.stats).toMatchObject({ decisions: 1, fallbacks: 0, missedDeadline: 0 });
  });

  it('falls back at the deadline, cancels the late work, and never sends its result', async () => {
    const observed = { aborted: false };
    const { bot, feed, transport, chooses } = await setup(
      delayPolicy(100, actions => actions[1]!, observed),
      { deadlineMs: 50, transmissionReserveMs: 5 },
    );

    feed([`|request|${JSON.stringify(moveRequest(1))}`]);
    await tick(20);
    expect(bot.stats.fallbacks).toBe(0); // not yet: fallback counts at send time
    await tick(80);

    expect(chooses()).toEqual([`${ROOM}|/choose move 1|1`]); // fallback = first legal
    expect(bot.stats).toMatchObject({ decisions: 1, fallbacks: 1, missedDeadline: 1 });
    expect(observed.aborted).toBe(true);
    const sentCount = transport.sent.length;
    await tick(150);
    expect(transport.sent.length).toBe(sentCount); // late result discarded, no duplicate send
  });

  it('enforces the transmission reserve: finishing after expiry-reserve still falls back', async () => {
    const { bot, feed, chooses } = await setup(
      delayPolicy(20, actions => actions[1]!),
      { deadlineMs: 50, transmissionReserveMs: 40 },
    );

    feed([`|request|${JSON.stringify(moveRequest(1))}`]);
    await tick(80);

    expect(chooses()).toEqual([`${ROOM}|/choose move 1|1`]);
    expect(bot.stats.missedDeadline).toBe(1);
  });

  it('keeps synchronous policy support for unit tests', async () => {
    const sync: Policy = {
      id: 'sync', version: '1',
      choose: (_obs, actions) => actions[1]!,
    };
    const { bot, feed, chooses } = await setup(sync);

    feed([`|request|${JSON.stringify(moveRequest(5))}`]);
    await tick();

    expect(chooses()).toEqual([`${ROOM}|/choose move 2|5`]);
    expect(bot.stats.fallbacks).toBe(0);
  });

  it('superseding a distinct request cancels the in-flight decision', async () => {
    const observed = { aborted: false };
    let calls = 0;
    const policy: Policy = {
      id: 'supersede', version: '1',
      async choose(_obs, actions, opts) {
        calls++;
        if (calls === 1) {
          opts?.signal?.addEventListener('abort', () => {
            observed.aborted = true;
          });
          await new Promise(resolve => setTimeout(resolve, 100));
          return actions[1]!;
        }
        return actions[0]!;
      },
    };
    const { bot, feed, chooses } = await setup(policy, { deadlineMs: 1000 });

    feed(['|turn|1', `|request|${JSON.stringify(moveRequest())}`]);
    await tick(10);
    feed(['|turn|2', `|request|${JSON.stringify(moveRequest())}`]);
    await tick(150);

    expect(chooses()).toEqual([`${ROOM}|/choose move 1`]);
    expect(observed.aborted).toBe(true);
    expect(bot.stats.decisions).toBe(1);
  });

  it('onDisconnect cancels in-flight work without sending; reconnect replay resubmits once', async () => {
    let calls = 0;
    const policy: Policy = {
      id: 'flaky', version: '1',
      async choose(_obs, actions) {
        calls++;
        if (calls === 1) await new Promise(resolve => setTimeout(resolve, 100));
        return actions[0]!;
      },
    };
    const { bot, feed, chooses } = await setup(policy, { deadlineMs: 1000 });

    feed([`|request|${JSON.stringify(moveRequest(7))}`]);
    await tick(10);
    bot.onDisconnect();
    await tick(150);
    expect(chooses()).toEqual([]);
    expect(bot.stats.cancelled).toBe(1);

    bot.onReconnect();
    feed([`|request|${JSON.stringify(moveRequest(7))}`]);
    await tick(30);
    expect(chooses()).toEqual([`${ROOM}|/choose move 1|7`]);
  });

  it('reconnect replay: request then same-frame sentchoice (actual server sequence) suppresses resend', async () => {
    const { bot, feed, chooses } = await setup({
      id: 'sync', version: '1',
      choose: (_obs, actions) => actions[0]!,
    });

    feed([`|request|${JSON.stringify(moveRequest(42))}`]);
    await tick();
    expect(chooses()).toEqual([`${ROOM}|/choose move 1|42`]);

    bot.onReconnect();
    // Pinned server (room-battle.ts): the replayed request and the
    // |sentchoice| acknowledgement arrive in the SAME frame, request first,
    // sentchoice second and without a slot: |sentchoice|move 1
    feed([`|request|${JSON.stringify(moveRequest(42))}`, '|sentchoice|move 1']);
    await tick(30);

    expect(chooses()).toHaveLength(1);
    expect(bot.stats.stale).toBeGreaterThanOrEqual(1);
  });

  it('reconnect replay: unacknowledged equal rqid is resubmitted exactly once', async () => {
    const { bot, feed, chooses } = await setup({
      id: 'sync', version: '1',
      choose: (_obs, actions) => actions[0]!,
    });

    feed([`|request|${JSON.stringify(moveRequest(42))}`]);
    await tick();
    expect(chooses()).toHaveLength(1);

    bot.onReconnect();
    feed([`|request|${JSON.stringify(moveRequest(42))}`]);
    await tick(30);

    expect(chooses()).toEqual([`${ROOM}|/choose move 1|42`, `${ROOM}|/choose move 1|42`]);
  });

  it('reconnect replay: older rqid is discarded, new rqid is answered', async () => {
    const { bot, feed, chooses } = await setup({
      id: 'sync', version: '1',
      choose: (_obs, actions) => actions[0]!,
    });

    feed([`|request|${JSON.stringify(moveRequest(42))}`]);
    await tick();

    bot.onReconnect();
    feed([`|request|${JSON.stringify(moveRequest(41))}`]);
    await tick(30);
    expect(chooses()).toHaveLength(1);

    feed([`|request|${JSON.stringify(moveRequest(43))}`]);
    await tick(30);
    expect(chooses().at(-1)).toBe(`${ROOM}|/choose move 1|43`);
  });

  it('wait and terminal lines during in-flight work cancel it without sending', async () => {
    const slow = delayPolicy(100, actions => actions[1]!);
    const waitSetup = await setup(slow, { deadlineMs: 1000 });
    waitSetup.feed([`|request|${JSON.stringify(moveRequest(1))}`]);
    await tick(10);
    waitSetup.feed([JSON.stringify({ wait: true, rqid: 2, side: { id: 'p1', name: 'BotA', pokemon: [] } }).replace('{', '|request|{')]);
    await tick(150);
    expect(waitSetup.chooses()).toEqual([]);
    expect(waitSetup.bot.stats.cancelled).toBeGreaterThanOrEqual(1);

    const termSetup = await setup(delayPolicy(100, actions => actions[1]!), { deadlineMs: 1000 });
    termSetup.feed([`|request|${JSON.stringify(moveRequest(1))}`]);
    await tick(10);
    termSetup.feed(['|win|BotA']);
    await tick(150);
    expect(termSetup.chooses()).toEqual([]);
    expect(termSetup.bot.stats.cancelled).toBeGreaterThanOrEqual(1);
  });

  it('corrected unavailable request excludes the previously rejected action from legal choices', async () => {
    const seenLegal: string[][] = [];
    const scripted: Policy = {
      id: 'scripted', version: '1',
      choose(_obs, actions) {
        seenLegal.push(actions.map(action => action.id));
        return actions.find(action => action.id === 'switch:2') ?? actions[0]!;
      },
    };
    const { bot, feed, chooses } = await setup(scripted);

    feed(['|turn|1', `|request|${JSON.stringify(moveRequest(3, { maybeTrapped: true }))}`]);
    await tick();
    feed(['|error|[Unavailable choice] Can\'t switch: trapped']);
    await tick(20);
    expect(chooses()).toEqual([`${ROOM}|/choose switch 2|3`]);

    // Corrected request: distinct content, but its legal list still
    // enumerates the switch; the bot must exclude the rejected action.
    feed([`|request|${JSON.stringify(moveRequest(3, { maybeTrapped: true, canTerastallize: 'Ground' }))}`]);
    await tick();

    expect(seenLegal[1]).not.toContain('switch:2');
    expect(chooses()).toEqual([`${ROOM}|/choose switch 2|3`, `${ROOM}|/choose move 1|3`]);
    expect(bot.stats.rejected).toBe(1);
  });

  it('deadline origin is captured before observation/enumeration (controlled clock)', async () => {
    let nowCalls = 0;
    let policyCalls = 0;
    const sent: string[] = [];
    const bot = new BattleBot(
      ROOM,
      text => sent.push(text),
      validateTeamFile('data/teams/curated/offense.txt').team,
      {
        id: 'never-called', version: '1',
        choose: (_obs, actions) => {
          policyCalls++;
          return actions[1]!;
        },
      },
      {
        deadlineMs: 50,
        transmissionReserveMs: 0,
        now: () => (nowCalls++ === 0 ? 0 : 1000),
        fallback: { id: 'fb', version: '1', choose: (_o, actions) => actions[0]! },
      },
    );

    bot.onLine(`|request|${JSON.stringify(moveRequest(1))}`);
    await tick(20);

    expect(policyCalls).toBe(0);
    expect(sent).toEqual(['/choose move 1|1']);
    expect(bot.stats.missedDeadline).toBe(1);
    expect(bot.stats.fallbacks).toBe(1);
  });

  it('drop after local choice but before socket write sends nothing', async () => {
    let resolvePolicy!: (action: LegalAction) => void;
    const deferred = new Promise<LegalAction>(resolve => {
      resolvePolicy = resolve;
    });
    const policy: Policy = {
      id: 'deferred', version: '1',
      choose: () => deferred,
    };
    const { bot, feed, chooses } = await setup(policy, { deadlineMs: 1000 });

    feed([`|request|${JSON.stringify(moveRequest(9))}`]);
    await tick(10);
    resolvePolicy(legal()[0]!);
    bot.onDisconnect();
    await tick(50);

    expect(chooses()).toEqual([]);
  });

  it('a throwing send callback leaves the decision outstanding for reconnect replay', async () => {
    const sent: string[] = [];
    let failNext = true;
    const bot = new BattleBot(
      ROOM,
      text => {
        if (failNext) throw new Error('socket closed');
        sent.push(text);
      },
      validateTeamFile('data/teams/curated/offense.txt').team,
      { id: 'sync', version: '1', choose: (_obs, actions) => actions[0]! },
      { deadlineMs: 1000, fallback: { id: 'fb', version: '1', choose: (_o, a) => a[0]! } },
    );

    bot.onLine(`|request|${JSON.stringify(moveRequest(11))}`);
    await tick(10);
    expect(sent).toEqual([]);
    expect(bot.stats.decisions).toBe(0);

    failNext = false;
    bot.onReconnect();
    bot.onLine(`|request|${JSON.stringify(moveRequest(11))}`);
    await tick(20);
    expect(sent).toEqual(['/choose move 1|11']);
    expect(bot.stats.decisions).toBe(1);
  });

  it('waits for the corrected request after [Unavailable choice] and submits once there', async () => {
    const scripted: Policy = {
      id: 'scripted', version: '1',
      choose(_obs, actions) {
        return actions.find(action => action.id === 'switch:2') ?? actions[0]!;
      },
    };
    const { bot, feed, chooses } = await setup(scripted);

    feed(['|turn|1', `|request|${JSON.stringify(moveRequest(3, { maybeTrapped: true }))}`]);
    await tick();
    expect(chooses()).toEqual([`${ROOM}|/choose switch 2|3`]);

    feed(['|error|[Unavailable choice] Can\'t switch: The active Pokémon is trapped']);
    await tick(30);
    expect(chooses()).toHaveLength(1); // no immediate retry on the stale request

    feed([`|request|${JSON.stringify(moveRequest(3, { trapped: true }))}`]);
    await tick();

    expect(chooses()).toEqual([`${ROOM}|/choose switch 2|3`, `${ROOM}|/choose move 1|3`]);
    expect(bot.stats.rejected).toBe(1);
  });

  it('retries immediately without the rejected action on [Invalid choice]', async () => {
    const { bot, feed, chooses } = await setup({
      id: 'first-legal', version: '1',
      choose: (_obs, actions) => actions[0]!,
    });

    feed([`|request|${JSON.stringify(moveRequest(4))}`]);
    await tick();
    feed(['|error|[Invalid choice] Can\'t move: Tackle is disabled']);
    await tick();

    expect(chooses()).toEqual([`${ROOM}|/choose move 1|4`, `${ROOM}|/choose move 2|4`]);
    expect(bot.stats.rejected).toBe(1);
    expect(bot.stats.decisions).toBe(2);
  });
});

it('keeps computing the newest numbered request when an older frame arrives', async () => {
  const { feed, chooses } = await setup(delayPolicy(5, actions => actions[0]!));
  feed([`|request|${JSON.stringify(moveRequest(8))}`, `|request|${JSON.stringify(moveRequest(7))}`]);
  await tick(20);
  expect(chooses()).toEqual([`${ROOM}|/choose move 1|8`]);
});

it('cancels a deferred reconnect choice when the server clears the request', async () => {
  const { bot, feed, chooses } = await setup(delayPolicy(5, actions => actions[0]!));
  bot.onReconnect();
  feed([`|request|${JSON.stringify(moveRequest(8))}`, '|request|null']);
  await tick(20);
  expect(chooses()).toEqual([]);
});
