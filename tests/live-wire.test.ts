import { describe, expect, it } from 'vitest';
import type { LegalAction, Policy } from '../src/engine/types.js';
import { validateTeamFile } from '../src/engine/validate.js';
import { BattleBot } from '../src/live/battle-bot.js';
import { ShowdownClient, type Transport, type TransportHandlers } from '../src/live/client.js';
import { randomLegal } from '../src/policies/random-legal.js';

const ROOM = 'battle-gen9ou-1';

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

const firstLegal: Policy = {
  id: 'first-legal',
  version: '1',
  choose(_observation, actions: LegalAction[]) {
    return actions[0]!;
  },
};

const teraFirst: Policy = {
  id: 'tera-first',
  version: '1',
  choose(_observation, actions: LegalAction[]) {
    return actions.find(action => action.tera) ?? actions[0]!;
  },
};

function moveRequest(rqid?: number) {
  const request: Record<string, unknown> = {
    active: [
      {
        moves: [
          { move: 'Tackle', id: 'tackle', pp: 10, maxpp: 10, target: 'normal' },
          { move: 'Splash', id: 'splash', pp: 10, maxpp: 10, target: 'self' },
        ],
        canTerastallize: false,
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

function teamPreviewRequest(rqid?: number) {
  const request = moveRequest(rqid);
  request.teamPreview = true;
  delete request.active;
  return request;
}

async function setupBot(options: { sendTeam?: boolean; policy?: Policy } = {}) {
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
    options.policy ?? firstLegal,
    { sendTeam: options.sendTeam, fallback: randomLegal.create(1) },
  );
  botRef = bot;
  const feed = (lines: string[]) => transport.receive(`>${ROOM}\n${lines.join('\n')}`);
  return { transport, client, bot, feed };
}

describe('live wire format (transport boundary)', () => {
  it('sends a room-scoped /choose with rqid when the request carries one', async () => {
    const { transport, feed } = await setupBot();

    feed([`|request|${JSON.stringify(moveRequest(42))}`]);

    expect(transport.sent.at(-1)).toBe(`${ROOM}|/choose move 1|42`);
  });

  it('sends /choose team with rqid at preview', async () => {
    const { transport, feed } = await setupBot();

    feed([`|request|${JSON.stringify(teamPreviewRequest(7))}`]);

    expect(transport.sent.at(-1)).toBe(`${ROOM}|/choose team 1|7`);
  });

  it('omits the rqid suffix when the request has none', async () => {
    const { transport, feed } = await setupBot();

    feed([`|request|${JSON.stringify(moveRequest())}`]);

    expect(transport.sent.at(-1)).toBe(`${ROOM}|/choose move 1`);
  });

  it('answers two successive distinct no-rqid requests across a turn boundary', async () => {
    const { transport, bot, feed } = await setupBot();

    feed(['|turn|1', `|request|${JSON.stringify(moveRequest())}`]);
    const first = transport.sent.at(-1);
    feed([
      '|move|p1a: Great Tusk|Tackle|p2a: Blissey',
      '|-damage|p2a: Blissey|90/100',
      '|turn|2',
      `|request|${JSON.stringify(moveRequest())}`,
    ]);

    expect(first).toBe(`${ROOM}|/choose move 1`);
    expect(transport.sent.at(-1)).toBe(`${ROOM}|/choose move 1`);
    expect(transport.sent.filter(message => message.includes('/choose'))).toHaveLength(2);
    expect(bot.stats.decisions).toBe(2);
    expect(bot.stats.stale).toBe(0);
  });

  it('suppresses an immediate duplicate unnumbered request at the same decision boundary', async () => {
    const { transport, bot, feed } = await setupBot();

    feed(['|turn|1', `|request|${JSON.stringify(moveRequest())}`]);
    feed([`|request|${JSON.stringify(moveRequest())}`]);

    expect(transport.sent.filter(message => message.includes('/choose'))).toHaveLength(1);
    expect(bot.stats.decisions).toBe(1);
    expect(bot.stats.stale).toBe(1);
  });

  it('answers a distinct forced-switch request in the same turn without an rqid', async () => {
    const { transport, bot, feed } = await setupBot();
    const forced = {
      forceSwitch: [true],
      side: {
        id: 'p1',
        name: 'BotA',
        pokemon: [
          { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '0 fnt', active: true },
          { ident: 'p1: Kingambit', details: 'Kingambit', condition: '341/341', active: false },
        ],
      },
    };

    feed(['|turn|1', `|request|${JSON.stringify(moveRequest())}`]);
    feed([`|request|${JSON.stringify(forced)}`]);

    expect(transport.sent.filter(message => message.includes('/choose'))).toEqual([
      `${ROOM}|/choose move 1`,
      `${ROOM}|/choose switch 2`,
    ]);
    expect(bot.stats.decisions).toBe(2);
    expect(bot.stats.stale).toBe(0);
  });

  it('still drops a genuinely stale numbered request', async () => {
    const { transport, bot, feed } = await setupBot();

    feed([`|request|${JSON.stringify(moveRequest(42))}`]);
    feed([`|request|${JSON.stringify(moveRequest(42))}`]);

    expect(transport.sent.filter(message => message.includes('/choose'))).toHaveLength(1);
    expect(bot.stats.stale).toBe(1);
  });

  it('sends /utm as a room-scoped command without a leading pipe when sendTeam is on', async () => {
    const { transport, feed } = await setupBot({ sendTeam: true });

    feed([`|request|${JSON.stringify(teamPreviewRequest(3))}`]);

    const utm = transport.sent.find(message => message.includes('utm'));
    expect(utm?.startsWith(`${ROOM}|/utm `)).toBe(true);
  });

  it('sends a Terastallization choice as room-scoped /choose with terastallize and rqid', async () => {
    const { transport, feed } = await setupBot({ policy: teraFirst });
    const request = moveRequest(42);
    (request.active as Array<Record<string, unknown>>)[0]!.canTerastallize = 'Ground';

    feed([`|request|${JSON.stringify(request)}`]);

    expect(transport.sent.at(-1)).toBe(`${ROOM}|/choose move 1 terastallize|42`);
  });

  it('sends a forced switch as room-scoped /choose switch with rqid', async () => {
    const { transport, feed } = await setupBot();
    const request = {
      rqid: 9,
      forceSwitch: [true],
      side: {
        id: 'p1',
        name: 'BotA',
        pokemon: [
          { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '0 fnt', active: true },
          { ident: 'p1: Kingambit', details: 'Kingambit', condition: '341/341', active: false },
          { ident: 'p1: Gholdengo', details: 'Gholdengo', condition: '315/315', active: false },
        ],
      },
    };

    feed([`|request|${JSON.stringify(request)}`]);

    expect(transport.sent.at(-1)).toBe(`${ROOM}|/choose switch 2|9`);
  });
});
