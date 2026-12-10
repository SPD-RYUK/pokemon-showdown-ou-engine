/**
 * Live adapter validation against a local Showdown server.
 *
 * Server (with noguestsecurity enabled in its config):
 *   node node_modules/pokemon-showdown/pokemon-showdown start --skip-build 8010
 * Usage:
 *   npm run live-match
 *
 * Plays a full gen9ou match between two bots, forces one reconnect mid-battle
 * and makes one bot's policy exceed its decision deadline so the local
 * fallback is exercised.
 *
 * STATUS: the adapter logs in and enters a battle room, but the battle-room
 * choice handshake against this server build is not yet advancing the battle,
 * so a full live match is not validated end to end.
 */
import Showdown from 'pokemon-showdown';
import { validateTeamFile, type Team } from '../src/engine/validate.js';
import type { LegalAction, Observation, Policy } from '../src/engine/types.js';
import { BattleBot } from '../src/live/battle-bot.js';
import { ShowdownClient } from '../src/live/client.js';
import { createPolicy } from '../src/policies/index.js';

const { Teams } = Showdown;
const URL = process.env.SHOWDOWN_URL ?? 'ws://localhost:8010/showdown/websocket';
const FORMAT = 'gen9ou';
const A = 'BotA';
const B = 'BotB';

const teams: Record<string, Team> = {
  [A]: validateTeamFile('data/teams/curated/offense.txt').team,
  [B]: validateTeamFile('data/teams/curated/balance.txt').team,
};

const bots = new Map<string, BattleBot>();
const finished = new Map<string, string>();
let accepted = false;
let dropped = false;
let reconnects = 0;

const done = new Promise<boolean>(resolve => {
  const timeout = setTimeout(() => resolve(false), Number(process.env.LIVE_TIMEOUT_MS ?? 60_000));
  (globalThis as { __finishLive?: (ok: boolean) => void }).__finishLive = ok => {
    clearTimeout(timeout);
    resolve(ok);
  };
});

function checkFinished(): void {
  if (finished.size >= 2) (globalThis as { __finishLive?: (ok: boolean) => void }).__finishLive?.(true);
}

/** Deliberately misses the deadline on the first decisions to exercise the fallback. */
function slowPolicy(inner: Policy): Policy {
  let calls = 0;
  return {
    id: 'slow-wrapper',
    version: '1',
    choose(observation: Observation, actions: LegalAction[]) {
      if (calls++ < 2) {
        const start = performance.now();
        while (performance.now() - start < 5) {
          // busy-wait past the 1ms deadline
        }
      }
      return inner.choose(observation, actions);
    },
  };
}

function makeClient(name: string): ShowdownClient {
  let firstLogin = true;
  const client = new ShowdownClient({
    url: URL,
    name,
    reconnectDelayMs: 200,
    onLogin: () => {
      if (firstLogin) {
        firstLogin = false;
        return;
      }
      reconnects++;
      for (const [key, bot] of bots) if (key.endsWith(`:${name}`)) bot.onReconnect();
    },
    onRoomLine: (room, line) => {
      if (process.env.POKESHOW_DEBUG) console.log(`[${name}] ${room || 'global'}: ${line.slice(0, 180)}`);
      if (line.startsWith('|updatechallenges|') && name === B && !accepted) {
        const data = JSON.parse(line.slice('|updatechallenges|'.length)) as { challengesFrom?: Record<string, string> };
        if (data.challengesFrom && Object.keys(data.challengesFrom).length > 0) {
          accepted = true;
          client.send('', `|/utm ${Teams.pack(teams[B]!)}`);
          client.send('', `|/accept ${A}`);
        }
      }
      // This server build notifies the challenged user with a PM instead of
      // an updatechallenges line, so accept from there too.
      if (line.startsWith('|pm|') && line.includes('/challenge') && name === B && !accepted) {
        accepted = true;
        client.send('', `|/utm ${Teams.pack(teams[B]!)}`);
        client.send('', `|/accept ${A}`);
      }
      if (room.startsWith('battle-')) handleBattleLine(client, name, room, line);
    },
  });
  return client;
}

function handleBattleLine(client: ShowdownClient, name: string, room: string, line: string): void {
  if (line.startsWith('|win|') || line.startsWith('|tie|') || line === '|tie') {
    finished.set(`${room}:${name}`, line);
    checkFinished();
  }

  const key = `${room}:${name}`;
  let bot = bots.get(key);
  if (!bot) {
    bot = new BattleBot(room, text => client.send(room, text), teams[name]!, name === A ? createPolicy('positional-heuristic', 111) : slowPolicy(createPolicy('greedy-damage', 222)), {
      deadlineMs: name === B ? 1 : 5000,
    });
    bots.set(key, bot);
  }
  bot.onLine(line);

  // Force one dropped connection between turns, after the bot has settled in.
  if (name === A && !dropped && bot.stats.decisions >= 2 && line.startsWith('|turn|')) {
    dropped = true;
    console.log(`[harness] dropping ${A}'s connection after ${bot.stats.decisions} decisions`);
    client.dropConnection();
  }
}

const clientA = makeClient(A);
const clientB = makeClient(B);

await Promise.all([clientA.connect(), clientB.connect()]);
console.log(`[harness] both bots logged in to ${URL}`);
clientA.send('', `|/utm ${Teams.pack(teams[A]!)}`);
clientA.send('', `|/challenge ${B}, ${FORMAT}`);

const ok = await done;
for (const [key, bot] of bots) {
  console.log(`[bot] ${key} decisions=${bot.stats.decisions} fallbacks=${bot.stats.fallbacks} missedDeadline=${bot.stats.missedDeadline} rejected=${bot.stats.rejected} waits=${bot.stats.waits} stale=${bot.stats.stale}`);
}
console.log(`[harness] reconnects=${reconnects} finished=${[...finished.values()].join(' / ')}`);
clientA.close();
clientB.close();
process.exitCode = ok ? 0 : 1;
