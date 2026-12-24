/** Local acceptance match. See AGENTS.md for the loopback Showdown server setup. */
import assert from 'node:assert/strict';
import { appendFileSync, mkdirSync, mkdtempSync } from 'node:fs';
import { join } from 'node:path';
import Showdown from 'pokemon-showdown';
import type { ChoiceRequest } from '../src/engine/types.js';
import { validateTeamFile } from '../src/engine/validate.js';
import { BattleBot } from '../src/live/battle-bot.js';
import { ShowdownClient } from '../src/live/client.js';
import { createWorkerPolicy } from '../src/live/worker-policy.js';

const endpoint = new URL(process.env.SHOWDOWN_URL ?? 'ws://127.0.0.1:8010/showdown/websocket');
assert(['127.0.0.1', 'localhost', '[::1]'].includes(endpoint.hostname), 'live-match requires a loopback server');
const budget = 1000;
const blockMs = 1400;
const root = 'data/runs';
mkdirSync(root, { recursive: true });
const dir = mkdtempSync(join(root, 'live-match-' + new Date().toISOString().replaceAll(':', '-') + '-'));
const transcript = join(dir, 'transcript.jsonl');
console.log('Evidence:', transcript);
function record(event: string, fields: Record<string, unknown> = {}) {
  appendFileSync(transcript, JSON.stringify({ at: new Date().toISOString(), event, ...fields }) + '\n');
}

const tag = Date.now().toString(36);
const a = 'BotA' + tag;
const b = 'BotB' + tag;
const names = [a, b];
const teams = names.map((_, i) => validateTeamFile('data/teams/curated/' + ['offense', 'balance'][i] + '.txt').team);
const policies = [
  await createWorkerPolicy('positional-heuristic', 111),
  await createWorkerPolicy('greedy-damage', 222, { firstDecisionDelayMs: blockMs }),
];
const bots = new Map<string, BattleBot>();
const terminal = new Map<string, string>();
const wires = new Map<string, number>();
let room = '';
let lost: number | undefined;
let reconnected = false;
let recovered = false;
let continued = false;
let accepted = false;
let previewStart: number | undefined;
let previewFallbackMs: number | undefined;
let serverProgressMs: number | undefined;
let finish!: () => void;
let fail!: (error: Error) => void;
const completed = new Promise<void>((resolve, reject) => { finish = resolve; fail = reject; });
const timeout = setTimeout(() => fail(new Error('local match timed out')), Number(process.env.LIVE_TIMEOUT_MS ?? 90000));
const clients = names.map((name, i) => {
  let logins = 0;
  let request: ChoiceRequest | undefined;
  let previousFallbacks = 0;
  const client = new ShowdownClient({
    url: endpoint.href, name, reconnectDelayMs: 150,
    onLogin() {
      record('login', {name, count: ++logins});
      if (logins > 1) {
        bots.get(name)?.onReconnect();
        if (name === a) reconnected = true;
      }
    },
    onDisconnect() { bots.get(name)?.onDisconnect(); },
    onRoomLine(id, line) {
      if (name === b && !accepted && (
        (line.startsWith('|pm|') && line.split('|')[4]?.startsWith('/challenge ') && line.split('|')[2]?.trim().toLowerCase() === a.toLowerCase()) ||
        (line.startsWith('|updatechallenges|') && JSON.parse(line.slice(18)).challengesFrom?.[a.toLowerCase()])
      )) {
        accepted = true;
        client.send('', '|/utm ' + Showdown.Teams.pack(teams[i]!));
        client.send('', '|/accept ' + a);
      }
      if (!id.startsWith('battle-')) return;
      if (room && id !== room) { fail(new Error('unexpected second room')); return; }
      room = id;
      const entered = performance.now();
      record('room', { name, room, line });
      if (line.startsWith('|request|')) {
        request = JSON.parse(line.slice(9)) as ChoiceRequest | null ?? undefined;
        if (name === b && request?.teamPreview) previewStart ??= entered;
        if (name === b && request?.active && previewFallbackMs !== undefined && serverProgressMs === undefined) {
          // Showdown cannot issue the first move request until it accepts both preview choices.
          serverProgressMs = entered - previewStart!;
          record('server-advanced-after-fallback', { elapsedMs: serverProgressMs });
        }
        if (name === a && recovered && request?.rqid !== undefined && request.rqid > lost!) continued = true;
      }
      let bot = bots.get(name);
      if (!bot) {
        bot = new BattleBot(room, command => {
          const suffix = command.match(/\|(\d+)$/);
          const rqid = suffix ? Number(suffix[1]) : undefined;
          if (rqid === undefined || rqid !== request?.rqid) {
            fail(new Error('choice frame does not match the current numbered server request'));
            return;
          }
          if (name === a && !request?.wait && request?.active && lost === undefined && rqid !== undefined) {
            // Lose a locally selected move before it reaches the socket. The server
            // must reissue the same outstanding request when this seat rejoins.
            lost = rqid;
            record('drop-before-write', { name, room, rqid, command });
            client.dropConnection();
            return;
          }
          client.send(room, command);
          const key = name + '#' + rqid;
          wires.set(key, (wires.get(key) ?? 0) + 1);
          const fallbacks = bots.get(name)!.stats.fallbacks;
          const fallback = fallbacks > previousFallbacks;
          previousFallbacks = fallbacks;
          if (name === b && fallback && request?.teamPreview && bots.get(name)!.stats.missedDeadline > 0) {
            previewFallbackMs = performance.now() - previewStart!;
          }
          if (name === a && reconnected && rqid === lost) recovered = true;
          record('wire', { name, rqid, command, fallback });
        }, teams[i]!, policies[i]!, { deadlineMs: budget, transmissionReserveMs: 400 });
        bots.set(name, bot);
      }
      bot.onLine(line);
      if (line.startsWith('|win|') || line === '|tie' || line === '|tie|') {
        terminal.set(name, line);
        if (terminal.size === 2) finish();
      }
    },
  });
  return client;
});

try {
  record('config', { deadlineMs: budget, firstWorkerBlockMs: blockMs, endpoint: endpoint.href });
  const play = async () => {
    await Promise.all(clients.map(client => client.connect()));
    clients[0]!.send('', '|/utm ' + Showdown.Teams.pack(teams[0]!));
    clients[0]!.send('', '|/challenge ' + b + ', gen9ou');
    await completed;
  };
  await Promise.race([play(), completed]);
  assert.equal(terminal.get(a), terminal.get(b), 'seats disagree on the result');
  assert(lost !== undefined && reconnected && recovered && continued, 'outstanding choice recovery and subsequent play required');
  assert.equal(wires.get(a + '#' + lost), 1, 'recovered request must be written once');
  assert(previewFallbackMs !== undefined && previewFallbackMs < budget, 'preview fallback must be sent within budget');
  assert(serverProgressMs !== undefined && serverProgressMs < budget, 'server acceptance must be witnessed before deadline');
  const result = { room, terminal: terminal.get(a), recoveredRqid: lost, previewFallbackMs, serverProgressMs, budget };
  record('passed', result);
  console.log(result);
} catch (error) {
  record('failed', { error: String(error) });
  throw error;
} finally {
  clearTimeout(timeout);
  for (const client of clients) client.close();
  await Promise.all(policies.map(policy => policy.close()));
}
