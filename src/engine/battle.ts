import Showdown from 'pokemon-showdown';
import { requestType } from './actions.js';
import { ChoiceSession } from './chooser.js';
import { PlayerView } from './state.js';
import type { BattleConfig, BattleResult, ChoiceRequest, PlayerId } from './types.js';

const { BattleStream, getPlayerStreams, Teams } = Showdown;

const PLAYERS = ['p1', 'p2'] as const;

/**
 * Run one complete Showdown battle between two policies.
 *
 * Each player only sees their own stream (public events + private request).
 * The result records accepted choices, rejected choices and the public log so
 * a battle can be replayed from its seeds and compared exactly.
 */
export async function runBattle(config: BattleConfig): Promise<BattleResult> {
  if (config.p1.name === config.p2.name) {
    throw new Error(`Battle ${config.id}: player names must be unique (${config.p1.name})`);
  }

  const stream = new BattleStream();
  const streams = getPlayerStreams(stream);

  const result: BattleResult = {
    id: config.id,
    format: config.format,
    seed: config.seed,
    winner: null,
    turns: 0,
    choices: { p1: [], p2: [] },
    rejected: { p1: [], p2: [] },
    waits: { p1: 0, p2: 0 },
    log: [],
  };

  const views: Record<PlayerId, PlayerView> = {
    p1: new PlayerView('p1'),
    p2: new PlayerView('p2'),
  };

  const nameToPlayer = new Map<string, PlayerId>([
    [config.p1.name, 'p1'],
    [config.p2.name, 'p2'],
  ]);

  const spectatorLoop = (async () => {
    for await (const chunk of streams.spectator) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        result.log.push(line);
        if (line.startsWith('|turn|')) result.turns = Math.max(result.turns, Number(line.slice(7)));
      }
    }
  })();

  const playerLoops = PLAYERS.map(async id => {
    const playerStream = streams[id];
    const view = views[id];
    const policy = config[id].policy;
    const session = new ChoiceSession();

    const decide = (request: ChoiceRequest) => {
      const type = requestType(request);
      if (type === 'wait') result.waits[id]++;
      const legal = session.begin(request);
      if (legal.length === 0) {
        throw new Error(`Battle ${config.id} ${id}: no legal actions left for request ${request.rqid ?? -1}`);
      }
      const observation = view.observe({ battleId: config.id, format: config.format, request, requestType: type });
      const chosen = policy.choose(observation, legal);
      const action = legal.find(candidate => candidate.id === chosen.id);
      if (!action) {
        throw new Error(
          `Battle ${config.id} ${id}: policy ${policy.id} chose ${chosen.id}, not among [${legal.map(a => a.id).join(', ')}]`,
        );
      }
      if (type === 'wait') return;
      session.submit({ request, requestType: type, action, rqid: request.rqid ?? -1, turn: view.turn });
      playerStream.write(action.choice);
    };

    for await (const chunk of playerStream) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        if (line.startsWith('|request|')) {
          session.acceptPending();
          decide(JSON.parse(line.slice(9)) as ChoiceRequest);
        } else if (line.startsWith('|error|')) {
          const retry = session.reject(line.slice(7));
          if (retry) decide(retry.request);
        } else if (line.startsWith('|win|')) {
          result.winner = nameToPlayer.get(line.slice(5)) ?? null;
        } else if (line.startsWith('|tie|') || line === '|tie') {
          result.winner = 'tie';
        } else {          view.apply(line);
          if (line.startsWith('|turn|')) result.turns = Math.max(result.turns, Number(line.slice(7)));
        }
      }
    }

    session.acceptPending();
    result.choices[id] = session.accepted;
    result.rejected[id] = session.rejected;
  });

  const packed = (id: PlayerId) => Teams.pack(config[id].team);
  streams.omniscient.write(
    [
      `>start ${JSON.stringify({ formatid: config.format, seed: config.seed })}`,
      `>player p1 ${JSON.stringify({ name: config.p1.name, team: packed('p1') })}`,
      `>player p2 ${JSON.stringify({ name: config.p2.name, team: packed('p2') })}`,
    ].join('\n'),
  );

  await Promise.all([...playerLoops, spectatorLoop]);
  return result;
}
