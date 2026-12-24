import Showdown from 'pokemon-showdown';
import { enumerateActions, requestType } from './actions.js';
import { ChoiceSession } from './chooser.js';
import { PlayerView } from './state.js';
import type {
  AcceptedChoice,
  BattleConfig,
  BattleResult,
  ChoiceRequest,
  PlayerId,
  Winner,
} from './types.js';
import type { Team } from './validate.js';

const { BattleStream, getPlayerStreams, Teams } = Showdown;

const PLAYERS = ['p1', 'p2'] as const;

/** Parse the complete numeric turn from a `|turn|<n>` protocol line. */
export function parseTurnLine(line: string): number | null {
  if (!line.startsWith('|turn|')) return null;
  const turn = Number(line.slice('|turn|'.length));
  return Number.isInteger(turn) && turn >= 0 ? turn : null;
}

/** Final turn marker in a public protocol log (0 when the log has none). */
export function finalTurnFromLog(log: readonly string[]): number {
  let turns = 0;
  for (const line of log) {
    const turn = parseTurnLine(line);
    if (turn !== null) turns = Math.max(turns, turn);
  }
  return turns;
}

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
        const turn = parseTurnLine(line);
        if (turn !== null) result.turns = Math.max(result.turns, turn);
      }
    }
  })();

  const playerLoops = PLAYERS.map(async id => {
    const playerStream = streams[id];
    const view = views[id];
    const policy = config[id].policy;
    const session = new ChoiceSession();

    const decide = async (request: ChoiceRequest, retry = false) => {
      const type = requestType(request);
      if (type === 'wait') {
        result.waits[id]++;
        return;
      }
      const legal = session.begin(request, { retry });
      if (legal.length === 0) {
        throw new Error(`Battle ${config.id} ${id}: no legal actions left for request ${request.rqid ?? -1}`);
      }
      const observation = view.observe({ battleId: config.id, format: config.format, request, requestType: type });
      const moves = request.active?.[0]?.moves;
      if (config.includeMovePP && type === 'move' && moves && observation.self.active[0]) {
        observation.self.active[0].movePP = moves.map(({ id, pp, maxpp }) => ({ id, pp, maxpp }));
      }
      const chosen = await policy.choose(observation, legal);
      const action = legal.find(candidate => candidate.id === chosen.id);
      if (!action) {
        throw new Error(
          `Battle ${config.id} ${id}: policy ${policy.id} chose ${chosen.id}, not among [${legal.map(a => a.id).join(', ')}]`,
        );
      }
      session.submit({ request, requestType: type, action, rqid: request.rqid ?? -1, turn: view.turn });
      playerStream.write(action.choice);
    };

    for await (const chunk of playerStream) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        if (line.startsWith('|request|')) {
          session.acceptPending();
          await decide(JSON.parse(line.slice(9)) as ChoiceRequest);
        } else if (line.startsWith('|error|')) {
          const error = line.slice(7);
          if (error.startsWith('[Unavailable choice]')) {
            // The simulator sends an updated request next ([sim] emitChoiceError
            // with an update). Waiting for it and answering once avoids a
            // duplicate choice for the same decision.
            session.reject(error, { awaitingCorrection: true });
          } else {
            // [Invalid choice]: no updated request follows; retry this decision now.
            const retry = session.reject(error);
            if (retry) await decide(retry.request, true);
          }
        } else if (line.startsWith('|win|')) {
          result.winner = nameToPlayer.get(line.slice(5)) ?? null;
        } else if (line.startsWith('|tie|') || line === '|tie') {
          result.winner = 'tie';
        } else {
          view.apply(line);
          const turn = parseTurnLine(line);
          if (turn !== null) result.turns = Math.max(result.turns, turn);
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

// ---------------------------------------------------------------------------
// Recorded-choice playback (no policy involved)
// ---------------------------------------------------------------------------

export interface PlaybackPlayerConfig {
  name: string;
  team: Team;
  choices: readonly AcceptedChoice[];
}

export interface PlaybackConfig {
  id: string;
  format: string;
  seed: [number, number, number, number];
  p1: PlaybackPlayerConfig;
  p2: PlaybackPlayerConfig;
}

export interface PlaybackIssue {
  player: PlayerId;
  /** Zero-based index into that player's accepted-choice transcript. */
  position: number;
  kind: 'missing' | 'illegal' | 'unused' | 'error';
  choice?: string;
  detail: string;
}

export interface PlaybackResult {
  id: string;
  winner: Winner;
  turns: number;
  waits: Record<PlayerId, number>;
  consumed: Record<PlayerId, number>;
  issues: PlaybackIssue[];
  log: string[];
}

/**
 * Drive a fresh simulator with stored accepted choices in request order.
 *
 * Wait requests send nothing and consume no transcript entry. Missing,
 * illegal and unused transcript entries are reported by player and position;
 * a legal fallback is sent after an issue so the battle can still terminate.
 */
export async function playbackBattle(config: PlaybackConfig): Promise<PlaybackResult> {
  if (config.p1.name === config.p2.name) {
    throw new Error(`Battle ${config.id}: player names must be unique (${config.p1.name})`);
  }

  const stream = new BattleStream();
  const streams = getPlayerStreams(stream);
  const result: PlaybackResult = {
    id: config.id,
    winner: null,
    turns: 0,
    waits: { p1: 0, p2: 0 },
    consumed: { p1: 0, p2: 0 },
    issues: [],
    log: [],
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
        const turn = parseTurnLine(line);
        if (turn !== null) result.turns = Math.max(result.turns, turn);
      }
    }
  })();

  const playerLoops = PLAYERS.map(async id => {
    const playerStream = streams[id];
    const transcript = config[id].choices;
    let cursor = 0;
    let lastRequest: ChoiceRequest | null = null;
    let lastChoice: string | null = null;
    let lastPosition = -1;

    const fallbackChoice = (legal: ReturnType<typeof enumerateActions>) => legal[0]!.choice;

    const decide = (request: ChoiceRequest) => {
      const type = requestType(request);
      if (type === 'wait') {
        result.waits[id]++;
        return;
      }
      lastRequest = request;
      const legal = enumerateActions(request);
      if (legal.length === 0) {
        result.issues.push({
          player: id,
          position: cursor,
          kind: 'illegal',
          detail: `no legal actions for request ${request.rqid ?? -1}`,
        });
        return;
      }
      const stored = transcript[cursor];
      if (!stored) {
        result.issues.push({
          player: id,
          position: cursor,
          kind: 'missing',
          detail: `transcript exhausted at request rqid=${request.rqid ?? -1} (${type})`,
        });
        lastChoice = fallbackChoice(legal);
        lastPosition = cursor;
        playerStream.write(lastChoice);
        return;
      }
      const matched =
        legal.find(action => action.id === stored.actionId) ??
        legal.find(action => action.choice === stored.choice);
      if (!matched) {
        result.issues.push({
          player: id,
          position: cursor,
          kind: 'illegal',
          choice: stored.choice,
          detail:
            `stored choice "${stored.choice}" (${stored.actionId}) is not legal for request ` +
            `rqid=${request.rqid ?? -1}; legal: [${legal.map(action => action.choice).join(', ')}]`,
        });
        lastChoice = fallbackChoice(legal);
        lastPosition = cursor;
        cursor++;
        playerStream.write(lastChoice);
        return;
      }
      lastChoice = matched.choice;
      lastPosition = cursor;
      cursor++;
      playerStream.write(matched.choice);
    };

    for await (const chunk of playerStream) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        if (line.startsWith('|request|')) {
          decide(JSON.parse(line.slice(9)) as ChoiceRequest);
        } else if (line.startsWith('|error|')) {
          result.issues.push({
            player: id,
            position: Math.max(0, lastPosition),
            kind: 'error',
            choice: lastChoice ?? undefined,
            detail: line.slice(7),
          });
          if (line.slice(7).startsWith('[Unavailable choice]')) {
            // An updated request follows; answer it once there instead of
            // submitting a fallback for the stale request as well.
            lastChoice = null;
          } else if (lastRequest) {
            const legal = enumerateActions(lastRequest).filter(action => action.choice !== lastChoice);
            if (legal.length > 0) {
              lastChoice = legal[0]!.choice;
              playerStream.write(lastChoice);
            }
          }
        } else if (line.startsWith('|win|')) {
          result.winner = nameToPlayer.get(line.slice(5)) ?? null;
        } else if (line.startsWith('|tie|') || line === '|tie') {
          result.winner = 'tie';
        }
      }
    }

    result.consumed[id] = cursor;
    for (let position = cursor; position < transcript.length; position++) {
      result.issues.push({
        player: id,
        position,
        kind: 'unused',
        choice: transcript[position]!.choice,
        detail: `transcript choice was never requested (rqid=${transcript[position]!.rqid})`,
      });
    }
  });

  streams.omniscient.write(
    [
      `>start ${JSON.stringify({ formatid: config.format, seed: config.seed })}`,
      `>player p1 ${JSON.stringify({ name: config.p1.name, team: Teams.pack(config.p1.team) })}`,
      `>player p2 ${JSON.stringify({ name: config.p2.name, team: Teams.pack(config.p2.team) })}`,
    ].join('\n'),
  );

  await Promise.all([...playerLoops, spectatorLoop]);
  result.turns = finalTurnFromLog(result.log);
  return result;
}
