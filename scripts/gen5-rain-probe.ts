import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import type { AcceptedChoice, PlayerId, Policy } from '../src/engine/types.js';
import { createMcts } from '../src/policies/mcts.js';
import { loadReplyNet } from '../src/policies/gen5-reply.js';
import { opponentFor } from './setup-eval.js';
import { roster, scheduleFor, verifyPlayback } from './gen5-panel.js';
import { replyArms } from './gen5-reply-panel.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';

export function firstDifference(a: AcceptedChoice[], b: AcceptedChoice[]) {
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const x = a[i],
      y = b[i];
    if (!x || !y || x.turn !== y.turn || x.requestType !== y.requestType)
      throw Error('unaligned transcripts');
    if (x.actionId !== y.actionId || x.choice !== y.choice) return i;
  }
  return null;
}
async function main(out: string) {
  const dir = 'data/runs/gen5-reply-panel-v1/';
  const manifest = JSON.parse(readFileSync(dir + 'manifest.json', 'utf8'));
  const bytes = readFileSync('data/runs/gen5-gpu-v1/gen5reply.json');
  if (createHash('sha256').update(bytes).digest('hex') !== manifest.sha) throw Error('checkpoint mismatch');
  const net = loadReplyNet(
    JSON.parse(bytes.toString()),
    JSON.parse(readFileSync('data/runs/gen5-gpu-v1/config.json', 'utf8')),
  );
  const read = (file: string) =>
    readFileSync(dir + file + '.jsonl', 'utf8')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
  const games = new Map(read('games').map((g) => [g.id, g]));
  const saved = new Map<string, Record<PlayerId, AcceptedChoice[]>>(
    read('choices').map((g) => [g.id, g.choices]),
  );
  const pressure = assertLegalTeam(validateTeamFile('data/teams/fixtures/gen5-pressure.txt'));
  const rain = roster().rain.team;
  const plan = scheduleFor(710701, 2, replyArms, 'rain');
  const rows = [];
  for (const slot of plan.filter((s) => s.arm === 'reply')) {
    const side = slot.side;
    const raw = plan.find((s) => s.pair === slot.pair && s.side === side && s.arm === 'raw')!;
    const a = saved.get(raw.id)![side],
      b = saved.get(slot.id)![side];
    const index = firstDifference(a, b);
    if (index === null) throw Error('identical pilots');
    const results = [];
    for (const s of [raw, slot])
      for (const intervene of [false, true]) {
        const pilot = createMcts(s.pilotSeed, {
          ...manifest.budget,
          replyNet: s.arm === 'reply' ? net : undefined,
        });
        let n = 0,
          action = '',
          predictions: number[] | null = null;
        const policy: Policy = {
          id: 'probe',
          version: '1',
          async choose(obs, legal) {
            // Consume the pilot's own search randomness even when overriding one choice.
            const original = await pilot.choose(obs, legal);
            const i = n++;
            if (i <= index && original.id !== saved.get(s.id)![side][i].actionId)
              throw Error('pilot prefix mismatch');
            if (i !== index) return original;
            const chosen = intervene
              ? legal.find((l) => l.id === (s.arm === 'reply' ? a : b)[i].actionId)
              : original;
            if (!chosen) throw Error('illegal intervention');
            action = chosen.id;
            const x = publicReplyFeatures(obs);
            predictions = x ? net.predict(x) : null;
            return chosen;
          },
        };
        const seat = (p: PlayerId) =>
          p === side
            ? { name: 'Pilot', policy, team: pressure }
            : { name: 'Opponent', policy: opponentFor(s.opponent, s.opponentSeed), team: rain };
        const config = { id: s.id, format: 'gen9ou' as const, seed: s.seed, p1: seat('p1'), p2: seat('p2') };
        const r = await runBattle(config);
        if (!action || !r.winner || r.rejected.p1.length + r.rejected.p2.length) throw Error('invalid game');
        await verifyPlayback(config, r);
        const score = r.winner === 'tie' ? 0.5 : Number(r.winner === side);
        const g = games.get(s.id);
        if (
          !intervene &&
          (!isDeepStrictEqual(r.choices, saved.get(s.id)) || score !== g.score || r.turns !== g.turns)
        )
          throw Error('original not reproduced ' + s.id);
        const turn = a[index].turn;
        const start = r.log.indexOf('|turn|' + turn);
        const end = r.log.indexOf('|turn|' + (turn + 1));
        results.push({
          arm: s.arm,
          intervene,
          action,
          score,
          turns: r.turns,
          predictions,
          events: r.log.slice(start, end === -1 ? undefined : end),
          choices: r.choices,
        });
      }
    rows.push({ pair: slot.pair, side, index, turn: a[index].turn, results });
    console.log(
      slot.pair,
      side,
      a[index].turn,
      results.map((r) => r.score),
    );
  }
  writeFileSync(out, JSON.stringify({ checkpoint: manifest.sha, rows }, null, 2), { flag: 'wx' });
}
import { publicReplyFeatures } from '../src/data/replies.js';
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv[2]);
