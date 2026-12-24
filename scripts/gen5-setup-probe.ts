import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import { simulatorSearch } from '../src/policies/search.js';
import { withRequestOrder } from '../src/policies/request-order.js';
import { opponentFor } from './setup-eval.js';
import { SetupOpponentPolicy } from '../src/policies/setup-opponent.js';
import { observe, roster, schedule } from './gen5-panel.js';

export function setupSchedule(seed: number) {
  return schedule(seed, 1)
    .filter((s) => s.arm === 'incumbent' && s.opponent.startsWith('setup'))
    .flatMap((s) =>
      [false, true].map((corrected) => ({
        ...s,
        corrected,
        id: s.id + (corrected ? '-ordered' : '-original'),
      })),
    );
}

async function run(dir: string, seed: number) {
  const plan = setupSchedule(seed);
  const teams = roster();
  mkdirSync(dir);
  writeFileSync(
    dir + '/manifest.json',
    JSON.stringify({ plan, teams, pilot: 'balance', deadlineMs: 5000 }, null, 2),
  );
  const results = [];
  for (const slot of plan) {
    const base = simulatorSearch.create(slot.pilotSeed);
    const pilot = observe(slot.corrected ? withRequestOrder(base) : base, slot.pilotSeed);
    const opponent = opponentFor(slot.opponent, slot.opponentSeed);
    if (!(opponent instanceof SetupOpponentPolicy)) throw Error('unexpected opponent');
    const other = observe(opponent, slot.opponentSeed);
    const me = { name: 'Pilot', policy: pilot.policy, team: teams.balance!.team };
    const them = { name: 'Opponent', policy: other.policy, team: teams[slot.team]!.team };
    try {
      const game = await runBattle({
        id: slot.id,
        format: 'gen9ou',
        seed: [...slot.seed],
        p1: slot.side === 'p1' ? me : them,
        p2: slot.side === 'p2' ? me : them,
      });
      if (
        !game.winner ||
        game.rejected.p1.length ||
        game.rejected.p2.length ||
        [...pilot.records, ...other.records].some((r) => r.fallbackUsed || r.deadlineMissed)
      )
        throw Error('unreliable game');
      const score = game.winner === 'tie' ? 0.5 : Number(game.winner === slot.side);
      results.push({
        ...slot,
        score,
        turns: game.turns,
        setupDecisions: opponent.setupDecisions,
        choices: game.choices,
      });
    } catch (e) {
      results.push({ ...slot, score: null, error: String(e) });
    }
  }
  writeFileSync(dir + '/results.json', JSON.stringify(results, null, 2));
  for (const r of results) console.log(r.id, r.score, 'error' in r ? r.error : [r.turns, r.setupDecisions]);
  if (results.some((r) => r.score === null)) process.exitCode = 1;
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await run(process.argv[2]!, Number(process.argv[3]));
