import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync, appendFileSync, readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import { validateTeamFile } from '../src/engine/validate.js';
import type { Observation, LegalAction, PlayerId, Policy } from '../src/engine/types.js';
import { createMcts } from '../src/policies/mcts.js';
import { buildRolloutPlan, terminalValueFor, visitsToDistribution } from '../src/policies/neural-rollout.js';
import { encodeStateFeatures } from '../src/policies/neural-features.js';

export interface Position {
  battle: string;
  side: PlayerId;
  observation: Observation;
  actions: LegalAction[];
  chosen: string;
  visits: number[];
  source: 'mcts';
  value: number;
}

export async function collectPositions(seed: number, battles: number, nodes: number,
  emit?: (row: Position) => void) {
  if (![seed,battles,nodes].every(Number.isSafeInteger) || nodes < 2 || battles < 1) throw Error('invalid schedule');
  const teams = ['offense','balance','stall'].map(label => {
    const result = validateTeamFile('data/teams/curated/' + label + '.txt');
    if (!result.legal) throw Error(result.problems.join('\n'));
    return { label, team: result.team, hash: createHash('sha256').update(result.packed).digest('hex') };
  });
  const champion = { label: 'mcts', create: (s: number) => createMcts(s,{ nodes }) };
  const plan = buildRolloutPlan({ seed, battles, teams, champions: [champion] });
  const rows: Position[] = [];
  const failures: {id: string; reason: string}[] = [];
  const results = [];
  for (const game of plan) {
    const pending: Position[] = [];
    let excluded = 0;
    const seat = (side: PlayerId) => {
      const entry = game[side];
      const pilot = champion.create(entry.policySeed);
      const policy: Policy = {
        id: pilot.id, version: pilot.version,
        async choose(observation, actions) {
          const action = await pilot.choose(observation, actions);
          if (observation.requestType !== 'move' || pilot.lastSource !== 'mcts' || !encodeStateFeatures(observation)) {
            excluded++;
            return action;
          }
          const { source, visits } = visitsToDistribution(pilot.lastVisits, actions, action);
          if (source !== 'mcts') throw Error('empty search visits');
          pending.push({ battle: game.id, side, observation: structuredClone(observation),
            actions: structuredClone(actions), chosen: action.id, visits, source, value: 0 });
          return action;
        },
      };
      return { name: entry.name, team: entry.team, policy };
    };
    try {
      const result = await runBattle({ includeMovePP: true, id: game.id, format: 'gen9ou', seed: game.seed, p1: seat('p1'), p2: seat('p2') });
      if (result.winner === null || result.rejected.p1.length || result.rejected.p2.length || !pending.length)
        throw Error('unfinished, rejected or empty game');
      for (const row of pending) {
        row.value = terminalValueFor(row.side, result.winner)!;
        if (!result.choices[row.side].some(c => c.requestType === 'move' &&
          c.turn === row.observation.turn && c.actionId === row.chosen)) throw Error('unmatched accepted choice');
      }
      results.push({ id: game.id, seed: game.seed, turns: result.turns, winner: result.winner,
        p1: game.p1.teamLabel, p2: game.p2.teamLabel, policySeeds: [game.p1.policySeed,game.p2.policySeed],
        rows: pending.length, excluded });
    } catch (error) {
      failures.push({id: game.id, reason: String(error)});
      continue;
    }
    for (const row of pending) {
      if (emit) emit(row);
      else rows.push(row);
    }
  }
  return { seed, battles, nodes, version: champion.create(seed).version, completed: results.length,
    teams: teams.map(({label,hash}) => ({label,hash})), results, failures, rows };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [dir,seed,battles,nodes] = process.argv.slice(2);
  if (!dir) throw Error('usage: <fresh-dir> <seed> <battles> <nodes>');
  mkdirSync(dir);
  const path = dir+'/positions.jsonl';
  writeFileSync(path,'',{flag:'wx'});
  const hash = createHash('sha256');
  const { rows: _, ...report } = await collectPositions(Number(seed),Number(battles),Number(nodes), row => {
    const line = JSON.stringify(row)+'\n';
    appendFileSync(path,line);
    hash.update(line);
  });
  const simulator = JSON.parse(readFileSync('node_modules/pokemon-showdown/package.json','utf8')).version;
  writeFileSync(dir+'/manifest.json',JSON.stringify({ ...report, simulator, sha256: hash.digest('hex') },null,2)+'\n');
  console.log({completed:report.completed,failed:report.failures.length, maxRSSKiB:process.resourceUsage().maxRSS});
  if (report.failures.length) process.exitCode = 1;
}
