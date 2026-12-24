import { createHash } from 'node:crypto';
import { appendFileSync, createReadStream, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { GEN5_ACTION_NAMES, encodeGen5Action } from '../src/policies/gen5-actions.js';
import { encodeActions, encodeStateFeatures, NEURAL_FEATURE_NAMES } from '../src/policies/neural-features.js';
import { validateRolloutRow } from '../src/policies/neural-rollout.js';
import { actionCollisionKey } from './gen5-collisions.js';
import type { Position } from './gen5-positions.js';

export const schema = {
  version: 'gen5-actions-v2',
  state: NEURAL_FEATURE_NAMES,
  actions: GEN5_ACTION_NAMES,
};
const schemaHash = createHash('sha256').update(JSON.stringify(schema)).digest('hex');
export const emptyStats = () => ({eligible:0, legacy:0, gen5:0, noIdentity:0});
export function tally(stats: ReturnType<typeof emptyStats>, legacy: string[], gen5: string[], noIdentity: string[]) {
  if (legacy.length !== gen5.length || legacy.length !== noIdentity.length) throw Error('alignment');
  if (legacy.length < 2) return;
  stats.eligible++;
  for (const [key,keys] of [['legacy',legacy],['gen5',gen5],['noIdentity',noIdentity]] as const) {
    if (new Set(keys).size < keys.length) stats[key]++;
  }
}

export function encodePair(row: Position) {
  const {observation: obs, actions, visits, battle, value, source, side} = row;
  if (source !== 'mcts' || obs.requestType !== 'move' || obs.format !== 'gen9ou' ||
      obs.battleId !== battle || obs.player !== side || !actions.some(a => a.id === row.chosen) ||
      new Set(actions.map(a => a.id)).size !== actions.length) throw Error('invalid search position');
  const old = validateRolloutRow({x:encodeStateFeatures(obs), actions:encodeActions(obs,actions), visits,battle,value,source});
  const vectors = actions.map(action => encodeGen5Action(obs,action).map(Math.fround));
  if (vectors.some(v => v.length !== schema.actions.length || !v.every(Number.isFinite))) throw Error('bad action features');
  const encoded = {schema:schema.version, schemaHash, battle, side, turn:obs.turn,
    source, x:old.x, actions:vectors, visits, value};
  return {encoded, legacy:old.actions};
}

export async function exportPairs(dir: string, dest: string) {
  const input = JSON.parse(readFileSync(dir+'/manifest.json','utf8'));
  if (input.failures.length || !input.completed || input.completed !== input.battles ||
      input.results.length !== input.completed) throw Error('incomplete positions');
  const remaining = new Map<string,number>();
  for (const {id,rows} of input.results) {
    if (remaining.has(id) || !Number.isSafeInteger(rows) || rows <= 0) throw Error('invalid battle count');
    remaining.set(id,rows);
  }
  mkdirSync(dest);
  const tmp = dest+'/rows.partial';
  writeFileSync(tmp,'',{flag:'wx'});
  const hash = createHash('sha256'), output = createHash('sha256');
  const stream = createReadStream(dir+'/positions.jsonl');
  stream.on('data', chunk => hash.update(chunk));
  const stats = {move:emptyStats(),switch:emptyStats()};
  let rows = 0;
  for await (const line of createInterface({input:stream,crlfDelay:Infinity})) {
    const row: Position = JSON.parse(line);
    const left = remaining.get(row.battle);
    if (!left) throw Error('unexpected position');
    remaining.set(row.battle,left-1);
    const {encoded,legacy} = encodePair(row);
    for (const kind of ['move','switch'] as const) {
      const indices = row.actions.flatMap((a,i) => a.kind === kind && !a.tera ? [i] : []);
      const current = indices.map(i => encoded.actions[i]!);
      tally(stats[kind],indices.map(i => actionCollisionKey(legacy[i]!)),
        current.map(v => v.join(',')),
        current.map(v => v.filter((_,i) => !schema.actions[i]!.startsWith('id_')).join(',')));
    }
    const text = JSON.stringify(encoded)+'\n';
    output.update(text);
    appendFileSync(tmp,text);
    rows++;
  }
  if (hash.digest('hex') !== input.sha256 || [...remaining.values()].some(n => n !== 0)) throw Error('input integrity');
  const report = {schema,schemaHash,input,rows,stats,sha256:output.digest('hex'),usage:'diagnostic'};
  renameSync(tmp,dest+'/rows.jsonl');
  writeFileSync(dest+'/report.json',JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  return report;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , dir,dest] = process.argv;
  if (!dir || !dest) throw Error('expected positions directory and fresh output directory');
  const {rows,stats} = await exportPairs(dir,dest);
  console.log({rows,stats,maxRSSKiB:process.resourceUsage().maxRSS});
}
