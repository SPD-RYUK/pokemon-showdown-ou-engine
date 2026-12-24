import { createHash } from 'node:crypto';
import { createReadStream, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { extractReplyRows, REPLIES_FEATURE_NAMES } from '../src/data/replies.js';
import { extractValueRows, VALUE_FEATURE_NAMES } from '../src/data/value.js';

type Row = { turn: number; side: string; x: number[] };
function check(rows: Row[], probe: Row[], width: number, turn: number) {
  let compared = 0;
  for (const row of rows) {
    if (row.x.length !== width || !row.x.every(Number.isFinite)) throw Error('features');
    if (row.turn !== turn) continue;
    const other = probe.find(r => r.side === row.side && r.turn === turn);
    if (!other || row.x.some((v,i) => v !== other.x[i])) throw Error('prefix');
    compared++;
  }
  return compared;
}

// Diagnostics only. No policy labels or inferred hidden sets are exported.
export function inspectReplay(log: string) {
  if (!/^\|tier\|\[Gen 9\] OU\r?$/m.test(log) || !/^\|rated(?:\||$)/m.test(log)) throw Error('format');
  const options = { battleHash: createHash('sha256').update(log).digest('hex'), samples: 0 };
  const replies = extractReplyRows(log, options);
  const values = extractValueRows(log, options);
  const counts = replies.counts;
  const skipped = Object.entries(counts).reduce((n,[k,v]) => n + (k.startsWith('skipped') ? v : 0), 0);
  if (counts.rows + skipped !== counts.turns * 2) throw Error('coverage');
  const turns = [...log.matchAll(/^\|turn\|(\d+)\r?$/gm)];
  const first = turns[0], last = turns.at(-1);
  if (!first || first[1] !== '1' || !last) throw Error('turn');
  function probe(marker: RegExpMatchArray) {
    const turn = Number(marker[1]);
    const altered = log.slice(0,marker.index) + '|turn|' + turn +
      '\n|move|p1a: A|Splash|p2a: B\n|move|p2a: B|Splash|p1a: A\n|tie|';
    return [
      check(replies.rows, extractReplyRows(altered,options).rows, REPLIES_FEATURE_NAMES.length, turn),
      check(values.rows, extractValueRows(altered,options).rows, VALUE_FEATURE_NAMES.length, turn),
    ];
  }
  const [prefixChecks, valueChecks] = probe(first);
  const [laterReplyChecks, laterValueChecks] = last === first ? [0,0] : probe(last);
  return { replies: counts, values: values.counts, prefixChecks, valueChecks, laterReplyChecks, laterValueChecks };
}

async function audit(input: string, output: string) {
  const stream = createReadStream(input);
  const hash = createHash('sha256');
  stream.on('data', chunk => hash.update(chunk));
  const failures: number[] = [];
  const replies: Record<string,number> = {}, values: Record<string,number> = {};
  let games = 0, prefixChecks = 0, valueChecks = 0, laterReplyChecks = 0, laterValueChecks = 0;
  for await (const line of createInterface({ input: stream, crlfDelay: Infinity })) {
    games++;
    try {
      const result = inspectReplay(JSON.parse(line).log);
      for (const [key,counts] of [['replies',replies],['values',values]] as const) {
        for (const [name,n] of Object.entries(result[key])) counts[name] = (counts[name] ?? 0) + n;
      }
      prefixChecks += result.prefixChecks;
      valueChecks += result.valueChecks;
      laterReplyChecks += result.laterReplyChecks;
      laterValueChecks += result.laterValueChecks;
    } catch {
      failures.push(games);
    }
  }
  const complete = games === 10000 && failures.length === 0 && prefixChecks > 0 && valueChecks > 0 && laterReplyChecks > 0 && laterValueChecks > 0;
  const report = { sha256: hash.digest('hex'), games, complete, failures, replies, values, prefixChecks, valueChecks, laterReplyChecks, laterValueChecks };
  writeFileSync(output, JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log({games, complete, failures: failures.length, maxRSSKiB: process.resourceUsage().maxRSS});
  if (!complete) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , input, output] = process.argv;
  if (!input || !output) throw Error('Expected input.jsonl output.json');
  await audit(input,output);
}
