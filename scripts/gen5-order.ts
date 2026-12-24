// Offline sensitivity audit. Leave the benchmark and ladder policy untouched.
import { createReadStream, readFileSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { requestOrder } from '../src/policies/request-order.js';
import { evaluateActions, POSITIONAL_WEIGHTS } from '../src/policies/evaluate.js';
import type { Position } from './gen5-positions.js';

function leaders(scores: ReturnType<typeof evaluateActions>) {
  const best = Math.max(...scores.map((s) => s.score));
  return scores
    .filter((s) => Math.abs(s.score - best) < 1e-9)
    .map((s) => s.action.id)
    .sort()
    .join(',');
}

async function main(dir: string, out: string) {
  const stream = createReadStream(dir + '/positions.jsonl');
  const digest = createHash('sha256');
  stream.on('data', (chunk) => digest.update(chunk));
  const stats = {
    positions: 0,
    withSwitch: 0,
    switches: 0,
    misaddressed: 0,
    changedSwitchScores: 0,
    changedTopSet: 0,
  };
  for await (const line of createInterface({ input: stream, crlfDelay: Infinity })) {
    const { observation, actions }: Position = JSON.parse(line);
    stats.positions++;
    if (!actions.some((a) => a.kind === 'switch')) continue;
    stats.withSwitch++;
    const projected = requestOrder(observation);
    const before = evaluateActions(observation, actions, POSITIONAL_WEIGHTS);
    const after = evaluateActions(projected, actions, POSITIONAL_WEIGHTS);
    actions.forEach((action, i) => {
      if (action.kind !== 'switch') return;
      stats.switches++;
      const slot = action.targetIndex!;
      if (observation.self.roster[slot - 1]?.requestSlot !== slot) stats.misaddressed++;
      if (Math.abs(before[i]!.score - after[i]!.score) > 1e-9) stats.changedSwitchScores++;
    });
    if (leaders(before) !== leaders(after)) stats.changedTopSet++;
  }
  const sha256 = digest.digest('hex');
  if (sha256 !== JSON.parse(readFileSync(dir + '/manifest.json', 'utf8')).sha256)
    throw Error('source mismatch');
  writeFileSync(out, JSON.stringify({ sha256, stats }, null, 2) + '\n', { flag: 'wx' });
  console.log(stats);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main(process.argv[2]!, process.argv[3]!);
