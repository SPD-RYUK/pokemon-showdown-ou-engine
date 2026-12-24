import { loadReplyNet, type ReplyNet } from '../src/policies/gen5-reply.js';
import { createHash } from 'node:crypto';
import { createReadStream, readFileSync, writeFileSync } from 'node:fs';
import { createGunzip } from 'node:zlib';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { REPLIES_FEATURE_NAMES } from '../src/data/replies.js';
import { parseReplyModel, predictSwitchProbability } from '../src/policies/reply-model.js';
import { pairedInterval } from '../src/report/stats.js';
import type { makeExample } from './gen5-dataset.js';

export type Game = Pick<ReturnType<typeof makeExample>, 'key' | 'rows' | 'short' | 'forfeit'> & {
  split: 'train' | 'dev';
};
const loss = (y: number, p: number) =>
  -y * Math.log(Math.max(p, 1e-7)) - (1 - y) * Math.log(Math.max(1 - p, 1e-7));
export async function auditGames(
  stream: AsyncIterable<Game>,
  blocked: Set<string>,
  predict: (x: number[]) => number,
  net?: ReplyNet,
) {
  const seen = new Set<string>();
  const train = { games: 0, rows: 0 },
    dev = { games: 0, rows: 0 };
  const scores: { truth: number[]; losses: number[]; rate: number; model: number; clean: boolean }[] = [];
  const rates = [0, 0, 0];
  let totalRate = 0,
    excluded = 0;
  for await (const game of stream) {
    if (seen.has(game.key)) throw Error('duplicate game');
    seen.add(game.key);
    const n = game.rows.length;
    if (!n || !['train', 'dev'].includes(game.split)) throw Error('invalid split');
    const stats = game.split === 'train' ? train : dev;
    const truth = [0, 0, 0],
      losses = [0, 0, 0];
    let switches = 0,
      modelLoss = 0;
    const skip = game.split === 'dev' && blocked.has(game.key);
    for (const r of game.rows) {
      if (
        Boolean(r.move) === Boolean(r.switchTo) ||
        r.x.length !== REPLIES_FEATURE_NAMES.length ||
        !r.x.every(Number.isFinite)
      )
        throw Error('invalid label or feature');
      const y = Number(!!r.switchTo);
      switches += y;
      if (net && !skip) {
        const labels = [y, Number(!!r.move && net.setup.has(r.move)), Number(r.tera)];
        const probs = game.split === 'dev' ? net.predict(r.x) : null;
        labels.forEach((label, i) => {
          truth[i] += label;
          if (probs) losses[i] += loss(label, probs[i]);
        });
      }
      if (game.split === 'dev' && !skip) {
        const p = predict(r.x);
        if (!(p >= 0 && p <= 1)) throw Error('invalid prediction');
        modelLoss += loss(y, p);
      }
    }
    if (skip) {
      excluded++;
      continue;
    }
    stats.games++;
    stats.rows += n;
    if (game.split === 'train') {
      totalRate += switches / n;
      truth.forEach((v, i) => (rates[i] += v / n));
    } else
      scores.push({
        truth: truth.map((v) => v / n),
        losses: losses.map((v) => v / n),
        rate: switches / n,
        model: modelLoss / n,
        clean: !game.short && !game.forfeit,
      });
  }
  if (!train.games || dev.games < 2) throw Error('insufficient games');
  const frequency = totalRate / train.games;
  const difference = pairedInterval(scores.map((g) => g.model - loss(g.rate, frequency)));
  const filtered = scores.filter((g) => g.clean);
  const frozenLoss = scores.reduce((n, g) => n + g.model, 0) / dev.games;
  return {
    train,
    dev,
    excluded,
    frequency,
    network: net
      ? {
          vsFrozen: pairedInterval(scores.map((g) => g.losses[0] - g.model)),
          heads: ['switch', 'setup', 'tera'].map((name, i) => {
            const frequency = rates[i] / train.games;
            return {
              name,
              frequency,
              logLoss: scores.reduce((s, g) => s + g.losses[i], 0) / dev.games,
              vsFrequency: pairedInterval(scores.map((g) => g.losses[i] - loss(g.truth[i], frequency))),
            };
          }),
        }
      : undefined,
    frozenLoss,
    frequencyLoss: frozenLoss - difference.mean,
    difference,
    withoutShortOrForfeit:
      filtered.length > 1 ? pairedInterval(filtered.map((g) => g.model - loss(g.rate, frequency))) : null,
  };
}
async function main(dir: string, trainFile: string) {
  const bytes = readFileSync('data/metagame/2026-09-10/reply-v1.json');
  const model = parseReplyModel(JSON.parse(bytes.toString()));
  const train = readFileSync(trainFile);
  if (createHash('sha256').update(train).digest('hex') !== model.trainSha256)
    throw Error('wrong 8A training file');
  const blocked = new Set<string>(
    train
      .toString()
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l).battleHash),
  );
  const manifest = JSON.parse(readFileSync(dir + '/manifest.json', 'utf8'));
  if (
    manifest.version !== 'public-reply-v2' ||
    JSON.stringify(manifest.features) !== JSON.stringify(REPLIES_FEATURE_NAMES)
  )
    throw Error('wrong schema');
  const source = createReadStream(dir + '/games.jsonl.gz');
  const hash = createHash('sha256');
  source.on('data', (chunk) => hash.update(chunk));
  async function* games() {
    const gz = createGunzip();
    source.on('error', (e) => gz.destroy(e));
    for await (const line of createInterface({ input: source.pipe(gz), crlfDelay: Infinity }))
      yield JSON.parse(line);
  }
  const bundle = process.argv[4];
  const config = bundle && JSON.parse(readFileSync(bundle + '/config.json', 'utf8'));
  const checkpoint = bundle ? readFileSync(bundle + '/gen5reply.json') : null;
  if (config && config.source !== manifest.sha256) throw Error('different training corpus');
  const net = checkpoint ? loadReplyNet(JSON.parse(checkpoint.toString()), config) : undefined;
  const report = await auditGames(games(), blocked, (x) => predictSwitchProbability(model, x), net);
  if (
    hash.digest('hex') !== manifest.sha256 ||
    report.train.rows !== manifest.stats.train.rows ||
    report.dev.games + report.excluded !== manifest.stats.dev.games - manifest.stats.dev.empty
  )
    throw Error('dataset mismatch');
  const result = {
    ...report,
    checkpoint: checkpoint ? createHash('sha256').update(checkpoint).digest('hex') : undefined,
    parity: net?.maxError,
    sha256: manifest.sha256,
    model: createHash('sha256').update(bytes).digest('hex'),
    train: model.trainSha256,
  };
  writeFileSync(
    bundle ? bundle + '/development.json' : dir + '/baseline.json',
    JSON.stringify(result, null, 2) + '\n',
    { flag: 'wx' },
  );
  console.log(report);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main(process.argv[2]!, process.argv[3]!);
