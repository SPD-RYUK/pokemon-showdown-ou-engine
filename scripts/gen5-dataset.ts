// One compressed record per battle. Only row.x is the numerical input.
// Rating, outcomes, quality flags and game identity are never features.
import { createHash } from 'node:crypto';
import {
  createReadStream,
  createWriteStream,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs';
import { createInterface } from 'node:readline';
import { pipeline } from 'node:stream/promises';
import { createGzip } from 'node:zlib';
import { pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import { extractReplyRows, REPLIES_FEATURE_NAMES } from '../src/data/replies.js';
import { scanTurnFlags, SHORT_GAME_MAX_TURNS } from './gen5-labels.js';

export function partition(stamp: number) {
  if (
    !Number.isSafeInteger(stamp) ||
    stamp < Date.UTC(2026, 7, 1) / 1000 ||
    stamp >= Date.UTC(2026, 9, 1) / 1000
  )
    throw Error('outside development period');
  return stamp < Date.UTC(2026, 8, 24) / 1000 ? 'train' : 'dev';
}

export function makeExample(raw: string) {
  const log = raw.replace(/\r\n/g, '\n');
  const key = createHash('sha256')
    .update('gen9ou\n' + log)
    .digest('hex');
  const { rows, counts } = extractReplyRows(log, { battleHash: key, samples: 0 });
  const keys = new Set(rows.map((r) => r.turn + '|' + r.side));
  const scan = scanTurnFlags(log, keys);
  if (!scan.hasWinner || scan.tie || keys.size !== rows.length) throw Error('ambiguous battle');
  const tera = new Set<string>(),
    switches = new Map<string, string>();
  let turn = 0,
    illusion = false;
  const ratings: (number | null)[] = [null, null];
  for (const line of log.split('\n')) {
    const [, tag, actor = '', details = '', , rating] = line.split('|');
    if (tag === 'player' && (actor === 'p1' || actor === 'p2') && /^\d+$/.test(rating ?? ''))
      ratings[actor === 'p1' ? 0 : 1] = Number(rating);
    if (
      tag === 'replace' ||
      (['poke', 'switch', 'drag'].includes(tag!) && /^Zoroark(?:-|,|$)/i.test(details))
    )
      illusion = true;
    if (tag === 'turn') turn = Number(actor);
    const slot = turn + '|' + actor.slice(0, 2);
    if (tag === '-terastallize') tera.add(slot);
    if (tag === 'switch' && !switches.has(slot)) switches.set(slot, details.split(',')[0]!);
  }
  let risky = 0,
    dexMissing = 0,
    eligibleSwitches = 0;
  const kept = [];
  for (const row of rows) {
    const slot = row.turn + '|' + row.side;
    const flags = scan.flags.get(slot);
    if (flags && (row.y || flags.size !== 1 || !flags.has('pivotMove'))) {
      risky++;
      continue;
    }
    if (row.y) eligibleSwitches++;
    const move = row.y ? null : Showdown.Dex.moves.get(row.moveId ?? '');
    const incoming = row.y ? Showdown.Dex.species.get(switches.get(slot) ?? '') : null;
    const actor = Showdown.Dex.species.get(row.species);
    if (!actor.exists || (move && !move.exists) || (incoming && !incoming.exists)) {
      dexMissing++;
      continue;
    }
    if (row.x.length !== REPLIES_FEATURE_NAMES.length || !row.x.every(Number.isFinite))
      throw Error('invalid features');
    kept.push({
      turn: row.turn,
      side: row.side,
      actor: actor.id,
      x: row.x.map(Math.fround),
      move: move?.id ?? null,
      switchTo: incoming?.id ?? null,
      tera: tera.has(slot),
    });
  }
  return {
    key,
    ratings,
    illusion,
    risky,
    dexMissing,
    eligibleSwitches,
    quarantined: illusion ? kept.length : 0,
    short: scan.maxTurn <= SHORT_GAME_MAX_TURNS,
    forfeit: scan.forfeit,
    observed: counts.rows,
    rows: illusion ? [] : kept,
  };
}

const totals = () => ({
  games: 0,
  empty: 0,
  rows: 0,
  excluded: 0,
  switches: 0,
  tera: 0,
  withoutShortOrForfeit: 0,
});
export async function buildDataset(dir: string, out: string) {
  const read = (name: string) => JSON.parse(readFileSync(dir + '/' + name + '.json', 'utf8'));
  const source = read('manifest'),
    chronology = read('chronology'),
    labels = read('labels');
  const expected = source.outputs.replaysJsonl.sha256;
  const n = source.selection.selectedCount;
  if (
    !n ||
    labels.inputSha256 !== expected ||
    labels.reconciledGames !== n ||
    labels.invalidRecords ||
    chronology.selection !== expected ||
    chronology.shard !== source.source.sha256 ||
    chronology.counts.accepted !== n ||
    chronology.lowerAliasRatings ||
    chronology.multipleAliases
  )
    throw Error('selection lacks clean audits');
  mkdirSync(out);
  const stats = { train: totals(), dev: totals() };
  const input = createHash('sha256'),
    keys = createHash('sha256'),
    digest = createHash('sha256');
  const audit = { riskExcluded: 0, dexMissing: 0, quarantinedRows: 0, illusionGames: 0, eligibleSwitches: 0 };
  const seen = new Set<string>();
  async function* records() {
    const file = createReadStream(dir + '/replays.jsonl');
    file.on('data', (chunk) => input.update(chunk));
    for await (const line of createInterface({ input: file, crlfDelay: Infinity })) {
      const { log, uploadtime, rating } = JSON.parse(line);
      const split = partition(uploadtime),
        game = makeExample(log),
        s = stats[split];
      if (seen.has(game.key)) throw Error('duplicate replay');
      seen.add(game.key);
      keys.update(game.key + '\n');
      audit.riskExcluded += game.risky;
      audit.dexMissing += game.dexMissing;
      audit.quarantinedRows += game.quarantined;
      audit.illusionGames += Number(game.illusion);
      audit.eligibleSwitches += game.eligibleSwitches;
      s.games++;
      s.rows += game.rows.length;
      s.excluded += game.observed - game.rows.length;
      if (!game.rows.length) {
        s.empty++;
        continue;
      }
      if (!game.short && !game.forfeit) s.withoutShortOrForfeit += game.rows.length;
      for (const r of game.rows) {
        if (r.switchTo) s.switches++;
        if (r.tera) s.tera++;
      }
      const { key, short, forfeit, ratings, rows } = game;
      yield JSON.stringify({
        split,
        ratingBand: Math.floor(rating / 100) * 100,
        ratings,
        key,
        short,
        forfeit,
        rows,
      }) + '\n';
    }
  }
  const gzip = createGzip({ level: 3 });
  gzip.on('data', (chunk) => digest.update(chunk));
  await pipeline(records(), gzip, createWriteStream(out + '/data.partial', { flags: 'wx' }));
  if (
    seen.size !== n ||
    input.digest('hex') !== expected ||
    keys.digest('hex') !== chronology.acceptedHashesSha256 ||
    Object.values(stats).reduce((a, s) => a + s.rows + s.excluded, 0) !== labels.strata.all.rows ||
    !stats.train.rows ||
    !stats.dev.rows
  )
    throw Error('dataset reconciliation failed');
  const observed = labels.strata.all;
  if (
    audit.riskExcluded !== observed.riskyRows - observed.pivotOnlyMoveRows ||
    audit.eligibleSwitches !== observed.cleanSwitchRows ||
    audit.dexMissing + audit.quarantinedRows + stats.train.rows + stats.dev.rows !==
      observed.cleanRows + observed.pivotOnlyMoveRows
  )
    throw Error('label audit mismatch');
  const manifest = {
    version: 'public-reply-v2',
    audit,
    ratings:
      'ratingBand is the lower hundred of shard metadata rating. ratings is [p1,p2] from public player lines or null.',
    scope: 'Pinned shard ONLY. Entire games with Zoroark preview, entry or replace quarantined.',
    source: expected,
    sha256: digest.digest('hex'),
    stats,
    features: REPLIES_FEATURE_NAMES,
    splitUTC: '2026-09-24',
    weight: '1 / retained rows per game',
    purpose: 'Observed replies only. No private legal mask.',
  };
  renameSync(out + '/data.partial', out + '/games.jsonl.gz');
  writeFileSync(out + '/manifest.json', JSON.stringify(manifest, null, 2) + '\n', { flag: 'wx' });
  console.log({ stats, maxRSSKiB: process.resourceUsage().maxRSS });
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await buildDataset(process.argv[2]!, process.argv[3]!);
