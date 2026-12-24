import { createHash } from 'node:crypto';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { playbackBattle, runBattle } from '../src/engine/battle.js';
import { deriveSeed, deriveBattleSeed } from '../src/engine/prng.js';
import type { PlayerId, AcceptedChoice } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { SETUP_MOVE_IDS, simulatorSearch } from '../src/policies/search.js';
import { withRequestOrder } from '../src/policies/request-order.js';
import { Defence } from '../src/policies/defence.js';
import { pairedInterval } from '../src/report/stats.js';
import { observe, roster } from './gen5-panel.js';
import { opponentFor } from './setup-eval.js';
import { setupSchedule } from './gen5-setup-probe.js';

const cells = [
  ['screens', 'setup-search'],
  ['bulky', 'setup-search'],
  ['offense', 'setup'],
  ['rain', 'positional'],
  ['hazards', 'incumbent'],
  ['hazards', 'upstream-random'],
] as const;
const pilots = ['balance', 'pressure'] as const;
const arms = ['original', 'ordered', 'response', 'defence'] as const;
const hash = (x: string | Buffer) => createHash('sha256').update(x).digest('hex');
const other = (side: PlayerId) => (side === 'p1' ? 'p2' : 'p1');

export function windowAtSetup(log: string[], side: PlayerId) {
  let turn = 0,
    reply = '',
    setup = '',
    actor = '';
  for (const l of log) {
    const [, tag, mon = '', name = ''] = l.split('|');
    if (tag === 'turn') {
      if (setup) break;
      turn = Number(mon);
      reply = '';
    }
    if (!turn) continue;
    if (mon.startsWith(side + 'a:') && !reply && (tag === 'switch' || tag === 'move'))
      reply = tag === 'switch' ? 'switch ' + name : name;
    if (
      mon.startsWith(other(side) + 'a:') &&
      tag === 'move' &&
      !setup &&
      SETUP_MOVE_IDS.has(name.toLowerCase().replace(/[^a-z0-9]/g, ''))
    ) {
      setup = name;
      actor = mon;
    }
  }
  return setup ? { turn, reply, setup, actor } : null;
}

export function buildPlan(seed: number, repeats: number) {
  if (!Number.isSafeInteger(seed) || !Number.isSafeInteger(repeats) || repeats < 1)
    throw Error('invalid schedule');
  const plan = [];
  for (let i = 0; i < repeats; i++)
    for (const [team, opponent] of cells) {
      const pair = [team, opponent, i].join('-');
      for (const side of ['p1', 'p2'] as const)
        for (const pilot of pilots)
          for (const arm of arms) {
            plan.push({
              id: [seed, pair, side, pilot, arm].join('-'),
              pair,
              side,
              pilot,
              arm,
              team,
              opponent,
              seed: deriveBattleSeed(seed, pair),
              pilotSeed: deriveSeed(seed, pair, 'pilot'),
              opponentSeed: deriveSeed(seed, pair, 'opponent'),
            });
          }
    }
  return plan;
}
type Slot = ReturnType<typeof buildPlan>[number];
type Game = Slot & { score: number | null };
export function analyse(plan: Slot[], games: Game[]) {
  if (!plan.length || games.length !== plan.length) return null;
  const map = new Map(games.map((g) => [g.id, g]));
  if (map.size !== plan.length) return null;
  const scores = new Map<string, Map<string, number>>();
  for (const s of plan) {
    const g = map.get(s.id);
    if (
      !g ||
      g.score === null ||
      ![0, 0.5, 1].includes(g.score) ||
      Object.keys(s).some((k) => JSON.stringify(s[k as keyof Slot]) !== JSON.stringify(g[k as keyof Slot]))
    )
      return null;
    const key = s.pilot + '/' + s.arm;
    const m = scores.get(key) ?? new Map<string, number>();
    m.set(s.pair, (m.get(s.pair) ?? 0) + g.score / 2);
    scores.set(key, m);
  }
  const base = scores.get('balance/original')!;
  return Object.fromEntries(
    [...scores].map(([key, m]) => {
      const pairs = [...m.keys()];
      const diff = (ps: string[], against = base) =>
        pairedInterval(ps.map((p) => m.get(p)! - against.get(p)!));
      const setup = pairs.filter((p) => p.includes('-setup-'));
      const controls = pairs.filter((p) => !setup.includes(p));
      const mean = (ps: string[]) => ps.reduce((n, p) => n + m.get(p)!, 0) / ps.length;
      return [
        key,
        {
          score: mean(pairs),
          setupScore: mean(setup),
          controlScore: mean(controls),
          setup: diff(setup),
          controls: diff(controls),
          withinTeam: diff(pairs, scores.get(key.split('/')[0] + '/original')!),
          vsOrdered: diff(pairs, scores.get(key.split('/')[0] + '/ordered')!),
          pairs: Object.fromEntries(m),
        },
      ];
    }),
  );
}
function teams() {
  const pool = roster();
  for (const name of ['pressure', 'hazards']) {
    const v = validateTeamFile('data/teams/fixtures/gen5-' + name + '.txt');
    const team = assertLegalTeam(v);
    if (team.length !== 6) throw Error('incomplete team ' + name);
    pool[name] = { team, sha256: hash(v.packed) };
  }
  return pool;
}
async function verifyLosses(pool: ReturnType<typeof teams>) {
  const source = readFileSync('data/runs/gen5-setup-probe/results.json');
  const games = JSON.parse(source.toString()) as (ReturnType<typeof setupSchedule>[number] & {
    choices: Record<PlayerId, AcceptedChoice[]>;
    score: number;
    turns: number;
  })[];
  const windows = [];
  const expected = setupSchedule(710621);
  if (games.length !== expected.length) throw Error('probe coverage');
  for (const s of expected) {
    const g = games.find((x) => x.id === s.id);
    if (!g) throw Error('missing game ' + s.id);
    const seat = (id: PlayerId) => ({
      name: id === s.side ? 'Pilot' : 'Opponent',
      team: pool[id === s.side ? 'balance' : s.team]!.team,
      choices: g.choices[id],
    });
    const result = await playbackBattle({
      id: s.id,
      format: 'gen9ou',
      seed: [...s.seed],
      p1: seat('p1'),
      p2: seat('p2'),
    });
    const window = windowAtSetup(result.log, s.side);
    if (
      result.issues.length ||
      g.score !== 0 ||
      result.turns !== g.turns ||
      result.winner !== other(s.side) ||
      !window
    )
      throw Error('playback mismatch ' + s.id);
    windows.push({ id: s.id, ...window });
  }
  return { source: hash(source), windows };
}
function pilot(s: Slot) {
  const base = simulatorSearch.create(s.pilotSeed);
  if (s.arm === 'original') return base;
  if (s.arm === 'ordered') return withRequestOrder(base);
  return new Defence(s.pilotSeed, s.arm === 'defence');
}

async function main(dir: string, seed: number, repeats: number) {
  const pool = teams(),
    plan = buildPlan(seed, repeats);
  const replay = await verifyLosses(pool);
  mkdirSync(dir);
  const files = [
    'scripts/gen5-defence.ts',
    'src/policies/defence.ts',
    'src/policies/request-order.ts',
    'src/policies/search.ts',
    'scripts/gen5-panel.ts',
    'scripts/setup-eval.ts',
    'src/policies/setup-search.ts',
    'data/metagame/2026-09-10/search-prior.json',
  ];
  const versions = plan.map((s) =>
    [pilot(s), opponentFor(s.opponent, s.opponentSeed)].map((p) => p.id + '@' + p.version),
  );
  const manifest = {
    seed,
    repeats,
    plan,
    versions,
    pool,
    replay,
    deadlineMs: 5000,
    simulator: JSON.parse(readFileSync('node_modules/pokemon-showdown/package.json', 'utf8')).version,
    hashes: Object.fromEntries(files.map((f) => [f, hash(readFileSync(f))])),
  };
  writeFileSync(dir + '/manifest.json', JSON.stringify(manifest, null, 2));
  const games: Game[] = [];
  for (const s of plan) {
    const me = observe(pilot(s), s.pilotSeed);
    const opp = observe(opponentFor(s.opponent, s.opponentSeed), s.opponentSeed);
    const seat = (p: PlayerId) =>
      p === s.side
        ? { name: 'Pilot', policy: me.policy, team: pool[s.pilot]!.team }
        : { name: 'Opponent', policy: opp.policy, team: pool[s.team]!.team };
    let outcome: Game & { turns?: number; window?: ReturnType<typeof windowAtSetup>; error?: string };
    try {
      const r = await runBattle({
        id: s.id,
        format: 'gen9ou',
        seed: [...s.seed],
        p1: seat('p1'),
        p2: seat('p2'),
      });
      if (
        !r.winner ||
        r.rejected.p1.length ||
        r.rejected.p2.length ||
        [...me.records, ...opp.records].some((x) => x.fallbackUsed || x.deadlineMissed)
      )
        throw Error('unreliable game');
      outcome = {
        ...s,
        score: r.winner === 'tie' ? 0.5 : Number(r.winner === s.side),
        turns: r.turns,
        window: windowAtSetup(r.log, s.side),
      };
      appendFileSync(dir + '/choices.jsonl', JSON.stringify({ id: s.id, choices: r.choices }) + '\n');
    } catch (e) {
      outcome = { ...s, score: null, error: String(e) };
    }
    appendFileSync(dir + '/games.jsonl', JSON.stringify(outcome) + '\n');
    appendFileSync(
      dir + '/decisions.jsonl',
      JSON.stringify({ id: s.id, pilot: me.records, opponent: opp.records }) + '\n',
    );
    games.push(outcome);
  }
  const summary = analyse(plan, games);
  const report = {
    summary,
    complete: !!summary,
    promoted: false,
    peakKiB: process.resourceUsage().maxRSS,
    failed: games.filter((g) => g.score === null).length,
  };
  writeFileSync(dir + '/report.json', JSON.stringify(report, null, 2));
  if (!summary) process.exitCode = 1;
  console.log({ games: games.length, failed: report.failed, peakKiB: report.peakKiB });
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main(process.argv[2]!, Number(process.argv[3]), Number(process.argv[4]));
