import { createHash } from 'node:crypto';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { deriveBattleSeed, deriveSeed } from '../src/engine/prng.js';
import { playbackBattle, runBattle } from '../src/engine/battle.js';
import { assertLegalTeam, validateTeamText } from '../src/engine/validate.js';
import type { PlayerId, Policy } from '../src/engine/types.js';
import { createMcts, MctsPolicy } from '../src/policies/mcts.js';
import { simulatorSearch } from '../src/policies/search.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import {
  createTeacherMctsPolicy,
  loadOnnxPredictor,
  type NeuralPredictor,
} from '../src/policies/neural-policy.js';
import { withDeadline, type DeadlineRecord } from '../src/policies/deadline.js';
import { pairedInterval } from '../src/report/stats.js';
import { opponentFor } from './setup-eval.js';

export const arms = ['incumbent', 'raw', 'root-only', 'leaf-value-only', 'both'] as const;
type Arm = (typeof arms)[number];
export type PanelScope = 'all' | 'rain' | 'transfer';
const cells = [
  ['offense', 'incumbent'],
  ['balance', 'incumbent'],
  ['stall', 'incumbent'],
  ['rain', 'incumbent'],
  ['screens', 'setup-search'],
  ['bulky', 'setup-search'],
  ['offense', 'setup'],
  ['rain', 'positional'],
] as const;
export const transferCells = [
  ['transfer-bulky-setup', 'setup-search'],
  ['transfer-fast-offense', 'setup'],
  ['transfer-screens', 'setup-search'],
  ['transfer-hazards', 'incumbent'],
  ['transfer-stall', 'incumbent'],
  ['transfer-sun', 'positional'],
] as const;
const REPLY_GUIDED_ARMS = new Set(['reply', 'switch', 'setup', 'tera']);
const budget = { nodes: 8, worlds: 2, maxDepth: 3 };
const deadlineMs = 5000;
const hash = (x: string | Buffer) => createHash('sha256').update(x).digest('hex');

export const schedule = (seed: number, pairs: number) => scheduleFor(seed, pairs, arms);
export function scheduleFor<A extends string>(
  seed: number,
  pairs: number,
  arms: readonly A[],
  scope: PanelScope = 'all',
) {
  if (arms.length < 2 || new Set(arms).size !== arms.length) throw Error('invalid arms');
  if (!Number.isSafeInteger(seed) || !Number.isSafeInteger(pairs) || pairs < 1) throw Error('bad schedule');
  const activeCells = scope === 'transfer' ? transferCells : cells;
  const slots = [];
  for (let n = 0; n < pairs; n++)
    for (const [team, opponent] of activeCells) {
      if (scope === 'rain' && team !== 'rain') continue;
      const pair = team + '-' + opponent + '-' + n;
      for (const side of ['p1', 'p2'] as const)
        for (const arm of arms) {
          slots.push({
            id: [seed, pair, side, arm].join('-'),
            pair,
            team,
            opponent,
            side,
            arm,
            seed: deriveBattleSeed(seed, pair),
            pilotSeed: deriveSeed(seed, pair, 'pilot'),
            opponentSeed: deriveSeed(seed, pair, 'opponent'),
          });
        }
    }
  return slots;
}
type Slot<A extends string = Arm> = ReturnType<typeof scheduleFor<A>>[number];
type Score<A extends string = Arm> = Slot<A> & { score: number | null };
export const compare = (plan: Slot[], records: Score[]) => compareFor(plan, records, arms);
export function compareFor<A extends string>(plan: Slot<A>[], records: Score<A>[], arms: readonly A[]) {
  const found = new Map(records.map((r) => [r.id, r]));
  if (!plan.length || records.length !== plan.length || found.size !== plan.length) return null;
  const orientations = new Set<string>();
  const pairSeeds = new Map<string, string>();
  const sums = new Map<string, Map<A, number>>();
  for (const s of plan) {
    const key = JSON.stringify([s.pair, s.side, s.arm]);
    if (!arms.includes(s.arm) || !['p1', 'p2'].includes(s.side)) return null;
    if (orientations.has(key)) return null;
    orientations.add(key);
    const seeds = JSON.stringify([s.seed, s.pilotSeed, s.opponentSeed, s.team, s.opponent]);
    if (pairSeeds.has(s.pair) && pairSeeds.get(s.pair) !== seeds) return null;
    pairSeeds.set(s.pair, seeds);
    const r = found.get(s.id);
    if (
      !r ||
      r.score === null ||
      ![0, 0.5, 1].includes(r.score) ||
      Object.keys(s).some((k) => JSON.stringify(s[k as keyof Slot]) !== JSON.stringify(r[k as keyof Slot]))
    )
      return null;
    const m = sums.get(s.pair) ?? new Map<A, number>();
    m.set(s.arm, (m.get(s.arm) ?? 0) + r.score / 2);
    sums.set(s.pair, m);
  }
  if (orientations.size !== sums.size * arms.length * 2) return null;
  return Object.fromEntries(
    arms.slice(1).map((a) => [a, pairedInterval([...sums.values()].map((m) => m.get(a)! - m.get(arms[0])!))]),
  );
}

export function roster() {
  const load = (name: string) => readFileSync('data/teams/' + name + '.txt', 'utf8');
  const offense = load('curated/offense'),
    balance = load('curated/balance');
  const bulky = [
    ...balance
      .trim()
      .split(/\n\s*\n/)
      .slice(0, 3),
    ...offense
      .trim()
      .split(/\n\s*\n/)
      .slice(1, 4),
  ].join('\n\n');
  return Object.fromEntries(
    Object.entries({
      offense,
      balance,
      bulky,
      stall: load('curated/stall'),
      screens: load('fixtures/gen5-screens'),
      rain: load('fixtures/gen5-rain'),
    }).map(([name, text]) => {
      const v = validateTeamText(text);
      const team = assertLegalTeam(v);
      if (team.length !== 6) throw Error('invalid team ' + name);
      return [name, { team, sha256: hash(v.packed) }];
    }),
  );
}
export function transferRoster() {
  const load = (name: string) => readFileSync('data/teams/' + name + '.txt', 'utf8');
  const extra = Object.fromEntries(
    Object.entries({
      'transfer-bulky-setup': load('fixtures/gen5-transfer-bulky-setup'),
      'transfer-fast-offense': load('fixtures/gen5-transfer-fast-offense'),
      'transfer-screens': load('fixtures/gen5-transfer-screens'),
      'transfer-hazards': load('fixtures/gen5-transfer-hazards'),
      'transfer-stall': load('fixtures/gen5-transfer-stall'),
      'transfer-sun': load('fixtures/gen5-transfer-sun'),
    }).map(([name, text]) => {
      const v = validateTeamText(text);
      const team = assertLegalTeam(v);
      if (team.length !== 6) throw Error('invalid team ' + name);
      return [name, { team, sha256: hash(v.packed) }];
    }),
  );
  return { ...roster(), ...extra };
}

function pilot(arm: Arm, seed: number, predict: NeuralPredictor) {
  if (arm === 'incumbent') return simulatorSearch.create(seed);
  if (arm === 'raw') return createMcts(seed, budget);
  return createTeacherMctsPolicy(seed, predict, { ...budget, neuralMode: arm });
}
export function observe(inner: Policy, seed: number, limit = deadlineMs) {
  let retired = false;
  const records: Array<
    DeadlineRecord & {
      request: string;
      policyId: string;
      eligibleReplySamples: number;
      reweightedSamples: number;
      replySamples: number;
      simulations: number;
      nodes: number;
      origin: string;
      coverage: MctsPolicy['lastNeuralCoverage'] | null;
    }
  > = [];
  let request = '';
  const wrapped = withDeadline(inner, {
    deadlineMs: limit,
    fallback: positionalHeuristic.create(seed),
    onDecision: (r) => {
      const tree = inner instanceof MctsPolicy ? inner : null;
      retired = r.deadlineMissed;
      records.push({
        ...r,
        request,
        policyId: inner.id,
        eligibleReplySamples: tree?.lastEligibleReplySamples ?? 0,
        reweightedSamples: tree?.lastReweightedSamples ?? 0,
        replySamples: tree?.lastReplySamples ?? 0,
        simulations: tree?.lastSimulations ?? 0,
        nodes: tree?.lastNodes ?? 0,
        origin: (inner as Policy & { lastSource?: string }).lastSource ?? r.source,
        coverage: tree ? structuredClone(tree.lastNeuralCoverage) : null,
      });
    },
  });
  const policy: Policy = {
    id: inner.id,
    version: inner.version,
    async choose(obs, actions) {
      if (retired) throw Error('policy retired');
      request = obs.requestType;
      const result = await wrapped.choose(obs, actions);
      if (retired) throw Error('deadline exceeded, abandoning game');
      return result;
    },
  };
  return { policy, records };
}
const innerIsSearch = (r: { coverage: unknown; policyId: string }) =>
  r.coverage !== null || r.policyId === 'simulator-search';
const pct = (xs: number[], p: number) => xs[Math.ceil(xs.length * p) - 1] ?? null;
function metrics(records: ReturnType<typeof observe>['records']) {
  const latency = records.map((r) => r.latencyMs).sort((a, b) => a - b);
  return {
    decisions: records.length,
    searchedMoves: records.filter((r) => r.request === 'move' && r.origin === 'mcts').length,
    guidedMoves: records.filter((r) => r.replySamples > 0).length,
    eligibleMoves: records.filter((r) => r.eligibleReplySamples > 0).length,
    reweightedMoves: records.filter((r) => r.reweightedSamples > 0).length,
    eligibleReplySamples: records.reduce((n, r) => n + r.eligibleReplySamples, 0),
    reweightedSamples: records.reduce((n, r) => n + r.reweightedSamples, 0),
    replySamples: records.reduce((n, r) => n + r.replySamples, 0),
    p50: pct(latency, 0.5),
    p95: pct(latency, 0.95),
    misses: records.filter((r) => r.deadlineMissed).length,
    fallbacks: records.filter(
      (r) =>
        r.fallbackUsed ||
        r.origin === 'fallback' ||
        (r.request === 'move' && r.origin === 'heuristic' && innerIsSearch(r)),
    ).length,
    errors: records.filter((r) => r.reason === 'policy-error' || r.reason === 'invalid-result').length,
    simulations: records.reduce((n, r) => n + r.simulations, 0),
    root: records.reduce((n, r) => n + (r.coverage?.root.neural ?? 0), 0),
    leaf: records.reduce((n, r) => n + (r.coverage?.leaf.neural ?? 0), 0),
    neuralErrors: records.reduce(
      (n, r) => n + (r.coverage?.root.errors ?? 0) + (r.coverage?.leaf.errors ?? 0),
      0,
    ),
  };
}
async function main(out: string, seed: number, pairs: number) {
  const teams = roster();
  const model = 'data/runs/m9-gen4/model/neural.onnx';
  const sha = hash(readFileSync(model));
  if (sha !== '008dce089b5f1d564442a7c18d8eaf5b844783e54e0c71ce304f6e7586e7dba9')
    throw Error('unexpected checkpoint');
  const predict = await loadOnnxPredictor(model);
  await runPanel(out, seed, pairs, teams, 'balance', arms, model, sha, (a, s) => pilot(a, s, predict));
}

export async function verifyPlayback(
  config: Parameters<typeof runBattle>[0],
  result: Awaited<ReturnType<typeof runBattle>>,
) {
  const seat = (id: PlayerId) => ({
    name: config[id].name,
    team: config[id].team,
    choices: result.choices[id],
  });
  const replay = await playbackBattle({
    id: config.id,
    format: config.format,
    seed: [...config.seed],
    p1: seat('p1'),
    p2: seat('p2'),
  });
  if (
    replay.issues.length ||
    !replay.winner ||
    replay.winner !== result.winner ||
    replay.turns !== result.turns
  )
    throw Error('playback mismatch ' + config.id);
}

export async function runPanel<A extends string>(
  out: string,
  seed: number,
  pairs: number,
  teams: ReturnType<typeof roster>,
  pilotTeam: string,
  arms: readonly A[],
  model: string,
  sha: string,
  makePilot: (arm: A, seed: number, b: typeof budget) => Policy,
  evidence?: { development: string; source: string; parity: number; scope?: PanelScope },
) {
  const plan = scheduleFor(seed, pairs, arms, evidence?.scope);
  const activeCells = evidence?.scope === 'transfer' ? transferCells : cells;
  const versions = Object.fromEntries(
    [...arms.map((a) => makePilot(a, seed, budget)), ...activeCells.map((c) => opponentFor(c[1], seed))].map(
      (p) => [p.id, p.version],
    ),
  );
  const pilots = Object.fromEntries(
    arms.map((arm) => {
      const p = makePilot(arm, seed, budget);
      return [
        arm,
        {
          id: p.id,
          version: p.version,
          mode: p instanceof MctsPolicy && !evidence && arm !== 'raw' ? p.neuralMode : null,
        },
      ];
    }),
  );
  const files = [
    'scripts/gen5-panel.ts',
    ...(evidence
      ? [
          'scripts/gen5-reply-panel.ts',
          'src/policies/gen5-reply.ts',
          'src/policies/defence.ts',
          'src/data/replies.ts',
        ]
      : []),
    'scripts/setup-eval.ts',
    'src/policies/mcts.ts',
    'src/policies/neural-policy.ts',
    'src/policies/deadline.ts',
    'src/policies/search.ts',
  ];
  const code = Object.fromEntries(files.map((path) => [path, hash(readFileSync(path))]));
  const manifest = {
    plan,
    seed,
    pairs,
    budget,
    deadlineMs,
    teams,
    versions,
    model,
    sha,
    pilots,
    code,
    pilotTeam,
    evidence,
    baseline: arms[0],
    teamField: 'opponent',
    deadlineScope: 'both seats',
    fallback: positionalHeuristic.id,
    simulator: JSON.parse(readFileSync('node_modules/pokemon-showdown/package.json', 'utf8')).version,
  };
  mkdirSync(out);
  writeFileSync(out + '/manifest.json', JSON.stringify(manifest, null, 2));
  const games: Score<A>[] = [];
  const stats = new Map<A, ReturnType<typeof observe>['records']>(arms.map((a) => [a, []]));
  const cellStats = new Map<string, ReturnType<typeof observe>['records']>();
  const pilotChoices = new Map<string, string[]>();
  const start = performance.now(),
    cpu = process.cpuUsage();
  for (const slot of plan) {
    const me = observe(makePilot(slot.arm, slot.pilotSeed, budget), slot.pilotSeed);
    const them = observe(opponentFor(slot.opponent, slot.opponentSeed), slot.opponentSeed);
    const seat = (side: PlayerId) =>
      side === slot.side
        ? { name: 'Pilot', policy: me.policy, team: teams[pilotTeam]!.team }
        : { name: 'Opponent', policy: them.policy, team: teams[slot.team]!.team };
    let score: number | null = null,
      turns = 0,
      error: string | null = null,
      rejected = 0;
    try {
      const config: Parameters<typeof runBattle>[0] = {
        id: slot.id,
        format: 'gen9ou',
        seed: [...slot.seed],
        p1: seat('p1'),
        p2: seat('p2'),
      };
      const result = await runBattle(config);
      turns = result.turns;
      rejected = result.rejected.p1.length + result.rejected.p2.length;
      if (rejected || !result.winner) throw Error('rejected choice or unfinished game');
      if (evidence) {
        await verifyPlayback(config, result);
        for (const side of ['p1', 'p2'] as const) {
          const records = side === slot.side ? me.records : them.records;
          if (
            records.length !== result.choices[side].length ||
            records.some((r) => r.deadlineMissed || r.fallbackUsed)
          )
            throw Error('unreliable decision transcript');
        }
        appendFileSync(
          out + '/choices.jsonl',
          JSON.stringify({ id: slot.id, choices: result.choices }) + '\n',
        );
      }
        score = result.winner === 'tie' ? 0.5 : result.winner === slot.side ? 1 : 0;
        pilotChoices.set(
          `${slot.pair}:${slot.side}:${slot.arm}`,
          result.choices[slot.side].map((c) => c.choice),
        );
    } catch (e) {
      error = String(e);
    }
    const game = {
      ...slot,
      score,
      turns,
      error,
      rejected,
      pilotDecisions: me.records.length,
      opponentMetrics: metrics(them.records),
    };
    games.push(game);
    stats.get(slot.arm)!.push(...me.records);
    const cellKey = `${slot.arm}::${slot.team}:${slot.opponent}`;
    const list = cellStats.get(cellKey) ?? [];
    list.push(...me.records);
    cellStats.set(cellKey, list);
    appendFileSync(out + '/games.jsonl', JSON.stringify(game) + '\n');
    appendFileSync(out + '/decisions.jsonl', JSON.stringify({ id: slot.id, records: me.records }) + '\n');
  }
  const covered =
    !evidence ||
    (stats.get('reply' as A)?.some((r) => r.replySamples > 0) &&
      !stats.get('raw' as A)?.some((r) => r.replySamples > 0));
  const comparisons = covered ? compareFor(plan, games, arms) : null;
  const baselineArm = arms[0];
  const countChoiceDiffs = (arm: A, cellFilter?: string) => {
    let gamesWithChoiceChange = 0;
    let changedChosenActions = 0;
    if (arm === baselineArm) return { gamesWithChoiceChange, changedChosenActions };
    for (const g of games) {
      if (g.arm !== arm || g.score === null) continue;
      if (cellFilter && `${g.team}:${g.opponent}` !== cellFilter) continue;
      const base = pilotChoices.get(`${g.pair}:${g.side}:${baselineArm}`);
      const cur = pilotChoices.get(`${g.pair}:${g.side}:${arm}`);
      if (!base || !cur) continue;
      const n = Math.min(base.length, cur.length);
      let firstDiff = -1;
      for (let i = 0; i < n; i++) {
        if (base[i] !== cur[i]) {
          firstDiff = i;
          break;
        }
      }
      if (firstDiff >= 0 || base.length !== cur.length) {
        gamesWithChoiceChange++;
        changedChosenActions++;
      }
    }
    return { gamesWithChoiceChange, changedChosenActions };
  };
  const unevaluableArms: string[] = [];
  const summary = Object.fromEntries(
    arms.map((arm) => {
      const ok = games.filter((g) => g.arm === arm && g.score !== null);
      const m = metrics(stats.get(arm)!);
      const needsReply = Boolean(evidence && REPLY_GUIDED_ARMS.has(arm));
      const evaluable = !needsReply || (m.eligibleReplySamples > 0 && m.reweightedSamples > 0);
      if (!evaluable) unevaluableArms.push(arm);
      const diffs = countChoiceDiffs(arm);
      return [
        arm,
        {
          completed: ok.length,
          score: ok.length ? ok.reduce((n, r) => n + r.score!, 0) / ok.length : null,
          ...m,
          ...diffs,
          evaluable,
          ...(evaluable
            ? {}
            : {
                unevaluableReason:
                  m.eligibleReplySamples === 0 ? 'no-eligible-decisions' : 'zero-reweighted-samples',
              }),
        },
      ];
    }),
  );
  const byCell = Object.fromEntries(
    arms.map((arm) => {
      const entries = activeCells
        .filter(([team]) => evidence?.scope !== 'rain' || team === 'rain')
        .map(([team, opponent]) => {
          const cellId = `${team}:${opponent}`;
          const ok = games.filter((g) => g.arm === arm && g.team === team && g.opponent === opponent && g.score !== null);
          const m = metrics(cellStats.get(`${arm}::${cellId}`) ?? []);
          const needsReply = Boolean(evidence && REPLY_GUIDED_ARMS.has(arm));
          const evaluable = !needsReply || (m.eligibleReplySamples > 0 && m.reweightedSamples > 0);
          return [
            cellId,
            {
              completed: ok.length,
              score: ok.length ? ok.reduce((n, r) => n + r.score!, 0) / ok.length : null,
              replySamples: m.replySamples,
              eligibleReplySamples: m.eligibleReplySamples,
              reweightedSamples: m.reweightedSamples,
              ...countChoiceDiffs(arm, cellId),
              evaluable,
            },
          ];
        });
      return [arm, Object.fromEntries(entries)];
    }),
  );
  const report = {
    summary,
    byCell,
    unevaluableArms,
    comparisons,
    failed: games.filter((g) => g.score === null).length,
    replayVerified: evidence ? games.filter((g) => g.score !== null).length : undefined,
    complete: !!comparisons,
    promoted: false,
    elapsedMs: performance.now() - start,
    cpu: process.cpuUsage(cpu),
    peakKiB: process.resourceUsage().maxRSS,
  };
  writeFileSync(out + '/report.json', JSON.stringify(report, null, 2));
  console.log(report);
  if (!comparisons) process.exitCode = 1;
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main(process.argv[2]!, Number(process.argv[3]), Number(process.argv[4]));
