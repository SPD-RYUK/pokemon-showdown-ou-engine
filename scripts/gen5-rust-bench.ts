/**
 * Phase 3 Head-to-Head Transfer Screen Benchmark:
 *   raw (8-node Showdown MCTS)
 *   vs rust-mcts (Foul-Play-inspired 4-world x 1,000-iter custom Rust DUCT MCTS)
 *   vs incumbent (frozen simulator-search@1.0.0)
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/gen5-rust-bench.ts <out-dir> <seed> <pairs-per-cell>
 */
import { createHash } from 'node:crypto';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import type { PlayerId, Policy } from '../src/engine/types.js';
import { createMcts, MctsPolicy } from '../src/policies/mcts.js';
import { simulatorSearch } from '../src/policies/search.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { withDeadline, type DeadlineRecord } from '../src/policies/deadline.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  RustMctsPolicy,
  createRustMctsPolicy,
} from '../src/policies/rust-mcts.js';
import { pairedInterval } from '../src/report/stats.js';
import { compareFor, scheduleFor, transferRoster, verifyPlayback } from './gen5-panel.js';
import { opponentFor } from './setup-eval.js';

export const benchArms = ['raw', 'rust-mcts', 'incumbent'] as const;
type BenchArm = (typeof benchArms)[number];

const SHOWDOWN_BUDGET = { nodes: 8, worlds: 2, maxDepth: 3 };
const RUST_BUDGET = { worlds: 4, iterations: 1000, maxTimeMs: 250 };
const DEADLINE_MS = 5000;
const hash = (x: string | Buffer) => createHash('sha256').update(x).digest('hex');

const pct = (xs: number[], p: number) => xs[Math.ceil(xs.length * p) - 1] ?? null;

function observePilot(inner: Policy, seed: number) {
  let retired = false;
  const records: Array<
    DeadlineRecord & {
      request: string;
      policyId: string;
      origin: string;
      rustWorlds: number;
      rustIterations: number;
      rustComputeMs: number;
    }
  > = [];
  let request = '';
  const wrapped = withDeadline(inner, {
    deadlineMs: DEADLINE_MS,
    fallback: positionalHeuristic.create(seed),
    onDecision: r => {
      const rust = inner instanceof RustMctsPolicy ? inner : null;
      const tree = inner instanceof MctsPolicy ? inner : null;
      retired = r.deadlineMissed;
      records.push({
        ...r,
        request,
        policyId: inner.id,
        origin:
          rust?.lastSource ??
          (inner as Policy & { lastSource?: string }).lastSource ??
          r.source,
        rustWorlds: rust?.lastRustWorlds ?? 0,
        rustIterations: rust?.lastRustIterations ?? tree?.lastSimulations ?? 0,
        rustComputeMs: rust?.lastRustComputeMs ?? 0,
      });
    },
  });
  const policy: Policy = {
    id: inner.id,
    version: inner.version,
    async choose(obs, actions) {
      if (retired) throw new Error('policy retired');
      request = obs.requestType;
      const result = await wrapped.choose(obs, actions);
      if (retired) throw new Error('deadline exceeded, abandoning game');
      return result;
    },
  };
  return { policy, records };
}

function summarizeRecords(records: ReturnType<typeof observePilot>['records']) {
  const latency = records.map(r => r.latencyMs).sort((a, b) => a - b);
  return {
    decisions: records.length,
    rustDecisions: records.filter(r => r.origin === 'rust-mcts').length,
    rustIterations: records.reduce((n, r) => n + r.rustIterations, 0),
    rustComputeMs: Number(records.reduce((n, r) => n + r.rustComputeMs, 0).toFixed(1)),
    p50: pct(latency, 0.5),
    p95: pct(latency, 0.95),
    misses: records.filter(r => r.deadlineMissed).length,
    fallbacks: records.filter(r => r.fallbackUsed || r.origin === 'fallback').length,
    errors: records.filter(r => r.reason === 'policy-error' || r.reason === 'invalid-result').length,
  };
}

export async function runRustTransferBench(out: string, seed: number, pairs: number) {
  const teams = transferRoster();
  const v = validateTeamFile('data/teams/fixtures/gen5-pressure.txt');
  teams.pressure = { team: assertLegalTeam(v), sha256: hash(v.packed) };

  const plan = scheduleFor(seed, pairs, benchArms, 'transfer');
  mkdirSync(out);
  writeFileSync(
    out + '/manifest.json',
    JSON.stringify(
      {
        seed,
        pairs,
        arms: benchArms,
        showdownBudget: SHOWDOWN_BUDGET,
        rustBudget: RUST_BUDGET,
        rustBinary: DEFAULT_RUST_CUSTOM_BIN,
        deadlineMs: DEADLINE_MS,
        pilotTeam: 'pressure',
        planCount: plan.length,
      },
      null,
      2,
    ),
  );

  const games: Array<(typeof plan)[number] & { score: number | null; turns: number; error: string | null }> = [];
  const stats = new Map<BenchArm, ReturnType<typeof observePilot>['records']>(benchArms.map(a => [a, []]));
  const start = performance.now();
  const cpu = process.cpuUsage();

  for (const slot of plan) {
    let rustPolicy: RustMctsPolicy | null = null;
    const pilotInner: Policy =
      slot.arm === 'incumbent'
        ? simulatorSearch.create(slot.pilotSeed)
        : slot.arm === 'raw'
          ? createMcts(slot.pilotSeed, SHOWDOWN_BUDGET)
          : (rustPolicy = createRustMctsPolicy(slot.pilotSeed, {
              binaryPath: DEFAULT_RUST_CUSTOM_BIN,
              ...RUST_BUDGET,
            }));

    const me = observePilot(pilotInner, slot.pilotSeed);
    const them = observePilot(opponentFor(slot.opponent, slot.opponentSeed), slot.opponentSeed);
    const seat = (side: PlayerId) =>
      side === slot.side
        ? { name: 'Pilot', policy: me.policy, team: teams.pressure!.team }
        : { name: 'Opponent', policy: them.policy, team: teams[slot.team]!.team };

    let score: number | null = null;
    let turns = 0;
    let error: string | null = null;
    try {
      const config = {
        id: slot.id,
        format: 'gen9ou',
        seed: [...slot.seed] as [number, number, number, number],
        p1: seat('p1'),
        p2: seat('p2'),
      };
      const result = await runBattle(config);
      turns = result.turns;
      const rejected = result.rejected.p1.length + result.rejected.p2.length;
      if (rejected || !result.winner) throw new Error('rejected choice or unfinished game');
      await verifyPlayback(config, result);
      score = result.winner === 'tie' ? 0.5 : result.winner === slot.side ? 1 : 0;
    } catch (e) {
      error = String(e);
    } finally {
      if (rustPolicy) await rustPolicy.close();
    }

    const game = { ...slot, score, turns, error };
    games.push(game);
    stats.get(slot.arm)!.push(...me.records);
    appendFileSync(out + '/games.jsonl', JSON.stringify(game) + '\n');
  }

  const comparisons = compareFor(plan, games, benchArms);
  // Also compute paired interval of rust-mcts directly vs incumbent.
  const rustVsIncumbentPairs: number[] = [];
  const pairGroups = new Map<string, { rust: number; incumbent: number }>();
  for (const g of games) {
    if (g.score === null) continue;
    if (g.arm !== 'rust-mcts' && g.arm !== 'incumbent') continue;
    const cur = pairGroups.get(g.pair) ?? { rust: 0, incumbent: 0 };
    if (g.arm === 'rust-mcts') cur.rust += g.score / 2;
    else cur.incumbent += g.score / 2;
    pairGroups.set(g.pair, cur);
  }
  for (const vPair of pairGroups.values()) rustVsIncumbentPairs.push(vPair.rust - vPair.incumbent);

  const summary = Object.fromEntries(
    benchArms.map(arm => {
      const ok = games.filter(g => g.arm === arm && g.score !== null);
      return [
        arm,
        {
          completed: ok.length,
          score: ok.length ? ok.reduce((n, r) => n + r.score!, 0) / ok.length : null,
          ...summarizeRecords(stats.get(arm)!),
        },
      ];
    }),
  );

  const report = {
    summary,
    comparisons,
    rustVsIncumbent: pairedInterval(rustVsIncumbentPairs),
    failed: games.filter(g => g.score === null).length,
    complete: !!comparisons,
    elapsedMs: performance.now() - start,
    cpu: process.cpuUsage(cpu),
    peakKiB: process.resourceUsage().maxRSS,
  };
  writeFileSync(out + '/report.json', JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  if (!comparisons) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await runRustTransferBench(process.argv[2]!, Number(process.argv[3]), Number(process.argv[4]));
}
