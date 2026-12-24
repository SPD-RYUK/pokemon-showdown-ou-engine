/**
 * Phase 4 Held-Out Transfer Screen Benchmark:
 *   incumbent (frozen simulator-search@1.0.0)
 *   vs rust-mcts (4 worlds x 1,000 iters, custom Rust DUCT MCTS)
 *   vs gen5-entity (standalone Gen5EntityNet ONNX on CPU)
 *   vs rust-mcts+entity (Rust DUCT MCTS + Gen5EntityNet prior blend)
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/gen5-entity-bench.ts <out-dir> [seed=710961] [pairs=2] [modelPath=data/models/gen5-entity-v2/gen5-entity-v2.onnx]
 */
import { createHash } from 'node:crypto';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import type { PlayerId, Policy } from '../src/engine/types.js';
import { withDeadline, type DeadlineRecord } from '../src/policies/deadline.js';
import { Gen5EntityPolicy, loadGen5EntityOnnx } from '../src/policies/gen5-entity.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  RustMctsPolicy,
  createRustMctsPolicy,
} from '../src/policies/rust-mcts.js';
import { simulatorSearch } from '../src/policies/search.js';
import { pairedInterval } from '../src/report/stats.js';
import { compareFor, scheduleFor, transferRoster, verifyPlayback } from './gen5-panel.js';
import { opponentFor } from './setup-eval.js';

export const entityBenchArms = ['incumbent', 'rust-mcts', 'gen5-entity', 'rust-mcts+entity'] as const;
type EntityBenchArm = (typeof entityBenchArms)[number];

const RUST_BUDGET = { worlds: 4, iterations: 1000, maxTimeMs: 250 };
const DEADLINE_MS = 5000;
const ENTITY_PRIOR_WEIGHT = 0.25;
const hash = (x: string | Buffer) => createHash('sha256').update(x).digest('hex');
const pct = (xs: number[], p: number) => xs[Math.ceil(xs.length * p) - 1] ?? null;

function observePilot(inner: Policy, seed: number) {
  let retired = false;
  const records: Array<
    DeadlineRecord & {
      request: string;
      policyId: string;
      origin: string;
      neuralUsed: boolean;
    }
  > = [];
  let request = '';
  const wrapped = withDeadline(inner, {
    deadlineMs: DEADLINE_MS,
    fallback: positionalHeuristic.create(seed),
    onDecision: r => {
      const rust = inner instanceof RustMctsPolicy ? inner : null;
      const ent = inner instanceof Gen5EntityPolicy ? inner : null;
      retired = r.deadlineMissed;
      records.push({
        ...r,
        request,
        policyId: inner.id,
        origin: rust?.lastSource ?? ent?.lastSource ?? r.source,
        neuralUsed: Boolean(rust?.lastNeuralUsed || ent?.lastSource === 'gen5-entity'),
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
    neuralDecisions: records.filter(r => r.neuralUsed).length,
    p50: pct(latency, 0.5),
    p95: pct(latency, 0.95),
    misses: records.filter(r => r.deadlineMissed).length,
    fallbacks: records.filter(r => r.fallbackUsed || r.origin === 'fallback').length,
    errors: records.filter(r => r.reason === 'policy-error' || r.reason === 'invalid-result').length,
  };
}

function pairedArmDiff(
  games: Array<{ pair: string; arm: string; score: number | null }>,
  armA: EntityBenchArm,
  armB: EntityBenchArm,
) {
  const groups = new Map<string, { a: number; b: number; countA: number; countB: number }>();
  for (const g of games) {
    if (g.score === null) continue;
    if (g.arm !== armA && g.arm !== armB) continue;
    const cur = groups.get(g.pair) ?? { a: 0, b: 0, countA: 0, countB: 0 };
    if (g.arm === armA) {
      cur.a += g.score;
      cur.countA++;
    } else {
      cur.b += g.score;
      cur.countB++;
    }
    groups.set(g.pair, cur);
  }
  const diffs: number[] = [];
  for (const v of groups.values()) {
    if (v.countA > 0 && v.countB > 0) {
      diffs.push(v.a / v.countA - v.b / v.countB);
    }
  }
  return pairedInterval(diffs);
}

export async function runEntityTransferBench(
  out: string,
  seed = 710961,
  pairs = 2,
  modelPath = 'data/models/gen5-entity-v2/gen5-entity-v2.onnx',
) {
  const teams = transferRoster();
  const v = validateTeamFile('data/teams/fixtures/gen5-pressure.txt');
  teams.pressure = { team: assertLegalTeam(v), sha256: hash(v.packed) };

  const predictor = await loadGen5EntityOnnx(modelPath);
  const plan = scheduleFor(seed, pairs, entityBenchArms, 'transfer');
  mkdirSync(out, { recursive: true });
  writeFileSync(
    out + '/manifest.json',
    JSON.stringify(
      {
        seed,
        pairs,
        arms: entityBenchArms,
        rustBudget: RUST_BUDGET,
        entityPriorWeight: ENTITY_PRIOR_WEIGHT,
        modelPath,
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
  const stats = new Map<EntityBenchArm, ReturnType<typeof observePilot>['records']>(
    entityBenchArms.map(a => [a, []]),
  );
  const start = performance.now();
  const cpu = process.cpuUsage();

  for (const slot of plan) {
    let rustPolicy: RustMctsPolicy | null = null;
    const pilotInner: Policy =
      slot.arm === 'incumbent'
        ? simulatorSearch.create(slot.pilotSeed)
        : slot.arm === 'rust-mcts'
          ? (rustPolicy = createRustMctsPolicy(slot.pilotSeed, {
              binaryPath: DEFAULT_RUST_CUSTOM_BIN,
              ...RUST_BUDGET,
            }))
          : slot.arm === 'gen5-entity'
            ? new Gen5EntityPolicy(predictor, slot.pilotSeed)
            : (rustPolicy = createRustMctsPolicy(slot.pilotSeed, {
                binaryPath: DEFAULT_RUST_CUSTOM_BIN,
                ...RUST_BUDGET,
                entityPredictor: predictor,
                entityPriorWeight: ENTITY_PRIOR_WEIGHT,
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

  const comparisons = compareFor(plan, games, entityBenchArms);
  const summary = Object.fromEntries(
    entityBenchArms.map(arm => {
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
    pairedComparisons: {
      rustEntityVsRust: pairedArmDiff(games, 'rust-mcts+entity', 'rust-mcts'),
      rustEntityVsIncumbent: pairedArmDiff(games, 'rust-mcts+entity', 'incumbent'),
      entityVsIncumbent: pairedArmDiff(games, 'gen5-entity', 'incumbent'),
    },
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
  await runEntityTransferBench(
    process.argv[2]!,
    process.argv[3] ? Number(process.argv[3]) : 710961,
    process.argv[4] ? Number(process.argv[4]) : 2,
    process.argv[5] ?? 'data/models/gen5-entity-v2/gen5-entity-v2.onnx',
  );
}
