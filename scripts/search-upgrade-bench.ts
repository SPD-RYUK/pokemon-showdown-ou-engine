/**
 * Phase 2 Search Upgrade Benchmark:
 * Compare 5 pilot configurations piloting `champion-balance-v2` against
 * strong `simulator-search` opposition across all 9 independent confirmation archetypes
 * (18 side-swapped pairs = 36 games per arm):
 *   1. incumbent (`simulator-search@1.0.0`, 2026-08 prior)
 *   2. clean-v0-mcts-old (128/4w, neuralMode='both', old 2026-08 prior)
 *   3. clean-v0-mcts-tactical (128/4w, neuralMode='root-only', tacticalPositionValue, tacticalOpponentPrior, 2026-11 1825+ prior)
 *   4. clean-v0-mcts-valuev1 (128/4w, neuralMode='root-only', 0.5*tactical + 0.5*value-v1, tacticalOpponentPrior, 2026-11 1825+ prior)
 *   5. tactical-mcts-unguided (128/4w, no neural, tacticalPositionValue, tacticalOpponentPrior, 2026-11 1825+ prior)
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/search-upgrade-bench.ts --out data/runs/search-upgrade-v1
 */
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { extractValueFeatures } from '../src/data/value.js';
import type { UsagePrior } from '../src/data/usage.js';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import { withDeadline } from '../src/policies/deadline.js';
import { encodeShowdownObservation } from '../src/policies/gen5-entity-features.js';
import { loadGen5EntityOnnx, type Gen5EntityPredictor } from '../src/policies/gen5-entity.js';
import { createMcts } from '../src/policies/mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { simulatorSearch } from '../src/policies/search.js';
import { tacticalPositionValue } from '../src/policies/tactical-leaf.js';
import { parseValueModel, predictWinProbability } from '../src/policies/value-model.js';
import { pairedInterval } from '../src/report/stats.js';
import { makeEntityMctsBridge } from './v2-verify-onnx.js';

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

const ARMS = [
  'incumbent',
  'clean-v0-mcts-old',
  'clean-v0-mcts-tactical',
  'clean-v0-mcts-valuev1',
  'tactical-mcts-unguided',
] as const;

type ArmName = (typeof ARMS)[number];

interface Row {
  arm: ArmName;
  pairId: string;
  archetype: string;
  side: PlayerId;
  score: number | null;
  turns: number;
  meanLatencyMs: number;
  p95LatencyMs: number;
  misses: number;
  fallbacks: number;
  error: string | null;
}

function makeNeuralReplyHook(predictor: Gen5EntityPredictor) {
  const dummy: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Tackle' }];
  return {
    setup: SETUP_MOVES,
    predict: async (obs: Observation): Promise<number[] | null> => {
      if (!obs.self.active[0] || !obs.opponent.active[0]) return null;
      const enc = encodeShowdownObservation(obs, dummy);
      const out = await predictor(enc);
      return out.reply ? [out.reply[0], out.reply[1], out.reply[2]] : null;
    },
  };
}

async function runArm(arm: ArmName, outDir: string, seed: number, pairsPerArch: number) {
  const champTeam = assertLegalTeam(validateTeamFile('data/teams/champion-balance-v2.txt'));
  const pool = JSON.parse(readFileSync('data/teams/confirmation-opponents-v1.json', 'utf8')) as {
    teams: Array<{ name: string; archetype: string; exportText: string }>;
  };
  const oppTeams = pool.teams.map(t => ({
    name: t.name,
    archetype: t.archetype,
    team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
  }));

  const prior2026 = (JSON.parse(readFileSync('data/metagame/2026-11/search-prior-1825.json', 'utf8')) as { species: UsagePrior }).species;
  const valModel = parseValueModel(JSON.parse(readFileSync('data/metagame/2026-09-10/value-v1.json', 'utf8')));
  const blendedValueEval = (obs: Observation): number => {
    const tac = tacticalPositionValue(obs);
    const v1 = 2 * predictWinProbability(valModel, extractValueFeatures(obs)) - 1;
    return 0.5 * tac + 0.5 * v1;
  };

  const pred = await loadGen5EntityOnnx('data/models/gen5-entity-clean-v0/gen5-entity-clean-v0.onnx', {
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });

  const buildPilot = (pilotSeed: number): Policy => {
    if (arm === 'incumbent') return simulatorSearch.create(pilotSeed);
    if (arm === 'tactical-mcts-unguided') {
      return createMcts(pilotSeed, {
        worlds: 4,
        nodes: 128,
        maxDepth: 3,
        tacticalOpponentPrior: true,
        showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
      });
    }
    const bridge = makeEntityMctsBridge(pred);
    const replyHook = makeNeuralReplyHook(pred);
    if (arm === 'clean-v0-mcts-old') {
      return createMcts(pilotSeed, {
        worlds: 4,
        nodes: 128,
        maxDepth: 3,
        neural: bridge.evaluator,
        neuralEncoder: bridge.encoder,
        neuralMode: 'both',
        replyFromObservation: replyHook,
      });
    }
    if (arm === 'clean-v0-mcts-tactical') {
      return createMcts(pilotSeed, {
        worlds: 4,
        nodes: 128,
        maxDepth: 3,
        neural: bridge.evaluator,
        neuralEncoder: bridge.encoder,
        neuralMode: 'root-only',
        tacticalOpponentPrior: true,
        replyFromObservation: replyHook,
        showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
      });
    }
    return createMcts(pilotSeed, {
      worlds: 4,
      nodes: 128,
      maxDepth: 3,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: 'root-only',
      tacticalOpponentPrior: true,
      replyFromObservation: replyHook,
      showdown: { prior: prior2026, evaluateObservation: blendedValueEval },
    });
  };

  const rows: Row[] = [];
  const t0 = performance.now();

  for (let tIdx = 0; tIdx < oppTeams.length; tIdx++) {
    const opp = oppTeams[tIdx]!;
    for (let p = 0; p < pairsPerArch; p++) {
      const pairId = `${opp.archetype}-p${p}`;
      const s = seed + tIdx * 1000 + p * 37;
      const simSeed: [number, number, number, number] = [s + 1, s + 2, s + 3, s + 4];
      for (const side of ['p1', 'p2'] as const) {
        const pilotSeed = s + (side === 'p1' ? 101 : 202);
        const oppSeed = s + (side === 'p1' ? 303 : 404);
        const lats: number[] = [];
        let misses = 0;
        let fallbacks = 0;
        const pilotWrapped = withDeadline(buildPilot(pilotSeed), {
          deadlineMs: 5000,
          fallback: positionalHeuristic.create(pilotSeed ^ 0x55aa),
          onDecision: r => {
            lats.push(r.latencyMs);
            if (r.deadlineMissed) misses++;
            if (r.fallbackUsed) fallbacks++;
          },
        });
        const oppPolicy = simulatorSearch.create(oppSeed);
        let score: number | null = null;
        let turns = 0;
        let error: string | null = null;
        try {
          const res = await runBattle({
            id: `sub-${arm}-${pairId}-${side}`,
            format: 'gen9ou',
            seed: simSeed,
            p1: { name: 'P1', team: side === 'p1' ? champTeam : opp.team, policy: side === 'p1' ? pilotWrapped : oppPolicy },
            p2: { name: 'P2', team: side === 'p2' ? champTeam : opp.team, policy: side === 'p2' ? pilotWrapped : oppPolicy },
          });
          turns = res.turns;
          if (!res.winner || res.rejected.p1.length + res.rejected.p2.length > 0) {
            error = 'unfinished_or_rejected';
          } else {
            score = res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
          }
        } catch (e) {
          error = String(e);
        }
        lats.sort((a, b) => a - b);
        rows.push({
          arm,
          pairId,
          archetype: opp.archetype,
          side,
          score,
          turns,
          meanLatencyMs: lats.length ? +(lats.reduce((a, b) => a + b, 0) / lats.length).toFixed(2) : 0,
          p95LatencyMs: lats.length ? +(lats[Math.floor(lats.length * 0.95)] ?? 0).toFixed(2) : 0,
          misses,
          fallbacks,
          error,
        });
      }
    }
  }
  const wallSec = +((performance.now() - t0) / 1000).toFixed(1);
  console.log(`[${arm}] finished ${rows.length} games in ${wallSec}s`);
  writeFileSync(join(outDir, `arm-${arm}.json`), JSON.stringify(rows, null, 2));
}

function summarize(outDir: string) {
  const all: Row[] = [];
  for (const arm of ARMS) {
    all.push(...(JSON.parse(readFileSync(join(outDir, `arm-${arm}.json`), 'utf8')) as Row[]));
  }
  const pairScore = (arm: ArmName) => {
    const m = new Map<string, number[]>();
    for (const r of all) {
      if (r.arm !== arm || r.score === null) continue;
      const arr = m.get(r.pairId) ?? [];
      arr.push(r.score);
      m.set(r.pairId, arr);
    }
    const out = new Map<string, number>();
    for (const [k, v] of m) if (v.length === 2) out.set(k, (v[0]! + v[1]!) / 2);
    return out;
  };
  const compare = (a: ArmName, b: ArmName) => {
    const pa = pairScore(a);
    const pb = pairScore(b);
    const diffs: number[] = [];
    for (const [k, va] of pa) {
      const vb = pb.get(k);
      if (vb !== undefined) diffs.push(va - vb);
    }
    return pairedInterval(diffs);
  };

  const arms: Record<string, unknown> = {};
  for (const arm of ARMS) {
    const rows = all.filter(r => r.arm === arm);
    const ok = rows.filter(r => r.score !== null && r.error === null);
    arms[arm] = {
      games: rows.length,
      completed: ok.length,
      errors: rows.length - ok.length,
      wins: ok.filter(r => r.score === 1).length,
      losses: ok.filter(r => r.score === 0).length,
      draws: ok.filter(r => r.score === 0.5).length,
      scoreVsSimulatorSearch: +(ok.reduce((s, r) => s + r.score!, 0) / Math.max(1, ok.length)).toFixed(4),
      meanTurns: +(ok.reduce((s, r) => s + r.turns, 0) / Math.max(1, ok.length)).toFixed(1),
      meanDecisionMs: +(ok.reduce((s, r) => s + r.meanLatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      p95DecisionMs: +(ok.reduce((s, r) => s + r.p95LatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      misses: rows.reduce((s, r) => s + r.misses, 0),
      fallbacks: rows.reduce((s, r) => s + r.fallbacks, 0),
    };
  }

  const report = {
    opponentPolicy: 'simulator-search (100% strong opposition across all 9 independent archetypes)',
    arms,
    vsIncumbent: {
      'clean-v0-mcts-old': compare('clean-v0-mcts-old', 'incumbent'),
      'clean-v0-mcts-tactical': compare('clean-v0-mcts-tactical', 'incumbent'),
      'clean-v0-mcts-valuev1': compare('clean-v0-mcts-valuev1', 'incumbent'),
      'tactical-mcts-unguided': compare('tactical-mcts-unguided', 'incumbent'),
    },
    vsOldMcts: {
      'clean-v0-mcts-tactical': compare('clean-v0-mcts-tactical', 'clean-v0-mcts-old'),
      'clean-v0-mcts-valuev1': compare('clean-v0-mcts-valuev1', 'clean-v0-mcts-old'),
      'tactical-mcts-unguided': compare('tactical-mcts-unguided', 'clean-v0-mcts-old'),
    },
  };
  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
}

async function main() {
  const argv = process.argv.slice(2);
  const get = (k: string, def: string) => {
    const i = argv.indexOf(`--${k}`);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : def;
  };
  const outDir = get('out', 'data/runs/search-upgrade-v1');
  const seed = Number(get('seed', '880100'));
  const pairs = Number(get('pairs', '2'));
  const singleArm = get('arm', '');
  mkdirSync(outDir, { recursive: true });

  if (singleArm) {
    await runArm(singleArm as ArmName, outDir, seed, pairs);
    return;
  }

  await Promise.all(
    ARMS.map(
      arm =>
        new Promise<void>((resolve, reject) => {
          const child = spawn(
            process.execPath,
            ['--max-old-space-size=512', '--import', 'tsx', 'scripts/search-upgrade-bench.ts', '--out', outDir, '--seed', String(seed), '--pairs', String(pairs), '--arm', arm],
            { stdio: 'inherit' },
          );
          child.on('exit', code => (code === 0 ? resolve() : reject(new Error(`arm ${arm} exited ${code}`))));
        }),
    ),
  );
  summarize(outDir);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
