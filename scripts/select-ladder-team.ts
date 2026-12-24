/**
 * Phase 5: Data-Driven Championship Team Selection Tournament.
 *
 * Evaluates top official Smogon SV OU Sample Teams (including #8 live ladder
 * `Boots Moth + Ting-Lu`) + `champion-balance-v2` against all 20 official
 * Smogon SV OU Sample Teams piloted by `simulator-search`, using either:
 *   - `--mode raw` (fast Stage 1 screen across all 7 candidates)
 *   - `--mode mcts` (Stage 2 finalist confirmation with 128-sim/4-world calibrated neural MCTS)
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/select-ladder-team.ts \
 *     --model data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx \
 *     --mode raw --out data/runs/team-tournament-stage1
 */
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { UsagePrior } from '../src/data/usage.js';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import { withDeadline } from '../src/policies/deadline.js';
import { encodeShowdownObservation } from '../src/policies/gen5-entity-features.js';
import { Gen5EntityPolicy, loadGen5EntityOnnx, type Gen5EntityPredictor } from '../src/policies/gen5-entity.js';
import { createMcts } from '../src/policies/mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { simulatorSearch } from '../src/policies/search.js';
import { tacticalPositionValue } from '../src/policies/tactical-leaf.js';
import { makeEntityMctsBridge } from './v2-verify-onnx.js';

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

interface SampleTeam {
  id: string;
  name: string;
  archetype: string;
  url: string;
  species: string[];
  exportText: string;
}

const DEFAULT_CANDIDATES = [
  'smogon-7ece44c7dd3fcae9', // Boots Moth + Ting Lu (#8 live ladder helicopyer 1813 Elo)
  'smogon-d7e975c47e07fd96', // Samu Cress BO
  'smogon-79b81439d4495cc2', // TuskHatt Bandnite
  'smogon-32a68c103e80a348', // Boots Ghold Hstack
  'smogon-6f297b455ff4bc8d', // Garg+Latios Balance
  'smogon-b4e8df08fd0f2cd0', // SD Scor Bootspam Stall
  'smogon-606911ff32de9054', // SD Scor Hstack
  'champion-balance-v2',     // Current baseline
];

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

function parseArgs(argv: string[]) {
  const get = (k: string, def: string) => {
    const i = argv.indexOf(`--${k}`);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : def;
  };
  const candArg = get('candidates', DEFAULT_CANDIDATES.join(','));
  return {
    modelPath: get('model', 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx'),
    mode: get('mode', 'raw') as 'raw' | 'mcts',
    neuralValueWeight: Number(get('nvw', '0.5')),
    nodes: Number(get('nodes', '128')),
    worlds: Number(get('worlds', '4')),
    outDir: get('out', 'data/runs/team-tournament-stage1'),
    seed: Number(get('seed', '910100')),
    candidates: candArg.split(',').map(s => s.trim()).filter(Boolean),
    singleCandidate: get('candidate', ''),
  };
}

async function runCandidate(candId: string, cfg: ReturnType<typeof parseArgs>) {
  const samplesDoc = JSON.parse(readFileSync('data/teams/smogon-samples-2026-12.json', 'utf8')) as {
    teams: SampleTeam[];
  };
  const prior2026 = (JSON.parse(readFileSync('data/metagame/2026-11/search-prior-1825.json', 'utf8')) as { species: UsagePrior }).species;
  const oppTeams = samplesDoc.teams.map(t => ({
    ...t,
    team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
  }));

  let candName = candId;
  let candTeam: ReturnType<typeof assertLegalTeam>;
  if (candId === 'champion-balance-v2') {
    candTeam = assertLegalTeam(validateTeamFile('data/teams/champion-balance-v2.txt'));
  } else {
    const found = samplesDoc.teams.find(t => t.id === candId);
    if (!found) throw new Error(`Unknown candidate id: ${candId}`);
    candName = found.name;
    candTeam = assertLegalTeam(validateTeamText(found.exportText, 'gen9ou', found.name));
  }

  const pred = await loadGen5EntityOnnx(cfg.modelPath, { intraOpNumThreads: 1, interOpNumThreads: 1 });
  const bridge = makeEntityMctsBridge(pred);
  const replyHook = makeNeuralReplyHook(pred);

  const buildPilot = (seed: number): Policy => {
    if (cfg.mode === 'raw') return new Gen5EntityPolicy(pred, seed);
    return createMcts(seed, {
      worlds: cfg.worlds,
      nodes: cfg.nodes,
      maxDepth: 3,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: 'both',
      neuralValueWeight: cfg.neuralValueWeight,
      tacticalOpponentPrior: true,
      replyFromObservation: replyHook,
      showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
    });
  };

  const rows: Array<Record<string, unknown>> = [];
  const t0 = performance.now();

  for (let oIdx = 0; oIdx < oppTeams.length; oIdx++) {
    const opp = oppTeams[oIdx]!;
    const s = cfg.seed + oIdx * 100;
    const simSeed: [number, number, number, number] = [s + 1, s + 2, s + 3, s + 4];
    for (const side of ['p1', 'p2'] as const) {
      const pilotSeed = s + (side === 'p1' ? 101 : 202);
      const oppSeed = s + (side === 'p1' ? 303 : 404);
      const lats: number[] = [];
      let misses = 0;
      let fallbacks = 0;
      const pilot = withDeadline(buildPilot(pilotSeed), {
        deadlineMs: 5000,
        fallback: positionalHeuristic.create(pilotSeed ^ 0x55aa),
        onDecision: r => {
          lats.push(r.latencyMs);
          if (r.deadlineMissed) misses++;
          if (r.fallbackUsed) fallbacks++;
        },
      });
      const oppPol = simulatorSearch.create(oppSeed);
      let score: number | null = null;
      let turns = 0;
      let error: string | null = null;
      try {
        const res = await runBattle({
          id: `tourn-${cfg.mode}-${candId}-${opp.id}-${side}`,
          format: 'gen9ou',
          seed: simSeed,
          p1: { name: 'P1', team: side === 'p1' ? candTeam : opp.team, policy: side === 'p1' ? pilot : oppPol },
          p2: { name: 'P2', team: side === 'p2' ? candTeam : opp.team, policy: side === 'p2' ? pilot : oppPol },
        });
        turns = res.turns;
        if (!res.winner || res.rejected.p1.length + res.rejected.p2.length > 0) error = 'unfinished_or_rejected';
        else score = res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
      } catch (e) {
        error = String(e);
      }
      lats.sort((a, b) => a - b);
      rows.push({
        candId,
        candName,
        oppId: opp.id,
        oppName: opp.name,
        oppArchetype: opp.archetype,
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

  const ok = rows.filter(r => r.score !== null && r.error === null);
  const wins = ok.filter(r => r.score === 1).length;
  const losses = ok.filter(r => r.score === 0).length;
  const draws = ok.filter(r => r.score === 0.5).length;
  const winRate = +(ok.reduce((s, r) => s + Number(r.score), 0) / Math.max(1, ok.length)).toFixed(4);
  const wallSec = +((performance.now() - t0) / 1000).toFixed(1);
  console.log(`[${candId} | ${candName}] ${wins}W-${losses}L-${draws}D (${(winRate * 100).toFixed(1)}%) in ${wallSec}s`);
  writeFileSync(join(cfg.outDir, `cand-${candId}.json`), JSON.stringify({ candId, candName, wins, losses, draws, winRate, wallSec, rows }, null, 2));
}

function summarize(cfg: ReturnType<typeof parseArgs>) {
  const standings = cfg.candidates.map(cid => {
    const d = JSON.parse(readFileSync(join(cfg.outDir, `cand-${cid}.json`), 'utf8')) as {
      candId: string;
      candName: string;
      wins: number;
      losses: number;
      draws: number;
      winRate: number;
      wallSec: number;
      rows: Array<{ oppArchetype: string; score: number | null; turns: number; meanLatencyMs: number; misses: number; fallbacks: number; error: string | null }>;
    };
    const ok = d.rows.filter(r => r.score !== null && r.error === null);
    const byArch: Record<string, number> = {};
    for (const arch of [...new Set(ok.map(r => r.oppArchetype))].sort()) {
      const sub = ok.filter(r => r.oppArchetype === arch);
      byArch[arch] = +(sub.reduce((s, r) => s + r.score!, 0) / sub.length).toFixed(3);
    }
    return {
      candId: d.candId,
      candName: d.candName,
      games: d.rows.length,
      completed: ok.length,
      wins: d.wins,
      losses: d.losses,
      draws: d.draws,
      winRate: d.winRate,
      meanTurns: +(ok.reduce((s, r) => s + r.turns, 0) / Math.max(1, ok.length)).toFixed(1),
      meanDecisionMs: +(ok.reduce((s, r) => s + r.meanLatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      misses: d.rows.reduce((s, r) => s + r.misses, 0),
      fallbacks: d.rows.reduce((s, r) => s + r.fallbacks, 0),
      byArchetype: byArch,
    };
  });
  standings.sort((a, b) => b.winRate - a.winRate);
  const report = { mode: cfg.mode, modelPath: cfg.modelPath, neuralValueWeight: cfg.neuralValueWeight, standings };
  writeFileSync(join(cfg.outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  mkdirSync(cfg.outDir, { recursive: true });
  if (cfg.singleCandidate) {
    await runCandidate(cfg.singleCandidate, cfg);
    return;
  }
  await Promise.all(
    cfg.candidates.map(
      cid =>
        new Promise<void>((resolve, reject) => {
          const child = spawn(
            process.execPath,
            [
              '--max-old-space-size=512',
              '--import',
              'tsx',
              'scripts/select-ladder-team.ts',
              '--model',
              cfg.modelPath,
              '--mode',
              cfg.mode,
              '--nvw',
              String(cfg.neuralValueWeight),
              '--nodes',
              String(cfg.nodes),
              '--worlds',
              String(cfg.worlds),
              '--out',
              cfg.outDir,
              '--seed',
              String(cfg.seed),
              '--candidate',
              cid,
            ],
            { stdio: 'inherit' },
          );
          child.on('exit', code => (code === 0 ? resolve() : reject(new Error(`cand ${cid} exited ${code}`))));
        }),
    ),
  );
  summarize(cfg);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
