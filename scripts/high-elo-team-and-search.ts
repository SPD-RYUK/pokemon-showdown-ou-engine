/**
 * Phase 5B:
 *   Part 1 (--task teams): True 1750-Elo Team Selection Tournament — 8 top candidate
 *     teams vs all 20 official Smogon SV OU Sample Teams where BOTH sides are piloted
 *     by `gen5-entity-high-elo-v1-raw` (40 games/team, paired sides).
 *   Part 2 (--task search): Head-to-Head Search Verification — compares
 *     `high-elo-v1 + mcts-128-4w` at neuralValueWeight in {0.0, 0.5, 0.75, 1.0}
 *     directly against `high-elo-v1-raw` across all 20 official Smogon Sample Teams
 *     (40 games/arm, paired sides), proving whether MCTS beats the 1750-Elo raw policy!
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/high-elo-team-and-search.ts --task teams --out data/runs/team-tournament-1750
 *   node --max-old-space-size=512 --import tsx scripts/high-elo-team-and-search.ts --task search --team smogon-d7e975c47e07fd96 --out data/runs/high-elo-search-h2h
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
import { tacticalPositionValue } from '../src/policies/tactical-leaf.js';
import { pairedInterval } from '../src/report/stats.js';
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

const CANDIDATES = [
  'smogon-d7e975c47e07fd96', // Samu Cress BO
  'smogon-7ece44c7dd3fcae9', // Boots Moth + Ting Lu (#8 live ladder)
  'smogon-32a68c103e80a348', // Boots Ghold Hstack
  'smogon-b4e8df08fd0f2cd0', // SD Scor Bootspam Stall
  'smogon-606911ff32de9054', // SD Scor Hstack
  'smogon-79b81439d4495cc2', // TuskHatt Bandnite
  'smogon-6f297b455ff4bc8d', // Garg+Latios Balance
  'champion-balance-v2',     // Previous baseline
];

const SEARCH_ARMS = ['raw', 'mcts-nvw0', 'mcts-nvw05', 'mcts-nvw075', 'mcts-nvw1'] as const;
type SearchArm = (typeof SEARCH_ARMS)[number];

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

function loadTeamById(id: string, samples: SampleTeam[]) {
  if (id === 'champion-balance-v2') {
    return { name: 'champion-balance-v2', team: assertLegalTeam(validateTeamFile('data/teams/champion-balance-v2.txt')) };
  }
  const f = samples.find(s => s.id === id);
  if (!f) throw new Error(`Unknown team ${id}`);
  return { name: f.name, team: assertLegalTeam(validateTeamText(f.exportText, 'gen9ou', f.name)) };
}

async function runTeamWorker(candId: string, modelPath: string, outDir: string, seed: number) {
  const samples = (JSON.parse(readFileSync('data/teams/smogon-samples-2026-12.json', 'utf8')) as { teams: SampleTeam[] }).teams;
  const oppTeams = samples.map(t => ({ ...t, team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)) }));
  const cand = loadTeamById(candId, samples);
  const pred = await loadGen5EntityOnnx(modelPath, { intraOpNumThreads: 1, interOpNumThreads: 1 });

  let wins = 0, losses = 0, draws = 0, errors = 0, turnSum = 0;
  const byArch: Record<string, { w: number; n: number }> = {};
  const t0 = performance.now();

  for (let oIdx = 0; oIdx < oppTeams.length; oIdx++) {
    const opp = oppTeams[oIdx]!;
    const s = seed + oIdx * 100;
    const simSeed: [number, number, number, number] = [s + 1, s + 2, s + 3, s + 4];
    for (const side of ['p1', 'p2'] as const) {
      const p1Pol = new Gen5EntityPolicy(pred, s + 101);
      const p2Pol = new Gen5EntityPolicy(pred, s + 202);
      try {
        const res = await runBattle({
          id: `t1750-${candId}-${opp.id}-${side}`,
          format: 'gen9ou',
          seed: simSeed,
          p1: { name: 'P1', team: side === 'p1' ? cand.team : opp.team, policy: p1Pol },
          p2: { name: 'P2', team: side === 'p2' ? cand.team : opp.team, policy: p2Pol },
        });
        if (!res.winner || res.rejected.p1.length + res.rejected.p2.length > 0) {
          errors++;
        } else {
          turnSum += res.turns;
          const sc = res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
          if (sc === 1) wins++;
          else if (sc === 0) losses++;
          else draws++;
          const a = (byArch[opp.archetype] ??= { w: 0, n: 0 });
          a.w += sc;
          a.n++;
        }
      } catch {
        errors++;
      }
    }
  }
  const completed = wins + losses + draws;
  const winRate = +((wins + 0.5 * draws) / Math.max(1, completed)).toFixed(4);
  const wallSec = +((performance.now() - t0) / 1000).toFixed(1);
  const byArchetype: Record<string, number> = {};
  for (const [k, v] of Object.entries(byArch).sort()) byArchetype[k] = +(v.w / v.n).toFixed(3);
  const resObj = {
    candId,
    candName: cand.name,
    completed,
    errors,
    wins,
    losses,
    draws,
    winRate,
    meanTurns: +(turnSum / Math.max(1, completed)).toFixed(1),
    wallSec,
    byArchetype,
  };
  console.log(`[1750-mirror | ${candId} | ${cand.name}] ${wins}W-${losses}L-${draws}D (${(winRate * 100).toFixed(1)}%) in ${wallSec}s`);
  writeFileSync(join(outDir, `cand-${candId}.json`), JSON.stringify(resObj, null, 2));
}

async function runSearchWorker(arm: SearchArm, teamId: string, modelPath: string, outDir: string, seed: number, nodes: number, worlds: number) {
  const samples = (JSON.parse(readFileSync('data/teams/smogon-samples-2026-12.json', 'utf8')) as { teams: SampleTeam[] }).teams;
  const oppTeams = samples.map(t => ({ ...t, team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)) }));
  const pilotTeam = loadTeamById(teamId, samples);
  const prior2026 = (JSON.parse(readFileSync('data/metagame/2026-11/search-prior-1825.json', 'utf8')) as { species: UsagePrior }).species;
  const pred = await loadGen5EntityOnnx(modelPath, { intraOpNumThreads: 1, interOpNumThreads: 1 });
  const bridge = makeEntityMctsBridge(pred);
  const replyHook = makeNeuralReplyHook(pred);

  const buildPilot = (s: number): Policy => {
    if (arm === 'raw') return new Gen5EntityPolicy(pred, s);
    const nvw = arm === 'mcts-nvw0' ? 0.0 : arm === 'mcts-nvw05' ? 0.5 : arm === 'mcts-nvw075' ? 0.75 : 1.0;
    return createMcts(s, {
      worlds,
      nodes,
      maxDepth: 3,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: nvw === 0.0 ? 'root-only' : 'both',
      neuralValueWeight: nvw,
      tacticalOpponentPrior: true,
      replyFromObservation: replyHook,
      showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
    });
  };

  const rows: Array<Record<string, unknown>> = [];
  const t0 = performance.now();
  for (let oIdx = 0; oIdx < oppTeams.length; oIdx++) {
    const opp = oppTeams[oIdx]!;
    const s = seed + oIdx * 100;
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
      // Strong 1750-Elo raw neural opponent!
      const oppPol = new Gen5EntityPolicy(pred, oppSeed);
      let score: number | null = null;
      let turns = 0;
      let error: string | null = null;
      try {
        const res = await runBattle({
          id: `sh2h-${arm}-${opp.id}-${side}`,
          format: 'gen9ou',
          seed: simSeed,
          p1: { name: 'P1', team: side === 'p1' ? pilotTeam.team : opp.team, policy: side === 'p1' ? pilotWrapped : oppPol },
          p2: { name: 'P2', team: side === 'p2' ? pilotTeam.team : opp.team, policy: side === 'p2' ? pilotWrapped : oppPol },
        });
        turns = res.turns;
        if (!res.winner || res.rejected.p1.length + res.rejected.p2.length > 0) error = 'unfinished_or_rejected';
        else score = res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
      } catch (e) {
        error = String(e);
      }
      lats.sort((a, b) => a - b);
      rows.push({
        arm,
        pairId: opp.id,
        oppName: opp.name,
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
  const wr = +((wins + 0.5 * draws) / Math.max(1, ok.length)).toFixed(4);
  console.log(`[search-h2h | ${arm}] vs high-elo-v1-raw: ${wins}W-${losses}L-${draws}D (${(wr * 100).toFixed(1)}%) in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
  writeFileSync(join(outDir, `arm-${arm}.json`), JSON.stringify(rows, null, 2));
}

function summarizeSearch(outDir: string, teamId: string) {
  const all: Array<{ arm: SearchArm; pairId: string; score: number | null; turns: number; meanLatencyMs: number; p95LatencyMs: number; misses: number; fallbacks: number; error: string | null }> = [];
  for (const arm of SEARCH_ARMS) all.push(...JSON.parse(readFileSync(join(outDir, `arm-${arm}.json`), 'utf8')));
  const pairMap = (arm: SearchArm) => {
    const m = new Map<string, number[]>();
    for (const r of all) {
      if (r.arm !== arm || r.score === null) continue;
      const a = m.get(r.pairId) ?? [];
      a.push(r.score);
      m.set(r.pairId, a);
    }
    const out = new Map<string, number>();
    for (const [k, v] of m) if (v.length === 2) out.set(k, (v[0]! + v[1]!) / 2);
    return out;
  };
  const compare = (a: SearchArm, b: SearchArm) => {
    const pa = pairMap(a), pb = pairMap(b), diffs: number[] = [];
    for (const [k, va] of pa) { const vb = pb.get(k); if (vb !== undefined) diffs.push(va - vb); }
    return pairedInterval(diffs);
  };
  const arms: Record<string, unknown> = {};
  for (const arm of SEARCH_ARMS) {
    const rs = all.filter(r => r.arm === arm);
    const ok = rs.filter(r => r.score !== null && r.error === null);
    arms[arm] = {
      games: rs.length,
      completed: ok.length,
      wins: ok.filter(r => r.score === 1).length,
      losses: ok.filter(r => r.score === 0).length,
      draws: ok.filter(r => r.score === 0.5).length,
      scoreVsHighEloRaw: +(ok.reduce((s, r) => s + r.score!, 0) / Math.max(1, ok.length)).toFixed(4),
      meanTurns: +(ok.reduce((s, r) => s + r.turns, 0) / Math.max(1, ok.length)).toFixed(1),
      meanDecisionMs: +(ok.reduce((s, r) => s + r.meanLatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      p95DecisionMs: +(ok.reduce((s, r) => s + r.p95LatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      misses: rs.reduce((s, r) => s + r.misses, 0),
      fallbacks: rs.reduce((s, r) => s + r.fallbacks, 0),
    };
  }
  const report = {
    teamId,
    opponentPolicy: 'gen5-entity-high-elo-v1-raw (across all 20 official Smogon Sample Teams)',
    arms,
    vsRaw: {
      'mcts-nvw0': compare('mcts-nvw0', 'raw'),
      'mcts-nvw05': compare('mcts-nvw05', 'raw'),
      'mcts-nvw075': compare('mcts-nvw075', 'raw'),
      'mcts-nvw1': compare('mcts-nvw1', 'raw'),
    },
  };
  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
}

async function main() {
  const argv = process.argv.slice(2);
  const get = (k: string, def: string) => { const i = argv.indexOf(`--${k}`); return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : def; };
  const task = get('task', 'teams');
  const modelPath = get('model', 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx');
  const outDir = get('out', task === 'teams' ? 'data/runs/team-tournament-1750' : 'data/runs/high-elo-search-h2h');
  const seed = Number(get('seed', '920100'));
  const teamId = get('team', 'smogon-d7e975c47e07fd96');
  const nodes = Number(get('nodes', '128'));
  const worlds = Number(get('worlds', '4'));
  const worker = get('worker', '');
  mkdirSync(outDir, { recursive: true });

  if (task === 'teams') {
    if (worker) { await runTeamWorker(worker, modelPath, outDir, seed); return; }
    await Promise.all(CANDIDATES.map(cid => new Promise<void>((resolve, reject) => {
      const c = spawn(process.execPath, ['--max-old-space-size=512', '--import', 'tsx', 'scripts/high-elo-team-and-search.ts', '--task', 'teams', '--model', modelPath, '--out', outDir, '--seed', String(seed), '--worker', cid], { stdio: 'inherit' });
      c.on('exit', code => code === 0 ? resolve() : reject(new Error(`team ${cid} exited ${code}`)));
    })));
    const standings = CANDIDATES.map(cid => JSON.parse(readFileSync(join(outDir, `cand-${cid}.json`), 'utf8'))).sort((a, b) => b.winRate - a.winRate);
    writeFileSync(join(outDir, 'report.json'), JSON.stringify({ standings }, null, 2));
    console.log(JSON.stringify({ standings }, null, 2));
  } else {
    if (worker) { await runSearchWorker(worker as SearchArm, teamId, modelPath, outDir, seed, nodes, worlds); return; }
    await Promise.all(SEARCH_ARMS.map(arm => new Promise<void>((resolve, reject) => {
      const c = spawn(process.execPath, ['--max-old-space-size=512', '--import', 'tsx', 'scripts/high-elo-team-and-search.ts', '--task', 'search', '--team', teamId, '--model', modelPath, '--out', outDir, '--seed', String(seed), '--nodes', String(nodes), '--worlds', String(worlds), '--worker', arm], { stdio: 'inherit' });
      c.on('exit', code => code === 0 ? resolve() : reject(new Error(`arm ${arm} exited ${code}`)));
    })));
    summarizeSearch(outDir, teamId);
  }
}

main().catch(err => { console.error(err); process.exit(1); });
