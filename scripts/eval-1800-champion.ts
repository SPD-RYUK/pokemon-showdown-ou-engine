/**
 * Final Independent Confirmation & Untouched Live-Readiness Evaluation (`eval-1800-champion.ts`).
 *
 * Compares 5 arms across fresh paired seeds on either:
 *   - `--pool confirm` (9 unseen `confirmation-opponents-v1.json` archetypes)
 *   - `--pool transfer` (6 untouched `data/teams/fixtures/gen5-transfer-*.txt` live-readiness fixtures)
 *
 * Arms:
 *   1. legacy-incumbent (`simulator-search@1.0.0` piloting `champion-balance-v2`)
 *   2. high-elo-v1-raw (`gen5-entity-high-elo-v1` raw piloting `champion-samu-cress-v3`)
 *   3. samu-rl-v1-raw (`gen5-entity-samu-rl-v1` raw piloting `champion-samu-cress-v3`)
 *   4. high-elo-v1-mcts128 (128/4w calibrated neural MCTS piloting `champion-samu-cress-v3`)
 *   5. samu-rl-v1-mcts128 (128/4w calibrated neural MCTS piloting `champion-samu-cress-v3`)
 *
 * Opponents: 50% `simulator-search` + 50% `gen5-entity-high-elo-v1-raw` (1750-Elo neural opponent!).
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/eval-1800-champion.ts \
 *     --pool confirm --pairs 2 --out data/runs/eval-1800-confirm --seed 970100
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
import { createChampionLadderPolicy } from '../src/policies/champion-mcts.js';
import { createMcts } from '../src/policies/mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { simulatorSearch } from '../src/policies/search.js';
import { tacticalPositionValue, tacticalPositionValueV2 } from '../src/policies/tactical-leaf.js';
import { pairedInterval } from '../src/report/stats.js';
import { makeEntityMctsBridge } from './v2-verify-onnx.js';

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

const ARMS = [
  'legacy-incumbent',
  'high-elo-v1-raw',
  'high-elo-v1-mcts128',
  'high-elo-v1-mcts-v2',
  'high-elo-v1-rust-hybrid',
  'samu-rl-v2-rust-hybrid',
  'high-elo-v1-rust-rerank',
  'gen5-v3-rust-hybrid',
] as const;

type ArmName = (typeof ARMS)[number];

const TRANSFER_FIXTURES = [
  { name: 'transfer-bulky-setup', archetype: 'bulky-setup', file: 'data/teams/fixtures/gen5-transfer-bulky-setup.txt' },
  { name: 'transfer-fast-offense', archetype: 'fast-offense', file: 'data/teams/fixtures/gen5-transfer-fast-offense.txt' },
  { name: 'transfer-hazards', archetype: 'hazard-stack', file: 'data/teams/fixtures/gen5-transfer-hazards.txt' },
  { name: 'transfer-screens', archetype: 'dual-screens', file: 'data/teams/fixtures/gen5-transfer-screens.txt' },
  { name: 'transfer-stall', archetype: 'stall', file: 'data/teams/fixtures/gen5-transfer-stall.txt' },
  { name: 'transfer-sun', archetype: 'sun', file: 'data/teams/fixtures/gen5-transfer-sun.txt' },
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

interface GameRow {
  arm: ArmName;
  pairId: string;
  opponentKind: 'simulator-search' | 'high-elo-raw';
  teamName: string;
  archetype: string;
  side: PlayerId;
  score: number | null;
  turns: number;
  meanLatencyMs: number;
  p95LatencyMs: number;
  maxLatencyMs: number;
  misses: number;
  fallbacks: number;
  rejected: number;
  error: string | null;
}

function loadOpponents(pool: 'confirm' | 'transfer') {
  if (pool === 'transfer') {
    return TRANSFER_FIXTURES.map(t => ({
      name: t.name,
      archetype: t.archetype,
      team: assertLegalTeam(validateTeamFile(t.file)),
    }));
  }
  const doc = JSON.parse(readFileSync('data/teams/confirmation-opponents-v1.json', 'utf8')) as {
    teams: Array<{ name: string; archetype: string; exportText: string }>;
  };
  return doc.teams.map(t => ({
    name: t.name,
    archetype: t.archetype,
    team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
  }));
}

async function runArm(
  arm: ArmName,
  pool: 'confirm' | 'transfer',
  outDir: string,
  seed: number,
  pairs: number,
  shard?: { idx: number; total: number },
) {
  const legacyTeam = assertLegalTeam(validateTeamFile('data/teams/champion-balance-v2.txt'));
  const samuTeam = assertLegalTeam(validateTeamFile('data/teams/champion-samu-cress-v3.txt'));
  const pilotTeam = arm === 'legacy-incumbent' ? legacyTeam : samuTeam;
  const opponents = loadOpponents(pool);
  const prior2026 = (JSON.parse(readFileSync('data/metagame/2026-11/search-prior-1825.json', 'utf8')) as { species: UsagePrior }).species;

  const highEloPred = await loadGen5EntityOnnx('data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx', {
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });

  const buildPilot = (s: number): Policy => {
    if (arm === 'legacy-incumbent') return simulatorSearch.create(s);
    if (arm === 'high-elo-v1-raw') return new Gen5EntityPolicy(highEloPred, s);
    const bridge = makeEntityMctsBridge(highEloPred);
    if (arm === 'high-elo-v1-mcts-v2') {
      return createMcts(s, {
        worlds: 4,
        nodes: 384,
        maxDepth: 4,
        maxSearchMs: 1200,
        neural: bridge.evaluator,
        neuralEncoder: bridge.encoder,
        neuralMode: 'both',
        neuralValueWeight: 1.0,
        tacticalOpponentPrior: true,
        opponentSetupPrior: true,
        smartLeadAndSwitch: true,
        repetitionPenalty: 0.04,
        replyFromObservation: makeNeuralReplyHook(highEloPred),
        showdown: { prior: prior2026, evaluateObservation: tacticalPositionValueV2 },
      });
    }
    return createMcts(s, {
      worlds: 4,
      nodes: 128,
      maxDepth: 3,
      neural: bridge.evaluator,
      neuralEncoder: bridge.encoder,
      neuralMode: 'both',
      neuralValueWeight: 1.0,
      tacticalOpponentPrior: true,
      replyFromObservation: makeNeuralReplyHook(highEloPred),
      showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
    });
  };

  const rows: GameRow[] = [];
  const oppKinds: Array<'simulator-search' | 'high-elo-raw'> = ['simulator-search', 'high-elo-raw'];
  const t0 = performance.now();

  const shardOpponents = shard
    ? opponents.filter((_o, i) => i % shard.total === shard.idx).length
    : opponents.length;
  const totalGames = oppKinds.length * shardOpponents * pairs * 2;
  const shardTag = shard ? ` s${shard.idx}` : '';

  for (const oppKind of oppKinds) {
    for (let tIdx = 0; tIdx < opponents.length; tIdx++) {
      if (shard && tIdx % shard.total !== shard.idx) continue;
      const opp = opponents[tIdx]!;
      for (let p = 0; p < pairs; p++) {
        const pairId = `${oppKind}-${opp.name}-p${p}`;
        const base = seed + (oppKind === 'simulator-search' ? 0 : 100_000) + tIdx * 1000 + p * 37;
        const simSeed: [number, number, number, number] = [base + 1, base + 2, base + 3, base + 4];
        for (const side of ['p1', 'p2'] as const) {
          const pilotSeed = base + (side === 'p1' ? 101 : 202);
          const oppSeed = base + (side === 'p1' ? 303 : 404);
          const lats: number[] = [];
          let misses = 0;
          let fallbacks = 0;
          const pilotRaw: Policy & { close?: () => Promise<void> } =
            arm === 'high-elo-v1-rust-hybrid' ||
            arm === 'samu-rl-v2-rust-hybrid' ||
            arm === 'high-elo-v1-rust-rerank' ||
            arm === 'gen5-v3-rust-hybrid'
              ? await createChampionLadderPolicy(arm, pilotSeed)
              : buildPilot(pilotSeed);
          const pilotWrapped = withDeadline(pilotRaw, {
            deadlineMs: 5000,
            fallback: positionalHeuristic.create(pilotSeed ^ 0x55aa),
            onDecision: r => {
              lats.push(r.latencyMs);
              if (r.deadlineMissed) misses++;
              if (r.fallbackUsed) fallbacks++;
            },
          });
          const oppPol: Policy =
            oppKind === 'simulator-search' ? simulatorSearch.create(oppSeed) : new Gen5EntityPolicy(highEloPred, oppSeed);

          let score: number | null = null;
          let turns = 0;
          let rejected = 0;
          let error: string | null = null;
          try {
            const res = await runBattle({
              id: `e1800-${pool}-${arm}-${pairId}-${side}`,
              format: 'gen9ou',
              seed: simSeed,
              p1: { name: 'P1', team: side === 'p1' ? pilotTeam : opp.team, policy: side === 'p1' ? pilotWrapped : oppPol },
              p2: { name: 'P2', team: side === 'p2' ? pilotTeam : opp.team, policy: side === 'p2' ? pilotWrapped : oppPol },
            });
            turns = res.turns;
            rejected = res.rejected.p1.length + res.rejected.p2.length;
            if (!res.winner || rejected > 0) error = 'unfinished_or_rejected';
            else score = res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
          } catch (e) {
            error = String(e);
          } finally {
            await pilotRaw.close?.().catch(() => {});
          }
          lats.sort((a, b) => a - b);
          const row: GameRow = {
            arm,
            pairId,
            opponentKind: oppKind,
            teamName: opp.name,
            archetype: opp.archetype,
            side,
            score,
            turns,
            meanLatencyMs: lats.length ? +(lats.reduce((a, b) => a + b, 0) / lats.length).toFixed(2) : 0,
            p95LatencyMs: lats.length ? +(lats[Math.floor(lats.length * 0.95)] ?? 0).toFixed(2) : 0,
            maxLatencyMs: lats.length ? +lats[lats.length - 1]!.toFixed(2) : 0,
            misses,
            fallbacks,
            rejected,
            error,
          };
          rows.push(row);
          console.log(`[${arm}${shardTag}] ${rows.length}/${totalGames} ${pairId} ${side} score=${row.score} turns=${row.turns} meanMs=${row.meanLatencyMs}`);
        }
      }
    }
  }
  const ok = rows.filter(r => r.score !== null && r.error === null);
  const wr = +(ok.reduce((s, r) => s + r.score!, 0) / Math.max(1, ok.length)).toFixed(4);
  console.log(`[${pool} | ${arm}${shardTag}] ${ok.length}/${rows.length} score=${(wr * 100).toFixed(1)}% in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
  const outName = shard ? `arm-${arm}-shard${shard.idx}.json` : `arm-${arm}.json`;
  writeFileSync(join(outDir, outName), JSON.stringify(rows, null, 2));
}

function summarize(outDir: string, pool: 'confirm' | 'transfer', selectedArms: readonly ArmName[]) {
  const all: GameRow[] = [];
  for (const arm of selectedArms) all.push(...(JSON.parse(readFileSync(join(outDir, `arm-${arm}.json`), 'utf8')) as GameRow[]));

  const pairMap = (arm: ArmName, filter?: (r: GameRow) => boolean) => {
    const m = new Map<string, number[]>();
    for (const r of all) {
      if (r.arm !== arm || r.score === null || r.error !== null) continue;
      if (filter && !filter(r)) continue;
      const a = m.get(r.pairId) ?? [];
      a.push(r.score);
      m.set(r.pairId, a);
    }
    const out = new Map<string, number>();
    for (const [k, v] of m) if (v.length === 2) out.set(k, (v[0]! + v[1]!) / 2);
    return out;
  };
  const compare = (a: ArmName, b: ArmName, filter?: (r: GameRow) => boolean) => {
    const pa = pairMap(a, filter), pb = pairMap(b, filter), diffs: number[] = [];
    for (const [k, va] of pa) { const vb = pb.get(k); if (vb !== undefined) diffs.push(va - vb); }
    return pairedInterval(diffs);
  };

  const arms: Record<string, unknown> = {};
  for (const arm of selectedArms) {
    const rs = all.filter(r => r.arm === arm);
    const ok = rs.filter(r => r.score !== null && r.error === null);
    const vsSim = ok.filter(r => r.opponentKind === 'simulator-search');
    const vsHigh = ok.filter(r => r.opponentKind === 'high-elo-raw');
    const byArch: Record<string, number> = {};
    for (const arch of [...new Set(ok.map(r => r.archetype))].sort()) {
      const sub = ok.filter(r => r.archetype === arch);
      byArch[arch] = +(sub.reduce((s, r) => s + r.score!, 0) / sub.length).toFixed(4);
    }
    arms[arm] = {
      games: rs.length,
      completed: ok.length,
      errors: rs.length - ok.length,
      wins: ok.filter(r => r.score === 1).length,
      losses: ok.filter(r => r.score === 0).length,
      draws: ok.filter(r => r.score === 0.5).length,
      overallScore: +(ok.reduce((s, r) => s + r.score!, 0) / Math.max(1, ok.length)).toFixed(4),
      vsSimulatorSearch: +(vsSim.reduce((s, r) => s + r.score!, 0) / Math.max(1, vsSim.length)).toFixed(4),
      vsHighEloRaw1750: +(vsHigh.reduce((s, r) => s + r.score!, 0) / Math.max(1, vsHigh.length)).toFixed(4),
      byArchetype: byArch,
      meanTurns: +(ok.reduce((s, r) => s + r.turns, 0) / Math.max(1, ok.length)).toFixed(1),
      meanDecisionMs: +(ok.reduce((s, r) => s + r.meanLatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      p95DecisionMs: +(ok.reduce((s, r) => s + r.p95LatencyMs, 0) / Math.max(1, ok.length)).toFixed(2),
      maxDecisionMs: rs.length ? Math.max(...rs.map(r => r.maxLatencyMs)) : 0,
      rejected: rs.reduce((s, r) => s + r.rejected, 0),
      misses: rs.reduce((s, r) => s + r.misses, 0),
      fallbacks: rs.reduce((s, r) => s + r.fallbacks, 0),
    };
  }

  const pairedComparisons: Record<string, unknown> = {};
  const has = (a: ArmName) => selectedArms.includes(a);
  if (has('high-elo-v1-raw') && has('legacy-incumbent')) {
    pairedComparisons['high-elo-v1-raw_vs_legacy-incumbent'] = compare('high-elo-v1-raw', 'legacy-incumbent');
  }
  if (has('high-elo-v1-mcts128') && has('legacy-incumbent')) {
    pairedComparisons['high-elo-v1-mcts128_vs_legacy-incumbent'] = compare('high-elo-v1-mcts128', 'legacy-incumbent');
  }
  if (has('high-elo-v1-mcts128') && has('high-elo-v1-raw')) {
    pairedComparisons['high-elo-v1-mcts128_vs_high-elo-v1-raw'] = compare('high-elo-v1-mcts128', 'high-elo-v1-raw');
  }
  if (has('high-elo-v1-mcts-v2') && has('high-elo-v1-mcts128')) {
    pairedComparisons['high-elo-v1-mcts-v2_vs_high-elo-v1-mcts128'] = compare('high-elo-v1-mcts-v2', 'high-elo-v1-mcts128');
  }
  if (has('high-elo-v1-mcts-v2') && has('legacy-incumbent')) {
    pairedComparisons['high-elo-v1-mcts-v2_vs_legacy-incumbent'] = compare('high-elo-v1-mcts-v2', 'legacy-incumbent');
  }
  if (has('high-elo-v1-rust-hybrid') && has('high-elo-v1-mcts128')) {
    pairedComparisons['high-elo-v1-rust-hybrid_vs_high-elo-v1-mcts128'] = compare('high-elo-v1-rust-hybrid', 'high-elo-v1-mcts128');
  }
  if (has('high-elo-v1-rust-hybrid') && has('high-elo-v1-mcts-v2')) {
    pairedComparisons['high-elo-v1-rust-hybrid_vs_high-elo-v1-mcts-v2'] = compare('high-elo-v1-rust-hybrid', 'high-elo-v1-mcts-v2');
  }
  if (has('samu-rl-v2-rust-hybrid') && has('high-elo-v1-rust-hybrid')) {
    pairedComparisons['samu-rl-v2-rust-hybrid_vs_high-elo-v1-rust-hybrid'] = compare('samu-rl-v2-rust-hybrid', 'high-elo-v1-rust-hybrid');
  }
  if (has('samu-rl-v2-rust-hybrid') && has('high-elo-v1-mcts128')) {
    pairedComparisons['samu-rl-v2-rust-hybrid_vs_high-elo-v1-mcts128'] = compare('samu-rl-v2-rust-hybrid', 'high-elo-v1-mcts128');
  }
  if (has('high-elo-v1-rust-rerank') && has('high-elo-v1-mcts128')) {
    pairedComparisons['high-elo-v1-rust-rerank_vs_high-elo-v1-mcts128'] = compare('high-elo-v1-rust-rerank', 'high-elo-v1-mcts128');
  }
  if (has('high-elo-v1-rust-rerank') && has('high-elo-v1-mcts-v2')) {
    pairedComparisons['high-elo-v1-rust-rerank_vs_high-elo-v1-mcts-v2'] = compare('high-elo-v1-rust-rerank', 'high-elo-v1-mcts-v2');
  }
  if (has('high-elo-v1-rust-rerank') && has('high-elo-v1-rust-hybrid')) {
    pairedComparisons['high-elo-v1-rust-rerank_vs_high-elo-v1-rust-hybrid'] = compare('high-elo-v1-rust-rerank', 'high-elo-v1-rust-hybrid');
  }
  if (has('gen5-v3-rust-hybrid') && has('high-elo-v1-rust-hybrid')) {
    pairedComparisons['gen5-v3-rust-hybrid_vs_high-elo-v1-rust-hybrid'] = compare('gen5-v3-rust-hybrid', 'high-elo-v1-rust-hybrid');
  }
  if (has('gen5-v3-rust-hybrid') && has('high-elo-v1-mcts128')) {
    pairedComparisons['gen5-v3-rust-hybrid_vs_high-elo-v1-mcts128'] = compare('gen5-v3-rust-hybrid', 'high-elo-v1-mcts128');
  }

  const report = {
    pool,
    arms,
    pairedComparisons,
  };
  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
}

async function main() {
  const argv = process.argv.slice(2);
  const get = (k: string, def: string) => { const i = argv.indexOf(`--${k}`); return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : def; };
  const pool = get('pool', 'confirm') as 'confirm' | 'transfer';
  const outDir = get('out', `data/runs/eval-1800-${pool}`);
  const pairs = Number(get('pairs', '2'));
  const seed = Number(get('seed', pool === 'confirm' ? '970100' : '980100'));
  const singleArm = get('arm', '');
  const shardArg = get('shard', '');
  const mergeArm = get('merge-arm', '');
  const shardsCount = Number(get('shards', '0'));
  const armsArg = get('arms', '');
  const selectedArms: ArmName[] = armsArg
    ? (armsArg.split(',').map(s => s.trim()).filter(Boolean) as ArmName[])
    : [...ARMS];
  mkdirSync(outDir, { recursive: true });

  if (mergeArm && shardsCount > 0) {
    const merged: GameRow[] = [];
    for (let i = 0; i < shardsCount; i++) {
      const part = JSON.parse(readFileSync(join(outDir, `arm-${mergeArm}-shard${i}.json`), 'utf8')) as GameRow[];
      merged.push(...part);
    }
    writeFileSync(join(outDir, `arm-${mergeArm}.json`), JSON.stringify(merged, null, 2));
    summarize(outDir, pool, selectedArms);
    return;
  }

  if (singleArm) {
    let shard: { idx: number; total: number } | undefined;
    if (shardArg) {
      const [idxStr, totalStr] = shardArg.split('/');
      const idx = Number(idxStr);
      const total = Number(totalStr);
      if (!Number.isInteger(idx) || !Number.isInteger(total) || idx < 0 || total < 1 || idx >= total) {
        throw new Error(`Invalid --shard ${shardArg}, expected idx/total`);
      }
      shard = { idx, total };
    }
    await runArm(singleArm as ArmName, pool, outDir, seed, pairs, shard);
    return;
  }

  await Promise.all(
    selectedArms.map(arm => new Promise<void>((resolve, reject) => {
      const c = spawn(process.execPath, [
        '--max-old-space-size=512', '--import', 'tsx', 'scripts/eval-1800-champion.ts',
        '--pool', pool, '--out', outDir, '--pairs', String(pairs), '--seed', String(seed), '--arm', arm,
      ], { stdio: 'inherit' });
      c.on('exit', code => code === 0 ? resolve() : reject(new Error(`arm ${arm} exited ${code}`)));
    })),
  );
  summarize(outDir, pool, selectedArms);
}

main().catch(err => { console.error(err); process.exit(1); });
