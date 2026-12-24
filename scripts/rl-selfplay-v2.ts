/**
 * Phase 6: Team-Specialized RL Self-Play Generator (`champion-samu-cress-v3`).
 *
 * Pilots frozen `champion-samu-cress-v3` (`Samu Cress BO`) with `gen5-entity-high-elo-v1`
 * + calibrated 128-sim/4-world/depth-3 Showdown MCTS (`neuralMode='both'`, `neuralValueWeight=1.0`,
 * `tacticalOpponentPrior=true`, `2026-11` 1825+ prior, `replyFromObservation`) against a
 * 47-team competitive meta pool (20 official Smogon SV OU Sample Teams + 27 RL opponents)
 * with strong opponent policy mix:
 *   - 60% `high-elo-v1-raw` (1750-Elo neural opposition!)
 *   - 25% `simulator-search` (1-turn tactical lookahead)
 *   - 15% `tactical-mcts-64` (deep search opposition)
 *
 * Strictly resumable, 6-worker sharded, zero hidden leakage, verified search visit targets.
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/rl-selfplay-v2.ts \
 *     --out data/runs/samu-rl-iter1-360 --battles 360 --nodes 128 --worlds 4 --seed 950100 --workers 6
 */
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import Showdown from 'pokemon-showdown';
import type { UsagePrior } from '../src/data/usage.js';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import { ACTION_DIM, GEN5_ENTITY_SCHEMA_VERSION, encodeShowdownObservation } from '../src/policies/gen5-entity-features.js';
import { Gen5EntityPolicy, loadGen5EntityOnnx, type Gen5EntityPredictor } from '../src/policies/gen5-entity.js';
import { createMcts } from '../src/policies/mcts.js';
import { createRustMctsPolicy, type RustMctsPolicy } from '../src/policies/rust-mcts.js';
import { simulatorSearch } from '../src/policies/search.js';
import { tacticalPositionValue, tacticalPositionValueV2 } from '../src/policies/tactical-leaf.js';
import { parsePublicTurnActions } from './gen5-showdown-datagen.js';
import { makeEntityMctsBridge } from './v2-verify-onnx.js';

const { Dex } = Showdown;

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

function isSetupMove(moveName: string): boolean {
  const m = Dex.moves.get(moveName);
  if (!m?.exists || m.category !== 'Status') return false;
  if (m.boosts && Object.values(m.boosts).some(v => Number(v) > 0)) return true;
  if (m.self?.boosts && Object.values(m.self.boosts).some(v => Number(v) > 0)) return true;
  return false;
}

function sha256File(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex');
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

function parseArgs(argv: string[]) {
  const get = (k: string, def: string) => {
    const i = argv.indexOf(`--${k}`);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : def;
  };
  return {
    modelPath: get('model', 'data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx'),
    championManifest: get('champion', 'data/teams/champion-samu-cress-v3.json'),
    priorPath: get('prior', 'data/metagame/2026-11/search-prior-1825.json'),
    outDir: get('out', 'data/runs/samu-rl-iter1-360'),
    battles: Number(get('battles', '360')),
    nodes: Number(get('nodes', '128')),
    worlds: Number(get('worlds', '4')),
    nvw: Number(get('nvw', '1.0')),
    seed: Number(get('seed', '950100')),
    workers: Number(get('workers', '6')),
    teacher: get('teacher', 'mcts') as 'mcts' | 'rust-hybrid',
    shardIndex: Number(get('shard-index', '-1')),
    numShards: Number(get('num-shards', '1')),
  };
}

function loadMetaOpponents() {
  const smogon = (JSON.parse(readFileSync('data/teams/smogon-samples-2026-12.json', 'utf8')) as {
    teams: Array<{ id: string; name: string; archetype: string; exportText: string }>;
  }).teams;
  const rl27 = (JSON.parse(readFileSync('data/teams/rl-opponents-v1.json', 'utf8')) as {
    teams: Array<{ name: string; archetype: string; exportText: string }>;
  }).teams;
  return [
    ...smogon.map(t => ({
      name: t.id,
      archetype: t.archetype,
      team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
    })),
    ...rl27.map(t => ({
      name: t.name,
      archetype: t.archetype,
      team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
    })),
  ];
}

interface PendingDecision {
  turn: number;
  side: PlayerId;
  entities: number[];
  global: number[];
  actions: number[][];
  policyTarget: number[];
  policyMask: 0 | 1;
  teacherSource: string;
  completedVisits: number;
}

async function runShard(cfg: ReturnType<typeof parseArgs>) {
  mkdirSync(cfg.outDir, { recursive: true });
  const champM = JSON.parse(readFileSync(cfg.championManifest, 'utf8')) as { id: string; file: string; sha256: string };
  if (sha256File(champM.file) !== champM.sha256) throw new Error('Champion team SHA mismatch');
  const champTeam = assertLegalTeam(validateTeamFile(champM.file));
  const rawOpponents = loadMetaOpponents();
  const opponents =
    cfg.teacher === 'rust-hybrid'
      ? rawOpponents.flatMap(o => {
          const arch = o.archetype.toLowerCase();
          return arch.includes('stall') || arch.includes('hazard') ? [o, o] : [o];
        })
      : rawOpponents;
  const prior2026 = (JSON.parse(readFileSync(cfg.priorPath, 'utf8')) as { species: UsagePrior }).species;
  const pred = await loadGen5EntityOnnx(cfg.modelPath, { intraOpNumThreads: 1, interOpNumThreads: 1 });
  const modelSha = sha256File(cfg.modelPath);

  const sharedBridge = makeEntityMctsBridge(pred);
  const sharedFallbackMcts =
    cfg.teacher === 'rust-hybrid'
      ? createMcts(cfg.seed + cfg.shardIndex * 997 + 17, {
          worlds: 4,
          nodes: 384,
          maxDepth: 4,
          maxSearchMs: 1200,
          neural: sharedBridge.evaluator,
          neuralEncoder: sharedBridge.encoder,
          neuralMode: 'both',
          neuralValueWeight: 1.0,
          tacticalOpponentPrior: true,
          opponentSetupPrior: true,
          smartLeadAndSwitch: true,
          repetitionPenalty: 0.04,
          replyFromObservation: makeNeuralReplyHook(pred),
          showdown: { prior: prior2026, evaluateObservation: tacticalPositionValueV2 },
        })
      : null;
  const sharedRustTeacher: RustMctsPolicy | null =
    cfg.teacher === 'rust-hybrid'
      ? createRustMctsPolicy(cfg.seed + cfg.shardIndex * 997 + 31, {
          worlds: cfg.worlds,
          iterations: cfg.nodes,
          maxTimeMs: 200,
          batchTimeoutMs: 2500,
          prior: prior2026,
          entityPredictor: pred,
          entityPriorWeight: 0.45,
          fallback: sharedFallbackMcts!,
        })
      : null;

  const shardRowsPath = join(cfg.outDir, `shard-${cfg.shardIndex}.jsonl`);
  const shardDonePath = join(cfg.outDir, `shard-${cfg.shardIndex}.done.json`);
  const shardStatsPath = join(cfg.outDir, `shard-${cfg.shardIndex}.stats.json`);
  const doneSet = new Set<string>(existsSync(shardDonePath) ? (JSON.parse(readFileSync(shardDonePath, 'utf8')) as string[]) : []);

  let errorBattles = 0, wins = 0, losses = 0, draws = 0, turnSum = 0, maxTurns = 0, totalSims = 0;
  const t0 = performance.now();

  try {
  for (let b = cfg.shardIndex; b < cfg.battles; b += cfg.numShards) {
    const battleId =
      cfg.teacher === 'rust-hybrid'
        ? `samu-rl2-${cfg.seed}-${b}`
        : `samu-rl1-${cfg.seed}-${b}`;
    if (doneSet.has(battleId)) continue;

    const champSide: PlayerId = b % 2 === 0 ? 'p1' : 'p2';
    const oppEntry = opponents[Math.floor(b / 2) % opponents.length]!;
    // 60% high-elo-v1-raw (bucket 0..11), 25% simulator-search (12..16), 15% tactical-mcts-64 (17..19)
    const bucket = b % 20;
    const oppKind = bucket < 12 ? 'high-elo-raw' : bucket < 17 ? 'simulator-search' : 'tactical-mcts-64';

    const champSeed = cfg.seed + b * 2 + 1;
    const oppSeed = cfg.seed + b * 2 + 2;
    const bridge = makeEntityMctsBridge(pred);
    const champMcts =
      cfg.teacher === 'rust-hybrid'
        ? null
        : createMcts(champSeed, {
            worlds: cfg.worlds,
            nodes: cfg.nodes,
            maxDepth: 3,
            neural: bridge.evaluator,
            neuralEncoder: bridge.encoder,
            neuralMode: 'both',
            neuralValueWeight: cfg.nvw,
            tacticalOpponentPrior: true,
            replyFromObservation: makeNeuralReplyHook(pred),
            showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
          });

    const pending: PendingDecision[] = [];
    const champRecorder: Policy = {
      id: sharedRustTeacher ? 'rust-hybrid' : champMcts!.id,
      version: sharedRustTeacher ? '1.0.0-rust-hybrid' : champMcts!.version,
      async choose(obs: Observation, legal: LegalAction[]) {
        const chosen = sharedRustTeacher
          ? await sharedRustTeacher.choose(obs, legal)
          : await champMcts!.choose(obs, legal);
        if (obs.requestType === 'move' && obs.self.active[0] && obs.opponent.active[0] && legal.length >= 1) {
          let policyTarget: number[];
          let policyMask: 0 | 1;
          let teacherSource: string;
          let completedVisits: number;

          if (sharedRustTeacher) {
            teacherSource = sharedRustTeacher.lastSource ?? 'unknown';
            if (sharedRustTeacher.lastSource === 'rust-mcts') {
              const dist = sharedRustTeacher.lastVisitDistribution;
              const raw = legal.map(a => Math.max(0, dist[a.id] ?? 0));
              const dSum = raw.reduce((s, v) => s + v, 0);
              policyTarget = dSum > 0 ? raw.map(v => v / dSum) : legal.map(a => (a.id === chosen.id ? 1.0 : 0.0));
              completedVisits = sharedRustTeacher.lastRustIterations;
              policyMask =
                legal.length >= 2 &&
                sharedRustTeacher.lastRustWorlds >= 1 &&
                sharedRustTeacher.lastRustIterations >= 1000 &&
                dSum > 0
                  ? 1
                  : 0;
            } else {
              const fbVisits = sharedFallbackMcts?.lastVisits ?? {};
              const counts = legal.map(a => Math.max(0, fbVisits[a.id] ?? 0));
              const sum = counts.reduce((s, v) => s + v, 0);
              policyTarget = sum > 0 ? counts.map(v => v / sum) : legal.map(a => (a.id === chosen.id ? 1.0 : 0.0));
              completedVisits = sum;
              policyMask = sharedFallbackMcts?.lastSource === 'mcts' && legal.length >= 2 && sum >= 64 ? 1 : 0;
            }
            totalSims += completedVisits;
          } else {
            const visits = champMcts!.lastVisits;
            const counts = legal.map(a => Math.max(0, visits[a.id] ?? 0));
            const sum = counts.reduce((s, v) => s + v, 0);
            completedVisits = sum;
            totalSims += sum;
            policyTarget = sum > 0 ? counts.map(v => v / sum) : legal.map(a => (a.id === chosen.id ? 1.0 : 0.0));
            teacherSource = champMcts!.lastSource ?? 'unknown';
            policyMask =
              champMcts!.lastSource === 'mcts' && legal.length >= 2 && sum >= Math.floor(cfg.nodes * 0.5) ? 1 : 0;
          }

          const enc = encodeShowdownObservation(obs, legal);
          const actions: number[][] = [];
          for (let i = 0; i < legal.length; i++) {
            actions.push(Array.from(enc.actions.subarray(i * ACTION_DIM, (i + 1) * ACTION_DIM)));
          }
          pending.push({
            turn: obs.turn,
            side: champSide,
            entities: Array.from(enc.entities),
            global: Array.from(enc.global),
            actions,
            policyTarget,
            policyMask,
            teacherSource,
            completedVisits,
          });
        }
        return chosen;
      },
    };

    const oppPolicy: Policy =
      oppKind === 'high-elo-raw'
        ? new Gen5EntityPolicy(pred, oppSeed, { temperature: 0.15 })
        : oppKind === 'simulator-search'
          ? simulatorSearch.create(oppSeed)
          : createMcts(oppSeed, {
              worlds: 4,
              nodes: 64,
              maxDepth: 3,
              tacticalOpponentPrior: true,
              showdown: { prior: prior2026, evaluateObservation: tacticalPositionValue },
            });

    try {
      const res = await runBattle({
        id: battleId,
        format: 'gen9ou',
        seed: [cfg.seed + b * 4 + 1, cfg.seed + b * 4 + 2, cfg.seed + b * 4 + 3, cfg.seed + b * 4 + 4],
        p1: { name: 'P1', team: champSide === 'p1' ? champTeam : oppEntry.team, policy: champSide === 'p1' ? champRecorder : oppPolicy },
        p2: { name: 'P2', team: champSide === 'p2' ? champTeam : oppEntry.team, policy: champSide === 'p2' ? champRecorder : oppPolicy },
      });

      const isNatural = res.winner === 'p1' || res.winner === 'p2' || res.winner === 'tie';
      if (res.rejected.p1.length + res.rejected.p2.length > 0) throw new Error('rejected choice');
      turnSum += res.turns;
      if (res.turns > maxTurns) maxTurns = res.turns;
      if (isNatural) {
        if (res.winner === 'tie') draws++;
        else if (res.winner === champSide) wins++;
        else losses++;
      }

      const publicTurnActs = parsePublicTurnActions(res.log);
      const deduped: PendingDecision[] = [];
      const seen = new Map<string, number>();
      for (const dec of pending) {
        const key = `${dec.turn}:${dec.side}`;
        const prev = seen.get(key);
        if (prev !== undefined) deduped[prev] = dec;
        else { seen.set(key, deduped.length); deduped.push(dec); }
      }

      // Stratified whole-battle 10% val split across all opponent kinds & archetypes
      const split = b % 10 === 9 ? 'val' : 'train';
      const oppSide: PlayerId = champSide === 'p1' ? 'p2' : 'p1';
      let buf = '';
      for (const dec of deduped) {
        const oppAct = publicTurnActs.get(dec.turn)?.[oppSide] ?? null;
        const replyMask: 0 | 1 = oppAct ? 1 : 0;
        const replyTarget: [number, number, number] = oppAct
          ? [
              oppAct.kind === 'switch' ? 1 : 0,
              oppAct.kind === 'move' && oppAct.move && isSetupMove(oppAct.move) ? 1 : 0,
              oppAct.tera ? 1 : 0,
            ]
          : [0, 0, 0];
        const z = !isNatural ? 0.5 : res.winner === champSide ? 1.0 : res.winner === 'tie' ? 0.5 : 0.0;
        buf +=
          JSON.stringify({
            schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
            generation: cfg.teacher === 'rust-hybrid' ? 'samu-rl-iter2' : 'samu-rl-iter1',
            modelSha256: modelSha,
            championTeamId: champM.id,
            environmentEngine: 'pokemon-showdown@0.11.11',
            teacherEngine:
              cfg.teacher === 'rust-hybrid'
                ? 'rust-hybrid-2500-8w-epw0.45'
                : `high-elo-mcts-${cfg.nodes}-${cfg.worlds}w-nvw${cfg.nvw}`,
            teacherSource: dec.teacherSource,
            opponentTeam: oppEntry.name,
            opponentPolicy: oppKind,
            battleId,
            battleIndex: b,
            turn: dec.turn,
            side: dec.side,
            archetypePair: `samu_vs_${oppEntry.archetype}`,
            split,
            entities: dec.entities,
            global: dec.global,
            actions: dec.actions,
            policyTarget: dec.policyTarget,
            policyMask: isNatural ? dec.policyMask : 0,
            valueMask: isNatural ? 1 : 0,
            replyMask,
            replyTarget,
            valueTarget: z,
            terminalOutcome: z,
          }) + '\n';
      }
      if (buf) appendFileSync(shardRowsPath, buf);
      doneSet.add(battleId);
      writeFileSync(shardDonePath, JSON.stringify([...doneSet]));
      if (doneSet.size % 10 === 0) {
        console.log(`[rl-shard ${cfg.shardIndex}] done=${doneSet.size} W=${wins} L=${losses} D=${draws} wall=${((performance.now() - t0) / 1000).toFixed(1)}s`);
      }
    } catch {
      errorBattles++;
    }
  }
  } finally {
    await sharedRustTeacher?.close().catch(() => {});
  }

  writeFileSync(
    shardStatsPath,
    JSON.stringify({
      shardIndex: cfg.shardIndex,
      errorBattles,
      wins,
      losses,
      draws,
      turnSum,
      maxTurnsObserved: maxTurns,
      totalCompletedSims: totalSims,
      wallSec: +((performance.now() - t0) / 1000).toFixed(2),
    }, null, 2),
  );
}

function mergeShards(cfg: ReturnType<typeof parseArgs>) {
  const champM = JSON.parse(readFileSync(cfg.championManifest, 'utf8')) as { id: string; file: string; sha256: string };
  const files = readdirSync(cfg.outDir).filter(f => /^shard-\d+\.jsonl$/.test(f)).sort();
  const statsFiles = readdirSync(cfg.outDir).filter(f => /^shard-\d+\.stats\.json$/.test(f)).sort();
  const mergedPath = join(cfg.outDir, 'rows.jsonl');
  writeFileSync(mergedPath, '');

  let errorBattles = 0, maxWall = 0, totalSims = 0;
  for (const sf of statsFiles) {
    const st = JSON.parse(readFileSync(join(cfg.outDir, sf), 'utf8'));
    errorBattles += Number(st.errorBattles ?? 0);
    maxWall = Math.max(maxWall, Number(st.wallSec ?? 0));
    totalSims += Number(st.totalCompletedSims ?? 0);
  }

  let totalRows = 0, trainRows = 0, valRows = 0, pm = 0, vm = 0, rm = 0;
  const battleOutcome = new Map<string, number>();
  const battleMaxTurn = new Map<string, number>();
  for (const f of files) {
    const txt = readFileSync(join(cfg.outDir, f), 'utf8');
    if (!txt.trim()) continue;
    for (const line of txt.trim().split('\n')) {
      const r = JSON.parse(line);
      const bid = String(r.battleId);
      if (!battleOutcome.has(bid)) battleOutcome.set(bid, Number(r.terminalOutcome));
      battleMaxTurn.set(bid, Math.max(battleMaxTurn.get(bid) ?? 0, Number(r.turn ?? 0)));
      totalRows++;
      if (r.split === 'val') valRows++; else trainRows++;
      if (r.policyMask === 1) pm++;
      if (r.valueMask === 1) vm++;
      if (r.replyMask === 1) rm++;
    }
    appendFileSync(mergedPath, txt.endsWith('\n') ? txt : txt + '\n');
  }
  let wins = 0, losses = 0, draws = 0, turnSum = 0, maxTurns = 0;
  for (const [bid, out] of battleOutcome) {
    if (out === 1) wins++;
    else if (out === 0) losses++;
    else draws++;
    const mt = battleMaxTurn.get(bid) ?? 0;
    turnSum += mt;
    if (mt > maxTurns) maxTurns = mt;
  }
  const battles = battleOutcome;

  const manifest = {
    schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
    generation: cfg.teacher === 'rust-hybrid' ? 'samu-rl-iter2' : 'samu-rl-iter1',
    teacher: cfg.teacher,
    championTeamId: champM.id,
    championTeamSha256: champM.sha256,
    modelPath: cfg.modelPath,
    modelSha256: sha256File(cfg.modelPath),
    nodesPerDecision: cfg.nodes,
    worlds: cfg.worlds,
    neuralValueWeight: cfg.nvw,
    baseSeed: cfg.seed,
    battlesCompleted: battles.size,
    errorBattles,
    championScore: { wins, losses, draws, winRate: +((wins + 0.5 * draws) / Math.max(1, wins + losses + draws)).toFixed(4) },
    meanTurns: +(turnSum / Math.max(1, battles.size)).toFixed(1),
    maxTurnsObserved: maxTurns,
    totalRows,
    trainRows,
    valRows,
    policyMaskCount: pm,
    valueMaskCount: vm,
    replyMaskCount: rm,
    totalCompletedSims: totalSims,
    maxShardWallSec: +maxWall.toFixed(2),
    rowsSha256: sha256File(mergedPath),
  };
  writeFileSync(join(cfg.outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  console.log(JSON.stringify(manifest, null, 2));
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  mkdirSync(cfg.outDir, { recursive: true });
  if (cfg.shardIndex >= 0) {
    await runShard(cfg);
    return;
  }
  await Promise.all(
    Array.from({ length: cfg.workers }, (_, idx) =>
      new Promise<void>((resolve, reject) => {
        const c = spawn(
          process.execPath,
          [
            '--max-old-space-size=512',
            '--import',
            'tsx',
            'scripts/rl-selfplay-v2.ts',
            '--model', cfg.modelPath,
            '--champion', cfg.championManifest,
            '--prior', cfg.priorPath,
            '--out', cfg.outDir,
            '--battles', String(cfg.battles),
            '--nodes', String(cfg.nodes),
            '--worlds', String(cfg.worlds),
            '--nvw', String(cfg.nvw),
            '--seed', String(cfg.seed),
            '--teacher', cfg.teacher,
            '--shard-index', String(idx),
            '--num-shards', String(cfg.workers),
          ],
          { stdio: 'inherit' },
        );
        c.on('exit', code => (code === 0 ? resolve() : reject(new Error(`rl-v2 shard ${idx} exited ${code}`))));
      }),
    ),
  );
  mergeShards(cfg);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
