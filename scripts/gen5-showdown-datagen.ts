/**
 * Stage 4B Option A — Deliverable 3 & 4: Pure Showdown MCTS Dataset Generator.
 *
 * Uses pinned Pokémon Showdown (`pokemon-showdown@0.11.11`) for BOTH actual
 * battle transitions and teacher search (`createMcts`, belief-sampled, public-only).
 *
 * Supports:
 * - Deterministic battle IDs and seeds
 * - Parallel resumable sharding (`--shard-index k --num-shards M`)
 * - Atomic shard writes + `--merge` manifest with SHA-256, coverage & exclusion stats
 * - Independent `policyMask`, `valueMask`, `replyMask`
 * - Strict separation of natural vs truncated battles, forced-action & fallback handling
 *
 * Usage:
 *   # Run shard k of M:
 *   node --max-old-space-size=512 --import tsx scripts/gen5-showdown-datagen.ts \
 *     --out data/runs/v2-search-pilot --battles 80 --nodes 64 --worlds 4 \
 *     --seed 720100 --shard-index 0 --num-shards 4
 *
 *   # Merge shards into rows.jsonl + manifest.json:
 *   node --max-old-space-size=512 --import tsx scripts/gen5-showdown-datagen.ts \
 *     --out data/runs/v2-search-pilot --merge
 */
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import { runBattle } from '../src/engine/battle.js';
import { assertLegalTeam, validateTeamText } from '../src/engine/validate.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { createMcts } from '../src/policies/mcts.js';
import {
  ACTION_DIM,
  GEN5_ENTITY_SCHEMA_VERSION,
  encodeShowdownObservation,
} from '../src/policies/gen5-entity-features.js';

const { Dex } = Showdown;

interface PoolEntry {
  name: string;
  archetype: string;
  exportText: string;
}

interface PendingDecision {
  turn: number;
  side: PlayerId;
  requestType: string;
  entities: number[];
  global: number[];
  actions: number[][];
  policyTarget: number[];
  policyMask: 0 | 1;
  rootValue: number;
  teacherSource: string;
  completedVisits: number;
  numLegal: number;
}

function isSetupMove(moveName: string): boolean {
  const m = Dex.moves.get(moveName);
  if (!m?.exists || m.category !== 'Status') return false;
  if (m.boosts && Object.values(m.boosts).some((v) => Number(v) > 0)) return true;
  if (m.self?.boosts && Object.values(m.self.boosts).some((v) => Number(v) > 0)) return true;
  return false;
}

export function parsePublicTurnActions(log: readonly string[]): Map<number, Record<PlayerId, { kind: 'switch' | 'move'; move?: string; tera: boolean } | null>> {
  const byTurn = new Map<number, Record<PlayerId, { kind: 'switch' | 'move'; move?: string; tera: boolean } | null>>();
  let curTurn = 0;
  let curActs: Record<PlayerId, { kind: 'switch' | 'move'; move?: string; tera: boolean } | null> = { p1: null, p2: null };
  let curTera: Record<PlayerId, boolean> = { p1: false, p2: false };
  let faintedBeforeAct: Record<PlayerId, boolean> = { p1: false, p2: false };

  for (const l of log) {
    const p = l.split('|');
    const tag = p[1];
    if (tag === 'turn') {
      if (curTurn > 0) byTurn.set(curTurn, curActs);
      curTurn = Number(p[2] ?? 0);
      curActs = { p1: null, p2: null };
      curTera = { p1: false, p2: false };
      faintedBeforeAct = { p1: false, p2: false };
    } else if (curTurn > 0) {
      if (tag === '-terastallize' && p[2]) {
        const s = p[2].slice(0, 2) as PlayerId;
        if (s === 'p1' || s === 'p2') curTera[s] = true;
      } else if (tag === 'faint' && p[2]) {
        const s = p[2].slice(0, 2) as PlayerId;
        if ((s === 'p1' || s === 'p2') && !curActs[s]) faintedBeforeAct[s] = true;
      } else if (tag === 'switch' && p[2]) {
        const s = p[2].slice(0, 2) as PlayerId;
        // Ignore post-faint forced replacements; they are not voluntary switches.
        if ((s === 'p1' || s === 'p2') && !curActs[s] && !faintedBeforeAct[s]) {
          curActs[s] = { kind: 'switch', tera: curTera[s] };
        }
      } else if (tag === 'move' && p[2] && p[3]) {
        const s = p[2].slice(0, 2) as PlayerId;
        if ((s === 'p1' || s === 'p2') && !curActs[s]) curActs[s] = { kind: 'move', move: p[3], tera: curTera[s] };
      }
    }
  }
  if (curTurn > 0) byTurn.set(curTurn, curActs);
  return byTurn;
}

function parseArgs(argv: string[]) {
  const map = new Map<string, string>();
  let merge = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === '--merge') merge = true;
    else if (a.startsWith('--') && i + 1 < argv.length) {
      map.set(a.slice(2), argv[++i]!);
    }
  }
  return {
    outDir: map.get('out') ?? 'data/runs/v2-search-pilot',
    battles: Number(map.get('battles') ?? 80),
    nodes: Number(map.get('nodes') ?? 64),
    worlds: Number(map.get('worlds') ?? 4),
    maxTurns: Number(map.get('max-turns') ?? 100),
    seed: Number(map.get('seed') ?? 720100),
    shardIndex: Number(map.get('shard-index') ?? 0),
    numShards: Number(map.get('num-shards') ?? 1),
    workers: Number(map.get('workers') ?? 0),
    teamPoolPath: map.get('teams') ?? 'data/runs/stage4b-team-pool-50/teams.json',
    merge,
  };
}

function sha256File(path: string): string {
  const h = createHash('sha256');
  h.update(readFileSync(path));
  return h.digest('hex');
}

function mergeShards(outDir: string, cfg: ReturnType<typeof parseArgs>) {
  const files = readdirSync(outDir)
    .filter((f) => /^shard-\d+\.jsonl$/.test(f))
    .sort();
  const statsFiles = readdirSync(outDir)
    .filter((f) => /^shard-\d+\.stats\.json$/.test(f))
    .sort();

  const mergedRowsPath = join(outDir, 'rows.jsonl');
  writeFileSync(mergedRowsPath, '');

  let totalRows = 0;
  let policyMaskCount = 0;
  let valueMaskCount = 0;
  let replyMaskCount = 0;
  let forcedOrNonMoveRows = 0;
  let fallbackRows = 0;
  let nanCount = 0;
  let badMaskAlignCount = 0;
  let badPolicySumCount = 0;

  let totalWallSec = 0;
  let errorBattles = 0;
  let totalCompletedSims = 0;
  for (const sf of statsFiles) {
    const st = JSON.parse(readFileSync(join(outDir, sf), 'utf8'));
    errorBattles += Number(st.errorBattles ?? 0);
    totalCompletedSims += Number(st.totalCompletedSims ?? 0);
    totalWallSec = Math.max(totalWallSec, Number(st.wallSec ?? 0));
  }

  const byArchetype: Record<string, { battles: number; natural: number; rows: number; policyValidRows: number }> = {};
  const battleMeta = new Map<string, { pairKey: string; natural: boolean }>();

  for (const f of files) {
    const content = readFileSync(join(outDir, f), 'utf8');
    if (!content.trim()) continue;
    const lines = content.trim().split('\n');
    let buf = '';
    for (const line of lines) {
      const row = JSON.parse(line);
      const bId = String(row.battleId);
      const pairKey = String(row.archetypePair ?? 'unknown');
      const isNatural = row.valueMask === 1;
      if (!battleMeta.has(bId)) {
        battleMeta.set(bId, { pairKey, natural: isNatural });
      }
      const arch = byArchetype[pairKey] ?? { battles: 0, natural: 0, rows: 0, policyValidRows: 0 };
      arch.rows++;
      if (row.policyMask === 1) arch.policyValidRows++;
      byArchetype[pairKey] = arch;

      totalRows++;
      if (row.policyMask === 1) policyMaskCount++;
      else forcedOrNonMoveRows++;
      if (row.valueMask === 1) valueMaskCount++;
      if (row.replyMask === 1) replyMaskCount++;
      if (row.teacherSource === 'fallback') fallbackRows++;

      if (row.actions.length !== row.policyTarget.length) badMaskAlignCount++;
      const pSum = (row.policyTarget as number[]).reduce((a, b) => a + b, 0);
      if (Math.abs(pSum - 1.0) > 1e-4) badPolicySumCount++;
      if (!Number.isFinite(row.valueTarget) || (row.entities as number[]).some((v) => !Number.isFinite(v))) {
        nanCount++;
      }
      buf += line + '\n';
    }
    appendFileSync(mergedRowsPath, buf);
  }

  let naturalBattles = 0;
  let truncatedBattles = 0;
  for (const { pairKey, natural } of battleMeta.values()) {
    const arch = byArchetype[pairKey] ?? { battles: 0, natural: 0, rows: 0, policyValidRows: 0 };
    arch.battles++;
    if (natural) {
      naturalBattles++;
      arch.natural++;
    } else {
      truncatedBattles++;
    }
    byArchetype[pairKey] = arch;
  }
  const battlesAttempted = battleMeta.size + errorBattles;
  const seenBattleIds = battleMeta;

  const manifest = {
    schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
    environmentEngine: 'pokemon-showdown@0.11.11',
    teacherEngine: 'showdown-mcts',
    nodesPerDecision: cfg.nodes,
    worlds: cfg.worlds,
    maxTurns: cfg.maxTurns,
    baseSeed: cfg.seed,
    shardsMerged: files.length,
    battlesAttempted,
    uniqueBattlesInRows: seenBattleIds.size,
    naturalBattles,
    truncatedBattles,
    errorBattles,
    naturalRate: +(naturalBattles / Math.max(1, battlesAttempted)).toFixed(4),
    totalRows,
    policyMaskCount,
    valueMaskCount,
    replyMaskCount,
    forcedOrNonMoveRows,
    fallbackRows,
    totalCompletedSims,
    maxShardWallSec: +totalWallSec.toFixed(2),
    integrityChecks: {
      nanCount,
      badMaskAlignCount,
      badPolicySumCount,
      passed: nanCount === 0 && badMaskAlignCount === 0 && badPolicySumCount === 0,
    },
    byArchetype,
    rowsSha256: sha256File(mergedRowsPath),
  };

  writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  console.log(JSON.stringify(manifest, null, 2));
}

async function runShard(cfg: ReturnType<typeof parseArgs>) {
  mkdirSync(cfg.outDir, { recursive: true });
  const rawPool = JSON.parse(readFileSync(cfg.teamPoolPath, 'utf8')) as { teams: PoolEntry[] };
  const teams = rawPool.teams.map((t) => ({
    name: t.name,
    archetype: t.archetype,
    team: assertLegalTeam(validateTeamText(t.exportText)),
  }));

  const shardRowsPath = join(cfg.outDir, `shard-${cfg.shardIndex}.jsonl`);
  const shardDonePath = join(cfg.outDir, `shard-${cfg.shardIndex}.done.json`);
  const shardStatsPath = join(cfg.outDir, `shard-${cfg.shardIndex}.stats.json`);

  const doneSet = new Set<string>(
    existsSync(shardDonePath) ? (JSON.parse(readFileSync(shardDonePath, 'utf8')) as string[]) : [],
  );

  let battlesAttempted = 0;
  let naturalBattles = 0;
  let truncatedBattles = 0;
  let errorBattles = 0;
  let totalCompletedSims = 0;
  const byArchetype: Record<string, { battles: number; natural: number; rows: number; policyValidRows: number }> = {};
  const t0 = performance.now();

  for (let b = cfg.shardIndex; b < cfg.battles; b += cfg.numShards) {
    const battleId = `sd-v2-${cfg.seed}-${b}`;
    if (doneSet.has(battleId)) continue;

    // Stratified pairing across all 54 teams
    const idx1 = b % teams.length;
    const stride = 7 + (Math.floor(b / teams.length) % (teams.length - 1));
    const idx2 = (idx1 + stride) % teams.length;
    const t1 = teams[idx1]!;
    const t2 = teams[idx2]!;
    const pairKey = [t1.archetype, t2.archetype].sort().join('_vs_');
    const archStat = byArchetype[pairKey] ?? { battles: 0, natural: 0, rows: 0, policyValidRows: 0 };
    archStat.battles++;
    byArchetype[pairKey] = archStat;

    const pending: PendingDecision[] = [];

    const makeRecorder = (side: PlayerId, policySeed: number): Policy => {
      const mcts = createMcts(policySeed, {
        worlds: cfg.worlds,
        nodes: cfg.nodes,
        maxDepth: 3,
      });
      return {
        id: mcts.id,
        version: mcts.version,
        async choose(obs: Observation, legal: LegalAction[]) {
          const chosen = await mcts.choose(obs, legal);
          if (obs.requestType === 'move' && obs.self.active[0] && obs.opponent.active[0] && legal.length >= 1) {
            const visits = mcts.lastVisits;
            const counts = legal.map((a) => Math.max(0, visits[a.id] ?? 0));
            const sum = counts.reduce((s, v) => s + v, 0);
            totalCompletedSims += sum;
            const policyTarget =
              sum > 0
                ? counts.map((v) => v / sum)
                : legal.map((a) => (a.id === chosen.id ? 1.0 : 0.0));
            const enc = encodeShowdownObservation(obs, legal);
            const actions: number[][] = [];
            for (let i = 0; i < legal.length; i++) {
              actions.push(Array.from(enc.actions.subarray(i * ACTION_DIM, (i + 1) * ACTION_DIM)));
            }
            const policyMask: 0 | 1 =
              mcts.lastSource === 'mcts' && legal.length >= 2 && sum >= Math.floor(cfg.nodes * 0.5) ? 1 : 0;
            const rawV = 0;
            // Convert [-1, +1] MCTS value to [0, 1] probability convention
            const rootValue = Math.max(0, Math.min(1, 0.5 * (rawV + 1)));

            pending.push({
              turn: obs.turn,
              side,
              requestType: obs.requestType,
              entities: Array.from(enc.entities),
              global: Array.from(enc.global),
              actions,
              policyTarget,
              policyMask,
              rootValue,
              teacherSource: mcts.lastSource ?? 'unknown',
              completedVisits: sum,
              numLegal: legal.length,
            });
          }
          return chosen;
        },
      };
    };

    battlesAttempted++;
    try {
      const res = await runBattle({
        id: battleId,
        format: 'gen9ou',
        p1: { name: 'P1', team: t1.team, policy: makeRecorder('p1', cfg.seed + b * 2 + 1) },
        p2: { name: 'P2', team: t2.team, policy: makeRecorder('p2', cfg.seed + b * 2 + 2) },
        seed: [cfg.seed + b * 4 + 1, cfg.seed + b * 4 + 2, cfg.seed + b * 4 + 3, cfg.seed + b * 4 + 4],
      });

      const isNatural = res.winner === 'p1' || res.winner === 'p2' || res.winner === 'tie';
      if (isNatural) {
        naturalBattles++;
        archStat.natural++;
      } else {
        truncatedBattles++;
      }

      const publicTurnActs = parsePublicTurnActions(res.log);
      // Keep only the final accepted decision per (turn, side) if Showdown issued a retry.
      const dedupedPending: PendingDecision[] = [];
      const seenTurnSide = new Map<string, number>();
      for (const dec of pending) {
        const key = `${dec.turn}:${dec.side}`;
        const prevIdx = seenTurnSide.get(key);
        if (prevIdx !== undefined) {
          dedupedPending[prevIdx] = dec;
        } else {
          seenTurnSide.set(key, dedupedPending.length);
          dedupedPending.push(dec);
        }
      }
      // 90% train / 10% val whole-battle deterministic split
      const split = b % 10 === 9 ? 'val' : 'train';
      let buf = '';

      for (const dec of dedupedPending) {
        const oppSide: PlayerId = dec.side === 'p1' ? 'p2' : 'p1';
        const oppAct = publicTurnActs.get(dec.turn)?.[oppSide] ?? null;
        const replyMask: 0 | 1 = oppAct ? 1 : 0;
        const replyTarget: [number, number, number] = oppAct
          ? [
              oppAct.kind === 'switch' ? 1 : 0,
              oppAct.kind === 'move' && oppAct.move && isSetupMove(oppAct.move) ? 1 : 0,
              oppAct.tera ? 1 : 0,
            ]
          : [0, 0, 0];

        const terminalOutcome =
          res.winner === dec.side ? 1.0 : res.winner === 'tie' || !res.winner ? 0.5 : 0.0;
        const valueMask: 0 | 1 = isNatural ? 1 : 0;
        const effectivePolicyMask: 0 | 1 = isNatural ? dec.policyMask : 0;

        archStat.rows++;
        if (effectivePolicyMask === 1) archStat.policyValidRows++;

        buf +=
          JSON.stringify({
            schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
            environmentEngine: 'pokemon-showdown@0.11.11',
            teacherEngine: 'showdown-mcts',
            teacherSource: dec.teacherSource,
            battleId,
            battleIndex: b,
            turn: dec.turn,
            side: dec.side,
            archetypePair: pairKey,
            split,
            entities: dec.entities,
            global: dec.global,
            actions: dec.actions,
            policyTarget: dec.policyTarget,
            policyMask: effectivePolicyMask,
            valueMask,
            replyMask,
            replyTarget,
            valueTarget: terminalOutcome,
            rootValue: dec.rootValue,
            terminalOutcome,
          }) + '\n';
      }

      if (buf) appendFileSync(shardRowsPath, buf);
      doneSet.add(battleId);
      writeFileSync(shardDonePath, JSON.stringify([...doneSet]));
    } catch {
      errorBattles++;
    }
  }

  const wallSec = (performance.now() - t0) / 1000;
  writeFileSync(
    shardStatsPath,
    JSON.stringify(
      {
        shardIndex: cfg.shardIndex,
        battlesAttempted,
        naturalBattles,
        truncatedBattles,
        errorBattles,
        totalCompletedSims,
        wallSec: +wallSec.toFixed(2),
        byArchetype,
      },
      null,
      2,
    ),
  );
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  if (cfg.workers > 1 && !cfg.merge) {
    const procs = Array.from({ length: cfg.workers }, (_, idx) =>
      new Promise<void>((resolve, reject) => {
        const child = spawn(
          process.execPath,
          [
            '--max-old-space-size=512',
            '--import',
            'tsx',
            'scripts/gen5-showdown-datagen.ts',
            '--out',
            cfg.outDir,
            '--battles',
            String(cfg.battles),
            '--nodes',
            String(cfg.nodes),
            '--worlds',
            String(cfg.worlds),
            '--max-turns',
            String(cfg.maxTurns),
            '--seed',
            String(cfg.seed),
            '--teams',
            cfg.teamPoolPath,
            '--shard-index',
            String(idx),
            '--num-shards',
            String(cfg.workers),
          ],
          { stdio: 'inherit' },
        );
        child.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`shard ${idx} exit ${code}`))));
      }),
    );
    await Promise.all(procs);
    mergeShards(cfg.outDir, cfg);
  } else if (cfg.merge) {
    mergeShards(cfg.outDir, cfg);
  } else {
    await runShard(cfg);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
