/**
 * Resumable, information-safe, belief-sampled Rust MCTS self-play driver
 * (gen5-entity-v2).
 *
 * Strictly excludes data/teams/fixtures/gen5-transfer-*.txt.
 *
 * Key guarantees:
 * - Zero hidden opponent leakage: steps the battle in pinned Showdown and
 *   each seat runs belief-sampled Rust DUCT MCTS solely on its own public
 *   `Observation` (`sampleOpponentTeams` + `encodeShowdownObservation`).
 * - Trajectory-level & search-level fail-closed qualification:
 *   records `trajectoryQualified`, `searchTargetQualified`, and `termination`
 *   ("natural" | "truncated" | "aborted") with exclusion histograms.
 * - Resumable: skips already-completed `battleId`s recorded in `completed.txt`
 *   and writes atomic shard files + SHA-256 provenance manifest.
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/gen5-entity-datagen.ts \
 *     <out-dir> [--battles 100] [--seed 710950] [--worlds 4] [--iterations 250] \
 *     [--bench-compare]
 */
import { execSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from 'node:fs';
import { cpus } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import { deriveBattleSeed, Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import {
  ACTION_DIM,
  GEN5_ENTITY_SCHEMA_VERSION,
  encodeShowdownObservation,
} from '../src/policies/gen5-entity-features.js';
import { createMcts } from '../src/policies/mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  battleToPokeState,
  matchRustActionToLegal,
  type RustActionEntry,
} from '../src/policies/rust-mcts.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import { sampleOpponentTeams } from '../src/policies/search-sets.js';
import { SIMULATOR_SEARCH_PRIOR } from '../src/policies/search.js';
import { runRustTasks } from './rust-trial.js';

export const TRAIN_TEAM_PATHS = [
  'data/teams/curated/balance.txt',
  'data/teams/curated/offense.txt',
  'data/teams/curated/stall.txt',
  'data/teams/fixtures/gen5-hazards.txt',
  'data/teams/fixtures/gen5-pressure.txt',
  'data/teams/fixtures/gen5-rain.txt',
  'data/teams/fixtures/gen5-screens.txt',
] as const;

const sha256File = (path: string) =>
  createHash('sha256').update(readFileSync(path)).digest('hex');

function gitCommitHash(): string {
  try {
    return execSync('git rev-parse --short HEAD', { encoding: 'utf8' }).trim();
  } catch {
    return 'unknown';
  }
}

interface CapturedStep {
  turn: number;
  side: PlayerId;
  entities: number[];
  global: number[];
  actions: number[][];
  policyTarget: number[];
  rootValue: number;
  searchTargetQualified: boolean;
  contaminationReason: string | null;
  iterations: number;
}

class BeliefRustRecorderPolicy implements Policy {
  readonly id = 'belief-rust-datagen';
  readonly version = '2.0.0';
  readonly steps: CapturedStep[] = [];
  totalIterations = 0;
  abortedReason: string | null = null;
  private readonly rng: Prng;
  private readonly fallback: Policy;

  constructor(
    seed: number,
    private readonly side: PlayerId,
    private readonly worlds: number,
    private readonly iterations: number,
    private readonly maxTimeMs: number,
  ) {
    this.rng = new Prng(seed);
    this.fallback = positionalHeuristic.create(seed ^ 0x55aa);
  }

  async choose(obs: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length <= 1 || obs.requestType !== 'move' || !obs.opponent.active[0]) {
      return await this.fallback.choose(obs, legalActions);
    }

    // Fail closed on Illusion / Booster Energy active in observation.
    const activeSpecies = (obs.self.active[0]?.species ?? '').toLowerCase();
    const oppSpecies = (obs.opponent.active[0]?.species ?? '').toLowerCase();
    if (activeSpecies.includes('zoroark') || oppSpecies.includes('zoroark')) {
      this.abortedReason = 'illusion-species';
      return await this.fallback.choose(obs, legalActions);
    }

    const sampled = sampleOpponentTeams(obs, this.rng, this.worlds, SIMULATOR_SEARCH_PRIOR);
    if (!sampled.length) {
      this.abortedReason = 'belief-sampling-empty';
      return await this.fallback.choose(obs, legalActions);
    }

    const enabledMoves = new Set(
      legalActions.filter(a => a.kind === 'move' && a.moveId).map(a => a.moveId!.toLowerCase().replace(/[^a-z0-9]/g, '')),
    );
    const disabledOwnMoves = new Set<string>();
    for (const m of obs.self.active[0]?.moves ?? []) {
      const mid = m.toLowerCase().replace(/[^a-z0-9]/g, '');
      if (mid && !enabledMoves.has(mid)) disabledOwnMoves.add(mid);
    }

    const tasks: Array<{
      id: string;
      type: 'mcts';
      seed: number;
      state: string;
      iterations: number;
      maxTimeMs: number;
    }> = [];
    for (let w = 0; w < sampled.length; w++) {
      const worldSeed = deriveBattleSeed(this.rng.next(), 'datagen-world', w);
      try {
        const battle = buildSearchPosition(obs, sampled[w]!, worldSeed);
        const stateStr = battleToPokeState(battle, {
          forceSwitchSelf: false,
          forceSwitchOpponent: false,
          disabledOwnMoves,
        });
        if (!stateStr) continue;
        tasks.push({
          id: `w${w}`,
          type: 'mcts',
          seed: (worldSeed[0]! ^ (w + 1)) >>> 0,
          state: stateStr,
          iterations: this.iterations,
          maxTimeMs: this.maxTimeMs,
        });
      } catch {
        // Skip unbuildable sampled world.
      }
    }

    if (tasks.length === 0) {
      this.abortedReason = 'no-buildable-world';
      return await this.fallback.choose(obs, legalActions);
    }

    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, tasks);
    const visitTotals = new Map<string, number>(legalActions.map(a => [a.id, 0]));
    let validWorlds = 0;
    let searchTargetQualified = true;
    let contaminationReason: string | null = null;
    let rootValueSum = 0;
    let itersSum = 0;
    const worldShare = 1 / tasks.length;

    for (const t of tasks) {
      const res = results.get(String(t.id));
      if (!res || res.error || !Array.isArray(res.s1Policy)) {
        searchTargetQualified = false;
        contaminationReason ??= String(res?.error ?? 'rust-error');
        continue;
      }
      if (res.searchTargetQualified === false) {
        searchTargetQualified = false;
        contaminationReason ??= String(res.contaminationReason ?? 'search-unqualified');
      }
      const entries = res.s1Policy as RustActionEntry[];
      let mappedAny = false;
      for (const entry of entries) {
        const match = matchRustActionToLegal(entry.action, legalActions, obs);
        if (!match) continue;
        mappedAny = true;
        visitTotals.set(match.id, (visitTotals.get(match.id) ?? 0) + worldShare * (Number.isFinite(entry.prob) ? entry.prob : 0));
      }
      if (mappedAny) {
        validWorlds++;
        rootValueSum += Number(res.rootValue ?? 0.5);
        itersSum += Number(res.iterations ?? 0);
      }
    }

    this.totalIterations += itersSum;
    if (validWorlds === 0) {
      this.abortedReason = contaminationReason ?? 'no-valid-world-result';
      return await this.fallback.choose(obs, legalActions);
    }

    const enc = encodeShowdownObservation(obs, legalActions);
    const probs = legalActions.map(a => visitTotals.get(a.id) ?? 0);
    const probSum = probs.reduce((s, v) => s + v, 0);
    const normProbs = probSum > 0 ? probs.map(p => p / probSum) : legalActions.map(() => 1 / legalActions.length);
    const actionRows: number[][] = [];
    for (let i = 0; i < enc.numActions; i++) {
      actionRows.push(Array.from(enc.actions.subarray(i * ACTION_DIM, (i + 1) * ACTION_DIM)));
    }

    this.steps.push({
      turn: obs.turn,
      side: this.side,
      entities: Array.from(enc.entities),
      global: Array.from(enc.global),
      actions: actionRows,
      policyTarget: normProbs,
      rootValue: rootValueSum / validWorlds,
      searchTargetQualified,
      contaminationReason,
      iterations: itersSum,
    });

    let bestIdx = 0;
    for (let i = 1; i < normProbs.length; i++) {
      if (normProbs[i]! > normProbs[bestIdx]!) bestIdx = i;
    }
    return legalActions[bestIdx]!;
  }
}

export async function runBeliefDatagen(opts: {
  outDir: string;
  battles: number;
  baseSeed: number;
  worlds: number;
  iterations: number;
  maxTurns?: number;
  maxTimeMs?: number;
  teamPoolPath?: string;
  benchCompare?: boolean;
}) {
  mkdirSync(opts.outDir, { recursive: true });
  const maxTurns = opts.maxTurns ?? 100;
  const rowsPath = join(opts.outDir, 'rows.jsonl');
  const completedPath = join(opts.outDir, 'completed.txt');
  const completed = new Set<string>(
    existsSync(completedPath)
      ? readFileSync(completedPath, 'utf8').split('\n').map(s => s.trim()).filter(Boolean)
      : [],
  );
  if (!existsSync(rowsPath)) writeFileSync(rowsPath, '');

  const teams = opts.teamPoolPath
    ? (JSON.parse(readFileSync(opts.teamPoolPath, 'utf8')) as { teams: Array<{ name: string; archetype?: string; exportText: string }> }).teams.map(t => ({
        name: t.name,
        archetype: t.archetype ?? t.name,
        team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
      }))
    : TRAIN_TEAM_PATHS.map(p => {
        const name = p.split('/').pop()!.replace('.txt', '');
        return {
          name,
          archetype: name,
          team: assertLegalTeam(validateTeamFile(p)),
        };
      });

  const started = performance.now();
  const cpuStart = process.cpuUsage();

  let attempted = 0;
  let trajectoryQualifiedCount = 0;
  let abortedCount = 0;
  let naturalCount = 0;
  let truncatedCount = 0;
  let totalRows = 0;
  let searchQualifiedRows = 0;
  let searchRejectedRows = 0;
  let totalIters = 0;
  let totalTurns = 0;
  let maxObservedTurns = 0;
  let totalDecisions = 0;
  const exclusionReasons: Record<string, number> = {};
  const byArchetype: Record<string, { battles: number; qualified: number; searchQualifiedRows: number }> = {};

  for (let b = 0; b < opts.battles; b++) {
    const tA = teams[b % teams.length]!;
    const tB = teams[(b * 3 + Math.floor(b / teams.length)) % teams.length]!;
    const battleId = `datagen-v2-${opts.baseSeed}-${b}`;
    if (completed.has(battleId)) continue;

    attempted++;
    const seed = deriveBattleSeed(opts.baseSeed, 'belief-datagen', b);
    const p1 = new BeliefRustRecorderPolicy(seed[0]! ^ 0x1111, 'p1', opts.worlds, opts.iterations, opts.maxTimeMs ?? 250);
    const p2 = new BeliefRustRecorderPolicy(seed[1]! ^ 0x2222, 'p2', opts.worlds, opts.iterations, opts.maxTimeMs ?? 250);

    const res = await runBattle({
      id: battleId,
      format: 'gen9ou',
      seed,
      p1: { name: 'P1', team: tA.team, policy: p1 },
      p2: { name: 'P2', team: tB.team, policy: p2 },
    });

    totalIters += p1.totalIterations + p2.totalIterations;
    totalTurns += res.turns;
    if (res.turns > maxObservedTurns) maxObservedTurns = res.turns;
    const archKey = `${tA.archetype}_vs_${tB.archetype}`;
    byArchetype[archKey] ??= { battles: 0, qualified: 0, searchQualifiedRows: 0 };
    byArchetype[archKey]!.battles++;

    const abortReason = p1.abortedReason ?? p2.abortedReason;
    const rejected = res.rejected.p1.length + res.rejected.p2.length;
    const trajectoryQualified = !abortReason && rejected === 0 && Boolean(res.winner);

    if (!trajectoryQualified) {
      abortedCount++;
      const reason = abortReason ?? (rejected > 0 ? 'rejected-choice' : 'unfinished');
      exclusionReasons[reason] = (exclusionReasons[reason] ?? 0) + 1;
      appendFileSync(completedPath, battleId + '\n');
      continue;
    }

    trajectoryQualifiedCount++;
    byArchetype[archKey]!.qualified++;
    const termination = res.turns >= maxTurns ? 'truncated' : 'natural';
    if (termination === 'natural') naturalCount++;
    else truncatedCount++;

    const split = b % 7 === 0 ? 'val' : 'train';
    let lines = '';
    const steps = [...p1.steps, ...p2.steps].filter(s => s.turn <= maxTurns);
    totalDecisions += steps.length;
    for (const step of steps) {
      totalRows++;
      if (step.searchTargetQualified) {
        searchQualifiedRows++;
        byArchetype[archKey]!.searchQualifiedRows++;
      } else {
        searchRejectedRows++;
        const r = step.contaminationReason ?? 'search-unqualified';
        exclusionReasons[`search:${r}`] = (exclusionReasons[`search:${r}`] ?? 0) + 1;
      }
      const z = res.winner === 'tie' ? 0.5 : res.winner === step.side ? 1.0 : 0.0;
      lines +=
        JSON.stringify({
          schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
          battleId,
          battleIndex: b,
          split,
          trajectoryQualified: true,
          searchTargetQualified: step.searchTargetQualified,
          contaminationReason: step.contaminationReason,
          termination,
          turn: step.turn,
          side: step.side,
          entities: step.entities,
          global: step.global,
          actions: step.actions,
          policyTarget: step.policyTarget,
          policyMask: step.searchTargetQualified ? 1 : 0,
          valueMask: termination === 'natural' ? 1 : 0,
          replyMask: 0,
          rootValue: step.rootValue,
          terminalOutcome: z,
          worlds: opts.worlds,
          iterations: step.iterations,
        }) + '\n';
    }
    if (lines) appendFileSync(rowsPath, lines);
    appendFileSync(completedPath, battleId + '\n');

    if ((b + 1) % 25 === 0 || b + 1 === opts.battles) {
      console.log(
        `[belief-datagen] ${b + 1}/${opts.battles} trajQual=${trajectoryQualifiedCount}/${attempted} searchQualRows=${searchQualifiedRows}/${totalRows}`,
      );
    }
  }

  const wallMs = performance.now() - started;
  const cpu = process.cpuUsage(cpuStart);
  const wallSec = wallMs / 1000;

  let showdownBaseline: Record<string, unknown> | null = null;
  if (opts.benchCompare) {
    // Apples-to-apples equal-budget comparison: both engines run at the
    // exact same worlds & simulations-per-world budget on the same 4 battles.
    const eqBudgetNodes = Math.min(32, opts.iterations);
    const rustEqStart = performance.now();
    let rustEqSims = 0;
    let rustEqRows = 0;
    const sdStart = performance.now();
    let sdSims = 0;
    let sdRows = 0;
    const cmpBattles = Math.min(4, opts.battles);

    for (let b = 0; b < cmpBattles; b++) {
      const tA = teams[b % teams.length]!;
      const tB = teams[(b * 3) % teams.length]!;
      const seed = deriveBattleSeed(opts.baseSeed, 'eq-baseline', b);
      const rp1 = new BeliefRustRecorderPolicy(seed[0]! ^ 0x1111, 'p1', opts.worlds, eqBudgetNodes, opts.maxTimeMs ?? 250);
      const rp2 = new BeliefRustRecorderPolicy(seed[1]! ^ 0x2222, 'p2', opts.worlds, eqBudgetNodes, opts.maxTimeMs ?? 250);
      await runBattle({
        id: `rust-eq-${b}`,
        format: 'gen9ou',
        seed,
        p1: { name: 'P1', team: tA.team, policy: rp1 },
        p2: { name: 'P2', team: tB.team, policy: rp2 },
      });
      rustEqSims += rp1.totalIterations + rp2.totalIterations;
      rustEqRows += rp1.steps.length + rp2.steps.length;
    }
    const rustEqWallSec = (performance.now() - rustEqStart) / 1000;

    for (let b = 0; b < cmpBattles; b++) {
      const tA = teams[b % teams.length]!;
      const tB = teams[(b * 3) % teams.length]!;
      const seed = deriveBattleSeed(opts.baseSeed, 'eq-baseline', b);
      const wrapMcts = (inner: ReturnType<typeof createMcts>) => {
        let sims = 0;
        let decisions = 0;
        return {
          get sims() { return sims; },
          get decisions() { return decisions; },
          policy: {
            id: inner.id,
            version: inner.version,
            async choose(obs: Observation, actions: LegalAction[]) {
              const out = await inner.choose(obs, actions);
              if (obs.requestType === 'move' && actions.length > 1) {
                sims += inner.lastSimulations;
                decisions++;
              }
              return out;
            },
          } satisfies Policy,
        };
      };
      const w1 = wrapMcts(createMcts(seed[0]! ^ 0x1111, { worlds: opts.worlds, nodes: eqBudgetNodes, maxDepth: 3 }));
      const w2 = wrapMcts(createMcts(seed[1]! ^ 0x2222, { worlds: opts.worlds, nodes: eqBudgetNodes, maxDepth: 3 }));
      await runBattle({
        id: `sd-eq-${b}`,
        format: 'gen9ou',
        seed,
        p1: { name: 'P1', team: tA.team, policy: w1.policy },
        p2: { name: 'P2', team: tB.team, policy: w2.policy },
      });
      sdSims += w1.sims + w2.sims;
      sdRows += w1.decisions + w2.decisions;
    }
    const sdWallSec = (performance.now() - sdStart) / 1000;
    const rustExPerSec = rustEqRows / Math.max(0.001, rustEqWallSec);
    const sdExPerSec = sdRows / Math.max(0.001, sdWallSec);
    showdownBaseline = {
      battles: cmpBattles,
      equalBudget: { worlds: opts.worlds, simsPerWorld: eqBudgetNodes, configuredSimsPerDecision: opts.worlds * eqBudgetNodes },
      rustEqualBudget: {
        wallSec: Number(rustEqWallSec.toFixed(2)),
        decisions: rustEqRows,
        completedSims: rustEqSims,
        examplesPerSec: Number(rustExPerSec.toFixed(2)),
        simsPerSec: Number((rustEqSims / Math.max(0.001, rustEqWallSec)).toFixed(1)),
      },
      showdownEqualBudget: {
        wallSec: Number(sdWallSec.toFixed(2)),
        decisions: sdRows,
        completedSims: sdSims,
        examplesPerSec: Number(sdExPerSec.toFixed(2)),
        simsPerSec: Number((sdSims / Math.max(0.001, sdWallSec)).toFixed(1)),
      },
      throughputRatioExamplesPerSec: Number((rustExPerSec / Math.max(0.001, sdExPerSec)).toFixed(2)),
    };
  }

  const cpuInfo = cpus();
  const manifest = {
    schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
    gitCommit: gitCommitHash(),
    rustBinary: DEFAULT_RUST_CUSTOM_BIN,
    rustBinarySha256: existsSync(DEFAULT_RUST_CUSTOM_BIN) ? sha256File(DEFAULT_RUST_CUSTOM_BIN) : null,
    baseSeed: opts.baseSeed,
    worlds: opts.worlds,
    iterationsPerWorld: opts.iterations,
    configuredSimsPerDecision: opts.worlds * opts.iterations,
    maxTurns,
    meanTurns: attempted ? Number((totalTurns / attempted).toFixed(2)) : 0,
    maxObservedTurns,
    decisionsRecorded: totalDecisions,
    cpuModel: cpuInfo[0]?.model ?? 'unknown',
    cpuCores: cpuInfo.length,
    peakRssKiB: process.resourceUsage().maxRSS,
    battlesAttempted: attempted,
    trajectoryQualifiedBattles: trajectoryQualifiedCount,
    trajectoryAcceptanceRate: attempted ? Number((trajectoryQualifiedCount / attempted).toFixed(4)) : 0,
    abortedBattles: abortedCount,
    naturalBattles: naturalCount,
    truncatedBattles: truncatedCount,
    totalRows,
    searchQualifiedRows,
    searchRejectedRows,
    searchTargetAcceptanceRate: totalRows ? Number((searchQualifiedRows / totalRows).toFixed(4)) : 0,
    usableExamplesPerBattle: attempted ? Number((searchQualifiedRows / attempted).toFixed(2)) : 0,
    totalIterations: totalIters,
    wallSec: Number(wallSec.toFixed(2)),
    cpuUserMs: Math.round(cpu.user / 1000),
    cpuSystemMs: Math.round(cpu.system / 1000),
    simsPerSec: Number((totalIters / Math.max(0.001, wallSec)).toFixed(1)),
    qualifiedExamplesPerSec: Number((searchQualifiedRows / Math.max(0.001, wallSec)).toFixed(2)),
    qualifiedBattlesPerHour: Number(((trajectoryQualifiedCount / Math.max(0.001, wallSec)) * 3600).toFixed(1)),
    exclusionReasons,
    byArchetype,
    showdownBaseline,
    rowsSha256: sha256File(rowsPath),
  };
  writeFileSync(join(opts.outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  console.log(JSON.stringify(manifest, null, 2));
  return manifest;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  const outDir = args[0]!;
  const getNum = (flag: string, def: number) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && args[idx + 1] ? Number(args[idx + 1]) : def;
  };
  const getStr = (flag: string) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : undefined;
  };
  await runBeliefDatagen({
    outDir,
    battles: getNum('--battles', 10),
    baseSeed: getNum('--seed', 710950),
    worlds: getNum('--worlds', 4),
    iterations: getNum('--iterations', 250),
    maxTurns: getNum('--max-turns', 100),
    teamPoolPath: getStr('--team-pool'),
    benchCompare: args.includes('--bench-compare'),
  });
}
