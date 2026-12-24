/**
 * Gauntlet-1800: External, Orthogonal, Un-saturated Gen 9 OU Evaluation Runner.
 *
 * Replaces the saturated `eval-1800-champion.ts` opponent mix (50% simulator-search
 * + 50% self high-elo-raw) with 4 orthogonal opponents across 12 held-out unseen
 * Gen 9 OU archetypes (`data/teams/gauntlet-1800-archetypes.json`), all refereed
 * by the authoritative pinned `pokemon-showdown` simulator:
 *   1. `high-elo-v1-mcts-v2`  (frozen internal Showdown PUCT anchor)
 *   2. `foul-play`            (external pmariglia/foul-play + poke-engine, 1.5s/turn)
 *   3. `metamon-kadabra3`     (external UT-Austin-RPL/metamon Kadabra3 57M)
 *   4. `metamon-kakuna`       (external UT-Austin-RPL/metamon Kakuna 142M)
 *
 * External opponents speak a strict newline-delimited JSON protocol over stdin/stdout:
 *   -> {"type":"choose","battleId":...,"observation":<zero-leak>,"legalActions":[...]}
 *   <- {"choiceId":"move:1"}
 *
 * Usage:
 *   npx tsx scripts/eval-gauntlet-1800.ts --dry-run
 *   npx tsx scripts/eval-gauntlet-1800.ts --candidate high-elo-v1-mcts-v2 --pairs 2 --out data/runs/gauntlet-1800-gate0
 *   npx tsx scripts/eval-gauntlet-1800.ts --probe-kakuna --pairs 2 --out data/runs/gauntlet-1800-kakuna-probe
 */
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import {
  createChampionLadderPolicy,
  isChampionLadderPolicy,
} from '../src/policies/champion-mcts.js';
import { withDeadline } from '../src/policies/deadline.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { pairedInterval } from '../src/report/stats.js';

export const GAUNTLET_POOL_PATH = 'data/teams/gauntlet-1800-archetypes.json';
export const GAUNTLET_DEFAULT_TEAM = 'data/teams/champion-samu-cress-v3.txt';
export const GAUNTLET_OPPONENTS = [
  'high-elo-v1-mcts-v2',
  'foul-play',
  'metamon-kadabra3',
  'metamon-kakuna',
] as const;

export type GauntletOpponentId = (typeof GAUNTLET_OPPONENTS)[number];

export interface GauntletOptions {
  candidate: string;
  teamFile: string;
  poolPath: string;
  opponents: GauntletOpponentId[];
  pairs: number;
  seed: number;
  deadlineMs: number;
  outDir: string | null;
  dryRun: boolean;
  probeKakuna: boolean;
  externalCommands: Partial<Record<Exclude<GauntletOpponentId, 'high-elo-v1-mcts-v2'>, string>>;
}

export interface GauntletArchetype {
  name: string;
  archetype: string;
  exportText: string;
}

export interface GauntletGameRow {
  candidate: string;
  opponent: GauntletOpponentId;
  archetype: string;
  teamName: string;
  pairId: string;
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

/** Hard invariant: refuse to hand any hidden opponent field to an external sparring adapter. */
export function assertZeroOpponentLeakage(obs: Observation): void {
  for (const mon of obs.opponent.revealed) {
    if (mon.moves !== undefined) throw new Error(`Leakage violation: opponent.moves exposed for ${mon.species}`);
    if (mon.item !== undefined) throw new Error(`Leakage violation: opponent.item exposed for ${mon.species}`);
    if (mon.ability !== undefined) throw new Error(`Leakage violation: opponent.ability exposed for ${mon.species}`);
    if (mon.stats !== undefined) throw new Error(`Leakage violation: opponent.stats exposed for ${mon.species}`);
    if (mon.teraType !== undefined) throw new Error(`Leakage violation: opponent.teraType exposed for ${mon.species}`);
  }
}

class SubprocessJsonlPolicy implements Policy {
  readonly id: string;
  readonly version = 'external-jsonl-v1';
  private proc: ChildProcessWithoutNullStreams | null = null;
  private buffer = '';
  private pending: { resolve: (line: string) => void; reject: (err: Error) => void } | null = null;

  constructor(
    id: string,
    private readonly command: string,
    private readonly timeoutMs: number,
  ) {
    this.id = id;
  }

  private ensureStarted(): ChildProcessWithoutNullStreams {
    if (this.proc) return this.proc;
    const proc = spawn('sh', ['-c', this.command], { stdio: ['pipe', 'pipe', 'pipe'] });
    proc.stdout.setEncoding('utf8');
    proc.stdout.on('data', (chunk: string) => {
      this.buffer += chunk;
      const nl = this.buffer.indexOf('\n');
      if (nl === -1) return;
      const line = this.buffer.slice(0, nl);
      this.buffer = this.buffer.slice(nl + 1);
      const p = this.pending;
      this.pending = null;
      p?.resolve(line);
    });
    proc.on('exit', code => {
      if (this.pending) {
        const p = this.pending;
        this.pending = null;
        p.reject(new Error(`External policy ${this.id} exited with code ${code}`));
      }
      this.proc = null;
    });
    this.proc = proc;
    return proc;
  }

  async choose(obs: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length <= 1) return legalActions[0]!;
    assertZeroOpponentLeakage(obs);
    const proc = this.ensureStarted();
    const payload = JSON.stringify({
      type: 'choose',
      battleId: obs.battleId,
      turn: obs.turn,
      observation: obs,
      legalActions,
    });
    const raw = await new Promise<string>((resolveLine, rejectLine) => {
      const timer = setTimeout(() => {
        if (this.pending) {
          this.pending = null;
          rejectLine(new Error(`External policy ${this.id} timed out after ${this.timeoutMs}ms`));
        }
      }, this.timeoutMs);
      this.pending = {
        resolve: line => { clearTimeout(timer); resolveLine(line); },
        reject: err => { clearTimeout(timer); rejectLine(err); },
      };
      proc.stdin.write(`${payload}\n`);
    });
    const parsed = JSON.parse(raw) as { choiceId?: string; choice?: string };
    const found =
      (parsed.choiceId ? legalActions.find(a => a.id === parsed.choiceId) : undefined) ??
      (parsed.choice ? legalActions.find(a => a.choice === parsed.choice) : undefined);
    if (!found) {
      throw new Error(`External policy ${this.id} returned non-legal choice: ${raw}`);
    }
    return found;
  }

  async close(): Promise<void> {
    if (!this.proc) return;
    const p = this.proc;
    this.proc = null;
    try { p.stdin.end(); } catch { /* ignore */ }
    p.kill('SIGTERM');
  }
}

export function parseGauntletArgs(argv: string[], env: Record<string, string | undefined> = process.env): GauntletOptions {
  const opts: GauntletOptions = {
    candidate: 'high-elo-v1-mcts-v2',
    teamFile: GAUNTLET_DEFAULT_TEAM,
    poolPath: GAUNTLET_POOL_PATH,
    opponents: [...GAUNTLET_OPPONENTS],
    pairs: 2,
    seed: 980100,
    deadlineMs: 5000,
    outDir: null,
    dryRun: false,
    probeKakuna: false,
    externalCommands: {
      'foul-play': env.FOUL_PLAY_CMD,
      'metamon-kadabra3': env.METAMON_KADABRA3_CMD,
      'metamon-kakuna': env.METAMON_KAKUNA_CMD,
    },
  };
  const next = (i: number, flag: string) => {
    const v = argv[i + 1];
    if (v === undefined || v.startsWith('--')) throw new Error(`Missing value for ${flag}`);
    return v;
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--probe-kakuna') opts.probeKakuna = true;
    else if (a === '--candidate') opts.candidate = next(i++, a);
    else if (a === '--team') opts.teamFile = next(i++, a);
    else if (a === '--pool') opts.poolPath = next(i++, a);
    else if (a === '--out') opts.outDir = next(i++, a);
    else if (a === '--pairs') opts.pairs = Number(next(i++, a));
    else if (a === '--seed') opts.seed = Number(next(i++, a));
    else if (a === '--deadline-ms') opts.deadlineMs = Number(next(i++, a));
    else if (a === '--foul-play-cmd') opts.externalCommands['foul-play'] = next(i++, a);
    else if (a === '--kadabra3-cmd') opts.externalCommands['metamon-kadabra3'] = next(i++, a);
    else if (a === '--kakuna-cmd') opts.externalCommands['metamon-kakuna'] = next(i++, a);
    else if (a === '--opponents') {
      const list = next(i++, a).split(',').map(s => s.trim()).filter(Boolean);
      for (const id of list) {
        if (!(GAUNTLET_OPPONENTS as readonly string[]).includes(id)) {
          throw new Error(`Unknown gauntlet opponent: ${id}`);
        }
      }
      opts.opponents = list as GauntletOpponentId[];
    } else if (a === '-h' || a === '--help') {
      console.log('Usage: npx tsx scripts/eval-gauntlet-1800.ts [--dry-run] [--probe-kakuna] [--candidate id] [--team file] [--opponents csv] [--pairs n] [--seed n] [--deadline-ms n] [--out dir]');
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  if (!Number.isInteger(opts.pairs) || opts.pairs < 1) throw new Error('--pairs must be >= 1');
  if (opts.probeKakuna) opts.opponents = ['metamon-kakuna', 'high-elo-v1-mcts-v2'];
  return opts;
}

export function loadGauntletPool(poolPath: string) {
  const doc = JSON.parse(readFileSync(poolPath, 'utf8')) as {
    version: string;
    teams: GauntletArchetype[];
  };
  return doc.teams.map(t => ({
    name: t.name,
    archetype: t.archetype,
    team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)),
  }));
}

async function createGauntletPolicy(
  id: string,
  seed: number,
  deadlineMs: number,
  externalCommands: GauntletOptions['externalCommands'],
): Promise<Policy & { close?: () => Promise<void> }> {
  if (isChampionLadderPolicy(id)) {
    return createChampionLadderPolicy(id, seed);
  }
  if (id === 'foul-play' || id === 'metamon-kadabra3' || id === 'metamon-kakuna') {
    const cmd = externalCommands[id];
    if (!cmd) {
      throw new Error(
        `External opponent "${id}" is not configured. Supply --${id === 'foul-play' ? 'foul-play-cmd' : id === 'metamon-kadabra3' ? 'kadabra3-cmd' : 'kakuna-cmd'} or the corresponding env var.`,
      );
    }
    return new SubprocessJsonlPolicy(id, cmd, deadlineMs);
  }
  throw new Error(`Unsupported gauntlet policy: ${id}`);
}

export async function runGauntlet(opts: GauntletOptions) {
  const candidateTeam = assertLegalTeam(validateTeamFile(opts.teamFile));
  const pool = loadGauntletPool(opts.poolPath);
  const totalScheduledGames = pool.length * opts.opponents.length * opts.pairs * 2;
  const availability = {
    'high-elo-v1-mcts-v2': true,
    'foul-play': Boolean(opts.externalCommands['foul-play']),
    'metamon-kadabra3': Boolean(opts.externalCommands['metamon-kadabra3']),
    'metamon-kakuna': Boolean(opts.externalCommands['metamon-kakuna']),
  };

  if (opts.dryRun) {
    return {
      mode: 'dry-run',
      candidate: opts.candidate,
      teamFile: opts.teamFile,
      poolPath: opts.poolPath,
      archetypeCount: pool.length,
      archetypes: pool.map(p => ({ name: p.name, archetype: p.archetype })),
      opponents: opts.opponents,
      pairs: opts.pairs,
      totalScheduledGames,
      availability,
      gate0Ready: availability['foul-play'] && availability['metamon-kakuna'],
    };
  }

  for (const oppId of opts.opponents) {
    if (oppId !== 'high-elo-v1-mcts-v2' && !opts.externalCommands[oppId]) {
      throw new Error(
        `Cannot run gauntlet opponent "${oppId}" without its command configured. Run with --dry-run to inspect availability.`,
      );
    }
  }

  const rows: GauntletGameRow[] = [];
  for (let oIdx = 0; oIdx < opts.opponents.length; oIdx++) {
    const oppId = opts.opponents[oIdx]!;
    for (let tIdx = 0; tIdx < pool.length; tIdx++) {
      const oppTeam = pool[tIdx]!;
      for (let p = 0; p < opts.pairs; p++) {
        const pairId = `${oppId}-${oppTeam.name}-p${p}`;
        const base = opts.seed + oIdx * 100_000 + tIdx * 1000 + p * 37;
        const simSeed: [number, number, number, number] = [base + 1, base + 2, base + 3, base + 4];
        for (const side of ['p1', 'p2'] as const) {
          const candSeed = base + (side === 'p1' ? 101 : 202);
          const oppSeed = base + (side === 'p1' ? 303 : 404);
          const lats: number[] = [];
          let misses = 0;
          let fallbacks = 0;
          const candRaw = await createGauntletPolicy(opts.candidate, candSeed, opts.deadlineMs, opts.externalCommands);
          const oppRaw = await createGauntletPolicy(oppId, oppSeed, opts.deadlineMs, opts.externalCommands);
          const candWrapped = withDeadline(candRaw, {
            deadlineMs: opts.deadlineMs,
            fallback: positionalHeuristic.create(candSeed ^ 0x55aa),
            onDecision: r => {
              lats.push(r.latencyMs);
              if (r.deadlineMissed) misses++;
              if (r.fallbackUsed) fallbacks++;
            },
          });

          let score: number | null = null;
          let turns = 0;
          let rejected = 0;
          let error: string | null = null;
          try {
            const res = await runBattle({
              id: `g1800-${opts.candidate}-${pairId}-${side}`,
              format: 'gen9ou',
              seed: simSeed,
              p1: { name: 'P1', team: side === 'p1' ? candidateTeam : oppTeam.team, policy: side === 'p1' ? candWrapped : oppRaw },
              p2: { name: 'P2', team: side === 'p2' ? candidateTeam : oppTeam.team, policy: side === 'p2' ? candWrapped : oppRaw },
            });
            turns = res.turns;
            rejected = res.rejected.p1.length + res.rejected.p2.length;
            if (!res.winner || rejected > 0) error = 'unfinished_or_rejected';
            else score = res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
          } catch (e) {
            error = String(e);
          } finally {
            await candRaw.close?.().catch(() => {});
            await oppRaw.close?.().catch(() => {});
          }
          lats.sort((a, b) => a - b);
          rows.push({
            candidate: opts.candidate,
            opponent: oppId,
            archetype: oppTeam.archetype,
            teamName: oppTeam.name,
            pairId,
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
          });
        }
      }
    }
  }

  const completed = rows.filter(r => r.score !== null);
  const meanScore = (xs: GauntletGameRow[]) =>
    xs.length ? +(xs.reduce((s, r) => s + (r.score ?? 0), 0) / xs.length).toFixed(4) : null;

  const perOpponent: Record<string, number | null> = {};
  for (const oppId of opts.opponents) {
    perOpponent[oppId] = meanScore(completed.filter(r => r.opponent === oppId));
  }
  const perArchetype: Record<string, number | null> = {};
  for (const t of pool) {
    perArchetype[t.name] = meanScore(completed.filter(r => r.teamName === t.name));
  }
  const archValues = Object.values(perArchetype).filter((v): v is number => v !== null);
  const overallScore = meanScore(completed);
  const minArchetypeScore = archValues.length ? Math.min(...archValues) : null;
  const blendedRankScore =
    overallScore !== null && minArchetypeScore !== null
      ? +(0.7 * overallScore + 0.3 * minArchetypeScore).toFixed(4)
      : null;

  // Pair-averaged win-diff against 0.50 for CI reporting.
  const pairDiffs: number[] = [];
  const byPair = new Map<string, GauntletGameRow[]>();
  for (const r of completed) {
    const arr = byPair.get(r.pairId) ?? [];
    arr.push(r);
    byPair.set(r.pairId, arr);
  }
  for (const pairRows of byPair.values()) {
    const avg = pairRows.reduce((s, r) => s + (r.score ?? 0), 0) / pairRows.length;
    pairDiffs.push(avg - 0.5);
  }
  const vsEvenCI = pairDiffs.length >= 2 ? pairedInterval(pairDiffs) : null;

  const externalSubset = completed.filter(r => r.opponent === 'foul-play' || r.opponent === 'metamon-kakuna');
  const mctsV2VsExternal = externalSubset.length ? meanScore(externalSubset) : null;
  const kakunaScore = perOpponent['metamon-kakuna'] ?? null;
  const mctsAnchorScore = perOpponent['high-elo-v1-mcts-v2'] ?? null;

  const report = {
    mode: opts.probeKakuna ? 'probe-kakuna' : 'gauntlet',
    candidate: opts.candidate,
    teamFile: opts.teamFile,
    pairs: opts.pairs,
    totalScheduledGames,
    completedGames: completed.length,
    errorGames: rows.length - completed.length,
    overallScore,
    minArchetypeScore,
    blendedRankScore,
    vsEvenCI,
    perOpponent,
    perArchetype,
    gate0: {
      gauntletUnsaturated: mctsV2VsExternal !== null ? mctsV2VsExternal < 0.6 : null,
      mctsV2VsExternal,
      kakunaDistillationTeacherFlag:
        kakunaScore !== null && mctsAnchorScore !== null ? mctsAnchorScore - kakunaScore >= 0.15 : null,
    },
    rows,
  };

  if (opts.outDir) {
    mkdirSync(opts.outDir, { recursive: true });
    writeFileSync(join(opts.outDir, 'report.json'), `${JSON.stringify(report, null, 2)}\n`);
  }
  return report;
}

const invokedAsScript = (() => {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return import.meta.url === pathToFileURL(resolve(entry)).href;
  } catch {
    return false;
  }
})();

if (invokedAsScript) {
  const opts = parseGauntletArgs(process.argv.slice(2));
  const result = await runGauntlet(opts);
  const summary = { ...result } as Record<string, unknown>;
  delete summary.rows;
  console.log(JSON.stringify(summary, null, 2));
}
