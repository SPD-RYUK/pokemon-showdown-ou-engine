/**
 * Gauntlet-1800 Raw-Protocol BattleStream Runner.
 *
 * Referees head-to-head Gen 9 OU games directly inside the pinned local
 * `pokemon-showdown` BattleStream with strict per-seat stream isolation:
 *   - Candidate seat (`high-elo-v1-mcts-v2` etc.) uses native `PlayerView` + `Observation`.
 *   - External opponent seat (`foul-play`, `metamon-kadabra3`, `metamon-kakuna`)
 *     receives ONLY its own raw Showdown per-seat protocol lines over JSONL stdin/stdout
 *     so its native parser (`fp.battle.protocol` / `MetamonBackendBattle`) and hidden
 *     belief/recurrent state stay 100% faithful with ZERO hidden-opponent leakage.
 *
 * Usage:
 *   npx tsx scripts/gauntlet-protocol.ts --opponents foul-play --pairs 1 --limit 2 --out data/runs/gauntlet-smoke-fp
 *   npx tsx scripts/gauntlet-protocol.ts --probe-kakuna --pairs 4 --out data/runs/gauntlet-1800-kakuna-probe
 *   npx tsx scripts/gauntlet-protocol.ts --opponents foul-play,metamon-kadabra3,metamon-kakuna,high-elo-v1-mcts-v2 --pairs 2 --out data/runs/gauntlet-1800-gate0
 */
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import { requestType } from '../src/engine/actions.js';
import { ChoiceSession } from '../src/engine/chooser.js';
import { PlayerView } from '../src/engine/state.js';
import type { ChoiceRequest, PlayerId, Policy, Winner } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, type Team } from '../src/engine/validate.js';
import { createChampionLadderPolicy, isChampionLadderPolicy } from '../src/policies/champion-mcts.js';
import { withDeadline } from '../src/policies/deadline.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { pairedInterval } from '../src/report/stats.js';
import { GAUNTLET_DEFAULT_TEAM, GAUNTLET_POOL_PATH, loadGauntletPool } from './eval-gauntlet-1800.js';

const { BattleStream, getPlayerStreams, Teams } = Showdown;

type OpponentId = 'high-elo-v1-mcts-v2' | 'foul-play' | 'metamon-kadabra3' | 'metamon-kakuna';

interface ExternalSpec {
  python: string;
  args: string[];
  env?: Record<string, string>;
}

const DEFAULT_SPECS: Record<Exclude<OpponentId, 'high-elo-v1-mcts-v2'>, ExternalSpec> = {
  'foul-play': {
    python: 'data/runs/external/foul-play/.venv/bin/python',
    args: ['scripts/external/foul_play_adapter.py', '--format', 'gen9ou', '--search-time-ms', '1500'],
  },
  'metamon-kadabra3': {
    python: 'data/runs/external/metamon/.venv/bin/python',
    args: ['scripts/external/metamon_adapter.py', '--model', 'Kadabra3', '--device', 'auto'],
    env: { METAMON_CACHE_DIR: resolve('data/runs/external/metamon-cache') },
  },
  'metamon-kakuna': {
    python: 'data/runs/external/metamon/.venv/bin/python',
    args: ['scripts/external/metamon_adapter.py', '--model', 'Kakuna', '--device', 'auto'],
    env: { METAMON_CACHE_DIR: resolve('data/runs/external/metamon-cache') },
  },
};

class ProtocolAdapterClient {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private buffer = '';
  private waiters: Array<{ resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }> = [];

  constructor(
    readonly id: string,
    private readonly spec: ExternalSpec,
    private readonly timeoutMs: number,
  ) {}

  async start(): Promise<Record<string, unknown>> {
    if (this.proc) return { ready: true };
    const proc = spawn(this.spec.python, this.spec.args, {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, ...(this.spec.env ?? {}) },
    });
    proc.stdout.setEncoding('utf8');
    proc.stdout.on('data', (chunk: string) => {
      this.buffer += chunk;
      while (true) {
        const nl = this.buffer.indexOf('\n');
        if (nl === -1) break;
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        if (!line) continue;
        const w = this.waiters.shift();
        if (!w) continue;
        try {
          w.resolve(JSON.parse(line) as Record<string, unknown>);
        } catch (e) {
          w.reject(new Error(`${this.id} invalid JSONL: ${line} (${String(e)})`));
        }
      }
    });
    proc.stderr.setEncoding('utf8');
    proc.stderr.on('data', (chunk: string) => {
      if (process.env.GAUNTLET_DEBUG === '1') process.stderr.write(`[${this.id}] ${chunk}`);
    });
    proc.on('exit', code => {
      while (this.waiters.length) {
        this.waiters.shift()!.reject(new Error(`${this.id} exited with code ${code}`));
      }
      this.proc = null;
    });
    this.proc = proc;
    return this.nextResponse(180_000);
  }

  private nextResponse(timeoutMs = this.timeoutMs): Promise<Record<string, unknown>> {
    return new Promise((resolveRes, rejectRes) => {
      const entry = {
        resolve: (v: Record<string, unknown>) => { clearTimeout(timer); resolveRes(v); },
        reject: (e: Error) => { clearTimeout(timer); rejectRes(e); },
      };
      const timer = setTimeout(() => {
        const idx = this.waiters.indexOf(entry);
        if (idx >= 0) this.waiters.splice(idx, 1);
        rejectRes(new Error(`${this.id} timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.waiters.push(entry);
    });
  }

  sendNoWait(msg: Record<string, unknown>): void {
    if (!this.proc) throw new Error(`${this.id} not started`);
    this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
  }

  async sendAndWait(msg: Record<string, unknown>, timeoutMs = this.timeoutMs): Promise<Record<string, unknown>> {
    const p = this.nextResponse(timeoutMs);
    this.sendNoWait(msg);
    return p;
  }

  async close(): Promise<void> {
    if (!this.proc) return;
    const p = this.proc;
    this.proc = null;
    try { p.stdin.end(); } catch { /* ignore */ }
    p.kill('SIGTERM');
  }
}

interface GameRow {
  gameId: string;
  candidate: string;
  opponent: OpponentId;
  archetype: string;
  teamName: string;
  pairId: string;
  side: PlayerId;
  score: number | null;
  turns: number;
  candFallbacks: number;
  oppFallbacks: number;
  candMisses: number;
  rejected: number;
  meanCandMs: number;
  error: string | null;
}

async function runSingleBattle(params: {
  id: string;
  seed: [number, number, number, number];
  p1Team: Team;
  p2Team: Team;
  candSide: PlayerId;
  candPolicy: Policy;
  oppPolicy?: Policy;
  oppAdapter?: ProtocolAdapterClient;
  deadlineMs: number;
}): Promise<{
  winner: Winner;
  turns: number;
  rejected: number;
  candFallbacks: number;
  oppFallbacks: number;
  candMisses: number;
  meanCandMs: number;
}> {
  const stream = new BattleStream();
  const streams = getPlayerStreams(stream);
  const viewCand = new PlayerView(params.candSide);
  const viewOpp = params.oppPolicy ? new PlayerView(params.candSide === 'p1' ? 'p2' : 'p1') : null;
  const oppSide: PlayerId = params.candSide === 'p1' ? 'p2' : 'p1';
  const nameToPlayer = new Map<string, PlayerId>([['P1', 'p1'], ['P2', 'p2']]);

  let winner: Winner = null;
  let turns = 0;
  let rejected = 0;
  let candFallbacks = 0;
  let oppFallbacks = 0;
  let candMisses = 0;
  const candLats: number[] = [];

  if (params.oppAdapter) {
    await params.oppAdapter.sendAndWait({
      type: 'init',
      battleId: params.id,
      side: oppSide,
      username: oppSide === 'p1' ? 'P1' : 'P2',
      opponentName: oppSide === 'p1' ? 'P2' : 'P1',
    });
  }

  const candWrapped = withDeadline(params.candPolicy, {
    deadlineMs: params.deadlineMs,
    fallback: positionalHeuristic.create(params.seed[0]! ^ 0x55aa),
    onDecision: r => {
      candLats.push(r.latencyMs);
      if (r.deadlineMissed) candMisses++;
      if (r.fallbackUsed) candFallbacks++;
    },
  });

  const spectatorLoop = (async () => {
    for await (const chunk of streams.spectator) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        if (line.startsWith('|turn|')) {
          const t = Number(line.slice('|turn|'.length));
          if (Number.isInteger(t)) turns = Math.max(turns, t);
        }
      }
    }
  })();

  const candLoop = (async () => {
    const session = new ChoiceSession();
    const ps = streams[params.candSide];
    for await (const chunk of ps) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        if (line.startsWith('|request|')) {
          session.acceptPending();
          const raw = line.slice('|request|'.length);
          if (!raw) continue;
          const req = JSON.parse(raw) as ChoiceRequest;
          const type = requestType(req);
          if (type === 'wait') continue;
          const legal = session.begin(req);
          if (!legal.length) continue;
          const obs = viewCand.observe({ battleId: params.id, format: 'gen9ou', request: req, requestType: type });
          const chosen = await candWrapped.choose(obs, legal);
          const action = legal.find(a => a.id === chosen.id) ?? legal[0]!;
          session.submit({ request: req, requestType: type, action, rqid: req.rqid ?? -1, turn: viewCand.turn });
          ps.write(action.choice);
        } else if (line.startsWith('|error|')) {
          rejected++;
          const msg = line.slice('|error|'.length);
          const unavailable = msg.startsWith('[Unavailable choice]');
          const prev = session.reject(msg, { awaitingCorrection: unavailable });
          if (!unavailable && prev) {
            const legal = session.begin(prev.request, { retry: true });
            if (legal.length) {
              const action = legal[0]!;
              session.submit({ request: prev.request, requestType: requestType(prev.request), action, rqid: prev.rqid, turn: viewCand.turn });
              ps.write(action.choice);
            }
          }
        } else {
          if (line.startsWith('|win|')) {
            const name = line.slice('|win|'.length).trim();
            winner = nameToPlayer.get(name) ?? winner;
          } else if (line.startsWith('|tie')) {
            winner = 'tie';
          }
          viewCand.apply(line);
        }
      }
    }
  })();

  const oppLoop = (async () => {
    const session = new ChoiceSession();
    const ps = streams[oppSide];
    for await (const chunk of ps) {
      for (const line of String(chunk).split('\n')) {
        if (!line) continue;
        if (line.startsWith('|request|')) {
          session.acceptPending();
          const raw = line.slice('|request|'.length);
          if (!raw) continue;
          const req = JSON.parse(raw) as ChoiceRequest;
          const type = requestType(req);
          if (type === 'wait') continue;
          const legal = session.begin(req);
          if (!legal.length) continue;

          if (params.oppAdapter) {
            const res = await params.oppAdapter.sendAndWait({
              type: 'choose',
              battleId: params.id,
              request: req,
              legalChoices: legal.map(a => a.choice),
            });
            if (res.fallback) oppFallbacks++;
            const wantChoice = String(res.choice ?? '');
            const action = legal.find(a => a.choice === wantChoice) ?? legal[0]!;
            session.submit({ request: req, requestType: type, action, rqid: req.rqid ?? -1, turn: 0 });
            ps.write(action.choice);
          } else if (params.oppPolicy && viewOpp) {
            const obs = viewOpp.observe({ battleId: params.id, format: 'gen9ou', request: req, requestType: type });
            const chosen = await params.oppPolicy.choose(obs, legal);
            const action = legal.find(a => a.id === chosen.id) ?? legal[0]!;
            session.submit({ request: req, requestType: type, action, rqid: req.rqid ?? -1, turn: viewOpp.turn });
            ps.write(action.choice);
          }
        } else if (line.startsWith('|error|')) {
          rejected++;
          const msg = line.slice('|error|'.length);
          const unavailable = msg.startsWith('[Unavailable choice]');
          const prev = session.reject(msg, { awaitingCorrection: unavailable });
          if (!unavailable && prev) {
            const retryLegal = session.begin(prev.request, { retry: true });
            if (retryLegal.length) {
              const action = retryLegal[0]!;
              session.submit({ request: prev.request, requestType: requestType(prev.request), action, rqid: prev.rqid, turn: 0 });
              ps.write(action.choice);
            }
          }
        } else {
          if (line.startsWith('|win|')) {
            const name = line.slice('|win|'.length).trim();
            winner = nameToPlayer.get(name) ?? winner;
          } else if (line.startsWith('|tie')) {
            winner = 'tie';
          }
          if (params.oppAdapter) {
            params.oppAdapter.sendNoWait({ type: 'line', line });
          } else if (viewOpp) {
            viewOpp.apply(line);
          }
        }
      }
    }
  })();

  streams.omniscient.write(`>start ${JSON.stringify({ formatid: 'gen9ou', seed: params.seed })}`);
  streams.omniscient.write(`>player p1 ${JSON.stringify({ name: 'P1', team: Teams.pack(params.p1Team) })}`);
  streams.omniscient.write(`>player p2 ${JSON.stringify({ name: 'P2', team: Teams.pack(params.p2Team) })}`);

  await Promise.all([spectatorLoop, candLoop, oppLoop]);
  if (params.oppAdapter) {
    await params.oppAdapter.sendAndWait({ type: 'end' });
  }
  const meanCandMs = candLats.length ? +(candLats.reduce((a, b) => a + b, 0) / candLats.length).toFixed(1) : 0;
  return { winner, turns, rejected, candFallbacks, oppFallbacks, candMisses, meanCandMs };
}

function parseArgs(argv: string[]) {
  const opts = {
    candidate: 'high-elo-v1-mcts-v2',
    teamFile: GAUNTLET_DEFAULT_TEAM,
    opponents: ['foul-play', 'metamon-kadabra3', 'metamon-kakuna', 'high-elo-v1-mcts-v2'] as OpponentId[],
    pairs: 2,
    seed: 980200,
    deadlineMs: 10_000,
    oppTimeoutMs: 45_000,
    searchTimeMs: 1500,
    limit: Infinity,
    outDir: 'data/runs/gauntlet-1800-gate0',
    resume: false,
  };
  const next = (i: number) => argv[i + 1]!;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === '--candidate') { opts.candidate = next(i); i++; }
    else if (a === '--team') { opts.teamFile = next(i); i++; }
    else if (a === '--pairs') { opts.pairs = Number(next(i)); i++; }
    else if (a === '--seed') { opts.seed = Number(next(i)); i++; }
    else if (a === '--deadline-ms') { opts.deadlineMs = Number(next(i)); i++; }
    else if (a === '--search-time-ms') { opts.searchTimeMs = Number(next(i)); i++; }
    else if (a === '--limit') { opts.limit = Number(next(i)); i++; }
    else if (a === '--out') { opts.outDir = next(i); i++; }
    else if (a === '--resume') { opts.resume = true; }
    else if (a === '--probe-kakuna') { opts.opponents = ['metamon-kakuna', 'high-elo-v1-mcts-v2']; }
    else if (a === '--opponents') { opts.opponents = next(i).split(',').filter(Boolean) as OpponentId[]; i++; }
    else throw new Error(`Unknown arg: ${a}`);
  }
  return opts;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  mkdirSync(opts.outDir, { recursive: true });
  const rowsPath = join(opts.outDir, 'rows.jsonl');

  const doneIds = new Set<string>();
  const rows: GameRow[] = [];
  if (opts.resume && existsSync(rowsPath)) {
    for (const line of readFileSync(rowsPath, 'utf8').trim().split('\n')) {
      if (!line) continue;
      const r = JSON.parse(line) as GameRow;
      rows.push(r);
      doneIds.add(r.gameId);
    }
  }

  const candTeam = assertLegalTeam(validateTeamFile(opts.teamFile));
  const pool = loadGauntletPool(GAUNTLET_POOL_PATH);
  if (!isChampionLadderPolicy(opts.candidate)) {
    throw new Error(`Unsupported candidate: ${opts.candidate}`);
  }

  let playedNow = 0;
  for (let oIdx = 0; oIdx < opts.opponents.length; oIdx++) {
    const oppId = opts.opponents[oIdx]!;
    let adapter: ProtocolAdapterClient | undefined;
    let oppPolicy: (Policy & { close?: () => Promise<void> }) | undefined;
    let candPolicy: (Policy & { close?: () => Promise<void> }) | undefined;

    try {
      candPolicy = await createChampionLadderPolicy(opts.candidate, opts.seed + oIdx * 1000);
      if (oppId === 'high-elo-v1-mcts-v2') {
        oppPolicy = await createChampionLadderPolicy('high-elo-v1-mcts-v2', opts.seed + 777_777);
      } else {
        const spec = { ...DEFAULT_SPECS[oppId] };
        if (oppId === 'foul-play') {
          spec.args = ['scripts/external/foul_play_adapter.py', '--format', 'gen9ou', '--search-time-ms', String(opts.searchTimeMs)];
        }
        adapter = new ProtocolAdapterClient(oppId, spec, opts.oppTimeoutMs);
        const ready = await adapter.start();
        console.log(`[gauntlet] started ${oppId}: ${JSON.stringify(ready)}`);
      }

      for (let tIdx = 0; tIdx < pool.length; tIdx++) {
        const oppTeam = pool[tIdx]!;
        for (let p = 0; p < opts.pairs; p++) {
          const pairId = `${oppId}-${oppTeam.name}-p${p}`;
          const base = opts.seed + oIdx * 100_000 + tIdx * 1000 + p * 37;
          const simSeed: [number, number, number, number] = [base + 1, base + 2, base + 3, base + 4];
          for (const side of ['p1', 'p2'] as const) {
            if (playedNow >= opts.limit) break;
            const gameId = `gp-${opts.candidate}-${pairId}-${side}`;
            if (doneIds.has(gameId)) continue;
            playedNow++;

            let row: GameRow;
            try {
              const res = await runSingleBattle({
                id: gameId,
                seed: simSeed,
                p1Team: side === 'p1' ? candTeam : oppTeam.team,
                p2Team: side === 'p2' ? candTeam : oppTeam.team,
                candSide: side,
                candPolicy,
                oppPolicy,
                oppAdapter: adapter,
                deadlineMs: opts.deadlineMs,
              });
              const score =
                !res.winner ? null : res.winner === 'tie' ? 0.5 : res.winner === side ? 1 : 0;
              row = {
                gameId,
                candidate: opts.candidate,
                opponent: oppId,
                archetype: oppTeam.archetype,
                teamName: oppTeam.name,
                pairId,
                side,
                score,
                turns: res.turns,
                candFallbacks: res.candFallbacks,
                oppFallbacks: res.oppFallbacks,
                candMisses: res.candMisses,
                rejected: res.rejected,
                meanCandMs: res.meanCandMs,
                error: !res.winner ? 'unfinished' : null,
              };
            } catch (e) {
              row = {
                gameId,
                candidate: opts.candidate,
                opponent: oppId,
                archetype: oppTeam.archetype,
                teamName: oppTeam.name,
                pairId,
                side,
                score: null,
                turns: 0,
                candFallbacks: 0,
                oppFallbacks: 0,
                candMisses: 0,
                rejected: 0,
                meanCandMs: 0,
                error: String(e),
              };
            }
            rows.push(row);
            doneIds.add(gameId);
            appendFileSync(rowsPath, `${JSON.stringify(row)}\n`);
            console.log(
              `[gauntlet] ${rows.length} ${oppId} ${oppTeam.name} ${side} score=${row.score} turns=${row.turns} fb=${row.candFallbacks}/${row.oppFallbacks} rej=${row.rejected} ms=${row.meanCandMs}${row.error ? ` err=${row.error}` : ''}`,
            );
          }
          if (playedNow >= opts.limit) break;
        }
        if (playedNow >= opts.limit) break;
      }
    } finally {
      await adapter?.close().catch(() => {});
      await oppPolicy?.close?.().catch(() => {});
      await candPolicy?.close?.().catch(() => {});
    }
    if (playedNow >= opts.limit) break;
  }

  const completed = rows.filter(r => r.score !== null);
  const mean = (xs: GameRow[]) => (xs.length ? +(xs.reduce((s, r) => s + (r.score ?? 0), 0) / xs.length).toFixed(4) : null);
  const perOpponent: Record<string, { score: number | null; games: number; oppFallbacks: number; rejected: number }> = {};
  for (const oppId of opts.opponents) {
    const sub = completed.filter(r => r.opponent === oppId);
    perOpponent[oppId] = {
      score: mean(sub),
      games: sub.length,
      oppFallbacks: sub.reduce((s, r) => s + r.oppFallbacks, 0),
      rejected: sub.reduce((s, r) => s + r.rejected, 0),
    };
  }
  const perArchetype: Record<string, number | null> = {};
  for (const t of pool) {
    const sub = completed.filter(r => r.teamName === t.name);
    if (sub.length) perArchetype[t.name] = mean(sub);
  }
  const pairDiffs: number[] = [];
  const byPair = new Map<string, GameRow[]>();
  for (const r of completed) {
    const arr = byPair.get(r.pairId) ?? [];
    arr.push(r);
    byPair.set(r.pairId, arr);
  }
  for (const ps of byPair.values()) {
    pairDiffs.push(ps.reduce((s, r) => s + (r.score ?? 0), 0) / ps.length - 0.5);
  }
  const vsExternal = completed.filter(r => r.opponent === 'foul-play' || r.opponent === 'metamon-kakuna');
  const mctsV2VsExternal = mean(vsExternal);
  const kakunaScore = perOpponent['metamon-kakuna']?.score ?? null;

  const report = {
    candidate: opts.candidate,
    teamFile: opts.teamFile,
    pairs: opts.pairs,
    completedGames: completed.length,
    errorGames: rows.length - completed.length,
    overallScore: mean(completed),
    vsEvenCI: pairDiffs.length >= 2 ? pairedInterval(pairDiffs) : null,
    perOpponent,
    perArchetype,
    gate0: {
      mctsV2VsExternal,
      gauntletUnsaturated: mctsV2VsExternal !== null ? mctsV2VsExternal < 0.6 : null,
      kakunaDistillationTeacherFlag:
        kakunaScore !== null ? (1 - kakunaScore) - kakunaScore >= 0.15 : null,
    },
  };
  writeFileSync(join(opts.outDir, 'report.json'), `${JSON.stringify({ ...report, rows }, null, 2)}\n`);
  console.log(JSON.stringify(report, null, 2));
}

const invoked = (() => {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return import.meta.url === pathToFileURL(resolve(entry)).href;
  } catch {
    return false;
  }
})();
if (invoked) await main();
