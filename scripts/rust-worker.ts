/**
 * Milestone 9B.3: persistent batched Rust worker and an identical-workload
 * benchmark against the spawn-per-call runner. Offline lab only: nothing
 * routes production decisions through it and Showdown stays authoritative.
 *
 * Protocol (rust/src/main.rs `--persistent`): one compact JSON request per
 * stdin line, {"seq":N,"tasks":[...]}, answered in order by one stdout line
 * {"seq":N,"results":[...]}. Requests may be pipelined. The worker fails
 * closed: a seq, id or framing mismatch, a timeout, or process exit kills
 * the process and rejects every pending and later request.
 *
 * Usage:
 *   cargo build --release --locked --manifest-path rust/Cargo.toml
 *   npx tsx scripts/rust-worker.ts --out <fresh-dir> [--calls 200] [--tasks-per-call 4]
 *     [--rounds 5] [--bin <binary>]... [--patched] [--no-cpu]
 * `--patched` stages the Spikes-patched lab binary via scripts/rust-spikes-patch.ts
 * and benchmarks it after the pinned baseline.
 */
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { arch, cpus, platform } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { validateTeamFile } from '../src/engine/validate.js';
import {
  parseChildRusageStderr,
  setsToPokeState,
  type ChildRusage,
  type RustAction,
  type TrialSet,
} from './rust-trial.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
export const BASELINE_BIN = join(ROOT, 'rust/target/release/pokeshow-rust-trial');

export interface WorkerTask {
  id: string;
  type: string;
  state: string;
  s1?: RustAction;
  s2?: RustAction;
  s1First?: boolean;
  branchOnDamage?: boolean;
  candidates?: RustAction[];
  responses?: RustAction[];
  [key: string]: unknown;
}

export type TaskResult = Record<string, any>;
export type ResultMap = Map<string, TaskResult>;

// Runs argv[1:] with inherited stdio (no copying through Python) and reports
// the Rust child's own user+sys CPU after it exits.
const RUSAGE_EXEC_WRAPPER = [
  'import json, resource, subprocess, sys',
  'proc = subprocess.run(sys.argv[1:])',
  'c = resource.getrusage(resource.RUSAGE_CHILDREN)',
  's = resource.getrusage(resource.RUSAGE_SELF)',
  'sys.stderr.write("POKESHOW_RUSAGE_CHILDREN " + json.dumps({',
  '    "childUserUs": int(round(c.ru_utime * 1000000)),',
  '    "childSystemUs": int(round(c.ru_stime * 1000000)),',
  '    "wrapperUserUs": int(round(s.ru_utime * 1000000)),',
  '    "wrapperSystemUs": int(round(s.ru_stime * 1000000)),',
  '}) + "\\n")',
  'sys.exit(proc.returncode)',
].join('\n');

function spawnRust(binaryPath: string, args: string[], measureCpu: boolean): ChildProcessWithoutNullStreams {
  return measureCpu
    ? spawn('python3', ['-c', RUSAGE_EXEC_WRAPPER, binaryPath, ...args], { stdio: ['pipe', 'pipe', 'pipe'] })
    : spawn(binaryPath, args, { stdio: ['pipe', 'pipe', 'pipe'] });
}

export class LineDecoder {
  pending = '';

  push(chunk: string): string[] {
    this.pending += chunk;
    const parts = this.pending.split('\n');
    this.pending = parts.pop() ?? '';
    return parts.filter(line => line.trim().length > 0);
  }
}

interface PendingRequest {
  seq: number;
  ids: string[];
  resolve: (results: ResultMap) => void;
  reject: (error: Error) => void;
  timer: NodeJS.Timeout | null;
}

export interface RustWorkerOptions {
  /** Per-request deadline; exceeding it kills the worker (fail closed). */
  timeoutMs?: number;
  /** Run under the rusage wrapper so close() reports the Rust child CPU. */
  measureCpu?: boolean;
}

export class RustWorker {
  readonly binaryPath: string;
  requests = 0;
  childCpu: ChildRusage | null = null;
  private readonly child: ChildProcessWithoutNullStreams;
  private readonly timeoutMs: number | undefined;
  private readonly measureCpu: boolean;
  private readonly queue: PendingRequest[] = [];
  private readonly decoder = new LineDecoder();
  private nextSeq = 1;
  private stderr = '';
  private failure: Error | null = null;
  private closing = false;
  private readonly exited: Promise<{ code: number | null; signal: NodeJS.Signals | null }>;

  private constructor(binaryPath: string, options: RustWorkerOptions) {
    this.binaryPath = binaryPath;
    this.timeoutMs = options.timeoutMs;
    this.measureCpu = Boolean(options.measureCpu);
    this.child = spawnRust(binaryPath, ['--persistent'], this.measureCpu);
    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', (chunk: string) => {
      for (const line of this.decoder.push(chunk)) this.onLine(line);
    });
    this.child.stderr.on('data', (chunk: Buffer) => { this.stderr += chunk.toString(); });
    this.child.stdin.on('error', (error: Error) => this.fail(`rust worker stdin error: ${error.message}`));
    this.exited = new Promise(resolveExit => {
      this.child.on('error', error => {
        this.fail(`rust worker spawn error: ${error.message}`);
        resolveExit({ code: null, signal: null });
      });
      this.child.on('close', (code, signal) => {
        if (this.measureCpu) this.childCpu = parseChildRusageStderr(this.stderr);
        this.fail(this.closing
          ? 'rust worker closed'
          : `rust worker is dead: exited code=${code} signal=${signal} ${this.stderr.slice(0, 300)}`);
        resolveExit({ code, signal });
      });
    });
  }

  static start(binaryPath: string, options: RustWorkerOptions = {}): RustWorker {
    if (!existsSync(binaryPath)) throw new Error(`rust worker binary missing at ${binaryPath}`);
    return new RustWorker(binaryPath, options);
  }

  get alive(): boolean {
    return this.failure === null && !this.closing;
  }

  run(tasks: WorkerTask[]): Promise<ResultMap> {
    if (this.closing && !this.failure) return Promise.reject(new Error('rust worker closed'));
    if (this.failure) return Promise.reject(this.failure);
    const seq = this.nextSeq++;
    this.requests++;
    return new Promise<ResultMap>((resolveRun, rejectRun) => {
      const request: PendingRequest = {
        seq, ids: tasks.map(t => t.id), resolve: resolveRun, reject: rejectRun, timer: null,
      };
      if (this.timeoutMs !== undefined) {
        request.timer = setTimeout(
          () => this.fail(`rust worker request seq=${seq} timed out after ${this.timeoutMs}ms`, true),
          this.timeoutMs,
        );
      }
      this.queue.push(request);
      this.child.stdin.write(`${JSON.stringify({ seq, tasks })}\n`);
    });
  }

  /** Graceful shutdown: EOF on stdin, wait for exit, return its status. */
  async close(): Promise<{ code: number | null; signal: NodeJS.Signals | null }> {
    if (!this.closing && !this.failure) {
      this.closing = true;
      this.child.stdin.end();
    }
    return this.exited;
  }

  kill(): void {
    this.fail('rust worker is dead: killed', true);
  }

  private onLine(line: string): void {
    const head = this.queue[0];
    let parsed: { seq?: unknown; results?: TaskResult[]; error?: unknown };
    try {
      parsed = JSON.parse(line) as typeof parsed;
    } catch {
      this.fail(`rust worker emitted non-JSON line: ${line.slice(0, 200)}`, true);
      return;
    }
    if (!head) { this.fail('rust worker answered with no request outstanding', true); return; }
    if (parsed.error !== undefined) { this.fail(`rust worker request error: ${String(parsed.error)}`, true); return; }
    if (parsed.seq !== head.seq) { this.fail(`rust worker seq mismatch: got ${String(parsed.seq)} expected ${head.seq}`, true); return; }
    const results = parsed.results ?? [];
    const ids = results.map(r => String(r.id));
    if (ids.length !== head.ids.length || ids.some((id, i) => id !== head.ids[i])) {
      this.fail(`rust worker result ids do not match request seq=${head.seq}`, true);
      return;
    }
    this.queue.shift();
    if (head.timer) clearTimeout(head.timer);
    const map: ResultMap = new Map();
    for (const result of results) map.set(String(result.id), result);
    head.resolve(map);
  }

  private fail(message: string, killProcess = false): void {
    if (!this.failure) this.failure = new Error(message);
    for (const request of this.queue.splice(0)) {
      if (request.timer) clearTimeout(request.timer);
      request.reject(this.failure);
    }
    if (killProcess) {
      this.child.stdin.destroy();
      this.child.kill('SIGKILL');
    }
  }
}

export interface SpawnRun {
  results: ResultMap;
  wallMs: number;
  childCpu: ChildRusage | null;
}

/** The spawn-per-call baseline: one process per batch, same JSON as rust-trial. */
export async function runSpawnPerCall(
  binaryPath: string, tasks: WorkerTask[], options: { measureCpu?: boolean } = {},
): Promise<SpawnRun> {
  const started = performance.now();
  const measureCpu = Boolean(options.measureCpu);
  const { stdout, stderr } = await new Promise<{ stdout: string; stderr: string }>((resolveRun, rejectRun) => {
    const child = spawnRust(binaryPath, [], measureCpu);
    let out = '';
    let err = '';
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => { out += chunk; });
    child.stderr.on('data', (chunk: Buffer) => { err += chunk.toString(); });
    child.on('error', rejectRun);
    child.on('close', code => {
      if (code === 0) resolveRun({ stdout: out, stderr: err });
      else rejectRun(new Error(`rust binary exited ${code}: ${err.slice(0, 500)}`));
    });
    child.stdin.end(JSON.stringify({ tasks }));
  });
  const wallMs = performance.now() - started;
  const parsed = JSON.parse(stdout) as { results: TaskResult[] };
  const results: ResultMap = new Map();
  for (const result of parsed.results) results.set(String(result.id), result);
  const childCpu = measureCpu ? parseChildRusageStderr(stderr) : null;
  if (measureCpu && !childCpu) throw new Error('missing POKESHOW_RUSAGE_CHILDREN marker; refusing wall-clock-only CPU');
  return { results, wallMs, childCpu };
}

const TIMING_FIELDS = new Set(['computeMs', 'conversionMs', 'rolloutMs']);

export function stripTimings(result: TaskResult): TaskResult {
  return Object.fromEntries(Object.entries(result).filter(([key]) => !TIMING_FIELDS.has(key)));
}

export function resultsDigest(batches: ResultMap[]): string {
  const hash = createHash('sha256');
  for (const batch of batches) {
    for (const [id, result] of batch) hash.update(`${id}\t${JSON.stringify(stripTimings(result))}\n`);
    hash.update('--\n');
  }
  return hash.digest('hex');
}

const move = (index: number): RustAction => ({ kind: 'move', index });
const tera = (index: number): RustAction => ({ kind: 'moveTera', index });
const sw = (index: number): RustAction => ({ kind: 'switch', index });

let curatedStates: string[] | null = null;

function curatedPairStates(): string[] {
  if (curatedStates) return curatedStates;
  const teams = ['balance', 'offense', 'stall'].map(name =>
    validateTeamFile(join(ROOT, `data/teams/curated/${name}.txt`)).team as TrialSet[]);
  const states: string[] = [];
  for (const p1 of teams) for (const p2 of teams) states.push(setsToPokeState(p1, p2));
  curatedStates = states;
  return states;
}

/**
 * Deterministic mixed workload over the nine ordered curated pairings:
 * every third task is a full 13x6 lead `decide`, the rest are `step` and
 * `options` probes. Both arms receive the exact same batches.
 */
export function buildWorkload(opts: { calls: number; tasksPerCall: number }): WorkerTask[][] {
  const states = curatedPairStates();
  const candidates = [0, 1, 2, 3].flatMap(i => [move(i), tera(i)]).concat([1, 2, 3, 4, 5].map(sw));
  const responses = [0, 1, 2, 3].map(move).concat([sw(1), sw(2)]);
  const batches: WorkerTask[][] = [];
  let n = 0;
  for (let call = 0; call < opts.calls; call++) {
    const batch: WorkerTask[] = [];
    for (let t = 0; t < opts.tasksPerCall; t++, n++) {
      const state = states[n % states.length]!;
      const id = `c${call}-t${t}`;
      const kind = n % 3;
      if (kind === 0) batch.push({ id, type: 'decide', state, candidates, responses, branchOnDamage: false });
      else if (kind === 1) batch.push({ id, type: 'step', state, s1: move(n % 4), s2: move((n >> 2) % 4), branchOnDamage: true });
      else batch.push({ id, type: 'options', state });
    }
    batches.push(batch);
  }
  return batches;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))]!;
}

const median = (values: number[]): number => percentile(values, 0.5);

export interface ArmReport {
  processes: number;
  rounds: { wallMs: number; nodeCpuMs: number; digest: string }[];
  medianWallMs: number;
  medianNodeCpuMs: number;
  perCallMs: { p50: number; p95: number; max: number };
  firstCallMs: number;
  callsPerSecond: number;
  /** Rust process user+sys CPU from one wrapped pass; null if skipped. */
  childCpuMs: number | null;
}

export interface PersistentBenchReport {
  binaryPath: string;
  binarySha256: string;
  workload: { calls: number; tasks: number; tasksPerCall: number; mix: string };
  workloadSha256: string;
  identicalResults: boolean;
  resultsDigest: string;
  spawnPerCall: ArmReport;
  persistent: ArmReport;
  speedup: { wall: number; perCallP50: number; childCpu: number | null };
  method: string;
  productionRouting: 'none';
}

interface ArmRun { wallMs: number; nodeCpuMs: number; perCall: number[]; digest: string }

const cpuMs = (before: NodeJS.CpuUsage): number => {
  const d = process.cpuUsage(before);
  return (d.user + d.system) / 1000;
};

async function runSpawnArm(binaryPath: string, workload: WorkerTask[][]): Promise<ArmRun> {
  const cpu = process.cpuUsage();
  const started = performance.now();
  const perCall: number[] = [];
  const maps: ResultMap[] = [];
  for (const batch of workload) {
    const t = performance.now();
    maps.push((await runSpawnPerCall(binaryPath, batch)).results);
    perCall.push(performance.now() - t);
  }
  return { wallMs: performance.now() - started, nodeCpuMs: cpuMs(cpu), perCall, digest: resultsDigest(maps) };
}

async function runPersistentArm(binaryPath: string, workload: WorkerTask[][]): Promise<ArmRun> {
  const cpu = process.cpuUsage();
  const started = performance.now();
  const worker = RustWorker.start(binaryPath);
  const perCall: number[] = [];
  const maps: ResultMap[] = [];
  try {
    for (const batch of workload) {
      const t = performance.now();
      maps.push(await worker.run(batch));
      perCall.push(performance.now() - t);
    }
  } finally {
    const exit = await worker.close();
    if (exit.code !== 0) throw new Error(`persistent worker exited ${exit.code}`);
  }
  return { wallMs: performance.now() - started, nodeCpuMs: cpuMs(cpu), perCall, digest: resultsDigest(maps) };
}

async function spawnChildCpuMs(binaryPath: string, workload: WorkerTask[][]): Promise<number> {
  let us = 0;
  for (const batch of workload) {
    const run = await runSpawnPerCall(binaryPath, batch, { measureCpu: true });
    us += run.childCpu!.childUserUs + run.childCpu!.childSystemUs;
  }
  return us / 1000;
}

async function persistentChildCpuMs(binaryPath: string, workload: WorkerTask[][]): Promise<number> {
  const worker = RustWorker.start(binaryPath, { measureCpu: true });
  for (const batch of workload) await worker.run(batch);
  await worker.close();
  if (!worker.childCpu) throw new Error('missing POKESHOW_RUSAGE_CHILDREN marker from persistent worker');
  return (worker.childCpu.childUserUs + worker.childCpu.childSystemUs) / 1000;
}

function summarizeArm(runs: ArmRun[], processes: number, calls: number, childCpuMs: number | null): ArmReport {
  const all = runs.flatMap(r => r.perCall);
  const medianWallMs = median(runs.map(r => r.wallMs));
  return {
    processes,
    rounds: runs.map(r => ({ wallMs: r.wallMs, nodeCpuMs: r.nodeCpuMs, digest: r.digest })),
    medianWallMs,
    medianNodeCpuMs: median(runs.map(r => r.nodeCpuMs)),
    perCallMs: { p50: percentile(all, 0.5), p95: percentile(all, 0.95), max: Math.max(...all) },
    firstCallMs: median(runs.map(r => r.perCall[0] ?? 0)),
    callsPerSecond: calls / (medianWallMs / 1000),
    childCpuMs,
  };
}

/**
 * Alternates arm order each round (ABBA...) on the identical workload. Wall
 * timing passes run the binary directly; the optional CPU pass reruns each
 * arm once under the rusage wrapper so Python startup never enters wall time.
 */
export async function benchmarkPersistent(opts: {
  binaryPath: string; workload: WorkerTask[][]; rounds: number; cpuPass: boolean;
}): Promise<PersistentBenchReport> {
  const { binaryPath, workload, rounds } = opts;
  const spawnRuns: ArmRun[] = [];
  const persistentRuns: ArmRun[] = [];
  for (let r = 0; r < rounds; r++) {
    if (r % 2 === 0) {
      spawnRuns.push(await runSpawnArm(binaryPath, workload));
      persistentRuns.push(await runPersistentArm(binaryPath, workload));
    } else {
      persistentRuns.push(await runPersistentArm(binaryPath, workload));
      spawnRuns.push(await runSpawnArm(binaryPath, workload));
    }
  }
  const digests = new Set([...spawnRuns, ...persistentRuns].map(r => r.digest));
  const spawnCpu = opts.cpuPass ? await spawnChildCpuMs(binaryPath, workload) : null;
  const persistentCpu = opts.cpuPass ? await persistentChildCpuMs(binaryPath, workload) : null;
  const calls = workload.length;
  const spawnPerCall = summarizeArm(spawnRuns, calls, calls, spawnCpu);
  const persistent = summarizeArm(persistentRuns, 1, calls, persistentCpu);
  return {
    binaryPath,
    binarySha256: createHash('sha256').update(readFileSync(binaryPath)).digest('hex'),
    workload: {
      calls,
      tasks: workload.reduce((sum, b) => sum + b.length, 0),
      tasksPerCall: workload[0]?.length ?? 0,
      mix: 'nine ordered curated pairings; task n: decide 13x6 (n%3=0), step (n%3=1), options (n%3=2)',
    },
    workloadSha256: createHash('sha256').update(JSON.stringify(workload)).digest('hex'),
    identicalResults: digests.size === 1,
    resultsDigest: [...digests][0] ?? '',
    spawnPerCall,
    persistent,
    speedup: {
      wall: spawnPerCall.medianWallMs / persistent.medianWallMs,
      perCallP50: spawnPerCall.perCallMs.p50 / persistent.perCallMs.p50,
      childCpu: spawnCpu !== null && persistentCpu ? spawnCpu / persistentCpu : null,
    },
    method: 'Sequential calls, one batch per call, same batches and binary for both arms; arm order alternates per round. Wall and per-call latency from performance.now() on direct spawns (persistent wall includes worker start and close). Node CPU from process.cpuUsage. Rust CPU from a separate pass under a python rusage exec wrapper (RUSAGE_CHILDREN, inherited stdio). Results compared after removing computeMs/conversionMs/rolloutMs.',
    productionRouting: 'none',
  };
}

export interface WorkerBenchArgs {
  out: string;
  calls: number;
  tasksPerCall: number;
  rounds: number;
  bins: string[];
  patched: boolean;
  cpuPass: boolean;
}

export function parseWorkerBenchArgs(argv: string[]): WorkerBenchArgs {
  const args: WorkerBenchArgs = { out: '', calls: 200, tasksPerCall: 4, rounds: 5, bins: [], patched: false, cpuPass: true };
  const positiveInt = (flag: string, value: string | undefined): number => {
    const n = Number(value);
    if (!Number.isInteger(n) || n < 1) throw new Error(`${flag} must be a positive integer, got ${value}`);
    return n;
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    const value = argv[i + 1];
    switch (flag) {
      case '--out': args.out = value ?? ''; i++; break;
      case '--calls': args.calls = positiveInt(flag, value); i++; break;
      case '--tasks-per-call': args.tasksPerCall = positiveInt(flag, value); i++; break;
      case '--rounds': args.rounds = positiveInt(flag, value); i++; break;
      case '--bin': if (!value) throw new Error('--bin needs a path'); args.bins.push(value); i++; break;
      case '--patched': args.patched = true; break;
      case '--no-cpu': args.cpuPass = false; break;
      default: throw new Error(`unknown flag ${flag}`);
    }
  }
  if (!args.out) throw new Error('--out <fresh-dir> is required');
  return args;
}

function summaryMarkdown(reports: { label: string; report: PersistentBenchReport }[]): string {
  const f = (n: number | null, d = 1) => (n === null ? 'n/a' : n.toFixed(d));
  const lines = ['# 9B.3 persistent Rust worker benchmark', ''];
  for (const { label, report } of reports) {
    const s = report.spawnPerCall;
    const p = report.persistent;
    lines.push(`## ${label}`, '');
    lines.push(`binary ${report.binaryPath} sha256 ${report.binarySha256}`);
    lines.push(`workload ${report.workload.calls} calls x ${report.workload.tasksPerCall} tasks, sha256 ${report.workloadSha256}`);
    lines.push(`identical results: ${report.identicalResults} (digest ${report.resultsDigest})`, '');
    lines.push('| arm | processes | median wall ms | calls/s | per-call p50 ms | p95 ms | first call ms | Node CPU ms | Rust CPU ms |');
    lines.push('|---|---|---|---|---|---|---|---|---|');
    for (const [name, arm] of [['spawn-per-call', s], ['persistent', p]] as const) {
      lines.push(`| ${name} | ${arm.processes} | ${f(arm.medianWallMs)} | ${f(arm.callsPerSecond)} | ${f(arm.perCallMs.p50, 3)} | ${f(arm.perCallMs.p95, 3)} | ${f(arm.firstCallMs, 3)} | ${f(arm.medianNodeCpuMs)} | ${f(arm.childCpuMs)} |`);
    }
    lines.push('', `speedup: wall ${f(report.speedup.wall, 2)}x, per-call p50 ${f(report.speedup.perCallP50, 2)}x, Rust CPU ${f(report.speedup.childCpu, 2)}x`, '');
  }
  lines.push('Production routing: none.', '');
  return lines.join('\n');
}

async function main(argv: string[]): Promise<void> {
  const args = parseWorkerBenchArgs(argv);
  const out = resolve(args.out);
  if (existsSync(out)) throw new Error(`refusing to reuse existing output directory ${out}`);
  const targets: { label: string; binaryPath: string }[] = [];
  if (args.bins.length === 0) targets.push({ label: 'pinned', binaryPath: BASELINE_BIN });
  args.bins.forEach((bin, i) => targets.push({ label: `bin${i}`, binaryPath: resolve(bin) }));
  if (args.patched) {
    const { ensurePatchedBinary } = await import('./rust-spikes-patch.js');
    targets.push({ label: 'spikes-patched', binaryPath: ensurePatchedBinary().binaryPath });
  }
  const workload = buildWorkload({ calls: args.calls, tasksPerCall: args.tasksPerCall });
  const reports: { label: string; report: PersistentBenchReport }[] = [];
  for (const target of targets) {
    const report = await benchmarkPersistent({ binaryPath: target.binaryPath, workload, rounds: args.rounds, cpuPass: args.cpuPass });
    reports.push({ label: target.label, report });
    console.log(`${target.label}: identical=${report.identicalResults} wall ${report.spawnPerCall.medianWallMs.toFixed(0)}ms -> ${report.persistent.medianWallMs.toFixed(0)}ms (${report.speedup.wall.toFixed(2)}x)`);
  }
  mkdirSync(out, { recursive: true });
  const environment = { node: process.version, platform: platform(), arch: arch(), cpu: cpus()[0]?.model ?? 'unknown', cpuCount: cpus().length };
  writeFileSync(join(out, 'report.json'), `${JSON.stringify({ generatedAt: new Date().toISOString(), args, environment, reports }, null, 2)}\n`);
  writeFileSync(join(out, 'summary.md'), summaryMarkdown(reports));
  console.log(`report: ${join(out, 'report.json')}`);
  if (reports.some(r => !r.report.identicalResults)) process.exitCode = 2;
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  main(process.argv.slice(2)).catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
