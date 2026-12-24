import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { runRustTasks } from '../scripts/rust-trial.js';
import {
  LineDecoder,
  RustWorker,
  benchmarkPersistent,
  buildWorkload,
  parseWorkerBenchArgs,
  resultsDigest,
  runSpawnPerCall,
  stripTimings,
} from '../scripts/rust-worker.js';

const ROOT = join(import.meta.dirname, '..');
const BIN = join(ROOT, 'rust/target/release/pokeshow-rust-trial');

beforeAll(() => {
  // Always rebuild: the persistent mode lives in rust/src/main.rs and a
  // stale binary from before it would silently ignore --persistent.
  execFileSync('cargo', ['build', '--release', '--locked', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], {
    stdio: 'ignore',
  });
}, 300_000);

describe('LineDecoder', () => {
  it('reassembles lines split across chunks and keeps the partial tail', () => {
    const decoder = new LineDecoder();
    expect(decoder.push('{"a":1}\n{"b"')).toEqual(['{"a":1}']);
    expect(decoder.push(':2}\n\n{"c":3}\n')).toEqual(['{"b":2}', '{"c":3}']);
    expect(decoder.push('{"d"')).toEqual([]);
    expect(decoder.pending).toBe('{"d"');
  });
});

describe('stripTimings / resultsDigest', () => {
  it('drops only wall-clock fields so identical work digests identically', () => {
    const a = new Map([['x', { id: 'x', label: 1, computeMs: 1.2, conversionMs: 0.1, rolloutMs: 3 }]]);
    const b = new Map([['x', { id: 'x', label: 1, computeMs: 9.9, conversionMs: 0.7, rolloutMs: 1 }]]);
    expect(stripTimings(a.get('x')!)).toEqual({ id: 'x', label: 1 });
    expect(resultsDigest([a])).toBe(resultsDigest([b]));
    const c = new Map([['x', { id: 'x', label: 2, computeMs: 1.2 }]]);
    expect(resultsDigest([c])).not.toBe(resultsDigest([a]));
  });
});

describe('buildWorkload', () => {
  it('is deterministic, uses stable unique ids and mixes task types', () => {
    const one = buildWorkload({ calls: 3, tasksPerCall: 4 });
    const two = buildWorkload({ calls: 3, tasksPerCall: 4 });
    expect(JSON.stringify(one)).toBe(JSON.stringify(two));
    expect(one).toHaveLength(3);
    const ids = one.flat().map(t => t.id);
    expect(new Set(ids).size).toBe(12);
    expect(new Set(one.flat().map(t => t.type))).toEqual(new Set(['decide', 'step', 'options']));
  });
});

describe('RustWorker (persistent batched mode)', () => {
  it('returns the same results as spawn-per-call for identical batches', async () => {
    const workload = buildWorkload({ calls: 3, tasksPerCall: 3 });
    const worker = RustWorker.start(BIN);
    try {
      const persistent = [];
      for (const batch of workload) persistent.push(await worker.run(batch));
      const spawned = [];
      for (const batch of workload) spawned.push((await runRustTasks(BIN, batch)).results);
      expect(resultsDigest(persistent)).toBe(resultsDigest(spawned));
      for (const map of persistent) {
        for (const result of map.values()) expect(result.error).toBeUndefined();
      }
    } finally {
      expect(await worker.close()).toEqual({ code: 0, signal: null });
    }
  }, 120_000);

  it('pipelines concurrent batches in order on one process', async () => {
    const workload = buildWorkload({ calls: 4, tasksPerCall: 2 });
    const worker = RustWorker.start(BIN);
    const answers = await Promise.all(workload.map(batch => worker.run(batch)));
    answers.forEach((map, i) => {
      expect([...map.keys()]).toEqual(workload[i]!.map(t => t.id));
    });
    expect(worker.requests).toBe(4);
    await worker.close();
  }, 120_000);

  it('reports a panicking task as a per-task error and stays alive', async () => {
    const [batch] = buildWorkload({ calls: 1, tasksPerCall: 1 });
    const worker = RustWorker.start(BIN);
    const bad = await worker.run([{ id: 'bad', type: 'damage', state: batch![0]!.state, s1: { kind: 'move', index: 9 }, s2: { kind: 'move', index: 0 } }]);
    expect(String(bad.get('bad')?.error)).toMatch(/^panic:/);
    const good = await worker.run(batch!);
    expect(good.get(batch![0]!.id)?.error).toBeUndefined();
    await worker.close();
  }, 120_000);

  it('fails closed after the process dies and refuses work after close', async () => {
    const worker = RustWorker.start(BIN);
    worker.kill();
    await expect(worker.run([])).rejects.toThrow(/rust worker/);
    const closed = RustWorker.start(BIN);
    await closed.close();
    await expect(closed.run([])).rejects.toThrow(/closed/);
  }, 60_000);

  it('times out a request, kills the worker and rejects pending work', async () => {
    const workload = buildWorkload({ calls: 1, tasksPerCall: 30 });
    const worker = RustWorker.start(BIN, { timeoutMs: 1 });
    await expect(worker.run(workload[0]!)).rejects.toThrow(/timed out/);
    await expect(worker.run([])).rejects.toThrow(/rust worker/);
  }, 60_000);

  it('measures the Rust child CPU through the rusage wrapper', async () => {
    const workload = buildWorkload({ calls: 2, tasksPerCall: 3 });
    const worker = RustWorker.start(BIN, { measureCpu: true });
    for (const batch of workload) await worker.run(batch);
    const closed = await worker.close();
    expect(closed.code).toBe(0);
    expect(worker.childCpu).not.toBeNull();
    expect(worker.childCpu!.childUserUs + worker.childCpu!.childSystemUs).toBeGreaterThan(0);
    const measured = await runSpawnPerCall(BIN, workload[0]!, { measureCpu: true });
    expect(measured.childCpu).not.toBeNull();
  }, 120_000);
});

describe('benchmarkPersistent', () => {
  it('runs both arms on the identical workload and reports parity and timings', async () => {
    const workload = buildWorkload({ calls: 4, tasksPerCall: 2 });
    const report = await benchmarkPersistent({ binaryPath: BIN, workload, rounds: 2, cpuPass: true });
    expect(report.identicalResults).toBe(true);
    expect(report.workload.calls).toBe(4);
    expect(report.workload.tasks).toBe(8);
    expect(report.workloadSha256).toMatch(/^[0-9a-f]{64}$/);
    for (const arm of [report.spawnPerCall, report.persistent]) {
      expect(arm.rounds).toHaveLength(2);
      expect(arm.medianWallMs).toBeGreaterThan(0);
      expect(arm.perCallMs.p50).toBeGreaterThan(0);
      expect(arm.childCpuMs).not.toBeNull();
    }
    expect(report.persistent.processes).toBe(1);
    expect(report.spawnPerCall.processes).toBe(4);
    expect(report.productionRouting).toBe('none');
  }, 180_000);
});

describe('parseWorkerBenchArgs', () => {
  it('parses flags and rejects unknown or invalid ones', () => {
    expect(parseWorkerBenchArgs(['--out', 'x', '--calls', '10', '--tasks-per-call', '5', '--rounds', '3', '--bin', 'b', '--patched'])).toEqual({
      out: 'x', calls: 10, tasksPerCall: 5, rounds: 3, bins: ['b'], patched: true, cpuPass: true,
    });
    expect(parseWorkerBenchArgs(['--out', 'y', '--no-cpu']).cpuPass).toBe(false);
    expect(() => parseWorkerBenchArgs([])).toThrow(/--out/);
    expect(() => parseWorkerBenchArgs(['--out', 'x', '--calls', '0'])).toThrow(/--calls/);
    expect(() => parseWorkerBenchArgs(['--out', 'x', '--wat'])).toThrow(/unknown/);
  });
});
