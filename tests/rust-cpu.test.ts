import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  buildBenchmarkVerdict,
  cpuBreakdownMs,
  cpuUsageDeltaMs,
  decisionsPerCpuHour,
  parseChildRusageStderr,
  runRustTasksMeasured,
  summarizeLabelAgreement,
} from '../scripts/rust-trial.js';

describe('cpuUsageDeltaMs', () => {
  it('sums user+system deltas in ms and clamps regressions to zero', () => {
    expect(cpuUsageDeltaMs({ user: 1_000_000, system: 500_000 }, { user: 1_250_000, system: 600_000 })).toBe(350);
    expect(cpuUsageDeltaMs({ user: 10, system: 10 }, { user: 0, system: 0 })).toBe(0);
  });
});

describe('cpuBreakdownMs', () => {
  it('includes Node, binary-child and python-wrapper CPU', () => {
    const cpu = cpuBreakdownMs({
      nodeUserUs: 100_000, nodeSystemUs: 50_000,
      childUserUs: 200_000, childSystemUs: 25_000,
      wrapperUserUs: 30_000, wrapperSystemUs: 10_000,
    });
    expect(cpu.nodeCpuMs).toBe(150);
    expect(cpu.binaryChildCpuMs).toBe(225);
    expect(cpu.wrapperCpuMs).toBe(40);
    expect(cpu.childCpuMs).toBe(265);
    expect(cpu.totalCpuMs).toBe(415);
  });

  it('derives decisions per CPU-hour and guards zero CPU', () => {
    expect(decisionsPerCpuHour(12, 3600_000)).toBe(12);
    expect(decisionsPerCpuHour(6, 1800_000)).toBe(12);
    expect(decisionsPerCpuHour(6, 0)).toBe(0);
  });
});

describe('parseChildRusageStderr', () => {
  it('extracts the rusage marker amid binary stderr noise', () => {
    const stderr = [
      'some warning from binary',
      'POKESHOW_RUSAGE_CHILDREN {"childUserUs":12345,"childSystemUs":678,"wrapperUserUs":9000,"wrapperSystemUs":1000}',
    ].join('\n');
    expect(parseChildRusageStderr(stderr)).toEqual({
      childUserUs: 12345, childSystemUs: 678, wrapperUserUs: 9000, wrapperSystemUs: 1000,
    });
  });

  it('returns null when no marker is present (fail closed, never wall-clock fallback)', () => {
    expect(parseChildRusageStderr('only noise\n')).toBeNull();
  });
});

describe('summarizeLabelAgreement', () => {
  it('counts only genuine accelerated labels; fallback copies never count', () => {
    const summary = summarizeLabelAgreement([
      { rawRustLabel: 'move:1', showdownLabel: 'move:1', genuine: true },
      { rawRustLabel: 'move:2', showdownLabel: 'move:1', genuine: true },
      // Raw label exists but gate closed (echo/fixture): raw probe only.
      { rawRustLabel: 'move:1', showdownLabel: 'move:1', genuine: false },
      { rawRustLabel: 'switch:2', showdownLabel: 'move:3', genuine: false },
      // Fallback: production label is a copy of Showdown, raw is null.
      { rawRustLabel: null, showdownLabel: 'move:1', genuine: false },
    ]);
    expect(summary.rawProbe).toEqual({ agree: 2, total: 4, rate: 0.5 });
    expect(summary.genuine).toEqual({ agree: 1, total: 2, rate: 0.5 });
    expect(summary.agree).toBe(1);
    expect(summary.total).toBe(2);
    expect(summary.fallbackExcluded).toBe(3);
  });

  it('empty genuine set has rate 0, not a tautology', () => {
    const summary = summarizeLabelAgreement([
      { rawRustLabel: null, showdownLabel: 'move:1', genuine: false },
    ]);
    expect(summary.genuine).toEqual({ agree: 0, total: 0, rate: 0 });
    expect(summary.rawProbe.total).toBe(0);
  });
});

describe('buildBenchmarkVerdict', () => {
  const base = {
    fixtureClean: true,
    supportedMechanics: ['action mapping'],
    failedMechanics: [] as string[],
    showdownDecisionsPerCpuHour: 100,
    rawDecisionsPerCpuHour: 400,
    safeDecisionsPerCpuHour: 300,
    genuine: { agree: 10, total: 10, rate: 1 },
    rawProbe: { agree: 10, total: 10, rate: 1 },
  };

  it('refuses promotion even with perfect agreement and a large safe gain (single-seed limitation)', () => {
    const verdict = buildBenchmarkVerdict(base);
    expect(verdict.promotion).toBe('refused');
    expect(verdict.failClosed).toBe(false);
    expect(verdict.reasons).toContain('single-seed-showdown-reference');
    expect(verdict.recommendation).toMatch(/refuse promotion/i);
    expect(verdict.recommendation).toMatch(/single-seed/i);
    expect(verdict.measuredGainSafePerCpuHour).toBe(3);
    expect(verdict.recommendation).toMatch(/safe/i);
  });

  it('fails closed on any fixture mismatch and routes to Showdown', () => {
    const verdict = buildBenchmarkVerdict({ ...base, fixtureClean: false, failedMechanics: ['tera (mismatch)'] });
    expect(verdict.promotion).toBe('refused');
    expect(verdict.failClosed).toBe(true);
    expect(verdict.reasons).toContain('fixture-mismatch-fail-closed');
    expect(verdict.recommendation).toMatch(/fail closed/i);
    expect(verdict.recommendation).toMatch(/Showdown/);
  });

  it('refuses promotion when there are no genuine accelerated labels', () => {
    const verdict = buildBenchmarkVerdict({
      ...base,
      safeDecisionsPerCpuHour: 0,
      genuine: { agree: 0, total: 0, rate: 0 },
    });
    expect(verdict.promotion).toBe('refused');
    expect(verdict.reasons).toContain('no-genuine-accelerated-labels');
  });
});

describe('runRustTasksMeasured (real child rusage)', () => {
  it('reports real binary-child user+sys CPU via the python wrapper', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'pokeshow-rusage-'));
    try {
      const fake = join(dir, 'fake-binary');
      writeFileSync(fake, [
        '#!/usr/bin/env node',
        'let d="";process.stdin.on("data",c=>d+=c);process.stdin.on("end",()=>{',
        'const end=Date.now()+80;while(Date.now()<end){}',
        'const req=JSON.parse(d);process.stdout.write(JSON.stringify({results:req.tasks.map(t=>({id:t.id,ok:true}))}));});',
        '',
      ].join('\n'));
      chmodSync(fake, 0o755);
      const run = await runRustTasksMeasured(fake, [{ id: 'x', type: 'step', state: 's' } as never]);
      expect(run.results.get('x')).toMatchObject({ ok: true });
      expect(run.cpu.binaryChildCpuMs).toBeGreaterThan(0);
      expect(run.cpu.wrapperCpuMs).toBeGreaterThanOrEqual(0);
      expect(run.cpu.nodeCpuMs).toBeGreaterThanOrEqual(0);
      expect(run.cpu.totalCpuMs).toBeCloseTo(
        run.cpu.nodeCpuMs + run.cpu.binaryChildCpuMs + run.cpu.wrapperCpuMs, 9,
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);
});
