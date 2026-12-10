import { describe, expect, it } from 'vitest';
import { pairedInterval } from '../src/report/stats.js';

describe('pairedInterval', () => {
  it('rejects an empty sample', () => {
    expect(() => pairedInterval([])).toThrow(/at least one/);
  });

  it('never allows promotion from a single sample', () => {
    const interval = pairedInterval([1]);

    expect(interval.mean).toBe(1);
    expect(interval.lower).toBe(-Infinity);
    expect(interval.upper).toBe(Infinity);
    expect(interval.lower).not.toBeGreaterThan(0);
  });

  it('computes the 95% t interval for paired differences', () => {
    // n=10, mean=0.6, sample sd≈0.69921, se≈0.22112, t(0.975, 9)=2.262157
    const diffs = [1, 1, 0, 1, -1, 1, 1, 0, 1, 1];

    const interval = pairedInterval(diffs);

    expect(interval.n).toBe(10);
    expect(interval.mean).toBeCloseTo(0.6, 10);
    expect(interval.lower).toBeCloseTo(0.0999, 4);
    expect(interval.upper).toBeCloseTo(1.1001, 4);
  });

  it('keeps the lower bound above zero only when the evidence is consistently positive', () => {
    const positive = pairedInterval([0.5, 0.5, 0.5, 1, 1, 0.5, 1, 1, 0.5, 1]);
    const mixed = pairedInterval([1, -1, 1, -1, 1, -1, 1, -1, 1, -1]);

    expect(positive.lower).toBeGreaterThan(0);
    expect(mixed.lower).toBeLessThan(0);
    expect(mixed.mean).toBe(0);
  });

  it('is invariant to the order of the samples', () => {
    const a = pairedInterval([1, 0, 0.5, 1, -1]);
    const b = pairedInterval([-1, 1, 0.5, 0, 1]);

    expect(b).toEqual(a);
  });
});
