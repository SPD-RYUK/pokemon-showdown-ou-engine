import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';

describe('Prng', () => {
  it('replays the same sequence for the same seed', () => {
    const a = new Prng(1234);
    const b = new Prng(1234);
    const seqA = Array.from({ length: 20 }, () => a.next());
    const seqB = Array.from({ length: 20 }, () => b.next());

    expect(seqB).toEqual(seqA);
  });

  it('produces a different sequence for a different seed', () => {
    const a = new Prng(1);
    const b = new Prng(2);

    expect(a.next()).not.toBe(b.next());
  });

  it('keeps floats in [0, 1) and ints in range', () => {
    const rng = new Prng(99);
    for (let i = 0; i < 1000; i++) {
      const f = rng.float();
      expect(f).toBeGreaterThanOrEqual(0);
      expect(f).toBeLessThan(1);
      const n = rng.int(7);
      expect(Number.isInteger(n)).toBe(true);
      expect(n).toBeGreaterThanOrEqual(0);
      expect(n).toBeLessThan(7);
    }
  });

  it('picks only from the given array', () => {
    const rng = new Prng(5);
    const items = ['a', 'b', 'c'] as const;
    for (let i = 0; i < 100; i++) expect(items).toContain(rng.pick(items));
  });

  it('shuffles deterministically without losing elements', () => {
    const a = new Prng(7).shuffle([1, 2, 3, 4, 5]);
    const b = new Prng(7).shuffle([1, 2, 3, 4, 5]);

    expect(a).toEqual(b);
    expect([...a].sort()).toEqual([1, 2, 3, 4, 5]);
  });
});
