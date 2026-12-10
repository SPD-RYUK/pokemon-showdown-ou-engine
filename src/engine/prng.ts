/**
 * Small seeded PRNG (mulberry32).
 *
 * Deterministic across runs, workers and Node versions: every policy that
 * needs randomness owns one of these seeded independently from the simulator.
 */
export class Prng {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  /** Next unsigned 32-bit integer. */
  next(): number {
    let t = (this.state += 0x6d2b79f5) | 0;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    this.state = t | 0;
    return (t ^ (t >>> 14)) >>> 0;
  }

  /** Uniform float in [0, 1). */
  float(): number {
    return this.next() / 0x100000000;
  }

  /** Uniform integer in [0, maxExclusive). */
  int(maxExclusive: number): number {
    if (maxExclusive <= 0) throw new Error(`int() needs a positive bound, got ${maxExclusive}`);
    return Math.floor(this.float() * maxExclusive);
  }

  pick<T>(items: readonly T[]): T {
    if (items.length === 0) throw new Error('pick() needs a non-empty array');
    return items[this.int(items.length)] as T;
  }

  /** Fisher-Yates shuffle; returns a new array. */
  shuffle<T>(items: readonly T[]): T[] {
    const out = [...items];
    for (let i = out.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      [out[i], out[j]] = [out[j] as T, out[i] as T];
    }
    return out;
  }
}

/**
 * Derive a stable 32-bit seed from a base seed and labels (FNV-1a).
 * Used to give every battle, player and policy an independent seed.
 */
export function deriveSeed(base: number, ...labels: Array<string | number>): number {
  let hash = (0x811c9dc5 ^ (base >>> 0)) >>> 0;
  const text = labels.join(':');
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

/** Derive a Showdown PRNG seed (four uint32 values) for a battle. */
export function deriveBattleSeed(base: number, ...labels: Array<string | number>): [number, number, number, number] {
  return [
    deriveSeed(base, ...labels, 's0'),
    deriveSeed(base, ...labels, 's1'),
    deriveSeed(base, ...labels, 's2'),
    deriveSeed(base, ...labels, 's3'),
  ];
}
