export interface Interval {
  n: number;
  mean: number;
  lower: number;
  upper: number;
}

// Two-sided 97.5% Student-t critical values for df 1..30.
const T_975 = [
  12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
  2.201, 2.179, 2.16, 2.145, 2.131, 2.12, 2.11, 2.101, 2.093, 2.086,
  2.08, 2.074, 2.069, 2.064, 2.06, 2.056, 2.052, 2.048, 2.045, 2.042,
];

function tCritical95(df: number): number {
  if (df <= 30) return T_975[df - 1]!;
  if (df <= 60) return 2.0;
  if (df <= 120) return 1.98;
  return 1.96;
}

/**
 * Two-sided 95% confidence interval for the mean of paired differences.
 *
 * One sample has no estimable spread, so its interval is unbounded: promotion
 * can never be claimed from a single pair.
 */
export function pairedInterval(diffs: number[], confidence = 0.95): Interval {
  if (diffs.length === 0) throw new Error('pairedInterval needs at least one paired difference');
  if (confidence !== 0.95) throw new Error('pairedInterval currently supports 95% intervals only');

  const n = diffs.length;
  const mean = diffs.reduce((sum, diff) => sum + diff, 0) / n;
  if (n === 1) return { n, mean, lower: -Infinity, upper: Infinity };

  const variance = diffs.reduce((sum, diff) => sum + (diff - mean) ** 2, 0) / (n - 1);
  const halfWidth = tCritical95(n - 1) * Math.sqrt(variance / n);
  return { n, mean, lower: mean - halfWidth, upper: mean + halfWidth };
}

/** Battle score with ties as half a win. */
export function battleScore(outcome: 'win' | 'loss' | 'tie'): number {
  if (outcome === 'win') return 1;
  if (outcome === 'tie') return 0.5;
  return 0;
}
