import { describe, expect, it } from 'vitest';
import { freezeDataset, type AliasedReplayRecord, type ReplayAlias } from '../src/data/freeze.js';

const ts = (iso: string): number => Math.floor(Date.parse(iso) / 1000);

const alias = (id: string, uploadISO?: string, rating?: number): ReplayAlias => ({
  id,
  source: `https://replay.example/${id}`,
  retrievedAt: '2026-06-01T00:00:00.000Z',
  ...(uploadISO !== undefined ? { uploadTime: ts(uploadISO) } : {}),
  ...(rating !== undefined ? { rating } : {}),
});

const rec = (
  contentHash: string,
  overrides: Partial<AliasedReplayRecord> = {},
): AliasedReplayRecord => ({
  id: `gen9ou-${contentHash}`,
  format: 'gen9ou',
  players: ['Alpha', 'Bravo'],
  log: '|turn|1\n|win|Alpha',
  contentHash,
  source: `https://replay.example/${contentHash}`,
  retrievedAt: '2026-06-01T00:00:00.000Z',
  winner: 'Alpha',
  ...overrides,
});

const CUTOFF = '2026-01-01';

describe('freezeDataset date partitioning', () => {
  it('puts train strictly before the cutoff and evaluation on/after it', () => {
    const before = rec('aa-before', { aliases: [alias('a1', '2025-12-31T23:59:59.000Z', 1700)] });
    const onCutoff = rec('bb-on', { aliases: [alias('a2', '2026-01-01T00:00:00.000Z', 1700)] });
    const after = rec('cc-after', { aliases: [alias('a3', '2026-01-02T00:00:00.000Z', 1700)] });

    const frozen = freezeDataset([after, before, onCutoff], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-before']);
    expect(frozen.evaluation).toEqual(['bb-on', 'cc-after']);
    expect(frozen.excluded).toEqual([]);
  });

  it('uses the earliest alias uploadTime as the publication date', () => {
    const record = rec('aa-cross', {
      aliases: [
        alias('a1', '2027-03-01T00:00:00.000Z', 1700),
        alias('a2', '2025-03-01T00:00:00.000Z', 1700),
      ],
    });

    const frozen = freezeDataset([record], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-cross']);
    expect(frozen.evaluation).toEqual([]);
  });

  it('ignores retrievedAt and top-level fields when aliases are present', () => {
    const record = rec('aa-late-alias', {
      uploadTime: ts('2024-01-01T00:00:00.000Z'),
      rating: 2000,
      aliases: [
        {
          id: 'a1',
          source: 'https://replay.example/a1',
          retrievedAt: '2024-01-01T00:00:00.000Z',
          uploadTime: ts('2026-06-01T00:00:00.000Z'),
          rating: 1500,
        },
      ],
    });

    const frozen = freezeDataset([record], CUTOFF, 1600);

    expect(frozen.evaluation).toEqual(['aa-late-alias']);
    expect(frozen.train).toEqual([]);
    expect(frozen.highRated).toEqual([]);
  });

  it('falls back to top-level rating/uploadTime when a record has no aliases', () => {
    const dated = rec('aa-top', { uploadTime: ts('2025-06-01T00:00:00.000Z'), rating: 1700 });
    const undated = rec('bb-top-undated');

    const frozen = freezeDataset([dated, undated], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-top']);
    expect(frozen.highRated).toEqual(['aa-top']);
    expect(frozen.excluded).toEqual(['bb-top-undated']);
  });

  it('excludes undated records even when every alias carries a rating', () => {
    const record = rec('aa-undated', { aliases: [alias('a1', undefined, 1900), alias('a2', undefined, 1800)] });

    const frozen = freezeDataset([record], CUTOFF, 1600);

    expect(frozen.train).toEqual([]);
    expect(frozen.evaluation).toEqual([]);
    expect(frozen.highRated).toEqual([]);
    expect(frozen.excluded).toEqual(['aa-undated']);
  });

  it('accepts millisecond and ISO-string uploadTimes', () => {
    const ms = rec('aa-ms', {
      aliases: [{ id: 'a1', source: 's', retrievedAt: '2026-06-01T00:00:00.000Z', uploadTime: Date.parse('2025-06-01T00:00:00.000Z') }],
    });
    const iso = rec('bb-iso', {
      aliases: [{ id: 'a2', source: 's', retrievedAt: '2026-06-01T00:00:00.000Z', uploadTime: '2027-06-01T00:00:00.000Z' }],
    });

    const frozen = freezeDataset([ms, iso], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-ms']);
    expect(frozen.evaluation).toEqual(['bb-iso']);
  });
});

describe('freezeDataset alias grouping', () => {
  it('keeps records sharing an alias together even when their own earliest dates straddle the cutoff', () => {
    const a = rec('aa-linked', {
      aliases: [
        alias('shared', '2026-06-01T00:00:00.000Z', 1700),
        alias('early', '2025-01-01T00:00:00.000Z', 1700),
      ],
    });
    const b = rec('bb-linked', { aliases: [alias('shared', '2026-06-01T00:00:00.000Z', 1700)] });

    const frozen = freezeDataset([b, a], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-linked', 'bb-linked']);
    expect(frozen.evaluation).toEqual([]);
    expect(frozen.highRated).toEqual(['aa-linked', 'bb-linked']);
  });

  it('links a record to another record by the record id appearing as an alias id', () => {
    const top = rec('aa-top', { id: 'gen9ou-shared', uploadTime: ts('2027-01-01T00:00:00.000Z'), rating: 1700 });
    const other = rec('bb-other', { aliases: [alias('gen9ou-shared', '2025-01-01T00:00:00.000Z', 1700)] });

    const frozen = freezeDataset([top, other], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-top', 'bb-other']);
    expect(frozen.evaluation).toEqual([]);
  });

  it('emits a duplicated content hash once, in the grouped partition', () => {
    const a = rec('aa-dup', { aliases: [alias('a1', '2025-01-01T00:00:00.000Z', 1700)] });
    const b = rec('aa-dup', { id: 'gen9ou-other', aliases: [alias('a2', '2027-01-01T00:00:00.000Z', 1700)] });

    const frozen = freezeDataset([a, b], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-dup']);
    expect(frozen.evaluation).toEqual([]);
    expect(frozen.coverage.total).toBe(1);
  });
});

describe('freezeDataset rating choice', () => {
  it('uses the minimum alias rating when aliases disagree', () => {
    const low = rec('aa-low', {
      aliases: [alias('a1', '2025-06-01T00:00:00.000Z', 1800), alias('a2', '2025-06-02T00:00:00.000Z', 1500)],
    });
    const high = rec('bb-high', {
      aliases: [alias('a3', '2025-06-01T00:00:00.000Z', 1800), alias('a4', '2025-06-02T00:00:00.000Z', 1700)],
    });

    const frozen = freezeDataset([low, high], CUTOFF, 1600);

    expect(frozen.train).toEqual(['aa-low', 'bb-high']);
    expect(frozen.highRated).toEqual(['bb-high']);
    expect(frozen.coverage.train.minRating).toBe(1500);
    expect(frozen.coverage.train.maxRating).toBe(1700);
  });

  it('applies the conservative rating across a whole alias group', () => {
    const a = rec('aa-group', { aliases: [alias('shared', '2025-06-01T00:00:00.000Z', 1800)] });
    const b = rec('bb-group', { aliases: [alias('shared', '2025-06-01T00:00:00.000Z', 1400)] });

    const frozen = freezeDataset([a, b], CUTOFF, 1600);

    expect(frozen.highRated).toEqual([]);
  });

  it('is inclusive of the minRating threshold and ignores missing ratings as unknown, not zero', () => {
    const atThreshold = rec('aa-at', { aliases: [alias('a1', '2025-06-01T00:00:00.000Z', 1600)] });
    const knownAndUnknown = rec('bb-mixed', {
      aliases: [alias('a2', '2025-06-01T00:00:00.000Z', 1700), alias('a3', '2025-06-01T00:00:00.000Z')],
    });
    const below = rec('cc-below', { aliases: [alias('a4', '2025-06-01T00:00:00.000Z', 1599)] });

    const frozen = freezeDataset([below, knownAndUnknown, atThreshold], CUTOFF, 1600);

    expect(frozen.highRated).toEqual(['aa-at', 'bb-mixed']);
  });

  it('keeps dated records with no rating in train/evaluation but out of highRated', () => {
    const unratedTrain = rec('aa-unrated', { aliases: [alias('a1', '2025-06-01T00:00:00.000Z')] });
    const unratedEval = rec('bb-unrated', { aliases: [alias('a2', '2027-06-01T00:00:00.000Z')] });

    const frozen = freezeDataset([unratedTrain, unratedEval], CUTOFF, 0);

    expect(frozen.train).toEqual(['aa-unrated']);
    expect(frozen.evaluation).toEqual(['bb-unrated']);
    expect(frozen.highRated).toEqual([]);
    expect(frozen.coverage.train.ratedCount).toBe(0);
    expect(frozen.coverage.train.unratedCount).toBe(1);
    expect(frozen.coverage.train.minRating).toBeNull();
  });
});

describe('freezeDataset determinism and no overlap', () => {
  const dataset = (): AliasedReplayRecord[] => [
    rec('cc-eval', { aliases: [alias('a3', '2027-06-01T00:00:00.000Z', 1500)] }),
    rec('aa-train', { aliases: [alias('a1', '2025-06-01T00:00:00.000Z', 1900)] }),
    rec('dd-excluded', { aliases: [alias('a4', undefined, 1900)] }),
    rec('bb-train-cross', {
      aliases: [alias('a2', '2025-07-01T00:00:00.000Z', 1700), alias('a5', '2028-01-01T00:00:00.000Z', 1700)],
    }),
  ];

  it('sorts every array and returns identical output for shuffled input without mutating it', () => {
    const input = dataset();
    const before = JSON.stringify(input);
    const forward = freezeDataset(input, CUTOFF, 1600);
    const reversed = freezeDataset([...input].reverse(), CUTOFF, 1600);

    expect(reversed).toEqual(forward);
    expect(JSON.stringify(reversed)).toBe(JSON.stringify(forward));
    expect(JSON.stringify(input)).toBe(before);
    for (const key of ['train', 'evaluation', 'highRated', 'excluded'] as const) {
      expect(forward[key]).toEqual([...forward[key]].sort());
    }
  });

  it('has no overlap between partitions and highRated is a subset of the dated records', () => {
    const frozen = freezeDataset(dataset(), CUTOFF, 1600);
    const overlap = (a: string[], b: string[]) => a.filter(hash => b.includes(hash));

    expect(overlap(frozen.train, frozen.evaluation)).toEqual([]);
    expect(overlap(frozen.train, frozen.excluded)).toEqual([]);
    expect(overlap(frozen.evaluation, frozen.excluded)).toEqual([]);
    expect(overlap(frozen.highRated, frozen.excluded)).toEqual([]);
    for (const hash of frozen.highRated) {
      expect([...frozen.train, ...frozen.evaluation]).toContain(hash);
    }
    for (const key of ['train', 'evaluation', 'highRated', 'excluded'] as const) {
      expect(new Set(frozen[key]).size).toBe(frozen[key].length);
    }
    expect(frozen.coverage.total).toBe(frozen.train.length + frozen.evaluation.length + frozen.excluded.length);
  });

  it('exposes a stable top-level key order for deterministic JSON', () => {
    const frozen = freezeDataset(dataset(), CUTOFF, 1600);

    expect(Object.keys(frozen)).toEqual(['cutoff', 'minRating', 'train', 'evaluation', 'highRated', 'excluded', 'coverage']);
    expect(frozen.cutoff).toBe(CUTOFF);
    expect(frozen.minRating).toBe(1600);
  });
});

describe('freezeDataset coverage summary', () => {
  it('reports per-partition date and rating coverage', () => {
    const frozen = freezeDataset(
      [
        rec('aa-train', { aliases: [alias('a1', '2025-01-15T00:00:00.000Z', 1500)] }),
        rec('bb-train', {
          aliases: [alias('a2', '2025-12-15T00:00:00.000Z', 1900), alias('a3', '2029-01-01T00:00:00.000Z', 1900)],
        }),
        rec('cc-eval', { aliases: [alias('a4', '2026-03-01T00:00:00.000Z')] }),
        rec('dd-excluded', { aliases: [alias('a5', undefined, 1800)] }),
      ],
      CUTOFF,
      1600,
    );

    expect(frozen.coverage).toMatchObject({
      total: 4,
      ratedCount: 3,
      unratedCount: 1,
      earliestDate: '2025-01-15',
      latestDate: '2026-03-01',
      minRating: 1500,
      maxRating: 1900,
    });
    expect(frozen.coverage.train).toMatchObject({
      count: 2,
      earliestDate: '2025-01-15',
      latestDate: '2025-12-15',
      ratedCount: 2,
      unratedCount: 0,
      minRating: 1500,
      maxRating: 1900,
    });
    expect(frozen.coverage.evaluation).toMatchObject({
      count: 1,
      earliestDate: '2026-03-01',
      latestDate: '2026-03-01',
      ratedCount: 0,
      unratedCount: 1,
      minRating: null,
      maxRating: null,
    });
    expect(frozen.coverage.highRated).toMatchObject({ count: 1, earliestDate: '2025-12-15', latestDate: '2025-12-15' });
    expect(frozen.coverage.excluded).toMatchObject({
      count: 1,
      earliestDate: null,
      latestDate: null,
      ratedCount: 1,
      minRating: 1800,
      maxRating: 1800,
    });
  });

  it('returns an empty, well-formed freeze for no records', () => {
    const frozen = freezeDataset([], CUTOFF, 1600);

    expect(frozen.train).toEqual([]);
    expect(frozen.evaluation).toEqual([]);
    expect(frozen.highRated).toEqual([]);
    expect(frozen.excluded).toEqual([]);
    expect(frozen.coverage).toMatchObject({
      total: 0,
      ratedCount: 0,
      unratedCount: 0,
      earliestDate: null,
      latestDate: null,
      minRating: null,
      maxRating: null,
    });
    expect(frozen.coverage.train).toMatchObject({ count: 0, earliestDate: null, latestDate: null, minRating: null });
  });
});

describe('freezeDataset validation', () => {
  it.each([
    '',
    '2026-1-01',
    '2026/01/01',
    '2026-13-01',
    '2026-00-10',
    '2026-02-30',
    '2025-02-29',
    '2026-01-01T00:00:00.000Z',
    'not-a-date',
  ])('rejects invalid cutoff %j', cutoff => {
    expect(() => freezeDataset([], cutoff, 1600)).toThrow(/invalid cutoff/i);
  });

  it('rejects a null cutoff at runtime', () => {
    expect(() => freezeDataset([], null as unknown as string, 1600)).toThrow(/invalid cutoff/i);
  });

  it('accepts a real leap day cutoff', () => {
    expect(() => freezeDataset([], '2024-02-29', 1600)).not.toThrow();
  });

  it.each([Number.NaN, Number.POSITIVE_INFINITY, '1600'])('rejects invalid minRating %j', minRating => {
    expect(() => freezeDataset([], CUTOFF, minRating as number)).toThrow(/minRating/i);
  });
});
