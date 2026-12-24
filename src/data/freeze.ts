import { createHash } from 'node:crypto';
import type { ReplayRecord } from './replay-archive.js';

/**
 * One known publication of a replay. A deduplicated record can be known
 * under several aliases (different sources/IDs that carry the same battle);
 * every alias may report its own upload time and rating.
 */
export interface ReplayAlias {
  id: string;
  source: string;
  retrievedAt: string;
  rating?: number;
  /** Epoch seconds (Showdown `uploadtime`), epoch milliseconds, or an ISO string. */
  uploadTime?: number | string;
  /** Showdown's raw field name, accepted as a fallback for `uploadTime`. */
  uploadtime?: number | string;
}

/** A {@link ReplayRecord} that may carry its known publications as aliases. */
export type AliasedReplayRecord = ReplayRecord & { aliases?: ReplayAlias[] };

export interface PartitionCoverage {
  /** Distinct content hashes in the partition. */
  count: number;
  /** Earliest assignment date (UTC YYYY-MM-DD) in the partition, if any record is dated. */
  earliestDate: string | null;
  /** Latest assignment date (UTC YYYY-MM-DD) in the partition, if any record is dated. */
  latestDate: string | null;
  /** Hashes whose alias group reports at least one rating. */
  ratedCount: number;
  /** Hashes whose alias group reports no rating. */
  unratedCount: number;
  /** Lowest conservative (minimum-across-aliases) rating observed, if any. */
  minRating: number | null;
  /** Highest conservative rating observed, if any. */
  maxRating: number | null;
}

export interface DatasetCoverage extends PartitionCoverage {
  /** Distinct content hashes overall: train + evaluation + excluded. */
  total: number;
  train: PartitionCoverage;
  evaluation: PartitionCoverage;
  highRated: PartitionCoverage;
  excluded: PartitionCoverage;
}

export interface FrozenDataset {
  cutoff: string;
  minRating: number;
  /** Content hashes dated strictly before the cutoff, sorted ascending. */
  train: string[];
  /** Content hashes dated on or after the cutoff, sorted ascending. */
  evaluation: string[];
  /** Dated content hashes whose conservative rating is at least `minRating`. */
  highRated: string[];
  /** Content hashes with no dated alias, sorted ascending. */
  excluded: string[];
  coverage: DatasetCoverage;
}

const CUTOFF_PATTERN = /^\d{4}-\d{2}-\d{2}$/;

function validateCutoff(cutoff: string): void {
  if (typeof cutoff !== 'string' || !CUTOFF_PATTERN.test(cutoff)) {
    throw new RangeError(`Invalid cutoff ${JSON.stringify(cutoff)}: expected a UTC date in YYYY-MM-DD format`);
  }
  const year = Number(cutoff.slice(0, 4));
  const month = Number(cutoff.slice(5, 7));
  const day = Number(cutoff.slice(8, 10));
  const leap = (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
  const daysInMonth = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (month < 1 || month > 12 || day < 1 || day > daysInMonth[month - 1]) {
    throw new RangeError(`Invalid cutoff ${JSON.stringify(cutoff)}: not a real calendar date`);
  }
}

/** Epoch milliseconds for an alias upload time, or null when absent/unparseable. */
function uploadTimeMs(value: number | string | undefined): number | null {
  if (value === undefined || value === null) return null;
  let ms: number;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null;
    // Showdown uploadtime is epoch seconds; values far beyond any plausible
    // seconds timestamp are epoch milliseconds.
    ms = Math.abs(value) > 1e11 ? value : value * 1000;
  } else if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed) return null;
    if (/^-?\d+(\.\d+)?$/.test(trimmed)) return uploadTimeMs(Number(trimmed));
    ms = Date.parse(trimmed);
    if (Number.isNaN(ms)) return null;
  } else {
    return null;
  }
  // Reject timestamps a Date cannot represent instead of throwing on toISOString.
  return Number.isNaN(new Date(ms).getTime()) ? null : ms;
}

function knownRating(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function contentHashOf(record: AliasedReplayRecord): string {
  if (typeof record.contentHash === 'string' && record.contentHash.length > 0) return record.contentHash;
  const log = typeof record.log === 'string' ? record.log.replace(/\r\n/g, '\n') : '';
  return createHash('sha256').update(`${record.format ?? ''}\n${log}`).digest('hex');
}

/** Aliases of a record, synthesized from its top-level fields when it has none. */
function aliasesOf(record: AliasedReplayRecord): ReplayAlias[] {
  if (Array.isArray(record.aliases) && record.aliases.length > 0) {
    return record.aliases.filter(alias => alias !== null && typeof alias === 'object');
  }
  return [
    {
      id: typeof record.id === 'string' ? record.id : '',
      source: typeof record.source === 'string' ? record.source : '',
      retrievedAt: typeof record.retrievedAt === 'string' ? record.retrievedAt : '',
      ...(record.rating !== undefined ? { rating: record.rating } : {}),
      ...(record.uploadTime !== undefined ? { uploadTime: record.uploadTime } : {}),
    },
  ];
}

class UnionFind {
  private readonly parent: number[];

  constructor(size: number) {
    this.parent = Array.from({ length: size }, (_, i) => i);
  }

  find(index: number): number {
    let root = index;
    while (this.parent[root] !== root) root = this.parent[root];
    while (this.parent[index] !== root) {
      const next = this.parent[index];
      this.parent[index] = root;
      index = next;
    }
    return root;
  }

  union(a: number, b: number): void {
    const ra = this.find(a);
    const rb = this.find(b);
    if (ra !== rb) this.parent[Math.max(ra, rb)] = Math.min(ra, rb);
  }
}

interface Group {
  hashes: string[];
  /** Earliest known publication across the group, as a UTC YYYY-MM-DD date. */
  date: string | null;
  /** Minimum rating across the group's aliases, or null when none is known. */
  rating: number | null;
}

/**
 * Freeze replay records into a deterministic train/evaluation split.
 *
 * Records are grouped before splitting: records sharing a content hash or
 * any alias id (including a record id named by another record's alias) are
 * one battle, so aliases that straddle the cutoff are never split across
 * train and evaluation. A group's date is its earliest alias upload time
 * (its earliest known publication); a group with no dated alias is
 * excluded. Its rating is the minimum rating its aliases report, so a
 * group only counts as high rated when every known rating clears
 * `minRating`. `highRated` is a subset of the dated records, not a third
 * partition. Every output array is deduplicated and sorted ascending, and
 * the input is not mutated.
 */
export function freezeDataset(records: readonly ReplayRecord[], cutoff: string, minRating: number): FrozenDataset {
  validateCutoff(cutoff);
  if (typeof minRating !== 'number' || !Number.isFinite(minRating)) {
    throw new RangeError(`Invalid minRating ${JSON.stringify(minRating)}: expected a finite number`);
  }
  if (!Array.isArray(records)) throw new TypeError('freezeDataset expects an array of replay records');

  const aliased = records as AliasedReplayRecord[];
  const unions = new UnionFind(aliased.length);

  const link = (key: string, index: number, seen: Map<string, number>) => {
    const prior = seen.get(key);
    if (prior === undefined) seen.set(key, index);
    else unions.union(prior, index);
  };

  const byHash = new Map<string, number>();
  const byAliasId = new Map<string, number>();
  aliased.forEach((record, index) => {
    link(`hash:${contentHashOf(record)}`, index, byHash);
    const ids = new Set<string>();
    if (typeof record.id === 'string' && record.id.length > 0) ids.add(record.id);
    for (const alias of aliasesOf(record)) {
      if (typeof alias.id === 'string' && alias.id.length > 0) ids.add(alias.id);
      else if (typeof alias.id === 'number' && Number.isFinite(alias.id)) ids.add(String(alias.id));
    }
    for (const id of ids) link(`alias:${id}`, index, byAliasId);
  });

  const groupsByRoot = new Map<number, number[]>();
  aliased.forEach((_, index) => {
    const root = unions.find(index);
    const members = groupsByRoot.get(root);
    if (members) members.push(index);
    else groupsByRoot.set(root, [index]);
  });

  const groups: Group[] = [...groupsByRoot.values()].map(members => {
    const hashes = new Set<string>();
    let earliestMs: number | null = null;
    let rating: number | null = null;
    for (const index of members) {
      const record = aliased[index];
      hashes.add(contentHashOf(record));
      for (const alias of aliasesOf(record)) {
        const ms = uploadTimeMs(alias.uploadTime ?? alias.uploadtime);
        if (ms !== null && (earliestMs === null || ms < earliestMs)) earliestMs = ms;
        const value = knownRating(alias.rating);
        if (value !== null && (rating === null || value < rating)) rating = value;
      }
    }
    return {
      hashes: [...hashes].sort(),
      date: earliestMs === null ? null : new Date(earliestMs).toISOString().slice(0, 10),
      rating,
    };
  });

  const partitionOf = (group: Group): 'train' | 'evaluation' | 'excluded' => {
    if (group.date === null) return 'excluded';
    return group.date < cutoff ? 'train' : 'evaluation';
  };
  const isHighRated = (group: Group): boolean =>
    group.date !== null && group.rating !== null && group.rating >= minRating;

  const collect = (selected: Group[]): string[] =>
    [...new Set(selected.flatMap(group => group.hashes))].sort();

  const trainGroups = groups.filter(group => partitionOf(group) === 'train');
  const evaluationGroups = groups.filter(group => partitionOf(group) === 'evaluation');
  const excludedGroups = groups.filter(group => partitionOf(group) === 'excluded');
  const highRatedGroups = groups.filter(isHighRated);

  const coverageOf = (selected: Group[]): PartitionCoverage => {
    let count = 0;
    let ratedCount = 0;
    let earliestDate: string | null = null;
    let latestDate: string | null = null;
    let min: number | null = null;
    let max: number | null = null;
    for (const group of selected) {
      count += group.hashes.length;
      if (group.rating !== null) {
        ratedCount += group.hashes.length;
        if (min === null || group.rating < min) min = group.rating;
        if (max === null || group.rating > max) max = group.rating;
      }
      if (group.date !== null) {
        if (earliestDate === null || group.date < earliestDate) earliestDate = group.date;
        if (latestDate === null || group.date > latestDate) latestDate = group.date;
      }
    }
    return {
      count,
      earliestDate,
      latestDate,
      ratedCount,
      unratedCount: count - ratedCount,
      minRating: min,
      maxRating: max,
    };
  };

  const train = collect(trainGroups);
  const evaluation = collect(evaluationGroups);
  const highRated = collect(highRatedGroups);
  const excluded = collect(excludedGroups);
  const overall = coverageOf(groups);

  return {
    cutoff,
    minRating,
    train,
    evaluation,
    highRated,
    excluded,
    coverage: {
      total: overall.count,
      ...overall,
      train: coverageOf(trainGroups),
      evaluation: coverageOf(evaluationGroups),
      highRated: coverageOf(highRatedGroups),
      excluded: coverageOf(excludedGroups),
    },
  };
}
