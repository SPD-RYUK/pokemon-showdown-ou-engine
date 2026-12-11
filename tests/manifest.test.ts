import { describe, expect, it } from 'vitest';
import {
  buildManifest,
  buildPairedManifest,
  hashManifest,
  type BuildManifestOptions,
  type TeamRef,
} from '../src/schedule/manifest.js';

const team = (id: string, text: string): TeamRef => ({ id, text, hash: `hash-${id}`, source: `data/teams/${id}.txt` });

const options = (overrides: Partial<BuildManifestOptions> = {}): BuildManifestOptions => ({
  batchId: 'batch-a',
  battles: 4,
  baseSeed: 42,
  workers: 2,
  createdAt: '2026-01-01T00:00:00.000Z',
  p1: { name: 'Alpha', team: team('offense', 'offense-team'), policyId: 'positional-heuristic', policyVersion: '1.0.0' },
  p2: { name: 'Bravo', team: team('balance', 'balance-team'), policyId: 'greedy-damage', policyVersion: '1.0.0' },
  ...overrides,
});

describe('buildManifest', () => {
  it('is deterministic for identical options', () => {
    expect(buildManifest(options())).toEqual(buildManifest(options()));
  });

  it('assigns unique stable battle ids in schedule order', () => {
    const manifest = buildManifest(options({ battles: 100 }));

    expect(manifest.battles).toHaveLength(100);
    expect(new Set(manifest.battles.map(b => b.id)).size).toBe(100);
    expect(manifest.battles[0]!.id).toBe('batch-a-0000');
    expect(manifest.battles[99]!.id).toBe('batch-a-0099');
  });

  it('swaps sides on odd battles so matchups are paired', () => {
    const manifest = buildManifest(options());

    expect(manifest.battles[0]!.p1.teamId).toBe('offense');
    expect(manifest.battles[0]!.p2.teamId).toBe('balance');
    expect(manifest.battles[1]!.p1.teamId).toBe('balance');
    expect(manifest.battles[1]!.p2.teamId).toBe('offense');
    expect(manifest.battles[1]!.p1.policyId).toBe('greedy-damage');
  });

  it('gives each battle and each policy an independent seed', () => {
    const manifest = buildManifest(options({ battles: 3 }));
    const simSeeds = manifest.battles.map(b => b.seed.join(','));
    const p1Seeds = manifest.battles.map(b => b.p1.policySeed);
    const p2Seeds = manifest.battles.map(b => b.p2.policySeed);

    expect(new Set(simSeeds).size).toBe(3);
    expect(new Set(p1Seeds).size).toBe(3);
    expect(new Set(p2Seeds).size).toBe(3);
    expect(p1Seeds).not.toEqual(p2Seeds);
    expect(manifest.battles[0]!.seed).toHaveLength(4);
  });

  it('changes the schedule when the base seed changes', () => {
    const a = buildManifest(options());
    const b = buildManifest(options({ baseSeed: 43 }));

    expect(a.battles[0]!.seed).not.toEqual(b.battles[0]!.seed);
    expect(a.battles[0]!.id).toBe(b.battles[0]!.id); // id is schedule position, not seed
  });

  it('hashes the manifest content', () => {
    const manifest = buildManifest(options());
    const hash = hashManifest(manifest);

    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(hashManifest(buildManifest(options()))).toBe(hash);
    expect(hashManifest(buildManifest(options({ baseSeed: 7 })))).not.toBe(hash);
  });

  it('ignores runtime metadata when hashing so reruns are idempotent', () => {
    const manifest = buildManifest(options());

    expect(hashManifest(buildManifest(options({ createdAt: '2030-01-01T00:00:00.000Z', workers: 8 })))).toBe(
      hashManifest(manifest),
    );
  });
});

describe('buildPairedManifest', () => {
  it('pairs battles with the same simulator seed and swapped sides', () => {
    const manifest = buildPairedManifest({ ...options(), pairs: 3 });

    expect(manifest.battles).toHaveLength(6);
    expect(manifest.battles[0]!.seed).toEqual(manifest.battles[1]!.seed);
    expect(manifest.battles[2]!.seed).toEqual(manifest.battles[3]!.seed);
    expect(manifest.battles[0]!.seed).not.toEqual(manifest.battles[2]!.seed);
    expect(manifest.battles[0]!.p1.teamId).toBe('offense');
    expect(manifest.battles[1]!.p1.teamId).toBe('balance');
  });

  it('keeps each policy seed stable across the two sides of a pair', () => {
    const manifest = buildPairedManifest({ ...options(), pairs: 2 });

    expect(manifest.battles[0]!.p1.policySeed).toBe(manifest.battles[1]!.p2.policySeed);
    expect(manifest.battles[0]!.p2.policySeed).toBe(manifest.battles[1]!.p1.policySeed);
  });

  it('separates schedule identity from storage ids: two named arms share one frozen schedule', () => {
    const base = { ...options(), pairs: 2 };
    const armA = buildPairedManifest({ ...base, batchId: 'arm-a', experimentId: 'exp-1' });
    const armB = buildPairedManifest({ ...base, batchId: 'arm-b', experimentId: 'exp-1' });

    // Storage ids differ...
    expect(armA.battles[0]!.id).not.toBe(armB.battles[0]!.id);
    // ...but schedule identity is identical.
    expect(armA.experimentId).toBe('exp-1');
    expect(armB.experimentId).toBe('exp-1');
    for (let i = 0; i < armA.battles.length; i++) {
      expect(armB.battles[i]!.seed).toEqual(armA.battles[i]!.seed);
      expect(armB.battles[i]!.matchupId).toBe(armA.battles[i]!.matchupId);
      expect(armB.battles[i]!.p1.policySeed).toBe(armA.battles[i]!.p1.policySeed);
      expect(armB.battles[i]!.p2.policySeed).toBe(armA.battles[i]!.p2.policySeed);
      expect(armB.battles[i]!.p1.teamId).toBe(armA.battles[i]!.p1.teamId);
    }
  });

  it('changes seeds when the experiment identity changes, even for the same storage id', () => {
    const base = { ...options(), pairs: 2 };
    const a = buildPairedManifest({ ...base, batchId: 'arm', experimentId: 'exp-1' });
    const b = buildPairedManifest({ ...base, batchId: 'arm', experimentId: 'exp-2' });

    expect(a.battles[0]!.id).toBe(b.battles[0]!.id);
    expect(a.battles[0]!.seed).not.toEqual(b.battles[0]!.seed);
  });

  it('keeps the pilot policy seed stable when only the pilot policy changes (role-based seeds)', () => {
    const base = { ...options(), pairs: 1 };
    const incumbent = buildPairedManifest({ ...base, batchId: 'inc', experimentId: 'exp-1' });
    const challenger = buildPairedManifest({
      ...base,
      batchId: 'chal',
      experimentId: 'exp-1',
      p1: { name: 'Challenger', team: base.p1!.team, policyId: 'search-oneturn', policyVersion: '1.1.0' },
    });

    // Pilot role seed (p1 in battle 0, p2 in battle 1) is identical across arms.
    expect(challenger.battles[0]!.p1.policySeed).toBe(incumbent.battles[0]!.p1.policySeed);
    expect(challenger.battles[1]!.p2.policySeed).toBe(incumbent.battles[1]!.p2.policySeed);
    // Opponent role seeds are also frozen across arms.
    expect(challenger.battles[0]!.p2.policySeed).toBe(incumbent.battles[0]!.p2.policySeed);
  });
});
