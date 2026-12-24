import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { actionCollisionKey, analyzeSearchJsonl } from '../scripts/gen5-collisions.js';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import {
  ACTION_DIM,
  ACTION_FEATURE_NAMES,
  NEURAL_STATE_DIM,
  encodeActionFeatures,
  encodeActions,
} from '../src/policies/neural-features.js';

const idx = (name: string): number => ACTION_FEATURE_NAMES.indexOf(name);
const col = (row: readonly number[], name: string): number => row[idx(name)]!;

const mon = (species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident: `p1: ${species}`,
  species,
  level: 100,
  gender: '',
  hpPercent: 100,
  hpText: '100/100',
  status: '',
  fainted: false,
  active: false,
  boosts: {},
  revealedMoves: [],
  terastallized: false,
  ...overrides,
});

const action = (kind: LegalAction['kind'], targetIndex?: number): LegalAction => ({
  id: `${kind}:${targetIndex ?? ''}`,
  kind,
  choice: targetIndex === undefined ? kind : `${kind} ${targetIndex}`,
  label: `${kind} ${targetIndex ?? ''}`,
  targetIndex,
});

function observation(roster: ObservedPokemon[], active: ObservedPokemon): Observation {
  const opponent = mon('Gholdengo', { active: true });
  return {
    battleId: 'gen5-features-test',
    turn: 3,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [active], bench: roster.filter(m => m !== active), roster },
    opponent: { active: [opponent], revealed: [opponent] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  };
}

describe('Gen4 dimensions preserved', () => {
  it('keeps 46 state / 14 action dimensions', () => {
    expect(NEURAL_STATE_DIM).toBe(46);
    expect(ACTION_DIM).toBe(14);
    expect(ACTION_FEATURE_NAMES).toHaveLength(ACTION_DIM);
  });
});

describe('switch requestSlot regression (GEN5_RESEARCH 5A.1)', () => {
  // Insertion order: Gliscor, Clefable, Great Tusk. Request order: Clefable(1), Gliscor(2), Tusk(3).
  const gliscor = mon('Gliscor', {
    requestSlot: 2,
    hpPercent: 25,
    hpText: '25/100 par',
    status: 'par',
    boosts: { spe: 2 },
  });
  const clefable = mon('Clefable', { requestSlot: 1, hpPercent: 100 });
  const tusk = mon('Great Tusk', { requestSlot: 3, hpPercent: 90, active: true });
  const obs = observation([gliscor, clefable, tusk], tusk);

  it('switch to slot 2 encodes Gliscor (0.25), not roster[1] Clefable (1.0)', () => {
    const row = encodeActionFeatures(obs, action('switch', 2));
    expect(col(row, 'target_hp_frac')).toBeCloseTo(0.25);
    expect(col(row, 'target_status_severity')).toBeCloseTo(0.8);
    expect(col(row, 'target_boost_pos_scaled')).toBeCloseTo(2 / 12);
    expect(col(row, 'target_fainted')).toBe(0);
  });

  it('switch to slot 1 encodes Clefable (1.0), not roster[0] Gliscor', () => {
    const row = encodeActionFeatures(obs, action('switch', 1));
    expect(col(row, 'target_hp_frac')).toBeCloseTo(1);
    expect(col(row, 'target_status_severity')).toBe(0);
    expect(col(row, 'target_boost_pos_scaled')).toBe(0);
  });

  it('team-preview target resolves by requestSlot the same way', () => {
    const row = encodeActionFeatures(obs, action('team', 2));
    expect(col(row, 'kind_team')).toBe(1);
    expect(col(row, 'target_hp_frac')).toBeCloseTo(0.25);
  });

  it('move target stays the active Pokemon regardless of roster order', () => {
    const row = encodeActionFeatures(obs, { ...action('move', 1), moveId: 'headlongrush' });
    expect(col(row, 'target_hp_frac')).toBeCloseTo(0.9);
  });
});

describe('roster permutation invariance', () => {
  const base = [
    mon('MonA', { requestSlot: 1, hpPercent: 10 }),
    mon('MonB', { requestSlot: 2, hpPercent: 25, status: 'brn' }),
    mon('MonC', { requestSlot: 3, hpPercent: 0, fainted: true }),
    mon('MonD', { requestSlot: 4, hpPercent: 90, active: true }),
  ];
  const active = base[3]!;
  const expected = [1, 2, 3].map(slot => encodeActionFeatures(observation(base, active), action('switch', slot)));

  const permutations: ObservedPokemon[][] = [
    [...base].reverse(),
    [base[2]!, base[0]!, base[3]!, base[1]!],
    [base[3]!, base[1]!, base[2]!, base[0]!],
  ];

  it('encoding per switch slot is unchanged when roster order is permuted', () => {
    for (const roster of permutations) {
      const obs = observation(roster, active);
      [1, 2, 3].forEach((slot, i) => {
        expect(encodeActionFeatures(obs, action('switch', slot))).toEqual(expected[i]);
      });
    }
  });

  it('encodeActions rows follow legal-action order under permutation', () => {
    const obs = observation([...permutations[0]!], active);
    const legal = [action('switch', 2), action('switch', 1), action('switch', 3)];
    const rows = encodeActions(obs, legal);
    expect(rows).toEqual([expected[1], expected[0], expected[2]]);
    expect(encodeActions(obs, [...legal].reverse())).toEqual([...rows].reverse());
  });
});

describe('explicit slotless branch handling', () => {
  it('falls back to roster position only when no mon carries a requestSlot (synthetic branch)', () => {
    const tusk = mon('Great Tusk', { active: true });
    const kingambit = mon('Kingambit', { hpPercent: 60 });
    const obs = observation([tusk, kingambit], tusk);
    const row = encodeActionFeatures(obs, action('switch', 2));
    expect(col(row, 'target_hp_frac')).toBeCloseTo(0.6);
  });

  it('does not positionally misattribute when slots exist but none matches the target', () => {
    const a = mon('MonA', { requestSlot: 2, hpPercent: 40 });
    const b = mon('MonB', { requestSlot: 3, hpPercent: 70, active: true });
    const obs = observation([a, b], b);
    const row = encodeActionFeatures(obs, action('switch', 1));
    expect(col(row, 'target_hp_frac')).toBe(0);
    expect(col(row, 'target_status_severity')).toBe(0);
    expect(col(row, 'target_fainted')).toBe(0);
    expect(col(row, 'target_boost_pos_scaled')).toBe(0);
  });

  it('undefined targetIndex yields zeroed target features', () => {
    const tusk = mon('Great Tusk', { active: true });
    const obs = observation([tusk], tusk);
    const row = encodeActionFeatures(obs, action('switch'));
    expect(col(row, 'target_hp_frac')).toBe(0);
  });
});

describe('action collision diagnostic (GEN5_RESEARCH 5A.2)', () => {
  const row = (patch: Record<number, number>): number[] => {
    const r = new Array(14).fill(0);
    for (const [k, v] of Object.entries(patch)) r[Number(k)] = v;
    return r;
  };

  it('key removes only slot columns 4 and 5', () => {
    const a = row({ 0: 1, 4: 0.25, 7: -1, 8: 1, 9: 1 });
    const b = row({ 0: 1, 4: 0.5, 7: -1, 8: 1, 9: 1 });
    expect(actionCollisionKey(a)).toBe(actionCollisionKey(b));
    expect(actionCollisionKey(a)).not.toBe(actionCollisionKey(row({ 0: 1, 4: 0.25, 6: 1, 7: -1, 8: 1, 9: 1 })));
    expect(actionCollisionKey(a)).not.toBe(actionCollisionKey(row({ 0: 1, 4: 0.25, 7: 0, 8: 1, 9: 1 })));
  });

  const dirs: string[] = [];
  afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
  });

  it('streams a jsonl file and counts move/switch collisions, skipping invalid rows', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'gen5-collisions-'));
    dirs.push(dir);
    const path = join(dir, 'search.jsonl');
    const lines = [
      JSON.stringify({
        actions: [
          row({ 0: 1, 4: 0.25, 7: -1, 8: 1, 9: 1 }),
          row({ 0: 1, 4: 0.5, 7: -1, 8: 1, 9: 1 }), // differs only in removed slot -> collision
          row({ 1: 1, 5: 2 / 6, 9: 0.6 }),
          row({ 1: 1, 5: 3 / 6, 9: 0.6 }), // differs only in removed slot -> collision
        ],
      }),
      JSON.stringify({
        actions: [
          row({ 0: 1, 4: 0.25, 7: 0, 9: 1 }),
          row({ 0: 1, 4: 0.5, 7: -1, 9: 1 }), // differs in effectiveness -> no collision
          row({ 1: 1, 5: 2 / 6, 9: 0.6 }), // single switch -> ineligible
        ],
      }),
      '',
      'not json',
      JSON.stringify({ actions: [[1, 0, 0]] }),
    ];
    writeFileSync(path, `${lines.join('\n')}\n`);

    const report = await analyzeSearchJsonl(path);
    expect(report).toMatchObject({
      totalRows: 4,
      validRows: 2,
      invalidRows: 2,
      removedSlotIndices: [4, 5],
      nonTeraMoves: { eligibleRows: 2, collisionRows: 1, collisionRate: 0.5 },
      switches: { eligibleRows: 1, collisionRows: 1, collisionRate: 1 },
    });
  });
});
