import { it, expect } from 'vitest';
import { blendReplies } from '../src/policies/gen5-reply.js';
import type { LegalAction } from '../src/engine/types.js';
import { scheduleFor } from '../scripts/gen5-panel.js';
import { rainArms } from '../scripts/gen5-reply-panel.js';
const actions = [
  { kind: 'switch' },
  { kind: 'move', moveId: 'surf' },
  { kind: 'move', moveId: 'calmmind' },
  { kind: 'move', moveId: 'surf', tera: true },
] as LegalAction[];
it('isolates one reply adjustment without changing unrelated move ratios', () => {
  const mix = (head: 'setup' | 'tera' | 'switch') =>
    blendReplies(actions, [1, 1, 1, 1], [0.6, 0.3, 0.02], new Set(['calmmind']), head);
  expect(mix('switch')).toEqual(
    [1.7, 1, 1, 1].map((x, i) => (i ? expect.closeTo(2.3 / 3) : expect.closeTo(x))),
  );
  expect(mix('setup')[0]).toBe(1);
  expect(mix('setup')[1]).toBe(mix('setup')[3]);
  expect(mix('setup')[2]).toBeGreaterThan(1);
  expect(mix('tera')[0]).toBe(1);
  expect(mix('tera')[1]).toBe(mix('tera')[2]);
  expect(mix('tera')[3]).toBeLessThan(1);
});
it('freezes five arms on both rain opponents in each orientation', () => {
  const plan = scheduleFor(710702, 6, rainArms, 'rain');
  expect(plan).toHaveLength(120);
  expect(new Set(plan.map((s) => s.team))).toEqual(new Set(['rain']));
  expect(new Set(plan.map((s) => s.opponent)).size).toBe(2);
  expect(new Set(plan.map((s) => s.pair)).size).toBe(12);
});
