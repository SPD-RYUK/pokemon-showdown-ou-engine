import { expect, it } from 'vitest';
import { collectPositions } from '../scripts/gen5-positions.js';

it('captures aligned public-view move decisions with exact terminal labels and search visits only', async () => {
  const first = await collectPositions(710511, 1, 2);
  const again = await collectPositions(710511, 1, 2);
  expect(first).toEqual(again);
  expect(first.failures).toEqual([]);
  expect(first.completed).toBe(1);
  expect(first.rows.length).toBeGreaterThan(1);
  for (const row of first.rows) {
    expect(row.observation.requestType).toBe('move');
    expect(row.actions.map(a => a.id)).toContain(row.chosen);
    expect(row.visits).toHaveLength(row.actions.length);
    expect(row.visits.reduce((a,b) => a+b,0)).toBeCloseTo(1);
    expect([0,0.5,1]).toContain(row.value);
    expect(row.source).toBe('mcts');
  }
}, 30000);

it('carries exact own PP for move and Tera variants only on opted-in simulated positions', async () => {
  const {rows} = await collectPositions(710513, 1, 2);
  const opening = rows[0]!;
  const pp = opening.observation.self.active[0]?.movePP;
  expect(pp?.length).toBe(4);
  for (const action of opening.actions.filter(a => a.kind === 'move')) {
    const move = pp?.[action.targetIndex! - 1];
    expect(move?.id).toBe(action.moveId);
    expect(move?.pp).toBeGreaterThan(0);
  }
  expect(opening.observation.opponent.active[0]?.movePP).toBeUndefined();
}, 30000);
