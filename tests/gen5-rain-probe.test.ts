import { expect, it } from 'vitest';
import { firstDifference } from '../scripts/gen5-rain-probe.js';
const row = { rqid: -1, turn: 1, requestType: 'move' as const, choice: 'move 1', actionId: 'move:1' };
it('locates the exact request within a turn, preserving Tera and rejecting misaligned requests', () => {
  const a = [row, row],
    b = [row, { ...row, choice: 'move 1 terastallize', actionId: 'move:1:tera' }];
  expect(firstDifference(a, b)).toBe(1);
  expect(firstDifference(a, a)).toBeNull();
  expect(() => firstDifference(a, [row])).toThrow();
  expect(() => firstDifference(a, [row, { ...row, turn: 2 }])).toThrow();
});
