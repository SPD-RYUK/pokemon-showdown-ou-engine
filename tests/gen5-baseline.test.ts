import { it, expect } from 'vitest';
import { auditGames, type Game } from '../scripts/gen5-baseline.js';
import { REPLIES_FEATURE_NAMES } from '../src/data/replies.js';

const x = REPLIES_FEATURE_NAMES.map(() => 0);
const move = { x, move: 'splash', switchTo: null, tera: false, actor: 'mew', side: 'p1' as const, turn: 1 };
const swap = { ...move, move: null, switchTo: 'pikachu' };
const game = (key: string, split: 'train' | 'dev', rows: Game['rows']) => ({
  key,
  split,
  short: false,
  forfeit: false,
  rows,
});
async function* stream(games: Game[]) {
  yield* games;
}

it('weights complete games equally and removes frozen classifier overlap before scoring', async () => {
  const games = [
    game('a', 'train', [move, move]),
    game('b', 'train', [swap]),
    game('c', 'dev', [move]),
    game('d', 'dev', [swap, swap]),
    game('e', 'dev', [move]),
  ];
  const report = await auditGames(stream(games), new Set(['e']), () => 0.5);
  expect(report.frequency).toBeCloseTo(0.5);
  expect(report.excluded).toBe(1);
  expect(report.dev).toMatchObject({ games: 2, rows: 3 });
  expect(report.frozenLoss).toBeCloseTo(Math.log(2));
  expect(report.difference.mean).toBeCloseTo(0);
});
it('refuses duplicated games and malformed labels', async () => {
  await expect(
    auditGames(stream([game('a', 'train', [move]), game('a', 'dev', [swap])]), new Set(), () => 0.5),
  ).rejects.toThrow(/duplicate/);
  await expect(
    auditGames(stream([game('a', 'train', [{ ...move, switchTo: 'mew' }])]), new Set(), () => 0.5),
  ).rejects.toThrow(/label/);
});
it('scores all three heads per game and pairs switches against 8A', async () => {
  const net = { predict: () => [0.5, 0.5, 0.5], setup: new Set(['calmmind']) };
  const report = await auditGames(
    stream([
      game('a', 'train', [move, swap]),
      game('b', 'dev', [move]),
      game('c', 'dev', [swap, swap]),
      game('d', 'dev', [move]),
    ]),
    new Set(['d']),
    () => 0.5,
    net,
  );
  expect(report.network?.vsFrozen.mean).toBeCloseTo(0);
  expect(report.network?.heads.map((h) => h.name)).toEqual(['switch', 'setup', 'tera']);
  expect(report.network?.heads[1].logLoss).toBeCloseTo(Math.log(2));
});
