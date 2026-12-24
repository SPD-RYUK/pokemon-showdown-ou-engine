import { it, expect } from 'vitest';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';
import { responseBonus, setupRisk, leadChoice } from '../src/policies/defence.js';
import { validateTeamFile } from '../src/engine/validate.js';
import type { LegalAction } from '../src/engine/types.js';
const move = (moveId: string): LegalAction => ({
  id: moveId,
  choice: 'move 1',
  kind: 'move',
  moveId,
  label: moveId,
});
function scenario() {
  const { observation: o } = buildWitnessScenario();
  Object.assign(o.self.active[0]!, { hpPercent: 100 });
  Object.assign(o.opponent.active[0]!, { species: 'Gholdengo', revealedMoves: [], boosts: {} });
  return o;
}
it('validates the bulky offense challenger', () => {
  const v = validateTeamFile('data/teams/fixtures/gen5-pressure.txt');
  expect(v.problems).toEqual([]);
  expect(v.team.length).toBe(6);
});
it('prices visible setup risk without using private opponent moves or ability', () => {
  const o = scenario(),
    foe = o.opponent.active[0]!;
  expect(setupRisk(foe)).toBeGreaterThan(0);
  const before = responseBonus(o, move('taunt'));
  Object.assign(foe, { ability: 'Magic Bounce', moves: ['Nasty Plot'], stats: { spe: 999 } });
  expect(responseBonus(o, move('taunt'))).toEqual(before);
  expect(responseBonus(o, move('knockoff'))).toBeGreaterThan(before);
  expect(responseBonus(o, move('roost'))).toBeLessThan(0);
  expect(responseBonus(o, move('protect'))).toBeLessThan(0);
});
it('prefers a reset to stalling against visible boosts, avoids phazing the last opponent', () => {
  const o = scenario();
  o.opponent.active[0]!.boosts = { spa: 2 };
  expect(responseBonus(o, move('haze'))).toBeGreaterThan(0);
  expect(responseBonus(o, move('whirlwind'))).toBeLessThanOrEqual(0);
  o.opponent.revealed.push({ ...o.opponent.active[0]!, species: 'Mew', active: false, fainted: false });
  expect(responseBonus(o, move('dragonTail'))).toBeGreaterThan(0);
});
it('uses request slots for lead selection without relying on roster order', () => {
  const o = scenario();
  o.self.roster.forEach((p, i) => (p.requestSlot = i + 1));
  const leads = o.self.roster.map((p, i) => ({
    ...move(''),
    kind: 'team' as const,
    targetIndex: i + 1,
    id: 'team:' + (i + 1),
  }));
  const a = leadChoice(o, leads);
  o.self.roster.reverse();
  expect(leadChoice(o, leads)).toEqual(a);
  expect(leads).toContain(a);
});

import { buildPlan, analyse, windowAtSetup } from '../scripts/gen5-defence.js';
it('identifies the first simultaneous setup window and ignores later attacks', () => {
  const w = windowAtSetup(
    [
      '|turn|1',
      '|move|p1a: Test|Protect',
      '|move|p2a: Enemy|Calm Mind',
      '|turn|2',
      '|move|p1a: Test|Earthquake',
    ],
    'p1',
  );
  expect(w).toMatchObject({ turn: 1, setup: 'Calm Mind', reply: 'Protect' });
});
it('pairs team and pilot interventions under the same seeds and withholds incomplete schedules', () => {
  const plan = buildPlan(77, 1);
  expect(plan.length).toBe(96);
  expect(new Set(plan.map((x) => x.id)).size).toBe(plan.length);
  const cell = plan.filter((x) => x.pair === plan[0]!.pair);
  expect(new Set(cell.map((x) => JSON.stringify([x.seed, x.pilotSeed, x.opponentSeed]))).size).toBe(1);
  const games = plan.map((x) => ({ ...x, score: x.pilot === 'pressure' ? 1 : 0 }));
  expect(analyse(plan, games)?.['pressure/defence'].setup.n).toBe(3);
  expect(analyse(plan, games)?.['pressure/defence'].controls.mean).toBe(1);
  expect(analyse(plan, games.slice(1))).toBeNull();
  expect(analyse(plan, [...games.slice(1), games[1]!])).toBeNull();
  expect(analyse(plan, [{ ...games[0]!, pilotSeed: -1 }, ...games.slice(1)])).toBeNull();
});
