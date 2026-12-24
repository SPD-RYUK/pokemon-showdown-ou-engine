import { it, expect } from 'vitest';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';
import { requestOrder } from '../src/policies/request-order.js';
import { withRequestOrder } from '../src/policies/request-order.js';

it('projects a complete private roster in request order without changing the live view', () => {
  const { observation } = buildWitnessScenario();
  const roster = observation.self.roster;
  roster.forEach((m, i) => (m.requestSlot = i + 1));
  const expected = [...roster];
  roster.reverse();
  expect(requestOrder(observation).self.roster).toEqual(expected);
  expect(roster[0]).toBe(expected.at(-1));
  roster[0]!.requestSlot = 1;
  expect(() => requestOrder(observation)).toThrow(/slot/);
});

it('passes aligned switch candidates to a distinct challenger, without editing the frozen policy', async () => {
  const { observation, actions } = buildWitnessScenario();
  const roster = observation.self.roster;
  roster.forEach((m, i) => (m.requestSlot = i + 1));
  roster.reverse();
  const base = {
    id: 'witness',
    version: '1',
    choose(obs: typeof observation, legal: typeof actions) {
      return (
        legal.find(
          (a) => a.kind === 'switch' && obs.self.roster[a.targetIndex! - 1]?.species === 'Heatran',
        ) ?? legal[0]!
      );
    },
  };
  const challenger = withRequestOrder(base);
  expect(challenger.id).not.toBe(base.id);
  expect((await challenger.choose(observation, actions)).id).toBe('switch:2');
  expect(base.choose(observation, actions).id).not.toBe('switch:2');
});

import { setupSchedule } from '../scripts/gen5-setup-probe.js';
it('only changes private roster order across paired setup probes', () => {
  const schedule = setupSchedule(500);
  expect(schedule.length).toBe(12);
  for (const row of schedule.filter((s) => s.corrected)) {
    const { id, corrected, ...rest } = row;
    expect(schedule).toContainEqual({ ...rest, corrected: false, id: id.replace(/-ordered$/, '-original') });
  }
});
