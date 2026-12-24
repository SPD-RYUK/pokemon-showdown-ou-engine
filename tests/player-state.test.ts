import { describe, expect, it } from 'vitest';
import { PlayerView } from '../src/engine/state.js';
import type { ChoiceRequest } from '../src/engine/types.js';

const dragoniteRequest = (): ChoiceRequest => ({
  active: [{ moves: [{ move: 'Extreme Speed', id: 'extremespeed', pp: 5, maxpp: 5, target: 'normal' }] }],
  side: {
    id: 'p1',
    name: 'A',
    pokemon: [
      { ident: 'p1: Dragonite', details: 'Dragonite, M', condition: '331/331', active: true },
      { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '371/371', active: false },
    ],
  },
  rqid: 1,
});

describe('PlayerView boost lifecycle', () => {
  it('resets Attack stages when a boosted Pokemon switches out and returns', () => {
    const view = new PlayerView('p1');
    view.apply('|switch|p1a: Dragonite|Dragonite, M|331/331');
    view.apply('|-boost|p1a: Dragonite|atk|2');
    view.apply('|-boost|p1a: Dragonite|atk|2');
    // Control: uninterrupted boosted active keeps its stages.
    const boosted = view.observe({ battleId: 'b', format: 'gen9ou', request: dragoniteRequest(), requestType: 'move' });
    expect(boosted.self.active[0]!.boosts.atk).toBe(4);

    view.apply('|switch|p1a: Great Tusk|Great Tusk|371/371');
    view.apply('|move|p1a: Great Tusk|Rapid Spin|p2a: Blissey');
    view.apply('|switch|p1a: Dragonite|Dragonite, M|331/331');

    const returned = view.observe({ battleId: 'b', format: 'gen9ou', request: dragoniteRequest(), requestType: 'move' });
    expect(returned.self.active[0]!.species).toBe('Dragonite');
    expect(returned.self.active[0]!.boosts.atk ?? 0).toBe(0);
  });

  it('keeps boosts for an uninterrupted boosted active Pokemon (control)', () => {
    const view = new PlayerView('p1');
    view.apply('|switch|p1a: Dragonite|Dragonite, M|331/331');
    view.apply('|-boost|p1a: Dragonite|atk|1');

    const observed = view.observe({ battleId: 'b', format: 'gen9ou', request: dragoniteRequest(), requestType: 'move' });

    expect(observed.self.active[0]!.boosts.atk).toBe(1);
  });

  it('carries exact private HP into own observations and retains max HP when fainted', () => {
    const view = new PlayerView('p1');
    view.apply('|switch|p1a: Dragonite|Dragonite, M|331/331');
    view.apply('|-damage|p1a: Dragonite|200/331');

    const damagedRequest: ChoiceRequest = {
      ...dragoniteRequest(),
      side: {
        id: 'p1',
        name: 'A',
        pokemon: [
          { ident: 'p1: Dragonite', details: 'Dragonite, M', condition: '200/331', active: true },
          { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '371/371', active: false },
        ],
      },
    };
    const damaged = view.observe({ battleId: 'b', format: 'gen9ou', request: damagedRequest, requestType: 'move' });
    expect(damaged.self.active[0]!.hp).toBe(200);
    expect(damaged.self.active[0]!.maxHp).toBe(331);

    view.apply('|faint|p1a: Dragonite');
    const faintedRequest: ChoiceRequest = {
      ...dragoniteRequest(),
      side: {
        id: 'p1',
        name: 'A',
        pokemon: [
          { ident: 'p1: Dragonite', details: 'Dragonite, M', condition: '0 fnt', active: false },
          { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '371/371', active: true },
        ],
      },
    };
    const fainted = view.observe({ battleId: 'b', format: 'gen9ou', request: faintedRequest, requestType: 'switch' });
    const mon = fainted.self.roster.find(candidate => candidate.species === 'Dragonite')!;
    expect(mon.hp).toBe(0);
    expect(mon.maxHp).toBe(331);
  });

  it('does not attach exact HP to opponent observations', () => {
    const view = new PlayerView('p1');
    view.apply('|switch|p2a: Corviknight|Corviknight, M|50/100');
    view.apply('|-damage|p2a: Corviknight|25/100');

    const observed = view.observe({ battleId: 'b', format: 'gen9ou', request: dragoniteRequest(), requestType: 'move' });
    const opponent = observed.opponent.revealed.find(candidate => candidate.species === 'Corviknight')!;

    expect(opponent.hp).toBeUndefined();
    expect(opponent.maxHp).toBeUndefined();
    expect(opponent.hpPercent).toBe(25);
  });
});

it('retains the current private switch slot when Showdown reorders the party', () => {
  const view = new PlayerView('p1');
  const request = dragoniteRequest();
  const observe = () => view.observe({ battleId: 'slots', format: 'gen9ou', request, requestType: 'move' });
  observe();
  request.side!.pokemon.reverse();
  request.side!.pokemon[0]!.active = true;
  request.side!.pokemon[1]!.active = false;
  const current = observe();
  expect(current.self.roster.find(mon => mon.species === 'Dragonite')?.requestSlot).toBe(2);
  expect(current.self.active[0]?.requestSlot).toBe(1);
});

it('distinguishes a revealed consumed opponent item from a currently held item', () => {
  const view = new PlayerView('p1');
  view.apply('|switch|p2a: Bolt|Raging Bolt|100/100');
  const read = () => view.observe({ battleId: 'items', format: 'gen9ou', request: dragoniteRequest(), requestType: 'move' }).opponent.active[0]!;
  expect(read().itemRemoved).toBeUndefined();
  view.apply('|-enditem|p2a: Bolt|Booster Energy');
  expect(read()).toMatchObject({ revealedItem: 'Booster Energy', itemRemoved: true });
  view.apply('|-item|p2a: Bolt|Leftovers|[from] move: Trick');
  expect(read().itemRemoved).toBeUndefined();
  expect(read().revealedItem).toBe('Leftovers');
});

it('excludes wall-clock timestamps from reproducible policy history', () => {
  const view = new PlayerView('p1');
  view.apply('|t:|1790000012');
  expect(view.history).toEqual([]);
});
