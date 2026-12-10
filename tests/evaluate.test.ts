import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { FieldObservation, LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { chooseBest, evaluateActions, GREEDY_WEIGHTS, POSITIONAL_WEIGHTS } from '../src/policies/evaluate.js';

const mon = (species: string, overrides: Partial<ObservedPokemon> = {}): ObservedPokemon => ({
  ident: `p1: ${species}`,
  species,
  level: 100,
  gender: '',
  hpPercent: 100,
  hpText: '100/100',
  status: '',
  fainted: false,
  active: true,
  boosts: {},
  revealedMoves: [],
  terastallized: false,
  ...overrides,
});

const field: FieldObservation = { weather: '', terrain: '', sides: { p1: [], p2: [] } };

const moveAction = (index: number, moveId: string, tera = false): LegalAction => ({
  id: `move:${index}${tera ? ':tera' : ''}`,
  kind: 'move',
  choice: `move ${index}${tera ? ' terastallize' : ''}`,
  label: moveId,
  moveId,
  targetIndex: index,
  tera,
});

const switchAction = (index: number): LegalAction => ({
  id: `switch:${index}`,
  kind: 'switch',
  choice: `switch ${index}`,
  label: `switch ${index}`,
  targetIndex: index,
});

const teamAction = (index: number): LegalAction => ({
  id: `team:${index}`,
  kind: 'team',
  choice: `team ${index}`,
  label: `lead ${index}`,
  targetIndex: index,
});

function makeObservation(overrides: Partial<Observation> = {}): Observation {
  const tusk = mon('Great Tusk', {
    moves: ['headlongrush', 'closecombat', 'icespinner', 'rapidspin'],
    stats: { hp: 371, atk: 361, def: 298, spa: 127, spd: 143, spe: 300 },
  });
  const kingambit = mon('Kingambit', {
    active: false,
    moves: ['kowtowcleave', 'suckerpunch', 'swordsdance', 'lowkick'],
    stats: { hp: 341, atk: 405, def: 277, spa: 140, spd: 206, spe: 199 },
  });
  const gholdengo = mon('Gholdengo', {
    hpPercent: 100,
    hpText: '315/315',
    revealedMoves: ['shadowball', 'makeitrain'],
  });
  return {
    battleId: 'eval-test',
    turn: 5,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [tusk], bench: [kingambit], roster: [tusk, kingambit] },
    opponent: { active: [gholdengo], revealed: [gholdengo] },
    field,
    history: [],
    ...overrides,
  };
}

describe('evaluateActions', () => {
  it('greedy weights prefer the hardest-hitting move', () => {
    const scores = evaluateActions(
      makeObservation(),
      [moveAction(1, 'headlongrush'), moveAction(2, 'closecombat'), moveAction(3, 'icespinner')],
      GREEDY_WEIGHTS,
    );

    expect(chooseBest(scores, new Prng(1)).id).toBe('move:1');
    expect(scores[0]!.damagePercent).toBeGreaterThan(scores[1]!.damagePercent);
  });

  it('is deterministic for identical inputs', () => {
    const run = () => evaluateActions(makeObservation(), [moveAction(1, 'headlongrush'), switchAction(2)], POSITIONAL_WEIGHTS);

    expect(run()).toEqual(run());
  });

  it('prices switch risk by the incoming matchup', () => {
    const dragonite = mon('Dragonite', { active: true, hpText: '331/331', revealedMoves: ['outrage'] });
    const dragapult = mon('Dragapult', { active: false, moves: ['shadowball'], stats: { hp: 317, atk: 248, def: 186, spa: 299, spd: 187, spe: 421 } });
    const observation = makeObservation({
      opponent: { active: [dragonite], revealed: [dragonite] },
      self: {
        active: [mon('Great Tusk', { moves: ['rapidspin'], stats: { hp: 371, atk: 361, def: 298, spa: 127, spd: 143, spe: 300 } })],
        bench: [mon('Kingambit', { active: false, moves: ['suckerpunch'], stats: { hp: 341, atk: 405, def: 277, spa: 140, spd: 206, spe: 199 } }), dragapult],
        roster: [],
      },
    });
    // Roster order must match request indices: active first, then bench.
    observation.self.roster = [observation.self.active[0]!, ...observation.self.bench];

    const scores = evaluateActions(observation, [switchAction(2), switchAction(3)], POSITIONAL_WEIGHTS);
    const toKingambit = scores.find(score => score.action.id === 'switch:2')!;
    const toDragapult = scores.find(score => score.action.id === 'switch:3')!;

    // Kingambit resists Dragon; Dragapult is weak to it.
    expect(toKingambit.risk).toBeLessThan(toDragapult.risk);
  });

  it('prefers preserving a nearly fainted active over a weak attack', () => {
    const dragonite = mon('Dragonite', { active: true, hpText: '331/331', revealedMoves: ['outrage'] });
    const weakActive = mon('Great Tusk', {
      hpPercent: 3,
      hpText: '11/371',
      moves: ['rapidspin'],
      stats: { hp: 371, atk: 361, def: 298, spa: 127, spd: 143, spe: 300 },
    });
    const kingambit = mon('Kingambit', {
      active: false,
      moves: ['suckerpunch'],
      stats: { hp: 341, atk: 405, def: 277, spa: 140, spd: 206, spe: 199 },
    });
    const observation = makeObservation({
      opponent: { active: [dragonite], revealed: [dragonite] },
      self: { active: [weakActive], bench: [kingambit], roster: [weakActive, kingambit] },
    });

    const scores = evaluateActions(observation, [moveAction(1, 'rapidspin'), switchAction(2)], POSITIONAL_WEIGHTS);
    const move = scores.find(score => score.action.id === 'move:1')!;
    const pivot = scores.find(score => score.action.id === 'switch:2')!;

    expect(pivot.score).toBeGreaterThan(move.score);
  });

  it('scores every team-preview lead with finite values', () => {
    const observation = makeObservation({
      requestType: 'team',
      self: {
        active: [mon('Great Tusk')],
        bench: [mon('Kingambit'), mon('Gholdengo'), mon('Dragapult'), mon('Raging Bolt'), mon('Iron Valiant')],
        roster: [mon('Great Tusk'), mon('Kingambit'), mon('Gholdengo'), mon('Dragapult'), mon('Raging Bolt'), mon('Iron Valiant')],
      },
    });

    const scores = evaluateActions(observation, [1, 2, 3, 4, 5, 6].map(teamAction), POSITIONAL_WEIGHTS);

    expect(scores).toHaveLength(6);
    for (const score of scores) expect(Number.isFinite(score.score)).toBe(true);
  });

  it('keeps strategic value and risk inside 0..100', () => {
    const scores = evaluateActions(makeObservation(), [moveAction(1, 'headlongrush'), switchAction(2)], POSITIONAL_WEIGHTS);

    for (const score of scores) {
      expect(score.strategicValue).toBeGreaterThanOrEqual(0);
      expect(score.strategicValue).toBeLessThanOrEqual(100);
      expect(score.risk).toBeGreaterThanOrEqual(0);
      expect(score.risk).toBeLessThanOrEqual(100);
    }
  });
});
