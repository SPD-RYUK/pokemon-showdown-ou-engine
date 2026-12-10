import { describe, expect, it } from 'vitest';
import { enumerateActions } from '../src/engine/actions.js';
import type { ChoiceRequest } from '../src/engine/types.js';

const mon = (ident: string, active: boolean, condition = '100/100') => ({
  ident,
  details: ident.split(': ')[1] ?? ident,
  condition,
  active,
});

const moveReq = (overrides: Partial<ChoiceRequest> = {}): ChoiceRequest => ({
  active: [
    {
      moves: [
        { move: 'Headlong Rush', id: 'headlongrush', pp: 8, maxpp: 8, target: 'normal', disabled: false },
        { move: 'Close Combat', id: 'closecombat', pp: 8, maxpp: 8, target: 'normal', disabled: false },
        { move: 'Rapid Spin', id: 'rapidspin', pp: 0, maxpp: 32, target: 'normal', disabled: true },
      ],
      canTerastallize: 'Ground',
    },
  ],
  side: {
    id: 'p1',
    name: 'A',
    pokemon: [
      mon('p1: Great Tusk', true),
      mon('p1: Kingambit', false),
      mon('p1: Gholdengo', false, '0 fnt'),
      mon('p1: Dragapult', false),
    ],
  },
  rqid: 10,
  ...overrides,
});

describe('enumerateActions', () => {
  it('offers every legal lead at team preview', () => {
    const request: ChoiceRequest = {
      teamPreview: true,
      side: { id: 'p1', name: 'A', pokemon: [mon('p1: A', false), mon('p1: B', false), mon('p1: C', false)] },
    };

    const actions = enumerateActions(request);

    expect(actions.map(a => a.choice)).toEqual(['team 1', 'team 2', 'team 3']);
    expect(actions.every(a => a.kind === 'team')).toBe(true);
  });

  it('offers enabled moves, tera variants, and healthy bench switches', () => {
    const actions = enumerateActions(moveReq());
    const ids = actions.map(a => a.id);

    expect(ids).toContain('move:1');
    expect(ids).toContain('move:2');
    expect(ids).not.toContain('move:3'); // out of PP and disabled
    expect(ids).toContain('move:1:tera');
    expect(ids).toContain('move:2:tera');
    expect(ids).toContain('switch:2');
    expect(ids).toContain('switch:4');
    expect(ids).not.toContain('switch:1'); // active
    expect(ids).not.toContain('switch:3'); // fainted
    expect(actions.find(a => a.id === 'move:1:tera')?.choice).toBe('move 1 terastallize');
    expect(actions.find(a => a.id === 'switch:4')?.choice).toBe('switch 4');
  });

  it('omits switches when trapped', () => {
    const request = moveReq();
    request.active![0]!.trapped = true;

    const ids = enumerateActions(request).map(a => a.id);

    expect(ids.some(id => id.startsWith('switch:'))).toBe(false);
    expect(ids).toContain('move:1');
  });

  it('offers only switches on a forced switch', () => {
    const request: ChoiceRequest = {
      forceSwitch: [true],
      side: {
        id: 'p1',
        name: 'A',
        pokemon: [mon('p1: Fainted', true, '0 fnt'), mon('p1: Healthy', false), mon('p1: Also', false)],
      },
      rqid: 11,
    };

    const actions = enumerateActions(request);

    expect(actions.map(a => a.choice)).toEqual(['switch 2', 'switch 3']);
    expect(actions.every(a => a.kind === 'switch')).toBe(true);
  });

  it('returns a single no-write wait action for wait requests', () => {
    const actions = enumerateActions({ wait: true, side: { id: 'p1', name: 'A', pokemon: [] } });

    expect(actions).toHaveLength(1);
    expect(actions[0]!.kind).toBe('wait');
    expect(actions[0]!.choice).toBe('');
  });

  it('falls back to Struggle when every move is unusable', () => {
    const request = moveReq();
    request.active![0]!.moves = [
      { move: 'Headlong Rush', id: 'headlongrush', pp: 0, maxpp: 8, target: 'normal', disabled: false },
    ];

    const actions = enumerateActions(request);
    const struggle = actions.find(a => a.id === 'move:struggle');

    expect(struggle?.choice).toBe('move 1');
  });
});
