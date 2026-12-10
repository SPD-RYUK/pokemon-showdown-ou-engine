import { describe, expect, it } from 'vitest';
import { ChoiceSession } from '../src/engine/chooser.js';
import type { ChoiceRequest, LegalAction } from '../src/engine/types.js';

const request = (rqid: number): ChoiceRequest => ({
  rqid,
  active: [
    {
      moves: [
        { move: 'Headlong Rush', id: 'headlongrush', pp: 8, maxpp: 8, target: 'normal' },
        { move: 'Close Combat', id: 'closecombat', pp: 8, maxpp: 8, target: 'normal' },
      ],
    },
  ],
  side: {
    id: 'p1',
    name: 'A',
    pokemon: [
      { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '100/100', active: true },
      { ident: 'p1: Kingambit', details: 'Kingambit', condition: '100/100', active: false },
    ],
  },
});

const action = (legal: LegalAction[], id: string): LegalAction => legal.find(candidate => candidate.id === id)!;

describe('ChoiceSession', () => {
  it('accepts a submitted choice when the simulator does not object', () => {
    const session = new ChoiceSession();
    const legal = session.begin(request(1));
    session.submit({ request: request(1), requestType: 'move', action: action(legal, 'move:1'), rqid: 1, turn: 3 });
    session.acceptPending();

    expect(session.accepted).toEqual([
      { rqid: 1, requestType: 'move', turn: 3, actionId: 'move:1', choice: 'move 1' },
    ]);
    expect(session.rejected).toEqual([]);
  });

  it('drops a rejected action on retry and records the error', () => {
    const session = new ChoiceSession();
    const req = request(2);
    const legal = session.begin(req);
    session.submit({ request: req, requestType: 'move', action: action(legal, 'move:1'), rqid: 2, turn: 4 });

    const retry = session.reject('Can\'t move: Headlong Rush is disabled');

    expect(retry?.request).toBe(req);
    expect(session.rejected).toHaveLength(1);
    expect(session.rejected[0]!.error).toContain('disabled');
    expect(session.accepted).toEqual([]);
    expect(session.begin(req).map(a => a.id)).not.toContain('move:1');
    expect(session.begin(req).map(a => a.id)).toContain('move:2');
  });

  it('clears the rejected set when the request id advances', () => {
    const session = new ChoiceSession();
    const first = request(3);
    session.begin(first);
    session.submit({ request: first, requestType: 'move', action: action(session.begin(first), 'move:1'), rqid: 3, turn: 5 });
    session.reject('nope');

    expect(session.begin(request(4)).map(a => a.id)).toContain('move:1');
  });

  it('never records wait requests as choices', () => {
    const session = new ChoiceSession();
    const wait: ChoiceRequest = { wait: true, rqid: 9, side: { id: 'p1', name: 'A', pokemon: [] } };

    const legal = session.begin(wait);
    expect(legal).toHaveLength(1);
    expect(legal[0]!.kind).toBe('wait');
    session.acceptPending();

    expect(session.accepted).toEqual([]);
    expect(session.rejected).toEqual([]);
  });
});
