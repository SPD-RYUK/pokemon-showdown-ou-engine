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
    expect(session.begin(req, { retry: true }).map(a => a.id)).not.toContain('move:1');
    expect(session.begin(req, { retry: true }).map(a => a.id)).toContain('move:2');
    expect(session.legalActions().map(a => a.id)).toContain('move:2');
  });

  it('keeps a rejected choice out of the accepted transcript after a correction', () => {
    const session = new ChoiceSession();
    const req = request(7);
    const legal = session.begin(req);
    session.submit({ request: req, requestType: 'move', action: action(legal, 'move:1'), rqid: 7, turn: 2 });
    session.reject('disabled');

    const corrected = session.begin(req, { retry: true });
    session.submit({ request: req, requestType: 'move', action: action(corrected, 'move:2'), rqid: 7, turn: 2 });
    session.acceptPending();

    expect(session.accepted.map(choice => choice.actionId)).toEqual(['move:2']);
    expect(session.rejected.map(choice => choice.actionId)).toEqual(['move:1']);
  });

  it('cannot submit two choices for the same pending decision', () => {
    const session = new ChoiceSession();
    const req = request(8);
    const legal = session.begin(req);
    session.submit({ request: req, requestType: 'move', action: action(legal, 'move:1'), rqid: 8, turn: 1 });

    expect(() =>
      session.submit({ request: req, requestType: 'move', action: action(legal, 'move:2'), rqid: 8, turn: 1 }),
    ).toThrow(/already has a submitted choice/);
  });

  it('requires an open decision before submitting', () => {
    const session = new ChoiceSession();
    const req = request(9);
    const candidate: LegalAction = {
      id: 'move:1', kind: 'move', choice: 'move 1', label: 'Headlong Rush', moveId: 'headlongrush', targetIndex: 1,
    };

    expect(() =>
      session.submit({ request: req, requestType: 'move', action: candidate, rqid: 9, turn: 1 }),
    ).toThrow(/requires an open decision/);

    const legal = session.begin(req);
    expect(() =>
      session.submit({ request: req, requestType: 'move', action: action(legal, 'move:1'), rqid: 9, turn: 1 }),
    ).not.toThrow();
  });

  it('clears the rejected set when a new numbered decision begins', () => {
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

describe('ChoiceSession without rqid (local stream path)', () => {
  it('waits for the corrected request after an [Unavailable choice] error', () => {
    const session = new ChoiceSession();
    const req = request(5);
    const legal = session.begin(req);
    session.submit({ request: req, requestType: 'move', action: action(legal, 'move:1'), rqid: 5, turn: 1 });

    session.reject('[Unavailable choice] Can\'t switch: trapped', { awaitingCorrection: true });

    expect(session.isAwaitingCorrection()).toBe(true);
    expect(session.accepted).toEqual([]);
    // The corrected request opens a fresh decision and submits exactly once.
    const corrected = session.begin(req);
    expect(session.isAwaitingCorrection()).toBe(false);
    session.submit({ request: req, requestType: 'move', action: action(corrected, 'move:2'), rqid: 5, turn: 1 });
    session.acceptPending();
    expect(session.accepted.map(choice => choice.actionId)).toEqual(['move:2']);
    expect(session.rejected.map(choice => choice.actionId)).toEqual(['move:1']);
  });

  const noRqidSwitch = (): ChoiceRequest => ({
    // Deliberately no rqid, mirroring join/feed requests that carry none.
    forceSwitch: [true],
    side: {
      id: 'p1',
      name: 'A',
      pokemon: [
        { ident: 'p1: Fainted', details: 'Great Tusk', condition: '0 fnt', active: true },
        { ident: 'p1: Kingambit', details: 'Kingambit', condition: '100/100', active: false },
        { ident: 'p1: Gholdengo', details: 'Gholdengo', condition: '100/100', active: false },
      ],
    },
  });

  it('scopes a switch-slot-2 rejection to that one decision only', () => {
    const session = new ChoiceSession();

    // Decision 1 (no rqid): choose switch 2, simulator rejects it.
    const first = noRqidSwitch();
    const legal1 = session.begin(first);
    expect(legal1.map(a => a.id)).toEqual(['switch:2', 'switch:3']);
    session.submit({ request: first, requestType: 'switch', action: action(legal1, 'switch:2'), rqid: -1, turn: 1 });
    const retry = session.reject('[Invalid choice] Cannot switch to Kingambit');
    expect(retry?.action.id).toBe('switch:2');

    // Retry of the same decision excludes slot 2.
    const retryLegal = session.begin(first, { retry: true });
    expect(retryLegal.map(a => a.id)).toEqual(['switch:3']);

    // Simulator advances: the retry choice is accepted on the next request.
    session.submit({ request: first, requestType: 'switch', action: action(retryLegal, 'switch:3'), rqid: -1, turn: 1 });
    session.acceptPending();
    expect(session.accepted.map(choice => choice.actionId)).toEqual(['switch:3']);

    // A later decision (still no rqid) offers slot 2 again.
    const later = noRqidSwitch();
    const legalLater = session.begin(later);
    expect(legalLater.map(a => a.id)).toEqual(['switch:2', 'switch:3']);
  });
});
