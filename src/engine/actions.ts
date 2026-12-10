import type { ChoiceRequest, LegalAction, RequestMove } from './types.js';

function isFainted(pokemon: { condition: string }): boolean {
  return pokemon.condition.startsWith('0 ') || pokemon.condition.includes('fnt');
}

function usableMoves(request: ChoiceRequest, slot: number): Array<{ move: RequestMove; index: number }> {
  const moves = request.active?.[slot]?.moves ?? [];
  return moves
    .map((move, index) => ({ move, index }))
    .filter(({ move }) => !move.disabled && move.pp > 0);
}

/**
 * Turn a Showdown request into the complete set of legal actions.
 *
 * Targets Gen 9 OU singles (one active slot). Every action carries the exact
 * choice string the simulator expects, so a policy never builds protocol text.
 */
export function enumerateActions(request: ChoiceRequest): LegalAction[] {
  if (request.wait) {
    return [{ id: 'wait', kind: 'wait', choice: '', label: 'Wait' }];
  }

  const team = request.side?.pokemon ?? [];
  const actions: LegalAction[] = [];

  if (request.teamPreview) {
    team.forEach((pokemon, index) => {
      actions.push({
        id: `team:${index + 1}`,
        kind: 'team',
        choice: `team ${index + 1}`,
        label: `Lead ${pokemon.ident}`,
        targetIndex: index + 1,
      });
    });
    return actions;
  }

  if (request.forceSwitch?.some(Boolean)) {
    team.forEach((pokemon, index) => {
      if (pokemon.active || isFainted(pokemon)) return;
      actions.push({
        id: `switch:${index + 1}`,
        kind: 'switch',
        choice: `switch ${index + 1}`,
        label: `Switch to ${pokemon.ident}`,
        targetIndex: index + 1,
      });
    });
    return actions;
  }

  if ((request.active?.length ?? 0) > 1) {
    throw new Error('enumerateActions supports singles requests only (one active slot)');
  }

  const active = request.active?.[0] ?? {};
  const usable = usableMoves(request, 0);

  for (const { move, index } of usable) {
    actions.push({
      id: `move:${index + 1}`,
      kind: 'move',
      choice: `move ${index + 1}`,
      label: move.move,
      moveId: move.id,
      targetIndex: index + 1,
    });
    if (active.canTerastallize) {
      actions.push({
        id: `move:${index + 1}:tera`,
        kind: 'move',
        choice: `move ${index + 1} terastallize`,
        label: `${move.move} (Tera ${active.canTerastallize})`,
        moveId: move.id,
        targetIndex: index + 1,
        tera: true,
      });
    }
  }

  if (usable.length === 0) {
    // No usable move: Showdown resolves `move 1` as Struggle.
    actions.push({
      id: 'move:struggle',
      kind: 'move',
      choice: 'move 1',
      label: 'Struggle',
      targetIndex: 1,
    });
  }

  if (!active.trapped) {
    team.forEach((pokemon, index) => {
      if (pokemon.active || isFainted(pokemon)) return;
      actions.push({
        id: `switch:${index + 1}`,
        kind: 'switch',
        choice: `switch ${index + 1}`,
        label: `Switch to ${pokemon.ident}`,
        targetIndex: index + 1,
      });
    });
  }

  return actions;
}

/** Request type used by observations and the result record. */
export function requestType(request: ChoiceRequest): 'team' | 'move' | 'switch' | 'wait' {
  if (request.wait) return 'wait';
  if (request.teamPreview) return 'team';
  if (request.forceSwitch?.some(Boolean)) return 'switch';
  return 'move';
}
