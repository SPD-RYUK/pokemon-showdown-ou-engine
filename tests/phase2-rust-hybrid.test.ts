import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import {
  CHAMPION_LADDER_SPECS,
  createChampionLadderPolicy,
  isChampionLadderPolicy,
} from '../src/policies/champion-mcts.js';
import { LADDER_ALLOWED_POLICY_IDS } from '../src/live/ladder.js';

function mon(overrides: Partial<ObservedPokemon> & { species: string }): ObservedPokemon {
  return {
    ident: `p1a: ${overrides.species}`,
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
    ...overrides,
  };
}

describe('Phase 2A high-elo-v1-rust-hybrid', () => {
  it('registers the Rust hybrid champion spec and allows it on the ladder', () => {
    expect(isChampionLadderPolicy('high-elo-v1-rust-hybrid')).toBe(true);
    expect((LADDER_ALLOWED_POLICY_IDS as readonly string[]).includes('high-elo-v1-rust-hybrid')).toBe(true);
    const spec = CHAMPION_LADDER_SPECS['high-elo-v1-rust-hybrid'];
    expect(spec.rustHybrid).toBe(true);
    expect(spec.worlds).toBe(8);
    expect(spec.nodes).toBe(2500);
    expect(spec.entityPriorWeight).toBe(0.45);
    // Frozen specs untouched
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts128'].worlds).toBe(4);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].worlds).toBe(4);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-mcts-v2'].nodes).toBe(384);
  });

  it('handles team preview cleanly via Phase 1b fallback and closes worker cleanly', async () => {
    const policy = await createChampionLadderPolicy('high-elo-v1-rust-hybrid', 42);
    try {
      const tusk = mon({ species: 'Great Tusk', requestSlot: 1, moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], item: 'Heavy-Duty Boots' });
      const ghold = mon({ species: 'Gholdengo', requestSlot: 2, moves: ['makeitrain', 'shadowball', 'trick', 'thunderwave'], item: 'Choice Scarf' });
      const opp = [
        mon({ ident: 'p2: Great Tusk', species: 'Great Tusk' }),
        mon({ ident: 'p2: Gholdengo', species: 'Gholdengo' }),
      ];
      const obs: Observation = {
        battleId: 'phase2-test',
        turn: 0,
        player: 'p1',
        format: 'gen9ou',
        requestType: 'team',
        self: { active: [], bench: [tusk, ghold], roster: [tusk, ghold] },
        opponent: { active: [], revealed: opp },
        field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
        history: [],
      };
      const legal: LegalAction[] = [
        { id: 'team:1', kind: 'team', choice: 'team 12', label: 'Great Tusk', targetIndex: 1 },
        { id: 'team:2', kind: 'team', choice: 'team 21', label: 'Gholdengo', targetIndex: 2 },
      ];
      const chosen = await policy.choose(obs, legal);
      expect(legal.some(a => a.id === chosen.id)).toBe(true);
    } finally {
      await policy.close?.();
    }
  });

  it('registers high-elo-v1-rust-rerank, handles team preview, and prefers Great Tusk over Samurott-Hisui', async () => {
    expect(isChampionLadderPolicy('high-elo-v1-rust-rerank')).toBe(true);
    expect((LADDER_ALLOWED_POLICY_IDS as readonly string[]).includes('high-elo-v1-rust-rerank')).toBe(true);
    expect(CHAMPION_LADDER_SPECS['high-elo-v1-rust-rerank'].rustRerank).toBe(true);

    const policy = await createChampionLadderPolicy('high-elo-v1-rust-rerank', 42);
    try {
      const samu = mon({ species: 'Samurott-Hisui', requestSlot: 1, moves: ['ceaselessedge', 'knockoff', 'flipturn', 'suckerpunch'], item: 'Assault Vest' });
      const tusk = mon({ species: 'Great Tusk', requestSlot: 2, moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], item: 'Heavy-Duty Boots' });
      const opp = [
        mon({ ident: 'p2: Great Tusk', species: 'Great Tusk' }),
        mon({ ident: 'p2: Gholdengo', species: 'Gholdengo' }),
      ];
      const obs: Observation = {
        battleId: 'rerank-test',
        turn: 0,
        player: 'p1',
        format: 'gen9ou',
        requestType: 'team',
        self: { active: [], bench: [samu, tusk], roster: [samu, tusk] },
        opponent: { active: [], revealed: opp },
        field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
        history: [],
      };
      const legal: LegalAction[] = [
        { id: 'team:1', kind: 'team', choice: 'team 12', label: 'Samurott-Hisui', targetIndex: 1 },
        { id: 'team:2', kind: 'team', choice: 'team 21', label: 'Great Tusk', targetIndex: 2 },
      ];
      const chosen = await policy.choose(obs, legal);
      expect(chosen.id).toBe('team:2');
    } finally {
      await policy.close?.();
    }
  });
});
