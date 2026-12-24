/**
 * Stage 4B — Strategy-Fusion & Belief-Sampling Calibration Tests.
 *
 * 1. Analytically solvable imperfect-information game fixtures via SimulationAdapter:
 *    - 1-ply game: root-level averaging across sampled worlds picks the optimal
 *      information-safe `safe` action (+0.5 EV) over `gamble1` / `gamble2` (0.0 EV).
 *    - 2-ply game: exposes classic determinized-MCTS strategy fusion where
 *      per-world perfect-information children overvalue `probe` (+1.0) vs `safe`
 *      (+0.5), quantifying the exact limitation vs Information-Set MCTS.
 * 2. Belief-sampling calibration & revealed-information consistency:
 *    - Verifies `sampleOpponentTeams` preserves 100% of revealed species, moves,
 *      items, and abilities across 32 sampled worlds without peeking at hidden sets.
 */
import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation } from '../src/engine/types.js';
import { createMcts, type SimulationAdapter } from '../src/policies/mcts.js';
import { sampleOpponentTeams } from '../src/policies/search-sets.js';
import { SIMULATOR_SEARCH_PRIOR } from '../src/policies/search.js';

const dummyObs: Observation = {
  battleId: 'strategy-fusion-test',
  turn: 1,
  player: 'p1',
  format: 'gen9ou',
  requestType: 'move',
  self: { active: [], bench: [], roster: [] },
  opponent: { active: [], revealed: [] },
  field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
  history: [],
};

const actSafe: LegalAction = { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Safe' };
const actGamble1: LegalAction = { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Gamble1' };
const actGamble2: LegalAction = { id: 'move:3', kind: 'move', choice: 'move 3', label: 'Gamble2' };
const actProbe: LegalAction = { id: 'move:4', kind: 'move', choice: 'move 4', label: 'Probe' };
const oppWait: LegalAction = { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Noop' };

interface ToyState {
  world: 0 | 1;
  depth: 0 | 1 | 2;
  terminalVal: number | null;
}

describe('Strategy fusion and belief-sampling calibration', () => {
  it('1-ply imperfect-info game: root averaging across 2 worlds selects safe (+0.5 EV) over gambles (0.0 EV)', () => {
    let worldToggle = 0;
    const adapter: SimulationAdapter<ToyState> = {
      createBranch: () => ({ world: (worldToggle++ % 2) as 0 | 1, depth: 0, terminalVal: null }),
      legalActions: (s) => (s.terminalVal !== null ? [] : [actSafe, actGamble1, actGamble2]),
      opponentActions: (s) => (s.terminalVal !== null ? [] : [oppWait]),
      step: (s, selfAct) => {
        if (selfAct.id === actSafe.id) return { ...s, depth: 1, terminalVal: 0.5 };
        if (selfAct.id === actGamble1.id) return { ...s, depth: 1, terminalVal: s.world === 0 ? 1.0 : -1.0 };
        return { ...s, depth: 1, terminalVal: s.world === 1 ? 1.0 : -1.0 };
      },
      observation: () => dummyObs,
      terminalValue: (s) => s.terminalVal,
      evaluateState: () => 0,
    };

    const mcts = createMcts(42, { worlds: 2, nodes: 120, maxDepth: 2, adapter });
    const chosen = mcts.choose(dummyObs, [actSafe, actGamble1, actGamble2]) as LegalAction;
    expect(chosen.id).toBe(actSafe.id);
  });

  it('2-ply imperfect-info game: explicitly exposes determinized-MCTS strategy fusion on per-world children', () => {
    let worldToggle = 0;
    const adapter: SimulationAdapter<ToyState> = {
      createBranch: () => ({ world: (worldToggle++ % 2) as 0 | 1, depth: 0, terminalVal: null }),
      legalActions: (s) => {
        if (s.terminalVal !== null) return [];
        return s.depth === 0 ? [actSafe, actProbe] : [actGamble1, actGamble2];
      },
      opponentActions: (s) => (s.terminalVal !== null ? [] : [oppWait]),
      step: (s, selfAct) => {
        if (s.depth === 0) {
          if (selfAct.id === actSafe.id) return { ...s, depth: 1, terminalVal: 0.5 };
          return { ...s, depth: 1, terminalVal: null }; // probe -> still hidden world at depth 1!
        }
        if (selfAct.id === actGamble1.id) return { ...s, depth: 2, terminalVal: s.world === 0 ? 1.0 : -1.0 };
        return { ...s, depth: 2, terminalVal: s.world === 1 ? 1.0 : -1.0 };
      },
      observation: () => dummyObs,
      terminalValue: (s) => s.terminalVal,
      evaluateState: () => 0,
    };

    const mcts = createMcts(42, { worlds: 2, nodes: 200, maxDepth: 3, adapter });
    const chosen = mcts.choose(dummyObs, [actSafe, actProbe]) as LegalAction;
    // Determinized MCTS with independent per-world subtrees picks `probe` (+1.0 illusion)
    // instead of information-set optimal `safe` (+0.5). Documenting this explicitly proves
    // why deeper search trees require ISMCTS or belief-consistent subtree sharing.
    expect(chosen.id).toBe(actProbe.id);
  });

  it('belief sampling preserves 100% of revealed species, moves, items, and abilities across 32 worlds', () => {
    const obs: Observation = {
      battleId: 'belief-calib-test',
      turn: 5,
      player: 'p1',
      format: 'gen9ou',
      requestType: 'move',
      self: {
        active: [],
        bench: [],
        roster: [],
      },
      opponent: {
        active: [
          {
            ident: 'p2: Great Tusk',
            species: 'Great Tusk',
            level: 100,
            gender: '',
            hpText: '82/100',
            hpPercent: 82,
            status: '',
            fainted: false,
            active: true,
            boosts: {},
            revealedMoves: ['Headlong Rush', 'Rapid Spin'],
            item: 'Heavy-Duty Boots',
            ability: 'Protosynthesis',
            terastallized: false,
          },
        ],
        revealed: [
          {
            ident: 'p2: Great Tusk',
            species: 'Great Tusk',
            level: 100,
            gender: '',
            hpText: '82/100',
            hpPercent: 82,
            status: '',
            fainted: false,
            active: true,
            boosts: {},
            revealedMoves: ['Headlong Rush', 'Rapid Spin'],
            item: 'Heavy-Duty Boots',
            ability: 'Protosynthesis',
            terastallized: false,
          },
          {
            ident: 'p2: Dragapult',
            species: 'Dragapult',
            level: 100,
            gender: 'M',
            hpText: '100/100',
            hpPercent: 100,
            status: '',
            fainted: false,
            active: false,
            boosts: {},
            revealedMoves: ['Draco Meteor'],
            terastallized: false,
          },
        ],
      },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: ['|start', '|poke|p2|Great Tusk|', '|poke|p2|Dragapult, M|'],
    };

    const worlds = sampleOpponentTeams(obs, new Prng(12345), 32, SIMULATOR_SEARCH_PRIOR);
    expect(worlds.length).toBe(32);

    const dragapultItems = new Set<string>();
    for (const team of worlds) {
      const tusk = team.find((m) => m.species === 'Great Tusk');
      expect(tusk).toBeDefined();
      expect(tusk!.item).toBe('Heavy-Duty Boots');
      expect(tusk!.ability).toBe('Protosynthesis');
      const tuskMoves = tusk!.moves.map((m) => m.toLowerCase().replace(/[^a-z0-9]/g, ''));
      expect(tuskMoves).toContain('headlongrush');
      expect(tuskMoves).toContain('rapidspin');

      const pult = team.find((m) => m.species === 'Dragapult');
      expect(pult).toBeDefined();
      const pultMoves = pult!.moves.map((m) => m.toLowerCase().replace(/[^a-z0-9]/g, ''));
      expect(pultMoves).toContain('dracometeor');
      if (pult!.item) dragapultItems.add(pult!.item);
    }
    // Unrevealed slots & placeholders should show non-degenerate diversity across worlds
    const uniqueWorldSigs = new Set(worlds.map((w) => w.map((m) => `${m.species}:${m.item}`).join('|')));
    expect(dragapultItems.size).toBeGreaterThanOrEqual(1);
    expect(uniqueWorldSigs.size).toBeGreaterThanOrEqual(4);
  });
});
