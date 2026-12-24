import { describe, expect, it } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import {
  createMcts,
  DEFAULT_MCTS_DEPTH,
  DEFAULT_MCTS_NODES,
  type NeuralFeatureEncoder,
  type NeuralPolicyValueEvaluator,
  type OnnxPolicyValueBatch,
  type OnnxPolicyValueOutput,
  type SimulationAdapter,
} from '../src/policies/mcts.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

// ---------------------------------------------------------------------------
// Deterministic test backend (8B.3 acceptance: same MCTS code, only the
// injected adapter changes). A simultaneous-move duel with forced switches:
// both sides pick hit / heavy / heal; a fainted active with bench left must
// switch in before play continues. No randomness of its own.
// ---------------------------------------------------------------------------

interface FakeState {
  selfHp: number;
  oppHp: number;
  selfBench: number;
  oppBench: number;
}

const DAMAGE: Record<string, number> = { 'move:1': 30, 'move:2': 55, 'move:3': -25 };

function fakeMon(species: string, ident: string, hp: number, active: boolean): ObservedPokemon {
  return {
    ident,
    species,
    level: 100,
    gender: '',
    hpPercent: Math.max(0, hp),
    hpText: `${Math.max(0, hp)}/100`,
    status: '',
    fainted: hp <= 0,
    active,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
  };
}

function fakeObservation(state: FakeState): Observation {
  const selfActive = fakeMon('Great Tusk', 'p1: Great Tusk', state.selfHp, true);
  const selfBench = state.selfBench > 0 ? [fakeMon('Heatran', 'p1: Heatran', 100, false)] : [];
  const oppActive = fakeMon('Weavile', 'p2: Weavile', state.oppHp, true);
  return {
    battleId: 'mcts-fake',
    turn: 1,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [selfActive], bench: selfBench, roster: [selfActive, ...selfBench] },
    opponent: { active: [oppActive], revealed: [oppActive] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  };
}

const moveActions: LegalAction[] = [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Hit', moveId: 'hit', targetIndex: 1 },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Heavy', moveId: 'heavy', targetIndex: 2 },
  { id: 'move:3', kind: 'move', choice: 'move 3', label: 'Heal', moveId: 'heal', targetIndex: 3 },
];
const switchAction: LegalAction = {
  id: 'switch:2',
  kind: 'switch',
  choice: 'switch 2',
  label: 'Switch in bench',
  targetIndex: 2,
};

function isTerminal(state: FakeState): boolean {
  const selfDead = state.selfHp <= 0 && state.selfBench <= 0;
  const oppDead = state.oppHp <= 0 && state.oppBench <= 0;
  return selfDead || oppDead;
}

function makeFakeAdapter(initial: FakeState): SimulationAdapter<FakeState> & { created: FakeState[] } {
  const created: FakeState[] = [];
  return {
    created,
    createBranch() {
      const state = { ...initial };
      created.push(state);
      return state;
    },
    legalActions(state) {
      if (state.selfHp <= 0 && state.selfBench > 0) return [switchAction];
      if (state.selfHp > 0 && state.oppHp > 0) return moveActions;
      return [];
    },
    opponentActions(state) {
      if (state.oppHp <= 0 && state.oppBench > 0) return [switchAction];
      if (state.selfHp > 0 && state.oppHp > 0) return moveActions;
      return [];
    },
    terminalValue(state) {
      if (!isTerminal(state)) return null;
      const selfDead = state.selfHp <= 0 && state.selfBench <= 0;
      const oppDead = state.oppHp <= 0 && state.oppBench <= 0;
      if (selfDead && oppDead) return 0;
      return oppDead ? 1 : -1;
    },
    step(state, self, opponent) {
      const next = { ...state }; // branch isolation: never mutate the parent
      const selfPending = state.selfHp <= 0 && state.selfBench > 0;
      const oppPending = state.oppHp <= 0 && state.oppBench > 0;
      if (selfPending || oppPending) {
        if (selfPending) {
          next.selfHp = 100;
          next.selfBench -= 1;
        }
        if (oppPending) {
          next.oppHp = 100;
          next.oppBench -= 1;
        }
        return next;
      }
      const selfDamage = DAMAGE[self.id] ?? 0;
      const oppDamage = DAMAGE[opponent.id] ?? 0;
      next.oppHp = Math.min(100, state.oppHp - selfDamage);
      next.selfHp = Math.min(100, state.selfHp - oppDamage);
      if (self.id === 'move:2') next.selfHp -= 15; // heavy recoil
      if (opponent.id === 'move:2') next.oppHp -= 15;
      return next;
    },
    observation(state) {
      return fakeObservation(state);
    },
  };
}

const HEALTHY: FakeState = { selfHp: 100, oppHp: 100, selfBench: 1, oppBench: 1 };

describe('createMcts contract', () => {
  it('defaults to 48 nodes and depth 3, with a stable policy id', () => {
    expect(DEFAULT_MCTS_NODES).toBe(48);
    expect(DEFAULT_MCTS_DEPTH).toBe(3);
    const policy = createMcts(7, { backend: makeFakeAdapter(HEALTHY) });
    expect(policy.id).toBe('mcts');
    expect(policy.nodes).toBe(48);
    expect(policy.maxDepth).toBe(3);
    expect(policy.lastVisits).toEqual({});
  });

  it('rejects non-positive budgets', () => {
    expect(() => createMcts(1, { nodes: 0 })).toThrow();
    expect(() => createMcts(1, { maxDepth: -1 })).toThrow();
  });

  it('returns the only legal action without searching (forced switch / wait)', async () => {
    const wait: LegalAction = { id: 'wait', kind: 'wait', choice: '', label: 'Wait' };
    const obs = fakeObservation(HEALTHY);
    const policy = createMcts(3, { backend: makeFakeAdapter(HEALTHY) });
    const chosen = await policy.choose(obs, [wait]);
    expect(chosen.id).toBe('wait');
    expect(policy.lastVisits).toEqual({ wait: 1 });
  });

  it('throws on an empty legal action list', () => {
    const policy = createMcts(3, { backend: makeFakeAdapter(HEALTHY) });
    expect(() => policy.choose(fakeObservation(HEALTHY), [])).toThrow();
  });
});

describe('MCTS over the deterministic test backend', () => {
  it('picks the immediate KO (heavy) and concentrates visits on it', async () => {
    // Opponent at 50 HP: heavy (55) KOs now; hit (30) leaves it alive.
    const adapter = makeFakeAdapter({ selfHp: 40, oppHp: 50, selfBench: 0, oppBench: 0 });
    const policy = createMcts(11, { backend: adapter });
    const chosen = await policy.choose(fakeObservation(adapter.created[0] ?? { selfHp: 40, oppHp: 50, selfBench: 0, oppBench: 0 }), moveActions);
    expect(moveActions.map(a => a.id)).toContain(chosen.id);
    expect(chosen.id).toBe('move:2');
    expect(policy.lastVisits['move:2']).toBeGreaterThan(policy.lastVisits['move:1'] ?? 0);
    expect(policy.lastVisits['move:2']).toBeGreaterThan(policy.lastVisits['move:3'] ?? 0);
  });

  it('exposes lastVisits keyed by every legal action id, summing to completed simulations', async () => {
    const policy = createMcts(5, { backend: makeFakeAdapter(HEALTHY) });
    const chosen = await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(Object.keys(policy.lastVisits).sort()).toEqual(moveActions.map(a => a.id).sort());
    const total = Object.values(policy.lastVisits).reduce((sum, n) => sum + n, 0);
    expect(total).toBe(policy.lastSimulations);
    expect(total).toBeLessThanOrEqual(DEFAULT_MCTS_NODES);
    expect(total).toBeGreaterThan(0);
    expect(policy.lastVisits[chosen.id]).toBe(Math.max(...Object.values(policy.lastVisits)));
    expect(policy.lastNodes).toBeLessThanOrEqual(DEFAULT_MCTS_NODES + 1);
    expect(policy.lastDepthReached).toBeLessThanOrEqual(DEFAULT_MCTS_DEPTH);
    expect(policy.lastDepthReached).toBeGreaterThanOrEqual(2);
  });

  it('is deterministic: same seed, same choice and same visits', async () => {
    const first = createMcts(99, { backend: makeFakeAdapter(HEALTHY) });
    const second = createMcts(99, { backend: makeFakeAdapter(HEALTHY) });
    const a = await first.choose(fakeObservation(HEALTHY), moveActions);
    const b = await second.choose(fakeObservation(HEALTHY), moveActions);
    expect(b.id).toBe(a.id);
    expect(second.lastVisits).toEqual(first.lastVisits);
    expect(second.lastSimulations).toBe(first.lastSimulations);
  });

  it('isolates branches: stepping never mutates a parent state', async () => {
    const adapter = makeFakeAdapter(HEALTHY);
    const policy = createMcts(21, { backend: adapter });
    await policy.choose(fakeObservation(HEALTHY), moveActions);
    for (const state of adapter.created) {
      expect(state).toEqual(HEALTHY);
    }
  });

  it('handles forced switches through the adapter', async () => {
    // Self active fainted with bench left: the only legal root action is the switch.
    const adapter = makeFakeAdapter({ selfHp: 0, oppHp: 80, selfBench: 1, oppBench: 1 });
    const policy = createMcts(31, { backend: adapter });
    const chosen = await policy.choose(fakeObservation(adapter.created[0] ?? HEALTHY), [switchAction]);
    expect(chosen.id).toBe('switch:2');
    expect(policy.lastVisits).toEqual({ 'switch:2': 1 });
  });
});

// ---------------------------------------------------------------------------
// World-dependent backend: branch index encodes the hidden world, and step
// outcomes (including a world-1 counter against the risky move) depend on it.
// Unlike makeFakeAdapter, createBranch must NOT ignore seed/world here.
// ---------------------------------------------------------------------------

interface WorldState {
  world: number;
  depth: number;
  selfHp: number;
  oppHp: number;
}

interface RecordedStep {
  world: number;
  depth: number;
  selfId: string;
  oppId: string;
}

const WORLD_DAMAGE: Record<string, number> = { 'move:1': 20, 'move:2': 60, 'move:3': 0 };

function worldTerminalValue(state: WorldState): number | null {
  const selfDead = state.selfHp <= 0;
  const oppDead = state.oppHp <= 0;
  if (!selfDead && !oppDead) return null;
  return selfDead && oppDead ? 0 : oppDead ? 1 : -1;
}

function makeWorldAdapter(
  options: {
    worldHp?: [{ selfHp: number; oppHp: number }, { selfHp: number; oppHp: number }];
    counterRiskyInWorld1?: boolean;
    throwWhen?: (parent: WorldState, self: LegalAction, opponent: LegalAction) => boolean;
    legalActions?: (state: WorldState) => LegalAction[];
  } = {},
): { adapter: SimulationAdapter<WorldState>; steps: RecordedStep[] } {
  const steps: RecordedStep[] = [];
  let branches = 0;
  const adapter: SimulationAdapter<WorldState> = {
    createBranch() {
      const world = branches++ % 2;
      const hp = options.worldHp?.[world] ?? { selfHp: 100, oppHp: 100 };
      return { world, depth: 0, ...hp };
    },
    legalActions(state) {
      if (options.legalActions) return options.legalActions(state);
      return worldTerminalValue(state) === null ? moveActions : [];
    },
    opponentActions(state) {
      return worldTerminalValue(state) === null ? [moveActions[0]!] : [];
    },
    terminalValue(state) {
      return worldTerminalValue(state);
    },
    step(parent, self, opponent) {
      steps.push({ world: parent.world, depth: parent.depth, selfId: self.id, oppId: opponent.id });
      if (options.throwWhen?.(parent, self, opponent)) throw new Error('world step failed');
      let selfHp = parent.selfHp - (WORLD_DAMAGE[opponent.id] ?? 0);
      let oppHp = parent.oppHp - (WORLD_DAMAGE[self.id] ?? 0);
      if (self.id === 'move:2') selfHp -= 50; // risky recoil
      if (opponent.id === 'move:2') oppHp -= 50;
      if (self.id === 'move:3') selfHp += 10; // guard heal
      if (options.counterRiskyInWorld1 && parent.world === 1 && self.id === 'move:2') selfHp -= 40;
      return {
        world: parent.world,
        depth: parent.depth + 1,
        selfHp: Math.min(100, Math.max(0, selfHp)),
        oppHp: Math.min(100, Math.max(0, oppHp)),
      };
    },
    observation(state) {
      return fakeObservation({ selfHp: state.selfHp, oppHp: state.oppHp, selfBench: 0, oppBench: 0 });
    },
  };
  return { adapter, steps };
}

describe('MCTS hidden worlds', () => {
  // Fake move ids score zero under the positional evaluator (uniform priors),
  // so a neural prior puts the risky move first deterministically: world 0
  // expands the risky edge on simulation 0, before any world-1 simulation.
  const riskyFirstEncoder: NeuralFeatureEncoder = {
    encodeState: observation => [observation.self.active[0]?.hpPercent ?? 0, observation.opponent.active[0]?.hpPercent ?? 0],
    encodeAction: (_observation, action) => [action.kind === 'move' ? 1 : 0, action.tera ? 1 : 0],
  };
  const riskyFirstNeural: NeuralPolicyValueEvaluator = () => ({
    policy: new Float32Array([0.05, 0.9, 0.05]),
    value: new Float32Array([0]),
  });

  it('does not credit a first-world child state to second-world simulations', async () => {
    // World 0: risky (move:2) KOs immediately. World 1: risky is countered
    // and self-KOs. Reusing the world-0 risky child in world-1 sims makes
    // risky look like a certain win and concentrates visits on it.
    const { adapter, steps } = makeWorldAdapter({
      worldHp: [
        { selfHp: 100, oppHp: 60 },
        { selfHp: 60, oppHp: 100 },
      ],
      counterRiskyInWorld1: true,
    });
    // Seed 2 tie-breaks the uniform root priors to risky on simulation 0
    // (world 0), so world 0 expands the risky edge first.
    const policy = createMcts(2, { backend: adapter });
    const chosen = await policy.choose(
      fakeObservation({ selfHp: 100, oppHp: 60, selfBench: 0, oppBench: 0 }),
      moveActions,
    );
    expect(chosen.id).not.toBe('move:2');
    expect(policy.lastVisits['move:2'] ?? 0).toBeLessThan(policy.lastVisits['move:1'] ?? 0);
    // World 1 really expanded the risky edge from its own root state.
    expect(steps.some(step => step.world === 1 && step.depth === 0 && step.selfId === 'move:2')).toBe(true);
  });

  it('bans a failed edge only in the world where it failed', async () => {
    const { adapter, steps } = makeWorldAdapter({
      worldHp: [
        { selfHp: 100, oppHp: 100 },
        { selfHp: 100, oppHp: 60 },
      ],
      throwWhen: (parent, self) => parent.world === 0 && self.id === 'move:2',
    });
    const policy = createMcts(11, { backend: adapter, neural: riskyFirstNeural, neuralEncoder: riskyFirstEncoder });
    await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(policy.lastVisits['move:2'] ?? 0).toBeGreaterThan(0);
    expect(steps.some(step => step.world === 1 && step.selfId === 'move:2')).toBe(true);
  });

  it('credits no simulation when every step fails, and falls back', async () => {
    const { adapter } = makeWorldAdapter({ throwWhen: () => true });
    const policy = createMcts(13, { backend: adapter });
    const chosen = await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(moveActions.map(a => a.id)).toContain(chosen.id);
    expect(policy.lastSource).toBe('fallback');
    expect(Object.values(policy.lastVisits).reduce((sum, n) => sum + n, 0)).toBe(1);
  });

  it('keeps the passed-in legal actions at the root for every world', async () => {
    // The adapter reports no legal self actions at root states; the search
    // must still use the legalActions passed to choose at the shared root.
    const { adapter } = makeWorldAdapter({
      legalActions: state => (state.depth === 0 ? [] : worldTerminalValue(state) === null ? moveActions : []),
    });
    const policy = createMcts(3, { backend: adapter });
    const chosen = await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(moveActions.map(a => a.id)).toContain(chosen.id);
    expect(Object.keys(policy.lastVisits).sort()).toEqual(moveActions.map(a => a.id).sort());
    expect(policy.lastSource).toBe('mcts');
    expect(Object.values(policy.lastVisits).reduce((sum, n) => sum + n, 0)).toBe(policy.lastSimulations);
    expect(policy.lastSimulations).toBeGreaterThan(0);
  });
});

describe('neural ONNX tensor contract', () => {
  const encoder: NeuralFeatureEncoder = {
    encodeState: observation => [observation.self.active[0]?.hpPercent ?? 0, observation.opponent.active[0]?.hpPercent ?? 0],
    encodeAction: (_observation, action) => [action.kind === 'move' ? 1 : 0, action.tera ? 1 : 0],
  };

  it('calls the evaluator with x [B,F], actions [B,N,A], mask [B,N] and reads policy [B,N], value [B,1]', async () => {
    const batches: OnnxPolicyValueBatch[] = [];
    const neural = (batch: OnnxPolicyValueBatch): OnnxPolicyValueOutput => {
      batches.push(batch);
      const policy = new Float32Array(batch.candidates).fill(1 / batch.candidates);
      return { policy, value: new Float32Array([0.25]) };
    };
    const policy = createMcts(41, { backend: makeFakeAdapter(HEALTHY), neural, neuralEncoder: encoder });
    const chosen = await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(moveActions.map(a => a.id)).toContain(chosen.id);
    expect(batches.length).toBeGreaterThan(0);
    for (const batch of batches) {
      expect(batch.batch).toBe(1);
      expect(batch.features).toBe(2);
      expect(batch.actionFeatures).toBe(2);
      expect(batch.x).toHaveLength(batch.batch * batch.features);
      expect(batch.actions).toHaveLength(batch.batch * batch.candidates * batch.actionFeatures);
      expect(batch.mask).toHaveLength(batch.batch * batch.candidates);
      expect([...batch.mask].every(value => value === 1)).toBe(true);
      expect([...batch.x].every(Number.isFinite)).toBe(true);
    }
    expect(policy.lastSource).toBe('mcts');
  });

  it('supports a promise-returning (async ONNX session) evaluator', async () => {
    let calls = 0;
    const neural = async (batch: OnnxPolicyValueBatch): Promise<OnnxPolicyValueOutput> => {
      calls++;
      return { policy: new Float32Array(batch.candidates).fill(1 / batch.candidates), value: new Float32Array([0]) };
    };
    const policy = createMcts(47, { backend: makeFakeAdapter(HEALTHY), neural, neuralEncoder: encoder });
    const chosen = await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(moveActions.map(a => a.id)).toContain(chosen.id);
    expect(calls).toBeGreaterThan(0);
    expect(policy.lastVisits[chosen.id]).toBe(Math.max(...Object.values(policy.lastVisits)));
  });

  it('falls back to the heuristic leaf on invalid neural output instead of throwing', async () => {
    const neural = (): OnnxPolicyValueOutput => ({ policy: new Float32Array([Number.NaN]), value: new Float32Array([0]) });
    const policy = createMcts(43, { backend: makeFakeAdapter(HEALTHY), neural, neuralEncoder: encoder });
    const chosen = await policy.choose(fakeObservation(HEALTHY), moveActions);
    expect(moveActions.map(a => a.id)).toContain(chosen.id);
    expect(policy.lastNeuralError).not.toBeNull();
  });
});

describe('MCTS over pinned Showdown (default backend)', () => {
  it('chooses a legal action on the witness position, deterministically, without mutating inputs', async () => {
    const { observation, actions } = buildWitnessScenario();
    const snapshot = structuredClone({ observation, actions });
    const policy = createMcts(20261211);
    const chosen = await policy.choose(observation, actions);
    expect(actions.map(a => a.id)).toContain(chosen.id);
    expect(Object.keys(policy.lastVisits).sort()).toEqual(actions.map(a => a.id).sort());
    const total = Object.values(policy.lastVisits).reduce((sum, n) => sum + n, 0);
    expect(total).toBeLessThanOrEqual(DEFAULT_MCTS_NODES);
    expect(total).toBe(policy.lastSimulations);
    expect(policy.lastDepthReached).toBeLessThanOrEqual(DEFAULT_MCTS_DEPTH);
    expect({ observation, actions }).toEqual(snapshot);

    const again = createMcts(20261211);
    const chosenAgain = await again.choose(structuredClone(observation), structuredClone(actions));
    expect(chosenAgain.id).toBe(chosen.id);
    expect(again.lastVisits).toEqual(policy.lastVisits);
  });

  it('falls back positionally for a team-preview root the Showdown adapter cannot build', async () => {
    const { observation } = buildWitnessScenario();
    const teamObs: Observation = { ...observation, requestType: 'team' };
    const teamActions: LegalAction[] = [
      { id: 'team:1', kind: 'team', choice: 'team 1', label: 'Lead Dragonite', targetIndex: 1 },
      { id: 'team:2', kind: 'team', choice: 'team 2', label: 'Lead Heatran', targetIndex: 2 },
    ];
    const policy = createMcts(17);
    const chosen = await policy.choose(teamObs, teamActions);
    expect(teamActions.map(a => a.id)).toContain(chosen.id);
    expect(Object.keys(policy.lastVisits).sort()).toEqual(['team:1', 'team:2']);
    expect(policy.lastVisits[chosen.id]).toBe(1);
    expect(policy.lastSource).toBe('heuristic');
  });
});
