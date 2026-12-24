import { describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import {
  createMcts,
  ShowdownMctsAdapter,
  type MctsNeuralMode,
  type NeuralFeatureEncoder,
  type OnnxPolicyValueBatch,
  type OnnxPolicyValueOutput,
  type ShowdownMctsState,
  type SimulationAdapter,
} from '../src/policies/mcts.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

// ---------------------------------------------------------------------------
// Gen 5 A/C repairs: neural placement modes, explicit unsupported-leaf
// fallback counters, and public reveal propagation inside Showdown branches.
// ---------------------------------------------------------------------------

interface DuelState {
  id: number;
  world: number;
  depth: number;
  selfHp: number;
  oppHp: number;
  selfBench: number;
}

const moves: LegalAction[] = [
  { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Hit', moveId: 'hit', targetIndex: 1 },
  { id: 'move:2', kind: 'move', choice: 'move 2', label: 'Heavy', moveId: 'heavy', targetIndex: 2 },
  { id: 'move:3', kind: 'move', choice: 'move 3', label: 'Heal', moveId: 'heal', targetIndex: 3 },
];
const replace: LegalAction = { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Replace', targetIndex: 2 };
const DAMAGE: Record<string, number> = { 'move:1': 20, 'move:2': 45, 'move:3': -10 };

function mon(species: string, side: 'p1' | 'p2', hp: number, active: boolean): ObservedPokemon {
  return {
    ident: `${side}: ${species}`,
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

function duelObservation(state: Omit<DuelState, 'id' | 'world' | 'depth'>, tag = 'duel'): Observation {
  const selfActive = mon('Great Tusk', 'p1', state.selfHp, true);
  const bench = state.selfBench > 0 ? [mon('Heatran', 'p1', 100, false)] : [];
  const oppActive = mon('Weavile', 'p2', state.oppHp, true);
  return {
    battleId: tag,
    turn: 1,
    player: 'p1',
    format: 'gen9ou',
    requestType: state.selfHp <= 0 ? 'switch' : 'move',
    self: { active: [selfActive], bench, roster: [selfActive, ...bench] },
    opponent: { active: [oppActive], revealed: [oppActive] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  };
}

/** Deterministic world-aware backend. Observation battleId carries `world:id` so tests can audit isolation. */
function duelAdapter(initial: { selfHp: number; oppHp: number; selfBench: number }) {
  let next = 0;
  let branches = 0;
  const worldOf = new Map<number, number>();
  const make = (world: number, depth: number, s: { selfHp: number; oppHp: number; selfBench: number }): DuelState => {
    const state = { id: next++, world, depth, ...s };
    worldOf.set(state.id, world);
    return state;
  };
  const terminal = (s: DuelState): number | null => {
    const selfDead = s.selfHp <= 0 && s.selfBench <= 0;
    const oppDead = s.oppHp <= 0;
    if (!selfDead && !oppDead) return null;
    return selfDead && oppDead ? 0 : oppDead ? 1 : -1;
  };
  const adapter: SimulationAdapter<DuelState> = {
    createBranch: () => make(branches++ % 2, 0, initial),
    legalActions: s => (terminal(s) !== null ? [] : s.selfHp <= 0 ? [replace] : moves),
    opponentActions: s => (terminal(s) !== null || s.selfHp <= 0 ? [] : moves),
    terminalValue: terminal,
    step(s, self, opp) {
      if (s.selfHp <= 0) return make(s.world, s.depth + 1, { selfHp: 100, oppHp: s.oppHp, selfBench: s.selfBench - 1 });
      const selfHp = Math.min(100, s.selfHp - (DAMAGE[opp.id] ?? 0) + (self.id === 'move:3' ? 10 : 0));
      const oppHp = Math.min(100, s.oppHp - (DAMAGE[self.id] ?? 0));
      return make(s.world, s.depth + 1, { selfHp, oppHp, selfBench: s.selfBench });
    },
    observation: s => duelObservation(s, `${s.world}:${s.id}`),
  };
  return { adapter, worldOf };
}

const encoder: NeuralFeatureEncoder = {
  encodeState: o => [(o.self.active[0]?.hpPercent ?? 0) / 100, (o.opponent.active[0]?.hpPercent ?? 0) / 100],
  encodeAction: (_o, a) => [a.kind === 'move' ? 1 : 0, (a.targetIndex ?? 0) / 4],
};

/** Pure function of its batch, so sync and async variants return identical outputs. */
function output(batch: OnnxPolicyValueBatch): OnnxPolicyValueOutput {
  const policy = new Float32Array(batch.candidates);
  for (let n = 0; n < batch.candidates; n++) policy[n] = 1 + n + (batch.actions[n * batch.actionFeatures + 1] ?? 0);
  return { policy, value: new Float32Array([(batch.x[0] ?? 0) - (batch.x[1] ?? 0)]) };
}

function recorder(async: boolean) {
  const seen: string[] = [];
  let currentObservation = '';
  const tracking: NeuralFeatureEncoder = {
    encodeState: o => {
      currentObservation = o.battleId;
      return encoder.encodeState(o);
    },
    encodeAction: encoder.encodeAction,
  };
  const neural = async
    ? async (batch: OnnxPolicyValueBatch) => {
        seen.push(currentObservation);
        await Promise.resolve();
        return output(batch);
      }
    : (batch: OnnxPolicyValueBatch) => {
        seen.push(currentObservation);
        return output(batch);
      };
  return { seen, neural, encoder: tracking };
}

const START = { selfHp: 100, oppHp: 100, selfBench: 1 };
const ROOT = duelObservation(START, 'root');

async function run(mode: MctsNeuralMode | undefined, async: boolean, seed = 9, nodes = 24, maxDepth = 4) {
  const { adapter, worldOf } = duelAdapter(START);
  const rec = recorder(async);
  const policy = createMcts(seed, {
    backend: adapter,
    nodes,
    maxDepth,
    neural: rec.neural,
    neuralEncoder: rec.encoder,
    ...(mode ? { neuralMode: mode } : {}),
  });
  const result = policy.choose(ROOT, moves);
  const chosen = await result;
  return { policy, chosen, seen: rec.seen, worldOf, returnedPromise: result instanceof Promise };
}

describe('MctsOptions.neuralMode', () => {
  it('defaults to both and rejects unknown modes', () => {
    expect(createMcts(1, { backend: duelAdapter(START).adapter }).neuralMode).toBe('both');
    expect(() => createMcts(1, { neuralMode: 'neither' as MctsNeuralMode })).toThrow(/neuralMode/);
  });

  it('root-only calls the evaluator once at the root and values every leaf heuristically', async () => {
    const { policy, seen } = await run('root-only', false);
    expect(seen).toEqual(['root']);
    const c = policy.lastNeuralCoverage;
    expect(c.root).toEqual({ neural: 1, unsupported: 0, errors: 0, skipped: 0 });
    expect(c.leaf.neural).toBe(0);
    expect(c.leaf.skipped).toBeGreaterThan(0);
    expect(policy.lastSource).toBe('mcts');
  });

  it('leaf-only never encodes the root and uses neural leaves', async () => {
    const { policy, seen } = await run('leaf-only', false);
    expect(seen).not.toContain('root');
    const c = policy.lastNeuralCoverage;
    expect(c.root).toEqual({ neural: 0, unsupported: 0, errors: 0, skipped: 1 });
    expect(c.leaf.neural).toBe(seen.length);
    expect(c.leaf.neural).toBeGreaterThan(0);
  });

  it('both encodes the root plus every supported leaf', async () => {
    const { policy, seen } = await run(undefined, false);
    expect(seen[0]).toBe('root');
    const c = policy.lastNeuralCoverage;
    expect(c.root.neural).toBe(1);
    expect(seen.length).toBe(1 + c.leaf.neural);
  });

  for (const mode of ['root-only', 'leaf-only', 'both'] as const) {
    it(`${mode}: async evaluator reproduces the sync search exactly under a fixed budget`, async () => {
      const sync = await run(mode, false);
      const async = await run(mode, true);
      expect(sync.returnedPromise).toBe(false);
      expect(async.returnedPromise).toBe(true);
      expect(async.chosen.id).toBe(sync.chosen.id);
      expect(async.policy.lastVisits).toEqual(sync.policy.lastVisits);
      expect(async.policy.lastNeuralCoverage).toEqual(sync.policy.lastNeuralCoverage);
      expect(async.seen).toEqual(sync.seen);
      // Fixed budget: this backend never rejects a step, so every simulation completes.
      expect(sync.policy.lastSimulations).toBe(24);
      expect(Object.values(sync.policy.lastVisits).reduce((a, b) => a + b, 0)).toBe(24);
      // Every non-terminal leaf lands in exactly one leaf counter.
      const leaf = sync.policy.lastNeuralCoverage.leaf;
      expect(leaf.neural + leaf.unsupported + leaf.errors + leaf.skipped).toBeLessThanOrEqual(24);
    });

    it(`${mode}: is deterministic for a fixed seed`, async () => {
      const a = await run(mode, true, 31);
      const b = await run(mode, true, 31);
      expect(b.chosen.id).toBe(a.chosen.id);
      expect(b.policy.lastVisits).toEqual(a.policy.lastVisits);
      expect(b.seen).toEqual(a.seen);
    });
  }

  it('leaf-only isolates worlds: simulation k evaluates a state created in world k mod 2', async () => {
    // Depth 2 caps damage at 90, so no leaf is terminal or unsupported and
    // each simulation makes exactly one neural call, in simulation order.
    const { seen, worldOf, policy } = await run('leaf-only', true, 5, 16, 2);
    expect(policy.lastNeuralCoverage.leaf).toEqual({ neural: 16, unsupported: 0, errors: 0, skipped: 0 });
    expect(seen).toHaveLength(16);
    seen.forEach((label, k) => {
      const [world, id] = label.split(':').map(Number);
      expect(world).toBe(k % 2);
      expect(worldOf.get(id!)).toBe(k % 2);
    });
  });
});

describe('unsupported neural states use a counted heuristic fallback', () => {
  it('never sends a fainted-active (forced replacement) leaf to the evaluator', async () => {
    // Self at 30 HP: heavy hits KO the active, producing replacement leaves.
    const start = { selfHp: 30, oppHp: 100, selfBench: 1 };
    const { adapter } = duelAdapter(start);
    const observations: Observation[] = [];
    const neural = (batch: OnnxPolicyValueBatch) => output(batch);
    const policy = createMcts(3, {
      backend: adapter,
      nodes: 40,
      maxDepth: 3,
      neural,
      neuralEncoder: {
        encodeState: o => {
          observations.push(o);
          return encoder.encodeState(o);
        },
        encodeAction: encoder.encodeAction,
      },
    });
    await policy.choose(duelObservation(start, 'root'), moves);
    const c = policy.lastNeuralCoverage;
    expect(c.leaf.unsupported).toBeGreaterThan(0);
    expect(c.byRequestType.switch?.unsupported).toBe(c.leaf.unsupported);
    expect(c.byRequestType.move?.neural).toBe(c.root.neural + c.leaf.neural);
    expect(observations.every(o => o.self.active[0] && !o.self.active[0].fainted)).toBe(true);
    expect(policy.lastNeuralError).toBeNull();
  });

  it('counts an unsupported root and searches from heuristic priors', async () => {
    const start = { selfHp: 0, oppHp: 100, selfBench: 1 };
    const { adapter } = duelAdapter(start);
    let calls = 0;
    const second: LegalAction = { ...replace, id: 'switch:3', choice: 'switch 3', targetIndex: 3 };
    const policy = createMcts(4, {
      backend: { ...adapter, legalActions: s => (s.selfHp <= 0 ? [replace, second] : adapter.legalActions(s)) },
      nodes: 8,
      maxDepth: 1,
      neural: batch => {
        calls++;
        return output(batch);
      },
      neuralEncoder: encoder,
    });
    await policy.choose(duelObservation(start, 'root'), [replace, second]);
    expect(policy.lastNeuralCoverage.root).toEqual({ neural: 0, unsupported: 1, errors: 0, skipped: 0 });
    expect(policy.lastNeuralCoverage.byRequestType.switch?.unsupported).toBeGreaterThanOrEqual(1);
    expect(calls).toBe(policy.lastNeuralCoverage.leaf.neural);
  });

  it('honours an encoder supports() veto and counts it', async () => {
    const { adapter } = duelAdapter(START);
    let calls = 0;
    const policy = createMcts(6, {
      backend: adapter,
      nodes: 10,
      neural: batch => {
        calls++;
        return output(batch);
      },
      neuralEncoder: { ...encoder, supports: () => false },
    });
    await policy.choose(ROOT, moves);
    expect(calls).toBe(0);
    expect(policy.lastNeuralCoverage.root.unsupported).toBe(1);
    expect(policy.lastNeuralCoverage.leaf.unsupported).toBeGreaterThan(0);
    expect(policy.lastNeuralCoverage.leaf.neural).toBe(0);
  });

  it('counts neural errors separately from unsupported states', async () => {
    const { adapter } = duelAdapter(START);
    const policy = createMcts(8, {
      backend: adapter,
      nodes: 6,
      neural: async () => ({ policy: new Float32Array([Number.NaN]), value: new Float32Array([0]) }),
      neuralEncoder: encoder,
    });
    await policy.choose(ROOT, moves);
    expect(policy.lastNeuralCoverage.root.errors).toBe(1);
    expect(policy.lastNeuralCoverage.leaf.errors).toBeGreaterThan(0);
    expect(policy.lastNeuralCoverage.leaf.unsupported).toBe(0);
    expect(policy.lastNeuralError).not.toBeNull();
  });

  it('reports empty coverage without a neural evaluator', async () => {
    const policy = createMcts(2, { backend: duelAdapter(START).adapter, nodes: 6 });
    await policy.choose(ROOT, moves);
    const zero = { neural: 0, unsupported: 0, errors: 0, skipped: 0 };
    expect(policy.lastNeuralCoverage).toEqual({ root: zero, leaf: zero, byRequestType: {} });
  });
});

// ---------------------------------------------------------------------------
// Showdown branch reveals: only evidence visible in that sampled branch.
// ---------------------------------------------------------------------------

describe('Showdown MCTS branch reveal propagation', () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  const adapter = (): ShowdownMctsAdapter => new ShowdownMctsAdapter({ sampleOpponentTeams: () => fixedWorlds });
  const branch = (a: ShowdownMctsAdapter): ShowdownMctsState => a.createBranch(observation, actions, new Prng(7), 11);
  const opp = (a: ShowdownMctsAdapter, s: ShowdownMctsState, id: string): LegalAction => {
    const found = a.opponentActions(s).find(action => action.id === id);
    if (!found) throw new Error(`opponent action ${id} not legal: ${a.opponentActions(s).map(x => x.id).join(',')}`);
    return found;
  };
  const self = (a: ShowdownMctsAdapter, s: ShowdownMctsState, id: string): LegalAction => {
    const found = (s.isRoot ? actions : a.legalActions(s)).find(action => action.id === id);
    if (!found) throw new Error(`self action ${id} not legal`);
    return found;
  };
  const weavile = (o: Observation) => o.opponent.revealed.find(m => m.species === 'Weavile');

  it('propagates a move revealed in this branch only, without leaking unused sampled moves or items', () => {
    const a = adapter();
    const root = branch(a);
    const rootSnapshot = structuredClone(observation);
    const knocked = a.step(root, self(a, root, 'switch:2'), opp(a, root, 'move:2')); // Knock Off
    const shard = a.step(root, self(a, root, 'switch:2'), opp(a, root, 'move:4')); // Ice Shard

    const k = a.observation(knocked);
    expect(weavile(k)?.revealedMoves.sort()).toEqual(['icepunch', 'knockoff']);
    expect(weavile(k)?.revealedItem).toBeUndefined(); // Life Orb recoil is not an item reveal tag
    expect(weavile(k)?.revealedAbility).toBeUndefined();
    expect(k.opponent.revealed.map(m => m.species)).toEqual(['Weavile']); // Slowking never appeared
    const heatran = k.self.roster.find(m => m.species === 'Heatran');
    expect(heatran?.revealedItem).toBe('Leftovers');
    expect(heatran?.itemRemoved).toBe(true);

    const s = a.observation(shard);
    expect(weavile(s)?.revealedMoves.sort()).toEqual(['icepunch', 'iceshard']);
    expect(a.observation(root).opponent.revealed[0]?.revealedMoves).toEqual(['icepunch']);
    expect(observation).toEqual(rootSnapshot);
    expect(knocked.branchLines.some(line => line.startsWith('|t:|'))).toBe(false);
    // Exact-HP private halves of |split| pairs never enter branch evidence.
    expect(knocked.battle.log.some(line => line.startsWith('|split|'))).toBe(true);
    expect(knocked.branchLines.some(line => line.startsWith('|split|'))).toBe(false);
    const denominators = knocked.branchLines.flatMap(line => [...line.matchAll(/\|\d+\/(\d+)/g)].map(m => m[1]));
    expect(denominators.length).toBeGreaterThan(0);
    expect(denominators.every(d => d === '100')).toBe(true);
  });

  it('keeps reveals across a KO followed by a forced replacement', () => {
    const a = adapter();
    const root = branch(a);
    const ko = a.step(root, self(a, root, 'move:4'), opp(a, root, 'move:1')); // Roost into Ice Punch
    const koObs = a.observation(ko);
    expect(koObs.requestType).toBe('switch');
    expect(koObs.self.roster.find(m => m.species === 'Dragonite')?.fainted).toBe(true);
    expect(a.decisionKind(ko)).toBe('self');

    const replaced = a.step(ko, self(a, ko, 'switch:2'), { id: '', kind: 'pass', choice: '', label: '' });
    const after = a.observation(replaced);
    expect(after.self.active[0]?.species).toBe('Heatran');
    expect(weavile(after)?.revealedMoves).toEqual(['icepunch']);
    expect(after.self.roster.find(m => m.species === 'Dragonite')?.fainted).toBe(true);
    expect(replaced.branchLines.slice(0, ko.branchLines.length)).toEqual(ko.branchLines);
  });

  it('keeps an opponent revealed in this branch after it switches back out', () => {
    const a = adapter();
    const root = branch(a);
    const inSlowking = a.step(root, self(a, root, 'switch:2'), opp(a, root, 'switch:2'));
    const mid = a.observation(inSlowking);
    expect(mid.opponent.active[0]?.species).toBe('Slowking');
    const back = a.step(inSlowking, self(a, inSlowking, 'move:4'), opp(a, inSlowking, 'switch:2'));
    const o = a.observation(back);
    expect(o.opponent.active[0]?.species).toBe('Weavile');
    const slowking = o.opponent.revealed.find(m => m.species === 'Slowking');
    expect(slowking).toBeDefined();
    expect(slowking?.active).toBe(false);
    expect(slowking?.fainted).toBe(false);
    expect(slowking?.revealedMoves).toEqual([]);
    expect(slowking?.revealedItem).toBeUndefined();
    expect(slowking?.revealedAbility).toBeUndefined(); // Regenerator is silent
    expect(slowking?.boosts).toEqual({});
    // Sibling branch where Slowking never entered keeps it hidden.
    const sibling = a.step(root, self(a, root, 'switch:2'), opp(a, root, 'move:1'));
    expect(a.observation(sibling).opponent.revealed.some(m => m.species === 'Slowking')).toBe(false);
  });
});

it('keeps live-active pivot replacements out of the move-only neural model', async () => {
  const { adapter } = duelAdapter(START);
  const policy = createMcts(3, { backend: adapter, nodes: 8, neural: output, neuralEncoder: encoder });
  const pivot = { ...ROOT, requestType: 'switch' as const };
  await policy.choose(pivot, [replace, { ...replace, id: 'switch:3', choice: 'switch 3', targetIndex: 3 }]);
  expect(policy.lastNeuralCoverage.root.unsupported).toBe(1);
});

it('preserves Chilly Reception through the opponent pivot and replacement', () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  fixedWorlds[0]![1]!.moves[3] = 'Chilly Reception';
  const a = new ShowdownMctsAdapter({ sampleOpponentTeams: () => fixedWorlds });
  const root = a.createBranch(observation, actions, new Prng(7), 11);
  const mid = a.step(root, actions.find(x => x.id === 'switch:2')!,
    a.opponentActions(root).find(x => x.id === 'switch:2')!);
  const pivot = a.step(mid, a.legalActions(mid).find(x => x.id === 'move:4')!,
    a.opponentActions(mid).find(x => x.id === 'move:4')!);
  expect(a.decisionKind(pivot)).toBe('opponent');
  expect(a.observation(pivot).requestType).toBe('switch');
  const after = a.step(pivot, { id: '', kind: 'pass', choice: '', label: '' },
    a.opponentActions(pivot).find(x => x.id === 'switch:2')!);
  expect(a.observation(after).opponent.revealed.find(x => x.species === 'Slowking')?.revealedMoves)
    .toContain('chillyreception');
});

it('leaf-value-only ignores neural action priors at every depth', async () => {
  const runValue = async (reverse:boolean) => {
    const {adapter} = duelAdapter(START);
    const policy = createMcts(121, {backend:adapter,nodes:48,neuralMode:'leaf-value-only',
      neuralEncoder:encoder, neural: batch => {
        const result = output(batch);
        if (reverse) result.policy = Float32Array.from(result.policy).reverse();
        return result;
      }});
    await policy.choose(ROOT,moves);
    expect(policy.lastNeuralCoverage.root.neural).toBe(0);
    expect(policy.lastNeuralCoverage.leaf.neural).toBeGreaterThan(0);
    return policy.lastVisits;
  };
  expect(await runValue(true)).toEqual(await runValue(false));
});

it('withholds a disguised simulated opponent from the public feature encoder', () => {
  const {observation,actions,fixedWorlds} = buildWitnessScenario();
  fixedWorlds[0]!.splice(1,0,{...fixedWorlds[0]![1]!,species:'Zoroark',name:'Zoroark',ability:'Illusion',
    moves:['Dark Pulse','Flamethrower','Knock Off','U-turn']});
  const m=new ShowdownMctsAdapter({sampleOpponentTeams:()=>fixedWorlds});
  const root=m.createBranch(observation,actions,new Prng(7),11);
  const child=m.step(root,actions.find(x=>x.id==='switch:2')!,m.opponentActions(root).find(x=>x.id==='switch:2')!);
  expect(child.branchLines.some(l=>l.includes('|switch|p2a: Slowking|'))).toBe(true);
  expect(()=>m.observation(child)).toThrow(/Illusion/);
  expect(m.observation(root).opponent.active[0]?.species).toBe('Weavile');
  expect(Number.isFinite(m.evaluateState(child))).toBe(true);
});
