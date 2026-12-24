import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import { validateTeamFile, type Team } from '../src/engine/validate.js';
import type {
  BattleConfig,
  BattleResult,
  LegalAction,
  Observation,
  ObservedPokemon,
  Policy,
} from '../src/engine/types.js';
import { VALUE_FEATURE_NAMES } from '../src/data/value.js';
import { randomLegal } from '../src/policies/random-legal.js';
import {
  ACTION_DIM,
  ACTION_FEATURE_NAMES,
  encodeActionFeatures,
  encodeActions,
  encodeStateFeatures,
  neuralFeatureEncoder,
} from '../src/policies/neural-features.js';
import {
  NeuralPolicy,
  createMctsNeuralEvaluator,
  createTeacherMctsPolicy,
  loadOnnxPredictor,
  normalizeMaskedPolicy,
  packNeuralInputs,
  type NeuralPredictor,
} from '../src/policies/neural-policy.js';
import type { SimulationAdapter } from '../src/policies/mcts.js';
import {
  buildRolloutPlan,
  collectRolloutBattle,
  formatRolloutRows,
  generateRollouts,
  loadCreateMcts,
  parseRolloutRows,
  terminalValueFor,
  validateRolloutRow,
  visitsToDistribution,
  type ChampionSpec,
  type RolloutRow,
} from '../src/policies/neural-rollout.js';
import { main as rolloutMain, parseRolloutArgs, resolveChampions } from '../scripts/rollout.js';
import {
  NEURAL_EVAL_ARMS,
  buildNeuralEvalSchedule,
  parseNeuralEvalArgs,
  summarizeComparisons,
  summarizeLatencies,
  type NeuralEvalBattleRecord,
} from '../scripts/neural-eval.js';

const tempDirs: string[] = [];
function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'rollout-test-'));
  tempDirs.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const team = (path: string): Team => {
  const validation = validateTeamFile(path);
  if (!validation.legal) throw new Error(validation.problems.join('\n'));
  return validation.team;
};
const offense = () => team('data/teams/curated/offense.txt');
const balance = () => team('data/teams/curated/balance.txt');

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

function makeObservation(overrides: Partial<Observation> = {}): Observation {
  const tusk = mon('Great Tusk', {
    moves: ['headlongrush', 'closecombat', 'icespinner', 'rapidspin'],
    stats: { hp: 371, atk: 361, def: 298, spa: 127, spd: 143, spe: 300 },
  });
  const kingambit = mon('Kingambit', {
    active: false,
    hpPercent: 60,
    moves: ['kowtowcleave', 'suckerpunch', 'swordsdance', 'lowkick'],
    stats: { hp: 341, atk: 405, def: 277, spa: 140, spd: 206, spe: 199 },
  });
  const gholdengo = mon('Gholdengo', {
    hpPercent: 80,
    hpText: '80/100',
    revealedMoves: ['shadowball', 'makeitrain'],
  });
  return {
    battleId: 'rollout-test',
    turn: 3,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [tusk], bench: [kingambit], roster: [tusk, kingambit] },
    opponent: { active: [gholdengo], revealed: [gholdengo] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
    ...overrides,
  };
}

const moveAction = (index: number, moveId?: string, tera = false): LegalAction => ({
  id: `move:${index}${tera ? ':tera' : ''}`,
  kind: 'move',
  choice: `move ${index}${tera ? ' terastallize' : ''}`,
  label: moveId ?? `move${index}`,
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

/** Stand-in for the concurrent createMcts(seed) Policy with lastVisits. */
class FakeMcts implements Policy {
  readonly id = 'mcts';
  readonly version = 'test';
  lastVisits: Record<string, number> = {};
  constructor(private readonly rng: Prng) {}
  choose(_obs: Observation, legal: LegalAction[]): LegalAction {
    const chosen = legal.find(a => a.kind === 'move') ?? legal[0]!;
    this.lastVisits = {};
    legal.forEach((a, i) => {
      this.lastVisits[a.id] = a.id === chosen.id ? 3 : 1;
    });
    this.lastVisits['bogus:99'] = 99; // must be ignored (not legal)
    void this.rng;
    return chosen;
  }
}
const fakeMctsChampion: ChampionSpec = {
  label: 'mcts',
  create: (seed: number) => new FakeMcts(new Prng(seed)),
};
const randomChampion = (label: string): ChampionSpec => ({
  label,
  create: (seed: number) => randomLegal.create(seed),
});

describe('neural features', () => {
  it('state features are fixed-dim (VALUE_FEATURE_NAMES) and finite', () => {
    const x = encodeStateFeatures(makeObservation());
    expect(x).not.toBeNull();
    expect(x!.length).toBe(VALUE_FEATURE_NAMES.length);
    expect(x!.every(Number.isFinite)).toBe(true);
  });

  it('state features are null without a live opponent active', () => {
    expect(encodeStateFeatures(makeObservation({ opponent: { active: [], revealed: [] } }))).toBeNull();
    const fainted = mon('Gholdengo', { fainted: true, hpPercent: 0 });
    expect(
      encodeStateFeatures(makeObservation({ opponent: { active: [fainted], revealed: [fainted] } })),
    ).toBeNull();
  });

  it('action features are fixed-dim A for every kind', () => {
    expect(ACTION_FEATURE_NAMES.length).toBe(ACTION_DIM);
    const obs = makeObservation();
    for (const action of [moveAction(1, 'headlongrush'), moveAction(2, 'closecombat', true), switchAction(2)]) {
      const row = encodeActionFeatures(obs, action);
      expect(row.length).toBe(ACTION_DIM);
      expect(row.every(Number.isFinite)).toBe(true);
    }
    const move = encodeActionFeatures(obs, moveAction(1, 'headlongrush'));
    const idx = (n: string) => ACTION_FEATURE_NAMES.indexOf(n);
    expect(move[idx('kind_move')]).toBe(1);
    expect(move[idx('move_slot_scaled')]).toBeCloseTo(0.25);
    expect(move[idx('switch_slot_scaled')]).toBe(0);
    const tera = encodeActionFeatures(obs, moveAction(1, 'headlongrush', true));
    expect(tera[idx('is_tera')]).toBe(1);
    const sw = encodeActionFeatures(obs, switchAction(2));
    expect(sw[idx('kind_switch')]).toBe(1);
    expect(sw[idx('switch_slot_scaled')]).toBeCloseTo(2 / 6);
    expect(sw[idx('target_hp_frac')]).toBeCloseTo(0.6); // Kingambit bench HP
  });

  it('neuralFeatureEncoder adapter always returns fixed dims', () => {
    const obs = makeObservation();
    expect(neuralFeatureEncoder.encodeState(obs).length).toBe(VALUE_FEATURE_NAMES.length);
    expect(neuralFeatureEncoder.encodeAction(obs, moveAction(1, 'headlongrush')).length).toBe(ACTION_DIM);
    const noOpp = makeObservation({ opponent: { active: [], revealed: [] } });
    expect(neuralFeatureEncoder.encodeState(noOpp)).toEqual(new Array(VALUE_FEATURE_NAMES.length).fill(0));
  });

  it('encodeActions preserves legal order and count', () => {
    const obs = makeObservation();
    const legal = [switchAction(2), moveAction(1, 'headlongrush')];
    const rows = encodeActions(obs, legal);
    expect(rows.length).toBe(2);
    expect(rows[0]![ACTION_FEATURE_NAMES.indexOf('kind_switch')]).toBe(1);
    expect(rows[1]![ACTION_FEATURE_NAMES.indexOf('kind_move')]).toBe(1);
  });
});

describe('visits + row validation', () => {
  const legal = [moveAction(1), moveAction(2), switchAction(2)];

  it('normalizes visits over legal ids only and ignores bogus ids', () => {
    const { visits, source } = visitsToDistribution(
      { 'move:1': 2, 'move:2': 1, 'switch:2': 1, bogus: 99 },
      legal,
      legal[0]!,
    );
    expect(source).toBe('mcts');
    expect(visits).toEqual([0.5, 0.25, 0.25]);
  });

  it('falls back to one-hot chosen when visits are missing or zero', () => {
    const emptyRecords: Array<Record<string, number> | undefined> = [undefined, {}, { 'move:1': 0, 'move:2': 0 }];
    for (const rec of emptyRecords) {
      const { visits, source } = visitsToDistribution(rec, legal, legal[1]!);
      expect(source).toBe('onehot');
      expect(visits).toEqual([0, 1, 0]);
    }
    expect(visitsToDistribution({ 'move:1': -5, 'move:2': Number.NaN }, legal, legal[0]!).source).toBe('onehot');
  });

  it('terminal values are win 1 / loss 0 / tie 0.5 / none null', () => {
    expect(terminalValueFor('p1', 'p1')).toBe(1);
    expect(terminalValueFor('p1', 'p2')).toBe(0);
    expect(terminalValueFor('p2', 'tie')).toBe(0.5);
    expect(terminalValueFor('p1', null)).toBeNull();
  });

  it('validateRolloutRow enforces fixed dims, visits sum and value range', () => {
    const good: RolloutRow = {
      x: new Array(VALUE_FEATURE_NAMES.length).fill(0),
      actions: [new Array(ACTION_DIM).fill(0), new Array(ACTION_DIM).fill(1)],
      visits: [0.25, 0.75],
      value: 0.5,
      battle: 'b1',
    };
    expect(validateRolloutRow(good).battle).toBe('b1');
    expect(() => validateRolloutRow({ ...good, x: [1, 2] })).toThrow(/x/);
    expect(() => validateRolloutRow({ ...good, actions: [[1, 2]] })).toThrow(/actions/);
    expect(() => validateRolloutRow({ ...good, visits: [0.2, 0.2] })).toThrow(/visits/);
    expect(() => validateRolloutRow({ ...good, value: 1.5 })).toThrow(/value/);
    expect(() => validateRolloutRow({ ...good, battle: '' })).toThrow(/battle/);
    expect(parseRolloutRows(formatRolloutRows([good]))).toEqual([good]);
  });
});

describe('NeuralPolicy (fake predictor, no ONNX file)', () => {
  const legal = [moveAction(1, 'headlongrush'), moveAction(2, 'closecombat'), switchAction(2)];

  it('packs contract tensor shapes [1,F] [1,N,A] [1,N]', () => {
    const obs = makeObservation();
    const packed = packNeuralInputs(encodeStateFeatures(obs)!, encodeActions(obs, legal));
    expect(packed.xDims).toEqual([1, VALUE_FEATURE_NAMES.length]);
    expect(packed.actionsDims).toEqual([1, legal.length, ACTION_DIM]);
    expect(packed.maskDims).toEqual([1, legal.length]);
    expect(Array.from(packed.maskData)).toEqual([1, 1, 1]);
    expect(packed.xData.length).toBe(VALUE_FEATURE_NAMES.length);
    expect(packed.actionsData.length).toBe(legal.length * ACTION_DIM);
  });

  it('argmaxes masked policy probabilities and records lastValue', async () => {
    let seen: { xLen: number; n: number; a: number; mask: number[] } | null = null;
    const predictor: NeuralPredictor = async input => {
      seen = { xLen: input.x.length, n: input.actions.length, a: input.actions[0]!.length, mask: input.mask };
      return { policy: [0.1, 0.7, 0.2], value: 0.42 };
    };
    const policy = new NeuralPolicy(predictor, new Prng(5));
    const chosen = await policy.choose(makeObservation(), legal);
    expect(chosen.id).toBe('move:2');
    expect(policy.lastValue).toBeCloseTo(0.42);
    expect(seen).toEqual({ xLen: VALUE_FEATURE_NAMES.length, n: 3, a: ACTION_DIM, mask: [1, 1, 1] });
  });

  it('masking zeroes illegal entries before renormalizing', () => {
    expect(normalizeMaskedPolicy([0.5, 0.5, 9], [1, 1, 0])).toEqual([0.5, 0.5, 0]);
    expect(() => normalizeMaskedPolicy([0, 0], [1, 1])).toThrow();
    expect(() => normalizeMaskedPolicy([Number.NaN, 1], [1, 1])).not.toThrow(); // NaN treated as 0
  });

  it('falls back to the injected fallback policy on predictor failure', async () => {
    const fallback: Policy = {
      id: 'fb',
      version: '1',
      choose: (_o, actions) => actions[actions.length - 1]!,
    };
    const policy = new NeuralPolicy(
      async () => {
        throw new Error('onnx exploded');
      },
      new Prng(5),
      { fallback },
    );
    expect((await policy.choose(makeObservation(), legal)).id).toBe('switch:2');
  });

  it('falls back on invalid (all-zero) policy output', async () => {
    const policy = new NeuralPolicy(async () => ({ policy: [0, 0, 0], value: 0.5 }), new Prng(5));
    const chosen = await policy.choose(makeObservation(), legal);
    expect(legal.some(a => a.id === chosen.id)).toBe(true);
  });

  it('createMctsNeuralEvaluator maps batches and probability value to [-1,1]', async () => {
    const F = VALUE_FEATURE_NAMES.length;
    const evaluator = createMctsNeuralEvaluator(async input => ({
      policy: input.actions.map((_, i) => (i === 0 ? 0.75 : 0.25)),
      value: 0.75,
    }));
    const out = await evaluator({
      x: new Float32Array(2 * F),
      actions: new Float32Array(2 * 2 * ACTION_DIM),
      mask: new Float32Array([1, 1, 1, 0]),
      batch: 2,
      features: F,
      candidates: 2,
      actionFeatures: ACTION_DIM,
    });
    expect(Array.from(out.policy)).toEqual([0.75, 0.25, 1, 0]);
    expect(Array.from(out.value)).toEqual([0.5, 0.5]); // 2*0.75-1
  });

  it('loadOnnxPredictor rejects a missing model file clearly', async () => {
    await expect(loadOnnxPredictor('/nonexistent/model.onnx')).rejects.toThrow(/model|ONNX|ENOENT/i);
  });
});

describe('rollout collection against the pinned simulator', () => {
  function config(p1: Policy, p2: Policy, id = 'rollout-collect'): BattleConfig {
    return {
      id,
      format: 'gen9ou',
      seed: [1, 2, 3, 4],
      p1: { name: 'Alpha', team: offense(), policy: p1 },
      p2: { name: 'Bravo', team: balance(), policy: p2 },
    };
  }

  it('emits valid rows with terminal values from both seats', async () => {
    const { rows, result, stats } = await collectRolloutBattle(
      config(new FakeMcts(new Prng(11)), randomLegal.create(22)),
    );
    expect(result.winner).not.toBeNull();
    expect(rows.length).toBeGreaterThan(0);
    for (const row of rows) {
      expect(validateRolloutRow(row)).toEqual(row);
      expect(row.battle).toBe('rollout-collect');
      // Row carries no player field: value must be one seat's terminal value.
      expect([0, 0.5, 1]).toContain(row.value);
    }
    const distinct = new Set(rows.map(r => r.value));
    if (result.winner === 'p1' || result.winner === 'p2') {
      expect(distinct).toEqual(new Set([0, 1])); // both seats recorded, complementary values
    } else {
      expect(distinct).toEqual(new Set([0.5]));
    }
    // Rows come only from move decisions; every row is aligned legal-only.
    expect(stats.p1.recorded).toBeGreaterThan(0);
    expect(stats.p1.visitsSourceMcts).toBe(stats.p1.recorded);
    expect(stats.p2.visitsSourceOnehot).toBe(stats.p2.recorded);
    expect(new Set(rows.map(r => r.source))).toEqual(new Set(["mcts", "onehot"]));
    expect(stats.p1.recorded + stats.p2.recorded).toBe(rows.length);
  });

  it('plan building is seeded, stable, rotates teams and swaps sides', () => {
    const teams = [
      { label: 'offense', team: offense() },
      { label: 'balance', team: balance() },
    ];
    const opts = {
      battles: 4,
      seed: 7,
      teams,
      champions: [randomChampion('a'), randomChampion('b')],
    };
    const p1 = buildRolloutPlan(opts);
    const p2 = buildRolloutPlan(opts);
    const summarize = (plan: ReturnType<typeof buildRolloutPlan>) =>
      plan.map(b => [b.id, b.p1.champion.label, b.p2.champion.label, b.p1.teamLabel, b.p2.teamLabel, b.seed]);
    expect(summarize(p1)).toEqual(summarize(p2));
    expect(p1.map(b => b.id)).toEqual(['rollout-7-0', 'rollout-7-1', 'rollout-7-2', 'rollout-7-3']);
    expect(p1[1]!.p1.teamLabel).toBe(p1[0]!.p2.teamLabel); // odd battle swaps sides
  });

  it('generateRollouts is deterministic and mixes champions per battle', async () => {
    const teams = [{ label: 'offense', team: offense() }, { label: 'balance', team: balance() }];
    const run = () =>
      generateRollouts(
        buildRolloutPlan({ battles: 2, seed: 99, teams, champions: [fakeMctsChampion, randomChampion('rand')] }),
      );
    const first = await run();
    const second = await run();
    expect(first.failures).toEqual([]);
    expect(first.battles).toHaveLength(2);
    expect(first.rows.length).toBeGreaterThan(0);
    expect(first.rows).toEqual(second.rows);
    expect(first.battles.reduce((s, b) => s + b.rows, 0)).toBe(first.rows.length);
    for (const row of first.rows) validateRolloutRow(row);
  });

  it('a failing battle is reported separately and emits no rows for it', async () => {
    const boom: ChampionSpec = {
      label: 'boom',
      create: () => {
        throw new Error('boom policy');
      },
    };
    const teams = [{ label: 'offense', team: offense() }];
    // Force: battle 0 gets boom on p1 via a hand-built plan.
    const plan = buildRolloutPlan({ battles: 2, seed: 5, teams, champions: [randomChampion('rand')] });
    plan[0] = { ...plan[0]!, p1: { ...plan[0]!.p1, champion: boom } };
    const { rows, battles, failures } = await generateRollouts(plan);
    expect(failures).toHaveLength(1);
    expect(failures[0]!.battle).toBe(plan[0]!.id);
    expect(battles).toHaveLength(1);
    expect(rows.every(r => r.battle === plan[1]!.id)).toBe(true);
    expect(rows.length).toBeGreaterThan(0);
  });

  it('battles with no winner discard their rows instead of fabricating values', async () => {
    const teams = [{ label: 'offense', team: offense() }];
    const plan = buildRolloutPlan({ battles: 1, seed: 5, teams, champions: [fakeMctsChampion] });
    const fakeRun = async (cfg: BattleConfig): Promise<BattleResult> => {
      const obs = makeObservation({ battleId: cfg.id });
      await cfg.p1.policy.choose(obs, [moveAction(1, 'headlongrush')]);
      return {
        id: cfg.id,
        format: cfg.format,
        seed: cfg.seed,
        winner: null,
        turns: 1,
        choices: { p1: [], p2: [] },
        rejected: { p1: [], p2: [] },
        waits: { p1: 0, p2: 0 },
        log: [],
      };
    };
    const { rows, failures, discardedBattles } = await generateRollouts(plan, { runBattleFn: fakeRun });
    expect(rows).toEqual([]);
    expect(failures).toEqual([]);
    expect(discardedBattles).toBe(1);
  });
});

describe('loadCreateMcts (concurrent 8B.3 module)', () => {
  it('resolves to createMcts once src/policies/mcts.ts has landed', async () => {
    if (existsSync('src/policies/mcts.ts')) {
      const createMcts = await loadCreateMcts();
      expect(typeof createMcts).toBe('function');
      expect(createMcts(1).id).toBe('mcts');
    } else {
      await expect(loadCreateMcts()).rejects.toThrow(/not available yet/);
    }
  });
});

describe('scripts/rollout CLI', () => {
  it('parses args, defaults and champion specs', () => {
    const cfg = parseRolloutArgs([
      '--battles', '2', '--seed', '3', '--out', 'x.jsonl',
      '--champions', 'simulator-search,mcts,neural:/m.onnx', '--teams', 'offense,balance',
    ]);
    expect(cfg.battles).toBe(2);
    expect(cfg.seed).toBe(3);
    expect(cfg.out).toBe('x.jsonl');
    expect(cfg.champions).toEqual([
      { kind: 'fixed', policyId: 'simulator-search' },
      { kind: 'mcts' },
      { kind: 'neural', modelPath: '/m.onnx' },
    ]);
    expect(cfg.teams).toEqual(['offense', 'balance']);
    expect(() => parseRolloutArgs(['--battles', '0'])).toThrow(/battles/);
    expect(() => parseRolloutArgs(['--nope'])).toThrow(/--nope/);
    expect(() => parseRolloutArgs(['--champions', 'neural:'])).toThrow(/neural/);
  });

  it('main writes JSONL rows + manifest for a 1-battle smoke run', async () => {
    const out = join(tempDir(), 'rows.jsonl');
    const code = await rolloutMain([
      '--battles', '1', '--seed', '123', '--out', out,
      '--champions', 'random-legal', '--teams', 'offense,balance',
    ]);
    expect(code).toBe(0);
    expect(existsSync(out)).toBe(true);
    expect(existsSync(`${out}.manifest.json`)).toBe(true);
    const rows = parseRolloutRows(readFileSync(out, 'utf8'));
    expect(rows.length).toBeGreaterThan(0);
    for (const row of rows) validateRolloutRow(row);
    const manifest = JSON.parse(readFileSync(`${out}.manifest.json`, 'utf8')) as { battles: unknown[]; rows: number };
    expect(manifest.rows).toBe(rows.length);
    expect(manifest.battles).toHaveLength(1);
  });
});

describe('--teacher MCTS wiring (8C.1 ONNX priors into rollout MCTS)', () => {
  const legal = [moveAction(1, 'headlongrush'), moveAction(2, 'closecombat'), switchAction(2)];

  /** Minimal deterministic backend: MCTS plumbing only, observation from the shared fixture. */
  function teacherBackend(): SimulationAdapter<{ depth: number }> {
    return {
      createBranch: () => ({ depth: 0 }),
      legalActions: () => legal,
      opponentActions: () => legal,
      step: state => ({ depth: state.depth + 1 }),
      observation: () => makeObservation(),
      terminalValue: () => null,
    };
  }

  it('packs a caller-supplied mask instead of always sending all-ones', () => {
    const obs = makeObservation();
    const packed = packNeuralInputs(encodeStateFeatures(obs)!, encodeActions(obs, legal), [1, 0, 1]);
    expect(Array.from(packed.maskData)).toEqual([1, 0, 1]);
    expect(() => packNeuralInputs(encodeStateFeatures(obs)!, encodeActions(obs, legal), [1, 0])).toThrow(/mask/);
  });

  it('createTeacherMctsPolicy feeds neuralFeatureEncoder dims (46/14) to the predictor', async () => {
    const seen: NeuralPredictorParameters[] = [];
    const predictor: NeuralPredictor = async input => {
      seen.push({ xLen: input.x.length, aLen: input.actions[0]?.length ?? 0, n: input.actions.length, mask: [...input.mask] });
      return { policy: input.actions.map((_, i) => (i === 0 ? 0.6 : 0.2)), value: 0.6 };
    };
    const policy = createTeacherMctsPolicy(7, predictor, { backend: teacherBackend(), nodes: 6 });
    const chosen = await policy.choose(makeObservation(), legal);
    expect(legal.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastNeuralError).toBeNull();
    expect(policy.lastSource).toBe('mcts');
    expect(seen.length).toBeGreaterThan(0);
    for (const s of seen) {
      expect(s.xLen).toBe(VALUE_FEATURE_NAMES.length);
      expect(s.aLen).toBe(ACTION_DIM);
      expect(s.n).toBe(legal.length);
      expect(s.mask).toEqual([1, 1, 1]);
    }
    const again = createTeacherMctsPolicy(7, predictor, { backend: teacherBackend(), nodes: 6 });
    const chosenAgain = await again.choose(makeObservation(), legal);
    expect(chosenAgain.id).toBe(chosen.id);
    expect(again.lastVisits).toEqual(policy.lastVisits);
  });

  it('loadCreateMcts forwards MCTS options (interface fix: seed-only signature dropped them)', async () => {
    const createMcts = await loadCreateMcts();
    const policy = createMcts(3, { nodes: 2, maxDepth: 1 });
    expect(policy.id).toBe('mcts');
    expect((policy as { nodes?: number }).nodes).toBe(2);
    expect((policy as { maxDepth?: number }).maxDepth).toBe(1);
  });

  it('parses --teacher and refuses a teacher with no mcts champion', () => {
    const cfg = parseRolloutArgs(['--champions', 'mcts', '--teacher', '/models/teacher.onnx']);
    expect(cfg.teacher).toBe('/models/teacher.onnx');
    expect(parseRolloutArgs([]).teacher).toBeNull();
    expect(() => parseRolloutArgs(['--champions', 'simulator-search', '--teacher', '/m.onnx'])).toThrow(/teacher/i);
    expect(() => parseRolloutArgs(['--teacher', '/m.onnx', '--champions', 'random-legal'])).toThrow(/teacher/i);
    expect(() => parseRolloutArgs(['--teacher'])).toThrow(/--teacher/);
  });

  it('resolveChampions labels teacher MCTS and loads the predictor once via loadPredictor seam', async () => {
    const loads: string[] = [];
    let calls = 0;
    const fakePredictor: NeuralPredictor = async input => {
      calls++;
      return { policy: input.actions.map(() => 1 / input.actions.length), value: 0.5 };
    };
    const champions = await resolveChampions([{ kind: 'mcts' }, { kind: 'mcts' }], {
      teacher: '/fake/teacher.onnx',
      loadPredictor: async (path: string) => {
        loads.push(path);
        return fakePredictor;
      },
    });
    expect(loads).toEqual(['/fake/teacher.onnx']);
    expect(champions.map(c => c.label)).toEqual(['mcts-teacher:/fake/teacher.onnx', 'mcts-teacher:/fake/teacher.onnx']);
    await champions[0]!.create(1).choose(makeObservation(), legal);
    expect(calls).toBeGreaterThan(0);
  });

  it('teacher-guided MCTS generates valid rollout rows on the pinned simulator (fake predictor)', { timeout: 20000 }, async () => {
    let calls = 0;
    const fakePredictor: NeuralPredictor = async input => {
      calls++;
      return { policy: input.actions.map(() => 1 / input.actions.length), value: 0.5 };
    };
    const champion: ChampionSpec = {
      label: 'mcts-teacher:fake',
      create: seed => createTeacherMctsPolicy(seed, fakePredictor, { nodes: 4 }),
    };
    const teams = [{ label: 'offense', team: offense() }, { label: 'balance', team: balance() }];
    const { rows, battles, failures } = await generateRollouts(
      buildRolloutPlan({ battles: 1, seed: 31, teams, champions: [champion] }),
    );
    expect(failures).toEqual([]);
    expect(battles).toHaveLength(1);
    expect(rows.length).toBeGreaterThan(0);
    for (const row of rows) validateRolloutRow(row);
    expect(calls).toBeGreaterThan(0);
  });

  it('main with --teacher <missing onnx> fails before scheduling battles', async () => {
    const out = join(tempDir(), 'teacher-rows.jsonl');
    await expect(
      rolloutMain([
        '--battles', '1', '--seed', '9', '--out', out,
        '--champions', 'mcts', '--teacher', '/nonexistent/teacher.onnx',
      ]),
    ).rejects.toThrow(/ONNX|model|ENOENT/i);
    expect(existsSync(out)).toBe(false);
  });
});

interface NeuralPredictorParameters {
  xLen: number;
  aLen: number;
  n: number;
  mask: number[];
}

describe('scripts/neural-eval schedule + statistics', () => {
  it('parses args: teacher required, 2 pairs / 5000ms defaults, validated numbers', () => {
    const cfg = parseNeuralEvalArgs(['--teacher', '/m.onnx']);
    expect(cfg.teacher).toBe('/m.onnx');
    expect(cfg.pairs).toBe(2);
    expect(cfg.deadlineMs).toBe(5000);
    expect(Number.isInteger(cfg.seed)).toBe(true);
    expect(() => parseNeuralEvalArgs([])).toThrow(/teacher/i);
    expect(() => parseNeuralEvalArgs(['--teacher', '/m.onnx', '--pairs', '0'])).toThrow(/pairs/);
    expect(() => parseNeuralEvalArgs(['--teacher', '/m.onnx', '--pairs', '1.5'])).toThrow(/pairs/);
    expect(() => parseNeuralEvalArgs(['--teacher', '/m.onnx', '--deadline-ms', '-1'])).toThrow(/deadline/);
    expect(() => parseNeuralEvalArgs(['--teacher', '/m.onnx', '--nope'])).toThrow(/--nope/);
  });

  it('schedule is seeded, deterministic, paired across arms, and side-swapped per pair', () => {
    expect(NEURAL_EVAL_ARMS).toEqual(['teacher-mcts', 'raw-mcts', 'simulator-search']);
    const a = buildNeuralEvalSchedule({ seed: 1234, pairs: 2 });
    const b = buildNeuralEvalSchedule({ seed: 1234, pairs: 2 });
    expect(a).toEqual(b);
    // 2 pilot teams x 2 opponent teams = 4 cells; 2 pairs x 2 orientations = 4 slots per cell.
    expect(a).toHaveLength(16);
    const slotsForPair = a.filter(s => s.cellId === a[0]!.cellId && s.pairIndex === 0);
    expect(slotsForPair.map(s => s.pilotSide)).toEqual(['p1', 'p2']);
    expect(slotsForPair[0]!.simSeed).not.toEqual(slotsForPair[1]!.simSeed);
    // Fresh seed changes the schedule seeds but not the shape.
    const c = buildNeuralEvalSchedule({ seed: 99, pairs: 2 });
    expect(c[0]!.simSeed).not.toEqual(a[0]!.simSeed);
    expect(c.map(s => s.slotId)).toEqual(a.map(s => s.slotId));
  });

  it('summarizeComparisons pools paired diffs with 95% CI and excludes incomplete pairs', () => {
    const rec = (
      arm: string,
      cellId: string,
      pairIndex: number,
      s0: number | null,
      s1: number | null,
    ): NeuralEvalBattleRecord[] =>
      ([0, 1] as const).map(orientation => ({
        battleId: `${arm}-${cellId}-p${pairIndex}-o${orientation}`,
        arm,
        cellId,
        pairIndex,
        orientation,
        pilotSide: orientation === 0 ? 'p1' : 'p2',
        status: s0 !== null && s1 !== null ? ('completed' as const) : ('failed' as const),
        pilotScore: orientation === 0 ? s0 : s1,
        turns: 10,
      }));
    const records: NeuralEvalBattleRecord[] = [
      // pair 0: teacher sweeps, raw splits, sim-search splits
      ...rec('teacher-mcts', 'cellA', 0, 1, 1),
      ...rec('raw-mcts', 'cellA', 0, 1, 0),
      ...rec('simulator-search', 'cellA', 0, 0.5, 0.5),
      // pair 1: teacher splits, raw loses, sim-search wins
      ...rec('teacher-mcts', 'cellA', 1, 1, 0),
      ...rec('raw-mcts', 'cellA', 1, 0, 0),
      ...rec('simulator-search', 'cellA', 1, 1, 1),
      // pair 2: teacher incomplete (failure) -> excluded from every comparison
      ...rec('teacher-mcts', 'cellA', 2, 1, null),
      ...rec('raw-mcts', 'cellA', 2, 1, 1),
      ...rec('simulator-search', 'cellA', 2, 0, 0),
    ];
    const summary = summarizeComparisons(records);
    expect(summary.incompletePairs).toEqual([{ key: 'cellA#p2', arm: 'teacher-mcts' }]);
    const vsRaw = summary.comparisons['teacher-mcts-vs-raw-mcts'];
    expect(vsRaw.n).toBe(2);
    expect(vsRaw.diffs).toEqual([0.5, 0.5]); // (1-0.5, 0.5-0)
    expect(vsRaw.mean).toBeCloseTo(0.5);
    expect(vsRaw.lower).toBeCloseTo(0.5); // zero variance -> degenerate interval at the mean
    expect(vsRaw.promoted).toBe(true);
    const vsSim = summary.comparisons['teacher-mcts-vs-simulator-search'];
    expect(vsSim.n).toBe(2);
    expect(vsSim.diffs).toEqual([0.5, -0.5]);
    expect(vsSim.mean).toBeCloseTo(0);
    expect(vsSim.promoted).toBe(false);
  });

  it('summarizeComparisons reports an empty comparison instead of throwing on no complete pairs', () => {
    const summary = summarizeComparisons([]);
    expect(summary.comparisons['teacher-mcts-vs-raw-mcts']).toMatchObject({ n: 0, mean: null, lower: null, upper: null, promoted: false });
    expect(summary.incompletePairs).toEqual([]);
  });

  it('summarizeLatencies separates deadlines/fallbacks from latency quantiles', () => {
    const mk = (latencyMs: number, extra: Partial<{ deadlineMissed: boolean; fallbackUsed: boolean }> = {}) => ({
      latencyMs,
      timedOut: extra.deadlineMissed ?? false,
      deadlineMissed: extra.deadlineMissed ?? false,
      reason: extra.deadlineMissed ? ('deadline' as const) : null,
      fallbackUsed: extra.fallbackUsed ?? false,
      source: 'heuristic' as const,
      httpAttempts: 0,
      actionId: 'move:1',
    });
    const s = summarizeLatencies([mk(10), mk(20), mk(30), mk(40, { deadlineMissed: true }), mk(50, { fallbackUsed: true })]);
    expect(s).toMatchObject({ decisions: 5, misses: 1, fallbacks: 1, maxMs: 50 });
    expect(s.medianMs).toBe(30);
    expect(s.p95Ms).toBeGreaterThanOrEqual(40);
    expect(summarizeLatencies([])).toMatchObject({ decisions: 0, misses: 0, fallbacks: 0, medianMs: null, p95Ms: null, maxMs: null });
  });
});
