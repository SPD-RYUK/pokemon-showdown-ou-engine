import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Prng } from '../src/engine/prng.js';
import type { Observation } from '../src/engine/types.js';
import { SimulatorSearchPolicy, type SearchBattle } from '../src/policies/search.js';
import {
  ValueSearchPolicy,
  createValueLeafScorer,
  extractSharedValueFeatures,
  type ValueFeatureExtractor,
} from '../src/policies/value-search.js';
import { VALUE_FEATURE_NAMES, extractValueRows } from '../src/data/value.js';
import type { ObservedPokemon } from '../src/engine/types.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';
import {
  VALUE_BATTLES_SEED,
  VALUE_DEADLINE_MS,
  VALUE_PAIRS_PER_CELL,
  assertCompatibleValueRunConfig,
  buildValueBattlePlan,
  freezeValueRunConfig,
  parseValueBattlesArgs,
  summarizeValueTelemetry,
  type ValueTelemetryRecord,
} from '../scripts/value-battles.js';
import type { TeamRef } from '../src/schedule/manifest.js';

const tempDirs: string[] = [];
function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'value-search-test-'));
  tempDirs.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

type Worlds = ReturnType<typeof buildWitnessScenario>['fixedWorlds'];

/** Synthetic extractor: exact arrays are captured so tests can prove pass-through. */
function hpExtractor(seen: Observation[]): ValueFeatureExtractor {
  return (observation: Observation) => {
    seen.push(structuredClone(observation));
    const selfHp = observation.self.roster.reduce((sum, mon) => sum + mon.hpPercent, 0) / 600;
    const oppHp = observation.opponent.revealed.reduce((sum, mon) => sum + mon.hpPercent, 0) / 600;
    const selfFainted = observation.self.active[0]?.fainted ? 1 : 0;
    return [selfFainted, selfHp, oppHp];
  };
}

describe('leaf scorer hook (default logic intact)', () => {
  it('without a scorer the positional leaf scores and choice are unchanged', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const policy = new SimulatorSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
    });
    const trace = policy.explain(observation, actions);
    expect(trace.chosen.id).toBe('switch:2');
    expect(trace.source).toBe('simulator-search');
    expect(trace.branches.every(branch => branch.leafScore === undefined)).toBe(true);
    expect(trace.actions.some(row => row.score !== null && Math.abs(row.score) > 1)).toBe(true);
  });

  it('an injected leaf scorer replaces branch scores and the aggregated choice', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const policy = new SimulatorSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      leafScorer: (_battle, context) => (context.action.id === 'move:1' ? 0.2 : 0.8),
    });
    const trace = policy.explain(observation, actions);
    expect(trace.actions.find(row => row.action.id === 'move:1')!.score).toBeCloseTo(0.2);
    expect(trace.branches.filter(b => b.actionId === 'move:1' && b.valid).every(b => b.leafScore === 0.2)).toBe(true);
    expect(trace.chosen.id).not.toBe('switch:2');
  });

  it('a throwing scorer invalidates its branches instead of crediting them', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const policy = new SimulatorSearchPolicy(new Prng(1), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      leafScorer: () => {
        throw new Error('synthetic scorer failure');
      },
    });
    const trace = policy.explain(observation, actions);
    expect(trace.source).toBe('fallback');
    expect(trace.branches.every(b => !b.valid && (b.error ?? '').includes('leaf scorer'))).toBe(true);
  });
});

describe('value-search policy (synthetic model)', () => {
  it('a constant synthetic predictor ties every leaf and the positional tie-break decides', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const policy = new ValueSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      extractFeatures: hpExtractor([]),
      predict: () => 0.5,
    });
    const trace = policy.explain(observation, actions);
    // Default simulator search switches here; with every leaf at 0.5 the
    // inherited positional tie-break (Outrage) must decide instead.
    expect(trace.chosen.id).toBe('move:1');
    expect(trace.source).toBe('value-search');
    expect(policy.lastSource).toBe('value-search');
    expect(trace.actions.every(row => row.score === 0.5)).toBe(true);
  });

  it('passes the exact shared extractor output to the predictor untouched', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const sentinel = [0.25, 0.75];
    const extractor = vi.fn((_observation: Observation) => sentinel);
    const predict = vi.fn((_features: readonly number[]) => 0.75);
    const policy = new ValueSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      extractFeatures: extractor,
      predict,
    });
    policy.choose(observation, actions);
    expect(extractor).toHaveBeenCalled();
    expect(predict).toHaveBeenCalled();
    for (const call of predict.mock.calls) {
      expect(call[0]).toBe(sentinel);
    }
  });

  it('reconstructs a public leaf observation: no sampled opponent stats, items, moves or bench leak', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const seen: Observation[] = [];
    const policy = new ValueSearchPolicy(new Prng(20261211), {
      samples: 1,
      // Even a bench-heavy sampled world (Slowking) must not enter the leaf.
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      extractFeatures: hpExtractor(seen),
      predict: () => 0.5,
    });
    policy.choose(observation, actions);
    expect(seen.length).toBeGreaterThan(0);
    for (const leaf of seen) {
      expect(leaf.player).toBe(observation.player);
      expect(leaf.opponent.active).toHaveLength(1);
      const opponent = leaf.opponent.active[0]!;
      // Revealed moves are public uses only (root reveal + branch move uses):
      // never a sampled move the leaf world did not actually use.
      const sampledWeavileMoves = ['icepunch', 'knockoff', 'lowkick', 'iceshard'];
      expect(opponent.revealedMoves.length).toBeGreaterThan(0);
      expect(opponent.revealedMoves.every(move => sampledWeavileMoves.includes(move))).toBe(true);
      expect(opponent.moves).toBeUndefined();
      expect(opponent.stats).toBeUndefined();
      expect(opponent.item).toBeUndefined();
      expect(opponent.revealedItem).toBeUndefined();
      expect(opponent.ability).toBeUndefined();
      // Only the publicly revealed opponent species appear, never sampled bench.
      expect(leaf.opponent.revealed.map(mon => mon.species)).toEqual(['Weavile']);
      // Training snapshot semantics strip private fields from BOTH sides.
      expect(leaf.self.roster).toHaveLength(2);
      expect(leaf.self.active[0]!.moves).toBeUndefined();
      expect(leaf.self.active[0]!.stats).toBeUndefined();
      expect(leaf.self.active[0]!.item).toBeUndefined();
    }
  });

  it('falls back to the positional evaluator when the extractor always throws', () => {
    const { observation, actions, fixedWorlds } = buildWitnessScenario();
    const policy = new ValueSearchPolicy(new Prng(20261211), {
      samples: 1,
      sampleOpponentTeams: () => structuredClone(fixedWorlds),
      extractFeatures: () => {
        throw new Error('synthetic extractor failure');
      },
      predict: () => 0.5,
    });
    const trace = policy.explain(observation, actions);
    expect(trace.source).toBe('fallback');
    expect(policy.lastSource).toBe('fallback');
    expect(trace.chosen.id).toBe('move:1');
    expect(trace.branches.some(b => (b.error ?? '').includes('leaf scorer'))).toBe(true);
  });
});

describe('exact shared features parity with training extraction', () => {
  const mon = (partial: Partial<ObservedPokemon> & { species: string }): ObservedPokemon => ({
    ident: `p1: ${partial.species}`,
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
    ...partial,
  });

  it('mirror features equal extractValueRows features for the same public state (both perspectives)', () => {
    const logText = [
      '|t:|1',
      '|gametype|singles',
      '|player|p1|Alice|alice|1500',
      '|player|p2|Bob|bob|1500',
      '|gen|9',
      '|tier|[Gen 9] OU',
      '|clearpoke',
      '|poke|p1|Pikachu, M|',
      '|poke|p1|Mew|',
      '|poke|p2|Dragonite, M|',
      '|poke|p2|Blissey, F|',
      '|teampreview',
      '|teamsize|p1|2',
      '|teamsize|p2|2',
      '|start',
      '|switch|p1a: Sparky|Pikachu, M|100/100',
      '|switch|p2a: Lance|Dragonite, M|100/100',
      '|turn|1',
      '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
      '|-status|p2a: Lance|par',
      '|move|p2a: Lance|Outrage|p1a: Sparky',
      '|-damage|p1a: Sparky|80/100',
      '|turn|2',
      '|switch|p1a: Mew|Mew|100/100',
      '|move|p2a: Lance|Outrage|p1a: Mew',
      '|move|p1a: Mew|Pound|p2a: Lance',
      '|win|Alice',
    ].join('\n');
    const { rows } = extractValueRows(logText, { battleHash: 'a'.repeat(64) });
    const row = (side: string) => rows.find(r => r.turn === 2 && r.side === side)!;

    const pikachu = mon({ species: 'Pikachu', ident: 'p1: Sparky', hpPercent: 80, hpText: '80/100', active: true, revealedMoves: ['thunderwave'] });
    const mew = mon({ species: 'Mew', ident: 'p1: Mew' });
    const dragonite = mon({ species: 'Dragonite', ident: 'p2: Lance', status: 'par', active: true, revealedMoves: ['outrage'] });
    const blissey = mon({ species: 'Blissey', ident: 'p2: Blissey', gender: 'F' });

    const asP1: Observation = {
      battleId: 'parity',
      turn: 2,
      player: 'p1',
      format: 'gen9ou',
      requestType: 'move',
      self: { active: [pikachu], bench: [mew], roster: [pikachu, mew] },
      opponent: { active: [dragonite], revealed: [dragonite, blissey] },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: [],
    };
    const asP2: Observation = {
      ...asP1,
      player: 'p2',
      self: { active: [dragonite], bench: [blissey], roster: [dragonite, blissey] },
      opponent: { active: [pikachu], revealed: [pikachu, mew] },
    };

    for (const [observation, side] of [
      [asP1, 'p1'],
      [asP2, 'p2'],
    ] as const) {
      const features = extractSharedValueFeatures(observation);
      expect(features).toHaveLength(VALUE_FEATURE_NAMES.length);
      const expected = row(side).x;
      expect(features).toHaveLength(expected.length);
      features.forEach((value, i) => expect(value).toBeCloseTo(expected[i]!, 12));
    }
  });
});

describe('createValueLeafScorer', () => {
  const root = buildWitnessScenario().observation;
  const noReconstruct = () => root;
  const context = {
    observation: root,
    action: buildWitnessScenario().actions[0]!,
    opponentChoice: 'move 1',
    worldIndex: 0,
    worldSeed: [1, 2, 3, 4] as readonly number[],
  };

  it('short-circuits terminal battles without calling the extractor', () => {
    const extractor = vi.fn(() => [0]);
    const scorer = createValueLeafScorer({
      extractFeatures: extractor,
      predict: () => 0.5,
      reconstructObservation: noReconstruct,
    });
    expect(scorer({ ended: true, winner: 'p1' } as unknown as SearchBattle, context)).toBe(1);
    expect(scorer({ ended: true, winner: 'p2' } as unknown as SearchBattle, context)).toBe(0);
    expect(scorer({ ended: true, winner: undefined } as unknown as SearchBattle, context)).toBe(0.5);
    expect(extractor).not.toHaveBeenCalled();
  });

  it('clamps finite out-of-range predictions and rejects non-finite ones', () => {
    const battle = { ended: false } as unknown as SearchBattle;
    const clampScorer = createValueLeafScorer({
      extractFeatures: () => [0],
      predict: () => 2,
      reconstructObservation: noReconstruct,
    });
    expect(clampScorer(battle, context)).toBe(1);
    const badScorer = createValueLeafScorer({
      extractFeatures: () => [0],
      predict: () => Number.NaN,
      reconstructObservation: noReconstruct,
    });
    expect(() => badScorer(battle, context)).toThrow(/finite/);
  });

  it('rejects feature vectors whose length disagrees with the frozen model', () => {
    const scorer = createValueLeafScorer({
      extractFeatures: () => [1],
      predict: () => 0.5,
      nFeatures: 2,
      reconstructObservation: noReconstruct,
    });
    expect(() => scorer({ ended: false } as unknown as SearchBattle, context)).toThrow(/nFeatures|length/);
  });
});

describe('value-battles plan, freeze and telemetry helpers', () => {
  const teams: Record<string, TeamRef> = Object.fromEntries(
    ['offense', 'balance', 'stall'].map(id => [
      id,
      { id, text: `${id} team`, hash: `hash-${id}`, source: `data/teams/curated/${id}.txt` },
    ]),
  );

  it('freezes the M7 four cells with fresh seed 18427 and 80 total battles', () => {
    const plan = buildValueBattlePlan(teams, { modelPath: 'model.json', modelSha256: 'abc' });
    expect(VALUE_BATTLES_SEED).toBe(18427);
    expect(VALUE_PAIRS_PER_CELL).toBe(5);
    expect(VALUE_DEADLINE_MS).toBe(5000);
    expect(plan.seed).toBe(18427);
    expect(plan.pairsPerCell).toBe(5);
    expect(plan.deadlineMs).toBe(5000);
    expect(plan.cells).toHaveLength(4);
    expect(plan.totalBattles).toBe(80);
    expect(plan.arms.map(arm => arm.policyId)).toEqual(['simulator-search', 'value-search']);
    const cellKeys = plan.cells.map(cell => `${cell.archetype} vs ${cell.opponent.teamId}/${cell.opponent.policyId}`);
    expect(cellKeys).toEqual([
      'offense vs balance/greedy-damage',
      'offense vs stall/greedy-damage',
      'balance vs balance/greedy-damage',
      'balance vs stall/greedy-damage',
    ]);
    for (const cell of plan.cells) {
      expect(cell.battlesPerArm).toBe(10);
      expect(cell.candidateBatchId).not.toBe(cell.incumbentBatchId);
    }
    expect(new Set(plan.cells.map(cell => cell.experimentId)).size).toBe(4);
  });

  it('parses the two positional CLI arguments with the 5s default deadline', () => {
    expect(parseValueBattlesArgs(['model.json', 'out-dir'])).toEqual({
      modelPath: 'model.json',
      outDir: 'out-dir',
      deadlineMs: 5000,
      workers: 4,
    });
    expect(() => parseValueBattlesArgs(['only-model.json'])).toThrow(/Usage/);
    expect(() => parseValueBattlesArgs([])).toThrow(/Usage/);
  });

  it('freezes config before evaluation and refuses an incompatible resume', () => {
    const dir = tempDir();
    const path = join(dir, 'value-run-config.json');
    const plan = buildValueBattlePlan(teams, { modelPath: 'model.json', modelSha256: 'abc' });
    const frozen = freezeValueRunConfig(path, plan);
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual(frozen);
    expect(frozen.modelSha256).toBe('abc');
    // Identical resume is accepted.
    expect(() => freezeValueRunConfig(path, plan)).not.toThrow();
    const other = buildValueBattlePlan(teams, { modelPath: 'model.json', modelSha256: 'different' });
    expect(() => assertCompatibleValueRunConfig(frozen, other)).toThrow(/incompatible/);
  });

  it('summarizes official telemetry only: sources, fallbacks, deadline misses, latency', () => {
    const records: ValueTelemetryRecord[] = [
      { arm: 'value-search', battleId: 'b1', attempt: 1, seat: 'p1', source: 'value-search', reason: null, timedOut: false, fallbackUsed: false, latencyMs: 10, actionId: 'move:1' },
      { arm: 'value-search', battleId: 'b1', attempt: 1, seat: 'p1', source: 'value-search', reason: null, timedOut: false, fallbackUsed: false, latencyMs: 30, actionId: 'move:2' },
      { arm: 'value-search', battleId: 'b2', attempt: 1, seat: 'p1', source: 'fallback', reason: 'deadline', timedOut: true, fallbackUsed: true, latencyMs: 5005, actionId: 'move:1' },
      // Abandoned attempt (completed attempt is 1): excluded from official stats.
      { arm: 'value-search', battleId: 'b1', attempt: 9, seat: 'p1', source: 'value-search', reason: null, timedOut: false, fallbackUsed: false, latencyMs: 9999, actionId: 'move:1' },
    ];
    const completed = new Map([
      ['b1|p1', 1],
      ['b2|p1', 1],
    ]);
    const summary = summarizeValueTelemetry(records, completed);
    expect(summary.officialDecisions).toBe(3);
    expect(summary.recordedDecisions).toBe(4);
    expect(summary.decisionSources).toEqual({ 'value-search': 2, fallback: 1 });
    expect(summary.fallbacks).toBe(1);
    expect(summary.deadlineMisses).toBe(1);
    expect(summary.errors).toEqual({ deadline: 1 });
    expect(summary.latency.medianMs).toBe(30);
    expect(summary.latency.maxMs).toBe(5005);
  });
});

it('tracks public events by seat and nickname after a switch without exposing private item data', () => {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  observation.self.roster[0]!.revealedItem = 'Choice Band';
  observation.self.roster[1]!.ident = 'p1: Furnace';
  observation.history = ['|switch|p1a: Furnace|Heatran, F|100/100','|move|p1a: Furnace|Protect|p1a: Furnace'];
  const seen: Observation[] = [];
  const policy = new ValueSearchPolicy(new Prng(1), {
    samples: 1, sampleOpponentTeams: () => structuredClone(fixedWorlds),
    extractFeatures: hpExtractor(seen), predict: () => 0.5,
  });
  policy.choose(observation, actions);
  const heatran = seen.find(leaf => leaf.self.active[0]?.species === 'Heatran')!.self.active[0]!;
  expect(heatran.ident).toBe('p1: Furnace');
  expect(heatran.revealedMoves).toContain('protect');
  expect(heatran.revealedItem).not.toBe('Choice Band');
  expect(seen[0]!.self.roster.find(m => m.species === 'Dragonite')!.revealedItem).toBeUndefined();
});
