import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import {
  SHOWDOWN_RANDOM_POLICY_ID,
  assertCompatibleNightRunConfig,
  buildNightPlan,
  createShowdownRandomUpstream,
  freezeNightRunConfig,
  getShowdownRandomCallStats,
  isPromoted,
  parseNightArgs,
  reconstructUpstreamRequest,
  resolveMctsFactory,
  summarizeNightTelemetry,
  validateNeuralOutputs,
  validateNeuralShapes,
  type NightTelemetryRecord,
} from '../scripts/night-bench.js';

const dirs: string[] = [];
const tmp = () => {
  const dir = mkdtempSync(join(tmpdir(), 'night-bench-'));
  dirs.push(dir);
  return dir;
};
afterEach(() => {
  vi.restoreAllMocks();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const loadUpstreamRandomPlayerAI = async () => {
  const spec = 'pokemon-showdown/dist/sim/tools/random-player-ai.js';
  const mod = (await import(/* @vite-ignore */ spec)) as { RandomPlayerAI: never };
  return mod.RandomPlayerAI as unknown as new (...args: never[]) => Record<string, unknown>;
};

const rosterMon = (slot: number, opts: { active?: boolean; fainted?: boolean } = {}): ObservedPokemon => ({
  ident: `p${slot === 1 ? 1 : 1}:Mon${slot}`,
  species: `Mon${slot}`,
  level: 100,
  gender: '',
  hpPercent: opts.fainted ? 0 : 100,
  hpText: opts.fainted ? '0 fnt' : '100/100',
  status: '',
  fainted: !!opts.fainted,
  active: !!opts.active,
  boosts: {},
  revealedMoves: [],
  terastallized: false,
  requestSlot: slot,
});

const move = (id: string, extra: Partial<LegalAction> = {}): LegalAction => {
  // Mirror enumerateActions: choice is the simulator string, id is `move:N[:tera]`.
  const [, slot, suffix] = id.split(':');
  const isTera = suffix === 'tera' || extra.tera === true;
  return {
    id,
    kind: 'move',
    choice: `move ${slot ?? '1'}${isTera ? ' terastallize' : ''}`,
    label: id,
    ...extra,
  };
};
const switchAction = (n: number): LegalAction => ({
  id: `switch:${n}`,
  kind: 'switch',
  choice: `switch ${n}`,
  label: `switch ${n}`,
  targetIndex: n,
});

const observation = {
  battleId: 'night-test',
  turn: 1,
  player: 'p1',
  format: 'gen9ou',
  requestType: 'move',
  self: { active: [], bench: [], roster: [] },
  opponent: { active: [], revealed: [] },
  field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
  history: [],
} satisfies Observation;

describe('night plan freeze', () => {
  it('is deterministic and refuses an incompatible resume', () => {
    const a = buildNightPlan({ teamHashes: { offense: 'a', balance: 'b', stall: 'c' } });
    const b = buildNightPlan({ teamHashes: { offense: 'a', balance: 'b', stall: 'c' } });
    expect(b).toEqual(a);

    const dir = tmp();
    const path = join(dir, 'night-run-config.json');
    freezeNightRunConfig(path, a);
    expect(() => assertCompatibleNightRunConfig(JSON.parse(readFileSync(path, 'utf8')), a)).not.toThrow();
    expect(() =>
      assertCompatibleNightRunConfig({ ...a, mctsPairsPerCell: a.mctsPairsPerCell + 1 }, a),
    ).toThrow(/incompatible/);
    expect(existsSync(path)).toBe(true);
  });

  it('declares the three transfer opponents including the actual independent upstream RandomPlayerAI', () => {
    const plan = buildNightPlan({ teamHashes: { offense: 'a', balance: 'b', stall: 'c' } });
    const labels = plan.transferOpponents.map(o => o.label);
    expect(labels).toContain('showdown-random');
    expect(plan.transferOpponents[0]).toMatchObject({
      policyId: SHOWDOWN_RANDOM_POLICY_ID,
      independent: true,
    });
    // Stronger fixed bots are present alongside the independent opponent.
    expect(plan.transferOpponents.map(o => o.policyId)).toContain('greedy-damage');
    expect(plan.transferOpponents.map(o => o.policyId)).toContain('positional-heuristic');
    expect(plan.deadlineMs).toBe(5000);
    expect(plan.teamPilotPolicyId).toBe('simulator-search');
  });

  it('parses phase args and rejects unknown options', () => {
    expect(parseNightArgs(['--phase', 'team'])).toMatchObject({ phase: 'team', deadlineMs: 5000 });
    expect(parseNightArgs([]).phase).toBe('all');
    expect(() => parseNightArgs(['--bogus'])).toThrow(/unknown option/);
    expect(() => parseNightArgs(['--phase', 'nope'])).toThrow(/--phase/);
  });

  it('defaults the transfer seed to the frozen 28301 and accepts a fresh override', () => {
    expect(parseNightArgs([]).transferSeed).toBe(28301);
    expect(parseNightArgs(['--transfer-seed', '28401']).transferSeed).toBe(28401);
    expect(buildNightPlan({ teamHashes: { offense: 'a' } }).transferSeed).toBe(28301);
    expect(buildNightPlan({ teamHashes: { offense: 'a' }, transferSeed: 28401 }).transferSeed).toBe(28401);
    expect(() => parseNightArgs(['--transfer-seed', '0'])).toThrow(/--transfer-seed/);
    expect(() => parseNightArgs(['--transfer-seed', 'nope'])).toThrow(/--transfer-seed/);
  });
});

describe('promotion rule (paired 95% lower bound + complete + deadline)', () => {
  it('promotes only on a complete consistent positive paired sample with no deadline misses', () => {
    const diffs = [0.5, 0.5, 1, 0.5, 1, 0.5, 1, 0.5];
    expect(isPromoted({ complete: true, diffs, deadlineMisses: 0, expectedPairs: 8 })).toBe(true);
    expect(isPromoted({ complete: false, diffs, deadlineMisses: 0, expectedPairs: 8 })).toBe(false);
    expect(isPromoted({ complete: true, diffs, deadlineMisses: 1, expectedPairs: 8 })).toBe(false);
    expect(isPromoted({ complete: true, diffs, deadlineMisses: 0, expectedPairs: 9 })).toBe(false);
    expect(isPromoted({ complete: true, diffs: [1, -1, 1, -1], deadlineMisses: 0, expectedPairs: 4 })).toBe(false);
    expect(isPromoted({ complete: true, diffs: [1], deadlineMisses: 0, expectedPairs: 1 })).toBe(false);
  });
});

describe('pinned upstream RandomPlayerAI (actual, not equivalent)', () => {
  it('instantiates the pinned upstream class and calls its receiveRequest/chooseMove', async () => {
    const RandomPlayerAI = await loadUpstreamRandomPlayerAI();
    const receiveSpy = vi.spyOn(RandomPlayerAI.prototype as Record<string, (...args: never[]) => unknown>, 'receiveRequest');
    const moveSpy = vi.spyOn(RandomPlayerAI.prototype as Record<string, (...args: never[]) => unknown>, 'chooseMove');
    const statsBefore = getShowdownRandomCallStats();
    const legal = [move('move:1'), move('move:2'), switchAction(2), switchAction(3)];
    const policy = createShowdownRandomUpstream(7) as unknown as {
      choose: (o: Observation, l: LegalAction[]) => Promise<LegalAction>;
      getUpstreamInstance: () => unknown;
      upstreamReceiveRequestCalls: number;
      lastUpstreamChoice: string | null;
    };
    const chosen = await policy.choose(observation, legal);
    expect(policy.getUpstreamInstance()).toBeInstanceOf(RandomPlayerAI);
    expect(receiveSpy).toHaveBeenCalledTimes(1);
    expect(moveSpy).toHaveBeenCalled();
    expect(policy.upstreamReceiveRequestCalls).toBe(1);
    // The captured upstream choice string must be the mapped legal choice.
    expect(policy.lastUpstreamChoice).toBe(chosen.choice);
    const statsAfter = getShowdownRandomCallStats();
    expect(statsAfter.receiveRequestCalls).toBe(statsBefore.receiveRequestCalls + 1);
    expect(statsAfter.instancesCreated).toBeGreaterThanOrEqual(statsBefore.instancesCreated + 1);
  });

  it('never voluntarily switches when moves are legal (upstream move=1.0 default)', async () => {
    const legal = [move('move:1'), move('move:2'), switchAction(2), switchAction(3)];
    for (let seed = 1; seed <= 20; seed++) {
      const policy = createShowdownRandomUpstream(seed);
      const chosen = await policy.choose(observation, legal);
      expect(chosen.kind).toBe('move');
    }
  });

  it('is reproducible under the same seed and calls upstream chooseSwitch on forced switches', async () => {
    const RandomPlayerAI = await loadUpstreamRandomPlayerAI();
    const switchSpy = vi.spyOn(RandomPlayerAI.prototype as Record<string, (...args: never[]) => unknown>, 'chooseSwitch');
    const roster = [rosterMon(1, { active: true, fainted: true }), rosterMon(2), rosterMon(3, { fainted: true }), rosterMon(4)];
    const obs: Observation = {
      ...observation,
      requestType: 'switch',
      self: { active: [roster[0]!], bench: roster.slice(1), roster },
    };
    const legal = [switchAction(2), switchAction(4)];
    const a = createShowdownRandomUpstream(99);
    const b = createShowdownRandomUpstream(99);
    const seqA: string[] = []; for (let i = 0; i < 5; i++) seqA.push((await a.choose(obs, legal)).id);
    const seqB: string[] = []; for (let i = 0; i < 5; i++) seqB.push((await b.choose(obs, legal)).id);
    expect(seqA).toEqual(seqB);
    expect(seqA.every(id => legal.some(action => action.id === id))).toBe(true);
    expect(switchSpy).toHaveBeenCalled();
  });

  it('does not terastallize in Gen 9 (upstream mega probability defaults to 0)', async () => {
    const legal = [move('move:1'), move('move:1:tera', { tera: true })];
    for (let seed = 1; seed <= 10; seed++) {
      expect((await createShowdownRandomUpstream(seed).choose(observation, legal)).tera).not.toBe(true);
    }
  });

  it('delegates team preview to upstream chooseTeamPreview (default order)', async () => {
    const RandomPlayerAI = await loadUpstreamRandomPlayerAI();
    const previewSpy = vi.spyOn(RandomPlayerAI.prototype as Record<string, (...args: never[]) => unknown>, 'chooseTeamPreview');
    const teamLegal = [1, 2, 3].map(n => ({
      id: `team:${n}`, kind: 'team' as const, choice: `team ${n}`, label: `Lead ${n}`, targetIndex: n,
    }));
    const obs: Observation = { ...observation, requestType: 'team' };
    const policy = createShowdownRandomUpstream(5) as unknown as {
      choose: (o: Observation, l: LegalAction[]) => Promise<LegalAction>;
      lastUpstreamChoice: string | null;
    };
    const chosen = await policy.choose(obs, teamLegal);
    expect(previewSpy).toHaveBeenCalled();
    expect(policy.lastUpstreamChoice).toBe('default');
    expect(chosen.id).toBe('team:1');
  });

  it('aligns disabled-move gaps with legal slots and handles Struggle', async () => {
    const gapped: LegalAction[] = [
      { id: 'move:3', kind: 'move', choice: 'move 3', label: 'tackle', moveId: 'tackle', targetIndex: 3 },
      switchAction(2),
    ];
    const request = reconstructUpstreamRequest(observation, gapped) as { active: Array<{ moves: Array<{ disabled?: boolean }> }> };
    expect(request.active[0]!.moves).toHaveLength(3);
    expect(request.active[0]!.moves[0]!.disabled).toBe(true);
    expect(request.active[0]!.moves[1]!.disabled).toBe(true);
    expect(request.active[0]!.moves[2]!.disabled).toBeUndefined();
    expect((await createShowdownRandomUpstream(3).choose(observation, gapped)).id).toBe('move:3');

    const struggle: LegalAction[] = [{ id: 'move:struggle', kind: 'move', choice: 'move 1', label: 'Struggle', targetIndex: 1 }];
    expect((await createShowdownRandomUpstream(3).choose(observation, struggle)).id).toBe('move:struggle');
  });

  it('throws instead of locally picking when upstream returns an unmappable choice', async () => {
    const RandomPlayerAI = await loadUpstreamRandomPlayerAI();
    vi.spyOn(RandomPlayerAI.prototype as Record<string, (...args: never[]) => unknown>, 'chooseMove').mockReturnValue('move 99' as never);
    const legal = [move('move:1'), move('move:2')];
    await expect(createShowdownRandomUpstream(11).choose(observation, legal)).rejects.toThrow(/not among legal/);
  });
});

describe('MCTS factory resolution', () => {
  it('returns null when createMcts is absent so the incumbent is retained', () => {
    expect(resolveMctsFactory(null)).toBeNull();
    expect(resolveMctsFactory({})).toBeNull();
    expect(resolveMctsFactory({ createMcts: 'nope' })).toBeNull();
  });

  it('reads policy id/version from a created policy', async () => {
    const fake = {
      createMcts: (seed: number) => ({
        id: 'mcts',
        version: '9.9.9',
        choose: () => move('move:1'),
        seed,
      }),
    };
    const resolved = resolveMctsFactory(fake);
    expect(resolved).not.toBeNull();
    expect(resolved!.policyId).toBe('mcts');
    expect(resolved!.version).toBe('9.9.9');
    const chosen = await resolved!.create(7).choose(observation, [move('move:1')]);
    expect(chosen.id).toBe('move:1');
  });
});

describe('neural ONNX contract x[B,F] actions[B,N,A] mask[B,N] -> policy[B,N] value[B,1]', () => {
  it('accepts exactly the declared shapes', () => {
    const problems = validateNeuralShapes(
      { x: [2, 10], actions: [2, 4, 6], mask: [2, 4], policy: [2, 4], value: [2, 1] },
      { f: 10, n: 4, a: 6 },
    );
    expect(problems).toEqual([]);
  });

  it('rejects batch/feature/action mismatches', () => {
    const problems = validateNeuralShapes(
      { x: [3, 10], actions: [2, 4, 6], mask: [2, 5], policy: [2, 4], value: [2, 2] },
      { f: 10, n: 4, a: 6 },
    );
    expect(problems.length).toBeGreaterThanOrEqual(3);
  });

  it('requires masked policy mass only on legal actions summing to 1 and value in [0,1]', () => {
    expect(validateNeuralOutputs([[0.25, 0.75, 0], [1, 0, 0]], [[0.5], [0.9]], [[1, 1, 0], [1, 0, 0]])).toEqual([]);
    expect(validateNeuralOutputs([[0.25, 0.25, 0.5]], [[1.5]], [[1, 1, 0]]).length).toBeGreaterThanOrEqual(2);
  });
});

describe('night telemetry summary', () => {
  it('counts official decisions by completed attempt', () => {
    const records: NightTelemetryRecord[] = [
      { phase: 'team', arm: 'x', battleId: 'b1', attempt: 1, seat: 'p1', source: 'simulator-search', reason: null, timedOut: false, fallbackUsed: false, latencyMs: 10, actionId: 'move:1' },
      { phase: 'team', arm: 'x', battleId: 'b1', attempt: 2, seat: 'p1', source: 'fallback', reason: 'deadline', timedOut: true, fallbackUsed: true, latencyMs: 5000, actionId: 'move:2' },
    ];
    const summary = summarizeNightTelemetry(records, new Map([['b1|p1', 1]]));
    expect(summary.officialDecisions).toBe(1);
    expect(summary.deadlineMisses).toBe(0);
    expect(summary.recordedDecisions).toBe(2);
  });
});
