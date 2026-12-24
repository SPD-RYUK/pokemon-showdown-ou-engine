/**
 * Night bench: 8C.4 team optimization, 8B.3 MCTS paired evaluation, and
 * 8D frozen transfer verification, in that execution order.
 *
 * - 8C.4 team optimization runs FIRST under the frozen incumbent pilot
 *   `simulator-search` (the strongest verified pilot before this run):
 *   a small dev freeze picks the strongest curated incumbent, evolutionary
 *   search builds a champion, and the champion is then compared with the
 *   frozen incumbent on a separate fresh paired schedule.
 * - 8B.3 paired evaluation then compares the MCTS challenger (imported
 *   from src/policies/mcts.ts `createMcts(seed)` when that module exists)
 *   against the same frozen `simulator-search` incumbent on fresh paired
 *   schedules. If the module is absent the incumbent is retained and the
 *   phase records `available:false` instead of guessing.
 * - 8D frozen transfer freezes team (champion only if its separate final
 *   promoted it, else the curated incumbent) and pilot (MCTS only if 8B.3
 *   promoted it, else `simulator-search`) before fresh side-swapped
 *   matches against an independently developed opponent: the actual
 *   pinned pokemon-showdown 0.11.11 `RandomPlayerAI` class
 *   (`dist/sim/tools/random-player-ai.js`), instantiated behind the
 *   shared Policy interface by `ShowdownRandomUpstreamPolicy` below.
 *   That adapter reconstructs a Showdown request from the observation
 *   plus legal actions, feeds it to the upstream instance's own
 *   `receiveRequest`, captures the choice string it writes, and maps
 *   that string back to a legal action; it contains no local decision
 *   logic and throws if the upstream choice is unmappable. Stronger
 *   fixed bots (greedy-damage, positional-heuristic) also play.
 *
 * Promotion (8B.3, 8C.4 final, 8D when the frozen config differs from the
 * incumbent) requires all of: complete coverage against both frozen
 * manifests, every expected side-swapped pair present, the lower bound of
 * the paired 95% interval above zero, and zero deadline misses under the
 * declared 5000 ms per-decision deadline. Battles are resume-safe by
 * battle id through the single ResultsStore writer; a frozen run config
 * that differs on resume is refused. No network, no credentials.
 *
 * Usage: npx tsx scripts/night-bench.ts [--phase team|mcts|transfer|all]
 *   [--out data/runs/night-bench] [--workers 4] [--deadline-ms 5000]
 *   [--transfer-seed 28301]
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, Policy, PolicyFactory } from '../src/engine/types.js';
import { validateTeamText } from '../src/engine/validate.js';
import { POLICY_FACTORIES, policyVersion } from '../src/policies/index.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { withDeadline } from '../src/policies/deadline.js';
import { compareArms, pilotScore, pilotSideFromManifestBattle } from '../src/report/matching.js';
import { pairedInterval, type Interval } from '../src/report/stats.js';
import { buildPairedManifest, hashTeam, loadTeamRef, type BatchManifest, type TeamRef } from '../src/schedule/manifest.js';
import { runBatch } from '../src/schedule/runner.js';
import { ResultsStore, type BattleRow } from '../src/storage/sqlite.js';
import { defaultPools, evolveTeams, screenTeam, type TeamCandidate } from '../src/team/evolution.js';

export const INCUMBENT_POLICY_ID = 'simulator-search';
export const SHOWDOWN_RANDOM_POLICY_ID = 'night-showdown-random';
export const SHOWDOWN_RANDOM_VERSION = '2.0.0';
export const SHOWDOWN_RANDOM_SOURCE =
  'actual pinned pokemon-showdown 0.11.11 RandomPlayerAI (dist/sim/tools/random-player-ai.js) ' +
  'instantiated by ShowdownRandomUpstreamPolicy behind the shared Policy interface: the adapter ' +
  'reconstructs a Showdown request from observation+legalActions, calls the upstream instance ' +
  'receiveRequest (upstream defaults move=1.0, mega=0), captures its written choice string, and ' +
  'maps it to a legal action; no local decision logic, and unmappable upstream choices throw';
const BATTLE_KIND = 'night-bench-8b3-8c4-8d';
const BATTLE_TIMEOUT_MS = 900_000;
const CREATED_AT = '2026-12-12T00:00:00.000Z';

// ---------------------------------------------------------------------------
// Neural ONNX contract: x [B,F], actions [B,N,A], mask float [B,N] (1=legal)
// -> policy probabilities [B,N], value [B,1]. Shape/output validation only;
// no model is loaded by this bench.
// ---------------------------------------------------------------------------

export interface NeuralShapes {
  x: number[];
  actions: number[];
  mask: number[];
  policy: number[];
  value: number[];
}

export function validateNeuralShapes(
  shapes: NeuralShapes,
  expected: { f: number; n: number; a: number },
): string[] {
  const problems: string[] = [];
  const check2 = (name: string, got: number[], b: number, cols: number) => {
    if (got.length !== 2) problems.push(`${name}: expected rank 2, got [${got.join(',')}]`);
    else {
      if (got[0] !== b) problems.push(`${name}: batch ${got[0]} != x batch ${b}`);
      if (got[1] !== cols) problems.push(`${name}: dim1 ${got[1]} != ${cols}`);
    }
  };
  if (shapes.x.length !== 2) return [`x: expected rank 2, got [${shapes.x.join(',')}]`];
  const [b, f] = shapes.x as [number, number];
  if (f !== expected.f) problems.push(`x: features ${f} != ${expected.f}`);
  if (shapes.actions.length !== 3) problems.push(`actions: expected rank 3, got [${shapes.actions.join(',')}]`);
  else {
    const [ab, an, aa] = shapes.actions as [number, number, number];
    if (ab !== b) problems.push(`actions: batch ${ab} != x batch ${b}`);
    if (an !== expected.n) problems.push(`actions: actions ${an} != ${expected.n}`);
    if (aa !== expected.a) problems.push(`actions: action features ${aa} != ${expected.a}`);
  }
  check2('mask', shapes.mask, b, expected.n);
  check2('policy', shapes.policy, b, expected.n);
  check2('value', shapes.value, b, 1);
  return problems;
}

export function validateNeuralOutputs(
  policy: number[][],
  value: number[][],
  mask: number[][],
): string[] {
  const problems: string[] = [];
  if (policy.length !== mask.length || value.length !== mask.length) {
    problems.push(`batch mismatch: policy=${policy.length} value=${value.length} mask=${mask.length}`);
    return problems;
  }
  for (let i = 0; i < policy.length; i++) {
    const row = policy[i]!;
    const legal = mask[i]!;
    if (row.length !== legal.length) {
      problems.push(`row ${i}: policy length ${row.length} != mask length ${legal.length}`);
      continue;
    }
    let legalSum = 0;
    for (let j = 0; j < row.length; j++) {
      const p = row[j]!;
      if (p < 0 || !Number.isFinite(p)) problems.push(`row ${i} col ${j}: invalid probability ${p}`);
      if (legal[j] === 1) legalSum += p;
      else if (Math.abs(p) > 1e-9) problems.push(`row ${i} col ${j}: mass ${p} on illegal action`);
    }
    if (Math.abs(legalSum - 1) > 1e-6) problems.push(`row ${i}: legal probability sum ${legalSum} != 1`);
    const v = value[i]!;
    if (v.length !== 1 || v[0]! < 0 || v[0]! > 1) problems.push(`row ${i}: value ${JSON.stringify(v)} outside [0,1]`);
  }
  return problems;
}

// ---------------------------------------------------------------------------
// Actual pinned upstream RandomPlayerAI (independent opponent)
// ---------------------------------------------------------------------------
// The Policy interface hands a policy an observation plus enumerated legal
// actions, while upstream RandomPlayerAI is a BattlePlayer that consumes raw
// Showdown requests and writes a choice string to its player stream. The
// adapter below bridges exactly that gap and nothing more: it rebuilds the
// request the legal actions were enumerated from, calls the real upstream
// instance's receiveRequest, captures the string it writes, and maps that
// string back to a legal action. Every decision (move vs switch, which move,
// which switch, team preview) is made by the pinned upstream code with its
// own PRNG; this file contains no replacement picking logic, and an upstream
// choice that cannot be mapped to a legal action throws instead of falling
// back to a local pick.

interface UpstreamRandomPlayerAIInstance {
  receiveRequest(request: unknown): void;
}

type UpstreamRandomPlayerAIClass = new (
  playerStream: { write: (message: string) => unknown },
  options?: { seed?: string },
  debug?: boolean,
) => UpstreamRandomPlayerAIInstance;

const UPSTREAM_RANDOM_SPEC = 'pokemon-showdown/dist/sim/tools/random-player-ai.js';

let upstreamRandomClassPromise: Promise<UpstreamRandomPlayerAIClass> | null = null;

/** Load (once) the RandomPlayerAI class from the pinned pokemon-showdown package. */
export function loadUpstreamRandomPlayerAIClass(): Promise<UpstreamRandomPlayerAIClass> {
  upstreamRandomClassPromise ??= (async () => {
    const mod = (await import(/* @vite-ignore */ UPSTREAM_RANDOM_SPEC)) as Record<string, unknown>;
    const cls = (mod.RandomPlayerAI ?? mod.default) as unknown;
    if (typeof cls !== 'function') {
      throw new Error(`${UPSTREAM_RANDOM_SPEC} loaded but exports no RandomPlayerAI class`);
    }
    return cls as UpstreamRandomPlayerAIClass;
  })().catch((error: unknown) => {
    upstreamRandomClassPromise = null;
    throw error;
  });
  return upstreamRandomClassPromise;
}

/** Probe for the pinned upstream class. Battles instantiate it via the adapter; no equivalent exists. */
export async function probeUpstreamRandomPlayerAI(): Promise<{ available: boolean; detail: string }> {
  try {
    await loadUpstreamRandomPlayerAIClass();
    return { available: true, detail: `RandomPlayerAI exported by ${UPSTREAM_RANDOM_SPEC}` };
  } catch (error) {
    return { available: false, detail: `${UPSTREAM_RANDOM_SPEC}: ${error instanceof Error ? error.message : String(error)}` };
  }
}

/**
 * Process-wide upstream call counters, so a transfer run can prove the real
 * class was instantiated and its receiveRequest actually ran (and produced a
 * captured choice) instead of a local stand-in deciding.
 */
export interface ShowdownRandomCallStats {
  instancesCreated: number;
  receiveRequestCalls: number;
  upstreamChoicesCaptured: number;
}

export const showdownRandomCallStats: ShowdownRandomCallStats = {
  instancesCreated: 0,
  receiveRequestCalls: 0,
  upstreamChoicesCaptured: 0,
};

export function getShowdownRandomCallStats(): ShowdownRandomCallStats {
  return { ...showdownRandomCallStats };
}

/**
 * Upstream PRNG seeds are strings of four comma-separated uint16s (see the
 * upstream Runner's newSeed). Derive that form deterministically from the
 * numeric policy seed the schedule assigns, using this repo's seeded Prng
 * only as the seed-expansion step — all battle randomness after that is the
 * upstream PRNG's.
 */
function upstreamSeedString(seed: number): string {
  const rng = new Prng(seed >>> 0);
  return [0, 1, 2, 3].map(() => String(rng.int(65536))).join(',');
}

interface UpstreamRequestPokemon {
  condition: string;
  active: boolean;
}

function pokemonSlots(observation: Observation, legalActions: LegalAction[]): {
  pokemon: Array<UpstreamRequestPokemon | undefined>;
  activeSlot: number | undefined;
} {
  const bySlot = new Map<number, Observation['self']['roster'][number]>();
  observation.self.roster.forEach((mon, index) => {
    const slot = mon.requestSlot ?? index + 1;
    if (!bySlot.has(slot)) bySlot.set(slot, mon);
  });
  const activeEntry = [...bySlot.entries()].find(([, mon]) => mon.active);
  const activeSlot = activeEntry?.[0] ?? observation.self.active[0]?.requestSlot ?? 1;
  const switchSlots = new Set(
    legalActions.filter(action => action.kind === 'switch').map(action => action.targetIndex),
  );
  const teamPreview = legalActions.some(action => action.kind === 'team');
  const maxSlot = Math.max(
    1,
    activeSlot,
    ...[...bySlot.keys()],
    ...legalActions.map(action => action.targetIndex ?? 0),
  );
  const pokemon: Array<UpstreamRequestPokemon | undefined> = [];
  for (let slot = 1; slot <= maxSlot; slot++) {
    const mon = bySlot.get(slot);
    const isActiveSlot = slot === activeSlot;
    if (!mon) {
      // Slots the legal list itself evidences (a switch/team target, or the
      // active slot) get a healthy placeholder; unevidenced slots stay absent
      // so upstream's own side.pokemon filtering excludes them.
      if (isActiveSlot || switchSlots.has(slot) || legalActions.some(a => a.kind === 'team' && a.targetIndex === slot)) {
        pokemon.push({ condition: '100/100', active: isActiveSlot && !teamPreview });
      } else {
        pokemon.push(undefined);
      }
      continue;
    }
    let condition = mon.hpText || (mon.fainted ? '0 fnt' : '100/100');
    // A bench slot absent from the legal switch set is fainted, trapped, or a
    // rejected retry candidate. Presenting it as fainted is how the filtered
    // legal set is expressed in request language, so upstream's own filtering
    // can never re-pick an illegal bench slot.
    if (!teamPreview && !isActiveSlot && !switchSlots.has(slot)) condition = '0 fnt';
    pokemon.push({ condition, active: mon.active });
  }
  return { pokemon, activeSlot };
}

function upstreamMoves(legalActions: LegalAction[]): Array<{ move: string; target: string; disabled?: boolean }> {
  const moves = legalActions.filter(action => action.kind === 'move' && !action.tera);
  if (moves.some(action => action.id === 'move:struggle') && !moves.some(action => action.moveId)) {
    // enumerateActions represents "no usable move" as Struggle at slot 1.
    return [{ move: 'struggle', target: 'normal' }];
  }
  const bySlot = new Map(moves.map(action => [action.targetIndex ?? 1, action]));
  const maxSlot = Math.max(1, ...moves.map(action => action.targetIndex ?? 1));
  const result: Array<{ move: string; target: string; disabled?: boolean }> = [];
  for (let slot = 1; slot <= maxSlot; slot++) {
    const action = bySlot.get(slot);
    // Slots omitted by enumeration (disabled / 0 PP) become disabled fillers
    // so slot numbers in upstream's `move N` choices keep their real meaning.
    result.push(action
      ? { move: action.moveId ?? action.label, target: 'normal' }
      : { move: 'disabled', target: 'normal', disabled: true });
  }
  return result;
}

/**
 * Rebuild the Showdown request (the subset upstream RandomPlayerAI reads)
 * from the observation plus legal actions this engine enumerated from the
 * real request. Exported so tests can pin the reconstruction directly.
 */
export function reconstructUpstreamRequest(observation: Observation, legalActions: LegalAction[]): Record<string, unknown> {
  if (legalActions.length === 0) throw new Error('reconstructUpstreamRequest needs a non-empty legal action list');
  const { pokemon } = pokemonSlots(observation, legalActions);
  const side = { pokemon };
  if (legalActions.length === 1 && legalActions[0]!.kind === 'wait') return { wait: true, side };
  if (observation.requestType === 'team' || legalActions.some(action => action.kind === 'team')) {
    return { teamPreview: true, side };
  }
  if (
    observation.requestType === 'switch'
    || legalActions.every(action => action.kind === 'switch' || action.kind === 'pass')
  ) {
    return { forceSwitch: [true], side };
  }
  const teraLegal = legalActions.find(action => action.tera);
  const teraType = teraLegal?.label.match(/\(Tera ([^)]+)\)/)?.[1];
  return {
    side,
    active: [{
      moves: upstreamMoves(legalActions),
      // No switch in the legal set means trapped (or no healthy bench, which
      // upstream treats identically: its switch list comes out empty either way).
      trapped: !legalActions.some(action => action.kind === 'switch'),
      // Gen 9 singles values; with all of these false upstream's mega roll can
      // never fire, matching its own behaviour on a real Gen 9 request.
      canMegaEvo: false,
      canUltraBurst: false,
      canZMove: false,
      canDynamax: false,
      canTerastallize: teraLegal ? (teraType ?? 'Normal') : false,
    }],
  };
}

/** Map one captured upstream choice string back to a legal action, or throw. */
export function mapUpstreamChoiceToLegal(choice: string, legalActions: LegalAction[]): LegalAction {
  const exact = legalActions.find(action => action.choice === choice);
  if (exact) return exact;
  if (choice === 'default') {
    // Upstream chooseTeamPreview returns `default`: keep the listed order,
    // i.e. lead with slot 1.
    const team = legalActions.filter(action => action.kind === 'team');
    const lead = team.find(action => action.targetIndex === 1) ?? team[0];
    if (lead) return lead;
  }
  throw new Error(
    `pinned RandomPlayerAI choice "${choice}" is not among legal actions [${legalActions.map(a => a.choice).join(', ')}]`,
  );
}

export class ShowdownRandomUpstreamPolicy implements Policy {
  readonly id = SHOWDOWN_RANDOM_POLICY_ID;
  readonly version = SHOWDOWN_RANDOM_VERSION;

  /** Times this policy handed a request to the upstream instance. */
  upstreamReceiveRequestCalls = 0;
  /** The exact choice string the upstream instance last wrote to its stream. */
  lastUpstreamChoice: string | null = null;

  private upstream: UpstreamRandomPlayerAIInstance | null = null;
  private capturedChoices: string[] = [];

  constructor(private readonly seed: number) {}

  /** The live pinned-upstream instance, or null before the first decision. */
  getUpstreamInstance(): UpstreamRandomPlayerAIInstance | null {
    return this.upstream;
  }

  private async ensureUpstream(): Promise<UpstreamRandomPlayerAIInstance> {
    if (this.upstream) return this.upstream;
    const RandomPlayerAI = await loadUpstreamRandomPlayerAIClass();
    const stream = {
      write: (message: string): void => {
        this.capturedChoices.push(String(message));
      },
    };
    // No move/mega options: upstream defaults (move=1.0, mega=0) apply.
    this.upstream = new RandomPlayerAI(stream, { seed: upstreamSeedString(this.seed) });
    showdownRandomCallStats.instancesCreated++;
    return this.upstream;
  }

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length === 0) throw new Error('pinned RandomPlayerAI policy received no legal actions');
    if (legalActions.length === 1 && legalActions[0]!.kind === 'wait') {
      // Upstream receiveRequest is a no-op for wait requests (and the battle
      // loop never consults a policy for them); answer with the wait action.
      return legalActions[0]!;
    }
    const upstream = await this.ensureUpstream();
    const request = reconstructUpstreamRequest(observation, legalActions);
    this.capturedChoices.length = 0;
    this.upstreamReceiveRequestCalls++;
    showdownRandomCallStats.receiveRequestCalls++;
    upstream.receiveRequest(request);
    const choice = this.capturedChoices[0];
    if (choice === undefined) {
      throw new Error(`pinned RandomPlayerAI produced no choice for requestType=${observation.requestType}`);
    }
    this.lastUpstreamChoice = choice;
    showdownRandomCallStats.upstreamChoicesCaptured++;
    return mapUpstreamChoiceToLegal(choice, legalActions);
  }
}

export function createShowdownRandomUpstream(seed: number): Policy {
  return new ShowdownRandomUpstreamPolicy(seed);
}

export const showdownRandomUpstreamFactory: PolicyFactory = {
  id: SHOWDOWN_RANDOM_POLICY_ID,
  version: SHOWDOWN_RANDOM_VERSION,
  create: createShowdownRandomUpstream,
};

// ---------------------------------------------------------------------------
// MCTS challenger resolution (concurrent worker owns src/policies/mcts.ts)
// ---------------------------------------------------------------------------

export interface ResolvedMcts {
  policyId: string;
  version: string;
  create: (seed: number) => Policy;
  moduleKeys: string[];
}

export function resolveMctsFactory(mod: unknown): ResolvedMcts | null {
  if (!mod || typeof mod !== 'object') return null;
  const candidate = (mod as { createMcts?: unknown }).createMcts;
  if (typeof candidate !== 'function') return null;
  try {
    const probe = (candidate as (seed: number) => Policy)(1);
    if (!probe || typeof probe.choose !== 'function') return null;
    return {
      policyId: typeof probe.id === 'string' && probe.id.length > 0 ? probe.id : 'mcts',
      version: typeof probe.version === 'string' && probe.version.length > 0 ? probe.version : 'unknown',
      create: seed => (candidate as (seed: number) => Policy)(seed),
      moduleKeys: Object.keys(mod as object).sort(),
    };
  } catch {
    return null;
  }
}

export async function loadMctsModule(): Promise<unknown | null> {
  const spec = '../src/policies/mcts.js';
  try {
    return await import(/* @vite-ignore */ spec);
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Frozen plan, args, promotion, telemetry
// ---------------------------------------------------------------------------

export interface TransferOpponentPlan {
  label: string;
  policyId: string;
  policyVersion: string;
  teamId: string;
  independent: boolean;
}

export interface NightPlan {
  schemaVersion: 1;
  kind: typeof BATTLE_KIND;
  createdAt: string;
  deadlineMs: number;
  workers: number;
  teamPilotPolicyId: string;
  teamDevSeed: number;
  teamDevPairs: number;
  teamEvolutionSeed: number;
  teamPopulation: number;
  teamGenerations: number;
  teamSurvivors: number;
  teamEvalPairs: number;
  teamFinalSeed: number;
  teamFinalPairs: number;
  mctsSeed: number;
  mctsPairsPerCell: number;
  mctsPilotTeams: string[];
  mctsOpponent: { policyId: string; teamId: string };
  transferSeed: number;
  transferPairs: number;
  transferOpponents: TransferOpponentPlan[];
  teamHashes: Record<string, string>;
}

export function buildNightPlan(input: {
  teamHashes: Record<string, string>;
  deadlineMs?: number;
  workers?: number;
  createdAt?: string;
  transferSeed?: number;
}): NightPlan {
  return {
    schemaVersion: 1,
    kind: BATTLE_KIND,
    createdAt: input.createdAt ?? CREATED_AT,
    deadlineMs: input.deadlineMs ?? 5000,
    workers: input.workers ?? 4,
    teamPilotPolicyId: INCUMBENT_POLICY_ID,
    teamDevSeed: 28101,
    teamDevPairs: 2,
    teamEvolutionSeed: 20261212,
    teamPopulation: 6,
    teamGenerations: 2,
    teamSurvivors: 2,
    teamEvalPairs: 1,
    teamFinalSeed: 28177,
    teamFinalPairs: 4,
    mctsSeed: 28201,
    mctsPairsPerCell: 4,
    mctsPilotTeams: ['offense', 'balance'],
    mctsOpponent: { policyId: 'greedy-damage', teamId: 'balance' },
    transferSeed: input.transferSeed ?? 28301,
    transferPairs: 3,
    transferOpponents: [
      { label: 'showdown-random', policyId: SHOWDOWN_RANDOM_POLICY_ID, policyVersion: SHOWDOWN_RANDOM_VERSION, teamId: 'balance', independent: true },
      { label: 'greedy-stall', policyId: 'greedy-damage', policyVersion: policyVersion('greedy-damage'), teamId: 'stall', independent: false },
      { label: 'positional-balance', policyId: 'positional-heuristic', policyVersion: policyVersion('positional-heuristic'), teamId: 'balance', independent: false },
    ],
    teamHashes: { ...input.teamHashes },
  };
}

function withoutCreatedAt(plan: NightPlan): Record<string, unknown> {
  const { createdAt: _createdAt, ...rest } = plan;
  return rest as Record<string, unknown>;
}

export function assertCompatibleNightRunConfig(existing: NightPlan, desired: NightPlan): void {
  const a = withoutCreatedAt(existing);
  const b = withoutCreatedAt(desired);
  if (JSON.stringify(a) !== JSON.stringify(b)) {
    const differing = Object.keys(a).filter(key => JSON.stringify(a[key]) !== JSON.stringify(b[key]));
    throw new Error(`incompatible night run config: differing fields [${differing.join(', ')}]; refusing to resume`);
  }
}

export function freezeNightRunConfig(path: string, plan: NightPlan): NightPlan {
  if (existsSync(path)) {
    const existing = JSON.parse(readFileSync(path, 'utf8')) as NightPlan;
    assertCompatibleNightRunConfig(existing, plan);
    return existing;
  }
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(plan, null, 2)}\n`);
  return plan;
}

export type NightPhase = 'team' | 'mcts' | 'transfer' | 'all';

export function parseNightArgs(argv: string[]): {
  phase: NightPhase;
  outDir: string;
  workers: number;
  deadlineMs: number;
  transferSeed: number;
} {
  let phase: NightPhase = 'all';
  let outDir = 'data/runs/night-bench';
  let workers = 4;
  let deadlineMs = 5000;
  let transferSeed = 28301;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--phase') {
      const value = argv[++i];
      if (value !== 'team' && value !== 'mcts' && value !== 'transfer' && value !== 'all') {
        throw new Error('Usage: --phase must be team|mcts|transfer|all');
      }
      phase = value;
    } else if (arg === '--out') {
      outDir = argv[++i] ?? (() => { throw new Error('Usage: --out needs a directory'); })();
    } else if (arg === '--workers') {
      workers = Number(argv[++i]);
    } else if (arg === '--deadline-ms') {
      deadlineMs = Number(argv[++i]);
    } else if (arg === '--transfer-seed') {
      transferSeed = Number(argv[++i]);
    } else {
      throw new Error(`Usage: unknown option ${arg}; night-bench.ts [--phase team|mcts|transfer|all] [--out DIR] [--workers N] [--deadline-ms N] [--transfer-seed N]`);
    }
  }
  if (!Number.isInteger(workers) || workers <= 0) throw new Error('--workers must be a positive integer');
  if (!Number.isFinite(deadlineMs) || deadlineMs <= 0) throw new Error('--deadline-ms must be a positive number');
  if (!Number.isInteger(transferSeed) || transferSeed <= 0) throw new Error('--transfer-seed must be a positive integer');
  return { phase, outDir, workers, deadlineMs, transferSeed };
}

export function isPromoted(input: {
  complete: boolean;
  diffs: number[];
  deadlineMisses: number;
  expectedPairs: number;
}): boolean {
  if (!input.complete || input.deadlineMisses !== 0) return false;
  if (input.expectedPairs < 2 || input.diffs.length !== input.expectedPairs) return false;
  return pairedInterval(input.diffs).lower > 0;
}

export interface NightTelemetryRecord {
  phase: string;
  arm: string;
  battleId: string;
  attempt: number;
  decisionIndex?: number;
  seat: string;
  source: string;
  reason: string | null;
  timedOut: boolean;
  fallbackUsed: boolean;
  latencyMs: number;
  actionId: string;
}

export interface NightTelemetrySummary {
  officialDecisions: number;
  recordedDecisions: number;
  decisionSources: Record<string, number>;
  fallbacks: number;
  deadlineMisses: number;
  errors: Record<string, number>;
  latency: { decisions: number; medianMs: number; p95Ms: number; maxMs: number };
}

const round2 = (value: number): number => Math.round(value * 100) / 100;

export function summarizeNightTelemetry(
  records: readonly NightTelemetryRecord[],
  completedAttempts: ReadonlyMap<string, number>,
): NightTelemetrySummary {
  const official = records.filter(record => completedAttempts.get(`${record.battleId}|${record.seat}`) === record.attempt);
  const sorted = official.map(record => record.latencyMs).sort((x, y) => x - y);
  const median =
    sorted.length === 0 ? 0 : sorted.length % 2 === 1 ? sorted[Math.floor(sorted.length / 2)]! : (sorted[sorted.length / 2 - 1]! + sorted[sorted.length / 2]!) / 2;
  const decisionSources: Record<string, number> = {};
  const errors: Record<string, number> = {};
  for (const record of official) {
    decisionSources[record.source] = (decisionSources[record.source] ?? 0) + 1;
    if (record.reason) errors[record.reason] = (errors[record.reason] ?? 0) + 1;
  }
  return {
    officialDecisions: official.length,
    recordedDecisions: records.length,
    decisionSources,
    fallbacks: official.filter(record => record.fallbackUsed).length,
    deadlineMisses: official.filter(record => record.timedOut).length,
    errors,
    latency: {
      decisions: sorted.length,
      medianMs: round2(median),
      p95Ms: round2(sorted.length === 0 ? 0 : sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]!),
      maxMs: round2(sorted[sorted.length - 1] ?? 0),
    },
  };
}

// ---------------------------------------------------------------------------
// Battle driver shared by the three phases
// ---------------------------------------------------------------------------

const mean = (values: number[]): number => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
const unbounded = (diffs: number[]): Interval =>
  diffs.length > 0 ? pairedInterval(diffs) : { n: 0, mean: 0, lower: -Infinity, upper: Infinity };

interface ArmRun {
  batchId: string;
  manifest: BatchManifest;
  rows: BattleRow[];
}

interface TeamPhaseResult {
  pilotPolicyId: string;
  pilotVersion: string;
  devTable: Array<{ teamId: string; meanScore: number; battles: number; complete: boolean }>;
  incumbentTeamId: string;
  champion: { id: string; hash: string; screen: ReturnType<typeof screenTeam>; searchScore: number };
  final: {
    opponent: { policyId: string; teamId: string };
    candidateBatchId: string;
    incumbentBatchId: string;
    complete: boolean;
    candidateMean: number;
    incumbentMean: number;
    diff: Interval;
    problems: ReturnType<typeof compareArms>['problems'];
    counts: ReturnType<typeof compareArms>['counts'];
    deadlineMisses: number;
  };
  championPromoted: boolean;
  frozenTeamId: string;
}

interface MctsPhaseResult {
  available: boolean;
  reason: string | null;
  moduleKeys: string[];
  candidatePolicyId: string | null;
  candidatePolicyVersion: string | null;
  incumbentPolicyId: string;
  smoke: { reproduced: boolean | null; legal: boolean | null; error: string | null };
  cells: Array<{
    cellId: string;
    candidateBatchId: string;
    incumbentBatchId: string;
    candidateMean: number;
    incumbentMean: number;
    diff: Interval;
    complete: boolean;
  }>;
  pooled: { diff: Interval; pairs: number; expectedPairs: number; deadlineMisses: number };
  promoted: boolean;
}

interface TransferPhaseResult {
  frozen: { teamId: string; teamHash: string; policyId: string; policyVersion: string };
  incumbent: { teamId: string; teamHash: string; policyId: string; policyVersion: string };
  identicalToIncumbent: boolean;
  upstreamRandomPlayerAI: {
    available: boolean;
    detail: string;
    source: string;
    instancesCreated: number;
    receiveRequestCalls: number;
    upstreamChoicesCaptured: number;
  };
  opponents: Array<{
    label: string;
    policyId: string;
    teamId: string;
    independent: boolean;
    frozenBatchId: string;
    incumbentBatchId: string | null;
    frozenMean: number;
    incumbentMean: number | null;
    diff: Interval | null;
    complete: boolean;
    battles: number;
    wins: number;
    losses: number;
    ties: number;
  }>;
  pooled: { diff: Interval | null; pairs: number; deadlineMisses: number };
  promoted: boolean;
  weakestOpponent: string | null;
}

class NightDriver {
  private readonly decisionIndex = new Map<string, number>();

  constructor(
    private readonly store: ResultsStore,
    private readonly plan: NightPlan,
    private readonly teams: Record<string, TeamRef>,
    private readonly latencyPath: string,
  ) {}

  private telemetryRecords(): NightTelemetryRecord[] {
    if (!existsSync(this.latencyPath)) return [];
    return readFileSync(this.latencyPath, 'utf8')
      .split('\n')
      .filter(line => line.trim().length > 0)
      .map(line => JSON.parse(line) as NightTelemetryRecord);
  }

  cellSummary(batchIds: string[], armPolicyId: string) {
    const completedAttempts = new Map<string, number>();
    const batchStatus: Record<string, ReturnType<ResultsStore['summary']>> = {};
    const failedBattles: Array<{ battleId: string; error: string | null }> = [];
    for (const batchId of batchIds) {
      batchStatus[batchId] = this.store.summary(batchId);
      const manifest = this.store.getManifest(batchId);
      for (const row of this.store.allBattles(batchId)) {
        if (row.status !== 'completed' || !manifest) {
          if (row.status !== 'completed') failedBattles.push({ battleId: row.id, error: row.error });
          continue;
        }
        const seat = pilotSideFromManifestBattle(manifest.battles[row.index]!, armPolicyId);
        if (seat) completedAttempts.set(`${row.id}|${seat}`, row.attempts);
      }
    }
    return { completedAttempts, batchStatus, failedBattles };
  }

  telemetryFor(phase: string, arm: string, batchIds: string[], armPolicyId: string): NightTelemetrySummary {
    const { completedAttempts } = this.cellSummary(batchIds, armPolicyId);
    return summarizeNightTelemetry(
      this.telemetryRecords().filter(record => record.phase === phase && record.arm === arm),
      completedAttempts,
    );
  }

  private wrapFor(phase: string, armLabel: string) {
    return (policy: Policy, player: 'p1' | 'p2', battle: { id: string }, attempt: number): Policy => {
      const named = (battle as { p1?: { name?: string }; p2?: { name?: string } });
      const pilotSide = named.p1?.name === 'Pilot' ? 'p1' : named.p2?.name === 'Pilot' ? 'p2' : null;
      if (player !== pilotSide) return policy;
      return withDeadline(policy, {
        deadlineMs: this.plan.deadlineMs,
        fallback: positionalHeuristic.create(987654321),
        onDecision: record => {
          const key = `${battle.id}|${player}|${attempt}`;
          const next = (this.decisionIndex.get(key) ?? 0) + 1;
          this.decisionIndex.set(key, next);
          const hinted = (policy as { lastSource?: unknown }).lastSource;
          const source = record.fallbackUsed
            ? 'fallback'
            : typeof hinted === 'string'
              ? hinted === 'only-legal' ? 'forced' : hinted
              : policy.id === INCUMBENT_POLICY_ID ? INCUMBENT_POLICY_ID : record.source;
          appendFileSync(this.latencyPath, `${JSON.stringify({
            phase, arm: armLabel, battleId: battle.id, attempt, decisionIndex: next, seat: player,
            source, reason: record.reason, timedOut: record.timedOut, fallbackUsed: record.fallbackUsed,
            latencyMs: record.latencyMs, actionId: record.actionId,
          } satisfies NightTelemetryRecord)}\n`);
        },
      });
    };
  }

  async runArm(options: {
    phase: string;
    armLabel: string;
    batchId: string;
    experimentId: string;
    pairs: number;
    baseSeed: number;
    pilotTeam: TeamRef;
    pilotPolicyId: string;
    opponentPolicyId: string;
    opponentTeam: TeamRef;
  }): Promise<ArmRun> {
    const manifest = buildPairedManifest({
      batchId: options.batchId,
      experimentId: options.experimentId,
      pairs: options.pairs,
      baseSeed: options.baseSeed,
      workers: this.plan.workers,
      createdAt: this.plan.createdAt,
      p1: { name: 'Pilot', team: options.pilotTeam, policyId: options.pilotPolicyId, policyVersion: policyVersion(options.pilotPolicyId) },
      p2: { name: 'Opponent', team: options.opponentTeam, policyId: options.opponentPolicyId, policyVersion: policyVersion(options.opponentPolicyId) },
    });
    this.store.saveManifest(manifest);
    this.store.ensureBattles(manifest);
    await runBatch({
      store: this.store,
      manifest,
      workers: this.plan.workers,
      battleTimeoutMs: BATTLE_TIMEOUT_MS,
      retryFailed: true,
      wrapPolicy: this.wrapFor(options.phase, options.armLabel),
    });
    return { batchId: options.batchId, manifest, rows: this.store.allBattles(options.batchId) };
  }

  /** Mean pilot-role score per complete side-swapped pair for one arm's rows. */
  private pairScores(rows: BattleRow[], pilotPolicyId: string): { scores: number[]; failed: number } {
    const byPair = new Map<number, number[]>();
    let failed = 0;
    for (const row of rows) {
      if (row.status !== 'completed' || !row.result) { failed++; continue; }
      const pairIndex = Math.floor(row.index / 2);
      byPair.set(pairIndex, [...(byPair.get(pairIndex) ?? []), pilotScore(row, pilotPolicyId)]);
    }
    const scores = [...byPair.entries()]
      .filter(([, values]) => values.length === 2)
      .sort(([a], [b]) => a - b)
      .map(([, values]) => mean(values));
    return { scores, failed };
  }

  async runTeamPhase(): Promise<TeamPhaseResult> {
    const plan = this.plan;
    const pilotId = plan.teamPilotPolicyId;
    const searchOpponent = this.teams.offense!;
    const greedyVersion = policyVersion('greedy-damage');

    const evaluateVs = (team: TeamRef, opponent: TeamRef, o: { batchId: string; experimentId: string; pairs: number; baseSeed: number }) =>
      this.runArm({
        phase: 'team', armLabel: pilotId, pilotPolicyId: pilotId,
        pilotTeam: team, opponentPolicyId: 'greedy-damage', opponentTeam: opponent, ...o,
      });

    // Development freeze: strongest curated team under the incumbent pilot.
    const devTable: TeamPhaseResult['devTable'] = [];
    for (const team of Object.values(this.teams)) {
      const { rows } = await evaluateVs(team, searchOpponent, {
        batchId: `night-ts-dev-${team.id}__vs__offense`,
        experimentId: `night-ts-dev-${team.id}-vs-offense`,
        pairs: plan.teamDevPairs,
        baseSeed: plan.teamDevSeed,
      });
      const { scores, failed } = this.pairScores(rows, pilotId);
      devTable.push({ teamId: team.id, meanScore: mean(scores), battles: rows.length, complete: failed === 0 && scores.length === plan.teamDevPairs });
    }
    const frozen = devTable.filter(e => e.complete).sort((a, b) => b.meanScore - a.meanScore || a.teamId.localeCompare(b.teamId))[0];
    if (!frozen) throw new Error('team dev freeze incomplete: no curated team completed its dev schedule');
    const incumbentTeam = this.teams[frozen.teamId]!;

    // Evolutionary search under the frozen incumbent pilot.
    const asRef = (candidate: TeamCandidate): TeamRef => ({ id: candidate.id, text: candidate.text, hash: candidate.hash, source: 'night-generated' });
    const pools = defaultPools();
    const result = await evolveTeams({
      seed: plan.teamEvolutionSeed,
      populationSize: plan.teamPopulation,
      generations: plan.teamGenerations,
      survivors: plan.teamSurvivors,
      minDistinctMutations: 5,
      initial: Object.values(this.teams).map(t => t.text),
      pools,
      evaluate: async (candidate, generation) => {
        const { rows } = await evaluateVs(asRef(candidate), searchOpponent, {
          batchId: `night-ts-g${generation}-${candidate.id}`,
          experimentId: `night-team-g${generation}`,
          pairs: plan.teamEvalPairs,
          baseSeed: 28500 + generation,
        });
        const { scores } = this.pairScores(rows, pilotId);
        return mean(scores) + screenTeam(candidate.text).score / 1e6;
      },
    });
    const champion = result.champion.candidate;
    const championRef = asRef(champion);
    mkdirSync(dirname(this.latencyPath), { recursive: true });
    writeFileSync(join(dirname(this.latencyPath), 'team-champion.txt'), champion.text);

    // Separate frozen final: champion vs frozen incumbent, fresh schedule.
    const finalOpponent = this.teams.stall!;
    const candidateArm = await this.runArm({
      phase: 'team-final', armLabel: 'champion', batchId: `night-ts-final-${champion.id}`,
      experimentId: 'night-team-final', pairs: plan.teamFinalPairs, baseSeed: plan.teamFinalSeed,
      pilotTeam: championRef, pilotPolicyId: pilotId, opponentPolicyId: 'greedy-damage', opponentTeam: finalOpponent,
    });
    const incumbentArm = await this.runArm({
      phase: 'team-final', armLabel: 'incumbent', batchId: `night-ts-final-${incumbentTeam.id}`,
      experimentId: 'night-team-final', pairs: plan.teamFinalPairs, baseSeed: plan.teamFinalSeed,
      pilotTeam: incumbentTeam, pilotPolicyId: pilotId, opponentPolicyId: 'greedy-damage', opponentTeam: finalOpponent,
    });
    const comparison = compareArms(candidateArm.rows, incumbentArm.rows, {
      candidateManifest: candidateArm.manifest, incumbentManifest: incumbentArm.manifest, pilotPolicyId: pilotId,
    });
    const candidateTelemetry = this.telemetryFor('team-final', 'champion', [candidateArm.batchId], pilotId);
    const championPromoted = isPromoted({
      complete: comparison.complete, diffs: comparison.diffs,
      deadlineMisses: candidateTelemetry.deadlineMisses, expectedPairs: plan.teamFinalPairs,
    });

    return {
      pilotPolicyId: pilotId,
      pilotVersion: policyVersion(pilotId),
      devTable,
      incumbentTeamId: incumbentTeam.id,
      champion: { id: champion.id, hash: champion.hash, screen: screenTeam(champion.text), searchScore: result.champion.score },
      final: {
        opponent: { policyId: 'greedy-damage', teamId: finalOpponent.id },
        candidateBatchId: candidateArm.batchId,
        incumbentBatchId: incumbentArm.batchId,
        complete: comparison.complete,
        candidateMean: mean(comparison.pairs.map(p => p.candidateScore)),
        incumbentMean: mean(comparison.pairs.map(p => p.incumbentScore)),
        diff: unbounded(comparison.diffs),
        problems: comparison.problems,
        counts: comparison.counts,
        deadlineMisses: candidateTelemetry.deadlineMisses,
      },
      championPromoted,
      frozenTeamId: championPromoted ? champion.hash : incumbentTeam.id,
    };
    void greedyVersion;
  }

  async runMctsPhase(): Promise<MctsPhaseResult> {
    const plan = this.plan;
    const mod = await loadMctsModule();
    const resolved = resolveMctsFactory(mod);
    const base: MctsPhaseResult = {
      available: false, reason: null, moduleKeys: [],
      candidatePolicyId: null, candidatePolicyVersion: null,
      incumbentPolicyId: INCUMBENT_POLICY_ID,
      smoke: { reproduced: null, legal: null, error: null },
      cells: [],
      pooled: { diff: unbounded([]), pairs: 0, expectedPairs: plan.mctsPairsPerCell * plan.mctsPilotTeams.length, deadlineMisses: 0 },
      promoted: false,
    };
    if (!resolved) {
      return { ...base, reason: 'src/policies/mcts.ts createMcts(seed) not available at run time; incumbent retained without a paired claim' };
    }
    if (!POLICY_FACTORIES[resolved.policyId]) {
      POLICY_FACTORIES[resolved.policyId] = { id: resolved.policyId, version: resolved.version, create: resolved.create };
    }
    base.available = true;
    base.moduleKeys = resolved.moduleKeys;
    base.candidatePolicyId = resolved.policyId;
    base.candidatePolicyVersion = resolved.version;

    // Reproducibility smoke: same seed -> same choice on a synthetic request.
    try {
      const obs = {
        battleId: 'night-mcts-smoke', turn: 1, player: 'p1', format: 'gen9ou', requestType: 'move',
        self: { active: [], bench: [], roster: [] }, opponent: { active: [], revealed: [] },
        field: { weather: '', terrain: '', sides: { p1: [], p2: [] } }, history: [],
      } as unknown as Observation;
      const legal: LegalAction[] = [
        { id: 'move:1', kind: 'move', choice: 'move 1', label: 'move 1' },
        { id: 'move:2', kind: 'move', choice: 'move 2', label: 'move 2' },
        { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'switch 2', targetIndex: 2 },
      ];
      const first = await resolved.create(424242).choose(obs, legal);
      const second = await resolved.create(424242).choose(obs, legal);
      base.smoke = {
        reproduced: first.id === second.id,
        legal: legal.some(a => a.id === first.id),
        error: null,
      };
    } catch (error) {
      base.smoke = { reproduced: null, legal: null, error: error instanceof Error ? error.message : String(error) };
    }

    const opponentTeam = this.teams[plan.mctsOpponent.teamId]!;
    const cells: MctsPhaseResult['cells'] = [];
    const pooledDiffs: number[] = [];
    let allComplete = true;
    const candidateBatches: string[] = [];
    for (const pilotTeamId of plan.mctsPilotTeams) {
      const cellId = `${pilotTeamId}-vs-${plan.mctsOpponent.policyId}-${plan.mctsOpponent.teamId}`;
      const pilotTeam = this.teams[pilotTeamId]!;
      const incumbentArm = await this.runArm({
        phase: 'mcts', armLabel: INCUMBENT_POLICY_ID, batchId: `night-mcts-${INCUMBENT_POLICY_ID}__${cellId}`,
        experimentId: `night-mcts-${cellId}`, pairs: plan.mctsPairsPerCell, baseSeed: plan.mctsSeed,
        pilotTeam, pilotPolicyId: INCUMBENT_POLICY_ID,
        opponentPolicyId: plan.mctsOpponent.policyId, opponentTeam,
      });
      const candidateArm = await this.runArm({
        phase: 'mcts', armLabel: resolved.policyId, batchId: `night-mcts-${resolved.policyId}__${cellId}`,
        experimentId: `night-mcts-${cellId}`, pairs: plan.mctsPairsPerCell, baseSeed: plan.mctsSeed,
        pilotTeam, pilotPolicyId: resolved.policyId,
        opponentPolicyId: plan.mctsOpponent.policyId, opponentTeam,
      });
      candidateBatches.push(candidateArm.batchId);
      const comparison = compareArms(candidateArm.rows, incumbentArm.rows, {
        candidateManifest: candidateArm.manifest, incumbentManifest: incumbentArm.manifest,
        pilotPolicyId: INCUMBENT_POLICY_ID, candidatePolicyId: resolved.policyId,
      });
      if (!comparison.complete) allComplete = false;
      pooledDiffs.push(...comparison.diffs);
      cells.push({
        cellId,
        candidateBatchId: candidateArm.batchId,
        incumbentBatchId: incumbentArm.batchId,
        candidateMean: mean(comparison.pairs.map(p => p.candidateScore)),
        incumbentMean: mean(comparison.pairs.map(p => p.incumbentScore)),
        diff: unbounded(comparison.diffs),
        complete: comparison.complete,
      });
    }
    const candidateTelemetry = this.telemetryFor('mcts', resolved.policyId, candidateBatches, resolved.policyId);
    const expectedPairs = plan.mctsPairsPerCell * plan.mctsPilotTeams.length;
    const promoted = isPromoted({
      complete: allComplete, diffs: pooledDiffs,
      deadlineMisses: candidateTelemetry.deadlineMisses, expectedPairs,
    });
    return {
      ...base,
      cells,
      pooled: { diff: unbounded(pooledDiffs), pairs: pooledDiffs.length, expectedPairs, deadlineMisses: candidateTelemetry.deadlineMisses },
      promoted,
    };
  }

  async runTransferPhase(frozen: {
    team: TeamRef;
    policyId: string;
    policyVersion: string;
  }, incumbent: { team: TeamRef; policyId: string }): Promise<TransferPhaseResult> {
    const plan = this.plan;
    if (!POLICY_FACTORIES[SHOWDOWN_RANDOM_POLICY_ID]) {
      POLICY_FACTORIES[SHOWDOWN_RANDOM_POLICY_ID] = showdownRandomUpstreamFactory;
    }
    const upstreamStatsBefore = getShowdownRandomCallStats();
    const upstream = await probeUpstreamRandomPlayerAI();
    const identical =
      frozen.policyId === incumbent.policyId && frozen.team.hash === incumbent.team.hash;

    const opponents: TransferPhaseResult['opponents'] = [];
    const pooledDiffs: number[] = [];
    let allComplete = true;
    const frozenBatches: string[] = [];
    let frozenDeadlineMisses = 0;

    for (const opponent of plan.transferOpponents) {
      const opponentTeam = this.teams[opponent.teamId]!;
      const frozenArm = await this.runArm({
        phase: 'transfer', armLabel: 'frozen', batchId: `night-transfer-frozen__vs__${opponent.label}`,
        experimentId: `night-transfer-vs-${opponent.label}`, pairs: plan.transferPairs, baseSeed: plan.transferSeed,
        pilotTeam: frozen.team, pilotPolicyId: frozen.policyId,
        opponentPolicyId: opponent.policyId, opponentTeam,
      });
      frozenBatches.push(frozenArm.batchId);
      const frozenTelemetry = this.telemetryFor('transfer', 'frozen', [frozenArm.batchId], frozen.policyId);
      frozenDeadlineMisses += frozenTelemetry.deadlineMisses;

      let incumbentArm: ArmRun | null = null;
      let comparison: ReturnType<typeof compareArms> | null = null;
      if (!identical) {
        incumbentArm = await this.runArm({
          phase: 'transfer', armLabel: 'incumbent', batchId: `night-transfer-incumbent__vs__${opponent.label}`,
          experimentId: `night-transfer-vs-${opponent.label}`, pairs: plan.transferPairs, baseSeed: plan.transferSeed,
          pilotTeam: incumbent.team, pilotPolicyId: incumbent.policyId,
          opponentPolicyId: opponent.policyId, opponentTeam,
        });
        comparison = compareArms(frozenArm.rows, incumbentArm.rows, {
          candidateManifest: frozenArm.manifest, incumbentManifest: incumbentArm.manifest,
          pilotPolicyId: incumbent.policyId, candidatePolicyId: frozen.policyId,
        });
        if (!comparison.complete) allComplete = false;
        pooledDiffs.push(...comparison.diffs);
      }

      const { scores, failed } = this.pairScores(frozenArm.rows, frozen.policyId);
      const wins = frozenArm.rows.filter(r => r.status === 'completed' && r.result && pilotScore(r, frozen.policyId) === 1).length;
      const ties = frozenArm.rows.filter(r => r.status === 'completed' && r.result?.winner === 'tie').length;
      const losses = frozenArm.rows.filter(r => r.status === 'completed').length - wins - ties;
      opponents.push({
        label: opponent.label,
        policyId: opponent.policyId,
        teamId: opponent.teamId,
        independent: opponent.independent,
        frozenBatchId: frozenArm.batchId,
        incumbentBatchId: incumbentArm?.batchId ?? null,
        frozenMean: mean(scores),
        incumbentMean: comparison ? mean(comparison.pairs.map(p => p.incumbentScore)) : null,
        diff: comparison ? unbounded(comparison.diffs) : null,
        complete: comparison ? comparison.complete : failed === 0 && scores.length === plan.transferPairs,
        battles: frozenArm.rows.length,
        wins, losses, ties,
      });
      if (!comparison && opponents[opponents.length - 1]!.complete === false) allComplete = false;
    }

    const weakest = opponents.length > 0
      ? opponents.reduce((a, b) => (b.frozenMean < a.frozenMean ? b : a)).label
      : null;
    const promoted = !identical && isPromoted({
      complete: allComplete, diffs: pooledDiffs,
      deadlineMisses: frozenDeadlineMisses, expectedPairs: plan.transferPairs * plan.transferOpponents.length,
    });

    return {
      frozen: { teamId: frozen.team.id, teamHash: frozen.team.hash, policyId: frozen.policyId, policyVersion: frozen.policyVersion },
      incumbent: { teamId: incumbent.team.id, teamHash: incumbent.team.hash, policyId: incumbent.policyId, policyVersion: policyVersion(incumbent.policyId) },
      identicalToIncumbent: identical,
      upstreamRandomPlayerAI: {
        ...upstream,
        source: SHOWDOWN_RANDOM_SOURCE,
        // Delta over this transfer phase: proof the pinned upstream class was
        // instantiated and called receiveRequest during these battles.
        instancesCreated: getShowdownRandomCallStats().instancesCreated - upstreamStatsBefore.instancesCreated,
        receiveRequestCalls: getShowdownRandomCallStats().receiveRequestCalls - upstreamStatsBefore.receiveRequestCalls,
        upstreamChoicesCaptured:
          getShowdownRandomCallStats().upstreamChoicesCaptured - upstreamStatsBefore.upstreamChoicesCaptured,
      },
      opponents,
      pooled: {
        diff: identical ? null : unbounded(pooledDiffs),
        pairs: identical ? 0 : pooledDiffs.length,
        deadlineMisses: frozenDeadlineMisses,
      },
      promoted,
      weakestOpponent: weakest,
    };
  }
}

function loadFrozenTransferInputs(outDir: string, teams: Record<string, TeamRef>): {
  team: TeamRef;
  policyId: string;
  policyVersion: string;
} | null {
  const teamPath = join(outDir, 'team-phase.json');
  const mctsPath = join(outDir, 'mcts-phase.json');
  if (!existsSync(teamPath) || !existsSync(mctsPath)) return null;
  const teamPhase = JSON.parse(readFileSync(teamPath, 'utf8')) as TeamPhaseResult;
  const mctsPhase = JSON.parse(readFileSync(mctsPath, 'utf8')) as MctsPhaseResult;
  let team: TeamRef;
  if (teamPhase.championPromoted) {
    const text = readFileSync(join(outDir, 'team-champion.txt'), 'utf8');
    team = { id: teamPhase.champion.id, text, hash: hashTeam(text), source: join(outDir, 'team-champion.txt') };
    const validation = validateTeamText(text, 'gen9ou', team.source);
    if (!validation.legal) throw new Error(`frozen champion team ${team.source} is illegal: ${validation.problems.join('; ')}`);
  } else {
    team = teams[teamPhase.incumbentTeamId]!;
  }
  return {
    team,
    policyId: mctsPhase.promoted && mctsPhase.candidatePolicyId ? mctsPhase.candidatePolicyId : INCUMBENT_POLICY_ID,
    policyVersion: mctsPhase.promoted && mctsPhase.candidatePolicyVersion ? mctsPhase.candidatePolicyVersion : policyVersion(INCUMBENT_POLICY_ID),
  };
}

async function main(argv: string[] = process.argv.slice(2)): Promise<number> {
  let args: ReturnType<typeof parseNightArgs>;
  try {
    args = parseNightArgs(argv);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 2;
  }
  const outDir = args.outDir;
  const teams: Record<string, TeamRef> = {
    offense: loadTeamRef('offense', 'data/teams/curated/offense.txt'),
    balance: loadTeamRef('balance', 'data/teams/curated/balance.txt'),
    stall: loadTeamRef('stall', 'data/teams/curated/stall.txt'),
  };
  for (const team of Object.values(teams)) {
    const validation = validateTeamText(team.text, 'gen9ou', team.source);
    if (!validation.legal) {
      console.error(`illegal team ${team.source}: ${validation.problems.join('; ')}`);
      return 2;
    }
  }
  mkdirSync(outDir, { recursive: true });
  const desired = buildNightPlan({
    teamHashes: Object.fromEntries(Object.entries(teams).map(([id, t]) => [id, t.hash])),
    deadlineMs: args.deadlineMs,
    workers: args.workers,
    transferSeed: args.transferSeed,
  });
  let plan: NightPlan;
  try {
    plan = freezeNightRunConfig(join(outDir, 'night-run-config.json'), desired);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 2;
  }
  if (!POLICY_FACTORIES[SHOWDOWN_RANDOM_POLICY_ID]) {
    POLICY_FACTORIES[SHOWDOWN_RANDOM_POLICY_ID] = showdownRandomUpstreamFactory;
  }

  const store = new ResultsStore(join(outDir, 'pokeshow.sqlite'));
  const latencyPath = join(outDir, 'night-latency.jsonl');
  const driver = new NightDriver(store, plan, teams, latencyPath);
  try {
    let teamResult: TeamPhaseResult | null = null;
    let mctsResult: MctsPhaseResult | null = null;

    if (args.phase === 'all' || args.phase === 'team') {
      teamResult = await driver.runTeamPhase();
      writeFileSync(join(outDir, 'team-phase.json'), `${JSON.stringify(teamResult, null, 2)}\n`);
      console.log(
        `8C.4 team: dev incumbent=${teamResult.incumbentTeamId} champion=${teamResult.champion.id} ` +
        `final candidate=${teamResult.final.candidateMean.toFixed(3)} incumbent=${teamResult.final.incumbentMean.toFixed(3)} ` +
        `diff ${teamResult.final.diff.mean >= 0 ? '+' : ''}${teamResult.final.diff.mean.toFixed(3)} ` +
        `[${teamResult.final.diff.lower.toFixed(3)}, ${teamResult.final.diff.upper.toFixed(3)}] promoted=${teamResult.championPromoted} complete=${teamResult.final.complete}`,
      );
    }

    if (args.phase === 'all' || args.phase === 'mcts') {
      mctsResult = await driver.runMctsPhase();
      writeFileSync(join(outDir, 'mcts-phase.json'), `${JSON.stringify(mctsResult, null, 2)}\n`);
      if (mctsResult.available) {
        console.log(
          `8B.3 mcts (${mctsResult.candidatePolicyId}@${mctsResult.candidatePolicyVersion}) vs ${INCUMBENT_POLICY_ID}: ` +
          `pooled pairs=${mctsResult.pooled.pairs} diff ${mctsResult.pooled.diff.mean >= 0 ? '+' : ''}${mctsResult.pooled.diff.mean.toFixed(3)} ` +
          `[${mctsResult.pooled.diff.lower.toFixed(3)}, ${mctsResult.pooled.diff.upper.toFixed(3)}] promoted=${mctsResult.promoted} ` +
          `smoke=${JSON.stringify(mctsResult.smoke)} deadlineMisses=${mctsResult.pooled.deadlineMisses}`,
        );
        for (const cell of mctsResult.cells) {
          console.log(`  ${cell.cellId}: candidate=${cell.candidateMean.toFixed(3)} incumbent=${cell.incumbentMean.toFixed(3)} complete=${cell.complete}`);
        }
      } else {
        console.log(`8B.3 mcts: unavailable (${mctsResult.reason}); incumbent ${INCUMBENT_POLICY_ID} retained`);
      }
    }

    if (args.phase === 'all' || args.phase === 'transfer') {
      let frozen: { team: TeamRef; policyId: string; policyVersion: string };
      let incumbentTeam: TeamRef;
      if (teamResult && mctsResult) {
        incumbentTeam = teams[teamResult.incumbentTeamId]!;
        const team = teamResult.championPromoted
          ? { id: teamResult.champion.id, text: readFileSync(join(outDir, 'team-champion.txt'), 'utf8'), hash: teamResult.champion.hash, source: 'night-generated' }
          : incumbentTeam;
        frozen = {
          team,
          policyId: mctsResult.promoted && mctsResult.candidatePolicyId ? mctsResult.candidatePolicyId : INCUMBENT_POLICY_ID,
          policyVersion: mctsResult.promoted && mctsResult.candidatePolicyVersion ? mctsResult.candidatePolicyVersion : policyVersion(INCUMBENT_POLICY_ID),
        };
      } else {
        const loaded = loadFrozenTransferInputs(outDir, teams);
        if (!loaded) {
          console.error('transfer phase needs frozen team+mcts phases first; run --phase team and --phase mcts (or --phase all)');
          return 2;
        }
        frozen = loaded;
        const teamPhase = JSON.parse(readFileSync(join(outDir, 'team-phase.json'), 'utf8')) as TeamPhaseResult;
        incumbentTeam = teams[teamPhase.incumbentTeamId]!;
        // A promoted MCTS pilot must be (re)registered in this process.
        if (frozen.policyId !== INCUMBENT_POLICY_ID && !POLICY_FACTORIES[frozen.policyId]) {
          const resolved = resolveMctsFactory(await loadMctsModule());
          if (resolved) POLICY_FACTORIES[resolved.policyId] = { id: resolved.policyId, version: resolved.version, create: resolved.create };
        }
      }
      const transfer = await driver.runTransferPhase(frozen, { team: incumbentTeam, policyId: INCUMBENT_POLICY_ID });
      writeFileSync(join(outDir, 'transfer-phase.json'), `${JSON.stringify(transfer, null, 2)}\n`);
      console.log(
        `8D transfer frozen=${frozen.policyId}@${frozen.policyVersion} team=${transfer.frozen.teamId} identicalToIncumbent=${transfer.identicalToIncumbent} promoted=${transfer.promoted} weakest=${transfer.weakestOpponent}`,
      );
      for (const opponent of transfer.opponents) {
        console.log(
          `  vs ${opponent.label} (${opponent.policyId}/${opponent.teamId}${opponent.independent ? ', independent' : ''}): ` +
          `score=${opponent.frozenMean.toFixed(3)} W${opponent.wins}-L${opponent.losses}-T${opponent.ties} complete=${opponent.complete}` +
          (opponent.diff ? ` diff ${opponent.diff.mean >= 0 ? '+' : ''}${opponent.diff.mean.toFixed(3)} [${opponent.diff.lower.toFixed(3)}, ${opponent.diff.upper.toFixed(3)}]` : ''),
        );
      }
      console.log(
        `upstream RandomPlayerAI: available=${transfer.upstreamRandomPlayerAI.available} ` +
        `instances=${transfer.upstreamRandomPlayerAI.instancesCreated} receiveRequestCalls=${transfer.upstreamRandomPlayerAI.receiveRequestCalls} ` +
        `choicesCaptured=${transfer.upstreamRandomPlayerAI.upstreamChoicesCaptured} (${transfer.upstreamRandomPlayerAI.detail})`,
      );
    }
    return 0;
  } finally {
    store.close();
  }
}

const entry = process.argv[1];
if (entry && [entry, resolve(entry)].some(candidate => import.meta.url === pathToFileURL(candidate).href)) {
  main()
    .then(code => { process.exitCode = code; })
    .catch(error => {
      console.error(error instanceof Error ? error.message : String(error));
      process.exitCode = 2;
    });
}
