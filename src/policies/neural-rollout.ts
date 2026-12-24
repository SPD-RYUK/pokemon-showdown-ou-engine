import { runBattle } from '../engine/battle.js';
import { deriveBattleSeed, deriveSeed, Prng } from '../engine/prng.js';
import type {
  BattleConfig,
  BattleResult,
  LegalAction,
  Observation,
  PlayerId,
  Policy,
  Winner,
} from '../engine/types.js';
import type { Team } from '../engine/validate.js';
import {
  ACTION_DIM,
  NEURAL_STATE_DIM,
  encodeActions,
  encodeStateFeatures,
} from './neural-features.js';

/**
 * 8C.2/3 self-play generation core (CLI in `scripts/rollout.ts`).
 *
 * Contract (`data/runs/night-interface.md`): JSONL rows
 * `{x, actions, visits, value, battle}` — x fixed F=46, one action row
 * (A=14) per legal action only, visits normalized over legal actions,
 * value the terminal outcome from the row player's perspective in {0,0.5,1}.
 */

/**
 * Concurrent MCTS contract: `createMcts(seed, options?)` from
 * `src/policies/mcts.ts`. Options must pass through untouched — neural
 * evaluator/encoder and budgets ride on it (teacher-guided MCTS).
 */
export type CreateMctsFn = (
  seed: number,
  options?: import('./mcts.js').MctsOptions,
) => Policy & { lastVisits?: Record<string, number> };

export interface RolloutRow {
  source?: 'mcts' | 'onehot';
  x: number[];
  actions: number[][];
  visits: number[];
  value: number;
  battle: string;
}

export interface ChampionSpec {
  label: string;
  create(seed: number): Policy;
}

export interface RolloutTeamRef {
  label: string;
  team: Team;
}

export interface RolloutBattlePlan {
  id: string;
  seed: [number, number, number, number];
  p1: { name: string; teamLabel: string; team: Team; champion: ChampionSpec; policySeed: number };
  p2: { name: string; teamLabel: string; team: Team; champion: ChampionSpec; policySeed: number };
}

export interface SeatStats {
  decisions: number;
  recorded: number;
  /** Move decisions skipped because state features were undefined. */
  skippedUnencodable: number;
  /** Non-move decisions (team/switch/wait) played but never emitted. */
  skippedNonMove: number;
  visitsSourceMcts: number;
  visitsSourceOnehot: number;
}

export interface BattleSummary {
  battle: string;
  winner: Winner;
  turns: number;
  rows: number;
  p1Champion: string;
  p2Champion: string;
  p1Team: string;
  p2Team: string;
  stats: Record<PlayerId, SeatStats>;
}

export interface BattleFailure {
  battle: string;
  error: string;
}

export interface GenerateRolloutsResult {
  rows: RolloutRow[];
  battles: BattleSummary[];
  failures: BattleFailure[];
  /** Battles that finished with no winner: their rows were discarded. */
  discardedBattles: number;
}

const isFiniteNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

export function terminalValueFor(player: PlayerId, winner: Winner): number | null {
  if (winner === null) return null;
  if (winner === 'tie') return 0.5;
  return winner === player ? 1 : 0;
}

/**
 * Normalize a visits record over legal action ids to a distribution summing
 * to 1. Non-legal ids, negatives and non-finite values are ignored; an
 * empty/zero record falls back to one-hot on the chosen action.
 */
export function visitsToDistribution(
  record: Record<string, number> | undefined,
  legalActions: readonly LegalAction[],
  chosen: LegalAction,
): { visits: number[]; source: 'mcts' | 'onehot' } {
  const raw = legalActions.map(action => {
    const v = record?.[action.id];
    return isFiniteNumber(v) && v > 0 ? v : 0;
  });
  const total = raw.reduce((s, v) => s + v, 0);
  if (total > 0) return { visits: raw.map(v => v / total), source: 'mcts' };
  const chosenIndex = legalActions.findIndex(a => a.id === chosen.id);
  const visits = legalActions.map((_, i) => (i === chosenIndex ? 1 : 0));
  return { visits, source: 'onehot' };
}

export function validateRolloutRow(raw: unknown, label = 'row'): RolloutRow {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error(`${label}: row must be an object`);
  }
  const row = raw as Record<string, unknown>;
  if (!Array.isArray(row.x) || row.x.length !== NEURAL_STATE_DIM || !row.x.every(isFiniteNumber)) {
    throw new Error(`${label}: x must be ${NEURAL_STATE_DIM} finite numbers`);
  }
  if (
    !Array.isArray(row.actions) ||
    row.actions.length === 0 ||
    !row.actions.every(a => Array.isArray(a) && a.length === ACTION_DIM && a.every(isFiniteNumber))
  ) {
    throw new Error(`${label}: actions must be a non-empty array of ${ACTION_DIM}-dim finite rows`);
  }
  if (
    !Array.isArray(row.visits) ||
    row.visits.length !== (row.actions as unknown[]).length ||
    !row.visits.every(v => isFiniteNumber(v) && v >= 0)
  ) {
    throw new Error(`${label}: visits must align with actions and be finite >= 0`);
  }
  const sum = (row.visits as number[]).reduce((s, v) => s + v, 0);
  if (Math.abs(sum - 1) > 1e-6) throw new Error(`${label}: visits must sum to 1, got ${sum}`);
  if (!isFiniteNumber(row.value) || row.value < 0 || row.value > 1) {
    throw new Error(`${label}: value must be a finite number in [0, 1]`);
  }
  if (typeof row.battle !== 'string' || row.battle.length === 0) {
    throw new Error(`${label}: battle must be a non-empty string`);
  }
  return {
    ...(row.source === 'mcts' || row.source === 'onehot' ? { source: row.source } : {}),
    x: [...(row.x as number[])],
    actions: (row.actions as number[][]).map(a => [...a]),
    visits: [...(row.visits as number[])],
    value: row.value,
    battle: row.battle,
  };
}

export function formatRolloutRows(rows: readonly RolloutRow[]): string {
  return rows.map((row, i) => JSON.stringify(validateRolloutRow(row, `row ${i + 1}`))).join('\n') + (rows.length ? '\n' : '');
}

export function parseRolloutRows(text: string): RolloutRow[] {
  const rows: RolloutRow[] = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    if (lines[i]!.trim().length === 0) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(lines[i]!);
    } catch {
      throw new Error(`rows:${i + 1}: invalid JSON`);
    }
    rows.push(validateRolloutRow(parsed, `rows:${i + 1}`));
  }
  return rows;
}

interface PendingRow {
  source: 'mcts' | 'onehot';
  player: PlayerId;
  x: number[];
  actions: number[][];
  visits: number[];
}

/** Wraps a seat policy and records emit-eligible decisions. */
export class RecordingPolicy implements Policy {
  readonly id: string;
  readonly version: string;
  readonly stats: SeatStats = {
    decisions: 0,
    recorded: 0,
    skippedUnencodable: 0,
    skippedNonMove: 0,
    visitsSourceMcts: 0,
    visitsSourceOnehot: 0,
  };
  readonly pending: PendingRow[] = [];

  constructor(
    private readonly inner: Policy,
    private readonly player: PlayerId,
  ) {
    this.id = inner.id;
    this.version = inner.version;
  }

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    const chosen = await this.inner.choose(observation, legalActions);
    const legal = legalActions.find(a => a.id === chosen.id);
    if (!legal) {
      throw new Error(
        `RecordingPolicy(${this.player}): policy ${this.inner.id} chose ${chosen.id}, not among legal actions`,
      );
    }
    this.stats.decisions++;
    if (observation.requestType !== 'move') {
      this.stats.skippedNonMove++;
      return legal;
    }
    const x = encodeStateFeatures(observation);
    if (!x) {
      this.stats.skippedUnencodable++;
      return legal;
    }
    // Snapshot visits synchronously: the inner policy may overwrite
    // lastVisits on its next decision.
    const inner = this.inner as Policy & { lastVisits?: Record<string, number>; lastSource?: string | null };
    const record = inner.lastSource === undefined || inner.lastSource === 'mcts' ? inner.lastVisits : undefined;
    const { visits, source } = visitsToDistribution(record, legalActions, legal);
    this.pending.push({ source, player: this.player, x, actions: encodeActions(observation, legalActions), visits });
    this.stats.recorded++;
    if (source === 'mcts') this.stats.visitsSourceMcts++;
    else this.stats.visitsSourceOnehot++;
    return legal;
  }
}

export type RunBattleFn = (config: BattleConfig) => Promise<BattleResult>;

/**
 * Play one battle with recording wrappers and fill terminal values.
 * Battles with no winner (aborted/crashed outcome) emit no rows.
 */
export async function collectRolloutBattle(
  config: BattleConfig,
  runBattleFn: RunBattleFn = runBattle,
): Promise<{ rows: RolloutRow[]; result: BattleResult; stats: Record<PlayerId, SeatStats> }> {
  const recorders: Record<PlayerId, RecordingPolicy> = {
    p1: new RecordingPolicy(config.p1.policy, 'p1'),
    p2: new RecordingPolicy(config.p2.policy, 'p2'),
  };
  const result = await runBattleFn({
    ...config,
    p1: { ...config.p1, policy: recorders.p1 },
    p2: { ...config.p2, policy: recorders.p2 },
  });
  const rows: RolloutRow[] = [];
  for (const player of ['p1', 'p2'] as const) {
    const value = terminalValueFor(player, result.winner);
    if (value === null) continue;
    for (const pending of recorders[player].pending) {
      rows.push({ source: pending.source, x: pending.x, actions: pending.actions, visits: pending.visits, value, battle: config.id });
    }
  }
  return { rows, result, stats: { p1: recorders.p1.stats, p2: recorders.p2.stats } };
}

export interface BuildRolloutPlanOptions {
  battles: number;
  seed: number;
  teams: readonly RolloutTeamRef[];
  champions: readonly ChampionSpec[];
}

/**
 * Seeded schedule: stable ids, independent simulator/policy seeds, team
 * rotation with side swaps on odd battles, and an independent champion
 * draw per seat (the same champion may draw both seats — self-play).
 */
export function buildRolloutPlan(options: BuildRolloutPlanOptions): RolloutBattlePlan[] {
  if (!Number.isInteger(options.battles) || options.battles <= 0) {
    throw new Error(`buildRolloutPlan: battles must be a positive integer, got ${options.battles}`);
  }
  if (options.teams.length === 0) throw new Error('buildRolloutPlan: at least one team is required');
  if (options.champions.length === 0) throw new Error('buildRolloutPlan: at least one champion is required');
  const rng = new Prng(deriveSeed(options.seed, 'rollout-plan'));
  const plan: RolloutBattlePlan[] = [];
  for (let i = 0; i < options.battles; i++) {
    const id = `rollout-${options.seed}-${i}`;
    // Battles come in side-swap pairs over a rotating team matchup:
    // even battle (A vs B), odd battle (B vs A), then the matchup rotates.
    const pairIndex = Math.floor(i / 2) % options.teams.length;
    const first = options.teams[pairIndex]!;
    const second = options.teams[(pairIndex + 1) % options.teams.length]!;
    const swap = i % 2 === 1 && options.teams.length > 1;
    const c1 = rng.pick(options.champions);
    const c2 = rng.pick(options.champions);
    const seat = (champion: ChampionSpec, side: PlayerId, teamRef: RolloutTeamRef) => ({
      champion,
      teamLabel: teamRef.label,
      team: teamRef.team,
      policySeed: deriveSeed(options.seed, id, side, champion.label),
    });
    plan.push({
      id,
      seed: deriveBattleSeed(options.seed, id),
      p1: { name: 'Alpha', ...seat(c1, 'p1', swap ? second : first) },
      p2: { name: 'Bravo', ...seat(c2, 'p2', swap ? first : second) },
    });
  }
  return plan;
}

/**
 * Run a rollout plan sequentially. A battle that throws is reported in
 * `failures` and emits no rows; remaining battles still run. A battle with
 * no winner is counted in `discardedBattles` and emits no rows.
 */
export async function generateRollouts(
  plan: readonly RolloutBattlePlan[],
  options: { runBattleFn?: RunBattleFn } = {},
): Promise<GenerateRolloutsResult> {
  const rows: RolloutRow[] = [];
  const battles: BattleSummary[] = [];
  const failures: BattleFailure[] = [];
  let discardedBattles = 0;

  for (const entry of plan) {
    try {
      const config: BattleConfig = {
        id: entry.id,
        format: 'gen9ou',
        seed: entry.seed,
        p1: { name: entry.p1.name, team: entry.p1.team, policy: entry.p1.champion.create(entry.p1.policySeed) },
        p2: { name: entry.p2.name, team: entry.p2.team, policy: entry.p2.champion.create(entry.p2.policySeed) },
      };
      const collected = await collectRolloutBattle(config, options.runBattleFn);
      if (collected.result.winner === null) {
        discardedBattles++;
        continue;
      }
      rows.push(...collected.rows);
      battles.push({
        battle: entry.id,
        winner: collected.result.winner,
        turns: collected.result.turns,
        rows: collected.rows.length,
        p1Champion: entry.p1.champion.label,
        p2Champion: entry.p2.champion.label,
        p1Team: entry.p1.teamLabel,
        p2Team: entry.p2.teamLabel,
        stats: collected.stats,
      });
    } catch (error) {
      failures.push({ battle: entry.id, error: error instanceof Error ? error.message : String(error) });
    }
  }
  return { rows, battles, failures, discardedBattles };
}

/**
 * Load `createMcts` from the concurrently built `src/policies/mcts.ts`.
 * Dynamic by specifier variable so this file typechecks/runs before that
 * module lands; after integration it resolves to the real factory.
 */
export async function loadCreateMcts(): Promise<CreateMctsFn> {
  const specifier = './mcts.js';
  let mod: { createMcts?: unknown };
  try {
    mod = (await import(/* @vite-ignore */ specifier)) as { createMcts?: unknown };
  } catch (error) {
    throw new Error(
      `MCTS module src/policies/mcts.ts is not available yet (concurrent 8B.3 work): ${String(error)}`,
    );
  }
  if (typeof mod.createMcts !== 'function') {
    throw new Error('src/policies/mcts.ts must export createMcts(seed: number)');
  }
  return mod.createMcts as CreateMctsFn;
}
