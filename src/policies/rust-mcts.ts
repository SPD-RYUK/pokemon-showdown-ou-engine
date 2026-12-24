/**
 * Foul-Play-inspired Multi-World Rust DUCT MCTS Policy (offline/lab only).
 *
 * Bridges player-visible Showdown `Observation` -> sampled hidden opponent
 * worlds (`sampleOpponentTeams` + `buildSearchPosition`) -> `poke-engine`
 * serialized `State` -> persistent in-Rust simultaneous-move DUCT MCTS
 * (`"mcts"` task) -> visit-fraction aggregation across sampled worlds.
 *
 * Strict invariants:
 * - Zero hidden opponent leakage: uses only `Observation` + dated priors.
 * - Fail-closed: any serialization mismatch, worker timeout, crash, or
 *   unmapped Rust action falls back safely to the local `Policy` fallback.
 * - Opt-in offline experiment only; frozen live ladder pilot stays untouched.
 */
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import Showdown from 'pokemon-showdown';
import { deriveBattleSeed, Prng } from '../engine/prng.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../engine/types.js';
import { SIMULATOR_SEARCH_PRIOR } from './search.js';
import { buildSearchPosition, type SearchBattle } from './search-position.js';
import { sampleOpponentTeams } from './search-sets.js';
import { positionalHeuristic } from './positional.js';
import type { Gen5EntityPredictor } from './gen5-entity.js';
import { encodeShowdownObservation } from './gen5-entity-features.js';

const { Dex } = Showdown;

export const DEFAULT_RUST_CUSTOM_BIN = join(
  process.cwd(),
  'rust/target/custom-patch/target/release/pokeshow-rust-trial',
);
export const DEFAULT_RUST_BASELINE_BIN = join(
  process.cwd(),
  'rust/target/release/pokeshow-rust-trial',
);

const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'] as const;
const BOOST_STATS = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'] as const;

const SHOWDOWN_STATUS_TO_POKE: Record<string, string> = {
  '': 'NONE',
  fnt: 'NONE',
  brn: 'BURN',
  slp: 'SLEEP',
  frz: 'FREEZE',
  par: 'PARALYZE',
  psn: 'POISON',
  tox: 'TOXIC',
};

const WEATHER_TO_POKE: Record<string, string> = {
  sunnyday: 'SUN',
  raindance: 'RAIN',
  sandstorm: 'SAND',
  hail: 'HAIL',
  snowscape: 'SNOW',
  snow: 'SNOW',
  desolateland: 'HARSHSUN',
  primordialsea: 'HEAVYRAIN',
};

const TERRAIN_TO_POKE: Record<string, string> = {
  electricterrain: 'ELECTRICTERRAIN',
  psychicterrain: 'PSYCHICTERRAIN',
  mistyterrain: 'MISTYTERRAIN',
  grassyterrain: 'GRASSYTERRAIN',
};

const STAT_TO_PROTO_SUFFIX: Record<string, string> = {
  atk: 'ATK',
  def: 'DEF',
  spa: 'SPA',
  spd: 'SPD',
  spe: 'SPE',
};

export const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
export const pokeId = (value: string): string => value.toUpperCase().replace(/[^A-Z0-9]/g, '');

function clampInt(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo;
  return Math.min(hi, Math.max(lo, Math.trunc(value)));
}

function dummyPokemonString(): string {
  return [
    'PIKACHU', '1',
    'ELECTRIC', 'TYPELESS',
    'ELECTRIC', 'TYPELESS',
    '0', '1',
    'STATIC', 'STATIC',
    'NONE', 'SERIOUS',
    '0;0;0;0;0;0',
    '10', '10', '10', '10', '10',
    'NONE', '0', '0', '6',
    'NONE;true;0', 'NONE;true;0', 'NONE;true;0', 'NONE;true;0',
    'false', 'false', 'ELECTRIC',
  ].join(',');
}

type BattleMon = SearchBattle['p1']['pokemon'][number];

function activeVolatilesForMon(mon: BattleMon): { volatiles: string[]; subHp: number } {
  const rawVols = (mon.volatiles ?? {}) as Record<string, { bestStat?: string; hp?: number } | undefined>;
  const out: string[] = [];
  let subHp = 0;

  if (rawVols.protosynthesis) {
    const suffix = STAT_TO_PROTO_SUFFIX[toId(rawVols.protosynthesis.bestStat ?? '')] ?? 'SPE';
    out.push(`PROTOSYNTHESIS${suffix}`);
  }
  if (rawVols.quarkdrive) {
    const suffix = STAT_TO_PROTO_SUFFIX[toId(rawVols.quarkdrive.bestStat ?? '')] ?? 'SPE';
    out.push(`QUARKDRIVE${suffix}`);
  }
  if (rawVols.substitute) {
    out.push('SUBSTITUTE');
    subHp = clampInt(rawVols.substitute.hp ?? Math.floor(mon.maxhp / 4), 1, Math.max(1, mon.maxhp));
  }
  if (rawVols.saltcure) out.push('SALTCURE');
  if (rawVols.leechseed) out.push('LEECHSEED');
  if (rawVols.taunt) out.push('TAUNT');
  if (rawVols.encore) out.push('ENCORE');
  if (rawVols.confusion) out.push('CONFUSION');
  if (rawVols.flashfire) out.push('FLASHFIRE');
  if (rawVols.unburden) out.push('UNBURDEN');
  if (rawVols.magnetrise) out.push('MAGNETRISE');
  if (rawVols.focusenergy) out.push('FOCUSENERGY');
  if (rawVols.yawn) out.push('YAWN');
  if (rawVols.throatchop) out.push('THROATCHOP');

  return { volatiles: out, subHp };
}

function serializeBattleMon(
  mon: BattleMon,
  disabledMoves?: ReadonlySet<string>,
): string | null {
  const speciesName = mon.species?.name ?? '';
  const species = Dex.species.get(speciesName);
  if (!species.exists) return null;

  const baseSpecies = species.battleOnly ? Dex.species.get(species.baseSpecies) : species;
  const pokeSpecies = pokeId(species.name);
  if (!pokeSpecies || pokeSpecies === 'NONE') return null;

  const level = clampInt(mon.level || 100, 1, 100);
  const currentTypes = (typeof mon.getTypes === 'function' ? mon.getTypes() : species.types)
    .map(t => pokeId(t))
    .filter(Boolean);
  while (currentTypes.length < 2) currentTypes.push('TYPELESS');

  const baseTypes = (baseSpecies.types ?? species.types ?? ['Normal'])
    .map(t => pokeId(t))
    .filter(Boolean);
  while (baseTypes.length < 2) baseTypes.push('TYPELESS');

  const maxhp = clampInt(mon.maxhp || 1, 1, 9999);
  const hp = mon.fainted ? 0 : clampInt(mon.hp, 0, maxhp);

  const ability = pokeId(mon.ability || species.abilities['0'] || 'NONE') || 'NONE';
  const baseAbility = pokeId(mon.baseAbility || ability) || ability;

  // Foul Play convention: if Booster Energy already activated, clear held item to NONE.
  const vols = (mon.volatiles ?? {}) as Record<string, unknown>;
  const boosterConsumed =
    toId(mon.item ?? '') === 'boosterenergy' &&
    (Boolean(vols.protosynthesis) || Boolean(vols.quarkdrive));
  const item = boosterConsumed || !mon.item ? 'NONE' : pokeId(mon.item) || 'NONE';

  const nature = Dex.natures.get(mon.set?.nature || 'Serious');
  const natureId = nature.exists ? pokeId(nature.name) : 'SERIOUS';
  const evs = STATS.map(stat => clampInt(mon.set?.evs?.[stat] ?? 0, 0, 252)).join(';');

  const stored = (mon.storedStats ?? {}) as Record<string, number>;
  const atk = clampInt(stored.atk ?? 100, 1, 9999);
  const def = clampInt(stored.def ?? 100, 1, 9999);
  const spa = clampInt(stored.spa ?? 100, 1, 9999);
  const spd = clampInt(stored.spd ?? 100, 1, 9999);
  const spe = clampInt(stored.spe ?? 100, 1, 9999);

  const statusKey = mon.fainted ? 'fnt' : String(mon.status ?? '').toLowerCase();
  const status = SHOWDOWN_STATUS_TO_POKE[statusKey] ?? 'NONE';

  const moves: string[] = [];
  for (const slot of (mon.moveSlots ?? []).slice(0, 4)) {
    const moveId = toId(slot.id || slot.move);
    if (!moveId || moveId.startsWith('hiddenpower')) {
      moves.push('NONE;true;0');
      continue;
    }
    const dexMove = Dex.moves.get(slot.move || slot.id);
    if (!dexMove.exists) {
      moves.push('NONE;true;0');
      continue;
    }
    const disabled = Boolean(slot.disabled) || Boolean(disabledMoves?.has(moveId));
    const pp = clampInt(slot.pp ?? dexMove.pp ?? 8, 0, 64);
    moves.push(`${pokeId(dexMove.name)};${disabled};${pp}`);
  }
  while (moves.length < 4) moves.push('NONE;true;0');

  const terastallized = Boolean(mon.terastallized);
  const teraType = pokeId(String(mon.teraType || baseTypes[0] || 'NORMAL')) || 'NORMAL';
  const weight = Number.isFinite(mon.weighthg) && mon.weighthg > 0
    ? mon.weighthg / 10
    : (species.weightkg || 10);

  return [
    pokeSpecies,
    String(level),
    currentTypes[0]!, currentTypes[1]!,
    baseTypes[0]!, baseTypes[1]!,
    String(hp), String(maxhp),
    ability, baseAbility,
    item,
    natureId,
    evs,
    String(atk), String(def), String(spa), String(spd), String(spe),
    status, '0', '0',
    String(weight),
    ...moves,
    'false',
    terastallized ? 'true' : 'false',
    teraType,
  ].join(',');
}

function serializeBattleSide(
  side: SearchBattle['p1'],
  forceSwitch: boolean,
  disabledActiveMoves?: ReadonlySet<string>,
): string | null {
  const activeMon = side.active?.[0] ?? side.pokemon[0];
  const activeIndex = activeMon ? Math.max(0, side.pokemon.indexOf(activeMon)) : 0;

  const mons: string[] = [];
  for (let i = 0; i < 6; i++) {
    const mon = side.pokemon[i];
    if (!mon) {
      mons.push(dummyPokemonString());
      continue;
    }
    const encoded = serializeBattleMon(mon, i === activeIndex ? disabledActiveMoves : undefined);
    if (!encoded) return null;
    mons.push(encoded);
  }

  const conds = side.sideConditions as Record<string, { layers?: number; duration?: number } | undefined>;
  const val = (key: string, useLayers = false): number => {
    const c = conds[key];
    if (!c) return 0;
    return clampInt(useLayers ? (c.layers ?? 1) : (c.duration ?? c.layers ?? 1), 0, 99);
  };
  const sideConditionsStr = [
    val('auroraveil'),
    val('craftyshield'),
    val('healingwish'),
    val('lightscreen'),
    val('luckychant'),
    val('lunardance'),
    val('matblock'),
    val('mist'),
    val('protect'),
    val('quickguard'),
    val('reflect'),
    val('safeguard'),
    val('spikes', true),
    val('stealthrock'),
    val('stickyweb'),
    val('tailwind'),
    0, // toxic_count
    val('toxicspikes', true),
    val('wideguard'),
  ].join(';');

  const { volatiles, subHp } = activeMon ? activeVolatilesForMon(activeMon) : { volatiles: [], subHp: 0 };
  const boosts = (activeMon?.boosts ?? {}) as Record<string, number>;
  const boostList = BOOST_STATS.map(stat => String(clampInt(boosts[stat] ?? 0, -6, 6)));

  return [
    ...mons,
    String(activeIndex),
    sideConditionsStr,
    volatiles.join(':'),
    '0;0;0;0;0;0',
    String(subHp),
    ...boostList,
    '0', '0',
    '0', '0',
    forceSwitch ? 'true' : 'false',
    'NONE',
    'false', 'false', 'false',
    'switch:0',
    'false',
  ].join('=');
}

/**
 * Convert a reconstructed Showdown `SearchBattle` into `poke-engine`'s serialized
 * state string, returning `null` if any active/bench Pokémon cannot be mapped
 * cleanly (fail-closed).
 */
export function battleToPokeState(
  battle: SearchBattle,
  options: {
    forceSwitchSelf?: boolean;
    forceSwitchOpponent?: boolean;
    disabledOwnMoves?: ReadonlySet<string>;
  } = {},
): string | null {
  const s1 = serializeBattleSide(
    battle.p1,
    Boolean(options.forceSwitchSelf ?? battle.p1.activeRequest?.forceSwitch),
    options.disabledOwnMoves,
  );
  const s2 = serializeBattleSide(
    battle.p2,
    Boolean(options.forceSwitchOpponent ?? battle.p2.activeRequest?.forceSwitch),
  );
  if (!s1 || !s2) return null;

  const weatherId = toId(String(battle.field.weather ?? ''));
  const weather = WEATHER_TO_POKE[weatherId] ?? 'NONE';
  const weatherTurns = weather === 'NONE' ? -1 : clampInt((battle.field.weatherState?.duration ?? 5) as number, 0, 99);

  const terrainId = toId(String(battle.field.terrain ?? ''));
  const terrain = TERRAIN_TO_POKE[terrainId] ?? 'NONE';
  const terrainTurns = terrain === 'NONE' ? 0 : clampInt((battle.field.terrainState?.duration ?? 5) as number, 0, 99);

  const tr = battle.field.pseudoWeather?.trickroom as { duration?: number } | undefined;
  const trickRoom = tr ? `true;${clampInt(tr.duration ?? 4, 0, 99)}` : 'false;0';

  return `${s1}/${s2}/${weather};${weatherTurns}/${terrain};${terrainTurns}/${trickRoom}/false`;
}

// ---------------------------------------------------------------------------
// Self-contained persistent JSON-line Rust worker for src/policies/
// ---------------------------------------------------------------------------

interface PendingReq {
  resolve: (results: Map<string, Record<string, unknown>>) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
  expectedIds: Set<string>;
}

class PersistentRustClient {
  private child: ChildProcessWithoutNullStreams | null = null;
  private buffer = '';
  private nextSeq = 1;
  private readonly queue: Array<{ seq: number; req: PendingReq }> = [];
  private closed = false;

  constructor(private readonly binaryPath: string) {}

  private ensureChild(): ChildProcessWithoutNullStreams {
    if (this.closed) throw new Error('rust client closed');
    if (this.child && !this.child.killed && this.child.exitCode === null) return this.child;
    if (!existsSync(this.binaryPath)) throw new Error(`missing rust binary: ${this.binaryPath}`);

    const child = spawn(this.binaryPath, ['--persistent'], { stdio: ['pipe', 'pipe', 'pipe'] });
    this.child = child;
    this.buffer = '';

    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => {
      this.buffer += chunk;
      let nl = this.buffer.indexOf('\n');
      while (nl >= 0) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        nl = this.buffer.indexOf('\n');
        if (!line) continue;
        this.handleLine(line);
      }
    });

    const failAll = (reason: string) => {
      this.child = null;
      while (this.queue.length > 0) {
        const next = this.queue.shift()!;
        clearTimeout(next.req.timer);
        next.req.reject(new Error(reason));
      }
    };

    child.on('error', err => failAll(`rust worker error: ${err.message}`));
    child.on('exit', code => failAll(`rust worker exited (${code ?? 'null'})`));
    child.stdin.on('error', () => {});
    return child;
  }

  private handleLine(line: string): void {
    const head = this.queue.shift();
    if (!head) return;
    clearTimeout(head.req.timer);
    try {
      const parsed = JSON.parse(line) as { seq?: number; error?: string; results?: Array<Record<string, unknown>> };
      if (parsed.seq !== head.seq || parsed.error || !Array.isArray(parsed.results)) {
        head.req.reject(new Error(parsed.error ?? 'malformed rust response'));
        return;
      }
      const map = new Map<string, Record<string, unknown>>();
      for (const r of parsed.results) map.set(String(r.id), r);
      for (const id of head.req.expectedIds) {
        if (!map.has(id)) {
          head.req.reject(new Error(`missing task result ${id}`));
          return;
        }
      }
      head.req.resolve(map);
    } catch (err) {
      head.req.reject(err instanceof Error ? err : new Error(String(err)));
    }
  }

  async runBatch(
    tasks: Array<Record<string, unknown>>,
    timeoutMs: number,
  ): Promise<Map<string, Record<string, unknown>>> {
    const child = this.ensureChild();
    const seq = this.nextSeq++;
    const expectedIds = new Set(tasks.map(t => String(t.id)));
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.queue.findIndex(q => q.seq === seq);
        if (idx >= 0) this.queue.splice(idx, 1);
        this.killChild();
        reject(new Error(`rust mcts batch timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.queue.push({ seq, req: { resolve, reject, timer, expectedIds } });
      try {
        child.stdin.write(`${JSON.stringify({ seq, tasks })}\n`);
      } catch (err) {
        clearTimeout(timer);
        const idx = this.queue.findIndex(q => q.seq === seq);
        if (idx >= 0) this.queue.splice(idx, 1);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private killChild(): void {
    if (!this.child) return;
    try {
      this.child.stdin.end();
      this.child.kill('SIGKILL');
    } catch {
      // Ignore cleanup errors.
    }
    this.child = null;
  }

  async close(): Promise<void> {
    this.closed = true;
    while (this.queue.length > 0) {
      const next = this.queue.shift()!;
      clearTimeout(next.req.timer);
      next.req.reject(new Error('rust client closed'));
    }
    this.killChild();
  }
}

// ---------------------------------------------------------------------------
// Foul-Play-inspired Multi-World Rust DUCT MCTS Policy
// ---------------------------------------------------------------------------

export interface RustMctsOptions {
  binaryPath?: string;
  worlds?: number;
  iterations?: number;
  maxTimeMs?: number;
  batchTimeoutMs?: number;
  fallback?: Policy;
  prior?: Parameters<typeof sampleOpponentTeams>[3];
  entityPredictor?: Gen5EntityPredictor;
  entityPriorWeight?: number;
  encodeObservation?: (obs: Observation, legal: readonly LegalAction[]) => {
    entities: Float32Array;
    global: Float32Array;
    actions: Float32Array;
    mask: Float32Array;
    numActions: number;
  };
}

export interface RustActionEntry {
  action: {
    kind: string;
    moveId?: string;
    tera?: boolean;
    species?: string;
  };
  prob: number;
  q: number;
  visits: number;
}

export function matchRustActionToLegal(
  rustAction: RustActionEntry['action'],
  legalActions: readonly LegalAction[],
  observation?: Observation,
): LegalAction | null {
  if (rustAction.kind === 'move' || rustAction.kind === 'moveTera') {
    const wantTera = rustAction.kind === 'moveTera' || Boolean(rustAction.tera);
    const wantMove = toId(rustAction.moveId ?? '');
    if (!wantMove || wantMove === 'none') return null;
    return (
      legalActions.find(
        a => a.kind === 'move' && Boolean(a.tera) === wantTera && toId(a.moveId ?? '') === wantMove,
      ) ?? null
    );
  }
  if (rustAction.kind === 'switch') {
    const wantSpecies = toId(rustAction.species ?? '');
    if (!wantSpecies || wantSpecies === 'none') return null;
    const ownRoster = observation?.self.roster ?? [
      ...(observation?.self.active ?? []),
      ...(observation?.self.bench ?? []),
    ];
    return (
      legalActions.find(a => {
        if (a.kind !== 'switch') return false;
        const slot = a.targetIndex;
        const mon =
          slot !== undefined
            ? (ownRoster.find(m => m.requestSlot === slot) ?? ownRoster[slot - 1])
            : undefined;
        return toId(mon?.species ?? a.label) === wantSpecies || toId(a.label) === wantSpecies;
      }) ?? null
    );
  }
  return null;
}

export function resolveDefaultRustBinary(): string {
  if (existsSync(DEFAULT_RUST_CUSTOM_BIN)) return DEFAULT_RUST_CUSTOM_BIN;
  return DEFAULT_RUST_BASELINE_BIN;
}

export class RustMctsPolicy implements Policy {
  readonly id = 'rust-mcts';
  readonly version = '1.0.0-custom';

  lastSource: 'rust-mcts' | 'heuristic' | 'fallback' | 'only-legal' | null = null;
  lastRustWorlds = 0;
  lastUnqualifiedWorlds = 0;
  lastRustIterations = 0;
  lastRustComputeMs = 0;
  lastVisitDistribution: Record<string, number> = {};
  lastFallbacks = 0;
  lastNeuralUsed = false;
  lastNeuralMs = 0;

  private readonly rng: Prng;
  private readonly worlds: number;
  private readonly iterations: number;
  private readonly maxTimeMs: number;
  private readonly batchTimeoutMs: number;
  private readonly fallbackPolicy: Policy;
  private readonly prior: Parameters<typeof sampleOpponentTeams>[3];
  private readonly entityPredictor?: Gen5EntityPredictor;
  private readonly entityPriorWeight: number;
  private readonly encodeObs: NonNullable<RustMctsOptions['encodeObservation']>;
  private readonly client: PersistentRustClient;

  constructor(seed: number, options: RustMctsOptions = {}) {
    this.rng = new Prng(seed);
    this.worlds = Math.min(16, Math.max(1, Math.floor(options.worlds ?? 4)));
    this.iterations = Math.max(16, Math.floor(options.iterations ?? 1000));
    this.maxTimeMs = Math.max(10, Math.floor(options.maxTimeMs ?? 250));
    this.batchTimeoutMs = Math.max(200, Math.floor(options.batchTimeoutMs ?? 2500));
    this.fallbackPolicy = options.fallback ?? positionalHeuristic.create(seed ^ 0x9e37);
    this.prior = options.prior ?? SIMULATOR_SEARCH_PRIOR;
    this.entityPredictor = options.entityPredictor;
    this.encodeObs = options.encodeObservation ?? encodeShowdownObservation;
    const w = options.entityPriorWeight ?? 0.25;
    this.entityPriorWeight = Number.isFinite(w) ? Math.min(1, Math.max(0, w)) : 0.25;
    this.client = new PersistentRustClient(options.binaryPath ?? resolveDefaultRustBinary());
  }

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length === 0) throw new Error('RustMctsPolicy requires at least one legal action');
    this.lastRustWorlds = 0;
    this.lastUnqualifiedWorlds = 0;
    this.lastRustIterations = 0;
    this.lastRustComputeMs = 0;
    this.lastNeuralUsed = false;
    this.lastNeuralMs = 0;
    this.lastVisitDistribution = {};

    if (legalActions.length === 1) {
      this.lastSource = 'only-legal';
      return legalActions[0]!;
    }
    if (observation.requestType === 'team' || observation.requestType === 'wait' || !observation.opponent.active[0]) {
      this.lastSource = 'heuristic';
      return await this.fallbackPolicy.choose(observation, legalActions);
    }

    const fallback = async (): Promise<LegalAction> => {
      this.lastFallbacks++;
      this.lastSource = 'fallback';
      return await this.fallbackPolicy.choose(observation, legalActions);
    };

    try {
      const sampled = sampleOpponentTeams(observation, this.rng, this.worlds, this.prior);
      if (!sampled.length) return await fallback();

      // Identify disabled own moves so Choice locks / Taunt / Encore stay exact.
      const enabledMoves = new Set(
        legalActions.filter(a => a.kind === 'move' && a.moveId).map(a => toId(a.moveId!)),
      );
      const activeOwn = observation.self.active[0];
      const disabledOwnMoves = new Set<string>();
      for (const m of activeOwn?.moves ?? []) {
        const mid = toId(m);
        if (mid && !enabledMoves.has(mid)) disabledOwnMoves.add(mid);
      }

      const tasks: Array<Record<string, unknown>> = [];
      for (let w = 0; w < sampled.length; w++) {
        const worldSeed = deriveBattleSeed(this.rng.next(), 'rust-mcts', w);
        try {
          const battle = buildSearchPosition(observation, sampled[w]!, worldSeed);
          const serialized = battleToPokeState(battle, {
            forceSwitchSelf: observation.requestType === 'switch',
            forceSwitchOpponent: false,
            disabledOwnMoves,
          });
          if (!serialized) continue;
          tasks.push({
            id: `w${w}`,
            type: 'mcts',
            seed: (worldSeed[0]! ^ (w + 1)) >>> 0,
            state: serialized,
            iterations: this.iterations,
            maxTimeMs: this.maxTimeMs,
          });
        } catch {
          // Skip unbuildable world.
        }
      }

      if (tasks.length === 0) return await fallback();

      const results = await this.client.runBatch(tasks, this.batchTimeoutMs);

      const visitTotals = new Map<string, number>(legalActions.map(a => [a.id, 0]));
      const qTotals = new Map<string, number>(legalActions.map(a => [a.id, 0]));
      let validWorlds = 0;
      let totalIters = 0;
      let totalComputeMs = 0;

      for (const task of tasks) {
        const res = results.get(String(task.id));
        if (!res || res.error || !Array.isArray(res.s1Policy)) continue;
        // Fail closed: never consume unqualified Rust search outputs (Phase 0 hygiene).
        if (res.searchTargetQualified !== true) {
          this.lastUnqualifiedWorlds++;
          continue;
        }
        const policyEntries = res.s1Policy as RustActionEntry[];
        let mappedAny = false;
        const worldShare = 1 / tasks.length;
        for (const entry of policyEntries) {
          const match = matchRustActionToLegal(entry.action, legalActions, observation);
          if (!match) continue;
          mappedAny = true;
          const curP = visitTotals.get(match.id) ?? 0;
          const curQ = qTotals.get(match.id) ?? 0;
          visitTotals.set(match.id, curP + worldShare * (Number.isFinite(entry.prob) ? entry.prob : 0));
          qTotals.set(match.id, curQ + worldShare * (Number.isFinite(entry.q) ? entry.q : 0));
        }
        if (mappedAny) {
          validWorlds++;
          totalIters += Number(res.iterations ?? 0);
          totalComputeMs += Number(res.computeMs ?? 0);
        }
      }

      if (validWorlds === 0) return await fallback();

      // Normalize Rust visit totals across legal actions, then optionally blend
      // with Gen5EntityNet prior (gracefully degrading to pure Rust on error).
      let rustSum = 0;
      for (const action of legalActions) rustSum += visitTotals.get(action.id) ?? 0;

      if (this.entityPredictor && this.entityPriorWeight > 0 && rustSum > 0) {
        const neuralStart = performance.now();
        try {
          const encoded = this.encodeObs(observation, legalActions);
          const neuralOut = await this.entityPredictor(encoded);
          if (Array.isArray(neuralOut.policy) && neuralOut.policy.length === legalActions.length) {
            const neuralSum = neuralOut.policy.reduce(
              (s, v) => s + (Number.isFinite(v) && v > 0 ? v : 0),
              0,
            );
            if (neuralSum > 0) {
              const w = this.entityPriorWeight;
              for (let i = 0; i < legalActions.length; i++) {
                const action = legalActions[i]!;
                const rustProb = (visitTotals.get(action.id) ?? 0) / rustSum;
                const npRaw = neuralOut.policy[i]!;
                const neuralProb = Number.isFinite(npRaw) && npRaw > 0 ? npRaw / neuralSum : 0;
                visitTotals.set(action.id, (1 - w) * rustProb + w * neuralProb);
              }
              this.lastNeuralUsed = true;
            }
          }
        } catch {
          // Degrade gracefully to pure rust-mcts without falling back to heuristic.
        } finally {
          this.lastNeuralMs = performance.now() - neuralStart;
        }
      }

      let best = legalActions[0]!;
      let bestP = -1;
      let bestQ = -Infinity;
      for (const action of legalActions) {
        const p = visitTotals.get(action.id) ?? 0;
        const q = qTotals.get(action.id) ?? 0;
        if (p > bestP + 1e-12 || (Math.abs(p - bestP) <= 1e-12 && q > bestQ)) {
          best = action;
          bestP = p;
          bestQ = q;
        }
      }
      if (bestP <= 0) return await fallback();

      let distSum = 0;
      for (const action of legalActions) distSum += Math.max(0, visitTotals.get(action.id) ?? 0);
      for (const action of legalActions) {
        const val = Math.max(0, visitTotals.get(action.id) ?? 0);
        this.lastVisitDistribution[action.id] = distSum > 0 ? val / distSum : 0;
      }

      this.lastSource = 'rust-mcts';
      this.lastRustWorlds = validWorlds;
      this.lastRustIterations = totalIters;
      this.lastRustComputeMs = totalComputeMs;
      return best;
    } catch {
      return await fallback();
    }
  }

  async close(): Promise<void> {
    await this.client.close();
  }
}

export function createRustMctsPolicy(seed: number, options: RustMctsOptions = {}): RustMctsPolicy {
  return new RustMctsPolicy(seed, options);
}
