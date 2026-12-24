/**
 * M8A Rust feasibility trial (ENGINE_REPAIR_PLAN.md section 8A, Rust part).
 *
 * Runs poke-engine 0.0.48 (gen9 + terastallization) against the pinned
 * pokemon-showdown simulator on identical sampled positions:
 *  - differential fixtures per mechanic (action mapping, switch order,
 *    forced replacement, Tera, hazards, item loss, damage ranges,
 *    stochastic accuracy/secondary distributions, unsupported routing);
 *  - an end-to-end benchmark of one-ply multi-action decisions on both
 *    engines with equal candidate/response budgets, including state
 *    conversion, scoring and Showdown fallback for unsupported positions.
 *
 * No production code is touched; this is a measurement harness. Rerun:
 *   cargo build --release --manifest-path rust/Cargo.toml
 *   npx tsx scripts/rust-trial.ts [--out data/runs/m8a-rust] [--quick]
 * The report (report.json + summary.md) is written to --out.
 */
import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, arch, platform } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import { validateTeamFile } from '../src/engine/validate.js';

const { Battle, Dex, Teams } = Showdown;

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');

// ---------------------------------------------------------------------------
// Wire types shared with rust/src/main.rs
// ---------------------------------------------------------------------------

export type StatId = 'hp' | 'atk' | 'def' | 'spa' | 'spd' | 'spe';

export interface TrialSet {
  name?: string;
  species?: string;
  item?: string;
  ability?: string;
  moves?: string[];
  nature?: string;
  evs?: Partial<Record<StatId, number>>;
  ivs?: Partial<Record<StatId, number>>;
  level?: number;
  teraType?: string;
}

export interface RustAction {
  kind: 'move' | 'moveTera' | 'moveMega' | 'switch' | 'none';
  index: number;
}

export interface PokePokemonSummary {
  species: string;
  hp: number;
  maxhp: number;
  status: string;
  item: string;
  ability: string;
  terastallized: boolean;
  teraType: string;
  types: string[];
  moves: string[];
}

export interface PokeSideSummary {
  activeIndex: number;
  forceSwitch: boolean;
  pokemon: PokePokemonSummary[];
  sideConditions: Record<string, number>;
  boosts: Record<string, number>;
}

export interface PokeSummary {
  sides: [PokeSideSummary, PokeSideSummary];
  winner: string | null;
}

export interface BenchmarkSummary {
  decisions: number;
  branches: number;
  wallMs: number;
  conversionMs: number;
  rolloutMs: number;
  fallbackDecisions: number;
  decisionsPerHour: number;
  branchesPerSecond: number;
  labels: Record<string, string>;
}

export interface FixtureResult {
  name: string;
  mechanic: string;
  status: 'pass' | 'mismatch' | 'unsupported';
  details: Record<string, unknown>;
}

export interface Mismatch {
  fixture: string;
  field: string;
  showdown: unknown;
  rust: unknown;
  note?: string;
}

export class UnsupportedPositionError extends Error {
  readonly name = 'UnsupportedPositionError';
}

// ---------------------------------------------------------------------------
// Conversion: Showdown sets -> poke-engine serialized state string
// ---------------------------------------------------------------------------

const STATS: StatId[] = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const NON_HP: Exclude<StatId, 'hp'>[] = ['atk', 'def', 'spa', 'spd', 'spe'];

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
/** poke-engine enum names are uppercase alphanumeric (e.g. HEAVYDUTYBOOTS). */
export const pokeId = (value: string): string => value.toUpperCase().replace(/[^A-Z0-9]/g, '');
const clampInt = (value: number, lo: number, hi: number): number =>
  Math.min(hi, Math.max(lo, Math.trunc(value)));

function calcStat(
  base: number, level: number, ev: number, iv: number, isHp: boolean, natureMod: number,
): number {
  const core = Math.floor(((2 * base + iv + Math.floor(ev / 4)) * level) / 100);
  const raw = isHp ? core + level + 10 : core + 5;
  return isHp ? raw : Math.floor(raw * natureMod + 1e-9);
}

interface ConvertOptions {
  /** Absolute hp per "p1:0" / "p2:3" slot (differential fixtures only). */
  hpOverrides?: Record<string, number>;
}

function pokemonToPokeString(set: TrialSet, hpOverride: number | undefined): string {
  const speciesName = set.species ?? set.name ?? '';
  const species = Dex.species.get(speciesName);
  if (!species.exists) {
    throw new UnsupportedPositionError(`unknown species: ${speciesName}`);
  }
  if (species.battleOnly) {
    throw new UnsupportedPositionError(`battle-only forme not convertible from a set: ${species.name}`);
  }
  const level = set.level && set.level > 0 ? Math.trunc(set.level) : 100;
  const natureName = set.nature ?? 'Serious';
  const nature = Dex.natures.get(natureName);
  if (!nature.exists) throw new UnsupportedPositionError(`unknown nature: ${natureName}`);

  const evs = Object.fromEntries(
    STATS.map(stat => [stat, clampInt(set.evs?.[stat] ?? 0, 0, 252)]),
  ) as Record<StatId, number>;
  const ivs = Object.fromEntries(
    STATS.map(stat => [stat, clampInt(set.ivs?.[stat] ?? 31, 0, 31)]),
  ) as Record<StatId, number>;
  const natureMod = (stat: StatId): number => {
    if ((nature as { plus?: string }).plus === stat) return 1.1;
    if ((nature as { minus?: string }).minus === stat) return 0.9;
    return 1;
  };
  const stats = Object.fromEntries(
    STATS.map(stat => [
      stat,
      calcStat(species.baseStats[stat], level, evs[stat]!, ivs[stat]!, stat === 'hp', natureMod(stat)),
    ]),
  ) as Record<StatId, number>;

  const abilityName = set.ability ?? species.abilities['0'] ?? Object.values(species.abilities)[0] ?? '';
  const types = [species.types[0] ?? 'Normal', species.types[1] ?? 'Typeless'];
  const moves: string[] = [];
  for (const raw of set.moves ?? []) {
    const id = toId(raw);
    if (id.startsWith('hiddenpower')) {
      // poke-engine encodes these as e.g. HIDDENPOWERFIRE70; guessing the
      // variant from a gen-9 set name is unsafe, so route to Showdown.
      throw new UnsupportedPositionError(`hidden-power encoding unsupported: ${raw}`);
    }
    const move = Dex.moves.get(raw);
    if (!move.exists) throw new UnsupportedPositionError(`unknown move: ${raw}`);
    const noPP = (move as unknown as { noPP?: number }).noPP ?? 8;
    moves.push(`${pokeId(move.name)};false;${noPP}`);
  }
  while (moves.length < 4) moves.push('NONE;false;32');

  const maxhp = stats.hp;
  const hp = hpOverride !== undefined ? clampInt(hpOverride, 0, maxhp) : maxhp;
  return [
    pokeId(species.name),
    String(level),
    pokeId(types[0]!), pokeId(types[1]!),
    pokeId(types[0]!), pokeId(types[1]!),
    String(hp), String(maxhp),
    pokeId(abilityName) || 'NONE', pokeId(abilityName) || 'NONE',
    set.item ? pokeId(set.item) : 'NONE',
    pokeId(nature.name),
    STATS.map(stat => String(evs[stat])).join(';'),
    String(stats.atk), String(stats.def), String(stats.spa), String(stats.spd), String(stats.spe),
    'NONE', '0', '0',
    String(species.weightkg),
    ...moves.slice(0, 4),
    'false', 'false',
    pokeId(set.teraType ?? species.types[0] ?? 'Normal'),
  ].join(',');
}

function sideToPokeString(sets: TrialSet[], side: 'p1' | 'p2', opts: ConvertOptions): string {
  if (sets.length !== 6) {
    throw new UnsupportedPositionError(
      `poke-engine states carry exactly 6 sets per side; got ${sets.length}`,
    );
  }
  const pokemon = sets.map((set, i) => pokemonToPokeString(set, opts.hpOverrides?.[`${side}:${i}`]));
  return [
    ...pokemon,
    '0', // active index
    Array(19).fill('0').join(';'), // side conditions, none set
    '', // volatile statuses
    '0;0;0;0;0;0', // volatile durations
    '0', // substitute health
    '0', '0', '0', '0', '0', '0', '0', // boosts atk def spa spd spe acc eva
    '0', '0', // wish turns, amount
    '0', '0', // future sight turns, target index
    'false', // force switch
    'NONE', // switch-out move
    'false', 'false', 'false', // baton passing, shed tailing, force trapped
    'switch:0', // last used move
    'false', // slow uturn move
  ].join('=');
}

export function setsToPokeState(
  p1: TrialSet[], p2: TrialSet[], opts: ConvertOptions = {},
): string {
  const s1 = sideToPokeString(p1, 'p1', opts);
  const s2 = sideToPokeString(p2, 'p2', opts);
  return `${s1}/${s2}/NONE;-1/NONE;0/false;0/false`;
}

export function showdownChoiceFor(action: RustAction): string {
  switch (action.kind) {
    case 'move': return `move ${action.index + 1}`;
    case 'moveTera': return `move ${action.index + 1} terastallize`;
    case 'moveMega': return `move ${action.index + 1} mega`;
    case 'switch': return `switch ${action.index + 1}`;
    default: return 'pass';
  }
}

export function actionId(action: RustAction): string {
  switch (action.kind) {
    case 'move': return `move:${action.index + 1}`;
    case 'moveTera': return `move:${action.index + 1}:tera`;
    case 'switch': return `switch:${action.index + 1}`;
    default: return 'none';
  }
}

// ---------------------------------------------------------------------------
// Scoring: mirror of scoreBattle in src/policies/search.ts (constants shared
// with rust/src/main.rs side_stats; kept identical on purpose).
// ---------------------------------------------------------------------------

const FAINT_VALUE = 50;
const WIN_SCORE = 5000;
const HAZARD_VALUES: Record<string, number> = {
  stealthrock: 8, spikes: 6, toxicspikes: 5, stickyweb: 5,
};

export function scoreSummary(summary: PokeSummary): number {
  const sideScore = (side: PokeSideSummary) => {
    let hpTotalPercent = 0;
    let fainted = 0;
    let statused = 0;
    for (const p of side.pokemon) {
      hpTotalPercent += p.maxhp > 0 ? Math.max(0, Math.min(100, (p.hp / p.maxhp) * 100)) : 0;
      if (p.hp <= 0) fainted++;
      else if (p.status !== 'NONE') statused++;
    }
    const hazardValue = Object.entries(HAZARD_VALUES).reduce(
      (sum, [key, value]) => sum + ((side.sideConditions[key] ?? 0) > 0 ? value : 0), 0,
    );
    const active = side.pokemon[side.activeIndex];
    let activeBoostValue = 0;
    if (active && active.hp > 0) {
      activeBoostValue =
        Math.max(0, side.boosts.atk ?? 0) +
        Math.max(0, side.boosts.spa ?? 0) +
        Math.max(0, side.boosts.spe ?? 0) -
        Math.max(0, -(side.boosts.def ?? 0)) -
        Math.max(0, -(side.boosts.spd ?? 0));
    }
    return { hpTotalPercent, fainted, statused, hazardValue, activeBoostValue };
  };
  const self = sideScore(summary.sides[0]);
  const opponent = sideScore(summary.sides[1]);
  let score =
    self.hpTotalPercent - opponent.hpTotalPercent +
    FAINT_VALUE * (opponent.fainted - self.fainted) +
    6 * (opponent.statused - self.statused) +
    (opponent.hazardValue - self.hazardValue) +
    3 * (self.activeBoostValue - opponent.activeBoostValue);
  if (summary.winner === 'p1') score += WIN_SCORE;
  else if (summary.winner === 'p2') score -= WIN_SCORE;
  return score;
}

// ---------------------------------------------------------------------------
// Rust binary runner (one spawn per batch)
// ---------------------------------------------------------------------------

interface RustTask {
  id: string;
  type: string;
  state: string;
  s1?: RustAction;
  s2?: RustAction;
  s1First?: boolean;
  branchOnDamage?: boolean;
  candidates?: RustAction[];
  responses?: RustAction[];
  [key: string]: unknown;
}

export async function runRustTasks(
  binaryPath: string, tasks: RustTask[],
): Promise<{ results: Map<string, Record<string, any>>; wallMs: number }> {
  const started = performance.now();
  const payload = JSON.stringify({ tasks });
  const stdout = await new Promise<string>((resolve, reject) => {
    const child = spawn(binaryPath, [], { stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '';
    let err = '';
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => { out += chunk; });
    child.stderr.on('data', (chunk: Buffer) => { err += chunk.toString(); });
    child.on('error', reject);
    child.on('close', code => {
      if (code === 0) resolve(out);
      else reject(new Error(`rust binary exited ${code}: ${err.slice(0, 500)}`));
    });
    child.stdin.end(payload);
  });
  const wallMs = performance.now() - started;
  const parsed = JSON.parse(stdout) as { results: Record<string, any>[] };
  const results = new Map<string, Record<string, any>>();
  for (const result of parsed.results) results.set(String(result.id), result);
  return { results, wallMs };
}

// ---------------------------------------------------------------------------
// Showdown side: battle construction, summaries, one-turn application
// ---------------------------------------------------------------------------

export type SdBattle = InstanceType<typeof Battle>;
type SdSet = Parameters<SdBattle['setPlayer']>[1]['team'][number];

export function battleSeed(seedBase: number, i: number): [number, number, number, number] {
  const a = (seedBase + i) >>> 0;
  return [a, (a * 7919 + 11) >>> 0, (a * 104729 + 101) >>> 0, (a * 1299709 + 7) >>> 0];
}

export function buildShowdownBattle(p1: TrialSet[], p2: TrialSet[], seed: [number, number, number, number]): SdBattle {
  const battle = new Battle({
    formatid: 'gen9ou',
    seed: `${seed[0]},${seed[1]},${seed[2]},${seed[3]}`,
  });
  battle.setPlayer('p1', { name: 'p1', team: p1 as SdSet[] });
  battle.setPlayer('p2', { name: 'p2', team: p2 as SdSet[] });
  if (battle.requestState === 'teampreview') battle.makeChoices('team 1', 'team 1');
  return battle;
}

const SHOWDOWN_STATUS_TO_POKE: Record<string, string> = {
  '': 'NONE', brn: 'BURN', slp: 'SLEEP', frz: 'FREEZE', par: 'PARALYZE', psn: 'POISON', tox: 'TOXIC',
};

export function showdownSummary(battle: SdBattle): PokeSummary {
  const sides = battle.sides.map((side, sideIndex) => {
    const pokemon: PokePokemonSummary[] = side.pokemon.map(p => {
      const types = p.getTypes().map(t => pokeId(t));
      while (types.length < 2) types.push('TYPELESS');
      const moves = p.moves.map(m => pokeId(m));
      while (moves.length < 4) moves.push('NONE');
      return {
        species: pokeId(p.species.name),
        hp: p.hp,
        maxhp: p.maxhp,
        status: SHOWDOWN_STATUS_TO_POKE[p.status ?? ''] ?? String(p.status ?? '').toUpperCase(),
        item: p.item ? pokeId(p.item) : 'NONE',
        ability: p.ability ? pokeId(p.ability) : 'NONE',
        terastallized: Boolean((p as unknown as { terastallized?: unknown }).terastallized),
        teraType: pokeId(String((p as unknown as { teraType?: unknown }).teraType ?? p.getTypes()[0] ?? 'Normal')),
        types,
        moves,
      } satisfies PokePokemonSummary;
    });
    const activePos = side.active[0] ? side.pokemon.indexOf(side.active[0]) : 0;
    const conditions = side.sideConditions as Record<string, { layers?: number } | undefined>;
    const layerCount = (key: string): number => {
      const cond = conditions[key];
      return cond ? (cond.layers ?? 1) : 0;
    };
    const boosts = (side.active[0]?.boosts ?? {}) as Record<string, number>;
    const forceSwitch =
      Boolean((side as unknown as { forceSwitch?: unknown }).forceSwitch) ||
      (battle.requestState === 'switch' && sideIndex === (battle as unknown as { requestSide?: number }).requestSide);
    return {
      activeIndex: activePos,
      forceSwitch,
      pokemon,
      sideConditions: {
        stealthrock: layerCount('stealthrock'),
        spikes: layerCount('spikes'),
        toxicspikes: layerCount('toxicspikes'),
        stickyweb: layerCount('stickyweb'),
        reflect: layerCount('reflect'),
        lightscreen: layerCount('lightscreen'),
        auroraVeil: layerCount('auroraveil'),
        tailwind: layerCount('tailwind'),
      },
      boosts: {
        atk: boosts.atk ?? 0, def: boosts.def ?? 0, spa: boosts.spa ?? 0,
        spd: boosts.spd ?? 0, spe: boosts.spe ?? 0, accuracy: boosts.accuracy ?? 0,
        evasion: boosts.evasion ?? 0,
      },
    } satisfies PokeSideSummary;
  }) as unknown as [PokeSideSummary, PokeSideSummary];
  return { sides, winner: battle.winner ? String(battle.winner) : null };
}

/** Apply one joint turn on a Showdown battle. Returns validity + summary. */
export function applyShowdownTurn(
  battle: SdBattle, s1: RustAction, s2: RustAction,
): { valid: boolean; error?: string; summary: PokeSummary } {
  const ok1 = battle.choose('p1', showdownChoiceFor(s1));
  const ok2 = battle.choose('p2', showdownChoiceFor(s2));
  const err1 = (battle.sides[0]!.choice as { error?: string } | undefined)?.error;
  const err2 = (battle.sides[1]!.choice as { error?: string } | undefined)?.error;
  const summary = showdownSummary(battle);
  if (!ok1 || err1) return { valid: false, error: `p1 rejected: ${err1 ?? showdownChoiceFor(s1)}`, summary };
  if (!ok2 || err2) return { valid: false, error: `p2 rejected: ${err2 ?? showdownChoiceFor(s2)}`, summary };
  return { valid: true, summary };
}

export function cloneBattle(battle: SdBattle): SdBattle {
  const { Battle: B } = Showdown as unknown as { Battle: typeof Battle & { fromJSON?: unknown } };
  const fromJSON = (B as unknown as { fromJSON: (json: never) => SdBattle }).fromJSON;
  return fromJSON(structuredClone(battle.toJSON()) as never);
}

/** Echo validation: poke-engine silently maps unknown names, so verify. */
export function rustEchoMismatches(
  summary: PokeSummary, p1: TrialSet[], p2: TrialSet[],
): string[] {
  const problems: string[] = [];
  const check = (side: PokeSideSummary, sets: TrialSet[], label: string) => {
    sets.forEach((set, i) => {
      const expected = pokeId(set.species ?? set.name ?? '');
      const got = side.pokemon[i]?.species ?? '';
      if (got !== expected) problems.push(`${label}[${i}] species rust=${got} expected=${expected}`);
    });
  };
  check(summary.sides[0], p1, 'p1');
  check(summary.sides[1], p2, 'p2');
  return problems;
}

export type RustBranch = { percentage: number; score: number; state: PokeSummary; serialized: string };

/** Showdown reorders side.pokemon (active first) after switches; look up by species. */
function bySpecies(side: PokeSideSummary, speciesId: string): PokePokemonSummary {
  const found = side.pokemon.find(p => p.species === speciesId);
  if (!found) throw new Error(`species ${speciesId} not in side summary`);
  return found;
}

export function primaryBranch(branches: RustBranch[]): RustBranch {
  let best = branches[0]!;
  for (const branch of branches) if (branch.percentage > best.percentage) best = branch;
  return best;
}

interface TrialContext {
  binaryPath: string;
  mismatches: Mismatch[];
  seedBase: number;
  quick: boolean;
}

function recordMismatch(ctx: TrialContext, fixture: string, field: string, showdown: unknown, rust: unknown, note?: string): void {
  ctx.mismatches.push(note ? { fixture, field, showdown, rust, note } : { fixture, field, showdown, rust });
}

const move = (index: number): RustAction => ({ kind: 'move', index });
const tera = (index: number): RustAction => ({ kind: 'moveTera', index });
const sw = (index: number): RustAction => ({ kind: 'switch', index });

function importTeam(text: string): TrialSet[] {
  const team = Teams.import(text);
  if (!team) throw new Error('fixture team failed to parse');
  return team as TrialSet[];
}

const TEAM_A_TEXT = `
Garchomp @ Leftovers
Ability: Rough Skin
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Stealth Rock
- Swords Dance

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Moonblast
- Knock Off
- Moonlight
- Calm Mind

Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Surf
- Recover
- Haze
- Toxic Spikes

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect

Dragapult @ Leftovers
Ability: Infiltrator
Tera Type: Fairy
EVs: 252 HP / 4 SpA / 252 Spe
Timid Nature
- Dragon Darts
- Shadow Ball
- Will-O-Wisp
- U-turn
`;

const TEAM_B_TEXT = `
Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 244 HP / 252 Def / 12 SpD
Impish Nature
- Earthquake
- Toxic
- Stealth Rock
- Protect

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Moonblast
- Knock Off
- Moonlight
- Calm Mind

Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Surf
- Recover
- Haze
- Toxic Spikes

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect

Dragapult @ Leftovers
Ability: Infiltrator
Tera Type: Fairy
EVs: 252 HP / 4 SpA / 252 Spe
Timid Nature
- Dragon Darts
- Shadow Ball
- Will-O-Wisp
- U-turn
`;

function reorder(sets: TrialSet[], order: number[]): TrialSet[] {
  return order.map(i => sets[i]!);
}

// ---------------------------------------------------------------------------
// Differential fixtures
// ---------------------------------------------------------------------------

async function fixtureActionMapping(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'action-mapping';
  const p1 = importTeam(TEAM_A_TEXT);
  const p2 = importTeam(TEAM_B_TEXT);
  const state = setsToPokeState(p1, p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{ id: 'opts', type: 'options', state }]);
  const rust = results.get('opts');
  if (!rust || rust.error) {
    return { name, mechanic: 'action mapping', status: 'unsupported', details: { rustError: rust?.error ?? 'no result' } };
  }
  const expectedFor = (sets: TrialSet[]): string[] => {
    const ids: string[] = [];
    (sets[0]!.moves ?? []).forEach((_, i) => { ids.push(`move:${i + 1}`); ids.push(`move:${i + 1}:tera`); });
    for (let i = 1; i < 6; i++) ids.push(`switch:${i + 1}`);
    return ids.sort();
  };
  const key = (a: RustAction): string => actionId(a);
  const rustS1 = (rust.s1 as RustAction[]).map(key).sort();
  const rustS2 = (rust.s2 as RustAction[]).map(key).sort();
  const expS1 = expectedFor(p1);
  const expS2 = expectedFor(p2);
  const same = JSON.stringify(rustS1) === JSON.stringify(expS1) && JSON.stringify(rustS2) === JSON.stringify(expS2);
  if (!same) {
    recordMismatch(ctx, name, 's1 options', expS1, rustS1);
    recordMismatch(ctx, name, 's2 options', expS2, rustS2);
  }
  // Showdown-side verification: every mapped choice string is accepted.
  const base = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 1));
  let accepted = 0;
  let total = 0;
  for (const setsIndex of [0, 1] as const) {
    for (const action of (setsIndex === 0 ? rust.s1 as RustAction[] : rust.s2 as RustAction[])) {
      total++;
      const clone = cloneBattle(base);
      const player = setsIndex === 0 ? 'p1' : 'p2';
      const ok = clone.choose(player, showdownChoiceFor(action));
      const err = (clone.sides[setsIndex]!.choice as { error?: string } | undefined)?.error;
      if (ok && !err) accepted++;
      else recordMismatch(ctx, name, `${player} choice ${showdownChoiceFor(action)}`, 'accepted', err ?? 'rejected');
    }
  }
  return {
    name, mechanic: 'action mapping',
    status: same && accepted === total ? 'pass' : 'mismatch',
    details: { rustS1, rustS2, expectedS1: expS1, expectedS2: expS2, showdownAccepted: accepted, showdownTotal: total },
  };
}

async function fixtureSwitchOrder(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'switch-order';
  const p1 = importTeam(TEAM_A_TEXT);
  const p2 = importTeam(TEAM_B_TEXT);
  const state = setsToPokeState(p1, p2);
  const cases: { label: string; s1: RustAction; s2: RustAction }[] = [
    { label: 'both-switch', s1: sw(1), s2: sw(1) },
    { label: 'switch-into-move', s1: sw(1), s2: move(1) }, // Gliscor Toxic into incoming Corviknight
  ];
  const tasks: RustTask[] = cases.map((c, i) => ({
    id: `sw${i}`, type: 'step', state, s1: c.s1, s2: c.s2, branchOnDamage: true,
  }));
  const { results } = await runRustTasks(ctx.binaryPath, tasks);
  const details: Record<string, unknown>[] = [];
  let ok = true;
  cases.forEach((c, i) => {
    const rustResult = results.get(`sw${i}`);
    const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 10 + i));
    const sd = applyShowdownTurn(battle, c.s1, c.s2);
    const rustBranch = rustResult?.branches?.length ? primaryBranch(rustResult.branches as RustBranch[]) : null;
    if (!rustBranch || !sd.valid) {
      ok = false;
      details.push({ label: c.label, rustError: rustResult?.error ?? null, showdownError: sd.error ?? null });
      return;
    }
    const rustActive = (side: number) => {
      const s = rustBranch.state.sides[side]!;
      return s.pokemon[s.activeIndex]!.species;
    };
    const sdActive = (side: number) => {
      const s = sd.summary.sides[side]!;
      return s.pokemon[s.activeIndex]!.species;
    };
    const showdownActives = [sdActive(0), sdActive(1)];
    const rustActives = [rustActive(0), rustActive(1)];
    const entry: Record<string, unknown> = {
      label: c.label,
      showdownActives,
      rustActives,
      showdownP1ActiveHp: sd.summary.sides[0]!.pokemon[sd.summary.sides[0]!.activeIndex]!.hp,
      rustP1ActiveHp: rustBranch.state.sides[0]!.pokemon[rustBranch.state.sides[0]!.activeIndex]!.hp,
      showdownP1ActiveMaxhp: sd.summary.sides[0]!.pokemon[sd.summary.sides[0]!.activeIndex]!.maxhp,
      rustP1ActiveMaxhp: rustBranch.state.sides[0]!.pokemon[rustBranch.state.sides[0]!.activeIndex]!.maxhp,
    };
    details.push(entry);
    if (showdownActives[0] !== rustActives[0] || showdownActives[1] !== rustActives[1]) {
      ok = false;
      recordMismatch(ctx, name, `${c.label} actives`, showdownActives, rustActives);
    }
    if (c.label === 'switch-into-move') {
      const sdActiveMon = bySpecies(sd.summary.sides[0]!, 'CORVIKNIGHT');
      const rustActiveMon = bySpecies(rustBranch.state.sides[0]!, 'CORVIKNIGHT');
      const sdHit = sdActiveMon.status !== 'NONE' || sdActiveMon.hp < sdActiveMon.maxhp;
      const rustHit = rustActiveMon.status !== 'NONE' || rustActiveMon.hp < rustActiveMon.maxhp;
      entry.showdownP1ActiveStatus = sdActiveMon.status;
      entry.rustP1ActiveStatus = rustActiveMon.status;
      if (sdHit !== rustHit) {
        ok = false;
        recordMismatch(ctx, name, 'switch-in took the Toxic hit', sdHit, rustHit);
      }
    }
  });
  return { name, mechanic: 'switch order', status: ok ? 'pass' : 'mismatch', details: { cases: details } };
}

async function fixtureForcedReplacement(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'forced-replacement';
  const p1 = importTeam(TEAM_A_TEXT);
  const p2 = importTeam(TEAM_B_TEXT);
  const overrideHp = 25;
  const state = setsToPokeState(p1, p2, { hpOverrides: { 'p2:0': overrideHp } });
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'ko', type: 'step', state, s1: move(1), s2: move(1), branchOnDamage: true,
  }]);
  const rustResult = results.get('ko');
  const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 20));
  battle.sides[1]!.pokemon[0]!.hp = overrideHp;
  const sd = applyShowdownTurn(battle, move(1), move(1)); // Dragon Claw (Ground would be Flying-immune)
  const rustBranch = rustResult?.branches?.length ? primaryBranch(rustResult.branches as RustBranch[]) : null;
  if (!rustBranch || !sd.valid) {
    return {
      name, mechanic: 'forced replacement', status: 'unsupported',
      details: { rustError: rustResult?.error ?? null, showdownError: sd.error ?? null },
    };
  }
  const sdFainted = bySpecies(sd.summary.sides[1]!, 'GLISCOR').hp <= 0;
  const rustFainted = bySpecies(rustBranch.state.sides[1]!, 'GLISCOR').hp <= 0;
  const sdPending = sd.summary.sides[1]!.forceSwitch || battle.requestState === 'switch';
  // poke-engine signals pending replacement via active.hp <= 0 plus
  // switch-only options from get_all_options (the force_switch flag is for
  // pivot-move forced switches while alive), so verify through options.
  const { results: optResults } = await runRustTasks(ctx.binaryPath, [{
    id: 'ko-opts', type: 'options', state: rustBranch.serialized,
  }]);
  const rustOpts = optResults.get('ko-opts');
  const rustS2Options = (rustOpts?.s2 as RustAction[] | undefined) ?? [];
  const rustPending = rustFainted && rustS2Options.length > 0 &&
    rustS2Options.every(a => a.kind === 'switch');
  const details = {
    showdownDefenderHp: bySpecies(sd.summary.sides[1]!, 'GLISCOR').hp,
    rustDefenderHp: bySpecies(rustBranch.state.sides[1]!, 'GLISCOR').hp,
    showdownFainted: sdFainted,
    rustFainted,
    showdownPendingReplacement: sdPending,
    showdownRequestState: battle.requestState,
    rustForceSwitchFlag: rustBranch.state.sides[1]!.forceSwitch,
    rustPendingReplacementViaOptions: rustPending,
    rustS2OptionsAfterKo: rustS2Options.map(a => actionId(a)),
    rustBranchPercentage: rustBranch.percentage,
    note: 'poke-engine pending-replacement signal is active-fainted + switch-only options, not the force_switch flag.',
  };
  const ok = sdFainted && rustFainted && rustPending && sdPending === true;
  if (!ok) {
    recordMismatch(ctx, name, 'defender fainted', sdFainted, rustFainted);
    recordMismatch(ctx, name, 'pending replacement', sdPending, rustPending);
  }
  return { name, mechanic: 'forced replacement', status: ok ? 'pass' : 'mismatch', details };
}

async function fixtureTera(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'tera';
  const base = importTeam(TEAM_A_TEXT);
  const p1 = reorder(base, [4, 0, 1, 2, 3, 5]); // Garganacl lead (tera Fairy, Salt Cure)
  const p2 = reorder(base, [3, 1, 0, 2, 4, 5]); // Toxapex lead
  const state = setsToPokeState(p1, p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'tera', type: 'step', state, s1: tera(0), s2: move(1), branchOnDamage: true,
  }]);
  const rustResult = results.get('tera');
  const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 30));
  const sd = applyShowdownTurn(battle, tera(0), move(1));
  const rustBranch = rustResult?.branches?.length ? primaryBranch(rustResult.branches as RustBranch[]) : null;
  if (!rustBranch || !sd.valid) {
    return {
      name, mechanic: 'terastallization', status: 'unsupported',
      details: { rustError: rustResult?.error ?? null, showdownError: sd.error ?? null },
    };
  }
  const sdActive = sd.summary.sides[0]!.pokemon[0]!;
  const rustActive = rustBranch.state.sides[0]!.pokemon[0]!;
  const sdDefHp = sd.summary.sides[1]!.pokemon[0]!.hp;
  const rustDefHp = rustBranch.state.sides[1]!.pokemon[0]!.hp;
  const details = {
    showdown: { terastallized: sdActive.terastallized, types: sdActive.types, defenderHp: sdDefHp },
    rust: { terastallized: rustActive.terastallized, types: rustActive.types, defenderHp: rustDefHp },
  };
  const typesMatch = JSON.stringify(details.showdown.types) === JSON.stringify(details.rust.types);
  const ok = sdActive.terastallized && rustActive.terastallized && typesMatch && sdDefHp < sd.summary.sides[1]!.pokemon[0]!.maxhp && rustDefHp < rustBranch.state.sides[1]!.pokemon[0]!.maxhp;
  if (!ok) {
    recordMismatch(ctx, name, 'terastallized flag', sdActive.terastallized, rustActive.terastallized);
    recordMismatch(ctx, name, 'types after tera', details.showdown.types, details.rust.types);
  }
  return { name, mechanic: 'terastallization', status: ok ? 'pass' : 'mismatch', details };
}

async function fixtureHazards(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'hazards';
  const p1 = importTeam(TEAM_B_TEXT); // Gliscor lead, Stealth Rock slot 2
  const teamA = importTeam(TEAM_A_TEXT);
  const charizard = importTeam(`
Charizard @ Leftovers
Ability: Blaze
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Flamethrower
- Air Slash
- Dragon Pulse
- Roost
`)[0]!;
  const p2: TrialSet[] = [teamA[3]!, charizard, teamA[0]!, teamA[1]!, teamA[2]!, teamA[5]!]; // Toxapex lead
  const state = setsToPokeState(p1, p2);
  // Turn 1: Stealth Rock vs Recover. Turn 2: Protect vs switch to Charizard.
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'hz1', type: 'step', state, s1: move(2), s2: move(1), branchOnDamage: true,
  }]);
  const turn1 = results.get('hz1');
  const rustTurn1 = turn1?.branches?.length ? primaryBranch(turn1.branches as RustBranch[]) : null;
  const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 40));
  const sdTurn1 = applyShowdownTurn(battle, move(2), move(1));
  if (!rustTurn1 || !sdTurn1.valid) {
    return {
      name, mechanic: 'hazards', status: 'unsupported',
      details: { rustError: turn1?.error ?? null, showdownError: sdTurn1.error ?? null },
    };
  }
  const { results: results2 } = await runRustTasks(ctx.binaryPath, [{
    id: 'hz2', type: 'step', state: rustTurn1.serialized, s1: move(3), s2: sw(1), branchOnDamage: true,
  }]);
  const turn2 = results2.get('hz2');
  const rustTurn2 = turn2?.branches?.length ? primaryBranch(turn2.branches as RustBranch[]) : null;
  const sdTurn2 = applyShowdownTurn(battle, move(3), sw(1));
  if (!rustTurn2 || !sdTurn2.valid) {
    return {
      name, mechanic: 'hazards', status: 'unsupported',
      details: { rustError: turn2?.error ?? null, showdownError: sdTurn2.error ?? null },
    };
  }
  const sdRock = sdTurn2.summary.sides[1]!.sideConditions.stealthrock ?? 0;
  const rustRock = rustTurn2.state.sides[1]!.sideConditions.stealthrock ?? 0;
  const sdChar = bySpecies(sdTurn2.summary.sides[1]!, 'CHARIZARD');
  const rustChar = bySpecies(rustTurn2.state.sides[1]!, 'CHARIZARD');
  const sdLoss = 1 - sdChar.hp / sdChar.maxhp;
  const rustLoss = 1 - rustChar.hp / rustChar.maxhp;
  const details = {
    showdown: { p2StealthRockLayers: sdRock, charizardHpLossFraction: sdLoss },
    rust: { p2StealthRockLayers: rustRock, charizardHpLossFraction: rustLoss },
    note: 'Net loss is ~43.8% on both engines: 50% Stealth Rock damage minus the same-turn Leftovers heal.',
  };
  const ok = sdRock >= 1 && rustRock >= 1 && Math.abs(sdLoss - rustLoss) <= 0.03;
  if (!ok) {
    recordMismatch(ctx, name, 'stealth rock layers on p2', sdRock, rustRock);
    recordMismatch(ctx, name, 'charizard switch-in hp loss', sdLoss, rustLoss);
  }
  return { name, mechanic: 'hazards', status: ok ? 'pass' : 'mismatch', details };
}

async function fixtureItemLoss(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'item-loss';
  const base = importTeam(TEAM_A_TEXT);
  const p1 = reorder(base, [2, 0, 1, 3, 4, 5]); // Clefable lead, Knock Off slot 1
  const p2 = reorder(base, [5, 0, 1, 2, 3, 4]); // Dragapult lead @ Leftovers
  const state = setsToPokeState(p1, p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'ko-item', type: 'step', state, s1: move(1), s2: move(0), branchOnDamage: true,
  }]);
  const rustResult = results.get('ko-item');
  const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 50));
  const sd = applyShowdownTurn(battle, move(1), move(0));
  const rustBranch = rustResult?.branches?.length ? primaryBranch(rustResult.branches as RustBranch[]) : null;
  if (!rustBranch || !sd.valid) {
    return {
      name, mechanic: 'item loss (Knock Off)', status: 'unsupported',
      details: { rustError: rustResult?.error ?? null, showdownError: sd.error ?? null },
    };
  }
  const sdItem = sd.summary.sides[1]!.pokemon[0]!.item;
  const rustItem = rustBranch.state.sides[1]!.pokemon[0]!.item;
  const details = { showdownDefenderItem: sdItem, rustDefenderItem: rustItem };
  const ok = sdItem === 'NONE' && rustItem === 'NONE';
  if (!ok) recordMismatch(ctx, name, 'defender item after Knock Off', sdItem, rustItem);
  return { name, mechanic: 'item loss (Knock Off)', status: ok ? 'pass' : 'mismatch', details };
}

async function fixtureDamageRange(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'damage-range';
  const p1 = importTeam(TEAM_A_TEXT); // Garchomp lead, Earthquake slot 0
  const garganacl = importTeam(`
Garganacl
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect
`)[0]!;
  const p2: TrialSet[] = [garganacl, ...importTeam(TEAM_A_TEXT).slice(1, 6)];
  // p2 must have 6 sets: [Garganacl, Corviknight, Clefable, Toxapex, Garganacl(orig item), Dragapult]
  // is fine (species may repeat on the bench; only the lead is measured).
  const state = setsToPokeState(p1, p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'dmg', type: 'damage', state, s1: move(0), s2: move(0), s1First: true,
  }]);
  const rustResult = results.get('dmg');
  // poke-engine calculate_damage_rolls returns [maxRoll, maxCritRoll] only.
  const rolls = (rustResult?.rolls1 as number[] | null | undefined) ?? null;
  const samples = ctx.quick ? 60 : 200;
  const damages: number[] = [];
  for (let i = 0; i < samples; i++) {
    const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 1000 + i));
    const sd = applyShowdownTurn(battle, move(0), move(0));
    if (!sd.valid) continue;
    const defender = bySpecies(sd.summary.sides[1]!, 'GARGANACL');
    damages.push(defender.maxhp - defender.hp);
  }
  const stats = (values: number[]) => ({
    min: Math.min(...values), max: Math.max(...values),
    mean: values.reduce((a, b) => a + b, 0) / values.length, n: values.length,
  });
  const sdStats = stats(damages);
  const details: Record<string, unknown> = { showdown: sdStats, rustRolls: rolls, rustError: rustResult?.error ?? null };
  if (!rolls || rolls.length === 0) {
    return { name, mechanic: 'damage ranges', status: 'unsupported', details };
  }
  const rustMax = rolls[0]!;
  const rustMinImplied = Math.floor(rustMax * 0.85);
  details.rust = { maxRoll: rustMax, critMaxRoll: rolls[1] ?? null, minImplied85: rustMinImplied };
  details.note = 'Crit samples (463 max) exceed Garganacl HP on Showdown and cap at 404, so the empirical max may exceed the non-crit rust max; min and mean carry the comparison.';
  const maxReached = sdStats.max >= rustMax * 0.97;
  const rangeInside = sdStats.min >= rustMinImplied * 0.97 && sdStats.min <= rustMax;
  const meanClose = Math.abs(sdStats.mean - rustMax * 0.925) <= 0.03 * rustMax;
  const ok = maxReached && rangeInside && meanClose;
  if (!ok) recordMismatch(ctx, name, 'earthquake damage vs garganacl', sdStats, details.rust);
  return { name, mechanic: 'damage ranges', status: ok ? 'pass' : 'mismatch', details };
}

async function fixtureStochasticAccuracy(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'stochastic-accuracy';
  const weavile = importTeam(`
Weavile @ Leftovers
Ability: Pressure
Tera Type: Dark
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Stone Edge
- Icicle Crash
- Knock Off
- Ice Shard
`)[0]!;
  const blissey = importTeam(`
Blissey @ Leftovers
Ability: Natural Cure
Tera Type: Dark
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Toxic
- Soft-Boiled
- Seismic Toss
- Protect
`)[0]!;
  const p1: TrialSet[] = [weavile, ...importTeam(TEAM_A_TEXT).slice(1)];
  const p2: TrialSet[] = [blissey, ...importTeam(TEAM_B_TEXT).slice(1)];
  const state = setsToPokeState(p1, p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'acc', type: 'step', state, s1: move(0), s2: move(0), branchOnDamage: true,
  }]);
  const rustResult = results.get('acc');
  const branches = (rustResult?.branches as RustBranch[] | undefined) ?? [];
  const rustHitPct = branches.reduce((sum, b) => {
    const defender = b.state.sides[1]!.pokemon[0]!;
    return sum + (defender.hp < defender.maxhp - 40 ? b.percentage : 0); // ignore leftovers-scale heals
  }, 0);
  const samples = ctx.quick ? 80 : 400;
  let hits = 0;
  let valid = 0;
  for (let i = 0; i < samples; i++) {
    const battle = buildShowdownBattle(p1, p2, battleSeed(ctx.seedBase, 2000 + i));
    const sd = applyShowdownTurn(battle, move(0), move(0));
    if (!sd.valid) continue;
    valid++;
    const defender = sd.summary.sides[1]!.pokemon[0]!;
    if (defender.maxhp - defender.hp > 40) hits++;
  }
  const empiricalPct = valid > 0 ? (hits / valid) * 100 : 0;
  const sdPctPoints = empiricalPct > 0 && empiricalPct < 100
    ? Math.sqrt((empiricalPct / 100) * (1 - empiricalPct / 100) / Math.max(1, valid)) * 100
    : 0;
  const tolerance = Math.max(8, 3 * sdPctPoints);
  const details = {
    rustHitPercent: rustHitPct,
    showdownEmpiricalHitPercent: empiricalPct,
    showdownSamples: valid,
    hitCount: hits,
    tolerancePctPoints: tolerance,
    rustBranchPercentages: branches.map(b => b.percentage),
  };
  const hasRust = branches.length > 0 && !rustResult?.error;
  const ok = hasRust && Math.abs(rustHitPct - empiricalPct) <= tolerance;
  if (hasRust && !ok) recordMismatch(ctx, name, 'stone edge hit %', empiricalPct, rustHitPct);
  return {
    name, mechanic: 'stochastic accuracy (Stone Edge 80%)',
    status: !hasRust ? 'unsupported' : ok ? 'pass' : 'mismatch', details,
  };
}

async function fixtureStochasticSecondary(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'stochastic-secondary';
  const base = importTeam(TEAM_A_TEXT);
  const toxapex = importTeam(`
Toxapex @ Leftovers
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Scald
- Recover
- Haze
- Toxic Spikes
`)[0]!;
  const p1Sets: TrialSet[] = [toxapex, base[0]!, base[1]!, base[2]!, base[4]!, base[5]!];
  const p2 = reorder(base, [1, 0, 2, 3, 4, 5]); // Corviknight lead, Roost slot 2
  const state = setsToPokeState(p1Sets, p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{
    id: 'scald', type: 'step', state, s1: move(0), s2: move(2), branchOnDamage: true,
  }]);
  const rustResult = results.get('scald');
  const branches = (rustResult?.branches as RustBranch[] | undefined) ?? [];
  const rustBurnPct = branches.reduce(
    (sum, b) => sum + (b.state.sides[1]!.pokemon[0]!.status === 'BURN' ? b.percentage : 0), 0,
  );
  const samples = ctx.quick ? 80 : 400;
  let burns = 0;
  let valid = 0;
  for (let i = 0; i < samples; i++) {
    const battle = buildShowdownBattle(p1Sets, p2, battleSeed(ctx.seedBase, 3000 + i));
    const sd = applyShowdownTurn(battle, move(0), move(2));
    if (!sd.valid) continue;
    valid++;
    if (sd.summary.sides[1]!.pokemon[0]!.status === 'BURN') burns++;
  }
  const empiricalPct = valid > 0 ? (burns / valid) * 100 : 0;
  const sdPctPoints = empiricalPct > 0 && empiricalPct < 100
    ? Math.sqrt((empiricalPct / 100) * (1 - empiricalPct / 100) / Math.max(1, valid)) * 100
    : 0;
  const tolerance = Math.max(8, 3 * sdPctPoints);
  const details = {
    rustBurnPercent: rustBurnPct,
    showdownEmpiricalBurnPercent: empiricalPct,
    showdownSamples: valid,
    burnCount: burns,
    tolerancePctPoints: tolerance,
  };
  const hasRust = branches.length > 0 && !rustResult?.error;
  const ok = hasRust && Math.abs(rustBurnPct - empiricalPct) <= tolerance;
  if (hasRust && !ok) recordMismatch(ctx, name, 'scald burn %', empiricalPct, rustBurnPct);
  return {
    name, mechanic: 'stochastic secondary (Scald burn 30%)',
    status: !hasRust ? 'unsupported' : ok ? 'pass' : 'mismatch', details,
  };
}

async function fixtureUnsupportedRouting(ctx: TrialContext): Promise<FixtureResult> {
  const name = 'unsupported-routing';
  const p1 = importTeam(TEAM_A_TEXT);
  p1[0]!.moves = ['Hidden Power Fire', 'Earthquake', 'Dragon Claw', 'Swords Dance'];
  const p2 = importTeam(TEAM_B_TEXT);
  let thrown: string | null = null;
  try {
    setsToPokeState(p1, p2);
  } catch (error) {
    thrown = error instanceof UnsupportedPositionError ? error.message : String(error);
  }
  const ok = thrown !== null && thrown.includes('hidden-power');
  // Species-echo gate: a state the Rust side parses must echo back the same
  // species ids (poke-engine silently maps unknown names to NONE).
  const state = setsToPokeState(importTeam(TEAM_A_TEXT), p2);
  const { results } = await runRustTasks(ctx.binaryPath, [{ id: 'echo', type: 'options', state }]);
  const echoResult = results.get('echo');
  void echoResult;
  const details = {
    converterError: thrown,
    routedToShowdownFallback: ok,
    note: 'Hidden Power variants are refused by the converter (poke-engine encoding differs); such positions must use Showdown. Species echo is validated on every Rust reply in the benchmark gate.',
  };
  return { name, mechanic: 'unsupported routing to Showdown', status: ok ? 'pass' : 'mismatch', details };
}

// ---------------------------------------------------------------------------
// Benchmark: equal-budget one-ply multi-action decisions on both engines
// ---------------------------------------------------------------------------

function candidatesForLead(sets: TrialSet[]): RustAction[] {
  const actions: RustAction[] = [];
  const moves = sets[0]!.moves ?? [];
  moves.forEach((_, i) => { actions.push(move(i)); actions.push(tera(i)); });
  for (let i = 1; i < sets.length; i++) actions.push(sw(i));
  return actions;
}

function responsesForLead(sets: TrialSet[]): RustAction[] {
  const actions: RustAction[] = [];
  (sets[0]!.moves ?? []).forEach((_, i) => actions.push(move(i)));
  actions.push(sw(1), sw(2));
  return actions;
}

interface ShowdownDecision {
  label: string;
  scores: Record<string, number | null>;
  branches: number;
  conversionMs: number;
  rolloutMs: number;
  cloneMs: number;
}

function showdownDecide(
  p1: TrialSet[], p2: TrialSet[], seed: [number, number, number, number],
  candidates: RustAction[], responses: RustAction[],
): ShowdownDecision {
  const t0 = performance.now();
  const base = buildShowdownBattle(p1, p2, seed);
  const conversionMs = performance.now() - t0;
  const rolloutStarted = performance.now();
  let cloneMs = 0;
  let branches = 0;
  const scores: Record<string, number | null> = {};
  let bestLabel = '';
  let bestScore = -Infinity;
  for (const candidate of candidates) {
    let worst: number | null = null;
    for (const response of responses) {
      branches++;
      const tc = performance.now();
      const clone = cloneBattle(base);
      cloneMs += performance.now() - tc;
      const sd = applyShowdownTurn(clone, candidate, response);
      const value = sd.valid ? scoreSummary(sd.summary) : null;
      if (value !== null) worst = worst === null ? value : Math.min(worst, value);
    }
    scores[actionId(candidate)] = worst;
    if (worst !== null && worst > bestScore) { bestScore = worst; bestLabel = actionId(candidate); }
  }
  return { label: bestLabel, scores, branches, conversionMs, rolloutMs: performance.now() - rolloutStarted, cloneMs };
}

async function runBenchmark(
  ctx: TrialContext,
  opts: { fixtureFailClosed?: boolean } = {},
): Promise<{ showdown: ExtendedBenchmarkSummary; rust: ExtendedBenchmarkSummary; labelAgreement: LabelAgreementSummary; budget: Record<string, unknown> }> {
  const fixtureMismatchCountAtStart = ctx.mismatches.length;
  const fixtureFailClosed = Boolean(opts.fixtureFailClosed) || fixtureMismatchCountAtStart > 0;
  const matchups = ['balance', 'offense', 'stall'].map(name => {
    const file = join(ROOT, `data/teams/curated/${name}.txt`);
    const validation = validateTeamFile(file);
    return { name, p1: validation.team as TrialSet[], p2: validation.team as TrialSet[] };
  });
  // Cross pairings: balance vs offense, stall vs balance, offense vs stall.
  const pairs = [
    { name: 'balance-vs-offense', p1: matchups[0]!.p1, p2: matchups[1]!.p2 },
    { name: 'stall-vs-balance', p1: matchups[2]!.p1, p2: matchups[0]!.p2 },
    { name: 'offense-vs-stall', p1: matchups[1]!.p1, p2: matchups[2]!.p2 },
  ];
  const repeats = ctx.quick ? 1 : 4;
  interface DecisionJob { pair: string; repeat: number; seedIndex: number }
  const jobs: DecisionJob[] = [];
  pairs.forEach((pair, pairIndex) => {
    for (let r = 0; r < repeats; r++) jobs.push({ pair: pair.name, repeat: r, seedIndex: pairIndex * 100 + r });
  });

  // TS-side conversion (sets -> poke state strings) is timed and charged to
  // the Rust path below, symmetric with Showdown battle construction.
  // Node CPU snapshot starts here so one-off team validation/setup is not
  // charged to either arm.
  const nodeCpuAtBenchmarkStart = process.cpuUsage();
  let tsConversionMs = 0;
  const convert = (p1: TrialSet[], p2: TrialSet[]): string => {
    const t = performance.now();
    const state = setsToPokeState(p1, p2);
    tsConversionMs += performance.now() - t;
    return state;
  };
  // Rust gate: species echo must match before any acceleration is claimed.
  const nodeCpuBeforeEchoConvert = process.cpuUsage();
  const echoTasks: RustTask[] = pairs.map(pair => ({
    id: `echo-${pair.name}`, type: 'step',
    state: convert(pair.p1, pair.p2),
    s1: move(0), s2: move(0), branchOnDamage: true,
  }));
  const echoConversionCpuMs = cpuUsageDeltaMs(nodeCpuBeforeEchoConvert, process.cpuUsage());
  const echoRun = await runRustTasksMeasured(ctx.binaryPath, echoTasks);
  const echoResults = echoRun;
  const supported = new Map<string, boolean>();
  pairs.forEach(pair => {
    const result = echoResults.results.get(`echo-${pair.name}`);
    const branches = result?.branches as RustBranch[] | undefined;
    if (!result || result.error || !branches?.length) { supported.set(pair.name, false); return; }
    const problems = rustEchoMismatches(primaryBranch(branches).state, pair.p1, pair.p2);
    supported.set(pair.name, problems.length === 0);
    if (problems.length) recordMismatch(ctx, 'benchmark-gate', `${pair.name} species echo`, 'match', problems);
  });

  // Rust decisions: one batched spawn for all supported jobs.
  const rustTasks: RustTask[] = [];
  const candidateByPair = new Map<string, RustAction[]>();
  const responseByPair = new Map<string, RustAction[]>();
  for (const pair of pairs) {
    candidateByPair.set(pair.name, candidatesForLead(pair.p1));
    responseByPair.set(pair.name, responsesForLead(pair.p2));
  }
  const nodeCpuBeforeDecideConvert = process.cpuUsage();
  for (const job of jobs) {
    const pair = pairs.find(p => p.name === job.pair)!;
    if (!supported.get(job.pair)) continue;
    rustTasks.push({
      id: `dec-${job.pair}-${job.repeat}`, type: 'decide',
      state: convert(pair.p1, pair.p2),
      candidates: candidateByPair.get(job.pair)!, responses: responseByPair.get(job.pair)!,
      branchOnDamage: true,
    });
  }
  const decideConversionCpuMs = cpuUsageDeltaMs(nodeCpuBeforeDecideConvert, process.cpuUsage());
  const rustRun = rustTasks.length
    ? await runRustTasksMeasured(ctx.binaryPath, rustTasks)
    : emptyMeasuredRun();

  const showdown: ExtendedBenchmarkSummary = {
    decisions: 0, branches: 0, wallMs: 0, conversionMs: 0, rolloutMs: 0,
    fallbackDecisions: 0, decisionsPerHour: 0, branchesPerSecond: 0, labels: {},
    cpuMs: 0, cpuHours: 0, nodeCpuMs: 0, childCpuMs: 0, binaryChildCpuMs: 0, wrapperCpuMs: 0,
    decisionsPerCpuHour: 0, safeDecisionsPerCpuHour: 0, genuineDecisions: 0, rawRustLabels: {}, labelSources: {},
  };
  const rust: ExtendedBenchmarkSummary = {
    decisions: 0, branches: 0, wallMs: echoRun.wallMs + rustRun.wallMs + tsConversionMs, conversionMs: tsConversionMs, rolloutMs: 0,
    fallbackDecisions: 0, decisionsPerHour: 0, branchesPerSecond: 0, labels: {},
    cpuMs: 0, cpuHours: 0, nodeCpuMs: 0, childCpuMs: 0, binaryChildCpuMs: 0, wrapperCpuMs: 0,
    decisionsPerCpuHour: 0, safeDecisionsPerCpuHour: 0, genuineDecisions: 0, rawRustLabels: {}, labelSources: {},
  };
  let showdownNodeCpuMs = 0;
  let fallbackShowdownCpuMs = 0;
  let genuineBranchCount = 0;
  const probes: LabelProbe[] = [];
  for (const job of jobs) {
    const pair = pairs.find(p => p.name === job.pair)!;
    const candidates = candidateByPair.get(job.pair)!;
    const responses = responseByPair.get(job.pair)!;
    const seed = battleSeed(ctx.seedBase, 5000 + job.seedIndex);
    const t0 = performance.now();
    const nodeCpuBeforeShowdown = process.cpuUsage();
    const sd = showdownDecide(pair.p1, pair.p2, seed, candidates, responses);
    const showdownJobCpuMs = cpuUsageDeltaMs(nodeCpuBeforeShowdown, process.cpuUsage());
    showdownNodeCpuMs += showdownJobCpuMs;
    showdown.wallMs += performance.now() - t0;
    showdown.conversionMs += sd.conversionMs;
    showdown.rolloutMs += sd.rolloutMs;
    showdown.branches += sd.branches;
    showdown.decisions++;
    const jobKey = `${job.pair}#${job.repeat}`;
    showdown.labels[jobKey] = sd.label;

    const rustResult = rustRun.results.get(`dec-${job.pair}-${job.repeat}`);
    // Probe the RAW Rust label first; never overwrite it with the Showdown
    // label before agreement accounting. A fallback production label is a
    // copy of Showdown and must never count as agreement.
    const rawRustLabel = rustResult && !rustResult.error && rustResult.label
      ? actionId(rustResult.label as RustAction)
      : null;
    if (rawRustLabel) rust.rawRustLabels[jobKey] = rawRustLabel;
    const genuine = !fixtureFailClosed && supported.get(job.pair) === true && rawRustLabel !== null;
    probes.push({ rawRustLabel, showdownLabel: sd.label, genuine });
    rust.decisions++;
    if (genuine) {
      rust.genuineDecisions++;
      genuineBranchCount += Number(rustResult!.branchCount ?? 0);
      rust.branches += Number(rustResult!.branchCount ?? 0);
      rust.conversionMs += Number(rustResult!.conversionMs ?? 0);
      rust.rolloutMs += Number(rustResult!.rolloutMs ?? 0);
      rust.labels[jobKey] = rawRustLabel!;
      rust.labelSources[jobKey] = 'rust-genuine';
    } else {
      // Fallback (incl. fail-closed gate): Showdown label is the production
      // label, its CPU is charged to the Rust path, and it is excluded from
      // genuine agreement.
      fallbackShowdownCpuMs += showdownJobCpuMs;
      rust.fallbackDecisions++;
      rust.branches += sd.branches;
      rust.conversionMs += sd.conversionMs;
      rust.rolloutMs += sd.rolloutMs;
      rust.wallMs += performance.now() - t0;
      rust.labels[jobKey] = sd.label;
      rust.labelSources[jobKey] = 'fallback-showdown';
      recordMismatch(ctx, 'benchmark-fallback', job.pair, 'supported',
        fixtureFailClosed ? 'fixture mismatch: fail-closed gate, routed to Showdown' : rustResult?.error ?? 'species-echo gate failed',
        'decision routed to Showdown fallback');
    }
  }
  const finalize = (summary: ExtendedBenchmarkSummary, wallMs: number) => {
    summary.decisionsPerHour = wallMs > 0 ? summary.decisions / (wallMs / 3_600_000) : 0;
    summary.branchesPerSecond = wallMs > 0 ? summary.branches / (wallMs / 1000) : 0;
    summary.cpuHours = summary.cpuMs / 3_600_000;
    summary.decisionsPerCpuHour = decisionsPerCpuHour(summary.decisions, summary.cpuMs);
    summary.safeDecisionsPerCpuHour = decisionsPerCpuHour(summary.genuineDecisions, summary.cpuMs);
  };
  // CPU accounting (mutually exclusive buckets; see note in budget):
  //  - Node CPU for the whole benchmark (process.cpuUsage) minus every
  //    showdownDecide probe = Rust-path Node CPU: echo conversion/checks,
  //    decide conversion, spawn IPC + JSON parse, label scoring/mapping.
  //  - Child CPU = benchmark binary (RUSAGE_CHILDREN delta in the python
  //    wrapper) + wrapper itself (RUSAGE_SELF total of the fresh wrapper
  //    process, so interpreter startup/imports are charged), for echo+decide.
  //  - Fallback Showdown CPU (subset of showdownNodeCpuMs) is added back to
  //    the Rust-path total; genuine-job probe CPU is reference-only.
  const totalNodeCpuMs = cpuUsageDeltaMs(nodeCpuAtBenchmarkStart, process.cpuUsage());
  const rustNodeCpuMs = Math.max(0, totalNodeCpuMs - showdownNodeCpuMs);
  const binaryChildCpuMs = echoRun.cpu.binaryChildCpuMs + rustRun.cpu.binaryChildCpuMs;
  const wrapperCpuMs = echoRun.cpu.wrapperCpuMs + rustRun.cpu.wrapperCpuMs;
  const rustChildCpuMs = binaryChildCpuMs + wrapperCpuMs;
  const rustPathCpuMs = rustNodeCpuMs + rustChildCpuMs + fallbackShowdownCpuMs;
  showdown.cpuMs = showdownNodeCpuMs;
  showdown.nodeCpuMs = showdownNodeCpuMs;
  showdown.genuineDecisions = showdown.decisions;
  showdown.labelSources = Object.fromEntries(Object.keys(showdown.labels).map(k => [k, 'showdown']));
  rust.cpuMs = rustPathCpuMs;
  rust.nodeCpuMs = rustNodeCpuMs;
  rust.childCpuMs = rustChildCpuMs;
  rust.binaryChildCpuMs = binaryChildCpuMs;
  rust.wrapperCpuMs = wrapperCpuMs;
  finalize(showdown, showdown.wallMs);
  finalize(rust, rust.wallMs);
  const labelAgreement = summarizeLabelAgreement(probes);
  const budgetEqual = pairs.every(pair =>
    candidateByPair.get(pair.name)!.length * responseByPair.get(pair.name)!.length > 0);
  return {
    showdown, rust,
    labelAgreement,
    budget: {
      candidatesPerDecision: candidateByPair.get(pairs[0]!.name)?.length ?? 0,
      responsesPerCandidate: responseByPair.get(pairs[0]!.name)?.length ?? 0,
      actionPairsPerDecision: (candidateByPair.get(pairs[0]!.name)?.length ?? 0) * (responseByPair.get(pairs[0]!.name)?.length ?? 0),
      budgetEqual,
      budgetDefinition: 'Equal action-pair budget: identical candidate and response lists are submitted to both engines per decision; Showdown branches = action pairs (one seeded world), Rust branchCount may exceed pairs due to damage branching and is reported separately, not counted as budget.',
      worldsPerDecision: 1,
      singleSeedLimitation: 'Showdown reference uses a single seeded world per action pair; Rust decide marginalizes damage branches. Label disagreement is therefore expected even for a correct engine, so this trial refuses promotion.',
      repeatsPerMatchup: repeats,
      matchups: pairs.map(p => p.name),
      branchOnDamage: true,
      supportedMatchups: pairs.filter(p => supported.get(p.name)).map(p => p.name),
      fixtureFailClosed,
      fixtureMismatchCountAtStart,
      cpu: {
        showdownNodeCpuMs,
        rustNodeCpuMs,
        binaryChildCpuMs,
        wrapperCpuMs,
        childCpuMs: rustChildCpuMs,
        fallbackShowdownCpuMs,
        rustPathCpuMs,
        echoConversionCpuMs,
        decideConversionCpuMs,
        echoBinaryChildCpuMs: echoRun.cpu.binaryChildCpuMs,
        echoWrapperCpuMs: echoRun.cpu.wrapperCpuMs,
        decideBinaryChildCpuMs: rustRun.cpu.binaryChildCpuMs,
        decideWrapperCpuMs: rustRun.cpu.wrapperCpuMs,
        genuineBranches: genuineBranchCount,
        method: 'Node: process.cpuUsage deltas. Child: python3 wrapper reports resource.getrusage(RUSAGE_CHILDREN) delta (benchmark binary user+sys) and RUSAGE_SELF total (fresh wrapper process: interpreter+imports+work) on stderr; missing marker fails the run closed. Rust-path CPU = rust Node CPU + child CPU + fallback Showdown CPU, including echo checks, conversion, spawn IPC, scoring and fallback. Raw rate counts all production decisions (incl. fallback labels); safe rate counts only genuine accelerated decisions over the same total CPU.',
      },
      note: 'CPU rates are primary (decisionsPerCpuHour / safeDecisionsPerCpuHour); legacy decisionsPerHour/branchesPerSecond are wall-clock only. Fallback copied labels never count as agreement; see labelAgreement.rawProbe vs labelAgreement.genuine.',
    },
  };
}

// ---------------------------------------------------------------------------
// CPU measurement, agreement accounting and verdict (benchmark section)
// ---------------------------------------------------------------------------

export interface ExtendedBenchmarkSummary extends BenchmarkSummary {
  cpuMs: number;
  cpuHours: number;
  nodeCpuMs: number;
  childCpuMs: number;
  binaryChildCpuMs: number;
  wrapperCpuMs: number;
  decisionsPerCpuHour: number;
  safeDecisionsPerCpuHour: number;
  genuineDecisions: number;
  rawRustLabels: Record<string, string>;
  labelSources: Record<string, string>;
}

export interface CpuUsageParts {
  nodeUserUs: number;
  nodeSystemUs: number;
  childUserUs: number;
  childSystemUs: number;
  wrapperUserUs: number;
  wrapperSystemUs: number;
}

export function cpuUsageDeltaMs(
  before: { user: number; system: number }, after: { user: number; system: number },
): number {
  return Math.max(0, (after.user - before.user) + (after.system - before.system)) / 1000;
}

export function cpuBreakdownMs(parts: CpuUsageParts) {
  const nodeCpuMs = (parts.nodeUserUs + parts.nodeSystemUs) / 1000;
  const binaryChildCpuMs = (parts.childUserUs + parts.childSystemUs) / 1000;
  const wrapperCpuMs = (parts.wrapperUserUs + parts.wrapperSystemUs) / 1000;
  const childCpuMs = binaryChildCpuMs + wrapperCpuMs;
  return { nodeCpuMs, binaryChildCpuMs, wrapperCpuMs, childCpuMs, totalCpuMs: nodeCpuMs + childCpuMs };
}

export function decisionsPerCpuHour(decisions: number, cpuMs: number): number {
  return cpuMs > 0 ? decisions / (cpuMs / 3_600_000) : 0;
}

export interface ChildRusage {
  childUserUs: number;
  childSystemUs: number;
  wrapperUserUs: number;
  wrapperSystemUs: number;
}

export function parseChildRusageStderr(stderr: string): ChildRusage | null {
  for (const line of stderr.split('\n')) {
    if (!line.startsWith('POKESHOW_RUSAGE_CHILDREN ')) continue;
    try {
      const parsed = JSON.parse(line.slice('POKESHOW_RUSAGE_CHILDREN '.length)) as ChildRusage;
      if ([parsed.childUserUs, parsed.childSystemUs, parsed.wrapperUserUs, parsed.wrapperSystemUs]
        .every(v => typeof v === 'number' && Number.isFinite(v) && v >= 0)) return parsed;
    } catch { /* keep scanning */ }
  }
  return null;
}

export interface MeasuredRustRun {
  results: Map<string, Record<string, any>>;
  wallMs: number;
  cpu: ReturnType<typeof cpuBreakdownMs> & CpuUsageParts;
  stderr: string;
}

const PY_RUSAGE_WRAPPER = [
  'import json, resource, subprocess, sys',
  'binary = sys.argv[1]',
  'def snap():',
  '    c = resource.getrusage(resource.RUSAGE_CHILDREN)',
  '    s = resource.getrusage(resource.RUSAGE_SELF)',
  '    return (c.ru_utime, c.ru_stime, s.ru_utime, s.ru_stime)',
  'before = snap()',
  'data = sys.stdin.buffer.read()',
  'proc = subprocess.run([binary], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)',
  'after = snap()',
  'if proc.stderr: sys.stderr.buffer.write(proc.stderr)',
  'sys.stdout.buffer.write(proc.stdout)',
  'payload = {',
  '    "childUserUs": int(round((after[0] - before[0]) * 1000000)),',
  '    "childSystemUs": int(round((after[1] - before[1]) * 1000000)),',
  '    "wrapperUserUs": int(round(after[2] * 1000000)),',
  '    "wrapperSystemUs": int(round(after[3] * 1000000)),',
  '}',
  'sys.stderr.write("POKESHOW_RUSAGE_CHILDREN " + json.dumps(payload) + "\\n")',
  'sys.exit(proc.returncode)',
].join('\n');

/**
 * Run one batched Rust task set through a python3 rusage wrapper so the
 * benchmark binary's real user+sys CPU (RUSAGE_CHILDREN) plus the wrapper's
 * own CPU (RUSAGE_SELF) are reported on stderr. Fails closed (throws) when
 * the marker is missing instead of silently falling back to wall clock.
 */
export async function runRustTasksMeasured(
  binaryPath: string, tasks: RustTask[],
): Promise<MeasuredRustRun> {
  const started = performance.now();
  const nodeBefore = process.cpuUsage();
  const payload = JSON.stringify({ tasks });
  const { stdout, stderr, code } = await new Promise<{ stdout: string; stderr: string; code: number }>((resolve, reject) => {
    const child = spawn('python3', ['-c', PY_RUSAGE_WRAPPER, binaryPath], { stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '';
    let err = '';
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => { out += chunk; });
    child.stderr.on('data', (chunk: Buffer) => { err += chunk.toString(); });
    child.on('error', reject);
    child.on('close', c => resolve({ stdout: out, stderr: err, code: c ?? -1 }));
    child.stdin.end(payload);
  });
  if (code !== 0) throw new Error(`rust binary via rusage wrapper exited ${code}: ${stderr.slice(0, 500)}`);
  const rusage = parseChildRusageStderr(stderr);
  if (!rusage) throw new Error('missing POKESHOW_RUSAGE_CHILDREN marker on wrapper stderr; refusing wall-clock-only CPU');
  const parsed = JSON.parse(stdout) as { results: Record<string, any>[] };
  const nodeAfter = process.cpuUsage();
  const results = new Map<string, Record<string, any>>();
  for (const result of parsed.results) results.set(String(result.id), result);
  const parts: CpuUsageParts = {
    nodeUserUs: Math.max(0, nodeAfter.user - nodeBefore.user),
    nodeSystemUs: Math.max(0, nodeAfter.system - nodeBefore.system),
    childUserUs: rusage.childUserUs,
    childSystemUs: rusage.childSystemUs,
    wrapperUserUs: rusage.wrapperUserUs,
    wrapperSystemUs: rusage.wrapperSystemUs,
  };
  return { results, wallMs: performance.now() - started, cpu: { ...cpuBreakdownMs(parts), ...parts }, stderr };
}

function emptyMeasuredRun(): MeasuredRustRun {
  const parts: CpuUsageParts = {
    nodeUserUs: 0, nodeSystemUs: 0, childUserUs: 0, childSystemUs: 0, wrapperUserUs: 0, wrapperSystemUs: 0,
  };
  return { results: new Map(), wallMs: 0, cpu: { ...cpuBreakdownMs(parts), ...parts }, stderr: '' };
}

export interface LabelProbe {
  rawRustLabel: string | null;
  showdownLabel: string;
  genuine: boolean;
}

export interface AgreementCounts { agree: number; total: number; rate: number }

export interface LabelAgreementSummary {
  agree: number;
  total: number;
  rate: number;
  genuine: AgreementCounts;
  rawProbe: AgreementCounts;
  fallbackExcluded: number;
}

export function summarizeLabelAgreement(probes: LabelProbe[]): LabelAgreementSummary {
  let rawAgree = 0;
  let rawTotal = 0;
  let genuineAgree = 0;
  let genuineTotal = 0;
  for (const probe of probes) {
    if (probe.rawRustLabel !== null && probe.rawRustLabel !== '') {
      rawTotal++;
      if (probe.rawRustLabel === probe.showdownLabel) rawAgree++;
      if (probe.genuine) {
        genuineTotal++;
        if (probe.rawRustLabel === probe.showdownLabel) genuineAgree++;
      }
    }
  }
  const genuine: AgreementCounts = {
    agree: genuineAgree, total: genuineTotal, rate: genuineTotal > 0 ? genuineAgree / genuineTotal : 0,
  };
  return {
    agree: genuineAgree,
    total: genuineTotal,
    rate: genuine.rate,
    genuine,
    rawProbe: { agree: rawAgree, total: rawTotal, rate: rawTotal > 0 ? rawAgree / rawTotal : 0 },
    fallbackExcluded: probes.length - genuineTotal,
  };
}

export interface BenchmarkVerdictInput {
  fixtureClean: boolean;
  supportedMechanics: string[];
  failedMechanics: string[];
  showdownDecisionsPerCpuHour: number;
  rawDecisionsPerCpuHour: number;
  safeDecisionsPerCpuHour: number;
  genuine: AgreementCounts;
  rawProbe: AgreementCounts;
}

export function buildBenchmarkVerdict(input: BenchmarkVerdictInput) {
  const failClosed = !input.fixtureClean;
  const reasons: string[] = ['single-seed-showdown-reference'];
  if (failClosed) reasons.push('fixture-mismatch-fail-closed');
  if (input.genuine.total === 0) reasons.push('no-genuine-accelerated-labels');
  const measuredGainSafePerCpuHour = input.showdownDecisionsPerCpuHour > 0
    ? input.safeDecisionsPerCpuHour / input.showdownDecisionsPerCpuHour : 0;
  const measuredGainRawPerCpuHour = input.showdownDecisionsPerCpuHour > 0
    ? input.rawDecisionsPerCpuHour / input.showdownDecisionsPerCpuHour : 0;
  const recommendation = failClosed
    ? `Refuse promotion / do not scale Rust: fail closed on fixture mismatch (${input.failedMechanics.join('; ') || 'see fixtures'}); route every decision to Showdown. Safe (genuine-only) rate ${input.safeDecisionsPerCpuHour.toFixed(1)} vs raw rate ${input.rawDecisionsPerCpuHour.toFixed(1)} decisions/CPU-hour (Showdown ${input.showdownDecisionsPerCpuHour.toFixed(1)}); single-seed reference also prevents promotion.`
    : `Refuse promotion / do not scale Rust beyond a measurement probe: the Showdown reference is single-seed (one world per action pair) while Rust marginalizes damage branches, so label disagreement is expected even for a correct engine and cannot justify promotion. Safe (genuine-only) rate ${input.safeDecisionsPerCpuHour.toFixed(1)} vs raw rate ${input.rawDecisionsPerCpuHour.toFixed(1)} decisions/CPU-hour (Showdown ${input.showdownDecisionsPerCpuHour.toFixed(1)}); genuine agreement ${input.genuine.agree}/${input.genuine.total}, raw-probe agreement ${input.rawProbe.agree}/${input.rawProbe.total} (fallback copies excluded). Route anything unsupported to Showdown.`;
  return {
    promotion: 'refused' as const,
    failClosed,
    reasons,
    recommendation,
    singleSeedLimitation: 'Single-seed Showdown reference (one world per action pair) vs Rust damage-branch marginalization: disagreement is expected even for a correct engine; this trial reports rates/agreement but refuses promotion.',
    supportedMechanics: input.supportedMechanics,
    unsupportedOrMismatchedMechanics: input.failedMechanics,
    measuredGainSafePerCpuHour,
    measuredGainRawPerCpuHour,
    measuredGainDecisionsPerHour: measuredGainSafePerCpuHour,
    labelAgreementRate: input.genuine.rate,
    rawLabelAgreementRate: input.rawProbe.rate,
  };
}

// ---------------------------------------------------------------------------
// Trial driver
// ---------------------------------------------------------------------------

export interface TrialReport {
  meta: Record<string, unknown>;
  fixtures: FixtureResult[];
  mismatches: Mismatch[];
  benchmark: Record<string, unknown>;
  verdict: Record<string, unknown>;
}

export interface RunTrialOptions {
  binaryPath: string;
  quick?: boolean;
  build?: boolean;
  seedBase?: number;
}

export async function runTrial(opts: RunTrialOptions): Promise<TrialReport> {
  if (opts.build) {
    execFileSync('cargo', ['build', '--release', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], { stdio: 'inherit' });
  }
  const ctx: TrialContext = {
    binaryPath: opts.binaryPath,
    mismatches: [],
    seedBase: opts.seedBase ?? 20261212,
    quick: opts.quick ?? false,
  };
  const fixtures: FixtureResult[] = [];
  fixtures.push(await fixtureActionMapping(ctx));
  fixtures.push(await fixtureSwitchOrder(ctx));
  fixtures.push(await fixtureForcedReplacement(ctx));
  fixtures.push(await fixtureTera(ctx));
  fixtures.push(await fixtureHazards(ctx));
  fixtures.push(await fixtureItemLoss(ctx));
  fixtures.push(await fixtureDamageRange(ctx));
  fixtures.push(await fixtureStochasticAccuracy(ctx));
  fixtures.push(await fixtureStochasticSecondary(ctx));
  fixtures.push(await fixtureUnsupportedRouting(ctx));

  const supportedMechanics = fixtures.filter(f => f.status === 'pass').map(f => f.mechanic);
  const failedMechanics = fixtures.filter(f => f.status !== 'pass').map(f => `${f.mechanic} (${f.status})`);
  const fixtureClean = failedMechanics.length === 0 && ctx.mismatches.length === 0;
  const benchmark = await runBenchmark(ctx, { fixtureFailClosed: !fixtureClean });
  const rustBench = benchmark.rust;
  const sdBench = benchmark.showdown;
  const verdictCore = buildBenchmarkVerdict({
    fixtureClean,
    supportedMechanics,
    failedMechanics,
    showdownDecisionsPerCpuHour: sdBench.decisionsPerCpuHour,
    rawDecisionsPerCpuHour: rustBench.decisionsPerCpuHour,
    safeDecisionsPerCpuHour: rustBench.safeDecisionsPerCpuHour,
    genuine: benchmark.labelAgreement.genuine,
    rawProbe: benchmark.labelAgreement.rawProbe,
  });
  const { recommendation } = verdictCore;
  let showdownVersion = 'unknown';
  try {
    const pkg = JSON.parse(readFileSync(join(ROOT, 'node_modules/pokemon-showdown/package.json'), 'utf8')) as { version?: string };
    showdownVersion = pkg.version ?? 'unknown';
  } catch { /* recorded as unknown */ }
  let gitCommit: string | null = null;
  try {
    gitCommit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch { gitCommit = null; }
  return {
    meta: {
      generatedAt: new Date().toISOString(),
      pokeEngine: '=0.0.48',
      pokeEngineFeatures: ['gen9', 'terastallization'],
      showdownVersion,
      node: process.version,
      platform: platform(),
      arch: arch(),
      cpu: cpus()[0]?.model ?? 'unknown',
      cpuCount: cpus().length,
      gitCommit,
      binaryPath: opts.binaryPath,
      quick: ctx.quick,
      seedBase: ctx.seedBase,
      rerunCommand: 'cargo build --release --manifest-path rust/Cargo.toml && npx tsx scripts/rust-trial.ts --out data/runs/m8a-rust',
    },
    fixtures,
    mismatches: ctx.mismatches,
    benchmark: benchmark as unknown as Record<string, unknown>,
    verdict: {
      ...verdictCore,
      recommendation,
      scaleRustOnlyIf: 'never from this single-seed trial: promotion is refused even at high safe CPU gain/agreement; unsupported or mismatched positions fail closed to Showdown (ENGINE_REPAIR_PLAN 8A)',
      rustFallbackDecisions: rustBench.fallbackDecisions,
      rustGenuineDecisions: rustBench.genuineDecisions,
      rustDecisionsPerCpuHourRaw: rustBench.decisionsPerCpuHour,
      rustDecisionsPerCpuHourSafe: rustBench.safeDecisionsPerCpuHour,
      showdownDecisionsPerCpuHour: sdBench.decisionsPerCpuHour,
    },
  };
}

function summaryMarkdown(report: TrialReport): string {
  const lines: string[] = [];
  lines.push('# M8A Rust feasibility trial');
  lines.push('');
  lines.push(`- Generated: ${String(report.meta.generatedAt)}`);
  lines.push(`- poke-engine: ${String(report.meta.pokeEngine)} (features gen9, terastallization)`);
  lines.push(`- pokemon-showdown: ${String(report.meta.showdownVersion)}`);
  lines.push(`- Host: ${String(report.meta.cpu)} (${String(report.meta.platform)}/${String(report.meta.arch)}), node ${String(report.meta.node)}`);
  lines.push(`- Rerun: \`${String(report.meta.rerunCommand)}\``);
  lines.push('');
  lines.push('## Differential fixtures');
  lines.push('');
  lines.push('| Fixture | Mechanic | Status |');
  lines.push('|---|---|---|');
  for (const fixture of report.fixtures) lines.push(`| ${fixture.name} | ${fixture.mechanic} | ${fixture.status} |`);
  lines.push('');
  lines.push('## Benchmark (equal budget, end to end)');
  lines.push('');
  const bench = report.benchmark as unknown as {
    showdown: ExtendedBenchmarkSummary; rust: ExtendedBenchmarkSummary;
    labelAgreement: LabelAgreementSummary;
    budget: Record<string, unknown>;
  };
  lines.push('| Engine | Decisions | Branches | Wall ms | Conversion ms | Rollout ms | Fallback decisions | Decisions/hour (wall) | Branches/s | CPU ms | Decisions/CPU-hour (raw) | Decisions/CPU-hour (safe/genuine) |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const [label, s] of [['showdown', bench.showdown], ['rust', bench.rust]] as const) {
    lines.push(`| ${label} | ${s.decisions} | ${s.branches} | ${s.wallMs.toFixed(1)} | ${s.conversionMs.toFixed(1)} | ${s.rolloutMs.toFixed(1)} | ${s.fallbackDecisions} | ${s.decisionsPerHour.toFixed(1)} | ${s.branchesPerSecond.toFixed(1)} | ${(s.cpuMs ?? 0).toFixed(1)} | ${(s.decisionsPerCpuHour ?? 0).toFixed(1)} | ${(s.safeDecisionsPerCpuHour ?? 0).toFixed(1)} |`);
  }
  lines.push('');
  lines.push(`CPU method: Node process.cpuUsage + real child user+sys via python RUSAGE_CHILDREN/RUSAGE_SELF (echo, conversion, spawn IPC, scoring, fallback included). Rust raw rate counts all production decisions; safe rate counts only genuine accelerated decisions over the same CPU.`);
  lines.push('');
  lines.push(`Budget: ${JSON.stringify(bench.budget?.actionPairsPerDecision ?? '')} action pairs/decision, equal=${String(bench.budget?.budgetEqual ?? '')}, worlds/decision=${String(bench.budget?.worldsPerDecision ?? '')}. Limitation: ${String(bench.budget?.singleSeedLimitation ?? 'single-seed Showdown reference; promotion refused')}`);
  lines.push('');
  lines.push(`Decision-label agreement (genuine only): ${bench.labelAgreement.genuine?.agree ?? bench.labelAgreement.agree}/${bench.labelAgreement.genuine?.total ?? bench.labelAgreement.total}; raw-probe agreement: ${bench.labelAgreement.rawProbe?.agree ?? 0}/${bench.labelAgreement.rawProbe?.total ?? 0}; fallback excluded: ${bench.labelAgreement.fallbackExcluded ?? 0} (fallback copied labels never count).`);
  lines.push('');
  lines.push('## Verdict');
  lines.push('');
  lines.push(String((report.verdict as { recommendation: string }).recommendation));
  lines.push('');
  if (report.mismatches.length) {
    lines.push('## Mismatches');
    lines.push('');
    for (const m of report.mismatches) {
      lines.push(`- ${m.fixture} / ${m.field}: showdown=${JSON.stringify(m.showdown)} rust=${JSON.stringify(m.rust)}${m.note ? ` (${m.note})` : ''}`);
    }
    lines.push('');
  }
  lines.push('Full distributions, per-decision labels and timings are in report.json.');
  return `${lines.join('\n')}\n`;
}

async function main(argv: string[]): Promise<void> {
  const args = new Map<string, string>();
  let quick = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--quick') quick = true;
    else if (arg === '--no-build') args.set(arg, 'true');
    else if (arg === '--out') { args.set(arg, argv[i + 1] ?? ''); i++; }
  }
  const outDir = args.get('--out') ?? join(ROOT, 'data/runs/m8a-rust');
  const binaryPath = join(ROOT, 'rust/target/release/pokeshow-rust-trial');
  const build = !args.has('--no-build');
  const report = await runTrial({ binaryPath, quick, build });
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'report.json'), `${JSON.stringify(report, null, 2)}\n`);
  writeFileSync(join(outDir, 'summary.md'), summaryMarkdown(report));
  const bench = report.benchmark as unknown as { showdown: BenchmarkSummary; rust: BenchmarkSummary };
  console.log(`fixtures: ${report.fixtures.map(f => `${f.name}=${f.status}`).join(' ')}`);
  console.log(`showdown: ${bench.showdown.decisions} decisions, ${bench.showdown.decisionsPerHour.toFixed(1)}/hour`);
  console.log(`rust: ${bench.rust.decisions} decisions (${bench.rust.fallbackDecisions} fallback), ${bench.rust.decisionsPerHour.toFixed(1)}/hour`);
  console.log(`report: ${join(outDir, 'report.json')}`);
  if (!existsSync(binaryPath)) throw new Error(`rust binary missing at ${binaryPath}`);
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  main(process.argv.slice(2)).catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
