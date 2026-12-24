import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import Showdown from 'pokemon-showdown';
import { PlayerView } from '../engine/state.js';
import { deriveSeed, Prng } from '../engine/prng.js';
import type { Observation, ObservedPokemon, PlayerId } from '../engine/types.js';
import { sampleOpponentTeams, plausibleMoves } from '../policies/search-sets.js';
import { typesOf, typeMultiplier } from '../policies/damage.js';
import type { UsagePrior } from './set-inference.js';
import type { ReplayRecord } from './replay-archive.js';

const { Dex } = Showdown;

/**
 * Milestone 8A opponent-reply predictor inputs.
 *
 * For every turn and both sides we emit one example predicting the acting
 * side's pre-decision behaviour: `y=1` for a voluntary switch, `y=0` for a
 * move (with `moveId`). Features and `moveProbs` are computed ONLY from the
 * public protocol lines applied to a `PlayerView` before that turn's first
 * action line — no private requests, no future lines, no hidden sets.
 * `moveProbs` is P(move = m | actor moves), marginalized over the actor's
 * plausible hidden sets via `sampleOpponentTeams` from the predictor's
 * (public-only) observation, in which the actor is the sampled opponent.
 * A row is never dropped because its actual move was not predicted.
 */

export type RepliesPrior = UsagePrior;

export interface ReplyRow {
  battleHash: string;
  turn: number;
  side: PlayerId;
  x: number[];
  y: 0 | 1;
  moveId: string | null;
  species: string;
  moveProbs: Record<string, number>;
}

export interface RepliesCounts {
  battles: number;
  turns: number;
  rows: number;
  switchRows: number;
  moveRows: number;
  skippedNoActive: number;
  skippedDrag: number;
  skippedReplace: number;
  skippedSwitchAfterMove: number;
  skippedFaintedBeforeActing: number;
  skippedCant: number;
  skippedNoAction: number;
  [key: string]: number;
}

function emptyCounts(): RepliesCounts {
  return {
    battles: 0,
    turns: 0,
    rows: 0,
    switchRows: 0,
    moveRows: 0,
    skippedNoActive: 0,
    skippedDrag: 0,
    skippedReplace: 0,
    skippedSwitchAfterMove: 0,
    skippedFaintedBeforeActing: 0,
    skippedCant: 0,
    skippedNoAction: 0,
  };
}

export interface ExtractReplyRowsOptions {
  battleHash: string;
  prior?: UsagePrior;
  /** Sampled opponent teams per row for move marginalization (0 = prior only). */
  samples?: number;
  seedBase?: number;
}

export interface RepliesPartitions {
  train: readonly string[];
  evaluation: readonly string[];
  excluded?: readonly string[];
}

export interface ExtractRepliesResult {
  trainRows: ReplyRow[];
  evaluationRows: ReplyRow[];
  trainCounts: RepliesCounts;
  evaluationCounts: RepliesCounts;
  excludedBattles: number;
}

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
const other = (p: PlayerId): PlayerId => (p === 'p1' ? 'p2' : 'p1');
const clip = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const sanitize = (v: number | undefined): number =>
  v !== undefined && Number.isFinite(v) ? v : 0;

const SIDES: PlayerId[] = ['p1', 'p2'];
const STATUSES = ['brn', 'par', 'psn', 'tox', 'slp', 'frz'] as const;
const BOOSTS = ['atk', 'def', 'spa', 'spd', 'spe', 'acc', 'eva'] as const;
const SIDE_CONDITIONS = [
  'stealthrock',
  'spikes',
  'toxicspikes',
  'stickyweb',
  'reflect',
  'lightscreen',
  'auroraveil',
  'tailwind',
] as const;
const HAZARDS: readonly string[] = ['stealthrock', 'spikes', 'toxicspikes', 'stickyweb'];

export const REPLIES_FEATURE_NAMES: readonly string[] = [
  'turn_scaled',
  'turn_is_first',
  'side_is_p2',
  'actor_hp',
  'self_hp',
  'hp_diff',
  ...STATUSES.map((s) => `actor_status_${s}`),
  ...STATUSES.map((s) => `self_status_${s}`),
  ...BOOSTS.map((s) => `actor_boost_${s}`),
  ...BOOSTS.map((s) => `self_boost_${s}`),
  'actor_terastallized',
  'self_terastallized',
  'actor_revealed_moves',
  'self_revealed_moves',
  'actor_item_known',
  'actor_item_removed',
  'actor_ability_known',
  'self_item_known',
  'self_item_removed',
  'self_ability_known',
  'actor_alive',
  'self_alive',
  'actor_roster',
  'self_roster',
  'actor_bench_hp_mean',
  'self_bench_hp_mean',
  'actor_base_spe_diff',
  'actor_bst_diff',
  'actor_type_eff_log2',
  'self_type_eff_log2',
  'weather_rain',
  'weather_sand',
  'weather_sun',
  'weather_snow',
  'terrain_electric',
  'terrain_grassy',
  'terrain_misty',
  'terrain_psychic',
  ...SIDE_CONDITIONS.map((c) => `actor_side_${c}`),
  ...SIDE_CONDITIONS.map((c) => `self_side_${c}`),
  'actor_side_hazards',
  'self_side_hazards',
];

interface SpeciesInfo {
  exists: boolean;
  spe: number;
  bst: number;
}
const speciesInfoCache = new Map<string, SpeciesInfo>();
function speciesInfo(species: string): SpeciesInfo {
  const key = toId(species);
  let info = speciesInfoCache.get(key);
  if (!info) {
    const dexSpecies = Dex.species.get(species);
    if (dexSpecies.exists) {
      const bs = dexSpecies.baseStats;
      info = { exists: true, spe: bs.spe, bst: bs.hp + bs.atk + bs.def + bs.spa + bs.spd + bs.spe };
    } else {
      info = { exists: false, spe: 0, bst: 0 };
    }
    speciesInfoCache.set(key, info);
  }
  return info;
}

function maxTypeEffLog2(attacker: ObservedPokemon, defender: ObservedPokemon): number {
  const atkTypes = typesOf(attacker);
  const defTypes = typesOf(defender);
  if (atkTypes.length === 0 || defTypes.length === 0) return 0;
  let best = 0;
  for (const t of atkTypes) best = Math.max(best, typeMultiplier(t, defTypes));
  if (best <= 0) return -3;
  return clip(Math.log2(best), -3, 3);
}

/**
 * PlayerView keys preview (`|poke|`) slots by species but switch-in slots by
 * nickname, so a nicknamed Pokemon that has switched in appears twice: a
 * never-active preview phantom whose ident suffix equals its species, plus
 * the real entry keyed by nickname. Drop the phantom when a switch-keyed
 * entry for the same species exists; merge revealed moves either way.
 */
function dedupeRoster(mons: readonly ObservedPokemon[]): ObservedPokemon[] {
  const groups = new Map<string, ObservedPokemon[]>();
  for (const mon of mons) {
    const key = toId(mon.species);
    const group = groups.get(key);
    if (group) group.push(mon);
    else groups.set(key, [mon]);
  }
  const out: ObservedPokemon[] = [];
  for (const group of groups.values()) {
    if (group.length === 1) {
      out.push(group[0]!);
      continue;
    }
    const suffixOf = (m: ObservedPokemon) => {
      const idx = m.ident.indexOf(':');
      return idx >= 0 ? m.ident.slice(idx + 1).trim() : m.ident;
    };
    const switchKeyed = group.filter((m) => suffixOf(m) !== m.species);
    const pool = switchKeyed.length > 0 ? switchKeyed : group;
    const base =
      pool.find((m) => m.active) ?? pool.find((m) => m.fainted) ?? pool[0]!;
    const revealed = new Set<string>();
    for (const m of group) for (const mv of m.revealedMoves) revealed.add(mv);
    out.push({
      ...base,
      revealedMoves: [...revealed],
      revealedItem: base.revealedItem ?? group.find((m) => m.revealedItem)?.revealedItem,
      revealedAbility: base.revealedAbility ?? group.find((m) => m.revealedAbility)?.revealedAbility,
    });
  }
  return out;
}

interface TurnSnapshot {
  /** Observation from the predictor (the other side); actor is the sampled opponent. */
  observation: Observation;
  actorMon: ObservedPokemon | null;
  selfMon: ObservedPokemon | null;
  actorRoster: ObservedPokemon[];
  selfRoster: ObservedPokemon[];
}

function snapshotFor(
  actor: PlayerId,
  views: Record<PlayerId, PlayerView>,
  battleHash: string,
  turn: number,
): TurnSnapshot {
  const predictor = other(actor);
  const view = views[predictor];
  const actorRoster = dedupeRoster(view.snapshot(actor));
  const selfRoster = dedupeRoster(view.snapshot(predictor));
  const actorActive = actorRoster.filter((m) => m.active);
  const selfActive = selfRoster.filter((m) => m.active);
  const observation: Observation = {
    battleId: battleHash,
    turn,
    player: predictor,
    format: 'gen9ou',
    requestType: 'move',
    self: {
      active: selfActive,
      bench: selfRoster.filter((m) => !m.active),
      roster: selfRoster,
    },
    opponent: { active: actorActive, revealed: actorRoster },
    field: view.field(),
    history: [...view.history],
  };
  return {
    observation,
    actorMon: actorActive[0] ?? null,
    selfMon: selfActive[0] ?? null,
    actorRoster,
    selfRoster,
  };
}

function benchHpMean(roster: readonly ObservedPokemon[]): number {
  const bench = roster.filter((m) => !m.active && !m.fainted);
  if (bench.length === 0) return 0;
  return bench.reduce((s, m) => s + clip(m.hpPercent, 0, 100), 0) / bench.length / 100;
}

function aliveCount(roster: readonly ObservedPokemon[]): number {
  return roster.filter((m) => !m.fainted).length;
}

function buildFeatures(
  turn: number,
  actorSide: PlayerId,
  snap: TurnSnapshot,
): number[] {
  const actor = snap.actorMon!;
  const self = snap.selfMon;
  const field = snap.observation.field;
  const f: Record<string, number> = {};
  f['turn_scaled'] = Math.min(turn, 100) / 100;
  f['turn_is_first'] = turn === 1 ? 1 : 0;
  f['side_is_p2'] = actorSide === 'p2' ? 1 : 0;
  f['actor_hp'] = clip(actor.hpPercent, 0, 100) / 100;
  f['self_hp'] = self ? clip(self.hpPercent, 0, 100) / 100 : 0;
  f['hp_diff'] = f['actor_hp']! - f['self_hp']!;
  for (const s of STATUSES) {
    f[`actor_status_${s}`] = toId(actor.status) === s ? 1 : 0;
    f[`self_status_${s}`] = self && toId(self.status) === s ? 1 : 0;
  }
  for (const b of BOOSTS) {
    f[`actor_boost_${b}`] = clip(actor.boosts[b] ?? 0, -6, 6) / 6;
    f[`self_boost_${b}`] = self ? clip(self.boosts[b] ?? 0, -6, 6) / 6 : 0;
  }
  f['actor_terastallized'] = actor.terastallized ? 1 : 0;
  f['self_terastallized'] = self?.terastallized ? 1 : 0;
  f['actor_revealed_moves'] = Math.min(actor.revealedMoves.length, 4) / 4;
  f['self_revealed_moves'] = self ? Math.min(self.revealedMoves.length, 4) / 4 : 0;
  f['actor_item_known'] = actor.revealedItem ? 1 : 0;
  f['actor_item_removed'] = actor.itemRemoved ? 1 : 0;
  f['actor_ability_known'] = actor.revealedAbility ? 1 : 0;
  f['self_item_known'] = self?.revealedItem ? 1 : 0;
  f['self_item_removed'] = self?.itemRemoved ? 1 : 0;
  f['self_ability_known'] = self?.revealedAbility ? 1 : 0;
  f['actor_alive'] = aliveCount(snap.actorRoster) / 6;
  f['self_alive'] = aliveCount(snap.selfRoster) / 6;
  f['actor_roster'] = Math.min(snap.actorRoster.length, 6) / 6;
  f['self_roster'] = Math.min(snap.selfRoster.length, 6) / 6;
  f['actor_bench_hp_mean'] = benchHpMean(snap.actorRoster);
  f['self_bench_hp_mean'] = benchHpMean(snap.selfRoster);
  const aInfo = speciesInfo(actor.species);
  const sInfo = self ? speciesInfo(self.species) : { exists: false, spe: 0, bst: 0 };
  f['actor_base_spe_diff'] =
    aInfo.exists && sInfo.exists ? clip((aInfo.spe - sInfo.spe) / 200, -1, 1) : 0;
  f['actor_bst_diff'] =
    aInfo.exists && sInfo.exists ? clip((aInfo.bst - sInfo.bst) / 600, -1, 1) : 0;
  f['actor_type_eff_log2'] = self ? maxTypeEffLog2(actor, self) : 0;
  f['self_type_eff_log2'] = self ? maxTypeEffLog2(self, actor) : 0;
  const weather = toId(field.weather);
  f['weather_rain'] = weather.includes('rain') ? 1 : 0;
  f['weather_sand'] = weather.includes('sand') ? 1 : 0;
  f['weather_sun'] = weather.includes('sun') ? 1 : 0;
  f['weather_snow'] = weather.includes('snow') || weather.includes('hail') ? 1 : 0;
  const terrain = toId(field.terrain);
  f['terrain_electric'] = terrain.includes('electric') ? 1 : 0;
  f['terrain_grassy'] = terrain.includes('grassy') ? 1 : 0;
  f['terrain_misty'] = terrain.includes('misty') ? 1 : 0;
  f['terrain_psychic'] = terrain.includes('psychic') ? 1 : 0;
  const actorSideIds = new Set((field.sides[actorSide] ?? []).map(toId));
  const selfSideIds = new Set((field.sides[other(actorSide)] ?? []).map(toId));
  for (const c of SIDE_CONDITIONS) {
    f[`actor_side_${c}`] = actorSideIds.has(c) ? 1 : 0;
    f[`self_side_${c}`] = selfSideIds.has(c) ? 1 : 0;
  }
  f['actor_side_hazards'] = HAZARDS.filter((h) => actorSideIds.has(h)).length / 4;
  f['self_side_hazards'] = HAZARDS.filter((h) => selfSideIds.has(h)).length / 4;

  return REPLIES_FEATURE_NAMES.map((name) => {
    if (!(name in f)) throw new Error(`Internal feature mismatch: missing ${name}`);
    return sanitize(f[name]);
  });
}

function priorMoveProbs(species: string, prior?: UsagePrior): Record<string, number> {
  const entry = prior?.[toId(species)];
  const moves = entry?.moves ?? {};
  const positive = Object.entries(moves).filter(
    ([, w]) => typeof w === 'number' && Number.isFinite(w) && w > 0,
  );
  const total = positive.reduce((s, [, w]) => s + w, 0);
  if (total > 0) {
    const out: Record<string, number> = {};
    for (const [move, w] of positive.sort((a, b) => b[1] - a[1])) out[toId(move)] = w / total;
    return out;
  }
  const plausible = plausibleMoves(species, []);
  if (plausible.length > 0) {
    const out: Record<string, number> = {};
    for (const m of plausible) out[toId(m)] = 1 / plausible.length;
    return out;
  }
  return {};
}

function computeMoveProbs(
  snap: TurnSnapshot,
  prior: UsagePrior | undefined,
  samples: number,
  rng: Prng,
): Record<string, number> {
  const species = snap.actorMon!.species;
  if (samples > 0) {
    const teams = sampleOpponentTeams(snap.observation, rng, samples, prior ? { prior } : undefined);
    const counts = new Map<string, number>();
    let matched = 0;
    for (const team of teams) {
      const set = team.find((s) => toId(s.species) === toId(species));
      if (!set) continue;
      matched++;
      for (const moveId of new Set(set.moves.map(toId))) {
        if (moveId) counts.set(moveId, (counts.get(moveId) ?? 0) + 1);
      }
    }
    if (matched > 0 && counts.size > 0) {
      const total = [...counts.values()].reduce((s, v) => s + v, 0);
      const out: Record<string, number> = {};
      for (const [moveId, count] of [...counts.entries()].sort(
        (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
      )) {
        out[moveId] = count / total;
      }
      return out;
    }
  }
  return priorMoveProbs(species, prior);
}

function sideOfIdent(ident: string): PlayerId | null {
  if (ident.startsWith('p1')) return 'p1';
  if (ident.startsWith('p2')) return 'p2';
  return null;
}

interface PendingTurn {
  turn: number;
  lines: string[];
  snapshots: Record<PlayerId, TurnSnapshot>;
}

type SideAction =
  | { kind: 'move'; moveId: string }
  | { kind: 'switch' };

function finalizeTurn(
  pending: PendingTurn,
  battleHash: string,
  prior: UsagePrior | undefined,
  samples: number,
  seedBase: number,
  counts: RepliesCounts,
  rows: ReplyRow[],
): void {
  counts.turns++;
  const actions = new Map<PlayerId, SideAction>();
  const forced = new Map<PlayerId, string>();
  const cantSides = new Set<PlayerId>();
  const faintedSides = new Set<PlayerId>();
  let anyMoveSeen = false;

  for (const line of pending.lines) {
    const parts = line.split('|');
    const tag = parts[1] ?? '';
    if (tag === 'move') {
      anyMoveSeen = true;
      const side = sideOfIdent(parts[2] ?? '');
      if (side && !actions.has(side) && !forced.has(side)) {
        actions.set(side, { kind: 'move', moveId: toId(parts[3] ?? '') });
      }
    } else if (tag === 'cant') {
      anyMoveSeen = true;
      const side = sideOfIdent(parts[2] ?? '');
      if (side) cantSides.add(side);
    } else if (tag === 'switch') {
      const side = sideOfIdent(parts[2] ?? '');
      if (!side || actions.has(side) || forced.has(side)) continue;
      if (faintedSides.has(side)) forced.set(side, 'switchAfterFaint');
      else if (anyMoveSeen) forced.set(side, 'switchAfterMove');
      else actions.set(side, { kind: 'switch' });
    } else if (tag === 'drag') {
      const side = sideOfIdent(parts[2] ?? '');
      if (side && !actions.has(side)) forced.set(side, 'drag');
    } else if (tag === 'replace') {
      const side = sideOfIdent(parts[2] ?? '');
      if (side && !actions.has(side)) forced.set(side, 'replace');
    } else if (tag === 'faint') {
      const side = sideOfIdent(parts[2] ?? '');
      if (side) faintedSides.add(side);
    }
  }

  for (const side of SIDES) {
    const snap = pending.snapshots[side];
    const action = actions.get(side);
    if (!snap.actorMon) {
      counts.skippedNoActive++;
      continue;
    }
    if (!action) {
      const reason = forced.get(side);
      if (reason === 'drag') counts.skippedDrag++;
      else if (reason === 'replace') counts.skippedReplace++;
      else if (reason === 'switchAfterMove') counts.skippedSwitchAfterMove++;
      else if (reason === 'switchAfterFaint' || faintedSides.has(side)) counts.skippedFaintedBeforeActing++;
      else if (cantSides.has(side)) counts.skippedCant++;
      else counts.skippedNoAction++;
      continue;
    }
    const rng = new Prng(deriveSeed(seedBase, snap.actorMon.species, pending.turn, side));
    const moveProbs = computeMoveProbs(snap, prior, samples, rng);
    const isSwitch = action.kind === 'switch';
    rows.push({
      battleHash,
      turn: pending.turn,
      side,
      x: buildFeatures(pending.turn, side, snap),
      y: isSwitch ? 1 : 0,
      moveId: isSwitch ? null : action.moveId,
      species: snap.actorMon.species,
      moveProbs,
    });
    counts.rows++;
    if (isSwitch) counts.switchRows++;
    else counts.moveRows++;
  }
}

/**
 * Extract both sides' reply-prediction rows from one public spectator log.
 * Features/moveProbs for turn N use only lines applied to `PlayerView`
 * before turn N's first action; labels come from turn N's action lines.
 */
export function extractReplyRows(
  logText: string,
  options: ExtractReplyRowsOptions,
): { rows: ReplyRow[]; counts: RepliesCounts } {
  const battleHash = options.battleHash;
  const prior = options.prior;
  const samples = options.samples ?? 32;
  const seedBase = options.seedBase ?? 0x8a01;
  const counts = emptyCounts();
  counts.battles = 1;
  const rows: ReplyRow[] = [];
  const views: Record<PlayerId, PlayerView> = { p1: new PlayerView('p1'), p2: new PlayerView('p2') };
  let pending: PendingTurn | null = null;

  for (const rawLine of logText.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    const parts = line.split('|');
    if (parts[1] === 'turn') {
      const turn = Number(parts[2] ?? '');
      if (pending) {
        finalizeTurn(pending, battleHash, prior, samples, seedBase, counts, rows);
        pending = null;
      }
      views.p1.apply(line);
      views.p2.apply(line);
      if (Number.isFinite(turn) && turn > 0) {
        pending = {
          turn,
          lines: [],
          snapshots: {
            p1: snapshotFor('p1', views, battleHash, turn),
            p2: snapshotFor('p2', views, battleHash, turn),
          },
        };
      }
      continue;
    }
    if (pending) pending.lines.push(line);
    views.p1.apply(line);
    views.p2.apply(line);
  }
  if (pending) finalizeTurn(pending, battleHash, prior, samples, seedBase, counts, rows);
  return { rows, counts };
}

/** Assign battles to frozen partitions, throwing on any overlap. */
export function extractReplies(
  records: readonly ReplayRecord[],
  partitions: RepliesPartitions,
  options: Omit<ExtractReplyRowsOptions, 'battleHash'> = {},
): ExtractRepliesResult {
  const seen = new Map<string, string>();
  const claim = (hashes: readonly string[], label: string) => {
    for (const h of hashes) {
      const priorLabel = seen.get(h);
      if (priorLabel !== undefined) {
        throw new Error(`Partition overlap: ${h} appears in both ${priorLabel} and ${label}`);
      }
      seen.set(h, label);
    }
  };
  claim(partitions.train, 'train');
  claim(partitions.evaluation, 'evaluation');
  claim(partitions.excluded ?? [], 'excluded');

  const trainHashes = new Set(partitions.train);
  const evalHashes = new Set(partitions.evaluation);
  const trainRows: ReplyRow[] = [];
  const evaluationRows: ReplyRow[] = [];
  const trainCounts = emptyCounts();
  const evaluationCounts = emptyCounts();
  let excludedBattles = 0;

  for (const record of records) {
    const hash = record.contentHash;
    const inTrain = trainHashes.has(hash);
    const inEval = evalHashes.has(hash);
    if (!inTrain && !inEval) {
      excludedBattles++;
      continue;
    }
    const { rows, counts } = extractReplyRows(record.log, {
      battleHash: hash,
      prior: options.prior,
      samples: options.samples,
      seedBase: options.seedBase,
    });
    if (inTrain) {
      trainRows.push(...rows);
      mergeCounts(trainCounts, counts);
    } else {
      evaluationRows.push(...rows);
      mergeCounts(evaluationCounts, counts);
    }
  }
  return { trainRows, evaluationRows, trainCounts, evaluationCounts, excludedBattles };
}

function mergeCounts(into: RepliesCounts, from: RepliesCounts): void {
  for (const key of Object.keys(from)) into[key] = (into[key] ?? 0) + (from[key] ?? 0);
}

export interface FrozenManifest {
  schemaVersion?: number;
  cutoff?: string;
  selectionHash?: string;
  hashes?: Record<string, string>;
  [key: string]: unknown;
}

export interface FrozenPartitionsFile extends RepliesPartitions {
  cutoff: string;
  excluded: string[];
  [key: string]: unknown;
}

export interface VerifiedFrozenDataset {
  dir: string;
  manifest: FrozenManifest;
  partitions: FrozenPartitionsFile;
  records: ReplayRecord[];
  prior: UsagePrior;
  verifiedFiles: string[];
}

const sha256Of = (content: string) => createHash('sha256').update(content).digest('hex');

/**
 * Verify a frozen metagame directory: every file hash in `manifest.json`,
 * every replay content hash recomputed from its log, and a partition of
 * train/evaluation/excluded that covers each battle hash exactly once.
 */
export function verifyFrozenDataset(dir: string): VerifiedFrozenDataset {
  const manifestRaw = readFileSync(join(dir, 'manifest.json'), 'utf8');
  const manifest = JSON.parse(manifestRaw) as FrozenManifest;
  const hashes = manifest.hashes ?? {};
  const verifiedFiles: string[] = [];
  for (const [name, expected] of Object.entries(hashes)) {
    const content = readFileSync(join(dir, name), 'utf8');
    const actual = sha256Of(content);
    if (actual !== expected) {
      throw new Error(`Frozen dataset hash mismatch for ${name}: expected ${expected}, got ${actual}`);
    }
    verifiedFiles.push(name);
  }
  if (manifest.selectionHash && hashes['selection.json'] && manifest.selectionHash !== hashes['selection.json']) {
    throw new Error('Frozen dataset hash mismatch for selection.json: selectionHash differs from hashes entry');
  }

  const records: ReplayRecord[] = [];
  const seenHashes = new Set<string>();
  for (const line of readFileSync(join(dir, 'battles.jsonl'), 'utf8').split('\n')) {
    if (!line.trim()) continue;
    const record = JSON.parse(line) as ReplayRecord;
    if (typeof record.log !== 'string' || typeof record.contentHash !== 'string') {
      throw new Error('Frozen dataset battle record missing log/contentHash');
    }
    const recomputed = sha256Of(`${record.format ?? 'gen9ou'}\n${record.log.replace(/\r\n/g, '\n')}`);
    if (recomputed !== record.contentHash) {
      throw new Error(`Frozen dataset contentHash mismatch for battle ${record.id ?? record.contentHash}`);
    }
    if (seenHashes.has(record.contentHash)) {
      throw new Error(`Frozen dataset duplicate battle contentHash ${record.contentHash}`);
    }
    seenHashes.add(record.contentHash);
    records.push(record);
  }

  const partitions = JSON.parse(readFileSync(join(dir, 'partitions.json'), 'utf8')) as FrozenPartitionsFile;
  const partitionOf = new Map<string, string>();
  const claim = (hashesList: readonly string[] | undefined, label: string) => {
    for (const h of hashesList ?? []) {
      const priorLabel = partitionOf.get(h);
      if (priorLabel !== undefined) {
        throw new Error(`Frozen dataset partition overlap: ${h} in both ${priorLabel} and ${label}`);
      }
      partitionOf.set(h, label);
    }
  };
  claim(partitions.train, 'train');
  claim(partitions.evaluation, 'evaluation');
  claim(partitions.excluded, 'excluded');
  for (const h of partitionOf.keys()) {
    if (!seenHashes.has(h)) throw new Error(`Frozen dataset partition hash ${h} has no battle record`);
  }
  for (const h of seenHashes) {
    if (!partitionOf.has(h)) throw new Error(`Frozen dataset battle ${h} is not in any partition`);
  }

  const prior = JSON.parse(readFileSync(join(dir, 'prior.json'), 'utf8')) as UsagePrior;
  return { dir, manifest, partitions, records, prior, verifiedFiles };
}

/** Rebuild the training-time public prefix. Abstain after history truncation. */
export function publicReplyFeatures(obs: Observation): number[] | null {
  if (obs.requestType !== 'move' || !obs.history.includes('|start') ||
      !['p1','p2'].every(p=>obs.history.some(l=>l.startsWith('|poke|'+p+'|'))) ||
      obs.history.some(l=>/\|(?:Zoroark|Zorua)(?:-|,|\|)/i.test(l))) return null;
  const views = {p1:new PlayerView('p1'),p2:new PlayerView('p2')};
  const actor = other(obs.player);
  const index = obs.history.indexOf('|turn|'+obs.turn);
  if(index<0 || obs.history.slice(index+1).some(l=>/^\|(move|switch|drag|-terastallize|turn)\|/.test(l)))return null;
  for(const line of obs.history.slice(0,index+1)){
    if(line.startsWith('|request|')) continue;
    // Player streams show own exact HP. Public damage is rounded up.
    views[obs.player].apply(line.replace(/(\|)(\d+)\/(\d+)(?= |\||$)/g,(_,sep,h,m)=>sep+Math.min(+h===+m?100:99,Math.ceil(100*+h/+m))+'/100'));
  }
  const snap=snapshotFor(actor,views,'',obs.turn);
  return snap.actorMon && snap.selfMon ? buildFeatures(obs.turn,actor,snap).map(Math.fround) : null;
}
