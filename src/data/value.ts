import Showdown from 'pokemon-showdown';
import { PlayerView } from '../engine/state.js';
import type { FieldObservation, ObservedPokemon, PlayerId } from '../engine/types.js';
import { typesOf, typeMultiplier } from '../policies/damage.js';
import type { ReplayRecord } from './replay-archive.js';

const { Dex } = Showdown;

/**
 * Milestone 8B win-probability training inputs.
 *
 * For every turn and both sides we emit one pre-decision example:
 * `y` is the eventual outcome from that side's perspective (1 = side won,
 * 0 = side lost, 0.5 = tie). Battles whose outcome cannot be read
 * unambiguously from the log are skipped whole-battle and counted.
 *
 * Leakage contract: `x` and `heuristic` for turn N are computed only from
 * public protocol lines applied to a `PlayerView` before turn N's first
 * action line, exactly as in 8A (`replies.ts`). No private requests are
 * applied (replay extraction feeds both views the same public lines and
 * `snapshot()` exposes no own-side private fields), no future lines are
 * used, and the battle hash never seeds a feature. The outcome is parsed
 * separately and used only for `y`.
 *
 * Symmetry contract: every `*_diff` feature is (row side) minus (opponent),
 * every `*_mean` and field feature is invariant, so the opponent-perspective
 * row is the exact mirror of the row-side's row and the heuristic
 * complements it. Features use only state that is also present at the
 * search horizon (HP percent, fainted/status/boosts, revealed species and
 * public reveals, field and side conditions).
 */
export interface ValueRow {
  battleHash: string;
  turn: number;
  side: PlayerId;
  x: number[];
  y: number;
  heuristic: number;
}

export type ValueOutcome = PlayerId | 'tie' | 'unclear';

export interface ValueCounts {
  battles: number;
  turns: number;
  rows: number;
  tieBattles: number;
  skippedUnclearOutcomeBattles: number;
  skippedNoActive: number;
  skippedFaintedActive: number;
  skippedInvalidTurn: number;
  skippedDuplicateTurn: number;
  [key: string]: number;
}

function emptyCounts(): ValueCounts {
  return {
    battles: 0,
    turns: 0,
    rows: 0,
    tieBattles: 0,
    skippedUnclearOutcomeBattles: 0,
    skippedNoActive: 0,
    skippedFaintedActive: 0,
    skippedInvalidTurn: 0,
    skippedDuplicateTurn: 0,
  };
}

export interface ExtractValueRowsOptions {
  battleHash: string;
}

export interface ValuePartitions {
  train: readonly string[];
  evaluation: readonly string[];
  excluded?: readonly string[];
}

export interface ExtractValuesResult {
  trainRows: ValueRow[];
  evaluationRows: ValueRow[];
  trainCounts: ValueCounts;
  evaluationCounts: ValueCounts;
  excludedBattles: number;
}

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
const other = (p: PlayerId): PlayerId => (p === 'p1' ? 'p2' : 'p1');
const clip = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const sanitize = (v: number | undefined): number =>
  v !== undefined && Number.isFinite(v) ? v : 0;

const SIDES: PlayerId[] = ['p1', 'p2'];
const BOOSTS = ['atk', 'def', 'spa', 'spd', 'spe', 'acc', 'eva'] as const;
const HAZARDS: readonly string[] = ['stealthrock', 'spikes', 'toxicspikes', 'stickyweb'];
const SCREENS: readonly string[] = ['reflect', 'lightscreen', 'auroraveil', 'tailwind'];

/**
 * Fixed M7 horizon-score approximation (mirrors `scoreBattle`/`sideStats`
 * in `src/policies/search.ts`, computed here from public snapshots instead
 * of simulator teams). `heuristic` is its logistic squashing at a fixed,
 * unfitted temperature; it is a baseline probability, not a trained model.
 */
export const M7_FAINT_VALUE = 50;
export const M7_STATUS_VALUE = 6;
export const M7_BOOST_VALUE = 3;
export const M7_HAZARD_VALUES: Readonly<Record<string, number>> = {
  stealthrock: 8,
  spikes: 6,
  toxicspikes: 5,
  stickyweb: 5,
};
export const HEURISTIC_TEMPERATURE = 100;

/** Numerically stable sigmoid(score / HEURISTIC_TEMPERATURE). */
export function heuristicProbability(score: number): number {
  const z = score / HEURISTIC_TEMPERATURE;
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export const VALUE_FEATURE_NAMES: readonly string[] = [
  'turn_scaled',
  'active_hp_diff',
  'active_hp_mean',
  ...[
    'team_hp_diff',
    'team_hp_mean',
    'alive_diff',
    'alive_mean',
    'bench_hp_diff',
    'bench_hp_mean',
  ],
  'active_status_severity_diff',
  'active_status_par_diff',
  'active_status_brn_diff',
  'active_status_psn_tox_diff',
  'active_status_slp_frz_diff',
  'team_status_diff',
  ...BOOSTS.map((s) => `active_boost_${s}_diff`),
  'active_terastallized_diff',
  'team_terastallized_diff',
  'active_revealed_moves_diff',
  'team_revealed_moves_diff',
  'active_item_known_diff',
  'active_item_removed_diff',
  'active_ability_known_diff',
  ...HAZARDS.map((h) => `hazard_${h}_diff`),
  'hazards_count_diff',
  'side_screens_diff',
  'active_base_spe_diff',
  'active_bst_diff',
  'type_eff_diff',
  'weather_rain',
  'weather_sun',
  'weather_sand',
  'weather_snow',
  'terrain_electric',
  'terrain_grassy',
  'terrain_misty',
  'terrain_psychic',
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
 * (Same dedupe as 8A `replies.ts`.) Grouping is by base species so forme
 * preview aliases merge too: e.g. a `Dudunsparce-*` preview slot and its
 * `Dudunsparce-Three-Segment` switch-in are one Pokemon (rated OU species
 * clause already forbids two formes of one base species on a team).
 */
function baseSpeciesKey(species: string): string {
  const clean = species.replace(/-\*$/, '');
  const dexSpecies = Dex.species.get(clean);
  return toId(dexSpecies.exists ? dexSpecies.baseSpecies : clean);
}

function dedupeRoster(mons: readonly ObservedPokemon[]): ObservedPokemon[] {
  const groups = new Map<string, ObservedPokemon[]>();
  for (const mon of mons) {
    const key = baseSpeciesKey(mon.species);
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

interface SideAggregate {
  roster: ObservedPokemon[];
  active: ObservedPokemon | null;
  hpTotalPercent: number;
  benchHpPercent: number;
  alive: number;
  fainted: number;
  statused: number;
  hazardValue: number;
  hazardsPresent: Set<string>;
  screensCount: number;
  activeBoostValue: number;
  revealedMovesTotal: number;
  anyTerastallized: boolean;
}

function aggregate(
  roster: readonly ObservedPokemon[],
  sideConditionIds: ReadonlySet<string>,
): SideAggregate {
  let hpTotalPercent = 0;
  let benchHpPercent = 0;
  let alive = 0;
  let fainted = 0;
  let statused = 0;
  let revealedMovesTotal = 0;
  let anyTerastallized = false;
  for (const mon of roster) {
    const percent = clip(mon.hpPercent, 0, 100);
    hpTotalPercent += percent;
    revealedMovesTotal += mon.revealedMoves.length;
    if (mon.terastallized) anyTerastallized = true;
    if (mon.fainted || percent <= 0) {
      fainted++;
    } else {
      alive++;
      if (!mon.active) benchHpPercent += percent;
      if (toId(mon.status) !== '') statused++;
    }
  }
  const hazardsPresent = new Set(HAZARDS.filter((h) => sideConditionIds.has(h)));
  let hazardValue = 0;
  for (const h of hazardsPresent) hazardValue += M7_HAZARD_VALUES[h] ?? 0;
  let activeBoostValue = 0;
  const active = roster.find((m) => m.active) ?? null;
  if (active && !active.fainted) {
    const b = (stat: string) => active.boosts[stat] ?? 0;
    activeBoostValue =
      Math.max(0, b('atk')) +
      Math.max(0, b('spa')) +
      Math.max(0, b('spe')) -
      Math.max(0, -b('def')) -
      Math.max(0, -b('spd'));
  }
  return {
    roster: [...roster],
    active,
    hpTotalPercent,
    benchHpPercent,
    alive,
    fainted,
    statused,
    hazardValue,
    hazardsPresent,
    screensCount: SCREENS.filter((c) => sideConditionIds.has(c)).length,
    activeBoostValue,
    revealedMovesTotal,
    anyTerastallized,
  };
}

/** M7 `scoreBattle` analogue from public aggregates, row-side positive. */
function heuristicScore(self: SideAggregate, opp: SideAggregate): number {
  return (
    self.hpTotalPercent -
    opp.hpTotalPercent +
    M7_FAINT_VALUE * (opp.fainted - self.fainted) +
    M7_STATUS_VALUE * (opp.statused - self.statused) +
    (opp.hazardValue - self.hazardValue) +
    M7_BOOST_VALUE * (self.activeBoostValue - opp.activeBoostValue)
  );
}

function statusSeverity(mon: ObservedPokemon | null): number {
  if (!mon) return 0;
  switch (toId(mon.status)) {
    case 'slp':
    case 'frz':
      return 1;
    case 'par':
    case 'tox':
      return 0.8;
    case 'psn':
    case 'brn':
      return 0.6;
    default:
      return 0;
  }
}

function buildFeatures(
  turn: number,
  self: SideAggregate,
  opp: SideAggregate,
  field: FieldObservation,
): number[] {
  const selfActive = self.active!;
  const oppActive = opp.active!;
  const f: Record<string, number> = {};
  const diff = (a: number, b: number, scale = 1) => (a - b) / scale;
  const mean = (a: number, b: number, scale = 1) => (a + b) / 2 / scale;

  f['turn_scaled'] = Math.min(turn, 100) / 100;
  const selfActiveHp = clip(selfActive.hpPercent, 0, 100) / 100;
  const oppActiveHp = clip(oppActive.hpPercent, 0, 100) / 100;
  f['active_hp_diff'] = diff(selfActiveHp, oppActiveHp);
  f['active_hp_mean'] = mean(selfActiveHp, oppActiveHp);
  f['team_hp_diff'] = diff(self.hpTotalPercent, opp.hpTotalPercent, 600);
  f['team_hp_mean'] = mean(self.hpTotalPercent, opp.hpTotalPercent, 600);
  f['alive_diff'] = diff(self.alive, opp.alive, 6);
  f['alive_mean'] = mean(self.alive, opp.alive, 6);
  f['bench_hp_diff'] = diff(self.benchHpPercent, opp.benchHpPercent, 600);
  f['bench_hp_mean'] = mean(self.benchHpPercent, opp.benchHpPercent, 600);

  f['active_status_severity_diff'] = diff(
    statusSeverity(selfActive),
    statusSeverity(oppActive),
  );
  const statusIs = (mon: ObservedPokemon, ids: readonly string[]) =>
    ids.includes(toId(mon.status)) ? 1 : 0;
  f['active_status_par_diff'] = diff(statusIs(selfActive, ['par']), statusIs(oppActive, ['par']));
  f['active_status_brn_diff'] = diff(statusIs(selfActive, ['brn']), statusIs(oppActive, ['brn']));
  f['active_status_psn_tox_diff'] = diff(
    statusIs(selfActive, ['psn', 'tox']),
    statusIs(oppActive, ['psn', 'tox']),
  );
  f['active_status_slp_frz_diff'] = diff(
    statusIs(selfActive, ['slp', 'frz']),
    statusIs(oppActive, ['slp', 'frz']),
  );
  f['team_status_diff'] = diff(self.statused, opp.statused, 6);

  for (const b of BOOSTS) {
    f[`active_boost_${b}_diff`] = diff(
      clip(selfActive.boosts[b] ?? 0, -6, 6),
      clip(oppActive.boosts[b] ?? 0, -6, 6),
      6,
    );
  }
  f['active_terastallized_diff'] = diff(
    selfActive.terastallized ? 1 : 0,
    oppActive.terastallized ? 1 : 0,
  );
  f['team_terastallized_diff'] = diff(
    self.anyTerastallized ? 1 : 0,
    opp.anyTerastallized ? 1 : 0,
  );
  f['active_revealed_moves_diff'] = diff(
    Math.min(selfActive.revealedMoves.length, 4),
    Math.min(oppActive.revealedMoves.length, 4),
    4,
  );
  f['team_revealed_moves_diff'] = clip(
    diff(self.revealedMovesTotal, opp.revealedMovesTotal, 24),
    -1,
    1,
  );
  f['active_item_known_diff'] = diff(
    selfActive.revealedItem ? 1 : 0,
    oppActive.revealedItem ? 1 : 0,
  );
  f['active_item_removed_diff'] = diff(
    selfActive.itemRemoved ? 1 : 0,
    oppActive.itemRemoved ? 1 : 0,
  );
  f['active_ability_known_diff'] = diff(
    selfActive.revealedAbility ? 1 : 0,
    oppActive.revealedAbility ? 1 : 0,
  );

  for (const h of HAZARDS) {
    f[`hazard_${h}_diff`] = diff(
      self.hazardsPresent.has(h) ? 1 : 0,
      opp.hazardsPresent.has(h) ? 1 : 0,
    );
  }
  f['hazards_count_diff'] = diff(self.hazardsPresent.size, opp.hazardsPresent.size, 4);
  f['side_screens_diff'] = diff(self.screensCount, opp.screensCount, 4);

  const sInfo = speciesInfo(selfActive.species);
  const oInfo = speciesInfo(oppActive.species);
  f['active_base_spe_diff'] =
    sInfo.exists && oInfo.exists ? clip(diff(sInfo.spe, oInfo.spe, 200), -1, 1) : 0;
  f['active_bst_diff'] =
    sInfo.exists && oInfo.exists ? clip(diff(sInfo.bst, oInfo.bst, 600), -1, 1) : 0;
  f['type_eff_diff'] =
    clip(maxTypeEffLog2(selfActive, oppActive) - maxTypeEffLog2(oppActive, selfActive), -6, 6) / 6;

  const weather = toId(field.weather);
  f['weather_rain'] = weather.includes('rain') ? 1 : 0;
  f['weather_sun'] = weather.includes('sun') ? 1 : 0;
  f['weather_sand'] = weather.includes('sand') ? 1 : 0;
  f['weather_snow'] = weather.includes('snow') || weather.includes('hail') ? 1 : 0;
  const terrain = toId(field.terrain);
  f['terrain_electric'] = terrain.includes('electric') ? 1 : 0;
  f['terrain_grassy'] = terrain.includes('grassy') ? 1 : 0;
  f['terrain_misty'] = terrain.includes('misty') ? 1 : 0;
  f['terrain_psychic'] = terrain.includes('psychic') ? 1 : 0;

  return VALUE_FEATURE_NAMES.map((name) => {
    if (!(name in f)) throw new Error(`Internal feature mismatch: missing ${name}`);
    return sanitize(f[name]);
  });
}

/**
 * Read the outcome from public log lines only: `|player|` name mapping plus
 * `|win|name` / `|tie|`. Anything else (no outcome, several distinct
 * winners, win and tie together, winner matching no or both players) is
 * `'unclear'` and the battle is skipped.
 */
export function parseOutcome(logText: string): ValueOutcome {
  const nameToSides = new Map<string, Set<PlayerId>>();
  const winnerNames = new Set<string>();
  let tie = false;
  for (const rawLine of logText.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    const parts = line.split('|');
    if (parts[1] === 'player') {
      const side = parts[2];
      const name = parts[3] ?? '';
      if ((side === 'p1' || side === 'p2') && name) {
        const sides = nameToSides.get(name) ?? new Set<PlayerId>();
        sides.add(side);
        nameToSides.set(name, sides);
      }
    } else if (line.startsWith('|win|')) {
      winnerNames.add(line.slice(5));
    } else if (parts[1] === 'tie' || line === '|tie') {
      tie = true;
    }
  }
  if (tie) return winnerNames.size > 0 ? 'unclear' : 'tie';
  if (winnerNames.size !== 1) return 'unclear';
  const [winnerName] = winnerNames;
  const sides = nameToSides.get(winnerName!);
  if (!sides || sides.size !== 1) return 'unclear';
  return [...sides][0]!;
}

/**
 * Extract both perspectives' win-probability rows from one public spectator
 * log. Features at turn N use only lines applied before turn N's first
 * action; labels use the log's outcome line.
 */
export function extractValueRows(
  logText: string,
  options: ExtractValueRowsOptions,
): { rows: ValueRow[]; counts: ValueCounts; outcome: ValueOutcome } {
  const battleHash = options.battleHash;
  const counts = emptyCounts();
  counts.battles = 1;
  const outcome = parseOutcome(logText);
  if (outcome === 'unclear') {
    counts.skippedUnclearOutcomeBattles = 1;
    return { rows: [], counts, outcome };
  }
  if (outcome === 'tie') counts.tieBattles = 1;

  const rows: ValueRow[] = [];
  const views: Record<PlayerId, PlayerView> = { p1: new PlayerView('p1'), p2: new PlayerView('p2') };
  const seenTurns = new Set<number>();

  for (const rawLine of logText.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    const parts = line.split('|');
    if (parts[1] === 'turn') {
      const turn = Number(parts[2] ?? '');
      views.p1.apply(line);
      views.p2.apply(line);
      if (!Number.isFinite(turn) || turn <= 0) {
        counts.skippedInvalidTurn++;
        continue;
      }
      if (seenTurns.has(turn)) {
        counts.skippedDuplicateTurn += SIDES.length;
        continue;
      }
      seenTurns.add(turn);
      counts.turns++;
      for (const side of SIDES) {
        const predictor = other(side);
        const view = views[predictor];
        const field = view.field();
        const selfAgg = aggregate(
          dedupeRoster(view.snapshot(side)),
          new Set((field.sides[side] ?? []).map(toId)),
        );
        const oppAgg = aggregate(
          dedupeRoster(view.snapshot(predictor)),
          new Set((field.sides[predictor] ?? []).map(toId)),
        );
        if (!selfAgg.active || !oppAgg.active) {
          counts.skippedNoActive++;
          continue;
        }
        if (selfAgg.active.fainted || oppAgg.active.fainted) {
          counts.skippedFaintedActive++;
          continue;
        }
        rows.push({
          battleHash,
          turn,
          side,
          x: buildFeatures(turn, selfAgg, oppAgg, field),
          y: outcome === 'tie' ? 0.5 : outcome === side ? 1 : 0,
          heuristic: heuristicProbability(heuristicScore(selfAgg, oppAgg)),
        });
        counts.rows++;
      }
      continue;
    }
    views.p1.apply(line);
    views.p2.apply(line);
  }
  return { rows, counts, outcome };
}

/** Assign battles to frozen partitions, throwing on any overlap. */
export function extractValues(
  records: readonly ReplayRecord[],
  partitions: ValuePartitions,
): ExtractValuesResult {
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
  const trainRows: ValueRow[] = [];
  const evaluationRows: ValueRow[] = [];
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
    const { rows, counts } = extractValueRows(record.log, { battleHash: hash });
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

function mergeCounts(into: ValueCounts, from: ValueCounts): void {
  for (const key of Object.keys(from)) into[key] = (into[key] ?? 0) + (from[key] ?? 0);
}

/** Encode a reconstructed search leaf using the training feature order. */
export function extractValueFeatures(
  observation: Pick<import('../engine/types.js').Observation, 'turn' | 'player' | 'field' | 'self' | 'opponent'>,
): number[] {
  const { turn, player, field, self, opponent } = observation;
  return buildFeatures(
    turn,
    aggregate(dedupeRoster(self.roster), new Set(field.sides[player].map(toId))),
    aggregate(dedupeRoster(opponent.revealed), new Set(field.sides[other(player)].map(toId))),
    field,
  );
}
