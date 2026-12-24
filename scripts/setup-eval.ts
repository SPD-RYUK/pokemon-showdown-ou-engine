/**
 * 9D.1 setup-aware challenger evaluation: small paired, side-swapped
 * comparison on the pinned simulator. No network, no credentials.
 *
 * Usage:
 *   npx tsx scripts/setup-eval.ts [--seed 2026121209] [--pairs 2] \
 *     [--team data/teams/curated/balance.txt] \
 *     [--opponents setup,positional] [--arms setup-aware,incumbent] \
 *     [--out data/runs/m9-setup-eval.json]
 *
 * Design (frozen here, before any battle):
 * - Mirror match on one validated team for both seats (default: curated
 *   balance, the night-audit team with Clefable/Calm Mind, Toxapex/Haze and
 *   Garganacl/Protect), so only the policies differ.
 * - Arms (pilot seat): `setup-aware` (`setup-simulator-search@1.0.0`
 *   challenger) vs `incumbent` (frozen `simulator-search@1.0.0` factory,
 *   default options — unchanged by this experiment).
 * - Opponents: `setup` (greedy setup policy over the positional fallback:
 *   clicks a legal setup move below +2 on a healthy active) reproduces the
 *   night-audit free-setup failure mode on demand; `positional` is the
 *   control opponent. Optional extensions (not in the default schedule):
 *   `incumbent` (head-to-head vs the frozen incumbent), `setup-search`
 *   (greedy setup over incumbent-strength search), and `upstream-random`
 *   (the actual pinned pokemon-showdown `RandomPlayerAI`, via the exported
 *   `createShowdownRandomUpstream` adapter in `scripts/night-bench.ts`).
 * - Pairing: one pair = (opponent, pairIndex) x both orientations. Both
 *   orientations and both arms in a pair share the same simulator seed and
 *   the same pilot/opponent policy seeds; only the pilot's seat swaps.
 *   The comparison unit is the paired seed (pairIndex): each arm's two
 *   side-swapped scores are averaged first, then diff = challenger pair
 *   mean - incumbent pair mean (ties = 0.5), summarised with the shared
 *   paired 95% interval over pairs. `promoted` requires lower bound > 0
 *   (AGENTS promotion rule); with a handful of pairs this almost never fires
 *   and is reported, not hidden.
 * - Failures / no-winner battles are recorded separately from losses and
 *   make their pair incomplete (excluded from diffs; the incomplete
 *   orientations are listed in the report).
 *
 * Writes one JSON report to `--out` and prints its summary; exit 1 when any
 * battle failed, else 0.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import { runBattle } from '../src/engine/battle.js';
import { deriveBattleSeed, deriveSeed } from '../src/engine/prng.js';
import type { PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { simulatorSearch, SETUP_PRIMARY_BOOSTS } from '../src/policies/search.js';
import { setupSimulatorSearch } from '../src/policies/setup-search.js';
import { SetupOpponentPolicy, setupGreedy } from '../src/policies/setup-opponent.js';
import { pairedInterval } from '../src/report/stats.js';
import {
  SHOWDOWN_RANDOM_POLICY_ID,
  SHOWDOWN_RANDOM_SOURCE,
  SHOWDOWN_RANDOM_VERSION,
  createShowdownRandomUpstream,
} from './night-bench.js';

const { Dex } = Showdown;

export const SETUP_EVAL_ARMS = ['setup-aware', 'incumbent'] as const;
export type SetupEvalArm = (typeof SETUP_EVAL_ARMS)[number];

export const SETUP_EVAL_OPPONENTS = [
  'setup',
  'positional',
  'incumbent',
  'setup-search',
  'upstream-random',
] as const;
export type SetupEvalOpponentId = (typeof SETUP_EVAL_OPPONENTS)[number];

/** Frozen primary schedule opponents; the stronger two are explicit extensions. */
export const SETUP_EVAL_DEFAULT_OPPONENTS: readonly SetupEvalOpponentId[] = ['setup', 'positional'];

export interface SetupEvalSlot {
  slotId: string;
  /** Pair identity (opponent x pairIndex); orientations share everything but seat. */
  pairKey: string;
  arm: SetupEvalArm;
  opponentId: SetupEvalOpponentId;
  pairIndex: number;
  orientation: 0 | 1;
  pilotSide: PlayerId;
  simSeed: [number, number, number, number];
  pilotPolicySeed: number;
  opponentPolicySeed: number;
}

export function buildSetupEvalSchedule(input: {
  seed: number;
  pairs: number;
  arms?: readonly SetupEvalArm[];
  opponents?: readonly SetupEvalOpponentId[];
}): SetupEvalSlot[] {
  if (!Number.isInteger(input.pairs) || input.pairs <= 0) {
    throw new Error(`buildSetupEvalSchedule: pairs must be a positive integer, got ${input.pairs}`);
  }
  const arms = input.arms ?? SETUP_EVAL_ARMS;
  const opponents = input.opponents ?? SETUP_EVAL_DEFAULT_OPPONENTS;
  const slots: SetupEvalSlot[] = [];
  for (const opponentId of opponents) {
    for (let pairIndex = 0; pairIndex < input.pairs; pairIndex++) {
      const pairKey = `${opponentId}#p${pairIndex}`;
      // One simulator seed and one seed per role for the whole pair: both
      // orientations and both arms replay the same paired conditions.
      const simSeed = deriveBattleSeed(input.seed, 'setup-eval', pairKey);
      const pilotPolicySeed = deriveSeed(input.seed, 'setup-eval', pairKey, 'pilot');
      const opponentPolicySeed = deriveSeed(input.seed, 'setup-eval', pairKey, 'opponent');
      for (const arm of arms) {
        for (const orientation of [0, 1] as const) {
          slots.push({
            slotId: `${pairKey}#${arm}#o${orientation}`,
            pairKey,
            arm,
            opponentId,
            pairIndex,
            orientation,
            pilotSide: orientation === 0 ? 'p1' : 'p2',
            simSeed,
            pilotPolicySeed,
            opponentPolicySeed,
          });
        }
      }
    }
  }
  return slots;
}

export interface SetupEvalRecord {
  battleId: string;
  arm: string;
  opponentId: string;
  pairIndex: number;
  orientation: number;
  pilotSide: PlayerId;
  status: 'completed' | 'failed' | 'no-winner';
  /** Pilot score: win 1 / tie 0.5 / loss 0; null unless completed. */
  pilotScore: number | null;
  turns: number;
  pilotSetupClicks?: number;
  opponentSetupClicks?: number;
  pilotRejected?: number;
  opponentRejected?: number;
}

export interface SetupEvalComparison {
  opponentId: string;
  /** Complete paired seeds (pairIndex units); side swaps are averaged within each pair. */
  n: number;
  diffs: number[];
  meanDiff: number | null;
  challengerMean: number | null;
  incumbentMean: number | null;
  interval: { n: number; mean: number; lower: number | null; upper: number | null } | null;
  promoted: boolean;
}

export interface SetupEvalSummary {
  comparisons: Record<string, SetupEvalComparison>;
  incompleteSlots: Array<{ opponentId: string; pairIndex: number; orientation: number }>;
}

const pairKeyOf = (opponentId: string, pairIndex: number): string => `${opponentId}|${pairIndex}`;

/**
 * Summarise per opponent with the paired seed as the CI unit: for each
 * complete pair, average each arm's two side-swapped scores first, then
 * diff the pair means. A pair is complete only when both arms completed
 * both orientations; otherwise the pair is excluded from diffs and each
 * internally incomplete orientation is listed in `incompleteSlots`.
 */
export function summarizeSetupEval(records: readonly SetupEvalRecord[]): SetupEvalSummary {
  interface PairEntry {
    opponentId: string;
    pairIndex: number;
    byOrientation: Map<number, Partial<Record<SetupEvalArm, SetupEvalRecord>>>;
  }
  const byPair = new Map<string, PairEntry>();
  const opponentIds = new Set<string>();
  for (const record of records) {
    opponentIds.add(record.opponentId);
    const key = pairKeyOf(record.opponentId, record.pairIndex);
    const pair = byPair.get(key) ?? {
      opponentId: record.opponentId,
      pairIndex: record.pairIndex,
      byOrientation: new Map<number, Partial<Record<SetupEvalArm, SetupEvalRecord>>>(),
    };
    const slot = pair.byOrientation.get(record.orientation) ?? {};
    slot[record.arm as SetupEvalArm] = record;
    pair.byOrientation.set(record.orientation, slot);
    byPair.set(key, pair);
  }

  const incompleteSlots: SetupEvalSummary['incompleteSlots'] = [];
  const diffsByOpponent = new Map<string, number[]>();
  const scoresByOpponent = new Map<string, { challenger: number[]; incumbent: number[] }>();
  const sortedPairs = [...byPair.values()].sort(
    (a, b) => a.opponentId.localeCompare(b.opponentId) || a.pairIndex - b.pairIndex,
  );
  for (const pair of sortedPairs) {
    const challengerPairScores: number[] = [];
    const incumbentPairScores: number[] = [];
    let complete = true;
    for (const orientation of [0, 1] as const) {
      const slot = pair.byOrientation.get(orientation) ?? {};
      const challenger = slot['setup-aware'];
      const incumbent = slot['incumbent'];
      const slotComplete =
        challenger?.status === 'completed' &&
        incumbent?.status === 'completed' &&
        challenger.pilotScore !== null &&
        incumbent.pilotScore !== null;
      if (!slotComplete) {
        complete = false;
        incompleteSlots.push({ opponentId: pair.opponentId, pairIndex: pair.pairIndex, orientation });
        continue;
      }
      challengerPairScores.push(challenger.pilotScore!);
      incumbentPairScores.push(incumbent.pilotScore!);
    }
    if (!complete) continue;
    const pairMean = (xs: number[]): number => xs.reduce((sum, x) => sum + x, 0) / xs.length;
    const challengerMean = pairMean(challengerPairScores);
    const incumbentMean = pairMean(incumbentPairScores);
    const diffs = diffsByOpponent.get(pair.opponentId) ?? [];
    diffs.push(challengerMean - incumbentMean);
    diffsByOpponent.set(pair.opponentId, diffs);
    const scores = scoresByOpponent.get(pair.opponentId) ?? { challenger: [], incumbent: [] };
    scores.challenger.push(challengerMean);
    scores.incumbent.push(incumbentMean);
    scoresByOpponent.set(pair.opponentId, scores);
  }

  const comparisons: Record<string, SetupEvalComparison> = {};
  for (const opponentId of [...opponentIds].sort()) {
    const diffs = diffsByOpponent.get(opponentId) ?? [];
    const scores = scoresByOpponent.get(opponentId) ?? { challenger: [], incumbent: [] };
    const mean = (xs: number[]): number | null =>
      xs.length === 0 ? null : xs.reduce((sum, x) => sum + x, 0) / xs.length;
    let interval: SetupEvalComparison['interval'] = null;
    let promoted = false;
    if (diffs.length > 0) {
      const raw = pairedInterval(diffs);
      interval = {
        n: raw.n,
        mean: raw.mean,
        lower: Number.isFinite(raw.lower) ? raw.lower : null,
        upper: Number.isFinite(raw.upper) ? raw.upper : null,
      };
      promoted = interval.lower !== null && interval.lower > 0;
    }
    comparisons[opponentId] = {
      opponentId,
      n: diffs.length,
      diffs,
      meanDiff: mean(diffs),
      challengerMean: mean(scores.challenger),
      incumbentMean: mean(scores.incumbent),
      interval,
      promoted,
    };
  }
  return { comparisons, incompleteSlots };
}

/** Display names of setup moves, for counting clicks in the public log. */
const SETUP_DISPLAY_NAMES: ReadonlySet<string> = new Set(
  Object.keys(SETUP_PRIMARY_BOOSTS).map(moveId => Dex.moves.get(moveId).name),
);

/** Count `|move|` lines by `seat` using a setup move, from a public battle log. */
export function countSetupClicks(log: readonly string[], seat: PlayerId): number {
  let clicks = 0;
  for (const line of log) {
    const parts = line.split('|');
    if (parts[1] === 'move' && parts[2]?.startsWith(`${seat}a:`) && parts[3] && SETUP_DISPLAY_NAMES.has(parts[3])) {
      clicks++;
    }
  }
  return clicks;
}

function parseList<T extends string>(raw: string | undefined, allowed: readonly T[], flag: string): T[] {
  if (raw === undefined) return [...allowed];
  const values = raw.split(',').map(v => v.trim()).filter(v => v.length > 0) as T[];
  for (const value of values) {
    if (!allowed.includes(value)) {
      throw new Error(`${flag}: unknown value "${value}", expected one of [${allowed.join(', ')}]`);
    }
  }
  return values;
}

interface SetupEvalConfig {
  seed: number;
  pairs: number;
  team: string;
  out: string;
  arms: SetupEvalArm[];
  opponents: SetupEvalOpponentId[];
}

function parseConfig(argv: string[]): SetupEvalConfig {
  const cfg: SetupEvalConfig = {
    seed: 2026121209,
    pairs: 2,
    team: 'data/teams/curated/balance.txt',
    out: 'data/runs/m9-setup-eval.json',
    arms: [...SETUP_EVAL_ARMS],
    opponents: [...SETUP_EVAL_DEFAULT_OPPONENTS],
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    const value = (): string => {
      const next = argv[++i];
      if (next === undefined) throw new Error(`${flag} needs a value`);
      return next;
    };
    switch (flag) {
      case '--seed':
        cfg.seed = Number(value());
        break;
      case '--pairs':
        cfg.pairs = Number(value());
        break;
      case '--team':
        cfg.team = value();
        break;
      case '--out':
        cfg.out = value();
        break;
      case '--arms':
        cfg.arms = parseList(value(), SETUP_EVAL_ARMS, flag);
        break;
      case '--opponents':
        cfg.opponents = parseList(value(), SETUP_EVAL_OPPONENTS, flag);
        break;
      default:
        throw new Error(`unknown flag "${flag}"`);
    }
  }
  if (!Number.isInteger(cfg.seed)) throw new Error(`--seed must be an integer, got ${cfg.seed}`);
  return cfg;
}

function pilotFor(arm: SetupEvalArm, seed: number): Policy {
  return arm === 'setup-aware' ? setupSimulatorSearch.create(seed) : simulatorSearch.create(seed);
}

export function opponentFor(opponentId: SetupEvalOpponentId, seed: number): Policy {
  switch (opponentId) {
    case 'setup':
      return setupGreedy.create(seed);
    case 'positional':
      return positionalHeuristic.create(seed);
    case 'incumbent':
      // Extension (added after the primary schedule hit a ceiling: both arms
      // won every battle vs the two primary opponents). Head-to-head control:
      // the incumbent arm becomes a same-policy mirror, so the paired diff
      // measures any challenger edge over the incumbent directly.
      return simulatorSearch.create(seed);
    case 'setup-search':
      // Extension: greedy setup clicks over incumbent-strength search, the
      // audit failure mode at equal pilot strength rather than vs positional.
      return new SetupOpponentPolicy(simulatorSearch.create(seed));
    case 'upstream-random':
      // Actual pinned pokemon-showdown RandomPlayerAI behind the shared
      // Policy interface, via the exported night-bench adapter (no local
      // decision logic here; unmappable upstream choices throw).
      return createShowdownRandomUpstream(seed);
  }
}

async function main(): Promise<number> {
  const cfg = parseConfig(process.argv.slice(2));
  const validation = validateTeamFile(cfg.team);
  if (!validation.legal) {
    throw new Error(`team ${cfg.team} is not legal gen9ou: ${validation.problems.join('; ')}`);
  }
  const team = assertLegalTeam(validation);
  const schedule = buildSetupEvalSchedule({
    seed: cfg.seed,
    pairs: cfg.pairs,
    arms: cfg.arms,
    opponents: cfg.opponents,
  });

  const startedAt = Date.now();
  const records: SetupEvalRecord[] = [];
  const failures: Array<{ battleId: string; arm: string; error: string }> = [];

  for (const slot of schedule) {
    const battleId = `setup-eval-${slot.slotId}`;
    const pilot = pilotFor(slot.arm, slot.pilotPolicySeed);
    const opponent = opponentFor(slot.opponentId, slot.opponentPolicySeed);
    const pilotSeat = { name: 'Pilot', team, policy: pilot };
    const opponentSeat = { name: 'Opponent', team, policy: opponent };
    const base = {
      battleId,
      arm: slot.arm,
      opponentId: slot.opponentId,
      pairIndex: slot.pairIndex,
      orientation: slot.orientation,
      pilotSide: slot.pilotSide,
    };
    try {
      const result = await runBattle({
        id: battleId,
        format: 'gen9ou',
        seed: slot.simSeed,
        p1: slot.pilotSide === 'p1' ? pilotSeat : opponentSeat,
        p2: slot.pilotSide === 'p1' ? opponentSeat : pilotSeat,
      });
      const pilotSetupClicks = countSetupClicks(result.log, slot.pilotSide);
      const opponentSetupClicks = countSetupClicks(result.log, slot.pilotSide === 'p1' ? 'p2' : 'p1');
      const pilotRejected = result.rejected[slot.pilotSide].length;
      const opponentRejected = result.rejected[slot.pilotSide === 'p1' ? 'p2' : 'p1'].length;
      if (result.winner === null) {
        records.push({
          ...base,
          status: 'no-winner',
          pilotScore: null,
          turns: result.turns,
          pilotSetupClicks,
          opponentSetupClicks,
          pilotRejected,
          opponentRejected,
        });
      } else {
        const pilotScore = result.winner === 'tie' ? 0.5 : result.winner === slot.pilotSide ? 1 : 0;
        records.push({
          ...base,
          status: 'completed',
          pilotScore,
          turns: result.turns,
          pilotSetupClicks,
          opponentSetupClicks,
          pilotRejected,
          opponentRejected,
        });
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      failures.push({ battleId, arm: slot.arm, error: message });
      records.push({ ...base, status: 'failed', pilotScore: null, turns: 0 });
    }
  }

  const summary = summarizeSetupEval(records);
  const report = {
    config: {
      seed: cfg.seed,
      pairs: cfg.pairs,
      team: cfg.team,
      teamPackedSha256Note: 'balance mirror, validated gen9ou before scheduling',
      arms: cfg.arms,
      opponents: cfg.opponents,
      policies: {
        'setup-aware': `${setupSimulatorSearch.id}@${setupSimulatorSearch.version}`,
        incumbent: `${simulatorSearch.id}@${simulatorSearch.version}`,
        setup: `${setupGreedy.id}@${setupGreedy.version} (fallback positional-heuristic)`,
        positional: `${positionalHeuristic.id}@${positionalHeuristic.version}`,
        'setup-search': `${setupGreedy.id}@${setupGreedy.version} (fallback ${simulatorSearch.id})`,
        'upstream-random': `${SHOWDOWN_RANDOM_POLICY_ID}@${SHOWDOWN_RANDOM_VERSION} via createShowdownRandomUpstream (scripts/night-bench.ts)`,
      },
      upstreamRandomSource: SHOWDOWN_RANDOM_SOURCE,
      comparisonUnit: 'paired seed (pairIndex): side swaps averaged within each arm first, then challenger-incumbent diff',
      createdAt: new Date().toISOString(),
    },
    scheduledBattles: schedule.length,
    records,
    failures,
    summary,
    elapsedMs: Date.now() - startedAt,
  };

  mkdirSync(dirname(resolve(cfg.out)), { recursive: true });
  writeFileSync(cfg.out, `${JSON.stringify(report, null, 2)}\n`);
  console.log(
    JSON.stringify(
      {
        out: cfg.out,
        scheduledBattles: report.scheduledBattles,
        completedBattles: records.filter(r => r.status === 'completed').length,
        failedBattles: failures.length,
        noWinnerBattles: records.filter(r => r.status === 'no-winner').length,
        incompleteSlots: summary.incompleteSlots,
        comparisons: summary.comparisons,
        elapsedMs: report.elapsedMs,
      },
      null,
      2,
    ),
  );
  return failures.length > 0 ? 1 : 0;
}

const entry = process.argv[1];
if (entry && [entry, resolve(entry)].some(candidate => import.meta.url === pathToFileURL(candidate).href)) {
  main()
    .then(code => {
      process.exitCode = code;
    })
    .catch(error => {
      console.error(error instanceof Error ? error.message : String(error));
      process.exitCode = 2;
    });
}
