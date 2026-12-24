import { createHash } from 'node:crypto';
import { createReadStream, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { extractReplyRows } from '../src/data/replies.js';
import type { PlayerId } from '../src/engine/types.js';

/**
 * Streaming replay QA for reply-label contamination (diagnostic only).
 *
 * Row labels come from `extractReplyRows` (samples: 0): a row is a voluntary
 * switch (y=1, switch before any move/cant in the turn) or the first executed
 * move of a side in a turn (y=0). Drag/replace/faint/switch-after-move/cant
 * side-turns emit no row there; they are reported here as skipped counts.
 *
 * On top of that, each emitted row is conservatively flagged when the
 * executed move is not a trustworthy voluntary choice:
 * - struggle: the executed move is Struggle (forced when nothing else is usable)
 * - calledMove: the chosen move calls another move (Metronome, Sleep Talk,
 *   Copycat, Mirror Move, Assist, Me First), or the first move line of the
 *   side carries `[from]move:`, or a later same-turn move line is the called
 *   execution of such a caller
 * - lockedMove: a lock-in move (Outrage/Thrash/Petal Dance) executed again by
 *   the same active whose previous executed move was the same lock-in move
 * - encoreLocked: executed while the Encore volatile was active on that active
 * - pivotMove: a known pivot move (U-turn, Volt Switch, Flip Turn, Chilly
 *   Reception, Parting Shot, Teleport, Shed Tail) whose user switches in a
 *   teammate later in the same turn without fainting in between; the
 *   switch-in is a separate decision, so the row is not a clean move label
 * - chargedMove: a `-prepare` move from the previous turn executed this turn;
 *   the choice was made last turn, so the pre-turn state this turn did not
 *   produce it
 *
 * Recharge turns emit no row (`|cant|side|recharge`); they are counted in
 * `skipped.cantRecharge`, a subset of the extractor's skippedCant.
 * Choice-item locks are not detectable from a public log and are not flagged.
 *
 * Game level: a forfeit is a `-message` line mentioning "forfeit" (chat and
 * move text mentioning it do not count); a short game ends at or before
 * SHORT_GAME_MAX_TURNS. Strata report label counts for all games and with
 * forfeited and/or short games excluded. The report contains counts, hashes
 * and constants only: no logs, player names, nicknames or battle ids.
 */

export const SHORT_GAME_MAX_TURNS = 4;

export type LabelReason =
  | 'struggle'
  | 'calledMove'
  | 'lockedMove'
  | 'encoreLocked'
  | 'pivotMove'
  | 'chargedMove';

export type LabelReasons = Record<LabelReason, number>;

export interface LabelSkipped {
  drag: number;
  replace: number;
  switchAfterMove: number;
  faintedBeforeActing: number;
  cant: number;
  cantRecharge: number;
  noActive: number;
  noAction: number;
}

export interface BattleLabelReport {
  turns: number;
  hasWinner: boolean;
  tie: boolean;
  forfeit: boolean;
  shortGame: boolean;
  cleanGame: boolean;
  rows: number;
  cleanRows: number;
  riskyRows: number;
  /** Voluntary pivot choices with no other risk signal. Do not discard them wholesale. */
  pivotOnlyMoveRows: number;
  cleanSwitchRows: number;
  cleanMoveRows: number;
  riskySwitchRows: number;
  riskyMoveRows: number;
  reasons: LabelReasons;
  skipped: LabelSkipped;
  reconciled: boolean;
}

export interface LabelStratum {
  games: number;
  turns: number;
  rows: number;
  cleanRows: number;
  riskyRows: number;
  /** Voluntary pivot choices with no other risk signal. Do not discard them wholesale. */
  pivotOnlyMoveRows: number;
  cleanSwitchRows: number;
  cleanMoveRows: number;
  riskySwitchRows: number;
  riskyMoveRows: number;
  reasons: LabelReasons;
}

export interface LabelsReport {
  diagnostic: 'gen5-labels-v1';
  thresholds: { shortGameMaxTurns: number };
  inputSha256: string;
  records: number;
  invalidRecords: number;
  games: {
    total: number;
    withWinner: number;
    ties: number;
    forfeits: number;
    shortGames: number;
    forfeitOrShortGames: number;
    cleanGames: number;
  };
  strata: {
    all: LabelStratum;
    withoutForfeits: LabelStratum;
    withoutShortGames: LabelStratum;
    withoutForfeitOrShortGames: LabelStratum;
  };
  skipped: LabelSkipped;
  reconciledGames: number;
  unreconciledGames: number;
}

const LOCK_IN_MOVES = new Set(['outrage', 'thrash', 'petaldance']);
const PIVOT_MOVES = new Set([
  'voltswitch',
  'uturn',
  'flipturn',
  'chillyreception',
  'partingshot',
  'teleport',
  'shedtail',
]);
const CALLER_MOVES = new Set([
  'metronome',
  'sleeptalk',
  'copycat',
  'mirrormove',
  'assist',
  'mefirst',
]);

const toId = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]/g, '');
const sideOf = (ident: string): PlayerId | null =>
  ident.startsWith('p1') ? 'p1' : ident.startsWith('p2') ? 'p2' : null;

const emptyReasons = (): LabelReasons => ({
  struggle: 0,
  calledMove: 0,
  lockedMove: 0,
  encoreLocked: 0,
  pivotMove: 0,
  chargedMove: 0,
});

const emptySkipped = (): LabelSkipped => ({
  drag: 0,
  replace: 0,
  switchAfterMove: 0,
  faintedBeforeActing: 0,
  cant: 0,
  cantRecharge: 0,
  noActive: 0,
  noAction: 0,
});

interface FirstMove {
  moveId: string;
  ident: string;
  hasFrom: boolean;
  encoreLocked: boolean;
}

interface Segment {
  turn: number;
  firstMove: Map<PlayerId, FirstMove>;
  laterCalledFrom: Set<PlayerId>;
  cantRechargeSides: Set<PlayerId>;
  pivotSides: Set<PlayerId>;
  faintedSides: Set<PlayerId>;
  prepared: Map<PlayerId, string>;
}

/** Flag risky rows and split recharge cants, scanning turn segments in line order. */
export function scanTurnFlags(
  log: string,
  rowKeys: ReadonlySet<string>,
): { flags: Map<string, Set<LabelReason>>; cantRecharge: number; maxTurn: number; hasWinner: boolean; tie: boolean; forfeit: boolean } {
  const flags = new Map<string, Set<LabelReason>>();
  let cantRecharge = 0;
  let maxTurn = 0;
  let hasWinner = false;
  let tie = false;
  let forfeit = false;

  const encoreActive = new Set<string>();
  const lastExecuted = new Map<PlayerId, { ident: string; moveId: string }>();
  let preparedPrev = new Map<PlayerId, string>();

  let segment: Segment | null = null;
  const clearEncoreForSide = (side: PlayerId) => {
    for (const ident of [...encoreActive]) {
      if (sideOf(ident) === side) encoreActive.delete(ident);
    }
  };
  const finishSegment = (seg: Segment) => {
    for (const [side, first] of seg.firstMove) {
      const sideFlags = new Set<LabelReason>();
      if (first.moveId === 'struggle') sideFlags.add('struggle');
      if (first.hasFrom || CALLER_MOVES.has(first.moveId) || seg.laterCalledFrom.has(side)) {
        sideFlags.add('calledMove');
      }
      const prev = lastExecuted.get(side);
      if (
        LOCK_IN_MOVES.has(first.moveId) &&
        prev?.ident === first.ident &&
        prev.moveId === first.moveId
      ) {
        sideFlags.add('lockedMove');
      }
      if (first.encoreLocked) sideFlags.add('encoreLocked');
      if (seg.pivotSides.has(side)) sideFlags.add('pivotMove');
      if (preparedPrev.get(side) === first.moveId) sideFlags.add('chargedMove');
      if (sideFlags.size > 0) flags.set(`${seg.turn}|${side}`, sideFlags);
    }
    for (const [side, first] of seg.firstMove) {
      lastExecuted.set(side, { ident: first.ident, moveId: first.moveId });
    }
    for (const side of seg.cantRechargeSides) {
      if (!rowKeys.has(`${seg.turn}|${side}`)) cantRecharge++;
    }
    // In the choice turn a two-turn move emits both its move line and its
    // -prepare line; the execution turn is the following segment.
    preparedPrev = new Map(seg.prepared);
  };

  for (const rawLine of log.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    const parts = line.split('|');
    const tag = parts[1] ?? '';
    if (tag === 'turn') {
      if (segment) finishSegment(segment);
      const turn = Number(parts[2] ?? '');
      segment =
        Number.isFinite(turn) && turn > 0
          ? {
              turn,
              firstMove: new Map(),
              laterCalledFrom: new Set(),
              cantRechargeSides: new Set(),
              pivotSides: new Set(),
              faintedSides: new Set(),
              prepared: new Map(),
            }
          : null;
      if (segment) maxTurn = Math.max(maxTurn, turn);
      continue;
    }
    if (tag === 'win') hasWinner = true;
    else if (tag === 'tie') tie = true;
    else if (tag === '-message' && /forfeit/i.test(parts[2] ?? '')) forfeit = true;

    if (!segment) continue;
    const ident = parts[2] ?? '';
    const side = sideOf(ident);
    if (tag === 'move' && side) {
      const moveId = toId(parts[3] ?? '');
      const hasFrom = /\[from\]\s*move:/.test(line);
      if (!segment.firstMove.has(side)) {
        segment.firstMove.set(side, {
          moveId,
          ident,
          hasFrom,
          encoreLocked: encoreActive.has(ident),
        });
      } else if (hasFrom) {
        segment.laterCalledFrom.add(side);
      }
    } else if (tag === 'cant' && side) {
      if ((parts[3] ?? '').trim().toLowerCase() === 'recharge') {
        segment.cantRechargeSides.add(side);
      }
    } else if (tag === '-prepare' && side) {
      segment.prepared.set(side, toId(parts[3] ?? ''));
    } else if (
      tag === '-start' &&
      (toId(parts[3] ?? '') === 'encore' || toId(parts[3] ?? '') === 'moveencore')
    ) {
      encoreActive.add(ident);
    } else if (
      tag === '-end' &&
      (toId(parts[3] ?? '') === 'encore' || toId(parts[3] ?? '') === 'moveencore')
    ) {
      encoreActive.delete(ident);
    } else if (tag === 'faint' && side) {
      segment.faintedSides.add(side);
      clearEncoreForSide(side);
    } else if (tag === 'switch' && side) {
      const first = segment.firstMove.get(side);
      if (first && PIVOT_MOVES.has(first.moveId) && !segment.faintedSides.has(side)) {
        segment.pivotSides.add(side);
      }
      clearEncoreForSide(side);
    } else if ((tag === 'drag' || tag === 'replace') && side) {
      clearEncoreForSide(side);
    }
  }
  if (segment) finishSegment(segment);
  return { flags, cantRecharge, maxTurn, hasWinner, tie, forfeit };
}

export function inspectLabels(log: string): BattleLabelReport {
  const options = {
    battleHash: createHash('sha256').update(log).digest('hex'),
    samples: 0,
  };
  const { rows, counts } = extractReplyRows(log, options);
  const rowKeys = new Set(rows.map((row) => `${row.turn}|${row.side}`));
  const scanned = scanTurnFlags(log, rowKeys);

  const reasons = emptyReasons();
  let cleanRows = 0;
  let cleanSwitchRows = 0;
  let cleanMoveRows = 0;
  let riskySwitchRows = 0;
  let riskyMoveRows = 0;
  let pivotOnlyMoveRows = 0;
  for (const row of rows) {
    const rowFlags = scanned.flags.get(`${row.turn}|${row.side}`);
    const risky = rowFlags !== undefined && rowFlags.size > 0;
    if (row.y === 0 && rowFlags?.size === 1 && rowFlags.has('pivotMove')) pivotOnlyMoveRows++;
    if (rowFlags) {
      for (const reason of rowFlags) reasons[reason]++;
    }
    if (row.y === 1) {
      if (risky) riskySwitchRows++;
      else cleanSwitchRows++;
    } else if (risky) riskyMoveRows++;
    else cleanMoveRows++;
    if (!risky) cleanRows++;
  }

  const skipped: LabelSkipped = {
    drag: counts.skippedDrag,
    replace: counts.skippedReplace,
    switchAfterMove: counts.skippedSwitchAfterMove,
    faintedBeforeActing: counts.skippedFaintedBeforeActing,
    cant: counts.skippedCant,
    cantRecharge: scanned.cantRecharge,
    noActive: counts.skippedNoActive,
    noAction: counts.skippedNoAction,
  };
  const skippedTotal = Object.entries(counts)
    .filter(([key]) => key.startsWith('skipped'))
    .reduce((sum, [, value]) => sum + value, 0);

  const shortGame = scanned.maxTurn <= SHORT_GAME_MAX_TURNS;
  return {
    turns: counts.turns,
    hasWinner: scanned.hasWinner,
    tie: scanned.tie,
    forfeit: scanned.forfeit,
    shortGame,
    cleanGame: scanned.hasWinner && !scanned.tie && !scanned.forfeit && !shortGame,
    rows: rows.length,
    cleanRows,
    riskyRows: rows.length - cleanRows,
    pivotOnlyMoveRows,
    cleanSwitchRows,
    cleanMoveRows,
    riskySwitchRows,
    riskyMoveRows,
    reasons,
    skipped,
    reconciled: rows.length + skippedTotal === counts.turns * 2,
  };
}

const emptyStratum = (): LabelStratum => ({
  games: 0,
  turns: 0,
  rows: 0,
  cleanRows: 0,
  riskyRows: 0,
  pivotOnlyMoveRows: 0,
  cleanSwitchRows: 0,
  cleanMoveRows: 0,
  riskySwitchRows: 0,
  riskyMoveRows: 0,
  reasons: emptyReasons(),
});

function addToStratum(stratum: LabelStratum, battle: BattleLabelReport): void {
  stratum.games++;
  stratum.turns += battle.turns;
  stratum.rows += battle.rows;
  stratum.cleanRows += battle.cleanRows;
  stratum.riskyRows += battle.riskyRows;
  stratum.pivotOnlyMoveRows += battle.pivotOnlyMoveRows;
  stratum.cleanSwitchRows += battle.cleanSwitchRows;
  stratum.cleanMoveRows += battle.cleanMoveRows;
  stratum.riskySwitchRows += battle.riskySwitchRows;
  stratum.riskyMoveRows += battle.riskyMoveRows;
  for (const reason of Object.keys(battle.reasons) as LabelReason[]) {
    stratum.reasons[reason] += battle.reasons[reason];
  }
}

/** Stream a `{log}` jsonl file one battle at a time and write the counts report. */
export async function auditLabels(input: string, output: string): Promise<LabelsReport> {
  const stream = createReadStream(input);
  const hash = createHash('sha256');
  stream.on('data', (chunk: Buffer) => hash.update(chunk));

  const strata: LabelsReport['strata'] = {
    all: emptyStratum(),
    withoutForfeits: emptyStratum(),
    withoutShortGames: emptyStratum(),
    withoutForfeitOrShortGames: emptyStratum(),
  };
  const games = {
    total: 0,
    withWinner: 0,
    ties: 0,
    forfeits: 0,
    shortGames: 0,
    forfeitOrShortGames: 0,
    cleanGames: 0,
  };
  const skipped = emptySkipped();
  let records = 0;
  let invalidRecords = 0;
  let reconciledGames = 0;
  let unreconciledGames = 0;

  for await (const line of createInterface({ input: stream, crlfDelay: Infinity })) {
    if (!line.trim()) continue;
    records++;
    let battle: BattleLabelReport;
    try {
      const log = (JSON.parse(line) as { log?: unknown }).log;
      if (typeof log !== 'string') throw new Error('missing log');
      battle = inspectLabels(log);
    } catch {
      invalidRecords++;
      continue;
    }
    games.total++;
    if (battle.hasWinner) games.withWinner++;
    if (battle.tie) games.ties++;
    if (battle.forfeit) games.forfeits++;
    if (battle.shortGame) games.shortGames++;
    if (battle.forfeit || battle.shortGame) games.forfeitOrShortGames++;
    if (battle.cleanGame) games.cleanGames++;
    if (battle.reconciled) reconciledGames++;
    else unreconciledGames++;
    for (const key of Object.keys(skipped) as (keyof LabelSkipped)[]) {
      skipped[key] += battle.skipped[key];
    }

    addToStratum(strata.all, battle);
    if (!battle.forfeit) addToStratum(strata.withoutForfeits, battle);
    if (!battle.shortGame) addToStratum(strata.withoutShortGames, battle);
    if (!battle.forfeit && !battle.shortGame) {
      addToStratum(strata.withoutForfeitOrShortGames, battle);
    }
  }

  const report: LabelsReport = {
    diagnostic: 'gen5-labels-v1',
    thresholds: { shortGameMaxTurns: SHORT_GAME_MAX_TURNS },
    inputSha256: hash.digest('hex'),
    records,
    invalidRecords,
    games,
    strata,
    skipped,
    reconciledGames,
    unreconciledGames,
  };
  writeFileSync(output, `${JSON.stringify(report, null, 2)}\n`, {flag:"wx"});
  console.log({
    games: games.total,
    records,
    invalidRecords,
    cleanRows: strata.all.cleanRows,
    riskyRows: strata.all.riskyRows,
    maxRSSKiB: process.resourceUsage().maxRSS,
  });
  return report;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , input, output] = process.argv;
  if (!input || !output) throw Error('Expected input.jsonl output.json');
  await auditLabels(input, output);
}
