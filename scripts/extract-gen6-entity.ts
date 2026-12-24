/**
 * Gen6 Clean Human Replay Extractor (Zero Prior-Fill Hallucinations, Zero Opponent Leakage).
 *
 * Streams `replays.jsonl` (single-threaded or sharded), reconstructs exact
 * pre-turn `PlayerView` observations for BOTH perspectives, and writes compact
 * binary shards (`gen6-shard-<k>.bin`) encoding:
 *   - Discrete `entity_ids` (int32, 12x8) with PAD=0 and UNKNOWN=1 (NO fill*FromPrior!)
 *   - `entity_floats` (float32, 12x52) with truthful `knownMask` and volatiles
 *   - `global_floats` (float32, 48) with real `trickRoom` and `ratingBand`
 *   - `action_ids` (int32, 16x4) with `target_tera_type_id`
 *   - `action_floats` (float32, 16x64) with wired damage/KO/speed & 0x switch immunities
 *   - Targets: `policy` (16), `value` (1), `reply` (3), `masks` (3)
 *   - Meta int32: `turn`, `battleIdx`, `splitId` (0=train, 1=val), `rating`
 *
 * Usage:
 *   node --max-old-space-size=1024 --import tsx scripts/extract-gen6-entity.ts \
 *     --in data/runs/high-elo-1650-replays \
 *     --out data/runs/gen6a-4shard-bin \
 *     --min-rating 1700 \
 *     --max-rows-per-side 12 \
 *     --max-battles 0
 */
import { createReadStream, createWriteStream, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import Showdown from 'pokemon-showdown';
import { baseSpeciesKey, dedupeRoster } from '../src/data/roster.js';
import { PlayerView } from '../src/engine/state.js';
import type { LegalAction, Observation, ObservedPokemon, PlayerId } from '../src/engine/types.js';
import {
  GEN6_ACTION_FLOAT_DIM,
  GEN6_ACTION_ID_DIM,
  GEN6_ENTITY_COUNT,
  GEN6_ENTITY_FLOAT_DIM,
  GEN6_ENTITY_ID_DIM,
  GEN6_GLOBAL_FLOAT_DIM,
  GEN6_MAX_ACTIONS,
  GEN6_SCHEMA_VERSION,
  encodeGen6Observation,
} from '../src/policies/gen6-features.js';
import { getGen6Vocab, vocabJsonSummary } from '../src/policies/gen6-vocab.js';

const { Dex } = Showdown;

export const GEN6_ROW_INTS =
  GEN6_ENTITY_COUNT * GEN6_ENTITY_ID_DIM +
  GEN6_MAX_ACTIONS * GEN6_ACTION_ID_DIM +
  4; // turn, battleIdx, splitId, rating

export const GEN6_ROW_FLOATS =
  GEN6_ENTITY_COUNT * GEN6_ENTITY_FLOAT_DIM +
  GEN6_GLOBAL_FLOAT_DIM +
  GEN6_MAX_ACTIONS * GEN6_ACTION_FLOAT_DIM +
  GEN6_MAX_ACTIONS + // mask
  GEN6_MAX_ACTIONS + // policy
  1 + // value
  3 + // reply
  3;  // policyMask, valueMask, replyMask

export const GEN6_ROW_BYTES = GEN6_ROW_INTS * 4 + GEN6_ROW_FLOATS * 4;

const SETUP_MOVES = new Set(
  'calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear'.split(' '),
);

const toId = (v: string | undefined | null) => (v ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');

function parseArgs(argv: string[]) {
  const get = (k: string, def: string) => {
    const i = argv.indexOf(`--${k}`);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : def;
  };
  return {
    inDir: get('in', 'data/runs/high-elo-1650-replays'),
    outDir: get('out', 'data/runs/gen6a-4shard-bin'),
    minRating: Number(get('min-rating', '1700')),
    maxRowsPerSide: Number(get('max-rows-per-side', '12')),
    maxBattles: Number(get('max-battles', '0')), // 0 = all
    includeSwitches: argv.includes('--no-switches') ? false : true,
    valRatio: Number(get('val-ratio', '0.10')),
  };
}

interface SelfRevealed {
  teamSpecies: string[];
  movesByKey: Map<string, string[]>;
  itemByKey: Map<string, string>;
  abilityByKey: Map<string, string>;
  teraByKey: Map<string, string>;
}

/**
 * Scan ONLY actions actually performed/revealed by `side` during the battle —
 * NO prior-fill hallucinations! Unrevealed slots remain genuinely UNKNOWN (ID=1).
 */
function scanOwnRevealed(rawLines: string[], side: PlayerId): SelfRevealed {
  const teamSpecies: string[] = [];
  const seenTeam = new Set<string>();
  const movesByKey = new Map<string, string[]>();
  const itemByKey = new Map<string, string>();
  const abilityByKey = new Map<string, string>();
  const teraByKey = new Map<string, string>();
  const nickToKey = new Map<string, string>();

  const registerIdent = (ident: string, details: string) => {
    const sp = (details.split(',')[0] ?? '').trim();
    const key = baseSpeciesKey(sp);
    if (!key) return;
    const nick = ident.split(': ').slice(1).join(': ').trim();
    if (nick) nickToKey.set(nick, key);
    if (!seenTeam.has(key) && teamSpecies.length < 6) {
      seenTeam.add(key);
      teamSpecies.push(sp);
    }
  };
  const keyFor = (ident: string): string | null => {
    const nick = ident.split(': ').slice(1).join(': ').trim();
    return nick ? nickToKey.get(nick) ?? baseSpeciesKey(nick) : null;
  };

  for (const line of rawLines) {
    const p = line.split('|');
    const tag = p[1];
    if (tag === 'poke' && p[2] === side) {
      const sp = (p[3]?.split(',')[0] ?? '').trim();
      const key = baseSpeciesKey(sp);
      if (sp && key && !seenTeam.has(key) && teamSpecies.length < 6) {
        seenTeam.add(key);
        teamSpecies.push(sp);
      }
    } else if ((tag === 'switch' || tag === 'drag' || tag === 'detailschange') && (p[2] ?? '').startsWith(side)) {
      registerIdent(p[2]!, p[3] ?? '');
    } else if (tag === 'move' && (p[2] ?? '').startsWith(side)) {
      const key = keyFor(p[2]!);
      const mid = toId(p[3]);
      if (key && mid && mid !== 'struggle' && Dex.moves.get(mid).exists) {
        const arr = movesByKey.get(key) ?? [];
        if (!arr.includes(mid) && arr.length < 4) {
          arr.push(mid);
          movesByKey.set(key, arr);
        }
      }
    } else if ((tag === '-item' || tag === '-enditem') && (p[2] ?? '').startsWith(side)) {
      const key = keyFor(p[2]!);
      const item = (p[3] ?? '').trim();
      if (key && item && !itemByKey.has(key)) itemByKey.set(key, item);
    } else if (tag === '-ability' && (p[2] ?? '').startsWith(side)) {
      const key = keyFor(p[2]!);
      const ab = (p[3] ?? '').trim();
      if (key && ab && !abilityByKey.has(key)) abilityByKey.set(key, ab);
    } else if (tag === '-terastallize' && (p[2] ?? '').startsWith(side)) {
      const key = keyFor(p[2]!);
      const tera = (p[3] ?? '').trim();
      if (key && tera) teraByKey.set(key, tera);
    }
  }
  return { teamSpecies, movesByKey, itemByKey, abilityByKey, teraByKey };
}

interface ParsedTurnAct {
  kind: 'move' | 'switch' | 'skip';
  moveId?: string;
  switchSpecies?: string;
  tera: boolean;
}

function parseTurnAction(lines: string[], side: PlayerId): ParsedTurnAct {
  let tera = false;
  for (const line of lines) {
    const p = line.split('|');
    const tag = p[1];
    const actor = p[2] ?? '';
    if (!actor.startsWith(side)) continue;
    if (tag === '-terastallize') {
      tera = true;
      continue;
    }
    if (tag === 'drag' || tag === 'replace' || tag === 'cant') return { kind: 'skip', tera };
    if (tag === 'switch') {
      return { kind: 'switch', switchSpecies: (p[3]?.split(',')[0] ?? '').trim(), tera };
    }
    if (tag === 'move') {
      if (p.slice(4).some(s => s.includes('lockedmove') || s.includes('Move:'))) return { kind: 'skip', tera };
      const mid = toId(p[3]);
      if (!mid || mid === 'struggle') return { kind: 'skip', tera };
      return { kind: 'move', moveId: mid, tera };
    }
  }
  return { kind: 'skip', tera };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  mkdirSync(opts.outDir, { recursive: true });
  const vocab = getGen6Vocab();
  const manifestIn = JSON.parse(readFileSync(join(opts.inDir, 'manifest.json'), 'utf8')) as {
    valCutoffEpoch90Pct?: number;
    minUploadtime?: number;
    maxUploadtime?: number;
  };
  const valCutoff =
    manifestIn.valCutoffEpoch90Pct ??
    Math.floor((manifestIn.minUploadtime ?? 0) + (manifestIn.maxUploadtime ?? 0) * (1 - opts.valRatio));

  const outBin = join(opts.outDir, 'gen6-rows.bin');
  const ws = createWriteStream(outBin);
  const rowBuf = Buffer.allocUnsafe(GEN6_ROW_BYTES);
  const intView = new Int32Array(rowBuf.buffer, rowBuf.byteOffset, GEN6_ROW_INTS);
  const floatView = new Float32Array(rowBuf.buffer, rowBuf.byteOffset + GEN6_ROW_INTS * 4, GEN6_ROW_FLOATS);

  const rl = createInterface({
    input: createReadStream(join(opts.inDir, 'replays.jsonl'), { encoding: 'utf8' }),
    crlfDelay: Infinity,
  });

  let battlesRead = 0;
  let battlesUsed = 0;
  let trainRows = 0;
  let valRows = 0;
  let moveLabels = 0;
  let switchLabels = 0;
  let teraLabels = 0;
  const t0 = performance.now();

  for await (const rawLine of rl) {
    if (!rawLine) continue;
    battlesRead++;
    const rec = JSON.parse(rawLine) as {
      id: string;
      rating: number;
      uploadtime: number;
      log: string;
    };
    if (rec.rating < opts.minRating) continue;
    if (opts.maxBattles > 0 && battlesUsed >= opts.maxBattles) break;

    const lines = rec.log.split('\n').filter(Boolean);
    let p1Name = '';
    let p2Name = '';
    let winnerName = '';
    for (const l of lines) {
      if (l.startsWith('|player|p1|')) {
        const name = (l.split('|')[3] ?? '').trim();
        if (name && !p1Name) p1Name = name;
      } else if (l.startsWith('|player|p2|')) {
        const name = (l.split('|')[3] ?? '').trim();
        if (name && !p2Name) p2Name = name;
      } else if (l.startsWith('|win|')) {
        winnerName = l.slice(5).trim();
      }
    }
    if (!winnerName || (winnerName !== p1Name && winnerName !== p2Name)) continue;
    const winnerSide: PlayerId = winnerName === p1Name ? 'p1' : 'p2';
    const splitId = rec.uploadtime >= valCutoff ? 1 : 0;

    // Split replay into prefix (up to turn 1) + per-turn line buckets.
    const turnBuckets: Array<{ turn: number; lines: string[] }> = [];
    const prefixLines: string[] = [];
    let curTurn = 0;
    let curLines: string[] = [];
    for (const l of lines) {
      if (l.startsWith('|turn|')) {
        if (curTurn > 0) turnBuckets.push({ turn: curTurn, lines: curLines });
        curTurn = Number(l.slice(6));
        curLines = [l];
      } else if (curTurn === 0) {
        prefixLines.push(l);
      } else {
        curLines.push(l);
      }
    }
    if (curTurn > 0 && curLines.length) turnBuckets.push({ turn: curTurn, lines: curLines });
    if (turnBuckets.length < 3) continue;

    battlesUsed++;
    const ownStatic: Record<PlayerId, SelfRevealed> = {
      p1: scanOwnRevealed(lines, 'p1'),
      p2: scanOwnRevealed(lines, 'p2'),
    };
    const views: Record<PlayerId, PlayerView> = { p1: new PlayerView('p1'), p2: new PlayerView('p2') };
    for (const l of prefixLines) {
      views.p1.apply(l);
      views.p2.apply(l);
    }
    const sideRowCount: Record<PlayerId, number> = { p1: 0, p2: 0 };

    for (const bucket of turnBuckets) {
      // Strictly apply ONLY the `|turn|N` header BEFORE extracting pre-turn observations (zero future leakage!).
      views.p1.apply(bucket.lines[0]!);
      views.p2.apply(bucket.lines[0]!);

      const actP1 = parseTurnAction(bucket.lines.slice(1), 'p1');
      const actP2 = parseTurnAction(bucket.lines.slice(1), 'p2');
      const acts: Record<PlayerId, ParsedTurnAct> = { p1: actP1, p2: actP2 };

      for (const side of ['p1', 'p2'] as const) {
        const oppSide: PlayerId = side === 'p1' ? 'p2' : 'p1';
        const act = acts[side];
        const oppAct = acts[oppSide];
        if (act.kind === 'skip') continue;
        if (act.kind === 'switch' && !opts.includeSwitches) continue;
        if (opts.maxRowsPerSide > 0 && sideRowCount[side] >= opts.maxRowsPerSide) continue;

        const v = views[side];
        const selfRaw = v.snapshot(side);
        const oppRaw = v.snapshot(oppSide);
        const ownAct = selfRaw.find(m => m.active);
        const oppActMon = oppRaw.find(m => m.active);
        if (!ownAct || !oppActMon || ownAct.fainted || oppActMon.fainted) continue;

        const info = ownStatic[side];
        // Enrich own roster ONLY with real revealed moves/items/abilities/Tera (ZERO prior-fill hallucinations!).
        const enrichedSelf: ObservedPokemon[] = selfRaw.map((m, idx) => {
          const key = baseSpeciesKey(m.species);
          const knownMoves = key ? info.movesByKey.get(key) ?? m.revealedMoves : m.revealedMoves;
          const knownItem = key ? info.itemByKey.get(key) ?? m.revealedItem : m.revealedItem;
          const knownAb = key ? info.abilityByKey.get(key) ?? m.revealedAbility : m.revealedAbility;
          const knownTera = key ? info.teraByKey.get(key) ?? (m.terastallized ? m.teraType : undefined) : undefined;
          return {
            ...m,
            requestSlot: idx + 1,
            moves: knownMoves,
            item: m.itemRemoved ? '' : knownItem,
            ability: knownAb,
            teraType: knownTera,
          };
        });
        const activeEnriched = enrichedSelf.find(m => m.active);
        if (!activeEnriched) continue;

        const canTera = !enrichedSelf.some(m => m.terastallized);
        const legal: LegalAction[] = [];
        const ownMoveIds = activeEnriched.moves ?? [];
        for (let mi = 0; mi < ownMoveIds.length && mi < 4; mi++) {
          const mid = ownMoveIds[mi]!;
          legal.push({ id: `move:${mi + 1}`, kind: 'move', choice: `move ${mi + 1}`, label: mid, moveId: mid });
          if (canTera && legal.length < GEN6_MAX_ACTIONS - 5) {
            legal.push({ id: `move:${mi + 1}:tera`, kind: 'move', choice: `move ${mi + 1} terastallize`, label: `${mid} (Tera)`, moveId: mid, tera: true });
          }
        }
        for (const bench of enrichedSelf) {
          if (bench.active || bench.fainted || bench.hpPercent <= 0) continue;
          if (legal.length >= GEN6_MAX_ACTIONS) break;
          legal.push({
            id: `switch:${bench.requestSlot}`,
            kind: 'switch',
            choice: `switch ${bench.requestSlot}`,
            label: bench.species,
            targetIndex: bench.requestSlot,
          });
        }
        if (legal.length < 2) continue;

        let targetIdx = -1;
        if (act.kind === 'move' && act.moveId) {
          targetIdx = legal.findIndex(a => a.kind === 'move' && toId(a.moveId) === act.moveId && Boolean(a.tera) === act.tera);
          if (targetIdx < 0) targetIdx = legal.findIndex(a => a.kind === 'move' && toId(a.moveId) === act.moveId);
        } else if (act.kind === 'switch' && act.switchSpecies) {
          const wantKey = baseSpeciesKey(act.switchSpecies);
          targetIdx = legal.findIndex(a => a.kind === 'switch' && baseSpeciesKey(a.label) === wantKey);
        }
        if (targetIdx < 0) continue;

        const obs: Observation = {
          battleId: rec.id,
          turn: bucket.turn,
          player: side,
          format: 'gen9ou',
          requestType: 'move',
          self: {
            active: [activeEnriched],
            bench: enrichedSelf.filter(m => !m.active),
            roster: enrichedSelf,
          },
          opponent: { active: [oppActMon], revealed: dedupeRoster(oppRaw) },
          field: v.field(),
          history: [...v.history],
        };
        const enc = encodeGen6Observation(obs, legal, { rating: rec.rating });

        intView.fill(0);
        floatView.fill(0);

        let iOff = 0;
        intView.set(enc.entityIds, iOff); iOff += GEN6_ENTITY_COUNT * GEN6_ENTITY_ID_DIM;
        for (let a = 0; a < enc.numActions && a < GEN6_MAX_ACTIONS; a++) {
          intView.set(
            enc.actionIds.subarray(a * GEN6_ACTION_ID_DIM, (a + 1) * GEN6_ACTION_ID_DIM),
            iOff + a * GEN6_ACTION_ID_DIM,
          );
        }
        iOff += GEN6_MAX_ACTIONS * GEN6_ACTION_ID_DIM;
        intView[iOff + 0] = bucket.turn;
        intView[iOff + 1] = battlesUsed;
        intView[iOff + 2] = splitId;
        intView[iOff + 3] = rec.rating;

        let fOff = 0;
        floatView.set(enc.entityFloats, fOff); fOff += GEN6_ENTITY_COUNT * GEN6_ENTITY_FLOAT_DIM;
        floatView.set(enc.globalFloats, fOff); fOff += GEN6_GLOBAL_FLOAT_DIM;
        for (let a = 0; a < enc.numActions && a < GEN6_MAX_ACTIONS; a++) {
          floatView.set(
            enc.actionFloats.subarray(a * GEN6_ACTION_FLOAT_DIM, (a + 1) * GEN6_ACTION_FLOAT_DIM),
            fOff + a * GEN6_ACTION_FLOAT_DIM,
          );
        }
        fOff += GEN6_MAX_ACTIONS * GEN6_ACTION_FLOAT_DIM;
        for (let a = 0; a < enc.numActions && a < GEN6_MAX_ACTIONS; a++) {
          floatView[fOff + a] = 1;
        }
        fOff += GEN6_MAX_ACTIONS;
        floatView[fOff + targetIdx] = 1; // one-hot human policy label
        fOff += GEN6_MAX_ACTIONS;
        floatView[fOff] = side === winnerSide ? 1 : 0; // value target
        fOff += 1;
        const oppSwitched = oppAct.kind === 'switch' ? 1 : 0;
        const oppSetup = oppAct.kind === 'move' && oppAct.moveId && SETUP_MOVES.has(oppAct.moveId) ? 1 : 0;
        const oppTera = oppAct.tera ? 1 : 0;
        floatView[fOff + 0] = oppSwitched;
        floatView[fOff + 1] = oppSetup;
        floatView[fOff + 2] = oppTera;
        fOff += 3;
        floatView[fOff + 0] = 1; // policyMask
        floatView[fOff + 1] = 1; // valueMask
        floatView[fOff + 2] = oppAct.kind === 'skip' ? 0 : 1; // replyMask

        if (!ws.write(Buffer.from(rowBuf))) {
          await new Promise<void>(resolve => ws.once('drain', resolve));
        }

        sideRowCount[side]++;
        if (splitId === 0) trainRows++; else valRows++;
        if (act.kind === 'move') moveLabels++; else switchLabels++;
        if (act.tera) teraLabels++;
      }

      // Advance views through the rest of this turn's events.
      for (let i = 1; i < bucket.lines.length; i++) {
        views.p1.apply(bucket.lines[i]!);
        views.p2.apply(bucket.lines[i]!);
      }
    }

    if (battlesUsed % 2500 === 0) {
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      console.log(`[gen6-extract] battles=${battlesUsed} train=${trainRows} val=${valRows} sec=${sec}`);
    }
  }

  await new Promise<void>(resolve => ws.end(resolve));

  const manifest = {
    schemaVersion: GEN6_SCHEMA_VERSION,
    vocab: vocabJsonSummary(vocab),
    rowInts: GEN6_ROW_INTS,
    rowFloats: GEN6_ROW_FLOATS,
    rowBytes: GEN6_ROW_BYTES,
    minRating: opts.minRating,
    maxRowsPerSide: opts.maxRowsPerSide,
    battlesRead,
    battlesUsed,
    trainRows,
    valRows,
    moveLabels,
    switchLabels,
    teraLabels,
    valCutoffEpoch: valCutoff,
    elapsedSec: +((performance.now() - t0) / 1000).toFixed(1),
  };
  writeFileSync(join(opts.outDir, 'extract-manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
  writeFileSync(join(opts.outDir, 'gen6-vocab.json'), `${JSON.stringify({ ...vocabJsonSummary(vocab), tokens: vocab.tokens })}\n`);
  console.log(JSON.stringify(manifest, null, 2));
}

await main();
