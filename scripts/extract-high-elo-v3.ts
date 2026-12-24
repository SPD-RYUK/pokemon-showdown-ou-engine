/**
 * High-Elo Human Entity Extractor (Policy + Value + Reply, Zero Opponent Leakage).
 *
 * Streams unique high-Elo Gen 9 OU replays (`data/runs/high-elo-1650-replays/replays.jsonl`),
 * reconstructs exact player-perspective observations using:
 *   - STRICT pre-turn public `PlayerView` for the OPPONENT (ZERO future leakage).
 *   - Player-perspective static build (team preview `|poke|` + own revealed moves/item/tera
 *     filled from `data/metagame/2026-11/search-prior-1825.json` for unshown own slots) for SELF.
 *   - Exact legal action list (own moves + Tera moves if Tera unused + alive bench switches)
 *     matched against the human player's actual turn decision for `policyTarget` & `policyMask=1`.
 *   - Actual battle outcome for `valueTarget` (`valueMask=1`) and opponent simultaneous
 *     `[switch, setup, tera]` for `replyTarget` (`replyMask=1`).
 *
 * Writes compact little-endian float32/int32 binary shards (`shard-<k>.bin`) plus full
 * per-row semantic integrity checks (matching `verify-entity-dataset.ts`), ready for
 * fast packing into `dataset.npz` via `scripts/pack-binary-to-npz.py`.
 *
 * Usage:
 *   node --max-old-space-size=1024 --import tsx scripts/extract-high-elo-entity.ts \
 *     --in data/runs/high-elo-1650-replays \
 *     --out data/runs/high-elo-entity-v1 \
 *     --min-rating 1700 \
 *     --max-rows-per-side 28 \
 *     --workers 6
 */
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import Showdown from 'pokemon-showdown';
import { baseSpeciesKey, dedupeRoster } from '../src/data/roster.js';
import type { UsagePrior } from '../src/data/usage.js';
import { PlayerView } from '../src/engine/state.js';
import type { LegalAction, Observation, ObservedPokemon, PlayerId } from '../src/engine/types.js';
import {
  V3_ACTION_DIM as ACTION_DIM,
  V3_ENTITY_COUNT as ENTITY_COUNT,
  V3_ENTITY_DIM as ENTITY_DIM,
  GEN5_ENTITY_V3_SCHEMA_VERSION as GEN5_ENTITY_SCHEMA_VERSION,
  V3_GLOBAL_DIM as GLOBAL_DIM,
  encodeShowdownObservationV3 as encodeShowdownObservation,
} from '../src/policies/gen5-entity-v3-features.js';

const { Dex } = Showdown;

const MAX_ACTIONS = 16;
// Binary layout per row (little-endian):
//   float32: entities(504) + global(42) + actions(672) + mask(16) + policy(16) + value(1) + reply(3) + masks(3) = 1257 floats (5028 bytes)
//   int32:   turn, battleIdx, splitId (0=train,1=val), rating = 4 ints (16 bytes)
// Total = 5044 bytes per row.
export const ROW_FLOATS = ENTITY_COUNT * ENTITY_DIM + GLOBAL_DIM + MAX_ACTIONS * ACTION_DIM + MAX_ACTIONS + MAX_ACTIONS + 1 + 3 + 3;
export const ROW_INTS = 4;
export const ROW_BYTES = ROW_FLOATS * 4 + ROW_INTS * 4;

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
    outDir: get('out', 'data/runs/high-elo-entity-v1'),
    priorPath: get('prior', 'data/metagame/2026-11/search-prior-1825.json'),
    minRating: Number(get('min-rating', '1700')),
    maxRowsPerSide: Number(get('max-rows-per-side', '28')),
    workers: Number(get('workers', '6')),
    shardIndex: Number(get('shard-index', '-1')),
    numShards: Number(get('num-shards', '1')),
  };
}

interface SelfStaticInfo {
  teamSpecies: string[]; // up to 6 from |poke|
  movesByKey: Map<string, string[]>; // baseSpeciesKey -> revealed own moveIds
  itemByKey: Map<string, string>; // baseSpeciesKey -> revealed own item
  teraByKey: Map<string, string>; // baseSpeciesKey -> revealed own teraType
}

function scanSelfStatic(rawLines: string[], side: PlayerId): SelfStaticInfo {
  const teamSpecies: string[] = [];
  const seenTeam = new Set<string>();
  const movesByKey = new Map<string, string[]>();
  const itemByKey = new Map<string, string>();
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

  const keyForIdent = (ident: string): string | null => {
    const nick = ident.split(': ').slice(1).join(': ').trim();
    if (!nick) return null;
    return nickToKey.get(nick) ?? baseSpeciesKey(nick);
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
      const key = keyForIdent(p[2]!);
      const mid = toId(p[3]);
      if (key && mid && mid !== 'struggle' && Dex.moves.get(mid).exists) {
        const arr = movesByKey.get(key) ?? [];
        if (!arr.includes(mid) && arr.length < 4) {
          arr.push(mid);
          movesByKey.set(key, arr);
        }
      }
    } else if ((tag === '-item' || tag === '-enditem') && (p[2] ?? '').startsWith(side)) {
      const key = keyForIdent(p[2]!);
      const item = (p[3] ?? '').trim();
      if (key && item && !itemByKey.has(key)) itemByKey.set(key, item);
    } else if (tag === '-terastallize' && (p[2] ?? '').startsWith(side)) {
      const key = keyForIdent(p[2]!);
      const tera = (p[3] ?? '').trim();
      if (key && tera) teraByKey.set(key, tera);
    } else if (tag === '-damage' || tag === '-heal') {
      // Capture Leftovers/Life Orb/Black Sludge from [from] item: X
      if ((p[2] ?? '').startsWith(side)) {
        const key = keyForIdent(p[2]!);
        for (const seg of p.slice(4)) {
          if (seg.startsWith('[from] item: ')) {
            const item = seg.slice('[from] item: '.length).trim();
            if (key && item && !itemByKey.has(key)) itemByKey.set(key, item);
          }
        }
      }
    }
  }
  return { teamSpecies, movesByKey, itemByKey, teraByKey };
}

function fillMovesFromPrior(species: string, known: string[], prior: UsagePrior): string[] {
  const out = [...known];
  const spId = toId(species);
  const entry = prior[spId];
  if (entry?.moves) {
    for (const mid of Object.keys(entry.moves)) {
      if (out.length >= 4) break;
      if (!out.includes(mid) && Dex.moves.get(mid).exists) out.push(mid);
    }
  }
  return out.slice(0, 4);
}

function fillItemFromPrior(species: string, known: string | undefined, prior: UsagePrior): string | undefined {
  if (known) return known;
  const entry = prior[toId(species)];
  const top = entry?.items ? Object.keys(entry.items)[0] : undefined;
  return top;
}

function fillTeraFromPrior(species: string, known: string | undefined, prior: UsagePrior): string | undefined {
  if (known) return known;
  const entry = prior[toId(species)];
  const top = entry?.tera ? Object.keys(entry.tera)[0] : undefined;
  if (top) return top.charAt(0).toUpperCase() + top.slice(1);
  const sp = Dex.species.get(species);
  return sp.exists ? sp.types[0] : 'Normal';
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
      const sp = (p[3]?.split(',')[0] ?? '').trim();
      return { kind: 'switch', switchSpecies: sp, tera };
    }
    if (tag === 'move') {
      // Skip forced recharge / locked moves (e.g. [from]lockedmove)
      if (p.slice(4).some(s => s.includes('lockedmove') || s.includes('Move:'))) {
        return { kind: 'skip', tera };
      }
      const mid = toId(p[3]);
      if (!mid || mid === 'struggle') return { kind: 'skip', tera };
      return { kind: 'move', moveId: mid, tera };
    }
  }
  return { kind: 'skip', tera };
}

function buildSelfRoster(
  viewRoster: ObservedPokemon[],
  staticInfo: SelfStaticInfo,
  prior: UsagePrior,
  side: PlayerId,
): ObservedPokemon[] {
  const deduped = dedupeRoster(viewRoster);
  const byKey = new Map<string, ObservedPokemon>();
  const out: ObservedPokemon[] = [];

  for (const mon of deduped) {
    const key = baseSpeciesKey(mon.species);
    if (!key || byKey.has(key) || out.length >= 6) continue;
    const moves = fillMovesFromPrior(mon.species, staticInfo.movesByKey.get(key) ?? mon.revealedMoves ?? [], prior);
    const item = mon.itemRemoved ? undefined : fillItemFromPrior(mon.species, staticInfo.itemByKey.get(key) ?? mon.revealedItem, prior);
    const teraType = mon.terastallized
      ? (mon.teraType ?? staticInfo.teraByKey.get(key))
      : fillTeraFromPrior(mon.species, staticInfo.teraByKey.get(key), prior);
    const enriched: ObservedPokemon = {
      ...mon,
      moves,
      item,
      teraType,
    };
    byKey.set(key, enriched);
    out.push(enriched);
  }

  // Append unswitched own bench Pokemon from Team Preview (always known to self at Turn 1!)
  for (const sp of staticInfo.teamSpecies) {
    if (out.length >= 6) break;
    const key = baseSpeciesKey(sp);
    if (!key || byKey.has(key)) continue;
    const moves = fillMovesFromPrior(sp, staticInfo.movesByKey.get(key) ?? [], prior);
    const item = fillItemFromPrior(sp, staticInfo.itemByKey.get(key), prior);
    const teraType = fillTeraFromPrior(sp, staticInfo.teraByKey.get(key), prior);
    const benchMon: ObservedPokemon = {
      ident: `${side}: ${sp}`,
      species: sp,
      level: 100,
      gender: '',
      hpPercent: 100,
      hpText: '100/100',
      status: '',
      fainted: false,
      active: false,
      boosts: {},
      revealedMoves: [],
      moves,
      item,
      teraType,
      terastallized: false,
    };
    byKey.set(key, benchMon);
    out.push(benchMon);
  }

  for (let i = 0; i < out.length; i++) {
    out[i]!.requestSlot = i + 1;
  }
  return out;
}

function buildLegalActions(selfRoster: ObservedPokemon[], selfActive: ObservedPokemon, teraAvailable: boolean): LegalAction[] {
  const legal: LegalAction[] = [];
  const moves = selfActive.moves ?? [];
  for (let i = 0; i < moves.length && i < 4; i++) {
    const mid = moves[i]!;
    const mv = Dex.moves.get(mid);
    const label = mv.exists ? mv.name : mid;
    legal.push({
      id: `move:${i + 1}`,
      kind: 'move',
      choice: `move ${i + 1}`,
      label,
      moveId: mid,
      targetIndex: i + 1,
      tera: false,
    });
  }
  if (teraAvailable) {
    for (let i = 0; i < moves.length && i < 4; i++) {
      const mid = moves[i]!;
      const mv = Dex.moves.get(mid);
      const label = mv.exists ? mv.name : mid;
      legal.push({
        id: `move:${i + 1}:tera`,
        kind: 'move',
        choice: `move ${i + 1} terastallize`,
        label,
        moveId: mid,
        targetIndex: i + 1,
        tera: true,
      });
    }
  }
  for (const mon of selfRoster) {
    if (mon.active || mon.fainted || mon.hpPercent <= 0) continue;
    const slot = mon.requestSlot!;
    legal.push({
      id: `switch:${slot}`,
      kind: 'switch',
      choice: `switch ${slot}`,
      label: mon.species,
      targetIndex: slot,
    });
  }
  return legal.slice(0, MAX_ACTIONS);
}

async function runShard(cfg: ReturnType<typeof parseArgs>) {
  const manifest = JSON.parse(readFileSync(join(cfg.inDir, 'manifest.json'), 'utf8')) as {
    valCutoffEpoch90Pct: number;
  };
  const valCutoff = manifest.valCutoffEpoch90Pct;
  const prior = (JSON.parse(readFileSync(cfg.priorPath, 'utf8')) as { species: UsagePrior }).species;

  const binPath = join(cfg.outDir, `shard-${cfg.shardIndex}.bin`);
  const ws = createWriteStream(binPath);

  const stats = {
    shardIndex: cfg.shardIndex,
    battlesScanned: 0,
    battlesUsed: 0,
    trainBattles: 0,
    valBattles: 0,
    totalRows: 0,
    trainRows: 0,
    valRows: 0,
    p1Rows: 0,
    p2Rows: 0,
    policyMatchedRows: 0,
    policyUnmatchedRows: 0,
    valueMaskRows: 0,
    replyMaskRows: 0,
    replySwitchOnes: 0,
    replySetupOnes: 0,
    replyTeraOnes: 0,
    chosenMoveRows: 0,
    chosenTeraMoveRows: 0,
    chosenSwitchRows: 0,
    integrityFailures: 0,
  };

  const rowBuf = Buffer.allocUnsafe(ROW_BYTES);
  const f32 = new Float32Array(rowBuf.buffer, rowBuf.byteOffset, ROW_FLOATS);
  const i32 = new Int32Array(rowBuf.buffer, rowBuf.byteOffset + ROW_FLOATS * 4, ROW_INTS);

  const rl = createInterface({
    input: createReadStream(join(cfg.inDir, 'replays.jsonl')),
    crlfDelay: Infinity,
  });

  let lineNum = 0;
  const t0 = performance.now();

  for await (const line of rl) {
    if (!line.trim()) continue;
    const curLine = lineNum++;
    if (curLine % cfg.numShards !== cfg.shardIndex) continue;

    stats.battlesScanned++;
    const rec = JSON.parse(line) as { id: string; rating: number; uploadtime: number; log: string };
    if (rec.rating < cfg.minRating) continue;

    const rawLines = rec.log.split('\n');
    let winner: PlayerId | null = null;
    let p1Name = '';
    let p2Name = '';
    for (const l of rawLines) {
      const p = l.split('|');
      if (p[1] === 'player' && p[2] === 'p1') p1Name = p[3] ?? '';
      else if (p[1] === 'player' && p[2] === 'p2') p2Name = p[3] ?? '';
      else if (p[1] === 'win') {
        if (p[2] === p1Name) winner = 'p1';
        else if (p[2] === p2Name) winner = 'p2';
      }
    }
    if (!winner) continue;

    // Pre-scan ONLY self's static team/moves/items/tera per side (zero cross-side leakage!)
    const staticP1 = scanSelfStatic(rawLines, 'p1');
    const staticP2 = scanSelfStatic(rawLines, 'p2');
    if (staticP1.teamSpecies.length === 0 || staticP2.teamSpecies.length === 0) continue;

    const viewP1 = new PlayerView('p1');
    const viewP2 = new PlayerView('p2');
    const turnBlocks: Array<{ turn: number; lines: string[] }> = [];
    let curTurn = 0;
    let curLines: string[] = [];
    for (const l of rawLines) {
      const p = l.split('|');
      if (p[1] === 'turn') {
        if (curTurn === 0) {
          for (const pre of curLines) {
            viewP1.apply(pre);
            viewP2.apply(pre);
          }
        } else {
          turnBlocks.push({ turn: curTurn, lines: curLines });
        }
        curTurn = Number(p[2] ?? 0);
        curLines = [l];
      } else {
        curLines.push(l);
      }
    }
    if (curTurn > 0) turnBlocks.push({ turn: curTurn, lines: curLines });
    if (turnBlocks.length < 4) continue;

    // Determine which turn indices to keep (cap at maxRowsPerSide evenly spaced)
    const keepTurnIndices = new Set<number>();
    if (turnBlocks.length <= cfg.maxRowsPerSide) {
      for (let i = 0; i < turnBlocks.length; i++) keepTurnIndices.add(i);
    } else {
      for (let k = 0; k < cfg.maxRowsPerSide; k++) {
        keepTurnIndices.add(Math.floor((k * (turnBlocks.length - 1)) / (cfg.maxRowsPerSide - 1)));
      }
    }

    const splitId = rec.uploadtime >= valCutoff ? 1 : 0;
    let teraUsedP1 = false;
    let teraUsedP2 = false;
    let battleWroteAny = false;

    for (let tbIdx = 0; tbIdx < turnBlocks.length; tbIdx++) {
      const tb = turnBlocks[tbIdx]!;
      if (keepTurnIndices.has(tbIdx)) {
        const actP1 = parseTurnAction(tb.lines, 'p1');
        const actP2 = parseTurnAction(tb.lines, 'p2');

        for (const side of ['p1', 'p2'] as const) {
          const oppSide: PlayerId = side === 'p1' ? 'p2' : 'p1';
          const myAct = side === 'p1' ? actP1 : actP2;
          const oppAct = side === 'p1' ? actP2 : actP1;
          if (myAct.kind === 'skip') continue;

          const view = side === 'p1' ? viewP1 : viewP2;
          const myStatic = side === 'p1' ? staticP1 : staticP2;
          const selfRoster = buildSelfRoster(view.snapshot(side), myStatic, prior, side);
          const oppRoster = dedupeRoster(view.snapshot(oppSide));
          const selfActive = selfRoster.find(m => m.active && !m.fainted && m.hpPercent > 0);
          const oppActive = oppRoster.find(m => m.active && !m.fainted && m.hpPercent > 0);
          if (!selfActive || !oppActive) continue;

          const teraAvail = side === 'p1' ? !teraUsedP1 : !teraUsedP2;
          const legal = buildLegalActions(selfRoster, selfActive, teraAvail);
          if (legal.length < 2) continue;

          // Match actual human action to legal candidate
          let chosenIdx = -1;
          if (myAct.kind === 'move' && myAct.moveId) {
            chosenIdx = legal.findIndex(
              a => a.kind === 'move' && a.moveId === myAct.moveId && Boolean(a.tera) === myAct.tera,
            );
            // If tera flag missed (e.g. already terastallized edge), fallback to non-tera exact move match
            if (chosenIdx < 0 && !myAct.tera) {
              chosenIdx = legal.findIndex(a => a.kind === 'move' && a.moveId === myAct.moveId);
            }
          } else if (myAct.kind === 'switch' && myAct.switchSpecies) {
            const targetKey = baseSpeciesKey(myAct.switchSpecies);
            chosenIdx = legal.findIndex(a => a.kind === 'switch' && baseSpeciesKey(a.label) === targetKey);
          }

          if (chosenIdx < 0) {
            stats.policyUnmatchedRows++;
            continue;
          }

          const obs: Observation = {
            battleId: rec.id,
            turn: tb.turn,
            player: side,
            format: 'gen9ou',
            requestType: 'move',
            self: {
              active: [selfActive],
              bench: selfRoster.filter(m => m !== selfActive),
              roster: selfRoster,
            },
            opponent: {
              active: [oppActive],
              revealed: oppRoster,
            },
            field: view.field(),
            history: [...view.history],
          };

          const enc = encodeShowdownObservation(obs, legal);

          // Inline semantic integrity check matching verify-entity-dataset.ts
          let bad = false;
          let ownPres = 0, oppPres = 0, ownAct = 0, oppActCnt = 0;
          for (let i = 0; i < ENTITY_COUNT; i++) {
            const o = i * ENTITY_DIM;
            const pres = enc.entities[o]!;
            const isOwn = enc.entities[o + 1]!;
            const isAct = enc.entities[o + 2]!;
            const alive = enc.entities[o + 3]!;
            if (pres > 0.5) {
              if (isOwn > 0.5) { ownPres++; if (isAct > 0.5) ownAct++; }
              else { oppPres++; if (isAct > 0.5) oppActCnt++; }
              if (isAct > 0.5 && alive < 0.5) bad = true;
            }
          }
          if (ownPres > 6 || oppPres > 6 || ownAct !== 1 || oppActCnt !== 1) bad = true;
          for (let i = 0; i < enc.entities.length && !bad; i++) if (!Number.isFinite(enc.entities[i])) bad = true;
          for (let i = 0; i < enc.global.length && !bad; i++) if (!Number.isFinite(enc.global[i])) bad = true;
          for (let i = 0; i < enc.actions.length && !bad; i++) if (!Number.isFinite(enc.actions[i])) bad = true;
          if (bad) {
            stats.integrityFailures++;
            continue;
          }

          // Pack into flat float32 + int32 binary buffer
          f32.fill(0);
          let off = 0;
          f32.set(enc.entities, off); off += ENTITY_COUNT * ENTITY_DIM;
          f32.set(enc.global, off); off += GLOBAL_DIM;
          f32.set(enc.actions, off); off += MAX_ACTIONS * ACTION_DIM;
          for (let i = 0; i < legal.length; i++) f32[off + i] = 1.0;
          off += MAX_ACTIONS;
          f32[off + chosenIdx] = 1.0;
          off += MAX_ACTIONS;
          const z = winner === side ? 1.0 : 0.0;
          f32[off++] = z;

          const hasReply = oppAct.kind !== 'skip';
          const rSw = hasReply && oppAct.kind === 'switch' ? 1.0 : 0.0;
          const rSu = hasReply && oppAct.kind === 'move' && oppAct.moveId && SETUP_MOVES.has(oppAct.moveId) ? 1.0 : 0.0;
          const rTe = hasReply && oppAct.tera ? 1.0 : 0.0;
          f32[off++] = rSw;
          f32[off++] = rSu;
          f32[off++] = rTe;
          f32[off++] = 1.0; // policy_mask
          f32[off++] = 1.0; // value_mask
          f32[off++] = hasReply ? 1.0 : 0.0; // reply_mask

          i32[0] = tb.turn;
          i32[1] = curLine; // globally unique battle index across all shards!
          i32[2] = splitId;
          i32[3] = rec.rating;

          if (!ws.write(Buffer.from(rowBuf))) {
            await new Promise<void>(resolve => ws.once('drain', resolve));
          }

          battleWroteAny = true;
          stats.totalRows++;
          if (splitId === 1) stats.valRows++; else stats.trainRows++;
          if (side === 'p1') stats.p1Rows++; else stats.p2Rows++;
          stats.policyMatchedRows++;
          stats.valueMaskRows++;
          if (hasReply) {
            stats.replyMaskRows++;
            if (rSw > 0.5) stats.replySwitchOnes++;
            if (rSu > 0.5) stats.replySetupOnes++;
            if (rTe > 0.5) stats.replyTeraOnes++;
          }
          if (myAct.kind === 'switch') stats.chosenSwitchRows++;
          else if (myAct.tera) stats.chosenTeraMoveRows++;
          else stats.chosenMoveRows++;
        }
      }

      // Advance chronological public PlayerView strictly AFTER extracting pre-turn observations
      for (const tl of tb.lines) {
        const p = tl.split('|');
        if (p[1] === '-terastallize') {
          if ((p[2] ?? '').startsWith('p1')) teraUsedP1 = true;
          else if ((p[2] ?? '').startsWith('p2')) teraUsedP2 = true;
        }
        viewP1.apply(tl);
        viewP2.apply(tl);
      }
    }

    if (battleWroteAny) {
      stats.battlesUsed++;
      if (splitId === 1) stats.valBattles++; else stats.trainBattles++;
    }
  }

  await new Promise<void>((resolve, reject) => {
    ws.end(() => resolve());
    ws.on('error', reject);
  });

  const wallSec = +((performance.now() - t0) / 1000).toFixed(2);
  writeFileSync(join(cfg.outDir, `shard-${cfg.shardIndex}.stats.json`), JSON.stringify({ ...stats, wallSec }, null, 2));
  console.log(
    `[shard ${cfg.shardIndex}] battles=${stats.battlesUsed} rows=${stats.totalRows} (train=${stats.trainRows}, val=${stats.valRows}) failures=${stats.integrityFailures} wall=${wallSec}s`,
  );
}

function summarizeShards(cfg: ReturnType<typeof parseArgs>) {
  const files = readdirSync(cfg.outDir).filter(f => /^shard-\d+\.stats\.json$/.test(f)).sort();
  const agg = {
    schemaVersion: GEN5_ENTITY_SCHEMA_VERSION,
    entityDim: ENTITY_DIM,
    globalDim: GLOBAL_DIM,
    actionDim: ACTION_DIM,
    sourceDir: cfg.inDir,
    priorPath: cfg.priorPath,
    minRating: cfg.minRating,
    maxRowsPerSide: cfg.maxRowsPerSide,
    rowFloats: ROW_FLOATS,
    rowInts: ROW_INTS,
    rowBytes: ROW_BYTES,
    shards: files.length,
    battlesScanned: 0,
    battlesUsed: 0,
    trainBattles: 0,
    valBattles: 0,
    totalRows: 0,
    trainRows: 0,
    valRows: 0,
    p1Rows: 0,
    p2Rows: 0,
    policyMatchedRows: 0,
    policyUnmatchedRows: 0,
    valueMaskRows: 0,
    replyMaskRows: 0,
    replySwitchOnes: 0,
    replySetupOnes: 0,
    replyTeraOnes: 0,
    chosenMoveRows: 0,
    chosenTeraMoveRows: 0,
    chosenSwitchRows: 0,
    integrityFailures: 0,
    maxShardWallSec: 0,
  };
  for (const f of files) {
    const s = JSON.parse(readFileSync(join(cfg.outDir, f), 'utf8'));
    for (const k of Object.keys(agg) as Array<keyof typeof agg>) {
      if (typeof agg[k] === 'number' && typeof s[k] === 'number' && k !== 'minRating' && k !== 'maxRowsPerSide' && k !== 'rowFloats' && k !== 'rowInts' && k !== 'rowBytes' && k !== 'shards' && k !== 'maxShardWallSec') {
        (agg[k] as number) += s[k];
      }
    }
    agg.maxShardWallSec = Math.max(agg.maxShardWallSec, Number(s.wallSec ?? 0));
  }
  const summary = {
    ...agg,
    policyMatchRate: +(agg.policyMatchedRows / Math.max(1, agg.policyMatchedRows + agg.policyUnmatchedRows)).toFixed(4),
    chosenActionShares: {
      move: +(agg.chosenMoveRows / Math.max(1, agg.totalRows)).toFixed(4),
      teraMove: +(agg.chosenTeraMoveRows / Math.max(1, agg.totalRows)).toFixed(4),
      switch: +(agg.chosenSwitchRows / Math.max(1, agg.totalRows)).toFixed(4),
    },
    replyPrevalence: {
      switchRate: +(agg.replySwitchOnes / Math.max(1, agg.replyMaskRows)).toFixed(4),
      setupRate: +(agg.replySetupOnes / Math.max(1, agg.replyMaskRows)).toFixed(4),
      teraRate: +(agg.replyTeraOnes / Math.max(1, agg.replyMaskRows)).toFixed(4),
    },
    priorSha256: createHash('sha256').update(readFileSync(cfg.priorPath)).digest('hex'),
  };
  writeFileSync(join(cfg.outDir, 'extract-manifest.json'), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary, null, 2));
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  mkdirSync(cfg.outDir, { recursive: true });
  if (cfg.shardIndex >= 0) {
    await runShard(cfg);
    return;
  }
  await Promise.all(
    Array.from({ length: cfg.workers }, (_, idx) =>
      new Promise<void>((resolve, reject) => {
        const child = spawn(
          process.execPath,
          [
            '--max-old-space-size=1024',
            '--import',
            'tsx',
            'scripts/extract-high-elo-v3.ts',
            '--in',
            cfg.inDir,
            '--out',
            cfg.outDir,
            '--prior',
            cfg.priorPath,
            '--min-rating',
            String(cfg.minRating),
            '--max-rows-per-side',
            String(cfg.maxRowsPerSide),
            '--shard-index',
            String(idx),
            '--num-shards',
            String(cfg.workers),
          ],
          { stdio: 'inherit' },
        );
        child.on('exit', code => (code === 0 ? resolve() : reject(new Error(`extract shard ${idx} exited ${code}`))));
      }),
    ),
  );
  summarizeShards(cfg);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
