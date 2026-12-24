/**
 * Gen6-B Streaming Chunked Replay Extractor (13 shards, uncapped, move/switch/team).
 *
 * Extracts all clean voluntary `move`, `switch`, and `team` preview decisions
 * with ZERO prior-fill hallucinations and ZERO hidden opponent leakage.
 * Packs every `--chunk-rows` (default 100,000) into a compressed `.npz` shard
 * via `scripts/pack-gen6-chunk.py` and immediately deletes the temporary `.bin`
 * so even 5M+ rows stay < 1 GB on disk and < 1 GB RAM.
 *
 * Split IDs: 0 = train, 1 = cal (temporal ECE calibration), 2 = test (most recent month).
 */
import { execFileSync } from 'node:child_process';
import { createReadStream, createWriteStream, mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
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
import { vocabJsonSummary, getGen6Vocab } from '../src/policies/gen6-vocab.js';

const GEN6_ROW_INTS =
  GEN6_ENTITY_COUNT * GEN6_ENTITY_ID_DIM +
  GEN6_MAX_ACTIONS * GEN6_ACTION_ID_DIM +
  4;
const GEN6_ROW_FLOATS =
  GEN6_ENTITY_COUNT * GEN6_ENTITY_FLOAT_DIM +
  GEN6_GLOBAL_FLOAT_DIM +
  GEN6_MAX_ACTIONS * GEN6_ACTION_FLOAT_DIM +
  GEN6_MAX_ACTIONS +
  GEN6_MAX_ACTIONS +
  1 +
  3 +
  3;
const GEN6_ROW_BYTES = GEN6_ROW_INTS * 4 + GEN6_ROW_FLOATS * 4;

const { Dex } = Showdown;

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
    inDir: get('in', 'data/runs/gen6b-13shard-replays'),
    outDir: get('out', 'data/runs/gen6b-13shard'),
    minRating: Number(get('min-rating', '1600')),
    maxRowsPerSide: Number(get('max-rows-per-side', '0')), // 0 = uncapped
    maxBattles: Number(get('max-battles', '0')), // 0 = all
    chunkRows: Number(get('chunk-rows', '100000')),
    includeTeamPreview: !argv.includes('--no-team-preview'),
  };
}

interface SelfRevealed {
  teamSpecies: string[];
  movesByKey: Map<string, string[]>;
  itemByKey: Map<string, string>;
  abilityByKey: Map<string, string>;
  teraByKey: Map<string, string>;
}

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

function makePreviewMon(species: string, slot: number): ObservedPokemon {
  return {
    ident: `preview:${slot}`,
    species,
    level: 100,
    gender: '',
    hpText: '100/100',
    hpPercent: 100,
    fainted: false,
    active: false,
    status: 'none',
    boosts: {},
    revealedMoves: [],
    terastallized: false,
    requestSlot: slot,
    volatiles: [],
  };
}

function flushChunk(
  binPath: string,
  chunkIdx: number,
  chunksDir: string,
): { file: string; rows: number; bytes: number; sha256: string; trainRows: number; calRows: number; testRows: number } {
  const name = `chunk-${String(chunkIdx).padStart(4, '0')}.npz`;
  const outNpz = join(chunksDir, name);
  const stdout = execFileSync(
    'uv',
    [
      'run', '--with', 'numpy', 'python3', 'scripts/pack-gen6-chunk.py',
      '--bin', binPath,
      '--out', outNpz,
      '--row-ints', String(GEN6_ROW_INTS),
      '--row-floats', String(GEN6_ROW_FLOATS),
    ],
    { encoding: 'utf8', maxBuffer: 10 * 1024 * 1024 },
  );
  unlinkSync(binPath);
  const meta = JSON.parse(stdout.trim().split('\n').pop()!);
  return { file: name, ...meta };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const chunksDir = join(opts.outDir, 'chunks');
  mkdirSync(chunksDir, { recursive: true });
  const vocab = getGen6Vocab();
  const manifestIn = JSON.parse(readFileSync(join(opts.inDir, 'manifest.json'), 'utf8')) as {
    calCutoffEpoch?: number;
    testCutoffEpoch?: number;
    valCutoffEpoch90Pct?: number;
  };

  let chunkIdx = 0;
  let chunkRows = 0;
  let curBin = join(opts.outDir, `tmp-chunk-${chunkIdx}.bin`);
  let ws = createWriteStream(curBin);
  const chunkMetas: Array<{ file: string; rows: number; bytes: number; sha256: string; trainRows: number; calRows: number; testRows: number }> = [];

  const rowBuf = Buffer.allocUnsafe(GEN6_ROW_BYTES);
  const intView = new Int32Array(rowBuf.buffer, rowBuf.byteOffset, GEN6_ROW_INTS);
  const floatView = new Float32Array(rowBuf.buffer, rowBuf.byteOffset + GEN6_ROW_INTS * 4, GEN6_ROW_FLOATS);

  let battlesRead = 0;
  let battlesUsed = 0;
  let trainRows = 0;
  let calRows = 0;
  let testRows = 0;
  let moveLabels = 0;
  let switchLabels = 0;
  let teamLabels = 0;
  let teraLabels = 0;
  const t0 = performance.now();

  const writeRow = async (
    enc: ReturnType<typeof encodeGen6Observation>,
    turn: number,
    battleIdx: number,
    splitId: number,
    rating: number,
    targetIdx: number,
    valueTarget: number,
    reply: [number, number, number],
    replyMask: number,
  ) => {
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
    intView[iOff + 0] = turn;
    intView[iOff + 1] = battleIdx;
    intView[iOff + 2] = splitId;
    intView[iOff + 3] = rating;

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
    floatView[fOff + targetIdx] = 1;
    fOff += GEN6_MAX_ACTIONS;
    floatView[fOff] = valueTarget;
    fOff += 1;
    floatView[fOff + 0] = reply[0];
    floatView[fOff + 1] = reply[1];
    floatView[fOff + 2] = reply[2];
    fOff += 3;
    floatView[fOff + 0] = 1;
    floatView[fOff + 1] = 1;
    floatView[fOff + 2] = replyMask;

    if (!ws.write(Buffer.from(rowBuf))) {
      await new Promise<void>(resolve => ws.once('drain', resolve));
    }
    chunkRows++;
    if (splitId === 0) trainRows++;
    else if (splitId === 1) calRows++;
    else testRows++;

    if (chunkRows >= opts.chunkRows) {
      await new Promise<void>(resolve => ws.end(resolve));
      const meta = flushChunk(curBin, chunkIdx, chunksDir);
      chunkMetas.push(meta);
      console.log(`[gen6b] flushed ${meta.file} rows=${meta.rows} bytes=${(meta.bytes / 1e6).toFixed(1)}MB battles=${battlesUsed} elapsed=${((performance.now() - t0) / 1000).toFixed(1)}s`);
      chunkIdx++;
      chunkRows = 0;
      curBin = join(opts.outDir, `tmp-chunk-${chunkIdx}.bin`);
      ws = createWriteStream(curBin);
    }
  };

  const rl = createInterface({
    input: createReadStream(join(opts.inDir, 'replays.jsonl'), { encoding: 'utf8' }),
    crlfDelay: Infinity,
  });

  for await (const rawLine of rl) {
    if (!rawLine) continue;
    battlesRead++;
    const rec = JSON.parse(rawLine) as {
      id: string;
      rating: number;
      uploadtime: number;
      split?: 'train' | 'cal' | 'test';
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

    let splitId = 0;
    if (rec.split === 'test') splitId = 2;
    else if (rec.split === 'cal') splitId = 1;
    else if (rec.split === 'train') splitId = 0;
    else if (manifestIn.testCutoffEpoch && rec.uploadtime >= manifestIn.testCutoffEpoch) splitId = 2;
    else if (manifestIn.calCutoffEpoch && rec.uploadtime >= manifestIn.calCutoffEpoch) splitId = 1;
    else if (manifestIn.valCutoffEpoch90Pct && rec.uploadtime >= manifestIn.valCutoffEpoch90Pct) splitId = 1;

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

    // Extract clean Team Preview (`team`) decision strictly from `|poke|` + Turn-1 lead!
    if (opts.includeTeamPreview) {
      const pokeBySide: Record<PlayerId, string[]> = { p1: [], p2: [] };
      const leadBySide: Partial<Record<PlayerId, string>> = {};
      for (const l of prefixLines) {
        const p = l.split('|');
        if (p[1] === 'poke' && (p[2] === 'p1' || p[2] === 'p2')) {
          const sp = (p[3]?.split(',')[0] ?? '').trim();
          if (sp && pokeBySide[p[2]].length < 6) pokeBySide[p[2]].push(sp);
        } else if (p[1] === 'switch') {
          if ((p[2] ?? '').startsWith('p1') && !leadBySide.p1) leadBySide.p1 = (p[3]?.split(',')[0] ?? '').trim();
          if ((p[2] ?? '').startsWith('p2') && !leadBySide.p2) leadBySide.p2 = (p[3]?.split(',')[0] ?? '').trim();
        }
      }
      for (const side of ['p1', 'p2'] as const) {
        const oppSide: PlayerId = side === 'p1' ? 'p2' : 'p1';
        const myTeam = pokeBySide[side];
        const oppTeam = pokeBySide[oppSide];
        const leadSp = leadBySide[side];
        if (myTeam.length === 6 && oppTeam.length === 6 && leadSp) {
          const wantKey = baseSpeciesKey(leadSp);
          const targetIdx = myTeam.findIndex(sp => baseSpeciesKey(sp) === wantKey);
          if (targetIdx >= 0) {
            const roster = myTeam.map((sp, idx) => makePreviewMon(sp, idx + 1));
            const oppRoster = oppTeam.map((sp, idx) => makePreviewMon(sp, idx + 1));
            const legal: LegalAction[] = myTeam.map((sp, idx) => ({
              id: `team:${idx + 1}`,
              kind: 'team',
              choice: `team ${idx + 1}`,
              label: sp,
              targetIndex: idx + 1,
            }));
            const obs: Observation = {
              battleId: rec.id,
              turn: 0,
              player: side,
              format: 'gen9ou',
              requestType: 'team',
              self: { active: [], bench: roster, roster },
              opponent: { active: [], revealed: oppRoster },
              field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
              history: [],
            };
            const enc = encodeGen6Observation(obs, legal, { rating: rec.rating });
            await writeRow(enc, 0, battlesUsed, splitId, rec.rating, targetIdx, side === winnerSide ? 1 : 0, [0, 0, 0], 0);
            teamLabels++;
          }
        }
      }
    }

    const views: Record<PlayerId, PlayerView> = { p1: new PlayerView('p1'), p2: new PlayerView('p2') };
    for (const l of prefixLines) {
      views.p1.apply(l);
      views.p2.apply(l);
    }
    const sideRowCount: Record<PlayerId, number> = { p1: 0, p2: 0 };

    for (const bucket of turnBuckets) {
      views.p1.apply(bucket.lines[0]!);
      views.p2.apply(bucket.lines[0]!);

      const acts: Record<PlayerId, ParsedTurnAct> = {
        p1: parseTurnAction(bucket.lines.slice(1), 'p1'),
        p2: parseTurnAction(bucket.lines.slice(1), 'p2'),
      };

      for (const side of ['p1', 'p2'] as const) {
        const oppSide: PlayerId = side === 'p1' ? 'p2' : 'p1';
        const act = acts[side];
        const oppAct = acts[oppSide];
        if (act.kind === 'skip') continue;
        if (opts.maxRowsPerSide > 0 && sideRowCount[side] >= opts.maxRowsPerSide) continue;

        const v = views[side];
        const selfRaw = v.snapshot(side);
        const oppRaw = v.snapshot(oppSide);
        const ownAct = selfRaw.find(m => m.active);
        const oppActMon = oppRaw.find(m => m.active);
        if (!ownAct || !oppActMon || ownAct.fainted || oppActMon.fainted) continue;

        const info = ownStatic[side];
        const enrichedSelf: ObservedPokemon[] = selfRaw.map((m, idx) => {
          const key = baseSpeciesKey(m.species);
          return {
            ...m,
            requestSlot: idx + 1,
            moves: key ? info.movesByKey.get(key) ?? m.revealedMoves : m.revealedMoves,
            item: m.itemRemoved ? '' : (key ? info.itemByKey.get(key) ?? m.revealedItem : m.revealedItem),
            ability: key ? info.abilityByKey.get(key) ?? m.revealedAbility : m.revealedAbility,
            teraType: key ? info.teraByKey.get(key) ?? (m.terastallized ? m.teraType : undefined) : undefined,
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
        const reply: [number, number, number] = [
          oppAct.kind === 'switch' ? 1 : 0,
          oppAct.kind === 'move' && oppAct.moveId && SETUP_MOVES.has(oppAct.moveId) ? 1 : 0,
          oppAct.tera ? 1 : 0,
        ];
        await writeRow(enc, bucket.turn, battlesUsed, splitId, rec.rating, targetIdx, side === winnerSide ? 1 : 0, reply, oppAct.kind === 'skip' ? 0 : 1);

        sideRowCount[side]++;
        if (act.kind === 'move') moveLabels++; else switchLabels++;
        if (act.tera) teraLabels++;
      }

      for (let i = 1; i < bucket.lines.length; i++) {
        views.p1.apply(bucket.lines[i]!);
        views.p2.apply(bucket.lines[i]!);
      }
    }
  }

  await new Promise<void>(resolve => ws.end(resolve));
  if (chunkRows > 0) {
    const meta = flushChunk(curBin, chunkIdx, chunksDir);
    chunkMetas.push(meta);
    console.log(`[gen6b] flushed final ${meta.file} rows=${meta.rows} bytes=${(meta.bytes / 1e6).toFixed(1)}MB`);
  } else {
    try { unlinkSync(curBin); } catch { /* ignore */ }
  }

  const manifest = {
    schemaVersion: GEN6_SCHEMA_VERSION,
    vocab: vocabJsonSummary(vocab),
    rowInts: GEN6_ROW_INTS,
    rowFloats: GEN6_ROW_FLOATS,
    rowBytes: GEN6_ROW_BYTES,
    minRating: opts.minRating,
    maxRowsPerSide: opts.maxRowsPerSide,
    includeTeamPreview: opts.includeTeamPreview,
    battlesRead,
    battlesUsed,
    totalRows: trainRows + calRows + testRows,
    trainRows,
    calRows,
    testRows,
    moveLabels,
    switchLabels,
    teamLabels,
    teraLabels,
    chunks: chunkMetas,
    totalChunkBytes: chunkMetas.reduce((s, c) => s + c.bytes, 0),
    elapsedSec: +((performance.now() - t0) / 1000).toFixed(1),
  };
  writeFileSync(join(opts.outDir, 'extract-manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
  writeFileSync(join(opts.outDir, 'gen6-vocab.json'), `${JSON.stringify({ ...vocabJsonSummary(vocab), tokens: vocab.tokens })}\n`);
  console.log(JSON.stringify({ ...manifest, chunks: `${chunkMetas.length} chunks` }, null, 2));
}

await main();
