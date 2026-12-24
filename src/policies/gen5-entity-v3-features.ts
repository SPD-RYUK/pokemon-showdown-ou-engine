import Showdown from 'pokemon-showdown';
import type { LegalAction, Observation, ObservedPokemon } from '../engine/types.js';
import {
  ACTION_DIM as V2_ACTION_DIM,
  ENTITY_COUNT as V2_ENTITY_COUNT,
  ENTITY_DIM as V2_ENTITY_DIM,
  GLOBAL_DIM as V2_GLOBAL_DIM,
  encodeShowdownObservation as encodeV2Observation,
} from './gen5-entity-features.js';
import { typeMultiplier } from './damage.js';

const { Dex } = Showdown;

export const GEN5_ENTITY_V3_SCHEMA_VERSION = 'gen5-entity-v3';
export const V3_ENTITY_COUNT = V2_ENTITY_COUNT; // 12
export const V3_ENTITY_DIM = 48; // 42 v2 + 6 tactical identity/volatile flags
export const V3_GLOBAL_DIM = 58; // 42 v2 + 16 last-2-turns history & game-state flags
export const V3_ACTION_DIM = 48; // 42 v2 + 6 anti-stall/disruption/Tera flags

const UNAWARE_SPECIES = new Set(['dondozo', 'clodsire', 'skeledirge', 'clefable', 'quagsire']);
const NON_UNAWARE_ABILITIES = new Set([
  'oblivious', 'waterveil', 'poisonpoint', 'waterabsorb', 'blaze', 'magicguard', 'cutecharm', 'damp',
]);
const MAGIC_BOUNCE_SPECIES = new Set(['hatterene', 'espeon', 'xatu', 'sableye']);
const CHOICE_ITEMS = new Set(['choiceband', 'choicespecs', 'choicescarf']);
const SETUP_MOVES = new Set([
  'calmmind', 'swordsdance', 'nastyplot', 'dragondance', 'quiverdance', 'bulkup',
  'coil', 'shellsmash', 'workup', 'tailglow', 'victorydance', 'bellydrum',
  'irondefense', 'agility', 'tidyup', 'growth', 'shiftgear', 'clangoroussoul',
  'filletaway', 'noretreat', 'curse',
]);
const PROTECT_MOVES = new Set([
  'protect', 'detect', 'kingsshield', 'spikyshield', 'banefulbunker',
  'silktrap', 'burningbulwark', 'endure',
]);
const RECOVERY_MOVES = new Set([
  'recover', 'roost', 'softboiled', 'slackoff', 'milkdrink', 'moonlight',
  'morningsun', 'synthesis', 'shoreup', 'wish', 'rest', 'strengthsap',
]);
const DISRUPTION_MOVES = new Set(['encore', 'taunt', 'trick', 'switcheroo', 'whirlwind', 'roar', 'dragontail', 'haze']);
const HAZARD_REMOVE_MOVES = new Set(['rapidspin', 'defog', 'courtchange', 'mortalspin', 'tidyup']);
const GHOST_SPINBLOCKERS = new Set(['gholdengo', 'dragapult', 'sinistcha', 'pecharunt', 'skeledirge', 'ceruledge']);

const toId = (value: string | undefined | null): string =>
  (value ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');

const clip = (v: number, lo: number, hi: number): number =>
  Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : 0;

function isUnawareLikely(mon: ObservedPokemon): boolean {
  const spId = toId(mon.species);
  if (!UNAWARE_SPECIES.has(spId)) return false;
  const abId = toId(mon.revealedAbility ?? mon.ability);
  if (!abId) return true;
  if (abId === 'unaware') return true;
  return !NON_UNAWARE_ABILITIES.has(abId);
}

function isMagicBounceLikely(mon: ObservedPokemon): boolean {
  const abId = toId(mon.revealedAbility ?? mon.ability);
  if (abId === 'magicbounce') return true;
  if (abId) return false;
  return MAGIC_BOUNCE_SPECIES.has(toId(mon.species));
}

interface TurnHistoryFlags {
  ownSwitchedLast: number;
  ownSwitched2Ago: number;
  ownProtectedLast: number;
  ownSetupLast: number;
  ownLastMoveId: string;
  oppSwitchedLast: number;
  oppSwitched2Ago: number;
  oppProtectedLast: number;
  oppSetupLast: number;
  saltCuredOwn: number;
  saltCuredOpp: number;
  encoreOrTauntOwn: number;
  encoreOrTauntOpp: number;
  substituteOwn: number;
  substituteOpp: number;
  healBlockOwn: number;
  healBlockOpp: number;
  choiceLockedOwn: number;
  choiceLockedOpp: number;
}

/**
 * Extracts strictly player-visible last-2-turns action history and volatile
 * conditions from `observation.history` without any hidden state leakage.
 */
function parseVisibleHistory(observation: Observation): TurnHistoryFlags {
  const self = observation.player;
  const opp = self === 'p1' ? 'p2' : 'p1';
  const flags: TurnHistoryFlags = {
    ownSwitchedLast: 0,
    ownSwitched2Ago: 0,
    ownProtectedLast: 0,
    ownSetupLast: 0,
    ownLastMoveId: '',
    oppSwitchedLast: 0,
    oppSwitched2Ago: 0,
    oppProtectedLast: 0,
    oppSetupLast: 0,
    saltCuredOwn: 0,
    saltCuredOpp: 0,
    encoreOrTauntOwn: 0,
    encoreOrTauntOpp: 0,
    substituteOwn: 0,
    substituteOpp: 0,
    healBlockOwn: 0,
    healBlockOpp: 0,
    choiceLockedOwn: 0,
    choiceLockedOpp: 0,
  };

  let curTurn = -1;
  const ownActionsByTurn = new Map<number, Array<{ kind: 'switch' | 'move'; id: string }>>();
  const oppActionsByTurn = new Map<number, Array<{ kind: 'switch' | 'move'; id: string }>>();

  for (const line of observation.history) {
    if (line.startsWith('|turn|')) {
      const t = Number(line.slice(6));
      if (Number.isFinite(t)) curTurn = t;
      continue;
    }
    if (line.startsWith('|switch|')) {
      const p = line.split('|');
      const side = p[2]?.slice(0, 2);
      if (side === self) {
        flags.saltCuredOwn = 0;
        flags.encoreOrTauntOwn = 0;
        flags.substituteOwn = 0;
        flags.healBlockOwn = 0;
        flags.choiceLockedOwn = 0;
        const arr = ownActionsByTurn.get(curTurn) ?? [];
        arr.push({ kind: 'switch', id: toId(p[3]?.split(',')[0]) });
        ownActionsByTurn.set(curTurn, arr);
      } else if (side === opp) {
        flags.saltCuredOpp = 0;
        flags.encoreOrTauntOpp = 0;
        flags.substituteOpp = 0;
        flags.healBlockOpp = 0;
        flags.choiceLockedOpp = 0;
        const arr = oppActionsByTurn.get(curTurn) ?? [];
        arr.push({ kind: 'switch', id: toId(p[3]?.split(',')[0]) });
        oppActionsByTurn.set(curTurn, arr);
      }
      continue;
    }
    if (line.startsWith('|move|')) {
      const p = line.split('|');
      const side = p[2]?.slice(0, 2);
      const mid = toId(p[3]);
      if (side === self) {
        const arr = ownActionsByTurn.get(curTurn) ?? [];
        arr.push({ kind: 'move', id: mid });
        ownActionsByTurn.set(curTurn, arr);
        flags.ownLastMoveId = mid;
        const selfAct = observation.self.active[0];
        if (selfAct && CHOICE_ITEMS.has(toId(selfAct.item))) flags.choiceLockedOwn = 1;
      } else if (side === opp) {
        const arr = oppActionsByTurn.get(curTurn) ?? [];
        arr.push({ kind: 'move', id: mid });
        oppActionsByTurn.set(curTurn, arr);
        const oppAct = observation.opponent.active[0];
        if (oppAct && CHOICE_ITEMS.has(toId(oppAct.revealedItem))) flags.choiceLockedOpp = 1;
      }
      continue;
    }
    if (line.startsWith('|-start|')) {
      const p = line.split('|');
      const side = p[2]?.slice(0, 2);
      const eff = toId(p[3]);
      const isSelf = side === self;
      if (eff.includes('saltcure')) {
        if (isSelf) flags.saltCuredOwn = 1; else flags.saltCuredOpp = 1;
      } else if (eff.includes('encore') || eff.includes('taunt')) {
        if (isSelf) flags.encoreOrTauntOwn = 1; else flags.encoreOrTauntOpp = 1;
      } else if (eff.includes('substitute')) {
        if (isSelf) flags.substituteOwn = 1; else flags.substituteOpp = 1;
      } else if (eff.includes('healblock') || eff.includes('psychicnoise')) {
        if (isSelf) flags.healBlockOwn = 1; else flags.healBlockOpp = 1;
      }
      continue;
    }
    if (line.startsWith('|-end|')) {
      const p = line.split('|');
      const side = p[2]?.slice(0, 2);
      const eff = toId(p[3]);
      const isSelf = side === self;
      if (eff.includes('saltcure')) {
        if (isSelf) flags.saltCuredOwn = 0; else flags.saltCuredOpp = 0;
      } else if (eff.includes('encore') || eff.includes('taunt')) {
        if (isSelf) flags.encoreOrTauntOwn = 0; else flags.encoreOrTauntOpp = 0;
      } else if (eff.includes('substitute')) {
        if (isSelf) flags.substituteOwn = 0; else flags.substituteOpp = 0;
      } else if (eff.includes('healblock') || eff.includes('psychicnoise')) {
        if (isSelf) flags.healBlockOwn = 0; else flags.healBlockOpp = 0;
      }
    }
  }

  const t1 = observation.turn - 1;
  const t2 = observation.turn - 2;
  const ownT1 = ownActionsByTurn.get(t1) ?? [];
  const ownT2 = ownActionsByTurn.get(t2) ?? [];
  const oppT1 = oppActionsByTurn.get(t1) ?? [];
  const oppT2 = oppActionsByTurn.get(t2) ?? [];

  flags.ownSwitchedLast = ownT1.some(a => a.kind === 'switch') ? 1 : 0;
  flags.ownSwitched2Ago = ownT2.some(a => a.kind === 'switch') ? 1 : 0;
  flags.ownProtectedLast = ownT1.some(a => a.kind === 'move' && PROTECT_MOVES.has(a.id)) ? 1 : 0;
  flags.ownSetupLast = ownT1.some(a => a.kind === 'move' && SETUP_MOVES.has(a.id)) ? 1 : 0;
  flags.oppSwitchedLast = oppT1.some(a => a.kind === 'switch') ? 1 : 0;
  flags.oppSwitched2Ago = oppT2.some(a => a.kind === 'switch') ? 1 : 0;
  flags.oppProtectedLast = oppT1.some(a => a.kind === 'move' && PROTECT_MOVES.has(a.id)) ? 1 : 0;
  flags.oppSetupLast = oppT1.some(a => a.kind === 'move' && SETUP_MOVES.has(a.id)) ? 1 : 0;

  return flags;
}

export interface EncodedV3Decision {
  entities: Float32Array; // [12 * 48]
  global: Float32Array;   // [58]
  actions: Float32Array;  // [numActions * 48]
  mask: Float32Array;     // [numActions]
  numActions: number;
}

/**
 * Encodes a live Showdown `Observation` + legal actions into the slot-free
 * `gen5-entity-v3` tensor format (`12x48`, `58`, `Nx48`). Strictly zero hidden
 * opponent leakage — all opponent/history flags come from public observations.
 */
export function encodeShowdownObservationV3(
  observation: Observation,
  legalActions: readonly LegalAction[],
): EncodedV3Decision {
  const v2 = encodeV2Observation(observation, legalActions);
  const hist = parseVisibleHistory(observation);
  const n = legalActions.length;

  const entities = new Float32Array(V3_ENTITY_COUNT * V3_ENTITY_DIM);
  for (let i = 0; i < V3_ENTITY_COUNT; i++) {
    entities.set(
      v2.entities.subarray(i * V2_ENTITY_DIM, (i + 1) * V2_ENTITY_DIM),
      i * V3_ENTITY_DIM,
    );
  }

  // Enrich active own (slot 0) and active opp (slot 6) + bench species flags.
  // Match by active flag in v2 entity layout (offset + 1 = isOwn, offset + 2 = isActive).
  const selfAct = observation.self.active[0];
  const oppAct = observation.opponent.active[0];
  const ownMonByHp = [
    ...(observation.self.active ?? []),
    ...(observation.self.bench ?? []),
  ];
  const oppMonList = observation.opponent.revealed ?? [];

  for (let i = 0; i < V3_ENTITY_COUNT; i++) {
    const base = i * V3_ENTITY_DIM;
    if (entities[base + 0] < 0.5) continue;
    const isOwn = entities[base + 1] > 0.5;
    const isActive = entities[base + 2] > 0.5;
    if (isActive && isOwn && selfAct) {
      entities[base + 42] = isUnawareLikely(selfAct) ? 1 : 0;
      entities[base + 43] = isMagicBounceLikely(selfAct) ? 1 : 0;
      entities[base + 44] = hist.saltCuredOwn;
      entities[base + 45] = hist.choiceLockedOwn;
      entities[base + 46] = hist.encoreOrTauntOwn;
      entities[base + 47] = hist.substituteOwn;
    } else if (isActive && !isOwn && oppAct) {
      entities[base + 42] = isUnawareLikely(oppAct) ? 1 : 0;
      entities[base + 43] = isMagicBounceLikely(oppAct) ? 1 : 0;
      entities[base + 44] = hist.saltCuredOpp;
      entities[base + 45] = hist.choiceLockedOpp;
      entities[base + 46] = hist.encoreOrTauntOpp;
      entities[base + 47] = hist.substituteOpp;
    } else {
      // For bench slots, check if any matching alive mon is Unaware/Magic Bounce.
      const pool = isOwn ? ownMonByHp : oppMonList;
      if (pool.length > 0 && entities[base + 3] > 0.5) {
        const hpTarget = entities[base + 4]!;
        const match = pool.find(m => !m.fainted && Math.abs(m.hpPercent / 100 - hpTarget) < 0.02);
        if (match) {
          entities[base + 42] = isUnawareLikely(match) ? 1 : 0;
          entities[base + 43] = isMagicBounceLikely(match) ? 1 : 0;
        }
      }
    }
  }

  const global = new Float32Array(V3_GLOBAL_DIM);
  global.set(v2.global.subarray(0, V2_GLOBAL_DIM), 0);

  const selfRoster = observation.self.roster ?? [];
  const oppRevealed = observation.opponent.revealed ?? [];
  const selfAlive = selfRoster.filter(m => !m.fainted && m.hpPercent > 0).length;
  const oppFainted = oppRevealed.filter(m => m.fainted || m.hpPercent <= 0).length;
  const oppAlive = Math.max(0, 6 - oppFainted);
  const selfUsedTera = selfRoster.some(m => m.terastallized);
  const oppUsedTera = oppRevealed.some(m => m.terastallized);
  const oppSide = observation.player === 'p1' ? 'p2' : 'p1';
  const selfCond = observation.field.sides[observation.player] ?? [];
  const oppCond = observation.field.sides[oppSide] ?? [];
  const hasHaz = (conds: readonly string[]) =>
    conds.some(c => {
      const k = toId(c);
      return k === 'stealthrock' || k === 'spikes' || k === 'toxicspikes' || k === 'stickyweb';
    }) ? 1 : 0;

  global[42] = hist.ownSwitchedLast;
  global[43] = hist.ownSwitched2Ago;
  global[44] = hist.ownProtectedLast;
  global[45] = hist.ownSetupLast;
  global[46] = hist.oppSwitchedLast;
  global[47] = hist.oppSwitched2Ago;
  global[48] = hist.oppProtectedLast;
  global[49] = hist.oppSetupLast;
  global[50] = selfUsedTera ? 0 : 1;
  global[51] = oppUsedTera ? 0 : 1;
  global[52] = clip(selfAlive / 6, 0, 1);
  global[53] = clip(oppAlive / 6, 0, 1);
  global[54] = clip(observation.turn / 50, 0, 2);
  global[55] = hasHaz(selfCond);
  global[56] = hasHaz(oppCond);
  global[57] = hist.ownLastMoveId ? 1 : 0;

  const actions = new Float32Array(n * V3_ACTION_DIM);
  const oppHasGhost = oppRevealed.some(m => !m.fainted && GHOST_SPINBLOCKERS.has(toId(m.species)));
  const oppActTypes = oppAct
    ? (oppAct.terastallized && oppAct.teraType
        ? [oppAct.teraType]
        : [...(Dex.species.get(oppAct.species).types ?? ['Normal'])])
    : [];

  for (let i = 0; i < n; i++) {
    const base = i * V3_ACTION_DIM;
    actions.set(v2.actions.subarray(i * V2_ACTION_DIM, (i + 1) * V2_ACTION_DIM), base);
    const act = legalActions[i]!;
    if (act.kind === 'move' && act.moveId) {
      const mid = toId(act.moveId);
      const mv = Dex.moves.get(mid);
      actions[base + 42] = mid === 'saltcure' || mid === 'psychicnoise' ? 1 : 0;
      actions[base + 43] = DISRUPTION_MOVES.has(mid) ? 1 : 0;
      actions[base + 44] = HAZARD_REMOVE_MOVES.has(mid) && oppHasGhost ? 1 : 0;
      actions[base + 45] = mv.exists && mv.priority > 0 ? 1 : 0;
      if (act.tera && selfAct?.teraType && oppActTypes.length > 0) {
        const origTypes = Dex.species.get(selfAct.species).types ?? ['Normal'];
        const origWeak = Math.max(...oppActTypes.map(ot => typeMultiplier(ot, [...origTypes])));
        const teraWeak = Math.max(...oppActTypes.map(ot => typeMultiplier(ot, [selfAct.teraType!])));
        actions[base + 46] = teraWeak < origWeak ? 1 : 0;
      }
      actions[base + 47] = RECOVERY_MOVES.has(mid) && hist.healBlockOwn ? 1 : 0;
    }
  }

  return {
    entities,
    global,
    actions,
    mask: v2.mask,
    numActions: n,
  };
}
