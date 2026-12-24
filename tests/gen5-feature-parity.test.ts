import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import Showdown from 'pokemon-showdown';
import { runBattle } from '../src/engine/battle.js';
import { extractReplyRows } from '../src/data/replies.js';
import type { LegalAction, Observation } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import {
  ACTION_DIM,
  ENTITY_COUNT,
  ENTITY_DIM,
  GLOBAL_DIM,
  encodeShowdownObservation,
} from '../src/policies/gen5-entity-features.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  RustMctsPolicy,
  battleToPokeState,
  createRustMctsPolicy,
} from '../src/policies/rust-mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import { runRustTasks } from '../scripts/rust-trial.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

const { Dex } = Showdown;
const ROOT = join(import.meta.dirname, '..');
const policiesToClose: RustMctsPolicy[] = [];

afterEach(async () => {
  for (const p of policiesToClose.splice(0)) {
    await p.close();
  }
});

function buildDexMetaForPython(speciesIds: Set<string>, moveIds: Set<string>) {
  const TYPES = [
    'Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Fighting', 'Poison', 'Ground',
    'Flying', 'Psychic', 'Bug', 'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy',
  ];
  const species: Record<string, { types: string[]; baseStats: Record<string, number> }> = {};
  for (const id of speciesIds) {
    const sp = Dex.species.get(id);
    if (sp.exists) {
      species[sp.id] = { types: [...sp.types], baseStats: { ...sp.baseStats } };
    }
  }
  const moves: Record<string, { type: string; category: string; basePower: number; priority: number; accuracy: number | true; hasStatus: boolean }> = {};
  for (const id of moveIds) {
    const mv = Dex.moves.get(id);
    if (mv.exists) {
      moves[mv.id] = {
        type: mv.type,
        category: mv.category,
        basePower: mv.basePower,
        priority: mv.priority,
        accuracy: mv.accuracy,
        hasStatus: Boolean(mv.status || (mv.secondary && mv.secondary.status)),
      };
    }
  }
  const chart: Record<string, Record<string, number>> = {};
  for (const mt of TYPES) {
    chart[mt.toLowerCase()] = {};
    for (const dt of TYPES) {
      const imm = Dex.getImmunity(mt, [dt]);
      chart[mt.toLowerCase()]![dt.toLowerCase()] = imm ? Math.pow(2, Dex.getEffectiveness(mt, [dt])) : 0;
    }
  }
  return { species, moves, chart };
}

describe('Cross-language feature parity, counterfactual MCTS invariance, and human parser ground truth', () => {
  it('matches TypeScript and Python gen5-entity-v2 encoders within 1e-6 across 108 diverse live Showdown snapshots', async () => {
    const teamFiles = [
      'data/teams/curated/balance.txt',
      'data/teams/curated/offense.txt',
      'data/teams/curated/stall.txt',
      'data/teams/fixtures/gen5-hazards.txt',
      'data/teams/fixtures/gen5-pressure.txt',
      'data/teams/fixtures/gen5-rain.txt',
      'data/teams/fixtures/gen5-screens.txt',
    ];
    const teams = teamFiles.map(f => assertLegalTeam(validateTeamFile(join(ROOT, f))));

    const snapshots: Array<{ obs: Observation; actions: LegalAction[] }> = [];
    for (let g = 0; g < 12; g++) {
      const p1Base = positionalHeuristic.create(100 + g);
      const p2Base = positionalHeuristic.create(200 + g);
      const capturePolicy = (inner: ReturnType<typeof positionalHeuristic.create>) => ({
        id: inner.id,
        version: inner.version,
        async choose(obs: Observation, actions: LegalAction[]) {
          if (snapshots.length < 108 && obs.requestType === 'move' && obs.opponent.active[0] && actions.length > 0) {
            snapshots.push({ obs: structuredClone(obs), actions: structuredClone(actions) });
          }
          return await inner.choose(obs, actions);
        },
      });
      await runBattle({
        id: `parity-${g}`,
        format: 'gen9ou',
        seed: [710 + g, 17 + g, 29 + g, 43 + g],
        p1: { name: 'P1', team: teams[g % teams.length]!, policy: capturePolicy(p1Base) },
        p2: { name: 'P2', team: teams[(g + 3) % teams.length]!, policy: capturePolicy(p2Base) },
      });
    }

    expect(snapshots.length).toBe(108);

    const speciesIds = new Set<string>();
    const moveIds = new Set<string>();
    const pyCases: Array<Record<string, unknown>> = [];
    const tsEncoded = snapshots.map(({ obs, actions }) => {
      const enc = encodeShowdownObservation(obs, actions);
      const ownRaw = obs.self.roster.length > 0 ? obs.self.roster : [...obs.self.active, ...obs.self.bench];
      const oppActive = obs.opponent.active[0];
      const oppList = oppActive
        ? [oppActive, ...obs.opponent.revealed.filter(r => r.ident !== oppActive.ident)]
        : [...obs.opponent.revealed];

      const toPyEntity = (m: Observation['self']['active'][number] | undefined, isOwn: boolean, forceActive = false) => {
        if (!m) return null;
        const spId = m.species.toLowerCase().replace(/[^a-z0-9]/g, '');
        speciesIds.add(spId);
        const moves = isOwn ? (m.moves ?? []) : (m.revealedMoves ?? []);
        for (const mv of moves) moveIds.add(mv.toLowerCase().replace(/[^a-z0-9]/g, ''));
        return {
          species: spId,
          isOwn,
          isActive: forceActive || Boolean(m.active),
          alive: !m.fainted && m.hpPercent > 0,
          hpFrac: !m.fainted && m.hpPercent > 0 ? (m.hp !== undefined && m.maxHp ? m.hp / m.maxHp : m.hpPercent / 100) : 0,
          knownMask: true,
          status: m.status,
          item: isOwn ? (m.item ?? '') : (m.itemRemoved ? '' : (m.revealedItem ?? '')),
          terastallized: Boolean(m.terastallized),
          teraType: m.terastallized ? (m.teraType ?? '') : '',
          moves,
        };
      };

      const entities: Array<Record<string, unknown> | null> = [];
      for (let i = 0; i < 6; i++) entities.push(toPyEntity(ownRaw[i], true));
      for (let i = 0; i < 6; i++) entities.push(toPyEntity(oppList[i], false, i === 0 && Boolean(oppActive)));

      const oppId = obs.player === 'p1' ? 'p2' : 'p1';
      const toSide = (conds: string[], activeMon: Observation['self']['active'][number] | undefined, forceSwitch: boolean) => {
        const norm = conds.map(c => c.toLowerCase().replace(/[^a-z0-9]/g, ''));
        const b = activeMon?.boosts ?? {};
        return {
          stealthRock: norm.includes('stealthrock') ? 1 : 0,
          spikes: norm.filter(c => c === 'spikes').length,
          toxicSpikes: norm.filter(c => c === 'toxicspikes').length,
          stickyWeb: norm.includes('stickyweb') ? 1 : 0,
          reflect: norm.includes('reflect') ? 1 : 0,
          lightScreen: norm.includes('lightscreen') ? 1 : 0,
          auroraVeil: norm.includes('auroraveil') ? 1 : 0,
          tailwind: norm.includes('tailwind') ? 1 : 0,
          forceSwitch,
          boosts: [b.atk ?? 0, b.def ?? 0, b.spa ?? 0, b.spd ?? 0, b.spe ?? 0],
        };
      };

      const pyActions = actions.map(a => {
        if (a.kind === 'move') {
          const mid = (a.moveId ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
          if (mid) moveIds.add(mid);
          return { kind: a.tera ? 'moveTera' : 'move', moveId: mid, tera: Boolean(a.tera), teraType: obs.self.active[0]?.teraType ?? '' };
        }
        const slot = a.targetIndex;
        const tgt = slot !== undefined ? (ownRaw.find(m => m.requestSlot === slot) ?? ownRaw[slot - 1]) : undefined;
        return { kind: 'switch', species: tgt ? tgt.species.toLowerCase().replace(/[^a-z0-9]/g, '') : '' };
      });

      const wId = obs.field.weather.toLowerCase().replace(/[^a-z0-9]/g, '');
      const tId = obs.field.terrain.toLowerCase().replace(/[^a-z0-9]/g, '');
      pyCases.push({
        entities,
        global: {
          weather: obs.field.weather,
          weatherActive: Boolean(wId && wId !== 'none'),
          terrain: obs.field.terrain,
          terrainActive: Boolean(tId && tId !== 'none'),
          trickRoom: false,
          own: toSide(obs.field.sides[obs.player] ?? [], obs.self.active[0], false),
          opp: toSide(obs.field.sides[oppId] ?? [], oppActive, false),
        },
        actions: pyActions,
      });
      return enc;
    });

    const dex = buildDexMetaForPython(speciesIds, moveIds);
    const stdout = execFileSync('python3', [join(ROOT, 'scripts/gen5_entity_features.py')], {
      input: JSON.stringify({ dex, cases: pyCases }),
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
    });
    const pyOut = JSON.parse(stdout) as Array<{ entities: number[]; global: number[]; actions: number[] }>;
    expect(pyOut.length).toBe(108);

    let maxDiff = 0;
    for (let i = 0; i < 108; i++) {
      const ts = tsEncoded[i]!;
      const py = pyOut[i]!;
      for (let j = 0; j < ENTITY_COUNT * ENTITY_DIM; j++) {
        maxDiff = Math.max(maxDiff, Math.abs(ts.entities[j]! - py.entities[j]!));
      }
      for (let j = 0; j < GLOBAL_DIM; j++) {
        maxDiff = Math.max(maxDiff, Math.abs(ts.global[j]! - py.global[j]!));
      }
      for (let j = 0; j < ts.numActions * ACTION_DIM; j++) {
        maxDiff = Math.max(maxDiff, Math.abs(ts.actions[j]! - py.actions[j]!));
      }
    }
    expect(maxDiff).toBeLessThanOrEqual(1e-6);

    // Also verify Rust public encoder preserves exact hidden-info masking on a converted Showdown snapshot.
    const { observation, fixedWorlds } = buildWitnessScenario();
    const b1 = buildSearchPosition(observation, fixedWorlds[0]!, [1, 2, 3, 4]);
    const stateStr = battleToPokeState(b1)!;
    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'dg', type: 'datagen', state: stateStr, seed: 77, iterations: 16, maxTurns: 1 },
    ]);
    const dg = results.get('dg')!;
    const rows = dg.rows as Array<{ schemaVersion: string; entities: Array<{ item: string; ability: string }> }>;
    if (rows.length > 0) {
      expect(rows[0]!.schemaVersion).toBe('gen5-rust-entity-v2');
      // Opponent active at index 6 must have unrevealed item/ability masked to "none".
      expect(rows[0]!.entities[6]!.item).toBe('none');
      expect(rows[0]!.entities[6]!.ability).toBe('none');
    }
  });

  it('produces identical belief-sampled RustMctsPolicy choices when hidden opponent fields change', async () => {
    const { observation, actions } = buildWitnessScenario();
    const mutated: Observation = {
      ...observation,
      opponent: {
        ...observation.opponent,
        active: observation.opponent.active.map(m => ({
          ...m,
          terastallized: false,
          teraType: 'Ghost',
          item: 'Choice Scarf',
          ability: 'Intimidate',
          moves: ['hiddenmovea', 'hiddenmoveb'],
        })),
        revealed: observation.opponent.revealed.map(m => ({
          ...m,
          terastallized: false,
          teraType: 'Steel',
          item: 'Life Orb',
          ability: 'Levitate',
          moves: ['hiddenmovec'],
        })),
      },
    };

    const p1 = createRustMctsPolicy(710999, { binaryPath: DEFAULT_RUST_CUSTOM_BIN, worlds: 2, iterations: 128 });
    const p2 = createRustMctsPolicy(710999, { binaryPath: DEFAULT_RUST_CUSTOM_BIN, worlds: 2, iterations: 128 });
    policiesToClose.push(p1, p2);

    const c1 = await p1.choose(observation, actions);
    const c2 = await p2.choose(mutated, actions);
    expect(c2.id).toBe(c1.id);
    expect(p2.lastRustIterations).toBe(p1.lastRustIterations);
  });

  it('validates public human replay parser against full private Showdown logs without suffix leakage', async () => {
    const t1 = assertLegalTeam(validateTeamFile(join(ROOT, 'data/teams/curated/balance.txt')));
    const t2 = assertLegalTeam(validateTeamFile(join(ROOT, 'data/teams/curated/offense.txt')));

    const res = await runBattle({
      id: 'human-parser-ground-truth',
      format: 'gen9ou',
      seed: [91, 92, 93, 94],
      p1: { name: 'P1', team: t1, policy: positionalHeuristic.create(11) },
      p2: { name: 'P2', team: t2, policy: positionalHeuristic.create(22) },
    });

    const fullLog = res.log.join('\n');
    const extracted = extractReplyRows(fullLog, { battleHash: 'ground-truth-1', samples: 0 });
    expect(extracted.rows.length).toBeGreaterThan(0);

    // Prefix invariance: truncating/altering the final turn must NOT change earlier turn feature vectors x.
    const lines = res.log;
    const lastTurnIdx = lines.findLastIndex(l => l.startsWith('|turn|'));
    if (lastTurnIdx > 10) {
      const prefixLog = [...lines.slice(0, lastTurnIdx), '|win|P1'].join('\n');
      const prefixExtracted = extractReplyRows(prefixLog, { battleHash: 'ground-truth-1', samples: 0 });
      expect(prefixExtracted.rows.length).toBeGreaterThan(0);
      for (let i = 0; i < Math.min(prefixExtracted.rows.length - 2, extracted.rows.length - 2); i++) {
        expect(prefixExtracted.rows[i]!.x).toEqual(extracted.rows[i]!.x);
      }
    }
  });
});
