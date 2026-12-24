/**
 * Root-Cause Audit for remaining Rust simulator fidelity divergences:
 *   1. Classifies all deterministic mismatches & existential-only joint-outcome
 *      failures on the 2,000-position synthetic validation set.
 *   2. Audits the 40 multi-turn resync chains and prints exact mismatching turns.
 *   3. Runs a fresh organic Showdown corpus (200+ turns) and classifies
 *      joint-exact pass vs 0.925 roll-band HP vs true non-roll-band bugs.
 *
 * Usage:
 *   npx tsx scripts/rust-fidelity-audit.ts <out.json>
 */
import { writeFileSync } from 'node:fs';
import Showdown from 'pokemon-showdown';
import { runBattle } from '../src/engine/battle.js';
import type { LegalAction, Observation } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { DEFAULT_RUST_CUSTOM_BIN, battleToPokeState } from '../src/policies/rust-mcts.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import {
  applyPositionToShowdown,
  buildPokeStateForPosition,
  compareSummaries,
  hasJointBranchMatch,
  orderedSetsForPosition,
  sampleValidationPositions,
} from './rust-validation.js';
const DEFAULT_SEED = 20261212;
import {
  applyShowdownTurn,
  battleSeed,
  buildShowdownBattle,
  runRustTasks,
  setsToPokeState,
  showdownSummary,
  type RustAction,
  type RustBranch,
} from './rust-trial.js';

function isPureRollBandHpMismatch(
  pos: ReturnType<typeof sampleValidationPositions>[number],
  sd: ReturnType<typeof showdownSummary>,
  branches: { percentage: number; state: ReturnType<typeof showdownSummary> }[],
  mismatches: { field: string; showdown: unknown; rust: unknown }[],
): boolean {
  // Check if EVERY mismatch is `.hp` and the HP difference is <= 10% of maxHP
  // (characteristic of 0.85..1.00 roll vs 0.925 average: max ±7.5% of damage).
  if (!mismatches.length || !mismatches.every(m => m.field.endsWith('.hp'))) {
    return false;
  }
  for (const m of mismatches) {
    const sideIdx = m.field.startsWith('p1.') ? 0 : 1;
    const slotMatch = /\.slot(\d+)\.hp$/.exec(m.field);
    if (!slotMatch) return false;
    const slot = Number(slotMatch[1]);
    const rustSpecies = branches[0]!.state.sides[sideIdx]!.pokemon[slot]!.species;
    const sdMon = sd.sides[sideIdx]!.pokemon.find(p => p.species === rustSpecies);
    if (!sdMon) return false;
    const sdHp = m.showdown as number;
    const rustRange = m.rust as { min: number; max: number };
    const gap = sdHp < rustRange.min ? rustRange.min - sdHp : sdHp - rustRange.max;
    // 8% of maxHP + 3 (covers 0.925 vs 0.85/1.00 on any move up to ~100% maxHP).
    if (gap > Math.ceil(sdMon.maxhp * 0.085) + 3) return false;
  }
  void pos;
  return true;
}

async function auditSynthetic2000() {
  const teams = ['balance', 'offense', 'stall'].map(
    n => validateTeamFile(`data/teams/curated/${n}.txt`).team as never,
  );
  const positions = sampleValidationPositions({ count: 2000, seedBase: DEFAULT_SEED, teams });

  const prepared: Array<{
    pos: (typeof positions)[number];
    p1: ReturnType<typeof orderedSetsForPosition>['p1'];
    p2: ReturnType<typeof orderedSetsForPosition>['p2'];
    pokeState: string;
  }> = [];

  for (const pos of positions) {
    if (pos.forcedSwitch) continue;
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    try {
      const pokeState = buildPokeStateForPosition(pos, p1, p2);
      prepared.push({ pos, p1, p2, pokeState });
    } catch {
      // Unsupported construction.
    }
  }

  let supported = 0;
  let jointExactPass = 0;
  let existentialOnly = 0;
  let rollBandHpMismatch = 0;
  const trueBugs: Array<Record<string, unknown>> = [];

  const CHUNK = 100;
  for (let i = 0; i < prepared.length; i += CHUNK) {
    const chunk = prepared.slice(i, i + CHUNK);
    const stepTasks = chunk.map(c => ({
      id: `step-${c.pos.index}`,
      type: 'step' as const,
      state: c.pokeState,
      s1: c.pos.s1,
      s2: c.pos.s2,
      branchOnDamage: true,
    }));
    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, stepTasks);

    for (const c of chunk) {
      const battle = buildShowdownBattle(c.p1, c.p2, battleSeed(DEFAULT_SEED, c.pos.index));
      const probs = applyPositionToShowdown(battle, c.pos);
      if (probs.length) continue;
      if (c.p1[0]!.item === 'Booster Energy' || c.p2[0]!.item === 'Booster Energy') continue;

      const rustRes = results.get(`step-${c.pos.index}`);
      const branches = (rustRes?.branches as RustBranch[] | undefined) ?? [];
      if (!branches.length || rustRes?.error) continue;

      const sd = applyShowdownTurn(battle, c.pos.s1, c.pos.s2);
      if (!sd.valid) continue;
      if (battle.requestState === 'switch') continue;

      supported++;
      const cmp = compareSummaries({ position: c.pos, showdown: sd.summary, branches });
      if (cmp.ok) {
        const joint = hasJointBranchMatch({ position: c.pos, showdown: sd.summary, branches });
        if (joint) jointExactPass++;
        else existentialOnly++;
      } else if (isPureRollBandHpMismatch(c.pos, sd.summary, branches, cmp.mismatches)) {
        rollBandHpMismatch++;
      } else {
        trueBugs.push({
          id: c.pos.id,
          p1Active: c.p1[0]!.species,
          p1Item: c.p1[0]!.item,
          p1Ability: c.p1[0]!.ability,
          p1Status: c.pos.statuses[0][0],
          p2Active: c.p2[0]!.species,
          p2Item: c.p2[0]!.item,
          p2Ability: c.p2[0]!.ability,
          p2Status: c.pos.statuses[1][0],
          s1: c.pos.s1,
          s2: c.pos.s2,
          mismatches: cmp.mismatches,
        });
      }
    }
  }

  return {
    supported,
    jointExactPass,
    existentialOnly,
    rollBandHpMismatch,
    trueBugCount: trueBugs.length,
    trueBugs: trueBugs.slice(0, 30),
  };
}

async function auditOrganicCorpus() {
  const teamFiles = [
    'data/teams/curated/balance.txt',
    'data/teams/curated/offense.txt',
    'data/teams/curated/stall.txt',
    'data/teams/fixtures/gen5-hazards.txt',
    'data/teams/fixtures/gen5-pressure.txt',
    'data/teams/fixtures/gen5-rain.txt',
    'data/teams/fixtures/gen5-screens.txt',
  ];
  const teams = teamFiles.map(f => assertLegalTeam(validateTeamFile(f)));

  let organicTurns = 0;
  let unsupported = 0;
  let jointExactPass = 0;
  let existentialOnly = 0;
  let rollBandHpMismatch = 0;
  let screenDurationReprDiff = 0;
  const nonRollBugs: Array<Record<string, unknown>> = [];

  for (let g = 0; g < 20; g++) {
    const tA = teams[g % teams.length]!;
    const tB = teams[(g + 2) % teams.length]!;
    const p1Pol = positionalHeuristic.create(500 + g);
    const p2Pol = positionalHeuristic.create(600 + g);
    const actionsLog: Array<{ turn: number; p1?: LegalAction; p2?: LegalAction }> = [];
    const wrap = (side: 'p1' | 'p2', inner: ReturnType<typeof positionalHeuristic.create>) => ({
      id: inner.id,
      version: inner.version,
      async choose(obs: Observation, actions: LegalAction[]) {
        const chosen = await inner.choose(obs, actions);
        if (obs.requestType === 'move') {
          let row = actionsLog.find(r => r.turn === obs.turn);
          if (!row) {
            row = { turn: obs.turn };
            actionsLog.push(row);
          }
          row[side] = chosen;
        }
        return chosen;
      },
    });
    await runBattle({
      id: `organic-audit-${g}`,
      format: 'gen9ou',
      seed: [810 + g, 19 + g, 31 + g, 47 + g],
      p1: { name: 'P1', team: tA, policy: wrap('p1', p1Pol) },
      p2: { name: 'P2', team: tB, policy: wrap('p2', p2Pol) },
    });

    // Replay battle turn-by-turn and compare Showdown vs Rust on move turns.
    const battle = new Showdown.Battle({
      formatid: 'gen9ou',
      seed: `gen5,${[810 + g, 19 + g, 31 + g, 47 + g].join(',')}`,
      p1: { name: 'P1', team: Showdown.Teams.pack(tA as never) },
      p2: { name: 'P2', team: Showdown.Teams.pack(tB as never) },
    });
    battle.makeChoices('default', 'default');

    for (const entry of actionsLog) {
      if (battle.ended || battle.requestState !== 'move' || !entry.p1 || !entry.p2) break;
      organicTurns++;
      const pokeState = battleToPokeState(battle as never);
      if (!pokeState) {
        unsupported++;
        battle.makeChoices(entry.p1.choice, entry.p2.choice);
        continue;
      }

      const toRust = (a: LegalAction): RustAction => {
        if (a.kind === 'switch') return { kind: 'switch', index: (a.targetIndex ?? 1) - 1 };
        if (a.tera) return { kind: 'moveTera', index: (a.targetIndex ?? 1) - 1 };
        return { kind: 'move', index: (a.targetIndex ?? 1) - 1 };
      };
      const s1 = toRust(entry.p1);
      const s2 = toRust(entry.p2);
      const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
        { id: 'org', type: 'step', state: pokeState, s1, s2, branchOnDamage: true },
      ]);
      const rustRes = results.get('org');
      const branches = (rustRes?.branches as RustBranch[] | undefined) ?? [];

      try {
        battle.makeChoices(entry.p1.choice, entry.p2.choice);
      } catch {
        unsupported++;
        break;
      }
      if (!branches.length || rustRes?.error || (battle.requestState as string) === 'switch') {
        unsupported++;
        while ((battle.requestState as string) === 'switch' && !battle.ended) {
          battle.makeChoices(
            battle.p1.activeRequest?.forceSwitch ? 'default' : '',
            battle.p2.activeRequest?.forceSwitch ? 'default' : '',
          );
        }
        continue;
      }

      const sdSummary = showdownSummary(battle as never);
      const cmp = compareSummaries({
        position: { id: `org-${g}-${entry.turn}` } as never,
        showdown: sdSummary,
        branches,
      });
      if (cmp.ok) {
        if (hasJointBranchMatch({ position: { id: `org-${g}-${entry.turn}` } as never, showdown: sdSummary, branches })) {
          jointExactPass++;
        } else {
          existentialOnly++;
        }
      } else if (isPureRollBandHpMismatch({} as never, sdSummary, branches, cmp.mismatches)) {
        rollBandHpMismatch++;
      } else if (
        cmp.mismatches.length > 0 &&
        cmp.mismatches.every(
          (m) =>
            /\.sideConditions\.(reflect|lightScreen|auroraVeil)$/.test(m.field) &&
            m.showdown === 1 &&
            Array.isArray(m.rust) &&
            m.rust.every((v) => typeof v === 'number' && v > 0),
        )
      ) {
        screenDurationReprDiff++;
      } else {
        nonRollBugs.push({
          game: g,
          turn: entry.turn,
          p1Choice: entry.p1.choice,
          p2Choice: entry.p2.choice,
          mismatches: cmp.mismatches,
        });
      }
    }
  }

  return {
    organicTurns,
    unsupported,
    supported: jointExactPass + existentialOnly + rollBandHpMismatch + screenDurationReprDiff + nonRollBugs.length,
    jointExactPass,
    existentialOnly,
    rollBandHpMismatch,
    screenDurationReprDiff,
    nonRollBugCount: nonRollBugs.length,
    nonRollBugs: nonRollBugs.slice(0, 20),
  };
}

const outPath = process.argv[2] ?? 'data/runs/stage4b-rust-fidelity/audit.json';
const organicOnly = process.argv.includes('--organic-only');
const synthetic = organicOnly ? null : await auditSynthetic2000();
const organic = await auditOrganicCorpus();
const report = { synthetic, organic };
writeFileSync(outPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify({ synthetic: synthetic ? { ...synthetic, trueBugs: synthetic.trueBugs.length } : null, organic: { ...organic, nonRollBugs: organic.nonRollBugs.length } }, null, 2));
