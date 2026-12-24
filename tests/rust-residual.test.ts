import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import Showdown from 'pokemon-showdown';
import {
  applyPositionToShowdown,
  buildPokeStateForPosition,
  forcedFaintReplacementBranches,
  orderedSetsForPosition,
  sampleValidationPositions,
  type ValidationPosition,
} from '../scripts/rust-validation.js';
import {
  applyShowdownTurn,
  battleSeed,
  buildShowdownBattle,
  runRustTasks,
  showdownChoiceFor,
  showdownSummary,
  type PokeSummary,
  type RustBranch,
  type TrialSet,
} from '../scripts/rust-trial.js';

const ROOT = join(import.meta.dirname, '..');
const BIN = join(ROOT, 'rust/target/release/pokeshow-rust-trial');
const SPIKES_BIN = join(ROOT, 'rust/target/spikes-patch/target/release/pokeshow-rust-trial');
const RUST_BIN = existsSync(BIN) ? BIN : existsSync(SPIKES_BIN) ? SPIKES_BIN : null;

function curatedTeams(): TrialSet[][] {
  return ['balance', 'offense', 'stall'].map((name) => {
    const team = Showdown.Teams.import(readFileSync(join(ROOT, `data/teams/curated/${name}.txt`), 'utf8'));
    if (!team || team.length !== 6) throw new Error(`curated team ${name} failed to load`);
    return team as TrialSet[];
  });
}

/** Pinned largest-HP fixture: m8b-20261212-839 (126 HP outside the old envelope). */
function position839(): { pos: ValidationPosition; p1: TrialSet[]; p2: TrialSet[] } {
  const teams = curatedTeams();
  const pos = sampleValidationPositions({ count: 840, seedBase: 20261212, teams }).at(-1)!;
  expect(pos.id).toBe('m8b-20261212-839');
  const { p1, p2 } = orderedSetsForPosition(pos, teams);
  return { pos, p1, p2 };
}

function blankSide(hp0: number, activeHp: number) {
  return {
    activeIndex: 0,
    forceSwitch: false,
    pokemon: Array.from({ length: 6 }, (_, i) => ({
      species: i === 0 ? 'CORVIKNIGHT' : 'DONDOZO',
      hp: i === 0 ? hp0 : 100,
      maxhp: 100,
      status: 'NONE',
      item: 'NONE',
      ability: 'NONE',
      terastallized: false,
      teraType: 'NORMAL',
      types: ['NORMAL', 'TYPELESS'],
      moves: ['NONE', 'NONE', 'NONE', 'NONE'],
    })),
    sideConditions: { stealthrock: 0, spikes: 0, toxicspikes: 0, stickyweb: 0, reflect: 0, lightscreen: 0, auroraVeil: 0, tailwind: 0 },
    boosts: { atk: 0, def: 0, spa: 0, spd: 0, spe: 0, accuracy: 0, evasion: 0 },
  };
}

function branch(serialized: string, percentage: number, p2Hp0: number, p1ActiveHp = 100): RustBranch {
  const state: PokeSummary = {
    sides: [blankSide(p1ActiveHp, p1ActiveHp), blankSide(p2Hp0, p2Hp0)] as PokeSummary['sides'],
    winner: null,
  };
  return { percentage, score: 0, state, serialized };
}

describe('forced faint-branch selection (9B.2, position 839)', () => {
  it('keeps every distinct faint world instead of collapsing to the primary branch', () => {
    const hazardsRemain = branch('world-a', 50, 0);
    const defogFirst = branch('world-b', 50, 0);
    const duplicateA = branch('world-a', 25, 0);
    const noFaint = branch('world-c', 50, 40);
    const selected = forcedFaintReplacementBranches([hazardsRemain, defogFirst, duplicateA, noFaint], 1);
    expect(selected.map(b => b.serialized)).toEqual(['world-a', 'world-b']);
  });

  it('pinned Showdown fixture: speed-tie Defog clears hazards before the KO', () => {
    const { pos, p1, p2 } = position839();
    const battle = buildShowdownBattle(p1, p2, battleSeed(20261212, pos.index * 7 + 1));
    expect(applyPositionToShowdown(battle, pos)).toEqual([]);
    const turn = applyShowdownTurn(battle, pos.s1, pos.s2);
    expect(turn.valid).toBe(true);
    expect(battle.requestState).toBe('switch');
    expect(battle.choose('p2', showdownChoiceFor({ kind: 'switch', index: pos.forcedTarget! }))).toBe(true);
    const summary = showdownSummary(battle);
    const dondozo = summary.sides[1]!.pokemon.find(m => m.species === 'DONDOZO')!;
    expect(dondozo.hp).toBe(238);
    expect(summary.sides[1]!.sideConditions.spikes).toBe(0);
    expect(summary.sides[1]!.sideConditions.toxicspikes).toBe(0);
    expect(summary.sides[1]!.sideConditions.stickyweb).toBe(0);
    expect(summary.sides[0]!.boosts.evasion).toBe(-1);
  });

  it('rust branch union contains the Showdown HP for the forced replacement', { timeout: 120_000 }, async () => {
    if (!RUST_BIN) return; // measurement binary absent: unit + Showdown fixtures above still pin the bug
    const { pos, p1, p2 } = position839();
    const state = buildPokeStateForPosition(pos, p1, p2);
    const { results } = await runRustTasks(RUST_BIN, [
      { id: 'step', type: 'step', state, s1: pos.s1, s2: pos.s2, branchOnDamage: true },
    ] as never);
    const branches = (results.get('step')?.branches ?? []) as RustBranch[];
    const faint = forcedFaintReplacementBranches(branches, pos.forcedSide!);
    // Speed tie between identical Corviknights: poke-engine branches both orders.
    expect(faint.length).toBe(2);
    expect(faint.map(b => b.percentage)).toEqual([50, 50]);
    const repl = await runRustTasks(RUST_BIN, faint.map((b, i) => ({
      id: `repl-${i}`,
      type: 'step',
      state: b.serialized,
      s1: { kind: 'none', index: -1 },
      s2: { kind: 'switch', index: pos.forcedTarget! },
      branchOnDamage: true,
    })) as never);
    const hpValues = new Set<number>();
    for (const b of faint.keys()) {
      const rb = (repl.results.get(`repl-${b}`)?.branches ?? []) as RustBranch[];
      for (const branchResult of rb) hpValues.add(branchResult.state.sides[1]!.pokemon[1]!.hp);
    }
    // Showdown seeded tie-break picks Defog-first (clean field, Dondozo 238);
    // the union must contain it instead of only the hazards-remain world (112 patched).
    expect(hpValues.has(238)).toBe(true);
    expect(hpValues.size).toBeGreaterThan(1);
  });
});
