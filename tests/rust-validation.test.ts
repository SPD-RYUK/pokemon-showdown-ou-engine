import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import Showdown from 'pokemon-showdown';
import {
  applyPositionToShowdown,
  buildPokeStateForPosition,
  compareExpectations,
  compareSummaries,
  orderedSetsForPosition,
  runRustValidation,
  sampleValidationPositions,
  summarizeValidation,
  type PositionOutcome,
  type ValidationPosition,
} from '../scripts/rust-validation.js';
import {
  buildShowdownBattle,
  type PokeSummary,
  type TrialSet,
} from '../scripts/rust-trial.js';

const { Teams } = Showdown;

const ROOT = join(import.meta.dirname, '..');
const BIN = join(ROOT, 'rust/target/release/pokeshow-rust-trial');

function importTeam(text: string): TrialSet[] {
  const team = Teams.import(text);
  if (!team) throw new Error('fixture team failed to parse');
  return team as TrialSet[];
}

const TEAM_A = `
Garchomp @ Leftovers
Ability: Rough Skin
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Stealth Rock
- Swords Dance

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Moonblast
- Knock Off
- Moonlight
- Calm Mind

Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Surf
- Recover
- Haze
- Toxic Spikes

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect

Dragapult @ Leftovers
Ability: Infiltrator
Tera Type: Fairy
EVs: 252 HP / 4 SpA / 252 Spe
Timid Nature
- Dragon Darts
- Shadow Ball
- Will-O-Wisp
- U-turn
`;

const TEAM_B = `
Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 244 HP / 252 Def / 12 SpD
Impish Nature
- Earthquake
- Toxic
- Stealth Rock
- Protect

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Moonblast
- Knock Off
- Moonlight
- Calm Mind

Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Surf
- Recover
- Haze
- Toxic Spikes

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect

Dragapult @ Leftovers
Ability: Infiltrator
Tera Type: Fairy
EVs: 252 HP / 4 SpA / 252 Spe
Timid Nature
- Dragon Darts
- Shadow Ball
- Will-O-Wisp
- U-turn
`;

function pool(): TrialSet[][] {
  return [importTeam(TEAM_A), importTeam(TEAM_B)];
}

function blankPokeSide(): PokeSummary['sides'][number] {
  return {
    activeIndex: 0,
    forceSwitch: false,
    pokemon: Array.from({ length: 6 }, () => ({
      species: 'GLISCOR',
      hp: 100,
      maxhp: 100,
      status: 'NONE',
      item: 'NONE',
      ability: 'NONE',
      terastallized: false,
      teraType: 'NORMAL',
      types: ['GROUND', 'FLYING'],
      moves: ['NONE', 'NONE', 'NONE', 'NONE'],
    })),
    sideConditions: {
      stealthrock: 0, spikes: 0, toxicspikes: 0, stickyweb: 0,
      reflect: 0, lightscreen: 0, auroraVeil: 0, tailwind: 0,
    },
    boosts: { atk: 0, def: 0, spa: 0, spd: 0, spe: 0, accuracy: 0, evasion: 0 },
  };
}

function blankSummary(): PokeSummary {
  return { sides: [blankPokeSide(), blankPokeSide()], winner: null };
}

function manualPosition(): ValidationPosition {
  const zeroBoosts = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0, accuracy: 0, evasion: 0 };
  return {
    index: 0,
    id: 'test-0',
    seed: 42,
    phase: 'mid',
    p1Team: 0,
    p2Team: 1,
    p1Order: [0, 1, 2, 3, 4, 5],
    p2Order: [0, 1, 2, 3, 4, 5],
    hpFractions: [
      [1, 0.5, 0, 0.8, 1, 0.25],
      [0.4, 1, 0.7, 0, 0.9, 1],
    ],
    statuses: [
      ['PARALYZE', 'BURN', null, 'PARALYZE', null, null],
      [null, 'PARALYZE', null, null, null, null],
    ],
    hazards: [
      { stealthrock: 1, spikes: 2, toxicspikes: 0, stickyweb: 0 },
      { stealthrock: 0, spikes: 0, toxicspikes: 1, stickyweb: 1 },
    ],
    boosts: [
      { ...zeroBoosts, atk: 2, spe: -1 },
      { ...zeroBoosts, def: -2 },
    ],
    preTera: [0, null],
    itemless: [[1], []],
    s1: { kind: 'move', index: 0 },
    s2: { kind: 'move', index: 1 },
    forcedSwitch: false,
    forcedSide: null,
    forcedTarget: null,
    features: ['status', 'hazards', 'boosts', 'preTera'],
  };
}

describe('rust-validation sampling', () => {
  it('is deterministic for a fixed seed and differs for another seed', () => {
    const a = sampleValidationPositions({ count: 120, seedBase: 7, teams: pool() });
    const b = sampleValidationPositions({ count: 120, seedBase: 7, teams: pool() });
    const c = sampleValidationPositions({ count: 120, seedBase: 8, teams: pool() });
    expect(b).toEqual(a);
    expect(c).not.toEqual(a);
  });

  it('stratifies phases and mechanics across a large sample', () => {
    const positions = sampleValidationPositions({ count: 3000, seedBase: 99, teams: pool() });
    const phases = { early: 0, mid: 0, end: 0 } as Record<string, number>;
    let withStatus = 0;
    let withHazards = 0;
    let withBoosts = 0;
    let withTera = 0;
    let withItemless = 0;
    let withSwitchAction = 0;
    let forced = 0;
    for (const pos of positions) {
      phases[pos.phase] = (phases[pos.phase] ?? 0) + 1;
      if (pos.features.includes('status')) withStatus++;
      if (pos.features.includes('hazards')) withHazards++;
      if (pos.features.includes('boosts')) withBoosts++;
      if (pos.features.includes('preTera') || pos.features.includes('teraAction')) withTera++;
      if (pos.features.includes('itemless')) withItemless++;
      if (pos.features.includes('switchAction')) withSwitchAction++;
      if (pos.forcedSwitch) forced++;
    }
    expect(phases.early).toBeGreaterThanOrEqual(900);
    expect(phases.mid).toBeGreaterThanOrEqual(900);
    expect(phases.end).toBeGreaterThanOrEqual(900);
    expect(withStatus / positions.length).toBeGreaterThan(0.3);
    expect(withHazards / positions.length).toBeGreaterThan(0.3);
    expect(withBoosts / positions.length).toBeGreaterThan(0.3);
    expect(withTera / positions.length).toBeGreaterThan(0.05);
    expect(withItemless / positions.length).toBeGreaterThan(0.05);
    expect(withSwitchAction / positions.length).toBeGreaterThan(0.1);
    expect(forced).toBeGreaterThan(100);
  });

  it('produces internally valid positions', () => {
    const teams = pool();
    const positions = sampleValidationPositions({ count: 600, seedBase: 1234, teams });
    for (const pos of positions) {
      for (const sideIdx of [0, 1] as const) {
        const fractions = pos.hpFractions[sideIdx];
        const alive = fractions.filter(f => f > 0).length;
        expect(alive, `${pos.id} side${sideIdx} alive`).toBeGreaterThanOrEqual(1);
        if (!pos.forcedSwitch) expect(fractions[0]).toBeGreaterThan(0);
        for (const frac of fractions) expect(frac).toBeGreaterThanOrEqual(0), expect(frac).toBeLessThanOrEqual(1);
        const hazards = pos.hazards[sideIdx];
        expect(hazards.stealthrock).toBeLessThanOrEqual(1);
        expect(hazards.spikes).toBeLessThanOrEqual(3);
        expect(hazards.toxicspikes).toBeLessThanOrEqual(2);
        expect(hazards.stickyweb).toBeLessThanOrEqual(1);
        for (const value of Object.values(pos.boosts[sideIdx])) {
          expect(value).toBeGreaterThanOrEqual(-6);
          expect(value).toBeLessThanOrEqual(6);
        }
        pos.statuses[sideIdx].forEach((status, slot) => {
          if (status !== null) expect(fractions[slot]).toBeGreaterThan(0);
        });
      }
      const fainted = [...pos.hpFractions[0], ...pos.hpFractions[1]].filter(f => f === 0).length;
      if (pos.phase === 'early' && !pos.forcedSwitch) expect(fainted).toBeLessThanOrEqual(1);
      if (pos.phase === 'mid' && !pos.forcedSwitch) expect(fainted).toBeGreaterThanOrEqual(1);
      if (pos.phase === 'end' && !pos.forcedSwitch) expect(fainted).toBeGreaterThanOrEqual(3);
    }
  });
});

describe('rust-validation poke state building', () => {
  it('encodes hp, status, hazards, boosts, tera and itemless into the poke string', () => {
    const teams = pool();
    const pos = manualPosition();
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    const state = buildPokeStateForPosition(pos, p1, p2);
    const sides = state.split('/');
    expect(sides).toHaveLength(6);
    const p1Fields = sides[0]!.split('=');
    const p2Fields = sides[1]!.split('=');
    const mon = (fields: string[], slot: number): string[] => fields[slot]!.split(',');
    // p1 slot0: terastallized (field 27), paralyzed status (field 18), full hp fraction 1.
    expect(mon(p1Fields, 0)[27]).toBe('true');
    expect(mon(p1Fields, 0)[18]).toBe('PARALYZE');
    expect(mon(p1Fields, 0)![6]).toBe(mon(p1Fields, 0)![7]);
    // p1 slot1: itemless, burned, half hp.
    expect(mon(p1Fields, 1)[18]).toBe('BURN');
    expect(mon(p1Fields, 1)[10]).toBe('NONE');
    expect(Number(mon(p1Fields, 1)[6])).toBe(Math.round(0.5 * Number(mon(p1Fields, 1)[7])));
    // p1 slot3 paralyzed.
    expect(mon(p1Fields, 3)[18]).toBe('PARALYZE');
    // p2 slot1 paralyzed.
    expect(mon(p2Fields, 1)[18]).toBe('PARALYZE');
    // Hazards: side-condition field 7, order aurora,crafty,healing,lscreen,lucky,lunar,mat,mist,
    // protect,quickguard,reflect,safeguard,spikes,stealthrock,stickyweb,tailwind,toxiccount,toxicspikes,wideguard
    const p1Hazards = p1Fields[7]!.split(';').map(Number);
    expect(p1Hazards[12]).toBe(2); // spikes
    expect(p1Hazards[13]).toBe(1); // stealth rock
    const p2Hazards = p2Fields[7]!.split(';').map(Number);
    expect(p2Hazards[14]).toBe(1); // sticky web
    expect(p2Hazards[17]).toBe(1); // toxic spikes
    // Boosts: side fields 11..17 atk,def,spa,spd,spe,acc,eva.
    expect(p1Fields[11]).toBe('2');
    expect(p1Fields[15]).toBe('-1');
    expect(p2Fields[12]).toBe('-2');
  });

  it('applies the descriptor to a real Showdown battle and verifies it', () => {
    const teams = pool();
    const pos = manualPosition();
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    const battle = buildShowdownBattle(p1, p2, [1, 2, 3, 4]);
    const problems = applyPositionToShowdown(battle, pos);
    expect(problems).toEqual([]);
  });
});

describe('rust-validation summary comparison', () => {
  it('passes when the Showdown outcome lies inside the Rust branch envelope', () => {
    const pos = manualPosition();
    const sd = blankSummary();
    sd.sides[0]!.pokemon[0]!.hp = 80;
    const branchA = blankSummary();
    branchA.sides[0]!.pokemon[0]!.hp = 70;
    const branchB = blankSummary();
    branchB.sides[0]!.pokemon[0]!.hp = 90;
    const result = compareSummaries({
      position: pos,
      showdown: sd,
      branches: [
        { percentage: 60, state: branchA },
        { percentage: 40, state: branchB },
      ],
    });
    expect(result.ok).toBe(true);
    expect(result.mismatches).toEqual([]);
  });

  it('flags deterministic mismatches outside every branch', () => {
    const pos = manualPosition();
    const sd = blankSummary();
    sd.sides[0]!.pokemon[0]!.species = 'GLISCOR';
    sd.sides[0]!.pokemon[0]!.hp = 10; // below every branch
    sd.sides[1]!.sideConditions.stealthrock = 1; // no branch has it
    const branch = blankSummary();
    branch.sides[0]!.pokemon[0]!.species = 'GARCHOMP';
    branch.sides[0]!.pokemon[0]!.hp = 90;
    const result = compareSummaries({
      position: pos,
      showdown: sd,
      branches: [{ percentage: 100, state: branch }],
    });
    expect(result.ok).toBe(false);
    const fields = result.mismatches.map(m => m.field);
    expect(fields).toContain('p1.speciesSet');
    expect(fields).toContain('p2.sideConditions.stealthrock');
  });

  it('aligns slots by species because Showdown reorders pokemon after switches', () => {
    const pos = manualPosition();
    const sd = blankSummary();
    // SD reorders: branch slot0 mon (hp 90) sits at SD slot1, slot1 mon at slot0.
    sd.sides[0]!.pokemon[0] = { ...sd.sides[0]!.pokemon[0]!, species: 'CORVIKNIGHT', hp: 50 };
    sd.sides[0]!.pokemon[1] = { ...sd.sides[0]!.pokemon[1]!, species: 'GLISCOR', hp: 88 };
    const branch = blankSummary();
    branch.sides[0]!.pokemon[0] = { ...branch.sides[0]!.pokemon[0]!, species: 'GLISCOR', hp: 90 };
    branch.sides[0]!.pokemon[1] = { ...branch.sides[0]!.pokemon[1]!, species: 'CORVIKNIGHT', hp: 50 };
    const result = compareSummaries({
      position: pos,
      showdown: sd,
      branches: [{ percentage: 100, state: branch }],
    });
    expect(result.mismatches.map(m => m.field)).not.toContain('p1.slot0.hp');
    expect(result.mismatches.map(m => m.field)).not.toContain('p1.slot1.hp');
  });

  it('ignores the fainted status marker and boosts of a fainted active', () => {
    const pos = manualPosition();
    const sd = blankSummary();
    sd.sides[0]!.pokemon[0]!.hp = 0;
    sd.sides[0]!.pokemon[0]!.status = 'FNT';
    const branch = blankSummary();
    branch.sides[0]!.pokemon[0]!.hp = 0;
    branch.sides[0]!.pokemon[0]!.status = 'NONE';
    branch.sides[0]!.boosts.atk = 2;
    const result = compareSummaries({
      position: pos,
      showdown: sd,
      branches: [{ percentage: 100, state: branch }],
    });
    expect(result.mismatches.map(m => m.field)).not.toContain('p1.slot0.status');
    expect(result.mismatches.map(m => m.field)).not.toContain('p1.boosts.atk');
  });
});

describe('rust-validation expectations and aggregation', () => {
  it('compares matched expectations with a standard-error tolerance', () => {
    const tight = compareExpectations(100, [100, 101, 99, 100, 100], 2);
    expect(tight.pass).toBe(true);
    expect(tight.mean).toBeCloseTo(100, 6);
    const off = compareExpectations(100, [160, 165, 155, 160, 162], 2);
    expect(off.pass).toBe(false);
    expect(off.diff).toBeGreaterThan(off.tolerance);
    expect(off.se).toBeGreaterThan(0);
  });

  it('quantifies coverage and fails closed on deterministic mismatches', () => {
    const positions = sampleValidationPositions({ count: 90, seedBase: 5, teams: pool() });
    const outcomes: PositionOutcome[] = positions.map((pos, i) => ({
      id: pos.id,
      phase: pos.phase,
      status: i % 10 === 0 ? 'mismatch' : i % 7 === 0 ? 'unsupported' : 'pass',
      features: pos.features,
      mismatchFields: i % 10 === 0 ? ['p1.slot0.hp'] : [],
      ...(i % 7 === 0 && i % 10 !== 0 ? { unsupportedReason: 'poke-echo' } : {}),
    }));
    const summary = summarizeValidation(positions, outcomes);
    expect(summary.total).toBe(90);
    expect(summary.pass + summary.mismatch + summary.unsupported).toBe(90);
    expect(summary.byPhase.early + summary.byPhase.mid + summary.byPhase.end).toBe(90);
    expect(summary.mismatchFields['p1.slot0.hp']).toBeGreaterThan(0);
    expect(summary.failClosed).toBe(true);
    expect(summary.productionRouting).toBe('none');
  });
});

describe('rust-validation integration (quick, real engines)', () => {
  it('runs sampled positions on both engines with stochastic and multi-turn probes', { timeout: 420_000 }, async () => {
    if (!existsSync(BIN)) {
      execFileSync('cargo', ['build', '--release', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], {
        stdio: 'inherit',
      });
    }
    const report = await runRustValidation({
      binaryPath: BIN,
      positions: 48,
      seedBase: 20261212,
      stochasticSubset: 6,
      stochasticRepeats: 6,
      multiTurnChains: 4,
      multiTurnTurns: 3,
      fullBattles: 2,
    });
    expect(report.meta.positions).toBe(48);
    const cov = report.coverage as {
      total: number; pass: number; mismatch: number; unsupported: number; failClosed: boolean;
    };
    expect(cov.total).toBe(48);
    expect(cov.pass + cov.mismatch + cov.unsupported).toBe(48);
    const stoch = report.stochastic as { subset: number; results: unknown[] };
    expect(stoch.subset).toBe(6);
    expect(stoch.results).toHaveLength(6);
    const multi = report.multiTurn as { chains: number; turnsCompared: number };
    expect(multi.chains).toBe(4);
    expect(multi.turnsCompared).toBeGreaterThan(0);
    const full = report.fullBattle as { battles: unknown[]; showdown: { turns: number } };
    expect(full.battles).toHaveLength(2);
    expect(full.showdown.turns).toBeGreaterThan(0);
    expect(typeof cov.failClosed).toBe('boolean');
    const verdict = report.verdict as { productionRouting: string; promotion: string };
    expect(verdict.promotion).toBe('refused');
    expect(verdict.productionRouting).toBe('none');
  });

  it('report meta records the pinned engines', () => {
    const toml = readFileSync(join(ROOT, 'rust/Cargo.toml'), 'utf8');
    expect(toml).toContain('0.0.48');
  });
});
