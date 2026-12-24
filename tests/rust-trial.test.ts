import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import Showdown from 'pokemon-showdown';
import {
  UnsupportedPositionError,
  runTrial,
  scoreSummary,
  setsToPokeState,
  showdownChoiceFor,
  type BenchmarkSummary,
  type PokeSummary,
  type RustAction,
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

const TEAM_B = TEAM_A.replace('Garchomp', 'Gliscor');

function mon(summary: PokeSummary['sides'][number]['pokemon'][number] | undefined) {
  if (!summary) throw new Error('missing pokemon summary');
  return summary;
}

function blankSummary(): PokeSummary {
  const side = (): PokeSummary['sides'][number] => ({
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
  });
  return { sides: [side(), side()], winner: null };
}

describe('rust-trial converter', () => {
  it('produces a two-sided state string with uppercase poke names', () => {
    const state = setsToPokeState(importTeam(TEAM_A), importTeam(TEAM_B));
    const [sideOne, sideTwo, weather, terrain, trickRoom, preview] = state.split('/');
    expect(sideOne).toContain('GARCHOMP,100,DRAGON,GROUND');
    expect(sideOne).toContain('EARTHQUAKE;false;');
    expect(sideTwo).toContain('GLISCOR,100,GROUND,FLYING');
    expect(weather).toBe('NONE;-1');
    expect(terrain).toBe('NONE;0');
    expect(trickRoom).toBe('false;0');
    expect(preview).toBe('false');
    expect(sideOne.split('=').length).toBeGreaterThanOrEqual(29);
  });

  it('routes Hidden Power sets to the Showdown fallback (encoding restriction)', () => {
    const team = importTeam(TEAM_A);
    team[0]!.moves = ['Hidden Power Fire', 'Earthquake', 'Dragon Claw', 'Swords Dance'];
    expect(() => setsToPokeState(team, importTeam(TEAM_B))).toThrow(UnsupportedPositionError);
  });

  it('maps wire actions to Showdown choice strings 1-based', () => {
    const move: RustAction = { kind: 'move', index: 1 };
    const tera: RustAction = { kind: 'moveTera', index: 0 };
    const sw: RustAction = { kind: 'switch', index: 3 };
    expect(showdownChoiceFor(move)).toBe('move 2');
    expect(showdownChoiceFor(tera)).toBe('move 1 terastallize');
    expect(showdownChoiceFor(sw)).toBe('switch 4');
    expect(showdownChoiceFor({ kind: 'none', index: -1 })).toBe('pass');
  });
});

describe('rust-trial scoreSummary mirrors scoreBattle constants', () => {
  it('computes hp, faint, status, hazard and boost terms', () => {
    const summary = blankSummary();
    // p1: one fainted, one burned; active +2 atk, -1 def. p2: stealth rock up.
    summary.sides[0]!.pokemon[1] = { ...mon(summary.sides[0]!.pokemon[1]), hp: 0 };
    summary.sides[0]!.pokemon[2] = { ...mon(summary.sides[0]!.pokemon[2]), status: 'BURN' };
    summary.sides[0]!.boosts.atk = 2;
    summary.sides[0]!.boosts.def = -1;
    summary.sides[1]!.sideConditions.stealthrock = 1;
    // selfHp = 5*100 + 0 = 500; oppHp = 600 -> -100
    // faint: 50*(0-1) = -50; status: 6*(0-1) = -6
    // hazard: opp hazard value 8 - self 0 = +8
    // boost: activeBoost self = 2 - 1 = 1 -> 3*(1-0) = +3
    expect(scoreSummary(summary)).toBeCloseTo(-100 - 50 - 6 + 8 + 3, 9);
  });

  it('adds the win bonus', () => {
    const summary = blankSummary();
    summary.winner = 'p1';
    expect(scoreSummary(summary)).toBe(5000);
  });
});

describe('rust-trial integration (quick)', () => {
  it('runs differential fixtures and a benchmark against the real binary', { timeout: 300_000 }, async () => {
    if (!existsSync(BIN)) {
      execFileSync('cargo', ['build', '--release', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], {
        stdio: 'inherit',
      });
    }
    const report = await runTrial({ binaryPath: BIN, quick: true, build: false });
    const byName = new Map(report.fixtures.map(f => [f.name, f]));
    for (const name of ['action-mapping', 'switch-order', 'forced-replacement', 'tera', 'hazards', 'item-loss', 'damage-range', 'stochastic-accuracy', 'stochastic-secondary', 'unsupported-routing']) {
      const fixture = byName.get(name);
      expect(fixture, `fixture ${name}`).toBeDefined();
      expect(['pass', 'mismatch', 'unsupported']).toContain(fixture!.status);
    }
    expect(report.mismatches).toBeDefined();
    const bench = report.benchmark as { showdown: BenchmarkSummary; rust: BenchmarkSummary };
    expect(bench.showdown.decisions).toBeGreaterThan(0);
    expect(bench.rust.decisions).toBeGreaterThan(0);
    expect(bench.rust.branches).toBeGreaterThan(0);
    expect(report.meta.pokeEngine).toBe('=0.0.48');
    expect(report.verdict.supportedMechanics).toBeDefined();
  });
});
