import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import Showdown from 'pokemon-showdown';
import {
  applyShowdownTurn,
  buildShowdownBattle,
  battleSeed,
  primaryBranch,
  runRustTasks,
  setsToPokeState,
  showdownSummary,
  type PokeSummary,
  type RustAction,
  type RustBranch,
  type TrialSet,
} from '../scripts/rust-trial.js';
import {
  applyPositionToShowdown,
  buildPokeStateForPosition,
  forcedAttackerPivotPending,
  orderedSetsForPosition,
  pendingSwitchAfterTurn,
  sampleValidationPositions,
  type ValidationPosition,
} from '../scripts/rust-validation.js';

const { Teams } = Showdown;
const ROOT = join(import.meta.dirname, '..');
const BIN = join(ROOT, 'rust/target/release/pokeshow-rust-trial');

function ensureBin(): void {
  if (!existsSync(BIN)) {
    execFileSync('cargo', ['build', '--release', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], {
      stdio: 'inherit',
    });
  }
}

function importTeam(text: string): TrialSet[] {
  const team = Teams.import(text);
  if (!team) throw new Error('fixture team failed to parse');
  return team as TrialSet[];
}

const move = (index: number): RustAction => ({ kind: 'move', index });
const sw = (index: number): RustAction => ({ kind: 'switch', index });
const none: RustAction = { kind: 'none', index: -1 };

const activeOf = (s: PokeSummary, side: number) => {
  const sd = s.sides[side]!;
  return sd.pokemon[sd.activeIndex]!;
};
const bySpecies = (s: PokeSummary, side: number, sp: string) =>
  s.sides[side]!.pokemon.find(p => p.species === sp)!;

async function pokeStep(
  state: string, s1: RustAction, s2: RustAction,
): Promise<{ branches: RustBranch[]; error?: string }> {
  const { results } = await runRustTasks(BIN, [{
    id: 'x', type: 'step', state, s1, s2, branchOnDamage: true,
  } as never]);
  const r = results.get('x');
  if (r?.error) return { branches: [], error: String(r.error) };
  return { branches: (r?.branches as RustBranch[] | undefined) ?? [] };
}
async function pokePrimary(state: string, s1: RustAction, s2: RustAction): Promise<RustBranch> {
  const { branches, error } = await pokeStep(state, s1, s2);
  if (error || !branches.length) throw new Error(`poke step failed: ${error ?? 'no branches'}`);
  return primaryBranch(branches);
}

function fillerBench(lead: TrialSet): TrialSet[] {
  const names = ['Corviknight', 'Garganacl', 'Clefable', 'Toxapex', 'Dragapult', 'Blissey'];
  const out = [lead];
  for (const name of names) {
    const mon = importTeam(`
${name} @ Leftovers
Ability: Pressure
Tera Type: Normal
EVs: 252 HP / 4 Def / 4 SpD
Serious Nature
- Protect
- Recover
- Strength
- Agility
`)[0]!;
    if (!out.some(x => x.species === mon.species)) out.push(mon);
    if (out.length === 6) break;
  }
  return out;
}

const CLEFABLE_LEAD = `
Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Protect
- Moonblast
- Moonlight
- Calm Mind
`;

// ---------------------------------------------------------------------------
// Native Showdown fixtures: hazards and Toxic Orb built by playing moves on
// both engines (no teleported internal state), so a divergence is engine
// mechanics, not construction.
// ---------------------------------------------------------------------------

describe('m9 native spikes differential', () => {
  it('1 layer agrees exactly; layers 2-3 pin the upstream poke-engine layers/8 formula vs Showdown [1/8,1/6,1/4]', async () => {
    ensureBin();
    const toxapex = importTeam(`
Toxapex @ Black Sludge
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
- Spikes
- Surf
- Recover
- Protect
`)[0]!;
    // Grounded victim with no item: switch-in hazard loss is the exact fraction.
    const garchomp = importTeam(`
Garchomp
Ability: Rough Skin
Tera Type: Fire
EVs: 252 HP / 4 Def / 252 Spe
Jolly Nature
- Protect
- Earthquake
- Dragon Claw
- Swords Dance
`)[0]!;
    const p1 = fillerBench(toxapex);
    const p2 = [importTeam(CLEFABLE_LEAD)[0]!, garchomp,
      ...fillerBench(importTeam(CLEFABLE_LEAD)[0]!).slice(1, 5)];
    const expectedSd = [1 / 8, 1 / 6, 1 / 4];
    for (const layers of [1, 2, 3]) {
      const battle = buildShowdownBattle(p1, p2, battleSeed(4242, layers));
      for (let i = 0; i < layers; i++) {
        expect(applyShowdownTurn(battle, move(0), move(0)).valid).toBe(true); // Spikes vs Protect
      }
      expect(applyShowdownTurn(battle, move(3), sw(1)).valid).toBe(true); // Protect vs switch in
      const sdG = bySpecies(showdownSummary(battle), 1, 'GARCHOMP');
      const sdLoss = sdG.maxhp - sdG.hp;

      let st = setsToPokeState(p1, p2);
      for (let i = 0; i < layers; i++) st = (await pokePrimary(st, move(0), move(0))).serialized;
      const pk = await pokePrimary(st, move(3), sw(1));
      const pkG = bySpecies(pk.state, 1, 'GARCHOMP');
      const pkLoss = pkG.maxhp - pkG.hp;

      expect(pk.state.sides[1]!.sideConditions.spikes, `L${layers} poke layers echoed`).toBe(layers);
      expect(showdownSummary(battle).sides[1]!.sideConditions.spikes, `L${layers} SD layers`).toBe(layers);
      expect(sdLoss, `L${layers} Showdown loss`).toBe(Math.floor(sdG.maxhp * expectedSd[layers - 1]!));
      // Upstream poke-engine 0.0.48: maxhp*layers/8 (genx/generate_instructions.rs).
      expect(pkLoss, `L${layers} poke loss`).toBe(Math.floor((pkG.maxhp * layers) / 8));
      if (layers === 1) expect(pkLoss).toBe(sdLoss);
    }
  }, 120_000);
});

describe('m9 native Toxic Orb differential', () => {
  const gliscor = () => importTeam(`
Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 244 HP / 252 Def / 12 SpD
Impish Nature
- Protect
- Earthquake
- Substitute
- Toxic
`)[0]!;
  const clefable = () => importTeam(CLEFABLE_LEAD)[0]!;

  it('active Poison Heal holder: orb poisons end of turn 1 on both, full HP unchanged', async () => {
    ensureBin();
    const p1 = fillerBench(gliscor());
    const p2 = fillerBench(clefable());
    const battle = buildShowdownBattle(p1, p2, battleSeed(777, 1));
    let st = setsToPokeState(p1, p2);
    for (let t = 0; t < 2; t++) {
      const sd = applyShowdownTurn(battle, move(0), move(0));
      const pk = await pokePrimary(st, move(0), move(0));
      st = pk.serialized;
      expect(activeOf(sd.summary, 0).status).toBe('TOXIC');
      expect(activeOf(pk.state, 0).status).toBe('TOXIC');
      expect(activeOf(sd.summary, 0).hp).toBe(activeOf(sd.summary, 0).maxhp);
      expect(activeOf(pk.state, 0).hp).toBe(activeOf(pk.state, 0).maxhp);
    }
  }, 120_000);

  it('damaged on the activation turn: Poison Heal heals exactly maxhp/8 next turn on both', async () => {
    ensureBin();
    const p1 = fillerBench(gliscor());
    const p2 = fillerBench(clefable());
    const battle = buildShowdownBattle(p1, p2, battleSeed(31337, 7));
    // T1 Earthquake vs Moonblast (damaged + orb activation), T2 Protect/Protect.
    const sd1 = applyShowdownTurn(battle, move(1), move(1));
    const t1 = await pokeStep(setsToPokeState(p1, p2), move(1), move(1));
    expect(t1.error).toBeUndefined();
    const sdHp1 = activeOf(sd1.summary, 0).hp;
    const envHp = t1.branches.map(b => activeOf(b.state, 0).hp);
    expect(sdHp1).toBeGreaterThanOrEqual(Math.min(...envHp));
    expect(sdHp1).toBeLessThanOrEqual(Math.max(...envHp));
    expect([...new Set(t1.branches.map(b => activeOf(b.state, 0).status))]).toEqual(['TOXIC']);
    expect(activeOf(sd1.summary, 0).status).toBe('TOXIC');

    const sd2 = applyShowdownTurn(battle, move(0), move(0));
    const pk2 = await pokePrimary(primaryBranch(t1.branches).serialized, move(0), move(0));
    const heal = Math.floor(activeOf(sd1.summary, 0).maxhp / 8);
    expect(activeOf(sd2.summary, 0).hp - sdHp1).toBe(heal);
    expect(activeOf(pk2.state, 0).hp - activeOf(primaryBranch(t1.branches).state, 0).hp).toBe(heal);
  }, 120_000);

  it('switch-in: orb activates at end of the switch turn on both engines', async () => {
    ensureBin();
    const corv = importTeam(`
Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Protect
- Brave Bird
- Roost
- Defog
`)[0]!;
    const p1 = [corv, gliscor(), ...fillerBench(gliscor()).slice(1, 5)];
    const p2 = fillerBench(clefable());
    const battle = buildShowdownBattle(p1, p2, battleSeed(777, 3));
    const sd = applyShowdownTurn(battle, sw(1), move(0));
    const pk = await pokePrimary(setsToPokeState(p1, p2), sw(1), move(0));
    expect(activeOf(sd.summary, 0).species).toBe('GLISCOR');
    expect(activeOf(pk.state, 0).species).toBe('GLISCOR');
    expect(activeOf(sd.summary, 0).status).toBe('TOXIC');
    expect(activeOf(pk.state, 0).status).toBe('TOXIC');
    expect(activeOf(sd.summary, 0).hp).toBe(activeOf(pk.state, 0).hp);
  }, 120_000);

  it('non-Poison-Heal holder: no damage on activation turn, then 1/16 escalating toxic damage on both', async () => {
    ensureBin();
    const machamp = importTeam(`
Machamp @ Toxic Orb
Ability: No Guard
Tera Type: Water
EVs: 252 HP / 252 Atk / 4 SpD
Adamant Nature
- Protect
- Dynamic Punch
- Knock Off
- Substitute
`)[0]!;
    const p1 = fillerBench(machamp);
    const p2 = fillerBench(clefable());
    const battle = buildShowdownBattle(p1, p2, battleSeed(777, 4));
    let st = setsToPokeState(p1, p2);
    const expectedLoss = [0, 24, 72]; // maxhp 384: 0, 1/16, 1/16+2/16 cumulative
    for (let t = 0; t < 3; t++) {
      const sd = applyShowdownTurn(battle, move(0), move(0));
      const pk = await pokePrimary(st, move(0), move(0));
      st = pk.serialized;
      expect(activeOf(sd.summary, 0).status).toBe('TOXIC');
      expect(activeOf(pk.state, 0).status).toBe('TOXIC');
      expect(activeOf(sd.summary, 0).maxhp - activeOf(sd.summary, 0).hp).toBe(expectedLoss[t]);
      expect(activeOf(pk.state, 0).maxhp - activeOf(pk.state, 0).hp).toBe(expectedLoss[t]);
    }
  }, 120_000);
});

// ---------------------------------------------------------------------------
// Forced switches: native KO + replacement on both engines.
// ---------------------------------------------------------------------------

describe('m9 forced-switch differential', () => {
  it('clean KO replacement: same species/HP, replacement step adds no residual turn on either side', async () => {
    ensureBin();
    const weavile = importTeam(`
Weavile @ Choice Band
Ability: Pressure
Tera Type: Dark
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Icicle Crash
- Knock Off
- Ice Shard
- Sacred Sword
`)[0]!;
    const dragonite = importTeam(`
Dragonite @ Leftovers
Ability: Multiscale
Tera Type: Normal
EVs: 252 HP / 4 Atk / 252 Spe
Jolly Nature
- Swords Dance
- Dragon Claw
- Roost
- Protect
`)[0]!;
    const p1 = fillerBench(weavile);
    const p2 = fillerBench(dragonite); // [Dragonite, Corv, Garganacl, Clefable, ...]
    const desired = 3; // Clefable
    const battle = buildShowdownBattle(p1, p2, battleSeed(2024, 1));
    const sd = applyShowdownTurn(battle, move(0), move(0)); // Icicle Crash vs Swords Dance
    expect(sd.valid).toBe(true);
    expect(battle.requestState).toBe('switch');
    expect(pendingSwitchAfterTurn(battle, sd.summary)).toBe('faint');
    const atkHpSdBefore = activeOf(sd.summary, 0).hp;

    const t1 = await pokeStep(setsToPokeState(p1, p2), move(0), move(0));
    const faint = t1.branches.filter(b => activeOf(b.state, 1).hp <= 0 && activeOf(b.state, 0).hp > 0);
    expect(faint.length).toBeGreaterThan(0);
    const pkBranch = primaryBranch(faint);
    // Poke replacement: explicit switch for the forced side, none for the other
    // (the same shape the validation harness uses).
    const repl = await pokeStep(pkBranch.serialized, none, sw(desired));
    expect(repl.branches).toHaveLength(1);
    expect(activeOf(repl.branches[0]!.state, 1).species).toBe('CLEFABLE');
    expect(activeOf(repl.branches[0]!.state, 0).hp).toBe(activeOf(pkBranch.state, 0).hp);

    expect(battle.choose('p2', `switch ${desired + 1}`)).toBe(true);
    const sdAfter = showdownSummary(battle);
    expect(activeOf(sdAfter, 1).species).toBe(activeOf(repl.branches[0]!.state, 1).species);
    expect(activeOf(sdAfter, 1).hp).toBe(activeOf(repl.branches[0]!.state, 1).hp);
    expect(activeOf(sdAfter, 0).hp).toBe(atkHpSdBefore);
  }, 120_000);
});

// ---------------------------------------------------------------------------
// Supervisor-sample reproductions through the validation harness descriptors
// (seed 20261212): idx218 (Whirlwind drag into teleported fainted bench) and
// idx203 (U-turn KO dual-pending).
// ---------------------------------------------------------------------------

function curatedTeams(): TrialSet[][] {
  return ['balance', 'offense', 'stall'].map(name =>
    Teams.import(readFileSync(join(ROOT, `data/teams/curated/${name}.txt`), 'utf8')) as TrialSet[]);
}

describe('m9 supervisor sample reproductions', () => {
  const teams = curatedTeams();
  const positions = sampleValidationPositions({ count: 300, seedBase: 20261212, teams });

  it('idx218: teleported fainted bench slots are marked fainted in Showdown, so Whirlwind drags in an alive bench mon', async () => {
    ensureBin();
    const pos = positions[218]!;
    expect(pos.id).toBe('m8b-20261212-218');
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    const battle = buildShowdownBattle(p1, p2, battleSeed(20261212, pos.index * 7 + 1));
    expect(applyPositionToShowdown(battle, pos)).toEqual([]);
    // hpFrac slot1 (Great Tusk) and slot5 (Iron Valiant) are 0 on p1.
    expect(pos.hpFractions[0]![1]).toBe(0);
    const sdBench = battle.sides[0]!.pokemon;
    expect((sdBench[1] as unknown as { fainted?: boolean }).fainted).toBe(true);
    expect((sdBench[5] as unknown as { fainted?: boolean }).fainted).toBe(true);
    expect((sdBench[0] as unknown as { fainted?: boolean }).fainted).toBe(false);

    const sd = applyShowdownTurn(battle, pos.s1, pos.s2); // Sucker Punch (fails) vs Whirlwind
    expect(sd.valid).toBe(true);
    const sdActive = activeOf(sd.summary, 0);
    expect(sdActive.hp).toBeGreaterThan(0);
    expect(['GHOLDENGO', 'DRAGAPULT', 'RAGINGBOLT']).toContain(sdActive.species);

    // Poke branches enumerate exactly the alive bench drag-ins.
    const pk = await pokeStep(buildPokeStateForPosition(pos, p1, p2), pos.s1, pos.s2);
    expect(pk.error).toBeUndefined();
    const actives = [...new Set(pk.branches.map(b => activeOf(b.state, 0).species))].sort();
    expect(actives).toEqual(['DRAGAPULT', 'GHOLDENGO', 'RAGINGBOLT']);
    expect(actives).toContain(sdActive.species);
  }, 120_000);

  it('idx203: U-turn KO is dual-pending; harness flags attacker pivot and Showdown refuses the forced-side choice first', () => {
    const pos = positions[203]!;
    expect(pos.id).toBe('m8b-20261212-203');
    expect(pos.forcedSwitch).toBe(true);
    const { p1, p2 } = orderedSetsForPosition(pos, teams);
    // Attacker (p1) move index 3 is U-turn.
    expect(forcedAttackerPivotPending(pos, p1, p2)).toBe(true);

    const battle = buildShowdownBattle(p1, p2, battleSeed(20261212, pos.index * 7 + 1));
    expect(applyPositionToShowdown(battle, pos)).toEqual([]);
    const sdPre = applyShowdownTurn(battle, pos.s1, pos.s2);
    expect(sdPre.valid).toBe(true);
    expect(battle.requestState).toBe('switch');
    // The forced side cannot choose until the U-turn user switches first.
    expect(battle.choose('p2', `switch ${pos.forcedTarget! + 1}`)).toBe(false);
  }, 120_000);
});
