import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DEFAULT_RUST_CUSTOM_BIN } from '../src/policies/rust-mcts.js';
import { runRustTasks } from '../scripts/rust-trial.js';
import {
  applyShowdownTurn,
  buildShowdownBattle,
  setsToPokeState,
  showdownSummary,
  type TrialSet,
} from '../scripts/rust-trial.js';

const ROOT = join(import.meta.dirname, '..');

function makeSet(overrides: Partial<TrialSet>): TrialSet {
  return {
    name: overrides.species ?? 'Pikachu',
    species: overrides.species ?? 'Pikachu',
    item: overrides.item ?? 'Leftovers',
    ability: overrides.ability ?? 'Static',
    moves: overrides.moves ?? ['Thunderbolt', 'Protect', 'Substitute', 'Quick Attack'],
    nature: overrides.nature ?? 'Timid',
    evs: overrides.evs ?? { hp: 0, atk: 0, def: 0, spa: 252, spd: 4, spe: 252 },
    teraType: overrides.teraType ?? 'Electric',
  };
}

function pad6(lead: TrialSet): TrialSet[] {
  const fillers = ['Clefable', 'Corviknight', 'Toxapex', 'Blissey', 'Skarmory'];
  return [lead, ...fillers.map(species => makeSet({ species, item: 'Leftovers', ability: 'Static', moves: ['Protect', 'Moonblast', 'Soft-Boiled', 'Stealth Rock'] }))];
}

describe('Rust simulator fidelity regression fixtures', () => {
  it('flags UNKNOWNITEM (e.g. Eject Button) fail-closed in qualification_issue via datagen', async () => {
    const p1 = pad6(makeSet({ species: 'Pelipper', ability: 'Drizzle', item: 'Eject Button', moves: ['Surf', 'Hurricane', 'Roost', 'U-turn'] }));
    const p2 = pad6(makeSet({ species: 'Gliscor', ability: 'Poison Heal', item: 'Toxic Orb', moves: ['Earthquake', 'Protect', 'Knock Off', 'Toxic'] }));
    const state = setsToPokeState(p1, p2);
    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'unk', type: 'datagen', state, seed: 1, iterations: 16, maxTurns: 3 },
    ]);
    const res = results.get('unk')!;
    expect(res.trajectoryQualified).toBe(false);
    expect(res.abortReason).toBe('unknown-item');
    expect(res.rowCount).toBe(0);
  });

  it('demonstrates 0.925 damage-roll averaging in poke-engine vs Showdown 16-roll distribution', async () => {
    const p1 = pad6(makeSet({ species: 'Gholdengo', ability: 'Good as Gold', item: 'Leftovers', moves: ['Shadow Ball', 'Make It Rain', 'Recover', 'Nasty Plot'] }));
    const p2 = pad6(makeSet({ species: 'Ting-Lu', ability: 'Vessel of Ruin', item: 'Leftovers', nature: 'Careful', evs: { hp: 252, atk: 4, def: 0, spa: 0, spd: 252, spe: 0 }, moves: ['Earthquake', 'Ruination', 'Stealth Rock', 'Whirlwind'] }));
    const state = setsToPokeState(p1, p2);
    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      {
        id: 'roll',
        type: 'step',
        state,
        s1: { kind: 'move', index: 0 }, // Shadow Ball (non-KO)
        s2: { kind: 'move', index: 1 }, // Ruination
        branchOnDamage: true,
      },
    ]);
    const branches = results.get('roll')!.branches as Array<{ percentage: number; state: ReturnType<typeof showdownSummary> }>;
    // Non-KO branch in poke-engine collapses 16 damage rolls into a single 0.925 average roll.
    expect(branches.length).toBeLessThanOrEqual(4);

    // Showdown samples distinct rolls across seeds.
    const sdHps = new Set<number>();
    for (let s = 1; s <= 12; s++) {
      const b = buildShowdownBattle(p1, p2, [s, s + 1, s + 2, s + 3]);
      const sd = applyShowdownTurn(b, { kind: 'move', index: 0 }, { kind: 'move', index: 1 });
      if (sd.valid) sdHps.add(sd.summary.sides[1]!.pokemon[0]!.hp);
    }
    expect(sdHps.size).toBeGreaterThan(2);
    void ROOT;
  });

  it('matches Showdown on Toxic Orb + Poison Heal turn-1 end-of-turn ordering', async () => {
    const p1 = pad6(makeSet({ species: 'Gliscor', ability: 'Poison Heal', item: 'Toxic Orb', moves: ['Protect', 'Earthquake', 'Toxic', 'Knock Off'] }));
    const p2 = pad6(makeSet({ species: 'Clefable', ability: 'Magic Guard', item: 'Leftovers', moves: ['Moonblast', 'Soft-Boiled', 'Stealth Rock', 'Knock Off'] }));
    const state = setsToPokeState(p1, p2);
    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'eot', type: 'step', state, s1: { kind: 'move', index: 0 }, s2: { kind: 'move', index: 0 }, branchOnDamage: true },
    ]);
    const branches = results.get('eot')!.branches as Array<{ state: ReturnType<typeof showdownSummary> }>;
    const battle = buildShowdownBattle(p1, p2, [10, 20, 30, 40]);
    const sd = applyShowdownTurn(battle, { kind: 'move', index: 0 }, { kind: 'move', index: 0 });
    expect(sd.valid).toBe(true);
    expect(branches[0]!.state.sides[0]!.pokemon[0]!.status).toBe('TOXIC');
    expect(branches[0]!.state.sides[0]!.pokemon[0]!.hp).toBe(sd.summary.sides[0]!.pokemon[0]!.hp);
  });

  it('implements Light Clay 8-turn Reflect matching Showdown duration', async () => {
    const p1 = pad6(makeSet({ species: 'Grimmsnarl', ability: 'Prankster', item: 'Light Clay', moves: ['Reflect', 'Light Screen', 'Spirit Break', 'Parting Shot'] }));
    const p2 = pad6(makeSet({ species: 'Clefable', ability: 'Magic Guard', item: 'Leftovers', moves: ['Protect', 'Moonblast', 'Soft-Boiled', 'Stealth Rock'] }));
    const state = setsToPokeState(p1, p2);
    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'lc', type: 'step', state, s1: { kind: 'move', index: 0 }, s2: { kind: 'move', index: 0 }, branchOnDamage: true },
    ]);
    const branches = results.get('lc')!.branches as Array<{ state: ReturnType<typeof showdownSummary>; serialized: string }>;
    expect(branches[0]!.state.sides[0]!.pokemon[0]!.item).toBe('LIGHTCLAY');
    expect(branches[0]!.state.sides[0]!.sideConditions.reflect).toBe(7);
  });

  it('implements Damp Rock 8-turn Rain and Heat Rock 8-turn Sun', async () => {
    const p1Rain = pad6(makeSet({ species: 'Pelipper', ability: 'Keen Eye', item: 'Damp Rock', moves: ['Rain Dance', 'Surf', 'Hurricane', 'Roost'] }));
    const p2 = pad6(makeSet({ species: 'Clefable', ability: 'Magic Guard', item: 'Leftovers', moves: ['Protect', 'Moonblast', 'Soft-Boiled', 'Stealth Rock'] }));
    const rainState = setsToPokeState(p1Rain, p2);
    const r1 = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'dr', type: 'step', state: rainState, s1: { kind: 'move', index: 0 }, s2: { kind: 'move', index: 0 }, branchOnDamage: true },
    ]);
    const drBranches = r1.results.get('dr')!.branches as Array<{ serialized: string; state: ReturnType<typeof showdownSummary> }>;
    expect(drBranches[0]!.state.sides[0]!.pokemon[0]!.item).toBe('DAMPROCK');
    expect(drBranches[0]!.serialized).toContain('RAIN;7');

    const p1Sun = pad6(makeSet({ species: 'Ninetales', ability: 'Flash Fire', item: 'Heat Rock', moves: ['Sunny Day', 'Flamethrower', 'Will-O-Wisp', 'Overheat'] }));
    const sunState = setsToPokeState(p1Sun, p2);
    const r2 = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'hr', type: 'step', state: sunState, s1: { kind: 'move', index: 0 }, s2: { kind: 'move', index: 0 }, branchOnDamage: true },
    ]);
    const hrBranches = r2.results.get('hr')!.branches as Array<{ serialized: string; state: ReturnType<typeof showdownSummary> }>;
    expect(hrBranches[0]!.state.sides[0]!.pokemon[0]!.item).toBe('HEATROCK');
    expect(hrBranches[0]!.serialized).toContain('SUN;7');
  });

  it('recognizes Terrain Extender and keeps unsupported Red Card fail-closed', async () => {
    const p1Te = pad6(makeSet({ species: 'Rillaboom', ability: 'Overgrow', item: 'Terrain Extender', moves: ['Protect', 'Wood Hammer', 'Grassy Glide', 'Knock Off'] }));
    const p2 = pad6(makeSet({ species: 'Clefable', ability: 'Magic Guard', item: 'Leftovers', moves: ['Protect', 'Moonblast', 'Soft-Boiled', 'Stealth Rock'] }));
    const teRes = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'te', type: 'summary', state: setsToPokeState(p1Te, p2) },
    ]);
    const teSummary = teRes.results.get('te')!.state as ReturnType<typeof showdownSummary>;
    expect(teSummary.sides[0]!.pokemon[0]!.item).toBe('TERRAINEXTENDER');

    const p1Rc = pad6(makeSet({ species: 'Glimmora', ability: 'Toxic Debris', item: 'Red Card', moves: ['Stealth Rock', 'Earth Power', 'Mortal Spin', 'Power Gem'] }));
    const rcRes = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'rc', type: 'datagen', state: setsToPokeState(p1Rc, p2), seed: 5, iterations: 16, maxTurns: 3 },
    ]);
    expect(rcRes.results.get('rc')!.trajectoryQualified).toBe(false);
    expect(rcRes.results.get('rc')!.abortReason).toBe('unknown-item');
  });
});
