import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { runBattle, playbackBattle } from '../src/engine/battle.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import type { LegalAction, Observation } from '../src/engine/types.js';
import { positionalHeuristic } from '../src/policies/positional.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  RustMctsPolicy,
  battleToPokeState,
  createRustMctsPolicy,
  matchRustActionToLegal,
  pokeId,
} from '../src/policies/rust-mcts.js';
import { runRustTasks } from '../scripts/rust-trial.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

const ROOT = join(import.meta.dirname, '..');
const policiesToClose: RustMctsPolicy[] = [];

afterEach(async () => {
  for (const p of policiesToClose.splice(0)) {
    await p.close();
  }
});

describe('RustMctsPolicy and battleToPokeState', () => {
  it('roundtrips SearchBattle (active, tera, boosts, hazards, volatiles) through custom Rust binary without NONE species', async () => {
    const { observation, fixedWorlds } = buildWitnessScenario();
    const obs: Observation = {
      ...observation,
      field: {
        weather: 'SunnyDay',
        terrain: 'GrassyTerrain',
        sides: {
          p1: ['Stealth Rock', 'Spikes', 'Spikes'],
          p2: ['Reflect'],
        },
      },
    };
    const battle = buildSearchPosition(obs, fixedWorlds[0]!, [1, 2, 3, 4]);
    // Simulate consumed Booster Energy volatile + Tera on active mon.
    const ownActive = battle.p1.active[0]!;
    ownActive.item = '' as typeof ownActive.item;
    ownActive.volatiles = {
      ...ownActive.volatiles,
      protosynthesis: { id: 'protosynthesis', bestStat: 'spe' },
    } as unknown as typeof ownActive.volatiles;

    const stateStr = battleToPokeState(battle);
    expect(stateStr).not.toBeNull();

    const { results } = await runRustTasks(DEFAULT_RUST_CUSTOM_BIN, [
      { id: 'sum', type: 'summary', state: stateStr! },
    ]);
    const res = results.get('sum')!;
    expect(res.error).toBeUndefined();
    const summary = res.state as {
      sides: Array<{
        pokemon: Array<{ species: string; item: string }>;
        sideConditions: Record<string, number>;
      }>;
    };
    expect(summary.sides[0]!.pokemon[0]!.species).toBe(pokeId(ownActive.species.name));
    expect(summary.sides[0]!.pokemon[0]!.species).not.toBe('NONE');
    expect(summary.sides[0]!.pokemon[0]!.item).toBe('NONE');
    expect(summary.sides[0]!.sideConditions.stealthrock).toBe(1);
    expect(summary.sides[0]!.sideConditions.spikes).toBe(2);
    expect(summary.sides[1]!.sideConditions.reflect).toBe(5);
  });

  it('matches Rust move, moveTera, and switch actions to exact LegalAction entries', () => {
    const legals: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Earthquake', moveId: 'earthquake' },
      { id: 'move:1:tera', kind: 'move', choice: 'move 1 terastallize', label: 'Earthquake (Tera)', moveId: 'earthquake', tera: true },
      { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Corviknight', targetIndex: 2 },
    ];
    expect(matchRustActionToLegal({ kind: 'move', moveId: 'earthquake' }, legals)?.id).toBe('move:1');
    expect(matchRustActionToLegal({ kind: 'moveTera', moveId: 'earthquake' }, legals)?.id).toBe('move:1:tera');
    expect(matchRustActionToLegal({ kind: 'switch', species: 'corviknight' }, legals)?.id).toBe('switch:2');
    expect(matchRustActionToLegal({ kind: 'move', moveId: 'unknown' }, legals)).toBeNull();
  });

  it('fails closed to fallback when binary path is missing', async () => {
    const { observation, actions } = buildWitnessScenario();
    const policy = createRustMctsPolicy(11, {
      binaryPath: join(ROOT, 'rust/target/does-not-exist'),
      worlds: 2,
      iterations: 64,
    });
    policiesToClose.push(policy);

    const chosen = await policy.choose(observation, actions);
    expect(actions.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastSource).toBe('fallback');
    expect(policy.lastFallbacks).toBe(1);
  });

  it('selects legal actions using multi-world Rust DUCT MCTS and completes a real Showdown battle cleanly', async () => {
    const pressure = assertLegalTeam(validateTeamFile('data/teams/fixtures/gen5-pressure.txt'));
    const bulky = assertLegalTeam(validateTeamFile('data/teams/fixtures/gen5-transfer-bulky-setup.txt'));
    const rustPolicy = createRustMctsPolicy(710921, {
      binaryPath: DEFAULT_RUST_CUSTOM_BIN,
      worlds: 2,
      iterations: 256,
      maxTimeMs: 200,
    });
    policiesToClose.push(rustPolicy);

    const result = await runBattle({
      id: 'rust-mcts-smoke',
      format: 'gen9ou',
      seed: [11, 22, 33, 44],
      p1: { name: 'RustMcts', team: pressure, policy: rustPolicy },
      p2: { name: 'Positional', team: bulky, policy: positionalHeuristic.create(99) },
    });

    expect(result.winner).toBeTruthy();
    expect(result.rejected.p1).toHaveLength(0);
    expect(result.rejected.p2).toHaveLength(0);
    expect(rustPolicy.lastFallbacks).toBe(0);

    const playback = await playbackBattle({
      id: 'rust-mcts-smoke',
      format: 'gen9ou',
      seed: [11, 22, 33, 44],
      p1: { name: 'RustMcts', team: pressure, choices: result.choices.p1 },
      p2: { name: 'Positional', team: bulky, choices: result.choices.p2 },
    });
    expect(playback.issues).toHaveLength(0);
    expect(playback.winner).toBe(result.winner);
    expect(playback.turns).toBe(result.turns);
  }, 60_000);
});
