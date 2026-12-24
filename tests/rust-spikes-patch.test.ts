import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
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
import { parseRustValidationArgs } from '../scripts/rust-validation.js';
import {
  PINNED_GENX_SHA256,
  PINNED_POKE_ENGINE_CRATE_SHA256,
  SPIKES_BUGGY_SNIPPET,
  SPIKES_PATCHED_SNIPPET,
  applySpikesPatchToGenxSource,
  assertPinnedGenxSource,
  ensurePatchedBinary,
  expectedSpikesDamage,
  spikesPatchPaths,
} from '../scripts/rust-spikes-patch.js';

const { Teams } = Showdown;
const ROOT = join(import.meta.dirname, '..');
const BASELINE_BIN = join(ROOT, 'rust/target/release/pokeshow-rust-trial');

function sha256(data: string | Buffer): string {
  return createHash('sha256').update(data).digest('hex');
}

function ensureBaselineBin(): void {
  if (!existsSync(BASELINE_BIN)) {
    execFileSync('cargo', ['build', '--release', '--locked', '--manifest-path', join(ROOT, 'rust/Cargo.toml')], {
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

const bySpecies = (s: PokeSummary, side: number, sp: string) =>
  s.sides[side]!.pokemon.find(p => p.species === sp)!;

async function pokePrimaryAt(
  bin: string, state: string, s1: RustAction, s2: RustAction,
): Promise<RustBranch> {
  const { results } = await runRustTasks(bin, [{
    id: 'x', type: 'step', state, s1, s2, branchOnDamage: true,
  } as never]);
  const r = results.get('x');
  if (r?.error) throw new Error(`poke step failed: ${String(r.error)}`);
  const branches = (r?.branches as RustBranch[] | undefined) ?? [];
  if (!branches.length) throw new Error('poke step returned no branches');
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
// Pure patch guards: fail closed on any drift from the pinned upstream text.
// ---------------------------------------------------------------------------

describe('spikes patch pure guards', () => {
  const fixture = [
    '                let dmg_amount = cmp::min(',
    `                    ${SPIKES_BUGGY_SNIPPET},`,
    '                    switched_in_pkmn.hp,',
    '                );',
    '',
  ].join('\n');

  it('replaces the layers/8 formula with the [1/8, 1/6, 1/4] match and removes the buggy line', () => {
    const patched = applySpikesPatchToGenxSource(fixture);
    expect(patched).toContain(SPIKES_PATCHED_SNIPPET);
    expect(patched).not.toContain(SPIKES_BUGGY_SNIPPET);
    expect(patched).toContain('switched_in_pkmn.hp,');
  });

  it('fails closed when the buggy snippet is absent', () => {
    expect(() => applySpikesPatchToGenxSource('no spikes here\n')).toThrow(/spikes patch guard failed/);
  });

  it('fails closed when the buggy snippet occurs more than once', () => {
    expect(() => applySpikesPatchToGenxSource(`${fixture}\n${fixture}`)).toThrow(/spikes patch guard failed/);
  });

  it('fails closed when the source is already patched', () => {
    const patched = applySpikesPatchToGenxSource(fixture);
    expect(() => applySpikesPatchToGenxSource(patched)).toThrow(/spikes patch guard failed/);
  });

  it('fails closed when the genx source is not the pinned pristine file', () => {
    expect(() => assertPinnedGenxSource('tampered source\n')).toThrow(/spikes patch guard failed/);
    expect(PINNED_GENX_SHA256).toMatch(/^[0-9a-f]{64}$/);
    expect(PINNED_POKE_ENGINE_CRATE_SHA256).toMatch(/^[0-9a-f]{64}$/);
  });

  it('expectedSpikesDamage floors maxhp by [inf, 8, 6, 4] and rejects out-of-range layers', () => {
    expect(expectedSpikesDamage(357, 0)).toBe(0);
    expect(expectedSpikesDamage(357, 1)).toBe(44);
    expect(expectedSpikesDamage(357, 2)).toBe(59);
    expect(expectedSpikesDamage(357, 3)).toBe(89);
    expect(() => expectedSpikesDamage(357, 4)).toThrow(RangeError);
    expect(() => expectedSpikesDamage(357, -1)).toThrow(RangeError);
  });
});

// ---------------------------------------------------------------------------
// Baseline intactness: the lab patch must not touch rust/Cargo.toml|lock.
// ---------------------------------------------------------------------------

describe('spikes patch baseline intactness', () => {
  it('default manifest has no [patch] and the lock still pins the registry crate checksum', () => {
    const manifest = readFileSync(join(ROOT, 'rust/Cargo.toml'), 'utf8');
    expect(manifest).not.toContain('[patch');
    expect(manifest).toContain('poke-engine = { version = "=0.0.48", features = ["gen9", "terastallization"] }');
    const lock = readFileSync(join(ROOT, 'rust/Cargo.lock'), 'utf8');
    expect(lock).toContain(`checksum = "${PINNED_POKE_ENGINE_CRATE_SHA256}"`);
  });

  it('patched artifacts live under the ignored rust/target tree, separate from the baseline binary', () => {
    const paths = spikesPatchPaths(ROOT);
    expect(paths.binaryPath).not.toBe(BASELINE_BIN);
    expect(paths.binaryPath.startsWith(join(ROOT, 'rust/target'))).toBe(true);
    expect(paths.crateDir.startsWith(join(ROOT, 'rust/target'))).toBe(true);
    expect(paths.labManifestPath.startsWith(join(ROOT, 'rust/target'))).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Optional separate --bin path for the validation harness (default unchanged).
// ---------------------------------------------------------------------------

describe('rust-validation --bin parsing', () => {
  it('defaults to the locked baseline binary and builds it', () => {
    const parsed = parseRustValidationArgs([]);
    expect(parsed.binaryPath).toBe(BASELINE_BIN);
    expect(parsed.noBuild).toBe(false);
    expect(parsed.spikesPatched).toBe(false);
  });

  it('uses an explicit --bin path verbatim (absolute) and skips the baseline build', () => {
    const patched = spikesPatchPaths(ROOT).binaryPath;
    const parsed = parseRustValidationArgs(['--bin', patched, '--positions', '10']);
    expect(parsed.binaryPath).toBe(patched);
    expect(parsed.noBuild).toBe(true);
    expect(parsed.spikesPatched).toBe(true);
    expect(parsed.positions).toBe(10);
  });

  it('resolves a relative --bin path against the repo root', () => {
    const parsed = parseRustValidationArgs(['--bin', 'rust/target/spikes-patch/target/release/pokeshow-rust-trial']);
    expect(parsed.binaryPath).toBe(spikesPatchPaths(ROOT).binaryPath);
    expect(parsed.spikesPatched).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// End-to-end: patched lab binary matches Showdown at 1-3 layers; the locked
// baseline still shows the upstream layers/8 divergence (distinguishes them).
// ---------------------------------------------------------------------------

describe('spikes patched binary differential', () => {
  it('builds the lab binary from the verified pinned crate and matches Showdown layers 1-3', { timeout: 600_000 }, async () => {
    ensureBaselineBin();
    const { binaryPath, reused } = ensurePatchedBinary({ root: ROOT });
    expect(typeof reused).toBe('boolean');
    expect(existsSync(binaryPath)).toBe(true);
    expect(binaryPath).toBe(spikesPatchPaths(ROOT).binaryPath);

    const paths = spikesPatchPaths(ROOT);
    const provenance = JSON.parse(readFileSync(paths.provenancePath, 'utf8')) as Record<string, unknown>;
    expect(provenance.crateSha256).toBe(PINNED_POKE_ENGINE_CRATE_SHA256);
    expect(provenance.genxPristineSha256).toBe(PINNED_GENX_SHA256);
    expect(provenance.genxPatchedSha256).not.toBe(PINNED_GENX_SHA256);
    expect(provenance.mainRsSha256).toBe(sha256(readFileSync(join(ROOT, 'rust/src/main.rs'))));
    const patchedGenx = readFileSync(paths.patchedGenxPath, 'utf8');
    expect(sha256(patchedGenx)).toBe(provenance.genxPatchedSha256);
    expect(patchedGenx).toContain(SPIKES_PATCHED_SNIPPET);
    expect(patchedGenx).not.toContain(SPIKES_BUGGY_SNIPPET);
    // The lab copy is a path dependency, never an edited registry file.
    const labManifest = readFileSync(paths.labManifestPath, 'utf8');
    expect(labManifest).toContain('[patch.crates-io]');
    expect(labManifest).toContain('path = "../poke-engine-0.0.48"');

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

    for (const layers of [1, 2, 3]) {
      const battle = buildShowdownBattle(p1, p2, battleSeed(4242, layers));
      for (let i = 0; i < layers; i++) {
        expect(applyShowdownTurn(battle, move(0), move(0)).valid).toBe(true);
      }
      expect(applyShowdownTurn(battle, move(3), sw(1)).valid).toBe(true);
      const sdG = bySpecies(showdownSummary(battle), 1, 'GARCHOMP');
      const sdLoss = sdG.maxhp - sdG.hp;
      expect(sdLoss).toBe(expectedSpikesDamage(sdG.maxhp, layers));

      let st = setsToPokeState(p1, p2);
      for (let i = 0; i < layers; i++) st = (await pokePrimaryAt(binaryPath, st, move(0), move(0))).serialized;
      const pk = await pokePrimaryAt(binaryPath, st, move(3), sw(1));
      const pkG = bySpecies(pk.state, 1, 'GARCHOMP');
      expect(pk.state.sides[1]!.sideConditions.spikes).toBe(layers);
      expect(pkG.maxhp - pkG.hp, `patched L${layers} loss`).toBe(sdLoss);

      // Baseline (locked, untouched) still diverges at layers >= 2.
      let stBase = setsToPokeState(p1, p2);
      for (let i = 0; i < layers; i++) stBase = (await pokePrimaryAt(BASELINE_BIN, stBase, move(0), move(0))).serialized;
      const pkBase = await pokePrimaryAt(BASELINE_BIN, stBase, move(3), sw(1));
      const pkBaseG = bySpecies(pkBase.state, 1, 'GARCHOMP');
      expect(pkBaseG.maxhp - pkBaseG.hp, `baseline L${layers} loss`).toBe(Math.floor((pkBaseG.maxhp * layers) / 8));
    }
  });
});
