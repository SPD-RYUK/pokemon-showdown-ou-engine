/**
 * Minimal reproducible local Cargo patch for the confirmed poke-engine
 * 0.0.48 Spikes switch-in defect (see data/runs/m9-rust.md):
 * upstream genx applies `maxhp * layers / 8` (25% at 2 layers, 37.5% at 3)
 * where Showdown applies [1/8, 1/6, 1/4].
 *
 * The patch is applied to a copy of the verified pinned crate staged under
 * the ignored `rust/target/spikes-patch/` tree. Nothing in `rust/Cargo.toml`,
 * `rust/Cargo.lock`, or the cargo registry is modified: the default
 * `cargo build --release --locked` baseline (and its binary) stays intact.
 * A lab package in the ignored tree builds the same `rust/src/main.rs`
 * against the patched crate via `[patch.crates-io]`, producing a separate
 * binary for differential comparison only. No production routing.
 *
 * Every step fails closed: the `.crate` file sha256 must equal the
 * Cargo.lock checksum, the extracted `Cargo.toml` and genx source must
 * match their pinned sha256, the buggy snippet must occur exactly once,
 * the baseline manifest must still declare the pinned registry dependency,
 * and after the lab build every non-poke-engine Cargo.lock entry must be
 * unchanged from the baseline lock.
 *
 * Rerun:
 *   npx tsx scripts/rust-spikes-patch.ts [--force]
 *   npx tsx scripts/rust-validation.ts --bin rust/target/spikes-patch/target/release/pokeshow-rust-trial --positions 10000 --seed 20261212 --out data/runs/m9-rust2-patched
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');

export const PINNED_POKE_ENGINE_VERSION = '0.0.48';
export const PINNED_POKE_ENGINE_CRATE_SHA256 =
  'c814fba3ad48292fb68a2be8e57dfef9b91f8e74bb7def97c9381b119ba63d76';
export const PINNED_GENX_SHA256 =
  '14fc685c5adc66a1564e22d5b068ea4bdc086c887f657cc75596dae41a27afcc';
export const PINNED_CARGO_TOML_SHA256 =
  '716613b39bdeee7813ddfe4d950c09a22646fe5725a2c51f7910de2972638e2c';
export const GENX_RELATIVE_PATH = 'src/genx/generate_instructions.rs';
export const SPIKES_BUGGY_SNIPPET =
  'switched_in_pkmn.maxhp * side.side_conditions.spikes as i16 / 8';
export const SPIKES_PATCHED_SNIPPET = [
  'match side.side_conditions.spikes {',
  '                        1 => switched_in_pkmn.maxhp / 8,',
  '                        2 => switched_in_pkmn.maxhp / 6,',
  '                        3 => switched_in_pkmn.maxhp / 4,',
  '                        _ => 0,',
  '                    }',
].join('\n');

const BASELINE_DEP_LINE =
  'poke-engine = { version = "=0.0.48", features = ["gen9", "terastallization"] }';

function sha256(data: string | Buffer): string {
  return createHash('sha256').update(data).digest('hex');
}

function sha256File(path: string): string {
  return sha256(readFileSync(path));
}

function guardFail(message: string): never {
  throw new Error(`spikes patch guard failed: ${message}`);
}

export function applySpikesPatchToGenxSource(source: string): string {
  if (source.includes(SPIKES_PATCHED_SNIPPET)) {
    guardFail('source already contains the patched spikes match');
  }
  const occurrences = source.split(SPIKES_BUGGY_SNIPPET).length - 1;
  if (occurrences !== 1) {
    guardFail(`expected exactly 1 buggy spikes snippet, found ${occurrences}`);
  }
  const patched = source.replace(SPIKES_BUGGY_SNIPPET, SPIKES_PATCHED_SNIPPET);
  if (patched.includes(SPIKES_BUGGY_SNIPPET) || !patched.includes(SPIKES_PATCHED_SNIPPET)) {
    guardFail('patched output failed verification');
  }
  return patched;
}

export function assertPinnedGenxSource(source: string): void {
  const actual = sha256(source);
  if (actual !== PINNED_GENX_SHA256) {
    guardFail(`genx source sha256 ${actual} != pinned ${PINNED_GENX_SHA256}`);
  }
}

export function expectedSpikesDamage(maxhp: number, layers: number): number {
  if (!Number.isInteger(maxhp) || maxhp < 0) {
    throw new RangeError(`maxhp must be a non-negative integer, got ${maxhp}`);
  }
  if (!Number.isInteger(layers) || layers < 0 || layers > 3) {
    throw new RangeError(`spikes layers must be an integer in [0, 3], got ${layers}`);
  }
  if (layers === 0) return 0;
  const divisor = layers === 1 ? 8 : layers === 2 ? 6 : 4;
  return Math.floor(maxhp / divisor);
}

export interface SpikesPatchPaths {
  root: string;
  patchRoot: string;
  crateDir: string;
  patchedGenxPath: string;
  labDir: string;
  labManifestPath: string;
  labLockPath: string;
  targetDir: string;
  binaryPath: string;
  provenancePath: string;
  baselineBinaryPath: string;
}

export function spikesPatchPaths(root: string = ROOT): SpikesPatchPaths {
  const patchRoot = join(root, 'rust', 'target', 'spikes-patch');
  const crateDir = join(patchRoot, `poke-engine-${PINNED_POKE_ENGINE_VERSION}`);
  return {
    root,
    patchRoot,
    crateDir,
    patchedGenxPath: join(crateDir, ...GENX_RELATIVE_PATH.split('/')),
    labDir: join(patchRoot, 'lab'),
    labManifestPath: join(patchRoot, 'lab', 'Cargo.toml'),
    labLockPath: join(patchRoot, 'lab', 'Cargo.lock'),
    targetDir: join(patchRoot, 'target'),
    binaryPath: join(patchRoot, 'target', 'release', 'pokeshow-rust-trial'),
    provenancePath: join(patchRoot, 'provenance.json'),
    baselineBinaryPath: join(root, 'rust', 'target', 'release', 'pokeshow-rust-trial'),
  };
}

export interface SpikesPatchProvenance {
  generatedAt: string;
  pokeEngineVersion: string;
  crateSourceKind: 'crate-cache' | 'registry-src';
  crateSha256: string | null;
  crateSourcePath: string;
  upstreamCargoTomlSha256: string;
  genxRelativePath: string;
  genxPristineSha256: string;
  genxPatchedSha256: string;
  mainRsSha256: string;
  baselineCargoTomlSha256: string;
  baselineCargoLockSha256: string;
  baselineBinaryPath: string;
  patchedBinaryPath: string;
  labManifestPath: string;
  nonPokeEngineLockEntriesUnchanged: boolean;
  patchScope: string;
  productionRouting: 'none';
}

interface LocatedCrate {
  kind: 'crate-cache' | 'registry-src';
  path: string;
  crateSha256: string | null;
}

function listSubdirs(dir: string): string[] {
  try {
    return readdirSync(dir, { withFileTypes: true })
      .filter(entry => entry.isDirectory())
      .map(entry => join(dir, entry.name));
  } catch {
    return [];
  }
}

function locatePinnedCrate(): LocatedCrate {
  const cargoHome = process.env.CARGO_HOME ?? join(homedir(), '.cargo');
  const cacheBase = join(cargoHome, 'registry', 'cache');
  const crateName = `poke-engine-${PINNED_POKE_ENGINE_VERSION}.crate`;
  const crateCandidates: string[] = [];
  for (const sub of listSubdirs(cacheBase)) {
    const candidate = join(sub, crateName);
    if (existsSync(candidate)) crateCandidates.push(candidate);
  }
  if (crateCandidates.length > 0) {
    const valid = crateCandidates
      .map(path => ({ path, hash: sha256File(path) }))
      .filter(entry => entry.hash === PINNED_POKE_ENGINE_CRATE_SHA256)
      .sort((a, b) => a.path.localeCompare(b.path));
    if (valid.length === 0) {
      guardFail(`no ${crateName} in the cargo cache matches the pinned sha256`);
    }
    return { kind: 'crate-cache', path: valid[0]!.path, crateSha256: valid[0]!.hash };
  }
  const srcBase = join(cargoHome, 'registry', 'src');
  const extracted: string[] = [];
  for (const sub of listSubdirs(srcBase)) {
    const candidate = join(sub, `poke-engine-${PINNED_POKE_ENGINE_VERSION}`);
    if (existsSync(candidate)) extracted.push(candidate);
  }
  if (extracted.length !== 1) {
    guardFail(`expected exactly 1 extracted poke-engine ${PINNED_POKE_ENGINE_VERSION}, found ${extracted.length}`);
  }
  return { kind: 'registry-src', path: extracted[0]!, crateSha256: null };
}

function verifyExtractedCrate(crateDir: string): { cargoTomlSha256: string } {
  const cargoTomlPath = join(crateDir, 'Cargo.toml');
  if (!existsSync(cargoTomlPath)) guardFail(`missing ${cargoTomlPath}`);
  const cargoTomlSha256 = sha256File(cargoTomlPath);
  if (cargoTomlSha256 !== PINNED_CARGO_TOML_SHA256) {
    guardFail(`upstream Cargo.toml sha256 ${cargoTomlSha256} != pinned ${PINNED_CARGO_TOML_SHA256}`);
  }
  const cargoToml = readFileSync(cargoTomlPath, 'utf8');
  if (!cargoToml.includes(`version = "${PINNED_POKE_ENGINE_VERSION}"`)) {
    guardFail(`upstream Cargo.toml does not declare version ${PINNED_POKE_ENGINE_VERSION}`);
  }
  const genxPath = join(crateDir, ...GENX_RELATIVE_PATH.split('/'));
  if (!existsSync(genxPath)) guardFail(`missing ${genxPath}`);
  assertPinnedGenxSource(readFileSync(genxPath, 'utf8'));
  return { cargoTomlSha256 };
}

function preparePatchedCrate(paths: SpikesPatchPaths): {
  located: LocatedCrate;
  cargoTomlSha256: string;
  genxPatchedSha256: string;
} {
  const located = locatePinnedCrate();
  mkdirSync(paths.patchRoot, { recursive: true });
  rmSync(paths.crateDir, { recursive: true, force: true });
  if (located.kind === 'crate-cache') {
    execFileSync('tar', ['-xzf', located.path, '-C', paths.patchRoot], { stdio: 'inherit' });
  } else {
    cpSync(located.path, paths.crateDir, { recursive: true });
    rmSync(join(paths.crateDir, '.cargo-ok'), { force: true });
  }
  if (!existsSync(paths.crateDir)) guardFail(`staging did not produce ${paths.crateDir}`);
  const { cargoTomlSha256 } = verifyExtractedCrate(paths.crateDir);

  const pristine = readFileSync(paths.patchedGenxPath, 'utf8');
  assertPinnedGenxSource(pristine);
  const patched = applySpikesPatchToGenxSource(pristine);
  writeFileSync(paths.patchedGenxPath, patched);
  const genxPatchedSha256 = sha256(patched);
  // A stale per-file checksum map would contradict the intentional patch;
  // path dependencies do not consume it, so drop it from the staged copy.
  rmSync(join(paths.crateDir, '.cargo-checksum.json'), { force: true });
  return { located, cargoTomlSha256, genxPatchedSha256 };
}

function prepareLab(paths: SpikesPatchPaths, mainRsSha256: string): void {
  const baselineManifest = readFileSync(join(paths.root, 'rust', 'Cargo.toml'), 'utf8');
  if (!baselineManifest.includes(BASELINE_DEP_LINE)) {
    guardFail('baseline rust/Cargo.toml no longer declares the pinned poke-engine dependency');
  }
  if (baselineManifest.includes('[patch')) {
    guardFail('baseline rust/Cargo.toml unexpectedly contains a [patch] section');
  }
  mkdirSync(join(paths.labDir, 'src'), { recursive: true });
  const labManifest = [
    '[package]',
    'name = "pokeshow-rust-trial"',
    'version = "0.1.0"',
    'edition = "2021"',
    '',
    '[dependencies]',
    BASELINE_DEP_LINE,
    'serde_json = "1"',
    '',
    '[profile.release]',
    '',
    '[patch.crates-io]',
    `poke-engine = { path = "../poke-engine-${PINNED_POKE_ENGINE_VERSION}" }`,
    '',
  ].join('\n');
  writeFileSync(paths.labManifestPath, labManifest);
  const srcDir = join(paths.root, 'rust', 'src');
  const mainRsSource = readFileSync(join(srcDir, 'main.rs'));
  if (sha256(mainRsSource) !== mainRsSha256) guardFail('rust/src/main.rs changed while staging the lab');
  for (const entry of readdirSync(srcDir)) {
    if (entry.endsWith('.rs')) {
      cpSync(join(srcDir, entry), join(paths.labDir, 'src', entry));
    }
  }
  cpSync(join(paths.root, 'rust', 'Cargo.lock'), paths.labLockPath);
}

function lockPackageBlocks(lockText: string): Map<string, string> {
  const blocks = new Map<string, string>();
  for (const chunk of lockText.split('[[package]]').slice(1)) {
    const body = chunk.trim();
    const name = /^name = "([^"]+)"/.exec(body)?.[1];
    const version = /^version = "([^"]+)"/m.exec(body)?.[1];
    if (name && version) blocks.set(`${name}@${version}`, body);
  }
  return blocks;
}

function verifyLabLockUnchanged(paths: SpikesPatchPaths): void {
  const baseline = lockPackageBlocks(readFileSync(join(paths.root, 'rust', 'Cargo.lock'), 'utf8'));
  const lab = lockPackageBlocks(readFileSync(paths.labLockPath, 'utf8'));
  for (const [key, body] of baseline) {
    if (key.startsWith(`poke-engine@${PINNED_POKE_ENGINE_VERSION}`)) continue;
    if (lab.get(key) !== body) {
      guardFail(`lab Cargo.lock entry ${key} differs from the baseline lock`);
    }
  }
  const pokeBlock = lab.get(`poke-engine@${PINNED_POKE_ENGINE_VERSION}`);
  if (!pokeBlock) guardFail('lab Cargo.lock is missing the poke-engine entry');
  if (/^checksum = /m.test(pokeBlock)) {
    guardFail('lab poke-engine lock entry still carries a registry checksum (patch not applied)');
  }
}

export function ensurePatchedBinary(options: {
  root?: string;
  force?: boolean;
} = {}): { binaryPath: string; reused: boolean; provenance: SpikesPatchProvenance } {
  const paths = spikesPatchPaths(options.root);
  const mainRsSha256 = sha256File(join(paths.root, 'rust', 'src', 'main.rs'));
  const baselineCargoTomlSha256 = sha256File(join(paths.root, 'rust', 'Cargo.toml'));
  const baselineCargoLockSha256 = sha256File(join(paths.root, 'rust', 'Cargo.lock'));

  if (!options.force && existsSync(paths.binaryPath) && existsSync(paths.provenancePath)) {
    try {
      const provenance = JSON.parse(readFileSync(paths.provenancePath, 'utf8')) as SpikesPatchProvenance;
      const patchedGenxOk = existsSync(paths.patchedGenxPath)
        && sha256File(paths.patchedGenxPath) === provenance.genxPatchedSha256
        && readFileSync(paths.patchedGenxPath, 'utf8').includes(SPIKES_PATCHED_SNIPPET);
      if (provenance.mainRsSha256 === mainRsSha256
        && provenance.baselineCargoTomlSha256 === baselineCargoTomlSha256
        && provenance.baselineCargoLockSha256 === baselineCargoLockSha256
        && provenance.crateSha256 === PINNED_POKE_ENGINE_CRATE_SHA256
        && patchedGenxOk) {
        return { binaryPath: paths.binaryPath, reused: true, provenance };
      }
    } catch { /* stale or unreadable provenance: rebuild below */ }
  }

  const { located, cargoTomlSha256, genxPatchedSha256 } = preparePatchedCrate(paths);
  prepareLab(paths, mainRsSha256);
  execFileSync('cargo', ['build', '--release', '--offline', '--manifest-path', paths.labManifestPath], {
    cwd: paths.labDir,
    env: { ...process.env, CARGO_TARGET_DIR: paths.targetDir },
    stdio: 'inherit',
  });
  if (!existsSync(paths.binaryPath)) guardFail(`lab build did not produce ${paths.binaryPath}`);
  verifyLabLockUnchanged(paths);

  const provenance: SpikesPatchProvenance = {
    generatedAt: new Date().toISOString(),
    pokeEngineVersion: PINNED_POKE_ENGINE_VERSION,
    crateSourceKind: located.kind,
    crateSha256: located.crateSha256,
    crateSourcePath: located.path,
    upstreamCargoTomlSha256: cargoTomlSha256,
    genxRelativePath: GENX_RELATIVE_PATH,
    genxPristineSha256: PINNED_GENX_SHA256,
    genxPatchedSha256,
    mainRsSha256,
    baselineCargoTomlSha256,
    baselineCargoLockSha256,
    baselineBinaryPath: paths.baselineBinaryPath,
    patchedBinaryPath: paths.binaryPath,
    labManifestPath: paths.labManifestPath,
    nonPokeEngineLockEntriesUnchanged: true,
    patchScope: 'genx only (gen9/terastallization build); gen2/gen3 copies in the staged crate are unpatched and not compiled',
    productionRouting: 'none',
  };
  mkdirSync(paths.patchRoot, { recursive: true });
  writeFileSync(paths.provenancePath, `${JSON.stringify(provenance, null, 2)}\n`);
  return { binaryPath: paths.binaryPath, reused: false, provenance };
}

async function main(argv: string[]): Promise<void> {
  const force = argv.includes('--force');
  const { binaryPath, reused, provenance } = ensurePatchedBinary({ force });
  console.log(`patched binary: ${binaryPath} (reused=${reused})`);
  console.log(`poke-engine ${provenance.pokeEngineVersion} crate sha256: ${provenance.crateSha256 ?? 'registry-src fallback'}`);
  console.log(`genx pristine sha256: ${provenance.genxPristineSha256}`);
  console.log(`genx patched sha256:  ${provenance.genxPatchedSha256}`);
  console.log(`production routing: none`);
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  main(process.argv.slice(2)).catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
