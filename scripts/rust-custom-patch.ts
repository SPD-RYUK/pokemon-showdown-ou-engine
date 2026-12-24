/**
 * Custom reproducible local Cargo patch for Gen 9 OU fidelity over
 * poke-engine 0.0.48, staged in the ignored `rust/target/custom-patch/` tree.
 *
 * Baseline `rust/Cargo.toml`, `rust/Cargo.lock`, and `rust/target/spikes-patch/`
 * stay completely intact.
 *
 * Patches applied:
 *  1. `src/genx/generate_instructions.rs`: Spikes switch-in damage [1/8, 1/6, 1/4].
 *  2. `src/genx/generate_instructions.rs`: End-of-turn Poison Heal / Toxic Orb
 *     order (`ability_end_of_turn` before `item_end_of_turn`).
 *  3. `src/genx/generate_instructions.rs`: Salt Cure `Magic Guard` immunity.
 *  4. `src/genx/items.rs`: Black Sludge non-Poison damage (`maxhp / 8` clamped
 *     to `hp`, respecting `Magic Guard`).
 *  5. `src/genx/choice_effects.rs`: Defog `-1` evasion drop on target (when
 *     not behind Substitute).
 *
 * Usage:
 *   npx tsx scripts/rust-custom-patch.ts [--force]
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
import {
  GENX_RELATIVE_PATH,
  PINNED_CARGO_TOML_SHA256,
  PINNED_GENX_SHA256,
  PINNED_POKE_ENGINE_CRATE_SHA256,
  PINNED_POKE_ENGINE_VERSION,
  SPIKES_PATCHED_SNIPPET,
  applySpikesPatchToGenxSource,
  assertPinnedGenxSource,
} from './rust-spikes-patch.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const BASELINE_DEP_LINE =
  'poke-engine = { version = "=0.0.48", features = ["gen9", "terastallization"] }';

export const ITEMS_RELATIVE_PATH = 'src/genx/items.rs';
export const CHOICE_EFFECTS_RELATIVE_PATH = 'src/genx/choice_effects.rs';
export const ABILITIES_RELATIVE_PATH = 'src/genx/abilities.rs';

export const EOT_ORDER_BUGGY_SNIPPET = [
  '        item_end_of_turn(state, side_ref, &mut incoming_instructions);',
  '        ability_end_of_turn(state, side_ref, &mut incoming_instructions);',
].join('\n');

export const EOT_ORDER_PATCHED_SNIPPET = [
  '        ability_end_of_turn(state, side_ref, &mut incoming_instructions);',
  '        item_end_of_turn(state, side_ref, &mut incoming_instructions);',
].join('\n');

export const SALTCURE_BUGGY_SNIPPET = [
  '        if side',
  '            .volatile_statuses',
  '            .contains(&PokemonVolatileStatus::SALTCURE)',
  '        {',
  '            let active_pkmn = side.get_active();',
].join('\n');

export const SALTCURE_PATCHED_SNIPPET = [
  '        if side',
  '            .volatile_statuses',
  '            .contains(&PokemonVolatileStatus::SALTCURE)',
  '            && side.get_active_immutable().ability != Abilities::MAGICGUARD',
  '        {',
  '            let active_pkmn = side.get_active();',
].join('\n');

export const BLACKSLUDGE_BUGGY_SNIPPET = [
  '            } else {',
  '                let damage_amount =',
  '                    cmp::min(active_pkmn.maxhp / 16, active_pkmn.maxhp - active_pkmn.hp);',
  '                let ins = Instruction::Damage(DamageInstruction {',
  '                    side_ref: side_ref.clone(),',
  '                    damage_amount: damage_amount,',
  '                });',
  '                active_pkmn.hp -= damage_amount;',
  '                instructions.instruction_list.push(ins);',
  '            }',
].join('\n');

export const BLACKSLUDGE_PATCHED_SNIPPET = [
  '            } else if active_pkmn.ability != Abilities::MAGICGUARD {',
  '                let damage_amount = cmp::min(active_pkmn.maxhp / 8, active_pkmn.hp);',
  '                let ins = Instruction::Damage(DamageInstruction {',
  '                    side_ref: side_ref.clone(),',
  '                    damage_amount: damage_amount,',
  '                });',
  '                active_pkmn.hp -= damage_amount;',
  '                instructions.instruction_list.push(ins);',
  '            }',
].join('\n');

export const DEFOG_BUGGY_SNIPPET = [
  '            for side in [SideReference::SideOne, SideReference::SideTwo] {',
  '                for side_condition in side_condition_clears {',
  '                    let side_condition_num = state',
  '                        .get_side_immutable(&side)',
  '                        .get_side_condition(side_condition);',
  '                    if side_condition_num > 0 {',
  '                        let i = Instruction::ChangeSideCondition(ChangeSideConditionInstruction {',
  '                            side_ref: side,',
  '                            side_condition: side_condition,',
  '                            amount: -1 * side_condition_num,',
  '                        });',
  '                        state.apply_one_instruction(&i);',
  '                        instructions.instruction_list.push(i)',
  '                    }',
  '                }',
  '            }',
  '        }',
  '        Choices::TIDYUP => {',
].join('\n');

export const DEFOG_PATCHED_SNIPPET = [
  '            for side in [SideReference::SideOne, SideReference::SideTwo] {',
  '                for side_condition in side_condition_clears {',
  '                    let side_condition_num = state',
  '                        .get_side_immutable(&side)',
  '                        .get_side_condition(side_condition);',
  '                    if side_condition_num > 0 {',
  '                        let i = Instruction::ChangeSideCondition(ChangeSideConditionInstruction {',
  '                            side_ref: side,',
  '                            side_condition: side_condition,',
  '                            amount: -1 * side_condition_num,',
  '                        });',
  '                        state.apply_one_instruction(&i);',
  '                        instructions.instruction_list.push(i)',
  '                    }',
  '                }',
  '            }',
  '            let defending_side_ref = attacking_side_ref.get_other_side();',
  '            let def_side = state.get_side(&defending_side_ref);',
  '            if !def_side.volatile_statuses.contains(&PokemonVolatileStatus::SUBSTITUTE) {',
  '                apply_boost_instruction(',
  '                    def_side,',
  '                    &PokemonBoostableStat::Evasion,',
  '                    &-1,',
  '                    attacking_side_ref,',
  '                    &defending_side_ref,',
  '                    instructions,',
  '                );',
  '            }',
  '        }',
  '        Choices::TIDYUP => {',
].join('\n');

export const ITEMS_ENUM_BUGGY_SNIPPET = [
  '        BLACKGLASSES,',
  '        BLANKPLATE,',
  '        BOOSTERENERGY,',
  '        CELLBATTERY,',
].join('\n');

export const ITEMS_ENUM_PATCHED_SNIPPET = [
  '        BLACKGLASSES,',
  '        BLANKPLATE,',
  '        BOOSTERENERGY,',
  '        DAMPROCK,',
  '        HEATROCK,',
  '        LIGHTCLAY,',
  '        TERRAINEXTENDER,',
  '        CELLBATTERY,',
].join('\n');

export const LIGHTCLAY_GENX_BUGGY_SNIPPET = [
  '        PokemonSideCondition::AuroraVeil',
  '        | PokemonSideCondition::LightScreen',
  '        | PokemonSideCondition::Reflect',
  '        | PokemonSideCondition::Safeguard',
  '        | PokemonSideCondition::Mist => {',
  '            generate_instructions_from_duration_side_conditions(',
  '                state,',
  '                side_condition,',
  '                attacking_side_reference,',
  '                incoming_instructions,',
  '                SIDE_CONDITION_DURATION,',
  '            );',
  '        }',
].join('\n');

export const LIGHTCLAY_GENX_PATCHED_SNIPPET = [
  '        PokemonSideCondition::AuroraVeil',
  '        | PokemonSideCondition::LightScreen',
  '        | PokemonSideCondition::Reflect => {',
  '            let dur = if state.get_side_immutable(attacking_side_reference).get_active_immutable().item == Items::LIGHTCLAY {',
  '                8',
  '            } else {',
  '                SIDE_CONDITION_DURATION',
  '            };',
  '            generate_instructions_from_duration_side_conditions(',
  '                state,',
  '                side_condition,',
  '                attacking_side_reference,',
  '                incoming_instructions,',
  '                dur,',
  '            );',
  '        }',
  '        PokemonSideCondition::Safeguard',
  '        | PokemonSideCondition::Mist => {',
  '            generate_instructions_from_duration_side_conditions(',
  '                state,',
  '                side_condition,',
  '                attacking_side_reference,',
  '                incoming_instructions,',
  '                SIDE_CONDITION_DURATION,',
  '            );',
  '        }',
].join('\n');

export const WEATHER_MOVE_ROCK_BUGGY_SNIPPET = [
  '        Choices::SUNNYDAY => {',
  '            if state.weather.weather_type != Weather::SUN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::SUN,',
  '                        new_weather_turns_remaining: 5,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::SUN;',
  '                state.weather.turns_remaining = 5;',
  '            }',
  '        }',
  '        Choices::RAINDANCE => {',
  '            if state.weather.weather_type != Weather::RAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::RAIN,',
  '                        new_weather_turns_remaining: 5,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::RAIN;',
  '                state.weather.turns_remaining = 5;',
  '            }',
  '        }',
].join('\n');

export const WEATHER_MOVE_ROCK_PATCHED_SNIPPET = [
  '        Choices::SUNNYDAY => {',
  '            let turns = if attacking_side.get_active_immutable().item == Items::HEATROCK { 8 } else { 5 };',
  '            if state.weather.weather_type != Weather::SUN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::SUN,',
  '                        new_weather_turns_remaining: turns,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::SUN;',
  '                state.weather.turns_remaining = turns;',
  '            }',
  '        }',
  '        Choices::RAINDANCE => {',
  '            let turns = if attacking_side.get_active_immutable().item == Items::DAMPROCK { 8 } else { 5 };',
  '            if state.weather.weather_type != Weather::RAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::RAIN,',
  '                        new_weather_turns_remaining: turns,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::RAIN;',
  '                state.weather.turns_remaining = turns;',
  '            }',
  '        }',
].join('\n');

export const ABILITIES_ROCK_EXTENDER_BUGGY_1 = [
  '        Abilities::DROUGHT | Abilities::ORICHALCUMPULSE => {',
  '            if state.weather.weather_type != Weather::SUN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::SUN,',
  '                        new_weather_turns_remaining: WEATHER_ABILITY_TURNS,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::SUN;',
  '                state.weather.turns_remaining = WEATHER_ABILITY_TURNS;',
  '            }',
  '        }',
].join('\n');

export const ABILITIES_ROCK_EXTENDER_PATCHED_1 = [
  '        Abilities::DROUGHT | Abilities::ORICHALCUMPULSE => {',
  '            let turns = if attacking_side.get_active_immutable().item == Items::HEATROCK && WEATHER_ABILITY_TURNS > 0 { 8 } else { WEATHER_ABILITY_TURNS };',
  '            if state.weather.weather_type != Weather::SUN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::SUN,',
  '                        new_weather_turns_remaining: turns,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::SUN;',
  '                state.weather.turns_remaining = turns;',
  '            }',
  '        }',
].join('\n');

export const ABILITIES_ROCK_EXTENDER_BUGGY_2 = [
  '        Abilities::DRIZZLE => {',
  '            if state.weather.weather_type != Weather::RAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::RAIN,',
  '                        new_weather_turns_remaining: WEATHER_ABILITY_TURNS,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::RAIN;',
  '                state.weather.turns_remaining = WEATHER_ABILITY_TURNS;',
  '            }',
  '        }',
].join('\n');

export const ABILITIES_ROCK_EXTENDER_PATCHED_2 = [
  '        Abilities::DRIZZLE => {',
  '            let turns = if attacking_side.get_active_immutable().item == Items::DAMPROCK && WEATHER_ABILITY_TURNS > 0 { 8 } else { WEATHER_ABILITY_TURNS };',
  '            if state.weather.weather_type != Weather::RAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeWeather(ChangeWeather {',
  '                        new_weather: Weather::RAIN,',
  '                        new_weather_turns_remaining: turns,',
  '                        previous_weather: state.weather.weather_type,',
  '                        previous_weather_turns_remaining: state.weather.turns_remaining,',
  '                    }));',
  '                state.weather.weather_type = Weather::RAIN;',
  '                state.weather.turns_remaining = turns;',
  '            }',
  '        }',
].join('\n');

export const ABILITIES_TERRAIN_BUGGY = [
  '        Abilities::GRASSYSURGE => {',
  '            if state.terrain.terrain_type != Terrain::GRASSYTERRAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeTerrain(ChangeTerrain {',
  '                        new_terrain: Terrain::GRASSYTERRAIN,',
  '                        new_terrain_turns_remaining: 5,',
  '                        previous_terrain: state.terrain.terrain_type,',
  '                        previous_terrain_turns_remaining: state.terrain.turns_remaining,',
  '                    }));',
  '                state.terrain.terrain_type = Terrain::GRASSYTERRAIN;',
  '                state.terrain.turns_remaining = 5;',
  '            }',
  '        }',
  '        Abilities::ELECTRICSURGE | Abilities::HADRONENGINE => {',
  '            if state.terrain.terrain_type != Terrain::ELECTRICTERRAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeTerrain(ChangeTerrain {',
  '                        new_terrain: Terrain::ELECTRICTERRAIN,',
  '                        new_terrain_turns_remaining: 5,',
  '                        previous_terrain: state.terrain.terrain_type,',
  '                        previous_terrain_turns_remaining: state.terrain.turns_remaining,',
  '                    }));',
  '                state.terrain.terrain_type = Terrain::ELECTRICTERRAIN;',
  '                state.terrain.turns_remaining = 5;',
  '            }',
  '        }',
].join('\n');

export const ABILITIES_TERRAIN_PATCHED = [
  '        Abilities::GRASSYSURGE => {',
  '            let turns = if attacking_side.get_active_immutable().item == Items::TERRAINEXTENDER { 8 } else { 5 };',
  '            if state.terrain.terrain_type != Terrain::GRASSYTERRAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeTerrain(ChangeTerrain {',
  '                        new_terrain: Terrain::GRASSYTERRAIN,',
  '                        new_terrain_turns_remaining: turns,',
  '                        previous_terrain: state.terrain.terrain_type,',
  '                        previous_terrain_turns_remaining: state.terrain.turns_remaining,',
  '                    }));',
  '                state.terrain.terrain_type = Terrain::GRASSYTERRAIN;',
  '                state.terrain.turns_remaining = turns;',
  '            }',
  '        }',
  '        Abilities::ELECTRICSURGE | Abilities::HADRONENGINE => {',
  '            let turns = if attacking_side.get_active_immutable().item == Items::TERRAINEXTENDER { 8 } else { 5 };',
  '            if state.terrain.terrain_type != Terrain::ELECTRICTERRAIN {',
  '                instructions',
  '                    .instruction_list',
  '                    .push(Instruction::ChangeTerrain(ChangeTerrain {',
  '                        new_terrain: Terrain::ELECTRICTERRAIN,',
  '                        new_terrain_turns_remaining: turns,',
  '                        previous_terrain: state.terrain.terrain_type,',
  '                        previous_terrain_turns_remaining: state.terrain.turns_remaining,',
  '                    }));',
  '                state.terrain.terrain_type = Terrain::ELECTRICTERRAIN;',
  '                state.terrain.turns_remaining = turns;',
  '            }',
  '        }',
].join('\n');

function sha256(data: string | Buffer): string {
  return createHash('sha256').update(data).digest('hex');
}

function sha256File(path: string): string {
  return sha256(readFileSync(path));
}

function guardFail(message: string): never {
  throw new Error(`custom patch guard failed: ${message}`);
}

function replaceExactOnce(source: string, target: string, replacement: string, label: string): string {
  if (source.includes(replacement)) {
    guardFail(`source already contains patched ${label}`);
  }
  const occurrences = source.split(target).length - 1;
  if (occurrences !== 1) {
    guardFail(`expected exactly 1 ${label} target, found ${occurrences}`);
  }
  const out = source.replace(target, replacement);
  if (out.includes(target) || !out.includes(replacement)) {
    guardFail(`patched ${label} verification failed`);
  }
  return out;
}

export function applyCustomPatchesToGenxSource(source: string): string {
  const afterSpikes = applySpikesPatchToGenxSource(source);
  const afterEot = replaceExactOnce(afterSpikes, EOT_ORDER_BUGGY_SNIPPET, EOT_ORDER_PATCHED_SNIPPET, 'eot order');
  const afterSalt = replaceExactOnce(afterEot, SALTCURE_BUGGY_SNIPPET, SALTCURE_PATCHED_SNIPPET, 'saltcure magic guard');
  return replaceExactOnce(afterSalt, LIGHTCLAY_GENX_BUGGY_SNIPPET, LIGHTCLAY_GENX_PATCHED_SNIPPET, 'lightclay screens');
}

export function applyCustomPatchesToItemsSource(source: string): string {
  const afterEnum = replaceExactOnce(source, ITEMS_ENUM_BUGGY_SNIPPET, ITEMS_ENUM_PATCHED_SNIPPET, 'items enum rocks/clay/extender');
  return replaceExactOnce(afterEnum, BLACKSLUDGE_BUGGY_SNIPPET, BLACKSLUDGE_PATCHED_SNIPPET, 'blacksludge damage');
}

export function applyCustomPatchesToChoiceEffectsSource(source: string): string {
  const afterDefog = replaceExactOnce(source, DEFOG_BUGGY_SNIPPET, DEFOG_PATCHED_SNIPPET, 'defog evasion drop');
  return replaceExactOnce(afterDefog, WEATHER_MOVE_ROCK_BUGGY_SNIPPET, WEATHER_MOVE_ROCK_PATCHED_SNIPPET, 'weather move heat/damp rock');
}

export function applyCustomPatchesToAbilitiesSource(source: string): string {
  const a1 = replaceExactOnce(source, ABILITIES_ROCK_EXTENDER_BUGGY_1, ABILITIES_ROCK_EXTENDER_PATCHED_1, 'drought heat rock');
  const a2 = replaceExactOnce(a1, ABILITIES_ROCK_EXTENDER_BUGGY_2, ABILITIES_ROCK_EXTENDER_PATCHED_2, 'drizzle damp rock');
  return replaceExactOnce(a2, ABILITIES_TERRAIN_BUGGY, ABILITIES_TERRAIN_PATCHED, 'surge terrain extender');
}

export function customPatchPaths(root: string = ROOT) {
  const patchRoot = join(root, 'rust', 'target', 'custom-patch');
  const crateDir = join(patchRoot, `poke-engine-${PINNED_POKE_ENGINE_VERSION}`);
  return {
    root,
    patchRoot,
    crateDir,
    patchedGenxPath: join(crateDir, ...GENX_RELATIVE_PATH.split('/')),
    patchedItemsPath: join(crateDir, ...ITEMS_RELATIVE_PATH.split('/')),
    patchedChoiceEffectsPath: join(crateDir, ...CHOICE_EFFECTS_RELATIVE_PATH.split('/')),
    patchedAbilitiesPath: join(crateDir, ...ABILITIES_RELATIVE_PATH.split('/')),
    labDir: join(patchRoot, 'lab'),
    labManifestPath: join(patchRoot, 'lab', 'Cargo.toml'),
    labLockPath: join(patchRoot, 'lab', 'Cargo.lock'),
    targetDir: join(patchRoot, 'target'),
    binaryPath: join(patchRoot, 'target', 'release', 'pokeshow-rust-trial'),
    provenancePath: join(patchRoot, 'provenance.json'),
  };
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

function locatePinnedCrate(): { kind: 'crate-cache' | 'registry-src'; path: string; crateSha256: string | null } {
  const cargoHome = process.env.CARGO_HOME ?? join(homedir(), '.cargo');
  const cacheBase = join(cargoHome, 'registry', 'cache');
  const crateName = `poke-engine-${PINNED_POKE_ENGINE_VERSION}.crate`;
  const candidates: string[] = [];
  for (const sub of listSubdirs(cacheBase)) {
    const c = join(sub, crateName);
    if (existsSync(c)) candidates.push(c);
  }
  if (candidates.length > 0) {
    const valid = candidates
      .map(path => ({ path, hash: sha256File(path) }))
      .filter(e => e.hash === PINNED_POKE_ENGINE_CRATE_SHA256)
      .sort((a, b) => a.path.localeCompare(b.path));
    if (valid.length === 0) guardFail(`no ${crateName} matches pinned sha256`);
    return { kind: 'crate-cache', path: valid[0]!.path, crateSha256: valid[0]!.hash };
  }
  const srcBase = join(cargoHome, 'registry', 'src');
  const extracted: string[] = [];
  for (const sub of listSubdirs(srcBase)) {
    const c = join(sub, `poke-engine-${PINNED_POKE_ENGINE_VERSION}`);
    if (existsSync(c)) extracted.push(c);
  }
  if (extracted.length !== 1) guardFail(`expected 1 extracted crate, found ${extracted.length}`);
  return { kind: 'registry-src', path: extracted[0]!, crateSha256: null };
}

export function ensureCustomPatchedBinary(options: { root?: string; force?: boolean } = {}) {
  const paths = customPatchPaths(options.root);
  const srcDir = join(paths.root, 'rust', 'src');
  const mainRsSha256 = sha256File(join(srcDir, 'main.rs'));
  const srcHash = sha256(
    readdirSync(srcDir)
      .filter(f => f.endsWith('.rs'))
      .sort()
      .map(f => f + ':' + sha256File(join(srcDir, f)))
      .join('\n'),
  );
  const baselineCargoTomlSha256 = sha256File(join(paths.root, 'rust', 'Cargo.toml'));
  const baselineCargoLockSha256 = sha256File(join(paths.root, 'rust', 'Cargo.lock'));

  if (!options.force && existsSync(paths.binaryPath) && existsSync(paths.provenancePath)) {
    try {
      const provenance = JSON.parse(readFileSync(paths.provenancePath, 'utf8'));
      const genxText = existsSync(paths.patchedGenxPath) ? readFileSync(paths.patchedGenxPath, 'utf8') : '';
      const itemsText = existsSync(paths.patchedItemsPath) ? readFileSync(paths.patchedItemsPath, 'utf8') : '';
      const choiceText = existsSync(paths.patchedChoiceEffectsPath) ? readFileSync(paths.patchedChoiceEffectsPath, 'utf8') : '';
      if (
        provenance.srcHash === srcHash &&
        provenance.baselineCargoTomlSha256 === baselineCargoTomlSha256 &&
        provenance.baselineCargoLockSha256 === baselineCargoLockSha256 &&
        sha256(genxText) === provenance.genxPatchedSha256 &&
        sha256(itemsText) === provenance.itemsPatchedSha256 &&
        sha256(choiceText) === provenance.choiceEffectsPatchedSha256 &&
        genxText.includes(SPIKES_PATCHED_SNIPPET) &&
        genxText.includes(EOT_ORDER_PATCHED_SNIPPET) &&
        genxText.includes(SALTCURE_PATCHED_SNIPPET) &&
        itemsText.includes(BLACKSLUDGE_PATCHED_SNIPPET) &&
        choiceText.includes(DEFOG_PATCHED_SNIPPET)
      ) {
        return { binaryPath: paths.binaryPath, reused: true, provenance };
      }
    } catch { /* rebuild below */ }
  }

  const located = locatePinnedCrate();
  mkdirSync(paths.patchRoot, { recursive: true });
  rmSync(paths.crateDir, { recursive: true, force: true });
  if (located.kind === 'crate-cache') {
    execFileSync('tar', ['-xzf', located.path, '-C', paths.patchRoot], { stdio: 'inherit' });
  } else {
    cpSync(located.path, paths.crateDir, { recursive: true });
    rmSync(join(paths.crateDir, '.cargo-ok'), { force: true });
  }
  const cargoTomlSha256 = sha256File(join(paths.crateDir, 'Cargo.toml'));
  if (cargoTomlSha256 !== PINNED_CARGO_TOML_SHA256) {
    guardFail(`upstream Cargo.toml sha256 mismatch`);
  }
  const pristine = readFileSync(paths.patchedGenxPath, 'utf8');
  assertPinnedGenxSource(pristine);
  const patched = applyCustomPatchesToGenxSource(pristine);
  writeFileSync(paths.patchedGenxPath, patched);
  const genxPatchedSha256 = sha256(patched);

  const patchedItems = applyCustomPatchesToItemsSource(readFileSync(paths.patchedItemsPath, 'utf8'));
  writeFileSync(paths.patchedItemsPath, patchedItems);
  const itemsPatchedSha256 = sha256(patchedItems);

  const patchedChoiceEffects = applyCustomPatchesToChoiceEffectsSource(
    readFileSync(paths.patchedChoiceEffectsPath, 'utf8'),
  );
  writeFileSync(paths.patchedChoiceEffectsPath, patchedChoiceEffects);
  const choiceEffectsPatchedSha256 = sha256(patchedChoiceEffects);

  const patchedAbilities = applyCustomPatchesToAbilitiesSource(
    readFileSync(paths.patchedAbilitiesPath, 'utf8'),
  );
  writeFileSync(paths.patchedAbilitiesPath, patchedAbilities);

  rmSync(join(paths.crateDir, '.cargo-checksum.json'), { force: true });

  const baselineManifest = readFileSync(join(paths.root, 'rust', 'Cargo.toml'), 'utf8');
  if (!baselineManifest.includes(BASELINE_DEP_LINE) || baselineManifest.includes('[patch')) {
    guardFail('baseline rust/Cargo.toml invariant failed');
  }
  mkdirSync(join(paths.labDir, 'src'), { recursive: true });
  writeFileSync(
    paths.labManifestPath,
    [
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
    ].join('\n'),
  );
  for (const entry of readdirSync(srcDir)) {
    if (entry.endsWith('.rs')) {
      cpSync(join(srcDir, entry), join(paths.labDir, 'src', entry));
    }
  }
  cpSync(join(paths.root, 'rust', 'Cargo.lock'), paths.labLockPath);

  execFileSync('cargo', ['build', '--release', '--offline', '--manifest-path', paths.labManifestPath], {
    cwd: paths.labDir,
    env: { ...process.env, CARGO_TARGET_DIR: paths.targetDir },
    stdio: 'inherit',
  });
  if (!existsSync(paths.binaryPath)) guardFail(`custom build did not produce ${paths.binaryPath}`);

  const provenance = {
    generatedAt: new Date().toISOString(),
    pokeEngineVersion: PINNED_POKE_ENGINE_VERSION,
    crateSourceKind: located.kind,
    crateSha256: located.crateSha256,
    upstreamCargoTomlSha256: cargoTomlSha256,
    genxPristineSha256: PINNED_GENX_SHA256,
    genxPatchedSha256,
    itemsPatchedSha256,
    choiceEffectsPatchedSha256,
    mainRsSha256,
    srcHash,
    baselineCargoTomlSha256,
    baselineCargoLockSha256,
    patches: [
      'spikes-1-8-1-6-1-4',
      'eot-ability-before-item',
      'saltcure-magic-guard',
      'blacksludge-nonpoison-dmg',
      'defog-evasion-drop',
    ],
    productionRouting: 'none',
  };
  writeFileSync(paths.provenancePath, `${JSON.stringify(provenance, null, 2)}\n`);
  return { binaryPath: paths.binaryPath, reused: false, provenance };
}

async function main(argv: string[]): Promise<void> {
  const force = argv.includes('--force');
  const { binaryPath, reused, provenance } = ensureCustomPatchedBinary({ force });
  console.log(`custom patched binary: ${binaryPath} (reused=${reused})`);
  console.log(`patches: ${provenance.patches.join(', ')}`);
  console.log(`genx patched sha256: ${provenance.genxPatchedSha256}`);
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  main(process.argv.slice(2)).catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
