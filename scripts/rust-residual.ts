/**
 * 9B.2 residual evidence tool for the largest HP discrepancy in the
 * m9-supervisor report (position m8b-20261212-839, p2.slot1.hp: Showdown 238
 * vs Rust envelope [112,112] with the spikes-patched binary).
 *
 * Measurement only: no network, no production routing (Rust stays disabled).
 * Replays the pinned descriptor through Showdown and, when a binary is
 * given/found, through poke-engine's branch envelope including the
 * forced-replacement union.
 *
 * Usage:
 *   npx tsx scripts/rust-residual.ts [index] [--bin <path>] [--campaign]
 *   npx tsx scripts/rust-residual.ts 839 --bin rust/target/spikes-patch/target/release/pokeshow-rust-trial
 *   npx tsx scripts/rust-residual.ts 839 --bin <path> --campaign   # runRustValidation up to index, zeroed probes
 *
 * Exit 0 when the Showdown slot1 HP lies in the Rust replacement union
 * (or no binary was run); 1 otherwise.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import Showdown from 'pokemon-showdown';
import {
  applyPositionToShowdown,
  buildPokeStateForPosition,
  forcedFaintReplacementBranches,
  orderedSetsForPosition,
  runRustValidation,
  sampleValidationPositions,
} from './rust-validation.js';
import {
  applyShowdownTurn,
  battleSeed,
  buildShowdownBattle,
  runRustTasks,
  showdownChoiceFor,
  showdownSummary,
  type RustBranch,
  type TrialSet,
} from './rust-trial.js';

const ROOT = join(import.meta.dirname, '..');

function curatedTeams(): TrialSet[][] {
  return ['balance', 'offense', 'stall'].map((name) => {
    const team = Showdown.Teams.import(readFileSync(join(ROOT, `data/teams/curated/${name}.txt`), 'utf8'));
    if (!team || team.length !== 6) throw new Error(`curated team ${name} failed to load`);
    return team as TrialSet[];
  });
}

async function main(argv: string[]): Promise<number> {
  const args = argv.filter(a => a !== '--campaign');
  const campaign = argv.includes('--campaign');
  let bin: string | null = null;
  const positional: string[] = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--bin') {
      const value = args[++i] ?? '';
      if (!value) throw new Error('--bin requires a path');
      bin = resolve(ROOT, value);
    }
    else positional.push(args[i]!);
  }
  const index = Number(positional[0] ?? '839');
  const teams = curatedTeams();
  const pos = sampleValidationPositions({ count: index + 1, seedBase: 20261212, teams }).at(-1)!;
  const { p1, p2 } = orderedSetsForPosition(pos, teams);
  console.log(`position ${pos.id} phase=${pos.phase} forcedSide=${pos.forcedSide} forcedTarget=${pos.forcedTarget}`);
  console.log(` actions s1=${JSON.stringify(pos.s1)} s2=${JSON.stringify(pos.s2)}`);
  console.log(` hazards p1=${JSON.stringify(pos.hazards[0])} p2=${JSON.stringify(pos.hazards[1])}`);
  console.log(` leads ${p1[0]?.species} vs ${p2[0]?.species}; replacement ${p2[pos.forcedTarget ?? 0]?.species} (p2 slot ${pos.forcedTarget}) moves=${(p2[0]?.moves ?? []).join('|')}`);

  const battle = buildShowdownBattle(p1, p2, battleSeed(20261212, pos.index * 7 + 1));
  const problems = applyPositionToShowdown(battle, pos);
  if (problems.length) throw new Error(`showdown setup: ${problems[0]}`);
  const turn = applyShowdownTurn(battle, pos.s1, pos.s2);
  console.log(`showdown turn valid=${turn.valid} requestState=${battle.requestState}`);
  if (pos.forcedSwitch) {
    const player = pos.forcedSide === 0 ? 'p1' : 'p2';
    const ok = battle.choose(player, showdownChoiceFor({ kind: 'switch', index: pos.forcedTarget! }));
    console.log(`showdown forced choice ok=${ok}`);
  }
  const summary = showdownSummary(battle);
  const sdSide = summary.sides[pos.forcedSide ?? 1]!;
  const sdSlot = sdSide.pokemon.find(m => m.species === (pos.forcedSide === 1 ? p2 : p1)[pos.forcedTarget ?? 0]?.species?.toUpperCase().replace(/[^A-Z0-9]/g, '')) ?? sdSide.pokemon[pos.forcedTarget ?? 0]!;
  console.log(`showdown replacement ${sdSlot.species} hp=${sdSlot.hp}/${sdSlot.maxhp} status=${sdSlot.status}`);
  console.log(`showdown conditions=${JSON.stringify(sdSide.sideConditions)} p1Evasion=${summary.sides[0]!.boosts.evasion}`);

  if (!bin) {
    const candidates = [
      join(ROOT, 'rust/target/spikes-patch/target/release/pokeshow-rust-trial'),
      join(ROOT, 'rust/target/release/pokeshow-rust-trial'),
    ];
    bin = candidates.find(c => existsSync(c)) ?? null;
    if (bin) console.log(`no --bin given; using found binary ${bin}`);
  }
  if (!bin || !existsSync(bin)) {
    console.log('rust: skipped (no binary)');
    return 0;
  }
  console.log(`rust bin=${bin}`);

  if (campaign) {
    const report = await runRustValidation({
      binaryPath: bin, positions: index + 1, seedBase: 20261212,
      stochasticSubset: 0, stochasticRepeats: 1, multiTurnChains: 0, fullBattles: 0,
    });
    const cov = report.coverage as unknown as Record<string, any>;
    const fields = cov.mismatchFields ?? {};
    console.log(`campaign pass=${cov.pass} mismatch=${cov.mismatch} unsupported=${cov.unsupported}`);
    console.log(`campaign fields for target slot: p2.slot1.hp=${fields['p2.slot1.hp'] ?? 0} p1.boosts.evasion=${fields['p1.boosts.evasion'] ?? 0} p2.sideConditions.spikes=${fields['p2.sideConditions.spikes'] ?? 0}`);
    const mine = (report.mismatchesSample as any[]).filter(m => m.positionId === pos.id);
    console.log(`campaign sample entries for ${pos.id}: ${JSON.stringify(mine)}`);
    return 0;
  }

  const state = buildPokeStateForPosition(pos, p1, p2);
  const step = await runRustTasks(bin, [
    { id: 'step', type: 'step', state, s1: pos.s1, s2: pos.s2, branchOnDamage: true },
  ] as never);
  const branches = (step.results.get('step')?.branches ?? []) as RustBranch[];
  const faint = forcedFaintReplacementBranches(branches, pos.forcedSide!);
  console.log(`rust step1 branches=${branches.length} faintWorlds=${faint.length} pct=${faint.map(b => b.percentage).join('/')}`);
  const repl = await runRustTasks(bin, faint.map((b, i) => ({
    id: `repl-${i}`, type: 'step', state: b.serialized,
    s1: pos.forcedSide === 0 ? { kind: 'switch', index: pos.forcedTarget! } : { kind: 'none', index: -1 },
    s2: pos.forcedSide === 1 ? { kind: 'switch', index: pos.forcedTarget! } : { kind: 'none', index: -1 },
    branchOnDamage: true,
  })) as never);
  const slot = pos.forcedTarget ?? 0;
  const hpSet = new Set<number>();
  faint.forEach((_, i) => {
    for (const b of (repl.results.get(`repl-${i}`)?.branches ?? []) as RustBranch[]) {
      const mon = b.state.sides[pos.forcedSide!]!.pokemon[slot]!;
      hpSet.add(mon.hp);
      console.log(` repl-${i} pct=${b.percentage} ${mon.species} hp=${mon.hp}/${mon.maxhp} cond=${JSON.stringify(b.state.sides[pos.forcedSide!]!.sideConditions)} p1Evasion=${b.state.sides[0]!.boosts.evasion}`);
    }
  });
  const contained = hpSet.has(sdSlot.hp);
  console.log(`union HPs=[${[...hpSet].sort((a, b) => a - b).join(',')}] showdown=${sdSlot.hp} contained=${contained}`);
  console.log('note: p1 evasion -1 in Showdown (Defog) vs 0 in every Rust branch is a separate upstream poke-engine 0.0.48 residual; see data/runs/m9-residual.md');
  return contained ? 0 : 1;
}

main(process.argv.slice(2)).then(
  code => { process.exitCode = code; },
  (error: unknown) => { console.error(error); process.exitCode = 1; },
);
