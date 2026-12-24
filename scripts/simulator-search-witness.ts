import { pathToFileURL } from 'node:url';
import { Prng } from '../src/engine/prng.js';
import type { LegalAction, Observation, ObservedPokemon } from '../src/engine/types.js';
import { chooseBest, evaluateActions, POSITIONAL_WEIGHTS } from '../src/policies/evaluate.js';
import { SimulatorSearchPolicy, type SearchTrace } from '../src/policies/search.js';
import { buildSearchPosition } from '../src/policies/search-position.js';
import type { sampleOpponentTeams } from '../src/policies/search-sets.js';

export type WitnessWorlds = ReturnType<typeof sampleOpponentTeams>;

/**
 * Handchecked reversal position (level 100, Gen 9 mechanics).
 *
 * Weavile outspeeds Dragonite, whose Multiscale is inactive at 239/386 HP.
 * Life Orb Ice Punch hits Dragonite for quadruple damage. Heatran takes
 * quarter damage from Ice and can survive the switch in this position.
 *
 * The static positional evaluator still picks Outrage: it credits the
 * guaranteed-KO damage estimate (100 + 80 KO weight) against a small speed
 * and risk penalty. The simulator search advances the real transitions and
 * sees Dragonite faint first, so it switches.
 */
export function buildWitnessScenario(): {
  observation: Observation;
  actions: LegalAction[];
  fixedWorlds: WitnessWorlds;
} {
  const dragonite: ObservedPokemon = {
    ident: 'p1: Dragonite',
    species: 'Dragonite',
    level: 100,
    gender: 'M',
    hpPercent: 62,
    hpText: '239/386',
    status: '',
    fainted: false,
    active: true,
    boosts: {},
    revealedMoves: ['outrage', 'earthquake', 'dragondance', 'roost'],
    terastallized: false,
    hp: 239,
    maxHp: 386,
    moves: ['outrage', 'earthquake', 'dragondance', 'roost'],
    item: 'Choice Band',
    ability: 'Multiscale',
    teraType: 'Dragon',
    stats: { atk: 403, def: 226, spa: 212, spd: 236, spe: 197 },
  };
  const heatran: ObservedPokemon = {
    ident: 'p1: Heatran',
    species: 'Heatran',
    level: 100,
    gender: 'F',
    hpPercent: 100,
    hpText: '386/386',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: ['magmastorm', 'flashcannon', 'earthpower', 'protect'],
    terastallized: false,
    hp: 386,
    maxHp: 386,
    moves: ['magmastorm', 'flashcannon', 'earthpower', 'protect'],
    item: 'Leftovers',
    ability: 'Flash Fire',
    teraType: 'Fire',
    stats: { atk: 194, def: 342, spa: 296, spd: 249, spe: 190 },
  };
  const weavile: ObservedPokemon = {
    ident: 'p2: Weavile',
    species: 'Weavile',
    level: 100,
    gender: 'F',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: true,
    boosts: {},
    revealedMoves: ['icepunch'],
    terastallized: false,
  };
  const observation: Observation = {
    battleId: 'simulator-search-witness',
    turn: 12,
    player: 'p1',
    format: 'gen9ou',
    requestType: 'move',
    self: { active: [dragonite], bench: [heatran], roster: [dragonite, heatran] },
    opponent: { active: [weavile], revealed: [weavile] },
    field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
    history: [],
  };
  const move = (n: number, id: string, label: string): LegalAction => ({
    id: `move:${n}`,
    kind: 'move',
    choice: `move ${n}`,
    label,
    moveId: id,
    targetIndex: n,
  });
  const actions: LegalAction[] = [
    move(1, 'outrage', 'Outrage'),
    move(2, 'earthquake', 'Earthquake'),
    move(3, 'dragondance', 'Dragon Dance'),
    move(4, 'roost', 'Roost'),
    { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Switch to Heatran', targetIndex: 2 },
  ];
  const fixedWorlds: WitnessWorlds = [
    [
      {
        name: 'Weavile',
        species: 'Weavile',
        item: 'Life Orb',
        ability: 'Pressure',
        moves: ['Ice Punch', 'Knock Off', 'Low Kick', 'Ice Shard'],
        evs: { hp: 4, atk: 252, spe: 252 },
        ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
        nature: 'Jolly',
        gender: 'F',
        teraType: 'Ice',
        level: 100,
      },
      {
        name: 'Slowking',
        species: 'Slowking',
        item: 'Leftovers',
        ability: 'Regenerator',
        moves: ['Scald', 'Future Sight', 'Slack Off', 'Flamethrower'],
        evs: { hp: 252, def: 4, spd: 252 },
        ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
        nature: 'Calm',
        gender: 'F',
        teraType: 'Water',
        level: 100,
      },
    ],
  ];
  return { observation, actions, fixedWorlds };
}

export interface WitnessResult {
  staticChoiceId: string;
  searchChoiceId: string;
  defaultSamplerChoiceId: string;
  trace: SearchTrace;
  attackBranchHasOutrage: boolean;
  attackBranchSelfFainted: number;
  switchBranchSelfHpPercent: number;
}

export function runWitness(): WitnessResult {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  const staticChoiceId = chooseBest(evaluateActions(observation, actions, POSITIONAL_WEIGHTS), new Prng(1)).id;

  const policy = new SimulatorSearchPolicy(new Prng(20261211), {
    samples: 1,
    sampleOpponentTeams: () => structuredClone(fixedWorlds),
  });
  const trace = policy.explain(observation, actions);

  const defaultPolicy = new SimulatorSearchPolicy(new Prng(777));
  const defaultTrace = defaultPolicy.explain(observation, actions);

  const attackBranches = trace.branches.filter(branch => branch.actionId === 'move:1' && branch.valid);
  const worstAttack = attackBranches.length
    ? attackBranches.reduce((a, b) => (a.score! <= b.score! ? a : b))
    : undefined;
  const switchBranches = trace.branches.filter(branch => branch.actionId === 'switch:2' && branch.valid);
  const bestSwitch = switchBranches.length
    ? switchBranches.reduce((a, b) => (a.score! >= b.score! ? a : b))
    : undefined;
  if (!worstAttack || !bestSwitch) throw new Error('witness produced no valid attack/switch branches');

  return {
    staticChoiceId,
    searchChoiceId: trace.chosen.id,
    defaultSamplerChoiceId: defaultTrace.chosen.id,
    trace,
    attackBranchHasOutrage: worstAttack.logLines.some(line => line.includes('|move|p1a:') && line.includes('Outrage')),
    attackBranchSelfFainted: worstAttack.selfFaintedDelta,
    switchBranchSelfHpPercent: bestSwitch.selfHpTotalPercent,
  };
}

function main(): void {
  const { observation, actions, fixedWorlds } = buildWitnessScenario();
  const base = buildSearchPosition(observation, fixedWorlds[0]!, [11, 22, 33, 44]);
  console.log('=== simulator-search witness: handchecked speed/KO reversal ===');
  console.log('position: Dragonite 239/386 (Spe 197, Choice Band) vs Weavile (Ice Punch revealed)');
  console.log(
    `reconstructed p1 active: ${base.sides[0].active[0]?.species.id} hp=${base.sides[0].active[0]?.hp}/${base.sides[0].active[0]?.maxhp}`,
  );
  console.log(
    `reconstructed p2 active: ${base.sides[1].active[0]?.species.id} hp=${base.sides[1].active[0]?.hp}/${base.sides[1].active[0]?.maxhp}`,
  );
  const result = runWitness();
  console.log(`static positional choice: ${result.staticChoiceId}`);
  console.log(`simulator-search choice (fixed handchecked world): ${result.searchChoiceId}`);
  console.log('\nper-action scores (fixed world, adversarial plausible responses):');
  for (const row of result.trace.actions) {
    console.log(
      `  ${row.action.id.padEnd(10)} score=${row.score === null ? 'INVALID' : row.score.toFixed(1).padStart(8)} validBranches=${row.validBranches}/${row.totalBranches}`,
    );
  }
  console.log('\nbranches:');
  for (const branch of result.trace.branches) {
    console.log(
      `  ${branch.actionId} vs ${branch.opponentChoice.padEnd(10)} valid=${branch.valid}` +
        (branch.valid
          ? ` score=${branch.score?.toFixed(1)} selfHp%=${branch.selfHpTotalPercent.toFixed(0)} oppHp%=${branch.oppHpTotalPercent.toFixed(0)} selfFaintedDelta=${branch.selfFaintedDelta} oppFaintedDelta=${branch.oppFaintedDelta}`
          : ` error=${branch.error ?? 'unknown'}`),
    );
  }
  const attack = result.trace.branches.find(b => b.actionId === 'move:1' && b.valid && b.score === Math.min(...result.trace.branches.filter(x => x.actionId === 'move:1' && x.valid).map(x => x.score!)));
  console.log('\nworst Outrage counterfactual log:');
  for (const line of attack?.logLines ?? []) console.log(`  ${line}`);
  console.log(`default-sampler choice (informational, sampled movesets may vary): ${result.defaultSamplerChoiceId}`);
  console.log(`decision source hint: ${result.trace.source}`);
  console.log(
    'approximation: one-turn search over reconstructed positions (volatiles/history not carried over), ' +
      'opponent sets sampled from the dated species prior, opponent responses restricted to the best two ' +
      'damaging/utility moves plus a revealed counter-switch, worst case within that set, one shared ' +
      'simulator seed per world, and no forced-switch replacement advanced after a faint.',
  );
  const checks: Array<[string, boolean]> = [
    ['static positional picks the move (move:1)', result.staticChoiceId === 'move:1'],
    ['simulator search switches (switch:2)', result.searchChoiceId === 'switch:2'],
    ['Outrage never executes in its worst branch', !result.attackBranchHasOutrage],
    ['Dragonite faints in that branch (selfFaintedDelta=1)', result.attackBranchSelfFainted === 1],
  ];
  let ok = true;
  for (const [name, pass] of checks) {
    console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}`);
    ok = ok && pass;
  }
  if (!ok) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
