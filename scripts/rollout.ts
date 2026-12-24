/**
 * 8C.2/3 self-play rollout generator.
 *
 * Usage:
 *   npx tsx scripts/rollout.ts --battles 20 --seed 42 --out data/runs/rollout.jsonl
 *     [--champions simulator-search,positional-heuristic,mcts,neural:/path/model.onnx]
 *     [--teacher /path/model.onnx]   (guides every `mcts` champion with ONNX priors)
 *     [--teams offense,balance,stall]
 *
 * Writes JSONL rows `{x, actions, visits, value, battle}` (contract:
 * `data/runs/night-interface.md`) plus `<out>.manifest.json` with the frozen
 * config, per-battle seats/teams/winner, per-seat emit/skip/visit-source
 * counts, and failures reported separately from losses. No network, no
 * credentials, no deployment. Teams are validated with the pinned Gen 9 OU
 * validator before any battle is scheduled.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { validateTeamFile, type Team } from '../src/engine/validate.js';
import { POLICY_FACTORIES } from '../src/policies/index.js';
import { ACTION_DIM, NEURAL_STATE_DIM } from '../src/policies/neural-features.js';
import {
  createNeuralPolicy,
  createTeacherMctsPolicy,
  loadOnnxPredictor,
  type NeuralPredictor,
} from '../src/policies/neural-policy.js';
import {
  buildRolloutPlan,
  formatRolloutRows,
  generateRollouts,
  loadCreateMcts,
  type ChampionSpec,
  type RolloutTeamRef,
} from '../src/policies/neural-rollout.js';

export type ChampionKind =
  | { kind: 'fixed'; policyId: string }
  | { kind: 'mcts' }
  | { kind: 'neural'; modelPath: string };

export interface RolloutConfig {
  battles: number;
  seed: number;
  out: string;
  champions: ChampionKind[];
  teams: string[];
  /** ONNX teacher model guiding every `mcts` champion (neural priors/value). */
  teacher: string | null;
}

export const DEFAULT_ROLLOUT_CONFIG: RolloutConfig = {
  battles: 20,
  seed: 42,
  out: 'data/runs/rollout.jsonl',
  teacher: null,
  champions: [
    { kind: 'fixed', policyId: 'simulator-search' },
    { kind: 'fixed', policyId: 'positional-heuristic' },
    { kind: 'mcts' },
  ],
  teams: ['offense', 'balance', 'stall'],
};

const TEAM_FILES: Record<string, string> = {
  offense: 'data/teams/curated/offense.txt',
  balance: 'data/teams/curated/balance.txt',
  stall: 'data/teams/curated/stall.txt',
};

function parseChampions(raw: string): ChampionKind[] {
  const champions: ChampionKind[] = [];
  for (const part of raw.split(',').map(s => s.trim()).filter(Boolean)) {
    if (part === 'mcts') {
      champions.push({ kind: 'mcts' });
    } else if (part.startsWith('neural:')) {
      const modelPath = part.slice('neural:'.length);
      if (!modelPath) throw new Error(`--champions: neural spec needs a model path, got "${part}"`);
      champions.push({ kind: 'neural', modelPath });
    } else if (POLICY_FACTORIES[part]) {
      champions.push({ kind: 'fixed', policyId: part });
    } else {
      throw new Error(
        `--champions: unknown champion "${part}" (known policies: ${Object.keys(POLICY_FACTORIES).join(', ')}; or mcts, neural:<model.onnx>)`,
      );
    }
  }
  if (champions.length === 0) throw new Error('--champions: at least one champion is required');
  return champions;
}

export function parseRolloutArgs(argv: readonly string[]): RolloutConfig {
  const cfg: RolloutConfig = {
    ...DEFAULT_ROLLOUT_CONFIG,
    champions: [...DEFAULT_ROLLOUT_CONFIG.champions],
    teams: [...DEFAULT_ROLLOUT_CONFIG.teams],
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    const value = (): string => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`${arg} needs a value`);
      return v;
    };
    switch (arg) {
      case '--battles': {
        const raw = value();
        const n = Number(raw);
        if (!Number.isInteger(n) || n <= 0) throw new Error(`--battles must be a positive integer, got "${raw}"`);
        cfg.battles = n;
        break;
      }
      case '--seed': {
        const raw = value();
        const n = Number(raw);
        if (!Number.isInteger(n)) throw new Error(`--seed must be an integer, got "${raw}"`);
        cfg.seed = n;
        break;
      }
      case '--out':
        cfg.out = value();
        break;
      case '--champions':
        cfg.champions = parseChampions(value());
        break;
      case '--teacher':
        cfg.teacher = value();
        break;
      case '--teams': {
        const teams = value().split(',').map(s => s.trim()).filter(Boolean);
        for (const t of teams) {
          if (!TEAM_FILES[t]) throw new Error(`--teams: unknown team "${t}" (known: ${Object.keys(TEAM_FILES).join(', ')})`);
        }
        if (teams.length === 0) throw new Error('--teams: at least one team is required');
        cfg.teams = teams;
        break;
      }
      case '--help':
      case '-h':
        throw new Error(
          'Usage: rollout.ts --battles N --seed N --out <file.jsonl> [--champions a,mcts,neural:<model.onnx>] [--teacher <model.onnx>] [--teams offense,balance,stall]',
        );
      default:
        throw new Error(`Unknown argument "${arg}"`);
    }
  }
  if (cfg.teacher !== null && !cfg.champions.some(c => c.kind === 'mcts')) {
    throw new Error('--teacher needs an mcts champion in --champions (it only guides MCTS priors); add "mcts" to --champions');
  }
  return cfg;
}

function loadTeams(labels: readonly string[]): RolloutTeamRef[] {
  return labels.map(label => {
    const file = TEAM_FILES[label]!;
    const validation = validateTeamFile(file);
    if (!validation.legal) {
      throw new Error(`Illegal team ${label} (${file}):\n${validation.problems.join('\n')}`);
    }
    const team: Team = validation.team;
    return { label, team };
  });
}

export interface ResolveChampionsOptions {
  /** ONNX teacher guiding every `mcts` champion; null/absent = raw MCTS. */
  teacher?: string | null;
  /** Predictor loader seam (tests inject a fake; production: loadOnnxPredictor). */
  loadPredictor?: (modelPath: string) => Promise<NeuralPredictor>;
}

/**
 * Resolve champion specs to per-battle factories. One ONNX session and one
 * MCTS factory are loaded per run; every battle/seat still gets a fresh
 * policy instance from its own seeded `create(seed)`. With a teacher, each
 * `mcts` champion becomes `mcts-teacher:<path>`: priors/value from
 * `loadOnnxPredictor(teacher)` via `createTeacherMctsPolicy` (the 46/14
 * `neuralFeatureEncoder` + MCTS evaluator adapter), sharing one predictor.
 */
export async function resolveChampions(
  specs: readonly ChampionKind[],
  options: ResolveChampionsOptions = {},
): Promise<ChampionSpec[]> {
  const champions: ChampionSpec[] = [];
  const predictorCache = new Map<string, NeuralPredictor>();
  const loadPredictor = options.loadPredictor ?? loadOnnxPredictor;
  const teacher = options.teacher ?? null;
  let teacherPredictor: NeuralPredictor | null = null;
  for (const spec of specs) {
    if (spec.kind === 'fixed') {
      const factory = POLICY_FACTORIES[spec.policyId]!;
      champions.push({ label: spec.policyId, create: seed => factory.create(seed) });
    } else if (spec.kind === 'mcts' && teacher !== null) {
      if (!teacherPredictor) {
        teacherPredictor = await loadPredictor(teacher);
        predictorCache.set(teacher, teacherPredictor);
      }
      const ready = teacherPredictor;
      champions.push({ label: `mcts-teacher:${teacher}`, create: seed => createTeacherMctsPolicy(seed, ready) });
    } else if (spec.kind === 'mcts') {
      const createMcts = await loadCreateMcts();
      champions.push({ label: 'mcts', create: seed => createMcts(seed) });
    } else {
      let predictor = predictorCache.get(spec.modelPath);
      if (!predictor) {
        predictor = await loadPredictor(spec.modelPath);
        predictorCache.set(spec.modelPath, predictor);
      }
      const ready = predictor;
      champions.push({
        label: `neural:${spec.modelPath}`,
        create: seed => createNeuralPolicy(seed, ready),
      });
    }
  }
  return champions;
}

export async function main(argv: readonly string[] = process.argv.slice(2)): Promise<number> {
  const cfg = parseRolloutArgs(argv);
  const teams = loadTeams(cfg.teams);
  const champions = await resolveChampions(cfg.champions, { teacher: cfg.teacher });
  const plan = buildRolloutPlan({ battles: cfg.battles, seed: cfg.seed, teams, champions });

  const startedAt = Date.now();
  const { rows, battles, failures, discardedBattles } = await generateRollouts(plan);
  const elapsedMs = Date.now() - startedAt;

  mkdirSync(dirname(resolve(cfg.out)), { recursive: true });
  writeFileSync(cfg.out, formatRolloutRows(rows));
  const manifest = {
    config: cfg,
    stateDim: NEURAL_STATE_DIM,
    actionDim: ACTION_DIM,
    rows: rows.length,
    battles,
    failures,
    discardedBattles,
    elapsedMs,
    battlesPerSecond: elapsedMs > 0 ? battles.length / (elapsedMs / 1000) : null,
    rowsPerSecond: elapsedMs > 0 ? rows.length / (elapsedMs / 1000) : null,
  };
  writeFileSync(`${cfg.out}.manifest.json`, JSON.stringify(manifest, null, 2) + '\n');

  console.log(
    JSON.stringify(
      {
        out: cfg.out,
        manifest: `${cfg.out}.manifest.json`,
        battles: cfg.battles,
        completedBattles: battles.length,
        failedBattles: failures.length,
        discardedBattles,
        rows: rows.length,
        elapsedMs,
      },
      null,
      2,
    ),
  );
  return failures.length > 0 ? 1 : 0;
}

const entry = process.argv[1];
if (entry && [entry, resolve(entry)].some(candidate => import.meta.url === pathToFileURL(candidate).href)) {
  main()
    .then(code => {
      process.exitCode = code;
    })
    .catch(error => {
      console.error(error instanceof Error ? error.message : String(error));
      process.exitCode = 2;
    });
}
