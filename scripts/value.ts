import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { verifyFrozenDataset } from '../src/data/replies.js';
import {
  HEURISTIC_TEMPERATURE,
  M7_BOOST_VALUE,
  M7_FAINT_VALUE,
  M7_HAZARD_VALUES,
  M7_STATUS_VALUE,
  VALUE_FEATURE_NAMES,
  extractValues,
  type ValueCounts,
} from '../src/data/value.js';

/**
 * Milestone 8B export: win-probability training inputs from the frozen 8A
 * metagame dataset. Usage:
 *   npx tsx scripts/value.ts <outDir> [--dataset <dir>]
 *   npx tsx scripts/value.ts <frozenDatasetDir> [--out <outDir>]
 * Writes train.jsonl, evaluation.jsonl and manifest.json into <outDir>.
 * No model is trained here; the supervisor fits/evaluates downstream.
 */
const DEFAULT_DATASET = 'data/runs/metagame-2026-09-10-final';
const DEFAULT_OUT = 'data/runs/m8b-value';
const VALUE_FLAGS = new Set(['--dataset', '--out']);

function isFrozenDatasetDir(dir: string): boolean {
  return (
    existsSync(join(dir, 'battles.jsonl')) &&
    existsSync(join(dir, 'partitions.json')) &&
    existsSync(join(dir, 'manifest.json'))
  );
}

function parseArgs(argv: string[]): { outDir: string; dataset: string } {
  const args = argv.slice(2);
  const valueOf = (flag: string): string | undefined => {
    const idx = args.indexOf(flag);
    return idx >= 0 ? args[idx + 1] : undefined;
  };
  const positionals: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a.startsWith('--')) {
      if (VALUE_FLAGS.has(a)) i++;
      continue;
    }
    positionals.push(a);
  }
  const positional = positionals[0];
  const datasetFlag = valueOf('--dataset');
  const outFlag = valueOf('--out');

  let outDir: string | undefined;
  let dataset: string;
  if (positional && !datasetFlag && isFrozenDatasetDir(resolve(process.cwd(), positional))) {
    // The positional argument is a verified frozen dataset directory.
    dataset = positional;
    outDir = outFlag ?? DEFAULT_OUT;
  } else {
    dataset = datasetFlag ?? DEFAULT_DATASET;
    outDir = outFlag ?? positional;
  }
  if (!outDir) {
    throw new Error(
      'Usage: npx tsx scripts/value.ts <outDir> [--dataset <dir>] (or <frozenDatasetDir> [--out <outDir>])',
    );
  }
  return { outDir, dataset };
}

const sha256 = (s: string) => createHash('sha256').update(s).digest('hex');
const sumCounts = (a: ValueCounts, b: ValueCounts): ValueCounts => {
  const out = { ...a };
  for (const k of Object.keys(b)) out[k] = (out[k] ?? 0) + b[k]!;
  return out;
};
const pickSkips = (counts: ValueCounts): Record<string, number> =>
  Object.fromEntries(Object.entries(counts).filter(([k]) => k.startsWith('skipped')));

function main(): void {
  const { outDir, dataset } = parseArgs(process.argv);
  const datasetDir = resolve(process.cwd(), dataset);
  const outPath = resolve(process.cwd(), outDir);
  if (outPath === datasetDir) {
    throw new Error('Refusing to write value outputs into the frozen dataset directory');
  }

  const verified = verifyFrozenDataset(datasetDir);
  const result = extractValues(verified.records, verified.partitions);

  const toJsonl = (rows: typeof result.trainRows) =>
    rows.map((r) => JSON.stringify(r) + '\n').join('');
  const trainContent = toJsonl(result.trainRows);
  const evaluationContent = toJsonl(result.evaluationRows);

  const totalCounts = sumCounts(result.trainCounts, result.evaluationCounts);
  const manifest = {
    schemaVersion: 1,
    task: '8B win-probability training inputs (no model trained)',
    source: 'human replays from the verified frozen 8A dataset partitions',
    datasetDir: dataset,
    cutoff: verified.partitions.cutoff ?? verified.manifest.cutoff ?? null,
    frozenManifestHashes: verified.manifest.hashes ?? {},
    verifiedFiles: verified.verifiedFiles,
    labelDefinition:
      'y=1 if the row side eventually won, y=0 if it lost, y=0.5 for a tie, read from the log |player| mapping plus |win|/|tie| lines. Battles with an unclear outcome (no outcome, multiple distinct winners, win+tie, or winner matching no/both players) are skipped whole-battle and counted in skippedUnclearOutcomeBattles.',
    featureDefinition:
      'Fixed-order numeric features from public preturn PlayerView state only (see featureNames). Every *_diff feature is row side minus opponent; *_mean, turn and field features are perspective-invariant, so opponent-perspective rows mirror row-side rows exactly. Preview (|poke|) nickname aliases are deduped before aggregation. No private requests, future lines, hidden sets, or battle-hash inputs.',
    heuristicDefinition: {
      description:
        'Fixed logistic probability sigmoid(score/temperature) of an M7 score approximation: hpTotalPercent diff + 50*fainted diff (opp-self) + 6*statused diff (opp-self) + hazardValue diff (opp-self) + 3*activeBoostValue diff, mirroring scoreBattle in src/policies/search.ts on public snapshots. Unfitted baseline, not a trained model.',
      temperature: HEURISTIC_TEMPERATURE,
      faintValue: M7_FAINT_VALUE,
      statusValue: M7_STATUS_VALUE,
      boostValue: M7_BOOST_VALUE,
      hazardValues: M7_HAZARD_VALUES,
    },
    featureNames: [...VALUE_FEATURE_NAMES],
    counts: {
      train: result.trainCounts,
      evaluation: result.evaluationCounts,
      total: totalCounts,
      excludedBattles: result.excludedBattles,
      totalBattles: verified.records.length,
    },
    skips: {
      train: pickSkips(result.trainCounts),
      evaluation: pickSkips(result.evaluationCounts),
      total: pickSkips(totalCounts),
    },
    partitions: {
      train: [...verified.partitions.train],
      evaluation: [...verified.partitions.evaluation],
      excluded: [...(verified.partitions.excluded ?? [])],
    },
    files: {
      'train.jsonl': { rows: result.trainRows.length, sha256: sha256(trainContent) },
      'evaluation.jsonl': { rows: result.evaluationRows.length, sha256: sha256(evaluationContent) },
    },
  };

  mkdirSync(outPath, { recursive: true });
  writeFileSync(join(outPath, 'train.jsonl'), trainContent);
  writeFileSync(join(outPath, 'evaluation.jsonl'), evaluationContent);
  writeFileSync(join(outPath, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');

  console.log(JSON.stringify({
    outDir: outPath,
    datasetDir,
    trainRows: result.trainRows.length,
    evaluationRows: result.evaluationRows.length,
    totalCounts,
    excludedBattles: result.excludedBattles,
  }, null, 2));
}

main();
