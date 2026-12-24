import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import {
  REPLIES_FEATURE_NAMES,
  extractReplies,
  verifyFrozenDataset,
  type RepliesCounts,
} from '../src/data/replies.js';

/**
 * Milestone 8A export: opponent-reply predictor inputs from the frozen
 * metagame dataset. Usage:
 *   npx tsx scripts/replies.ts <outDir> [--dataset <dir>] [--samples <n>]
 * Writes train.jsonl, evaluation.jsonl and manifest.json into <outDir>.
 * No model is trained here; the supervisor trains/evaluates downstream.
 */
const DEFAULT_DATASET = 'data/runs/metagame-2026-09-10-final';
const DEFAULT_SAMPLES = 32;

function parseArgs(argv: string[]): { outDir: string; dataset: string; samples: number } {
  const args = argv.slice(2);
  const outDir = args.find((a, i) => !a.startsWith('--') && (i === 0 || !args[i - 1]?.startsWith('--')));
  if (!outDir) {
    throw new Error('Usage: npx tsx scripts/replies.ts <outDir> [--dataset <dir>] [--samples <n>]');
  }
  const valueOf = (flag: string): string | undefined => {
    const idx = args.indexOf(flag);
    return idx >= 0 ? args[idx + 1] : undefined;
  };
  const samplesRaw = valueOf('--samples');
  const samples = samplesRaw === undefined ? DEFAULT_SAMPLES : Number(samplesRaw);
  if (!Number.isFinite(samples) || samples < 0) {
    throw new Error(`Invalid --samples value: ${samplesRaw}`);
  }
  return {
    outDir,
    dataset: valueOf('--dataset') ?? DEFAULT_DATASET,
    samples: Math.floor(samples),
  };
}

const sha256 = (s: string) => createHash('sha256').update(s).digest('hex');
const sumCounts = (a: RepliesCounts, b: RepliesCounts): RepliesCounts => {
  const out = { ...a };
  for (const k of Object.keys(b)) out[k] = (out[k] ?? 0) + b[k]!;
  return out;
};

function main(): void {
  const { outDir, dataset, samples } = parseArgs(process.argv);
  const datasetDir = resolve(process.cwd(), dataset);
  const outPath = resolve(process.cwd(), outDir);

  const verified = verifyFrozenDataset(datasetDir);
  const result = extractReplies(verified.records, verified.partitions, {
    prior: verified.prior,
    samples,
  });

  const toJsonl = (rows: typeof result.trainRows) =>
    rows.map((r) => JSON.stringify(r) + '\n').join('');
  const trainContent = toJsonl(result.trainRows);
  const evaluationContent = toJsonl(result.evaluationRows);

  const totalCounts = sumCounts(result.trainCounts, result.evaluationCounts);
  const manifest = {
    schemaVersion: 1,
    task: '8A opponent reply predictor inputs (no model trained)',
    datasetDir: dataset,
    cutoff: verified.partitions.cutoff ?? verified.manifest.cutoff ?? null,
    frozenManifestHashes: verified.manifest.hashes ?? {},
    verifiedFiles: verified.verifiedFiles,
    samplesPerRow: samples,
    labelDefinition:
      'y=1 voluntary pre-move switch by acting side this turn; y=0 move (moveId set). Forced/ambiguous (drag, replace, switch after a move/faint, cant, no observable action) rows are skipped and counted.',
    moveProbsDefinition:
      'P(move=m | actor chooses a move), marginalized over actor hidden sets sampled by sampleOpponentTeams from the predictor public-only preturn PlayerView observation; prior from the frozen dataset prior.json. Rows are retained even when the actual move has no predicted mass.',
    featureDefinition:
      'Fixed-order numeric features from public preturn PlayerView state only (see featureNames). No private requests, future lines, or hidden sets.',
    featureNames: [...REPLIES_FEATURE_NAMES],
    counts: {
      train: result.trainCounts,
      evaluation: result.evaluationCounts,
      total: totalCounts,
      excludedBattles: result.excludedBattles,
      totalBattles: verified.records.length,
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
    samplesPerRow: samples,
    trainRows: result.trainRows.length,
    evaluationRows: result.evaluationRows.length,
    totalCounts,
    excludedBattles: result.excludedBattles,
  }, null, 2));
}

main();
