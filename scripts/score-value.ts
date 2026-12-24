import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import {
  checkValueParity,
  parseValueModel,
  parseValueRows,
  scoreValues,
  sha256Hex,
} from '../src/policies/value-model.js';

const USAGE = 'usage: npx tsx scripts/score-value.ts <inputDir> <modelPath> <reportPath>';

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

function checkManifestHashes(inputDir: string, hashes: Record<string, string>): void {
  const manifestPath = join(inputDir, 'manifest.json');
  if (!existsSync(manifestPath)) throw new Error("Missing value manifest");
  const manifest: unknown = JSON.parse(readFileSync(manifestPath, 'utf8'));
  if (!isRecord(manifest) || !isRecord(manifest.files)) throw new Error("Invalid value manifest");
  for (const [file, computed] of Object.entries(hashes)) {
    const entry = manifest.files[file];
    if (!isRecord(entry) || typeof entry.sha256 !== 'string') {
      throw new Error(`manifest ${file} entry must carry a sha256`);
    }
    if (entry.sha256.toLowerCase() !== computed) {
      throw new Error(file === 'evaluation.jsonl' ? 'evaluation hash mismatch' : 'train hash mismatch in manifest');
    }
  }
}

function main(argv: string[]): void {
  if (argv.length !== 3) {
    console.error(USAGE);
    process.exit(2);
  }
  const [inputDir, modelPath, reportPath] = argv;
  const trainBytes = readFileSync(join(inputDir, 'train.jsonl'));
  const evaluationBytes = readFileSync(join(inputDir, 'evaluation.jsonl'));
  const artifact = JSON.parse(readFileSync(modelPath, 'utf8'));
  const model = parseValueModel(artifact);
  if (artifact.params && artifact.params.base_score !== 0.5) throw new Error('Unsupported base score');

  const computedTrainSha256 = sha256Hex(trainBytes);
  if (computedTrainSha256 !== model.trainSha256) {
    throw new Error(
      `train hash mismatch: model trainSha256 ${model.trainSha256} != sha256(train.jsonl) ${computedTrainSha256}`,
    );
  }
  const evaluationSha256 = sha256Hex(evaluationBytes);
  checkManifestHashes(inputDir, {
    'train.jsonl': computedTrainSha256,
    'evaluation.jsonl': evaluationSha256,
  });

  const trainRows = parseValueRows(trainBytes.toString('utf8'), 'train.jsonl');
  const references: number[] = artifact.parity ?? [];
  const maxParityError = checkValueParity(model, trainRows, references, {
    require: Boolean(artifact.device),
  });

  const report = scoreValues({
    trainRows,
    evaluationRows: parseValueRows(evaluationBytes.toString('utf8'), 'evaluation.jsonl'),
    model,
    computedTrainSha256,
  });

  const reportDir = dirname(reportPath);
  if (reportDir && reportDir !== '.') mkdirSync(reportDir, { recursive: true });
  writeFileSync(reportPath, JSON.stringify({ ...report, evaluationSha256, maxParityError }, null, 2) + '\n');
  console.log(
    `value log loss model=${report.metrics.model.logLoss.toFixed(6)}`
    + ` constant=${report.metrics.constant.logLoss.toFixed(6)}`
    + ` heuristic=${report.metrics.heuristic.logLoss.toFixed(6)}`
    + ` Brier model=${report.metrics.model.brierScore.toFixed(6)}`
    + ` (evaluation rows=${report.evaluation.rows}, train rows=${report.train.rows})`,
  );
}

try {
  main(process.argv.slice(2));
} catch (error) {
  console.error(`score-value: ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}
