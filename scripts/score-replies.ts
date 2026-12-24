import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import {
  parseReplyModel,
  parseReplyRows,
  predictSwitchProbability,
  scoreReplies,
  sha256Hex,
} from '../src/policies/reply-model.js';

const USAGE = 'usage: npx tsx scripts/score-replies.ts <inputDir> <modelPath> <reportPath>';

function main(argv: string[]): void {
  if (argv.length !== 3) {
    console.error(USAGE);
    process.exit(2);
  }
  const [inputDir, modelPath, reportPath] = argv;
  const trainBytes = readFileSync(join(inputDir, 'train.jsonl'));
  const evaluationText = readFileSync(join(inputDir, 'evaluation.jsonl'), 'utf8');
  const artifact = JSON.parse(readFileSync(modelPath, 'utf8'));
  const model = parseReplyModel(artifact);
  const manifest = JSON.parse(readFileSync(join(inputDir, 'manifest.json'), 'utf8'));
  const evaluationSha256 = sha256Hex(evaluationText);
  if (evaluationSha256 !== manifest.files['evaluation.jsonl'].sha256) {
    throw new Error('evaluation hash mismatch');
  }

  const computedTrainSha256 = sha256Hex(trainBytes);
  if (computedTrainSha256 !== model.trainSha256) {
    throw new Error(
      `train hash mismatch: model trainSha256 ${model.trainSha256} != sha256(train.jsonl) ${computedTrainSha256}`,
    );
  }

  const trainRows = parseReplyRows(trainBytes.toString('utf8'), 'train.jsonl');
  if (artifact.params && artifact.params.base_score !== 0.5) throw new Error('Unsupported base score');
  const references: number[] = artifact.parity ?? [];
  if (artifact.device && references.length !== Math.min(64, trainRows.length)) {
    throw new Error('Missing Kaggle parity predictions');
  }
  const errors = references.map((p, i) => Math.abs(p - predictSwitchProbability(model, trainRows[i]!.x)));
  const maxParityError = errors.length ? Math.max(...errors) : null;
  if (maxParityError !== null && !(maxParityError <= 1e-6)) throw new Error('Kaggle parity failure');
  const report = scoreReplies({
    trainRows,
    evaluationRows: parseReplyRows(evaluationText, 'evaluation.jsonl'),
    model,
    computedTrainSha256,
  });

  const reportDir = dirname(reportPath);
  if (reportDir && reportDir !== '.') mkdirSync(reportDir, { recursive: true });
  writeFileSync(reportPath, JSON.stringify({ ...report, evaluationSha256, maxParityError }, null, 2) + '\n');
  console.log(
    `joint log loss model=${report.modelJointLogLoss.toFixed(6)}`
    + ` global=${report.globalJointLogLoss.toFixed(6)}`
    + ` species=${report.speciesJointLogLoss.toFixed(6)}`
    + ` (evaluation rows=${report.evaluation.rows}, train rows=${report.train.rows})`,
  );
}

try {
  main(process.argv.slice(2));
} catch (error) {
  console.error(`score-replies: ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}
