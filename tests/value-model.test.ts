import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from 'vitest';
import {
  checkValueParity,
  parseValueModel,
  parseValueRows,
  predictValueProbability,
  predictWinProbability,
  scoreValueJsonl,
  scoreValues,
  sha256Hex,
  validateValueRow,
  VALUE_MODEL_VERSION,
  type ValueModel,
  type ValueRow,
} from '../src/policies/value-model.js';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const tmpDirs: string[] = [];
afterAll(() => {
  for (const dir of tmpDirs) rmSync(dir, { recursive: true, force: true });
});

const treeA = {
  id: 0, split: 'f0', split_condition: 0.5, yes: 1, no: 2, missing: 1,
  children: [{ id: 1, leaf: 2 }, { id: 2, leaf: -1 }],
};
const treeB = {
  id: 0, split: 'f1', split_condition: 1.5, yes: 1, no: 2, missing: 2,
  children: [{ id: 1, leaf: 0.5 }, { id: 2, leaf: -0.5 }],
};
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));
const EPS = 1e-15;
const clip = (p: number) => Math.min(Math.max(p, EPS), 1 - EPS);
const logLossOf = (ps: number[], ys: number[]) =>
  ps.reduce((sum, p, i) => sum - (ys[i]! * Math.log(clip(p)) + (1 - ys[i]!) * Math.log(clip(1 - p))), 0) / ps.length;
const brierOf = (ps: number[], ys: number[]) =>
  ps.reduce((sum, p, i) => sum + (p - ys[i]!) ** 2, 0) / ps.length;

function model(over: Partial<ValueModel> = {}): ValueModel {
  return parseValueModel({
    version: 'value-v1', trainSha256: 'a'.repeat(64), nFeatures: 2, trees: [treeA, treeB], ...over,
  });
}

function row(over: Partial<ValueRow> = {}): ValueRow {
  return {
    battleHash: 'b1', turn: 1, side: 'p1', x: [0, 2], y: 1, heuristic: 0.6, ...over,
  };
}

const trainRows = (): ValueRow[] => [
  row({ battleHash: 't1', y: 1, x: [0, 2], heuristic: 0.8, side: 'p1' }),
  row({ battleHash: 't2', y: 0, x: [1, 0], heuristic: 0.4, side: 'p1' }),
  row({ battleHash: 't3', y: 0.5, x: [0, 0], heuristic: 0.5, side: 'p2' }),
  row({ battleHash: 't4', y: 1, x: [1, 2], heuristic: 0.7, side: 'p2' }),
  row({ battleHash: 't5', y: 0, x: [0, 2], heuristic: 0.3, side: 'p1' }),
  row({ battleHash: 't6', y: 1, x: [1, 0], heuristic: 0.9, side: 'p2' }),
];

const evalRows = (): ValueRow[] => [
  row({ battleHash: 'e1', y: 1, x: [0, 2], heuristic: 0.8, side: 'p1' }),
  row({ battleHash: 'e2', y: 0, x: [1, 0], heuristic: 0.4, side: 'p1' }),
  row({ battleHash: 'e3', y: 0.5, x: [0, 0], heuristic: 0.5, side: 'p2' }),
  row({ battleHash: 'e4', y: 0, x: [1, 2], heuristic: 0.2, side: 'p2' }),
];

const evalPredictions = () => [sigmoid(1.5), sigmoid(-0.5), sigmoid(2.5), sigmoid(-1.5)];

describe('value model parsing and inference', () => {
  it('is versioned value-v1 and lowercases the train hash', () => {
    expect(VALUE_MODEL_VERSION).toBe('value-v1');
    const m = parseValueModel({ version: 'value-v1', trainSha256: 'A'.repeat(64), nFeatures: 2, trees: [] });
    expect(m.version).toBe('value-v1');
    expect(m.trainSha256).toBe('a'.repeat(64));
  });

  it('sums leaf values over XGBoost trees with base_score 0.5 and applies the sigmoid', () => {
    expect(predictValueProbability(model(), [0, 2])).toBeCloseTo(sigmoid(1.5), 12);
    expect(predictValueProbability(model(), [1, 0])).toBeCloseTo(sigmoid(-0.5), 12);
    expect(predictWinProbability(model(), [0, 2])).toBeCloseTo(sigmoid(1.5), 12);
  });

  it('returns 0.5 for an empty tree ensemble', () => {
    expect(predictValueProbability(model({ trees: [] }), [5, 5])).toBeCloseTo(0.5, 12);
  });

  it('guards the value-v1 version in parsing and inference', () => {
    expect(() => parseValueModel({ version: 'reply-v1', trainSha256: 'a'.repeat(64), nFeatures: 2, trees: [] })).toThrow(/value-v1/);
    expect(() => parseValueModel({ version: 'v2', trainSha256: 'a'.repeat(64), nFeatures: 2, trees: [] })).toThrow(/value-v1/);
    const replyShaped = { version: 'reply-v1', trainSha256: 'a'.repeat(64), nFeatures: 2, trees: [treeA, treeB] };
    expect(() => predictValueProbability(replyShaped as unknown as ValueModel, [0, 2])).toThrow(/value-v1/);
  });

  it('rejects malformed models via the shared reply tree validation', () => {
    expect(() => parseValueModel({ version: 'value-v1', trainSha256: 'xyz', nFeatures: 2, trees: [] })).toThrow(/trainSha256/);
    expect(() => parseValueModel({ version: 'value-v1', trainSha256: 'a'.repeat(64), nFeatures: 0, trees: [] })).toThrow(/nFeatures/);
    expect(() => parseValueModel({
      version: 'value-v1', trainSha256: 'a'.repeat(64), nFeatures: 2,
      trees: [{ id: 0, split: 'f2', split_condition: 0.5, yes: 1, no: 2, missing: 1, children: [{ id: 1, leaf: 1 }, { id: 2, leaf: 0 }] }],
    })).toThrow(/f2|split/);
    expect(() => parseValueModel({
      version: 'value-v1', trainSha256: 'a'.repeat(64), nFeatures: 2,
      trees: [{ id: 0, split: 'f0', split_condition: 0.5, yes: 1, no: 2, missing: 1, children: [{ id: 1, leaf: 'x' }, { id: 2, leaf: 0 }] }],
    })).toThrow(/leaf/);
  });

  it('rejects wrong-length and non-finite feature vectors', () => {
    expect(() => predictValueProbability(model(), [1])).toThrow(/length/);
    expect(() => predictValueProbability(model(), [Number.NaN, 0])).toThrow(/finite/);
    expect(() => predictValueProbability(model(), [Infinity, 0])).toThrow(/finite/);
  });
});

describe('value row validation', () => {
  it('parses JSONL skipping blank lines, including ties and both perspectives', () => {
    const text = JSON.stringify(row()) + '\n\n'
      + JSON.stringify(row({ battleHash: 'b2', side: 'p2', y: 0, heuristic: 0.4 })) + '\n'
      + JSON.stringify(row({ battleHash: 'b3', y: 0.5, heuristic: 0.5 })) + '\n';
    const rows = parseValueRows(text);
    expect(rows).toHaveLength(3);
    expect(rows[1]).toMatchObject({ side: 'p2', y: 0 });
    expect(rows[2]!.y).toBe(0.5);
  });

  it('rejects y outside {0, 0.5, 1} and heuristic outside [0, 1]', () => {
    expect(() => parseValueRows(JSON.stringify(row({ y: 2 as unknown as 0.5 })))).toThrow(/y/);
    expect(() => parseValueRows(JSON.stringify(row({ y: 0.25 as unknown as 0.5 })))).toThrow(/y/);
    expect(() => validateValueRow(row({ heuristic: -0.1 }))).toThrow(/heuristic/);
    expect(() => validateValueRow(row({ heuristic: 1.1 }))).toThrow(/heuristic/);
    expect(() => validateValueRow(row({ heuristic: Number.NaN }))).toThrow(/heuristic/);
    expect(() => validateValueRow(row({ heuristic: Infinity }))).toThrow(/heuristic/);
    const missing = { battleHash: 'b1', turn: 1, side: 'p1', x: [0, 2], y: 1 };
    expect(() => validateValueRow(missing)).toThrow(/heuristic/);
  });

  it('rejects bad battleHash, turn, side and non-finite features', () => {
    expect(() => validateValueRow(row({ battleHash: '' }))).toThrow(/battleHash/);
    expect(() => validateValueRow(row({ turn: -1 }))).toThrow(/turn/);
    expect(() => validateValueRow(row({ turn: 0.5 }))).toThrow(/turn/);
    expect(() => validateValueRow(row({ side: '' }))).toThrow(/side/);
    expect(() => validateValueRow(row({ x: [Number.NaN, 0] }))).toThrow(/finite/);
    const inf = JSON.stringify(row()).replace('"x":[0,2]', '"x":[1e999,2]');
    expect(() => parseValueRows(inf)).toThrow(/finite/);
  });
});

describe('split integrity', () => {
  it('rejects overlapping battle hashes across splits (both perspectives of a battle stay together)', () => {
    const overlapping = evalRows();
    overlapping[0] = row({ battleHash: 't1', y: 0, side: 'p2', heuristic: 0.2 });
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: overlapping, model: model() })).toThrow(/disjoint|overlap/);
  });

  it('rejects duplicate decisions within a split but allows the same turn from both sides', () => {
    const dup = evalRows();
    dup.push(row({ battleHash: 'e1', turn: 1, side: 'p1', y: 0, heuristic: 0.2 }));
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: dup, model: model() })).toThrow(/duplicate/);

    const both = evalRows();
    both.push(row({ battleHash: 'e1', turn: 1, side: 'p2', y: 0, x: [1, 0], heuristic: 0.2 }));
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: both, model: model() })).not.toThrow();
  });

  it('rejects feature-length mismatch against the model and empty splits', () => {
    const bad = evalRows();
    bad[0] = row({ battleHash: 'e1', y: 1, x: [0] });
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: bad, model: model() })).toThrow(/nFeatures|length/);
    expect(() => scoreValues({ trainRows: [], evaluationRows: evalRows(), model: model() })).toThrow(/train/);
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: [], model: model() })).toThrow(/evaluation/);
  });

  it('rejects invalid calibration and bootstrap options', () => {
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: evalRows(), model: model(), calibrationBins: 0 })).toThrow(/calibration/);
    expect(() => scoreValues({ trainRows: trainRows(), evaluationRows: evalRows(), model: model(), bootstrapReplicates: 0 })).toThrow(/bootstrap/);
  });
});

describe('held-out scoring', () => {
  it('reports Brier and log loss for model, constant 0.5 and heuristic, counting ties', () => {
    const report = scoreValues({
      trainRows: trainRows(), evaluationRows: evalRows(), model: model(),
      bootstrapReplicates: 500, bootstrapSeed: 42,
    });
    const ps = evalPredictions();
    const ys = [1, 0, 0.5, 0];
    const hs = [0.8, 0.4, 0.5, 0.2];
    const halves = [0.5, 0.5, 0.5, 0.5];

    expect(report.version).toBe('value-v1');
    expect(report.train).toEqual({ rows: 6, battles: 6, wins: 3, losses: 2, ties: 1 });
    expect(report.evaluation).toEqual({ rows: 4, battles: 4, wins: 1, losses: 2, ties: 1 });

    expect(report.metrics.model.brierScore).toBeCloseTo(brierOf(ps, ys), 12);
    expect(report.metrics.model.logLoss).toBeCloseTo(logLossOf(ps, ys), 12);
    expect(report.metrics.constant.brierScore).toBeCloseTo(brierOf(halves, ys), 12);
    expect(report.metrics.constant.logLoss).toBeCloseTo(Math.log(2), 12);
    expect(report.metrics.heuristic.brierScore).toBeCloseTo(brierOf(hs, ys), 12);
    expect(report.metrics.heuristic.logLoss).toBeCloseTo(logLossOf(hs, ys), 12);
    expect(report.brierScore.model).toBeCloseTo(brierOf(ps, ys), 12);
    expect(report.logLoss.heuristic).toBeCloseTo(logLossOf(hs, ys), 12);
  });

  it('reports equal-width calibration bins and ECE for the model', () => {
    const report = scoreValues({
      trainRows: trainRows(), evaluationRows: evalRows(), model: model(),
      bootstrapReplicates: 10, bootstrapSeed: 1,
    });
    const ps = evalPredictions();
    const ys = [1, 0, 0.5, 0];
    expect(report.calibration.bins).toHaveLength(10);
    // one row per nonempty bin: ECE is the mean absolute prediction error
    const expectedEce = ps.reduce((sum, p, i) => sum + Math.abs(p - ys[i]!), 0) / ps.length;
    expect(report.calibration.ece).toBeCloseTo(expectedEce, 12);
    const bin8 = report.calibration.bins[8]!;
    expect(bin8).toMatchObject({ bin: 8, count: 1 });
    expect(bin8.lower).toBeCloseTo(0.8, 12);
    expect(bin8.upper).toBeCloseTo(0.9, 12);
    expect(bin8.meanPredicted).toBeCloseTo(sigmoid(1.5), 12);
    expect(bin8.meanObserved).toBeCloseTo(1, 12);
    const bin0 = report.calibration.bins[0]!;
    expect(bin0.count).toBe(0);
    expect(bin0.meanPredicted).toBeNull();
    expect(bin0.meanObserved).toBeNull();
  });

  it('empty trees score exactly like the constant 0.5 baseline with zero-width bootstrap differences', () => {
    const report = scoreValues({
      trainRows: trainRows(), evaluationRows: evalRows(), model: model({ trees: [] }),
      bootstrapReplicates: 200, bootstrapSeed: 7,
    });
    expect(report.metrics.model.brierScore).toBeCloseTo(0.1875, 12);
    expect(report.metrics.model.logLoss).toBeCloseTo(Math.log(2), 12);
    expect(report.metrics.model).toEqual(report.metrics.constant);
    expect(report.calibration.ece).toBeCloseTo(0.125, 12);
    expect(report.calibration.bins[5]).toMatchObject({ count: 4 });
    expect(report.calibration.bins[5]!.meanPredicted).toBeCloseTo(0.5, 12);
    expect(report.calibration.bins[5]!.meanObserved).toBeCloseTo(0.375, 12);
    for (const diff of [
      report.bootstrap.differences.logLossModelMinusConstant,
      report.bootstrap.differences.brierScoreModelMinusConstant,
    ]) {
      expect(diff.estimate).toBeCloseTo(0, 12);
      expect(diff.ci95[0]).toBeCloseTo(0, 12);
      expect(diff.ci95[1]).toBeCloseTo(0, 12);
    }
    expect(report.bootstrap.differences.logLossModelMinusHeuristic.estimate)
      .toBeCloseTo(report.metrics.model.logLoss - report.metrics.heuristic.logLoss, 12);
  });

  it('paired bootstrap is by battle, seeded and reproducible, with estimates equal to metric differences', () => {
    const opts = {
      trainRows: trainRows(), evaluationRows: evalRows(), model: model(),
      bootstrapReplicates: 500, bootstrapSeed: 42,
    } as const;
    const a = scoreValues(opts);
    const b = scoreValues(opts);
    expect(a.bootstrap).toEqual(b.bootstrap);
    expect(a.bootstrap.unit).toBe('battleHash');
    expect(a.bootstrap.battles).toBe(4);
    expect(a.bootstrap.replicates).toBe(500);
    expect(a.bootstrap.seed).toBe(42);
    expect(a.bootstrap.confidenceLevel).toBe(0.95);
    const d = a.bootstrap.differences;
    expect(d.logLossModelMinusConstant.estimate)
      .toBeCloseTo(a.metrics.model.logLoss - a.metrics.constant.logLoss, 12);
    expect(d.logLossModelMinusHeuristic.estimate)
      .toBeCloseTo(a.metrics.model.logLoss - a.metrics.heuristic.logLoss, 12);
    expect(d.brierScoreModelMinusConstant.estimate)
      .toBeCloseTo(a.metrics.model.brierScore - a.metrics.constant.brierScore, 12);
    expect(d.brierScoreModelMinusHeuristic.estimate)
      .toBeCloseTo(a.metrics.model.brierScore - a.metrics.heuristic.brierScore, 12);
    for (const diff of Object.values(d)) {
      expect(diff.ci95[0]).toBeLessThanOrEqual(diff.ci95[1]);
      // clustering by battle with distinct battle outcomes gives a positive-width interval here
      expect(diff.ci95[1] - diff.ci95[0]).toBeGreaterThan(0);
    }
  });
});

describe('train hash and parity', () => {
  it('hashes train text with SHA-256 hex', () => {
    const text = '{"a":1}\n';
    expect(sha256Hex(text)).toBe(createHash('sha256').update(text).digest('hex'));
  });

  it('accepts matching and rejects mismatching train hashes in scoreValueJsonl', () => {
    const trainText = trainRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    const evalText = evalRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    const good = parseValueModel({
      version: 'value-v1', trainSha256: sha256Hex(trainText), nFeatures: 2, trees: [treeA, treeB],
    });
    const report = scoreValueJsonl({
      trainText, evaluationText: evalText, model: good, bootstrapReplicates: 10,
    });
    expect(report.trainSha256).toBe(sha256Hex(trainText));

    const bad = parseValueModel({
      version: 'value-v1', trainSha256: '0'.repeat(64), nFeatures: 2, trees: [treeA, treeB],
    });
    expect(() => scoreValueJsonl({
      trainText, evaluationText: evalText, model: bad, bootstrapReplicates: 10,
    })).toThrow(/hash/);
    expect(() => scoreValues({
      trainRows: trainRows(), evaluationRows: evalRows(), model: model(),
      computedTrainSha256: '0'.repeat(64),
    })).toThrow(/hash/);
  });

  it('checks the first-64 Kaggle parity predictions', () => {
    const margins = [1.5, -0.5, 2.5, -1.5, 1.5, -0.5];
    const references = margins.map(sigmoid);
    const max = checkValueParity(model(), trainRows(), references);
    expect(max).not.toBeNull();
    expect(max!).toBeLessThan(1e-9);
    expect(checkValueParity(model(), trainRows(), [])).toBeNull();
    expect(() => checkValueParity(model(), trainRows(), references.slice(0, 2), { require: true })).toThrow(/parity/);
    expect(() => checkValueParity(model(), trainRows(), [0.123])).toThrow(/parity/);
    expect(() => checkValueParity(model(), trainRows(), [...references, 0.5])).toThrow(/parity/);
    expect(() => checkValueParity(model(), trainRows(), [Number.NaN])).toThrow(/parity/);
  });
});

describe('CLI scorer', () => {
  it('writes a report, validates parity and hashes, and fails without writing on mismatch', () => {
    const dir = mkdtempSync(join(tmpdir(), 'value-model-'));
    tmpDirs.push(dir);
    const trainText = trainRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    const evalText = evalRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    writeFileSync(join(dir, 'train.jsonl'), trainText);
    writeFileSync(join(dir, 'evaluation.jsonl'), evalText);
    const script = join(root, 'scripts/score-value.ts');
    const tsx = join(root, 'node_modules/.bin/tsx');
    const modelPath = join(dir, 'model.json');
    const reportPath = join(dir, 'report.json');
    const base = {
      version: 'value-v1', trainSha256: sha256Hex(trainText), nFeatures: 2, trees: [treeA, treeB],
    };
    writeFileSync(modelPath, JSON.stringify(base));
    expect(() => execFileSync(tsx, [script, dir, modelPath, reportPath], { stdio: 'pipe' })).toThrow(/manifest/);
    writeFileSync(join(dir, 'manifest.json'), JSON.stringify({ files: {
      'train.jsonl': { sha256: sha256Hex(trainText) },
      'evaluation.jsonl': { sha256: sha256Hex(evalText) },
    }}));

    execFileSync(tsx, [script, dir, modelPath, reportPath], { cwd: root, encoding: 'utf8' });
    const report = JSON.parse(readFileSync(reportPath, 'utf8'));
    expect(report.version).toBe('value-v1');
    expect(report.trainSha256).toBe(sha256Hex(trainText));
    expect(report.evaluationSha256).toBe(sha256Hex(evalText));
    expect(report.maxParityError).toBeNull();
    expect(Number.isFinite(report.metrics.model.brierScore)).toBe(true);
    expect(Number.isFinite(report.calibration.ece)).toBe(true);
    expect(report.bootstrap.unit).toBe('battleHash');

    // manifest present: its evaluation hash must match
    writeFileSync(join(dir, 'manifest.json'), JSON.stringify({ files: {
      'train.jsonl': { sha256: sha256Hex(trainText) },
      'evaluation.jsonl': { sha256: '0'.repeat(64) },
    }}));
    expect(() => execFileSync(tsx, [script, dir, modelPath, reportPath], { stdio: 'pipe' }))
      .toThrow(/evaluation hash mismatch/);
    writeFileSync(join(dir, 'manifest.json'), JSON.stringify({ files: {
      'train.jsonl': { sha256: sha256Hex(trainText) },
      'evaluation.jsonl': { sha256: sha256Hex(evalText) },
    }}));

    // GPU artifact: correct parity for the first min(64, train) rows passes, wrong parity fails
    const margins = [1.5, -0.5, 2.5, -1.5, 1.5, -0.5];
    writeFileSync(modelPath, JSON.stringify({
      ...base, device: 'cuda', params: { base_score: 0.5 }, parity: margins.map(sigmoid),
    }));
    execFileSync(tsx, [script, dir, modelPath, reportPath], { cwd: root, encoding: 'utf8' });
    expect(JSON.parse(readFileSync(reportPath, 'utf8')).maxParityError).toBeLessThan(1e-9);

    const badParityReport = join(dir, 'bad-parity-report.json');
    writeFileSync(modelPath, JSON.stringify({ ...base, device: 'cuda', parity: [0.123] }));
    expect(() => execFileSync(tsx, [script, dir, modelPath, badParityReport], { stdio: 'pipe' }))
      .toThrow(/parity/);
    expect(existsSync(badParityReport)).toBe(false);

    writeFileSync(modelPath, JSON.stringify({ ...base, trainSha256: '0'.repeat(64) }));
    const badHashReport = join(dir, 'bad-hash-report.json');
    let stderr = '';
    try {
      execFileSync(tsx, [script, dir, modelPath, badHashReport], { cwd: root, encoding: 'utf8', stdio: 'pipe' });
    } catch (error) {
      stderr = String((error as { stderr?: unknown }).stderr ?? error);
    }
    expect(stderr).toMatch(/hash/);
    expect(existsSync(badHashReport)).toBe(false);

    writeFileSync(modelPath, JSON.stringify({ ...base, params: { base_score: 0.7 } }));
    expect(() => execFileSync(tsx, [script, dir, modelPath, badHashReport], { stdio: 'pipe' }))
      .toThrow(/base score/);
  });
});
