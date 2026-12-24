import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from 'vitest';
import {
  conditionalMoveProbability,
  fitReplyBaselines,
  gen9MoveUniverse,
  parseReplyModel,
  parseReplyRows,
  predictSwitchProbability,
  scoreReplies,
  scoreReplyJsonl,
  sha256Hex,
  type ReplyModel,
  type ReplyRow,
} from '../src/policies/reply-model.js';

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

function model(over: Partial<ReplyModel> = {}): ReplyModel {
  return parseReplyModel({
    version: 'reply-v1',
    trainSha256: 'a'.repeat(64),
    nFeatures: 2,
    trees: [treeA, treeB],
    ...over,
  });
}

function row(over: Partial<ReplyRow> = {}): ReplyRow {
  return {
    battleHash: 'b1', turn: 1, side: 'p2', x: [0, 2], y: 0,
    moveId: 'tackle', species: 'Pikachu', moveProbs: { tackle: 0.75, growl: 0.25 },
    ...over,
  };
}

const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));

const trainRows = (): ReplyRow[] => [
  row({ battleHash: 't1', y: 0, moveId: 'tackle', x: [0, 0] }),
  row({ battleHash: 't2', y: 0, moveId: 'tackle', x: [0, 0] }),
  row({ battleHash: 't3', y: 1, moveId: null, x: [0, 0] }),
  row({ battleHash: 't4', y: 1, moveId: null, x: [0, 0] }),
  row({ battleHash: 't5', y: 0, moveId: 'tackle', species: 'Bulbasaur', x: [0, 0] }),
  row({ battleHash: 't6', y: 0, moveId: 'tackle', species: 'Bulbasaur', x: [0, 0] }),
];

const evalRows = (): ReplyRow[] => [
  row({ battleHash: 'e1', y: 1, moveId: null, species: 'Pikachu', x: [0, 2] }),
  row({ battleHash: 'e2', y: 0, moveId: 'tackle', species: 'Pikachu', x: [1, 0] }),
  row({
    battleHash: 'e3', y: 0, moveId: 'splash', species: 'Bulbasaur', x: [1, 0],
    moveProbs: { tackle: 1 },
  }),
];

describe('XGBoost tree inference', () => {
  it('sums leaf values over trees with base_score 0.5 and applies the sigmoid', () => {
    // [0,2]: +2 (f0 yes) - 0.5 (f1 no) = 1.5 ; [1,0]: -1 + 0.5 = -0.5
    expect(predictSwitchProbability(model(), [0, 2])).toBeCloseTo(sigmoid(1.5), 12);
    expect(predictSwitchProbability(model(), [1, 0])).toBeCloseTo(sigmoid(-0.5), 12);
  });

  it('walks nested children by yes/no node ids', () => {
    const nested = parseReplyModel({
      version: 'reply-v1', trainSha256: 'b'.repeat(64), nFeatures: 1,
      trees: [{
        id: 0, split: 'f0', split_condition: 0.5, yes: 1, no: 2, missing: 1,
        children: [
          { id: 1, leaf: 0.25 },
          {
            id: 2, split: 'f0', split_condition: 1.5, yes: 3, no: 4, missing: 4,
            children: [{ id: 3, leaf: 3 }, { id: 4, leaf: -3 }],
          },
        ],
      }],
    });
    expect(predictSwitchProbability(nested, [0])).toBeCloseTo(sigmoid(0.25), 12);
    expect(predictSwitchProbability(nested, [1])).toBeCloseTo(sigmoid(3), 12);
    expect(predictSwitchProbability(nested, [2])).toBeCloseTo(sigmoid(-3), 12);
  });

  it('returns 0.5 for an empty tree ensemble', () => {
    expect(predictSwitchProbability(model({ trees: [] }), [5, 5])).toBeCloseTo(0.5, 12);
  });

  it('rejects wrong-length and non-finite feature vectors', () => {
    expect(() => predictSwitchProbability(model(), [1])).toThrow(/length/);
    expect(() => predictSwitchProbability(model(), [Number.NaN, 0])).toThrow(/finite/);
    expect(() => predictSwitchProbability(model(), [Infinity, 0])).toThrow(/finite/);
  });

  it('rejects malformed models', () => {
    expect(() => parseReplyModel({ version: 'v2', trainSha256: 'a'.repeat(64), nFeatures: 2, trees: [] })).toThrow(/version/);
    expect(() => parseReplyModel({ version: 'reply-v1', trainSha256: 'xyz', nFeatures: 2, trees: [] })).toThrow(/trainSha256/);
    expect(() => parseReplyModel({ version: 'reply-v1', trainSha256: 'a'.repeat(64), nFeatures: 0, trees: [] })).toThrow(/nFeatures/);
    expect(() => parseReplyModel({
      version: 'reply-v1', trainSha256: 'a'.repeat(64), nFeatures: 2,
      trees: [{ id: 0, split: 'f2', split_condition: 0.5, yes: 1, no: 2, missing: 1, children: [{ id: 1, leaf: 1 }, { id: 2, leaf: 0 }] }],
    })).toThrow(/f2|split/);
    expect(() => parseReplyModel({
      version: 'reply-v1', trainSha256: 'a'.repeat(64), nFeatures: 2,
      trees: [{ id: 0, split: 'f0', split_condition: 0.5, yes: 99, no: 2, missing: 1, children: [{ id: 1, leaf: 1 }, { id: 2, leaf: 0 }] }],
    })).toThrow(/yes/);
    expect(() => parseReplyModel({
      version: 'reply-v1', trainSha256: 'a'.repeat(64), nFeatures: 2,
      trees: [{ id: 0, split: 'f0', split_condition: 0.5, yes: 1, no: 2, missing: 1, children: [{ id: 1, leaf: 'x' }, { id: 2, leaf: 0 }] }],
    })).toThrow(/leaf/);
  });
});

describe('row and split validation', () => {
  it('parses JSONL, skipping blank lines', () => {
    const text = JSON.stringify(row()) + '\n\n' + JSON.stringify(row({ battleHash: 'b2', y: 1, moveId: null })) + '\n';
    expect(parseReplyRows(text)).toHaveLength(2);
  });

  it('rejects non-finite features, bad moveProbs and y/moveId inconsistencies', () => {
    const inf = JSON.stringify(row()).replace('"x":[0,2]', '"x":[1e999,2]');
    expect(() => parseReplyRows(inf)).toThrow(/finite/);
    expect(() => parseReplyRows(JSON.stringify(row({ moveId: 'tackle', y: 1 })))).toThrow(/moveId/);
    expect(() => parseReplyRows(JSON.stringify(row({ moveId: null, y: 0 })))).toThrow(/moveId/);
    expect(() => parseReplyRows(JSON.stringify(row({ moveProbs: { tackle: -0.5 } })))).toThrow(/moveProbs/);
    expect(() => parseReplyRows(JSON.stringify(row({ moveProbs: {} })))).toThrow(/moveProbs/);
    expect(() => parseReplyRows(JSON.stringify(row({ y: 2 as unknown as 0 })))) .toThrow(/y/);
  });

  it('rejects overlapping battle hashes and duplicate decisions within a split', () => {
    const overlapping = evalRows();
    overlapping[0] = row({ battleHash: 't1', y: 1, moveId: null });
    expect(() => scoreReplies({ trainRows: trainRows(), evaluationRows: overlapping, model: model() })).toThrow(/disjoint|overlap/);
    const dup = evalRows();
    dup.push(row({ battleHash: 'e1', y: 1, moveId: null, x: [0, 2] }));
    expect(() => scoreReplies({ trainRows: trainRows(), evaluationRows: dup, model: model() })).toThrow(/duplicate/);
  });

  it('rejects feature-length mismatch against the model and empty splits', () => {
    const bad = evalRows();
    bad[0] = row({ battleHash: 'e1', y: 1, moveId: null, x: [0] });
    expect(() => scoreReplies({ trainRows: trainRows(), evaluationRows: bad, model: model() })).toThrow(/nFeatures|length/);
    expect(() => scoreReplies({ trainRows: [], evaluationRows: evalRows(), model: model() })).toThrow(/train/);
    expect(() => scoreReplies({ trainRows: trainRows(), evaluationRows: [], model: model() })).toThrow(/evaluation/);
  });
});

describe('baselines and joint log loss', () => {
  it('fits Laplace-smoothed global and species-shrunk switch frequencies', () => {
    const base = fitReplyBaselines(trainRows());
    // global: (2 switches + 1) / (6 + 2) = 0.375
    expect(base.globalSwitchProbability).toBeCloseTo(0.375, 12);
    // Pikachu: (2 + 10*0.375) / (4 + 10); Bulbasaur: (0 + 10*0.375) / (2 + 10)
    expect(base.speciesSwitchProbabilities.Pikachu).toBeCloseTo(5.75 / 14, 12);
    expect(base.speciesSwitchProbabilities.Bulbasaur).toBeCloseTo(3.75 / 12, 12);
  });

  it('smooths conditional move probabilities over the whole universe, unseen moves included', () => {
    const u3 = ['tackle', 'growl', 'splash'];
    // beta = 0.01 uniform mixture: seen 0.99*0.75 + 0.01/3; unseen 0.01/3
    expect(conditionalMoveProbability({ tackle: 0.75, growl: 0.25 }, 'tackle', u3)).toBeCloseTo(0.99 * 0.75 + 0.01 / 3, 12);
    expect(conditionalMoveProbability({ tackle: 1 }, 'splash', u3)).toBeCloseTo(0.01 / 3, 12);
    // a larger universe dilutes the unseen-move mass
    expect(conditionalMoveProbability({ tackle: 1 }, 'splash', [...u3, 'fly'])).toBeCloseTo(0.01 / 4, 12);
  });

  it('reports joint switch-or-exact-move log loss with moveProbs shared across classifiers', () => {
    const report = scoreReplies({
      trainRows: trainRows(), evaluationRows: evalRows(), model: model(),
      moveUniverse: ['tackle', 'growl', 'splash'],
    });
    const pM = [sigmoid(1.5), sigmoid(-0.5), sigmoid(-0.5)];
    const pG = [0.375, 0.375, 0.375];
    const pS = [5.75 / 14, 5.75 / 14, 3.75 / 12];
    const cond = [0, 0.99 * 0.75 + 0.01 / 3, 0.01 / 3];
    const joint = (ps: number[]) => {
      const probs = [ps[0], (1 - ps[1]) * cond[1], (1 - ps[2]) * cond[2]];
      return -(Math.log(probs[0]) + Math.log(probs[1]) + Math.log(probs[2])) / 3;
    };
    expect(report.classifiers.model.jointLogLoss).toBeCloseTo(joint(pM), 10);
    expect(report.classifiers.global.jointLogLoss).toBeCloseTo(joint(pG), 10);
    expect(report.classifiers.species.jointLogLoss).toBeCloseTo(joint(pS), 10);
    expect(report.jointLogLoss.model).toBeCloseTo(joint(pM), 10);

    const expectedCond = -(Math.log(cond[1]) + Math.log(cond[2])) / 2;
    for (const name of ['model', 'global', 'species'] as const) {
      expect(report.classifiers[name].conditionalMoveLogLoss).toBeCloseTo(expectedCond, 10);
      expect(report.classifiers[name].switchLogLoss).not.toBeNull();
    }
    expect(report.conditionalMoveLogLoss).toBeCloseTo(expectedCond, 10);
    expect(report.evaluation).toEqual({ rows: 3, switches: 1, moves: 2 });
    expect(report.train.rows).toBe(6);
    expect(report.moveUniverseSize).toBe(3);
  });

  it('exposes the full unique Gen 9 dex move universe', () => {
    const universe = gen9MoveUniverse();
    expect(universe).toContain('tackle');
    expect(new Set(universe).size).toBe(universe.length);
    expect(universe.length).toBeGreaterThan(900);
  });
});

describe('train hash verification', () => {
  it('hashes train text with SHA-256 hex', () => {
    const text = '{"a":1}\n';
    expect(sha256Hex(text)).toBe(createHash('sha256').update(text).digest('hex'));
  });

  it('accepts matching and rejects mismatching train hashes in scoreReplyJsonl', () => {
    const trainText = trainRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    const evalText = evalRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    const good = parseReplyModel({
      version: 'reply-v1', trainSha256: sha256Hex(trainText), nFeatures: 2, trees: [treeA, treeB],
    });
    const report = scoreReplyJsonl({
      trainText, evaluationText: evalText, model: good, moveUniverse: ['tackle', 'growl', 'splash'],
    });
    expect(report.trainSha256).toBe(sha256Hex(trainText));

    const bad = parseReplyModel({
      version: 'reply-v1', trainSha256: '0'.repeat(64), nFeatures: 2, trees: [treeA, treeB],
    });
    expect(() => scoreReplyJsonl({
      trainText, evaluationText: evalText, model: bad, moveUniverse: ['tackle', 'growl', 'splash'],
    })).toThrow(/hash/);
  });
});

describe('CLI scorer', () => {
  it('writes a report and fails on train hash mismatch without writing one', () => {
    const dir = mkdtempSync(join(tmpdir(), 'reply-model-'));
    tmpDirs.push(dir);
    const trainText = trainRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    const evalText = evalRows().map(r => JSON.stringify(r)).join('\n') + '\n';
    writeFileSync(join(dir, 'train.jsonl'), trainText);
    writeFileSync(join(dir, 'evaluation.jsonl'), evalText);
    writeFileSync(join(dir, 'manifest.json'), JSON.stringify({ files: {
      'evaluation.jsonl': { sha256: sha256Hex(evalText) },
    }}));
    const script = join(root, 'scripts/score-replies.ts');
    const tsx = join(root, 'node_modules/.bin/tsx');
    const modelPath = join(dir, 'model.json');
    const reportPath = join(dir, 'report.json');
    writeFileSync(modelPath, JSON.stringify({
      version: 'reply-v1', trainSha256: sha256Hex(trainText), nFeatures: 2, trees: [treeA, treeB],
    }));

    execFileSync(tsx, [script, dir, modelPath, reportPath], { cwd: root, encoding: 'utf8' });
    const report = JSON.parse(readFileSync(reportPath, 'utf8'));
    expect(report.version).toBe('reply-v1');
    expect(report.trainSha256).toBe(sha256Hex(trainText));
    expect(Number.isFinite(report.classifiers.model.jointLogLoss)).toBe(true);
    expect(report.moveUniverseSize).toBeGreaterThan(900);
    const run = () => execFileSync(tsx, [script, dir, modelPath, reportPath], {stdio:'pipe'});
    writeFileSync(join(dir, 'evaluation.jsonl'), evalText + '\n');
    expect(run).toThrow(/evaluation hash mismatch/);
    writeFileSync(join(dir, 'evaluation.jsonl'), evalText);
    const original = JSON.parse(readFileSync(modelPath, 'utf8'));
    writeFileSync(modelPath, JSON.stringify({...original, parity:[0.123]}));
    expect(run).toThrow(/parity/);

    writeFileSync(modelPath, JSON.stringify({
      version: 'reply-v1', trainSha256: '0'.repeat(64), nFeatures: 2, trees: [treeA, treeB],
    }));
    const badReport = join(dir, 'bad-report.json');
    let stderr = '';
    try {
      execFileSync(tsx, [script, dir, modelPath, badReport], { cwd: root, encoding: 'utf8', stdio: 'pipe' });
    } catch (error) {
      stderr = String((error as { stderr?: unknown }).stderr ?? error);
    }
    expect(stderr).toMatch(/hash/);
  });
});

it('rounds inputs and exported thresholds to XGBoost float32 precision', () => {
  const fitted = model({trees: [{...treeA, split_condition: 0.100000001}]});
  expect(predictSwitchProbability(fitted, [0.1, 0])).toBeCloseTo(1 / (1 + Math.E));
});
