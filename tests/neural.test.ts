import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inflateSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';

const sha256Hex = (data: string | Buffer) => createHash('sha256').update(data).digest('hex');

type Row = {
  x: number[];
  actions: number[][];
  visits: number[];
  value: number;
  battle: string;
};

const validRows: Row[] = [
  { x: [1, 0.5], actions: [[1, 0], [0, 1], [0.5, 0.5]], visits: [3, 1, 0], value: 0.75, battle: 'alpha-secret' },
  { x: [0, 1], actions: [[0, 1], [1, 1]], visits: [0, 2], value: 0.25, battle: 'beta-secret' },
  { x: [-1, 2], actions: [[2, 0]], visits: [5], value: 1, battle: 'gamma-secret' },
  { x: [0.5, -0.5], actions: [[1, 2], [2, 1]], visits: [1, 1], value: 0, battle: 'alpha-secret' },
];

function writeJsonl(dir: string, lines: string[]): string {
  const path = join(dir, 'input.jsonl');
  writeFileSync(path, lines.join('\n') + '\n');
  return path;
}

function runGenerator(args: string[]): string {
  return execFileSync('python3', ['scripts/neural.py', ...args], { encoding: 'utf8', stdio: 'pipe' });
}

function withTempDir<T>(fn: (dir: string) => T): T {
  const dir = mkdtempSync(join(tmpdir(), 'neural-'));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** Decode the self-contained payload embedded in the generated notebook. */
function decodePayload(notebookText: string): Record<string, unknown> {
  const match = notebookText.match(/payload = '([A-Za-z0-9+/=]+)'/);
  expect(match, 'notebook embeds a base64 payload').toBeTruthy();
  const inflated = inflateSync(Buffer.from(match![1], 'base64')).toString('utf8');
  return JSON.parse(inflated) as Record<string, unknown>;
}

function hasTorch(python: string): boolean {
  const result = spawnSync(python, ['-c', 'import torch'], { encoding: 'utf8' });
  return result.status === 0;
}

const TRAIN_PYTHON = process.env.NEURAL_PYTHON ?? 'python3';
const torchAvailable = hasTorch(TRAIN_PYTHON);

it('packages validated rows into a self-contained masked policy/value notebook and meta', () => {
  withTempDir((dir) => {
    const input = writeJsonl(dir, validRows.map((r) => JSON.stringify(r)));
    const out = join(dir, 'out');
    runGenerator([input, out]);

    const notebookText = readFileSync(join(out, 'neural.ipynb'), 'utf8');
    const notebook = JSON.parse(notebookText) as { cells: Array<{ source: string[] }> };
    expect(notebook.cells.length).toBeGreaterThan(0);
    const source = notebook.cells.map((c) => c.source.join('')).join('\n');

    // Torch masked policy/value training with the ONNX contract names.
    expect(source).toContain('import torch');
    expect(source).toContain('NeuralPolicyValue');
    expect(source).toContain("'mask'");
    expect(source).toContain('torch.onnx.export');
    expect(source).toContain("input_names=['x', 'actions', 'mask']");
    expect(source).toContain("output_names=['policy', 'value']");
    expect(source).toContain('dynamic_axes');
    expect(source).toContain('neural.onnx');
    expect(source).toContain('parity.json');
    expect(source).toContain('trainSha256');

    // Raw battle ids never enter the notebook; only their hashes group the split.
    for (const row of validRows) expect(notebookText).not.toContain(row.battle);

    const payload = decodePayload(notebookText);
    const rows = payload.rows as Array<Record<string, unknown>>;
    expect(rows).toHaveLength(validRows.length);
    expect(rows[0].x).toEqual(validRows[0].x);
    expect(rows[0].actions).toEqual(validRows[0].actions);
    expect(rows[0].visits).toEqual(validRows[0].visits);
    expect(rows[0].value).toBe(validRows[0].value);
    expect(rows[0].battleHash).toMatch(/^[0-9a-f]{64}$/);
    expect(rows[0].battleHash).toBe(sha256Hex('alpha-secret'));
    expect(payload.previous).toBeNull();

    // Grouped split: eval battles are whole battles, disjoint from train.
    const evalBattles = payload.evalBattles as string[];
    const trainHashes = new Set(rows.map((r) => r.battleHash as string));
    for (const hash of evalBattles) expect(trainHashes.has(hash)).toBe(true);
    expect(evalBattles.length).toBe(1);

    const meta = JSON.parse(readFileSync(join(out, 'neural.meta.json'), 'utf8')) as Record<string, unknown>;
    expect(meta.version).toBe('neural-v1');
    expect(meta.rows).toBe(validRows.length);
    expect(meta.battles).toBe(3);
    expect(meta.nFeatures).toBe(2);
    expect(meta.nActionFeatures).toBe(2);
    expect(meta.maxActions).toBe(3);
    expect(meta.inputSha256).toBe(sha256Hex(readFileSync(input)));
    expect(meta.trainSha256).toMatch(/^[0-9a-f]{64}$/);
    const split = meta.split as Record<string, number>;
    expect(split.battles).toBe(3);
    expect(split.evalBattles).toBe(1);
    expect(split.trainRows + split.evalRows).toBe(validRows.length);
    expect(split.evalRows).toBeGreaterThanOrEqual(1);
  });
});

it('is deterministic: same input and config produce identical notebook and meta bytes', () => {
  withTempDir((dir) => {
    const input = writeJsonl(dir, validRows.map((r) => JSON.stringify(r)));
    const outA = join(dir, 'a');
    const outB = join(dir, 'b');
    runGenerator([input, outA, '--epochs', '3', '--hidden', '32']);
    runGenerator([input, outB, '--epochs', '3', '--hidden', '32']);
    expect(readFileSync(join(outA, 'neural.ipynb'))).toEqual(readFileSync(join(outB, 'neural.ipynb')));
    expect(readFileSync(join(outA, 'neural.meta.json'))).toEqual(readFileSync(join(outB, 'neural.meta.json')));

    const meta = JSON.parse(readFileSync(join(outA, 'neural.meta.json'), 'utf8')) as {
      config: Record<string, unknown>;
    };
    expect(meta.config.epochs).toBe(3);
    expect(meta.config.hidden).toBe(32);
  });
});

it('embeds optional previous weights for iterative training and records their hash', () => {
  withTempDir((dir) => {
    const input = writeJsonl(dir, validRows.map((r) => JSON.stringify(r)));
    const previous = join(dir, 'previous.pt');
    const previousBytes = Buffer.from('fake-but-opaque-previous-weights');
    writeFileSync(previous, previousBytes);
    const out = join(dir, 'out');
    runGenerator([input, out, '--previous-weights', previous]);

    const meta = JSON.parse(readFileSync(join(out, 'neural.meta.json'), 'utf8')) as {
      previousSha256: string | null;
      previousBytes: number;
    };
    expect(meta.previousSha256).toBe(sha256Hex(previousBytes));
    expect(meta.previousBytes).toBe(previousBytes.length);

    const payload = decodePayload(readFileSync(join(out, 'neural.ipynb'), 'utf8'));
    const embedded = payload.previous as { sha256: string; payload: string };
    expect(embedded.sha256).toBe(sha256Hex(previousBytes));
    expect(inflateSync(Buffer.from(embedded.payload, 'base64'))).toEqual(previousBytes);

    const source = (
      JSON.parse(readFileSync(join(out, 'neural.ipynb'), 'utf8')) as { cells: Array<{ source: string[] }> }
    ).cells.map((c) => c.source.join('')).join('\n');
    expect(source).toContain('previous');
    expect(source).toContain('load_state_dict');
  });
});

it('keeps every row in train when there is a single battle', () => {
  withTempDir((dir) => {
    const rows = validRows.map((r) => ({ ...r, battle: 'only-battle' }));
    const input = writeJsonl(dir, rows.map((r) => JSON.stringify(r)));
    const out = join(dir, 'out');
    runGenerator([input, out]);
    const meta = JSON.parse(readFileSync(join(out, 'neural.meta.json'), 'utf8')) as {
      split: Record<string, number>;
    };
    expect(meta.split.evalBattles).toBe(0);
    expect(meta.split.evalRows).toBe(0);
    expect(meta.split.trainRows).toBe(rows.length);
  });
});

describe('validation', () => {
  const base = validRows[1];
  const cases: Array<{ name: string; lines: string[]; pattern: RegExp }> = [
    {
      name: 'ragged x',
      lines: [JSON.stringify(validRows[0]), JSON.stringify({ ...base, x: [1, 2, 3] })],
      pattern: /x/,
    },
    {
      name: 'ragged action features',
      lines: [JSON.stringify(validRows[0]), JSON.stringify({ ...base, actions: [[1, 2, 3]] })],
      pattern: /actions/,
    },
    {
      name: 'visits length mismatch',
      lines: [JSON.stringify({ ...base, visits: [1] })],
      pattern: /visits/,
    },
    {
      name: 'negative visits',
      lines: [JSON.stringify({ ...base, visits: [-1, 2] })],
      pattern: /visits/,
    },
    {
      name: 'zero-sum visits',
      lines: [JSON.stringify({ ...base, visits: [0, 0] })],
      pattern: /visits/,
    },
    {
      name: 'value above 1',
      lines: [JSON.stringify({ ...base, value: 1.5 })],
      pattern: /value/,
    },
    {
      name: 'value below 0',
      lines: [JSON.stringify({ ...base, value: -0.1 })],
      pattern: /value/,
    },
    {
      name: 'boolean value',
      lines: ['{"x":[0,1],"actions":[[0,1]],"visits":[1],"value":true,"battle":"b"}'],
      pattern: /value/,
    },
    {
      name: 'empty actions',
      lines: [JSON.stringify({ ...base, actions: [], visits: [] })],
      pattern: /actions|visits/,
    },
    {
      name: 'empty x',
      lines: [JSON.stringify({ ...base, x: [] })],
      pattern: /x/,
    },
    {
      name: 'non-finite feature',
      lines: ['{"x":[NaN,1],"actions":[[0,1]],"visits":[1],"value":0.5,"battle":"b"}'],
      pattern: /finite|x/,
    },
    {
      name: 'missing battle',
      lines: ['{"x":[0,1],"actions":[[0,1]],"visits":[1],"value":0.5}'],
      pattern: /battle/,
    },
    {
      name: 'empty battle',
      lines: [JSON.stringify({ ...base, battle: '' })],
      pattern: /battle/,
    },
    {
      name: 'missing visits',
      lines: ['{"x":[0,1],"actions":[[0,1]],"value":0.5,"battle":"b"}'],
      pattern: /visits/,
    },
    {
      name: 'empty file',
      lines: [],
      pattern: /row|empty/i,
    },
  ];

  for (const testCase of cases) {
    it(`rejects ${testCase.name}`, () => {
      withTempDir((dir) => {
        const input = writeJsonl(dir, testCase.lines);
        expect(() => runGenerator([input, join(dir, 'out')])).toThrow(testCase.pattern);
      });
    });
  }

  it('rejects a missing previous-weights file', () => {
    withTempDir((dir) => {
      const input = writeJsonl(dir, validRows.map((r) => JSON.stringify(r)));
      expect(() =>
        runGenerator([input, join(dir, 'out'), '--previous-weights', join(dir, 'absent.pt')]),
      ).toThrow(/previous/i);
    });
  });
});

describe.skipIf(!torchAvailable)('notebook training code (local torch)', () => {
  it('trains on CPU, masks illegal actions, and writes parity fixtures', () => {
    withTempDir((dir) => {
      const input = writeJsonl(dir, validRows.map((r) => JSON.stringify(r)));
      const out = join(dir, 'out');
      runGenerator([input, out, '--epochs', '2', '--hidden', '16', '--batch-size', '2']);

      const notebook = JSON.parse(readFileSync(join(out, 'neural.ipynb'), 'utf8')) as {
        cells: Array<{ source: string[] }>;
      };
      const script = join(dir, 'train.py');
      writeFileSync(script, notebook.cells.map((c) => c.source.join('')).join('\n'));

      const trainOut = join(dir, 'train-out');
      execFileSync(TRAIN_PYTHON, [script], {
        encoding: 'utf8',
        stdio: 'pipe',
        env: { ...process.env, NEURAL_OUT_DIR: trainOut, NEURAL_SKIP_ONNX: '1' },
        timeout: 180_000,
      });

      expect(existsSync(join(trainOut, 'neural.pt'))).toBe(true);
      const parity = JSON.parse(readFileSync(join(trainOut, 'parity.json'), 'utf8')) as {
        version: number;
        cases: Array<{ x: number[]; actions: number[][]; policy: number[]; value: number }>;
      };
      expect(parity.version).toBe(1);
      expect(parity.cases).toHaveLength(validRows.length);
      for (const [index, testCase] of parity.cases.entries()) {
        expect(testCase.x).toEqual(validRows[index].x);
        expect(testCase.actions).toEqual(validRows[index].actions);
        expect(testCase.policy).toHaveLength(validRows[index].actions.length);
        expect(testCase.policy.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
        for (const p of testCase.policy) expect(p).toBeGreaterThanOrEqual(0);
        expect(testCase.value).toBeGreaterThanOrEqual(0);
        expect(testCase.value).toBeLessThanOrEqual(1);
      }

      const meta = JSON.parse(readFileSync(join(trainOut, 'neural.json'), 'utf8')) as Record<string, unknown>;
      expect(meta.onnxExported).toBe(false);
      expect(typeof meta.device).toBe('string');
    });
  }, 240_000);
});
