import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inflateSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';

const sha256Hex = (data: string | Buffer) => createHash('sha256').update(data).digest('hex');
const stateHashOf = (row: { x: number[]; actions: number[][] }) =>
  sha256Hex(Buffer.from(JSON.stringify([row.x, row.actions])));

type Row = { x: number[]; actions: number[][]; visits: number[]; value: number; battle: string };

const F = 46;
const A = 14;

function xVec(fill: number): number[] {
  const x = new Array(F).fill(0);
  x[0] = fill;
  return x;
}

function actionVec(fill: number): number[] {
  const a = new Array(A).fill(0);
  a[0] = fill;
  return a;
}

function makeRows(): Row[] {
  const rows: Row[] = [];
  const shared: Row = {
    x: xVec(999),
    actions: [actionVec(1), actionVec(2)],
    visits: [1, 1],
    value: 1,
    battle: '',
  };
  for (let b = 0; b < 24; b += 1) {
    const battle = `gen4-battle-${b}`;
    const uniqueCount = 1 + (b % 4);
    for (let r = 0; r < uniqueCount; r += 1) {
      rows.push({
        x: xVec(b * 10 + r + 1),
        actions: [actionVec(1), actionVec(2), actionVec(3)],
        visits: [2, 1, 0],
        value: (b + r) % 2,
        battle,
      });
    }
    rows.push({ ...shared, x: [...shared.x], actions: shared.actions.map((a) => [...a]), battle });
  }
  return rows;
}

function writeJsonl(dir: string, rows: Row[]): string {
  const path = join(dir, 'input.jsonl');
  writeFileSync(path, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
  return path;
}

function runGenerator(args: string[]): string {
  return execFileSync('python3', ['scripts/gen4.py', ...args], { encoding: 'utf8', stdio: 'pipe' });
}

function runGeneratorExpectFail(args: string[]): string {
  const result = spawnSync('python3', ['scripts/gen4.py', ...args], { encoding: 'utf8' });
  expect(result.status).not.toBe(0);
  return `${result.stderr}\n${result.stdout}`;
}

function withTempDir<T>(fn: (dir: string) => T): T {
  const dir = mkdtempSync(join(tmpdir(), 'gen4-'));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function decodePayload(notebookText: string): Record<string, unknown> {
  const match = notebookText.match(/payload = '([A-Za-z0-9+/=]+)'/);
  expect(match, 'notebook embeds a base64 payload').toBeTruthy();
  const inflated = inflateSync(Buffer.from(match![1], 'base64')).toString('utf8');
  return JSON.parse(inflated) as Record<string, unknown>;
}

type PayloadRow = {
  x: number[];
  actions: number[][];
  visits: number[];
  value: number;
  battleHash: string;
  stateHash: string;
};

function notebookSource(out: string): string {
  const notebook = JSON.parse(readFileSync(join(out, 'gen4.ipynb'), 'utf8')) as {
    cells: Array<{ source: string[] }>;
  };
  return notebook.cells.map((c) => c.source.join('')).join('\n');
}

describe('gen4 generator', () => {
  it('produces a CUDA-enforced notebook and meta without training locally', () => {
    withTempDir((dir) => {
      const rows = makeRows();
      const input = writeJsonl(dir, rows);
      const out = join(dir, 'model');
      runGenerator([input, out]);

      // Generator only packages; it never trains or writes model artifacts.
      expect(existsSync(join(out, 'gen4.ipynb'))).toBe(true);
      expect(existsSync(join(out, 'gen4.meta.json'))).toBe(true);
      expect(existsSync(join(out, 'neural.pt'))).toBe(false);
      expect(existsSync(join(out, 'neural.onnx'))).toBe(false);
      expect(existsSync(join(out, 'gen4.zip'))).toBe(false);

      const notebookText = readFileSync(join(out, 'gen4.ipynb'), 'utf8');
      const source = notebookSource(out);

      // CUDA enforced: a CPU run must fail loudly instead of silently training.
      expect(source).toContain('assert torch.cuda.is_available()');
      expect(source).toContain("torch.device('cuda')");

      // Same ONNX contract as scripts/neural.py.
      expect(source).toContain("input_names=['x', 'actions', 'mask']");
      expect(source).toContain("output_names=['policy', 'value']");
      expect(source).toContain('opset_version=17');
      expect(source).toContain('neural.onnx');
      expect(source).toContain('parity.json');

      // Value calibration: stronger regularization, whole-battle weighting,
      // target shrinkage toward 0.5, calibration-chosen output shrinkage.
      expect(source).toContain("weight_decay=float(config['weightDecay'])");
      expect(source).toContain('battle_weight');
      expect(source).toContain('0.5 + value_target_shrink * (raw_value - 0.5)');
      expect(source).toContain('class Gen4ShrunkValue');
      expect(source).toContain('0.5 + self.value_shrink * (value - 0.5)');
      expect(source).toContain('calibration_rows');
      expect(source).toContain('battle_weighted_brier');

      // Held-out predictions/metrics vs the 0.5 baseline, packed into gen4.zip.
      expect(source).toContain('heldout-predictions.jsonl');
      expect(source).toContain('heldout-metrics.json');
      expect(source).toContain('baseline05');
      expect(source).toContain('gen4.zip');
      for (const member of ['neural.pt', 'neural.onnx', 'parity.json', 'neural.json', 'heldout-predictions.jsonl', 'heldout-metrics.json']) {
        expect(source).toContain(member);
      }

      // No encoded state may cross splits (asserted inside the notebook too).
      expect(source).toContain('train_states');
      expect(source).toContain('calibration_states');
      expect(source).toContain('eval_states');

      // Raw battle ids never enter the notebook; only hashes do.
      for (const row of rows) expect(notebookText).not.toContain(row.battle);

      const payload = decodePayload(notebookText);
      const payloadRows = payload.rows as PayloadRow[];
      const evalBattles = payload.evalBattles as string[];
      const calibrationBattles = payload.calibrationBattles as string[];
      expect(evalBattles.length).toBeGreaterThanOrEqual(1);
      expect(calibrationBattles.length).toBeGreaterThanOrEqual(1);
      expect(new Set([...evalBattles, ...calibrationBattles]).size).toBe(
        evalBattles.length + calibrationBattles.length,
      );

      const splitOf = (r: PayloadRow) =>
        evalBattles.includes(r.battleHash)
          ? 'eval'
          : calibrationBattles.includes(r.battleHash)
            ? 'calibration'
            : 'train';
      const statesBySplit: Record<string, Set<string>> = { train: new Set(), calibration: new Set(), eval: new Set() };
      for (const r of payloadRows) {
        expect(r.battleHash).toMatch(/^[0-9a-f]{64}$/);
        expect(r.stateHash).toMatch(/^[0-9a-f]{64}$/);
        expect(r.stateHash).toBe(stateHashOf(r));
        expect(r.x).toHaveLength(F);
        for (const a of r.actions) expect(a).toHaveLength(A);
        statesBySplit[splitOf(r)].add(r.stateHash);
      }
      // Disjoint encoded states across every pair of splits.
      expect([...statesBySplit.train].filter((s) => statesBySplit.calibration.has(s))).toEqual([]);
      expect([...statesBySplit.train].filter((s) => statesBySplit.eval.has(s))).toEqual([]);
      expect([...statesBySplit.calibration].filter((s) => statesBySplit.eval.has(s))).toEqual([]);

      const meta = JSON.parse(readFileSync(join(out, 'gen4.meta.json'), 'utf8')) as Record<string, unknown>;
      expect(meta.version).toBe('gen4-v1');
      expect(meta.inputRows).toBe(rows.length);
      expect(meta.rows).toBe(payloadRows.length);
      expect(meta.battles).toBe(24);
      expect(meta.nFeatures).toBe(F);
      expect(meta.nActionFeatures).toBe(A);
      expect(meta.inputSha256).toBe(sha256Hex(readFileSync(input)));
      expect(meta.trainSha256).toMatch(/^[0-9a-f]{64}$/);
      const split = meta.split as Record<string, number>;
      expect(split.trainBattles + split.calibrationBattles + split.evalBattles).toBe(24);
      expect(split.trainRows + split.calibrationRows + split.evalRows).toBe(payloadRows.length);
      expect(split.evalRows).toBeGreaterThanOrEqual(1);
      expect(split.calibrationRows).toBeGreaterThanOrEqual(1);
      // The shared fixture row was decontaminated out of calibration/eval.
      expect(split.droppedCalibrationRows).toBeGreaterThanOrEqual(1);
      expect(split.droppedEvalRows).toBeGreaterThanOrEqual(1);
      expect(split.droppedRows).toBe(split.droppedCalibrationRows + split.droppedEvalRows);
      expect(meta.rows as number).toBe((meta.inputRows as number) - split.droppedRows);
    });
  });

  it('is deterministic for the same input and config', () => {
    withTempDir((dir) => {
      const input = writeJsonl(dir, makeRows());
      const outA = join(dir, 'a');
      const outB = join(dir, 'b');
      runGenerator([input, outA, '--epochs', '3', '--weight-decay', '0.02']);
      runGenerator([input, outB, '--epochs', '3', '--weight-decay', '0.02']);
      expect(readFileSync(join(outA, 'gen4.ipynb'))).toEqual(readFileSync(join(outB, 'gen4.ipynb')));
      expect(readFileSync(join(outA, 'gen4.meta.json'))).toEqual(readFileSync(join(outB, 'gen4.meta.json')));

      const meta = JSON.parse(readFileSync(join(outA, 'gen4.meta.json'), 'utf8')) as {
        config: Record<string, unknown>;
      };
      expect(meta.config.epochs).toBe(3);
      expect(meta.config.weightDecay).toBe(0.02);
      expect(typeof meta.config.valueTargetShrink).toBe('number');
    });
  });

  it('rejects rows outside the 46/14 contract', () => {
    withTempDir((dir) => {
      const rows = makeRows();
      const badX = rows.map((r, i) => (i === 0 ? { ...r, x: r.x.slice(0, 45) } : r));
      expect(runGeneratorExpectFail([writeJsonl(dir, badX), join(dir, 'o1')])).toMatch(/46/);

      const badA = rows.map((r, i) =>
        i === 0 ? { ...r, actions: r.actions.map((a) => a.slice(0, 13)) } : r,
      );
      expect(runGeneratorExpectFail([writeJsonl(dir, badA), join(dir, 'o2')])).toMatch(/14/);
    });
  });

  it('rejects fewer than three battles (train/calibration/heldout need one each)', () => {
    withTempDir((dir) => {
      const rows = makeRows().filter((r) => r.battle === 'gen4-battle-0' || r.battle === 'gen4-battle-1');
      expect(runGeneratorExpectFail([writeJsonl(dir, rows), join(dir, 'out')])).toMatch(/at least 3 battles/);
    });
  });

  it('rejects a missing input file', () => {
    withTempDir((dir) => {
      expect(runGeneratorExpectFail([join(dir, 'absent.jsonl'), join(dir, 'out')])).toMatch(/not found/);
    });
  });
});

describe('gen4 --pack', () => {
  const members = [
    'neural.pt',
    'neural.onnx',
    'parity.json',
    'neural.json',
    'heldout-predictions.jsonl',
    'heldout-metrics.json',
  ];

  function zipMembers(dir: string): string[] {
    const script = "import sys,zipfile;print('\\n'.join(sorted(zipfile.ZipFile(sys.argv[1]).namelist())))";
    const out = execFileSync('python3', ['-c', script, join(dir, 'gen4.zip')], { encoding: 'utf8' });
    return out.split('\n').filter(Boolean);
  }

  it('zips exactly the six required artifacts', () => {
    withTempDir((dir) => {
      const model = join(dir, 'model');
      mkdirSync(model);
      for (const m of members) writeFileSync(join(model, m), `dummy-${m}`);
      runGenerator(['--pack', model]);
      expect(zipMembers(model)).toEqual([...members].sort());
    });
  });

  it('refuses to pack when a required artifact is missing', () => {
    withTempDir((dir) => {
      const model = join(dir, 'model');
      mkdirSync(model);
      for (const m of members) {
        if (m !== 'heldout-metrics.json') writeFileSync(join(model, m), `dummy-${m}`);
      }
      expect(runGeneratorExpectFail(['--pack', model])).toMatch(/heldout-metrics\.json/);
      expect(existsSync(join(model, 'gen4.zip'))).toBe(false);
    });
  });
});
