/**
 * Streaming action-collision diagnostic for neural rollout rows (GEN5 5A.2).
 *
 * For each row, remove only the two slot columns from the 14 action
 * features and report how often two candidates in the same subset become
 * indistinguishable: non-Tera moves, and switches. A collision is a
 * representation duplicate, not a measured wrong choice.
 *
 * Usage:
 *   npx tsx scripts/gen5-collisions.ts <search.jsonl> [out.json]
 *
 * Prints the JSON report, or writes it to out.json and prints a summary.
 * The input is streamed line by line; malformed lines are counted, not fatal.
 */
import { createReadStream, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { ACTION_DIM, ACTION_FEATURE_NAMES } from '../src/policies/neural-features.js';

const KIND_MOVE = ACTION_FEATURE_NAMES.indexOf('kind_move');
const KIND_SWITCH = ACTION_FEATURE_NAMES.indexOf('kind_switch');
const IS_TERA = ACTION_FEATURE_NAMES.indexOf('is_tera');

export const REMOVED_SLOT_INDICES: readonly number[] = [
  ACTION_FEATURE_NAMES.indexOf('move_slot_scaled'),
  ACTION_FEATURE_NAMES.indexOf('switch_slot_scaled'),
];
const REMOVED = new Set(REMOVED_SLOT_INDICES);

export function actionCollisionKey(row: readonly number[]): string {
  return row.filter((_, i) => !REMOVED.has(i)).join(',');
}

export interface CollisionSubset {
  eligibleRows: number;
  collisionRows: number;
  collisionRate: number | null;
}

export interface Gen5CollisionReport {
  source: string;
  actionDim: number;
  removedSlotIndices: number[];
  removedSlotNames: string[];
  totalRows: number;
  validRows: number;
  invalidRows: number;
  nonTeraMoves: CollisionSubset;
  switches: CollisionSubset;
}

function hasCollision(rows: readonly (readonly number[])[]): boolean {
  const seen = new Set<string>();
  for (const row of rows) {
    const key = actionCollisionKey(row);
    if (seen.has(key)) return true;
    seen.add(key);
  }
  return false;
}

function isValidActions(value: unknown): value is number[][] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every(
      row =>
        Array.isArray(row) &&
        row.length === ACTION_DIM &&
        row.every(v => typeof v === 'number' && Number.isFinite(v)),
    )
  );
}

export async function analyzeSearchJsonl(source: string): Promise<Gen5CollisionReport> {
  const report: Gen5CollisionReport = {
    source,
    actionDim: ACTION_DIM,
    removedSlotIndices: [...REMOVED_SLOT_INDICES],
    removedSlotNames: REMOVED_SLOT_INDICES.map(i => ACTION_FEATURE_NAMES[i]!),
    totalRows: 0,
    validRows: 0,
    invalidRows: 0,
    nonTeraMoves: { eligibleRows: 0, collisionRows: 0, collisionRate: null },
    switches: { eligibleRows: 0, collisionRows: 0, collisionRate: null },
  };

  const lines = createInterface({
    input: createReadStream(source, { encoding: 'utf8' }),
    crlfDelay: Infinity,
  });

  for await (const line of lines) {
    if (!line.trim()) continue;
    report.totalRows++;
    let actions: number[][] | undefined;
    try {
      const parsed: unknown = JSON.parse(line);
      if (parsed !== null && typeof parsed === 'object' && 'actions' in parsed) {
        const candidate = (parsed as { actions: unknown }).actions;
        if (isValidActions(candidate)) actions = candidate;
      }
    } catch {
      actions = undefined;
    }
    if (!actions) {
      report.invalidRows++;
      continue;
    }
    report.validRows++;

    const moves = actions.filter(r => r[KIND_MOVE] === 1 && r[IS_TERA] === 0);
    if (moves.length >= 2) {
      report.nonTeraMoves.eligibleRows++;
      if (hasCollision(moves)) report.nonTeraMoves.collisionRows++;
    }
    const switches = actions.filter(r => r[KIND_SWITCH] === 1);
    if (switches.length >= 2) {
      report.switches.eligibleRows++;
      if (hasCollision(switches)) report.switches.collisionRows++;
    }
  }

  for (const subset of [report.nonTeraMoves, report.switches]) {
    subset.collisionRate =
      subset.eligibleRows > 0 ? subset.collisionRows / subset.eligibleRows : null;
  }
  return report;
}

export async function main(argv: readonly string[] = process.argv.slice(2)): Promise<number> {
  const [source, outPath] = argv;
  if (!source || argv.length > 2) {
    console.error('usage: gen5-collisions.ts <search.jsonl> [out.json]');
    return 2;
  }
  const report = await analyzeSearchJsonl(source);
  if (outPath) {
    writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`);
    console.log(
      `${source}: valid=${report.validRows} invalid=${report.invalidRows} ` +
        `nonTeraMoves=${report.nonTeraMoves.collisionRows}/${report.nonTeraMoves.eligibleRows} ` +
        `switches=${report.switches.collisionRows}/${report.switches.eligibleRows} -> ${outPath}`,
    );
  } else {
    console.log(JSON.stringify(report, null, 2));
  }
  return 0;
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
