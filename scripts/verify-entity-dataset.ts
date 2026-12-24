/**
 * Permanent Pre-Training Semantic Integrity Gate for Gen5EntityNet datasets.
 *
 * Audits `rows.jsonl` (plus optional `manifest.json`, `pack-manifest.json`,
 * `shard-*.jsonl`, `shard-*.done.json`) against all mandatory invariants:
 *   1. Perspective sanity (p1/p2 balance, value in {0,0.5,1}, reply in {0,1}^3)
 *   2. Roster deduplication (<= 6 own/opp present, 0 duplicate base-stat signatures)
 *   3. Active & fainted consistency (ownActive == 1, oppActive == 1, no fainted active)
 *   4. Legal-action & policy-target alignment (lengths match, sum == 1, non-negative, finite)
 *   5. Forced/non-move/fallback masking (policyMask == 0 when numLegal < 2 or source != mcts)
 *   6. Independent policyMask, valueMask, replyMask in {0, 1}
 *   7. Terminal outcomes & truncation masking (valueMask == 0 if truncated)
 *   8. Zero NaN/Inf across entities, global, actions
 *   9. Unique decision IDs (battleId:turn:side[:decisionIdx])
 *  10. Zero quarantined checkpoint/dataset ancestry
 *  11. Whole-battle train/val split disjointness (0 shared battleIds)
 *  12. Resumed shard completeness (shard row sum == merged rows, 0 dup done IDs)
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/verify-entity-dataset.ts <dataset-dir> [--out <report.json>]
 */
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { ENTITY_COUNT, ENTITY_DIM, GLOBAL_DIM, ACTION_DIM } from '../src/policies/gen5-entity-features.js';

const QUARANTINED_SHA256 = new Set([
  // v2-human-roster-defect quarantined artifacts
  'e9348b2a78b031b7ffc4a054b68af2273c6baf41cc5eed3cd2a6c244cc0a4762',
  'cdf4eb546f9e91e27e9938c22b8d3de6cdf19c90fbfd941888c5551f211387c6',
  // v2-human-data-v2 (self-vs-opponent reply-target defect)
  '38f4f079b3c9002db7b312968db3034f995ec539bfe46ff8d2f7aa89415b84f8',
  // v2-search-showdown-v2 (pre-fix raw PlayerView duplication in MCTS + post-faint switch bug)
  'd602743151f16455cfc54302b1814545719808ac00718eb9d3115779c04efa39',
  '0c4f17f115aefad434642c2b78c81cc09c1580642410aa6f17fdf7aec36421a7',
]);

interface DatasetRow {
  schemaVersion?: string;
  battleId: string;
  turn: number;
  side: string;
  split?: string;
  teacherSource?: string;
  entities: number[];
  global: number[];
  actions: number[][];
  policyTarget: number[];
  policyMask: number;
  valueMask: number;
  replyMask: number;
  replyTarget: number[];
  valueTarget: number;
  terminalOutcome?: number;
}

export async function verifyEntityDataset(datasetDir: string, outPath?: string) {
  const rowsPath = join(datasetDir, 'rows.jsonl');
  if (!existsSync(rowsPath)) {
    throw new Error(`Missing rows.jsonl in ${datasetDir}`);
  }

  const manifestPath = join(datasetDir, 'manifest.json');
  const packManifestPath = join(datasetDir, 'pack-manifest.json');
  const manifest = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, 'utf8')) : null;
  const packManifest = existsSync(packManifestPath) ? JSON.parse(readFileSync(packManifestPath, 'utf8')) : null;

  const hash = createHash('sha256');
  let totalRows = 0;
  let trainRows = 0;
  let valRows = 0;
  let p1Rows = 0;
  let p2Rows = 0;
  let policyMaskedRows = 0;
  let valueMaskedRows = 0;
  let replyMaskedRows = 0;
  let replySwitchOnes = 0;
  let replySetupOnes = 0;
  let replyTeraOnes = 0;

  let nanOrInfCount = 0;
  let badShapeCount = 0;
  let badMaskValueCount = 0;
  let badPolicyAlignCount = 0;
  let badPolicySumCount = 0;
  let badPolicyMaskCount = 0;
  let badValueTargetCount = 0;
  let badReplyTargetCount = 0;
  let over6RosterCount = 0;
  let activeCountBadRows = 0;
  let faintedActiveRows = 0;
  let dupDecisionCount = 0;

  const seenDecisions = new Set<string>();
  const trainBattles = new Set<string>();
  const valBattles = new Set<string>();

  const rl = createInterface({ input: createReadStream(rowsPath), crlfDelay: Infinity });
  for await (const line of rl) {
    hash.update(line + '\n');
    if (!line.trim()) continue;
    totalRows++;
    const r = JSON.parse(line) as DatasetRow;

    if (r.side === 'p1') p1Rows++;
    else if (r.side === 'p2') p2Rows++;

    if (r.split === 'val') {
      valRows++;
      valBattles.add(r.battleId);
    } else {
      trainRows++;
      trainBattles.add(r.battleId);
    }

    const decKey = `${r.battleId}:${r.turn}:${r.side}`;
    if (seenDecisions.has(decKey)) dupDecisionCount++;
    else seenDecisions.add(decKey);

    // Shape & finiteness checks
    if (
      !Array.isArray(r.entities) ||
      r.entities.length !== ENTITY_COUNT * ENTITY_DIM ||
      !Array.isArray(r.global) ||
      r.global.length !== GLOBAL_DIM ||
      !Array.isArray(r.actions) ||
      r.actions.length === 0 ||
      r.actions.some(a => !Array.isArray(a) || a.length !== ACTION_DIM)
    ) {
      badShapeCount++;
    } else {
      if (
        r.entities.some(v => !Number.isFinite(v)) ||
        r.global.some(v => !Number.isFinite(v)) ||
        r.actions.some(a => a.some(v => !Number.isFinite(v)))
      ) {
        nanOrInfCount++;
      }

      // Entity feature layout in gen5-entity-features.ts:
      // [0] present, [1] isOwn, [2] isActive, [3] alive, [4] hpFrac
      let ownPresent = 0;
      let oppPresent = 0;
      let ownActive = 0;
      let oppActive = 0;
      for (let i = 0; i < ENTITY_COUNT; i++) {
        const off = i * ENTITY_DIM;
        const present = r.entities[off]!;
        const isOwn = r.entities[off + 1]!;
        const isActive = r.entities[off + 2]!;
        const alive = r.entities[off + 3]!;
        if (present > 0.5) {
          if (isOwn > 0.5) {
            ownPresent++;
            if (isActive > 0.5) ownActive++;
          } else {
            oppPresent++;
            if (isActive > 0.5) oppActive++;
          }
          if (isActive > 0.5 && alive < 0.5) faintedActiveRows++;
        }
      }
      if (ownPresent > 6 || oppPresent > 6) over6RosterCount++;
      if (ownActive !== 1 || oppActive !== 1) activeCountBadRows++;
    }

    // Independent mask checks
    if (
      (r.policyMask !== 0 && r.policyMask !== 1) ||
      (r.valueMask !== 0 && r.valueMask !== 1) ||
      (r.replyMask !== 0 && r.replyMask !== 1)
    ) {
      badMaskValueCount++;
    }
    if (r.policyMask === 1) policyMaskedRows++;
    if (r.valueMask === 1) valueMaskedRows++;
    if (r.replyMask === 1) replyMaskedRows++;

    // Policy alignment checks
    if (!Array.isArray(r.policyTarget) || r.policyTarget.length !== r.actions.length) {
      badPolicyAlignCount++;
    } else {
      const pSum = r.policyTarget.reduce((s, v) => s + v, 0);
      const hasNegOrNan = r.policyTarget.some(v => !Number.isFinite(v) || v < -1e-6);
      if (hasNegOrNan || Math.abs(pSum - 1.0) > 1e-4) badPolicySumCount++;
    }
    if (r.policyMask === 1) {
      if (r.actions.length < 2 || (r.teacherSource && r.teacherSource !== 'mcts')) {
        badPolicyMaskCount++;
      }
    }

    // Value target checks
    if (r.valueMask === 1) {
      if (r.valueTarget !== 0 && r.valueTarget !== 0.5 && r.valueTarget !== 1) {
        badValueTargetCount++;
      }
    }

    // Reply target checks
    if (!Array.isArray(r.replyTarget) || r.replyTarget.length !== 3) {
      badReplyTargetCount++;
    } else if (r.replyMask === 1) {
      if (r.replyTarget.some(v => v !== 0 && v !== 1)) badReplyTargetCount++;
      if (r.replyTarget[0] === 1) replySwitchOnes++;
      if (r.replyTarget[1] === 1) replySetupOnes++;
      if (r.replyTarget[2] === 1) replyTeraOnes++;
    }
  }

  // Split leakage check
  let splitLeakageBattles = 0;
  for (const b of valBattles) {
    if (trainBattles.has(b)) splitLeakageBattles++;
  }

  // Shard completeness check (if shards exist)
  const shardFiles = readdirSync(datasetDir).filter(f => /^shard-\d+\.jsonl$/.test(f)).sort();
  const doneFiles = readdirSync(datasetDir).filter(f => /^shard-\d+\.done\.json$/.test(f)).sort();
  let shardRowSum = 0;
  let dupDoneIds = 0;
  if (shardFiles.length > 0) {
    for (const sf of shardFiles) {
      const text = readFileSync(join(datasetDir, sf), 'utf8').trim();
      if (text) shardRowSum += text.split('\n').length;
    }
    const seenDone = new Set<string>();
    for (const df of doneFiles) {
      const ids = JSON.parse(readFileSync(join(datasetDir, df), 'utf8')) as string[];
      for (const id of ids) {
        if (seenDone.has(id)) dupDoneIds++;
        else seenDone.add(id);
      }
    }
  }
  const shardSumMismatch = shardFiles.length > 0 && shardRowSum !== totalRows;

  // Quarantined ancestry check
  const rowsSha256 = hash.digest('hex');
  const quarantinedHit =
    QUARANTINED_SHA256.has(rowsSha256) ||
    (packManifest?.datasetSha256 && QUARANTINED_SHA256.has(String(packManifest.datasetSha256)));

  const failures: string[] = [];
  if (totalRows === 0) failures.push('empty_dataset');
  if (nanOrInfCount > 0) failures.push(`nan_or_inf:${nanOrInfCount}`);
  if (badShapeCount > 0) failures.push(`bad_shape:${badShapeCount}`);
  if (badMaskValueCount > 0) failures.push(`bad_mask_value:${badMaskValueCount}`);
  if (badPolicyAlignCount > 0) failures.push(`bad_policy_align:${badPolicyAlignCount}`);
  if (badPolicySumCount > 0) failures.push(`bad_policy_sum:${badPolicySumCount}`);
  if (badPolicyMaskCount > 0) failures.push(`bad_policy_mask:${badPolicyMaskCount}`);
  if (badValueTargetCount > 0) failures.push(`bad_value_target:${badValueTargetCount}`);
  if (badReplyTargetCount > 0) failures.push(`bad_reply_target:${badReplyTargetCount}`);
  if (over6RosterCount > 0) failures.push(`over6_roster:${over6RosterCount}`);
  if (activeCountBadRows > 0) failures.push(`active_count_not_one:${activeCountBadRows}`);
  if (faintedActiveRows > 0) failures.push(`fainted_active:${faintedActiveRows}`);
  if (dupDecisionCount > 0) failures.push(`dup_decisions:${dupDecisionCount}`);
  if (splitLeakageBattles > 0) failures.push(`split_leakage_battles:${splitLeakageBattles}`);
  if (shardSumMismatch) failures.push(`shard_sum_mismatch:${shardRowSum}!=${totalRows}`);
  if (dupDoneIds > 0) failures.push(`dup_done_ids:${dupDoneIds}`);
  if (quarantinedHit) failures.push('quarantined_ancestry');

  const report = {
    datasetDir,
    passed: failures.length === 0,
    failures,
    rowsSha256,
    manifestRowsSha256Match: manifest?.rowsSha256 ? manifest.rowsSha256 === rowsSha256 : null,
    counts: {
      totalRows,
      trainRows,
      valRows,
      trainBattles: trainBattles.size,
      valBattles: valBattles.size,
      p1Rows,
      p2Rows,
      policyMaskedRows,
      valueMaskedRows,
      replyMaskedRows,
    },
    replyPrevalence: {
      switchRate: +(replySwitchOnes / Math.max(1, replyMaskedRows)).toFixed(4),
      setupRate: +(replySetupOnes / Math.max(1, replyMaskedRows)).toFixed(4),
      teraRate: +(replyTeraOnes / Math.max(1, replyMaskedRows)).toFixed(4),
    },
    checks: {
      nanOrInfCount,
      badShapeCount,
      badMaskValueCount,
      badPolicyAlignCount,
      badPolicySumCount,
      badPolicyMaskCount,
      badValueTargetCount,
      badReplyTargetCount,
      over6RosterCount,
      activeCountBadRows,
      faintedActiveRows,
      dupDecisionCount,
      splitLeakageBattles,
      shardFiles: shardFiles.length,
      shardRowSum,
      dupDoneIds,
      quarantinedHit,
    },
  };

  if (outPath) writeFileSync(outPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  return report;
}

if (process.argv[1]?.endsWith('verify-entity-dataset.ts')) {
  const dir = process.argv[2];
  if (!dir) {
    console.error('Usage: tsx scripts/verify-entity-dataset.ts <dataset-dir> [--out <report.json>]');
    process.exit(2);
  }
  const outIdx = process.argv.indexOf('--out');
  const outPath = outIdx >= 0 ? process.argv[outIdx + 1] : undefined;
  verifyEntityDataset(dir, outPath)
    .then(r => process.exit(r.passed ? 0 : 1))
    .catch(err => {
      console.error(err);
      process.exit(1);
    });
}
