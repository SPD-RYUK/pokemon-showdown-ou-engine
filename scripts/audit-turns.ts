/**
 * Regenerate corrected turn counts for a legacy batch from its stored public
 * logs, into NEW output. The source database is opened READ-ONLY and never
 * modified; the correction keeps the original run/batch ids and records its
 * provenance.
 *
 * Usage:
 *   npx tsx scripts/audit-turns.ts <db-path> <batch-id> <out.json>
 */
import { writeFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { finalTurnFromLog } from '../src/engine/battle.js';

const [dbPath, batchId, outPath] = process.argv.slice(2);
if (!dbPath || !batchId || !outPath) {
  console.error('usage: audit-turns.ts <db-path> <batch-id> <out.json>');
  process.exit(2);
}

interface Row {
  id: string;
  turns: number;
  log: string;
}

const db = new DatabaseSync(dbPath, { readOnly: true });
try {
  const rows = db
    .prepare("SELECT id, turns, log FROM battles WHERE batch_id = ? AND status = 'completed' ORDER BY index_no")
    .all(batchId) as unknown as Row[];
  const mismatches = rows.flatMap(row => {
    const logTurns = finalTurnFromLog(row.log ? row.log.split('\n') : []);
    return logTurns === row.turns ? [] : [{ battleId: row.id, storedTurns: row.turns, logTurns }];
  });
  const corrected = {
    batchId,
    sourceDb: dbPath,
    provenance: {
      correction: 'stored turns recomputed from final |turn| marker in each stored public log (parseTurnLine fix)',
      generatedAt: new Date().toISOString(),
      sourceModified: false,
    },
    checked: rows.length,
    matched: rows.length - mismatches.length,
    mismatches,
    corrections: mismatches.map(mismatch => ({
      battleId: mismatch.battleId,
      storedTurns: mismatch.storedTurns,
      correctedTurns: mismatch.logTurns,
    })),
  };
  writeFileSync(outPath, `${JSON.stringify(corrected, null, 2)}\n`);
  console.log(`${batchId}: checked=${rows.length} matched=${rows.length - mismatches.length} mismatches=${mismatches.length} -> ${outPath}`);
  for (const mismatch of mismatches.slice(0, 5)) {
    console.log(`  ${mismatch.battleId}: stored ${mismatch.storedTurns} -> corrected ${mismatch.logTurns}`);
  }
} finally {
  db.close();
}
