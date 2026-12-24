import { expect, it } from 'vitest';
import { collectPositions } from '../scripts/gen5-positions.js';
import { encodePair, schema, tally, emptyStats } from '../scripts/gen5-export.js';

it('keeps labels aligned under candidate reversal and rejects invalid sources or misaligned visits', async () => {
  const row = (await collectPositions(710514,1,2)).rows[0]!;
  const first = encodePair(row);
  expect(first.encoded.schema).toBe(schema.version);
  expect(schema.actions.some(x => x.includes('slot'))).toBe(false);
  expect(first.encoded.actions[0]).toHaveLength(schema.actions.length);
  const reversed = encodePair({...row, actions: [...row.actions].reverse(), visits: [...row.visits].reverse()});
  expect(reversed.encoded.actions).toEqual([...first.encoded.actions].reverse());
  expect(reversed.encoded.visits).toEqual([...first.encoded.visits].reverse());
  expect(() => encodePair({...row, visits: []})).toThrow();
  expect(() => encodePair({...row, source:'onehot' as never})).toThrow();
  expect(() => encodePair({...row, side:row.side==='p1'?'p2':'p1'})).toThrow();
}, 30000);

it('counts duplicate positions once, separately from raw identity and slot effects', () => {
  const stats = emptyStats();
  tally(stats, ['a','a','a'], ['x','y','z'], ['x','x','x']);
  tally(stats, ['a'], ['x'], ['x']);
  expect(stats).toEqual({eligible:1, legacy:1, gen5:0, noIdentity:1});
});

it('rejects a changed capture before publishing any numeric training file', async () => {
  const {mkdtempSync,writeFileSync,existsSync,rmSync} = await import('node:fs');
  const {tmpdir} = await import('node:os');
  const {join} = await import('node:path');
  const {exportPairs} = await import('../scripts/gen5-export.js');
  const dir = mkdtempSync(join(tmpdir(),'gen5-export-'));
  try {
    const { rows, ...manifest } = await collectPositions(710515,1,2);
    writeFileSync(dir+'/positions.jsonl', rows.map(row => JSON.stringify(row)).join('\n')+'\n');
    writeFileSync(dir+'/manifest.json', JSON.stringify({...manifest,sha256:'0'.repeat(64)}));
    await expect(exportPairs(dir,dir+'/out')).rejects.toThrow('input integrity');
    expect(existsSync(dir+'/out/rows.jsonl')).toBe(false);
    expect(existsSync(dir+'/out/report.json')).toBe(false);
  } finally {
    rmSync(dir,{recursive:true,force:true});
  }
},30000);
