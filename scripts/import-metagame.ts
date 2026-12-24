import { importDataset } from '../src/data/import.js';
const [input, output] = process.argv.slice(2);
if (!input || !output) throw Error('usage: npm run import-metagame -- <selection.json> <new-or-matching-output-dir>');
const result = await importDataset(input, output);
console.log(JSON.stringify({ output, ...result.counts, coverage: result.partitions }, null, 2));
if (result.counts.failed || !result.counts.unique) process.exitCode = 1;
