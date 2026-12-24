/** Rebuild the bounded Gen 9 OU search prior from the published usage-only artifact. */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import type { UsagePrior } from '../src/data/usage.js';

const release = 'data/metagame/2026-09-10';
const manifest = JSON.parse(readFileSync(release + '/manifest.json', 'utf8'));
const raw = readFileSync(process.argv[2] ?? 'data/runs/metagame-2026-09-10-final/prior.json');
const digest = createHash('sha256').update(raw).digest('hex');
if (digest !== manifest.hashes['prior.json']) throw Error('unexpected usage prior checksum');
const source: UsagePrior = JSON.parse(raw.toString());
const compact: UsagePrior = {};
// The sampler uses relative weights. Preserve the published order and mass of
// retained candidates. No training or evaluation replay rows enter this file.
for (const [species, entry] of Object.entries(source)) {
  const small: typeof entry = {};
  for (const [field, limit] of [['items', 4], ['moves', 12], ['abilities', 3], ['tera', 4]] as const) {
    if (entry[field]) small[field] = Object.fromEntries(Object.entries(entry[field]).slice(0, limit));
  }
  if (entry.evs) small.evs = entry.evs.slice(0, 4);
  compact[species] = small;
}
writeFileSync(release + '/search-prior.json', JSON.stringify({ sourceSha256: digest, species: compact }) + '\n');
