/**
 * Build Phase 1 assets for the 1800-Elo Gen 9 OU pipeline:
 *   1. `data/metagame/2026-11/search-prior-1825.json` — compact UsagePrior from
 *      Smogon's November 2026 1825+ Elo Gen 9 OU chaos stats (`gen9ou-1825.json`).
 *   2. `data/teams/smogon-samples-2026-12.json` — all 20 validated official
 *      Smogon SV OU Sample Teams (fetched from pokepast.es / thread 3712513),
 *      verified strictly legal under pinned `pokemon-showdown@0.11.11`.
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/build-1800-assets.ts
 */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseUsage, type UsagePrior } from '../src/data/usage.js';
import { assertLegalTeam, validateTeamText } from '../src/engine/validate.js';

function sha256(buf: Buffer | string): string {
  return createHash('sha256').update(buf).digest('hex');
}

function inferArchetype(title: string, species: string[]): string {
  const t = title.toLowerCase();
  if (t.includes('stall') && !t.includes('semi')) return 'stall';
  if (t.includes('semi stall') || t.includes('semistall')) return 'semi-stall';
  if (t.includes('webs')) return 'webs-ho';
  if (t.includes('screens')) return 'dual-screens';
  if (t.includes('sun')) return 'sun';
  if (t.includes('sand')) return 'sand';
  if (t.includes('rain')) return 'rain';
  if (t.includes('ho') || t.includes('offense') && !t.includes('bo')) return 'hyper-offense';
  if (t.includes('hstack')) return 'hazard-stack';
  if (t.includes('balance')) return 'balance';
  if (t.includes('bo')) return 'bulky-offense';
  if (species.includes('Ting-Lu') && species.includes('Gholdengo')) return 'hazard-stack';
  return 'bulky-offense';
}

function main() {
  // 1. Build 2026-11 1825+ search prior
  const chaosPath = 'data/metagame/2026-11/gen9ou-1825.json';
  const rawChaos = readFileSync(chaosPath, 'utf8');
  const chaosSha = sha256(rawChaos);
  const fullPrior = parseUsage(rawChaos);
  const compact: UsagePrior = {};
  for (const [species, entry] of Object.entries(fullPrior)) {
    const small: typeof entry = {};
    for (const [field, limit] of [
      ['items', 6],
      ['moves', 16],
      ['abilities', 3],
      ['tera', 6],
    ] as const) {
      if (entry[field]) {
        small[field] = Object.fromEntries(Object.entries(entry[field]).slice(0, limit));
      }
    }
    if (entry.evs) small.evs = entry.evs.slice(0, 6);
    compact[species] = small;
  }
  const priorOut = {
    sourceUrl: 'https://www.smogon.com/stats/2026-11/chaos/gen9ou-1825.json',
    month: '2026-11',
    weight: 1825,
    sourceSha256: chaosSha,
    speciesCount: Object.keys(compact).length,
    species: compact,
  };
  const priorJson = JSON.stringify(priorOut) + '\n';
  writeFileSync('data/metagame/2026-11/search-prior-1825.json', priorJson);

  // 2. Validate & save the 20 official Smogon SV OU Sample Teams
  const rawSamples = JSON.parse(readFileSync('/tmp/smogon-samples-20.json', 'utf8')) as Array<{
    url: string;
    title: string;
    author: string;
    species: string[];
    paste: string;
  }>;
  const validated = rawSamples.map(s => {
    const mons = assertLegalTeam(validateTeamText(s.paste, 'gen9ou', s.title));
    if (mons.length !== 6) throw new Error(`Expected 6 mons for ${s.title}, got ${mons.length}`);
    const slug = s.url.split('/').pop()!;
    const species = mons.map(m => m.species);
    return {
      id: `smogon-${slug}`,
      name: s.title,
      author: s.author,
      url: s.url,
      archetype: inferArchetype(s.title, species),
      species,
      exportText: s.paste,
    };
  });

  const teamsOut = {
    version: 'smogon-samples-2026-12',
    source: 'https://www.smogon.com/forums/threads/sv-ou-sample-teams.3712513/',
    format: 'gen9ou',
    validator: 'pokemon-showdown@0.11.11',
    count: validated.length,
    teams: validated,
  };
  const teamsJson = JSON.stringify(teamsOut, null, 2) + '\n';
  writeFileSync('data/teams/smogon-samples-2026-12.json', teamsJson);

  console.log(
    JSON.stringify(
      {
        priorPath: 'data/metagame/2026-11/search-prior-1825.json',
        priorSpecies: priorOut.speciesCount,
        priorSha256: sha256(priorJson),
        samplesPath: 'data/teams/smogon-samples-2026-12.json',
        samplesCount: validated.length,
        samplesSha256: sha256(teamsJson),
      },
      null,
      2,
    ),
  );
}

main();
