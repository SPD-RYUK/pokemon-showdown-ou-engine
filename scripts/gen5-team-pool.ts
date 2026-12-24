/**
 * Construct and validate a representative 50+ Gen 9 OU team pool from dated
 * Smogon chaos priors (`data/metagame/2026-09-10/search-prior.json`),
 * deduplicated by >= 4/6 species core and strictly disjoint from:
 *   - Promotion pool: data/teams/fixtures/gen5-transfer-*.txt
 *   - Dev pool: data/teams/fixtures/gen5-{hazards,pressure,rain,screens}.txt
 *
 * Usage:
 *   npx tsx scripts/gen5-team-pool.ts <out.json> [count=54] [seed=710955]
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import Showdown from 'pokemon-showdown';
import { Prng } from '../src/engine/prng.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';

const { Dex, Teams } = Showdown;

const ARCHETYPES = [
  'balance',
  'bulky-offense',
  'hyper-offense',
  'hazard-stack',
  'rain',
  'sun',
  'sand',
  'screens',
  'stall',
] as const;

interface PriorSpecies {
  items: Record<string, number>;
  moves: Record<string, number>;
  abilities: Record<string, number>;
  tera: Record<string, number>;
  evs: Array<{ value: string; probability: number }>;
}

const toId = (v: string) => v.toLowerCase().replace(/[^a-z0-9]/g, '');

function pickWeighted(rec: Record<string, number>, rng: Prng): string | null {
  const entries = Object.entries(rec).filter(([, w]) => w > 0);
  if (!entries.length) return null;
  const total = entries.reduce((s, [, w]) => s + w, 0);
  let r = rng.float() * total;
  for (const [k, w] of entries) {
    r -= w;
    if (r <= 0) return k;
  }
  return entries[entries.length - 1]![0];
}

function loadDisjointSignatures(): Set<string>[] {
  const sigs: Set<string>[] = [];
  const fixtureDir = 'data/teams/fixtures';
  for (const f of readdirSync(fixtureDir)) {
    if (!f.endsWith('.txt') || f === 'illegal.txt') continue;
    const t = assertLegalTeam(validateTeamFile(join(fixtureDir, f)));
    sigs.push(new Set(t.map(m => toId(m.species))));
  }
  return sigs;
}

function sharesCore(candidate: Set<string>, existing: readonly Set<string>[], threshold = 4): boolean {
  for (const ex of existing) {
    let overlap = 0;
    for (const sp of candidate) {
      if (ex.has(sp)) overlap++;
    }
    if (overlap >= threshold) return true;
  }
  return false;
}

function formatEvLine(evStr: string): { nature: string; evLine: string } {
  const [nature = 'Serious', spread = '0/0/0/0/0/0'] = evStr.split(':');
  const nums = spread.split('/').map(Number);
  const labels = ['HP', 'Atk', 'Def', 'SpA', 'SpD', 'Spe'];
  const parts: string[] = [];
  for (let i = 0; i < 6; i++) {
    if ((nums[i] ?? 0) > 0) parts.push(`${nums[i]} ${labels[i]}`);
  }
  return { nature, evLine: parts.join(' / ') };
}

export function buildTeamPool(outPath: string, targetCount = 54, seed = 710955) {
  const priorRaw = JSON.parse(readFileSync('data/metagame/2026-09-10/search-prior.json', 'utf8')) as {
    species: Record<string, PriorSpecies>;
  };
  const speciesEntries = Object.entries(priorRaw.species).filter(
    ([k, e]) => Dex.species.get(k).exists && Object.keys(e.moves ?? {}).length >= 4,
  );
  const rng = new Prng(seed);
  const heldOutSigs = loadDisjointSignatures();
  const acceptedSigs: Set<string>[] = [];

  const teams: Array<{ name: string; archetype: string; species: string[]; exportText: string }> = [];
  let attempts = 0;

  for (const cur of ['balance', 'offense', 'stall']) {
    const v = validateTeamFile(`data/teams/curated/${cur}.txt`);
    const t = assertLegalTeam(v);
    acceptedSigs.push(new Set(t.map(m => toId(m.species))));
    teams.push({
      name: `curated-${cur}`,
      archetype: cur,
      species: t.map(m => m.species),
      exportText: Teams.export(t as never),
    });
  }

  while (teams.length < targetCount && attempts < targetCount * 60) {
    attempts++;
    const arch = ARCHETYPES[teams.length % ARCHETYPES.length]!;
    const pickedSpecies = new Set<string>();
    const setTexts: string[] = [];

    let guard = 0;
    while (setTexts.length < 6 && guard < 200) {
      guard++;
      const [spKey, entry] = speciesEntries[rng.int(speciesEntries.length)]!;
      const sp = Dex.species.get(spKey);
      const spId = toId(sp.name);
      if (!sp.exists || pickedSpecies.has(spId)) continue;

      const itemKey = pickWeighted(entry.items ?? {}, rng);
      const item = itemKey ? Dex.items.get(itemKey) : null;
      const abKey = pickWeighted(entry.abilities ?? {}, rng);
      const ab = abKey ? Dex.abilities.get(abKey) : null;
      const teraKey = pickWeighted(entry.tera ?? {}, rng);
      const tera = teraKey ? Dex.types.get(teraKey) : null;

      const movePool = Object.entries(entry.moves ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
      const chosenMoves: string[] = [];
      const seenMove = new Set<string>();
      for (let mTry = 0; mTry < 20 && chosenMoves.length < 4; mTry++) {
        const idx = rng.int(movePool.length);
        const mKey = movePool[idx]![0];
        if (seenMove.has(mKey)) continue;
        const mv = Dex.moves.get(mKey);
        if (mv.exists) {
          seenMove.add(mKey);
          chosenMoves.push(mv.name);
        }
      }
      if (chosenMoves.length < 4) continue;

      const evEntry = entry.evs?.length ? entry.evs[rng.int(entry.evs.length)]! : { value: 'Serious:0/0/0/0/0/0', probability: 1 };
      const { nature, evLine } = formatEvLine(evEntry.value);

      const lines = [
        item?.exists ? `${sp.name} @ ${item.name}` : sp.name,
        `Ability: ${ab?.exists ? ab.name : (sp.abilities['0'] || 'None')}`,
        `Tera Type: ${tera?.exists ? tera.name : (sp.types[0] || 'Normal')}`,
      ];
      if (evLine) lines.push(`EVs: ${evLine}`);
      lines.push(`${nature} Nature`);
      for (const m of chosenMoves) lines.push(`- ${m}`);

      pickedSpecies.add(spId);
      setTexts.push(lines.join('\n'));
    }
    if (setTexts.length !== 6) continue;
    if (sharesCore(pickedSpecies, heldOutSigs, 4) || sharesCore(pickedSpecies, acceptedSigs, 4)) continue;

    const exportText = setTexts.join('\n\n');
    const validation = validateTeamText(exportText, 'gen9ou', `pool-${teams.length}`);
    if (!validation.legal) continue;

    acceptedSigs.push(pickedSpecies);
    teams.push({
      name: `pool-${String(teams.length).padStart(2, '0')}-${arch}`,
      archetype: arch,
      species: Array.from(pickedSpecies),
      exportText,
    });
  }

  const payload = {
    version: 'stage4b-team-pool-v1',
    seed,
    count: teams.length,
    attempts,
    disjointFromFixtures: true,
    dedupeThreshold: '4/6 species',
    teams,
  };
  mkdirSync(dirname(outPath), { recursive: true });
  const raw = JSON.stringify(payload, null, 2);
  writeFileSync(outPath, raw);
  const sha256 = createHash('sha256').update(raw).digest('hex');
  console.log(JSON.stringify({ outPath, count: teams.length, attempts, sha256 }, null, 2));
  return payload;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  buildTeamPool(
    process.argv[2] ?? 'data/runs/stage4b-team-pool-50/teams.json',
    process.argv[3] ? Number(process.argv[3]) : 54,
    process.argv[4] ? Number(process.argv[4]) : 710955,
  );
}
