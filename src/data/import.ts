import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { freezeDataset } from './freeze.js';
import { fetchReplayWithCache, ReplayArchive, type ReplayJson } from './replay-archive.js';
import { inferSets } from './set-inference.js';
import { parseUsage } from './usage.js';

interface Selection {
  usageMonth: string;
  usageWeight: number;
  cutoff: string;
  minRating: number;
  selection?: unknown;
  replays: { id: string; json?: ReplayJson; source?: string; retrievedAt?: string }[];
}

const sha = (data: Buffer) => createHash('sha256').update(data).digest('hex');
const outputs = ['battles.jsonl', 'partitions.json', 'usage.json', 'prior.json', 'selection.json'] as const;
interface Counts {
  requested: number; fetched: number; cached: number; snapshotRows: number;
  unique: number; skipped: number; failed: number;
}
interface Manifest {
  selectionHash: string;
  counts: Counts;
  hashes: Record<string, string>;
  [key: string]: unknown;
}

export async function importDataset(input: string, output: string, fetcher: typeof fetch = fetch): Promise<Manifest> {
  const raw = readFileSync(input);
  const spec: Selection = JSON.parse(raw.toString());
  const selectionHash = sha(raw);
  if (existsSync(output)) {
    const manifest: Manifest = JSON.parse(readFileSync(join(output, 'manifest.json'), 'utf8'));
    if (manifest.selectionHash !== selectionHash) throw Error('frozen selection differs');
    for (const name of outputs) {
      if (sha(readFileSync(join(output, name))) !== manifest.hashes[name]) throw Error('checksum mismatch: ' + name);
    }
    return manifest;
  }
  if (!/^\d{4}-(0[1-9]|1[0-2])$/.test(spec.usageMonth) || !Number.isInteger(spec.usageWeight) || spec.usageWeight < 0) {
    throw Error('invalid Smogon month or rating weight');
  }
  freezeDataset([], spec.cutoff, spec.minRating);
  if (spec.usageMonth >= spec.cutoff.slice(0, 7)) throw Error('usage month must precede evaluation');
  if (!Array.isArray(spec.replays) || !spec.replays.length) throw Error('empty replay selection');
  mkdirSync(dirname(output), { recursive: true });
  const stage = mkdtempSync(output + '.staging-');
  try {
    const usageUrl = 'https://www.smogon.com/stats/' + spec.usageMonth + '/chaos/gen9ou-' + spec.usageWeight + '.json';
    const response = await fetcher(usageUrl, { signal: AbortSignal.timeout(60000) });
    if (!response.ok) throw Error('Smogon usage HTTP ' + response.status);
    const usageRaw = Buffer.from(await response.arrayBuffer());
    const usageAt = new Date().toISOString();
    const prior = parseUsage(usageRaw.toString());
    if (JSON.parse(usageRaw.toString()).info.cutoff !== spec.usageWeight) throw Error('usage weight disagrees with source');
    const archive = new ReplayArchive();
    const issues: { id: string; phase: string; reason: string }[] = [];
    const counts: Counts = { requested: spec.replays.length, fetched: 0, cached: 0, snapshotRows: 0, unique: 0, skipped: 0, failed: 0 };
    for (const row of spec.replays) {
      let phase = 'validate';
      try {
        if (!/^(?:[a-z0-9]+-)?gen9ou-\d+$/.test(row.id)) throw Error('expected public Gen 9 OU replay ID');
        let { json, source, retrievedAt } = row;
        if (json === undefined) {
          phase = 'fetch';
          source = 'https://replay.pokemonshowdown.com/' + row.id + '.json';
          const result = await fetchReplayWithCache(source, join(dirname(output), '.replay-cache'), { fetcher });
          counts[result.fromCache ? 'cached' : 'fetched']++;
          ({ json, retrievedAt } = result);
          phase = 'validate';
        } else counts.snapshotRows++;
        if (json.id !== row.id || !source || !retrievedAt || !Number.isFinite(Date.parse(retrievedAt))) throw Error('invalid replay provenance');
        const { status } = archive.importReplay({ json, source, retrievedAt });
        if (status === 'duplicate') counts.skipped++;
      } catch (error) {
        issues.push({ id: row?.id, phase, reason: String(error) });
        if (phase === 'fetch') counts.failed++;
        else counts.skipped++;
      }
    }
    const records = archive.all().sort((a,b) => a.contentHash.localeCompare(b.contentHash));
    counts.unique = records.length;
    const partitions = freezeDataset(records, spec.cutoff, spec.minRating);
    writeFileSync(join(stage, 'selection.json'), raw);
    writeFileSync(join(stage, 'usage.json'), usageRaw);
    writeFileSync(join(stage, 'prior.json'), JSON.stringify(prior));
    writeFileSync(join(stage, 'partitions.json'), JSON.stringify(partitions, null, 2));
    writeFileSync(join(stage, 'battles.jsonl'), records.map(record =>
      JSON.stringify({ ...record, observed: inferSets(record.log) }) + '\n').join(''));
    const manifest: Manifest = {
      schemaVersion: 1, createdAt: new Date().toISOString(), format: 'gen9ou', selectionHash,
      selection: spec.selection, counts, issues,
      usage: { month: spec.usageMonth, url: usageUrl, retrievedAt: usageAt, weight: spec.usageWeight, species: Object.keys(prior).length },
      cutoff: spec.cutoff, highRatedRule: 'Minimum known rating across aliases >= ' + spec.minRating + ', dated battles only',
      coverage: archive.coverage(), partitions: partitions.coverage,
      hashes: Object.fromEntries(outputs.map(name => [name, sha(readFileSync(join(stage, name)))])),
    };
    writeFileSync(join(stage, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
    renameSync(stage, output);
    return manifest;
  } finally { rmSync(stage, { recursive: true, force: true }); }
}
