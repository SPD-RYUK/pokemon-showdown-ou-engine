#!/usr/bin/env node
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { validateTeamFile } from './engine/validate.js';
import { policyVersion } from './policies/index.js';
import { runPplxSmoke } from './policies/pplx-smoke.js';
import { buildBatchReport } from './report/batch-report.js';
import { buildBenchmarkSpec, runBenchmark } from './report/benchmark.js';
import { replayBatch } from './report/replay.js';
import { buildManifest, loadTeamRef, type TeamRef } from './schedule/manifest.js';
import { runBatch } from './schedule/runner.js';
import { ResultsStore } from './storage/sqlite.js';

const DEFAULT_DB = process.env.POKESHOW_DB_PATH ?? 'data/runs/pokeshow.sqlite';
const DEFAULT_TEAM_1 = 'data/teams/curated/offense.txt';
const DEFAULT_TEAM_2 = 'data/teams/curated/balance.txt';

const USAGE = `pokeshow-ai CLI

  validate <team files...> [--format gen9ou]
  simulate --batch <id> --battles <n> [options]
  resume   --batch <id> [options]
  replay   --batch <id> [--battle <id>]... [--limit <n>]
  report   --batch <id> [--replay]
  benchmark --id <id> [--pairs 20] [--seed 9000] [--pilot positional-heuristic]
            [--incumbent greedy-damage] [--opponents random-legal] [--archetypes offense,balance,stall]
            [--turn-budget-ms 5000]
  pplx-smoke [--model standard|flash] [--timeout-ms 10000]
            one live PPLX decision; exit 0 only on a valid choice

Common options:
  --db <path>              SQLite database (default ${DEFAULT_DB})
  --workers <n>            Concurrent battle workers (default 2)

simulate options:
  --seed <n>               Base seed (default 1)
  --p1-policy <id>         default positional-heuristic
  --p2-policy <id>         default greedy-damage
  --p1-team/p2-team <path> default ${DEFAULT_TEAM_1} / ${DEFAULT_TEAM_2}
  --p1-name/p2-name <name> default Alpha / Bravo
  --max-battles <n>        Attempt at most n pending battles
  --battle-timeout-ms <n>  Per-battle timeout (default 120000)

resume options:
  --retry-failed           Re-run battles recorded as failed
`;

function loadEnv(): void {
  try {
    process.loadEnvFile('.env');
  } catch {
    // .env is optional
  }
}

function artifactDir(batchId: string, dbPath: string): string {
  // Reports live beside the selected database; with the default database this
  // is exactly the historical data/runs/<batch> layout.
  return join(dirname(dbPath), batchId);
}

function writeArtifact(batchId: string, name: string, data: unknown, dbPath: string): string {
  const dir = artifactDir(batchId, dbPath);
  mkdirSync(dir, { recursive: true });
  const path = join(dir, name);
  writeFileSync(path, `${JSON.stringify(data, null, 2)}\n`);
  return path;
}

function openStore(dbPath: string): ResultsStore {
  return new ResultsStore(dbPath);
}

function progressPrinter(): (progress: { completed: number; failed: number; total: number }) => void {
  let last = 0;
  return progress => {
    const done = progress.completed + progress.failed;
    if (done === progress.total || done - last >= 10) {
      last = done;
      console.log(`  ${done}/${progress.total} battles (${progress.completed} completed, ${progress.failed} failed)`);
    }
  };
}

function printRunSummary(summary: { attempted: number; completed: number; failed: number; skipped: number }): void {
  console.log(
    `attempted ${summary.attempted}: ${summary.completed} completed, ${summary.failed} failed, ${summary.skipped} already done`,
  );
}

async function validateCommand(args: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args,
    options: { format: { type: 'string', default: 'gen9ou' } },
    allowPositionals: true,
  });
  if (positionals.length === 0) {
    console.error('validate needs at least one team file');
    return 2;
  }
  let failures = 0;
  for (const file of positionals) {
    const result = validateTeamFile(file, values.format);
    if (result.legal) {
      console.log(`${file}: LEGAL (${result.team.length} sets, format ${result.format})`);
    } else {
      failures++;
      console.log(`${file}: ILLEGAL (format ${result.format})`);
      for (const problem of result.problems) console.log(`  - ${problem}`);
    }
  }
  return failures === 0 ? 0 : 1;
}

async function simulateCommand(args: string[]): Promise<number> {
  const { values } = parseArgs({
    args,
    options: {
      batch: { type: 'string' },
      battles: { type: 'string' },
      workers: { type: 'string', default: '2' },
      seed: { type: 'string', default: '1' },
      format: { type: 'string', default: 'gen9ou' },
      'p1-policy': { type: 'string', default: 'positional-heuristic' },
      'p2-policy': { type: 'string', default: 'greedy-damage' },
      'p1-team': { type: 'string', default: DEFAULT_TEAM_1 },
      'p2-team': { type: 'string', default: DEFAULT_TEAM_2 },
      'p1-name': { type: 'string', default: 'Alpha' },
      'p2-name': { type: 'string', default: 'Bravo' },
      db: { type: 'string', default: DEFAULT_DB },
      'max-battles': { type: 'string' },
      'battle-timeout-ms': { type: 'string' },
    },
  });

  if (!values.batch || !values.battles) {
    console.error('simulate needs --batch and --battles');
    return 2;
  }
  const battleCount = Number(values.battles);
  if (!Number.isInteger(battleCount) || battleCount <= 0) {
    console.error('--battles must be a positive integer');
    return 2;
  }

  const p1Team = loadTeamRef('p1-team', values['p1-team']!);
  const p2Team = loadTeamRef('p2-team', values['p2-team']!);
  for (const [label, path] of [
    ['p1', values['p1-team']!],
    ['p2', values['p2-team']!],
  ] as const) {
    const validation = validateTeamFile(path, values.format);
    if (!validation.legal) {
      console.error(`Illegal ${label} team ${path} (${values.format}):`);
      for (const problem of validation.problems) console.error(`  - ${problem}`);
      return 1;
    }
  }

  const manifest = buildManifest({
    batchId: values.batch,
    battles: battleCount,
    baseSeed: Number(values.seed),
    workers: Number(values.workers),
    format: values.format,
    p1: {
      name: values['p1-name']!,
      team: p1Team,
      policyId: values['p1-policy']!,
      policyVersion: policyVersion(values['p1-policy']!),
    },
    p2: {
      name: values['p2-name']!,
      team: p2Team,
      policyId: values['p2-policy']!,
      policyVersion: policyVersion(values['p2-policy']!),
    },
  });

  const store = openStore(values.db!);
  try {
    store.saveManifest(manifest);
    store.ensureBattles(manifest);
    const manifestPath = writeArtifact(manifest.batchId, 'manifest.json', manifest, values.db!);
    console.log(`batch ${manifest.batchId}: ${manifest.battleCount} battles, ${manifest.workers} workers`);
    console.log(`manifest ${manifestPath}`);
    const summary = await runBatch({
      store,
      manifest,
      workers: Number(values.workers),
      maxBattles: values['max-battles'] ? Number(values['max-battles']) : undefined,
      battleTimeoutMs: values['battle-timeout-ms'] ? Number(values['battle-timeout-ms']) : undefined,
      onProgress: progressPrinter(),
    });
    printRunSummary(summary);
    const report = buildBatchReport(store, manifest.batchId);
    const reportPath = writeArtifact(manifest.batchId, 'report.json', report, values.db!);
    console.log(`status ${JSON.stringify(report.status)}`);
    console.log(`report ${reportPath}`);
    return summary.failed === 0 ? 0 : 1;
  } finally {
    store.close();
  }
}

async function resumeCommand(args: string[]): Promise<number> {
  const { values } = parseArgs({
    args,
    options: {
      batch: { type: 'string' },
      workers: { type: 'string' },
      db: { type: 'string', default: DEFAULT_DB },
      'max-battles': { type: 'string' },
      'retry-failed': { type: 'boolean', default: false },
    },
  });
  if (!values.batch) {
    console.error('resume needs --batch');
    return 2;
  }
  const store = openStore(values.db!);
  try {
    const manifest = store.getManifest(values.batch);
    if (!manifest) {
      console.error(`Unknown batch ${values.batch} in ${values.db}`);
      return 1;
    }
    const summary = await runBatch({
      store,
      manifest,
      workers: values.workers ? Number(values.workers) : manifest.workers,
      maxBattles: values['max-battles'] ? Number(values['max-battles']) : undefined,
      retryFailed: values['retry-failed'],
      onProgress: progressPrinter(),
    });
    printRunSummary(summary);
    const report = buildBatchReport(store, manifest.batchId);
    writeArtifact(manifest.batchId, 'report.json', report, values.db!);
    console.log(`status ${JSON.stringify(report.status)}`);
    return summary.failed === 0 ? 0 : 1;
  } finally {
    store.close();
  }
}

async function replayCommand(args: string[]): Promise<number> {
  const { values } = parseArgs({
    args,
    options: {
      batch: { type: 'string' },
      battle: { type: 'string', multiple: true },
      limit: { type: 'string' },
      db: { type: 'string', default: DEFAULT_DB },
    },
  });
  if (!values.batch) {
    console.error('replay needs --batch');
    return 2;
  }
  const store = openStore(values.db!);
  try {
    const manifest = store.getManifest(values.batch);
    if (!manifest) {
      console.error(`Unknown batch ${values.batch} in ${values.db}`);
      return 1;
    }
    const report = await replayBatch({
      store,
      manifest,
      battleIds: values.battle,
      limit: values.limit ? Number(values.limit) : undefined,
      policyRerun: true,
    });
    console.log(JSON.stringify(report, null, 2));
    writeArtifact(manifest.batchId, 'replay.json', report, values.db!);
    return report.mismatches.length === 0 && report.failures.length === 0 ? 0 : 1;
  } finally {
    store.close();
  }
}

async function reportCommand(args: string[]): Promise<number> {
  const { values } = parseArgs({
    args,
    options: {
      batch: { type: 'string' },
      replay: { type: 'boolean', default: false },
      limit: { type: 'string' },
      db: { type: 'string', default: DEFAULT_DB },
    },
  });
  if (!values.batch) {
    console.error('report needs --batch');
    return 2;
  }
  const store = openStore(values.db!);
  try {
    const manifest = store.getManifest(values.batch);
    if (!manifest) {
      console.error(`Unknown batch ${values.batch} in ${values.db}`);
      return 1;
    }
    const report = buildBatchReport(store, values.batch);
    if (values.replay) {
      report.replay = await replayBatch({
        store,
        manifest,
        limit: values.limit ? Number(values.limit) : undefined,
      });
    }
    const path = writeArtifact(values.batch, 'report.json', report, values.db!);
    console.log(
      JSON.stringify(
        {
          status: report.status,
          outcomes: report.outcomes,
          byPolicy: report.byPolicy,
          turns: report.turns,
          rejectedChoices: report.rejectedChoices,
          waits: report.waits,
          failures: report.failures.length,
          replay: report.replay && {
            checked: report.replay.checked,
            matched: report.replay.matched,
            mismatches: report.replay.mismatches.length,
            failures: report.replay.failures.length,
            playback: `${report.replay.playback.matched}/${report.replay.playback.checked} issues=${report.replay.playback.issues.length}`,
            policyRerun: `${report.replay.policyRerun.matched}/${report.replay.policyRerun.checked}`,
            turnAgreement: `${report.replay.turnAgreement.matched}/${report.replay.turnAgreement.checked}`,
          },
        },
        null,
        2,
      ),
    );
    console.log(`report ${path}`);
    return report.failures.length === 0 && (report.replay?.mismatches.length ?? 0) === 0 ? 0 : 1;
  } finally {
    store.close();
  }
}

async function benchmarkCommand(args: string[]): Promise<number> {
  const { values } = parseArgs({
    args,
    options: {
      id: { type: 'string' },
      pairs: { type: 'string', default: '20' },
      seed: { type: 'string', default: '9000' },
      pilot: { type: 'string', default: 'positional-heuristic' },
      incumbent: { type: 'string', default: 'greedy-damage' },
      opponents: { type: 'string', default: 'random-legal' },
      archetypes: { type: 'string', default: 'offense,balance,stall' },
      'turn-budget-ms': { type: 'string', default: '5000' },
      workers: { type: 'string', default: '2' },
      db: { type: 'string', default: DEFAULT_DB },
    },
  });
  if (!values.id) {
    console.error('benchmark needs --id');
    return 2;
  }

  const teams: Record<string, TeamRef> = {};
  for (const archetype of values.archetypes!.split(',').filter(Boolean)) {
    teams[archetype] = loadTeamRef(archetype, join('data', 'teams', 'curated', `${archetype}.txt`));
  }
  for (const team of Object.values(teams)) {
    const validation = validateTeamFile(team.source);
    if (!validation.legal) {
      console.error(`Illegal team ${team.source}: ${validation.problems.join('; ')}`);
      return 1;
    }
  }

  const spec = buildBenchmarkSpec({
    benchmarkId: values.id,
    pilotPolicyId: values.pilot!,
    incumbentPolicyId: values.incumbent!,
    opponentPolicyIds: values.opponents!.split(',').filter(Boolean),
    teams,
    pairsPerPairing: Number(values.pairs),
    baseSeed: Number(values.seed),
    workers: Number(values.workers),
    turnBudgetMs: Number(values['turn-budget-ms']),
  });

  const store = openStore(values.db!);
  try {
    writeArtifact(spec.benchmarkId, 'benchmark-spec.json', spec, values.db!);
    console.log(`benchmark ${spec.benchmarkId}: ${spec.pilotPolicyId}@${spec.pilotVersion} vs ${spec.opponentPolicyIds.join(', ')}`);
    console.log(
      `archetypes ${spec.archetypes.map(archetype => archetype.id).join(', ')}; ` +
        `${spec.pairsPerPairing} pairs per pairing; seed ${spec.baseSeed}`,
    );
    const report = await runBenchmark({ store, spec, teams });
    const interval = (diff: { mean: number; lower: number; upper: number }) =>
      `${diff.mean >= 0 ? '+' : ''}${diff.mean.toFixed(3)} [${diff.lower.toFixed(3)}, ${diff.upper.toFixed(3)}]`;
    for (const pairing of report.pairings) {
      console.log(
        `${pairing.archetype} vs ${pairing.opponentPolicyId}: ${pairing.battles} battles, ` +
          `score ${pairing.score.toFixed(3)}, paired diff ${interval(pairing.diff)}`,
      );
    }
    console.log(
      `latency: ${Object.entries(report.latency)
        .map(([id, record]) => `${id} p95=${record.p95Ms.toFixed(2)}ms max=${record.maxMs.toFixed(2)}ms overBudget=${record.overBudget}`)
        .join('; ')} (budget ${spec.turnBudgetMs}ms/turn)`,
    );
    console.log(
      report.promotion
        ? `promotion: ${report.promotion.promoted ? 'PROMOTED' : 'NOT PROMOTED'} ${report.promotion.candidate} vs ${report.promotion.incumbent} ` +
            `(lower bound ${report.promotion.lowerBound.toFixed(3)}, complete=${report.promotion.complete}, pairs=${report.promotion.pairs})`
        : 'promotion: no opponents',
    );
    console.log(`missing coverage: ${report.missingCoverage.join('; ')}`);
    const reportPath = writeArtifact(spec.benchmarkId, 'benchmark.json', report, values.db!);
    console.log(`report ${reportPath} (${(report.elapsedMs / 1000).toFixed(1)}s)`);
    return report.pairings.reduce((sum, pairing) => sum + pairing.status.failed, 0) === 0 ? 0 : 1;
  } finally {
    store.close();
  }
}

async function pplxSmokeCommand(args: string[]): Promise<number> {
  const { values } = parseArgs({
    args,
    options: {
      model: { type: 'string', default: 'standard' },
      'timeout-ms': { type: 'string', default: '10000' },
    },
  });
  const timeoutMs = Number(values['timeout-ms']);
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    console.error('--timeout-ms must be a positive number');
    return 2;
  }
  const models = {
    standard: 'perplexity/pplx-decider-v1.3:free',
    flash: 'perplexity/pplx-decider-flash-v1.3:free',
  } as const;
  const modelChoice = values.model!;
  if (modelChoice !== 'standard' && modelChoice !== 'flash') {
    console.error('--model must be standard or flash');
    return 2;
  }
  // Key comes from .env via loadEnv() in main(); it is never printed here.
  const report = await runPplxSmoke({
    apiKey: process.env.OPENROUTER_API_KEY || undefined,
    model: models[modelChoice],
    timeoutMs,
  });
  console.log(JSON.stringify(report, null, 2));
  console.log(
    report.valid
      ? `pplx-smoke PASS: ${report.model} chose ${report.chosenAction!.id} in ${report.latencyMs}ms (fallback=${report.fallbackUsed})`
      : `pplx-smoke FAIL: no valid choice from ${report.model} (reason=${report.reason}, fallback=${report.fallbackUsed})`,
  );
  return report.valid ? 0 : 1;
}

async function main(argv: string[]): Promise<number> {
  loadEnv();
  const [command, ...rest] = argv;
  switch (command) {
    case 'validate':
      return validateCommand(rest);
    case 'simulate':
      return simulateCommand(rest);
    case 'resume':
      return resumeCommand(rest);
    case 'replay':
      return replayCommand(rest);
    case 'report':
      return reportCommand(rest);
    case 'benchmark':
      return benchmarkCommand(rest);
    case 'pplx-smoke':
      return pplxSmokeCommand(rest);
    case undefined:
    case '--help':
    case '-h':
    case 'help':
      console.log(USAGE);
      return 0;
    default:
      console.error(`Unknown command "${command}"\n`);
      console.error(USAGE);
      return 2;
  }
}

const exitCode = await main(process.argv.slice(2));
process.exitCode = exitCode;
