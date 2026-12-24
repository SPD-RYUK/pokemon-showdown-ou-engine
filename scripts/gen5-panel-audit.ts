import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import type { MctsNeuralCoverage } from '../src/policies/mcts.js';
import { arms, compare, schedule } from './gen5-panel.js';

type Plan = ReturnType<typeof schedule>;
type Decision = {
  request: string;
  origin: string;
  actionId: string;
  coverage: MctsNeuralCoverage | null;
  latencyMs: number;
  simulations: number;
  nodes: number;
  fallbackUsed: boolean;
  deadlineMissed: boolean;
};
type Transcript = { id: string; records: Decision[] };
type Game = Plan[number] & {
  pilotDecisions?: number;
  score: number | null;
  turns: number;
  error: string | null;
  rejected: number;
  opponentMetrics: { misses: number; errors: number; fallbacks: number };
};

export function confirmationPairs(diffs: number[], margin: number) {
  if (diffs.length < 2 || !(margin > 0)) return null;
  const mean = diffs.reduce((n, x) => n + x, 0) / diffs.length;
  const variance = diffs.reduce((n, x) => n + (x - mean) ** 2, 0) / (diffs.length - 1);
  // Normal approximation, two-sided alpha=.05, power=.80. Zero observed
  // variance is uninformative for a fresh schedule, never a zero-game pass.
  return variance > 0 ? Math.ceil((7.84 * variance) / (margin * margin)) : null;
}
const counts = () => ({
  decisions: 0,
  root: 0,
  leaf: 0,
  neuralErrors: 0,
  unsupported: 0,
  misses: 0,
  moveRequests: 0,
  simulations: 0,
  treeNodes: 0,
  unplannedFallback: 0,
  shortSearches: 0,
  byRequest: {} as Record<string, number>,
});

export function auditCoverage(
  plan: Plan,
  transcripts: Transcript[],
  nodes: number,
  expected?: Map<string, number>,
) {
  const seen = new Map(transcripts.map((t) => [t.id, t.records]));
  if (seen.size !== transcripts.length || seen.size !== plan.length) throw Error('transcript count mismatch');
  const stats = Object.fromEntries(arms.map((a) => [a, counts()]));
  for (const slot of plan) {
    const records = seen.get(slot.id);
    if (!records?.length) throw Error('missing transcript ' + slot.id);
    if (expected && expected.get(slot.id) !== records.length)
      throw Error('decision count mismatch ' + slot.id);
    const s = stats[slot.arm]!;
    for (const r of records) {
      if (!Number.isFinite(r.latencyMs) || r.latencyMs < 0 || !r.actionId)
        throw Error('invalid decision ' + slot.id);
      s.decisions++;
      s.byRequest[r.request] = (s.byRequest[r.request] ?? 0) + 1;
      if (r.deadlineMissed) s.misses++;
      if (r.fallbackUsed || r.origin === 'fallback' || (r.request === 'move' && r.origin === 'heuristic'))
        s.unplannedFallback++;
      if (r.request === 'move') s.moveRequests++;
      if (r.origin === 'mcts') {
        if (!Number.isInteger(r.simulations) || r.simulations < 1 || r.simulations > nodes)
          throw Error('simulation count');
        if (r.simulations < nodes) s.shortSearches++;
        s.simulations += r.simulations;
        s.treeNodes += r.nodes;
      }
      if (slot.arm === 'incumbent') {
        if (r.coverage !== null) throw Error('incumbent coverage');
        continue;
      }
      const c = r.coverage;
      if (!c) throw Error('missing tree counters');
      if (
        ((slot.arm === 'raw' || slot.arm === 'leaf-value-only') && c.root.neural) ||
        ((slot.arm === 'raw' || slot.arm === 'root-only') && c.leaf.neural) ||
        (r.request !== 'move' && (c.root.neural || c.leaf.neural))
      )
        throw Error('wrong model placement ' + slot.id);
      s.root += c.root.neural;
      s.leaf += c.leaf.neural;
      s.neuralErrors += c.root.errors + c.leaf.errors;
      s.unsupported += c.root.unsupported + c.leaf.unsupported;
    }
  }
  return stats;
}

function audit(dir: string) {
  const read = (file: string) => readFileSync(dir + '/' + file, 'utf8');
  const lines = (file: string) =>
    read(file)
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
  const manifest = JSON.parse(read('manifest.json'));
  const report = JSON.parse(read('report.json'));
  const plan = schedule(manifest.seed, manifest.pairs);
  if (
    !isDeepStrictEqual(plan, manifest.plan) ||
    manifest.sha !== createHash('sha256').update(readFileSync(manifest.model)).digest('hex')
  )
    throw Error('frozen schedule or model mismatch');
  const games: Game[] = lines('games.jsonl');
  const comparisons = compare(plan, games);
  if (
    !comparisons ||
    !isDeepStrictEqual(comparisons, report.comparisons) ||
    games.some((g) => g.error || g.rejected)
  )
    throw Error('invalid pairing or failed games');
  // The first screen predates per-game decision counts. Preserve that evidence
  // and state its weaker check explicitly, without relaxing subsequent screens.
  const expected = manifest.pilots ? new Map(games.map((g) => [g.id, g.pilotDecisions!])) : undefined;
  const telemetry = auditCoverage(plan, lines('decisions.jsonl'), manifest.budget.nodes, expected);
  const pairs = new Map<string, Map<string, number>>();
  const cells: Record<string, Record<string, number>> = {};
  let opponentErrors = 0,
    opponentMisses = 0,
    opponentFallbacks = 0;
  for (const game of games) {
    const p = pairs.get(game.pair) ?? new Map<string, number>();
    p.set(game.arm, (p.get(game.arm) ?? 0) + game.score! / 2);
    pairs.set(game.pair, p);
    const cell = (cells[game.team + '-' + game.opponent] ??= {});
    cell[game.arm] = (cell[game.arm] ?? 0) + game.score! / (manifest.pairs * 2);
    opponentErrors += game.opponentMetrics.errors;
    opponentMisses += game.opponentMetrics.misses;
    opponentFallbacks += game.opponentMetrics.fallbacks;
  }
  for (const arm of arms) {
    const s = telemetry[arm]!,
      a = report.summary[arm];
    for (const field of ['decisions', 'simulations', 'root', 'leaf', 'misses', 'neuralErrors'] as const)
      if (s[field] !== a[field]) throw Error('counter mismatch ' + arm + ' ' + field);
    const score = [...pairs.values()].reduce((n, p) => n + p.get(arm)!, 0) / pairs.size;
    if (score !== a.score || a.completed !== pairs.size * 2) throw Error('score mismatch');
  }
  if (
    !telemetry['root-only']!.root ||
    !telemetry['leaf-value-only']!.leaf ||
    !telemetry.both!.root ||
    !telemetry.both!.leaf
  )
    throw Error('inactive neural arm');
  const target = 0.05;
  const indicativePairs = Object.fromEntries(
    arms.slice(1).map((arm) => [
      arm,
      confirmationPairs(
        [...pairs.values()].map((p) => p.get(arm)! - p.get('incumbent')!),
        target,
      ),
    ]),
  );
  const cleanTiming =
    opponentErrors + opponentMisses === 0 &&
    arms.every((arm) => {
      const m = telemetry[arm]!;
      return m.misses === 0 && m.neuralErrors === 0 && report.summary[arm].errors === 0;
    });
  const output = {
    cleanTiming,
    perGameDecisionCounts: !!expected,
    scope: 'offline screen',
    pilotTeam: 'balance',
    opponentField: 'team',
    deadlineScope: 'both seats',
    games: games.length,
    pairs: pairs.size,
    cells,
    telemetry,
    opponentErrors,
    opponentMisses,
    opponentFallbacks,
    target,
    indicativePairs,
    promoted: false,
  };
  writeFileSync(dir + '/audit.json', JSON.stringify(output, null, 2) + '\n', { flag: 'wx' });
  console.log(output);
  if (!cleanTiming) process.exitCode = 1;
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) audit(process.argv[2]!);
