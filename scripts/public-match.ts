/**
 * 9A.1 public friendly-match driver. Dry-run by default: it validates the
 * balance team and prints the single planned gen9ou challenge without any
 * network traffic. A live run requires --live together with
 * --confirm-single-challenge and SHOWDOWN_PUBLIC_USERNAME /
 * SHOWDOWN_PUBLIC_PASSWORD in the environment (never a .env file, never
 * logged). There is no ladder mode in this script.
 */
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import type { Policy } from '../src/engine/types.js';
import type { TransportFactory } from '../src/live/client.js';
import {
  PublicChallengeController,
  buildChallengePlan,
  PUBLIC_CHALLENGE_FORMAT,
  PUBLIC_CHALLENGE_POLICY_ID,
  PUBLIC_CHALLENGE_TEAM_ID,
} from '../src/live/public-challenge.js';
import { PublicShowdownClient } from '../src/live/public-client.js';
import { fetchPasswordAssertion, normalizeUserid, redactSecrets, type FetchLike } from '../src/live/public-login.js';
import {
  createWorkerPolicy as createWorkerPolicyDefault,
  type WorkerPolicy,
} from '../src/live/worker-policy.js';

export interface PublicMatchOptions {
  opponent: string;
  allowlist: string[];
  dryRun: boolean;
  live: boolean;
  confirmSingleChallenge: boolean;
  policyId: string;
  teamId: string;
  format: string;
  seed: number;
  deadlineMs: number;
  timeoutMs: number;
  help: boolean;
}

export interface PublicMatchSummary {
  mode: 'dry-run' | 'live';
  outcome?: string;
  username?: string;
  /** True when the primary ran in the persistent worker policy (live default). */
  workerPolicy: boolean;
  decisionCount: number | null;
  fallbackCount: number | null;
  missedDeadlineCount: number | null;
  opponent: string;
  format: string;
  policyId: string;
  teamId: string;
  state: string;
  challengeCount: number;
  sentCount: number;
  sentActions: string[];
  plannedActions: string[];
  roomId: string | null;
  result: string | null;
}

export interface PublicMatchDeps {
  transportFactory?: TransportFactory;
  fetchFn?: FetchLike;
  createPolicy?: (id: string, seed: number) => Policy;
  /**
   * Persistent worker-policy factory for the live primary. Defaults to the
   * real createWorkerPolicy when neither this nor createPolicy is supplied.
   * When both are supplied the worker wins for the primary and
   * createPolicy is used only for the fallback (test seam).
   */
  createWorkerPolicy?: (
    policyId: string,
    seed: number,
    options?: { firstDecisionDelayMs?: number },
  ) => Promise<WorkerPolicy>;
}

const USAGE = `Usage: npx tsx scripts/public-match.ts --opponent <user> [--allowlist <user>] [options]

Dry-run by default: validates data/teams/curated/balance.txt and prints the
single planned unrated gen9ou friendly challenge. Nothing is sent.

Live mode (never automatic):
  --live --confirm-single-challenge
  with SHOWDOWN_PUBLIC_USERNAME and SHOWDOWN_PUBLIC_PASSWORD set in the
  environment. Sends at most one /challenge to the single allowlisted
  opponent, piloted by simulator-search. No ladder search exists here.

Options:
  --opponent <user>        explicit opponent (required)
  --allowlist <user,...>   must be exactly the opponent (repeatable/comma list)
  --policy simulator-search  (only accepted value)
  --team balance              (only accepted value)
  --format gen9ou             (only accepted value)
  --seed <n>                  policy seed (default 1)
  --deadline-ms <n>           per-decision deadline (default 10000)
  --timeout-ms <n>            live battle timeout (default 900000)
  --dry-run                   explicit dry-run (default)
  -h, --help                  show this help`;

function takeValue(argv: string[], i: number, flag: string): string {
  const value = argv[i + 1];
  if (value === undefined || value.startsWith('--')) throw new Error(`Missing value for ${flag}`);
  return value;
}

export function parsePublicMatchArgs(argv: string[]): PublicMatchOptions {
  const options: PublicMatchOptions = {
    opponent: '',
    allowlist: [],
    dryRun: true,
    live: false,
    confirmSingleChallenge: false,
    policyId: PUBLIC_CHALLENGE_POLICY_ID,
    teamId: PUBLIC_CHALLENGE_TEAM_ID,
    format: PUBLIC_CHALLENGE_FORMAT,
    seed: 1,
    deadlineMs: 10000,
    timeoutMs: 900000,
    help: false,
  };
  let liveFlagSeen = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    const valueFor = (flag: string) => takeValue(argv, i, flag);
    if (arg === '-h' || arg === '--help') options.help = true;
    else if (arg === '--dry-run') { options.dryRun = true; }
    else if (arg === '--live') { options.live = true; liveFlagSeen = true; options.dryRun = false; }
    else if (arg === '--confirm-single-challenge') options.confirmSingleChallenge = true;
    else if (arg === '--opponent') { options.opponent = valueFor(arg); i++; }
    else if (arg === '--allowlist') {
      options.allowlist.push(...valueFor(arg).split(',').map(s => s.trim()).filter(Boolean));
      i++;
    } else if (arg === '--policy') { options.policyId = valueFor(arg); i++; }
    else if (arg === '--team') { options.teamId = valueFor(arg); i++; }
    else if (arg === '--format') { options.format = valueFor(arg); i++; }
    else if (arg === '--seed') { options.seed = Number(valueFor(arg)); i++; }
    else if (arg === '--deadline-ms') { options.deadlineMs = Number(valueFor(arg)); i++; }
    else if (arg === '--timeout-ms') { options.timeoutMs = Number(valueFor(arg)); i++; }
    else throw new Error(`Unknown argument ${arg}`);
  }
  if (options.help) return options;
  if (!options.opponent.trim()) throw new Error('An explicit --opponent is required');
  if (options.policyId !== PUBLIC_CHALLENGE_POLICY_ID) {
    throw new Error(`Only --policy ${PUBLIC_CHALLENGE_POLICY_ID} is accepted in this slice`);
  }
  if (options.teamId !== PUBLIC_CHALLENGE_TEAM_ID) {
    throw new Error(`Only --team ${PUBLIC_CHALLENGE_TEAM_ID} is accepted in this slice`);
  }
  if (options.format !== PUBLIC_CHALLENGE_FORMAT) {
    throw new Error(`Only --format ${PUBLIC_CHALLENGE_FORMAT} (unrated friendly) is accepted in this slice`);
  }
  if (options.allowlist.length === 0) options.allowlist = [options.opponent];
  const allowlistIds = options.allowlist.map(normalizeUserid);
  if (allowlistIds.length !== 1 || allowlistIds[0] !== normalizeUserid(options.opponent)) {
    throw new Error('The allowlist must contain exactly the single opponent');
  }
  if (liveFlagSeen && !options.confirmSingleChallenge) {
    throw new Error('Live mode requires --confirm-single-challenge');
  }
  if (options.confirmSingleChallenge && !liveFlagSeen) {
    throw new Error('--confirm-single-challenge is only valid together with --live (or remove it for dry-run)');
  }
  if (!Number.isFinite(options.seed)) throw new Error('Invalid --seed');
  if (!Number.isFinite(options.deadlineMs) || options.deadlineMs <= 0) throw new Error('Invalid --deadline-ms');
  if (!Number.isFinite(options.timeoutMs) || options.timeoutMs <= 0) throw new Error('Invalid --timeout-ms');
  return options;
}

function redactSummaryText(text: string, secret: string, packedTeam: string): string {
  let out = redactSecrets(text, secret ? [secret] : []);
  if (packedTeam) out = out.split(packedTeam).join('<balance-packed-team>');
  return out;
}

export async function runPublicMatch(
  options: PublicMatchOptions,
  env: Record<string, string | undefined> = process.env,
  deps: PublicMatchDeps = {},
): Promise<PublicMatchSummary> {
  const validation = validateTeamFile('data/teams/curated/balance.txt');
  const team = assertLegalTeam(validation);
  const username = env.SHOWDOWN_PUBLIC_USERNAME?.trim() ?? '';
  const password = env.SHOWDOWN_PUBLIC_PASSWORD ?? '';
  const opponent = options.opponent.trim();
  if (username && normalizeUserid(username) === normalizeUserid(opponent)) {
    throw new Error('Opponent must not be the bot itself');
  }

  const baseConfig = {
    username: username || 'DryRunBot',
    opponent,
    allowlist: options.allowlist,
    team,
    packedTeam: validation.packed,
    teamId: PUBLIC_CHALLENGE_TEAM_ID,
    policyId: PUBLIC_CHALLENGE_POLICY_ID,
    format: PUBLIC_CHALLENGE_FORMAT,
    deadlineMs: options.deadlineMs,
    seed: options.seed,
  };
  const plannedActions = buildChallengePlan(baseConfig).map(
    step => redactSummaryText(step.text, password, validation.packed),
  );

  if (options.dryRun) {
    // The dry-run controller's send is unreachable by construction; the
    // recording stub exists only so an accidental send would be visible.
    const controller = new PublicChallengeController(
      { ...baseConfig, dryRun: true, enabled: false },
      {
        send: () => { throw new Error('Dry-run controller must not send'); },
        ...(deps.createPolicy ? { createPolicy: deps.createPolicy } : {}),
      },
    );
    controller.start();
    return {
      mode: 'dry-run',
      username: username || undefined,
      workerPolicy: false,
      decisionCount: null,
      fallbackCount: null,
      missedDeadlineCount: null,
      opponent,
      format: options.format,
      policyId: options.policyId,
      teamId: options.teamId,
      state: controller.state,
      challengeCount: controller.challengeCount,
      sentCount: 0,
      sentActions: [],
      plannedActions,
      roomId: null,
      result: null,
    };
  }

  if (!username || !password) {
    throw new Error('Live public challenge requires SHOWDOWN_PUBLIC_USERNAME and SHOWDOWN_PUBLIC_PASSWORD credentials in the environment');
  }

  // Live primary: the persistent worker policy, created before any
  // transport exists. Fail closed if it cannot start (generic message —
  // the underlying error may carry environment detail). The createPolicy
  // dep remains a test seam for the primary only when no worker factory
  // is supplied; the real CLI supplies neither and always gets the worker.
  let workerPolicy: WorkerPolicy | null = null;
  let primaryPolicy: Policy;
  let workerBacked = false;
  if (deps.createWorkerPolicy || !deps.createPolicy) {
    const factory = deps.createWorkerPolicy ?? createWorkerPolicyDefault;
    try {
      workerPolicy = await factory(PUBLIC_CHALLENGE_POLICY_ID, options.seed);
    } catch {
      throw new Error('Public worker policy creation failed');
    }
    primaryPolicy = workerPolicy;
    workerBacked = true;
  } else {
    primaryPolicy = deps.createPolicy(PUBLIC_CHALLENGE_POLICY_ID, options.seed);
  }

  const liveSent: string[] = [];
  let client: PublicShowdownClient | null = null;
  let liveController: PublicChallengeController | null = null;
  try {
    liveController = new PublicChallengeController(
      { ...baseConfig, username, dryRun: false, enabled: true },
      {
        send: (room, text) => {
          liveSent.push(redactSummaryText(text, password, validation.packed));
          if (!client) throw new Error('Not connected');
          client.send(room, text);
        },
        primaryPolicy,
        ownsPrimaryPolicy: workerBacked,
        ...(deps.createPolicy ? { createPolicy: deps.createPolicy } : {}),
      },
    );
    const controller = liveController;

    let ended!: () => void;
    const battleEnded = new Promise<void>(resolvePromise => { ended = resolvePromise; });
    client = new PublicShowdownClient({
      username,
      password,
      ...(deps.transportFactory ? { transportFactory: deps.transportFactory } : {}),
      ...(deps.fetchFn ? { fetchAssertion: request => fetchPasswordAssertion(request, { fetchFn: deps.fetchFn }) } : {}),
      onRoomLine: (room, line) => {
        controller.handleLine(room, line);
        if (controller.state === 'ended' || controller.state === 'failed') ended();
      },
      onDisconnect: () => {
        controller.handleDisconnect();
        ended();
      },
    });

    await client.connect();
    controller.start();
    const outcome = await Promise.race([
      battleEnded.then(() => controller.state === 'ended' ? 'ended' : controller.state),
      new Promise<string>(resolvePromise => setTimeout(() => resolvePromise('timeout'), options.timeoutMs)),
    ]);
    if (outcome === 'timeout') controller.cancel();
    const stats = controller.battleStats;
    return {
      mode: 'live',
      outcome,
      username,
      workerPolicy: workerBacked,
      decisionCount: stats ? stats.decisions : null,
      fallbackCount: stats ? stats.fallbacks : null,
      missedDeadlineCount: stats ? stats.missedDeadline : null,
      opponent,
      format: options.format,
      policyId: options.policyId,
      teamId: options.teamId,
      state: controller.state,
      challengeCount: controller.challengeCount,
      sentCount: liveSent.length,
      sentActions: liveSent,
      plannedActions,
      roomId: controller.roomId,
      result: controller.result ? redactSummaryText(controller.result, password, validation.packed) : null,
    };
  } finally {
    client?.close();
    if (liveController) {
      await liveController.close();
    } else if (workerPolicy) {
      await workerPolicy.close().catch(() => {});
    }
  }
}

export const PUBLIC_MATCH_USAGE = USAGE;

async function main(): Promise<void> {
  let options: PublicMatchOptions;
  try {
    options = parsePublicMatchArgs(process.argv.slice(2));
  } catch (error) {
    console.error(redactSecrets(String(error), [process.env.SHOWDOWN_PUBLIC_PASSWORD ?? '']));
    console.error(USAGE);
    process.exitCode = 2;
    return;
  }
  if (options.help) {
    console.log(USAGE);
    return;
  }
  try {
    const summary = await runPublicMatch(options);
    console.log(JSON.stringify(summary, null, 2));
    if (summary.mode === 'live' && summary.outcome !== 'ended') process.exitCode = 1;
  } catch (error) {
    console.error(redactSecrets(String(error), [process.env.SHOWDOWN_PUBLIC_PASSWORD ?? '']));
    process.exitCode = 1;
  }
}

const invokedAsScript = (() => {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return import.meta.url === pathToFileURL(resolve(entry)).href;
  } catch {
    return false;
  }
})();

if (invokedAsScript) {
  await main();
}
