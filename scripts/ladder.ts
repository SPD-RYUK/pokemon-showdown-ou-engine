/**
 * M9 official-server Gen 9 OU rated ladder driver.
 *
 * Modes:
 *   dry-run (default)  validate balance, print the per-game plan; no network.
 *   --login-only       authenticate once, report identity, group and search
 *                      state, send nothing after `/trn`, close.
 *   --live             rated gen9ou ladder, one game at a time, piloted by the
 *                      frozen simulator-search policy in a worker thread.
 * Live needs --confirm-rated-ladder, --bot-account matching
 * SHOWDOWN_PUBLIC_USERNAME, a journal path, and the server-signed bot
 * assertion. Credentials come only from the process environment and are never
 * logged. There is no challenge, accept or suspect-test path.
 */
import { spawn, type ChildProcess } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import type { TransportFactory } from '../src/live/client.js';
import { webSocketTransport } from '../src/live/client.js';
import {
  LADDER_ALLOWED_POLICY_IDS,
  LADDER_ALLOWED_TEAM_IDS,
  LADDER_ANCHOR_POLICY_ID,
  LADDER_ANCHOR_TEAM_ID,
  LADDER_FORMAT,
  LADDER_MAX_GAMES,
  LADDER_POLICY_ID,
  LADDER_RETIRED_POLICY_IDS,
  LADDER_RETIRED_TEAM_IDS,
  LADDER_TEAM_ID,
  LadderController,
  parseUpdateSearch,
  parseUpdateUser,
  planLadderGame,
  validateLadderConfig,
  type CloseablePolicy,
  type LadderConfig,
  type SearchState,
  type ServerIdentity,
} from '../src/live/ladder.js';
import { openFileJournal, readJournalFile, summarizeLadderJournal, type LadderResumeState } from '../src/live/ladder-journal.js';
import { PublicShowdownClient } from '../src/live/public-client.js';
import { fetchPasswordAssertion, normalizeUserid, redactSecrets, type FetchLike } from '../src/live/public-login.js';
import { createWorkerPolicy } from '../src/live/worker-policy.js';

const LADDER_TEAM_FILES: Record<(typeof LADDER_ALLOWED_TEAM_IDS)[number], string> = {
  balance: 'data/teams/curated/balance.txt',
  'champion-samu-cress-v3': 'data/teams/champion-samu-cress-v3.txt',
  'champion-tuskhatt-v4': 'data/teams/champion-tuskhatt-v4.txt',
};
const TEAM_FILE = LADDER_TEAM_FILES[LADDER_TEAM_ID];

export type LadderMode = 'dry-run' | 'login-only' | 'live';

export interface LadderOptions {
  mode: LadderMode;
  games: number;
  seed: number;
  deadlineMs: number;
  maxQueueMs: number;
  syncMs: number;
  settleMs: number;
  runTimeoutMs: number;
  hardGraceMs: number;
  journal: string | null;
  resume: string | null;
  botAccount: string | null;
  confirmRatedLadder: boolean;
  allowRetired: boolean;
  traceDir: string | null;
  format: string;
  policyId: string;
  teamId: string;
  help: boolean;
}

export interface LadderDeps {
  transportFactory?: TransportFactory;
  fetchFn?: FetchLike;
  /** Frozen primary for one game (default: persistent simulator-search worker). */
  createPrimaryPolicy?: (game: number) => Promise<CloseablePolicy>;
  onController?: (controller: LadderController) => void;
}

export const LADDER_USAGE = `Usage: npx tsx scripts/ladder.ts [mode] [options]

Modes:
  (default) --dry-run      validate ${TEAM_FILE}, print the plan; no network
  --login-only             authenticate once, report identity/group/search state,
                           send nothing else (needs SHOWDOWN_PUBLIC_USERNAME and
                           SHOWDOWN_PUBLIC_PASSWORD in the environment)
  --live --confirm-rated-ladder --bot-account <name> (--journal <new.jsonl> | --resume <journal.jsonl>)
                           rated gen9ou ladder, one game at a time; requires the
                           server bot designation (type 10) for the authenticated account

Options:
  --games <n>              games to play, 1-${LADDER_MAX_GAMES} (default 1)
  --seed <n>               policy seed; game g uses seed+g (default 1)
  --deadline-ms <n>        per-decision deadline (default 10000)
  --max-queue-ms <n>       cancel the search and stop after this wait (default 300000)
  --sync-ms <n>            wait for server search state after login (default 10000)
  --settle-ms <n>          wait for the rating line after a result (default 3000)
  --run-timeout-ms <n>     stop queueing after this (default 14400000)
  --hard-grace-ms <n>      fail closed this long after the run timeout (default 1800000)
  --policy ${LADDER_ALLOWED_POLICY_IDS.join('|')}
  --team ${LADDER_ALLOWED_TEAM_IDS.join('|')} | --format gen9ou
  --trace-dir <dir>        opt-in sanitized per-decision JSONL trace output
  --allow-retired          allow retired policy/team IDs on a new live run
  active anchor: --policy ${LADDER_ANCHOR_POLICY_ID} --team ${LADDER_ANCHOR_TEAM_ID}
  -h, --help`;

function takeValue(argv: string[], i: number, flag: string): string {
  const value = argv[i + 1];
  if (value === undefined || value.startsWith('--')) throw new Error(`Missing value for ${flag}`);
  return value;
}

export function parseLadderArgs(argv: string[]): LadderOptions {
  const options: LadderOptions = {
    mode: 'dry-run',
    games: 1,
    seed: 1,
    deadlineMs: 10000,
    maxQueueMs: 300000,
    syncMs: 10000,
    settleMs: 3000,
    runTimeoutMs: 4 * 3600 * 1000,
    hardGraceMs: 30 * 60 * 1000,
    journal: null,
    resume: null,
    botAccount: null,
    confirmRatedLadder: false,
    allowRetired: false,
    traceDir: null,
    format: LADDER_FORMAT,
    policyId: LADDER_POLICY_ID,
    teamId: LADDER_TEAM_ID,
    help: false,
  };
  let live = false;
  let loginOnly = false;
  const num = (argvValue: string, flag: string) => {
    const value = Number(argvValue);
    if (!Number.isFinite(value)) throw new Error(`Invalid ${flag}`);
    return value;
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    const value = () => takeValue(argv, i++, arg);
    if (arg === '-h' || arg === '--help') options.help = true;
    else if (arg === '--dry-run') { /* default */ }
    else if (arg === '--live') live = true;
    else if (arg === '--login-only') loginOnly = true;
    else if (arg === '--confirm-rated-ladder') options.confirmRatedLadder = true;
    else if (arg === '--allow-retired') options.allowRetired = true;
    else if (arg === '--trace-dir') options.traceDir = value();
    else if (arg === '--bot-account') options.botAccount = value();
    else if (arg === '--journal') options.journal = value();
    else if (arg === '--resume') options.resume = value();
    else if (arg === '--games') options.games = num(value(), arg);
    else if (arg === '--seed') options.seed = num(value(), arg);
    else if (arg === '--deadline-ms') options.deadlineMs = num(value(), arg);
    else if (arg === '--max-queue-ms') options.maxQueueMs = num(value(), arg);
    else if (arg === '--sync-ms') options.syncMs = num(value(), arg);
    else if (arg === '--settle-ms') options.settleMs = num(value(), arg);
    else if (arg === '--run-timeout-ms') options.runTimeoutMs = num(value(), arg);
    else if (arg === '--hard-grace-ms') options.hardGraceMs = num(value(), arg);
    else if (arg === '--policy') options.policyId = value();
    else if (arg === '--team') options.teamId = value();
    else if (arg === '--format') options.format = value();
    else throw new Error(`Unknown argument ${arg}`);
  }
  if (options.help) return options;
  if (options.format !== LADDER_FORMAT) throw new Error(`Only --format ${LADDER_FORMAT} is accepted (no suspect tests or other ladders)`);
  if (!(LADDER_ALLOWED_POLICY_IDS as readonly string[]).includes(options.policyId)) {
    throw new Error(`Only --policy ${LADDER_ALLOWED_POLICY_IDS.join(' | ')} is accepted`);
  }
  if (!(LADDER_ALLOWED_TEAM_IDS as readonly string[]).includes(options.teamId)) {
    throw new Error(`Only --team ${LADDER_ALLOWED_TEAM_IDS.join(' | ')} is accepted`);
  }
  if (!Number.isInteger(options.games) || options.games < 1 || options.games > LADDER_MAX_GAMES) {
    throw new Error(`--games must be an integer from 1 to ${LADDER_MAX_GAMES}`);
  }
  for (const [flag, v] of [
    ['--deadline-ms', options.deadlineMs], ['--max-queue-ms', options.maxQueueMs], ['--sync-ms', options.syncMs],
    ['--settle-ms', options.settleMs], ['--run-timeout-ms', options.runTimeoutMs], ['--hard-grace-ms', options.hardGraceMs],
  ] as const) {
    if (v <= 0) throw new Error(`Invalid ${flag}`);
  }
  if (loginOnly && live) throw new Error('--login-only cannot be combined with --live');
  if (loginOnly && (options.confirmRatedLadder || options.journal || options.resume)) {
    throw new Error('--login-only takes no ladder flags');
  }
  if (!live && options.confirmRatedLadder) throw new Error('--confirm-rated-ladder is only valid with --live');
  if (live) {
    if (!options.confirmRatedLadder) throw new Error('Live ladder requires --confirm-rated-ladder');
    if (!options.botAccount?.trim()) throw new Error('Live ladder requires --bot-account <name>');
    if (!options.journal === !options.resume) throw new Error('Live ladder requires exactly one of --journal <new> or --resume <existing>');
    if (!options.resume && !options.allowRetired) {
      if ((LADDER_RETIRED_POLICY_IDS as readonly string[]).includes(options.policyId)) {
        throw new Error(
          `Policy ${options.policyId} is retired from live rotation (active anchor: ${LADDER_ANCHOR_POLICY_ID}); pass --allow-retired for diagnostic reproduction`,
        );
      }
      if ((LADDER_RETIRED_TEAM_IDS as readonly string[]).includes(options.teamId)) {
        throw new Error(
          `Team ${options.teamId} is retired from live rotation (active anchor: ${LADDER_ANCHOR_TEAM_ID}); pass --allow-retired for diagnostic reproduction`,
        );
      }
    }
  }
  options.mode = live ? 'live' : loginOnly ? 'login-only' : 'dry-run';
  return options;
}

interface Tap {
  identity: ServerIdentity | null;
  search: SearchState | null;
}

/** Observes raw inbound frames before the client consumes them (identity and search state). */
function tappedTransport(
  base: TransportFactory,
  onIdentity: (identity: ServerIdentity) => void,
  onSearch: (search: SearchState) => void,
): TransportFactory {
  return (url, handlers) => base(url, {
    ...handlers,
    message: data => {
      for (const line of data.split('\n')) {
        const identity = parseUpdateUser(line);
        if (identity) onIdentity(identity);
        const search = parseUpdateSearch(line);
        if (search) onSearch(search);
      }
      handlers.message?.(data);
    },
  });
}

function credentials(env: Record<string, string | undefined>): { username: string; password: string } {
  const username = env.SHOWDOWN_PUBLIC_USERNAME?.trim() ?? '';
  const password = env.SHOWDOWN_PUBLIC_PASSWORD ?? '';
  if (!username || !password) {
    throw new Error('Requires SHOWDOWN_PUBLIC_USERNAME and SHOWDOWN_PUBLIC_PASSWORD in the environment');
  }
  return { username, password };
}

function commandKind(text: string): string {
  const match = /^\|?\/(\w+)/.exec(text);
  return match ? match[1]! : 'other';
}

export async function runLadder(
  options: LadderOptions,
  env: Record<string, string | undefined> = process.env,
  deps: LadderDeps = {},
): Promise<Record<string, unknown>> {
  const teamFile = LADDER_TEAM_FILES[options.teamId as keyof typeof LADDER_TEAM_FILES];
  const validation = validateTeamFile(teamFile);
  const team = assertLegalTeam(validation);
  const teamSha256 = createHash('sha256').update(validation.packed).digest('hex');
  const configFor = (username: string): LadderConfig => ({
    username,
    games: options.games,
    team,
    packedTeam: validation.packed,
    teamSha256,
    policyId: options.policyId,
    teamId: options.teamId,
    seed: options.seed,
    deadlineMs: options.deadlineMs,
    maxQueueMs: options.maxQueueMs,
    syncTimeoutMs: options.syncMs,
    settleMs: options.settleMs,
    traceDir: options.traceDir,
  });
  const scrub = (text: string, password = '') =>
    redactSecrets(text, password ? [password] : []).split(validation.packed).join(`<${options.teamId}-packed-team>`);

  if (options.mode === 'dry-run') {
    const config = validateLadderConfig(configFor(env.SHOWDOWN_PUBLIC_USERNAME?.trim() || 'DryRunBot'));
    let resume: LadderResumeState | null = null;
    if (options.resume) resume = summarizeLadderJournal(readJournalFile(options.resume));
    return {
      mode: 'dry-run',
      format: config.format,
      policyId: config.policyId,
      teamId: config.teamId,
      teamSha256,
      games: config.games,
      plannedActions: planLadderGame(config).map(step => scrub(step.text)),
      liveGates: [
        '--live --confirm-rated-ladder --bot-account <name> and a journal',
        'SHOWDOWN_PUBLIC_USERNAME/PASSWORD in the process environment, matching --bot-account',
        `signed bot account type 10 for the authenticated user`,
        'post-login |updatesearch| before any queue command',
      ],
      resume,
      sentCount: 0,
    };
  }

  const { username, password } = credentials(env);
  const factory = deps.transportFactory ?? webSocketTransport;
  // The chat rank is unrelated to the signed ladder bot account type.
  // Require both the pinned login response and a named WebSocket identity.
  let botAccount = false;
  const fetchAssertion = async (request: Parameters<typeof fetchPasswordAssertion>[0]) => {
    const assertion = await fetchPasswordAssertion(request, deps.fetchFn ? { fetchFn: deps.fetchFn } : {});
    const [payload, signature] = assertion.split(';');
    const [, signedUser, type] = payload!.split(',');
    botAccount = !!signature && signedUser === normalizeUserid(username) && type === '10';
    return assertion;
  };

  if (options.mode === 'login-only') {
    const tap: Tap = { identity: null, search: null };
    let searchSeen!: () => void;
    const searchArrived = new Promise<void>(resolveSearch => { searchSeen = resolveSearch; });
    const userid = normalizeUserid(username);
    const client = new PublicShowdownClient({
      username,
      password,
      transportFactory: tappedTransport(
        factory,
        identity => { if (identity.named) tap.identity = identity; },
        search => {
          if (tap.identity?.named && tap.identity.userid === userid && !tap.search) {
            tap.search = search;
            searchSeen();
          }
        },
      ),
      fetchAssertion,
    });
    let timer: NodeJS.Timeout | undefined;
    try {
      await client.connect();
      await Promise.race([searchArrived, new Promise<void>(r => { timer = setTimeout(r, options.syncMs); })]);
    } finally {
      if (timer) clearTimeout(timer);
      client.close();
    }
    const identity = tap.identity;
    return {
      mode: 'login-only',
      userid: identity?.userid ?? null,
      group: identity?.group ?? null,
      botAccount,
      searchStateObserved: tap.search !== null,
      searching: tap.search?.searching ?? null,
      games: tap.search?.games ?? null,
      sentCount: 0,
    };
  }

  // Live: every refusal below happens before any transport exists.
  if (normalizeUserid(options.botAccount ?? '') !== normalizeUserid(username)) {
    throw new Error('--bot-account does not match SHOWDOWN_PUBLIC_USERNAME');
  }
  if (options.journal && existsSync(options.journal) && statSync(options.journal).size > 0) {
    throw new Error('Journal already exists; use --resume to continue it');
  }
  if (options.resume && !existsSync(options.resume)) throw new Error('--resume journal does not exist');
  const journalPath = (options.journal ?? options.resume)!;
  const journal = openFileJournal(journalPath, { secrets: [password, validation.packed] });

  let client: PublicShowdownClient | null = null;
  const sentKinds: Record<string, number> = {};
  const createPrimary = deps.createPrimaryPolicy ?? (async (game: number) => {
    try {
      return await createWorkerPolicy(options.policyId, options.seed + game);
    } catch {
      throw new Error('Ladder worker policy creation failed');
    }
  });
  const controller = new LadderController(configFor(username), {
    journal,
    secrets: [password],
    send: (room, text) => {
      if (!client) throw new Error('Not connected');
      client.send(room, text);
      const kind = commandKind(text);
      sentKinds[kind] = (sentKinds[kind] ?? 0) + 1;
    },
    preparePolicy: async game => {
      const policy = await createPrimary(game);
      if (policy.id !== options.policyId) {
        await policy.close?.();
        throw new Error(`Ladder primary must be the configured ${options.policyId} policy`);
      }
      return policy;
    },
  });
  controller.begin();
  deps.onController?.(controller);

  const timers: NodeJS.Timeout[] = [];
  let caffeinate: ChildProcess | null = null;
  if (process.platform === 'darwin') {
    try {
      caffeinate = spawn('caffeinate', ['-i', '-w', String(process.pid)], {
        detached: false,
        stdio: 'ignore',
      });
      caffeinate.on('error', () => {
        caffeinate = null;
      });
      caffeinate.unref?.();
    } catch {
      caffeinate = null;
    }
  }
  try {
    client = new PublicShowdownClient({
      username,
      password,
      stallTimeoutMs: 75_000,
      shouldEnforceStall: () => controller.state === 'battling' || controller.state === 'settling',
      onClockJump: jumpMs => controller.recordClockJump(jumpMs),
      transportFactory: tappedTransport(factory, identity => controller.handleIdentity(identity, botAccount), () => {}),
      fetchAssertion,
      onRoomLine: (room, line) => controller.handleLine(room, line),
      onDisconnect: () => controller.handleDisconnect(),
    });
    timers.push(setTimeout(() => controller.requestStop('run-timeout'), options.runTimeoutMs));
    timers.push(setTimeout(() => controller.abort('hard-timeout'), options.runTimeoutMs + options.hardGraceMs));
    client.connect().catch(() => controller.abort('login-failed'));
    const outcome = await controller.done;
    return {
      mode: 'live',
      ...outcome,
      journal: journalPath,
      sentCommands: sentKinds,
    };
  } finally {
    for (const timer of timers) clearTimeout(timer);
    if (caffeinate) {
      try {
        caffeinate.kill();
      } catch {
        // Process already exited.
      }
      caffeinate = null;
    }
    client?.close();
  }
}

async function main(): Promise<void> {
  const secret = [process.env.SHOWDOWN_PUBLIC_PASSWORD ?? ''];
  let options: LadderOptions;
  try {
    options = parseLadderArgs(process.argv.slice(2));
  } catch (error) {
    console.error(redactSecrets(String(error), secret));
    console.error(LADDER_USAGE);
    process.exitCode = 2;
    return;
  }
  if (options.help) {
    console.log(LADDER_USAGE);
    return;
  }
  let interrupts = 0;
  let active: LadderController | null = null;
  const onSigint = () => {
    interrupts++;
    if (!active) process.exit(130);
    if (interrupts === 1) active.requestStop('operator');
    else active.abort('operator-abort');
  };
  process.on('SIGINT', onSigint);
  try {
    const summary = await runLadder(options, process.env, { onController: controller => { active = controller; } });
    console.log(redactSecrets(JSON.stringify(summary, null, 2), secret));
    if (summary.mode === 'live' && summary.state !== 'done') process.exitCode = 1;
  } catch (error) {
    console.error(redactSecrets(String(error), secret));
    process.exitCode = 1;
  } finally {
    process.off('SIGINT', onSigint);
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
