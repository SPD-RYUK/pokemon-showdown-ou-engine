import { finalTurnFromLog, playbackBattle, runBattle, type PlaybackIssue } from '../engine/battle.js';
import { validateTeamText, type Team } from '../engine/validate.js';
import type { BatchManifest } from '../schedule/manifest.js';
import { configForBattle } from '../schedule/runner.js';
import { toScheduledBattle, type ResultsStore } from '../storage/sqlite.js';

export interface ReplayMismatch {
  battleId: string;
  reason: string;
}

export interface ReplayFailure {
  battleId: string;
  error: string;
}

export interface PlaybackBattleIssue extends PlaybackIssue {
  battleId: string;
}

export interface PlaybackSection {
  checked: number;
  matched: number;
  issues: PlaybackBattleIssue[];
  mismatches: ReplayMismatch[];
  failures: ReplayFailure[];
}

export interface PolicyRerunSection {
  checked: number;
  matched: number;
  mismatches: ReplayMismatch[];
  failures: ReplayFailure[];
}

export interface TurnMismatch {
  battleId: string;
  storedTurns: number;
  logTurns: number;
}

export interface TurnAgreementSection {
  checked: number;
  matched: number;
  mismatches: TurnMismatch[];
}

export interface ReplayReport {
  /** Battles checked by recorded-choice playback. */
  checked: number;
  /** Battles where every requested check matched (playback, plus policy rerun when requested). */
  matched: number;
  mismatches: ReplayMismatch[];
  failures: ReplayFailure[];
  playback: PlaybackSection;
  policyRerun: PolicyRerunSection;
  turnAgreement: TurnAgreementSection;
}

function teamFor(manifest: BatchManifest, teamId: string, cache: Map<string, Team>): Team {
  const cached = cache.get(teamId);
  if (cached) return cached;
  const ref = manifest.teams[teamId];
  if (!ref) throw new Error(`Manifest ${manifest.batchId} has no team "${teamId}"`);
  const validation = validateTeamText(ref.text, manifest.format, ref.source);
  if (!validation.legal) throw new Error(`Illegal team ${ref.source}: ${validation.problems.join('; ')}`);
  cache.set(teamId, validation.team);
  return validation.team;
}

/**
 * Verify completed battles three ways, reported separately:
 *
 * 1. Recorded-choice playback: a fresh simulator is driven with the stored
 *    format, teams, seed and each side's accepted choices (no policy needed).
 * 2. Policy rerun (only when `policyRerun` is set): policies are re-run from
 *    their seeds and their accepted choices compared with the transcript.
 * 3. Raw-log turn agreement: stored turn counts vs the final `|turn|` marker
 *    in each battle's public log.
 */
export async function replayBatch(options: {
  store: ResultsStore;
  manifest: BatchManifest;
  battleIds?: string[];
  limit?: number;
  policyRerun?: boolean;
}): Promise<ReplayReport> {
  let rows = options.store.completedBattles(options.manifest.batchId);
  if (options.battleIds) rows = rows.filter(row => options.battleIds!.includes(row.id));
  if (options.limit !== undefined) rows = rows.slice(0, options.limit);

  const playback: PlaybackSection = { checked: 0, matched: 0, issues: [], mismatches: [], failures: [] };
  const policyRerun: PolicyRerunSection = { checked: 0, matched: 0, mismatches: [], failures: [] };
  const turnAgreement: TurnAgreementSection = { checked: 0, matched: 0, mismatches: [] };
  const teamCache = new Map<string, Team>();
  let matchedAll = 0;

  for (const row of rows) {
    const expected = row.result!;
    const logTurns = finalTurnFromLog(expected.log);
    const storedTurns = expected.turns;

    turnAgreement.checked++;
    if (logTurns === storedTurns) turnAgreement.matched++;
    else turnAgreement.mismatches.push({ battleId: row.id, storedTurns, logTurns });

    let playbackOk = false;
    playback.checked++;
    try {
      const played = await playbackBattle({
        id: row.id,
        format: options.manifest.format,
        seed: row.seed,
        p1: { name: row.p1.name, team: teamFor(options.manifest, row.p1.teamId, teamCache), choices: expected.choices.p1 },
        p2: { name: row.p2.name, team: teamFor(options.manifest, row.p2.teamId, teamCache), choices: expected.choices.p2 },
      });
      const reasons: string[] = [];
      if (played.winner !== expected.winner) reasons.push(`winner ${played.winner} != ${expected.winner}`);
      if (played.turns !== logTurns) reasons.push(`turns ${played.turns} != log ${logTurns}`);
      for (const issue of played.issues) playback.issues.push({ battleId: row.id, ...issue });
      if (reasons.length > 0) playback.mismatches.push({ battleId: row.id, reason: reasons.join('; ') });
      playbackOk = reasons.length === 0 && played.issues.length === 0;
      if (playbackOk) playback.matched++;
    } catch (error) {
      playback.failures.push({ battleId: row.id, error: error instanceof Error ? error.message : String(error) });
    }

    let rerunOk = !options.policyRerun;
    if (options.policyRerun) {
      policyRerun.checked++;
      try {
        const rerun = await runBattle(configForBattle(options.manifest, toScheduledBattle(row), teamCache));
        const reasons: string[] = [];
        if (rerun.winner !== expected.winner) reasons.push(`winner ${rerun.winner} != ${expected.winner}`);
        if (rerun.turns !== logTurns) reasons.push(`turns ${rerun.turns} != log ${logTurns}`);
        if (JSON.stringify(rerun.choices) !== JSON.stringify(expected.choices)) reasons.push('accepted choices differ');
        if (reasons.length > 0) policyRerun.mismatches.push({ battleId: row.id, reason: reasons.join('; ') });
        else {
          policyRerun.matched++;
          rerunOk = true;
        }
      } catch (error) {
        policyRerun.failures.push({ battleId: row.id, error: error instanceof Error ? error.message : String(error) });
      }
    }

    if (playbackOk && rerunOk) matchedAll++;
  }

  const mismatches: ReplayMismatch[] = [
    ...playback.mismatches,
    ...playback.issues.map(issue => ({
      battleId: issue.battleId,
      reason: `${issue.player} position ${issue.position}: ${issue.kind} - ${issue.detail}`,
    })),
    ...policyRerun.mismatches,
  ];

  return {
    checked: playback.checked,
    matched: matchedAll,
    mismatches,
    failures: [...playback.failures, ...policyRerun.failures],
    playback,
    policyRerun,
    turnAgreement,
  };
}
