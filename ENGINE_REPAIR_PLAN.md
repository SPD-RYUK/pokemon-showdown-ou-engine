# Gen 9 OU engine repair and acceptance plan

**Assignment.** Repair the findings from the supervisor review of revision `ed73cc2`. Deliver the first checkpoint after tasks 1–4. Tasks 5–8 cover the remaining implementation and research work. The [engine specification](GEN9_OU_ENGINE_PLAN.md) owns the competitive objectives. The [repository contract](AGENTS.md) owns implementation and verification rules.

**Starting evidence.** The reviewed revision passed 80 tests and completed 1,000 seeded battles. All 1,000 stored turn counts disagreed with the protocol logs. The reviewed pilot cell shared 0 of 10 simulator seeds across arms. The reviewed team final shared 0 of 20. Preserve the original artifacts so the supervisor can distinguish historical results from repaired runs.

**Working method.** Read the applicable DOX chain. For each defect, add a regression test, run it against the old behavior, implement the fix, and record the passing command. Use a fresh run directory and SQLite database for experiments, including worker-check output. Bump versions for changed policies. Keep the pinned Showdown simulator, player-private observation boundary, and single results writer.

## First assignment — restore trustworthy evidence

### 1. Fix turn counts and replay the recorded decisions

- [ ] In `src/engine/battle.ts`, parse the complete numeric turn field. Cover turns 1, 9, 10, 16 and 100. In the reliability audit, independently read the final turn marker from each public log. Historical fixture `rel-01-0000` should yield 16.
- [ ] In `src/report/replay.ts`, drive a fresh simulator with the stored format, teams, seed and each side’s accepted choices in request order. Send nothing on a wait request. Report missing, illegal or unused choices with battle ID and request position. Test that playback still works when the original policy is unavailable and detects a truncated transcript.
- [ ] Keep policy determinism as a separate check. Report recorded-choice playback, policy rerun, and raw-log turn agreement separately. Legacy reports with bad counts can be regenerated from stored evidence into new output with the original run ID and correction provenance.

### 2. Correct the baseline evaluator and player state

- [ ] In `src/policies/damage.ts`, distinguish exact own-side HP from public opponent HP percentages. For an opponent with estimated max HP 400 at 50/100 public HP, a fixed 100 damage is 25% of maximum and leaves an estimated 100 HP. Use only visible inputs for the estimate.
- [ ] Compare ordinary Tera damage against pinned Showdown fixtures. Cover matching original and Tera type (2× STAB), newly acquired Tera type (1.5×), and an attack using the retained original STAB after Terastallization. Exercise both the activation turn and a subsequent turn.
- [ ] In `src/engine/state.ts`, test a Dragonite that gains two Attack stages, switches out normally, and returns. Assert zero Attack stages in the observation delivered to the policy. Check an uninterrupted boosted active Pokémon as the control.

### 3. Scope rejection recovery to one decision

- [ ] Exercise the local stream path through `src/engine/chooser.ts` and `src/engine/battle.ts` with no rqid. Reject switch slot 2, retry the same decision, advance the simulator, then offer slot 2 again. Assert the retry excludes it and the later decision includes it.
- [ ] Track the pending decision lifecycle explicitly, including a corrected request after rejection. Verify that a rejected choice stays out of the accepted transcript and a correction cannot submit two choices for the same pending decision. Keep coverage for numbered requests and waits.

### 4. Repair experimental pairing and repeat the measurements

- [ ] In `src/schedule/manifest.ts`, separate experiment schedule identity from per-arm storage IDs. Freeze opponent, side assignment, simulator seed, and role-based policy seeds once per matchup. Reuse those values across arms while preserving unique battle IDs. Test by generating two differently named arms and comparing the schedules.
- [ ] In both experiment drivers and the benchmark report, match rows by scheduled matchup, seed and side. Reject duplicate, missing or failed members before calculating promotion. Shuffle row order and remove a row in tests. The shuffled result must be identical and the incomplete result must withhold promotion with counts.
- [ ] Select and freeze the strongest curated team on development matches before opening the final schedule. Freeze the pilot incumbent the same way. Compare candidate and incumbent against the same held-out opponents. Compute one score difference per side-swapped pair, count a tie as 0.5, and apply the specified paired 95% interval. Report actual sample sizes and worst opponent matchups from the matchup data.
- [ ] Run `npm run typecheck`, `npm test`, `npm run reliability`, `npm run team-search`, and the available local arms of `npm run pilot-compare`. Give the supervisor manifests, database paths, replay commands and an independent audit command. Identify the existing item-sampling policy by its actual behavior in the comparison report.

**Checkpoint 1 passes when** 1,000/1,000 IDs complete, stored turns agree with raw logs for every battle, all recorded-choice playbacks reproduce winner and turn count, and all 100 worker-check IDs match across worker counts. Every compared arm must have exact seed and side matches for every declared pair. Report any discrepancy by ID. A negative competitive result is a valid outcome.

## Remaining assignments — complete the engine

### 5. Finish the local live adapter

- [ ] Repair room command framing in `src/live/battle-bot.ts` and verify the wire payload at the transport boundary for preview, move, Tera, and switch. A preview choice must arrive as a Showdown command such as `battle-room|/choose team 1`. Include the current request identifier where the protocol supports it.
- [ ] Enforce deadlines outside potentially blocking policy work. Schedule a legal fallback with time to transmit, submit exactly once, and discard late results. Test a slow CPU-bound policy and stale or duplicate requests. On reconnect, distinguish a choice already acknowledged from an outstanding choice that still needs submission.
- [ ] Run `npm run live-match` against a local server. Require an agreed terminal result, an actual reconnect with resumed play, and a fallback transmitted within the declared budget. Make a missing assertion or timeout fail the harness. Save a timestamped transcript. Public rated play is a separate deployment assignment.

### 6. Produce a usable metagame dataset

- [ ] Wire the existing replay fetch/cache and inference modules to a runnable import command for dated Gen 9 OU usage data and public replays. Validate format, retain source, date, rating when available, and content hash. Deduplicate identical battle content across different replay IDs while retaining provenance. Test duplicate aliases, repeat import, rate limiting, missing rating and wrong format.
- [ ] Run a real import and publish a manifest with fetched, unique, skipped and failed counts, date and rating coverage, and observed versus unknown set fields. Identify the high-rated subset and selection rule. Freeze training and evaluation partitions by battle and date. Keep copies of one battle in the same partition.

### 7. Implement genuine one-turn search and the optional PPLX arm

- [ ] In `src/policies/search.ts`, build hypothetical positions from the player’s observation and compatible sets. Update set probabilities from observed evidence. Use the same sampled positions for each action, choose plausible opposing responses, advance both actions through Showdown, and score the resulting positions. Preserve the existing static evaluator as a comparison arm.
- [ ] Supply a hand-checked position where a plausible opposing response changes the preferred action. Show the input observations, response choices, simulator transitions and aggregate scores. Changing a real unrevealed item under otherwise identical observations and seeds must leave samples and choices identical.
- [ ] Wire OpenRouter’s Decisions API into the pilot driver. Test legal candidate validation, malformed probabilities, timeout, cache hit, and offline fallback using a fake transport. With credentials available, exercise the real arm and record the model, calls, cache hits, latency and fallback count. With credentials absent, report the live arm as unrun.
- [ ] Repeat heuristic, simulator-search and PPLX comparisons on the task 4 design under equal enforced deadlines. Record the actual policy that supplied each decision. Include fallback and deadline rates when judging any score gain.

### 8. Evaluate learning and external competitive performance

- [ ] Train the opponent predictor and value estimator on task 6’s frozen partitions. Export versioned models and demonstrate local inference on saved player-visible observations. Compare held-out prediction log loss and win-probability calibration with the specified baselines.
- [ ] Train the action ranker using search decisions and battle outcomes. Change one model at a time with team, opponent pool and deadline fixed. Report paired gains or regressions by archetype, including latency. Promote only under the spec’s confidence criterion.
- [ ] Record coverage against an independent opponent and experienced players when available. Name missing coverage explicitly. For a separately assigned public ladder run, follow section 4 of the binding spec and retain its full consecutive-game record.

## Handoff to the supervisor

For each assigned task, include the revision, affected paths, exact commands from the project root, a cheap reproducer, and an acceptance table with expected result, observed result and artifact path. Label unavailable credentials, opponents or datasets and identify the claim each gap leaves unverified. Include completed, failed and excluded counts. Keep secrets out of artifacts. Finish the DOX pass and send the handoff to the user, who will request supervisor review.
