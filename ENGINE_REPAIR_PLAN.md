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

## Checkpoint 1 resubmission — agent assignment after review of `868fae4`

**Deliverable.** Close the four findings below and return the evidence to the user for supervisor review. Stop at Checkpoint 1. The reviewed run passed 117 tests, reproduced 1,000 battles, matched all 100 worker-check IDs, and used matching seeds in its submitted final experiments. Preserve those artifacts as the comparison baseline. The outstanding failures appear in a forced simulator correction, a real private request, and deliberately damaged experiment records.

### A. Reproduce and fix the duplicate choice on a corrected request

- [ ] Add a real simulator integration test using seed `[11,22,33,44]`. Lead with uninvested Pressure Corviknight (Brave Bird), with Rough Skin Garchomp (Earthquake) on the bench. Oppose it with Magnet Pull Magnezone (Thunderbolt). Choose the first preview option, attempt `switch 2` on Corviknight’s first move request, then choose the first legal action. Capture both the error and corrected request from the pinned simulator.
- [ ] On the reviewed revision, show that the transcript contains two accepted turn-one moves for Corviknight and that recorded-choice playback reports issues. Fix the stream handler in `src/engine/battle.ts` and its decision bookkeeping in `src/engine/chooser.ts`. For an unavailable choice followed by an updated request, wait for that correction, recompute legal actions, and submit once. Preserve recovery for an invalid choice that receives no updated request.
- [ ] Verify one rejected switch, exactly one accepted replacement move on turn one, and an eligible switch on the later forced-switch decision. Feed the accepted transcript into `playbackBattle`. Require the original winner and turn count, full consumption, and zero illegal, missing or unused choices. Retain tests for waits and numbered requests.

### B. Preserve exact HP from the player’s private request

- [ ] Use the same Corviknight fixture to capture the observation received by the policy. Its initial private condition is `337/337`; Showdown supplies five non-HP stats. On the reviewed revision the evaluator returns 400. Add this regression before changing the estimator.
- [ ] Read exact current and maximum HP at the private-request boundary in `src/engine/state.ts` and carry them into the own-side observation. Use those values in `src/policies/damage.ts`, including for injured Pokémon. Keep public opponent percentages on the existing estimation path. Handle a fainted condition with zero current HP and retain a previously observed maximum when available.
- [ ] Assert exact own HP of 337 at full health and the exact numerator after damage. For an opponent at public `50/100` with estimated maximum 400, assert estimated remaining HP of 200. Include a private exact denominator of 100 so visibility determines interpretation. Bump versions of the policies whose decisions can change.

### C. Audit every result against its frozen schedule

- [ ] Change `compareArms` in `src/report/matching.ts` to take the pre-battle manifests for both arms. Derive expected pair count and both orientations from the frozen design. Verify the manifests agree on matchup, opponent identity, pilot side, simulator seed and both role-specific policy seeds, allowing the declared experimental variable to differ. Check each observed row against its own manifest as well as its counterpart.
- [ ] Update the team-search and pilot-comparison drivers, benchmark report and standalone pairing auditor to pass the stored manifests. An unknown manifest, missing orientation, failed row, duplicate row or changed seed must withhold promotion and identify the affected matchup, arm and field.
- [ ] Starting with 20 complete pairs, remove both orientations of one pair from **both** arms. Require 19 observed out of **20 expected**, an incomplete verdict and promotion withheld. Separately alter one pilot policy seed, one opponent policy seed, and the same simulator seed in both arms while preserving the manifests. All three must fail. Reordering intact rows must preserve the score, interval and audit result.

### D. Give every baseline the same development schedule and reserve final opponents

- [ ] In `scripts/pilot-compare.ts`, freeze separate development and final opponent manifests before running selection. Identify every opponent by policy ID and version plus team hash. A concrete local design uses random-legal on the curated offense team for development, then greedy-damage on balance and stall for finals. This holds out both the final opponent policy and its team identities from the development opponent pool. Keep the candidate-side teams and seed budgets consistent within each phase.
- [ ] Score all three development baselines on exactly the same matchups, sample counts, side swaps and seeds. Include self-policy matchups when the baseline also pilots the opponent. Attribute outcomes by scheduled pilot role and side, which remains unambiguous even when policy IDs match. Apply the same role-based scoring to finals if the selected incumbent shares a policy with a final opponent.
- [ ] Fail selection on incomplete development coverage. Freeze the selected incumbent and tie-break rule before final results are available. Test equal development schedules, disjoint opponent pools, shared-policy role scoring, and exact final-arm pairing. Record opponent manifests and coverage in the report. Describe these as internal held-out opponents; external competitive validation belongs to a later assignment.

### Resubmission evidence

1. Run each new regression against the reviewed behavior and include the observed failure and passing reproduction command. Run `npm run typecheck` and `npm test` after the fixes.
2. Use a new run directory and database for `npm run reliability`, `npm run team-search`, `npm run pilot-compare`, and a small benchmark through the CLI. Redirect the worker-check database and generated reports there as well. Keep the evidence under `data/runs/checkpoint1/` intact.
3. Report the four independent reliability counts: completed IDs, raw-log turn matches, recorded-choice playbacks, and deterministic policy reruns (1,000 each), plus 100 matching one-worker IDs. Report the Magnet Pull fixture separately so a batch with zero rejections cannot satisfy that check.
4. Return the revision, commands, artifact paths, frozen schedules, observed and expected pair counts, seed-tampering results, and competitive intervals. Give the supervisor one cheap command per finding. A correctly measured negative result completes the experiment. Finish the DOX pass and hand the checkpoint back to the user.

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
