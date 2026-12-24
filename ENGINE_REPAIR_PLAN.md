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

- [x] Repair room command framing in `src/live/battle-bot.ts` and verify the wire payload at the transport boundary for preview, move, Tera, and switch. A preview choice must arrive as a Showdown command such as `battle-room|/choose team 1`. Include the current request identifier where the protocol supports it. Verified by `tests/live-wire.test.ts` with the production client and an injected transport.
- [x] Enforce deadlines outside potentially blocking policy work. Schedule a legal fallback with time to transmit, submit exactly once, and discard late results. Test a slow CPU-bound policy and stale or duplicate requests. On reconnect, distinguish a choice already acknowledged from an outstanding choice that still needs submission.
- [x] Run `npm run live-match` against a local server. Require an agreed terminal result, an actual reconnect with resumed play, and a fallback transmitted within the declared budget. Make a missing assertion or timeout fail the harness. Save a timestamped transcript. Public rated play is a separate deployment assignment. Local evidence: `data/runs/live-match-2026-12-11T13-44-29.035Z-3Z4zi6/transcript.jsonl`.

### 6. Produce a usable metagame dataset

- [x] Wire the existing replay fetch/cache and inference modules to a runnable import command for dated Gen 9 OU usage data and public replays. Validate format, retain source, date, rating when available, and content hash. Deduplicate identical battle content across different replay IDs while retaining provenance. Test duplicate aliases, repeat import, rate limiting, missing rating and wrong format.
- [x] Run a real import and publish a manifest with fetched, unique, skipped and failed counts, date and rating coverage, and observed versus unknown set fields. Identify the high-rated subset and selection rule. Freeze training and evaluation partitions by battle and date. Keep copies of one battle in the same partition.

The frozen September–October 2026 pilot contains 96 train and 96 evaluation battles. The high-rated subset contains 34 train and 33 evaluation battles. Six uploads lack a rating. All 192 rows came from one pinned public mirror shard; the selection deliberately enriches both months for ratings of at least 1700. Smogon August 2026 usage supplies the prior. Full-replay reveals are retrospective labels. Unbroken Illusion can hide a move's true user.

The release [manifest](data/metagame/2026-09-10/manifest.json) and [partition hashes](data/metagame/2026-09-10/partitions.json) identify the freeze. The local export lives under `data/runs/metagame-2026-09-10-final/`. Verify the export with `npm run import-metagame -- data/runs/metagame-2026-09-10-final/selection.json data/runs/metagame-2026-09-10-final`.

### 7. Implement genuine one-turn search and the optional PPLX arm

- [x] In `src/policies/search.ts`, build hypothetical positions from the player’s observation and compatible sets. Update set probabilities from observed evidence. Use the same sampled positions for each action, choose plausible opposing responses, advance both actions through Showdown, and score the resulting positions. Preserve the existing static evaluator as a comparison arm.
- [x] Supply a hand-checked position where a plausible opposing response changes the preferred action. Show the input observations, response choices, simulator transitions and aggregate scores. Changing a real unrevealed item under otherwise identical observations and seeds must leave samples and choices identical.
- [x] Wire OpenRouter’s Decisions API into the pilot driver. Test legal candidate validation, malformed probabilities, timeout, cache hit, and offline fallback using a fake transport. With credentials available, exercise the real arm and record the model, calls, cache hits, latency and fallback count. With credentials absent, report the live arm as unrun.
- [x] Repeat heuristic, simulator-search and PPLX comparisons on the task 4 design under equal enforced deadlines. Record the actual policy that supplied each decision. Include fallback and deadline rates when judging any score gain.

**Search evidence.** Run `npm run search-witness` for the fixed Weavile position and branch logs. Showdown validates the opposing set and reproduces the private pilot stats. The positional evaluator chooses Outrage. Against Ice Punch, Dragonite faints before executing it. Search selects Heatran. The test suite also changes an actual opposing Gliscor's unrevealed item and checks that the observation, samples, and action agree across both seeded runs.

**Scope of the challenger.** `simulator-search@1.0.0` uses two sampled worlds with the same starting RNG state for each candidate within a world. It scores the worst of up to three plausible replies per candidate and averages across usable worlds. Unknown opposing sets come from the dated usage prior and curated sets. Volatile conditions, residual durations, opposing Terastallization decisions, and forced replacements beyond the first decision boundary are outside this search depth. The comparison keeps `search-oneturn@1.2.0` as the static control.

**Supervisor decision.** Promote `simulator-search@1.0.0` as the internal reference for task 8. This comparison used 60 development battles and 320 finals, with 80 finals per arm on 40 paired seeds. All 380 completed. Both held-out opponent teams used the greedy-damage pilot.

| Pilot | Wins / 80 | Difference vs heuristic (paired 95% CI, percentage points) | p95 decision time |
| --- | ---: | ---: | ---: |
| Positional heuristic | 65 | Reference | 0.05 ms |
| Static item search | 61 | −5.0 [−12.0, +2.0] | 0.26 ms |
| Simulator search | 78 | +16.25 [+5.3, +27.2] | 45.13 ms |
| Real standard Decider | 60 | −6.25 [−13.6, +1.1] | 923.07 ms |

Offense won 20/20 against each opponent under both simulator search and the heuristic. On the balance pilot team, simulator search won 18/20 against balance and 20/20 against stall. The heuristic won 9/20 and 16/20 respectively. No arm missed its five-second deadline or used a failure fallback. Simulator search supplied 4,447 decisions, delegated 351 to its planned heuristic path and encountered 33 forced choices. The standard Decider used 3,247 confirmed provider responses, zero cache hits, and 41 forced choices.

The local evidence bundle is `data/runs/m7-paired-v1/`. The source hashes in `challenger-freeze.sha256` predate the challenger's finals. `pilot-compare.json` and its report-only regeneration agree, and `independent-audit.json` reconciles scores, schedules, and pilot decision counts with the SQLite attempts. To reproduce the report, set `POKESHOW_DB_PATH=data/runs/m7-paired-v1/pokeshow.sqlite` and run `npm run pilot-compare -- --search-comparison --report-only`. For an independent check, run `python3 data/runs/m7-paired-v1/independent-audit.py`. The two-run reproducibility check is in `repeatability.json`. The full suite passed 349 tests; typecheck and compiled witness passed.

### 8. Evaluate learning and external competitive performance

The reference pilot is `simulator-search@1.0.0`. Use fresh final schedules for each challenger. Laya is paused. The target architecture combines specialized policy and value networks, opponent prediction, hidden-set inference, and Rust-accelerated search wherever validated against pinned Showdown.

- [x] **8A — Predict opponent replies and benchmark the Rust engine in parallel.** Train a CPU predictor on the frozen, dated replay partitions. Compare held-out move/switch log loss with a usage-frequency baseline. Condition on information available before either player acts and marginalize over plausible opposing sets. For the separate Rust feasibility trial, pin `pmariglia/poke-engine` with Gen 9 and Terastallization enabled. Feed both engines identical sampled positions and joint actions. Check action mapping, switch order, forced replacement, Tera, hazards, item loss, damage ranges and stochastic outcome distributions against Showdown. Record mismatches and route unsupported positions to Showdown. Benchmark usable labeled decisions per CPU-hour including state conversion, inference and fallback, at equal hardware and search budgets. Scale Rust only if supported positions agree and the end-to-end gain justifies it. [Rust engine](https://github.com/pmariglia/poke-engine) · [Build targets](https://github.com/pmariglia/poke-engine/blob/main/Makefile)

**8A predictor evidence.** The 96 September training battles yielded 4,387 labeled decisions. The 96 October evaluation battles yielded 4,680. Of 10,004 side-turns, 937 were excluded (740 fainted before acting, 105 unable to act, 90 without an action, one Illusion replacement and one ambiguous late switch). The Illusion exclusion is conservative and can discard a voluntary move. Scores describe observable decisions only.

Kaggle GPU XGBoost 3.4.1 fit 40 trees to 78 public features. The frozen [reply classifier](data/metagame/2026-09-10/reply-v1.json) scored 0.45319 switch log loss against 0.49939 global and 0.49564 species frequency. Joint switch or exact move log loss was 3.02516 against 3.07136 and 3.06761. All arms use the same conditional move distribution from 32 sampled sets. The gain measures switch prediction. A clean extraction and rescore reproduced the report byte for byte. The maximum absolute error across 64 Kaggle reference predictions was 5.70e-8 or less. See `data/runs/m8a-final/{manifest.json,report.json,reply.ipynb,audit.py}`. Battle impact remains unmeasured.

**8A Rust decision.** Keep Showdown as the training reference. The release trial passed ten targeted fixtures including the unsupported-state fallback. Across three fresh lead matchups with four seeds each and 78 action pairs per decision, Rust produced 12 raw labels with zero fallbacks. Eight matched Showdown. Extrapolated throughput was 843,305 raw Rust decisions versus 39,548 Showdown decisions per CPU-hour. Rust averages damage branches while Showdown samples one outcome per action pair. The trial cannot establish equivalent training labels or full-battle throughput. Require matched outcome estimators and broader state coverage before scaling. See `data/runs/m8a-supervisor/{summary.md,report.json}`. Typecheck, 400 Vitest tests and three release Rust tests passed.

- [x] **8B.1 — Win probability.** Fit a baseline value estimator on Kaggle using public pre-decision states and actual outcomes. Verify local parity, Brier score and calibration on the frozen evaluation partition. Evaluate the search horizon substitution on fresh paired games.

  **Decision — retain simulator-search.** The [value model](data/metagame/2026-09-10/value-v1.json) trained on 4,850 public perspectives from 96 battles. On 5,154 perspectives from 96 separate battles, Brier fell from 0.198974 to 0.193808. The paired battle bootstrap interval for the change was [−0.025728, +0.013665]. Local parity error was at most 6.45e-8. The search challenger won 37/40 against the scheduled opponents and the incumbent won 40/40. The difference was −7.5 percentage points across 20 pairs (95% CI [−18.95, +3.95]). All three losses came against greedy balance with the balance team. No fallbacks or deadline misses. The model trains on turn starts while search can reach pending switches. Older public reveals may fall outside the 400-line history. See `data/runs/m8b-value/report.json` and `data/runs/m8b-paired/value-battles.json`.

- [x] **8B.2 — Rust qualification.** Exercise 10,000 sampled positions including midgames and endgames. Compare stochastic outcomes under matched assumptions, multi-turn behavior and complete battle throughput. Route unsupported mechanics to Showdown. Require correctness and measured speed gains before scaling.

  **Trial complete — Rust did not qualify.** Two runs agreed on 4,952 field-level passes, 1,845 mismatches and 3,203 unsupported synthetic positions. Field checks can match different branches and do not prove joint agreement. Only 103/120 stochastic probes and 23/38 multi-turn steps passed. The supervisor run completed 18/24 Rust battles at 1,601 turns/s versus 21/24 Showdown battles at 4,085 turns/s. Rust spawned a process per round and followed a primary branch. This measures the current integration. See `data/runs/m8b-supervisor/summary.md` and `report.json`. Keep every position on Showdown. Start 8B.3 there. Before reconsidering Rust, isolate HP and hazard discrepancies with minimal fixtures, compare joint outcomes, and benchmark a persistent process on equivalent workloads.

- [x] **8B.3 — Monte Carlo tree search.** Search simultaneous decisions across sampled hidden worlds. Test deeper search with fixed time and node budgets against the frozen one-turn incumbent.
  - Inject an interchangeable simulation backend. Keep simulator-specific state and calls inside the adapter. Expose seeded branch creation, legal actions, simultaneous choices, forced switches and terminal results through a shared interface.
  - Use pinned Showdown for all battles and training. Defer Rust integration until it qualifies.
  - **Acceptance check.** Run the same MCTS code with Showdown and a deterministic test backend by changing only the injected adapter. Verify legal choices, branch isolation and reproducibility within each backend under fixed seeds and node budgets.
- [x] **8C.1 — Specialized neural network.** Train compact PyTorch policy and value heads on Kaggle. Mask illegal actions, export to ONNX and verify TypeScript inference parity.
- [x] **8C.2 — Search-guided reinforcement learning.** Use search visits and terminal outcomes as targets. Use Rust only on qualified positions. Track data sources, compute, throughput, and performance on Showdown.
- [x] **8C.3 — Historical champion self-play.** Mix fixed bots and prior champions, freeze each new challenger and test on fresh schedules.
- [x] **8C.4 — Team optimization.** Run evolutionary team selection using the strongest verified pilot and evaluate frozen teams separately.

- [x] **8D — Verify transfer.** Freeze team and pilot before fresh side-swapped Showdown matches. Include an independently developed opponent and experienced players when available. Record counts, paired differences and weak archetypes. Promote only with the paired 95% lower bound above zero and the declared deadline budget met.
**Local research results through 8D.** Checkmarks mean the experiments ran. Keep balance with simulator-search@1.0.0. No challenger passed promotion. Deployment stays separate.

- 8B.3 uses interchangeable adapters, 48 simulations and depth 3. Move roots use search. Preview and forced switches use the heuristic. The corrected tree isolates child states by sampled world. Discard the original mixed-world benchmark. In `data/runs/night-verified`, MCTS tied simulator-search across eight pairs (95% interval −22.3 to +22.3 percentage points).
- 8C.1–3 trained two CUDA checkpoints. The first used 10,480 mixed behavior and search rows from 60 games before the world fix. It is exploratory. The second inherited those weights and trained on 868 of 906 tagged search rows from 11 games in a fresh 16-game batch. Only 38 rows were held out. Both passed 64 ONNX parity cases. See `data/runs/night-g1/model` and `data/runs/night-fixed/model`. Compare against a clean start in future training.
- On seed 91374, guided search scored 13/16, raw MCTS and simulator-search each scored 16/16. The paired difference was −18.75 points (95% interval −49.86 to +12.36). No deadline misses, 32,974 predictor calls without error. See `data/runs/night-fixed/eval.json`. Next collection uses seeds 93100–93111 under `data/runs/night-next`. Collection alone does not update weights.
- 8C.4 evaluated six candidates over two generations. The finalist and balance both went 8/8. 8D tested frozen balance with simulator-search on transfer seed 30991. It went 2/6 against pinned RandomPlayerAI and 6/6 each against greedy stall and positional balance. All 102 scheduled battles in `data/runs/night-verified/pokeshow.sqlite` completed. No human opponents were available. Investigate setup denial, especially Calm Mind, before ladder deployment.

## Milestone 9 — Competitive baseline and accelerated training

Work in parallel. Freeze balance with simulator-search@1.0.0 as the reference. Keep local screens separate from rated evaluation.

### 9A — Public evaluation
- [ ] 9A.1 Test secure login, signed bot identity, idle-state confirmation, worker isolation and interrupted-run recovery. Verify account eligibility and current server rules before public use.
- [ ] 9A.2 Use normal rated matchmaking on the designated bot account. Review the first 20–30 games of the consecutive block. Do not challenge the owner or assume every matched opponent is human. Preserve redacted results and classify every loss.
- [ ] 9A.3 Autonomous rated deployment under engine spec §4. One rated game at a time, 100 consecutive results with version, rank, rating and timeout records.

### 9B — Rust qualification
- [ ] 9B.1 Isolate HP, hazards, residuals and forced switches. Classify adapter errors, upstream differences, stochastic variation and unsupported states.
- [ ] 9B.2 Repair with regression fixtures. Test joint outcomes, matched distributions and multi-turn chains over at least 100,000 positions before broad rollout. Require zero deterministic mismatches in supported cases and complete fallback coverage.
- [ ] 9B.3 Benchmark persistent batched workers against Showdown at equivalent budgets. Target 5× end-to-end throughput. Profile before considering native bindings.
- [ ] 9B.4 Inject only qualified states into hybrid MCTS. Verify fallback, provenance, paired strength and speed before scaling.

### 9C — Neural training
- [x] 9C.1 Compare Generation 2 initialization (3A) with fresh initialization (3B) on identical 9,474 search rows from 153 battles. Verify split, hashes, CUDA, ONNX parity and paired gameplay.
- [ ] 9C.2 Evaluate features for setup, forced switches and pending requests through controlled ablations.
- [ ] 9C.3 Repeat bounded self-play generations with archived opponents, fresh schedules, cost accounting and rollback.

### 9D — Tactical strength
- [x] 9D.1 Reproduce Calm Mind losses. Compare setup denial with the frozen incumbent against setup and controls.
- [ ] 9D.2 Calibrate opponent responses against both competitive and unpredictable play.
- [ ] 9D.3 Compare adaptive depth and node budgets under the same live deadline.
- [ ] 9D.4 Evolve teams using reviewed weaknesses. Validate on fresh paired games with a frozen pilot.

### First parallel pass — local evidence

All paths below are relative to `data/runs/`. Keep the incumbent. The first parallel pass was offline. See the rated run below.

- **9A.1 partial.** Secure password assertion and single friendly controller tested offline. The friendly driver remains separate from rated matchmaking. Rated login and play verified below.
- **9B.1–2 partial.** Native fixtures reproduced excess Spikes damage at two and three layers. Isolated Toxic Orb cases agreed. The adapter now excludes additional unsupported states. On the revised 10,000-position harness the lab patch reduced mismatches from 1,676 to 1,257 with 4,586 unsupported in both arms. Independent rerun `m9-supervisor/summary.md` reproduced 4,157 passes, 107/120 stochastic probes and 23/38 multi-turn steps. Keep Rust disabled. Compare `m9-rust2-baseline` and `m9-rust2-patched`. Next isolate remaining HP and forced-switch divergences.
- **9C.1 screen.** Both CUDA models used 10 epochs and seed 42. 138 training battles and 15 held-out battles yielded 8,821 and 653 examples. Repeated states remain, including 22 evaluation inputs also seen during training. A/B top-choice agreement was 77.8%/68.9%, Brier 0.276/0.279. Both trail a constant 0.5 on Brier. See `m9-gen3/{A,B}/`. Seed 94523 in `m9-gen3/screen.json` yielded 15/16 for A and 16/16 each for B, raw MCTS and simulator-search. No inference errors or deadline misses. Increase opponent diversity before comparing again.
- **9D.1 experiment complete, weakness unresolved.** Adding plausible setup replies and increasing boost weights tied the incumbent 6/12 each on upstream random. Six side-swapped seed pairs, difference zero, 95% interval ±66.4 points. See `m9-setup2/setup-eval-upstream-random.json`. Investigate PP exhaustion and repeated defensive turns. Older slot-level intervals are superseded.

### Rated deployment and Generation 4

- **9A live.** The configured account authenticated with signed user type 10. Display rank was blank. The server confirmed idle status before matchmaking. The first rated Gen 9 OU game ended in a loss after 30 turns. Elo stayed 1000, 39 decisions with zero rejections, deadline misses or fallbacks. Journal at `data/runs/ladder-m9-001/journal.jsonl`. The remaining schedule is nine sequential batches of 11 in `data/runs/ladder-m9-block/`. Inspect progress.log and journals before attempting any resume. Never start a second runner alongside it. Public moves are collected from game two when available. A transient empty search event interrupted game two before room delivery. Rejoining the same room recovered the match, which ended in a 27-turn rated loss. The driver now allows ten seconds for room delivery before treating a confirmed search as dropped. Opponent humanity and exact rank are unverified. Keep 9A.2 and 9A.3 open pending review and completion.
- **Room recovery.** Game three changed room address mid-session. The initial recovery probe incorrectly interpreted the tier line as a tie. The subsequent exact terminal event confirmed a 56-turn loss. The journal retains the abandoned event plus its recovered result. Its rating delta and full move trace were unavailable. The original private suffix was redacted. Test same-battle renames and keep private wire addresses in memory. Use standings with `--profile <userid>` for public Elo when available.
- **9B continuing.** Preserve all compatible faint branches before forced replacements. The updated 10,000-position run in `data/runs/m9-gen4/rust` recorded 4,179 passes, 1,235 mismatches and 4,586 unsupported. Persistent Rust improved small-batch wall time by 3.00× on the pinned build and 3.04× on the patch compared with new processes. Larger batches on the pinned build gained 1.42×. These are process benchmarks only. No routing.
- **9C.2 Gen4.** Fresh training with battle weighting, disjoint encoded states and separate value calibration. CUDA ran 20 epochs. Final Brier 0.19244 vs 0.25 over 983 rows in 23 battles. Different splits preclude direct Gen3 comparison. Seed 97712, 16/16 for each of Gen4, Gen3B, raw MCTS and simulator-search in `data/runs/m9-gen4/screen.json`. The first two report labels are gen3-a and gen3-b respectively. Keep the incumbent and diversify the next benchmark.

### Next research checkpoint — Generation 5

See [the evidence review](GEN5_RESEARCH.md) for data sources, experiments and stop criteria. Preserve the frozen ladder block.

- [x] Repair request-slot mapping in neural switch features and test action permutations, branch reveals and unsupported leaves.
- [x] Fixed-node screen in `data/runs/gen5-panel-v1`, seed 710620. All 320 games completed, zero rejected choices, deadline misses or unplanned fallbacks. Each arm used the same balance roster. Tree arms used eight simulations, two worlds and depth three. Gen4 is the frozen teacher. All challengers withheld. See report.json, audit.json and driver.snapshot. The first driver records game-level transcript presence and arm-level decision totals. Later revisions also check per-game counts and retire timed-out instances.
  - Scores from 32 paired seeds per arm were simulator-search 9/64, raw MCTS 8.5/64, root-only 6/64, leaf-value-only 1/64 and combined 4/64. Leaf-value-only minus incumbent was −0.125 [−0.244, −0.006] before multiple-comparison adjustment. The other three paired intervals include zero. These are exploratory results on a fixed team and uneven matchup panel.
  - All five arms scored zero in the three setup cells (120 games). The incumbent collected all nine wins against balance and stall. These results cannot estimate ladder win rate or separate pilot and team quality.
- [x] Run the 10,000-game parser diagnostic. August–September 2026 selection from 91,110 eligible records, 251,047 turns, 450,725 observed reply rows, 502,094 value rows. No first/last-turn feature discrepancies. See `data/runs/gen5-qa/{manifest,prefix,collisions}.json` and AGENTS.md for reproduction.
- [x] Screen 50,000 development games for chronology and label risks. See `data/runs/gen5-qa50/{chronology,labels}.json`. All 50,000 reconciled. Of 2,261,907 observed replies, 130,298 were flagged including 104,319 move rows flagged solely for pivoting. Preserve the voluntary pivot choice separately from replacement. Check external aliases before merging additional shards.
- [x] Compare legacy and Gen5 action features on identical fresh positions. Run `data/runs/gen5-action-pp` with 72 completed games, 0 failures, seed 710512, 8 nodes and three curated teams. See `data/runs/gen5-action-v2/report.json`. Among 7,722 positions, legacy slot-free collisions affected 5,497/7,395 eligible non-Tera move sets and 4,245/6,249 switch sets. Both fell to zero with 128 action features, including when removing the two identity fields. No strength claim.
- [x] Prepare versioned public reply data. `data/runs/gen5-replies-v2` supersedes v1. Of 2,261,907 observed decisions, exclude 25,979 ambiguous executions and 57,072 remaining rows in 1,518 possible Illusion games. The resulting 1,903,618 training and 275,238 development rows predict observed actions only. The cutoff is September 24 UTC. October and later data were not used.
- [x] Compare the frozen 8A switch classifier against training frequency. After removing 26 overlapping development battles, 6,235 games yielded battle-weighted log loss 0.42343 vs 0.47239. Paired difference −0.04896 [−0.05031, −0.04760]. Excluding short or forfeited games also favored 8A. This is historical development evidence.
- [x] Check positional switch scoring with `data/runs/gen5-action-v2/slot-audit.json`. The old resolver addressed the wrong entry in 13,400/24,202 switch options. Sorting by request slot changed the highest-scoring action set in 1,042/7,722 saved move positions. This measures sensitivity, not battle losses.
- [x] Initial request-order probe `data/runs/gen5-setup-probe` with seed 710621. Both simulator-search variants finished 0/6 against the setup opponents. All 12 games included setup decisions. This is three matchup seeds, insufficient to estimate general improvement.
- [x] Replay all 12 setup losses and isolate early setup windows. Compare the original pilot, request ordering, counterplay with the original lead, and counterplay with a new lead across balance and pressure. See `data/runs/gen5-defence-v1` (710631, one repeat) and `data/runs/gen5-defence-repeat` (710643, two repeats). All 288 games replayed with matching outcomes and turn counts. Both seats had the same five-second deadline, with zero misses or fallbacks across 20,239 recorded decisions. This controls the maximum budget, not actual CPU use.
- [x] On the repeat, pressure with the original pilot scored 6/12 against setup and 12/12 on controls. Request ordering alone scored the same. Counterplay with the original lead scored 11/12 and 12/12. Changing leads scored 11/12 and 10/12. Balance with the original pilot scored 0/12 and 2/12. The pressure counterplay gain over its own original pilot was +0.208 [−0.004, +0.421] across 12 pairs. The first screen favored the alternate lead, so preselect the original-lead counterplay challenger for a fresh comparison. No promotion.
- [x] Test a separate hazard team and upstream random pilot, guard disguised branch identities and verify public feature reconstruction against both Showdown seats. The random pilot is a weak control. Historical Illusion ambiguity and transfer to strong unfamiliar opponents remain open.
- [x] Package 1,712,074 fit and 191,544 tuning rows in `data/runs/gen5-gpu-v1`. Add opt-in root reply sampling and a local parity and development scorer. Synthetic weights verify mechanics only.
- [x] Train [Gen5 Reply MLP 710642](https://www.kaggle.com/code/saatvikpdixit/gen5-reply-mlp-710642/edit) on private interactive Kaggle CUDA with internet disabled. Cancelled queued version 381768636 before running the cell. The interactive model is local in `data/runs/gen5-gpu-v1/gen5reply.json`. See training.json for hashes and the tuning curve. Tesla T4, 20 epochs, selected epoch 20. Maximum absolute parity error across 64 examples was 1.27e-7.
- [x] Score 274,018 decisions across 6,235 development games after 26 overlap exclusions. Switch log loss 0.38018 vs 0.42343 for frozen 8A, paired difference −0.04325 [−0.04451, −0.04199]. Setup 0.19560 vs 0.23638 and Tera 0.12650 vs 0.14635 against training frequencies. All three beat frequency on paired intervals. See development.json. These are observational labels, separate from legal search targets.
- [x] Fixed-node screen in `data/runs/gen5-reply-panel-v1` with seed 710701 and two repeats. All 96 games replayed successfully. Pressure team scores out of 32 were raw MCTS 25, reply-guided MCTS 22 and original-lead counterplay 26. Reply sampling reached 821/1,003 searched moves. Against raw MCTS the paired score difference was −0.09375 [−0.35508, +0.16758] across 16 pairs. Neither challenger cleared the promotion threshold.
- [x] Diagnose rain at seed 710701. See `data/runs/gen5-rain-v1/probe.json`. Reproduced all 16 original raw and guided games and replayed 16 single-decision interventions. The four guided losses came from two mirrored pairs. Great Tusk used Rapid Spin instead of Headlong Rush into Gastrodon’s Recover on turn 6. In the other pair Rillaboom saved Tera when using U-turn against Zapdos on turn 1. Giving either guided choice to raw reversed the wins. Swapping in the raw choice did not restore guided wins. Later choices diverged again. Avoid a hard-coded move rule.
- [x] Fresh rain screen in `data/runs/gen5-rain-v1` with seed 710702, six repeats and final argument `rain`. All 120 games replayed. Raw, full and switch-only each scored 16/24. Full minus raw was 0 [−0.358, +0.358] across 12 paired seeds. Tera-only scored 18/24, difference +0.083 [−0.100, +0.267]. Setup-only matched raw choice-for-choice with zero changed weights in 3,312 root samples. No promotion. This single opposing team cannot establish general rain performance.
- [ ] Test transfer to fresh strong teams with actual setup opportunities, then compare under matched compute. Preserve the checkpoint, keep guidance opt-in and reserve deployment for joint review.

## Handoff to the supervisor

For each assigned task, include the revision, affected paths, exact commands from the project root, a cheap reproducer, and an acceptance table with expected result, observed result and artifact path. Label unavailable credentials, opponents or datasets and identify the claim each gap leaves unverified. Include completed, failed and excluded counts. Keep secrets out of artifacts. Finish the DOX pass and send the handoff to the user, who will request supervisor review.
