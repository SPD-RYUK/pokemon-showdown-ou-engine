# DOX — pokeshow-ai

## Purpose

Gen 9 OU autonomous ladder engine. The deliverable is one deployed competitor:
a versioned team paired with the autonomous policy that pilots it. Work is
measured in reproducible local battles first, then competitive ladder results.

The binding spec is `GEN9_OU_ENGINE_PLAN.md` at the repo root. This file is the
local operating contract; the plan owns behavior and acceptance criteria.

`ENGINE_REPAIR_PLAN.md` maps supervisor findings to repair tasks, regression
checks, and the evidence required for the next review.

`GEN5_RESEARCH.md` records the replay audit, source links and proposed
Generation 5 experiments. The engine spec and repair plan still own acceptance.

## Long-term architecture

- Optimize a frozen team and pilot together. Track live results separately
  from simulator scores. Use ordinary rated Gen 9 OU matchmaking for human evaluation. Never require the owner to play.
- Build opponent models from dated competitive replays. Condition hidden
  worlds on the visible prefix. Use the policy head to allocate MCTS visits
  among legal actions and the value head to estimate eventual match score.
- Keep simulation interchangeable. Showdown defines legal actions and
  mechanics. Enable Rust only for independently qualified states where
  end-to-end throughput improves. Route everything else to Showdown.
- Mix fixed opponents and archived champions in self-play. Store search
  visits and terminal outcomes with versioned provenance. Review live losses
  for inference, tactics, team and execution errors. Reproduce them locally
  before using them in development. Protect held-out evaluation schedules.
- Train policy and value heads on Google Colab GPUs via the `colab` CLI (not
  Kaggle), verify ONNX/JSON parity locally, and freeze each challenger. Feed
  only verified improvements back into the champion pool and team search.
  Milestone 9 owns the next qualification gates.

## Ownership

- `src/engine/` owns the simulator adapter: team validation, battle streaming,
  request parsing, observations, and legal-action enumeration.
- `src/policies/` owns the shared `choose(observation, legalActions)` interface
  and every pilot. `search-oneturn` ranks static sampled states.
  `simulator-search` samples compatible opponent teams in `search-sets.ts`,
  reconstructs both seats in `search-position.ts`, and scores branches after
  one simultaneous decision in the pinned simulator. `mcts.ts` owns the
  experimental tree and Showdown adapter. Child states and rejected edges
  stay scoped to each sampled world. `neural-*.ts` owns feature encoding,
  inference and rollout collection. Exclude wall-clock markers from policy
  history while preserving raw simulator logs.
- `src/schedule/` owns stable battle IDs, seeded schedules, and worker
  orchestration.
- `src/storage/` owns the single SQLite results writer and replay records.
- `src/report/` owns benchmark and reliability reports, replay verification
  (recorded-choice playback, policy rerun, raw-log turn agreement), cross-arm
  matchup matching, and the paired-interval promotion statistics.
- `src/data/` owns replay-archive ingestion (provenance, dedupe, coverage) and
  hidden-set inference from what a replay reveals. `replies.ts` reconstructs
  public pre-turn observations for opponent prediction. Sample hidden sets
  using only information available at that point. Full replay hashes identify
  partitions and must never seed predictions.
- `rust/` owns the isolated Gen 9 poke-engine trial. Pin the crate and lockfile.
  Showdown supplies the reference results for all mechanics comparisons.
- `src/team/` owns evolutionary team search: single-choice mutations,
  screening features, survivor selection, and the champion archive.
- `src/live/` owns the live Showdown protocol adapter (WebSocket client and
  battle bot) behind the same policy interface.
- `src/cli.ts` is the user-facing entry point (`validate`, `simulate`,
  `resume`, `replay`, `report`, `benchmark`).
- `scripts/` holds milestone drivers: `reliability.ts`, `team-search.ts`,
  `pilot-compare.ts`, `live-match.ts`, plus read-only audit tools
  `audit-turns.ts` and `audit-pairing.ts`.
- `data/metagame/` holds replay release manifests, compact priors, and the frozen reply model.
- `data/teams/` holds committed curated teams; `data/runs/` holds ignored run
  artifacts.
- `data/models/` holds ignored downloaded model weights. `gen5-entity-high-elo-v1/`
  is the single finalized Gen 9 OU neural checkpoint (`d_model=256, nhead=8, num_layers=4`, 3.85M params).
- `tests/` holds the acceptance evidence: hidden-information isolation, forced
  switches, rejected choices, ties, interrupt/resume recovery, and
  cross-worker reproducibility.

## Local Contracts

- Simulator: `pokemon-showdown` pinned exactly in `package.json`. Never float
  the version. Every team is validated with the pinned Gen 9 OU validator before
  a battle is scheduled; Showdown does not validate teams at battle start.
- Policy interface: every policy implements `choose(observation, legalActions)`
  and must be pure with respect to its inputs plus its own seeded PRNG. A policy
  may only see player-visible state.
- Observations come from that player's private request plus visible battle
  events. Hidden opponent sets, items, EVs, and unrevealed moves never enter an
  observation.
- Live choices are room-scoped commands. At the WebSocket boundary the frame
  is `room|/choose choice|rqid` when the request carries an ID and
  `room|/choose choice` when it omits one. Simulator choices stay unframed.
  The local match runs primary policies in persistent worker threads. The
  socket thread reserves time for a legal fallback. After reconnect, a
  same-frame `|sentchoice|` acknowledges the server request. An outstanding
  request can reuse the last locally submitted ID.
- Freeze public Gen 9 OU replays by normalized-log content hash. Keep all
  source aliases, original retrieval dates, upload times and available ratings.
  Partition by earliest known public upload in UTC. Undated battles are
  excluded. High-rated membership uses the lowest known alias rating.
  Observed sets summarize a full replay and may only be used as retrospective
  labels. Turn-level policy inputs must be reconstructed from the visible prefix.
  Smogon chaos priors are separate from observed fields and dated before evaluation.
- Simulator search uses the current private request slot for each switch. A
  public item removal clears the held item in the reconstructed position.
  Every legal candidate shares the same sampled worlds and initial simulator
  seeds. The second accepted seat choice advances Showdown to the next
  decision boundary. Score the position there, including pending switches.
- Battle scheduling: every scheduled battle has a stable ID and independent
  simulator and policy seeds. One SQLite writer handles results; workers never
  write directly. Interrupted batches resume by battle ID.
- Storage: SQLite first. Node's built-in `node:sqlite` is the default driver so
  there is no native build step; keep SQL portable if PostgreSQL is evaluated.
- Secrets: only through `.env` (ignored). `.env.example` documents every
  variable. No API key is required for the local-first release. The PPLX
  Decider client (`src/policies/pplx.ts`) sends the key only in the
  Authorization header, validates the returned choice/probabilities against
  the legal candidates, caches by model+state+candidates, and falls back to
  the positional evaluator on any failure; the key never appears in logs or
  reports.
- TypeScript and Node run orchestration and live inference. Python is added for
  offline training only when an experiment needs it.
- The DOX chain is binding: read `/Users/saatvikpdixit/Documents/Code/AGENTS.md`
  and this file before editing, and update the nearest owner when contracts,
  structure, or artifacts change.

## Work Guidance

- TDD: write the failing test first, watch it fail for the expected reason, then
  implement. Every acceptance claim maps to a test, replay, or database query.
- Reproducibility over speed: same seeds and same policies must produce the same
  accepted choices, winner, and turn count regardless of worker count.
- Report failures separately from losses. Every scheduled battle ID must be
  accounted for.
- Keep experiments isolated: team-search, pilot-training, and final evaluation
  data stay separate; freeze a challenger before evaluating it. Cross-arm
  comparisons audit every observed row against both arms' frozen manifests
  (matchup, opponent, pilot side, simulator seed and role policy seeds);
  incomplete coverage withholds promotion. Pilot telemetry is pilot-seat
  only, tied to SQLite battle attempts; official latency/fallback aggregates
  use each battle's completed attempt, HTTP dispatches are journaled before
  sending (intent without outcome = unknown, usage-audit only); per-arm
  dispatch totals and API-call counts use the same unique journal IDs,
  classified official/abandoned by the SQLite completed attempt. Both normal
  and report-only output rebuild the global totals and unknown IDs from the
  current journal. A resume must match the frozen run config (deadline,
  models, policies) or it is refused.
- Promotion decisions use paired seeds, ties as half a win, and the lower bound
  of a paired 95% confidence interval above zero.
- Record durable behavior preferences in this file or the parent
  `Code/AGENTS.md`.

## User Preferences

- Use Rex completion notifications for OpenCode work. Avoid capturing progress
  transcripts or screenshots. Use the designated bot account for one rated game at a time. Respect
  server matchmaking and bot restrictions. Keep friendly challenges separate.
- Rex workers may use OpenCode Muse Ember or Kiro CLI with its configured
  default model and effort. Launch Kiro with `kiro-cli chat --no-interactive --trust-all-tools`.
  Assign explicit file scopes. The supervisor owns credentials and live traffic.

- Keep the MCTS simulation backend interchangeable. Isolate simulator-specific
  state and calls in adapters. See milestone 8B.3 for the acceptance check.

- The primary agent owns implementation, experiment design, integration and verification directly. Limit Rex delegation to small, isolated tasks such as fixtures and read-only review. Give explicit scope and acceptance checks, use completion notifications, and avoid transcript polling. OpenCode Ember, Kiro with trust-all-tools, or Antigravity Hydrogen may handle these smaller assignments.
- The local Mac has 16 GB unified memory. Stream replay data, bound batches and default to one local worker. Use Google Colab GPU sessions via the `colab` CLI (default: T4 GPU) for all future model training and memory-intensive jobs — do not use Kaggle for new training. Always terminate VMs (`colab stop` or ephemeral `colab run`) immediately after downloading artifacts to preserve compute units.
- Use the inbuilt Antigravity browser (and `search_web`) for web research; do not use the Ardia browser.
- Laya is paused. Preserve the archived checkpoint. Prioritize specialized policy/value networks and validated Rust acceleration. Fit models on Google Colab GPUs via the `colab` CLI. Use local CPU for extraction, inference, diagnostics and simulation.

## Verification

- `npm run typecheck` — strict TypeScript.
- `npm test` — Vitest suite (unit + integration).
- `npm run validate -- data/teams/curated/<team>.txt` — validator acceptance.
- `npm run simulate -- --help` / `npm run replay -- --help` /
  `npm run report -- --help` / `npm run benchmark -- --help` — CLI surface.
- `npm run reliability` — 10 batches x 100 battles, replay every battle, and
  repeat one batch with one worker.
- `npm run team-search` / `npm run pilot-compare` — section 2/3 experiments with
  paired intervals and promotion decisions.
- `npm run import-metagame -- <selection.json> <output-dir>` builds a freeze
  atomically or verifies an existing one against the same input and file hashes.
  Supply `usageMonth`, `usageWeight`, UTC `cutoff`, `minRating` and `replays`.
  Each replay takes a public `id` for the Showdown downloader, or an `id`,
  `json`, `source` and `retrievedAt` from a public snapshot. Counts distinguish
  HTTP downloads, cache hits and snapshot rows. A failed fetch produces a
  partial manifest and nonzero exit. Retry with a fresh output directory.
- The milestone-6 selection is reproducible with Python 3.11+ and `pyarrow`.
  Download the exact parquet shard named in the release manifest, then run
  `python scripts/select-replay-snapshot.py <shard.parquet> <new-selection.json>`.
  The selector verifies the shard SHA-256 before reading rows. Partition
  membership is deterministic; a fresh retrieval carries its own timestamp.
  Frozen exports contain the selection, raw usage JSON, normalized priors,
  unique battle logs with observed sets, partitions, and a checksum manifest.
- With Node 22, run `npm run live-server` in one terminal and
  `npm run live-match` in another. The launcher copies the pinned server
  into a temporary directory, enables guest development accounts, and binds
  to loopback. For another port, set `LIVE_SERVER_PORT` on the launcher and
  `SHOWDOWN_URL` on the match. Each run saves a timestamped transcript in
  `data/runs/live-match-*/transcript.jsonl`. A pass requires both seats to
  agree on the result, one socket write for the recovered request followed by
  continued play, and server progression within the fallback budget.
- `npx tsx scripts/audit-turns.ts <db> <batch> <out.json>` — regenerated
  stored-turn counts from public logs (source DB opened read-only).
- `npx tsx scripts/audit-pairing.ts <db> <candidate-batch> <incumbent-batch> <incumbent-policy> [candidate-policy]`
  — recompute one experiment cell's matchup/seed/side audit from stored rows.
- `npm run pplx-smoke` — one live PPLX Decider decision (exit 0 only on a
  valid choice; reports model, chosen action, latency and fallback use;
  `--model standard|flash` selects Decider v1.3 or Flash v1.3).
- `npm run pilot-compare` — heuristic vs standard Decider vs Flash Decider
  on frozen paired schedules under one enforced per-decision deadline
  (`--deadline-ms`), with per-model latency/fallback reporting and a
  standard-vs-Flash disagreement probe (`pilot-disagreements.json`).
- `npm run search-witness` prints the legal Weavile counterfactual, branch
  scores, and the protocol evidence for the static-to-search decision change.
  `npx tsx scripts/freeze-search-prior.ts` regenerates the compact prior after
  checking the source hash against the dated release manifest.
- `npm run pilot-compare -- --search-comparison --deadline-ms 5000` evaluates
  the frozen heuristic, static search, simulator search, and real standard
  Decider. Add `--local-only` for the three local arms. Give each experiment
  its own `POKESHOW_DB_PATH`. The report includes pilot-seat decision sources
  and distinguishes local fallbacks, network-arm fallbacks and deadline misses.
- For 8A run `npx tsx scripts/replies.ts <dir>` against the local milestone-6
  freeze. `python3 scripts/reply-notebook.py <dir>` packages numeric training
  rows into `reply.ipynb`. Fit only on a private Kaggle GPU, using XGBoost
  3.4.1 for the original run. Retrieve `reply.json` from the working directory.
  Use `npx tsx scripts/score-replies.ts <dir> data/metagame/2026-09-10/reply-v1.json <dir>/report.json`
  for local inference and replay scoring. Check split hashes, numerical parity,
  binary switch log loss and joint move/switch log loss. The conditional move
  probabilities come from the same sampled sets for all three classifiers.
- Run `cargo test --release --locked --manifest-path rust/Cargo.toml` and
  `npx tsx scripts/rust-trial.ts --out <fresh-dir>` for the offline 8A trial.
  CPU accounting uses Node plus Python 3 Unix resource measurements for
  child processes. Keep fallback labels separate from genuine Rust agreement.
  Treat throughput as a fresh-lead microbenchmark.
- For 8B.2 build with `cargo build --release --locked --manifest-path rust/Cargo.toml`
  and run `npx tsx scripts/rust-validation.ts --positions 10000 --out <fresh-dir>`.
  Inspect `summary.md` and `report.json`. Synthetic one-turn field checks,
  repeated stochastic probes and bounded battles cannot establish joint
  equivalence. Keep Showdown authoritative for all training and play.
- For 8B.1 run `npx tsx scripts/value.ts <dir>`, then
  `python3 scripts/reply-notebook.py <dir> --value`. Train the resulting
  `value.ipynb` on a private Kaggle GPU. Retrieve `value.json` and verify
  `npx tsx scripts/score-value.ts <dir> <model> <report.json>` against the
  finalized export. The value model uses both perspectives of each pre-turn
  public position. Resample whole battles for calibration comparisons.
  Use `npx tsx scripts/value-battles.ts <model> <fresh-dir>` to evaluate
  the learned leaf on the four paired cells. The driver registers the
  experimental policy for this process. It audits completed pilot requests
  on resume. The frozen artifact is `data/metagame/2026-09-10/value-v1.json`.
- For 8B.3, 8C.4 and 8D run `npx tsx scripts/night-bench.ts --phase all --workers 4 --out <fresh-dir> --transfer-seed <fresh-seed>`.
  Inspect team, MCTS and transfer phase JSON alongside SQLite. Only move
  roots run MCTS. Treat preview and forced-switch decisions as heuristic.
- Generate 8C examples with `npx tsx scripts/rollout.ts --seed <seed> --battles <count> --champions mcts,simulator-search --out <rows.jsonl>`.
  Add `--teacher <model.onnx>` for guided MCTS. Keep raw rows and manifest.
  Select only rows with `source` equal to `mcts` for visit training.
  One-hot or untagged rows are unsuitable as verified search targets.
  Run `python3 scripts/neural.py <search.jsonl> <dir>` with optional
  `--previous-weights <neural.pt>`. Fit privately on Kaggle CUDA and verify
  checkpoint hashes, whole-battle splits and local parity with
  `npx tsx scripts/neural-parity.ts <neural.onnx> <parity.json>`.
  Use `npx tsx scripts/neural-eval.ts --teacher <neural.onnx> --pairs 2 --seed <fresh-seed> --out <report.json>`
  for screening. Preserve each checkpoint separately. Do not auto-promote.
- Rated play uses `scripts/ladder.ts`, `src/live/ladder.ts` and
  `ladder-journal.ts`. Supply the dedicated bot credentials through
  SHOWDOWN_PUBLIC_USERNAME and SHOWDOWN_PUBLIC_PASSWORD from the ignored
  environment. Start with `npx tsx scripts/ladder.ts --login-only`.
  Verify signed account type 10 and a matching named server identity.
  Chat rank does not establish bot status. Never queue on an ambiguous
  account or while another game or search is pending.
  Use `--live --confirm-rated-ladder --bot-account <id> --games <count> --journal <fresh.jsonl>`
  for a new block. Reconcile an interrupted block using `--resume <journal>`
  instead of a new journal. Preserve all losses and unresolved attempts.
  Read journals in chronological order with `npx tsx scripts/standings.ts <journal.jsonl> [more.jsonl ...]`.
  Allow ten seconds between a cleared search and room arrival. Route
  commands using the server's current wire address. Store only the base
  room ID. A recovered result must match the abandoned game and room.
  A public move trace in result rows supports tactical review. Never save
  private requests, chat or auth tokens. Keep incomplete attempts separate.
- Benchmark persistent Rust after rebuilding both locked and patched binaries
  with `npx tsx scripts/rust-worker.ts --patched --out <fresh-dir>`.
  Keep child-process timings separate from full Showdown battle throughput.
- Generate Gen4 with `python3 scripts/gen4.py <search.jsonl> <fresh-dir>`.
  Fit privately on Kaggle CUDA. Verify gen4.zip hashes and ONNX parity.
  Keep whole-battle calibration and final evaluation separate. Compare the
  frozen export with Gen3B as the second arm of gen3-eval.
- M9 public integration stays separate from the loopback acceptance driver.
  `npx tsx scripts/public-match.ts --opponent TestOpponent --allowlist TestOpponent`
  must remain a network-free dry run. Only use the live flags together in
  a joint session for a consenting, allowlisted opponent. Never log assertions
  or passwords. A public friendly is separate from rated matchmaking.
- For Rust differential tests build the locked baseline first. Run
  `npx tsx scripts/rust-spikes-patch.ts` to stage an isolated offline build
  under ignored `rust/target`. Compare the same seed with and without
  `--bin rust/target/spikes-patch/target/release/pokeshow-rust-trial` in
  `scripts/rust-validation.ts`. Keep the registry and default build intact.
- For Generation 3, use identical whole-battle splits and epochs. Supply
  previous weights for A only. Verify both exports before running
  `npx tsx scripts/gen3-eval.ts --a <A.onnx> --b <B.onnx> --seed <seed> --pairs 2 --out <fresh.json>`.
  This four-arm run is screening only.
- `npx tsx scripts/setup-eval.ts --seed <seed> --pairs 6 --opponents upstream-random --arms setup-aware,incumbent --out <fresh.json>`
  compares opt-in setup responses against the frozen pilot. Average the two
  orientations per seed before computing intervals.
- Reliability evidence lives in run manifests under `data/runs/` (ignored) and
  is summarized in the handoff report.

### Generation 5 diagnostics

- `src/policies/gen5-actions.ts` owns the opt-in action schema. Keep the legacy 46/14 encoder and deployed checkpoints separate. Bump the schema version in `scripts/gen5-export.ts` when semantics change. Exact PP is opt-in through BattleConfig.includeMovePP on the observing side only. Missing PP and unsupported damage estimates are masked. Damage, speed and hazard estimates are approximate.
- Run `node --max-old-space-size=512 --import tsx scripts/gen5-positions.ts <fresh-dir> 710512 72 8` to collect offline Showdown decisions (seed, battles, nodes). Only completed games with accepted MCTS move decisions and no rejected choices qualify. Keep observations local. Check the manifest before re-encoding.
- Run `node --max-old-space-size=512 --import tsx scripts/gen5-export.ts <positions-dir> <fresh-output-dir>`. Check report.json for the input checksum, action order, schema hash, output checksum and matched slot-free comparisons with and without identity. The low-budget rows are diagnostic only.
- For the larger diagnostic, append `--limit 50000 --batch-size 128` to gen5-audit.py. Run `python3 scripts/gen5-chronology.py <selection-dir> <pinned-shard>` and `node --max-old-space-size=512 --import tsx scripts/gen5-labels.ts <selection-dir>/replays.jsonl <selection-dir>/labels.json`. Check both input hashes against the manifest, reconcile every game and review quarantine counts. Chronology covers the pinned shard only. Separate voluntary pivot moves from subsequent replacements. Unflagged rows are provisional. Never infer a complete legal mask from a public log. Test chronology with `python3 tests/gen5-chronology.py`.

- Run `npx tsx scripts/gen5-collisions.ts data/runs/night-next/search.jsonl <report.json>` to measure slot-free duplicates on archived features. Regenerate training rows after switch-slot corrections.
- Use Python 3.11+ with pyarrow for `python3 scripts/gen5-audit.py --parquet <pinned-shard> --out-dir <fresh-dir>`. The parquet fixture tests require pyarrow on PATH through Python or in the offline uv Python 3.12 cache. Confirm they ran before accepting selection changes.
- Run `node --max-old-space-size=512 --import tsx scripts/gen5-prefix.ts <dir>/replays.jsonl <dir>/prefix.json`. Match its SHA-256 against manifest.json. The 10k diagnostic checks first and last turn features under suffix replacement and counts extraction skips. It does not certify policy labels, alias chronology or legal choices.
- Set MctsOptions.neuralMode to root-only, leaf-only (value and priors at leaves), leaf-value-only (heuristic priors throughout), or both (default). Omit the evaluator for unassisted search. Inspect lastNeuralCoverage after each decision. Only supported move positions use the neural evaluator. Preserve public events per simulated branch. Keep the ladder pilot frozen.

### Generation 5 supervised data and screening

- With the full audited selection, run `node --max-old-space-size=512 --import tsx scripts/gen5-dataset.ts <selection-dir> <fresh-dir>`. The public-reply-v2 export requires reconciled labels and shard chronology. Keep games.jsonl.gz with its manifest. Use only row.x as numerical predictor input. Actor is a public species ID. Move, switchTo and tera are observed targets. Hash, split, rating metadata, forfeit and short-game flags never enter the network. Hold back uploads from September 24–30 UTC for development. Keep both perspectives together, weighting rows by the inverse retained game length. Never turn this into a simulator legal mask.
- Run `node --max-old-space-size=384 --import tsx scripts/gen5-baseline.ts <dataset-dir> data/runs/m8a-final/train.jsonl`. Verify the frozen 8A training hash. Exclude its overlapping games from development scoring. Use the same blocked keys when comparing a new classifier. Compare paired game-level log loss with and without short games and forfeits.
- Run `node --max-old-space-size=512 --import tsx scripts/gen5-panel.ts <fresh-dir> <seed> 4` then `npx tsx scripts/gen5-panel-audit.ts <dir>`. The local fixed-node screen uses the Gen4 checkpoint, balance pilot, eight opponent cells, two orientations, and 5s per seat decision. Fixtures gen5-rain and gen5-screens are evaluation teams. Keep them out of training. Inspect game errors, timing, per-request coverage and the paired score intervals. A complete schedule is not promotion evidence on its own. Any missed deadline invalidates the affected game for new screens.
- Run `npx tsx scripts/gen5-order.ts <positions-dir> <fresh.json>` to compare positional rankings with the same actions in private request order. `src/policies/request-order.ts` offers an opt-in outer policy wrapper for offline challengers with complete request slots. Never apply it to slotless simulated leaves or silently modify the incumbent. Run `npx tsx scripts/gen5-setup-probe.ts <fresh-dir> <seed>` for a small side-swapped comparison of the original and ordered pilots. Verify scores, actual setup decisions and accepted choices in results.json.

- For the setup screen, first produce the 12-loss probe at `data/runs/gen5-setup-probe` with seed 710621. Run `node --max-old-space-size=512 --import tsx scripts/gen5-defence.ts <fresh-dir> <seed> <repeats>`. Each repeat schedules 96 games with 5 s per decision. Validate both fixtures, replay the probe, and compare side-swapped pairs within team. Keep the pressure team, hazards fixture, and Defence policy offline. The upstream random bot checks independence only. Inspect manifest.json, games.jsonl, choices.jsonl, decisions.jsonl and report.json together.
- Build a GPU bundle with Python 3.11+ and NumPy via `python3 scripts/gen5-gpu.py data/runs/gen5-replies-v2 <fresh-dir>`. For new runs, upload `gen5public.npz` and run training on Google Colab via the `colab` CLI (past `gen5-gpu-v1` ran on Kaggle). Keep config.json local. Every tenth retained training game is reserved for tuning. Development stays local. Copy the exported gen5reply.json beside config.json. Run `node --max-old-space-size=512 --import tsx scripts/gen5-baseline.ts data/runs/gen5-replies-v2 data/runs/m8a-final/train.jsonl <bundle-dir>` to produce development.json. Require matching schema, source and config, 64 parity rows within 1e-5, and paired development scores before battle tests.
- The experimental MctsOptions.replyNet blends switch, setup and Tera priors at simultaneous roots only. Track lastReplySamples. Reconstruct public features from the visible pre-turn history and abstain on truncation or possible Illusion. Simulated branches with ambiguous Illusion identity must skip neural leaf evaluation. Keep the default search prior and frozen competitor unchanged.
- Run `python3 tests/gen5-gpu.py` and `npx vitest run tests/gen5-{baseline,defence,reply,reply-panel,rain,rain-probe,search}.test.ts` for focused checks.

- The verified private interactive checkpoint is `data/runs/gen5-gpu-v1/gen5reply.json` (ignored). Preserve training.json with the file hashes and tuning history and development.json with the paired scores. The cancelled queued Kaggle version has no checkpoint.
- For the fixed-node reply screen, run `node --max-old-space-size=512 --import tsx scripts/gen5-reply-panel.ts <bundle-dir> <fresh-dir> <seed> <pairs-per-cell>`. Use the exact Gen5 v2 bundle with the private GPU export and development.json. Require 6,235 development games, 26 exclusions, parity within 1e-5 and a negative upper paired 95% loss-difference bound for switch vs 8A and each head vs frequency before running this screen.
- The shared panel runner compares raw and reply-guided MCTS at eight simulations, two worlds and depth three, plus pressure counterplay with the original lead. Each repeat has 48 games over eight cells. Require matching playback and both seat decision counts. Reject deadline misses, wrapper fallbacks and missing reply coverage. Inspect per-arm guidedMoves, searchedMoves, replySamples, fallback counts and paired intervals against raw in report.json. Keep separate from promotion and compute-matched evaluation.

- Append `rain` to the fixed-node reply screen command for two rain opponent policies and five arms (20 games per repeat). Compare full guidance and each individual adjustment with raw. Setup-only and Tera-only condition their marginal probabilities on staying in while preserving the original switch mass. Distinguish model sampling attempts (replySamples) from changes to action weights (reweightedSamples). A zero-change arm provides no evidence for that adjustment.
- Run `node --max-old-space-size=512 --import tsx scripts/gen5-rain-probe.ts <fresh.json>` against the frozen gen5-reply-panel-v1 originals and gen5-gpu-v1 checkpoint. Require exact original choices, turns and outcomes. Swap only the first divergent request in both directions after consuming normal pilot randomness. Verify all playbacks. Treat interventions as diagnostics on known seeds, outside the fresh screen.

### Gen5EntityNet & Rust-MCTS Verification (Phase 4)

- `src/policies/gen5-entity-features.ts` owns the slot-free `gen5-entity-v1` schema (`12 x 42` entity, `42` global, `42` action features) shared by `encodeRustEntityRow` and `encodeShowdownObservation` (zero hidden opponent leakage).
- `src/policies/gen5-entity.ts` owns `Gen5EntityPolicy`, `loadGen5EntityOnnx`, and `verifyGen5EntityParity`; `src/policies/rust-mcts.ts` optionally blends `entityPredictor` priors (`entityPriorWeight`, default `0.25`) and degrades gracefully to pure `rust-mcts` on neural errors.
- Generate qualified Rust DUCT self-play rows (excluding `gen5-transfer-*`) with `node --max-old-space-size=512 --import tsx scripts/gen5-entity-datagen.ts <out-dir> <seed> <seedsPerPair> <iterations>`, pack via `python3 scripts/gen5-entity-pack.py <out-dir>`, and train on Colab T4 via `scripts/colab-train-gen5.py` (always `colab stop` immediately after downloading `gen5-entity-v1.onnx`, `parity.json`, `training.json` to `data/models/gen5-entity-v1/`).
- Verify parity (`<= 1e-5`), permutation invariance, and Rust-MCTS integration with `npx vitest run tests/gen5-entity.test.ts tests/rust-mcts.test.ts`.
- Run the 4-arm held-out transfer benchmark (`incumbent`, `rust-mcts`, `gen5-entity`, `rust-mcts+entity`) via `node --max-old-space-size=512 --import tsx scripts/gen5-entity-bench.ts <out-dir> <seed> <pairs>`.

### 1800-Elo High-Elo Pretrained Champion & Live Ladder Profile

- `src/policies/tactical-leaf.ts` owns `tacticalPositionValue(obs)` (non-saturating `tanh`-scaled leaf evaluation); `src/policies/mcts.ts` adds opt-in `neuralValueWeight` (default `1.0`) and `tacticalOpponentPrior` (default `false`); `src/policies/champion-mcts.ts` bundles the finalized 128-sim / 4-world calibrated neural MCTS policy (`high-elo-v1-mcts128`) backed by `data/metagame/2026-11/search-prior-1825.json`.
- `data/teams/champion-samu-cress-v3.{txt,json}` is the finalized #1 Smogon SV OU Sample Team (`Samu Cress BO`: Great Tusk, Gholdengo, Dragonite, Cresselia, Samurott-Hisui, Zamazenta); `data/teams/confirmation-opponents-v1.json`, `data/teams/rl-opponents-v1.json`, and `data/teams/smogon-samples-2026-12.json` hold validated opponent pools.
- The single finalized checkpoint `data/models/gen5-entity-high-elo-v1/` (scaled `d_model=256, nhead=8, num_layers=4`, 3.85M params, trained on `data/runs/high-elo-1700-entity/dataset.npz` — 29,755 ≥1700 Elo replays / 607k train rows) is wired into `scripts/ladder.ts` and `src/live/worker-policy-entry.ts` via `--policy high-elo-v1-mcts128 --team champion-samu-cress-v3` (keeping `simulator-search` + `balance` as backwards-compatible defaults). Verify offline via `node --max-old-space-size=512 --import tsx scripts/eval-1800-champion.ts --pool confirm|transfer --pairs 2 --out <fresh-dir> --seed <seed>`.

### Phase 0 Gauntlet, Active Anchor & Forensics

- `src/live/ladder.ts` exports `LADDER_ANCHOR_POLICY_ID = 'high-elo-v1-mcts-v2'`, `LADDER_ANCHOR_TEAM_ID = 'champion-samu-cress-v3'`, `LADDER_RETIRED_POLICY_IDS` (`high-elo-v1-rust-hybrid`, `samu-rl-v2-rust-hybrid`, `high-elo-v1-rust-rerank`, `gen5-v3-rust-hybrid`), and `LADDER_RETIRED_TEAM_IDS` (`champion-tuskhatt-v4`). New `--live` runs refuse retired arms unless `--allow-retired` is supplied; resuming historical journals remains allowed.
- `scripts/ladder.ts` accepts opt-in `--trace-dir <dir>` (excluded from `ladderConfigHash`) to append redacted, chat/auth/nickname-free per-decision JSONL traces (`src/live/battle-bot.ts`, `src/live/ladder-journal.ts`, optional worker `rootStats` forwarding). Result records include `oppRatingBefore`, `oppRatingAfter`, `leadSpecies`, and `firstTeraTurn`.
- `src/policies/rust-mcts.ts` fails closed on any Rust MCTS response where `res.searchTargetQualified !== true` (tracked via `lastUnqualifiedWorlds`). `src/policies/champion-mcts.ts` dispatches `schemaV3` encoders on `rustRerank`, its internal `rustScout`, and `makeNeuralReplyHook`.
- `data/teams/gauntlet-1800-archetypes.json` holds 12 validated held-out Gen 9 OU archetypes for `scripts/eval-gauntlet-1800.ts` (`--dry-run`, `--probe-kakuna`, external JSONL subprocess bridges with `assertZeroOpponentLeakage`) and `scripts/gauntlet-protocol.ts` (authoritative pinned `BattleStream` runner speaking raw Showdown per-seat protocol lines over JSONL to `scripts/external/foul_play_adapter.py` and `scripts/external/metamon_adapter.py`, with `--resume` via incremental `rows.jsonl`).
- Isolated Python 3.12 `uv` environments for external sparring live strictly under ignored `data/runs/external/` (`foul-play/.venv` with `poke-engine==0.0.48` `terastallization`; `metamon/.venv` with `metamon==1.6.0`, `amago==3.4.0`, `torch==2.16.0` on MPS via windowed causal SDPA replacement for CUDA-only `FlashAttention`, and HF checkpoints cached in `data/runs/external/metamon-cache/`).
- `tests/fixtures/ladder-forensics-40.ts` and `tests/ladder-forensics.test.ts` hold 40 reconstructed zero-leak Block 4–9 loss positions. Run `FORENSICS_RUN=1 npx vitest run tests/ladder-forensics.test.ts` to measure baseline (`26/40` on `high-elo-v1-mcts-v2`; `28/40` with `1` forbidden blunder on `high-elo-v1-mcts-v3-rootonly`) and `FORENSICS_GATE1=1` to enforce `≥36/40`.

### Phase 1 State Restoration, Belief Tracker & MCTS v3

- `src/engine/state.ts` (`PlayerView`) and `src/policies/search-position.ts` restore `trickRoom` (+ turns), weather/terrain/screen durations, spent `Booster Energy` (`protosynthesis`/`quarkdrive` `bestStat` volatile), active volatiles (`substitute`, `encore`, `taunt`, `saltcure`, `leechseed`, `yawn`, `healblock`), confirmed Choice locks (`choiceLock`), and own `movePP`.
- `src/policies/belief-tracker.ts` reweights candidate opponent sets strictly from public evidence (revealed moves/item/ability/Tera, hazard-entry Boots checks, EoT Leftovers/Life Orb/Booster/Sash/Balloon ticks, equal-priority speed-ordering bounds) with ESS reporting and soft marginal fallback. `src/policies/search-sets.ts` expands `OPPONENT_ITEM_PRIOR` to 11 OU staples, fixes physical-Dragapult `stabMovesForSpecies` (`SPECIAL_STAB_OVERRIDES`), reduces the legacy `20×` curated weight bias to `8×`, and applies `reweightCandidateSets` when history is present.
- `src/policies/mcts.ts` adds `cvarWeight` (`cvarScore` / `selectRootWithCvar`), `suppressT1StatusTera`, `antiFarmTiebreak`, Substitute-loop anti-spam penalty, Choice-Band/Magic-Bounce/Dragapult/Meowscarada lead fixes, and `lastVisitDistribution`/`lastRootQ` telemetry (forwarded by `src/policies/champion-mcts.ts`). `high-elo-v1-mcts-v3` (`8w/768n/d4/2200ms/cvar=0.25`, `both nvw=1.0`) and `high-elo-v1-mcts-v3-rootonly` (`root-only nvw=0.0`) are registered in `LADDER_ALLOWED_POLICY_IDS`.
- Gate 0 reference (`data/runs/gauntlet-1800-gate0/report.json`, 192/192 games, `0` errors): `high-elo-v1-mcts-v2` scored `20.8%` vs `metamon-kakuna` (`+58.4 pp` teacher flag), `27.1%` vs `foul-play`, `47.9%` vs `metamon-kadabra3`, `66.7%` vs `mcts-v2` on 12 unseen archetypes.
- Gate 1 screen (`data/runs/gauntlet-phase1-rootonly/report.json`, 72/72 games, `fb=0/0` incl. `foul-play`): **`high-elo-v1-mcts-v3-rootonly` (`nvw=0.0`) REJECTED** — tied `mcts-v2` vs `Kakuna` (`29.2%` vs `29.2%`) and regressed `-29.2 pp` vs `mcts-v2` (`54.2%` vs `83.3%`) and `-20.8 pp` vs `foul-play` (`12.5%` vs `33.3%`) on matched `p0` seeds. Keep `neuralValueWeight = 1.0` active (`high-elo-v1-mcts-v2` anchor / `high-elo-v1-mcts-v3`).

### Phase 2 Gen6 Entity Models & 13-Shard Corpus

- `src/policies/gen6-vocab.ts`, `src/policies/gen6-features.ts`, and `src/policies/gen6-entity.ts` implement `gen6-entity-v1` (discrete Dex-ordered vocab `gen6-vocab-v1` hash `7697aece29c4e2fc`, `PAD=0, UNK=1`, zero prior-fill hallucinations, truthful `knownMask`, real `trickRoom` + `ratingBand`, `target_tera_type_id`, switch `0×` immunities, wired `damage.ts` estimates, `makeGen6MctsBridge`, and `makeGen6ReplyHook`). `src/policies/champion-mcts.ts` supports `schemaGen6` arms (`gen6a-entity-v1-raw`, `gen6a-entity-v1-mcts-v2`, `gen6a-entity-v1-mcts-v3`, `gen6a-entity-v1-rootonly`). Always run external sparring via `scripts/gauntlet-protocol.ts` (NOT `eval-gauntlet-1800.ts`, which does not strip the adapter `{"ready": true}` handshake line).
- **`Gen6-A` (4-shard representation ablation, `data/models/gen6a-entity-v1/`, 4.05M params, T4 GPU-resident training, `dynamo=False` ONNX export):** beat `gen5-entity-high-elo-v1` on the exact same 4 shards: `policyCE` **`1.50643 → 1.12679`** (`-0.380`), `top1` **`45.69% → 58.38%`** (`+12.69 pp`), `calValueEce` **`0.03062 → 0.01582`** (`temp=2.675`), `replyBce = 0.23945`, 64-fixture CPU ONNX parity `maxPolicyDiff = 1.13e-6` (`0.66 ms` batch-1 latency), `makeGen6MctsBridge` round-trip `maxP = 0, vDiff = 0`. `ladder-forensics-40`: **`30/40`** (`3` bad, `0` bad in 5/7 categories) vs `26/40` baseline. Caveat: value head overfit on 27k battles (`rawValueEce = 0.11854`, `calValueBce = 0.62072` vs `0.58506`), and `gen6a-entity-v1-mcts-v2` went `10/24` (`4-0` vs HO, `0-8` vs Balance/Semi-Stall) vs `mcts-v2` `p0` (`20/24`).
- **`Gen6-B` (13-shard uncapped corpus):** `scripts/fetch-gen6b-replays.py` streamed all 13 HolidayOugi shards (`2,543,660` raw rows → `287,285` unique ≥1600 Elo battles, `31,516` ≥1800 Elo). `scripts/resplit-gen6b.py` assigns count-based earliest-upload splits (`train=263,285`, `cal=11,880`, `test=11,880`, `quarantined=240` late-uploaded IDs). `scripts/extract-gen6-chunks.ts` + `scripts/pack-gen6-chunk.py` produced **`15,804,335` rows** (`train=14,360,290`, `cal=709,411`, `test=734,634`; `move=10,916,819`, `switch=4,315,194`, `team=572,322`, `tera=407,681`; `80` chunks, `1.81 GB` compressed). `scripts/colab-train-gen6b.py` (`3.70M` params, `1` pass, `chunks-per-group=2`, `val_dropout=0.25`, `val_weight=0.30`, `val_smooth=0.02`, `dynamo=False` ONNX export) trained `gen6b-entity-v1` (`data/models/gen6b-entity-v1/`) in `20m14s` on T4: untouched `test` **`policyCE=1.16535`** (`-0.341` vs Gen5), **`top1=55.75%`** (`move=65.70%`, `switch=33.67%`, `team=38.40%`), **`valueBce=0.54006`** (`-0.045`), **`valueBrier=0.18421`**, **`valueEce=0.00938` raw → `0.00761` cal** (`temp=1.05`, **`4.0×` better**), `replyBce=0.23171`, 128-fixture CPU ONNX parity `maxPolicyDiff=6.56e-7` (`0.62 ms` batch-1). `ladder-forensics-40`: `gen6b-entity-v1-mcts-v2` **`27/40`** (`6` bad), `gen6b-entity-v1-mcts-v3` **`28/40` (`2` bad; `dragapult-ohko=6/6`, `t1-tera-status=5/5`, `cb-dnite-lead=5/5`, `setup-punish=6/6`)**.
- **`Gen6-B` `Gauntlet-1800` screen (`data/runs/gauntlet-gen6b-mcts-v2/report.json`, 72/72 games, `0` errors, `fb=0/1`, `rej=0`):** `gen6b-entity-v1-mcts-v2` scored **`29.2%`** (`7/24`) vs `metamon-kakuna`, **`29.2%`** (`7/24`) vs `foul-play`, and **`50.0%`** (`12/24`) vs `high-elo-v1-mcts-v2` (`36.1%` overall vs `31.9%` Gate 1). Pure human-replay BC + 4w/384n MCTS still trails `Kakuna` by `41.6 pp`, **triggering the Phase 2 roadmap pivot to `Kakuna` teacher logit distillation on Colab T4 (`Gen6-C`)** after screening `gen6b-entity-v1-mcts-v3` (`task-848`).

## Child DOX Index

None yet. Add child `AGENTS.md` files when a subtree gains its own stable
contracts.
