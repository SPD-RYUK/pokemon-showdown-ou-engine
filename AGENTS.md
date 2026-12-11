# DOX — pokeshow-ai

## Purpose

Gen 9 OU autonomous ladder engine. The deliverable is one deployed competitor:
a versioned team paired with the autonomous policy that pilots it. Work is
measured in reproducible local battles first, then competitive ladder results.

The binding spec is `GEN9_OU_ENGINE_PLAN.md` at the repo root. This file is the
local operating contract; the plan owns behavior and acceptance criteria.

`ENGINE_REPAIR_PLAN.md` maps supervisor findings to repair tasks, regression
checks, and the evidence required for the next review.

## Ownership

- `src/engine/` owns the simulator adapter: team validation, battle streaming,
  request parsing, observations, and legal-action enumeration.
- `src/policies/` owns the shared `choose(observation, legalActions)` interface
  and every pilot (random-legal, greedy-damage, positional heuristic, later
  search/learned rankers).
- `src/schedule/` owns stable battle IDs, seeded schedules, and worker
  orchestration.
- `src/storage/` owns the single SQLite results writer and replay records.
- `src/report/` owns benchmark and reliability reports, replay verification
  (recorded-choice playback, policy rerun, raw-log turn agreement), cross-arm
  matchup matching, and the paired-interval promotion statistics.
- `src/data/` owns replay-archive ingestion (provenance, dedupe, coverage) and
  hidden-set inference from what a replay reveals.
- `src/team/` owns evolutionary team search: single-choice mutations,
  screening features, survivor selection, and the champion archive.
- `src/live/` owns the live Showdown protocol adapter (WebSocket client and
  battle bot) behind the same policy interface.
- `src/cli.ts` is the user-facing entry point (`validate`, `simulate`,
  `resume`, `replay`, `report`, `benchmark`).
- `scripts/` holds milestone drivers: `reliability.ts`, `team-search.ts`,
  `pilot-compare.ts`, `live-match.ts`, plus read-only audit tools
  `audit-turns.ts` and `audit-pairing.ts`.
- `data/teams/` holds committed curated teams; `data/runs/` holds ignored run
  artifacts.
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
  dispatch totals count unique journal IDs classified official/abandoned by
  the SQLite completed attempt, and a resume
  must match the frozen run config (deadline, models, policies) or it is
  refused.
- Promotion decisions use paired seeds, ties as half a win, and the lower bound
  of a paired 95% confidence interval above zero.
- Record durable behavior preferences in this file or the parent
  `Code/AGENTS.md`.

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
- `npm run live-match` — live adapter check against a local Showdown server
  (see the script header for server setup).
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
- Reliability evidence lives in run manifests under `data/runs/` (ignored) and
  is summarized in the handoff report.

## Child DOX Index

None yet. Add child `AGENTS.md` files when a subtree gains its own stable
contracts.
