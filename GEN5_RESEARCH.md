# Winning more Gen 9 OU ladder games

Research review • 12 December 2026 • Milestone 9 • proposals below are experiments, not promoted policies

## Decision

Keep Showdown authoritative. Freeze the live balance team and simulator-search@1.0.0 for the declared block. Spend the next development cycle on correct state and action identity, a replay-trained opponent model, and a human behavior prior used once at the root. Run a separate team experiment. Keep Rust in the lab with a bounded budget.

The most useful next comparison costs no GPU training. Split Gen4 inference into root only, leaf only, both and neither. Include the original one-turn pilot and run on a harder development schedule. The last four arms all won 16/16 against their scheduled bots. That benchmark has a ceiling. No claim about competitive strength follows from these wins.

## Direct audit

The first six public results were one win and five losses, with a last recorded rating of 1017. Two matches needed recovery. The third lacks a rating delta. Human status is unknown. These results belong to the frozen one-turn pilot, not the neural challengers. Do not attribute the losses to neural training. Review the full block separately from local comparisons.

### Correctness and representation first

The findings below describe the pre-repair baseline. See ENGINE_REPAIR_PLAN.md for current status. The first implementation corrected request-slot lookup and branch reveals, added opt-in move-only neural placement, and measured an experimental slot-free encoder on freshly captured positions. Preserve the baseline for comparison.

1. **Switch target identity.** In src/policies/neural-features.ts, targetMon reads roster[targetIndex - 1]. PlayerView.mons in src/engine/state.ts emits insertion order, while mergeOwn updates requestSlot. Reproduced with Gliscor at 25% followed by Clefable at 100%. After swapping request order, switching to slot 2 should encode 0.25 and encodes 1.0. Add a failing regression, resolve by requestSlot, explicitly handle slotless synthetic branch states and verify preview, pivot and forced replacements. Audit the same mapping in every encoder. This affects neural inputs. It does not prove the frozen ladder pilot made this error.
2. **Indistinguishable candidates.** In data/runs/night-next/search.jsonl, remove only the two slot columns (zero-based indices 4, 5) from the 14 action features. Among rows with at least two non-Tera moves, 6,761/9,112 (74.2%) contain a duplicate representation. Among rows with at least two switches, 6,053/7,383 (82.0%) do. These are representation collisions, not measured wrong choices. All candidates for a state share the same state vector. A slot can memorize a curated team. It does not explain the difference between recovery, protection and setup on an unfamiliar team.
3. **Search states.** The Gen4 network uses 46 aggregate state features. neuralFeatureEncoder falls back to zeros when it cannot encode a state. src/policies/mcts.ts passes an empty branch event list to battleToPublicObservation, so reveal-dependent features can miss simulated evidence. Log coverage by root, leaf and request type. Until trained, bypass unsupported neural leaves to the heuristic with an explicit counter. Test a simulated reveal, a KO followed by replacement and a pivot. Preserve only evidence visible in that sampled branch.
4. **Regenerate data.** Old numeric rows do not contain everything needed to repair these features. Version the schema. Reconstruct public examples from source logs and regenerate simulator labels from seeds and frozen policies. Compare old and new inputs on the same positions. Do not silently reinterpret old ONNX inputs.
5. **Live evidence.** Current compact action traces cannot reproduce exact tactical positions. For subsequent runs retain an opt-in local sanitized decision trace with pilot side, visible prefix, request-derived own state, legal candidates, choices, fallback and timing. Remove chat, private room suffixes, credentials and opponent identifiers. Do not change a frozen policy mid-block.

## Where to get real data

| Source | Evidence and best use | Caveat |
|---|---|---|
| [HolidayOugi public mirror](https://huggingface.co/datasets/HolidayOugi/pokemon-showdown-replays/blob/main/README.md) | Card reports 2,543,660 Gen 9 OU replays. The [pinned revision](https://huggingface.co/datasets/HolidayOugi/pokemon-showdown-replays/tree/b2646c6833265bb0829c2d619112d62be59c6dc1) has 13 OU parts, about 6.15 GB compressed. First choice for the engine's own parser. | Archive counts precede our filters. Public uploads favor games people chose to save. |
| [Metamon raw](https://huggingface.co/datasets/jakegrigsby/metamon-raw-replays) and [parsed](https://huggingface.co/datasets/jakegrigsby/metamon-parsed-replays/blob/main/README.md) | Independent parser comparison, trajectory baselines and additional replay IDs. The raw card documents a 1.2M Gen 9 OU backfill. | Reconstructed perspectives can include inferred data. Audit agreement and visibility before ingestion. |
| [Merged replay archive](https://huggingface.co/datasets/milkkarten/pokemon-showdown-replays-merged/blob/main/README.md) | Reports 3,200,571 Gen 9 OU rows. Use only for incremental coverage after measuring overlap. | Includes both sources above. Counts cannot be added. Check formatid exactly. |
| [Metamon teams](https://huggingface.co/datasets/jakegrigsby/metamon-teams) and [Smogon sample teams](https://www.smogon.com/forums/threads/master-list-of-ps-sample-teams.3777422/) | Seed archetype tests and team search. The high-ladder May 2026 collection reports about 43k Gen 9 teams. | Inferred sets are hypotheses. Revalidate against current OU, deduplicate variants and keep a separate test pool. |
| [Smogon monthly statistics](https://www.smogon.com/stats/) and [official replays](https://replay.pokemonshowdown.com/?format=gen9ou) | Dated set priors and small recent updates. | Use past months only. A usage distribution is not a joint team or a player's action probability. |

Prefer bulk snapshots to crawling players. No explicit dataset license was visible in the three raw mirror metadata fields checked. Verify applicable terms before external upload or redistribution. Keep raw text local. Use private numeric exports, no account names, chat or replay URLs. A private notebook alone does not confer rights.

### Verified local supply

I checked the SHA-256 against data/metagame/2026-09-10/manifest.json and streamed the existing 353,029,300-byte OU part 13. The original 192-game sample was a small selection. The local audit at data/runs/research-g5/audit.py writes counts.json when redirected. Run from the project root with the pinned shard as its argument and Python 3.12 plus pyarrow. The audit is preliminary and counts raw exact-log and ID uniqueness. Use the production normalized-hash pipeline before fitting.

| Filter | Count |
|---|---:|
| Parquet rows | 143,660 |
| Exact gen9ou format ID and ladder-style ID prefix | 142,215 |
| Also dated with OU tier, rated marker, winner and distinct ID/raw log | 140,038 |
| Both player ratings visible before turn one | 138,434 |
| Both at least 1500 / 1600 / 1700 / 1800 | 28,575 / 16,268 / 6,308 / 1,259 |
| Move events across the screened games | 5,070,894 |
| Logs with forfeit text | 60,951 |

The screen excludes ties, does not establish player humanity or legal-set completeness and counts move executions rather than verified decisions. The two-player threshold differs from the archive rating field (6,131 metadata ratings at least 1700). Preserve both fields. Investigate duplicate uploads, older backfills, rating disagreements, ruleset shifts, early forfeits and selective saving. A forfeit can be a rational concession. Report results both with and without short or forfeited games.

### Dataset design

- Start with 10,000 deterministically selected training games for parser QA, then 50,000 and finally the available eligible population. Screen the same validation set at every scale. Increase model size only after plotting learning curves.
- By preliminary upload time, August and September 2026 have 92,975 candidates, October 32,603, November 11,081 and partial December 3,052. Use August–September for development training, October for validation, November for calibration and December as a historical diagnostic. Earlier experiments already used September and October. For a genuinely untouched final test reserve future data and fresh game schedules. Quarantine old battle IDs with late upload dates. Use earliest known upload across aliases and report remaining date uncertainty.
- Split battles before expanding perspectives, keep aliases and both players together, and group repeated team cores for a separate unseen-team test. Hash or remove player names locally. Report mirror matches and repeated players. Compare all ratings, high-rating oversampling, and mixed rating bands. Keep low-ladder examples for realistic opponent predictions.
- Use src/data/replies.ts and src/data/value.ts as starting points. Snapshot at the decision boundary. Treat both simultaneous choices as future labels. Never show the slower actor the faster actor's current-turn choice. Exclude dragged switches, ambiguous Illusion mappings, automatic moves, and actors prevented from moving from clean voluntary-action supervision. Encode a pending pivot or faint replacement as a separate decision type.
- A public replay cannot supply every legal move, held item, EV, or private request. Train observable predictions first. Unknown actions are not negative examples. Do not compute a legal-action softmax from only the moves eventually revealed. Use verified requests from our own simulator for full legal masks. Use future revelations as retrospective targets only. Unit test by changing the suffix and requiring identical prefix features.
- Freeze supervised rows, self-play rows and final match data separately. Retain counts, exclusion reasons, parser version, priors, source hashes and time windows. Weight by battle, log effective sample size, balance perspectives, and bootstrap whole battles.

## What the literature changes

- [Metamon research](https://metamon.tech/) demonstrates large-scale reconstruction and sequence learning from historical play. The original four-generation paper does not establish Gen 9 OU performance. The [current repository](https://github.com/UT-Austin-RPL/metamon) explicitly supports Gen 9 OU and documents pretrained opponents. Evaluate an independently developed frozen opponent locally where compatible.
- [When Better Models Play Worse](https://arxiv.org/abs/2612.08749) is a December 2026 preprint. Its controlled study reported a 9.8 percentage-point gain from a behavior prior at the root, with a 95% interval of 5.4 to 14.1. An estimated 0.59 points per doubling of iterations had an interval spanning zero. The reported effects are specific to its experiments, including Gen 4 OU. Its leakage audit and model-placement experiments are more useful here than any predicted Elo.
- [PokéChamp](https://proceedings.mlr.press/v267/karten25a.html) separates action proposals, opponent modeling and evaluation. Use that separation to test components independently before introducing model latency into live play.
- [Simultaneous-move MCTS](https://arxiv.org/abs/1310.8613) motivates testing regret matching over joint actions. Its perfect-information assumptions do not apply directly to Showdown. [ReBeL](https://arxiv.org/abs/2007.13544) motivates search over public beliefs. Avoid giving the pilot different root knowledge in each sampled world.
- [Advantage-weighted regression](https://arxiv.org/abs/1910.00177) and [implicit Q-learning](https://arxiv.org/abs/2110.06169) are promising later comparisons on reliable action/transition data. Logged replays alone cannot determine counterfactual outcomes. A model trained on wins can simply learn team strength or late-game HP.
- [Foul Play](https://github.com/pmariglia/foul-play) uses [poke-engine](https://github.com/pmariglia/poke-engine) for search. This supports continued experimentation, without certifying our translation or simulator fidelity.

## Generation 5 experiment sequence

### A. Build a benchmark that can distinguish pilots

Use fixed opponents that punish passive play, hazards, repeated switches and predictable Tera. Include hyper offense, bulky offense, balance, stall, weather, screens and setup. Add an independent agent such as Foul Play or a Gen 9 Metamon checkpoint in a local Showdown battle. Validate each opponent can play the format. Keep opponent versions, team legality and sampling seeds in a manifest. Measure both a common team across pilots and unseen team matchups.

Screen with 8 matchup cells × 4 side-swapped seeds = 64 games per arm. Include the frozen one-turn pilot, raw MCTS, Gen4 root only, Gen4 leaf value only and current combined neural MCTS. Hold worlds and nodes fixed in the first pass, then give all arms the same wall budget and record nodes completed. Track p50/p95, fallbacks, illegal requests, bot errors and worker saturation. Clip no failures into losses. A small screen is for rejection and prioritization. Estimate a confirmation sample size from paired variance and a prespecified useful improvement. Freeze one finalist before the fresh confirmation. Promote only if coverage and deadlines pass and the paired 95% lower bound exceeds zero. Do not treat two sides as independent.

### B. Learn likely replies before replacing the pilot

Use the existing 8A switch classifier as an inexpensive baseline. Compare it with observed frequency, the current damage-weighted sampler, and a compact history model. Predict voluntary switch, switch destination, action class, executed move and Tera from public prefixes. Separate forced replacements. Report switch log loss, move likelihood, top-k coverage, Tera calibration and errors by turn, archetype and rating band. Keep a broad fallback for surprising opponents.

Maintain a weighted set of plausible opponents using dated set priors, team composition, observed moves, item and ability reveals, speed order and compatible damage ranges. Account for priority, Trick Room, random rolls, critical hits and rounding before ruling out sets. Track effective sample size and log impossible observations. Feed the reply model into the distribution of legal actions within each sampled world. Never condition the opponent on our unsubmitted current action. Benchmark an expected-score policy with a small risk penalty on bad plausible outcomes versus pure worst case.

### C. Fit a stronger state and action encoder on Kaggle

1. **Minimal baseline.** Add move identity, category, power, priority, accuracy, PP, expected damage interval, KO likelihood, healing, setup, removal, contact, pivot and lock effects. Add switch species, entry cost, defensive matchup and speed. Represent Tera type and remaining resource. Remove reliance on slot order. Require permutation tests with the same actions reordered.
2. **Entity model.** Share a Pokémon encoder across the twelve team slots, with type, species and revealed set embeddings, known/unknown masks, visible HP, boosts and status. Include weather, terrain, screens, hazard layers, remaining durations and legal flags. Keep a separate own-request branch for verified simulator data. Pool bench members without relying on order.
3. **History ablation.** Compare no history, a small GRU and a compact attention model over recent public events. Keep longer-lived reveals in state. Start around 1–5M parameters as a budget, then measure CPU ONNX latency. Use a shared public trunk and separate policy, value and opponent heads. Check whether an auxiliary head hurts other tasks.
4. **Training.** Pretrain on both perspectives of real matches. Train policy on observable action identities or trustworthy candidate sets. Report coverage of missing labels. Compare flat and rating-weighted imitation. A second value fit on complete simulator outcomes adapts to the deployed pilot. Calibrate on separate battles. Compare with a constant, a team-preview-only model and an HP/alive baseline. Report early/mid/late Brier and log loss, switch states and calibration by matchup. Verify that an apparently strong model does more than identify already-won endgames.
5. **Kaggle packaging.** Export numeric columnar shards, deterministic vocabularies and a manifest. Use private dataset input after permissions review instead of embedding large logs into notebooks. Record GPU, seeds, precision, examples/sec, validation curves, optimizer and checkpoint hash. Use early stopping on validation, calibrate once, test once. Export model and representative fixtures, verify CPU ONNX parity, including action permutations and padded masks. Do not spend another GPU session just repeating Gen4 for more epochs.

### D. Improve decisions through Showdown self-play

Human replay supervision teaches what players tend to do. Search targets should teach which alternatives work under our policy. Prioritize positions where the human prior and incumbent disagree or the value is uncertain, but keep an unbiased random control sample. Reconstruct only where evidence supports a valid state. For public positions sample plausible sets and label uncertainty. For simulator games use the exact player-visible request and sample the other side. Store teacher version, worlds, visits, search depth, decision kind, terminal outcome, failure and fallback flags. Require positive genuine search visits.

Train a new policy to predict normalized search visits and a separate value head on terminal match score. Compare a human-only prior, search-only distillation and a mixture. Keep supervised replay batches in later generations to limit forgetting. Mix archived pilots, strong fixed opponents and current self-play. Use full simulator transitions for advantage weighting or IQL experiments only after these baselines. Keep PPO behind a separate compute and stability comparison. No live weight updates during a ladder block.

### E. Team selection and ladder feedback

The balance roster contains Gliscor, Clefable, Corviknight, Toxapex, Garganacl and Dragapult. Several sets reward passive play, which may amplify shallow evaluation weaknesses. Treat that as a hypothesis. Compare a current validated bulky offense team, a second balance team and one offense team under the same frozen pilot. Use the same opponent panel. Select by paired score and weak-matchup robustness. Confirm on unseen teams. Re-run the top pilots on the chosen teams to measure interaction.

Classify losses as execution, inference, preview/lead, forced switch, missed KO, lost tempo, setup, hazard attrition, Tera or matchup. For each suspected mistake record evidence, an alternative legal action and a seeded counterfactual. Do not classify Protect as a mistake solely by frequency. Separate opponent forfeits and our timeouts. Review the first 20–30 games and preserve all 100 consecutive results. Report rank only if observed.

### F. Rust decision and stopping rule

The corrected synthetic probe still has 1,235 mismatches, 4,586 unsupported and 4,179 field-level passes out of 10,000. That is 22.8% mismatches among the 5,414 supported positions. Per-field agreement can still combine incompatible branches. The roughly 3× persistent-worker result compares Rust process modes. Larger batches yielded 1.42×. Neither measures quality-adjusted training examples per second versus Showdown.

Allocate one bounded engineering pass to the highest-frequency residuals on organic Showdown snapshots. Save a minimal reproducer for each. Compare complete joint outcomes and distributions, pending choices and multi-turn chains. Keep unsupported positions on Showdown. Profile parallel Showdown workers, batched inference, identical state memoization with seed and evidence keys, and reduced serialization before expanding Rust work. Report accepted decisions per CPU-hour at matched budgets, legal coverage and end-to-end paired strength. Existing qualification gates remain in ENGINE_REPAIR_PLAN.md. If no useful verified subset emerges, archive the accelerator and invest in replay extraction and Showdown throughput. Do not mix experimental Rust labels into training.

## Supervisor handoff

First deliverable: a regression test for the switch-slot mismatch, a feature collision report, a root-only inference switch, and the 10k replay QA manifest. No promotion or deployment change. Later deliverables: a versioned replay extractor, training notebook, frozen model, ONNX parity report, harder paired benchmark and a deployment decision. The research pass itself did not fit Generation 5 or change the live pilot.
