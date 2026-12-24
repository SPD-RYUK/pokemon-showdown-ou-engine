# pokeshow-ai — Autonomous Gen 9 OU Ladder Engine

An autonomous Pokémon Showdown **Gen 9 OU** ladder engine combining a **discrete-embedding Entity Transformer** (`Gen6EntityNet`, CPU ONNX `<1 ms`) with **authoritative pinned `pokemon-showdown` PUCT MCTS**, **online Bayesian hidden-set belief tracking**, and an **orthogonal external sparring gauntlet** (`Metamon` `Kadabra3` / `Kakuna` + `Foul Play`).

> **Ladder Status (verified from journal records on `SPDKD`):**  
> - **Current verified live rating:** **1413 Elo** (peak **1506 Elo**, **373 completed rated games**)  
> - **Active project target / roadmap milestone:** **1700+ → sustained 1800+ Elo** *(not yet achieved on live rated ladder; targeted via Phase 2 `Kakuna` logit distillation + Phase 3 hardened RL/AWR + Phase 4 team bake-off).*

---

## Architecture

```text
Public Protocol Prefix + Own Request
  ├──► Bayesian Belief Tracker (src/policies/belief-tracker.ts)
  │      Reweights opponent sets from revealed moves/item/ability/Tera,
  │      Boots/hazard ticks, EoT items, speed ordering (zero future leakage)
  │
  ├──► State-Restored Showdown Worlds (src/engine/state.ts, src/policies/search-position.ts)
  │      Restores volatiles, spent Booster Energy, Trick Room, Choice locks, own PP
  │
  ├──► Gen6 Entity Network (src/policies/gen6-{vocab,features,entity}.ts)
  │      Discrete nn.Embeddings (species, move, item, ability, Tera) + wired damage/KO
  │      estimates + switch 0x immunities + zero prior-fill hallucinations (0.62 ms CPU ONNX)
  │      ├── π_self(a | s, rating=1850+)   (move / switch / team-preview prior)
  │      ├── π_opp(a_opp | s_pub)          (switch / setup / Tera reply head)
  │      └── V_cal(s)                      (temperature-calibrated win probability)
  │
  └──► Authoritative Pinned-Showdown PUCT MCTS (src/policies/mcts.ts)
         Pure TS/ONNX live runtime with 10s deadline headroom, 0% Rust drift
```

Key design contracts are maintained in [AGENTS.md](AGENTS.md), [GEN9_OU_ENGINE_PLAN.md](GEN9_OU_ENGINE_PLAN.md), [ENGINE_REPAIR_PLAN.md](ENGINE_REPAIR_PLAN.md), and [GEN5_RESEARCH.md](GEN5_RESEARCH.md).

---

## Verified Data & Model Benchmarks

### Corpus (`Gen6-B`, 13 HolidayOugi Gen 9 OU Shards)
- **Raw rows scanned:** `2,543,660` (`scripts/fetch-gen6b-replays.py`)
- **Unique ≥1600 Elo battles:** **`287,285`** (`31,516` battles at ≥1800 Elo; `286,212` used after parsing & quarantine)
- **Temporal earliest-upload splits** (`scripts/resplit-gen6b.py`):
  - `train`: `263,285` battles (`14,360,290` rows)
  - `cal` (disjoint ECE calibration): `11,880` battles (`709,411` rows)
  - `test` (untouched newest cohort): `11,880` battles (`734,634` rows)
  - `quarantined`: `240` late-uploaded old battle IDs
- **Total extracted decisions:** **`15,804,335`** (`10,916,819` moves · `4,315,194` switches · `572,322` team previews · `407,681` Tera decisions; `1.81 GB` compressed across `80` `.npz` chunks)

### Single-Variable Ablation Ladder (Colab T4 → CPU ONNX)

| Model | Dataset | Params | `policyCE` | `top1` | `valueBce` | `valueBrier` | `valueEce` (cal) | CPU ONNX Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gen5-entity-high-elo-v1` (baseline) | 4 shards (capped) | 3.85M | `1.50643` | `45.69%` | `0.58506` | `0.20212` | `0.03062` | — |
| `gen6a-entity-v1` *(representation fix)* | 4 shards (capped) | 4.05M | **`1.12679`** | **`58.38%`** | `0.62072` | `0.21637` | `0.01582` | `0.66 ms` |
| **`gen6b-entity-v1`** *(13 shards, uncapped, untouched `test`)* | **13 shards (`14.36M` train)** | **3.70M** | **`1.16535`** | **`55.75%`** *(move **`65.70%`**, sw `33.67%`, team **`38.40%`**)* | **`0.54006`** | **`0.18421`** | **`0.00761`** (`temp=1.05`) | **`0.62 ms`** |

- `gen6b-entity-v1` **128-fixture CPU ONNX parity:** `maxPolicyDiff = 6.56e-7`, `maxValueDiff = 2.98e-7`, `maxReplyDiff = 4.47e-7` (`passed: true`).
- `gen6a-entity-v1` **64-fixture CPU ONNX parity:** `maxPolicyDiff = 1.13e-6`, `maxValueDiff = 2.68e-7`, `maxReplyDiff = 2.98e-7` (`passed: true`).

---

## Forensic Suite & External Sparring (`Gauntlet-1800`)

### Block 4–9 Forensics (`tests/ladder-forensics.test.ts`, 40 zero-leak loss positions)
- `high-elo-v1-mcts-v2` (Gen5 baseline): `26/40` (`5` forbidden blunders)
- `gen6a-entity-v1-mcts-v2` (Gen6-A): **`30/40`** (`3` forbidden blunders; `0` bad in 5/7 categories)
- `gen6b-entity-v1-mcts-v3` (Gen6-B + MCTS v3): **`28/40`** (**`2` forbidden blunders**; `dragapult-ohko 6/6`, `t1-tera-status 5/5`, `cb-dnite-lead 5/5`, `setup-punish 6/6`)

### External Sparring (`scripts/gauntlet-protocol.ts`, 12 held-out archetypes, pinned Showdown referee)
| Candidate | vs `metamon-kakuna` (142M) | vs `foul-play` (1.5s) | vs `metamon-kadabra3` (60.5M) | vs `high-elo-v1-mcts-v2` | Overall |
|---|---:|---:|---:|---:|---:|
| `high-elo-v1-mcts-v2` (Gate 0, 192 games) | `10/48 (20.8%)` *(p0: `7/24`)* | `13/48 (27.1%)` *(p0: `8/24`)* | `23/48 (47.9%)` | `32/48 (66.7%)` *(p0: `20/24`)* | `40.6%` |
| `high-elo-v1-mcts-v3-rootonly` (Gate 1, 72 games) | `7/24 (29.2%)` | `3/24 (12.5%)` | — | `13/24 (54.2%)` | `31.9%` |
| **`gen6b-entity-v1-mcts-v2`** (72 games, `0` errors) | `7/24 (29.2%)` | `7/24 (29.2%)` | — | `12/24 (50.0%)` | `36.1%` |

*(Key diagnostic: every pure human-BC + Showdown-MCTS model hits a ~`7/24 (29.2%)` glass ceiling against `metamon-kakuna`, motivating the next step below.)*

---

## Roadmap to 1700+ / Sustained 1800+ Elo

- **Phase 0 (Complete):** External `Gauntlet-1800` sparring (`Foul Play` + `Metamon` `Kadabra3`/`Kakuna`), `ladder-forensics-40`, active anchor restoration (`high-elo-v1-mcts-v2` on `champion-samu-cress-v3`), opt-in sanitized `--trace-dir`.
- **Phase 1 (Complete):** Search-root state restoration, Bayesian belief tracker, expanded OU priors, MCTS v3 (`cvarWeight=0.25`, `suppressT1StatusTera`, `antiFarmTiebreak`); rejected `nvw=0.0` root-only arm on Gate 1.
- **Phase 2 (Active):** `Gen6-A` and `Gen6-B` complete. Next: **`Gen6-C` `Kakuna` logit & critic distillation** on Colab T4 (`scripts/external/kakuna_teacher_smoke.py`) into fast CPU ONNX to break through the ~30% human-BC ceiling, followed by live ladder validation targeting **1650–1700+ Elo**.
- **Phase 3 (Planned, post-Phase 2):** Hardened `poke-engine` upgrade with fail-closed `searchTargetQualified` gating & true in-tree Neural PUCT (fallback: pure Showdown MCTS) + balanced `[0.45, 0.55]` WR AWR/distillation.
- **Phase 4 (Planned):** Controlled team bake-off under frozen Phase 3 pilot, adaptive critical-turn search (`1.2s–3.8s`), and sustained **≥1800+ Elo** certification on `SPDKD`.

---

## Key Commands

```bash
# Typecheck and test suite
npm run typecheck
npm test

# Validate a team against pinned Gen 9 OU rules
npm run validate -- data/teams/champion-samu-cress-v3.txt

# Block 4-9 forensic regression suite
FORENSICS_RUN=1 FORENSICS_POLICY=high-elo-v1-mcts-v2 npx vitest run tests/ladder-forensics.test.ts

# Raw-protocol Gauntlet-1800 sparring (requires local venvs under data/runs/external/)
npx tsx scripts/gauntlet-protocol.ts \
  --candidate gen6b-entity-v1-mcts-v2 \
  --opponents metamon-kakuna,foul-play,high-elo-v1-mcts-v2 \
  --pairs 1 --seed 980100 --out data/runs/gauntlet-gen6b-mcts-v2

# Full 13-shard Gen6-B fetch / resplit / chunked extraction
uv run --with pyarrow python3 scripts/fetch-gen6b-replays.py --out-dir data/runs/gen6b-13shard-replays --min-rating 1600
python3 scripts/resplit-gen6b.py --dir data/runs/gen6b-13shard-replays --cal-battles 12000 --test-battles 12000
node --max-old-space-size=1024 --import tsx scripts/extract-gen6-chunks.ts \
  --in data/runs/gen6b-13shard-replays --out data/runs/gen6b-13shard --min-rating 1600 --chunk-rows 200000
```

---

## Notes on Reproducibility & Hygiene
- Large replay datasets (`data/runs/`), trained ONNX/PyTorch weights (`data/models/`), Rust build outputs (`rust/target/`), and credentials (`.env`) are gitignored.
- Model training runs on Google Colab T4 GPUs via the `colab` CLI; VMs are terminated immediately after downloading verified artifacts.
- Local simulation, inference, and evaluation enforce strict zero hidden-opponent leakage and pinned `pokemon-showdown` rules.
