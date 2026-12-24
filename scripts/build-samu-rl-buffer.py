"""Build a balanced 50/50 RL + >=1700-Elo Human Replay Buffer (dataset.npz) for Samu Cress BO RL.

- Caps rows per RL battle (--max-rows-per-battle 45) to prevent stall-game dominance.
- Draws 50% training rows exclusively from whole battles in the high-elo-1700 TRAIN split
  (never touching held-out validation battles).
- Combines RL val rows with a disjoint slice of human val battles so early stopping monitors
  both Samu-Cress search distillation and zero forgetting on >=1700 Elo human play.

Usage:
  python3 scripts/build-samu-rl-buffer.py \
    --rl-dir data/runs/samu-rl-iter1-360 \
    --human-npz data/runs/high-elo-1700-entity/dataset.npz \
    --out-dir data/runs/samu-rl-buffer-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ENTITY_COUNT = 12
ENTITY_DIM = 42
GLOBAL_DIM = 42
ACTION_DIM = 42
MAX_ACTIONS = 16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_rl_rows(rows_path: Path, max_per_battle: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    by_battle: dict[str, list[dict]] = {}
    with rows_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if len(r["actions"]) < 1 or len(r["actions"]) > MAX_ACTIONS:
                continue
            by_battle.setdefault(str(r["battleId"]), []).append(r)

    splits = {"train": [], "val": []}
    battle_outcomes = {"train": [], "val": []}
    capped_battles = 0

    for bid in sorted(by_battle.keys()):
        b_rows = sorted(by_battle[bid], key=lambda x: int(x["turn"]))
        sp = "val" if b_rows[0].get("split") == "val" else "train"
        battle_outcomes[sp].append(float(b_rows[0]["valueTarget"]))
        if len(b_rows) > max_per_battle:
            capped_battles += 1
            idxs = [int(round(k * (len(b_rows) - 1) / (max_per_battle - 1))) for k in range(max_per_battle)]
            b_rows = [b_rows[i] for i in idxs]
        splits[sp].extend(b_rows)

    def pack_list(rows: list[dict], battle_offset: int) -> dict[str, np.ndarray]:
        n = len(rows)
        ent = np.zeros((n, ENTITY_COUNT, ENTITY_DIM), dtype=np.float32)
        glob = np.zeros((n, GLOBAL_DIM), dtype=np.float32)
        act = np.zeros((n, MAX_ACTIONS, ACTION_DIM), dtype=np.float32)
        msk = np.zeros((n, MAX_ACTIONS), dtype=np.float32)
        pol = np.zeros((n, MAX_ACTIONS), dtype=np.float32)
        val = np.zeros((n,), dtype=np.float32)
        rep = np.zeros((n, 3), dtype=np.float32)
        pm = np.zeros((n,), dtype=np.float32)
        vm = np.zeros((n,), dtype=np.float32)
        rm = np.zeros((n,), dtype=np.float32)
        turn = np.zeros((n,), dtype=np.int32)
        bidx = np.zeros((n,), dtype=np.int32)

        bid_map: dict[str, int] = {}
        b_counts: dict[int, int] = {}
        for i, r in enumerate(rows):
            k = len(r["actions"])
            ent[i] = np.asarray(r["entities"], dtype=np.float32).reshape(ENTITY_COUNT, ENTITY_DIM)
            glob[i] = np.asarray(r["global"], dtype=np.float32).reshape(GLOBAL_DIM)
            act[i, :k] = np.asarray(r["actions"], dtype=np.float32)
            msk[i, :k] = 1.0
            pol[i, :k] = np.asarray(r["policyTarget"], dtype=np.float32)
            val[i] = np.float32(r["valueTarget"])
            rep[i] = np.asarray(r.get("replyTarget", [0.0, 0.0, 0.0]), dtype=np.float32)
            pm[i] = np.float32(r.get("policyMask", 1.0))
            vm[i] = np.float32(r.get("valueMask", 1.0))
            rm[i] = np.float32(r.get("replyMask", 0.0))
            turn[i] = int(r.get("turn", 0))
            bid = str(r["battleId"])
            if bid not in bid_map:
                bid_map[bid] = battle_offset + len(bid_map)
            bi = bid_map[bid]
            bidx[i] = bi
            b_counts[bi] = b_counts.get(bi, 0) + 1

        bw = np.asarray([1.0 / max(1, b_counts[int(bi)]) for bi in bidx], dtype=np.float32)
        bw = bw * (len(bw) / max(1e-9, float(bw.sum())))
        return {
            "entities": ent, "global": glob, "actions": act, "mask": msk,
            "policy": pol, "value": val, "reply": rep,
            "policy_mask": pm, "value_mask": vm, "reply_mask": rm,
            "turn": turn, "battle_idx": bidx,
            "archetype_id": np.zeros((n,), dtype=np.int32),
            "battle_weight": bw.astype(np.float32),
        }

    tr = pack_list(splits["train"], 0)
    va = pack_list(splits["val"], 1_000_000)
    meta = {
        "rlTrainBattles": len(battle_outcomes["train"]),
        "rlValBattles": len(battle_outcomes["val"]),
        "rlCappedBattles": capped_battles,
        "rlTrainBattleWinRate": round(float(np.mean(battle_outcomes["train"])), 4),
        "rlValBattleWinRate": round(float(np.mean(battle_outcomes["val"])), 4),
        "rlTrainRowWinRate": round(float(tr["value"].mean()), 4),
        "rlValRowWinRate": round(float(va["value"].mean()), 4),
    }
    return tr, va, meta


def sample_human_whole_battles(
    h_npz: np.lib.npyio.NpzFile,
    split: str,
    target_rows: int,
    seed: int,
    battle_offset: int,
) -> tuple[dict[str, np.ndarray], int]:
    b_ids = h_npz[f"{split}_battle_idx"]
    uniq_b = np.unique(b_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq_b)

    # Pre-index row positions per battle for O(N) selection
    order = np.argsort(b_ids, kind="stable")
    sorted_b = b_ids[order]
    uniq_sorted, start_idx, counts = np.unique(sorted_b, return_index=True, return_counts=True)
    b_to_slice = {int(b): (int(s), int(c)) for b, s, c in zip(uniq_sorted, start_idx, counts)}

    chosen_idx_chunks = []
    acc = 0
    n_battles = 0
    for b in perm:
        s, c = b_to_slice[int(b)]
        chosen_idx_chunks.append(order[s : s + c])
        acc += c
        n_battles += 1
        if acc >= target_rows:
            break

    sel = np.concatenate(chosen_idx_chunks, axis=0)
    keys = [
        "entities", "global", "actions", "mask", "policy", "value", "reply",
        "policy_mask", "value_mask", "reply_mask", "turn", "battle_idx", "archetype_id", "battle_weight",
    ]
    out = {k: np.array(h_npz[f"{split}_{k}"][sel], copy=True) for k in keys}
    out["battle_idx"] = out["battle_idx"].astype(np.int32) + battle_offset
    out["archetype_id"] = np.ones((len(sel),), dtype=np.int32)
    bw = out["battle_weight"].astype(np.float32)
    out["battle_weight"] = (bw * (len(bw) / max(1e-9, float(bw.sum())))).astype(np.float32)
    return out, n_battles


def concat_dicts(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rl-dir", default="data/runs/samu-rl-iter1-360")
    p.add_argument("--human-npz", default="data/runs/high-elo-1700-entity/dataset.npz")
    p.add_argument("--out-dir", default="data/runs/samu-rl-buffer-v1")
    p.add_argument("--max-rows-per-battle", type=int, default=45)
    p.add_argument("--seed", type=int, default=960100)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rl_rows_path = Path(args.rl_dir) / "rows.jsonl"
    human_npz_path = Path(args.human_npz)

    rl_tr, rl_va, rl_meta = load_rl_rows(rl_rows_path, args.max_rows_per_battle)
    h_npz = np.load(human_npz_path)

    # 50/50 training mixture: match RL train rows with whole >=1700 Elo human TRAIN battles
    h_tr, h_tr_battles = sample_human_whole_battles(h_npz, "train", len(rl_tr["value"]), args.seed, 2_000_000)
    # Stratified combined val: RL val + equal-sized disjoint human VAL battles
    h_va, h_va_battles = sample_human_whole_battles(h_npz, "val", max(2000, len(rl_va["value"])), args.seed + 17, 5_000_000)

    tr = concat_dicts(rl_tr, h_tr)
    va = concat_dicts(rl_va, h_va)

    overlap = set(np.unique(tr["battle_idx"]).tolist()) & set(np.unique(va["battle_idx"]).tolist())
    if overlap:
        raise ValueError(f"Train/val battle overlap: {len(overlap)}")

    arrays = {}
    for k, v in tr.items():
        arrays[f"train_{k}"] = v
    for k, v in va.items():
        arrays[f"val_{k}"] = v

    out_npz = out_dir / "dataset.npz"
    np.savez_compressed(out_npz, **arrays)

    manifest = {
        "schemaVersion": "gen5-entity-v2",
        "rlDir": str(args.rl_dir),
        "rlRowsSha256": sha256_file(rl_rows_path),
        "humanNpz": str(human_npz_path),
        "humanNpzSha256": sha256_file(human_npz_path),
        "maxRowsPerRlBattle": args.max_rows_per_battle,
        **rl_meta,
        "rlTrainRows": int(len(rl_tr["value"])),
        "humanTrainRows": int(len(h_tr["value"])),
        "humanTrainBattles": h_tr_battles,
        "actualRlTrainFrac": round(len(rl_tr["value"]) / len(tr["value"]), 4),
        "rlValRows": int(len(rl_va["value"])),
        "humanValRows": int(len(h_va["value"])),
        "humanValBattles": h_va_battles,
        "trainRows": int(len(tr["value"])),
        "valRows": int(len(va["value"])),
        "trainBattles": int(len(np.unique(tr["battle_idx"]))),
        "valBattles": int(len(np.unique(va["battle_idx"]))),
        "archetypeNames": ["samu-rl", "high-elo-human"],
        "datasetSha256": sha256_file(out_npz),
        "datasetBytes": out_npz.stat().st_size,
    }
    (out_dir / "pack-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
