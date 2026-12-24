"""Pack binary float32/int32 shards from extract-high-elo-entity.ts into dataset.npz.

Also enforces strict whole-battle train/val disjointness, verifies finite tensors,
computes inverse battle-length weights normalized to mean 1.0, and deletes raw
.bin shards after successful checksummed packing (when --cleanup-bins is passed).

Usage:
  python3 scripts/pack-binary-to-npz.py data/runs/high-elo-entity-v1 --cleanup-bins
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ENTITY_COUNT = 12
ENTITY_DIM = 42
GLOBAL_DIM = 42
ACTION_DIM = 42
MAX_ACTIONS = 16
ROW_FLOATS = ENTITY_COUNT * ENTITY_DIM + GLOBAL_DIM + MAX_ACTIONS * ACTION_DIM + MAX_ACTIONS + MAX_ACTIONS + 1 + 3 + 3
ROW_INTS = 4

RECORD_DTYPE = np.dtype([
    ("entities", "<f4", (ENTITY_COUNT, ENTITY_DIM)),
    ("global_state", "<f4", (GLOBAL_DIM,)),
    ("actions", "<f4", (MAX_ACTIONS, ACTION_DIM)),
    ("mask", "<f4", (MAX_ACTIONS,)),
    ("policy", "<f4", (MAX_ACTIONS,)),
    ("value", "<f4"),
    ("reply", "<f4", (3,)),
    ("policy_mask", "<f4"),
    ("value_mask", "<f4"),
    ("reply_mask", "<f4"),
    ("turn", "<i4"),
    ("battle_idx", "<i4"),
    ("split_id", "<i4"),
    ("rating", "<i4"),
])
assert RECORD_DTYPE.itemsize == ROW_FLOATS * 4 + ROW_INTS * 4, f"dtype mismatch: {RECORD_DTYPE.itemsize}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("--cleanup-bins", action="store_true")
    p.add_argument("--uncompressed", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    d = Path(args.data_dir)
    em_path = d / "extract-manifest.json"
    ent_dim, glob_dim, act_dim = ENTITY_DIM, GLOBAL_DIM, ACTION_DIM
    schema_version = "gen5-entity-v2"
    if em_path.exists():
        em = json.loads(em_path.read_text())
        ent_dim = int(em.get("entityDim", ent_dim))
        glob_dim = int(em.get("globalDim", glob_dim))
        act_dim = int(em.get("actionDim", act_dim))
        schema_version = str(em.get("schemaVersion", schema_version))
    record_dtype = np.dtype([
        ("entities", "<f4", (ENTITY_COUNT, ent_dim)),
        ("global_state", "<f4", (glob_dim,)),
        ("actions", "<f4", (MAX_ACTIONS, act_dim)),
        ("mask", "<f4", (MAX_ACTIONS,)),
        ("policy", "<f4", (MAX_ACTIONS,)),
        ("value", "<f4"),
        ("reply", "<f4", (3,)),
        ("policy_mask", "<f4"),
        ("value_mask", "<f4"),
        ("reply_mask", "<f4"),
        ("turn", "<i4"),
        ("battle_idx", "<i4"),
        ("split_id", "<i4"),
        ("rating", "<i4"),
    ])
    bins = sorted(d.glob("shard-*.bin"))
    if not bins:
        raise FileNotFoundError(f"No shard-*.bin files found in {d}")

    chunks = [np.fromfile(b, dtype=record_dtype) for b in bins]
    all_rec = np.concatenate(chunks, axis=0)
    n_total = len(all_rec)
    print(f"Loaded {n_total} records from {len(bins)} shards ({all_rec.nbytes / 1e9:.2f} GB)", flush=True)

    # Strict finiteness & policy-sum check
    if not np.isfinite(all_rec["entities"]).all() or not np.isfinite(all_rec["global_state"]).all() or not np.isfinite(all_rec["actions"]).all():
        raise ValueError("NaN/Inf detected in binary tensors")
    pol_sums = all_rec["policy"].sum(axis=1)
    if np.abs(pol_sums - 1.0).max() > 1e-4:
        raise ValueError(f"Policy sum violation: max err={np.abs(pol_sums - 1.0).max()}")

    tr_mask = all_rec["split_id"] == 0
    va_mask = all_rec["split_id"] == 1
    tr_battles = set(np.unique(all_rec["battle_idx"][tr_mask]).tolist())
    va_battles = set(np.unique(all_rec["battle_idx"][va_mask]).tolist())
    overlap = tr_battles & va_battles
    if overlap:
        raise ValueError(f"Train/val battle leakage: {len(overlap)} shared battleIds")

    def build_split(rec: np.ndarray) -> dict[str, np.ndarray]:
        b_ids = rec["battle_idx"]
        uniq, inv, counts = np.unique(b_ids, return_inverse=True, return_counts=True)
        raw_w = (1.0 / np.maximum(1, counts[inv])).astype(np.float32)
        raw_w = raw_w * (len(raw_w) / max(1e-9, float(raw_w.sum())))
        return {
            "entities": np.ascontiguousarray(rec["entities"], dtype=np.float32),
            "global": np.ascontiguousarray(rec["global_state"], dtype=np.float32),
            "actions": np.ascontiguousarray(rec["actions"], dtype=np.float32),
            "mask": np.ascontiguousarray(rec["mask"], dtype=np.float32),
            "policy": np.ascontiguousarray(rec["policy"], dtype=np.float32),
            "value": np.ascontiguousarray(rec["value"], dtype=np.float32),
            "reply": np.ascontiguousarray(rec["reply"], dtype=np.float32),
            "policy_mask": np.ascontiguousarray(rec["policy_mask"], dtype=np.float32),
            "value_mask": np.ascontiguousarray(rec["value_mask"], dtype=np.float32),
            "reply_mask": np.ascontiguousarray(rec["reply_mask"], dtype=np.float32),
            "turn": np.ascontiguousarray(rec["turn"], dtype=np.int32),
            "battle_idx": np.ascontiguousarray(rec["battle_idx"], dtype=np.int32),
            "archetype_id": np.zeros((len(rec),), dtype=np.int32),
            "battle_weight": raw_w.astype(np.float32),
            "rating": np.ascontiguousarray(rec["rating"], dtype=np.int32),
        }

    tr = build_split(all_rec[tr_mask])
    va = build_split(all_rec[va_mask])

    arrays = {}
    for k, v in tr.items():
        arrays[f"train_{k}"] = v
    for k, v in va.items():
        arrays[f"val_{k}"] = v

    out_npz = d / "dataset.npz"
    if args.uncompressed:
        np.savez(out_npz, **arrays)
    else:
        np.savez_compressed(out_npz, **arrays)

    ds_sha = sha256_file(out_npz)
    pack_manifest = {
        "schemaVersion": schema_version,
        "maxActions": MAX_ACTIONS,
        "trainRows": int(len(tr["value"])),
        "valRows": int(len(va["value"])),
        "trainBattles": len(tr_battles),
        "valBattles": len(va_battles),
        "trainValuePrevalence": round(float(tr["value"].mean()), 5),
        "valValuePrevalence": round(float(va["value"].mean()), 5),
        "trainMeanRating": round(float(tr["rating"].mean()), 1),
        "valMeanRating": round(float(va["rating"].mean()), 1),
        "archetypeNames": ["high-elo-human"],
        "datasetSha256": ds_sha,
        "datasetBytes": out_npz.stat().st_size,
        "elapsedSec": round(time.time() - t0, 2),
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
    }
    (d / "pack-manifest.json").write_text(json.dumps(pack_manifest, indent=2))
    print(json.dumps(pack_manifest, indent=2), flush=True)

    if args.cleanup_bins:
        for b in bins:
            b.unlink()
        print(f"Cleaned up {len(bins)} raw binary shard files.", flush=True)


if __name__ == "__main__":
    main()
