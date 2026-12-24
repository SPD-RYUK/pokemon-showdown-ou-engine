#!/usr/bin/env python3
"""Pack binary Gen6 extracted rows (`gen6-rows.bin`) into compressed `dataset.npz`.

Uses int32 for discrete IDs and float16 for continuous features to keep uploads
tiny and Colab T4 throughput blazing fast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    in_dir = Path(args.in_dir)
    manifest = json.loads((in_dir / "extract-manifest.json").read_text())
    row_ints = int(manifest["rowInts"])
    row_floats = int(manifest["rowFloats"])
    row_bytes = int(manifest["rowBytes"])
    bin_path = in_dir / "gen6-rows.bin"
    out_npz = Path(args.out) if args.out else in_dir / "dataset.npz"

    file_size = bin_path.stat().st_size
    assert file_size % row_bytes == 0, f"Size {file_size} not divisible by {row_bytes}"
    n = file_size // row_bytes
    t0 = time.time()

    raw = np.fromfile(bin_path, dtype=np.uint8).reshape(n, row_bytes)
    ints = np.ascontiguousarray(raw[:, : row_ints * 4]).view(np.int32).reshape(n, row_ints)
    floats = np.ascontiguousarray(raw[:, row_ints * 4 :]).view(np.float32).reshape(n, row_floats)

    # Unpack int32 layout
    i = 0
    ent_ids = ints[:, i : i + 12 * 8].reshape(n, 12, 8); i += 12 * 8
    act_ids = ints[:, i : i + 16 * 4].reshape(n, 16, 4); i += 16 * 4
    turn = ints[:, i + 0]
    battle_idx = ints[:, i + 1]
    split_id = ints[:, i + 2]
    rating = ints[:, i + 3]

    # Unpack float32 layout
    f = 0
    ent_fl = floats[:, f : f + 12 * 52].reshape(n, 12, 52); f += 12 * 52
    glob_fl = floats[:, f : f + 48]; f += 48
    act_fl = floats[:, f : f + 16 * 64].reshape(n, 16, 64); f += 16 * 64
    mask = floats[:, f : f + 16]; f += 16
    policy = floats[:, f : f + 16]; f += 16
    value = floats[:, f]; f += 1
    reply = floats[:, f : f + 3]; f += 3
    p_mask = floats[:, f + 0]
    v_mask = floats[:, f + 1]
    r_mask = floats[:, f + 2]

    tr = split_id == 0
    va = split_id == 1

    # Sanitize any stray non-finite floats defensively (should be 0).
    ent_fl = np.nan_to_num(ent_fl, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float16)
    glob_fl = np.nan_to_num(glob_fl, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float16)
    act_fl = np.nan_to_num(act_fl, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float16)

    np.savez_compressed(
        out_npz,
        train_entity_ids=ent_ids[tr].astype(np.int32),
        train_entity_floats=ent_fl[tr],
        train_global_floats=glob_fl[tr],
        train_action_ids=act_ids[tr].astype(np.int32),
        train_action_floats=act_fl[tr],
        train_mask=mask[tr].astype(np.float32),
        train_policy=policy[tr].astype(np.float32),
        train_value=value[tr].astype(np.float32),
        train_reply=reply[tr].astype(np.float32),
        train_policy_mask=p_mask[tr].astype(np.float32),
        train_value_mask=v_mask[tr].astype(np.float32),
        train_reply_mask=r_mask[tr].astype(np.float32),
        train_turn=turn[tr].astype(np.int32),
        train_battle_idx=battle_idx[tr].astype(np.int32),
        train_rating=rating[tr].astype(np.int32),
        val_entity_ids=ent_ids[va].astype(np.int32),
        val_entity_floats=ent_fl[va],
        val_global_floats=glob_fl[va],
        val_action_ids=act_ids[va].astype(np.int32),
        val_action_floats=act_fl[va],
        val_mask=mask[va].astype(np.float32),
        val_policy=policy[va].astype(np.float32),
        val_value=value[va].astype(np.float32),
        val_reply=reply[va].astype(np.float32),
        val_policy_mask=p_mask[va].astype(np.float32),
        val_value_mask=v_mask[va].astype(np.float32),
        val_reply_mask=r_mask[va].astype(np.float32),
        val_turn=turn[va].astype(np.int32),
        val_battle_idx=battle_idx[va].astype(np.int32),
        val_rating=rating[va].astype(np.int32),
    )

    pack_info = {
        "schemaVersion": manifest["schemaVersion"],
        "vocab": manifest["vocab"],
        "totalRows": int(n),
        "trainRows": int(tr.sum()),
        "valRows": int(va.sum()),
        "trainBattles": int(len(np.unique(battle_idx[tr]))) if tr.any() else 0,
        "valBattles": int(len(np.unique(battle_idx[va]))) if va.any() else 0,
        "datasetBytes": out_npz.stat().st_size,
        "datasetSha256": sha256_file(out_npz),
        "elapsedSec": round(time.time() - t0, 1),
    }
    (in_dir / "pack-manifest.json").write_text(json.dumps(pack_info, indent=2) + "\n")
    print(json.dumps(pack_info, indent=2))


if __name__ == "__main__":
    main()
