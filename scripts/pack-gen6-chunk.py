#!/usr/bin/env python3
"""Pack a single Gen6 binary chunk into a compressed float16+int32 `.npz` shard.

Preserves `split_id` (0=train, 1=cal, 2=test) so the caller can stream
arbitrarily large corpora (e.g. 13 HolidayOugi shards, 5M+ rows) in ~15 MB
compressed chunks without ever materializing a 40 GB raw binary file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    p.add_argument("--bin", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--row-ints", type=int, required=True)
    p.add_argument("--row-floats", type=int, required=True)
    args = p.parse_args()

    bin_path = Path(args.bin)
    out_npz = Path(args.out)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    row_bytes = (args.row_ints + args.row_floats) * 4

    file_size = bin_path.stat().st_size
    assert file_size > 0 and file_size % row_bytes == 0, f"Size {file_size} invalid for row_bytes={row_bytes}"
    n = file_size // row_bytes

    raw = np.fromfile(bin_path, dtype=np.uint8).reshape(n, row_bytes)
    ints = np.ascontiguousarray(raw[:, : args.row_ints * 4]).view(np.int32).reshape(n, args.row_ints)
    floats = np.ascontiguousarray(raw[:, args.row_ints * 4 :]).view(np.float32).reshape(n, args.row_floats)

    i = 0
    ent_ids = ints[:, i : i + 12 * 8].reshape(n, 12, 8); i += 12 * 8
    act_ids = ints[:, i : i + 16 * 4].reshape(n, 16, 4); i += 16 * 4
    turn = ints[:, i + 0]
    battle_idx = ints[:, i + 1]
    split_id = ints[:, i + 2]
    rating = ints[:, i + 3]

    f = 0
    ent_fl = np.nan_to_num(floats[:, f : f + 12 * 52].reshape(n, 12, 52), nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float16); f += 12 * 52
    glob_fl = np.nan_to_num(floats[:, f : f + 48], nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float16); f += 48
    act_fl = np.nan_to_num(floats[:, f : f + 16 * 64].reshape(n, 16, 64), nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float16); f += 16 * 64
    mask = floats[:, f : f + 16].astype(np.float32); f += 16
    policy = floats[:, f : f + 16].astype(np.float32); f += 16
    value = floats[:, f].astype(np.float32); f += 1
    reply = floats[:, f : f + 3].astype(np.float32); f += 3
    p_mask = floats[:, f + 0].astype(np.float32)
    v_mask = floats[:, f + 1].astype(np.float32)
    r_mask = floats[:, f + 2].astype(np.float32)

    np.savez_compressed(
        out_npz,
        entity_ids=ent_ids.astype(np.int32),
        entity_floats=ent_fl,
        global_floats=glob_fl,
        action_ids=act_ids.astype(np.int32),
        action_floats=act_fl,
        mask=mask,
        policy=policy,
        value=value,
        reply=reply,
        policy_mask=p_mask,
        value_mask=v_mask,
        reply_mask=r_mask,
        turn=turn.astype(np.int32),
        battle_idx=battle_idx.astype(np.int32),
        split_id=split_id.astype(np.int32),
        rating=rating.astype(np.int32),
    )

    info = {
        "rows": int(n),
        "bytes": int(out_npz.stat().st_size),
        "sha256": sha256_file(out_npz),
        "trainRows": int((split_id == 0).sum()),
        "calRows": int((split_id == 1).sum()),
        "testRows": int((split_id == 2).sum()),
    }
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
