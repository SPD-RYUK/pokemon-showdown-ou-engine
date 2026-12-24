"""Pack qualified gen5-entity-v1 JSONL rows into a compressed float32 .npz dataset."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ENTITY_COUNT = 12
ENTITY_DIM = 42
GLOBAL_DIM = 42
ACTION_DIM = 42
MAX_ACTIONS = 16


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def pack(data_dir: Path) -> None:
    rows_path = data_dir / "rows.jsonl"
    if not rows_path.exists():
        raise FileNotFoundError(f"missing {rows_path}")

    splits = {
        "train": {
            "entities": [], "global_state": [], "actions": [], "mask": [],
            "policy": [], "value": [], "reply": [],
            "policy_mask": [], "value_mask": [], "reply_mask": [],
            "turn": [], "battle_idx": [], "archetype_id": [],
            "battles": set(), "battle_counts": {},
        },
        "val": {
            "entities": [], "global_state": [], "actions": [], "mask": [],
            "policy": [], "value": [], "reply": [],
            "policy_mask": [], "value_mask": [], "reply_mask": [],
            "turn": [], "battle_idx": [], "archetype_id": [],
            "battles": set(), "battle_counts": {},
        },
    }

    archetype_to_id: dict[str, int] = {}
    skipped_over_max = 0
    with rows_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in splits:
                raise ValueError(f"unknown split: {split}")

            n = len(row["actions"])
            if n < 1 or n > MAX_ACTIONS:
                skipped_over_max += 1
                continue

            ent = np.asarray(row["entities"], dtype=np.float32).reshape(ENTITY_COUNT, ENTITY_DIM)
            glob = np.asarray(row["global"], dtype=np.float32).reshape(GLOBAL_DIM)
            act = np.zeros((MAX_ACTIONS, ACTION_DIM), dtype=np.float32)
            act[:n] = np.asarray(row["actions"], dtype=np.float32)
            msk = np.zeros((MAX_ACTIONS,), dtype=np.float32)
            msk[:n] = 1.0
            pol = np.zeros((MAX_ACTIONS,), dtype=np.float32)
            pol[:n] = np.asarray(row["policyTarget"], dtype=np.float32)
            val = np.float32(row["valueTarget"])
            rep = np.asarray(row.get("replyTarget", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)
            pm = np.float32(row.get("policyMask", 1.0))
            vm = np.float32(row.get("valueMask", 1.0))
            rm = np.float32(row.get("replyMask", 0.0))
            turn = int(row.get("turn", 0))
            b_idx = int(row["battleIndex"])
            arch = str(row.get("archetypePair", "human"))
            if arch not in archetype_to_id:
                archetype_to_id[arch] = len(archetype_to_id)
            arch_id = archetype_to_id[arch]

            bucket = splits[split]
            bucket["entities"].append(ent)
            bucket["global_state"].append(glob)
            bucket["actions"].append(act)
            bucket["mask"].append(msk)
            bucket["policy"].append(pol)
            bucket["value"].append(val)
            bucket["reply"].append(rep)
            bucket["policy_mask"].append(pm)
            bucket["value_mask"].append(vm)
            bucket["reply_mask"].append(rm)
            bucket["turn"].append(turn)
            bucket["battle_idx"].append(b_idx)
            bucket["archetype_id"].append(arch_id)
            bucket["battles"].add(b_idx)
            bucket["battle_counts"][b_idx] = bucket["battle_counts"].get(b_idx, 0) + 1

    overlap = splits["train"]["battles"] & splits["val"]["battles"]
    if overlap:
        raise ValueError(f"train/val battle leakage detected: {sorted(overlap)[:5]}")

    arrays = {}
    for split, b in splits.items():
        if not b["entities"]:
            raise ValueError(f"empty split: {split}")
        arrays[f"{split}_entities"] = np.stack(b["entities"], axis=0).astype(np.float32)
        arrays[f"{split}_global"] = np.stack(b["global_state"], axis=0).astype(np.float32)
        arrays[f"{split}_actions"] = np.stack(b["actions"], axis=0).astype(np.float32)
        arrays[f"{split}_mask"] = np.stack(b["mask"], axis=0).astype(np.float32)
        arrays[f"{split}_policy"] = np.stack(b["policy"], axis=0).astype(np.float32)
        arrays[f"{split}_value"] = np.asarray(b["value"], dtype=np.float32)
        arrays[f"{split}_reply"] = np.stack(b["reply"], axis=0).astype(np.float32)
        arrays[f"{split}_policy_mask"] = np.asarray(b["policy_mask"], dtype=np.float32)
        arrays[f"{split}_value_mask"] = np.asarray(b["value_mask"], dtype=np.float32)
        arrays[f"{split}_reply_mask"] = np.asarray(b["reply_mask"], dtype=np.float32)
        arrays[f"{split}_turn"] = np.asarray(b["turn"], dtype=np.int32)
        arrays[f"{split}_battle_idx"] = np.asarray(b["battle_idx"], dtype=np.int32)
        arrays[f"{split}_archetype_id"] = np.asarray(b["archetype_id"], dtype=np.int32)
        # Inverse battle-length weights normalized to mean 1.0 over the split.
        raw_w = np.asarray([1.0 / max(1, b["battle_counts"][bi]) for bi in b["battle_idx"]], dtype=np.float32)
        raw_w = raw_w * (len(raw_w) / max(1e-9, float(raw_w.sum())))
        arrays[f"{split}_battle_weight"] = raw_w.astype(np.float32)

    out_npz = data_dir / "dataset.npz"
    np.savez_compressed(out_npz, **arrays)

    id_to_arch = [None] * len(archetype_to_id)
    for k, v in archetype_to_id.items():
        id_to_arch[v] = k

    pack_manifest = {
        "schemaVersion": "gen5-entity-v2",
        "maxActions": MAX_ACTIONS,
        "skippedOverMax": skipped_over_max,
        "trainRows": int(arrays["train_entities"].shape[0]),
        "valRows": int(arrays["val_entities"].shape[0]),
        "trainBattles": len(splits["train"]["battles"]),
        "valBattles": len(splits["val"]["battles"]),
        "archetypeNames": id_to_arch,
        "datasetSha256": file_sha256(out_npz),
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
    }
    (data_dir / "pack-manifest.json").write_text(json.dumps(pack_manifest, indent=2))
    print(json.dumps(pack_manifest, indent=2))


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
