#!/usr/bin/env python3
"""Reassign clean count-based earliest-upload temporal splits for Gen6-B.

HolidayOugi shards have sparse far-future timestamps that leave only ~1k battles
inside `max_ut - 30d`. Using exact count-based cutoffs on earliest `uploadtime`
gives rock-solid statistical power:
  - `test`: newest `--test-battles` (default 12,000) untouched battles
  - `cal`:  preceding `--cal-battles` (default 12,000) disjoint calibration battles
  - `train`: all earlier battles (~263,285)
Late-uploaded old `gen9ou-<numId>` battles (below the 5th-percentile numeric ID
floor at each cutoff) remain quarantined.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

RID_NUM_RE = re.compile(r"^gen9ou-(\d+)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="data/runs/gen6b-13shard-replays")
    p.add_argument("--cal-battles", type=int, default=12000)
    p.add_argument("--test-battles", type=int, default=12000)
    args = p.parse_args()

    d = Path(args.dir)
    src = d / "replays.jsonl"
    dst = d / "replays-resplit.jsonl"
    manifest_path = d / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    # Pass 1: collect (uploadtime, num_id)
    meta: list[tuple[int, int]] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            m = RID_NUM_RE.match(rec["id"])
            nid = int(m.group(1)) if m else 0
            meta.append((int(rec["uploadtime"]), nid))

    uts = sorted(x[0] for x in meta)
    n = len(uts)
    test_cutoff = uts[n - args.test_battles]
    cal_cutoff = uts[n - args.test_battles - args.cal_battles]

    cal_nids = sorted(nid for ut, nid in meta if cal_cutoff <= ut < test_cutoff and nid > 0)
    test_nids = sorted(nid for ut, nid in meta if ut >= test_cutoff and nid > 0)
    cal_nid_floor = cal_nids[int(len(cal_nids) * 0.01)] if cal_nids else 0
    test_nid_floor = test_nids[int(len(test_nids) * 0.01)] if test_nids else 0

    split_counts: Counter[str] = Counter()
    quarantined = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            ut = int(rec["uploadtime"])
            m = RID_NUM_RE.match(rec["id"])
            nid = int(m.group(1)) if m else 0
            if ut >= test_cutoff and test_nid_floor > 0 and nid < test_nid_floor:
                quarantined += 1
                continue
            if cal_cutoff <= ut < test_cutoff and cal_nid_floor > 0 and nid < cal_nid_floor:
                quarantined += 1
                continue
            if ut >= test_cutoff:
                rec["split"] = "test"
            elif ut >= cal_cutoff:
                rec["split"] = "cal"
            else:
                rec["split"] = "train"
            split_counts[rec["split"]] += 1
            fout.write(json.dumps(rec) + "\n")

    dst.replace(src)
    manifest["splitCounts"] = dict(sorted(split_counts.items()))
    manifest["calCutoffEpoch"] = cal_cutoff
    manifest["testCutoffEpoch"] = test_cutoff
    manifest["calNumIdFloor"] = cal_nid_floor
    manifest["testNumIdFloor"] = test_nid_floor
    manifest["quarantinedLateUploadsResplit"] = quarantined
    manifest["replaysSha256"] = sha256_file(src)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "splitCounts": manifest["splitCounts"],
        "calCutoffEpoch": cal_cutoff,
        "testCutoffEpoch": test_cutoff,
        "quarantined": quarantined,
        "replaysSha256": manifest["replaysSha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
