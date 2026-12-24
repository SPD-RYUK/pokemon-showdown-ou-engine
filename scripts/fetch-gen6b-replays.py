"""Stream all 13 HolidayOugi Gen 9 OU shards for Gen6-B (>=1600 Elo, UTC split).

Improvements over `fetch-high-elo-replays.py`:
  - Streams all 13 shards (`parts 1..13`), one temp parquet at a time.
  - Deduplicates by normalized-log SHA-256 AND battle ID, preserving the
    *earliest* known `uploadtime` and *lowest* known alias rating.
  - Computes numeric `gen9ou-<id>` monotonicity checks to quarantine
    late-uploaded old battles from contaminating the temporal val/test splits.
  - Exports exact `train` / `cal` (disjoint temporal ECE calibration) / `test`
    (most recent ~30 days untouched) cutoff epochs in `manifest.json`.

Usage:
  uv run --with pyarrow python3 scripts/fetch-gen6b-replays.py \
    --out-dir data/runs/gen6b-13shard-replays \
    --min-rating 1600 \
    --parts 1,2,3,4,5,6,7,8,9,10,11,12,13
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

BASE_URL = (
    "https://huggingface.co/datasets/HolidayOugi/pokemon-showdown-replays"
    "/resolve/main/%5BGen%209%5D%20OU_part{part}.parquet"
)
RID_NUM_RE = re.compile(r"^gen9ou-(\d+)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/runs/gen6b-13shard-replays")
    p.add_argument("--min-rating", type=int, default=1600)
    p.add_argument("--parts", default="1,2,3,4,5,6,7,8,9,10,11,12,13")
    p.add_argument("--test-days", type=int, default=30)
    p.add_argument("--cal-days", type=int, default=14)
    p.add_argument("--late-upload-days", type=int, default=14)
    return p.parse_args()


def rating_bucket(rat: int) -> str:
    if rat >= 1900:
        return "1900+"
    if rat >= 1800:
        return "1800-1899"
    if rat >= 1700:
        return "1700-1799"
    if rat >= 1650:
        return "1650-1699"
    return "1600-1649"


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [int(x.strip()) for x in args.parts.split(",") if x.strip()]

    raw_jsonl = out_dir / "replays-raw.jsonl"
    out_jsonl = out_dir / "replays.jsonl"
    quarantine_jsonl = out_dir / "quarantined.jsonl"

    # First pass: stream all shards, keep earliest uploadtime & lowest rating per unique hash/id.
    # Store compact metadata in RAM (id, num_id, uploadtime, rating) ~200k entries ≈ 30 MB.
    best_by_hash: dict[str, tuple[str, int, int, int]] = {}  # hash -> (rid, num_id, earliest_ut, min_rating)
    hash_by_id: dict[str, str] = {}
    shard_meta = []
    scanned = 0
    written_raw = 0
    duplicates_skipped = 0
    t0 = time.time()

    with raw_jsonl.open("w", encoding="utf-8") as fout:
        for part in parts:
            url = BASE_URL.format(part=part)
            with tempfile.TemporaryDirectory() as tmp:
                pq_path = Path(tmp) / f"ou_part{part}.parquet"
                print(f"[part {part}] downloading {url} ...", flush=True)
                subprocess.run(["curl", "-sL", "--fail", "--retry", "3", url, "-o", str(pq_path)], check=True)
                pq_sha = sha256_file(pq_path)
                pf = pq.ParquetFile(pq_path)
                part_kept = 0
                part_scanned = 0
                for batch in pf.iter_batches(batch_size=512, columns=["id", "formatid", "rating", "uploadtime", "log"]):
                    cols = batch.to_pydict()
                    n = len(cols["id"])
                    for i in range(n):
                        scanned += 1
                        part_scanned += 1
                        rid = cols["id"][i]
                        fmt = cols["formatid"][i]
                        rat = cols["rating"][i]
                        ut = cols["uploadtime"][i]
                        log = cols["log"][i]
                        if fmt != "gen9ou" or not isinstance(rid, str):
                            continue
                        m = RID_NUM_RE.match(rid)
                        if not m:
                            continue
                        if rat is None or rat < args.min_rating:
                            continue
                        if not isinstance(ut, (int, float)) or ut <= 0:
                            continue
                        if not isinstance(log, str) or "|rated|" not in log or "|win|" not in log or "|turn|" not in log:
                            continue
                        if "|tie|" in log or "|replace|" in log or "Zoroark" in log:
                            continue
                        norm_log = log.replace("\r\n", "\n")
                        h = hashlib.sha256(("gen9ou\n" + norm_log).encode("utf-8")).hexdigest()
                        num_id = int(m.group(1))
                        ut_i = int(ut)
                        rat_i = int(rat)

                        prev_h = hash_by_id.get(rid)
                        if prev_h is not None:
                            h = prev_h
                        prev = best_by_hash.get(h)
                        if prev is not None:
                            duplicates_skipped += 1
                            p_rid, p_nid, p_ut, p_rat = prev
                            best_by_hash[h] = (p_rid, min(p_nid, num_id), min(p_ut, ut_i), min(p_rat, rat_i))
                            continue

                        hash_by_id[rid] = h
                        best_by_hash[h] = (rid, num_id, ut_i, rat_i)
                        fout.write(
                            json.dumps(
                                {
                                    "id": rid,
                                    "numId": num_id,
                                    "hash": h,
                                    "formatid": "gen9ou",
                                    "rating": rat_i,
                                    "uploadtime": ut_i,
                                    "log": norm_log,
                                }
                            )
                            + "\n"
                        )
                        written_raw += 1
                        part_kept += 1
                shard_meta.append(
                    {
                        "part": part,
                        "url": url,
                        "sha256": pq_sha,
                        "scanned": part_scanned,
                        "kept": part_kept,
                    }
                )
                print(
                    f"[part {part}] scanned={part_scanned} kept={part_kept} total={written_raw} dups={duplicates_skipped} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Determine temporal splits using earliest-known uploadtime.
    all_uts = sorted(v[2] for v in best_by_hash.values())
    min_ut = all_uts[0] if all_uts else 0
    max_ut = all_uts[-1] if all_uts else 0
    test_cutoff = max_ut - args.test_days * 86400
    cal_cutoff = test_cutoff - args.cal_days * 86400

    # Quarantine late-uploaded old battles: estimate the numeric-ID floor at cal_cutoff
    # using the 5th percentile of num_id among battles uploaded in [cal_cutoff, cal_cutoff + 7d].
    cal_nids = sorted(v[1] for v in best_by_hash.values() if cal_cutoff <= v[2] < cal_cutoff + 7 * 86400)
    cal_nid_floor = cal_nids[int(len(cal_nids) * 0.05)] if cal_nids else 0
    test_nids = sorted(v[1] for v in best_by_hash.values() if test_cutoff <= v[2] < test_cutoff + 7 * 86400)
    test_nid_floor = test_nids[int(len(test_nids) * 0.05)] if test_nids else 0

    kept_final = 0
    quarantined = 0
    split_counts: Counter[str] = Counter()
    rating_buckets: Counter[str] = Counter()

    with raw_jsonl.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout, quarantine_jsonl.open("w", encoding="utf-8") as fq:
        for line in fin:
            rec = json.loads(line)
            h = rec["hash"]
            rid, num_id, earliest_ut, min_rat = best_by_hash[h]
            if min_rat < args.min_rating:
                continue
            is_late_cal = earliest_ut >= cal_cutoff and earliest_ut < test_cutoff and cal_nid_floor > 0 and num_id < cal_nid_floor
            is_late_test = earliest_ut >= test_cutoff and test_nid_floor > 0 and num_id < test_nid_floor
            if is_late_cal or is_late_test:
                quarantined += 1
                fq.write(json.dumps({"id": rid, "numId": num_id, "uploadtime": earliest_ut, "rating": min_rat, "reason": "late_upload_low_nid"}) + "\n")
                continue

            if earliest_ut >= test_cutoff:
                split = "test"
            elif earliest_ut >= cal_cutoff:
                split = "cal"
            else:
                split = "train"

            split_counts[split] += 1
            rating_buckets[rating_bucket(min_rat)] += 1
            kept_final += 1
            fout.write(
                json.dumps(
                    {
                        "id": rid,
                        "formatid": "gen9ou",
                        "rating": min_rat,
                        "uploadtime": earliest_ut,
                        "split": split,
                        "log": rec["log"],
                    }
                )
                + "\n"
            )

    raw_jsonl.unlink()

    manifest = {
        "minRating": args.min_rating,
        "parts": parts,
        "shards": shard_meta,
        "scannedRows": scanned,
        "duplicatesSkipped": duplicates_skipped,
        "quarantinedLateUploads": quarantined,
        "calNumIdFloor": cal_nid_floor,
        "testNumIdFloor": test_nid_floor,
        "keptUniqueBattles": kept_final,
        "splitCounts": dict(sorted(split_counts.items())),
        "ratingBuckets": dict(sorted(rating_buckets.items())),
        "minUploadtime": min_ut,
        "maxUploadtime": max_ut,
        "calCutoffEpoch": cal_cutoff,
        "testCutoffEpoch": test_cutoff,
        "replaysSha256": sha256_file(out_jsonl),
        "elapsedSec": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
