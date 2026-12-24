"""Stream latest HolidayOugi Gen 9 OU replay shards and extract unique >=1650 Elo games.

Usage:
  uv run --with pyarrow python3 scripts/fetch-high-elo-replays.py \
    --out-dir data/runs/high-elo-1650-replays \
    --min-rating 1650 \
    --parts 10,11,12,13
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/runs/high-elo-1650-replays")
    p.add_argument("--min-rating", type=int, default=1650)
    p.add_argument("--parts", default="10,11,12,13")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [int(x.strip()) for x in args.parts.split(",") if x.strip()]

    out_jsonl = out_dir / "replays.jsonl"
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    rating_buckets: Counter[str] = Counter()
    shard_meta = []
    kept = 0
    scanned = 0
    upload_times: list[int] = []
    t0 = time.time()

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for part in parts:
            url = BASE_URL.format(part=part)
            with tempfile.TemporaryDirectory() as tmp:
                pq_path = Path(tmp) / f"ou_part{part}.parquet"
                print(f"[part {part}] downloading {url} ...", flush=True)
                subprocess.run(["curl", "-sL", "--fail", url, "-o", str(pq_path)], check=True)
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
                        if fmt != "gen9ou" or not isinstance(rid, str) or not rid.startswith("gen9ou-"):
                            continue
                        if rat is None or rat < args.min_rating:
                            continue
                        if not isinstance(ut, (int, float)) or ut <= 0:
                            continue
                        if not isinstance(log, str) or "|rated|" not in log or "|win|" not in log or "|turn|" not in log:
                            continue
                        if "|tie|" in log or "|replace|" in log or "Zoroark" in log:
                            continue
                        if rid in seen_ids:
                            continue
                        norm_log = log.replace("\r\n", "\n")
                        h = hashlib.sha256(("gen9ou\n" + norm_log).encode("utf-8")).hexdigest()
                        if h in seen_hashes:
                            continue
                        seen_ids.add(rid)
                        seen_hashes.add(h)
                        fout.write(
                            json.dumps(
                                {
                                    "id": rid,
                                    "formatid": "gen9ou",
                                    "rating": int(rat),
                                    "uploadtime": int(ut),
                                    "log": norm_log,
                                }
                            )
                            + "\n"
                        )
                        kept += 1
                        part_kept += 1
                        upload_times.append(int(ut))
                        if rat >= 1900:
                            rating_buckets["1900+"] += 1
                        elif rat >= 1800:
                            rating_buckets["1800-1899"] += 1
                        elif rat >= 1700:
                            rating_buckets["1700-1799"] += 1
                        else:
                            rating_buckets["1650-1699"] += 1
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
                    f"[part {part}] scanned={part_scanned} kept={part_kept} total_kept={kept} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    upload_times.sort()
    val_cutoff_epoch = upload_times[int(len(upload_times) * 0.90)] if upload_times else 0
    manifest = {
        "minRating": args.min_rating,
        "parts": parts,
        "shards": shard_meta,
        "scannedRows": scanned,
        "keptUniqueBattles": kept,
        "ratingBuckets": dict(sorted(rating_buckets.items())),
        "minUploadtime": upload_times[0] if upload_times else 0,
        "maxUploadtime": upload_times[-1] if upload_times else 0,
        "valCutoffEpoch90Pct": val_cutoff_epoch,
        "replaysSha256": sha256_file(out_jsonl),
        "elapsedSec": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
