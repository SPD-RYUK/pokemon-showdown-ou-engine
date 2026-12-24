"""Reproduce the milestone-6 sample from the pinned public mirror. Requires pyarrow."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

URL = ("https://huggingface.co/datasets/HolidayOugi/pokemon-showdown-replays/resolve/"
       "b2646c6833265bb0829c2d619112d62be59c6dc1/%5BGen%209%5D%20OU_part13.parquet")
DIGEST = "aa5d95102485c627cd6e057a03d21f65f1b37dbbc090a927b931facdc07b9ed0"


def select(path, retrieved_at):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("unexpected public mirror snapshot")
    file = pq.ParquetFile(path)
    by_month = {"2026-09": [], "2026-10": []}
    for group in range(file.num_row_groups):
        rows = file.read_row_group(group, columns=["id", "uploadtime", "rating"]).to_pylist()
        for index, row in enumerate(rows):
            month = datetime.fromtimestamp(row["uploadtime"], timezone.utc).strftime("%Y-%m")
            if month in by_month and row["id"].startswith("gen9ou-"):
                key = hashlib.sha256(row["id"].encode()).hexdigest()
                by_month[month].append((key, group, index, row["rating"] or 0))

    locations = []
    for rows in by_month.values():
        rows.sort()
        locations.extend(rows[:64])
        locations.extend([row for row in rows[64:] if row[3] >= 1700][:32])
    replays = []
    last_group = None
    for _, group, index, _ in sorted(locations, key=lambda row: row[1:3]):
        if group != last_group:
            table = file.read_row_group(group)
            last_group = group
        replay = table.slice(index, 1).to_pylist()[0]
        replays.append({"id": replay["id"], "json": replay, "retrievedAt": retrieved_at,
                        "source": f"{URL}#row-group={group}&row={index}"})
    return {"usageMonth": "2026-08", "usageWeight": 1695, "cutoff": "2026-10-01", "minRating": 1700,
            "selection": {"url": URL, "sha256": DIGEST, "eligibleByMonth": {k: len(v) for k, v in by_month.items()},
                          "rule": "Per UTC month, first 64 ladder-prefix IDs by SHA-256, then up to 32 further rows rated >=1700 by the same ordering."},
            "replays": replays}


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:3])
    stamp = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()
    with output.open("x") as stream:
        json.dump(select(source, stamp), stream, allow_nan=False)
