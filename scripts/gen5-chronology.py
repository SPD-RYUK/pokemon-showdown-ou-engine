"""Audit a development selection against every alias in its pinned parquet shard."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import runpy
import sqlite3
import sys
import tempfile

START = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp())
END = int(datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp())


def screen(log, uploaded, earliest, conflict):
    if conflict or not earliest or not START <= uploaded < END:
        return "conflict"
    if earliest < START:
        return "earlierAlias"
    match = re.search(r"^\|t:\|(\d+)\r?$", log, re.M)
    if not match:
        return "missingClock"
    played = int(match[1])
    if played < START:
        return "backfill"
    if played > earliest:
        return "invalidClock"
    return "accepted"


def audit(directory, shard):
    import pyarrow.parquet as pq
    helpers = runpy.run_path("scripts/gen5-audit.py")
    digest = helpers["sha256_file"]
    key = helpers["content_hash"]
    manifest = json.loads((directory / "manifest.json").read_text())
    pinned = json.loads(Path("data/metagame/2026-09-10/manifest.json").read_text())["selection"]["sha256"]
    selection = directory / "replays.jsonl"
    if digest(shard) != pinned or pinned != manifest["source"]["sha256"]:
        raise ValueError("source checksum mismatch")
    if digest(selection) != manifest["outputs"]["replaysJsonl"]["sha256"]:
        raise ValueError("selection checksum mismatch")
    with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(tmp+"/aliases.db") as db:
        db.execute("CREATE TABLE aliases (id TEXT, hash TEXT, stamp INTEGER, rating REAL)")
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, use_threads=False,
                columns=helpers["REQUIRED_COLUMNS"]):
            db.executemany("INSERT INTO aliases VALUES (?,?,?,?)", (
                (r["id"], key(r["log"]), r["uploadtime"], r["rating"])
                for r in batch.to_pylist() if r["formatid"] == "gen9ou" and r["log"]))
        db.execute("CREATE INDEX by_id ON aliases(id)")
        db.execute("CREATE INDEX by_hash ON aliases(hash)")
        stats = Counter()
        approved = hashlib.sha256()
        multiple = lower = 0
        with selection.open() as lines:
            for line in lines:
                row = json.loads(line)
                h = key(row["log"])
                stamp = row["uploadtime"]
                found, conflicts = db.execute("""SELECT SUM(hash=? AND stamp=? AND rating=?),
                    SUM(hash!=?) FROM aliases WHERE id=?""",
                    (h, stamp, row["rating"], h, row["id"])).fetchone()
                count, first, rated, lowest = db.execute("""SELECT count(*),min(stamp),
                    count(rating),min(rating) FROM aliases WHERE hash=?""",(h,)).fetchone()
                multiple += int(count > 1)
                lower += int(lowest is not None and lowest < row["rating"])
                reason = screen(row["log"], stamp, first, not found or conflicts or
                                rated != count or lowest <= 0)
                stats[reason] += 1
                if reason == "accepted":
                    approved.update((h+"\n").encode())
        if sum(stats.values()) != manifest["selection"]["selectedCount"]:
            raise ValueError("incomplete selection")
        report = dict(shard=pinned, selection=manifest["outputs"]["replaysJsonl"]["sha256"],
                      multipleAliases=multiple, lowerAliasRatings=lower, counts=dict(stats),
                      acceptedHashesSha256=approved.hexdigest())
        with (directory / "chronology.json").open("x") as out:
            print(json.dumps(report, indent=2), file=out)
        print(stats, multiple, lower)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
