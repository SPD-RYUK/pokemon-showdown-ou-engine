"""Deterministic, memory-bounded Gen5 parser-QA replay sample.

Verifies the pinned parquet SHA-256 from a source manifest, streams the
parquet in batches (never materializing the full table), deduplicates on
disk in a temporary SQLite database, and exports a fixed-size sample of
unique rated Gen 9 OU games uploaded in August-September 2026.

Run e.g.:
  uv run --offline --no-project --with pyarrow --python 3.12 python \
    scripts/gen5-audit.py --parquet /tmp/ps-ou13.parquet \
    --manifest data/metagame/2026-09-10/manifest.json \
    --out-dir data/runs/gen5-qa --limit 10000 --batch-size 512
"""

import argparse
import hashlib
import json
import math
import resource
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

REQUIRED_COLUMNS = ["id", "log", "rating", "uploadtime", "formatid"]
WINDOW_START = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp())
WINDOW_END = int(datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp())
TIER_MARKER = "|tier|[Gen 9] OU"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def content_hash(log: str) -> str:
    # Mirrors hashReplay in src/data/replay-archive.ts.
    normalized = log.replace("\r\n", "\n")
    return hashlib.sha256(f"gen9ou\n{normalized}".encode()).hexdigest()


def selection_key(replay_id: str) -> str:
    return hashlib.sha256(replay_id.encode()).hexdigest()


def iso(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


def coverage(conn: sqlite3.Connection, table: str) -> dict:
    row = conn.execute(
        f"SELECT COUNT(*), MIN(uploadtime), MAX(uploadtime), COUNT(rating),"
        f" MIN(rating), MAX(rating) FROM {table}"
    ).fetchone()
    by_month = {
        month: count
        for month, count in conn.execute(
            f"SELECT strftime('%Y-%m', uploadtime, 'unixepoch'), COUNT(*) FROM {table}"
            " GROUP BY 1 ORDER BY 1"
        )
    }
    buckets = {"lt1500": 0, "1500-1599": 0, "1600-1699": 0, "1700-1799": 0, "ge1800": 0}
    for bucket, count in conn.execute(
        f"SELECT CASE WHEN rating < 1500 THEN 'lt1500'"
        f" WHEN rating < 1600 THEN '1500-1599'"
        f" WHEN rating < 1700 THEN '1600-1699'"
        f" WHEN rating < 1800 THEN '1700-1799' ELSE 'ge1800' END, COUNT(*)"
        f" FROM {table} GROUP BY 1"
    ):
        buckets[bucket] = count
    return {
        "count": row[0],
        "earliestUploadtime": iso(row[1]) if row[1] is not None else None,
        "latestUploadtime": iso(row[2]) if row[2] is not None else None,
        "uploadtimeByMonth": by_month,
        "rating": {"count": row[3], "min": row[4], "max": row[5], "buckets": buckets},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", type=Path, default=Path("/tmp/ps-ou13.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/metagame/2026-09-10/manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/runs/gen5-qa"))
    parser.add_argument("--limit", type=positive_int, default=10000)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    args = parser.parse_args(argv)

    # Verify the pinned hash before creating any output.
    try:
        source_manifest = json.loads(args.manifest.read_text())
        expected_sha256 = source_manifest["selection"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"cannot read selection.sha256 from source manifest {args.manifest}: {exc}")
    if not args.parquet.exists():
        parser.error(f"parquet not found: {args.parquet}")
    source_manifest_sha256 = sha256_file(args.manifest)
    actual_sha256 = sha256_file(args.parquet)
    if actual_sha256 != expected_sha256:
        print(
            f"error: parquet sha256 mismatch for {args.parquet}: "
            f"expected {expected_sha256} from {args.manifest}, got {actual_sha256}",
            file=sys.stderr,
        )
        return 1

    parquet_file = pq.ParquetFile(args.parquet)
    missing = [c for c in REQUIRED_COLUMNS if c not in parquet_file.schema_arrow.names]
    if missing:
        print(f"error: parquet missing required columns: {', '.join(missing)}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / ".gen5-audit.tmp.sqlite"
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    exclusions: Counter = Counter()
    try:
        conn.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=2000;
            CREATE TABLE candidates (
              id TEXT PRIMARY KEY,
              content_hash TEXT NOT NULL UNIQUE,
              selection_key TEXT NOT NULL,
              uploadtime INTEGER NOT NULL,
              rating REAL NOT NULL
            );
            CREATE INDEX candidates_selection_key ON candidates(selection_key, id);
            """
        )

        # Pass 1: stream, apply the funnel, dedup disk-backed.
        for batch in parquet_file.iter_batches(batch_size=args.batch_size, columns=REQUIRED_COLUMNS):
            with conn:
                for row in batch.to_pylist():
                    exclusions["totalRows"] += 1
                    log = row.get("log")
                    if row.get("formatid") != "gen9ou":
                        exclusions["excludedFormatid"] += 1
                    elif not isinstance(row.get("id"), str) or not row["id"].startswith("gen9ou-"):
                        exclusions["excludedIdPrefix"] += 1
                    elif not isinstance(row.get("uploadtime"), int) or not (
                        WINDOW_START <= row["uploadtime"] < WINDOW_END
                    ):
                        exclusions["excludedOutsideWindow"] += 1
                    elif (
                        not isinstance(row.get("rating"), (int, float))
                        or not math.isfinite(row["rating"])
                        or row["rating"] <= 0
                    ):
                        exclusions["excludedRating"] += 1
                    elif not isinstance(log, str) or not log:
                        exclusions["excludedMissingLog"] += 1
                    elif TIER_MARKER not in log or "|rated|" not in log:
                        exclusions["excludedLogMarkers"] += 1
                    elif "|win|" not in log or "|tie|" in log:
                        exclusions["excludedTieOrNoWinner"] += 1
                    elif "|turn|" not in log:
                        exclusions["excludedMissingTurn"] += 1
                    else:
                        digest = content_hash(log)
                        if conn.execute("SELECT 1 FROM candidates WHERE id = ?", (row["id"],)).fetchone():
                            exclusions["duplicateId"] += 1
                        elif conn.execute(
                            "SELECT 1 FROM candidates WHERE content_hash = ?", (digest,)
                        ).fetchone():
                            exclusions["duplicateContentHash"] += 1
                        else:
                            conn.execute(
                                "INSERT INTO candidates VALUES (?, ?, ?, ?, ?)",
                                (row["id"], digest, selection_key(row["id"]), row["uploadtime"], float(row["rating"])),
                            )

        eligible_unique = conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        if eligible_unique < args.limit:
            print(
                f"error: eligible unique count {eligible_unique} is below --limit {args.limit}",
                file=sys.stderr,
            )
            return 1

        conn.executescript(
            """
            CREATE TABLE selected (
              id TEXT PRIMARY KEY,
              selection_key TEXT NOT NULL,
              uploadtime INTEGER NOT NULL,
              rating REAL NOT NULL
            );
            CREATE TABLE payloads (
              id TEXT PRIMARY KEY,
              selection_key TEXT NOT NULL,
              line TEXT NOT NULL
            );
            CREATE INDEX payloads_selection_key ON payloads(selection_key, id);
            """
        )
        with conn:
            conn.execute(
                "INSERT INTO selected SELECT id, selection_key, uploadtime, rating FROM candidates"
                " ORDER BY selection_key ASC, id ASC LIMIT ?",
                (args.limit,),
            )

        # Pass 2: stream again, keep only selected rows (stored disk-backed).
        for batch in parquet_file.iter_batches(batch_size=args.batch_size, columns=REQUIRED_COLUMNS):
            with conn:
                for row in batch.to_pylist():
                    replay_id = row.get("id")
                    if not isinstance(replay_id, str):
                        continue
                    found = conn.execute(
                        "SELECT selection_key FROM selected WHERE id = ?", (replay_id,)
                    ).fetchone()
                    if found is None:
                        continue
                    line = json.dumps(
                        {
                            "id": replay_id,
                            "log": row.get("log"),
                            "rating": row.get("rating"),
                            "uploadtime": row.get("uploadtime"),
                            "formatid": row.get("formatid"),
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    conn.execute(
                        "INSERT OR IGNORE INTO payloads VALUES (?, ?, ?)",
                        (replay_id, found[0], line),
                    )

        selected_count = conn.execute("SELECT COUNT(*) FROM payloads").fetchone()[0]
        if selected_count != args.limit:
            print(
                f"error: selected payload count {selected_count} != --limit {args.limit}",
                file=sys.stderr,
            )
            return 1

        first_key, last_key = conn.execute(
            "SELECT MIN(selection_key), MAX(selection_key) FROM selected"
        ).fetchone()
        eligible_coverage = coverage(conn, "candidates")
        selected_coverage = coverage(conn, "selected")

        # Stream payloads out in selection order; hash while writing.
        tmp_jsonl = args.out_dir / ".replays.jsonl.tmp"
        jsonl_hasher = hashlib.sha256()
        ids_hasher = hashlib.sha256()
        jsonl_bytes = 0
        with tmp_jsonl.open("wb") as out:
            for replay_id, line in conn.execute(
                "SELECT id, line FROM payloads ORDER BY selection_key ASC, id ASC"
            ):
                encoded = (line + "\n").encode()
                out.write(encoded)
                jsonl_hasher.update(encoded)
                ids_hasher.update(replay_id.encode())
                ids_hasher.update(b"\n")
                jsonl_bytes += len(encoded)
        tmp_jsonl.replace(args.out_dir / "replays.jsonl")
    finally:
        conn.close()
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)

    exclusions["eligibleUnique"] = eligible_unique
    exclusions["unselectedEligible"] = eligible_unique - selected_count
    exclusions["selected"] = selected_count
    replays_sha256 = jsonl_hasher.hexdigest()

    manifest = {
        "schemaVersion": 1,
        "tool": "scripts/gen5-audit.py",
        "source": {
            "parquet": str(args.parquet),
            "sha256": actual_sha256,
            "bytes": args.parquet.stat().st_size,
            "numRows": parquet_file.metadata.num_rows,
            "numRowGroups": parquet_file.num_row_groups,
        },
        "sourceManifest": {
            "path": str(args.manifest),
            "sha256": source_manifest_sha256,
            "selectionSha256": expected_sha256,
        },
        "selection": {
            "limit": args.limit,
            "selectedCount": selected_count,
            "eligibleUniqueCount": eligible_unique,
            "batchSize": args.batch_size,
            "rule": "eligible unique rows ordered by sha256(id) ascending, then id ascending; first limit rows selected",
            "selectionKeyRange": {"first": first_key, "last": last_key},
        },
        "filters": {
            "formatid": "gen9ou",
            "idPrefix": "gen9ou-",
            "uploadtimeUtc": {
                "start": "2026-08-01T00:00:00Z",
                "endExclusive": "2026-10-01T00:00:00Z",
                "startEpoch": WINDOW_START,
                "endEpochExclusive": WINDOW_END,
            },
            "rating": "metadata rating is finite and > 0",
            "logMarkers": {
                "tier": TIER_MARKER,
                "rated": "|rated|",
                "win": "|win|",
                "tieExcluded": "|tie|",
                "turn": "|turn|",
            },
            "funnelOrder": [
                "excludedFormatid",
                "excludedIdPrefix",
                "excludedOutsideWindow",
                "excludedRating",
                "excludedMissingLog",
                "excludedLogMarkers",
                "excludedTieOrNoWinner",
                "excludedMissingTurn",
                "duplicateId",
                "duplicateContentHash",
            ],
            "dedup": {
                "diskBacked": "sqlite temporary database inside out-dir, deleted on completion",
                "byId": "first eligible row in parquet order per id",
                "byContentHash": "first eligible row per sha256('gen9ou\\n' + log with CRLF normalized to LF), matching hashReplay in src/data/replay-archive.ts",
            },
        },
        "exclusions": {key: exclusions.get(key, 0) for key in manifest_exclusion_keys(exclusions)},
        "coverage": {"eligible": eligible_coverage, "selected": selected_coverage},
        "hashes": {
            "sourceParquetSha256": actual_sha256,
            "sourceManifestSha256": source_manifest_sha256,
            "replaysJsonlSha256": replays_sha256,
            "selectedIdsSha256": ids_hasher.hexdigest(),
        },
        "outputs": {
            "replaysJsonl": {
                "path": "replays.jsonl",
                "bytes": jsonl_bytes,
                "lines": selected_count,
                "sha256": replays_sha256,
            },
            "manifest": {"path": "manifest.json"},
        },
    }

    tmp_manifest = args.out_dir / ".manifest.json.tmp"
    with tmp_manifest.open("w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    tmp_manifest.replace(args.out_dir / "manifest.json")

    print(
        json.dumps(
            {
                "selectedCount": selected_count,
                "eligibleUniqueCount": eligible_unique,
                "replaysJsonlSha256": replays_sha256,
                "peakRssBytes": peak_rss_bytes(),
                "outDir": str(args.out_dir),
            },
            separators=(",", ":"),
        )
    )
    return 0


def manifest_exclusion_keys(exclusions: Counter) -> list[str]:
    ordered = [
        "totalRows",
        "excludedFormatid",
        "excludedIdPrefix",
        "excludedOutsideWindow",
        "excludedRating",
        "excludedMissingLog",
        "excludedLogMarkers",
        "excludedTieOrNoWinner",
        "excludedMissingTurn",
        "duplicateId",
        "duplicateContentHash",
        "eligibleUnique",
        "unselectedEligible",
        "selected",
    ]
    return ordered + sorted(set(exclusions) - set(ordered))


if __name__ == "__main__":
    sys.exit(main())
