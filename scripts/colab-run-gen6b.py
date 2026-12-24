"""Remote Colab T4 launcher for Gen6-B (13 shards, uncapped, move/switch/team)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


t0 = time.time()
chunks_dir = Path("/content/gen6b_chunks")
tar_in = Path("/content/gen6b_chunks.tar")
parts = sorted(Path("/content").glob("gb.part.*"))
if parts and not chunks_dir.exists():
    with tar_in.open("wb") as fout:
        for p in parts:
            fout.write(p.read_bytes())
            p.unlink()
    expected = Path("/content/chunks-tar.sha256").read_text().strip().split()[0]
    actual = sha256_file(tar_in)
    if actual != expected:
        raise RuntimeError(f"chunks tar SHA mismatch: {actual} != {expected}")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_in, "r:") as tf:
        tf.extractall(chunks_dir)
    tar_in.unlink()

found = sorted(chunks_dir.rglob("chunk-*.npz"))
actual_chunks_dir = found[0].parent
print(f"VERIFIED {len(found)} chunks in {actual_chunks_dir}", flush=True)

try:
    import onnx  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx"], check=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
cmd = [
    sys.executable, "-u", "/content/colab-train-gen6b.py",
    "--chunks-dir", str(actual_chunks_dir),
    "--manifest", "/content/extract-manifest.json",
    "--out-dir", "/content/out_gen6b",
    "--name", "gen6b-entity-v1",
    "--passes", "1",
    "--chunks-per-group", "2",
    "--max-eval-rows", "60000",
    "--batch-size", "512",
    "--lr", "6e-4",
    "--val-weight", "0.30",
    "--val-smooth", "0.02",
    "--d-model", "256",
    "--nhead", "8",
    "--num-layers", "4",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Gen6-B failed with exit code {rc}")

tar_path = Path("/content/gen6b_v1.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add("/content/out_gen6b", arcname="out_gen6b")
print(f"GEN6B_DONE wallSec={time.time() - t0:.1f} tarBytes={tar_path.stat().st_size}", flush=True)
