"""Remote Colab T4 launcher for Gen6-A (4-shard representation ablation vs high-elo-v1 1.50643 CE)."""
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
pm = json.loads(Path("/content/pack-manifest.json").read_text())
ds_path = Path("/content/dataset.npz")
parts = sorted(Path("/content").glob("ds.part.*"))
if parts and not ds_path.exists():
    with ds_path.open("wb") as fout:
        for p in parts:
            fout.write(p.read_bytes())
            p.unlink()
actual_sha = sha256_file(ds_path)
if actual_sha != pm["datasetSha256"]:
    raise RuntimeError(f"dataset SHA mismatch: {actual_sha} != {pm['datasetSha256']}")
print(f"VERIFIED dataset={actual_sha[:12]} train={pm['trainRows']} val={pm['valRows']}", flush=True)

try:
    import onnx  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx"], check=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
cmd = [
    sys.executable, "-u", "/content/colab-train-gen6.py",
    "--data", "/content/dataset.npz",
    "--manifest", "/content/pack-manifest.json",
    "--out-dir", "/content/out_gen6a",
    "--name", "gen6a-entity-v1",
    "--epochs", "14",
    "--batch-size", "512",
    "--lr", "6e-4",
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
    raise RuntimeError(f"Gen6-A failed with exit code {rc}")

tar_path = Path("/content/gen6a_v1.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add("/content/out_gen6a", arcname="out_gen6a")
print(f"GEN6A_DONE wallSec={time.time() - t0:.1f} tarBytes={tar_path.stat().st_size}", flush=True)
