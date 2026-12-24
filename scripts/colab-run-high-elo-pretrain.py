"""Run High-Elo (>=1700 Elo, 29,755 battles, 668k decisions) Gen5EntityNet pretraining on Colab T4."""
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
expected_sha = pm["datasetSha256"]
ds_path = Path("/content/dataset.npz")
parts = sorted(Path("/content").glob("ds.part.*"))
if parts and not ds_path.exists():
    with ds_path.open("wb") as fout:
        for p in parts:
            fout.write(p.read_bytes())
            p.unlink()
ds_sha = sha256_file(ds_path)
if ds_sha != expected_sha:
    raise RuntimeError(f"dataset.npz SHA mismatch: {ds_sha} != {expected_sha}")
print(
    f"VERIFIED_INPUT dataset={ds_sha[:12]} trainRows={pm['trainRows']} valRows={pm['valRows']} "
    f"trainBattles={pm['trainBattles']} valBattles={pm['valBattles']}",
    flush=True,
)

try:
    import onnx  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx"], check=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"

print("RUNNING warm-start regression tests", flush=True)
subprocess.run([sys.executable, "-u", "/content/test_warm_start.py"], check=True, env=env)

cmd = [
    sys.executable, "-u", "/content/colab-train-gen5.py",
    "--dataset", "/content/dataset.npz",
    "--pack-manifest", "/content/pack-manifest.json",
    "--out-dir", "/content/out_high_elo_v1",
    "--mode", "search",
    "--d-model", "256",
    "--nhead", "8",
    "--num-layers", "4",
    "--dropout", "0.1",
    "--epochs", "20",
    "--patience", "4",
    "--batch-size", "512",
    "--lr", "5e-4",
    "--weight-decay", "1e-2",
    "--value-weight", "0.5",
    "--reply-weight", "0.25",
    "--seed", "900100",
    "--onnx-name", "gen5-entity-high-elo-v1.onnx",
]

print("STARTING gen5-entity-high-elo-v1 (d_model=256, nhead=8, layers=4)", flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Training failed with exit code {rc}")

tar_path = Path("/content/high_elo_v1.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add("/content/out_high_elo_v1", arcname="out_high_elo_v1")

print(f"HIGH_ELO_V1_DONE wallSec={time.time() - t0:.2f} tarBytes={tar_path.stat().st_size}", flush=True)
