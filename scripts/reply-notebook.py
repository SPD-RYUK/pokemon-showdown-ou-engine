"""Package sanitized numeric training rows into a self-contained Kaggle notebook."""
import base64
import hashlib
import json
import math
from pathlib import Path
import sys
import zlib

directory = Path(sys.argv[1])
if sys.argv[2:] not in ([], ["--value"]):
    raise ValueError("Expected optional --value")
task = "value" if sys.argv[2:] else "reply"
raw = (directory / "train.jsonl").read_bytes()
rows = [json.loads(line) for line in raw.splitlines()]
width = len(rows[0]["x"])
if not width or any(len(r["x"]) != width or not all(map(math.isfinite, r["x"])) for r in rows):
    raise ValueError("Invalid feature vector")
labels = {r["y"] for r in rows}
if task == "value" and not {0, 1} <= labels <= {0, 0.5, 1}:
    raise ValueError("Expected win, loss and optional draw labels")
if task == "reply" and labels != {0, 1}:
    raise ValueError("Expected both move and switch examples")
data = json.dumps([[r["x"], r["y"]] for r in rows]).encode()
payload = base64.b64encode(zlib.compress(data, 9)).decode()
source = f"""import base64, zlib, json, numpy as np, xgboost as xgb
from pathlib import Path
digest = '{hashlib.sha256(raw).hexdigest()}'
payload = '{payload}'
""" + f"""
rows = json.loads(zlib.decompress(base64.b64decode(payload)))
X = np.asarray([x for x,y in rows], dtype=np.float32)
y = np.asarray([y for x,y in rows])
params = dict(objective='binary:logistic', base_score=0.5, tree_method='hist',
              device='cuda', seed=42, max_depth=3, min_child_weight=8, eta=0.08)
booster = xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=40)
device = json.loads(booster.save_config())['learner']['generic_param']['device']
assert device.startswith('cuda'), device
model = dict(version='{task}-v1', trainSha256=digest, nFeatures=X.shape[1],
             trees=[json.loads(t) for t in booster.get_dump(dump_format='json')],
             params=params, device=device, xgboost=xgb.__version__,
             parity=booster.predict(xgb.DMatrix(X[:64])).tolist())
output = json.dumps(model, separators=(',',':')).encode()
Path('/kaggle/working/{task}.json').write_bytes(output)
print('FITTED', device, X.shape, digest)
print('MODEL64',base64.b64encode(zlib.compress(output)).decode())
"""
cell = dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=source.splitlines(True))
notebook = dict(nbformat=4, nbformat_minor=4, metadata={}, cells=[cell])
(directory / f"{task}.ipynb").write_text(json.dumps(notebook))
