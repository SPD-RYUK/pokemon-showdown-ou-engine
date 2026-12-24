"""Pack only numeric public prefixes and training labels. No local fitting."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

SETUP = set("calmmind swordsdance nastyplot dragondance quiverdance bulkup coil shellsmash workup tailglow victorydance bellydrum irondefense agility tidyup growth shiftgear".split())

def numeric(row, width, count):
    x = row["x"]
    if len(x) != width or not all(map(math.isfinite, x)) or bool(row["move"]) == bool(row["switchTo"]):
        raise ValueError("invalid features or label")
    return x + [int(bool(row["switchTo"])), int(row["move"] in SETUP), int(row["tera"]), 1/count]

def split(partition, game):
    if partition == "dev":
        return None
    if partition != "train":
        raise ValueError("unknown partition")
    return "fit" if game % 10 else "tune"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def pack(source, output):
    import numpy as np
    import io
    import zipfile
    meta = json.loads((source / "manifest.json").read_text())
    data = source / "games.jsonl.gz"
    if meta["version"] != "public-reply-v2" or digest(data) != meta["sha256"]:
        raise ValueError("unexpected source")
    output.mkdir()
    width = len(meta["features"])
    target = output / "gen5public.npz"
    buffers = {"fit": [],"tune": []}
    sizes = {k:0 for k in buffers}
    chunks = {k:0 for k in buffers}
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as out:
        def flush(name):
            if not buffers[name]:
                return
            buf = io.BytesIO()
            np.save(buf,np.array(buffers[name],dtype=np.float32),allow_pickle=False)
            out.writestr(f"{name}{chunks[name]:04}.npy",buf.getvalue())
            sizes[name] += len(buffers[name])
            chunks[name] += 1
            buffers[name].clear()
        game = 0
        with gzip.open(data,"rt") as f:
            for line in f:
                g = json.loads(line)
                part = split(g["split"],game)
                if part is None:
                    continue
                game += 1
                rows = g["rows"]
                buffers[part].extend(numeric(r,width,len(rows)) for r in rows)
                if len(buffers[part]) >= 16384:
                    flush(part)
        for name in buffers:
            flush(name)
    if sum(sizes.values()) != meta["stats"]["train"]["rows"]:
        raise ValueError("row disagreement")
    config = dict(version="gen5-reply-mlp-v1", seed=710642, width=width, data=digest(target),
                  features=meta["features"], source=meta["sha256"], sizes=sizes, setup=sorted(SETUP))
    (output / "config.json").write_text(json.dumps(config,indent=2))
    code = "config = "+repr(config)+"\n"+Path("scripts/gen5-fit.py").read_text()
    compile(code,"gen5-fit","exec")
    nb = dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python")),
              cells=[dict(cell_type="code",execution_count=None,metadata={},outputs=[],source=code.splitlines(True))])
    (output / "gen5.ipynb").write_text(json.dumps(nb))
    print(sizes,config["data"])

if __name__=="__main__":
    pack(Path(sys.argv[1]),Path(sys.argv[2]))
