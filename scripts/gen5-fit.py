# Kaggle-only cell. gen5-gpu.py prepends the frozen config.
import torch
import numpy as np
import hashlib, json, time, copy
from pathlib import Path
from torch import nn

if not torch.cuda.is_available():
    raise RuntimeError("Select a private Kaggle GPU before training")
paths = list(Path("/kaggle/input").rglob("gen5public.npz"))
assert len(paths) == 1
with paths[0].open("rb") as f:
    sha = hashlib.sha256()
    for chunk in iter(lambda: f.read(1<<20), b""):
        sha.update(chunk)
assert sha.hexdigest() == config["data"]
torch.manual_seed(config["seed"])
torch.backends.cuda.matmul.allow_tf32 = False
device = "cuda"
width = config["width"]
with np.load(paths[0], allow_pickle=False) as data:
    def load(name):
        a = np.concatenate([data[k] for k in sorted(data.files) if k.startswith(name)])
        assert a.shape == (config["sizes"][name],width+4) and np.isfinite(a).all()
        return torch.from_numpy(a).to(device)
    train, tune = load("fit"), load("tune")

net = nn.Sequential(nn.Linear(width,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3)).cuda()
optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
loss = nn.BCEWithLogitsLoss(reduction="none")
curve = []
best = float("inf")
started = time.time()
for epoch in range(20):
    net.train()
    for idx in torch.randperm(len(train),device=device).split(8192):
        b = train[idx]
        logits = net(b[:,:width])
        objective = (loss(logits,b[:,width:width+3])*b[:,-1:]).sum()/b[:,-1].sum()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    net.eval()
    with torch.no_grad():
        val = loss(net(tune[:,:width]),tune[:,width:width+3])
        scores = ((val*tune[:,-1:]).sum(0)/tune[:,-1].sum()).tolist()
    curve.append(scores)
    print(epoch,scores)
    if sum(scores) < best - 1e-5:
        best = sum(scores)
        snapshot = copy.deepcopy(net.state_dict())
        selected = epoch
    if epoch-selected >= 4:
        break
net.load_state_dict(snapshot)
net.eval()
with torch.no_grad():
    x = tune[:64,:width].contiguous()
    y = torch.sigmoid(net(x))
    layers = [dict(w=l.weight.tolist(),b=l.bias.tolist()) for l in net if isinstance(l,nn.Linear)]
    model = dict(config=config, layers=layers, parity=dict(x=x.tolist(),y=y.tolist()), selected=selected,
                 curve=curve, gpu=torch.cuda.get_device_name(0), torchVersion=str(torch.__version__),
                 precision="float32", optimizer="AdamW", rowsPerSec=len(train)*len(curve)/(time.time()-started))
dest=Path("/kaggle/working/gen5reply.json")
dest.write_text(json.dumps(model,allow_nan=False,separators=(",",":")))
print(dest,hashlib.sha256(dest.read_bytes()).hexdigest())
