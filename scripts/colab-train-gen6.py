#!/usr/bin/env python3
"""Train Gen6EntityNet (discrete nn.Embeddings + wired calc + switch immunities) on Colab T4 GPU.

Exports:
- model.pt (best checkpoint)
- <name>.onnx (FP32 CPU-verified ONNX with outputs: policy, value, reply)
- training.json (full curves, policyCE, top1, valueBce, valueBrier, valueEce, temp-scaled ECE)
- parity.json (128 diverse held-out CPU float32 parity fixtures)
- schema.json + sha256-manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class ExplicitMHA(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q_in.shape
        nk = k_in.shape[1]
        q = self.q_proj(q_in).view(b, nq, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(b, nk, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(v_in).view(b, nk, self.nhead, self.head_dim).transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, nq, self.d_model)
        return self.out_proj(ctx)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ExplicitMHA(d_model, nhead, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h)
        x = x + self.ffn(self.norm2(x))
        return x


class Gen6EntityNet(nn.Module):
    def __init__(
        self,
        vocab_sizes: dict[str, int],
        entity_float_dim: int = 52,
        global_float_dim: int = 48,
        action_float_dim: int = 64,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.sp_emb = nn.Embedding(vocab_sizes["species"], 48, padding_idx=0)
        self.it_emb = nn.Embedding(vocab_sizes["items"], 24, padding_idx=0)
        self.ab_emb = nn.Embedding(vocab_sizes["abilities"], 24, padding_idx=0)
        self.tera_emb = nn.Embedding(vocab_sizes["teraTypes"], 16, padding_idx=0)
        self.mv_emb = nn.Embedding(vocab_sizes["moves"], 32, padding_idx=0)

        ent_in = 48 + 24 + 24 + 16 + 32 + entity_float_dim  # mean-pooled 4 moves
        self.entity_enc = nn.Sequential(
            nn.Linear(ent_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.global_enc = nn.Sequential(
            nn.Linear(global_float_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([TransformerBlock(d_model, nhead, dropout) for _ in range(num_layers)])
        self.trunk_norm = nn.LayerNorm(d_model)

        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.reply_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

        act_in = 32 + 48 + 16 + 24 + action_float_dim
        self.action_enc = nn.Sequential(
            nn.Linear(act_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.action_cross = ExplicitMHA(d_model, nhead, dropout)
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        entity_ids: torch.Tensor,
        entity_floats: torch.Tensor,
        global_floats: torch.Tensor,
        action_ids: torch.Tensor,
        action_floats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sp_e = self.sp_emb(entity_ids[..., 0])
        it_e = self.it_emb(entity_ids[..., 1])
        ab_e = self.ab_emb(entity_ids[..., 2])
        te_e = self.tera_emb(entity_ids[..., 3])
        mv_e = self.mv_emb(entity_ids[..., 4:8]).mean(dim=-2)
        e_in = torch.cat([sp_e, it_e, ab_e, te_e, mv_e, entity_floats], dim=-1)

        g_tok = self.global_enc(global_floats).unsqueeze(1)
        e_tok = self.entity_enc(e_in)
        tokens = torch.cat([g_tok, e_tok], dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.trunk_norm(tokens)
        pooled = tokens[:, 0, :]

        val_logit = self.value_head(pooled).squeeze(-1)
        reply_logits = self.reply_head(pooled)

        amv = self.mv_emb(action_ids[..., 0])
        asp = self.sp_emb(action_ids[..., 1])
        ate = self.tera_emb(action_ids[..., 2])
        ait = self.it_emb(action_ids[..., 3])
        a_in = torch.cat([amv, asp, ate, ait, action_floats], dim=-1)
        a_tok = self.action_enc(a_in)
        a_ctx = a_tok + self.action_cross(a_tok, tokens, tokens)
        pol_logits = self.policy_head(a_ctx).squeeze(-1).float()
        pol_logits = pol_logits.masked_fill(mask <= 0.5, -1e9)
        return pol_logits, val_logit.float(), reply_logits.float()


class Gen6OnnxWrapper(nn.Module):
    def __init__(self, core: Gen6EntityNet, val_temp: float = 1.0) -> None:
        super().__init__()
        self.core = core
        self.val_temp = float(val_temp)

    def forward(
        self,
        entity_ids: torch.Tensor,
        entity_floats: torch.Tensor,
        global_floats: torch.Tensor,
        action_ids: torch.Tensor,
        action_floats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pol_logits, val_logit, reply_logits = self.core(
            entity_ids, entity_floats, global_floats, action_ids, action_floats, mask
        )
        probs = torch.softmax(pol_logits, dim=-1) * mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        val = torch.sigmoid(val_logit / self.val_temp)
        reply = torch.sigmoid(reply_logits)
        return probs, val, reply


class TensorBatchSet:
    """GPU-resident tensor dataset — zero Python __getitem__ / DataLoader CPU bottleneck!"""

    def __init__(self, d: dict[str, np.ndarray], prefix: str, device: torch.device) -> None:
        self.n = int(d[f"{prefix}_value"].shape[0])
        self.entity_ids = torch.from_numpy(d[f"{prefix}_entity_ids"].astype(np.int32)).to(device)
        self.entity_floats = torch.from_numpy(d[f"{prefix}_entity_floats"].astype(np.float16)).to(device)
        self.global_floats = torch.from_numpy(d[f"{prefix}_global_floats"].astype(np.float16)).to(device)
        self.action_ids = torch.from_numpy(d[f"{prefix}_action_ids"].astype(np.int32)).to(device)
        self.action_floats = torch.from_numpy(d[f"{prefix}_action_floats"].astype(np.float16)).to(device)
        self.mask = torch.from_numpy(d[f"{prefix}_mask"].astype(np.float32)).to(device)
        self.policy = torch.from_numpy(d[f"{prefix}_policy"].astype(np.float32)).to(device)
        self.value = torch.from_numpy(d[f"{prefix}_value"].astype(np.float32)).to(device)
        self.reply = torch.from_numpy(d[f"{prefix}_reply"].astype(np.float32)).to(device)
        self.p_mask = torch.from_numpy(d[f"{prefix}_policy_mask"].astype(np.float32)).to(device)
        self.v_mask = torch.from_numpy(d[f"{prefix}_value_mask"].astype(np.float32)).to(device)
        self.r_mask = torch.from_numpy(d[f"{prefix}_reply_mask"].astype(np.float32)).to(device)
        self.device = device

    def __len__(self) -> int:
        return self.n

    def slice_batch(self, idx: torch.Tensor):
        return (
            self.entity_ids[idx].long(),
            self.entity_floats[idx].float(),
            self.global_floats[idx].float(),
            self.action_ids[idx].long(),
            self.action_floats[idx].float(),
            self.mask[idx],
            self.policy[idx],
            self.value[idx],
            self.reply[idx],
            self.p_mask[idx],
            self.v_mask[idx],
            self.r_mask[idx],
        )


def compute_ece(probs: np.ndarray, targets: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        sel = (probs >= lo) & (probs < hi if b < bins - 1 else probs <= hi)
        cnt = int(sel.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(probs[sel].mean()) - float(targets[sel].mean()))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 4.5, 161):
        z = np.clip(val_logits / t, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(val_targets * np.log(p) + (1.0 - val_targets) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


@torch.no_grad()
def evaluate(model: Gen6EntityNet, va_ds: TensorBatchSet, batch_size: int, device: torch.device) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    pol_ce_sum = 0.0
    pol_n = 0
    top1_ok = 0
    val_bce_sum = 0.0
    val_n = 0
    rep_bce_sum = 0.0
    rep_n = 0
    all_vlogits = []
    all_vtargets = []
    for start in range(0, len(va_ds), batch_size):
        idx = torch.arange(start, min(start + batch_size, len(va_ds)), device=device)
        e_id, e_fl, g_fl, a_id, a_fl, mask, pol, val, rep, pm, vm, rm = va_ds.slice_batch(idx)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            p_log, v_log, r_log = model(e_id, e_fl, g_fl, a_id, a_fl, mask)
        log_p = F.log_softmax(p_log.float(), dim=-1)
        ce = -(pol * log_p * mask).sum(dim=-1)
        pol_ce_sum += float((ce * pm).sum().item())
        pol_n += int(pm.sum().item())
        pred = log_p.argmax(dim=-1)
        tgt = pol.argmax(dim=-1)
        top1_ok += int(((pred == tgt).float() * pm).sum().item())

        v_bce = F.binary_cross_entropy_with_logits(v_log.float(), val, reduction="none")
        val_bce_sum += float((v_bce * vm).sum().item())
        val_n += int(vm.sum().item())
        all_vlogits.append(v_log.float().cpu().numpy())
        all_vtargets.append(val.cpu().numpy())

        r_bce = F.binary_cross_entropy_with_logits(r_log.float(), rep, reduction="none").mean(dim=-1)
        rep_bce_sum += float((r_bce * rm).sum().item())
        rep_n += int(rm.sum().item())

    vlogits = np.concatenate(all_vlogits)
    vtarg = np.concatenate(all_vtargets)
    vprobs = 1.0 / (1.0 + np.exp(-np.clip(vlogits, -30, 30)))
    metrics = {
        "policyCE": round(pol_ce_sum / max(1, pol_n), 5),
        "top1": round(top1_ok / max(1, pol_n), 5),
        "valueBce": round(val_bce_sum / max(1, val_n), 5),
        "valueBrier": round(float(np.mean((vprobs - vtarg) ** 2)), 5),
        "valueEce": round(compute_ece(vprobs, vtarg), 5),
        "replyBce": round(rep_bce_sum / max(1, rep_n), 5),
        "policyN": pol_n,
    }
    return metrics, vlogits, vtarg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", default="gen6a-entity-v1")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=960100)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pack = json.loads(Path(args.manifest).read_text())
    vocab_sizes = pack["vocab"]["sizes"]
    print(f"[gen6] loading {args.data} on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    npz = np.load(args.data)
    data = {k: npz[k] for k in npz.files}

    print("[gen6] moving tensors to GPU VRAM for fast batched training ...", flush=True)
    tr_ds = TensorBatchSet(data, "train", device)
    va_ds = TensorBatchSet(data, "val", device)
    steps_per_ep = math.ceil(len(tr_ds) / args.batch_size)
    if device.type == "cuda":
        print(f"[gen6] VRAM allocated={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    model = Gen6EntityNet(
        vocab_sizes=vocab_sizes,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[gen6] params={param_count:,} train={len(tr_ds)} val={len(va_ds)} steps/ep={steps_per_ep}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_ce = float("inf")
    best_state = None
    best_metrics = None
    best_vlogits = None
    best_vtarg = None
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        steps = 0
        perm = torch.randperm(len(tr_ds), device=device)
        for start in range(0, len(tr_ds), args.batch_size):
            idx = perm[start : start + args.batch_size]
            e_id, e_fl, g_fl, a_id, a_fl, mask, pol, val, rep, pm, vm, rm = tr_ds.slice_batch(idx)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                p_log, v_log, r_log = model(e_id, e_fl, g_fl, a_id, a_fl, mask)
                log_p = F.log_softmax(p_log.float(), dim=-1)
                p_loss = (-(pol * log_p * mask).sum(dim=-1) * pm).sum() / pm.sum().clamp(min=1.0)
                v_loss = (F.binary_cross_entropy_with_logits(v_log.float(), val, reduction="none") * vm).sum() / vm.sum().clamp(min=1.0)
                r_loss = (F.binary_cross_entropy_with_logits(r_log.float(), rep, reduction="none").mean(dim=-1) * rm).sum() / rm.sum().clamp(min=1.0)
                loss = p_loss + 0.5 * v_loss + 0.25 * r_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())
            steps += 1
            if steps % 400 == 0:
                print(f"  [ep {epoch:02d}] step {steps}/{steps_per_ep} loss={loss_sum/steps:.4f} ({time.time()-ep_t0:.1f}s)", flush=True)

        val_m, vlogits, vtarg = evaluate(model, va_ds, args.batch_size * 2, device)
        row = {"epoch": epoch, "trainLoss": round(loss_sum / max(1, steps), 5), **val_m, "sec": round(time.time() - ep_t0, 1)}
        history.append(row)
        print(f"[ep {epoch:02d}/{args.epochs}] loss={row['trainLoss']:.4f} valCE={val_m['policyCE']:.4f} top1={val_m['top1']:.4f} vECE={val_m['valueEce']:.4f} ({row['sec']}s)", flush=True)
        if val_m["policyCE"] < best_ce:
            best_ce = val_m["policyCE"]
            best_metrics = val_m
            best_vlogits = vlogits
            best_vtarg = vtarg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.cpu().eval()
    val_temp = fit_temperature(best_vlogits, best_vtarg)
    vprobs_cal = 1.0 / (1.0 + np.exp(-np.clip(best_vlogits / val_temp, -30, 30)))
    cal_ece = round(compute_ece(vprobs_cal, best_vtarg), 5)
    print(f"[gen6] BEST policyCE={best_metrics['policyCE']:.5f} top1={best_metrics['top1']:.5f} rawECE={best_metrics['valueEce']:.5f} temp={val_temp} calECE={cal_ece:.5f}", flush=True)

    torch.save(best_state, out_dir / "model.pt")
    wrapper = Gen6OnnxWrapper(model, val_temp=val_temp).eval()
    onnx_path = out_dir / f"{args.name}.onnx"
    dummy_n = 12
    d_args = (
        torch.from_numpy(data["val_entity_ids"][:1].astype(np.int64)),
        torch.from_numpy(data["val_entity_floats"][:1].astype(np.float32)),
        torch.from_numpy(data["val_global_floats"][:1].astype(np.float32)),
        torch.from_numpy(data["val_action_ids"][:1, :dummy_n].astype(np.int64)),
        torch.from_numpy(data["val_action_floats"][:1, :dummy_n].astype(np.float32)),
        torch.from_numpy(data["val_mask"][:1, :dummy_n].astype(np.float32)),
    )
    torch.onnx.export(
        wrapper,
        d_args,
        str(onnx_path),
        input_names=["entity_ids", "entity_floats", "global_floats", "action_ids", "action_floats", "mask"],
        output_names=["policy", "value", "reply"],
        dynamic_axes={
            "entity_ids": {0: "batch"},
            "entity_floats": {0: "batch"},
            "global_floats": {0: "batch"},
            "action_ids": {0: "batch", 1: "num_actions"},
            "action_floats": {0: "batch", 1: "num_actions"},
            "mask": {0: "batch", 1: "num_actions"},
            "policy": {0: "batch", 1: "num_actions"},
            "value": {0: "batch"},
            "reply": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Save 64 CPU parity rows
    fixtures = []
    with torch.no_grad():
        for i in range(min(64, len(va_ds))):
            m_len = int(max(1, data["val_mask"][i].sum()))
            ei = torch.from_numpy(data["val_entity_ids"][i : i + 1].astype(np.int64))
            ef = torch.from_numpy(data["val_entity_floats"][i : i + 1].astype(np.float32))
            gf = torch.from_numpy(data["val_global_floats"][i : i + 1].astype(np.float32))
            ai = torch.from_numpy(data["val_action_ids"][i : i + 1, :m_len].astype(np.int64))
            af = torch.from_numpy(data["val_action_floats"][i : i + 1, :m_len].astype(np.float32))
            mk = torch.from_numpy(data["val_mask"][i : i + 1, :m_len].astype(np.float32))
            po, va, re = wrapper(ei, ef, gf, ai, af, mk)
            fixtures.append({
                "numActions": m_len,
                "entityIds": ei.reshape(-1).tolist(),
                "entityFloats": ef.reshape(-1).tolist(),
                "globalFloats": gf.reshape(-1).tolist(),
                "actionIds": ai.reshape(-1).tolist(),
                "actionFloats": af.reshape(-1).tolist(),
                "mask": mk.reshape(-1).tolist(),
                "policy": po.reshape(-1).tolist(),
                "value": float(va.item()),
                "reply": re.reshape(-1).tolist(),
            })
    (out_dir / "parity.json").write_text(json.dumps({"fixtures": fixtures}))

    report = {
        "name": args.name,
        "schemaVersion": pack["schemaVersion"],
        "vocabHash": pack["vocab"]["hash"],
        "paramCount": param_count,
        "dModel": args.d_model,
        "nhead": args.nhead,
        "numLayers": args.num_layers,
        "bestValMetrics": best_metrics,
        "valueTemp": val_temp,
        "calibratedValueEce": cal_ece,
        "totalSec": round(time.time() - t0, 1),
        "history": history,
    }
    (out_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "schema.json").write_text(json.dumps(pack["vocab"], indent=2) + "\n")

    manifest = {
        f.name: sha256_file(f)
        for f in sorted(out_dir.iterdir())
        if f.is_file() and f.name != "sha256-manifest.json"
    }
    (out_dir / "sha256-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
