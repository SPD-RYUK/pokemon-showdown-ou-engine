#!/usr/bin/env python3
"""Chunk-streaming Gen6-B trainer for Colab T4 GPU (13 shards, uncapped, move/switch/team).

Lessons baked in from Gen6-A:
- FP32 logits before `masked_fill(-1e9)` (prevents FP16 AMP overflow).
- Chunk-streaming GPU-resident super-batches (zero Python __getitem__ bottleneck).
- Heartbeat every 250 steps (prevents Colab CLI websocket silence timeout).
- Stronger value-head regularization (dropout=0.20, v_loss weight=0.30, label smoothing=0.02)
  to prevent the ep 5+ value overfitting seen on 4-shard Gen6-A.
- Temperature calibration fit strictly on disjoint temporal `cal` split (`split_id==1`);
  final metrics reported on untouched temporal `test` split (`split_id==2`).
- Legacy `dynamo=False` ONNX export (zero `onnxscript` dependency) + 128 parity fixtures.
"""
from __future__ import annotations

import argparse
import gc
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
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h)
        x = x + self.ff(self.norm2(x))
        return x


class Gen6EntityNet(nn.Module):
    def __init__(
        self,
        vocab_sizes: dict[str, int],
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        entity_float_dim: int = 52,
        global_float_dim: int = 48,
        action_float_dim: int = 64,
        dropout: float = 0.1,
        val_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.sp_emb = nn.Embedding(vocab_sizes["species"], 32, padding_idx=0)
        self.it_emb = nn.Embedding(vocab_sizes["items"], 16, padding_idx=0)
        self.ab_emb = nn.Embedding(vocab_sizes["abilities"], 16, padding_idx=0)
        self.tera_emb = nn.Embedding(vocab_sizes["teraTypes"], 8, padding_idx=0)
        self.mv_emb = nn.Embedding(vocab_sizes["moves"], 24, padding_idx=0)

        ent_in_dim = 32 + 16 + 16 + 8 + 24 + entity_float_dim
        self.entity_enc = nn.Sequential(
            nn.Linear(ent_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.global_enc = nn.Sequential(
            nn.Linear(global_float_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([TransformerBlock(d_model, nhead, dropout) for _ in range(num_layers)])
        self.trunk_norm = nn.LayerNorm(d_model)

        act_in_dim = 24 + 32 + 8 + 16 + action_float_dim
        self.action_enc = nn.Sequential(
            nn.Linear(act_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.action_cross = ExplicitMHA(d_model, nhead, dropout)
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.value_head = nn.Sequential(
            nn.Dropout(val_dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(val_dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.reply_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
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

        val_logit = self.value_head(pooled).squeeze(-1).float()
        reply_logits = self.reply_head(pooled).float()

        amv = self.mv_emb(action_ids[..., 0])
        asp = self.sp_emb(action_ids[..., 1])
        ate = self.tera_emb(action_ids[..., 2])
        ait = self.it_emb(action_ids[..., 3])
        a_in = torch.cat([amv, asp, ate, ait, action_floats], dim=-1)
        a_tok = self.action_enc(a_in)
        a_ctx = a_tok + self.action_cross(a_tok, tokens, tokens)
        pol_logits = self.policy_head(a_ctx).squeeze(-1).float()
        pol_logits = pol_logits.masked_fill(mask <= 0.5, -1e9)
        return pol_logits, val_logit, reply_logits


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


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 4.5, 161):
        z = np.clip(logits / t, -30.0, 30.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def load_chunk_group(paths: list[Path], want_split: int, max_rows: int = 0) -> dict[str, np.ndarray] | None:
    keys = [
        "entity_ids", "entity_floats", "global_floats", "action_ids", "action_floats",
        "mask", "policy", "value", "reply", "policy_mask", "value_mask", "reply_mask",
        "turn", "rating",
    ]
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    total = 0
    for p in paths:
        with np.load(p) as z:
            sel = z["split_id"] == want_split
            if not np.any(sel):
                continue
            for k in keys:
                bufs[k].append(z[k][sel])
            total += int(sel.sum())
        if max_rows > 0 and total >= max_rows:
            break
    if total == 0:
        return None
    out = {k: np.concatenate(v, axis=0) for k, v in bufs.items()}
    if max_rows > 0 and total > max_rows:
        out = {k: v[:max_rows] for k, v in out.items()}
    return out


@torch.no_grad()
def eval_split(
    model: Gen6EntityNet,
    d: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    n = int(d["value"].shape[0])
    pol_ce_sum = 0.0
    pol_n = 0
    top1_ok = 0
    rep_bce_sum = 0.0
    rep_n = 0
    move_ok = move_n = sw_ok = sw_n = tm_ok = tm_n = 0
    all_vl = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ei = torch.from_numpy(d["entity_ids"][s:e].astype(np.int64)).to(device)
        ef = torch.from_numpy(d["entity_floats"][s:e].astype(np.float32)).to(device)
        gf = torch.from_numpy(d["global_floats"][s:e].astype(np.float32)).to(device)
        ai = torch.from_numpy(d["action_ids"][s:e].astype(np.int64)).to(device)
        af = torch.from_numpy(d["action_floats"][s:e].astype(np.float32)).to(device)
        mk = torch.from_numpy(d["mask"][s:e].astype(np.float32)).to(device)
        po = torch.from_numpy(d["policy"][s:e].astype(np.float32)).to(device)
        pm = torch.from_numpy(d["policy_mask"][s:e].astype(np.float32)).to(device)
        re_t = torch.from_numpy(d["reply"][s:e].astype(np.float32)).to(device)
        rm = torch.from_numpy(d["reply_mask"][s:e].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pl, vl, rl = model(ei, ef, gf, ai, af, mk)
        lp = F.log_softmax(pl.float(), dim=-1)
        ce = -(po * lp * mk).sum(dim=-1)
        pol_ce_sum += float((ce * pm).sum().item())
        pol_n += int(pm.sum().item())
        pred = lp.argmax(dim=-1)
        tgt = po.argmax(dim=-1)
        ok = (pred == tgt).cpu().numpy()
        tgt_np = tgt.cpu().numpy()
        pm_np = pm.cpu().numpy() > 0.5
        af_np = d["action_floats"][s:e]
        top1_ok += int((ok & pm_np).sum())
        for j in range(len(ok)):
            if not pm_np[j]:
                continue
            ti = tgt_np[j]
            if af_np[j, ti, 2] > 0.5:
                tm_n += 1
                tm_ok += int(ok[j])
            elif af_np[j, ti, 1] > 0.5:
                sw_n += 1
                sw_ok += int(ok[j])
            else:
                move_n += 1
                move_ok += int(ok[j])
        all_vl.append(vl.float().cpu().numpy())
        rb = F.binary_cross_entropy_with_logits(rl.float(), re_t, reduction="none").mean(dim=-1)
        rep_bce_sum += float((rb * rm).sum().item())
        rep_n += int(rm.sum().item())

    vlogits = np.concatenate(all_vl)
    vtarg = d["value"].astype(np.float32)
    vprobs = 1.0 / (1.0 + np.exp(-np.clip(vlogits, -30.0, 30.0)))
    metrics = {
        "policyCE": round(pol_ce_sum / max(1, pol_n), 5),
        "top1": round(top1_ok / max(1, pol_n), 5),
        "moveTop1": round(move_ok / max(1, move_n), 5) if move_n else None,
        "switchTop1": round(sw_ok / max(1, sw_n), 5) if sw_n else None,
        "teamTop1": round(tm_ok / max(1, tm_n), 5) if tm_n else None,
        "rawValueBce": round(float(-np.mean(vtarg * np.log(np.clip(vprobs, 1e-6, 1 - 1e-6)) + (1 - vtarg) * np.log(np.clip(1 - vprobs, 1e-6, 1 - 1e-6)))), 5),
        "rawValueBrier": round(float(np.mean((vprobs - vtarg) ** 2)), 5),
        "rawValueEce": round(compute_ece(vprobs, vtarg), 5),
        "replyBce": round(rep_bce_sum / max(1, rep_n), 5),
        "rows": n,
    }
    return metrics, vlogits, vtarg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--chunks-dir", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", default="gen6b-entity-v1")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--chunks-per-group", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--val-weight", type=float, default=0.30)
    p.add_argument("--val-smooth", type=float, default=0.02)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=960200)
    p.add_argument("--max-eval-rows", type=int, default=120000)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text())
    vocab_sizes = manifest["vocab"]["sizes"]
    chunk_paths = sorted(Path(args.chunks_dir).glob("chunk-*.npz"))
    assert len(chunk_paths) > 0, f"No chunk-*.npz in {args.chunks_dir}"

    print(f"[gen6b] {len(chunk_paths)} chunks on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    cal_data = load_chunk_group(chunk_paths, want_split=1, max_rows=args.max_eval_rows)
    test_data = load_chunk_group(chunk_paths, want_split=2, max_rows=args.max_eval_rows)
    assert cal_data is not None and test_data is not None, "Missing cal (split_id=1) or test (split_id=2) rows"
    print(f"[gen6b] cal={len(cal_data['value'])} test={len(test_data['value'])}", flush=True)

    model = Gen6EntityNet(
        vocab_sizes=vocab_sizes,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[gen6b] params={param_count:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    est_train_rows = int(manifest.get("trainRows", len(chunk_paths) * 100000))
    total_steps = max(1, args.passes * math.ceil(est_train_rows / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_ce = float("inf")
    best_state = None
    best_cal_m = None
    best_vlogits = None
    best_vtarg = None
    history = []
    global_step = 0
    t0 = time.time()

    for p_idx in range(1, args.passes + 1):
        order = list(chunk_paths)
        rng.shuffle(order)
        groups = [order[i : i + args.chunks_per_group] for i in range(0, len(order), args.chunks_per_group)]
        for g_idx, grp in enumerate(groups, 1):
            tr = load_chunk_group(grp, want_split=0)
            if tr is None:
                continue
            n = int(tr["value"].shape[0])
            ei = torch.from_numpy(tr["entity_ids"].astype(np.int32)).to(device)
            ef = torch.from_numpy(tr["entity_floats"].astype(np.float16)).to(device)
            gf = torch.from_numpy(tr["global_floats"].astype(np.float16)).to(device)
            ai = torch.from_numpy(tr["action_ids"].astype(np.int32)).to(device)
            af = torch.from_numpy(tr["action_floats"].astype(np.float16)).to(device)
            mk = torch.from_numpy(tr["mask"].astype(np.float32)).to(device)
            po = torch.from_numpy(tr["policy"].astype(np.float32)).to(device)
            va = torch.from_numpy(tr["value"].astype(np.float32)).to(device)
            rp = torch.from_numpy(tr["reply"].astype(np.float32)).to(device)
            pm = torch.from_numpy(tr["policy_mask"].astype(np.float32)).to(device)
            vm = torch.from_numpy(tr["value_mask"].astype(np.float32)).to(device)
            rm = torch.from_numpy(tr["reply_mask"].astype(np.float32)).to(device)
            del tr
            gc.collect()

            if args.val_smooth > 0:
                va = va * (1.0 - args.val_smooth) + 0.5 * args.val_smooth

            model.train()
            perm = torch.randperm(n, device=device)
            g_loss = 0.0
            g_steps = 0
            gt0 = time.time()
            for start in range(0, n, args.batch_size):
                idx = perm[start : start + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    p_log, v_log, r_log = model(
                        ei[idx].long(), ef[idx].float(), gf[idx].float(),
                        ai[idx].long(), af[idx].float(), mk[idx],
                    )
                    log_p = F.log_softmax(p_log.float(), dim=-1)
                    p_loss = (-(po[idx] * log_p * mk[idx]).sum(dim=-1) * pm[idx]).sum() / pm[idx].sum().clamp(min=1.0)
                    v_loss = (F.binary_cross_entropy_with_logits(v_log.float(), va[idx], reduction="none") * vm[idx]).sum() / vm[idx].sum().clamp(min=1.0)
                    r_loss = (F.binary_cross_entropy_with_logits(r_log.float(), rp[idx], reduction="none").mean(dim=-1) * rm[idx]).sum() / rm[idx].sum().clamp(min=1.0)
                    loss = p_loss + args.val_weight * v_loss + 0.25 * r_loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                g_loss += float(loss.item())
                g_steps += 1
                global_step += 1
                if global_step % 500 == 0:
                    print(f"  [pass {p_idx} grp {g_idx}/{len(groups)}] step={global_step} loss={g_loss/g_steps:.4f} ({time.time()-gt0:.1f}s)", flush=True)

            del ei, ef, gf, ai, af, mk, po, va, rp, pm, vm, rm, perm
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if g_idx % 8 == 0 or g_idx == len(groups):
                cal_m, vl, vt = eval_split(model, cal_data, device)
                row = {"pass": p_idx, "group": g_idx, "step": global_step, "trainLoss": round(g_loss / max(1, g_steps), 5), **cal_m}
                history.append(row)
                print(f"[EVAL p{p_idx} g{g_idx}/{len(groups)}] calCE={cal_m['policyCE']:.4f} top1={cal_m['top1']:.4f} mv={cal_m['moveTop1']} sw={cal_m['switchTop1']} tm={cal_m['teamTop1']} vBCE={cal_m['rawValueBce']:.4f} vECE={cal_m['rawValueEce']:.4f}", flush=True)
                if cal_m["policyCE"] < best_ce:
                    best_ce = cal_m["policyCE"]
                    best_cal_m = cal_m
                    best_vlogits = vl
                    best_vtarg = vt
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    torch.save(best_state, out_dir / "model.pt")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    val_temp = fit_temperature(best_vlogits, best_vtarg)
    test_m, test_vl, test_vt = eval_split(model, test_data, device)
    tp = np.clip(1.0 / (1.0 + np.exp(-np.clip(test_vl / val_temp, -30, 30))), 1e-6, 1 - 1e-6)
    test_m["calValueBce"] = round(float(-np.mean(test_vt * np.log(tp) + (1 - test_vt) * np.log(1 - tp))), 5)
    test_m["calValueBrier"] = round(float(np.mean((tp - test_vt) ** 2)), 5)
    test_m["calValueEce"] = round(compute_ece(tp, test_vt), 5)
    print(f"[gen6b] FINAL TEST: {json.dumps(test_m)} temp={val_temp}", flush=True)

    model.cpu().eval()
    wrapper = Gen6OnnxWrapper(model, val_temp=val_temp).eval()
    onnx_path = out_dir / f"{args.name}.onnx"
    dummy_n = 12
    d_args = (
        torch.from_numpy(test_data["entity_ids"][:1].astype(np.int64)),
        torch.from_numpy(test_data["entity_floats"][:1].astype(np.float32)),
        torch.from_numpy(test_data["global_floats"][:1].astype(np.float32)),
        torch.from_numpy(test_data["action_ids"][:1, :dummy_n].astype(np.int64)),
        torch.from_numpy(test_data["action_floats"][:1, :dummy_n].astype(np.float32)),
        torch.from_numpy(test_data["mask"][:1, :dummy_n].astype(np.float32)),
    )
    torch.onnx.export(
        wrapper, d_args, str(onnx_path),
        input_names=["entity_ids", "entity_floats", "global_floats", "action_ids", "action_floats", "mask"],
        output_names=["policy", "value", "reply"],
        dynamic_axes={
            "entity_ids": {0: "batch"}, "entity_floats": {0: "batch"}, "global_floats": {0: "batch"},
            "action_ids": {0: "batch", 1: "num_actions"}, "action_floats": {0: "batch", 1: "num_actions"},
            "mask": {0: "batch", 1: "num_actions"}, "policy": {0: "batch", 1: "num_actions"},
            "value": {0: "batch"}, "reply": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    fixtures = []
    with torch.no_grad():
        for i in range(min(128, len(test_data["value"]))):
            m_len = int(max(1, test_data["mask"][i].sum()))
            ei = torch.from_numpy(test_data["entity_ids"][i : i + 1].astype(np.int64))
            ef = torch.from_numpy(test_data["entity_floats"][i : i + 1].astype(np.float32))
            gf = torch.from_numpy(test_data["global_floats"][i : i + 1].astype(np.float32))
            ai = torch.from_numpy(test_data["action_ids"][i : i + 1, :m_len].astype(np.int64))
            af = torch.from_numpy(test_data["action_floats"][i : i + 1, :m_len].astype(np.float32))
            mk = torch.from_numpy(test_data["mask"][i : i + 1, :m_len].astype(np.float32))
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
        "schemaVersion": manifest["schemaVersion"],
        "vocabHash": manifest["vocab"]["hash"],
        "paramCount": param_count,
        "dModel": args.d_model, "nhead": args.nhead, "numLayers": args.num_layers,
        "bestCalMetrics": best_cal_m,
        "testMetrics": test_m,
        "valueTemp": val_temp,
        "totalSec": round(time.time() - t0, 1),
        "history": history,
    }
    (out_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "schema.json").write_text(json.dumps(manifest["vocab"], indent=2) + "\n")
    sha_m = {f.name: sha256_file(f) for f in sorted(out_dir.iterdir()) if f.is_file() and f.name != "sha256-manifest.json"}
    (out_dir / "sha256-manifest.json").write_text(json.dumps(sha_m, indent=2) + "\n")


if __name__ == "__main__":
    main()
