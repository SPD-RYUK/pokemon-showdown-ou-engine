"""Train Gen5EntityNet (v2-human, v2-search-A, v2-search-B) on Google Colab T4 GPU.

Exports:
- model.pt (best checkpoint state_dict)
- <onnx_name>.onnx (best checkpoint, explicit eval mode, outputs: policy, value, reply)
- config.json (training configuration, seeds, anchor specification, loaded/fresh keys)
- schema.json (feature schema specification)
- parity.json (320 diverse held-out & edge-case CPU float32 parity fixtures)
- training.json (full learning curves, gradient diagnostics, calibration, phase & archetype metrics)
- sha256-manifest.json (SHA-256 of every exported artifact)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ENTITY_COUNT = 12
ENTITY_DIM = 42
GLOBAL_DIM = 42
ACTION_DIM = 42
MAX_ACTIONS = 16


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class ExplicitMHA(nn.Module):
    """Explicit multi-head attention using matmul+softmax for clean ONNX export."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % nhead == 0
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
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = torch.softmax(attn, dim=-1)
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


class Gen5EntityNet(nn.Module):
    def __init__(
        self,
        entity_dim: int = ENTITY_DIM,
        global_dim: int = GLOBAL_DIM,
        action_dim: int = ACTION_DIM,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.entity_enc = nn.Sequential(
            nn.Linear(entity_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.global_enc = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, nhead, dropout) for _ in range(num_layers)]
        )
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

        self.action_enc = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.action_norm = nn.LayerNorm(d_model)
        self.action_cross = ExplicitMHA(d_model, nhead, dropout)
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward_all(
        self,
        entities: torch.Tensor,
        global_state: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_tok = self.global_enc(global_state).unsqueeze(1)  # [B, 1, D]
        e_tok = self.entity_enc(entities)  # [B, 12, D]
        tokens = torch.cat([g_tok, e_tok], dim=1)  # [B, 13, D]
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.trunk_norm(tokens)

        value_logit = self.value_head(tokens[:, 0, :])  # [B, 1]
        reply_logit = self.reply_head(tokens[:, 0, :])  # [B, 3]

        a_tok = self.action_enc(actions)  # [B, N, D]
        a_tok = a_tok + self.action_cross(self.action_norm(a_tok), tokens, tokens)
        logits = self.policy_head(a_tok).squeeze(-1).float()  # [B, N]
        logits = logits.masked_fill(mask < 0.5, -1e9)
        return logits, value_logit, reply_logit

    def forward_logits(
        self,
        entities: torch.Tensor,
        global_state: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value_logit, _ = self.forward_all(entities, global_state, actions, mask)
        return logits, value_logit

    def forward(
        self,
        entities: torch.Tensor,
        global_state: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value_logit = self.forward_logits(entities, global_state, actions, mask)
        probs = torch.softmax(logits, dim=-1) * mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        value = torch.sigmoid(value_logit)
        return probs, value


class Gen5FullExport(nn.Module):
    """Exports (policy, value, reply) probabilities for both human and search models."""

    def __init__(self, inner: Gen5EntityNet) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        entities: torch.Tensor,
        global_state: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value_logit, reply_logit = self.inner.forward_all(entities, global_state, actions, mask)
        probs = torch.softmax(logits, dim=-1) * mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return probs, torch.sigmoid(value_logit), torch.sigmoid(reply_logit)


def compute_masked_losses(
    model: Gen5EntityNet,
    ent: torch.Tensor,
    glob: torch.Tensor,
    act: torch.Tensor,
    msk: torch.Tensor,
    pol: torch.Tensor,
    val: torch.Tensor,
    rep: torch.Tensor,
    pol_mask: torch.Tensor,
    val_mask: torch.Tensor,
    rep_mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    value_weight: float = 0.5,
    reply_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, v_logit, r_logit = model.forward_all(ent, glob, act, msk)
    w = sample_weight if sample_weight is not None else torch.ones_like(pol_mask)

    log_probs = F.log_softmax(logits.float(), dim=-1)
    per_row_ce = -(pol * log_probs).sum(dim=-1)
    pw = pol_mask * w
    pol_denom = pw.sum()
    ce = (per_row_ce * pw).sum() / pol_denom.clamp_min(1.0)
    if float(pol_denom.item()) == 0.0:
        ce = ce * 0.0

    per_row_bce = F.binary_cross_entropy_with_logits(v_logit.float().squeeze(-1), val, reduction="none")
    vw = val_mask * w
    val_denom = vw.sum()
    bce = (per_row_bce * vw).sum() / val_denom.clamp_min(1.0)
    if float(val_denom.item()) == 0.0:
        bce = bce * 0.0

    per_row_rep = F.binary_cross_entropy_with_logits(r_logit.float(), rep, reduction="none").mean(dim=-1)
    rw = rep_mask * w
    rep_denom = rw.sum()
    rep_loss = (per_row_rep * rw).sum() / rep_denom.clamp_min(1.0)
    if float(rep_denom.item()) == 0.0:
        rep_loss = rep_loss * 0.0

    total = ce + value_weight * bce + reply_weight * rep_loss
    return total, ce, bce, rep_loss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    ece = 0.0
    n = len(probs)
    bins = np.clip((probs * n_bins).astype(int), 0, n_bins - 1)
    for b in range(n_bins):
        idx = bins == b
        cnt = int(idx.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[idx].mean()) - float(targets[idx].mean()))
    return float(ece)


def binary_summary(probs: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    n = len(probs)
    if n == 0:
        return {"n": 0, "bce": 0.0, "brier": 0.0, "ece": 0.0}
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y = targets.astype(np.float64)
    bce_val = float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())
    brier_val = float(((p - y) ** 2).mean())
    ece_val = compute_ece(p, y, 10)
    return {"n": n, "bce": round(bce_val, 5), "brier": round(brier_val, 5), "ece": round(ece_val, 5)}


def evaluate_detailed(
    model: Gen5EntityNet,
    loader: DataLoader,
    device: torch.device,
    turns: np.ndarray | None = None,
    archetype_ids: np.ndarray | None = None,
    archetype_names: list[str] | None = None,
) -> dict[str, Any]:
    model.eval()
    pol_ce_list, pol_kl_list, pol_top1_list, pol_ent_list, pol_illegal_list = [], [], [], [], []
    val_p_list, val_y_list = [], []
    rep_p_list, rep_y_list = [], []
    row_pol_ce, row_pol_top1, row_val_p, row_val_y, row_pol_m, row_val_m = [], [], [], [], [], []

    total_loss_weighted = 0.0
    total_rows = 0

    with torch.no_grad():
        for batch in loader:
            ent, glob, act, msk, pol, val, rep, pol_m, val_m, rep_m, bw = [t.to(device) for t in batch]
            loss, ce, bce, rep_loss = compute_masked_losses(
                model, ent, glob, act, msk, pol, val, rep, pol_m, val_m, rep_m, bw
            )
            bs = ent.shape[0]
            total_loss_weighted += float(loss.item()) * bs
            total_rows += bs

            logits, v_logit, r_logit = model.forward_all(ent, glob, act, msk)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            raw_probs = torch.softmax(logits.float(), dim=-1)
            illegal_mass = (raw_probs * (1.0 - msk)).sum(dim=-1)
            masked_probs = raw_probs * msk
            masked_probs = masked_probs / masked_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            per_ce = -(pol * log_probs).sum(dim=-1)
            tgt_ent = -(pol * torch.log(pol.clamp_min(1e-12))).sum(dim=-1)
            per_kl = (per_ce - tgt_ent).clamp_min(0.0)
            pred_ent = -(masked_probs * torch.log(masked_probs.clamp_min(1e-12))).sum(dim=-1)
            pred_top = logits.argmax(dim=-1)
            tgt_top = pol.argmax(dim=-1)
            top1_ok = (pred_top == tgt_top).float()

            v_prob = torch.sigmoid(v_logit.float().squeeze(-1))
            r_prob = torch.sigmoid(r_logit.float())

            pm_np = pol_m.cpu().numpy() > 0.5
            vm_np = val_m.cpu().numpy() > 0.5
            rm_np = rep_m.cpu().numpy() > 0.5

            ce_np = per_ce.cpu().numpy()
            kl_np = per_kl.cpu().numpy()
            t1_np = top1_ok.cpu().numpy()
            ent_np = pred_ent.cpu().numpy()
            ill_np = illegal_mass.cpu().numpy()
            vp_np = v_prob.cpu().numpy()
            vy_np = val.cpu().numpy()
            rp_np = r_prob.cpu().numpy()
            ry_np = rep.cpu().numpy()

            row_pol_ce.append(ce_np)
            row_pol_top1.append(t1_np)
            row_val_p.append(vp_np)
            row_val_y.append(vy_np)
            row_pol_m.append(pm_np)
            row_val_m.append(vm_np)

            if pm_np.any():
                pol_ce_list.append(ce_np[pm_np])
                pol_kl_list.append(kl_np[pm_np])
                pol_top1_list.append(t1_np[pm_np])
                pol_ent_list.append(ent_np[pm_np])
                pol_illegal_list.append(ill_np[pm_np])
            if vm_np.any():
                val_p_list.append(vp_np[vm_np])
                val_y_list.append(vy_np[vm_np])
            if rm_np.any():
                rep_p_list.append(rp_np[rm_np])
                rep_y_list.append(ry_np[rm_np])

    pol_ce = np.concatenate(pol_ce_list) if pol_ce_list else np.array([], dtype=np.float32)
    pol_kl = np.concatenate(pol_kl_list) if pol_kl_list else np.array([], dtype=np.float32)
    pol_t1 = np.concatenate(pol_top1_list) if pol_top1_list else np.array([], dtype=np.float32)
    pol_ent = np.concatenate(pol_ent_list) if pol_ent_list else np.array([], dtype=np.float32)
    pol_ill = np.concatenate(pol_illegal_list) if pol_illegal_list else np.array([], dtype=np.float32)

    val_p = np.concatenate(val_p_list) if val_p_list else np.array([], dtype=np.float32)
    val_y = np.concatenate(val_y_list) if val_y_list else np.array([], dtype=np.float32)
    rep_p = np.concatenate(rep_p_list, axis=0) if rep_p_list else np.zeros((0, 3), dtype=np.float32)
    rep_y = np.concatenate(rep_y_list, axis=0) if rep_y_list else np.zeros((0, 3), dtype=np.float32)

    v_sum = binary_summary(val_p, val_y)
    r_sw = binary_summary(rep_p[:, 0], rep_y[:, 0])
    r_su = binary_summary(rep_p[:, 1], rep_y[:, 1])
    r_te = binary_summary(rep_p[:, 2], rep_y[:, 2])
    rep_mean_bce = (r_sw["bce"] + r_su["bce"] + r_te["bce"]) / 3.0 if len(rep_p) > 0 else 0.0

    ce_mean = float(pol_ce.mean()) if len(pol_ce) > 0 else 0.0
    kl_mean = float(pol_kl.mean()) if len(pol_kl) > 0 else 0.0
    composite_loss = ce_mean + 0.5 * v_sum["bce"] + 0.25 * rep_mean_bce

    out: dict[str, Any] = {
        "loss": round(composite_loss, 5),
        "weightedBatchLoss": round(total_loss_weighted / max(1, total_rows), 5),
        "policyN": int(len(pol_ce)),
        "policyCE": round(ce_mean, 5),
        "policyKL": round(kl_mean, 5),
        "top1": round(float(pol_t1.mean()), 5) if len(pol_t1) > 0 else 0.0,
        "policyEntropy": round(float(pol_ent.mean()), 5) if len(pol_ent) > 0 else 0.0,
        "illegalActionMass": float(pol_ill.mean()) if len(pol_ill) > 0 else 0.0,
        "value": v_sum,
        "bce": v_sum["bce"],
        "valueBrier": v_sum["brier"],
        "valueEce": v_sum["ece"],
        "repLoss": round(rep_mean_bce, 5),
        "replySwitch": r_sw,
        "replySetup": r_su,
        "replyTera": r_te,
        "replySwitchLoss": r_sw["bce"],
        "replySetupLoss": r_su["bce"],
        "replyTeraLoss": r_te["bce"],
    }

    all_ce = np.concatenate(row_pol_ce)
    all_t1 = np.concatenate(row_pol_top1)
    all_vp = np.concatenate(row_val_p)
    all_vy = np.concatenate(row_val_y)
    all_pm = np.concatenate(row_pol_m)
    all_vm = np.concatenate(row_val_m)

    if turns is not None and len(turns) == len(all_vp):
        phases = {
            "early_1_8": (turns >= 1) & (turns <= 8),
            "mid_9_20": (turns >= 9) & (turns <= 20),
            "late_21_plus": turns >= 21,
        }
        by_phase = {}
        for pname, pmask in phases.items():
            p_idx = pmask & all_pm
            v_idx = pmask & all_vm
            by_phase[pname] = {
                "policyN": int(p_idx.sum()),
                "policyCE": round(float(all_ce[p_idx].mean()), 5) if p_idx.any() else None,
                "top1": round(float(all_t1[p_idx].mean()), 5) if p_idx.any() else None,
                "value": binary_summary(all_vp[v_idx], all_vy[v_idx]),
            }
        out["byPhase"] = by_phase

    if archetype_ids is not None and archetype_names and len(archetype_ids) == len(all_vp):
        # Aggregate by individual archetype (split "arch1_vs_arch2")
        arch_groups: dict[str, list[int]] = {}
        for idx, aid in enumerate(archetype_ids):
            name = archetype_names[int(aid)] if int(aid) < len(archetype_names) else "unknown"
            for part in set(name.split("_vs_")):
                arch_groups.setdefault(part, []).append(idx)
        by_arch = {}
        for aname, idxs in sorted(arch_groups.items()):
            arr = np.asarray(idxs, dtype=np.int64)
            p_idx = arr[all_pm[arr]]
            v_idx = arr[all_vm[arr]]
            by_arch[aname] = {
                "rows": len(arr),
                "policyN": len(p_idx),
                "policyCE": round(float(all_ce[p_idx].mean()), 5) if len(p_idx) > 0 else None,
                "top1": round(float(all_t1[p_idx].mean()), 5) if len(p_idx) > 0 else None,
                "valueBrier": binary_summary(all_vp[v_idx], all_vy[v_idx])["brier"] if len(v_idx) > 0 else None,
            }
        out["byArchetype"] = by_arch

    return out


def measure_head_gradients(
    model: Gen5EntityNet,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> dict[str, float]:
    """Measure per-head gradient L2 norms and trunk cosine similarities for interference diagnostics."""
    model.train()
    ent, glob, act, msk, pol, val, rep, pol_m, val_m, rep_m, bw = [t.to(device) for t in batch]
    trunk_params = [
        p for n, p in model.named_parameters()
        if n.startswith(("entity_enc.", "global_enc.", "blocks.", "trunk_norm.")) and p.requires_grad
    ]
    _, ce, bce, rep_loss = compute_masked_losses(
        model, ent, glob, act, msk, pol, val, rep, pol_m, val_m, rep_m, bw
    )

    def grad_vec(loss_term: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
        if not loss_term.requires_grad:
            return torch.zeros(sum(p.numel() for p in params), device=device)
        gs = torch.autograd.grad(loss_term, params, retain_graph=True, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)])

    g_pol = grad_vec(ce, trunk_params) if float(pol_m.sum().item()) > 0 else torch.zeros(1, device=device)
    g_val = grad_vec(0.5 * bce, trunk_params) if float(val_m.sum().item()) > 0 else torch.zeros(1, device=device)
    g_rep = grad_vec(0.25 * rep_loss, trunk_params) if float(rep_m.sum().item()) > 0 else torch.zeros(1, device=device)

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < 1e-12 or nb < 1e-12 or a.shape != b.shape:
            return 0.0
        return round(float(torch.dot(a, b).item() / (na * nb)), 4)

    return {
        "trunkGradNormPolicy": round(float(g_pol.norm().item()), 5),
        "trunkGradNormValue": round(float(g_val.norm().item()), 5),
        "trunkGradNormReply": round(float(g_rep.norm().item()), 5),
        "cosPolicyValue": cos(g_pol, g_val),
        "cosPolicyReply": cos(g_pol, g_rep),
        "cosValueReply": cos(g_val, g_rep),
    }


def _load_optional(data: np.lib.npyio.NpzFile, key: str, fallback: np.ndarray) -> np.ndarray:
    return data[key] if key in data.files else fallback


def build_diverse_parity_cases(
    export_model: nn.Module,
    val_ds: TensorDataset,
    seed: int = 710999,
) -> list[dict[str, Any]]:
    """Build 320 diverse held-out + edge-case parity fixtures."""
    rng = np.random.default_rng(seed)
    n_val = len(val_ds)
    cases: list[dict[str, Any]] = []

    def add_case(tag: str, ent: torch.Tensor, glob: torch.Tensor, act: torch.Tensor, msk: torch.Tensor) -> None:
        with torch.no_grad():
            p_out, v_out, r_out = export_model(
                ent.unsqueeze(0), glob.unsqueeze(0), act.unsqueeze(0), msk.unsqueeze(0)
            )
        cases.append({
            "tag": tag,
            "entities": ent.tolist(),
            "global": glob.tolist(),
            "actions": act.tolist(),
            "mask": msk.tolist(),
            "policy": p_out[0].tolist(),
            "value": float(v_out[0, 0].item()),
            "reply": r_out[0].tolist(),
        })

    # 1. 200 evenly-spaced held-out val rows (trimmed to legal actions)
    base_idxs = np.linspace(0, n_val - 1, min(200, n_val), dtype=int)
    for i in base_idxs:
        ent, glob, act, msk = val_ds[int(i)][:4]
        n_legal = max(1, int(msk.sum().item()))
        add_case("val_standard", ent, glob, act[:n_legal], msk[:n_legal])

    # 2. 24 Tera-move rows (action[:, 1] > 0.5)
    tera_idxs = [i for i in range(n_val) if float(val_ds[i][2][:, 1].max().item()) > 0.5]
    for i in tera_idxs[:24]:
        ent, glob, act, msk = val_ds[i][:4]
        n_legal = max(1, int(msk.sum().item()))
        add_case("val_tera", ent, glob, act[:n_legal], msk[:n_legal])

    # 3. 24 switch-action rows (action[:, 2] > 0.5)
    sw_idxs = [i for i in range(n_val) if float(val_ds[i][2][:, 2].max().item()) > 0.5]
    for i in sw_idxs[:24]:
        ent, glob, act, msk = val_ds[i][:4]
        n_legal = max(1, int(msk.sum().item()))
        add_case("val_switch", ent, glob, act[:n_legal], msk[:n_legal])

    # 4. 16 forced-switch synthetic fixtures (global[22]=1, switch-only actions)
    for k in range(16):
        ent, glob, act, msk = [t.clone() for t in val_ds[k % n_val][:4]]
        glob[22] = 1.0  # own.forceSwitch = 1
        sw_mask = act[:, 2] > 0.5
        if int(sw_mask.sum().item()) >= 1:
            sw_act = act[sw_mask]
            sw_m = torch.ones(sw_act.shape[0], dtype=torch.float32)
        else:
            sw_act = torch.zeros(3, act.shape[1], dtype=torch.float32)
            sw_act[:, 2] = 1.0
            sw_act[:, 37] = torch.tensor([0.8, 0.5, 0.2])
            sw_act[:, 38] = 1.0
            sw_m = torch.ones(3, dtype=torch.float32)
        add_case("forced_switch", ent, glob, sw_act, sw_m)

    # 5. 24 candidate-permutation fixtures (12 pairs: original + permuted)
    perm_sources = [i for i in range(n_val) if int(val_ds[i][3].sum().item()) >= 3][:12]
    for i in perm_sources:
        ent, glob, act, msk = val_ds[i][:4]
        n_legal = int(msk.sum().item())
        perm = rng.permutation(n_legal)
        add_case("perm_orig", ent, glob, act[:n_legal], msk[:n_legal])
        add_case("perm_shuffled", ent, glob, act[:n_legal][perm], msk[:n_legal][perm])

    # 6. 16 padded-mask fixtures (trailing masked-out slots with mask=0)
    for k in range(16):
        ent, glob, act, msk = [t.clone() for t in val_ds[(k * 7) % n_val][:4]]
        n_legal = max(1, min(6, int(msk.sum().item())))
        padded_act = torch.zeros(MAX_ACTIONS, act.shape[1], dtype=torch.float32)
        padded_act[:n_legal] = act[:n_legal]
        # Put non-zero junk in padded slots to prove mask suppresses them completely
        padded_act[n_legal:] = 0.5
        padded_msk = torch.zeros(MAX_ACTIONS, dtype=torch.float32)
        padded_msk[:n_legal] = 1.0
        add_case("padded_mask", ent, glob, padded_act, padded_msk)

    # 7. 16 unknown-information-mask fixtures (unrevealed opponent slots zeroed)
    for k in range(16):
        ent, glob, act, msk = [t.clone() for t in val_ds[(k * 11) % n_val][:4]]
        ent[8:12, :] = 0.0  # 4 unrevealed opponent bench slots
        ent[7, 6] = 0.0  # knownMask = 0 on one opponent slot
        n_legal = max(1, int(msk.sum().item()))
        add_case("unknown_info_mask", ent, glob, act[:n_legal], msk[:n_legal])

    return cases


def load_split_arrays(data: np.lib.npyio.NpzFile, split: str, mode: str) -> dict[str, np.ndarray]:
    n = len(data[f"{split}_value"])
    default_pol_m = np.zeros((n,), dtype=np.float32) if mode == "human" else np.ones((n,), dtype=np.float32)
    return {
        "entities": data[f"{split}_entities"].astype(np.float32),
        "global": data[f"{split}_global"].astype(np.float32),
        "actions": data[f"{split}_actions"].astype(np.float32),
        "mask": data[f"{split}_mask"].astype(np.float32),
        "policy": data[f"{split}_policy"].astype(np.float32),
        "value": data[f"{split}_value"].astype(np.float32),
        "reply": _load_optional(data, f"{split}_reply", np.zeros((n, 3), dtype=np.float32)).astype(np.float32),
        "policy_mask": _load_optional(data, f"{split}_policy_mask", default_pol_m).astype(np.float32),
        "value_mask": _load_optional(data, f"{split}_value_mask", np.ones((n,), dtype=np.float32)).astype(np.float32),
        "reply_mask": _load_optional(data, f"{split}_reply_mask", np.zeros((n,), dtype=np.float32)).astype(np.float32),
        "turn": _load_optional(data, f"{split}_turn", np.zeros((n,), dtype=np.int32)).astype(np.int32),
        "battle_idx": _load_optional(data, f"{split}_battle_idx", np.arange(n, dtype=np.int32)).astype(np.int32),
        "archetype_id": _load_optional(data, f"{split}_archetype_id", np.zeros((n,), dtype=np.int32)).astype(np.int32),
        "battle_weight": _load_optional(data, f"{split}_battle_weight", np.ones((n,), dtype=np.float32)).astype(np.float32),
    }


def make_tensor_dataset(arrs: dict[str, np.ndarray]) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(arrs["entities"]),
        torch.from_numpy(arrs["global"]),
        torch.from_numpy(arrs["actions"]),
        torch.from_numpy(arrs["mask"]),
        torch.from_numpy(arrs["policy"]),
        torch.from_numpy(arrs["value"]),
        torch.from_numpy(arrs["reply"]),
        torch.from_numpy(arrs["policy_mask"]),
        torch.from_numpy(arrs["value_mask"]),
        torch.from_numpy(arrs["reply_mask"]),
        torch.from_numpy(arrs["battle_weight"]),
    )


def apply_warm_start(
    model: Gen5EntityNet,
    init_weights: Path | None,
    warm_start_all: bool,
    device: torch.device,
    sample_batch: tuple[torch.Tensor, ...] | None = None,
) -> dict[str, Any]:
    """Load warm-start weights into `model`.

    When `warm_start_all=True` (required for RL fine-tuning), strictly loads ALL
    70 checkpoint tensor keys, verifies exact bit-level parameter equality for
    every tensor, and verifies identical eval-mode (policy, value, reply) outputs
    against the parent checkpoint before the first optimizer step.
    """
    expected_keys = sorted(model.state_dict().keys())
    if init_weights is None:
        if warm_start_all:
            raise ValueError("--warm-start-all requires --init-weights pointing to a valid checkpoint")
        return {
            "mode": "scratch",
            "initWeightsSha256": None,
            "loadedKeys": [],
            "freshKeys": expected_keys,
            "unexpectedKeys": [],
            "paramExactEqualityVerified": False,
            "preTrainEvalOutputMaxDiff": None,
        }
    if not init_weights.exists():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {init_weights}")

    init_weights_sha = file_sha256(init_weights)
    raw_sd = torch.load(init_weights, map_location="cpu", weights_only=True)

    if warm_start_all:
        raw_keys = set(raw_sd.keys())
        exp_keys_set = set(expected_keys)
        missing_keys = sorted(exp_keys_set - raw_keys)
        unexpected_keys = sorted(raw_keys - exp_keys_set)
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                f"Strict --warm-start-all key mismatch: missing={missing_keys}, unexpected={unexpected_keys}"
            )
        model.load_state_dict(raw_sd, strict=True)

        # Verify exact bit-level parameter equality across all tensors before step 0
        loaded_sd = model.state_dict()
        for k in expected_keys:
            if not torch.equal(loaded_sd[k].detach().cpu(), raw_sd[k].detach().cpu()):
                raise RuntimeError(f"Parameter equality check failed after strict warm-start on key: {k}")

        # Verify identical eval-mode outputs against the parent checkpoint before training
        max_eval_diff: float | None = None
        if sample_batch is not None:
            ent, glob, act, msk = (t.to(device) for t in sample_batch[:4])
            ref_model = Gen5EntityNet(
                d_model=model.trunk_norm.normalized_shape[0],
                nhead=model.action_cross.nhead,
                num_layers=len(model.blocks),
            ).to(device)
            ref_model.load_state_dict(raw_sd, strict=True)
            ref_model.eval()
            model.eval()
            with torch.no_grad():
                ref_out = Gen5FullExport(ref_model)(ent, glob, act, msk)
                cur_out = Gen5FullExport(model)(ent, glob, act, msk)
                max_eval_diff = max(
                    float((ref_out[i] - cur_out[i]).abs().max().item()) for i in range(3)
                )
            if max_eval_diff != 0.0:
                raise RuntimeError(
                    f"Pre-train eval output mismatch after strict warm-start: max_diff={max_eval_diff}"
                )

        print(
            f"WARM_START_ALL_STRICT loaded={len(expected_keys)} freshKeys=0 "
            f"unexpected=0 exactParamEq=True evalMaxDiff={max_eval_diff} sha={init_weights_sha[:12]}"
        )
        return {
            "mode": "all_strict",
            "initWeightsSha256": init_weights_sha,
            "loadedKeys": expected_keys,
            "freshKeys": [],
            "unexpectedKeys": [],
            "paramExactEqualityVerified": True,
            "preTrainEvalOutputMaxDiff": max_eval_diff,
        }

    # Historical partial-transfer mode (human -> search only; intentionally resets policy head)
    filtered = {
        k: v
        for k, v in raw_sd.items()
        if not k.startswith(("policy_head.", "action_enc.", "action_norm.", "action_cross."))
    }
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    loaded_keys = sorted(filtered.keys())
    fresh_keys = sorted(missing)
    unexpected_keys = sorted(unexpected)
    assert len(unexpected_keys) == 0, f"Unexpected keys in warm-start: {unexpected_keys}"
    assert all(
        k.startswith(("policy_head.", "action_enc.", "action_norm.", "action_cross."))
        for k in fresh_keys
    ), f"Non-policy key missing from warm-start: {fresh_keys}"
    print(
        f"WARM_START_PARTIAL loaded={len(loaded_keys)} freshPolicyKeys={len(fresh_keys)} "
        f"unexpected={len(unexpected_keys)} sha={init_weights_sha[:12]}"
    )
    return {
        "mode": "partial_reset_policy",
        "initWeightsSha256": init_weights_sha,
        "loadedKeys": loaded_keys,
        "freshKeys": fresh_keys,
        "unexpectedKeys": unexpected_keys,
        "paramExactEqualityVerified": False,
        "preTrainEvalOutputMaxDiff": None,
    }


def train(
    dataset_path: Path,
    out_dir: Path,
    epochs: int = 25,
    batch_size: int = 256,
    seed: int = 710950,
    mode: str = "search",
    init_weights: Path | None = None,
    warm_start_all: bool = False,
    human_anchor_path: Path | None = None,
    human_anchor_frac: float = 0.0,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 5,
    onnx_name: str | None = None,
    pack_manifest_path: Path | None = None,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 2,
    dropout: float = 0.1,
    value_weight: float = 0.5,
    reply_weight: float = 0.25,
) -> None:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data = np.load(dataset_path)
    tr = load_split_arrays(data, "train", mode)
    va = load_split_arrays(data, "val", mode)
    ent_dim = int(tr["entities"].shape[2])
    glob_dim = int(tr["global"].shape[1])
    act_dim = int(tr["actions"].shape[2])
    schema_version = "gen5-entity-v3" if (ent_dim, glob_dim, act_dim) == (48, 58, 48) else "gen5-entity-v2"

    archetype_names: list[str] | None = None
    if pack_manifest_path is None:
        candidate_pm = dataset_path.parent / "pack-manifest.json"
        if candidate_pm.exists():
            pack_manifest_path = candidate_pm
    if pack_manifest_path and pack_manifest_path.exists():
        archetype_names = json.loads(pack_manifest_path.read_text()).get("archetypeNames")

    # Optional deterministic whole-battle human training anchor (train split ONLY; never val!)
    anchor_info: dict[str, Any] = {
        "included": False,
        "fraction": 0.0,
        "anchorRows": 0,
        "anchorBattles": 0,
        "anchorDatasetSha256": None,
    }
    if human_anchor_path is not None and human_anchor_path.exists() and human_anchor_frac > 0.0:
        h_data = np.load(human_anchor_path)
        h_tr = load_split_arrays(h_data, "train", "human")
        # Target number of anchor rows = frac / (1 - frac) * len(search_train)
        target_anchor_rows = int(round(len(tr["value"]) * (human_anchor_frac / (1.0 - human_anchor_frac))))
        unique_h_battles = np.unique(h_tr["battle_idx"])
        anchor_rng = np.random.default_rng(seed + 17)
        perm_battles = anchor_rng.permutation(unique_h_battles)
        chosen_battles: set[int] = set()
        acc_rows = 0
        for b in perm_battles:
            b_cnt = int((h_tr["battle_idx"] == b).sum())
            chosen_battles.add(int(b))
            acc_rows += b_cnt
            if acc_rows >= target_anchor_rows:
                break
        sel = np.isin(h_tr["battle_idx"], list(chosen_battles))
        # Ensure policy_mask is strictly 0 on human anchor rows
        h_tr["policy_mask"][sel] = 0.0
        # Normalize anchor battle weights to mean 1.0 before concatenation
        h_bw = h_tr["battle_weight"][sel]
        h_bw = h_bw * (len(h_bw) / max(1e-9, float(h_bw.sum())))
        h_tr["battle_weight"][sel] = h_bw

        for k in ["entities", "global", "actions", "mask", "policy", "value", "reply",
                  "policy_mask", "value_mask", "reply_mask", "turn", "battle_idx", "archetype_id", "battle_weight"]:
            tr[k] = np.concatenate([tr[k], h_tr[k][sel]], axis=0)
        anchor_info = {
            "included": True,
            "fraction": human_anchor_frac,
            "actualFraction": round(int(sel.sum()) / len(tr["value"]), 4),
            "anchorRows": int(sel.sum()),
            "anchorBattles": len(chosen_battles),
            "anchorDatasetSha256": file_sha256(human_anchor_path),
            "anchorSourceSplit": "train_only",
        }

    train_ds = make_tensor_dataset(tr)
    val_ds = make_tensor_dataset(va)

    g_gen = torch.Generator()
    g_gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g_gen)
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = Gen5EntityNet(
        entity_dim=ent_dim,
        global_dim=glob_dim,
        action_dim=act_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    sample_batch = next(iter(val_loader))
    warm_info = apply_warm_start(
        model=model,
        init_weights=init_weights,
        warm_start_all=warm_start_all,
        device=device,
        sample_batch=sample_batch,
    )
    init_weights_sha = warm_info["initWeightsSha256"]
    loaded_keys = warm_info["loadedKeys"]
    fresh_keys = warm_info["freshKeys"]
    unexpected_keys = warm_info["unexpectedKeys"]

    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_val_metrics: dict[str, Any] = {}
    best_state = None
    best_epoch = 0
    no_improve = 0
    actual_opt_steps = 0
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_n = 0
        tr_loss = 0.0
        tr_ce = 0.0
        tr_bce = 0.0
        tr_rep = 0.0
        grad_diag: dict[str, float] | None = None

        for step_idx, batch in enumerate(train_loader):
            if step_idx == 0:
                grad_diag = measure_head_gradients(model, batch, device)

            ent, glob, act, msk, pol, val, rep, pol_m, val_m, rep_m, bw = [t.to(device) for t in batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, ce, bce, rep_loss = compute_masked_losses(
                    model, ent, glob, act, msk, pol, val, rep, pol_m, val_m, rep_m, bw,
                    value_weight=value_weight, reply_weight=reply_weight,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            actual_opt_steps += 1

            bs = ent.shape[0]
            tr_n += bs
            tr_loss += float(loss.item()) * bs
            tr_ce += float(ce.item()) * bs
            tr_bce += float(bce.item()) * bs
            tr_rep += float(rep_loss.item()) * bs
            if step_idx > 0 and step_idx % 400 == 0:
                print(
                    f"  [ep {epoch:02d} step {step_idx}/{len(train_loader)}] "
                    f"loss={tr_loss/max(1,tr_n):.4f} ce={tr_ce/max(1,tr_n):.4f} "
                    f"bce={tr_bce/max(1,tr_n):.4f} rep={tr_rep/max(1,tr_n):.4f}",
                    flush=True,
                )

        scheduler.step()
        val_metrics = evaluate_detailed(model, val_loader, device, va["turn"], va["archetype_id"], archetype_names)
        row = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "trainLoss": round(tr_loss / max(1, tr_n), 5),
            "trainPolicyCE": round(tr_ce / max(1, tr_n), 5),
            "trainValueBce": round(tr_bce / max(1, tr_n), 5),
            "trainReplyBce": round(tr_rep / max(1, tr_n), 5),
            "valLoss": val_metrics["loss"],
            "valPolicyCE": val_metrics["policyCE"],
            "valPolicyKL": val_metrics["policyKL"],
            "valTop1": val_metrics["top1"],
            "valPolicyEntropy": val_metrics["policyEntropy"],
            "valIllegalActionMass": val_metrics["illegalActionMass"],
            "valBce": val_metrics["bce"],
            "valValueBrier": val_metrics["valueBrier"],
            "valValueEce": val_metrics["valueEce"],
            "valRepLoss": val_metrics["repLoss"],
            "valReplySwitchLoss": val_metrics["replySwitchLoss"],
            "valReplySetupLoss": val_metrics["replySetupLoss"],
            "valReplyTeraLoss": val_metrics["replyTeraLoss"],
            "gradDiagnostics": grad_diag,
        }
        history.append(row)
        print(
            f"epoch={epoch:02d} trainLoss={row['trainLoss']:.4f} valLoss={row['valLoss']:.4f} "
            f"valCE={row['valPolicyCE']:.4f} valKL={row['valPolicyKL']:.4f} top1={row['valTop1']:.4f} "
            f"valBce={row['valBce']:.4f} brier={row['valValueBrier']:.4f} valRep={row['valRepLoss']:.4f}"
        )
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_metrics = val_metrics
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"EARLY_STOP at epoch={epoch} bestEpoch={best_epoch} bestValLoss={best_val_loss:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model_cpu = model.to("cpu").eval()

    # Final best-checkpoint train split summary (eval mode, no dropout)
    best_train_metrics = evaluate_detailed(model.to(device), train_eval_loader, device)
    model_cpu = model.to("cpu").eval()

    pt_path = out_dir / "model.pt"
    torch.save(model_cpu.state_dict(), pt_path)

    is_human = mode == "human"
    if onnx_name is None:
        onnx_name = "gen5-entity-v2-human.onnx" if is_human else "gen5-entity-v2-search.onnx"
    onnx_path = out_dir / onnx_name
    dummy_ent = torch.zeros(1, ENTITY_COUNT, ent_dim, dtype=torch.float32)
    dummy_glob = torch.zeros(1, glob_dim, dtype=torch.float32)
    dummy_act = torch.zeros(1, 8, act_dim, dtype=torch.float32)
    dummy_msk = torch.ones(1, 8, dtype=torch.float32)

    export_model = Gen5FullExport(model_cpu).eval()
    export_outputs = ["policy", "value", "reply"]
    export_dyn = {
        "entities": {0: "batch"},
        "global_state": {0: "batch"},
        "actions": {0: "batch", 1: "num_actions"},
        "mask": {0: "batch", 1: "num_actions"},
        "policy": {0: "batch", 1: "num_actions"},
        "value": {0: "batch"},
        "reply": {0: "batch"},
    }

    torch.onnx.export(
        export_model,
        (dummy_ent, dummy_glob, dummy_act, dummy_msk),
        str(onnx_path),
        input_names=["entities", "global_state", "actions", "mask"],
        output_names=export_outputs,
        dynamic_axes=export_dyn,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    parity_cases = build_diverse_parity_cases(export_model, val_ds, seed=seed + 99)
    parity_path = out_dir / "parity.json"
    parity_path.write_text(json.dumps({"version": 2, "cases": parity_cases}))

    schema = {
        "schemaVersion": schema_version,
        "entityCount": ENTITY_COUNT,
        "entityDim": ent_dim,
        "globalDim": glob_dim,
        "actionDim": act_dim,
        "maxActions": MAX_ACTIONS,
        "inputs": ["entities", "global_state", "actions", "mask"],
        "outputs": export_outputs,
        "policyHeadTrained": not is_human,
    }
    schema_path = out_dir / "schema.json"
    schema_path.write_text(json.dumps(schema, indent=2))

    config = {
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "actualEpochs": len(history),
        "actualOptSteps": actual_opt_steps,
        "batchSize": batch_size,
        "optimizer": "AdamW",
        "lr": lr,
        "weightDecay": weight_decay,
        "scheduler": "CosineAnnealingLR",
        "patience": patience,
        "arch": {"dModel": d_model, "nhead": nhead, "numLayers": num_layers, "dropout": dropout},
        "lossWeights": {"policyCE": 1.0, "valueBCE": value_weight, "replyBCE": reply_weight},
        "battleWeighting": "inverse_battle_length_normalized",
        "checkpointSelection": "min_val_composite_loss",
        "policyHeadTrained": not is_human,
        "datasetSha256": file_sha256(dataset_path),
        "initWeightsSha256": init_weights_sha,
        "warmStartMode": warm_info["mode"],
        "paramExactEqualityVerified": warm_info["paramExactEqualityVerified"],
        "preTrainEvalOutputMaxDiff": warm_info["preTrainEvalOutputMaxDiff"],
        "loadedKeysCount": len(loaded_keys),
        "freshKeysCount": len(fresh_keys),
        "loadedKeys": loaded_keys,
        "freshKeys": fresh_keys,
        "humanAnchor": anchor_info,
        "supervisionCounts": {
            "trainRows": len(train_ds),
            "valRows": len(val_ds),
            "trainPolicyEff": int(tr["policy_mask"].sum()),
            "trainValueEff": int(tr["value_mask"].sum()),
            "trainReplyEff": int(tr["reply_mask"].sum()),
            "valPolicyEff": int(va["policy_mask"].sum()),
            "valValueEff": int(va["value_mask"].sum()),
            "valReplyEff": int(va["reply_mask"].sum()),
        },
    }
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))

    elapsed = round(time.time() - t0, 2)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary = {
        "schemaVersion": "gen5-entity-v2",
        "mode": mode,
        "policyHeadTrained": not is_human,
        "device": str(device),
        "gpuName": gpu_name,
        "paramCount": param_count,
        "seed": seed,
        "epochs": epochs,
        "actualEpochs": len(history),
        "actualOptSteps": actual_opt_steps,
        "bestEpoch": best_epoch,
        "bestValLoss": best_val_loss,
        "bestValMetrics": best_val_metrics,
        "bestTrainMetrics": {
            k: best_train_metrics[k]
            for k in ["loss", "policyCE", "policyKL", "top1", "policyEntropy", "illegalActionMass", "bce", "valueBrier", "valueEce", "repLoss"]
        },
        "supervisionCounts": config["supervisionCounts"],
        "humanAnchor": anchor_info,
        "warmStart": {
            "mode": warm_info["mode"],
            "initWeightsSha256": init_weights_sha,
            "loadedKeysCount": len(loaded_keys),
            "freshKeysCount": len(fresh_keys),
            "unexpectedKeysCount": len(unexpected_keys),
            "paramExactEqualityVerified": warm_info["paramExactEqualityVerified"],
            "preTrainEvalOutputMaxDiff": warm_info["preTrainEvalOutputMaxDiff"],
        },
        "elapsedSec": elapsed,
        "rowsPerSec": round((len(train_ds) * len(history)) / max(0.01, elapsed), 1),
        "parityCasesCount": len(parity_cases),
        "ptFile": "model.pt",
        "onnxFile": onnx_name,
        "history": history,
    }
    training_path = out_dir / "training.json"
    training_path.write_text(json.dumps(summary, indent=2))

    sha_manifest = {
        "model.pt": file_sha256(pt_path),
        onnx_name: file_sha256(onnx_path),
        "config.json": file_sha256(config_path),
        "schema.json": file_sha256(schema_path),
        "parity.json": file_sha256(parity_path),
        "training.json": file_sha256(training_path),
        "dataset.npz": file_sha256(dataset_path),
    }
    (out_dir / "sha256-manifest.json").write_text(json.dumps(sha_manifest, indent=2))

    print(
        f"DONE mode={mode} onnx={onnx_path} bestEpoch={best_epoch}/{len(history)} "
        f"bestValLoss={best_val_loss:.4f} elapsed={elapsed}s rowsPerSec={summary['rowsPerSec']} "
        f"parityCases={len(parity_cases)} gpu={gpu_name}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=os.environ.get("DATASET", "/content/dataset.npz"))
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/content/out"))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("EPOCHS", "25")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "256")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "710950")))
    parser.add_argument("--mode", default=os.environ.get("MODE", "search"))
    parser.add_argument("--init-weights", default=os.environ.get("INIT_WEIGHTS", ""))
    parser.add_argument("--warm-start-all", action="store_true", default=os.environ.get("WARM_START_ALL", "0") == "1")
    parser.add_argument("--human-anchor-dataset", default=os.environ.get("HUMAN_ANCHOR_DATASET", ""))
    parser.add_argument("--human-anchor-frac", type=float, default=float(os.environ.get("HUMAN_ANCHOR_FRAC", "0.0")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("LR", "1e-3")))
    parser.add_argument("--weight-decay", type=float, default=float(os.environ.get("WEIGHT_DECAY", "1e-3")))
    parser.add_argument("--patience", type=int, default=int(os.environ.get("PATIENCE", "5")))
    parser.add_argument("--onnx-name", default=os.environ.get("ONNX_NAME", ""))
    parser.add_argument("--pack-manifest", default=os.environ.get("PACK_MANIFEST", ""))
    parser.add_argument("--d-model", type=int, default=int(os.environ.get("D_MODEL", "128")))
    parser.add_argument("--nhead", type=int, default=int(os.environ.get("NHEAD", "4")))
    parser.add_argument("--num-layers", type=int, default=int(os.environ.get("NUM_LAYERS", "2")))
    parser.add_argument("--dropout", type=float, default=float(os.environ.get("DROPOUT", "0.1")))
    parser.add_argument("--value-weight", type=float, default=float(os.environ.get("VALUE_WEIGHT", "0.5")))
    parser.add_argument("--reply-weight", type=float, default=float(os.environ.get("REPLY_WEIGHT", "0.25")))
    args, _ = parser.parse_known_args()
    train(
        Path(args.dataset),
        Path(args.out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        mode=args.mode,
        init_weights=Path(args.init_weights) if args.init_weights else None,
        warm_start_all=args.warm_start_all,
        human_anchor_path=Path(args.human_anchor_dataset) if args.human_anchor_dataset else None,
        human_anchor_frac=args.human_anchor_frac,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        onnx_name=args.onnx_name if args.onnx_name else None,
        pack_manifest_path=Path(args.pack_manifest) if args.pack_manifest else None,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        value_weight=args.value_weight,
        reply_weight=args.reply_weight,
    )
