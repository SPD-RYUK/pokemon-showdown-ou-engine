"""Tests for independent per-head masked losses (v2-human vs v2-search)."""
import importlib.util
from pathlib import Path

import numpy as np


def numpy_masked_mean(per_row_loss: np.ndarray, mask: np.ndarray) -> float:
    denom = max(1.0, float(mask.sum()))
    if float(mask.sum()) == 0.0:
        return 0.0
    return float((per_row_loss * mask).sum() / denom)


def test_numpy_masked_loss_normalization():
    losses = np.array([1.2, 0.5, 2.4, 0.9], dtype=np.float32)
    assert numpy_masked_mean(losses, np.zeros(4, dtype=np.float32)) == 0.0
    m = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    assert abs(numpy_masked_mean(losses, m) - 1.8) < 1e-6


def test_torch_zero_gradients_if_available():
    try:
        import torch
    except ImportError:
        print("torch not installed locally; skipping autograd test (runs on Colab T4)")
        return

    spec = importlib.util.spec_from_file_location("colab_train_gen5", Path("scripts/colab-train-gen5.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(7)
    model = mod.Gen5EntityNet()
    b, n = 8, 6
    ent = torch.randn(b, 12, 42)
    glob = torch.randn(b, 42)
    act = torch.randn(b, n, 42)
    msk = torch.ones(b, n)
    pol = torch.softmax(torch.randn(b, n), dim=-1)
    val = torch.tensor([1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 1.0, 0.0])
    rep = torch.zeros(b, 3)

    pol_mask = torch.zeros(b)
    val_mask = torch.ones(b)
    rep_mask = torch.ones(b)

    model.zero_grad()
    loss, kl, bce, rep_loss = mod.compute_masked_losses(
        model, ent, glob, act, msk, pol, val, rep, pol_mask, val_mask, rep_mask
    )
    assert torch.isfinite(loss)
    assert float(kl.item()) == 0.0
    assert float(bce.item()) > 0.0
    assert float(rep_loss.item()) > 0.0
    loss.backward()

    for name, p in model.named_parameters():
        if name.startswith(("policy_head.", "action_enc.", "action_norm.", "action_cross.")):
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"non-zero grad on {name}"
        if name.startswith(("value_head.", "reply_head.")):
            assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"zero grad on {name}"


if __name__ == "__main__":
    test_numpy_masked_loss_normalization()
    test_torch_zero_gradients_if_available()
    print("test_gen5_masked_loss: PASS")
