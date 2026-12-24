"""Regression tests preventing accidental policy-head reinitialization during RL warm-start."""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import torch

_LOCAL_MOD = Path(__file__).resolve().parent.parent / "scripts" / "colab-train-gen5.py"
MODULE_PATH = _LOCAL_MOD if _LOCAL_MOD.exists() else Path("/content/colab-train-gen5.py")
spec = importlib.util.spec_from_file_location("colab_train_gen5", MODULE_PATH)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _make_sample_batch(batch_size: int = 8) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(42)
    ent = torch.randn(batch_size, mod.ENTITY_COUNT, mod.ENTITY_DIM, generator=g)
    glob = torch.randn(batch_size, mod.GLOBAL_DIM, generator=g)
    act = torch.randn(batch_size, mod.MAX_ACTIONS, mod.ACTION_DIM, generator=g)
    msk = torch.zeros(batch_size, mod.MAX_ACTIONS)
    msk[:, :6] = 1.0
    return (ent, glob, act, msk)


def test_warm_start_all_loads_all_70_keys_and_matches_eval_outputs() -> None:
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "parent.pt"
        torch.manual_seed(101)
        parent = mod.Gen5EntityNet()
        torch.save(parent.state_dict(), ckpt_path)

        # Freshly initialized child with a different seed must become bit-identical to parent
        torch.manual_seed(999)
        child = mod.Gen5EntityNet()
        sample = _make_sample_batch()

        info = mod.apply_warm_start(child, ckpt_path, warm_start_all=True, device=device, sample_batch=sample)
        assert info["mode"] == "all_strict"
        assert len(info["loadedKeys"]) == 70
        assert len(info["freshKeys"]) == 0
        assert len(info["unexpectedKeys"]) == 0
        assert info["paramExactEqualityVerified"] is True
        assert info["preTrainEvalOutputMaxDiff"] == 0.0

        # Confirm policy head & action cross-attention keys specifically match parent
        parent_sd = parent.state_dict()
        child_sd = child.state_dict()
        policy_keys = [
            k for k in parent_sd if k.startswith(("policy_head.", "action_enc.", "action_norm.", "action_cross."))
        ]
        assert len(policy_keys) == 20
        for k in policy_keys:
            assert torch.equal(parent_sd[k], child_sd[k]), f"Policy key reset: {k}"

        # Confirm identical eval-mode outputs
        parent.eval()
        child.eval()
        with torch.no_grad():
            p_out = mod.Gen5FullExport(parent)(*sample)
            c_out = mod.Gen5FullExport(child)(*sample)
            for i in range(3):
                assert torch.equal(p_out[i], c_out[i])


def test_warm_start_all_rejects_missing_or_unexpected_keys() -> None:
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "broken.pt"
        parent = mod.Gen5EntityNet()
        sd = dict(parent.state_dict())
        del sd["policy_head.3.weight"]
        torch.save(sd, ckpt_path)

        child = mod.Gen5EntityNet()
        try:
            mod.apply_warm_start(child, ckpt_path, warm_start_all=True, device=device)
            raise AssertionError("Expected RuntimeError on missing policy key")
        except RuntimeError as exc:
            assert "policy_head.3.weight" in str(exc)


def test_real_clean_v0_checkpoint_loads_strictly_if_present() -> None:
    local_ckpt = Path(__file__).resolve().parent.parent / "data" / "models" / "gen5-entity-clean-v0" / "model.pt"
    ckpt = local_ckpt if local_ckpt.exists() else Path("/content/clean_v0_model.pt")
    if not ckpt.exists():
        return
    device = torch.device("cpu")
    child = mod.Gen5EntityNet()
    sample = _make_sample_batch()
    info = mod.apply_warm_start(child, ckpt, warm_start_all=True, device=device, sample_batch=sample)
    assert len(info["loadedKeys"]) == 70
    assert len(info["freshKeys"]) == 0
    assert info["paramExactEqualityVerified"] is True
    assert info["preTrainEvalOutputMaxDiff"] == 0.0


if __name__ == "__main__":
    test_warm_start_all_loads_all_70_keys_and_matches_eval_outputs()
    test_warm_start_all_rejects_missing_or_unexpected_keys()
    test_real_clean_v0_checkpoint_loads_strictly_if_present()
    print("ALL_WARM_START_TESTS_PASSED")
