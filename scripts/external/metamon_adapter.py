#!/usr/bin/env python3
"""Raw Showdown protocol JSONL adapter for UT-Austin-RPL/metamon (Kadabra3 / Kakuna).

Loads the requested pretrained AMAGO model once (MPS on Apple Silicon if
available, else CPU), maintains exact MetamonBackendBattle + recurrent hidden
state across turns, and speaks newline-delimited JSON on stdin/stdout with all
logs redirected to stderr.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "runs" / "external" / "metamon-cache"
os.environ.setdefault("METAMON_CACHE_DIR", str(CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Redirect noisy library stdout messages during import/init to stderr.
with contextlib.redirect_stdout(sys.stderr):
    from metamon.env.metamon_battle import MetamonBackendBattle, PokeAgentBackendBattle  # noqa: E402
    from metamon.interface import UniversalAction, UniversalState  # noqa: E402
    from metamon.rl.pretrained import get_pretrained_model  # noqa: E402


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


class MetamonSession:
    def __init__(self, model_name: str, device_pref: str) -> None:
        self.model_name = model_name
        if device_pref == "auto":
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device_pref)

        with contextlib.redirect_stdout(sys.stderr):
            import amago.envs.amago_env as _amago_env
            import amago.nets.transformer as _amago_tformer
            _amago_env.SequenceWrapper.random_traj_length = lambda self: None
            pretrained = get_pretrained_model(model_name)
            # FlashAttention is CUDA-only; replace its init/forward in-place with exact
            # PyTorch windowed causal attention so gin configs & checkpoints load verbatim on MPS/CPU.
            _orig_fa_cls = _amago_tformer.FlashAttention
            def _fa_init(self_fa, causal: bool, dropout: float, window_size: tuple[int, int] = (-1, -1)):
                _amago_tformer.SelfAttention.__init__(self_fa, causal=causal, dropout=dropout)
                self_fa.window_size = window_size
            @torch.compiler.disable
            def _fa_forward(self_fa, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
                queries, keys, values = torch.unbind(qkv, dim=2)
                B, L, H, E = queries.shape
                scale = E ** -0.5
                win_left = self_fa.window_size[0] if self_fa.window_size else -1
                if key_cache is None or val_cache is None or cache_seqlens is None:
                    scores = torch.einsum("blhe,bshe->bhls", queries, keys) * scale
                    if self_fa.causal:
                        idx = torch.arange(L, device=qkv.device)
                        future = idx[None, :] > idx[:, None]
                        if win_left >= 0:
                            future = future | ((idx[:, None] - idx[None, :]) > win_left)
                        scores = scores.masked_fill(future[None, None, :, :], float("-inf"))
                    attn = torch.softmax(scores, dim=-1)
                    return torch.einsum("bhls,bshd->blhd", attn, values)
                # Cached single-step inference (L == 1).
                cache_idxs = torch.arange(key_cache.shape[0], device=key_cache.device)
                key_cache[cache_idxs, cache_seqlens] = keys[:, 0].to(key_cache.dtype)
                val_cache[cache_idxs, cache_seqlens] = values[:, 0].to(val_cache.dtype)
                end = cache_seqlens + 1
                max_len = int(end.max().item())
                k_c = torch.nan_to_num(key_cache[:, :max_len].to(queries.dtype))
                v_c = torch.nan_to_num(val_cache[:, :max_len].to(queries.dtype))
                scores = torch.einsum("blhe,bshe->bsh", queries, k_c) * scale
                pos = torch.arange(max_len, device=cache_seqlens.device)[None, :]
                invalid = pos >= end[:, None]
                if win_left >= 0:
                    invalid = invalid | ((cache_seqlens[:, None] - pos) > win_left)
                scores = scores.masked_fill(invalid[:, :, None], float("-inf"))
                attn = torch.softmax(scores, dim=1)
                return torch.einsum("bsh,bshd->bhd", attn, v_c).unsqueeze(1)
            _orig_fa_cls.__init__ = _fa_init
            _orig_fa_cls.forward = _fa_forward
            pretrained = get_pretrained_model(model_name)
            self.obs_space = pretrained.observation_space
            self.action_space = pretrained.action_space
            self.battle_backend = getattr(pretrained, "battle_backend", "metamon")
            exp = pretrained.initialize_agent(log=False, action_temperature=1.0)
            self.policy = exp.policy.to(self.device)
            self.policy.eval()

        self.logger = logging.getLogger(f"metamon-{model_name}")
        self.logger.setLevel(logging.WARNING)
        self.battle: MetamonBackendBattle | None = None
        self.hidden_state = None
        self.time_idx = 0
        self.last_action_idx = 0
        self.rl2_dim = int(self.action_space.gym_space.n) + 1

    def init_battle(self, battle_id: str, side: str, username: str) -> None:
        cls = PokeAgentBackendBattle if self.battle_backend == "pokeagent" else MetamonBackendBattle
        self.battle = cls(
            battle_tag=battle_id,
            username=username,
            logger=self.logger,
            save_replays=False,
            gen=9,
        )
        self.battle._player_role = side
        self.obs_space.reset()
        self.hidden_state = self.policy.init_hidden_state(1, self.device)
        self.time_idx = 0
        self.last_action_idx = 0

    def feed_line(self, line: str) -> None:
        if self.battle is None or not line.startswith("|"):
            return
        try:
            self.battle.parse_message(line.split("|"))
        except Exception as exc:
            sys.stderr.write(f"[metamon] parse_message warning on {line[:80]}: {exc}\n")

    def _build_rl2(self) -> torch.Tensor:
        # AMAGO rl2s shape: (B, L, d_action + 1) = [one_hot(prev_action), prev_reward]
        arr = np.zeros((1, 1, self.rl2_dim), dtype=np.float32)
        if self.time_idx > 0 and 0 <= self.last_action_idx < self.rl2_dim - 1:
            arr[0, 0, self.last_action_idx] = 1.0
        return torch.from_numpy(arr).to(self.device)

    def _order_to_choice(self, order, legal_choices: list[str], request: dict) -> str | None:
        if order is None:
            return None
        msg = getattr(order, "message", None)
        if not msg:
            return None
        cleaned = msg.strip()
        if cleaned.startswith("/choose "):
            cleaned = cleaned[len("/choose ") :]
        elif cleaned.startswith("/"):
            cleaned = cleaned[1:]
        if cleaned in legal_choices:
            return cleaned
        def _norm(s: str) -> str:
            return "".join(ch for ch in s.lower() if ch.isalnum())
        if cleaned.startswith("move "):
            parts = cleaned[len("move ") :].split()
            move_token = _norm(parts[0])
            is_tera = "terastallize" in parts[1:] or "tera" in parts[1:]
            active_moves = (request.get("active") or [{}])[0].get("moves") or []
            for idx, m in enumerate(active_moves, start=1):
                if _norm(str(m.get("id", ""))) == move_token or _norm(str(m.get("move", ""))) == move_token:
                    cand = f"move {idx} terastallize" if is_tera else f"move {idx}"
                    if cand in legal_choices:
                        return cand
        elif cleaned.startswith("switch "):
            target = _norm(cleaned[len("switch ") :])
            side_pokemon = (request.get("side") or {}).get("pokemon") or []
            for idx, p in enumerate(side_pokemon, start=1):
                species = str(p.get("details", "")).split(",")[0]
                if _norm(species) == target:
                    cand = f"switch {idx}"
                    if cand in legal_choices:
                        return cand
        for c in legal_choices:
            if c.replace(" ", "") == cleaned.replace(" ", ""):
                return c
        return None

    def choose(self, request: dict, legal_choices: list[str]) -> dict:
        battle = self.battle
        if battle is None:
            return {"choice": legal_choices[0] if legal_choices else "default", "fallback": True, "reason": "no-battle"}

        try:
            battle.parse_request(request)
        except Exception as exc:
            sys.stderr.write(f"[metamon] parse_request warning: {exc}\n")

        if request.get("teamPreview"):
            # Metamon's default policy models focus on battle turns; keep deterministic lead fallback
            # unless an explicit teamPreview model is attached (and flag it explicitly).
            return {"choice": legal_choices[0], "fallback": False, "teamPreviewDefault": True}

        if len(legal_choices) == 1:
            return {"choice": legal_choices[0], "fallback": False, "onlyLegal": True}

        try:
            state = UniversalState.from_Battle(battle)
            obs_np = self.obs_space.state_to_obs(state)
            legal_actions = UniversalAction.definitely_valid_actions(state=state, battle=battle)
            legal_idxs = [
                self.action_space.action_to_agent_output(state=state, action=a)
                for a in legal_actions
            ]
            n_act = int(self.action_space.gym_space.n)
            illegal_mask = np.ones((n_act,), dtype=bool)
            for idx in legal_idxs:
                if 0 <= idx < n_act:
                    illegal_mask[idx] = False
            obs_np["illegal_actions"] = illegal_mask

            obs_t = {}
            for k, v in obs_np.items():
                arr = np.asarray(v)
                if arr.dtype == np.bool_:
                    t = torch.from_numpy(arr)
                elif np.issubdtype(arr.dtype, np.integer):
                    t = torch.from_numpy(arr.astype(np.int64))
                else:
                    t = torch.from_numpy(arr.astype(np.float32))
                obs_t[k] = t.unsqueeze(0).unsqueeze(0).to(self.device)

            rl2s = self._build_rl2()
            time_idxs = torch.tensor([[[self.time_idx]]], dtype=torch.long, device=self.device)
            with torch.no_grad():
                actions, self.hidden_state = self.policy.get_actions(
                    obs=obs_t,
                    rl2s=rl2s,
                    time_idxs=time_idxs,
                    hidden_state=self.hidden_state,
                    sample=False,
                )
            action_idx = int(actions.reshape(-1)[0].item())
            self.last_action_idx = action_idx
            self.time_idx += 1

            u_action = self.action_space.agent_output_to_action(state=state, agent_output=action_idx)
            order = u_action.to_BattleOrder(battle)
            mapped = self._order_to_choice(order, legal_choices, request)
            if mapped is not None:
                return {"choice": mapped, "fallback": False, "actionIdx": action_idx}

            # Try matching legal UniversalAction fallbacks cleanly if the agent index collided.
            return {
                "choice": legal_choices[0],
                "fallback": True,
                "reason": f"unmapped:{action_idx}:{getattr(order, 'message', None)}",
            }
        except Exception as exc:
            import traceback
            sys.stderr.write(f"[metamon] choose error: {exc}\n{traceback.format_exc()}\n")
            return {"choice": legal_choices[0], "fallback": True, "reason": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["Kadabra3", "Kakuna"])
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()

    session = MetamonSession(args.model, args.device)
    emit({"ready": True, "engine": f"metamon-{args.model.lower()}", "device": str(session.device)})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind == "init":
            session.init_battle(msg["battleId"], msg["side"], msg.get("username", args.model))
            emit({"ok": True})
        elif kind == "line":
            session.feed_line(msg["line"])
        elif kind == "choose":
            emit(session.choose(msg["request"], msg.get("legalChoices", [])))
        elif kind == "end":
            session.battle = None
            session.hidden_state = None
            emit({"ok": True})
        elif kind == "ping":
            emit({"pong": True})
        else:
            emit({"error": f"unknown-type:{kind}"})


if __name__ == "__main__":
    main()
