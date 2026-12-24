#!/usr/bin/env python3
"""Raw Showdown protocol JSONL adapter for pmariglia/foul-play (zero-leakage).

Communicates over stdin/stdout with newline-delimited JSON while keeping all
logging on stderr. Drives Foul Play's native Battle/protocol/SmogonSets/
TeamDatasets/poke-engine MCTS pipeline directly from Showdown per-seat lines.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FP_DIR = ROOT / "data" / "runs" / "external" / "foul-play"
sys.path.insert(0, str(FP_DIR))

# Route all logging to stderr so stdout stays strictly valid JSONL.
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

from fp import constants  # noqa: E402
from fp.battle.protocol import process_battle_updates  # noqa: E402
from fp.battle.state import Battle, LastUsedMove, Pokemon  # noqa: E402
from fp.config import FoulPlayConfig, SaveReplay  # noqa: E402
from fp.format_spec import FormatSpec  # noqa: E402
from fp.modes.base import format_decision  # noqa: E402
from fp.modes.standard_battle import StandardBattleMode  # noqa: E402
from fp.search.main import find_best_move  # noqa: E402


def configure_foul_play(search_time_ms: int, fmt: str) -> None:
    FoulPlayConfig.websocket_uri = ""
    FoulPlayConfig.username = "FoulPlayGauntlet"
    FoulPlayConfig.password = None
    FoulPlayConfig.user_id = "foulplaygauntlet"
    FoulPlayConfig.avatar = None
    FoulPlayConfig.pokemon_format = fmt
    FoulPlayConfig.smogon_stats = None
    FoulPlayConfig.search_time_ms = search_time_ms
    FoulPlayConfig.parallelism = 1
    FoulPlayConfig.team_preview_search_time_ms = search_time_ms
    FoulPlayConfig.team_preview_search_parallelism = 1
    FoulPlayConfig.search_threads = 1
    FoulPlayConfig.run_count = 1
    FoulPlayConfig.team_name = fmt
    FoulPlayConfig.team_list = None
    FoulPlayConfig.user_to_challenge = None
    FoulPlayConfig.save_replay = SaveReplay.never
    FoulPlayConfig.room_name = None
    FoulPlayConfig.log_level = "WARNING"
    FoulPlayConfig.log_to_file = False


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _norm_id(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def to_showdown_choice(battle_copy: Battle, best_move: str, team_preview: bool, request: dict, legal_choices: list[str]) -> str:
    msg, _rqid = format_decision(battle_copy, best_move)
    if team_preview:
        choice_digit = int(msg.split()[-1])
        single = f"team {choice_digit}"
        if single in legal_choices:
            return single
        size_of_team = len(battle_copy.user.reserve) + 1
        rest = [str(i) for i in range(1, size_of_team) if i != choice_digit]
        return f"team {choice_digit}{''.join(rest)}"
    if msg.startswith("/switch "):
        return msg.lstrip("/")
    if msg.startswith("/choose move "):
        body = msg[len("/choose move ") :].strip()
        parts = body.split()
        move_token = _norm_id(parts[0])
        is_tera = "terastallize" in parts[1:]
        active_moves = (request.get("active") or [{}])[0].get("moves") or []
        for idx, m in enumerate(active_moves, start=1):
            if _norm_id(str(m.get("id", ""))) == move_token or _norm_id(str(m.get("move", ""))) == move_token:
                return f"move {idx} terastallize" if is_tera else f"move {idx}"
        return f"move {body}"
    if msg.startswith("/choose "):
        return msg[len("/choose ") :]
    return msg.lstrip("/")


class FoulPlaySession:
    def __init__(self, fmt: str, search_time_ms: int) -> None:
        self.fmt = fmt
        self.search_time_ms = search_time_ms
        configure_foul_play(search_time_ms, fmt)
        # Change cwd to FP_DIR so Foul Play's relative caches land inside external/foul-play.
        os.chdir(FP_DIR)
        self.mode = StandardBattleMode()
        self.battle: Battle | None = None
        self.initialized = False
        self.opp_preview_pokemon: list[str] = []
        self.pending_lines: list[str] = []
        self.known_species: set[str] = set()

    def init_battle(self, battle_id: str, side: str, opponent_name: str) -> None:
        battle = Battle(battle_id)
        battle.pokemon_format = self.fmt
        spec = FormatSpec.from_format_string(self.fmt)
        battle.generation = spec.generation
        battle.battle_type = spec.battle_type
        battle.mode = self.mode
        battle.user.name = side
        battle.opponent.name = constants.ID_LOOKUP[side]
        battle.opponent.account_name = opponent_name
        self.battle = battle
        self.initialized = False
        self.opp_preview_pokemon = []
        self.pending_lines = []

    def feed_line(self, line: str) -> None:
        battle = self.battle
        if battle is None or not line.startswith("|"):
            return
        parts = line.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if not self.initialized:
            if kind == constants.TEAM_PREVIEW_POKE and len(parts) > 3:
                if parts[2].strip() == battle.opponent.name:
                    self.opp_preview_pokemon.append(parts[3])
            elif kind not in ("player", "gametype", "gen", "tier", "rule", "teamsize", "clearpoke", "teampreview"):
                self.pending_lines.append(line)
            return
        if kind == "turn" and len(parts) > 2:
            try:
                battle.turn = int(parts[2])
            except ValueError:
                pass
        if kind in ("player", "gametype", "gen", "tier", "rule", "teamsize", "clearpoke", "teampreview", "poke"):
            return
        self.pending_lines.append(line)

    def _ensure_datasets(self, species: set[str]) -> None:
        new_species = species - self.known_species
        if not self.known_species:
            self.mode.initialize_team_preview_datasets(self.fmt, species, "")
            self.known_species.update(species)
        elif new_species:
            for name in new_species:
                try:
                    self.mode.smogon_sets.add_new_pokemon(name)
                    self.mode.team_datasets.add_new_pokemon(name)
                    self.known_species.add(name)
                except Exception:
                    pass

    def _fallback_choice(self, legal_choices: list[str]) -> str:
        return legal_choices[0] if legal_choices else "default"

    def choose(self, request: dict, legal_choices: list[str]) -> dict:
        battle = self.battle
        if battle is None:
            return {"choice": self._fallback_choice(legal_choices), "fallback": True, "reason": "no-battle"}

        battle.request_json = request
        battle.rqid = request.get("rqid", battle.rqid)
        battle.force_switch = bool(request.get("forceSwitch"))
        battle.wait = bool(request.get("wait"))
        is_preview = bool(request.get("teamPreview"))

        if not self.initialized:
            battle.user.initialize_first_turn_user_from_json(request)
            if is_preview:
                battle.initialize_team_preview(self.opp_preview_pokemon, self.fmt)
                battle.during_team_preview()
            species = {p.name for p in battle.opponent.reserve + battle.user.reserve}
            if battle.user.active and battle.user.active.name:
                species.add(battle.user.active.name)
            if battle.opponent.active and battle.opponent.active.name:
                species.add(battle.opponent.active.name)
            self._ensure_datasets(species)
            self.initialized = True

        if self.pending_lines:
            battle.msg_list = list(self.pending_lines)
            self.pending_lines.clear()
            if not is_preview:
                process_battle_updates(battle)

        if len(legal_choices) == 1:
            return {"choice": legal_choices[0], "fallback": False, "onlyLegal": True}

        battle_copy = deepcopy(battle)
        if is_preview:
            battle_copy.user.active = Pokemon.get_dummy()
            battle_copy.opponent.active = Pokemon.get_dummy()
            battle_copy.team_preview = True
        else:
            battle_copy.team_preview = False
            battle_copy.user.update_from_request_json(request)

        try:
            best_move = find_best_move(battle_copy)
            choice = to_showdown_choice(battle_copy, best_move, is_preview, request, legal_choices)
            if not is_preview:
                battle.user.last_selected_move = LastUsedMove(
                    battle.user.active.name,
                    best_move.removesuffix("-tera").removesuffix("-mega"),
                    battle.turn,
                )
            else:
                lead_idx = int(choice.split()[1]) - 1
                if 0 <= lead_idx < len(battle.user.reserve):
                    pkmn_name = battle.user.reserve[lead_idx].name
                    battle.user.last_selected_move = LastUsedMove(
                        "teampreview", f"switch {pkmn_name}", battle.turn
                    )
            if legal_choices and choice not in legal_choices:
                # Match Tera / move formatting variations if any.
                norm = choice.replace(" terastallize", " terastallize").strip()
                if norm not in legal_choices:
                    return {
                        "choice": self._fallback_choice(legal_choices),
                        "fallback": True,
                        "reason": f"illegal-mapped:{choice}",
                    }
            return {"choice": choice, "fallback": False}
        except Exception as exc:
            logging.warning("foul-play choose failed: %s", exc)
            return {"choice": self._fallback_choice(legal_choices), "fallback": True, "reason": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", default="gen9ou")
    parser.add_argument("--search-time-ms", type=int, default=1500)
    args = parser.parse_args()

    session = FoulPlaySession(args.format, args.search_time_ms)
    emit({"ready": True, "engine": "foul-play", "searchTimeMs": args.search_time_ms})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind == "init":
            session.init_battle(msg["battleId"], msg["side"], msg.get("opponentName", "Opponent"))
            emit({"ok": True})
        elif kind == "line":
            session.feed_line(msg["line"])
        elif kind == "choose":
            emit(session.choose(msg["request"], msg.get("legalChoices", [])))
        elif kind == "end":
            session.battle = None
            emit({"ok": True})
        elif kind == "ping":
            emit({"pong": True})
        else:
            emit({"error": f"unknown-type:{kind}"})


if __name__ == "__main__":
    main()
