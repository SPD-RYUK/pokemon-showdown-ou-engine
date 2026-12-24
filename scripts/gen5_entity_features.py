"""Independent Python gen5-entity-v2 feature encoder for cross-language parity."""
import json
import math
import re
import sys
from typing import Any

import numpy as np

SCHEMA_VERSION = "gen5-entity-v2"
ENTITY_COUNT = 12
ENTITY_DIM = 42
GLOBAL_DIM = 42
ACTION_DIM = 42

TYPES = [
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground",
    "Flying", "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy",
]
TYPE_INDEX = {t.lower(): i for i, t in enumerate(TYPES)}
STATUS_KEYS = ["brn", "par", "psn", "tox", "slp", "frz"]
STATUS_INDEX = {s: i for i, s in enumerate(STATUS_KEYS)}

SETUP_MOVES = {
    "calmmind", "swordsdance", "nastyplot", "dragondance", "quiverdance", "bulkup",
    "coil", "shellsmash", "workup", "tailglow", "victorydance", "bellydrum",
    "irondefense", "agility", "tidyup", "growth", "shiftgear", "clangoroussoul",
    "filletaway", "noretreat", "curse",
}
PIVOT_MOVES = {
    "uturn", "voltswitch", "flipturn", "partingshot", "chillyreception",
    "teleport", "shedtail", "batonpass",
}
RECOVERY_MOVES = {
    "recover", "roost", "softboiled", "slackoff", "milkdrink", "moonlight",
    "morningsun", "synthesis", "shoreup", "wish", "rest", "strengthsap",
    "drainpunch", "gigadrain", "hornleech", "leechlife", "bitterblade", "matchagotcha",
}
HAZARD_SET_MOVES = {"stealthrock", "spikes", "toxicspikes", "stickyweb", "ceaselessedge", "stoneaxe"}
HAZARD_REMOVE_MOVES = {"rapidspin", "defog", "courtchange", "mortalspin", "tidyup"}
PROTECT_MOVES = {"protect", "detect", "kingsshield", "spikyshield", "banefulbunker", "silktrap", "burningbulwark", "endure"}
CHOICE_ITEMS = {"choiceband", "choicespecs", "choicescarf"}
BOOTS_OR_LEFTIES = {"heavydutyboots", "leftovers", "blacksludge"}


def to_id(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def clip(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return max(lo, min(hi, float(v)))


def eff_scaled(eff: float) -> float:
    if not math.isfinite(eff) or eff <= 0.0:
        return -1.0
    return clip(math.log2(eff) / 2.0, -1.0, 1.0)


def effective_types_for(species_id: str, terastallized: bool, tera_type: str, dex: dict[str, Any]) -> list[str]:
    if terastallized and tera_type:
        tid = to_id(tera_type)
        if tid and tid not in ("typeless", "none"):
            return [tera_type]
    sp = dex["species"].get(species_id)
    return list(sp["types"]) if sp else ["Normal"]


def type_mult(move_type: str, defender_types: list[str], chart: dict[str, dict[str, float]]) -> float:
    row = chart.get(to_id(move_type), {})
    mult = 1.0
    for dt in defender_types:
        m = row.get(to_id(dt), 1.0)
        if m == 0.0:
            return 0.0
        mult *= m
    return mult


def encode_entities_and_global(
    raw_entities: list[dict[str, Any]],
    raw_global: dict[str, Any],
    raw_actions: list[dict[str, Any]],
    dex: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entities = np.zeros((ENTITY_COUNT, ENTITY_DIM), dtype=np.float32)
    glob = np.zeros((GLOBAL_DIM,), dtype=np.float32)
    actions = np.zeros((len(raw_actions), ACTION_DIM), dtype=np.float32)

    norm_ents = []
    for i in range(ENTITY_COUNT):
        e = raw_entities[i] if i < len(raw_entities) else None
        if not e or not to_id(e.get("species")) or to_id(e.get("species")) == "none":
            norm_ents.append({"present": False, "isOwn": i < 6, "effectiveTypes": [], "speciesId": "", "terastallized": False, "alive": False, "hpFrac": 0.0, "status": ""})
            continue
        sp_id = to_id(e["species"])
        st = to_id(e.get("status"))
        st = {"burn": "brn", "paralyze": "par", "poison": "psn", "toxic": "tox", "sleep": "slp", "freeze": "frz"}.get(st, "" if st == "none" else st)
        eff_types = effective_types_for(sp_id, bool(e.get("terastallized")), str(e.get("teraType") or ""), dex)
        known = bool(e.get("knownMask", bool(e.get("isOwn"))))
        item_id = to_id(e.get("item"))
        moves = [to_id(m) for m in (e.get("moves") or []) if to_id(m) and to_id(m) != "none"]
        alive = bool(e.get("alive"))
        hp_frac = clip(float(e.get("hpFrac", 0.0)), 0.0, 1.0)

        entities[i, 0] = 1.0
        entities[i, 1] = 1.0 if e.get("isOwn") else 0.0
        entities[i, 2] = 1.0 if e.get("isActive") else 0.0
        entities[i, 3] = 1.0 if alive else 0.0
        entities[i, 4] = np.float32(hp_frac)
        entities[i, 5] = 1.0 if e.get("terastallized") else 0.0
        entities[i, 6] = 1.0 if known else 0.0
        if st in STATUS_INDEX:
            entities[i, 7 + STATUS_INDEX[st]] = 1.0
        for t in eff_types:
            ti = TYPE_INDEX.get(to_id(t))
            if ti is not None:
                entities[i, 13 + ti] = 1.0
        sp = dex["species"].get(sp_id)
        if sp:
            bs = sp["baseStats"]
            entities[i, 31] = np.float32(clip(bs["hp"] / 200.0, 0.0, 2.0))
            entities[i, 32] = np.float32(clip(bs["atk"] / 200.0, 0.0, 2.0))
            entities[i, 33] = np.float32(clip(bs["def"] / 200.0, 0.0, 2.0))
            entities[i, 34] = np.float32(clip(bs["spa"] / 200.0, 0.0, 2.0))
            entities[i, 35] = np.float32(clip(bs["spd"] / 200.0, 0.0, 2.0))
            entities[i, 36] = np.float32(clip(bs["spe"] / 200.0, 0.0, 2.0))
        entities[i, 37] = 1.0 if (item_id and item_id != "none") else 0.0
        entities[i, 38] = 1.0 if item_id in CHOICE_ITEMS else 0.0
        entities[i, 39] = 1.0 if item_id in BOOTS_OR_LEFTIES else 0.0
        entities[i, 40] = 1.0 if any(m in RECOVERY_MOVES for m in moves) else 0.0
        entities[i, 41] = 1.0 if any(m in SETUP_MOVES for m in moves) else 0.0
        norm_ents.append({
            "present": True,
            "isOwn": bool(e.get("isOwn")),
            "isActive": bool(e.get("isActive")),
            "speciesId": sp_id,
            "terastallized": bool(e.get("terastallized")),
            "teraType": str(e.get("teraType") or ""),
            "effectiveTypes": eff_types,
            "alive": alive,
            "hpFrac": hp_frac,
            "status": st,
        })

    w = to_id(raw_global.get("weather"))
    if w in ("sun", "sunnyday", "harshsun", "desolateland"):
        glob[0] = 1.0
    elif w in ("rain", "raindance", "heavyrain", "primordialsea"):
        glob[1] = 1.0
    elif w in ("sand", "sandstorm"):
        glob[2] = 1.0
    elif w in ("snow", "snowscape", "hail"):
        glob[3] = 1.0
    else:
        glob[4] = 1.0
    glob[5] = 1.0 if raw_global.get("weatherActive") else 0.0

    tr = to_id(raw_global.get("terrain"))
    if tr.startswith("electric"):
        glob[6] = 1.0
    elif tr.startswith("grassy"):
        glob[7] = 1.0
    elif tr.startswith("misty"):
        glob[8] = 1.0
    elif tr.startswith("psychic"):
        glob[9] = 1.0
    else:
        glob[10] = 1.0
    glob[11] = 1.0 if raw_global.get("terrainActive") else 0.0
    glob[12] = 1.0 if raw_global.get("trickRoom") else 0.0
    glob[13] = 0.0

    for side_key, base in [("own", 14), ("opp", 28)]:
        s = raw_global[side_key]
        glob[base + 0] = np.float32(clip(1.0 if s.get("stealthRock", 0) > 0 else 0.0, 0.0, 1.0))
        glob[base + 1] = np.float32(clip(float(s.get("spikes", 0)) / 3.0, 0.0, 1.0))
        glob[base + 2] = np.float32(clip(float(s.get("toxicSpikes", 0)) / 2.0, 0.0, 1.0))
        glob[base + 3] = np.float32(clip(1.0 if s.get("stickyWeb", 0) > 0 else 0.0, 0.0, 1.0))
        glob[base + 4] = np.float32(clip(1.0 if s.get("reflect", 0) > 0 else 0.0, 0.0, 1.0))
        glob[base + 5] = np.float32(clip(1.0 if s.get("lightScreen", 0) > 0 else 0.0, 0.0, 1.0))
        glob[base + 6] = np.float32(clip(1.0 if s.get("auroraVeil", 0) > 0 else 0.0, 0.0, 1.0))
        glob[base + 7] = np.float32(clip(1.0 if s.get("tailwind", 0) > 0 else 0.0, 0.0, 1.0))
        glob[base + 8] = 1.0 if s.get("forceSwitch") else 0.0
        boosts = s.get("boosts") or [0, 0, 0, 0, 0]
        for bi in range(5):
            glob[base + 9 + bi] = np.float32(clip(float(boosts[bi]) / 6.0, -1.0, 1.0))

    own_active = next((x for x in norm_ents if x["isOwn"] and x.get("isActive")), norm_ents[0])
    opp_active = next((x for x in norm_ents if not x["isOwn"] and x.get("isActive")), norm_ents[6])
    opp_types = opp_active["effectiveTypes"] if opp_active["present"] else []
    chart = dex["chart"]

    for idx, act in enumerate(raw_actions):
        kind = act.get("kind")
        if kind in ("move", "moveTera"):
            mid = to_id(act.get("moveId"))
            mv = dex["moves"].get(mid)
            move_type = mv["type"] if mv else "Normal"
            cat = mv["category"] if mv else "Status"
            is_tera = kind == "moveTera" or bool(act.get("tera"))
            actor_sp = dex["species"].get(own_active["speciesId"])
            orig_types = list(actor_sp["types"]) if actor_sp else []
            curr_types = effective_types_for(
                own_active["speciesId"],
                own_active["terastallized"] or is_tera,
                str(act.get("teraType") or own_active.get("teraType") or ""),
                dex,
            )
            is_stab = move_type in orig_types or move_type in curr_types
            actions[idx, 0] = 1.0
            actions[idx, 1] = 1.0 if is_tera else 0.0
            actions[idx, 3] = 1.0 if cat == "Physical" else 0.0
            actions[idx, 4] = 1.0 if cat == "Special" else 0.0
            actions[idx, 5] = 1.0 if cat == "Status" else 0.0
            actions[idx, 6] = np.float32(clip((mv["basePower"] if mv else 0) / 150.0, 0.0, 2.0))
            actions[idx, 7] = np.float32(clip((mv["priority"] if mv else 0) / 5.0, -1.0, 1.0))
            acc = 1.0 if (mv and mv["accuracy"] is True) else clip(((mv["accuracy"] if mv else 100) or 100) / 100.0, 0.0, 1.0)
            actions[idx, 8] = np.float32(acc)
            actions[idx, 9] = 1.0 if is_stab else 0.0
            actions[idx, 10] = 1.0 if mid in SETUP_MOVES else 0.0
            actions[idx, 11] = 1.0 if mid in PIVOT_MOVES else 0.0
            actions[idx, 12] = 1.0 if mid in RECOVERY_MOVES else 0.0
            actions[idx, 13] = 1.0 if mid in HAZARD_SET_MOVES else 0.0
            actions[idx, 14] = 1.0 if mid in HAZARD_REMOVE_MOVES else 0.0
            actions[idx, 15] = 1.0 if mid in PROTECT_MOVES else 0.0
            actions[idx, 16] = 1.0 if (mv and mv.get("hasStatus")) else 0.0
            if cat != "Status" and opp_types:
                eff = type_mult(move_type, opp_types, chart)
                actions[idx, 17] = np.float32(eff_scaled(eff))
                actions[idx, 18] = 1.0 if eff == 0.0 else 0.0
            ti = TYPE_INDEX.get(to_id(move_type))
            if ti is not None:
                actions[idx, 19 + ti] = 1.0
        elif kind == "switch":
            want = to_id(act.get("species"))
            tgt = next((x for x in norm_ents if x["isOwn"] and x["speciesId"] == want), {"effectiveTypes": [], "hpFrac": 0.0, "alive": False, "status": ""})
            actions[idx, 2] = 1.0
            for t in tgt["effectiveTypes"]:
                ti = TYPE_INDEX.get(to_id(t))
                if ti is not None:
                    actions[idx, 19 + ti] = 1.0
            actions[idx, 37] = np.float32(clip(tgt["hpFrac"], 0.0, 1.0))
            actions[idx, 38] = 1.0 if tgt["alive"] else 0.0
            actions[idx, 39] = 1.0 if (tgt["status"] and tgt["status"] not in ("none", "fnt")) else 0.0
            if opp_types and tgt["effectiveTypes"]:
                best_off = max(type_mult(t, opp_types, chart) for t in tgt["effectiveTypes"])
                worst_def = max(type_mult(ot, tgt["effectiveTypes"], chart) for ot in opp_types)
                actions[idx, 40] = np.float32(eff_scaled(best_off))
                actions[idx, 41] = np.float32(eff_scaled(worst_def))

    return entities, glob, actions


if __name__ == "__main__":
    payload = json.loads(sys.stdin.read())
    dex = payload["dex"]
    out = []
    for case in payload["cases"]:
        e, g, a = encode_entities_and_global(case["entities"], case["global"], case["actions"], dex)
        out.append({"entities": e.reshape(-1).tolist(), "global": g.tolist(), "actions": a.reshape(-1).tolist()})
    print(json.dumps(out))
