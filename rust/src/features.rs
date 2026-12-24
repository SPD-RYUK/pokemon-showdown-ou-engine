//! Showdown-compatible slot-free state, 12-entity, and legal-action feature encoder
//! over `poke_engine::state::State` (`gen5-rust-entity-v2`).
//!
//! Enforces strict public-only opponent visibility (`PublicVisibility` +
//! `encode_entities_public`) and fail-closed `qualification_issue` checks.

use poke_engine::engine::state::{MoveChoice, PokemonVolatileStatus};
use poke_engine::state::{Move, Pokemon, PokemonIndex, PokemonMoveIndex, Side, State};
use serde_json::{json, Value};

pub const SCHEMA_VERSION: &str = "gen5-rust-entity-v2";

pub fn norm_id(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn move_at<'a>(p: &'a Pokemon, idx: &PokemonMoveIndex) -> &'a Move {
    &p.moves[idx]
}

fn slot_index(idx: &PokemonIndex) -> usize {
    idx.serialize().parse::<usize>().unwrap_or(0)
}

fn move_index_num(idx: &PokemonMoveIndex) -> usize {
    idx.serialize().parse::<usize>().unwrap_or(0)
}

/// Tracks what the opposing player has publicly revealed about one side's 6 slots.
#[derive(Clone, Debug, Default)]
pub struct PublicVisibility {
    pub seen: [bool; 6],
    pub revealed_moves: [Vec<String>; 6],
    pub revealed_item: [bool; 6],
    pub revealed_ability: [bool; 6],
    pub revealed_tera: [bool; 6],
}

impl PublicVisibility {
    pub fn mark_active_seen(&mut self, slot: usize) {
        if slot < 6 {
            self.seen[slot] = true;
        }
    }

    pub fn reveal_move(&mut self, slot: usize, move_id: &str) {
        if slot < 6 {
            self.seen[slot] = true;
            let nid = norm_id(move_id);
            if !nid.is_empty() && nid != "none" && !self.revealed_moves[slot].contains(&nid) {
                self.revealed_moves[slot].push(nid);
            }
        }
    }

    pub fn reveal_tera(&mut self, slot: usize) {
        if slot < 6 {
            self.seen[slot] = true;
            self.revealed_tera[slot] = true;
        }
    }

    pub fn reveal_item(&mut self, slot: usize) {
        if slot < 6 {
            self.seen[slot] = true;
            self.revealed_item[slot] = true;
        }
    }
}

/// Encode one Pokémon entity. When `is_own == false` and `vis` is provided,
/// all unrevealed opponent fields (`item`, `ability`, `moves`, `teraType`) are
/// masked to `"none"` and `knownMask` reflects public visibility.
pub fn encode_entity_with_vis(
    p: &Pokemon,
    is_own: bool,
    is_active: bool,
    vis: Option<(&PublicVisibility, usize)>,
) -> Value {
    let alive = p.hp > 0;
    let hp_frac = if p.maxhp > 0 {
        (p.hp as f64 / p.maxhp as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (type0, type1) = if p.terastallized {
        (norm_id(&p.tera_type.to_string()), "typeless".to_string())
    } else {
        (
            norm_id(&p.types.0.to_string()),
            norm_id(&p.types.1.to_string()),
        )
    };
    let status = if alive {
        norm_id(&p.status.to_string())
    } else {
        "fnt".to_string()
    };

    if is_own {
        let moves = [
            norm_id(&p.moves.m0.id.to_string()),
            norm_id(&p.moves.m1.id.to_string()),
            norm_id(&p.moves.m2.id.to_string()),
            norm_id(&p.moves.m3.id.to_string()),
        ];
        return json!({
            "species": norm_id(&p.id.to_string()),
            "isOwn": true,
            "isActive": is_active,
            "alive": alive,
            "hpFrac": hp_frac,
            "knownMask": true,
            "status": status,
            "item": norm_id(&p.item.to_string()),
            "ability": norm_id(&p.ability.to_string()),
            "terastallized": p.terastallized,
            "teraType": norm_id(&p.tera_type.to_string()),
            "types": [type0, type1],
            "moves": moves,
        });
    }

    // Opponent entity: strictly public-only!
    let (seen, moves, item, ability, tera_type, known_mask) = match vis {
        Some((v, slot)) if slot < 6 => {
            let is_seen = v.seen[slot] || is_active || !alive;
            let mut m = ["none".to_string(), "none".to_string(), "none".to_string(), "none".to_string()];
            for (i, mv) in v.revealed_moves[slot].iter().take(4).enumerate() {
                m[i] = mv.clone();
            }
            let it = if v.revealed_item[slot] {
                norm_id(&p.item.to_string())
            } else {
                "none".to_string()
            };
            let ab = if v.revealed_ability[slot] {
                norm_id(&p.ability.to_string())
            } else {
                "none".to_string()
            };
            let tt = if p.terastallized || v.revealed_tera[slot] {
                norm_id(&p.tera_type.to_string())
            } else {
                "none".to_string()
            };
            (is_seen, m, it, ab, tt, is_seen)
        }
        None => {
            // Team-preview-only / unrevealed default: species + alive + hp only.
            let m = ["none".to_string(), "none".to_string(), "none".to_string(), "none".to_string()];
            (
                is_active || !alive,
                m,
                "none".to_string(),
                "none".to_string(),
                if p.terastallized {
                    norm_id(&p.tera_type.to_string())
                } else {
                    "none".to_string()
                },
                is_active || !alive,
            )
        }
        _ => (
            false,
            ["none".to_string(), "none".to_string(), "none".to_string(), "none".to_string()],
            "none".to_string(),
            "none".to_string(),
            "none".to_string(),
            false,
        ),
    };

    let _ = seen;
    json!({
        "species": norm_id(&p.id.to_string()),
        "isOwn": false,
        "isActive": is_active,
        "alive": alive,
        "hpFrac": hp_frac,
        "knownMask": known_mask,
        "status": status,
        "item": item,
        "ability": ability,
        "terastallized": p.terastallized,
        "teraType": tera_type,
        "types": [type0, type1],
        "moves": moves,
    })
}

/// Public-only 12-entity encoder: opponent unrevealed moves/items/abilities/Tera
/// are strictly masked using `opp_vis`.
pub fn encode_entities_public(
    state: &State,
    perspective_side: u8,
    opp_vis: &PublicVisibility,
) -> Vec<Value> {
    let (me, opp): (&Side, &Side) = if perspective_side == 0 {
        (&state.side_one, &state.side_two)
    } else {
        (&state.side_two, &state.side_one)
    };
    let me_active = slot_index(&me.active_index);
    let opp_active = slot_index(&opp.active_index);
    let mut out = Vec::with_capacity(12);
    for (i, p) in me.pokemon.pkmn.iter().enumerate() {
        out.push(encode_entity_with_vis(p, true, i == me_active, None));
    }
    for (i, p) in opp.pokemon.pkmn.iter().enumerate() {
        out.push(encode_entity_with_vis(
            p,
            false,
            i == opp_active,
            Some((opp_vis, i)),
        ));
    }
    out
}

/// Encode global field + side conditions + active boosts from `perspective_side`.
/// Weather/terrain expose public presence (`weatherActive`/`terrainActive`) to
/// match live Showdown observations identically across Rust, TS, and Python.
pub fn encode_global(state: &State, perspective_side: u8) -> Value {
    let (me, opp): (&Side, &Side) = if perspective_side == 0 {
        (&state.side_one, &state.side_two)
    } else {
        (&state.side_two, &state.side_one)
    };
    let side_vec = |s: &Side| {
        json!({
            "stealthRock": s.side_conditions.stealth_rock,
            "spikes": s.side_conditions.spikes,
            "toxicSpikes": s.side_conditions.toxic_spikes,
            "stickyWeb": s.side_conditions.sticky_web,
            "reflect": s.side_conditions.reflect,
            "lightScreen": s.side_conditions.light_screen,
            "auroraVeil": s.side_conditions.aurora_veil,
            "tailwind": s.side_conditions.tailwind,
            "boosts": [
                s.attack_boost,
                s.defense_boost,
                s.special_attack_boost,
                s.special_defense_boost,
                s.speed_boost,
                s.accuracy_boost,
                s.evasion_boost,
            ],
            "forceSwitch": s.force_switch,
        })
    };
    let weather_id = norm_id(&state.weather.weather_type.to_string());
    let terrain_id = norm_id(&state.terrain.terrain_type.to_string());
    json!({
        "weather": weather_id,
        "weatherActive": !weather_id.is_empty() && weather_id != "none" && state.weather.turns_remaining != 0,
        "terrain": terrain_id,
        "terrainActive": !terrain_id.is_empty() && terrain_id != "none" && state.terrain.turns_remaining > 0,
        "trickRoom": false,
        "own": side_vec(me),
        "opp": side_vec(opp),
    })
}

/// Encode a `MoveChoice` with Showdown-compatible semantic identity.
pub fn encode_action(state: &State, perspective_side: u8, choice: &MoveChoice) -> Value {
    let side = if perspective_side == 0 {
        &state.side_one
    } else {
        &state.side_two
    };
    let active = side.get_active_immutable();
    match choice {
        MoveChoice::Move(idx) => {
            let m = move_at(active, idx);
            json!({
                "kind": "move",
                "index": move_index_num(idx),
                "moveId": norm_id(&m.id.to_string()),
                "tera": false,
                "pp": m.pp,
            })
        }
        MoveChoice::MoveTera(idx) => {
            let m = move_at(active, idx);
            json!({
                "kind": "moveTera",
                "index": move_index_num(idx),
                "moveId": norm_id(&m.id.to_string()),
                "tera": true,
                "teraType": norm_id(&active.tera_type.to_string()),
                "pp": m.pp,
            })
        }
        MoveChoice::Switch(idx) => {
            let target_idx = slot_index(idx);
            let target = &side.pokemon.pkmn[target_idx];
            json!({
                "kind": "switch",
                "index": target_idx,
                "species": norm_id(&target.id.to_string()),
                "hpFrac": if target.maxhp > 0 {
                    (target.hp as f64 / target.maxhp as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                },
            })
        }
        MoveChoice::None => json!({"kind": "none", "index": -1}),
        other => json!({"kind": format!("{other:?}"), "index": -1}),
    }
}

/// Fail-closed state qualification check. Returns `None` if qualified, or a
/// reason string if the state contains an unverified/unsupported mechanic.
pub fn qualification_issue(state: &State) -> Option<&'static str> {
    for side in [&state.side_one, &state.side_two] {
        let active = side.get_active_immutable();
        if active.hp > 0 && active.id.to_string() == "NONE" {
            return Some("unknown-active-species");
        }
        if active.hp > 0 && active.item.to_string() == "BOOSTERENERGY" {
            return Some("booster-energy-active");
        }
        if side.volatile_statuses.contains(&PokemonVolatileStatus::SUBSTITUTE) {
            return Some("substitute-active");
        }
        for p in side.pokemon.pkmn.iter() {
            let sp = p.id.to_string();
            if sp == "ZOROARK" || sp == "ZOROARKHISUI" {
                return Some("illusion-species");
            }
            if p.item.to_string() == "UNKNOWNITEM" {
                return Some("unknown-item");
            }
        }
    }
    None
}
