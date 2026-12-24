//! Fail-closed in-Rust DUCT MCTS self-play training shard generator.
//!
//! Enforces:
//! - Strict public-only opponent visibility (`PublicVisibility` + `encode_entities_public`).
//! - Immediate trajectory-level abort (`trajectoryQualified: false`, `rows: []`)
//!   if any turn hits an unsupported mechanic.
//! - Separate `searchTargetQualified` flag when hypothetical MCTS expansions
//!   encounter unsupported mechanics (rejecting contaminated policy targets).
//! - Explicit `termination` tagging (`"natural" | "truncated" | "aborted"`).

use poke_engine::engine::generate_instructions::generate_instructions_from_move_pair;
use poke_engine::engine::state::MoveChoice;
use poke_engine::state::{PokemonIndex, PokemonMoveIndex, Side, State};
use serde_json::{json, Value};
use std::time::Instant;

use crate::features::{
    encode_action, encode_entities_public, encode_global, qualification_issue, PublicVisibility,
    SCHEMA_VERSION,
};
use crate::mcts::{run_seeded_duct_mcts, SplitMix64};

fn slot_index(idx: &PokemonIndex) -> usize {
    idx.serialize().parse::<usize>().unwrap_or(0)
}

fn reveal_choice_effects(side: &Side, choice: &MoveChoice, vis: &mut PublicVisibility) {
    let active_idx = slot_index(&side.active_index);
    vis.mark_active_seen(active_idx);
    match choice {
        MoveChoice::Move(m_idx) => {
            let mv = &side.get_active_immutable().moves[m_idx];
            vis.reveal_move(active_idx, &mv.id.to_string());
        }
        MoveChoice::MoveTera(m_idx) => {
            let mv = &side.get_active_immutable().moves[m_idx];
            vis.reveal_move(active_idx, &mv.id.to_string());
            vis.reveal_tera(active_idx);
        }
        MoveChoice::Switch(s_idx) => {
            vis.mark_active_seen(slot_index(s_idx));
        }
        _ => {}
    }
    let _ = PokemonMoveIndex::M0;
}

pub fn run_datagen_game(
    initial: &State,
    seed: u64,
    iterations_per_turn: u32,
    max_turns: u32,
) -> Value {
    let started = Instant::now();
    let mut state = initial.clone();
    let mut rng = SplitMix64(seed);
    let mut pending_rows: Vec<(u8, Value)> = Vec::new();
    let mut turns: u32 = 0;
    let mut total_iterations: u64 = 0;
    let mut abort_turn: Option<u32> = None;
    let mut abort_reason: Option<&'static str> = None;

    let mut p1_sees_p2 = PublicVisibility::default();
    let mut p2_sees_p1 = PublicVisibility::default();

    while turns < max_turns && state.battle_is_over() == 0.0 {
        turns += 1;
        if let Some(issue) = qualification_issue(&state) {
            abort_turn = Some(turns);
            abort_reason = Some(issue);
            break;
        }

        // Mark currently active leads/switch-ins as publicly seen.
        p1_sees_p2.mark_active_seen(slot_index(&state.side_two.active_index));
        p2_sees_p1.mark_active_seen(slot_index(&state.side_one.active_index));

        let turn_seed = rng.next_u64();
        let search = run_seeded_duct_mcts(&state, turn_seed, iterations_per_turn, 2000);
        total_iterations += search.iterations as u64;

        for (side_idx, policy, best, opp_vis) in [
            (0u8, &search.s1_policy, &search.s1_best, &p1_sees_p2),
            (1u8, &search.s2_policy, &search.s2_best, &p2_sees_p1),
        ] {
            if policy.len() > 1 {
                let legal_actions: Vec<Value> = policy
                    .iter()
                    .map(|(choice, prob, q, visits)| {
                        json!({
                            "action": encode_action(&state, side_idx, choice),
                            "prob": prob,
                            "q": q,
                            "visits": visits,
                        })
                    })
                    .collect();
                let root_v = if side_idx == 0 {
                    search.root_value
                } else {
                    1.0 - search.root_value
                };
                pending_rows.push((
                    side_idx,
                    json!({
                        "schemaVersion": SCHEMA_VERSION,
                        "engineTag": if search.search_target_qualified { "rust-qualified" } else { "rust-search-unqualified" },
                        "trajectoryQualified": true,
                        "searchTargetQualified": search.search_target_qualified,
                        "contaminationReason": search.contamination_reason,
                        "seed": seed,
                        "turn": turns,
                        "side": if side_idx == 0 { "p1" } else { "p2" },
                        "global": encode_global(&state, side_idx),
                        "entities": encode_entities_public(&state, side_idx, opp_vis),
                        "legalActions": legal_actions,
                        "chosenAction": encode_action(&state, side_idx, best),
                        "rootValue": root_v,
                        "iterations": search.iterations,
                    }),
                ));
            }
        }

        reveal_choice_effects(&state.side_one, &search.s1_best, &mut p2_sees_p1);
        reveal_choice_effects(&state.side_two, &search.s2_best, &mut p1_sees_p2);

        let mut working = state.clone();
        let branches =
            generate_instructions_from_move_pair(&mut working, &search.s1_best, &search.s2_best, true);
        if branches.is_empty() {
            break;
        }
        let total_pct: f64 = branches.iter().map(|b| (b.percentage as f64).max(0.0)).sum();
        let mut draw = rng.next_f64() * total_pct.max(1e-9);
        let mut chosen_branch = &branches[branches.len() - 1];
        for b in &branches {
            draw -= (b.percentage as f64).max(0.0);
            if draw <= 0.0 {
                chosen_branch = b;
                break;
            }
        }
        state.apply_instructions(&chosen_branch.instruction_list);
    }

    if let Some(reason) = abort_reason {
        return json!({
            "schemaVersion": SCHEMA_VERSION,
            "seed": seed,
            "turns": turns,
            "winner": Value::Null,
            "termination": "aborted",
            "trajectoryQualified": false,
            "abortTurn": abort_turn,
            "abortReason": reason,
            "totalIterations": total_iterations,
            "rowCount": 0,
            "rows": [],
            "computeMs": started.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let over = state.battle_is_over();
    let (winner, termination) = if over > 0.0 {
        (Some("p1"), "natural")
    } else if over < 0.0 {
        (Some("p2"), "natural")
    } else {
        (None, "truncated")
    };

    let rows: Vec<Value> = pending_rows
        .into_iter()
        .map(|(side_idx, mut row)| {
            let z = match (winner, side_idx) {
                (Some("p1"), 0) | (Some("p2"), 1) => 1.0,
                (Some("p1"), 1) | (Some("p2"), 0) => 0.0,
                _ => 0.5,
            };
            if let Some(obj) = row.as_object_mut() {
                obj.insert("terminalOutcome".to_string(), json!(z));
                obj.insert("termination".to_string(), json!(termination));
            }
            row
        })
        .collect();

    json!({
        "schemaVersion": SCHEMA_VERSION,
        "seed": seed,
        "turns": turns,
        "winner": winner,
        "termination": termination,
        "trajectoryQualified": true,
        "abortTurn": Value::Null,
        "abortReason": Value::Null,
        "totalIterations": total_iterations,
        "rowCount": rows.len(),
        "rows": rows,
        "computeMs": started.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use poke_engine::choices::{Choices, MOVES};
    use poke_engine::engine::abilities::Abilities;
    use poke_engine::engine::items::Items;
    use poke_engine::pokemon::PokemonName;

    fn sample_state() -> State {
        let mut state = State::default();
        for side in [&mut state.side_one, &mut state.side_two] {
            let p0 = &mut side.pokemon.pkmn[0];
            p0.id = PokemonName::PIKACHU;
            p0.hp = 200;
            p0.maxhp = 200;
            p0.item = Items::LIFEORB;
            p0.ability = Abilities::STATIC;
            p0.tera_type = p0.types.0;
            p0.moves.m0.id = Choices::THUNDERBOLT;
            p0.moves.m0.choice = MOVES.get(&Choices::THUNDERBOLT).unwrap().clone();
            p0.moves.m0.pp = 15;
        }
        state
    }

    #[test]
    fn public_visibility_masks_unrevealed_opponent_fields_counterfactually() {
        let s1 = sample_state();
        let mut s2 = sample_state();
        // Mutate hidden opponent item, ability, moves, and unrevealed teraType.
        s2.side_two.pokemon.pkmn[0].item = Items::CHOICESPECS;
        s2.side_two.pokemon.pkmn[0].ability = Abilities::LIGHTNINGROD;
        s2.side_two.pokemon.pkmn[0].tera_type = s2.side_two.pokemon.pkmn[1].types.0;
        s2.side_two.pokemon.pkmn[0].moves.m0.id = Choices::SURF;

        let vis = PublicVisibility::default();
        let e1 = encode_entities_public(&s1, 0, &vis);
        let e2 = encode_entities_public(&s2, 0, &vis);
        assert_eq!(e1, e2);
        assert_eq!(e1[6]["item"], json!("none"));
        assert_eq!(e1[6]["ability"], json!("none"));
        assert_eq!(e1[6]["teraType"], json!("none"));
        assert_eq!(e1[6]["moves"][0], json!("none"));
    }

    #[test]
    fn trajectory_aborts_cleanly_with_zero_rows_on_unqualified_state() {
        let mut s = sample_state();
        s.side_two.pokemon.pkmn[0].item = Items::BOOSTERENERGY;
        let out = run_datagen_game(&s, 42, 32, 5);
        assert_eq!(out["trajectoryQualified"], json!(false));
        assert_eq!(out["termination"], json!("aborted"));
        assert_eq!(out["abortReason"], json!("booster-energy-active"));
        assert_eq!(out["rowCount"], json!(0));
        assert_eq!(out["rows"], json!([]));
    }
}
