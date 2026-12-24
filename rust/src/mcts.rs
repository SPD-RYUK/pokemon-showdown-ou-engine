//! Deterministic, seeded simultaneous-move DUCT MCTS with search-level
//! qualification checking (`searchTargetQualified`).
//!
//! Uses a safe arena-backed tree (`Vec<ArenaNode>`) with `SplitMix64` RNG so
//! identical `(state, seed, iterations)` inputs always produce bit-identical
//! visit distributions, Q-values, and best actions.

use poke_engine::engine::evaluate::evaluate;
use poke_engine::engine::generate_instructions::generate_instructions_from_move_pair;
use poke_engine::engine::state::MoveChoice;
use poke_engine::instruction::StateInstructions;
use poke_engine::state::State;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::features::{encode_action, qualification_issue};

/// Deterministic SplitMix64 PRNG.
#[derive(Clone, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

fn sigmoid(x: f32) -> f64 {
    1.0 / (1.0 + (-0.0125 * x as f64).exp())
}

#[derive(Clone, Debug)]
struct MoveStats {
    choice: MoveChoice,
    total_score: f64,
    visits: u32,
}

impl MoveStats {
    fn ucb1(&self, parent_visits: u32) -> f64 {
        if self.visits == 0 {
            return f64::INFINITY;
        }
        let q = self.total_score / self.visits as f64;
        let explore = (2.0 * (parent_visits.max(1) as f64).ln() / self.visits as f64).sqrt();
        q + explore
    }

    fn avg(&self) -> f64 {
        if self.visits == 0 {
            0.0
        } else {
            self.total_score / self.visits as f64
        }
    }
}

#[derive(Clone, Debug)]
struct ArenaNode {
    parent: Option<usize>,
    s1_choice_idx: usize,
    s2_choice_idx: usize,
    instructions: StateInstructions,
    times_visited: u32,
    s1_options: Vec<MoveStats>,
    s2_options: Vec<MoveStats>,
    expanded: bool,
    children: HashMap<(usize, usize), Vec<usize>>,
}

impl ArenaNode {
    fn new(parent: Option<usize>, s1_choice_idx: usize, s2_choice_idx: usize, instructions: StateInstructions) -> Self {
        Self {
            parent,
            s1_choice_idx,
            s2_choice_idx,
            instructions,
            times_visited: 0,
            s1_options: Vec::new(),
            s2_options: Vec::new(),
            expanded: false,
            children: HashMap::new(),
        }
    }

    fn ensure_options(&mut self, state: &State) {
        if !self.expanded {
            let (s1, s2) = state.get_all_options();
            self.s1_options = s1
                .into_iter()
                .map(|c| MoveStats { choice: c, total_score: 0.0, visits: 0 })
                .collect();
            self.s2_options = s2
                .into_iter()
                .map(|c| MoveStats { choice: c, total_score: 0.0, visits: 0 })
                .collect();
            self.expanded = true;
        }
    }
}

fn best_ucb_idx(options: &[MoveStats], parent_visits: u32) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, opt) in options.iter().enumerate() {
        let u = opt.ucb1(parent_visits);
        if u > best_val {
            best_val = u;
            best_idx = i;
        }
    }
    best_idx
}

fn sample_child_idx(arena: &[ArenaNode], candidates: &[usize], rng: &mut SplitMix64) -> usize {
    let total: f64 = candidates
        .iter()
        .map(|&idx| (arena[idx].instructions.percentage as f64).max(0.0))
        .sum();
    if total <= 0.0 {
        return candidates[candidates.len() - 1];
    }
    let mut draw = rng.next_f64() * total;
    for &idx in candidates {
        draw -= (arena[idx].instructions.percentage as f64).max(0.0);
        if draw <= 0.0 {
            return idx;
        }
    }
    candidates[candidates.len() - 1]
}

fn leaf_value_s1(state: &State) -> f64 {
    let over = state.battle_is_over();
    if over > 0.0 {
        1.0
    } else if over < 0.0 {
        0.0
    } else {
        sigmoid(evaluate(state))
    }
}

pub struct DuctSearchOutput {
    pub s1_best: MoveChoice,
    pub s2_best: MoveChoice,
    pub s1_policy: Vec<(MoveChoice, f64, f64, u32)>,
    pub s2_policy: Vec<(MoveChoice, f64, f64, u32)>,
    pub root_eval: f32,
    pub root_value: f64,
    pub iterations: u32,
    pub compute_ms: f64,
    pub search_target_qualified: bool,
    pub contamination_reason: Option<&'static str>,
}

fn summarize_side(entries: &[MoveStats]) -> (MoveChoice, Vec<(MoveChoice, f64, f64, u32)>) {
    let total_visits: u32 = entries.iter().map(|e| e.visits).sum();
    let mut best_choice = entries
        .first()
        .map(|e| e.choice.clone())
        .unwrap_or(MoveChoice::None);
    let mut best_visits = 0u32;
    let mut best_avg = f64::NEG_INFINITY;
    let mut out = Vec::with_capacity(entries.len());

    for entry in entries {
        let prob = if total_visits > 0 {
            entry.visits as f64 / total_visits as f64
        } else if !entries.is_empty() {
            1.0 / entries.len() as f64
        } else {
            0.0
        };
        let q = entry.avg();
        if entry.visits > best_visits || (entry.visits == best_visits && q > best_avg) {
            best_visits = entry.visits;
            best_avg = q;
            best_choice = entry.choice.clone();
        }
        out.push((entry.choice.clone(), prob, q, entry.visits));
    }
    (best_choice, out)
}

pub fn run_seeded_duct_mcts(
    state: &State,
    seed: u64,
    iterations: u32,
    max_time_ms: u64,
) -> DuctSearchOutput {
    let started = Instant::now();
    let deadline = Duration::from_millis(max_time_ms.max(1));
    let working = state.clone();
    let root_eval = evaluate(&working);
    let root_value = sigmoid(root_eval);

    if let Some(reason) = qualification_issue(&working) {
        let (s1_options, s2_options) = working.get_all_options();
        return DuctSearchOutput {
            s1_best: s1_options.first().cloned().unwrap_or(MoveChoice::None),
            s2_best: s2_options.first().cloned().unwrap_or(MoveChoice::None),
            s1_policy: Vec::new(),
            s2_policy: Vec::new(),
            root_eval,
            root_value,
            iterations: 0,
            compute_ms: started.elapsed().as_secs_f64() * 1000.0,
            search_target_qualified: false,
            contamination_reason: Some(reason),
        };
    }

    let (s1_root, s2_root) = working.get_all_options();
    if s1_root.is_empty() || s2_root.is_empty() || working.battle_is_over() != 0.0 {
        return DuctSearchOutput {
            s1_best: s1_root.first().cloned().unwrap_or(MoveChoice::None),
            s2_best: s2_root.first().cloned().unwrap_or(MoveChoice::None),
            s1_policy: Vec::new(),
            s2_policy: Vec::new(),
            root_eval,
            root_value,
            iterations: 0,
            compute_ms: started.elapsed().as_secs_f64() * 1000.0,
            search_target_qualified: true,
            contamination_reason: None,
        };
    }

    let mut arena = vec![ArenaNode::new(None, 0, 0, StateInstructions::default())];
    arena[0].s1_options = s1_root
        .into_iter()
        .map(|c| MoveStats { choice: c, total_score: 0.0, visits: 0 })
        .collect();
    arena[0].s2_options = s2_root
        .into_iter()
        .map(|c| MoveStats { choice: c, total_score: 0.0, visits: 0 })
        .collect();
    arena[0].expanded = true;

    let mut rng = SplitMix64(seed ^ 0x517cc1b727220a95);
    let mut completed_iters: u32 = 0;
    let mut contamination_reason: Option<&'static str> = None;

    for iter in 0..iterations {
        if iter > 0 && iter % 32 == 0 && started.elapsed() >= deadline {
            break;
        }
        let mut sim_state = working.clone();
        let mut node_idx: usize = 0;

        // 1. Selection down the tree.
        let (expand_parent_idx, s1_idx, s2_idx) = loop {
            arena[node_idx].ensure_options(&sim_state);
            if arena[node_idx].s1_options.is_empty()
                || arena[node_idx].s2_options.is_empty()
                || (sim_state.battle_is_over() != 0.0 && node_idx != 0)
            {
                break (node_idx, 0, 0);
            }
            let pv = arena[node_idx].times_visited;
            let s1_i = best_ucb_idx(&arena[node_idx].s1_options, pv);
            let s2_i = best_ucb_idx(&arena[node_idx].s2_options, pv);
            if let Some(child_vec) = arena[node_idx].children.get(&(s1_i, s2_i)).cloned() {
                let child_idx = sample_child_idx(&arena, &child_vec, &mut rng);
                sim_state.apply_instructions(&arena[child_idx].instructions.instruction_list);
                node_idx = child_idx;
            } else {
                break (node_idx, s1_i, s2_i);
            }
        };

        // 2. Expansion (unless terminal or empty options).
        let leaf_idx = if (sim_state.battle_is_over() != 0.0 && expand_parent_idx != 0)
            || arena[expand_parent_idx].s1_options.is_empty()
            || arena[expand_parent_idx].s2_options.is_empty()
        {
            expand_parent_idx
        } else {
            let s1_move = arena[expand_parent_idx].s1_options[s1_idx].choice.clone();
            let s2_move = arena[expand_parent_idx].s2_options[s2_idx].choice.clone();
            let branch_on_damage = expand_parent_idx == 0 || arena[expand_parent_idx].parent == Some(0);
            let branches = generate_instructions_from_move_pair(
                &mut sim_state,
                &s1_move,
                &s2_move,
                branch_on_damage,
            );
            if branches.is_empty() {
                expand_parent_idx
            } else {
                let mut child_indices = Vec::with_capacity(branches.len());
                for ins in branches {
                    // Check hypothetical child transition for unsupported mechanics.
                    if contamination_reason.is_none() {
                        sim_state.apply_instructions(&ins.instruction_list);
                        if let Some(reason) = qualification_issue(&sim_state) {
                            contamination_reason = Some(reason);
                        }
                        sim_state.reverse_instructions(&ins.instruction_list);
                    }
                    let cid = arena.len();
                    arena.push(ArenaNode::new(Some(expand_parent_idx), s1_idx, s2_idx, ins));
                    child_indices.push(cid);
                }
                let chosen = sample_child_idx(&arena, &child_indices, &mut rng);
                arena[expand_parent_idx]
                    .children
                    .insert((s1_idx, s2_idx), child_indices);
                sim_state.apply_instructions(&arena[chosen].instructions.instruction_list);
                chosen
            }
        };

        // 3. Leaf evaluation (absolute s1 win prob in [0, 1]).
        let score_s1 = leaf_value_s1(&sim_state);

        // 4. Backpropagation up to root.
        let mut cur = Some(leaf_idx);
        while let Some(idx) = cur {
            arena[idx].times_visited += 1;
            let parent = arena[idx].parent;
            let c1 = arena[idx].s1_choice_idx;
            let c2 = arena[idx].s2_choice_idx;
            if let Some(p_idx) = parent {
                arena[p_idx].s1_options[c1].total_score += score_s1;
                arena[p_idx].s1_options[c1].visits += 1;
                arena[p_idx].s2_options[c2].total_score += 1.0 - score_s1;
                arena[p_idx].s2_options[c2].visits += 1;
            }
            cur = parent;
        }
        completed_iters += 1;
    }

    let (s1_best, s1_policy) = summarize_side(&arena[0].s1_options);
    let (s2_best, s2_policy) = summarize_side(&arena[0].s2_options);

    DuctSearchOutput {
        s1_best,
        s2_best,
        s1_policy,
        s2_policy,
        root_eval,
        root_value,
        iterations: completed_iters,
        compute_ms: started.elapsed().as_secs_f64() * 1000.0,
        search_target_qualified: contamination_reason.is_none(),
        contamination_reason,
    }
}

pub fn run_duct_mcts(state: &State, iterations: u32, max_time_ms: u64) -> DuctSearchOutput {
    run_seeded_duct_mcts(state, 1, iterations, max_time_ms)
}

pub fn duct_output_to_json(state: &State, out: &DuctSearchOutput) -> Value {
    let encode_side = |side: u8, entries: &[(MoveChoice, f64, f64, u32)]| -> Vec<Value> {
        entries
            .iter()
            .map(|(choice, prob, q, visits)| {
                json!({
                    "action": encode_action(state, side, choice),
                    "prob": prob,
                    "q": q,
                    "visits": visits,
                })
            })
            .collect()
    };
    json!({
        "s1Best": encode_action(state, 0, &out.s1_best),
        "s2Best": encode_action(state, 1, &out.s2_best),
        "s1Policy": encode_side(0, &out.s1_policy),
        "s2Policy": encode_side(1, &out.s2_policy),
        "rootEval": out.root_eval,
        "rootValue": out.root_value,
        "iterations": out.iterations,
        "computeMs": out.compute_ms,
        "searchTargetQualified": out.search_target_qualified,
        "contaminationReason": out.contamination_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use poke_engine::choices::{Choices, MOVES};
    use poke_engine::engine::items::Items;
    use poke_engine::pokemon::PokemonName;

    fn make_duel_state(swap_sides: bool) -> State {
        let mut state = State::default();
        let make_pika = |p: &mut poke_engine::state::Pokemon| {
            p.id = PokemonName::PIKACHU;
            p.hp = 200;
            p.maxhp = 200;
            p.moves.m0.id = Choices::THUNDERBOLT;
            p.moves.m0.choice = MOVES.get(&Choices::THUNDERBOLT).unwrap().clone();
            p.moves.m0.pp = 15;
            p.moves.m1.id = Choices::QUICKATTACK;
            p.moves.m1.choice = MOVES.get(&Choices::QUICKATTACK).unwrap().clone();
            p.moves.m1.pp = 30;
        };
        let make_gliscor = |p: &mut poke_engine::state::Pokemon| {
            p.id = PokemonName::GLISCOR;
            p.hp = 250;
            p.maxhp = 250;
            p.moves.m0.id = Choices::EARTHQUAKE;
            p.moves.m0.choice = MOVES.get(&Choices::EARTHQUAKE).unwrap().clone();
            p.moves.m0.pp = 10;
        };
        if !swap_sides {
            make_pika(&mut state.side_one.pokemon.pkmn[0]);
            make_gliscor(&mut state.side_two.pokemon.pkmn[0]);
        } else {
            make_gliscor(&mut state.side_one.pokemon.pkmn[0]);
            make_pika(&mut state.side_two.pokemon.pkmn[0]);
        }
        state
    }

    #[test]
    fn seeded_mcts_is_deterministic_and_conserves_visits() {
        let state = make_duel_state(false);
        let a = run_seeded_duct_mcts(&state, 12345, 128, 2000);
        let b = run_seeded_duct_mcts(&state, 12345, 128, 2000);
        assert_eq!(a.iterations, 128);
        assert_eq!(a.s1_best, b.s1_best);
        assert_eq!(a.s2_best, b.s2_best);
        let s1_visits: u32 = a.s1_policy.iter().map(|e| e.3).sum();
        let s2_visits: u32 = a.s2_policy.iter().map(|e| e.3).sum();
        assert_eq!(s1_visits, 128);
        assert_eq!(s2_visits, 128);
        let p_sum: f64 = a.s1_policy.iter().map(|e| e.1).sum();
        assert!((p_sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn zero_sum_symmetry_holds_under_side_swap() {
        let s_ab = make_duel_state(false);
        let s_ba = make_duel_state(true);
        let out_ab = run_seeded_duct_mcts(&s_ab, 99, 256, 2000);
        let out_ba = run_seeded_duct_mcts(&s_ba, 99, 256, 2000);
        assert!((out_ab.root_value + out_ba.root_value - 1.0).abs() < 1e-6);
        // Gliscor (side 2 in s_ab, side 1 in s_ba) has dominant Q over Pikachu.
        let gliscor_q_ab = out_ab.s2_policy[0].2;
        let gliscor_q_ba = out_ba.s1_policy[0].2;
        assert!(gliscor_q_ab > 0.5 && gliscor_q_ba > 0.5);
    }

    #[test]
    fn search_level_qualification_rejects_hypothetical_booster_switch() {
        let mut state = make_duel_state(false);
        // Bench slot 1 has BOOSTERENERGY; root is qualified, but hypothetical switch-in is NOT!
        let p1 = &mut state.side_one.pokemon.pkmn[1];
        p1.id = PokemonName::IRONVALIANT;
        p1.hp = 200;
        p1.maxhp = 200;
        p1.item = Items::BOOSTERENERGY;
        p1.moves.m0.id = Choices::MOONBLAST;
        p1.moves.m0.choice = MOVES.get(&Choices::MOONBLAST).unwrap().clone();
        p1.moves.m0.pp = 15;

        assert!(qualification_issue(&state).is_none());
        let out = run_seeded_duct_mcts(&state, 7, 64, 2000);
        assert!(!out.search_target_qualified);
        assert_eq!(out.contamination_reason, Some("booster-energy-active"));
    }

    #[test]
    fn separate_strategy_fusion_analytical_imperfect_info_fixture() {
        // Analytically solvable imperfect-information game:
        // World W0 (p=0.5): Safe = 0.4, GuessA = 1.0, GuessB = 0.0
        // World W1 (p=0.5): Safe = 0.4, GuessA = 0.0, GuessB = 1.0
        // Independent determinization (perfect-info DUCT per world) picks GuessA
        // in W0 (val 1.0) and GuessB in W1 (val 1.0), giving expected value 1.0
        // via strategy fusion, whereas a single information-set policy can at
        // best achieve 0.5 by guessing vs 0.4 Safe (or if Safe = 0.6, true
        // info-set optimal is Safe = 0.6 while fused determinization gets 1.0!).
        let safe_val = 0.6_f64;
        let worlds = [(1.0_f64, 0.0_f64), (0.0_f64, 1.0_f64)];
        // Independent determinized choice per world:
        let fused_values: Vec<f64> = worlds
            .iter()
            .map(|&(ga, gb)| safe_val.max(ga).max(gb))
            .collect();
        let fused_mean = fused_values.iter().sum::<f64>() / fused_values.len() as f64;
        // True information-set action (must commit to one action across both worlds):
        let infoset_safe = safe_val;
        let infoset_a = 0.5 * worlds[0].0 + 0.5 * worlds[1].0;
        let infoset_b = 0.5 * worlds[0].1 + 0.5 * worlds[1].1;
        let true_infoset_opt = infoset_safe.max(infoset_a).max(infoset_b);
        assert!((fused_mean - 1.0).abs() < 1e-9);
        assert!((true_infoset_opt - 0.6).abs() < 1e-9);
        assert!(fused_mean > true_infoset_opt + 0.3);
    }
}
