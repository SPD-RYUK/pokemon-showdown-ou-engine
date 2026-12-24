//! pokeshow-rust-trial: batch JSON adapter over poke-engine 0.0.48.
//!
//! Reads one JSON object {"tasks":[...]} from stdin, writes {"results":[...]}.
//! With `--persistent` it instead serves one {"seq":N,"tasks":[...]} request
//! per stdin line and answers one {"seq":N,"results":[...]} line each, until
//! EOF (scripts/rust-worker.ts). Both modes share run_tasks.
//! Task types: "step", "options", "damage", "decide", "mcts", "datagen". State strings are
//! poke-engine's own serialized format (State::serialize / ::deserialize).
//! Actions on the wire: {"kind":"move"|"moveTera"|"switch"|"none","index":N}
//! where index is a move slot 0..3 or a team index 0..5.
//!
//! poke-engine panics (does not return Err) on unknown species/move/item/
//! ability names during deserialization, so every task runs under
//! catch_unwind and reports {"error": ...} instead of dying.

mod datagen;
mod features;
mod mcts;

use poke_engine::engine::generate_instructions::{
    calculate_both_damage_rolls, generate_instructions_from_move_pair,
};
use poke_engine::engine::state::MoveChoice;
use poke_engine::state::{PokemonIndex, PokemonMoveIndex, Side, State};
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

fn action_from_wire(v: &Value) -> MoveChoice {
    let kind = v.get("kind").and_then(Value::as_str).unwrap_or("none");
    let index = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
    match kind {
        "move" => MoveChoice::Move(PokemonMoveIndex::deserialize(&index.to_string())),
        "moveTera" => MoveChoice::MoveTera(PokemonMoveIndex::deserialize(&index.to_string())),
        "moveMega" => MoveChoice::MoveMega(PokemonMoveIndex::deserialize(&index.to_string())),
        "switch" => MoveChoice::Switch(PokemonIndex::deserialize(&index.to_string())),
        _ => MoveChoice::None,
    }
}

fn action_to_wire(choice: &MoveChoice) -> Value {
    match choice {
        MoveChoice::Move(i) => json!({"kind":"move","index":i.serialize().parse::<i64>().unwrap_or(-1)}),
        MoveChoice::MoveTera(i) => json!({"kind":"moveTera","index":i.serialize().parse::<i64>().unwrap_or(-1)}),
        MoveChoice::MoveMega(i) => json!({"kind":"moveMega","index":i.serialize().parse::<i64>().unwrap_or(-1)}),
        MoveChoice::Switch(i) => json!({"kind":"switch","index":i.serialize().parse::<i64>().unwrap_or(-1)}),
        MoveChoice::TeamPreview(_, _, _) => json!({"kind":"teamPreview","index":-1}),
        MoveChoice::None => json!({"kind":"none","index":-1}),
    }
}

fn pokemon_summary(p: &poke_engine::state::Pokemon) -> Value {
    // poke-engine keeps base types in `types` and derives effective typing
    // from terastallized+tera_type in damage calc (genx/damage_calc.rs).
    // Report effective types to match Showdown's getTypes() semantics.
    let (type0, type1) = if p.terastallized {
        (p.tera_type.to_string(), "TYPELESS".to_string())
    } else {
        (p.types.0.to_string(), p.types.1.to_string())
    };
    json!({
        "species": p.id.to_string(),
        "hp": p.hp,
        "maxhp": p.maxhp,
        "status": p.status.to_string(),
        "item": p.item.to_string(),
        "ability": p.ability.to_string(),
        "terastallized": p.terastallized,
        "teraType": p.tera_type.to_string(),
        "types": [type0, type1],
        "moves": [
            p.moves.m0.id.to_string(), p.moves.m1.id.to_string(),
            p.moves.m2.id.to_string(), p.moves.m3.id.to_string()
        ],
    })
}

fn side_summary(side: &Side) -> Value {
    json!({
        "activeIndex": side.active_index.serialize().parse::<i64>().unwrap_or(-1),
        "forceSwitch": side.force_switch,
        "pokemon": side.pokemon.pkmn.iter().map(pokemon_summary).collect::<Vec<_>>(),
        "sideConditions": {
            "stealthrock": side.side_conditions.stealth_rock,
            "spikes": side.side_conditions.spikes,
            "toxicspikes": side.side_conditions.toxic_spikes,
            "stickyweb": side.side_conditions.sticky_web,
            "reflect": side.side_conditions.reflect,
            "lightscreen": side.side_conditions.light_screen,
            "auroraVeil": side.side_conditions.aurora_veil,
            "tailwind": side.side_conditions.tailwind,
        },
        "boosts": {
            "atk": side.attack_boost, "def": side.defense_boost,
            "spa": side.special_attack_boost, "spd": side.special_defense_boost,
            "spe": side.speed_boost, "accuracy": side.accuracy_boost,
            "evasion": side.evasion_boost,
        },
    })
}

fn state_summary(state: &State) -> Value {
    let over = state.battle_is_over();
    json!({
        "sides": [side_summary(&state.side_one), side_summary(&state.side_two)],
        "winner": if over > 0.0 { json!("p1") } else if over < 0.0 { json!("p2") } else { Value::Null },
    })
}

struct SideStats {
    hp_total_percent: f64,
    fainted: i64,
    statused: i64,
    hazard_value: i64,
    active_boost_value: i64,
}

/// Mirror of scoreBattle/sideStats in src/policies/search.ts. Keep in sync.
fn side_stats(side: &Side) -> SideStats {
    let mut hp_total_percent = 0.0;
    let mut fainted = 0i64;
    let mut statused = 0i64;
    for p in side.pokemon.pkmn.iter() {
        let percent = if p.maxhp > 0 {
            ((p.hp as f64 / p.maxhp as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        hp_total_percent += percent;
        if p.hp <= 0 {
            fainted += 1;
        } else if p.status.to_string() != "NONE" {
            statused += 1;
        }
    }
    let hazard_value = (if side.side_conditions.stealth_rock > 0 { 8 } else { 0 })
        + (if side.side_conditions.spikes > 0 { 6 } else { 0 })
        + (if side.side_conditions.toxic_spikes > 0 { 5 } else { 0 })
        + (if side.side_conditions.sticky_web > 0 { 5 } else { 0 });
    let mut active_boost_value = 0i64;
    let active = side.get_active_immutable();
    if active.hp > 0 {
        active_boost_value += side.attack_boost.max(0) as i64
            + side.special_attack_boost.max(0) as i64
            + side.speed_boost.max(0) as i64
            - (-side.defense_boost).max(0) as i64
            - (-side.special_defense_boost).max(0) as i64;
    }
    SideStats {
        hp_total_percent,
        fainted,
        statused,
        hazard_value,
        active_boost_value,
    }
}

fn score_state(state: &State) -> f64 {
    let me = side_stats(&state.side_one);
    let opp = side_stats(&state.side_two);
    let mut score = me.hp_total_percent - opp.hp_total_percent
        + 50.0 * (opp.fainted - me.fainted) as f64
        + 6.0 * (opp.statused - me.statused) as f64
        + (opp.hazard_value - me.hazard_value) as f64
        + 3.0 * (me.active_boost_value - opp.active_boost_value) as f64;
    let over = state.battle_is_over();
    if over > 0.0 {
        score += 5000.0;
    } else if over < 0.0 {
        score -= 5000.0;
    }
    score
}

fn err_value(task: &Value, message: String) -> Value {
    json!({"id": task.get("id").cloned().unwrap_or(Value::Null), "error": message})
}

fn run_task(task: &Value) -> Value {
    let started = Instant::now();
    let state_str = task.get("state").and_then(Value::as_str).unwrap_or("");
    let t0 = Instant::now();
    let state = State::deserialize(state_str);
    let conversion_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let branch_on_damage = task
        .get("branchOnDamage")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let id = task.get("id").cloned().unwrap_or(Value::Null);
    match task.get("type").and_then(Value::as_str).unwrap_or("") {
        "summary" => {
            json!({
                "id": id,
                "state": state_summary(&state),
                "conversionMs": conversion_ms,
                "computeMs": started.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "options" => {
            let (s1, s2) = state.get_all_options();
            json!({
                "id": id,
                "s1": s1.iter().map(action_to_wire).collect::<Vec<_>>(),
                "s2": s2.iter().map(action_to_wire).collect::<Vec<_>>(),
                "conversionMs": conversion_ms,
                "computeMs": started.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "damage" => {
            let s1_idx = PokemonMoveIndex::deserialize(
                &task.pointer("/s1/index").and_then(Value::as_u64).unwrap_or(0).to_string(),
            );
            let s2_idx = PokemonMoveIndex::deserialize(
                &task.pointer("/s2/index").and_then(Value::as_u64).unwrap_or(0).to_string(),
            );
            let first = task.get("s1First").and_then(Value::as_bool).unwrap_or(true);
            let mut c1 = state.side_one.get_active_immutable().moves[&s1_idx].choice.clone();
            let mut c2 = state.side_two.get_active_immutable().moves[&s2_idx].choice.clone();
            c1.move_index = s1_idx;
            c2.move_index = s2_idx;
            let (r1, r2) = calculate_both_damage_rolls(&state, c1, c2, first);
            json!({
                "id": id,
                "rolls1": r1,
                "rolls2": r2,
                "conversionMs": conversion_ms,
                "computeMs": started.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "step" => {
            let s1 = action_from_wire(task.get("s1").unwrap_or(&Value::Null));
            let s2 = action_from_wire(task.get("s2").unwrap_or(&Value::Null));
            let mut working = state.clone();
            let branches = generate_instructions_from_move_pair(
                &mut working,
                &s1,
                &s2,
                branch_on_damage,
            );
            let mut out = Vec::with_capacity(branches.len());
            for branch in branches.iter() {
                working.apply_instructions(&branch.instruction_list);
                let summary = state_summary(&working);
                let score = score_state(&working);
                let serialized = working.serialize();
                working.reverse_instructions(&branch.instruction_list);
                out.push(json!({"percentage": branch.percentage, "score": score, "state": summary, "serialized": serialized}));
            }
            json!({
                "id": id,
                "branches": out,
                "conversionMs": conversion_ms,
                "computeMs": started.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "decide" => {
            let candidates = task
                .get("candidates")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let responses = task
                .get("responses")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let rollout_started = Instant::now();
            let mut per_candidate = Vec::new();
            let mut branch_total = 0usize;
            for cand in candidates.iter() {
                let s1 = action_from_wire(cand);
                let mut worst: Option<f64> = None;
                let mut per_response = Vec::new();
                for resp in responses.iter() {
                    let s2 = action_from_wire(resp);
                    let mut working = state.clone();
                    let branches = generate_instructions_from_move_pair(
                        &mut working,
                        &s1,
                        &s2,
                        branch_on_damage,
                    );
                    let mut expected = 0.0;
                    for branch in branches.iter() {
                        working.apply_instructions(&branch.instruction_list);
                        expected += (branch.percentage as f64 / 100.0) * score_state(&working);
                        working.reverse_instructions(&branch.instruction_list);
                    }
                    branch_total += branches.len();
                    per_response.push(json!({
                        "response": resp.clone(),
                        "expectedScore": expected,
                        "branchCount": branches.len(),
                    }));
                    worst = Some(match worst {
                        None => expected,
                        Some(w) => w.min(expected),
                    });
                }
                per_candidate.push(json!({
                    "candidate": cand.clone(),
                    "worstScore": worst,
                    "perResponse": per_response,
                }));
            }
            let mut best_label: Option<Value> = None;
            let mut best_score = f64::NEG_INFINITY;
            for entry in per_candidate.iter() {
                if let Some(w) = entry.get("worstScore").and_then(Value::as_f64) {
                    if w > best_score {
                        best_score = w;
                        best_label = entry.get("candidate").cloned();
                    }
                }
            }
            json!({
                "id": id,
                "candidates": per_candidate,
                "label": best_label,
                "labelScore": if best_label.is_some() { json!(best_score) } else { Value::Null },
                "branchCount": branch_total,
                "conversionMs": conversion_ms,
                "rolloutMs": rollout_started.elapsed().as_secs_f64() * 1000.0,
                "computeMs": started.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "mcts" => {
            let seed = task.get("seed").and_then(Value::as_u64).unwrap_or(1);
            let iterations = task
                .get("iterations")
                .and_then(Value::as_u64)
                .unwrap_or(1000) as u32;
            let max_time_ms = task
                .get("maxTimeMs")
                .and_then(Value::as_u64)
                .unwrap_or(500);
            let out = mcts::run_seeded_duct_mcts(&state, seed, iterations, max_time_ms);
            let mut body = mcts::duct_output_to_json(&state, &out);
            if let Some(obj) = body.as_object_mut() {
                obj.insert("id".to_string(), id);
                obj.insert("conversionMs".to_string(), json!(conversion_ms));
            }
            body
        }
        "datagen" => {
            let seed = task.get("seed").and_then(Value::as_u64).unwrap_or(1);
            let iterations = task
                .get("iterations")
                .and_then(Value::as_u64)
                .unwrap_or(1000) as u32;
            let max_turns = task
                .get("maxTurns")
                .and_then(Value::as_u64)
                .unwrap_or(100) as u32;
            let mut body = datagen::run_datagen_game(&state, seed, iterations, max_turns);
            if let Some(obj) = body.as_object_mut() {
                obj.insert("id".to_string(), id);
                obj.insert("conversionMs".to_string(), json!(conversion_ms));
            }
            body
        }
        other => err_value(task, format!("unknown task type: {other}")),
    }
}

fn run_tasks(tasks: &[Value]) -> Vec<Value> {
    let mut results = Vec::with_capacity(tasks.len());
    for task in tasks.iter() {
        let result = catch_unwind(AssertUnwindSafe(|| run_task(task)));
        match result {
            Ok(value) => results.push(value),
            Err(payload) => {
                let message = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "poke-engine panicked".to_string()
                };
                results.push(err_value(task, format!("panic: {message}")));
            }
        }
    }
    results
}

fn batch_tasks(doc: &Value) -> Vec<Value> {
    doc.get("tasks")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// One persistent-mode request line: {"seq":N,"tasks":[...]} ->
/// {"seq":N,"results":[...]}. A malformed line answers
/// {"seq":null,"error":"parse: ..."} so the caller can fail closed while
/// the worker keeps its framing.
fn handle_line(line: &str) -> Value {
    match serde_json::from_str::<Value>(line) {
        Ok(doc) => {
            let seq = doc.get("seq").cloned().unwrap_or(Value::Null);
            json!({"seq": seq, "results": run_tasks(&batch_tasks(&doc))})
        }
        Err(e) => json!({"seq": Value::Null, "error": format!("parse: {e}")}),
    }
}

/// Persistent batched worker: one JSON request per input line, one JSON
/// response line per non-empty request, flushed after each. Returns on EOF.
fn serve_persistent<R: BufRead, W: Write>(input: R, mut output: W) -> std::io::Result<()> {
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = serde_json::to_string(&handle_line(&line)).expect("serialize response");
        output.write_all(response.as_bytes())?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
    Ok(())
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    if std::env::args().skip(1).any(|a| a == "--persistent") {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        serve_persistent(stdin.lock(), stdout.lock()).expect("persistent io");
        return;
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).expect("read stdin");
    let doc: Value = serde_json::from_str(&input).expect("parse stdin json");
    let results = run_tasks(&batch_tasks(&doc));
    println!(
        "{}",
        serde_json::to_string(&json!({"results": results})).expect("serialize results")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_roundtrips_and_scores_zeroish() {
        let state = State::default();
        let serialized = state.serialize();
        let parsed = State::deserialize(&serialized);
        assert_eq!(parsed.serialize(), serialized);
        // Identical default sides: every side-stat term cancels except the
        // +1 speed poke-engine adds to side two in State::default, which the
        // score does not read. Score must be exactly 0.
        let score = score_state(&parsed);
        assert_eq!(score, 0.0, "score={score}");
    }

    #[test]
    fn action_wire_roundtrip_for_move_and_switch() {
        let move_choice = action_from_wire(&json!({"kind":"moveTera","index":2}));
        assert_eq!(
            action_to_wire(&move_choice),
            json!({"kind":"moveTera","index":2})
        );
        let switch = action_from_wire(&json!({"kind":"switch","index":4}));
        assert_eq!(action_to_wire(&switch), json!({"kind":"switch","index":4}));
        assert_eq!(
            action_to_wire(&MoveChoice::None),
            json!({"kind":"none","index":-1})
        );
    }

    #[test]
    fn summary_task_echoes_default_state() {
        let state = State::default().serialize();
        let out = run_task(&json!({"id":"s","type":"summary","state":state}));
        assert_eq!(out.get("id"), Some(&json!("s")));
        let summary = out.get("state").expect("summary state");
        assert_eq!(summary.pointer("/sides/0/pokemon/0/species"), Some(&json!("NONE")));
        assert!(summary.get("winner").is_some());
    }

    #[test]
    fn persistent_line_runs_batch_and_echoes_seq() {
        let state = State::default().serialize();
        let line = json!({"seq":7,"tasks":[{"id":"a","type":"summary","state":state}]}).to_string();
        let out = handle_line(&line);
        assert_eq!(out.get("seq"), Some(&json!(7)));
        assert_eq!(out.pointer("/results/0/id"), Some(&json!("a")));
        assert!(out.get("error").is_none());
    }

    #[test]
    fn persistent_line_reports_parse_error() {
        let out = handle_line("{not json");
        assert_eq!(out.get("seq"), Some(&Value::Null));
        assert!(out
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("")
            .starts_with("parse:"));
    }

    #[test]
    fn persistent_loop_answers_each_line_in_order_and_survives_panics() {
        let state = State::default().serialize();
        let first = json!({"seq":1,"tasks":[{"id":"x","type":"summary","state":state}]}).to_string();
        // Move slot 9 indexes past the four-move array and panics inside the task.
        let second = json!({"seq":2,"tasks":[{"id":"p","type":"damage","state":state,"s1":{"index":9},"s2":{"index":0}}]}).to_string();
        let third = json!({"seq":3,"tasks":[]}).to_string();
        let input = format!("{first}\n\n{second}\ngarbage\n{third}\n");
        let mut out = Vec::new();
        serve_persistent(input.as_bytes(), &mut out).expect("serve");
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("json line"))
            .collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].get("seq"), Some(&json!(1)));
        assert_eq!(lines[1].get("seq"), Some(&json!(2)));
        assert!(lines[1].pointer("/results/0/error").is_some());
        assert!(lines[2].get("error").is_some());
        assert_eq!(lines[3].get("seq"), Some(&json!(3)));
        assert_eq!(lines[3].get("results"), Some(&json!([])));
    }

    #[test]
    fn unknown_species_silently_becomes_none() {
        // poke-engine's PokemonName FromStr defaults unknown names to NONE
        // instead of failing. Callers MUST verify the parsed species echo
        // against the input (scripts/rust-trial.ts does) and route mismatches
        // to the Showdown fallback; this test pins that behavior.
        let bad = State::default().serialize().replacen("NONE,", "NOTAREALMON,", 1);
        let parsed = State::deserialize(&bad);
        assert_eq!(parsed.side_one.pokemon.pkmn[0].id.to_string(), "NONE");
    }

    fn playable_test_state() -> State {
        use poke_engine::choices::{Choices, MOVES};
        use poke_engine::pokemon::PokemonName;
        let mut state = State::default();
        for side in [&mut state.side_one, &mut state.side_two] {
            let p0 = &mut side.pokemon.pkmn[0];
            p0.id = PokemonName::PIKACHU;
            p0.hp = 200;
            p0.maxhp = 200;
            p0.moves.m0.id = Choices::THUNDERBOLT;
            p0.moves.m0.choice = MOVES.get(&Choices::THUNDERBOLT).unwrap().clone();
            p0.moves.m0.pp = 15;
            p0.moves.m1.id = Choices::QUICKATTACK;
            p0.moves.m1.choice = MOVES.get(&Choices::QUICKATTACK).unwrap().clone();
            p0.moves.m1.pp = 30;
            let p1 = &mut side.pokemon.pkmn[1];
            p1.id = PokemonName::GLISCOR;
            p1.hp = 250;
            p1.maxhp = 250;
            p1.moves.m0.id = Choices::EARTHQUAKE;
            p1.moves.m0.choice = MOVES.get(&Choices::EARTHQUAKE).unwrap().clone();
            p1.moves.m0.pp = 10;
            for i in 2..6 {
                side.pokemon.pkmn[i].hp = 0;
            }
        }
        state
    }

    #[test]
    fn mcts_task_returns_normalized_visit_policy() {
        let serialized = playable_test_state().serialize();
        let out = run_task(&json!({
            "id": "m",
            "type": "mcts",
            "state": serialized,
            "iterations": 64,
            "maxTimeMs": 500
        }));
        assert!(out.get("error").is_none());
        let iters = out.get("iterations").and_then(Value::as_u64).unwrap_or(0);
        assert!(iters > 0, "expected positive iterations, got {iters}");
        let s1_policy = out.get("s1Policy").and_then(Value::as_array).expect("s1Policy");
        assert!(s1_policy.len() >= 2);
        let prob_sum: f64 = s1_policy
            .iter()
            .filter_map(|e| e.get("prob").and_then(Value::as_f64))
            .sum();
        assert!((prob_sum - 1.0).abs() < 1e-6, "prob_sum={prob_sum}");
    }

    #[test]
    fn datagen_task_emits_showdown_compatible_rows_and_flags_booster() {
        use poke_engine::engine::items::Items;
        let state = playable_test_state();
        let out = run_task(&json!({
            "id": "dg",
            "type": "datagen",
            "state": state.serialize(),
            "seed": 42,
            "iterations": 32,
            "maxTurns": 5
        }));
        assert_eq!(out.get("schemaVersion"), Some(&json!(features::SCHEMA_VERSION)));
        let rows = out.get("rows").and_then(Value::as_array).expect("rows");
        assert!(!rows.is_empty(), "out={out}");
        let first = &rows[0];
        assert_eq!(first.get("trajectoryQualified"), Some(&json!(true)));
        assert_eq!(first.get("searchTargetQualified"), Some(&json!(true)));
        assert_eq!(first.get("engineTag"), Some(&json!("rust-qualified")));
        let entities = first.get("entities").and_then(Value::as_array).expect("entities");
        assert_eq!(entities.len(), 12);
        let z = first.get("terminalOutcome").and_then(Value::as_f64).unwrap();
        assert!(z == 0.0 || z == 0.5 || z == 1.0);

        // Fail-closed qualification guard on active Booster Energy.
        let mut booster_state = playable_test_state();
        booster_state.side_one.pokemon.pkmn[0].item = Items::BOOSTERENERGY;
        assert_eq!(
            features::qualification_issue(&booster_state),
            Some("booster-energy-active")
        );
    }
}
