//! Differential parity and end-to-end integration tests for generaling (`techline.rs`),
//! multi-board match rules (`multiboard.rs`), and CGT primitives (`cgt.rs`) against
//! `/home/matir/playground/minions-python/minions/rules/game.py`.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use minions_engine::cgt::{
    accumulate_node_ev, compose_integer_dp, solve_offer_matching, EbmCandidate, EvMode, D_EMB,
    REGIME_ME_WIN, REGIME_NONE,
};
use minions_engine::game::{encode_cell, MinionsMove, MinionsState, MAX_TURNS};
use minions_engine::map::idx;
use minions_engine::multiboard::{BoardDelta, MatchState, TeamSpellPool, TurnPhase, B_MAX};
use minions_engine::spells::{DeckMode, SpellId, MAX_OFFER, NUM_SPELLS, WAVE5_SPELL_MASK};
use minions_engine::techline::{
    ordinary_techline_roster_and_order, GeneralingMove, SpecialTech, TechSlot, TechlineConfig,
    TechlineState, ORDINARY_TECHLINE_UNIT_NAMES, SPECIAL_COPYCAT_BIT, SPECIAL_METAMAGIC_BIT,
    SPECIAL_THAUMATURGY_BIT, ZOMBIE_AVAIL_BIT,
};
use minions_engine::units::{Unit, CLASSIC_AVAIL};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{from_slice, to_vec};

#[derive(Serialize)]
struct OracleMove {
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<u8>,
}

#[derive(Serialize)]
struct OracleScenario {
    board_count: u8,
    order: Vec<String>,
    starting_souls: [u16; 2],
    turns: Vec<Vec<OracleMove>>,
}

#[derive(Serialize)]
struct OracleRequest {
    scenarios: Vec<OracleScenario>,
}

#[derive(Deserialize)]
struct OracleSpecialOwned {
    copycat: bool,
    metamagic: bool,
    thaumaturgy: bool,
}

#[derive(Deserialize)]
struct OracleSnapshot {
    turn_side: u8,
    souls: [i32; 2],
    credits: Vec<Vec<u8>>,
    next_march_idx: usize,
    tech_targets: Vec<usize>,
    teched_units: Vec<Vec<String>>,
    avail_units: Vec<Vec<String>>,
    special_owned: Vec<OracleSpecialOwned>,
    thaumaturgy_active: [bool; 2],
    credits_left: u8,
    board_hand_sizes: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
struct OracleTurnReport {
    side: u8,
    pre_turn: OracleSnapshot,
    pre_eot_souls: [i32; 2],
    eot_board_incomes: Vec<u16>,
    metamagic_draws_total: usize,
    post_eot: OracleSnapshot,
}

#[derive(Deserialize)]
struct OracleScenarioResult {
    board_count: u8,
    turns: Vec<OracleTurnReport>,
}

#[derive(Deserialize)]
struct OracleResponse {
    results: Vec<OracleScenarioResult>,
}

fn slot_to_py_id(slot: TechSlot) -> String {
    match slot {
        TechSlot::Unit(u) => ORDINARY_TECHLINE_UNIT_NAMES[(u - 2) as usize].to_string(),
        TechSlot::Special(sp) => sp.id().to_string(),
    }
}

fn py_id_to_slot(id: &str) -> TechSlot {
    match id {
        "copycat" => TechSlot::Special(SpecialTech::Copycat),
        "metamagic" => TechSlot::Special(SpecialTech::Metamagic),
        "thaumaturgy" => TechSlot::Special(SpecialTech::Thaumaturgy),
        unit_name => {
            let pos = ORDINARY_TECHLINE_UNIT_NAMES
                .iter()
                .position(|&name| name == unit_name)
                .expect("unknown ordinary unit id");
            TechSlot::Unit((2 + pos) as u8)
        }
    }
}

fn move_to_oracle(mv: GeneralingMove) -> OracleMove {
    match mv {
        GeneralingMove::March => OracleMove {
            kind: "march",
            slot: None,
        },
        GeneralingMove::Tech(s) => OracleMove {
            kind: "tech",
            slot: Some(s),
        },
        GeneralingMove::BuyExtraCredit => OracleMove {
            kind: "buy_extra_credit",
            slot: None,
        },
        GeneralingMove::ActivateMetamagic => OracleMove {
            kind: "activate_metamagic",
            slot: None,
        },
        GeneralingMove::ActivateThaumaturgy => OracleMove {
            kind: "activate_thaumaturgy",
            slot: None,
        },
        GeneralingMove::EndGeneraling => OracleMove {
            kind: "end_generaling",
            slot: None,
        },
    }
}

fn invoke_python_oracle(req: &OracleRequest) -> OracleResponse {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = manifest_dir
        .join("../../../python/test_generaling_parity.py")
        .canonicalize()
        .expect("python/test_generaling_parity.py must exist");
    let mut child = Command::new("python3")
        .arg(&script)
        .arg("--oracle")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn python3 oracle");
    {
        let stdin = child.stdin.as_mut().expect("stdin piped");
        let payload = to_vec(req).expect("serialize oracle request");
        stdin.write_all(&payload).expect("write oracle stdin");
    }
    let output = child.wait_with_output().expect("wait for python3 oracle");
    assert!(
        output.status.success(),
        "python3 oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    from_slice(&output.stdout).expect("deserialize oracle response")
}

fn unit_mask_to_sorted_names(mask: u32) -> Vec<String> {
    let mut names = Vec::new();
    for (i, &name) in ORDINARY_TECHLINE_UNIT_NAMES.iter().enumerate() {
        if (mask & (1u32 << (2 + i))) != 0 {
            names.push(name.to_string());
        }
    }
    names.sort();
    names
}

fn make_empty_spell_board(mask: u64, seed: u64) -> MinionsState {
    let mut b = MinionsState::default().with_spells_empty_hands(mask, true, seed);
    if let Some(sp) = b.spells.as_deref_mut() {
        let mut cold = (*sp.cold).clone();
        cold.deck_mode = DeckMode::PerTeamDeck;
        cold.offered = None;
        cold.hands = [[0; NUM_SPELLS]; 2];
        sp.cold = Arc::new(cold);
    }
    b
}

/// Generate a valid randomized multi-turn generaling scenario using Rust's legal move generator,
/// then verify 100% step-by-step parity against `minions-python/minions/rules/game.py`.
#[test]
fn differential_parity_against_minions_python_across_b1_to_5() {
    let mut rng = ChaCha8Rng::seed_from_u64(9001);
    let cfg = TechlineConfig::LOCKED;

    let mut scenarios: Vec<OracleScenario> = Vec::new();
    let mut rust_traces: Vec<(u8, Vec<TechSlot>, [u16; 2], Vec<Vec<GeneralingMove>>)> = Vec::new();

    // Scenario 0: deterministic showcase covering $4n pre-credit buy, Copycat, Metamagic,
    // Thaumaturgy, and ply-3 unlock delay on B = 2.
    {
        let order_slots = vec![
            py_id_to_slot("skeleton"),
            py_id_to_slot("copycat"),
            py_id_to_slot("metamagic"),
            py_id_to_slot("thaumaturgy"),
            py_id_to_slot("serpent"),
        ];
        let turns = vec![
            // Turn 0 (side 0, money=8 = 4n): March, BuyExtraCredit ($4n pre-credit), Tech(0), End
            vec![
                GeneralingMove::March,
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::Tech(0),
                GeneralingMove::EndGeneraling,
            ],
            // Turn 1 (side 1, money=90): March(skeleton blocked), Buy+March(copycat), Buy+Tech(copycat),
            // Buy+Tech(skeleton via Copycat!), Buy+March+Buy+Tech(metamagic), Buy+March+Buy+Tech(thaumaturgy),
            // Buy+ActivateMetamagic, Buy+ActivateThaumaturgy, End.
            vec![
                GeneralingMove::March,
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::March,
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::Tech(1),
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::Tech(0),
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::March,
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::Tech(2),
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::March,
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::Tech(3),
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::ActivateMetamagic,
                GeneralingMove::BuyExtraCredit,
                GeneralingMove::ActivateThaumaturgy,
                GeneralingMove::EndGeneraling,
            ],
            // Turn 2 (side 0): ply 3 unlock of skeleton + Thaumaturgy -$2/board EOT penalty!
            vec![GeneralingMove::March, GeneralingMove::EndGeneraling],
            // Turn 3 (side 1): ply 3 unlock of skeleton for side 1, Thaumaturgy cleared!
            vec![GeneralingMove::March, GeneralingMove::EndGeneraling],
        ];
        scenarios.push(OracleScenario {
            board_count: 2,
            order: order_slots.iter().copied().map(slot_to_py_id).collect(),
            starting_souls: [8, 90],
            turns: turns
                .iter()
                .map(|tm| tm.iter().copied().map(move_to_oracle).collect())
                .collect(),
        });
        rust_traces.push((2, order_slots, [8, 90], turns));
    }

    // Scenarios 1..=20: randomized 6-turn generaling matches across B = 1..=5 on shuffled 22-slot techlines!
    for idx_scen in 0..20 {
        let num_boards = ((idx_scen % B_MAX) + 1) as u8;
        let (_roster, tl_init) = TechlineState::new_ordinary_shuffled(6, &mut rng);
        let order_slots: Vec<TechSlot> = tl_init.slots().to_vec();
        let starting_souls = [
            rng.gen_range(0..=(14 * u16::from(num_boards))),
            rng.gen_range(0..=(14 * u16::from(num_boards))),
        ];
        let mut tl = tl_init;
        let mut money = starting_souls;
        let mut side = 0u8;
        let mut turns: Vec<Vec<GeneralingMove>> = Vec::new();

        for _turn in 0..6 {
            let mut m_eff = money[side as usize];
            let mut turn_moves = Vec::new();
            let mut buys_this_turn = 0u8;
            loop {
                let mut legal = tl.legal_moves(cfg, side, num_boards, m_eff, true, true);
                // Keep randomized scenarios realistic (<= 3 extra credit buys per turn).
                if buys_this_turn >= 3 {
                    legal.retain(|&m| m != GeneralingMove::BuyExtraCredit);
                }
                let mv = legal[rng.gen_range(0..legal.len())];
                if mv == GeneralingMove::BuyExtraCredit {
                    buys_this_turn += 1;
                }
                tl.apply_move(cfg, side, num_boards, &mut m_eff, mv, true, true)
                    .expect("legal move must succeed");
                turn_moves.push(mv);
                if mv == GeneralingMove::EndGeneraling {
                    break;
                }
            }
            // No board buys/graveyards in pure generaling parity trace -> base income = 3 - thaum_pen per board.
            let pen = tl.eot_thaumaturgy_penalty_per_board(cfg, side);
            let per_board_inc = 3u16.saturating_sub(pen);
            money[side as usize] = m_eff + per_board_inc * u16::from(num_boards);
            tl.end_turn(side);
            side = 1 - side;
            turns.push(turn_moves);
        }

        scenarios.push(OracleScenario {
            board_count: num_boards,
            order: order_slots.iter().copied().map(slot_to_py_id).collect(),
            starting_souls,
            turns: turns
                .iter()
                .map(|tm| tm.iter().copied().map(move_to_oracle).collect())
                .collect(),
        });
        rust_traces.push((num_boards, order_slots, starting_souls, turns));
    }

    let oracle_resp = invoke_python_oracle(&OracleRequest { scenarios });
    assert_eq!(oracle_resp.results.len(), rust_traces.len());

    // Replay every scenario through Rust `MatchState` and assert 100% parity against `minions-python`!
    for (s_idx, ((num_boards, order_slots, starting_souls, turns), py_res)) in
        rust_traces.iter().zip(oracle_resp.results.iter()).enumerate()
    {
        assert_eq!(*num_boards, py_res.board_count);
        let tl = TechlineState::from_order(order_slots);
        let boards: Vec<MinionsState> = (0..*num_boards)
            .map(|b| make_empty_spell_board(WAVE5_SPELL_MASK, 100 + b as u64))
            .collect();
        let pool = TeamSpellPool::new(WAVE5_SPELL_MASK, [77 + s_idx as u64, 88 + s_idx as u64]);
        let mut ms = MatchState::new(
            boards,
            Some(cfg),
            Some(tl),
            *starting_souls,
            5,
            MAX_TURNS,
            0,
            Some(pool),
        )
        .expect("MatchState::new");

        for (t_idx, (turn_moves, py_turn)) in turns.iter().zip(py_res.turns.iter()).enumerate() {
            assert_eq!(ms.side, py_turn.side, "scen {} turn {} side", s_idx, t_idx);
            let cur_tl = ms.techline.unwrap();
            assert_eq!(
                ms.money[0] as i32, py_turn.pre_turn.souls[0],
                "scen {} turn {} pre money[0]",
                s_idx, t_idx
            );
            assert_eq!(
                ms.money[1] as i32, py_turn.pre_turn.souls[1],
                "scen {} turn {} pre money[1]",
                s_idx, t_idx
            );
            assert_eq!(
                cur_tl.march_frontier[ms.side as usize] as usize,
                py_turn.pre_turn.next_march_idx,
                "scen {} turn {} frontier",
                s_idx,
                t_idx
            );
            assert_eq!(
                cur_tl.credits_left, py_turn.pre_turn.credits_left,
                "scen {} turn {} credits_left",
                s_idx, t_idx
            );
            // Verify exact ply-3 unlock parity on `avail_this_turn`!
            for s in 0..2 {
                assert_eq!(
                    unit_mask_to_sorted_names(cur_tl.avail_this_turn[s]),
                    py_turn.pre_turn.avail_units[s],
                    "scen {} turn {} side {} avail_this_turn mismatch",
                    s_idx,
                    t_idx,
                    s
                );
                assert_eq!(
                    unit_mask_to_sorted_names(cur_tl.teched[s]),
                    py_turn.pre_turn.teched_units[s],
                    "scen {} turn {} side {} teched mismatch",
                    s_idx,
                    t_idx,
                    s
                );
                assert_eq!(
                    &cur_tl.credits[s][..order_slots.len()],
                    py_turn.pre_turn.credits[s].as_slice(),
                    "scen {} turn {} side {} credits",
                    s_idx,
                    t_idx,
                    s
                );
                assert_eq!(
                    (cur_tl.special_owned[s] & SPECIAL_COPYCAT_BIT) != 0,
                    py_turn.pre_turn.special_owned[s].copycat
                );
                assert_eq!(
                    (cur_tl.special_owned[s] & SPECIAL_METAMAGIC_BIT) != 0,
                    py_turn.pre_turn.special_owned[s].metamagic
                );
                assert_eq!(
                    (cur_tl.special_owned[s] & SPECIAL_THAUMATURGY_BIT) != 0,
                    py_turn.pre_turn.special_owned[s].thaumaturgy
                );
            }
            assert_eq!(cur_tl.thaumaturgy_active, py_turn.pre_turn.thaumaturgy_active);

            // Execute generaling moves in Rust `MatchState`.
            let mut rust_metamagic_draws = 0usize;
            for &mv in turn_moves {
                ms.apply_generaling_move(mv)
                    .expect("apply_generaling_move must succeed");
                if ms.phase == TurnPhase::SpellRevealChance {
                    let drawn = ms.resolve_spell_reveal_random().expect("resolve reveal");
                    if mv == GeneralingMove::ActivateMetamagic {
                        rust_metamagic_draws += drawn.len();
                    }
                }
            }
            assert_eq!(ms.phase, TurnPhase::BoardPlay);
            assert_eq!(
                rust_metamagic_draws, py_turn.metamagic_draws_total,
                "scen {} turn {} metamagic draws",
                s_idx, t_idx
            );
            // At EndGeneraling (`must_complete_count == 0`), Rust `m_eff_rem` == Python `pre_eot_souls[side]`!
            assert_eq!(
                ms.m_eff_rem as i32, py_turn.pre_eot_souls[ms.side as usize],
                "scen {} turn {} pre-EOT money mismatch",
                s_idx, t_idx
            );

            // Check per-board Thaumaturgy income penalty parity!
            let pen = ms.current_thaumaturgy_penalty_per_board();
            let rust_per_board_inc = 3u16.saturating_sub(pen);
            for &py_inc in &py_turn.eot_board_incomes {
                assert_eq!(
                    rust_per_board_inc, py_inc,
                    "scen {} turn {} EOT income mismatch",
                    s_idx, t_idx
                );
            }

            // Apply zero-buy board deltas matching the pure-generaling EOT income.
            let deltas: Vec<BoardDelta> = (0..*num_boards as usize)
                .map(|b| BoardDelta {
                    buy_spend: 0,
                    doom_rebate_collected: 0,
                    max_doom_rebate: 0,
                    adjusted_spend_me: 0,
                    eot_income_me: rust_per_board_inc,
                    rebate_opp: 0,
                    d_points_me: 0,
                    d_points_opp: 0,
                    offer_pick_slot: None,
                    next_board: ms.boards[b].clone().unwrap(),
                })
                .collect();
            ms.apply_board_deltas(&deltas).expect("apply_board_deltas");
            assert_eq!(ms.phase, TurnPhase::BetweenColorChance);
            assert_eq!(ms.side, py_turn.post_eot.turn_side);
            assert_eq!(ms.money[0] as i32, py_turn.post_eot.souls[0]);
            assert_eq!(ms.money[1] as i32, py_turn.post_eot.souls[1]);
            assert_eq!(
                ms.techline.unwrap().thaumaturgy_active,
                py_turn.post_eot.thaumaturgy_active
            );
            assert!(ms.check_spell_conservation(0));
            assert!(ms.check_spell_conservation(1));
            ms.begin_next_turn_random().expect("begin_next_turn_random");
            // Verify tech targets parity on next turn.
            let next_targets: Vec<usize> = (0..order_slots.len())
                .filter(|&i| ms.techline.unwrap().is_tech_target(ms.side, i))
                .collect();
            assert_eq!(next_targets, py_turn.post_eot.tech_targets);
            let _ = &py_turn.post_eot.board_hand_sizes;
        }
    }
}

/// Real end-to-end test of the locked Max-Doom-Rebate baseline trick:
/// a friendly Skeleton carrying `ImpendingDoom` (`rebate = $2`) raises `m_eff` from `$3` to `$5`,
/// legally funding a `$5` `BuyExtraCredit` on `B = 1`!
/// - Exiling the doomed Skeleton during `BoardPlay` collects the `$2` mid-turn rebate
///   (`adjusted_spend_me = 0 <= m_eff_rem = 0`), succeeding with exact final money `3 - 5 + 2 + inc`.
/// - Failing to exile the doomed Skeleton produces `adjusted_spend_me = 2 > m_eff_rem = 0`,
///   and is cleanly rejected by `apply_board_deltas`.
#[test]
fn doom_rebate_funded_extra_credit_buy_end_to_end() {
    let cfg = TechlineConfig::LOCKED;
    let (roster, canonical) = ordinary_techline_roster_and_order(5);
    let tl = TechlineState::from_order(&canonical);

    let mut board = MinionsState::default().with_spells_empty_hands(WAVE5_SPELL_MASK, true, 55);
    board.roster = roster;
    board.avail = [ZOMBIE_AVAIL_BIT, ZOMBIE_AVAIL_BIT];
    // Place a friendly Skeleton (`Unit(2)`, rebate = 2) on cell (3, 3) with ImpendingDoom!
    let skel_cell = idx(3, 3);
    let skel_unit = Unit::slot(0); // Unit(2) = skeleton
    let skel_def = board.unit_def_for(0, skel_unit);
    assert_eq!(skel_def.rebate, 2, "skeleton rebate must be 2");
    board.cells[skel_cell as usize] = encode_cell(0, skel_unit);
    board.pstate[skel_cell as usize] = 0;
    if let Some(sp) = board.spells.as_deref_mut() {
        let st = skel_def.to_unit_stats();
        sp.unit_durs[skel_cell as usize].apply_spell(&st, SpellId::ImpendingDoom);
        sp.refresh_has_any_dur();
    }
    assert_eq!(board.max_collectable_doom_rebate(0), 2);

    let pool = TeamSpellPool::new(WAVE5_SPELL_MASK, [11, 22]);
    let mut ms = MatchState::new(
        vec![board],
        Some(cfg),
        Some(tl),
        [3, 4], // M = 3 < 5, but R_doom = 2 => m_eff = 5!
        2,
        MAX_TURNS,
        0,
        Some(pool),
    )
    .expect("MatchState::new");

    assert_eq!(ms.r_doom_board[0], 2);
    assert_eq!(ms.r_doom_total, 2);
    assert_eq!(ms.m_eff_rem, 5);

    // BuyExtraCredit costs $5 -> funded by $3 cash + $2 collectable doom rebate!
    ms.apply_generaling_move(GeneralingMove::BuyExtraCredit)
        .expect("doom-rebate-funded BuyExtraCredit must be legal");
    assert_eq!(ms.m_eff_rem, 0);
    ms.resolve_spell_reveal_random().unwrap();
    assert_eq!(ms.spell_pool.as_ref().unwrap().offer_row.len(), 3); // B+1+1 = 3

    // Spend the 2 credits: March slot 0, March slot 1 (no refund), EndGeneraling -> m_eff_rem stays 0.
    ms.apply_generaling_move(GeneralingMove::March).unwrap();
    ms.apply_generaling_move(GeneralingMove::March).unwrap();
    ms.apply_generaling_move(GeneralingMove::EndGeneraling).unwrap();
    assert_eq!(ms.phase, TurnPhase::BoardPlay);
    assert_eq!(ms.m_eff_rem, 0);

    // Case B: Skipping Exile leaves adjusted_spend_me = 2 > m_eff_rem = 0 -> rejected!
    let mut ms_fail = ms.clone();
    let pass_actions = [MinionsMove::PickSpell { idx: 0 }, MinionsMove::EndPhase];
    assert!(
        ms_fail.execute_board_turn(&[0], &[&pass_actions]).is_err(),
        "must reject BoardPlay that fails to collect committed doom rebate"
    );

    // Case A: Exiling the doomed Skeleton mid-turn collects $2 rebate -> adjusted_spend_me = 0 <= 0!
    let exile_actions = [
        MinionsMove::Exile { at: skel_cell },
        MinionsMove::PickSpell { idx: 0 },
        MinionsMove::EndPhase,
    ];
    let deltas = ms
        .execute_board_turn(&[0], &[&exile_actions])
        .expect("exiling doomed unit settles doom-funded credit");
    assert_eq!(deltas[0].doom_rebate_collected, 2);
    assert_eq!(deltas[0].buy_spend, 0);
    assert_eq!(deltas[0].adjusted_spend_me, 0);
    // Exact final money: M(3) - credit(5) + doom_rebate(2) + eot_income == eot_income!
    assert_eq!(ms.money[0], deltas[0].eot_income_me);
    assert!(ms.check_spell_conservation(0));
}

/// Real end-to-end test of ply-3 unlock enforcement during `step_board_for_match`:
/// a unit completed on Turn 0 cannot be bought on Turn 0, and becomes buyable on Turn 2 (ply 3).
#[test]
fn ply3_unlock_delay_enforced_by_board_play() {
    let cfg = TechlineConfig::LOCKED;
    let (roster, canonical) = ordinary_techline_roster_and_order(5);
    let tl = TechlineState::from_order(&canonical);

    let mut board = MinionsState::default();
    board.roster = roster;
    board.avail = [ZOMBIE_AVAIL_BIT, ZOMBIE_AVAIL_BIT];
    board.spawn_locked = false; // Allow buying on Turn 0 to verify avail gating specifically!

    let mut ms = MatchState::new(
        vec![board],
        Some(cfg),
        Some(tl),
        [20, 20],
        2,
        MAX_TURNS,
        0,
        None,
    )
    .unwrap();

    // Side 0 marches & completes slot 0 = Skeleton (`Unit::slot(0)`, cost = 4).
    ms.apply_generaling_move(GeneralingMove::March).unwrap();
    ms.apply_generaling_move(GeneralingMove::BuyExtraCredit).unwrap();
    ms.apply_generaling_move(GeneralingMove::Tech(0)).unwrap();
    ms.apply_generaling_move(GeneralingMove::EndGeneraling).unwrap();

    // Attempt to buy Skeleton on Turn 0 (ply 1) MUST fail!
    let buy_skel = [
        MinionsMove::EndPhase, // Attack -> Spawn
        MinionsMove::Buy(Unit::slot(0)),
        MinionsMove::EndPhase,
    ];
    let mut ms_illegal = ms.clone();
    assert!(
        ms_illegal.execute_board_turn(&[16], &[&buy_skel]).is_err(),
        "Skeleton must NOT be buyable on the same turn it was completed"
    );

    // Pass Turn 0, then Side 1 passes Turn 1.
    let pass = [MinionsMove::EndPhase, MinionsMove::EndPhase];
    ms.execute_board_turn(&[16], &[&pass]).unwrap();
    ms.begin_next_turn_random().unwrap();
    ms.apply_generaling_move(GeneralingMove::March).unwrap();
    ms.apply_generaling_move(GeneralingMove::EndGeneraling).unwrap();
    ms.execute_board_turn(&[20], &[&pass]).unwrap();
    ms.begin_next_turn_random().unwrap();

    // Turn 2 (ply 3): Side 0 now has Skeleton in `avail_this_turn[0]` -> Buy succeeds!
    ms.apply_generaling_move(GeneralingMove::March).unwrap();
    ms.apply_generaling_move(GeneralingMove::EndGeneraling).unwrap();
    let m_avail = ms.m_eff_rem;
    let deltas = ms
        .execute_board_turn(&[m_avail], &[&buy_skel])
        .expect("Skeleton MUST be buyable on ply 3");
    assert_eq!(deltas[0].buy_spend, 4);
    assert_eq!(ms.boards[0].as_ref().unwrap().reinforcements[0][1], 1);
    let _ = CLASSIC_AVAIL;
}

/// Smoke integration test tying `cgt.rs` (`compose_integer_dp`, `solve_offer_matching`,
/// `accumulate_node_ev`) together across `B = 5` boards.
#[test]
fn cgt_pipeline_b5_integration_smoke() {
    let mut per_board_storage: Vec<Vec<EbmCandidate>> = Vec::with_capacity(B_MAX);
    for b in 0..B_MAX {
        per_board_storage.push(vec![
            EbmCandidate {
                regime_c: REGIME_NONE,
                adjusted_spend_m: 0,
                inc_me: 3,
                reb_opp: 0,
                feas_f: 0.98,
                val_w: 0.10 + 0.01 * (b as f32),
                next_z_b: [0; D_EMB],
            },
            EbmCandidate {
                regime_c: REGIME_ME_WIN,
                adjusted_spend_m: 4,
                inc_me: 4,
                reb_opp: 2,
                feas_f: 0.45,
                val_w: 0.85,
                next_z_b: [1; D_EMB],
            },
        ]);
    }
    let slices: Vec<&[EbmCandidate]> = per_board_storage.iter().map(Vec::as_slice).collect();
    let top4 = compose_integer_dp(&slices, 8, 4);
    assert_eq!(top4.len(), 4);
    assert_eq!(top4[0].d_points_me, 2, "budget 8 affords exactly two 4-spend wins");
    assert!(top4[0].total_adjusted_spend <= 8);

    // Offer matching over B = 5 boards and 8 offers (`B + 1 + 2`).
    let mut scores = [[None; MAX_OFFER]; B_MAX];
    let no_pick = [Some(0.0); B_MAX];
    for b in 0..B_MAX {
        scores[b][b] = Some(10.0);
        scores[b][b + 1] = Some(2.0);
    }
    let matching = solve_offer_matching(B_MAX, 8, &scores, &no_pick);
    assert!(matching.feasible);
    assert!((matching.total_value - 50.0).abs() < 1e-9);

    let ev_opus = accumulate_node_ev(&per_board_storage[0], 0.0, EvMode::ChainComonotone);
    let ev_carb = accumulate_node_ev(&per_board_storage[0], 0.0, EvMode::FeasBoltzmann);
    assert!(ev_opus > 0.10 && ev_opus < 0.85);
    assert!(ev_carb > 0.10 && ev_carb < 0.85);
}
