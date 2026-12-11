//! A greedy built-in mover.
//!
//! There is no Minions net yet, so `RequestMove` with the SOLVER seat lands
//! here. This is a one-ply heuristic, not a search: it scores every legal
//! action in the current position and plays the best one, and because a turn is
//! a sequence of actions it gets called again for each. That is enough to give
//! the web UI an opponent that takes free kills, walks toward graveyards and
//! spends its money, which is all a placeholder needs to be.
//!
//! Deliberate quirks, so its play is not mistaken for a bug: it never moves its
//! necromancer, and it only attacks with the necromancer when the unsummon
//! actually removes something.

use playground_core::{Game, SearchOutcome};

use crate::bitboard::has;
use crate::game::{Minions, MinionsMove, MinionsState, PHASE_ATTACK};
use crate::map::{dist, NECRO_START, NUM_CELLS};
use crate::units::{Attack, Unit, BUYABLE};

/// Rough worth of a unit, used both for choosing targets and for the value the
/// solver reports back to the UI.
fn unit_value(state: &MinionsState, u: Unit) -> i32 {
    if state.is_canonical_classic() {
        match u {
            Unit::NECROMANCER => return 1000,
            Unit::SKELETON => return 40,
            Unit::SERPENT => return 30,
            Unit::GHOST => return 30,
            Unit::WARG => return 25,
            Unit::ZOMBIE => return 10,
            _ => {}
        }
    }
    if u == Unit::NECROMANCER {
        return 1000;
    }
    i32::from(state.buyable_stats(u).cost) * 10
}

/// Distance from `cell` to the nearest thing worth walking to: a graveyard we
/// do not already hold, or the enemy necromancer.
fn objective_distance(state: &MinionsState, side: u8, cell: u8) -> u32 {
    let mut best = u32::MAX;
    for i in 0..NUM_CELLS as u8 {
        let is_target = if has(state.graveyards, i) {
            state.piece_at(i).is_none_or(|(s, _)| s != side)
        } else {
            state
                .piece_at(i)
                .is_some_and(|(s, u)| s != side && state.stats_for(s, u).necromancer)
        };
        if is_target {
            best = best.min(dist(cell, i));
        }
    }
    best
}

/// What an attack from `from` onto `to` would do: `(damage, bounces, kills)`.
/// Accounts for Wave-4 `CriticalHit`, Wave-5 `Taunt`/`Absorb`/`SoulCatcher`/
/// `Undying`/`ImpendingDoom`, and Wave-6 `ForceBack`.
fn attack_effect(
    state: &MinionsState,
    from: u8,
    to: u8,
    explicit_dmg: Option<u8>,
) -> (u8, bool, bool) {
    let (_, att) = state.piece_at(from).expect("attacker exists");
    let att_stats = state.effective_stats_at(from);
    let def_stats = state.effective_stats_at(to);
    if state.is_force_backed(to) || !state.taunt_allows(from, to) {
        return (0, false, false);
    }
    let dur = state.unit_dur_at(to);
    if dur.absorb_count() > 0 {
        return (0, false, false);
    }
    let has_crit = state
        .spells
        .as_deref()
        .is_some_and(|sp| sp.crit_stacks[to as usize] > 0);
    let (damage, bounce) = match att_stats.attack {
        Attack::Damage(0) => (0, false),
        Attack::Damage(_) if att_stats.flurry => {
            let rem = state.remaining_attack_capacity(from, att);
            let tgt_rem = def_stats.defense.saturating_sub(state.damage_on(to));
            let needed = if has_crit {
                tgt_rem.div_ceil(2)
            } else {
                tgt_rem
            };
            let spend = explicit_dmg.unwrap_or_else(|| (u16::from(rem).min(needed)) as u8);
            let deal = if has_crit {
                spend.saturating_mul(2)
            } else {
                spend
            };
            (deal, false)
        }
        Attack::Damage(d) => (if has_crit { d.saturating_mul(2) } else { d }, false),
        Attack::Unsummon(_) => {
            if def_stats.persistent {
                (if has_crit { 2 } else { 1 }, false)
            } else {
                (0, true)
            }
        }
    };
    if bounce {
        if dur.doom_count() > 0 {
            if dur.soul_catcher_count() > 0 {
                return (0, true, false);
            }
            if dur.has_undying() {
                return (0, false, false);
            }
            return (0, false, true);
        }
        return (0, true, false);
    }
    let lethal = state.damage_on(to).saturating_add(u16::from(damage)) >= def_stats.defense;
    if !lethal {
        return (damage, false, false);
    }
    if def_stats.necromancer {
        return (damage, false, true);
    }
    if dur.soul_catcher_count() > 0 {
        if dur.doom_count() > 0 {
            if dur.soul_catcher_count() >= 2 {
                return (damage, true, false);
            }
            if dur.has_undying() {
                return (damage, false, false);
            }
            return (damage, false, true);
        }
        return (damage, true, false);
    }
    if dur.has_undying() {
        return (damage, false, false);
    }
    (damage, false, true)
}

fn score(state: &MinionsState, mv: &MinionsMove) -> i32 {
    let side = state.side;
    match *mv {
        MinionsMove::EndPhase => 0,
        MinionsMove::Resign => -10_000,
        MinionsMove::Exile { .. } => -1,
        MinionsMove::PickNecro(_) => 0,
        MinionsMove::CastSpell { .. }
        | MinionsMove::CastSpell2 { .. }
        | MinionsMove::SpawnTerrain { .. }
        | MinionsMove::CastSpell3 { .. } => -1,
        MinionsMove::DiscardSpell { .. } => -1,
        MinionsMove::PickSpell { .. } => 0,

        // The greedy bot never cycles (its scores are per unit), so it plays
        // as it did before cyclic moves existed.
        MinionsMove::Cycle { .. } => -1,

        MinionsMove::Attack { from, to } => {
            let (att_sd, att) = state.piece_at(from).expect("attacker exists");
            let (def_sd, def) = state.piece_at(to).expect("target exists");
            let (damage, bounce, kills) = attack_effect(state, from, to, None);
            if state.stats_for(def_sd, def).necromancer && kills {
                return 100_000;
            }
            if kills {
                return 200 + unit_value(state, def);
            }
            if bounce {
                return 150 + unit_value(state, def);
            }
            // Chip damage only, and never worth exposing the necromancer for.
            if state.stats_for(att_sd, att).necromancer {
                -1
            } else {
                30 + damage as i32 * 10
            }
        }

        MinionsMove::AttackSplit { from, to, dmg } => {
            let (att_sd, att) = state.piece_at(from).expect("attacker exists");
            let (def_sd, def) = state.piece_at(to).expect("target exists");
            let (damage, bounce, kills) = attack_effect(state, from, to, Some(dmg));
            if state.stats_for(def_sd, def).necromancer && kills {
                return 100_000;
            }
            if kills {
                return 200 + unit_value(state, def);
            }
            if bounce {
                return 150 + unit_value(state, def);
            }
            if state.stats_for(att_sd, att).necromancer {
                -1
            } else {
                30 + damage as i32 * 10
            }
        }

        MinionsMove::Move { from, to } => {
            let (sd, unit) = state.piece_at(from).expect("mover exists");
            if state.stats_for(sd, unit).necromancer {
                return -1; // the necromancer stays home
            }
            let gain = objective_distance(state, side, from) as i32
                - objective_distance(state, side, to) as i32;
            let mut s = 5 + gain * 8;
            if has(state.graveyards, to) {
                s += 15;
            }
            // Stepping off a graveyard we hold costs income; only do it if the
            // move buys something better.
            if has(state.graveyards, from) {
                s -= 15;
            }
            s
        }

        MinionsMove::Buy(unit) => 40 + unit_value(state, unit) / 5,

        MinionsMove::Spawn { unit, at } => {
            let mut s = 60 + unit_value(state, unit) / 10;
            if has(state.graveyards, at) {
                s += 10;
            }
            // Break ties toward the enemy, so spawns do not pile up behind.
            let enemy_necro = NECRO_START[1 - side as usize];
            s += 9i32.saturating_sub(dist(at, enemy_necro) as i32);
            s
        }
    }
}

/// Material + territory + treasury, from the side to move's point of view,
/// squashed into `[-1, 1]`.
fn evaluate(state: &MinionsState) -> f64 {
    let side = state.side;
    let mut material = 0i32;
    for i in 0..NUM_CELLS as u8 {
        if let Some((s, u)) = state.piece_at(i) {
            if state.stats_for(s, u).necromancer {
                continue; // both are alive, or the game is already over
            }
            material += if s == side {
                unit_value(state, u)
            } else {
                -unit_value(state, u)
            };
        }
    }
    let territory =
        5 * (state.graveyards_held(side) as i32 - state.graveyards_held(1 - side) as i32);
    let treasury = (state.money[side as usize] as i32 - state.money[1 - side as usize] as i32) / 2;
    ((material + territory + treasury) as f64 / 200.0).tanh()
}

pub fn greedy_move(state: &MinionsState) -> SearchOutcome<MinionsMove> {
    let legal = Minions::legal_moves(state);
    assert!(
        !legal.is_empty(),
        "greedy_move called on a terminal position"
    );

    // Buying only makes sense if there is somewhere to put the unit; without
    // this the bot would bank money it can never spend.
    let (total_room, ground_room) = if state.phase == PHASE_ATTACK {
        (0, 0)
    } else {
        let reinf = &state.reinforcements[state.side as usize];
        let held_total: u32 = reinf.iter().map(|&n| n as u32).sum();
        let held_ground: u32 = BUYABLE
            .iter()
            .filter(|&&u| !state.buyable_stats(u).flying)
            .map(|u| reinf[u.reinforcement_slot().expect("buyable")] as u32)
            .sum();
        let all_spawn = state.spawn_bb(state.side);
        let land_spawn =
            all_spawn & !state.blocked_enter_bb_for_stats(&state.buyable_stats(Unit::ZOMBIE));
        (
            all_spawn.count_ones().saturating_sub(held_total),
            land_spawn.count_ones().saturating_sub(held_ground),
        )
    };

    let mut best = legal[0];
    let mut best_score = i32::MIN;
    for mv in &legal {
        if let MinionsMove::Buy(unit) = mv {
            if total_room == 0 || (!state.buyable_stats(*unit).flying && ground_room == 0) {
                continue;
            }
        }
        let s = score(state, mv);
        if s > best_score {
            best_score = s;
            best = *mv;
        }
    }

    SearchOutcome {
        best_move: best,
        value: evaluate(state),
        nodes: legal.len() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::greedy_move;
    use crate::bitboard::{bit, has};
    use crate::game::{encode_cell, MinionsMove, MinionsState};
    use crate::map::{idx, DEFAULT_GRAVEYARD_BB, NECRO_START, NEIGHBORS, NO_CELL};
    use crate::units::Unit;

    #[test]
    fn greedy_move_targets_dynamic_graveyard_not_default() {
        // Place a single zombie adjacent to a custom non-default graveyard cell
        // and ensure greedy_move steps onto it (and scores it higher than default-only cells).
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[NECRO_START[1] as usize] = encode_cell(1, Unit::NECROMANCER);

        let zombie_cell = idx(3, 3);
        s.cells[zombie_cell as usize] = encode_cell(0, Unit::ZOMBIE);
        // Pick a neighbor of (3,3) that is NOT a default graveyard.
        let custom_gy = NEIGHBORS[zombie_cell as usize]
            .iter()
            .copied()
            .find(|&n| {
                n != NO_CELL
                    && n != NECRO_START[0]
                    && n != NECRO_START[1]
                    && !has(DEFAULT_GRAVEYARD_BB, n)
            })
            .expect("non-default neighbor");
        s.graveyards = bit(custom_gy);
        s.prime_nw_hist();

        let out = greedy_move(&s);
        assert_eq!(
            out.best_move,
            MinionsMove::Move {
                from: zombie_cell,
                to: custom_gy
            },
            "greedy solver must move onto the state's dynamic graveyard"
        );
    }
}
