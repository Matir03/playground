//! The tier-2 head's view of a lattice node (2026-10-06, the user's design).
//!
//! Instead of the steps view's *projected* board (which overwrote an
//! undecided friend when a decided mover claimed its cell, and carried a
//! `next` marker the order-free lattice does not have), a node is the
//! turn's original position plus the decisions so far, side by side:
//!
//! | planes  | what                                                        |
//! |---------|-------------------------------------------------------------|
//! | 0..12   | original units (mover 0..6, opponent 6..12, by `Unit`)      |
//! | 12      | graveyards                                                  |
//! | 13..16  | decided enemy fates: stay, killed, unsummoned (on the enemy) |
//! | 16      | decided friends (on their origin)                           |
//! | 17..23  | final friendly units (by `Unit`), at their final cell: a     |
//! |         | decided move's destination (stays included) or a spawn       |
//! | 23      | the final unit there is a spawn                             |
//! | 24      | (`lview_v2`) decided `spawn == 0` (no spawn on that cell)   |
//!
//! Scalars (the first 13 of the steps layout's 16 in V1; all 16 in `lview_v2`):
//! money of both sides and reinforcements projected through the decisions (kill
//! rebates, unsummoned units' reinforcements, decided spawns' costs), and the
//! turns left. In `lview_v2`, the 4 dead `persistent` reinforcement slots and
//! `sc[13..16]` carry tactical/stage features:
//! - `sc[3]`: `(my_nw - opp_nw) / 20.0`
//! - `sc[6]`: mover's Necromancer empty adjacent escape hexes `/ 6.0`
//! - `sc[8]`: opponent's Necromancer empty adjacent escape hexes `/ 6.0`
//! - `sc[11]`: `(my_gy - opp_gy) / 4.0`
//! - `sc[13]`: `(stage == Stage::Moves) as f32`
//! - `sc[14]`: `(stage == Stage::Spawns) as f32`
//! - `sc[15]`: undecided spawn cells `/ 10.0` in `Stage::Spawns`, else `0.0`
//!
//! Outputs are per cell in separate ranges per kind of variable: fates
//! (`TARGET_*`), moves (offsets), spawns (0 = nothing, else the unit code).
//! [`net_slot`] maps a variable's choice to its slot.

use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};
use crate::game::{net_worth, MinionsState, MAX_TURNS};
use crate::map::{IS_GRAVEYARD, NUM_CELLS};
use crate::steps::{Stage, StepState, MAX_ACTIVE, N_SCALARS};
use crate::turn::{
    TurnSpec, MOVE_DEST, NO_MOVE, N_OFFSETS, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{Unit, BUYABLE};

pub const LV_UNITS: usize = 0;
pub const LV_GRAVE: usize = 12;
pub const LV_FATE: usize = 13;
pub const LV_DECIDED: usize = 16;
pub const LV_FINAL: usize = 17;
pub const LV_SPAWNED: usize = 23;
pub const LV_SPAWN_SKIP: usize = 24;
pub const LV_PLANES: usize = 24;
pub const LV_SCALARS: usize = 13;
pub const LV_PLANES_V2: usize = 25;
pub const LV_SCALARS_V2: usize = 16;

const GY_BB: Bb = {
    let mut b: Bb = 0;
    let mut i = 0;
    while i < NUM_CELLS {
        if IS_GRAVEYARD[i] {
            b |= 1u128 << i;
        }
        i += 1;
    }
    b
};

pub const FATE_SLOTS: usize = 3;
pub const MOVE_SLOTS: usize = N_OFFSETS;
pub const SPAWN_SLOTS: usize = 6;
pub const FATE_OFF: usize = 0;
pub const MOVE_OFF: usize = FATE_SLOTS;
pub const SPAWN_OFF: usize = FATE_SLOTS + MOVE_SLOTS;
/// Output slots per cell.
pub const NET_SLOTS: usize = FATE_SLOTS + MOVE_SLOTS + SPAWN_SLOTS;

/// The output slot of `choice` for a variable decided at stage `stage`.
pub fn net_slot(stage: Stage, choice: u8) -> u8 {
    let off = match stage {
        Stage::Fates => FATE_OFF,
        Stage::Moves => MOVE_OFF,
        Stage::Spawns | Stage::Terminal => SPAWN_OFF,
    };
    (off + choice as usize) as u8
}

/// The decisions of a (partial) turn: which enemies are fated, which
/// friends' moves and which spawn cells are decided; choices from `spec`.
struct Decided<'a> {
    spec: &'a TurnSpec,
    fated: Bb,
    movers: Bb,
    spawns: Bb,
}

fn decided_of(s: &StepState) -> Decided<'_> {
    let all = |v: &[u8]| v.iter().fold(0, |b, &c| b | bit(c));
    let (fated, movers, spawns) = match s.stage {
        Stage::Fates => (all(&s.enemies[..s.idx]), 0, 0),
        Stage::Moves => (all(&s.enemies), all(&s.friends[..s.idx]), 0),
        Stage::Spawns => (
            all(&s.enemies),
            all(&s.friends),
            all(&s.spawn_cells[..s.idx]),
        ),
        Stage::Terminal => (all(&s.enemies), all(&s.friends), all(&s.spawn_cells)),
    };
    Decided {
        spec: &s.spec,
        fated,
        movers,
        spawns,
    }
}

fn encode_ver(
    base: &MinionsState,
    d: &Decided,
    v2: bool,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    act.clear();
    let mut push = |p: usize, c: u8| act.push((p * NUM_CELLS + c as usize) as u16);
    for c in 0..NUM_CELLS as u8 {
        if let Some((side, u)) = base.piece_at(c) {
            push(LV_UNITS + side as usize * 6 + u as usize, c);
        }
        if IS_GRAVEYARD[c as usize] {
            push(LV_GRAVE, c);
        }
    }
    decided_planes_ver(base, d, d.fated, d.movers, d.spawns, v2, act);
    act.truncate(MAX_ACTIVE);
    scalars_ver(base, d, v2, sc);
}

/// The plane features of the decided cells among `fated`, `movers` and
/// `spawns` (subsets of `d`'s), in [`encode_ver`]'s order.
fn decided_planes_ver(
    base: &MinionsState,
    d: &Decided,
    fated: Bb,
    movers: Bb,
    spawns: Bb,
    v2: bool,
    act: &mut Vec<u16>,
) {
    let mut push = |p: usize, c: u8| act.push((p * NUM_CELLS + c as usize) as u16);
    for e in cells(fated) {
        let plane = match d.spec.targets[e as usize] {
            TARGET_STAY => 0,
            TARGET_KILL => 1,
            TARGET_UNSUMMON => 2,
            _ => continue,
        };
        push(LV_FATE + plane, e);
    }
    for f in cells(movers) {
        push(LV_DECIDED, f);
        let k = d.spec.moves[f as usize];
        // a decided mover that stays (NO_MOVE) ends on its own cell (2026-11-04: indexed MOVE_DEST with 255 and
        // panicked two workers in a 32-in-flight run)
        let dest = if k == NO_MOVE {
            f
        } else {
            MOVE_DEST[f as usize][k as usize]
        };
        if let (Some((_, u)), true) = (base.piece_at(f), (dest as usize) < NUM_CELLS) {
            push(LV_FINAL + u as usize, dest);
        }
    }
    for c in cells(spawns) {
        let code = d.spec.spawns[c as usize];
        if code == 0 {
            if v2 {
                push(LV_SPAWN_SKIP, c);
            }
            continue;
        }
        let Some(u) = Unit::from_index(code) else {
            continue;
        };
        push(LV_FINAL + u as usize, c);
        push(LV_SPAWNED, c);
    }
}

/// [`encode_ver`]'s scalars: money and reinforcements after the decided fates'
/// rebates and unsummons and the decided spawns, and the turns left (plus
/// `lview_v2` projected net-worth diff, Necromancer escape counts, and
/// graveyard diff when `v2` is true).
fn scalars_ver(base: &MinionsState, d: &Decided, v2: bool, sc: &mut [f32; N_SCALARS]) {
    let mut money = base.money;
    let mut reinf = base.reinforcements;
    for e in cells(d.fated) {
        let t = d.spec.targets[e as usize];
        if let Some((side, u)) = base.piece_at(e) {
            if t == TARGET_KILL {
                money[side as usize] = money[side as usize].saturating_add(u.stats().rebate);
            } else if t == TARGET_UNSUMMON {
                if let Some(slot) = u.reinforcement_slot() {
                    reinf[side as usize][slot] = reinf[side as usize][slot].saturating_add(1);
                }
            }
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() else {
            continue;
        };
        // A spawn takes a reinforcement, or buys one first.
        if let Some(slot) = u.reinforcement_slot() {
            if reinf[0][slot] > 0 {
                reinf[0][slot] -= 1;
            } else {
                money[0] = money[0].saturating_sub(u.stats().cost);
            }
        }
    }
    sc.fill(0.0);
    sc[0] = f32::from(money[0]) / 10.0;
    sc[1] = f32::from(money[1]) / 10.0;
    for (side, r) in reinf.iter().enumerate() {
        for (slot, &n) in r.iter().enumerate() {
            sc[2 + side * 5 + slot] = f32::from(n);
        }
    }
    sc[12] = MAX_TURNS.saturating_sub(base.turn) as f32 / 30.0;
    if v2 {
        v2_board_scalars(base, d, &money, &reinf, sc);
    }
}

fn v2_board_scalars(
    base: &MinionsState,
    d: &Decided,
    money: &[u16; 2],
    reinf: &[[u8; BUYABLE.len()]; 2],
    sc: &mut [f32; N_SCALARS],
) {
    let mut nw = [i32::from(money[0]), i32::from(money[1])];
    for side in 0..2 {
        for (slot, &n) in reinf[side].iter().enumerate() {
            nw[side] += i32::from(n) * i32::from(BUYABLE[slot].stats().cost);
        }
    }
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    for c in 0..NUM_CELLS as u8 {
        let Some((side, u)) = base.piece_at(c) else {
            continue;
        };
        if side == 0 {
            nw[0] += i32::from(u.stats().cost);
            if has(d.movers, c) {
                let k = d.spec.moves[c as usize];
                let dest = if k == NO_MOVE {
                    c
                } else {
                    MOVE_DEST[c as usize][k as usize]
                };
                if (dest as usize) < NUM_CELLS {
                    my_bb |= bit(dest);
                    if u == Unit::Necromancer {
                        my_necro = Some(dest);
                    }
                }
            } else {
                my_bb |= bit(c);
                if u == Unit::Necromancer {
                    my_necro = Some(c);
                }
            }
        } else {
            let removed = has(d.fated, c)
                && matches!(
                    d.spec.targets[c as usize],
                    TARGET_KILL | TARGET_UNSUMMON
                );
            if !removed {
                nw[1] += i32::from(u.stats().cost);
                opp_bb |= bit(c);
                if u == Unit::Necromancer {
                    opp_necro = Some(c);
                }
            }
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() {
            nw[0] += i32::from(u.stats().cost);
            my_bb |= bit(c);
        }
    }
    let empty = FULL & !(my_bb | opp_bb);
    let my_esc = my_necro.map_or(0, |c| (dilate(bit(c)) & empty).count_ones());
    let opp_esc = opp_necro.map_or(0, |c| (dilate(bit(c)) & empty).count_ones());
    let my_gy = (my_bb & GY_BB).count_ones() as i32;
    let opp_gy = (opp_bb & GY_BB).count_ones() as i32;

    sc[3] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[8] = opp_esc as f32 / 6.0;
    sc[11] = (my_gy - opp_gy) as f32 / 4.0;
}

/// A lattice node's features (a turn start included: nothing decided).
pub fn node_features(s: &StepState, act: &mut Vec<u16>, sc: &mut [f32; N_SCALARS]) {
    node_features_ver(s, false, act, sc);
}

/// A lattice node's `lview_v2` features.
pub fn node_features_v2(s: &StepState, act: &mut Vec<u16>, sc: &mut [f32; N_SCALARS]) {
    node_features_ver(s, true, act, sc);
}

/// A lattice node's features in V1 (`v2 = false`) or `lview_v2` (`v2 = true`).
pub fn node_features_ver(s: &StepState, v2: bool, act: &mut Vec<u16>, sc: &mut [f32; N_SCALARS]) {
    encode_ver(&s.base, &decided_of(s), v2, act, sc);
    post_scalars(s, v2, sc);
}

/// [`node_features`]' scalars alone.
pub fn node_scalars(s: &StepState, sc: &mut [f32; N_SCALARS]) {
    node_scalars_ver(s, false, sc);
}

/// [`node_features_v2`]' scalars alone.
pub fn node_scalars_v2(s: &StepState, sc: &mut [f32; N_SCALARS]) {
    node_scalars_ver(s, true, sc);
}

/// [`node_features_ver`]' scalars alone.
pub fn node_scalars_ver(s: &StepState, v2: bool, sc: &mut [f32; N_SCALARS]) {
    scalars_ver(&s.base, &decided_of(s), v2, sc);
    post_scalars(s, v2, sc);
}

/// The plane features `child` has beyond `parent` (`child` = `parent` plus
/// decisions, same turn start): false when that does not hold (a decided
/// cell went away), and the caller recomputes from scratch. Untruncated
/// (the caller checks the `MAX_ACTIVE` bound).
pub fn step_added_planes(parent: &StepState, child: &StepState, out: &mut Vec<u16>) -> bool {
    step_added_planes_ver(parent, child, false, out)
}

/// [`step_added_planes`] in `lview_v2`.
pub fn step_added_planes_v2(parent: &StepState, child: &StepState, out: &mut Vec<u16>) -> bool {
    step_added_planes_ver(parent, child, true, out)
}

/// [`step_added_planes`] in V1 or `lview_v2`.
pub fn step_added_planes_ver(
    parent: &StepState,
    child: &StepState,
    v2: bool,
    out: &mut Vec<u16>,
) -> bool {
    out.clear();
    let (p, c) = (decided_of(parent), decided_of(child));
    if p.fated & !c.fated != 0 || p.movers & !c.movers != 0 || p.spawns & !c.spawns != 0 {
        return false;
    }
    decided_planes_ver(
        &child.base,
        &c,
        c.fated & !p.fated,
        c.movers & !p.movers,
        c.spawns & !p.spawns,
        v2,
        out,
    );
    true
}

/// [`step_added_planes`] and the child's [`node_scalars`] in one pass.
pub fn step_delta_parts(
    parent: &StepState,
    child: &StepState,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    step_delta_parts_ver(parent, child, false, out, sc)
}

/// [`step_delta_parts`] in `lview_v2`.
pub fn step_delta_parts_v2(
    parent: &StepState,
    child: &StepState,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    step_delta_parts_ver(parent, child, true, out, sc)
}

/// [`step_delta_parts`] in V1 or `lview_v2`.
pub fn step_delta_parts_ver(
    parent: &StepState,
    child: &StepState,
    v2: bool,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    out.clear();
    let (p, c) = (decided_of(parent), decided_of(child));
    if p.fated & !c.fated != 0 || p.movers & !c.movers != 0 || p.spawns & !c.spawns != 0 {
        return false;
    }
    decided_planes_ver(
        &child.base,
        &c,
        c.fated & !p.fated,
        c.movers & !p.movers,
        c.spawns & !p.spawns,
        v2,
        out,
    );
    scalars_ver(&child.base, &c, v2, sc);
    post_scalars(child, v2, sc);
    true
}

fn post_scalars(s: &StepState, v2: bool, sc: &mut [f32; N_SCALARS]) {
    // In the spawn phase the realized position is known: exact money and
    // reinforcements (the spawns so far applied).
    if let (Stage::Spawns, Some(p)) = (s.stage, s.post.as_ref()) {
        sc[0] = f32::from(p.money[0]) / 10.0;
        sc[1] = f32::from(p.money[1]) / 10.0;
        for (side, r) in p.reinforcements.iter().enumerate() {
            for (slot, &n) in r.iter().enumerate() {
                if v2 && BUYABLE[slot].stats().persistent {
                    continue;
                }
                sc[2 + side * 5 + slot] = f32::from(n);
            }
        }
        if v2 {
            let my_bb = p.side_bb(0);
            let opp_bb = p.side_bb(1);
            let empty = FULL & !(my_bb | opp_bb);
            let necro_esc = |side: u8, bb: Bb| -> u32 {
                for c in cells(bb) {
                    if p.piece_at(c) == Some((side, Unit::Necromancer)) {
                        return (dilate(bit(c)) & empty).count_ones();
                    }
                }
                0
            };
            let nw_diff = net_worth(p, 0) as i32 - net_worth(p, 1) as i32;
            let gy_diff =
                (my_bb & GY_BB).count_ones() as i32 - (opp_bb & GY_BB).count_ones() as i32;
            sc[3] = nw_diff as f32 / 20.0;
            sc[6] = necro_esc(0, my_bb) as f32 / 6.0;
            sc[8] = necro_esc(1, opp_bb) as f32 / 6.0;
            sc[11] = gy_diff as f32 / 4.0;
        }
    }
    if v2 {
        sc[13] = (s.stage == Stage::Moves) as u8 as f32;
        sc[14] = (s.stage == Stage::Spawns) as u8 as f32;
        sc[15] = if s.stage == Stage::Spawns {
            s.spawn_cells.len().saturating_sub(s.idx) as f32 / 10.0
        } else {
            0.0
        };
    }
}

/// The features of a complete declaration `spec` of the turn starting at
/// `start` (every variable decided): what the energy is read from.
pub fn decl_features(
    start: &StepState,
    spec: &TurnSpec,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    decl_features_ver(start, spec, false, act, sc);
}

/// [`decl_features`] in `lview_v2`.
pub fn decl_features_v2(
    start: &StepState,
    spec: &TurnSpec,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    decl_features_ver(start, spec, true, act, sc);
}

/// [`decl_features`] in V1 or `lview_v2`.
pub fn decl_features_ver(
    start: &StepState,
    spec: &TurnSpec,
    v2: bool,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    let all = |v: &[u8]| v.iter().fold(0, |b, &c| b | bit(c));
    let mut spawns: Bb = 0;
    for c in 0..NUM_CELLS as u8 {
        if spec.spawns[c as usize] != 0 {
            spawns |= bit(c);
        }
    }
    let d = Decided {
        spec,
        fated: all(&start.enemies),
        movers: all(&start.friends),
        spawns,
    };
    encode_ver(&start.base, &d, v2, act, sc);
}

/// The turn starting at `start` with every variable decided as in `spec`
/// (a complete declaration): its [`node_features`] are [`decl_features`],
/// so an expansion request on it (no kids) reads the declaration's energy.
pub fn decl_state(start: &StepState, spec: &TurnSpec) -> StepState {
    let mut s = start.clone();
    s.spec = *spec;
    s.spawn_cells = (0..NUM_CELLS as u8)
        .filter(|&c| spec.spawns[c as usize] != 0)
        .collect();
    s.stage = Stage::Terminal;
    s.idx = 0;
    s.post = None;
    s
}

/// Sparse features as a record's bytes (`MAX_ACTIVE` u16 indices, then the
/// scalars as f32): the active count.
pub fn push_features(act: &[u16], sc: &[f32; N_SCALARS], out: &mut Vec<u8>) -> u8 {
    for i in 0..MAX_ACTIVE {
        out.extend_from_slice(&act.get(i).copied().unwrap_or(0).to_le_bytes());
    }
    for x in sc {
        out.extend_from_slice(&x.to_le_bytes());
    }
    act.len().min(MAX_ACTIVE) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{idx, GRAVEYARD_XY, NECRO_START, NEIGHBORS, NO_CELL};
    use crate::units::NUM_UNITS;

    fn put_piece(s: &mut MinionsState, cell: u8, side: u8, u: Unit) {
        s.cells[cell as usize] = 1 + u as u8 + NUM_UNITS as u8 * side;
    }

    fn v1_ref(s: &StepState) -> (Vec<u16>, [f32; N_SCALARS]) {
        let d = decided_of(s);
        let mut act = Vec::new();
        let mut push = |p: usize, c: u8| act.push((p * NUM_CELLS + c as usize) as u16);
        for c in 0..NUM_CELLS as u8 {
            if let Some((side, u)) = s.base.piece_at(c) {
                push(LV_UNITS + side as usize * 6 + u as usize, c);
            }
            if IS_GRAVEYARD[c as usize] {
                push(LV_GRAVE, c);
            }
        }
        for e in cells(d.fated) {
            let p = match d.spec.targets[e as usize] {
                TARGET_STAY => 0,
                TARGET_KILL => 1,
                TARGET_UNSUMMON => 2,
                _ => continue,
            };
            push(LV_FATE + p, e);
        }
        for f in cells(d.movers) {
            push(LV_DECIDED, f);
            let k = d.spec.moves[f as usize];
            let dest = if k == NO_MOVE {
                f
            } else {
                MOVE_DEST[f as usize][k as usize]
            };
            if let (Some((_, u)), true) = (s.base.piece_at(f), (dest as usize) < NUM_CELLS) {
                push(LV_FINAL + u as usize, dest);
            }
        }
        for c in cells(d.spawns) {
            let code = d.spec.spawns[c as usize];
            let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() else {
                continue;
            };
            push(LV_FINAL + u as usize, c);
            push(LV_SPAWNED, c);
        }
        act.truncate(MAX_ACTIVE);
        let mut money = s.base.money;
        let mut reinf = s.base.reinforcements;
        for e in cells(d.fated) {
            let t = d.spec.targets[e as usize];
            if let Some((side, u)) = s.base.piece_at(e) {
                if t == TARGET_KILL {
                    money[side as usize] = money[side as usize].saturating_add(u.stats().rebate);
                } else if t == TARGET_UNSUMMON {
                    if let Some(slot) = u.reinforcement_slot() {
                        reinf[side as usize][slot] = reinf[side as usize][slot].saturating_add(1);
                    }
                }
            }
        }
        for c in cells(d.spawns) {
            let code = d.spec.spawns[c as usize];
            let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() else {
                continue;
            };
            if let Some(slot) = u.reinforcement_slot() {
                if reinf[0][slot] > 0 {
                    reinf[0][slot] -= 1;
                } else {
                    money[0] = money[0].saturating_sub(u.stats().cost);
                }
            }
        }
        let mut sc = [0f32; N_SCALARS];
        sc[0] = f32::from(money[0]) / 10.0;
        sc[1] = f32::from(money[1]) / 10.0;
        for (side, r) in reinf.iter().enumerate() {
            for (slot, &n) in r.iter().enumerate() {
                sc[2 + side * 5 + slot] = f32::from(n);
            }
        }
        sc[12] = MAX_TURNS.saturating_sub(s.base.turn) as f32 / 30.0;
        if let (Stage::Spawns, Some(p)) = (s.stage, s.post.as_ref()) {
            sc[0] = f32::from(p.money[0]) / 10.0;
            sc[1] = f32::from(p.money[1]) / 10.0;
            for (side, r) in p.reinforcements.iter().enumerate() {
                for (slot, &n) in r.iter().enumerate() {
                    sc[2 + side * 5 + slot] = f32::from(n);
                }
            }
        }
        (act, sc)
    }

    /// At a turn start the lattice view's position channels are the steps
    /// view's (what the trunk reads), and nothing is decided.
    #[test]
    fn turn_start_matches_steps_position_channels() {
        for bid in [0, 2] {
            let s = StepState::begin(&MinionsState::with_bid(bid), 3);
            let (mut a, mut sa) = (Vec::new(), [0f32; N_SCALARS]);
            node_features(&s, &mut a, &mut sa);
            let (mut b, mut sb) = (Vec::new(), [0f32; N_SCALARS]);
            s.view().features(&mut b, &mut sb);
            let pos = |v: &[u16]| {
                let mut x: Vec<u16> = v
                    .iter()
                    .copied()
                    .filter(|&i| (i as usize) < 13 * NUM_CELLS)
                    .collect();
                x.sort();
                x
            };
            assert_eq!(pos(&a), pos(&b));
            assert!(a.iter().all(|&i| (i as usize) < 13 * NUM_CELLS));
            assert_eq!(&sa[..LV_SCALARS], &sb[..LV_SCALARS]);
        }
    }

    #[test]
    fn v1_stays_bit_identical_and_zero_on_all_8_dead_channels() {
        let mut s = StepState::begin(&MinionsState::with_bid(6), 42);
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..80 {
            if s.is_terminal() {
                break;
            }
            let (want_a, want_s) = v1_ref(&s);
            let (mut got_a, mut got_s) = (Vec::new(), [0f32; N_SCALARS]);
            node_features(&s, &mut got_a, &mut got_s);
            assert_eq!(got_a, want_a);
            assert_eq!(got_s.map(f32::to_bits), want_s.map(f32::to_bits));
            assert!(
                got_a.iter().all(|&x| (x as usize) < LV_SPAWN_SKIP * NUM_CELLS),
                "V1 must never emit plane 24"
            );
            for k in [3, 6, 8, 11, 13, 14, 15] {
                assert_eq!(got_s[k].to_bits(), 0f32.to_bits(), "V1 sc[{k}] must be 0");
            }
            let opts = s.options();
            if opts.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let pick = opts[(rng as usize) % opts.len()];
            s = s.child(pick);
        }
    }

    #[test]
    fn v2_distinguishes_spawn_zero_and_populates_tactical_scalars() {
        // Turn 1 (second mover, has a spawn phase and money = 6) so Stage::Spawns has open hexes + buys.
        let mut real = MinionsState::with_bid(6);
        real.turn = 1;
        real.side = 0;
        real.money = [8, 2];
        // Clear default zombies around Necro 0 except 2, put 1 friendly Zombie on a graveyard and 1 enemy Skeleton
        // adjacent to our Necro + 2 enemy Zombies on graveyards.
        real.cells.fill(0);
        let my_necro = NECRO_START[0];
        let opp_necro = NECRO_START[1];
        put_piece(&mut real, my_necro, 0, Unit::Necromancer);
        put_piece(&mut real, opp_necro, 1, Unit::Necromancer);

        let my_nbs: Vec<u8> = NEIGHBORS[my_necro as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        let opp_nbs: Vec<u8> = NEIGHBORS[opp_necro as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        // Put 1 friendly Skeleton adjacent to our Necro, and 1 enemy Zombie adjacent to our Necro (so 4 of 6 nbs empty!).
        put_piece(&mut real, my_nbs[0], 0, Unit::Skeleton);
        let adj_enemy = my_nbs[1];
        put_piece(&mut real, adj_enemy, 1, Unit::Skeleton);
        // Surround opp_necro with 5 enemy Zombies (1 empty escape hex!).
        for &c in opp_nbs.iter().take(5) {
            put_piece(&mut real, c, 1, Unit::Zombie);
        }
        // Put a friendly Warg on graveyard 0, and an enemy Warg on graveyard 1 & 2 (choosing ones that don't collide).
        let gys: Vec<u8> = GRAVEYARD_XY.iter().map(|&(x, y)| idx(x, y)).collect();
        let mut placed_my_gy = 0i32;
        let mut placed_opp_gy = 0i32;
        for &g in &gys {
            if real.cells[g as usize] != 0 {
                continue;
            }
            if placed_my_gy == 0 {
                put_piece(&mut real, g, 0, Unit::Warg);
                placed_my_gy += 1;
            } else if placed_opp_gy < 2 {
                put_piece(&mut real, g, 1, Unit::Warg);
                placed_opp_gy += 1;
            }
        }
        real.prime_nw_hist();

        let mut s = StepState::begin(&real, 7);
        assert_eq!(s.stage, Stage::Fates);
        let (mut act2, mut sc2) = (Vec::new(), [0f32; N_SCALARS]);
        node_features_v2(&s, &mut act2, &mut sc2);
        // Turn start: PosNet planes 0..12 untouched (no plane >= 13).
        assert!(act2.iter().all(|&x| (x as usize) < 13 * NUM_CELLS));
        let want_nw = (net_worth(&real, 0) as i32 - net_worth(&real, 1) as i32) as f32 / 20.0;
        let want_gy = (real.graveyards_held(0) as i32 - real.graveyards_held(1) as i32) as f32 / 4.0;
        assert!((sc2[3] - want_nw).abs() < 1e-6);
        assert!((sc2[6] - 4.0 / 6.0).abs() < 1e-6);
        assert!((sc2[8] - 1.0 / 6.0).abs() < 1e-6);
        assert!((sc2[11] - want_gy).abs() < 1e-6);
        assert_eq!([sc2[13], sc2[14], sc2[15]], [0.0, 0.0, 0.0]);

        // Advance through Fates (kill the adjacent enemy Skeleton if offered, else stay) into Moves, then Spawns.
        while s.stage == Stage::Fates {
            let opts = s.options();
            let pick = if opts.contains(&TARGET_KILL) {
                TARGET_KILL
            } else {
                opts[0]
            };
            let prev_nw = sc2[3];
            let enemy_cell = s.enemies[s.idx];
            s = s.child(pick);
            node_features_v2(&s, &mut act2, &mut sc2);
            if pick == TARGET_KILL && enemy_cell == adj_enemy {
                // Enemy Skeleton (cost 4, rebate 2) killed: opp_nw drops by 2 -> nw_diff rises by +2 / 20 = +0.1,
                // and our Necro gains +1 free escape hex (5 / 6)!
                assert!((sc2[3] - (prev_nw + 2.0 / 20.0)).abs() < 1e-6);
                assert!((sc2[6] - 5.0 / 6.0).abs() < 1e-6);
            }
        }
        assert_eq!(s.stage, Stage::Moves);
        node_features_v2(&s, &mut act2, &mut sc2);
        assert_eq!([sc2[13], sc2[14], sc2[15]], [1.0, 0.0, 0.0]);

        while s.stage == Stage::Moves {
            let opts = s.options();
            s = s.child(opts[0]);
        }
        assert_eq!(s.stage, Stage::Spawns);
        assert!(s.spawn_cells.len() >= 2);
        let rem0 = s.spawn_cells.len();

        let (mut p_a1, mut p_s1) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut p_a2, mut p_s2) = (Vec::new(), [0f32; N_SCALARS]);
        node_features(&s, &mut p_a1, &mut p_s1);
        node_features_v2(&s, &mut p_a2, &mut p_s2);
        assert_eq!(p_s2[13], 0.0);
        assert_eq!(p_s2[14], 1.0);
        assert!((p_s2[15] - rem0 as f32 / 10.0).abs() < 1e-6);

        // Commit choice == 0 (skip spawn) on the first spawn cell!
        let skipped_cell = s.spawn_cells[s.idx];
        let c0 = s.child(0);
        assert_eq!(c0.stage, Stage::Spawns);

        let (mut c_a1, mut c_s1) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut c_a2, mut c_s2) = (Vec::new(), [0f32; N_SCALARS]);
        node_features(&c0, &mut c_a1, &mut c_s1);
        node_features_v2(&c0, &mut c_a2, &mut c_s2);

        // V1 collided identically on spawn=0; V2 separates them cleanly via plane 24 AND sc[15]!
        assert_eq!(p_a1, c_a1);
        assert_eq!(p_s1.map(f32::to_bits), c_s1.map(f32::to_bits));
        assert_ne!(p_a2, c_a2);
        let skip_feat = (LV_SPAWN_SKIP * NUM_CELLS + skipped_cell as usize) as u16;
        assert!(!p_a2.contains(&skip_feat));
        assert!(c_a2.contains(&skip_feat));
        assert!((c_s2[15] - (rem0 - 1) as f32 / 10.0).abs() < 1e-6);

        // Also verify projected scalars from (base, decided) match post_scalars from s.post bit-for-bit,
        // and buying a unit leaves nw_diff (sc[3]) invariant while reducing Necro escape if adjacent!
        let mut raw_sc = [0f32; N_SCALARS];
        scalars_ver(&c0.base, &decided_of(&c0), true, &mut raw_sc);
        for k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
            assert_eq!(raw_sc[k].to_bits(), c_s2[k].to_bits(), "mismatch on sc[{k}]");
        }
        let mut b_state = c0.clone();
        let buy_opts = b_state.options();
        if let Some(&buy) = buy_opts.iter().find(|&&u| u != 0) {
            let bought = b_state.child(buy);
            if bought.stage == Stage::Spawns {
                let (mut ba, mut bsc) = (Vec::new(), [0f32; N_SCALARS]);
                node_features_v2(&bought, &mut ba, &mut bsc);
                assert!((bsc[3] - c_s2[3]).abs() < 1e-6, "buying a unit is nw-neutral");
                let mut raw_b = [0f32; N_SCALARS];
                scalars_ver(&bought.base, &decided_of(&bought), true, &mut raw_b);
                for k in 0..13 {
                    assert_eq!(raw_b[k].to_bits(), bsc[k].to_bits(), "post vs base mismatch sc[{k}]");
                }
            }
        }
    }

    #[test]
    fn v2_step_delta_parts_and_decl_features_match_bit_for_bit() {
        for seed in [11u64, 29, 53] {
            let mut real = MinionsState::with_bid(5);
            real.turn = 1;
            let mut start = StepState::begin(&real, seed);
            let mut s = start.clone();
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for _ in 0..120 {
                if s.is_terminal() {
                    break;
                }
                let mut opts = s.options();
                if opts.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Exercise both spawn=0 and unit purchases in Stage::Spawns.
                opts.sort_unstable();
                let pick = opts[(rng as usize) % opts.len()];
                let child = s.child(pick);

                if child.flipped == s.flipped && !child.is_terminal() && child.base.turn == s.base.turn {
                    let (mut pa, mut ps) = (Vec::new(), [0f32; N_SCALARS]);
                    let (mut ca, mut cs) = (Vec::new(), [0f32; N_SCALARS]);
                    node_features_v2(&s, &mut pa, &mut ps);
                    node_features_v2(&child, &mut ca, &mut cs);

                    let (mut add, mut ds) = (Vec::new(), [0f32; N_SCALARS]);
                    assert!(step_delta_parts_v2(&s, &child, &mut add, &mut ds));
                    let mut add_only = Vec::new();
                    assert!(step_added_planes_v2(&s, &child, &mut add_only));
                    assert_eq!(add, add_only);
                    assert_eq!(ds.map(f32::to_bits), cs.map(f32::to_bits));

                    if pa.len() + add.len() <= MAX_ACTIVE {
                        let mut merged = pa;
                        merged.extend_from_slice(&add);
                        merged.sort_unstable();
                        let mut want = ca;
                        want.sort_unstable();
                        assert_eq!(merged, want);
                    }
                } else {
                    // Turn completed: verify decl_features_v2 matches node_features_v2(&decl_state) bit-for-bit!
                    let spec = child.done();
                    let ds = decl_state(&start, spec);
                    let (mut da, mut dsc) = (Vec::new(), [0f32; N_SCALARS]);
                    let (mut na, mut nsc) = (Vec::new(), [0f32; N_SCALARS]);
                    decl_features_v2(&start, spec, &mut da, &mut dsc);
                    node_features_v2(&ds, &mut na, &mut nsc);
                    assert_eq!(da, na);
                    assert_eq!(dsc.map(f32::to_bits), nsc.map(f32::to_bits));
                    start = child.clone();
                }
                s = child;
            }
        }
    }
}
