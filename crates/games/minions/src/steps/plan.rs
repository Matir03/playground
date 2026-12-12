//! Plan-space witness search: the exact question "does some completion of
//! this partial declaration realize?" answered by enumerating *plans* rather
//! than atomic action orders.
//!
//! A plan is a complete declaration: which enemies die (the declared kills
//! plus some of the unfated ones, killed to free a hex or a path), where every
//! attacker ends its move, and where the other undecided friends go (they stay
//! unless their hex is needed). Once all of that is fixed, ordering the
//! actions is the realizer's job, which is cheap. So the search is:
//!
//! 1. the kill set, smallest extra set first, with a lethal-damage and
//!    hex-capacity bound on every target before anything is enumerated;
//! 2. attacker placements covering every target's remaining health on
//!    distinct hexes (each attacker set counted once, not once per order);
//! 3. relocation of friends standing on a needed hex;
//! 4. verification of the complete declaration.
//!
//! A kill of the enemy necromancer ends the game, so it is its own branch in
//! which the other declared fates need not happen.
//!
//! [`Plan::Impossible`] is claimed only when every branch was enumerated to
//! the end; any cap reached makes the answer [`Plan::Unknown`] and the caller
//! falls back to the atomic search.

use std::env::var as env_var;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use super::*;
use crate::assign::{hall_violated, Attacker};
use crate::map::cell_name;
use crate::sat::{
    has_any_combat_or_disp_spell, has_combat_spells, verify as sat_verify, Fix, SatResult, TurnSat,
};
use crate::turn::{move_dest_opt, offset_index, MOVE_EXILE};

pub(super) enum Plan {
    Found(TurnSpec),
    Impossible,
    Unknown,
}

/// Caps per query: placement-search nodes, and complete declarations
/// verified. Kept small on purpose: self-play waits for the slowest leaf of
/// each wave, so a long plan query stalls every build thread. At 128
/// verifies x 20k nodes x 2048 sets, self-play lost 10% for 190 unknowns
/// per 25k queries instead of 428.
const NODE_CAP: u32 = 20_000;
const VERIFY_CAP: u32 = 64;
/// Exact-search nodes for verifying one complete declaration: the first
/// `VERIFY_DEEP` get `VERIFY_BUDGET`, the rest `VERIFY_SHALLOW`. Big late-game
/// positions have hundreds of placements that each verify in a few nodes, so
/// 48 deep verifies spent up to 240k nodes on one query and a best-first eval
/// game took 15 minutes; this schedule finds 9% more witnesses on those
/// queries in a sixth of the time, and as many on self-play's.
const VERIFY_BUDGET: u32 = 5_000;
const VERIFY_DEEP: u32 = 2;
const VERIFY_SHALLOW: u32 = 25;
/// Kill sets (with their fate variants) tried per branch.
const SETS_CAP: u32 = 512;

/// Why plan searches ended incomplete: too many extra kill candidates,
/// placement nodes, verifications, an exact verification out of budget.
pub(crate) static INCOMPLETE: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

#[derive(Clone, Copy)]
struct PlanCaps {
    node_cap: u32,
    verify_cap: u32,
    sets_cap: u32,
    verify_deep: u32,
    verify_budget: u32,
    verify_shallow: u32,
}

fn parse_env_u32(primary: &str, alias: &str, default: u32) -> u32 {
    env_var(primary)
        .ok()
        .and_then(|v| v.parse().ok())
        .or_else(|| env_var(alias).ok().and_then(|v| v.parse().ok()))
        .unwrap_or(default)
}

/// Caps overridable from the environment for tuning, cached once process-wide
/// to avoid hot-loop `ENV_LOCK` contention.
fn plan_caps() -> PlanCaps {
    static CAPS: OnceLock<PlanCaps> = OnceLock::new();
    *CAPS.get_or_init(|| PlanCaps {
        node_cap: parse_env_u32("STEPS_PLAN_NODE_CAP", "PLAN_NODE_CAP", NODE_CAP),
        verify_cap: parse_env_u32("STEPS_PLAN_VERIFY_CAP", "PLAN_VERIFY_CAP", VERIFY_CAP),
        sets_cap: parse_env_u32("STEPS_PLAN_SETS_CAP", "PLAN_SETS_CAP", SETS_CAP),
        verify_deep: parse_env_u32("STEPS_PLAN_VERIFY_DEEP", "PLAN_VERIFY_DEEP", VERIFY_DEEP),
        verify_budget: parse_env_u32(
            "STEPS_PLAN_VERIFY_BUDGET",
            "PLAN_VERIFY_BUDGET",
            VERIFY_BUDGET,
        ),
        verify_shallow: parse_env_u32(
            "STEPS_PLAN_VERIFY_SHALLOW",
            "PLAN_VERIFY_SHALLOW",
            VERIFY_SHALLOW,
        ),
    })
}

fn why(i: usize) {
    INCOMPLETE[i].fetch_add(1, Ordering::Relaxed);
}

/// DP node cap for shallow `verify` calls after the first `VERIFY_DP_DEEP` verifications.
const VERIFY_DP_DEEP: u32 = 4;
const VERIFY_DP_SHALLOW: u32 = 256;
/// Max `construct_only_exile` fallbacks per `plan_realize` query (caps exile-verify outlier tail).
const VERIFY_LEGAL_CAP: u32 = 8;

struct Budget {
    nodes: u32,
    verifies: u32,
    /// Kill sets (with fate variants) still to try, per branch.
    sets: u32,
    /// Some branch was cut short: "nothing found" proves nothing.
    incomplete: bool,
    /// Complete declarations verified with the exact atomic fallback so far.
    verified: u32,
    /// Total `verify` calls made so far in this query.
    verify_calls: u32,
    /// Number of `construct_only_exile` fallbacks used so far in this query.
    legal_verifies: u32,
    /// Whether non-necromancer friends may exile.
    allow_exile: bool,
}

fn dest(spec: &TurnSpec, o: u8) -> u8 {
    let k = spec.moves[o as usize];
    if k == NO_MOVE || k == 0 {
        o
    } else if k == MOVE_EXILE {
        NO_CELL
    } else {
        move_dest_opt(o as usize, k).map_or(NO_CELL, |d| d as u8)
    }
}

pub(super) fn plan_realize(base: &MinionsState, spec: &TurnSpec, decided: Bb, fated: Bb) -> Plan {
    plan_realize_scaled_exile(base, spec, decided, fated, 1, true)
}

pub(super) fn plan_realize_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    allow_exile: bool,
) -> Plan {
    plan_realize_scaled_exile(base, spec, decided, fated, 1, allow_exile)
}

pub(super) fn plan_realize_scaled_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    scale: u32,
    allow_exile: bool,
) -> Plan {
    // Wave 5 (`#1611 §4.3`, `#1620 M3`): delegate Wave-5 enemy trigger boards to `TurnSat`.
    if base.has_any_enemy_w5_trigger() {
        return Plan::Unknown;
    }
    let mut friends = CellList::new();
    let mut enemies = CellList::new();
    for c in 0..NUM_CELLS as u8 {
        if let Some((sd, _)) = base.piece_at(c) {
            if sd == 0 {
                friends.push(c);
            } else {
                enemies.push(c);
            }
        }
    }
    let mut decided_list = CellList::new();
    // Hexes any friend could pass through or end on: only enemies there can
    // matter as extra kills.
    let mut reach_area: Bb = 0;
    for &f in friends.iter() {
        if has(decided, f) {
            decided_list.push(f);
        }
        let _ = base.piece_at(f).expect("friend");
        if base.can_move_piece(f) {
            let st = base.unsticky_stats_at(f);
            let pass = if st.flying { FULL } else { FULL & !base.water };
            reach_area |= reachable(bit(f), st.speed, pass);
        }
    }
    let mut unfated = CellList::new();
    for &e in enemies.iter() {
        if !has(fated, e) && has(reach_area, e) {
            unfated.push(e);
        }
    }
    let caps = plan_caps();
    let mut b = Budget {
        nodes: caps.node_cap.saturating_mul(scale),
        verifies: caps.verify_cap.saturating_mul(scale),
        sets: caps.sets_cap.saturating_mul(scale),
        incomplete: false,
        verified: 0,
        verify_calls: 0,
        legal_verifies: 0,
        allow_exile,
    };

    // Branch A: every declared fate happens, plus extra kills.
    let mut base_spec = *spec;
    for &e in enemies.iter() {
        if !has(fated, e) {
            base_spec.targets[e as usize] = TARGET_STAY;
        }
    }
    if let Some(w) = kill_sets(
        base,
        &base_spec,
        &decided_list,
        decided,
        &unfated,
        &friends,
        &enemies,
        &mut b,
    ) {
        return Plan::Found(w);
    }
    // Branch B: kill the enemy necromancer (the game ends; other declared
    // fates are moot), unless it is declared to stay.
    let necro = enemies.iter().copied().find(|&e| {
        base.piece_at(e)
            .is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer)
            && !(has(fated, e) && spec.targets[e as usize] == TARGET_STAY)
    });
    if let Some(n) = necro {
        {
            // Other enemies may die first to open the way, fated or not.
            let mut win = *spec;
            for &e in enemies.iter() {
                if !has(fated, e) {
                    win.targets[e as usize] = TARGET_STAY;
                }
            }
            win.targets[n as usize] = TARGET_KILL;
            let mut others = CellList::new();
            for &e in enemies.iter() {
                if e != n && has(reach_area, e) {
                    others.push(e);
                }
            }
            // Only the necromancer and the chosen extras are targets here.
            let mut only = win;
            for &e in enemies.iter() {
                if e != n {
                    only.targets[e as usize] = TARGET_STAY;
                }
            }
            if let Some(mut w) = kill_sets(
                base,
                &only,
                &decided_list,
                decided,
                &others,
                &friends,
                &enemies,
                &mut b,
            ) {
                // Keep the declared fates in the witness: the game ends
                // before they matter.
                for &e in enemies.iter() {
                    if has(fated, e) {
                        w.targets[e as usize] = spec.targets[e as usize];
                    }
                }
                return Plan::Found(w);
            }
        }
    }
    // Wave 4/5/6 (`#1617 M2.1`): when `base` holds any combat or displacement spell, NEVER prune
    // from pure-unit impossibility; route through `TurnSat::new_with_spells` and downgrade any
    // pure-unit `Impossible` to `Unknown`.
    if has_any_combat_or_disp_spell(base) {
        if has_combat_spells(base) {
            let mut fixes: Vec<Fix> = Vec::with_capacity(enemies.len() + friends.len());
            for &e in enemies.iter() {
                if has(fated, e) {
                    fixes.push(Fix::Fate {
                        cell: e,
                        t: spec.targets[e as usize],
                    });
                }
            }
            for &f in friends.iter() {
                if has(decided, f) {
                    fixes.push(Fix::Move {
                        cell: f,
                        k: spec.moves[f as usize],
                    });
                }
            }
            let mut sat = TurnSat::new_with_spells(base, allow_exile);
            if let SatResult::Witness(w, order) = sat.complete(&fixes) {
                if sat_verify(base, &w, &order).is_ok() {
                    exact_cache_put(base, &w, &order);
                    return Plan::Found(w);
                }
            }
        }
        return Plan::Unknown;
    }
    if b.incomplete {
        Plan::Unknown
    } else {
        Plan::Impossible
    }
}

/// Try `spec` (whose targets are final except for `extras`) with every
/// subset of `extras` killed or unsummoned, smallest first.
#[allow(clippy::too_many_arguments)]
fn kill_sets(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    decided_bb: Bb,
    extras: &[u8],
    friends: &[u8],
    enemies: &[u8],
    b: &mut Budget,
) -> Option<TurnSpec> {
    if b.verifies == 0 || b.nodes == 0 || past_deadline() {
        b.incomplete = true;
        return None;
    }
    // Only enemies some attacker could hit at all can be extra kills, and
    // unsummoning is only a separate option if we have an unsummoner.
    // (Optimistic: every candidate removable, since one kill can open the
    // way to another.)
    let open = extras.iter().fold(0, |m, &e| m | bit(e));
    let atk_all = attackers_exile(base, spec, decided, 0, open, b.allow_exile);
    let unsummoner = atk_all
        .iter()
        .any(|&(c, _, _)| matches!(base.effective_stats_at(c).attack, Attack::Unsummon(_)));
    let mut filt_extras = CellList::new();
    for &e in extras {
        if atk_all
            .iter()
            .any(|&(c, _, ends)| ends & attack_ring(e, base.effective_stats_at(c).range) != 0)
        {
            filt_extras.push(e);
        }
    }
    let n = filt_extras.len();
    let max = n;
    let mut sets = b.sets;
    let mut idx_buf = [0usize; NUM_CELLS];
    let mut can_unsummon = [false; NUM_CELLS];
    for size in 0..=max {
        let idx = &mut idx_buf[..size];
        for (j, slot) in idx.iter_mut().enumerate() {
            *slot = j;
        }
        loop {
            // Every fate combination for the chosen extras.
            let mut combos: usize = 1;
            for (j, &i) in idx.iter().enumerate() {
                let e = filt_extras[i];
                let uns = base.can_enemy_have_unsummon_fate(e) && unsummoner;
                can_unsummon[j] = uns;
                if uns {
                    combos = combos.saturating_mul(2);
                }
            }
            for mut k in 0..combos {
                if sets % 16 == 0 && past_deadline() {
                    b.nodes = 0;
                    b.incomplete = true;
                    return None;
                }
                if sets == 0 {
                    b.incomplete = true;
                    why(0);
                    return None;
                }
                sets -= 1;
                let mut sp = *spec;
                for (j, &i) in idx.iter().enumerate() {
                    let target = if can_unsummon[j] {
                        let bit_v = k & 1;
                        k >>= 1;
                        if bit_v == 0 {
                            TARGET_KILL
                        } else {
                            TARGET_UNSUMMON
                        }
                    } else {
                        TARGET_KILL
                    };
                    sp.targets[filt_extras[i] as usize] = target;
                }
                if let Some(w) = placements(base, &sp, decided, decided_bb, friends, enemies, b) {
                    return Some(w);
                }
                if b.verifies == 0 || b.nodes == 0 {
                    b.incomplete = true;
                    return None;
                }
            }
            if !next_combination(idx, n) {
                break;
            }
        }
    }
    None
}

/// Advance `idx` (strictly increasing, below `n`) to the next combination;
/// `false` after the last.
fn next_combination(idx: &mut [usize], n: usize) -> bool {
    let k = idx.len();
    for i in (0..k).rev() {
        if idx[i] < n - k + i {
            idx[i] += 1;
            for j in i + 1..k {
                idx[j] = idx[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// All targets and fates fixed: place attackers, relocate, verify.
#[allow(clippy::too_many_arguments)]
fn placements(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    decided_bb: Bb,
    friends: &[u8],
    enemies: &[u8],
    b: &mut Budget,
) -> Option<TurnSpec> {
    let atk = attackers_exile(base, spec, decided, 0, 0, b.allow_exile);
    let mut targets = kill_targets(base, spec, &atk)?;
    let mut can_exile: u128 = 0;
    if b.allow_exile {
        for (ai, &(f, u, _)) in atk.iter().enumerate() {
            if ai < 128
                && !base.stats_for(base.side, u).necromancer
                && (!has(decided_bb, f) || spec.moves[f as usize] == MOVE_EXILE)
            {
                can_exile |= 1u128 << ai;
            }
        }
    }
    if !lethal_capacity(base, spec, &targets, &atk, can_exile) {
        return None;
    }
    let mut attackers_buf = [Attacker {
        cell: 0,
        attacks: 1,
    }; NUM_CELLS];
    let n_atk = atk.len().min(NUM_CELLS);
    let mut atk_range = [0u8; NUM_CELLS];
    let mut rem_cap = [1u8; NUM_CELLS];
    let mut overlap_multi: u128 = 0;
    let mut is_multi_idx = [false; NUM_CELLS];
    for (i, &(c, u, ends)) in atk.iter().take(n_atk).enumerate() {
        atk_range[i] = base.effective_stats_at(c).range;
        if let Some(cap) = is_multi_unit_at(base, c, u) {
            rem_cap[i] = cap;
            is_multi_idx[i] = true;
            if targets.len() >= 2 && ends != 0 && i < 128 {
                let mut once_h: Bb = 0;
                for t in &targets {
                    if !t.reach.iter().any(|&(ai, _)| ai == i) {
                        continue;
                    }
                    let h_bb = ends & attack_ring(t.cell, atk_range[i]);
                    if once_h & h_bb != 0 {
                        overlap_multi |= 1u128 << i;
                        break;
                    }
                    once_h |= h_bb;
                }
            }
        }
    }
    if overlap_multi != 0 {
        // Order non-overlapping attackers BEFORE overlapping multi-attackers in each `t.reach`:
        // when <= 1 overlapping multi-attacker hits `t`, `rest_dmg == 0` so its spend is
        // deterministic (`spend == owed`) with zero extra branching; when >= 2 hit `t`,
        // `spend` branches cleanly over `min_spend..=max_spend`.
        for t in &mut targets {
            t.reach
                .sort_by_key(|&(ai, _)| ai < 128 && overlap_multi & (1u128 << ai) != 0);
        }
        for (i, &(c, _, _)) in atk.iter().take(n_atk).enumerate() {
            let attacks = if is_multi_idx[i] { rem_cap[i] } else { 1 };
            attackers_buf[i] = Attacker { cell: c, attacks };
        }
        let mut hall_targets = targets.clone();
        for tgt in &mut hall_targets {
            for &mut (ai, ref mut dmg) in &mut tgt.reach {
                if ai < NUM_CELLS && is_multi_idx[ai] {
                    *dmg = 1;
                }
            }
        }
        if hall_violated(&hall_targets, &attackers_buf[..n_atk]) {
            return None;
        }
    } else {
        for (i, &(c, _, _)) in atk.iter().take(n_atk).enumerate() {
            attackers_buf[i] = Attacker {
                cell: c,
                attacks: 1,
            };
        }
        if hall_violated(&targets, &attackers_buf[..n_atk]) {
            return None;
        }
    }
    let mut claimed: Bb = 0;
    let mut committed_stay: Bb = 0;
    let mut dec_dest = [NO_CELL; NUM_CELLS];
    for &f in decided {
        let d = dest(spec, f);
        if d != NO_CELL {
            claimed |= bit(d);
            dec_dest[f as usize] = d;
            if d == f {
                committed_stay |= bit(d);
            }
        }
    }
    // Committed non-exiled cycles also hold their hexes permanently throughout the turn.
    for &f in decided {
        let mut cur = dec_dest[f as usize];
        if cur == NO_CELL || cur == f || has(committed_stay, f) {
            continue;
        }
        let mut cyc = bit(f);
        for _ in 0..decided.len() {
            if cur == f {
                committed_stay |= cyc;
                break;
            }
            if (cur as usize) >= NUM_CELLS || has(cyc, cur) {
                break;
            }
            let nxt = dec_dest[cur as usize];
            if nxt == NO_CELL {
                break;
            }
            cyc |= bit(cur);
            cur = nxt;
        }
    }
    let mut blockers: Bb = 0;
    let mut target_hexes: Bb = 0;
    for &e in enemies {
        if spec.targets[e as usize] == TARGET_STAY {
            blockers |= bit(e);
        } else {
            target_hexes |= bit(e);
        }
    }
    let mut order_buf = [0usize; NUM_CELLS];
    let n_t = targets.len();
    let order = &mut order_buf[..n_t];
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i;
    }
    order.sort_unstable_by_key(|&i| targets[i].reach.len());
    let mut rings = [[0 as Bb; 4]; 32];
    let nt_rings = n_t.min(32);
    for (ti, t) in targets.iter().take(nt_rings).enumerate() {
        rings[ti][1] = attack_ring(t.cell, 1);
        rings[ti][2] = attack_ring(t.cell, 2);
        rings[ti][3] = attack_ring(t.cell, 3);
    }
    let mut found = None;
    let mut chosen = Vec::with_capacity(n_atk);
    let mut try_plan = |chosen: &[(usize, u8)], b: &mut Budget| -> bool {
        match complete(
            base,
            spec,
            decided_bb,
            friends,
            enemies,
            &atk,
            can_exile,
            chosen,
            claimed,
            blockers,
            target_hexes,
            b,
        ) {
            Some(w) => {
                found = Some(w);
                true
            }
            None => false,
        }
    };
    let mut locked_h = [NO_CELL; NUM_CELLS];
    let r = place_dfs(
        &targets,
        order,
        0,
        0,
        0,
        &atk,
        &atk_range[..n_atk],
        can_exile,
        overlap_multi,
        &rings,
        0,
        0,
        committed_stay,
        0,
        &mut rem_cap,
        &mut locked_h,
        &mut chosen,
        b,
        &mut try_plan,
    );
    if r.is_none() {
        b.incomplete = true;
        why(if b.verifies == 0 { 2 } else { 1 });
    }
    found
}

/// Every target, alone: non-exilable attackers occupy distinct hexes in its ring,
/// while exilable attackers can relay through shared hexes without hex-cap limits.
fn lethal_capacity(
    base: &MinionsState,
    spec: &TurnSpec,
    targets: &[Target],
    atk: &[(u8, Unit, Bb)],
    can_exile: u128,
) -> bool {
    let _ = spec;
    for t in targets {
        let mut ring_ends: Bb = 0;
        let mut dmg = [0u32; NUM_CELLS];
        let mut nd = 0usize;
        let mut exile_sum = 0u32;
        for &(ai, d) in &t.reach {
            let (ac, _, ends) = atk[ai];
            let ring = attack_ring(t.cell, base.effective_stats_at(ac).range);
            if ends & ring == 0 {
                continue;
            }
            if ai < 128 && can_exile & (1u128 << ai) != 0 {
                exile_sum += d;
            } else {
                ring_ends |= ends & ring;
                dmg[nd] = d;
                nd += 1;
            }
        }
        let dmg_slice = &mut dmg[..nd];
        dmg_slice.sort_unstable_by(|a, b| b.cmp(a));
        let slots = ring_ends.count_ones() as usize;
        let best: u32 = exile_sum + dmg_slice.iter().take(slots).sum::<u32>();
        if best < t.need {
            return false;
        }
    }
    true
}

/// Attackers covering every target (most constrained first): non-exilable attackers occupy
/// distinct hexes (`perm_hexes`), while exilable attackers may also relay through shared
/// non-permanently-staying hexes (`!stay_hexes`), marked `MOVE_EXILE` in [`complete`].
/// `Some(true)` when `found` accepted a placement, `Some(false)` when exhausted, `None` on cap.
#[allow(clippy::too_many_arguments)]
fn place_dfs(
    targets: &[Target],
    order: &[usize],
    ti: usize,
    owed: u32,
    start_r: usize,
    atk: &[(u8, Unit, Bb)],
    atk_range: &[u8],
    can_exile: u128,
    overlap_multi: u128,
    rings: &[[Bb; 4]; 32],
    used: u128,
    perm_hexes: Bb,
    stay_hexes: Bb,
    ex_used_hexes: Bb,
    rem_cap: &mut [u8; NUM_CELLS],
    locked_h: &mut [u8; NUM_CELLS],
    chosen: &mut Vec<(usize, u8)>,
    b: &mut Budget,
    found: &mut dyn FnMut(&[(usize, u8)], &mut Budget) -> bool,
) -> Option<bool> {
    if ti == order.len() {
        if b.verifies == 0 || b.nodes == 0 {
            return None;
        }
        if found(chosen, b) {
            return Some(true);
        }
        if b.verifies == 0 || b.nodes == 0 {
            return None;
        }
        return Some(false);
    }
    if b.nodes % 32 == 0 && past_deadline() {
        b.nodes = 0;
    }
    if b.nodes == 0 {
        return None;
    }
    b.nodes -= 1;
    let t_idx = order[ti];
    let t = &targets[t_idx];
    let owed = if owed == 0 { t.need } else { owed };
    let mut unknown = false;
    for (r_idx, &(ai, dmg)) in t.reach.iter().enumerate().skip(start_r) {
        if ai >= NUM_CELLS || ai >= 128 || used & (1u128 << ai) != 0 {
            continue;
        }
        let is_ov = overlap_multi & (1u128 << ai) != 0;
        if is_ov && rem_cap[ai] == 0 {
            continue;
        }
        let f_ex = can_exile & (1u128 << ai) != 0;
        let r = atk_range[ai] as usize;
        let ring = if t_idx < 32 && r < 4 {
            rings[t_idx][r]
        } else {
            attack_ring(t.cell, atk_range[ai])
        };
        let (first_bb, second_bb, newly_locked) = if is_ov && locked_h[ai] != NO_CELL {
            let lh = locked_h[ai];
            if !has(ring, lh) {
                continue;
            }
            (bit(lh), 0, false)
        } else {
            let all_in_ring = atk[ai].2 & ring;
            let (fb, sb) = if f_ex {
                let valid = all_in_ring & !stay_hexes;
                let free = valid & !(perm_hexes | ex_used_hexes);
                let relay = valid & (perm_hexes | ex_used_hexes);
                (free, relay)
            } else {
                let orig = atk[ai].0;
                let orig_blk = if has(ex_used_hexes, orig) {
                    bit(orig)
                } else {
                    0
                };
                (all_in_ring & !perm_hexes & !orig_blk, 0)
            };
            (fb, sb, true)
        };
        if (first_bb | second_bb) == 0 {
            continue;
        }
        if !is_ov {
            let (nti, nowed, nstart) = if dmg >= owed {
                (ti + 1, 0, 0)
            } else {
                (ti, owed - dmg, r_idx + 1)
            };
            for mask in [first_bb, second_bb] {
                for h in cells(mask) {
                    let (np, ns, ne) = if f_ex {
                        (perm_hexes, stay_hexes, ex_used_hexes | bit(h))
                    } else {
                        let add_stay = if h == atk[ai].0 { bit(h) } else { 0 };
                        (perm_hexes | bit(h), stay_hexes | add_stay, ex_used_hexes)
                    };
                    chosen.push((ai, h));
                    let r = place_dfs(
                        targets,
                        order,
                        nti,
                        nowed,
                        nstart,
                        atk,
                        atk_range,
                        can_exile,
                        overlap_multi,
                        rings,
                        used | (1u128 << ai),
                        np,
                        ns,
                        ne,
                        rem_cap,
                        locked_h,
                        chosen,
                        b,
                        found,
                    );
                    chosen.pop();
                    match r {
                        Some(true) => return Some(true),
                        None => unknown = true,
                        Some(false) => {}
                    }
                    if b.nodes == 0 || b.verifies == 0 {
                        return None;
                    }
                }
            }
        } else {
            let cap = rem_cap[ai];
            let max_spend = cap.min(owed.min(255) as u8);
            let mut rest_dmg = 0u32;
            for &(aj, adj) in &t.reach[r_idx + 1..] {
                if aj >= NUM_CELLS || aj >= 128 || used & (1u128 << aj) != 0 {
                    continue;
                }
                if overlap_multi & (1u128 << aj) != 0 {
                    rest_dmg += u32::from(rem_cap[aj]);
                } else {
                    rest_dmg += adj;
                }
            }
            let min_spend = owed.saturating_sub(rest_dmg).max(1);
            if min_spend > u32::from(max_spend) {
                continue;
            }
            let min_spend = min_spend as u8;
            for mask in [first_bb, second_bb] {
                for h in cells(mask) {
                    let (np, ns, ne) = if !newly_locked {
                        (perm_hexes, stay_hexes, ex_used_hexes)
                    } else if f_ex {
                        (perm_hexes, stay_hexes, ex_used_hexes | bit(h))
                    } else {
                        let add_stay = if h == atk[ai].0 { bit(h) } else { 0 };
                        (perm_hexes | bit(h), stay_hexes | add_stay, ex_used_hexes)
                    };
                    if newly_locked {
                        locked_h[ai] = h;
                        chosen.push((ai, h));
                    }
                    let mut early: Option<Option<bool>> = None;
                    for spend in (min_spend..=max_spend).rev() {
                        let (nti, nowed, nstart) = if u32::from(spend) >= owed {
                            (ti + 1, 0, 0)
                        } else {
                            (ti, owed - u32::from(spend), r_idx + 1)
                        };
                        rem_cap[ai] = cap - spend;
                        let next_used = if rem_cap[ai] == 0 {
                            used | (1u128 << ai)
                        } else {
                            used
                        };
                        let r = place_dfs(
                            targets,
                            order,
                            nti,
                            nowed,
                            nstart,
                            atk,
                            atk_range,
                            can_exile,
                            overlap_multi,
                            rings,
                            next_used,
                            np,
                            ns,
                            ne,
                            rem_cap,
                            locked_h,
                            chosen,
                            b,
                            found,
                        );
                        rem_cap[ai] = cap;
                        match r {
                            Some(true) => {
                                early = Some(Some(true));
                                break;
                            }
                            None => unknown = true,
                            Some(false) => {}
                        }
                        if b.nodes == 0 || b.verifies == 0 {
                            early = Some(None);
                            break;
                        }
                    }
                    if newly_locked {
                        chosen.pop();
                        locked_h[ai] = NO_CELL;
                    }
                    if let Some(res) = early {
                        return res;
                    }
                }
            }
        }
    }
    if unknown {
        None
    } else {
        Some(false)
    }
}

/// Complete a placement into a full declaration and verify it: undecided
/// friends not placed stay, unless their hex is needed, in which case they
/// move to a free hex (every assignment of free hexes is tried).
#[allow(clippy::too_many_arguments)]
fn complete(
    base: &MinionsState,
    spec: &TurnSpec,
    decided_bb: Bb,
    friends: &[u8],
    enemies: &[u8],
    atk: &[(u8, Unit, Bb)],
    can_exile: u128,
    chosen: &[(usize, u8)],
    claimed: Bb,
    blockers: Bb,
    target_hexes: Bb,
    b: &mut Budget,
) -> Option<TurnSpec> {
    let mut w = *spec;
    w.spawns = [0; NUM_CELLS];
    let mut used = claimed;
    let mut must_vacate: Bb = 0;
    let mut placed: Bb = decided_bb;
    let mut hex_cnt = [0u8; NUM_CELLS];
    for &(_, h) in chosen {
        hex_cnt[h as usize] = hex_cnt[h as usize].saturating_add(1);
    }
    let mut has_unshared_ex = false;
    for &(ai, h) in chosen {
        let a = atk[ai].0;
        let is_dec = has(decided_bb, a);
        let f_ex = ai < 128 && can_exile & (1u128 << ai) != 0;
        let shared = hex_cnt[h as usize] > 1 || (!is_dec && has(claimed, h));
        if is_dec {
            if spec.moves[a as usize] != MOVE_EXILE {
                used |= bit(h);
            } else if h != a {
                must_vacate |= bit(h);
            }
            continue;
        }
        if shared && f_ex {
            w.moves[a as usize] = MOVE_EXILE;
            if h != a {
                must_vacate |= bit(h);
            }
        } else {
            if f_ex {
                has_unshared_ex = true;
            }
            used |= bit(h);
            w.moves[a as usize] = offset_index(a, h)?;
        }
        placed |= bit(a);
    }
    // Stayers first (their hexes are then taken), then the displaced.
    let mut displaced = CellList::new();
    let mut stayers: Bb = 0;
    for &f in friends {
        if has(placed, f) {
            continue;
        }
        if has(used | must_vacate, f) {
            displaced.push(f);
        } else {
            w.moves[f as usize] = 0;
            used |= bit(f);
            stayers |= bit(f);
        }
    }
    if let Some(done) = relocate(
        base,
        &mut w,
        friends,
        enemies,
        &mut displaced,
        0,
        used,
        stayers,
        blockers,
        target_hexes,
        b,
    ) {
        return Some(done);
    }
    // An unshared undecided exilable attacker may need to exile after attacking to free its
    // attack hex for a displaced non-exilable friend (e.g. our Necromancer). Retry with all
    // undecided exilable attackers promoted to `MOVE_EXILE`; if relocation still fails alongside
    // displaced non-exilable friends, mark `b.incomplete` so we never return false `Impossible`.
    if !b.incomplete && has_unshared_ex {
        let mut w2 = *spec;
        w2.spawns = [0; NUM_CELLS];
        let mut used2 = claimed;
        let mut must_vacate2: Bb = 0;
        for &(ai, h) in chosen {
            let a = atk[ai].0;
            let is_dec = has(decided_bb, a);
            let f_ex = ai < 128 && can_exile & (1u128 << ai) != 0;
            if is_dec {
                if spec.moves[a as usize] != MOVE_EXILE {
                    used2 |= bit(h);
                } else if h != a {
                    must_vacate2 |= bit(h);
                }
                continue;
            }
            if f_ex {
                w2.moves[a as usize] = MOVE_EXILE;
                if h != a {
                    must_vacate2 |= bit(h);
                }
            } else {
                used2 |= bit(h);
                w2.moves[a as usize] = offset_index(a, h)?;
            }
        }
        let mut displaced2 = CellList::new();
        let mut stayers2: Bb = 0;
        for &f in friends {
            if has(placed, f) {
                continue;
            }
            if has(used2 | must_vacate2, f) {
                displaced2.push(f);
            } else {
                w2.moves[f as usize] = 0;
                used2 |= bit(f);
                stayers2 |= bit(f);
            }
        }
        if let Some(done) = relocate(
            base,
            &mut w2,
            friends,
            enemies,
            &mut displaced2,
            0,
            used2,
            stayers2,
            blockers,
            target_hexes,
            b,
        ) {
            return Some(done);
        }
        let has_displaced_non_ex = displaced2.iter().any(|&f| {
            base.piece_at(f)
                .is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer || !b.allow_exile)
        });
        if has_displaced_non_ex {
            b.incomplete = true;
        }
    }
    None
}

/// Move every displaced friend to a hex of its own: an empty one, a target's
/// (free once it dies), or a staying friend's, which that friend then has to
/// leave in turn (a chain). Every choice is tried until one verifies.
#[allow(clippy::too_many_arguments)]
fn relocate(
    base: &MinionsState,
    w: &mut TurnSpec,
    friends: &[u8],
    enemies: &[u8],
    displaced: &mut CellList,
    pos: usize,
    used: Bb,
    stayers: Bb,
    blockers: Bb,
    target_hexes: Bb,
    b: &mut Budget,
) -> Option<TurnSpec> {
    if pos == displaced.len() {
        if b.verifies == 0 {
            b.incomplete = true;
            return None;
        }
        b.verifies -= 1;
        return verify(base, w, friends, enemies, b).then_some(*w);
    }
    if b.nodes % 32 == 0 && past_deadline() {
        b.nodes = 0;
    }
    if b.nodes == 0 {
        b.incomplete = true;
        return None;
    }
    b.nodes -= 1;
    let f = displaced[pos];
    let st = base.unsticky_stats_at(f);
    if base.can_move_piece(f) {
        let pass = if st.flying {
            FULL
        } else {
            FULL & !(blockers | base.water)
        };
        let reach = reachable(bit(f), st.speed, pass) & !bit(f) & !blockers;
        let empty = reach & !used;
        let mut cands = CellList::new();
        for h in cells(empty & !target_hexes) {
            cands.push(h);
        }
        for h in cells(empty & target_hexes) {
            cands.push(h);
        }
        for h in cells(reach & stayers) {
            cands.push(h);
        }
        let saved_len = displaced.len();
        for &h in cands.iter() {
            let k = offset_index(f, h)?;
            w.moves[f as usize] = k;
            let is_stayer = has(stayers, h);
            let st2 = if is_stayer {
                displaced.push(h);
                stayers & !bit(h)
            } else {
                stayers
            };
            let r = relocate(
                base,
                w,
                friends,
                enemies,
                displaced,
                pos + 1,
                used | bit(h),
                st2,
                blockers,
                target_hexes,
                b,
            );
            if is_stayer {
                displaced.truncate(saved_len);
                w.moves[h as usize] = 0;
            }
            if let Some(done) = r {
                return Some(done);
            }
            if b.verifies == 0 || b.nodes == 0 {
                b.incomplete = true;
                return None;
            }
        }
    }
    if b.allow_exile && !st.necromancer && base.unit_dur_at(f).doom_count() == 0 {
        w.moves[f as usize] = MOVE_EXILE;
        if let Some(done) = relocate(
            base,
            w,
            friends,
            enemies,
            displaced,
            pos + 1,
            used,
            stayers,
            blockers,
            target_hexes,
            b,
        ) {
            return Some(done);
        }
    }
    None
}

/// Does the complete declaration `w` realize? The fast realizers, then the
/// exact search over its (fully decided) actions; an exhausted budget there
/// marks the plan search incomplete.
fn verify(
    base: &MinionsState,
    w: &mut TurnSpec,
    friends: &[u8],
    enemies: &[u8],
    b: &mut Budget,
) -> bool {
    if past_deadline() {
        b.verifies = 0;
        b.incomplete = true;
        return false;
    }
    let dp_cap = if b.verify_calls < VERIFY_DP_DEEP {
        dp_max_nodes()
    } else {
        VERIFY_DP_SHALLOW
    };
    b.verify_calls += 1;
    let known = known_realizable_status_bounded(base, w, dp_cap);
    match known {
        FastCheck::Realized => return true,
        FastCheck::Impossible => {
            let has_exile = b.allow_exile
                && byte_mask(&w.moves, MOVE_EXILE, MOVE_EXILE) & side_bb(base, 0) != 0;
            if !has_exile || !legal_on() {
                return false;
            }
            if b.legal_verifies >= VERIFY_LEGAL_CAP {
                b.incomplete = true;
                return false;
            }
            b.legal_verifies += 1;
            if let Some((wit, path)) = construct_only_exile(base, w, enemies, friends, b.allow_exile)
            {
                w.spells = wit.spells;
                exact_cache_put(base, w, &path);
                return true;
            }
            return false;
        }
        FastCheck::Unknown => {}
    }
    let caps = plan_caps();
    if legal_on() {
        if b.verified < caps.verify_deep {
            match legal_check_exile(base, w, enemies, friends, b.allow_exile) {
                Some(Ok((wit, path))) => {
                    w.spells = wit.spells;
                    exact_cache_put(base, w, &path);
                    return true;
                }
                Some(Err(_)) => return false,
                None => {}
            }
        } else if b.legal_verifies < VERIFY_LEGAL_CAP {
            b.legal_verifies += 1;
            if let Some((wit, path)) = construct_only_exile(base, w, enemies, friends, b.allow_exile)
            {
                w.spells = wit.spells;
                exact_cache_put(base, w, &path);
                return true;
            }
        }
    }
    if past_deadline() {
        b.verifies = 0;
        b.incomplete = true;
        return false;
    }
    let budget = if b.verified < caps.verify_deep {
        caps.verify_budget
    } else {
        caps.verify_shallow
    };
    b.verified += 1;
    match exact_realize_no_dp_exile(
        base,
        w,
        side_bb(base, 0),
        side_bb(base, 1),
        budget,
        b.allow_exile,
    ) {
        Exact::Found(..) => true,
        Exact::Impossible => false,
        Exact::Unknown => {
            b.incomplete = true;
            why(3);
            false
        }
    }
}

/// Why the plan model misses a known witness `w` of the query (debugging):
/// the first plan-search stage that rejects `w`'s kill set or placement.
pub(super) fn explain_miss(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    w: &TurnSpec,
) -> String {
    let friends: Vec<u8> = (0..NUM_CELLS as u8)
        .filter(|&c| base.piece_at(c).is_some_and(|(sd, _)| sd == 0))
        .collect();
    let decided_list: Vec<u8> = friends
        .iter()
        .copied()
        .filter(|&f| has(decided, f))
        .collect();
    let mut enemies = CellList::new();
    let mut sp = *spec;
    let mut extras = Vec::new();
    for e in 0..NUM_CELLS as u8 {
        if base.piece_at(e).is_some_and(|(sd, _)| sd != 0) {
            enemies.push(e);
            if !has(fated, e) {
                sp.targets[e as usize] = w.targets[e as usize];
                if w.targets[e as usize] != TARGET_STAY {
                    extras.push(e);
                }
            }
        }
    }
    let atk = attackers(base, &sp, &decided_list, 0, 0);
    let mut notes = format!(
        "extras {:?}; ",
        extras
            .iter()
            .map(|&e| cell_name(e))
            .collect::<Vec<_>>()
    );
    for &f in &friends {
        let d = dest(w, f);
        if d != NO_CELL {
            match atk.iter().find(|a| a.0 == f) {
                Some(&(_, _, ends)) if !has(ends, d) => {
                    notes += &format!("{}->{} not in ends; ", cell_name(f), cell_name(d))
                }
                _ => {}
            }
        }
    }
    let Some(targets) = kill_targets(base, &sp, &atk) else {
        return notes + "kill_targets: a target unreachable";
    };
    let mut can_exile: u128 = 0;
    for (ai, &(f, u, _)) in atk.iter().enumerate() {
        if ai < 128
            && !base.stats_for(base.side, u).necromancer
            && (!decided_list.contains(&f) || sp.moves[f as usize] == MOVE_EXILE)
        {
            can_exile |= 1u128 << ai;
        }
    }
    if !lethal_capacity(base, &sp, &targets, &atk, can_exile) {
        return notes + "lethal_capacity rejects";
    }
    if has_overlapping_multi_on_targets(base, &atk, &targets) {
        let mut is_multi_idx = vec![false; atk.len()];
        let a_: Vec<Attacker> = atk
            .iter()
            .enumerate()
            .map(|(i, &(c, u, _))| {
                let attacks = if let Some(cap) = is_multi_unit_at(base, c, u) {
                    is_multi_idx[i] = true;
                    cap
                } else {
                    1
                };
                Attacker { cell: c, attacks }
            })
            .collect();
        let mut hall_targets = targets.clone();
        for tgt in &mut hall_targets {
            for &mut (ai, ref mut dmg) in &mut tgt.reach {
                if ai < is_multi_idx.len() && is_multi_idx[ai] {
                    *dmg = 1;
                }
            }
        }
        if hall_violated(&hall_targets, &a_) {
            return notes + "hall rejects";
        }
    } else {
        let a_: Vec<Attacker> = atk
            .iter()
            .map(|&(c, _, _)| Attacker {
                cell: c,
                attacks: 1,
            })
            .collect();
        if hall_violated(&targets, &a_) {
            return notes + "hall rejects";
        }
    }
    let mut b = Budget {
        nodes: NODE_CAP,
        verifies: VERIFY_CAP,
        sets: SETS_CAP,
        incomplete: false,
        verified: 0,
        verify_calls: 0,
        legal_verifies: 0,
        allow_exile: true,
    };
    let r = placements(base, &sp, &decided_list, decided, &friends, &enemies, &mut b);
    notes += &format!(
        "placements -> {} (incomplete {}, verifies used {}, nodes used {}); targets {:?}\n",
        r.is_some(),
        b.incomplete,
        VERIFY_CAP - b.verifies,
        NODE_CAP - b.nodes,
        targets
            .iter()
            .map(|t| (cell_name(t.cell), t.need, t.reach.len()))
            .collect::<Vec<_>>()
    );
    for &f in &friends {
        let (_, u) = base.piece_at(f).expect("friend");
        let d = dest(w, f);
        let d_name = if d == NO_CELL {
            "exile".to_string()
        } else {
            cell_name(d)
        };
        notes += &format!(
            "   F {} {:?} {} -> {}{}\n",
            cell_name(f),
            u,
            if has(decided, f) { "decided" } else { "free" },
            d_name,
            if atk.iter().any(|a| a.0 == f) {
                " (attacker)"
            } else {
                ""
            }
        );
    }
    for e in 0..NUM_CELLS as u8 {
        if let Some((sd, u)) = base.piece_at(e) {
            if sd != 0 {
                notes += &format!(
                    "   E {} {:?} dmg {} {} {}\n",
                    cell_name(e),
                    u,
                    base.damage_on(e),
                    if has(fated, e) { "fated" } else { "unfated" },
                    ["stay", "KILL", "UNSUMMON"][w.targets[e as usize] as usize]
                );
            }
        }
    }
    notes
}
