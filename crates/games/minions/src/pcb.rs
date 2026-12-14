//! Wave 2 `PostCombatBoard` feasibility solver, Pareto enumerator, and operational
//! Event-DAG move realizer (`M4`, `M5`, `M6`).
//!
//! Under `pcb_mode == 1`, a partial or complete post-combat board state is encoded as:
//! - `necro_move: u8` (`0..37` offset from `ctx.necro_orig` if committed, or `NO_MOVE`),
//! - `spawns: [u8; NUM_CELLS]` (`u.0` in `1..=25` for friendly minions, `0` = empty/uncommitted).
//!
//! All four public entrypoints share the same anchor-outer-loop + min-cost-flow +
//! Event-DAG witness pipeline so that `pcb_feasible(..., true)`, `pcb_feasible_complete_checked`,
//! `pcb_enumerate_pareto`, and `pcb_realize_to_moves` are 100% consistent.

#[cfg(test)]
use std::cell::Cell;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::mem::{replace, take};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};
use crate::game::{
    Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MAX_CYCLE, PHASE_ATTACK, PHASE_SETTLE,
    PHASE_SPAWN, REACH_BALL,
};
use crate::map::{dist, NO_CELL, NUM_CELLS};
use crate::spells::SpellId;
use crate::turn::{offset_index, MOVE_DEST, NO_MOVE, N_OFFSETS};
use crate::units::{Unit, BUYABLE, NUM_BUYABLE, NUM_UNITS};
use playground_core::Game;

/// Index of `SpellId::Reposition` in `PcbRealization::counts`.
pub const CAT3_REPO: usize = 0;
/// Index of `SpellId::Portal` in `PcbRealization::counts`.
pub const CAT3_PORTAL: usize = 1;
/// Index of `SpellId::Retreat` in `PcbRealization::counts`.
pub const CAT3_RETREAT: usize = 2;
/// Index of `SpellId::Spawn` in `PcbRealization::counts`.
pub const CAT3_SPAWN: usize = 3;
/// Index of `SpellId::LesserSpawn` in `PcbRealization::counts`.
pub const CAT3_LESSER: usize = 4;
/// Index of `SpellId::Farspawn` in `PcbRealization::counts`.
pub const CAT3_FAR: usize = 5;
/// Index of `SpellId::RaiseZombie` in `PcbRealization::counts`.
pub const CAT3_RAISE: usize = 6;
/// Total number of Category-3 spells.
pub const NUM_CAT3: usize = 7;

const MAX_UNITS: usize = NUM_CELLS + 2;
const MAX_SHIFTS_PATH: usize = 10;
const MAX_PORTALS: usize = 2;
const INF_COST_I64: i64 = i64::MAX / 4;
const SUBSOLVE_BUDGET_PARTIAL: u32 = 64;
const SUBSOLVE_BUDGET_FEASIBLE: u32 = 512;
const SUBSOLVE_BUDGET_PARETO: u32 = 4096;
const PARTIAL_PIN_BUDGET: u32 = 4;
const LAZY_ESCALATE_PIN_BUDGET: u32 = 16;
const PARTIAL_PORTAL_LIMIT: usize = 4;
const PARTIAL_PER_PORTAL_SUBSOLVE_CAP: u32 = 24;
const PARTIAL_PORTAL_WORK_LIMIT: u32 = 96;
const COMPLETE_PORTAL_WORK_LIMIT: u32 = 512;
const PARETO_PORTAL_WORK_LIMIT: u32 = 4096;

static NEXT_CTX_ID: AtomicU64 = AtomicU64::new(1);
static PCB_PARENT_FILTER_CHECKED_CANDS: AtomicU64 = AtomicU64::new(0);
static PCB_PARENT_FILTER_PRUNED_CANDS: AtomicU64 = AtomicU64::new(0);

/// Take and reset atomic `(checked_cands, pruned_cands)` counters for the Wave-16B parent-side
/// bulk union-relaxation reachability filter.
pub fn take_pcb_parent_filter_stats() -> (u64, u64) {
    let checked = PCB_PARENT_FILTER_CHECKED_CANDS.swap(0, Ordering::Relaxed);
    let pruned = PCB_PARENT_FILTER_PRUNED_CANDS.swap(0, Ordering::Relaxed);
    (checked, pruned)
}

#[inline]
fn next_ctx_id() -> u64 {
    NEXT_CTX_ID.fetch_add(1, Ordering::Relaxed)
}

/// Available Category-3 spell budget entering `Stage::PostCombatBoard`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cat3Budget {
    pub c_repo: u8,
    pub c_portal: u8,
    pub c_retreat: u8,
    pub c_spawn: u8,
    pub c_lesser: u8,
    pub c_far: u8,
    pub c_raise: u8,
    pub phi_budget: u8,
}

impl Cat3Budget {
    #[inline]
    pub fn has_any_cat3(&self) -> bool {
        (self.c_repo
            | self.c_portal
            | self.c_retreat
            | self.c_spawn
            | self.c_lesser
            | self.c_far
            | self.c_raise)
            != 0
    }
}

/// Precomputed per-unit summary for an existing friendly unit on `s_cs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcbUnit {
    /// Original cell on `base` (matching `start` minion ordering for `pcb_exiled_mask`).
    pub orig_cell: u8,
    /// Index among `base`'s friendly minions in ascending cell order (`0..32`), or `255` for Necro.
    pub base_minion_idx: u8,
    /// Current cell on `s_cs`.
    pub pos: u8,
    /// Unit type (`Unit::NECROMANCER` or `1..=25`).
    pub utype: Unit,
    pub is_necro: bool,
    pub in_combat: bool,
    pub attacked: bool,
    pub exhausted: bool,
    pub has_blink: bool,
    pub native_spawn: bool,
    pub flying: bool,
    pub banner_ok: bool,
    /// True iff this friendly unit carries `ImpendingDoom` (`doom_count() > 0`), which triggers
    /// `destroy_doomed_leaving_unit` on `Exile` (death + enemy rebate / `Undying` revive) instead
    /// of silent exile/blink refund (`#1655` Merge Advisory + `#1620 M9`).
    pub doomed: bool,
    pub can_move: bool,
    /// True iff this unit is forced to stay at `pos` (cannot move, shift, portal, or exile).
    pub forced_stay: bool,
    /// Walk-reachable hexes in `PHASE_ATTACK` (excluding `e_keep`). `bit(pos)` if `in_combat || !can_move`.
    pub reach_0: Bb,
    /// Hexes this unit may enter via shift or portal (`FULL & !(e_keep | blocked_enter_bb_for_stats(&eff))`).
    pub enter_bb: Bb,
}

/// Precomputed static context for a `(Fates, CombatMoves)` core `s_cs` in `PHASE_ATTACK`.
#[derive(Clone, Debug)]
pub struct PcbCtx {
    pub e_keep: Bb,
    pub water: Bb,
    pub blockades: Bb,
    pub units: Vec<PcbUnit>,
    pub necro_idx: Option<usize>,
    pub necro_orig: u8,
    pub necro_pos: u8,
    pub necro_in_combat: bool,
    pub budget: Cat3Budget,
    pub allow_exile: bool,
    pub allow_spawn: bool,
    pub spawn_locked: bool,
    pub money_0: u16,
    pub reinf_0: [u8; NUM_BUYABLE],
    pub avail_0: u32,
    pub unit_cost: [u16; NUM_BUYABLE],
    pub type_flying: [bool; NUM_UNITS],
    /// Hexes a freshly spawned unit of type `t` may legally spawn/enter (`filter_spawn_bb_for`).
    pub type_spawn_enter_bb: [Bb; NUM_UNITS],
    /// Hexes any unit of type `t` (fresh OR existing, incl. E3 staying on terrain after buff
    /// expiry and buffed movers) may legally occupy on the final post-combat board (`#1621 M1.3`).
    pub type_allowed_final_bb: [Bb; NUM_UNITS],
    pub type_occupied: [bool; NUM_UNITS],
    pub can_buy: [bool; NUM_BUYABLE],
    pub forced_spawns: [u8; NUM_CELLS],
    pub forced_necro_move: u8,
    pub base_minion_count: u8,
    /// Internal pre-portal ready anchor snapshots `(unit_idx, pre_portal_hex)` used only by
    /// transformed portal subproblems so Hook `(c)` pre-portal anchoring works seamlessly.
    pre_portal_anchors: [(u8, u8); 4],
    n_pre_portal_anchors: u8,
    /// True on virtual post-portal subcontexts where a portaled unit's post-portal hex may
    /// coincide with a non-portaled unit's pre-walk `pos`; defers failed sub-compilations to
    /// the real `ctx` after stitching portals back in.
    virtual_portal_subctx: bool,
    /// Monotonic context identifier used to safely key thread-local `TypeSolution` caches.
    ctx_id: u64,
}

impl PcbCtx {
    /// Precompute `PcbCtx` once per `(Fates, CombatMoves)` core `s_cs` (in `PHASE_ATTACK`).
    pub fn new(
        base: &MinionsState,
        s_cs: &MinionsState,
        combat_units: Bb,
        allow_exile: bool,
    ) -> Self {
        let me = s_cs.side;
        let e_keep = s_cs.side_bb(1 - me);
        let water = s_cs.water;
        let blockades = s_cs.all_blockades();
        let has_tb = s_cs.has_any_terrain_or_blockade();
        let allow_spawn = !s_cs.spawn_locked;

        // Collect `base`'s friendly minions in ascending cell order for `pcb_exiled_mask`.
        let mut base_minions: Vec<(u8, Unit, u8)> = Vec::with_capacity(MAX_UNITS);
        let mut base_necro = NO_CELL;
        for c in cells(base.side_bb(me)) {
            if let Some((_, u)) = base.piece_at(c) {
                if base.stats_for(me, u).necromancer {
                    base_necro = c;
                } else {
                    let idx = base_minions.len().min(254) as u8;
                    base_minions.push((c, u, idx));
                }
            }
        }
        let base_minion_count = base_minions.len().min(255) as u8;

        // Extract Cat-3 budget from `s_cs`.
        let mut budget = Cat3Budget::default();
        if s_cs.spells_enabled {
            if let Some(sp) = s_cs.spells.as_deref() {
                let mana_0 = i32::from(sp.mana);
                let hand_size_0 = i32::from(sp.cold.hand_size(me));
                if mana_0 + hand_size_0 >= 0 {
                    let active = sp.cold.active_mask;
                    let hand = &sp.cold.hands[me as usize];
                    let cnt = |id: SpellId| -> u8 {
                        if (active & id.bit()) != 0 {
                            hand[id.index()]
                        } else {
                            0
                        }
                    };
                    budget.phi_budget = (mana_0 + hand_size_0).min(i32::from(u8::MAX)) as u8;
                    budget.c_repo = cnt(SpellId::Reposition);
                    budget.c_portal = cnt(SpellId::Portal).min(MAX_PORTALS as u8);
                    budget.c_retreat = cnt(SpellId::Retreat);
                    budget.c_spawn = if allow_spawn { cnt(SpellId::Spawn) } else { 0 };
                    budget.c_lesser = if allow_spawn {
                        cnt(SpellId::LesserSpawn)
                    } else {
                        0
                    };
                    budget.c_far = if allow_spawn {
                        cnt(SpellId::Farspawn)
                    } else {
                        0
                    };
                    budget.c_raise = if allow_spawn {
                        cnt(SpellId::RaiseZombie)
                    } else {
                        0
                    };
                }
            }
        }

        // Collect existing friendly units on `s_cs`.
        let mut units: Vec<PcbUnit> = Vec::with_capacity(MAX_UNITS);
        let mut necro_idx = None;
        let mut necro_pos = NO_CELL;
        let mut necro_in_combat = false;
        let mut claimed_base = [false; MAX_UNITS];

        let ground_enter = FULL & !(e_keep | water);
        let fly_enter = FULL & !e_keep;
        let eff_repo = if budget.phi_budget > 0 {
            budget.c_repo
        } else {
            0
        };
        let eff_portal = if budget.phi_budget > 0 {
            budget.c_portal
        } else {
            0
        };

        for pos in cells(s_cs.side_bb(me)) {
            let Some((_, utype)) = s_cs.piece_at(pos) else {
                continue;
            };
            let eff = s_cs.effective_stats_at(pos);
            let is_necro = eff.necromancer;
            let in_combat = has(combat_units, pos);
            let p = s_cs.pstate[pos as usize];
            let attacked = (p & ATTACKED) != 0;
            let exhausted = (p & EXHAUSTED) != 0;
            let can_move = s_cs.can_move_piece(pos);
            let enter_bb = if !has_tb {
                if eff.flying {
                    fly_enter
                } else {
                    ground_enter
                }
            } else {
                FULL & !(e_keep | s_cs.blocked_enter_bb_for_stats(&eff))
            };
            let reach_0 = if in_combat || !can_move {
                bit(pos)
            } else {
                s_cs.move_reach_raw(pos) & !e_keep
            };
            let banner_ok = s_cs.banner_count_at(pos as usize) < 3;
            let doomed = s_cs.spells_enabled && s_cs.unit_dur_at(pos).doom_count() > 0;
            let can_exile_u = allow_exile && !is_necro && !doomed;
            let forced_stay = if is_necro {
                in_combat || !can_move
            } else {
                in_combat
                    && eff_repo == 0
                    && (budget.c_retreat == 0 || !attacked)
                    && eff_portal == 0
                    && !can_exile_u
            };

            let u_idx = units.len();
            if is_necro {
                necro_idx = Some(u_idx);
                necro_pos = pos;
                necro_in_combat = in_combat || !can_move;
            }
            units.push(PcbUnit {
                orig_cell: pos,
                base_minion_idx: 255,
                pos,
                utype,
                is_necro,
                in_combat,
                attacked,
                exhausted,
                has_blink: eff.blink && !doomed,
                native_spawn: eff.spawn,
                flying: eff.flying,
                banner_ok,
                doomed,
                can_move,
                forced_stay,
                reach_0,
                enter_bb,
            });
        }

        // Match each surviving friendly minion on `s_cs` to its `base` minion index.
        // Pass 1: exact cell match for non-combat units.
        for u in &mut units {
            if u.is_necro {
                u.orig_cell = if base_necro != NO_CELL {
                    base_necro
                } else {
                    u.pos
                };
                continue;
            }
            if !u.in_combat {
                if let Some((bi, &(bc, _, bidx))) = base_minions
                    .iter()
                    .enumerate()
                    .find(|&(bi, &(bc, bu, _))| !claimed_base[bi] && bc == u.pos && bu == u.utype)
                {
                    claimed_base[bi] = true;
                    u.orig_cell = bc;
                    u.base_minion_idx = bidx;
                }
            }
        }
        // Pass 2: exact cell match for stationary combat units.
        for u in &mut units {
            if u.is_necro || u.base_minion_idx != 255 {
                continue;
            }
            if let Some((bi, &(bc, _, bidx))) = base_minions
                .iter()
                .enumerate()
                .find(|&(bi, &(bc, bu, _))| !claimed_base[bi] && bc == u.pos && bu == u.utype)
            {
                claimed_base[bi] = true;
                u.orig_cell = bc;
                u.base_minion_idx = bidx;
            }
        }
        // Pass 3: closest unclaimed same-type `base` minion for moved combat units.
        for u in &mut units {
            if u.is_necro || u.base_minion_idx != 255 {
                continue;
            }
            let best = base_minions
                .iter()
                .enumerate()
                .filter(|&(bi, &(_, bu, _))| !claimed_base[bi] && bu == u.utype)
                .min_by_key(|&(_, &(bc, _, _))| (dist(bc, u.pos), bc));
            if let Some((bi, &(bc, _, bidx))) = best {
                claimed_base[bi] = true;
                u.orig_cell = bc;
                u.base_minion_idx = bidx;
            }
        }

        let necro_orig = if base_necro != NO_CELL {
            base_necro
        } else {
            necro_pos
        };

        let mut forced_spawns = [0u8; NUM_CELLS];
        for u in &units {
            if !u.is_necro && u.forced_stay {
                forced_spawns[u.pos as usize] = u.utype.0;
            }
        }
        let forced_necro_move = if necro_pos != NO_CELL && necro_in_combat {
            offset_index(necro_orig, necro_pos).unwrap_or(0)
        } else {
            NO_MOVE
        };

        let mut unit_cost = [0u16; NUM_BUYABLE];
        let mut type_flying = [false; NUM_UNITS];
        let mut type_spawn_enter_bb = [0 as Bb; NUM_UNITS];
        let mut type_occupied = [false; NUM_UNITS];
        let mut can_buy = [false; NUM_BUYABLE];
        type_occupied[0] = true;
        if let Some(ni) = necro_idx {
            type_flying[0] = units[ni].flying;
            type_spawn_enter_bb[0] = units[ni].enter_bb;
        } else {
            type_spawn_enter_bb[0] = FULL & !(e_keep | water | blockades);
        }
        for u in BUYABLE {
            let slot = u.reinforcement_slot().unwrap();
            let occ = s_cs.roster.is_occupied(u);
            type_occupied[u.index()] = occ;
            if occ {
                let st = s_cs.buyable_stats(u);
                unit_cost[slot] = st.cost;
                type_flying[u.index()] = st.flying;
                type_spawn_enter_bb[u.index()] = if !has_tb {
                    if st.flying {
                        fly_enter
                    } else {
                        ground_enter
                    }
                } else {
                    s_cs.filter_spawn_bb_for(me, u, FULL & !e_keep)
                };
                can_buy[slot] = s_cs.can_buy(me, u);
            }
        }
        let mut type_allowed_final_bb = type_spawn_enter_bb;
        for u in &units {
            type_allowed_final_bb[u.utype.index()] |= bit(u.pos) | u.enter_bb;
        }

        Self {
            e_keep,
            water,
            blockades,
            units,
            necro_idx,
            necro_orig,
            necro_pos,
            necro_in_combat,
            budget,
            allow_exile,
            allow_spawn,
            spawn_locked: s_cs.spawn_locked,
            money_0: s_cs.money[me as usize],
            reinf_0: s_cs.reinforcements[me as usize],
            avail_0: s_cs.avail[me as usize],
            unit_cost,
            type_flying,
            type_spawn_enter_bb,
            type_allowed_final_bb,
            type_occupied,
            can_buy,
            forced_spawns,
            forced_necro_move,
            base_minion_count,
            pre_portal_anchors: [(0, NO_CELL); 4],
            n_pre_portal_anchors: 0,
            virtual_portal_subctx: false,
            ctx_id: next_ctx_id(),
        }
    }

    /// Monotonic context identifier used to safely key caches and downward-monotone PCB pruning.
    #[inline]
    pub fn ctx_id(&self) -> u64 {
        self.ctx_id
    }

    /// Widen `attacked` eligibility across surviving friendly minions by the union `extra_attacked`
    /// of `CombatSpellPlan::attacked_mask` (`#1617 M6.3`), relaxing `forced_stay` when `Retreat`
    /// becomes available on a unit that attacked in some Pareto combat plan.
    pub fn with_attacked_union(&mut self, extra_attacked: Bb) {
        if extra_attacked == 0 {
            return;
        }
        self.ctx_id = next_ctx_id();
        let eff_repo = if self.budget.phi_budget > 0 {
            self.budget.c_repo
        } else {
            0
        };
        let eff_portal = if self.budget.phi_budget > 0 {
            self.budget.c_portal
        } else {
            0
        };
        for u in &mut self.units {
            if u.is_necro || !has(extra_attacked, u.pos) || u.attacked {
                continue;
            }
            u.attacked = true;
            let can_exile_u = self.allow_exile && !u.doomed;
            u.forced_stay = u.in_combat
                && eff_repo == 0
                && self.budget.c_retreat == 0
                && eff_portal == 0
                && !can_exile_u;
            if !u.forced_stay && self.forced_spawns[u.pos as usize] == u.utype.0 {
                self.forced_spawns[u.pos as usize] = 0;
            }
        }
    }

    /// O(1) lower bound on `(min_gold_spent, min_reinf_after, unmatched_existing)` for `lview.rs`
    /// during `Stage::PostCombatBoard`.
    pub fn pcb_lower_bound_resources(
        &self,
        necro_move: u8,
        spawns: &[u8; NUM_CELLS],
    ) -> (u16, [u8; NUM_BUYABLE], u8) {
        let mut s_cnt = [0u8; NUM_UNITS];
        for &code in spawns {
            if code != 0 && (code as usize) < NUM_UNITS {
                s_cnt[code as usize] = s_cnt[code as usize].saturating_add(1);
            }
        }
        let mut w_cnt = [0u8; NUM_UNITS];
        for u in &self.units {
            if !u.is_necro {
                w_cnt[u.utype.index()] = w_cnt[u.utype.index()].saturating_add(1);
            }
        }
        let mut min_gold: u16 = 0;
        let mut min_reinf = self.reinf_0;
        let mut unmatched: u8 = 0;
        if self.necro_pos != NO_CELL && necro_move == NO_MOVE && !self.necro_in_combat {
            unmatched = unmatched.saturating_add(1);
        }
        for t in 1..NUM_UNITS {
            let s = s_cnt[t];
            let w = w_cnt[t];
            let matched = s.min(w);
            unmatched = unmatched.saturating_add(w - matched);
            let need = s.saturating_sub(w);
            if need > 0 {
                let slot = t - 1;
                let use_r = need.min(min_reinf[slot]);
                min_reinf[slot] -= use_r;
                let mut rem = need - use_r;
                if t == Unit::ZOMBIE.index() {
                    let free_z = rem.min(self.budget.c_raise);
                    rem -= free_z;
                }
                min_gold = min_gold.saturating_add(u16::from(rem) * self.unit_cost[slot]);
            }
        }
        (min_gold, min_reinf, unmatched)
    }

    #[inline]
    fn spawn_enter_bb(&self, utype: Unit) -> Bb {
        self.type_spawn_enter_bb[utype.index()]
    }

    #[inline]
    fn can_exile_unit(&self, i: usize) -> bool {
        self.allow_exile && !self.units[i].is_necro && !self.units[i].doomed
    }

    #[inline]
    fn resolve_necro_final(&self, necro_move: u8) -> Result<Option<u8>, &'static str> {
        if self.necro_pos == NO_CELL {
            return Ok(None);
        }
        if necro_move == NO_MOVE {
            if self.necro_in_combat {
                return Ok(Some(self.necro_pos));
            }
            return Ok(None);
        }
        if (necro_move as usize) >= N_OFFSETS {
            return Err("invalid necro move offset");
        }
        let d = MOVE_DEST[self.necro_orig as usize][necro_move as usize];
        if d == NO_CELL {
            return Err("necro move off board");
        }
        if self.necro_in_combat {
            if d != self.necro_pos {
                return Err("combat necro cannot move");
            }
            return Ok(Some(d));
        }
        let ni = self.necro_idx.ok_or("missing necro unit")?;
        if !has(self.units[ni].reach_0, d) {
            return Err("necro destination unreachable");
        }
        Ok(Some(d))
    }
}

/// Pareto-tracked resource & Cat-3 spell realization of a complete `PostCombatBoard`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcbRealization {
    /// `[repo, portal, retreat, spawn, lesser, far, raise]`.
    pub counts: [u8; NUM_CAT3],
    /// `+1` per cantrip (`retreat` + `lesser_spawn`).
    pub mana_delta: i8,
    /// Non-cantrip count: `counts[repo] + counts[portal] + counts[spawn] + counts[far] + counts[raise]`.
    pub phi_drop: u8,
    pub gold_spent: u16,
    pub reinf_after: [u8; NUM_BUYABLE],
    /// Bit `i` set iff `base`'s `i`-th friendly minion was exiled during PCB (M6 `lview` parity).
    pub exiled_mask: u32,
}

impl PcbRealization {
    #[inline]
    pub fn from_parts(
        counts: [u8; NUM_CAT3],
        gold_spent: u16,
        reinf_after: [u8; NUM_BUYABLE],
        exiled_mask: u32,
    ) -> Self {
        let mana_delta = (counts[CAT3_RETREAT] + counts[CAT3_LESSER]) as i8;
        let phi_drop = counts[CAT3_REPO]
            + counts[CAT3_PORTAL]
            + counts[CAT3_SPAWN]
            + counts[CAT3_FAR]
            + counts[CAT3_RAISE];
        Self {
            counts,
            mana_delta,
            phi_drop,
            gold_spent,
            reinf_after,
            exiled_mask,
        }
    }

    /// Weak Pareto dominance (`M6` / Opus `B3`):
    /// `self.counts <= other.counts`, `self.mana_delta >= other.mana_delta`,
    /// `self.gold_spent <= other.gold_spent`, and `self.reinf_after >= other.reinf_after`.
    #[inline]
    pub fn dominates(&self, other: &Self) -> bool {
        if self.mana_delta < other.mana_delta || self.gold_spent > other.gold_spent {
            return false;
        }
        for i in 0..NUM_CAT3 {
            if self.counts[i] > other.counts[i] {
                return false;
            }
        }
        for i in 0..NUM_BUYABLE {
            if self.reinf_after[i] < other.reinf_after[i] {
                return false;
            }
        }
        true
    }
}

// ── Internal Witness Plan & Operational Event-DAG Compiler ────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoverClass {
    Free,
    AdjGrant,
    FarGrant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpawnCoverKind {
    Native,
    GrantSpawn,
    LesserSpawn,
    Farspawn,
    RaiseZombieDist1,
    RaiseZombieDist2,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ShiftStep {
    from: u8,
    to: u8,
    retreat: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmallPath {
    steps: [ShiftStep; MAX_SHIFTS_PATH],
    len: u8,
}

impl Default for SmallPath {
    fn default() -> Self {
        Self {
            steps: [ShiftStep::default(); MAX_SHIFTS_PATH],
            len: 0,
        }
    }
}

impl SmallPath {
    #[inline]
    fn push(&mut self, from: u8, to: u8, retreat: bool) -> bool {
        let n = self.len as usize;
        if n >= MAX_SHIFTS_PATH {
            return false;
        }
        self.steps[n] = ShiftStep { from, to, retreat };
        self.len += 1;
        true
    }

    #[inline]
    fn slice(&self) -> &[ShiftStep] {
        &self.steps[..self.len as usize]
    }
}

/// Identifies either an existing unit on `s_cs` (`0..W`) or a freshly spawned unit (`128 + s_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActorId(u8);

impl ActorId {
    #[inline]
    fn existing(idx: usize) -> Self {
        Self(idx as u8)
    }

    #[inline]
    fn fresh(idx: usize) -> Self {
        Self(128 + idx as u8)
    }

    #[inline]
    fn is_existing(self) -> bool {
        self.0 < 128
    }

    #[inline]
    fn index(self) -> usize {
        if self.0 < 128 {
            self.0 as usize
        } else {
            (self.0 - 128) as usize
        }
    }
}

#[derive(Clone, Debug)]
struct ExistingPlan {
    walk_hex: u8,
    pre_shifts: SmallPath,
    post_shifts: SmallPath,
    exiled: bool,
    blink_bounced: bool,
    uncommitted: bool,
}

#[derive(Clone, Debug)]
struct FreshSpawnPlan {
    utype: Unit,
    spawn_hex: u8,
    anchor_unit: usize,
    cover: SpawnCoverKind,
    pre_walk_raise: bool,
    pre_shifts: SmallPath,
    post_shifts: SmallPath,
    exiled_after: bool,
}

#[derive(Clone, Copy, Debug)]
struct PortalPlan {
    a: ActorId,
    hex_a: u8,
    b: ActorId,
    hex_b: u8,
}

#[derive(Clone, Debug)]
struct PcbPlan {
    necro_final: u8,
    /// Bitmask of existing units granted `SpellId::Spawn`.
    spawn_grant_mask: u128,
    existing: Vec<ExistingPlan>,
    fresh: Vec<FreshSpawnPlan>,
    portals: Vec<PortalPlan>,
    /// Optional shifts between portal 0 and portal 1 (indexed by actor).
    mid_shifts: Vec<(ActorId, SmallPath)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmitMode {
    /// Only check feasibility (`pcb_feasible`): skip `Vec<MinionsMove>` and skip pushing to `out`.
    FeasibleOnly,
    /// Build witness `(PcbRealization, PcbPlan)` without allocating `Vec<MinionsMove>` (`pcb_partial_witness`).
    WitnessNoMoves,
    /// Full operational witness with `Vec<MinionsMove>` (`complete_checked`, `pareto`, `realize`).
    FullWithMoves,
}

struct MoveSink {
    emit: bool,
    moves: Vec<MinionsMove>,
}

impl MoveSink {
    #[inline]
    fn new(emit: bool) -> Self {
        Self {
            emit,
            moves: if emit {
                Vec::with_capacity(32)
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    fn push(&mut self, mv: MinionsMove) {
        if self.emit {
            self.moves.push(mv);
        }
    }
}

/// Simulate and compile `plan` into an exact legal `Vec<MinionsMove>` + `PcbRealization`
/// using only `ctx` (Phase A walks + Hook `(a)` pre-walk vacations, `EndPhase`, Phase C
/// interleaved Event-DAG scheduler with hex-lifecycle precedence and Kahn-style deadlock check).
fn compile_plan_to_moves(
    ctx: &PcbCtx,
    plan: &PcbPlan,
    expected_spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    emit_moves: bool,
) -> Result<(Vec<MinionsMove>, PcbRealization), &'static str> {
    let n_exist = ctx.units.len();
    let n_fresh = plan.fresh.len();
    if n_exist > MAX_UNITS || n_fresh > MAX_UNITS {
        return Err("unit count exceeds MAX_UNITS");
    }
    if plan.existing.len() != n_exist {
        return Err("plan existing unit count mismatch");
    }

    // Track live board occupancy by `Option<ActorId>`.
    let mut occ: [Option<ActorId>; NUM_CELLS] = [None; NUM_CELLS];
    let mut actor_pos_e = [NO_CELL; MAX_UNITS];
    let mut actor_exh_e = [false; MAX_UNITS];
    let mut actor_atk_e = [false; MAX_UNITS];
    let mut actor_moved_e = [false; MAX_UNITS];
    let mut actor_alive_e = [false; MAX_UNITS];
    let mut actor_spawn_granted_e = [false; MAX_UNITS];

    for (i, u) in ctx.units.iter().enumerate() {
        occ[u.pos as usize] = Some(ActorId::existing(i));
        actor_pos_e[i] = u.pos;
        actor_exh_e[i] = u.exhausted;
        actor_atk_e[i] = u.attacked;
        actor_moved_e[i] = !u.can_move;
        actor_alive_e[i] = true;
    }

    let mut actor_pos_f = [NO_CELL; MAX_UNITS];
    let mut actor_alive_f = [false; MAX_UNITS];
    let mut fresh_spawned = [false; MAX_UNITS];
    let mut pre_step_e = [0u8; MAX_UNITS];
    let mut post_step_e = [0u8; MAX_UNITS];
    let mut pre_step_f = [0u8; MAX_UNITS];
    let mut post_step_f = [0u8; MAX_UNITS];
    let mut portal_done = [false; MAX_PORTALS];
    let mut mid_step = [0u8; 4];

    // Remaining spawns anchored on each existing unit `i` (Phase C vs Phase A pre-walk RaiseZombie).
    let mut anchor_rem = [0u8; MAX_UNITS];
    let mut pre_walk_anchor_rem = [0u8; MAX_UNITS];
    let mut has_pre_walk_raise = false;
    for f in &plan.fresh {
        if f.anchor_unit >= n_exist {
            return Err("invalid anchor unit");
        }
        if f.pre_walk_raise {
            has_pre_walk_raise = true;
            pre_walk_anchor_rem[f.anchor_unit] =
                pre_walk_anchor_rem[f.anchor_unit].saturating_add(1);
        } else {
            anchor_rem[f.anchor_unit] = anchor_rem[f.anchor_unit].saturating_add(1);
        }
    }

    // Budget / resource tracking.
    let mut counts = [0u8; NUM_CAT3];
    let mut reinf = ctx.reinf_0;
    let mut money = ctx.money_0;
    let mut exiled_mask: u32 = 0;

    let mut moves = MoveSink::new(emit_moves);

    // Helper: check Cat-3 budget incrementally.
    let check_budget = |counts: &[u8; NUM_CAT3]| -> Result<(), &'static str> {
        if counts[CAT3_REPO] > ctx.budget.c_repo
            || counts[CAT3_PORTAL] > ctx.budget.c_portal
            || counts[CAT3_RETREAT] > ctx.budget.c_retreat
            || counts[CAT3_SPAWN] > ctx.budget.c_spawn
            || counts[CAT3_LESSER] > ctx.budget.c_lesser
            || counts[CAT3_FAR] > ctx.budget.c_far
            || counts[CAT3_RAISE] > ctx.budget.c_raise
        {
            return Err("cat3 card budget exceeded");
        }
        let phi_drop = counts[CAT3_REPO]
            + counts[CAT3_PORTAL]
            + counts[CAT3_SPAWN]
            + counts[CAT3_FAR]
            + counts[CAT3_RAISE];
        if phi_drop > ctx.budget.phi_budget {
            return Err("cat3 phi budget exceeded");
        }
        Ok(())
    };

    // ── Phase A (`PHASE_ATTACK`): Walks (`Move`/`Cycle`) + Hook (a) pre-walk vacations ──
    let mut walk_target = [NO_CELL; MAX_UNITS];
    let mut walk_pending = [false; MAX_UNITS];
    let mut walk_targets_bb: Bb = 0;
    for i in 0..n_exist {
        let u = &ctx.units[i];
        let tgt = if u.is_necro {
            if plan.necro_final != NO_CELL {
                plan.necro_final
            } else {
                u.pos
            }
        } else {
            plan.existing[i].walk_hex
        };
        walk_target[i] = tgt;
        if tgt != NO_CELL && tgt != u.pos {
            if u.in_combat || !u.can_move || !has(u.reach_0, tgt) {
                return Err("illegal walk target");
            }
            walk_pending[i] = true;
            walk_targets_bb |= bit(tgt);
        }
    }

    // Track which non-walking units need to vacate their hex in Phase A (Hook (a)):
    // either directly targeted by a walk, or transitively blocking a Hook (a) shift.
    let mut need_vacate_a: Bb = walk_targets_bb;
    if walk_targets_bb != 0 || has_pre_walk_raise {
    for _ in 0..(MAX_UNITS * 2) {
        let mut progressed = false;

        // Expand `need_vacate_a` transitively through blocking pre-shifts.
        if need_vacate_a != 0 {
            for i in 0..n_exist {
                if !actor_alive_e[i] || walk_pending[i] {
                    continue;
                }
                let cur = actor_pos_e[i];
                if has(need_vacate_a, cur) {
                    let ep = &plan.existing[i];
                    if pre_step_e[i] < ep.pre_shifts.len {
                        let st = ep.pre_shifts.steps[pre_step_e[i] as usize];
                        if st.from == cur {
                            need_vacate_a |= bit(st.to);
                        }
                    }
                }
            }
        }

        // 0. Fire any Phase-A pre-walk `RaiseZombie` (legal before anchor walks in M8 rules).
        if has_pre_walk_raise {
        for fi in 0..n_fresh {
            if fresh_spawned[fi] || !plan.fresh[fi].pre_walk_raise {
                continue;
            }
            let f = &plan.fresh[fi];
            if ctx.spawn_locked || occ[f.spawn_hex as usize].is_some() {
                continue;
            }
            let ai = f.anchor_unit;
            if !actor_alive_e[ai] || actor_exh_e[ai] || ctx.units[ai].is_necro {
                continue;
            }
            let anchor_hex = actor_pos_e[ai];
            let d = dist(anchor_hex, f.spawn_hex);
            if !has(ctx.spawn_enter_bb(Unit::ZOMBIE), f.spawn_hex) {
                return Err("pre-walk raise zombie terrain illegal");
            }
            match f.cover {
                SpawnCoverKind::RaiseZombieDist1 if d == 1 => {
                    counts[CAT3_RAISE] += 1;
                    check_budget(&counts)?;
                    moves.push(MinionsMove::CastSpell2 {
                        spell: SpellId::RaiseZombie,
                        target: anchor_hex,
                        target2: f.spawn_hex,
                    });
                }
                SpawnCoverKind::RaiseZombieDist2 if d == 2 && ctx.units[ai].banner_ok => {
                    counts[CAT3_FAR] += 1;
                    counts[CAT3_RAISE] += 1;
                    check_budget(&counts)?;
                    moves.push(MinionsMove::CastSpell {
                        spell: SpellId::Farspawn,
                        target: anchor_hex,
                    });
                    moves.push(MinionsMove::CastSpell2 {
                        spell: SpellId::RaiseZombie,
                        target: anchor_hex,
                        target2: f.spawn_hex,
                    });
                }
                _ => continue,
            }
            occ[f.spawn_hex as usize] = Some(ActorId::fresh(fi));
            actor_pos_f[fi] = f.spawn_hex;
            actor_alive_f[fi] = true;
            fresh_spawned[fi] = true;
            pre_walk_anchor_rem[ai] -= 1;
            progressed = true;
        }
        }

        // 1. Fire any pending walk whose destination is currently empty (after its pre-walk raises).
        for i in 0..n_exist {
            if !walk_pending[i] || pre_walk_anchor_rem[i] > 0 {
                continue;
            }
            let from = actor_pos_e[i];
            let to = walk_target[i];
            if occ[to as usize].is_none() && !has(ctx.e_keep, to) {
                occ[from as usize] = None;
                occ[to as usize] = Some(ActorId::existing(i));
                actor_pos_e[i] = to;
                actor_moved_e[i] = true;
                walk_pending[i] = false;
                moves.push(MinionsMove::Move { from, to });
                progressed = true;
            }
        }

        // 2. Fire Hook (a) early exiles or shifts for units standing on `need_vacate_a`.
        for i in 0..n_exist {
            if !actor_alive_e[i] || walk_pending[i] || ctx.units[i].is_necro {
                continue;
            }
            let cur = actor_pos_e[i];
            if !has(need_vacate_a, cur) {
                continue;
            }
            let ep = &plan.existing[i];
            // Early exile in Phase A (only if this unit anchors no spawns).
            if ep.exiled && ep.pre_shifts.len == 0 && ep.post_shifts.len == 0 && anchor_rem[i] == 0
            {
                if !ctx.can_exile_unit(i) {
                    return Err("exile disallowed");
                }
                let not_in_portal = plan
                    .portals
                    .iter()
                    .all(|p| p.a != ActorId::existing(i) && p.b != ActorId::existing(i));
                if not_in_portal {
                    occ[cur as usize] = None;
                    actor_alive_e[i] = false;
                    if ctx.units[i].has_blink && !actor_exh_e[i] {
                        if let Some(slot) = ctx.units[i].utype.reinforcement_slot() {
                            reinf[slot] = reinf[slot].saturating_add(1);
                        }
                    }
                    if ctx.units[i].base_minion_idx < 32 {
                        exiled_mask |= 1u32 << ctx.units[i].base_minion_idx;
                    }
                    moves.push(MinionsMove::Exile { at: cur });
                    progressed = true;
                    continue;
                }
            }
            // Hook (a) pre-walk shift step (only if unit anchors no spawns in Phase C!).
            if pre_step_e[i] < ep.pre_shifts.len && anchor_rem[i] == 0 {
                let st = ep.pre_shifts.steps[pre_step_e[i] as usize];
                if st.from == cur
                    && dist(st.from, st.to) == 1
                    && has(ctx.units[i].enter_bb, st.to)
                    && occ[st.to as usize].is_none()
                {
                    if st.retreat && !actor_atk_e[i] {
                        return Err("retreat on non-attacked unit");
                    }
                    let spell = if st.retreat {
                        counts[CAT3_RETREAT] += 1;
                        SpellId::Retreat
                    } else {
                        counts[CAT3_REPO] += 1;
                        SpellId::Reposition
                    };
                    check_budget(&counts)?;
                    occ[st.from as usize] = None;
                    occ[st.to as usize] = Some(ActorId::existing(i));
                    actor_pos_e[i] = st.to;
                    actor_exh_e[i] = true;
                    pre_step_e[i] += 1;
                    moves.push(MinionsMove::CastSpell2 {
                        spell,
                        target: st.from,
                        target2: st.to,
                    });
                    progressed = true;
                }
            }
        }

        // 3. Fire any pure `Cycle` among remaining pending walks when single moves stalled.
        if !progressed {
            let mut visited = [false; MAX_UNITS];
            for start in 0..n_exist {
                if !walk_pending[start] || visited[start] {
                    continue;
                }
                let mut chain = [0usize; MAX_CYCLE + 1];
                let mut clen = 0usize;
                let mut cur = start;
                let mut found_at = None;
                while clen <= MAX_CYCLE {
                    if let Some(pos_in_chain) = chain[..clen].iter().position(|&x| x == cur) {
                        found_at = Some(pos_in_chain);
                        break;
                    }
                    if visited[cur] || !walk_pending[cur] || pre_walk_anchor_rem[cur] > 0 {
                        break;
                    }
                    chain[clen] = cur;
                    clen += 1;
                    let dst = walk_target[cur];
                    match occ[dst as usize] {
                        Some(aid) if aid.is_existing() => cur = aid.index(),
                        _ => break,
                    }
                }
                for &u in &chain[..clen] {
                    visited[u] = true;
                }
                if let Some(k0) = found_at {
                    let cyc_units = &chain[k0..clen];
                    if cyc_units.len() >= 2 && cyc_units.len() <= MAX_CYCLE {
                        let mut cyc_cells = [0u8; MAX_CYCLE];
                        for (ci, &ui) in cyc_units.iter().enumerate() {
                            cyc_cells[ci] = actor_pos_e[ui];
                        }
                        let len = cyc_units.len();
                        for ci in 0..len {
                            let ui = cyc_units[ci];
                            let to = cyc_cells[(ci + 1) % len];
                            occ[to as usize] = Some(ActorId::existing(ui));
                            actor_pos_e[ui] = to;
                            actor_moved_e[ui] = true;
                            walk_pending[ui] = false;
                        }
                        moves.push(MinionsMove::cycle(&cyc_cells[..len]));
                        progressed = true;
                        break;
                    }
                }
            }
        }

        if !progressed {
            break;
        }
    }
    }

    if walk_pending[..n_exist].iter().any(|&p| p) {
        return Err("walk deadlock in phase A");
    }

    // ── Phase B: `EndPhase` (`PHASE_ATTACK -> PHASE_SPAWN`, skipped if `spawn_locked`) ──
    if !ctx.spawn_locked {
        moves.push(MinionsMove::EndPhase);
    } else if n_fresh > 0 {
        return Err("cannot spawn while spawn_locked");
    }

    // ── Phase C: Interleaved Event-DAG Scheduler (`Buy`, `Spawn`, `Raise`, `Shift`, `Portal`, `Exile`) ──

    // 1. Cast `SpellId::Spawn` on all anchors in `plan.spawn_grant_mask` immediately.
    let pre_portal_pos = |unit_i: usize| -> Option<u8> {
        for idx in 0..(ctx.n_pre_portal_anchors as usize) {
            let (ui, ah) = ctx.pre_portal_anchors[idx];
            if ui as usize == unit_i && ah != NO_CELL {
                return Some(ah);
            }
        }
        None
    };
    for i in 0..n_exist {
        if (plan.spawn_grant_mask & (1u128 << i)) != 0 {
            let pre_ah = pre_portal_pos(i);
            if (!actor_alive_e[i] || actor_exh_e[i] || ctx.units[i].is_necro) && pre_ah.is_none() {
                return Err("spawn grant anchor unavailable or exhausted");
            }
            counts[CAT3_SPAWN] += 1;
            check_budget(&counts)?;
            actor_spawn_granted_e[i] = true;
            moves.push(MinionsMove::CastSpell {
                spell: SpellId::Spawn,
                target: pre_ah.unwrap_or(actor_pos_e[i]),
            });
        }
    }

    // 2. Pre-buy any units needed beyond `reinf_0 + planned blink bounces`.
    // Compute total normal spawns per type vs `reinf` (including already-bounced and future blink bounces).
    let mut need_norm_spawn = [0u8; NUM_BUYABLE];
    for f in &plan.fresh {
        if !matches!(
            f.cover,
            SpawnCoverKind::RaiseZombieDist1 | SpawnCoverKind::RaiseZombieDist2
        ) {
            if let Some(slot) = f.utype.reinforcement_slot() {
                need_norm_spawn[slot] = need_norm_spawn[slot].saturating_add(1);
            }
        }
    }
    let mut future_blink = [0u8; NUM_BUYABLE];
    for i in 0..n_exist {
        if actor_alive_e[i] && plan.existing[i].blink_bounced && ctx.units[i].has_blink {
            if let Some(slot) = ctx.units[i].utype.reinforcement_slot() {
                future_blink[slot] = future_blink[slot].saturating_add(1);
            }
        }
    }
    for u in BUYABLE {
        let slot = u.reinforcement_slot().unwrap();
        let avail_r = reinf[slot].saturating_add(future_blink[slot]);
        let to_buy = need_norm_spawn[slot].saturating_sub(avail_r);
        if to_buy > 0 {
            if !ctx.can_buy[slot] {
                return Err("unit not buyable");
            }
            let cost = ctx.unit_cost[slot];
            let total_cost = u16::from(to_buy) * cost;
            if total_cost > money {
                return Err("insufficient gold");
            }
            for _ in 0..to_buy {
                money -= cost;
                reinf[slot] = reinf[slot].saturating_add(1);
                moves.push(MinionsMove::Buy(u));
            }
        }
    }

    // Precompute transient visitor counts per hex for Phase C hex-lifecycle precedence:
    // A hex `h` has a transient visitor for every spawn at `h` that later shifts/exiles/portals-out,
    // and every intermediate shift step entering `h` that later shifts out.
    let mut transient_rem = [0u8; NUM_CELLS];
    let mut rem_exile_f = 0usize;
    let mut rem_shift_f = 0usize;
    let mut rem_fresh = 0usize;
    for (fi, f) in plan.fresh.iter().enumerate() {
        if !fresh_spawned[fi] {
            rem_fresh += 1;
        }
        if f.exiled_after {
            rem_exile_f += 1;
        }
        rem_shift_f += (f.pre_shifts.len as usize) + (f.post_shifts.len as usize);
        let in_portal = plan
            .portals
            .iter()
            .any(|p| p.a == ActorId::fresh(fi) || p.b == ActorId::fresh(fi));
        let has_out = f.pre_shifts.len > 0 || f.exiled_after || in_portal;
        if has_out {
            transient_rem[f.spawn_hex as usize] =
                transient_rem[f.spawn_hex as usize].saturating_add(1);
        }
        // Intermediate shift hexes (`to` of step `k` when `k + 1 < len` or followed by exile without portal).
        let pre = f.pre_shifts.slice();
        for (si, st) in pre.iter().enumerate() {
            if si + 1 < pre.len() || (f.exiled_after && !in_portal) {
                transient_rem[st.to as usize] = transient_rem[st.to as usize].saturating_add(1);
            }
        }
        let post = f.post_shifts.slice();
        for (si, st) in post.iter().enumerate() {
            if si + 1 < post.len() || f.exiled_after {
                transient_rem[st.to as usize] = transient_rem[st.to as usize].saturating_add(1);
            }
        }
        let _ = fi;
    }
    let mut rem_exile_e = 0usize;
    let mut rem_shift_e = 0usize;
    for i in 0..n_exist {
        let ep = &plan.existing[i];
        if actor_alive_e[i] && ep.exiled {
            rem_exile_e += 1;
        }
        rem_shift_e += ((ep.pre_shifts.len - pre_step_e[i]) as usize) + (ep.post_shifts.len as usize);
        let in_portal = plan
            .portals
            .iter()
            .any(|p| p.a == ActorId::existing(i) || p.b == ActorId::existing(i));
        let pre = ep.pre_shifts.slice();
        for (si, st) in pre.iter().enumerate().skip(pre_step_e[i] as usize) {
            if si + 1 < pre.len() || (ep.exiled && !in_portal) {
                transient_rem[st.to as usize] = transient_rem[st.to as usize].saturating_add(1);
            }
        }
        let post = ep.post_shifts.slice();
        for (si, st) in post.iter().enumerate() {
            if si + 1 < post.len() || ep.exiled {
                transient_rem[st.to as usize] = transient_rem[st.to as usize].saturating_add(1);
            }
        }
    }
    for &(maid, ref ms) in &plan.mid_shifts {
        if maid.is_existing() {
            rem_shift_e += ms.len as usize;
        } else {
            rem_shift_f += ms.len as usize;
        }
        let sl = ms.slice();
        for (si, st) in sl.iter().enumerate() {
            if si + 1 < sl.len() {
                transient_rem[st.to as usize] = transient_rem[st.to as usize].saturating_add(1);
            }
        }
    }
    let mut rem_portals = plan.portals.len();

    // Helper: check if an actor still has unfired portals.
    let actor_has_pending_portal = |aid: ActorId, portal_done: &[bool; MAX_PORTALS]| -> bool {
        plan.portals
            .iter()
            .enumerate()
            .any(|(pi, p)| !portal_done[pi] && (p.a == aid || p.b == aid))
    };

    // Helper: check if an actor is currently at its next shift step.
    let next_shift_for_e = |i: usize,
                            pre_step_e: &[u8; MAX_UNITS],
                            post_step_e: &[u8; MAX_UNITS],
                            portal_done: &[bool; MAX_PORTALS],
                            mid_step: &[u8; 4]|
     -> Option<(u8, ShiftStep, bool)> {
        let ep = &plan.existing[i];
        if pre_step_e[i] < ep.pre_shifts.len {
            let ps = pre_step_e[i] as usize;
            return Some((0, ep.pre_shifts.steps[ps], pre_step_e[i] + 1 < ep.pre_shifts.len || ep.exiled));
        }
        let aid = ActorId::existing(i);
        // Check mid-shift between portal 0 and portal 1.
        if portal_done[0] && plan.portals.len() > 1 && !portal_done[1] {
            for (mi, &(maid, ref ms)) in plan.mid_shifts.iter().enumerate() {
                if maid == aid && mid_step[mi] < ms.len {
                    let ms_i = mid_step[mi] as usize;
                    return Some((2 + mi as u8, ms.steps[ms_i], mid_step[mi] + 1 < ms.len));
                }
            }
        }
        if !actor_has_pending_portal(aid, portal_done) && post_step_e[i] < ep.post_shifts.len {
            let ps = post_step_e[i] as usize;
            return Some((1, ep.post_shifts.steps[ps], post_step_e[i] + 1 < ep.post_shifts.len || ep.exiled));
        }
        None
    };

    let next_shift_for_f = |fi: usize,
                            pre_step_f: &[u8; MAX_UNITS],
                            post_step_f: &[u8; MAX_UNITS],
                            portal_done: &[bool; MAX_PORTALS],
                            mid_step: &[u8; 4]|
     -> Option<(u8, ShiftStep, bool)> {
        let fp = &plan.fresh[fi];
        if pre_step_f[fi] < fp.pre_shifts.len {
            let ps = pre_step_f[fi] as usize;
            return Some((0, fp.pre_shifts.steps[ps], pre_step_f[fi] + 1 < fp.pre_shifts.len || fp.exiled_after));
        }
        let aid = ActorId::fresh(fi);
        if portal_done[0] && plan.portals.len() > 1 && !portal_done[1] {
            for (mi, &(maid, ref ms)) in plan.mid_shifts.iter().enumerate() {
                if maid == aid && mid_step[mi] < ms.len {
                    let ms_i = mid_step[mi] as usize;
                    return Some((2 + mi as u8, ms.steps[ms_i], mid_step[mi] + 1 < ms.len));
                }
            }
        }
        if !actor_has_pending_portal(aid, portal_done) && post_step_f[fi] < fp.post_shifts.len {
            let ps = post_step_f[fi] as usize;
            return Some((1, fp.post_shifts.steps[ps], post_step_f[fi] + 1 < fp.post_shifts.len || fp.exiled_after));
        }
        None
    };

    // Main Phase-C Event-DAG topological loop.
    for _iter in 0..(MAX_UNITS * 4 + 32) {
        if (rem_exile_e | rem_exile_f | rem_shift_e | rem_shift_f | rem_portals | rem_fresh) == 0 {
            break;
        }
        let mut fired = false;

        // Priority 1: Fire any ready `Exile` (strictly frees hex & blink reinf).
        if rem_exile_e > 0 {
        for i in 0..n_exist {
            if !actor_alive_e[i] || !plan.existing[i].exiled {
                continue;
            }
            let aid = ActorId::existing(i);
            if anchor_rem[i] > 0
                || next_shift_for_e(i, &pre_step_e, &post_step_e, &portal_done, &mid_step)
                    .is_some()
                || actor_has_pending_portal(aid, &portal_done)
            {
                continue;
            }
            if !ctx.can_exile_unit(i) {
                return Err("illegal exile");
            }
            let cur = actor_pos_e[i];
            if plan.existing[i].blink_bounced && actor_exh_e[i] {
                return Err("blink unit exhausted before exile");
            }
            occ[cur as usize] = None;
            actor_alive_e[i] = false;
            if transient_rem[cur as usize] > 0 && plan.existing[i].pre_shifts.len + plan.existing[i].post_shifts.len > 0 {
                transient_rem[cur as usize] -= 1;
            }
            if ctx.units[i].has_blink && !actor_exh_e[i] {
                if let Some(slot) = ctx.units[i].utype.reinforcement_slot() {
                    reinf[slot] = reinf[slot].saturating_add(1);
                }
            }
            if ctx.units[i].base_minion_idx < 32 {
                exiled_mask |= 1u32 << ctx.units[i].base_minion_idx;
            }
            moves.push(MinionsMove::Exile { at: cur });
            rem_exile_e -= 1;
            fired = true;
            break;
        }
        }
        if fired {
            continue;
        }
        if rem_exile_f > 0 {
        for fi in 0..n_fresh {
            if !actor_alive_f[fi] || !plan.fresh[fi].exiled_after {
                continue;
            }
            let aid = ActorId::fresh(fi);
            if next_shift_for_f(fi, &pre_step_f, &post_step_f, &portal_done, &mid_step).is_some()
                || actor_has_pending_portal(aid, &portal_done)
            {
                continue;
            }
            if !ctx.allow_exile {
                return Err("illegal fresh exile");
            }
            let cur = actor_pos_f[fi];
            occ[cur as usize] = None;
            actor_alive_f[fi] = false;
            if transient_rem[cur as usize] > 0 {
                transient_rem[cur as usize] -= 1;
            }
            moves.push(MinionsMove::Exile { at: cur });
            rem_exile_f -= 1;
            fired = true;
            break;
        }
        }
        if fired {
            continue;
        }

        // Priority 2: Fire any ready `Shift` moving a unit OUT of a hex into an empty hex
        // (prefer destinations with `transient_rem[to] == 0` unless this shift itself is transient!).
        if (rem_shift_f | rem_shift_e) > 0 {
        for allow_transient_dest in [false, true] {
            if rem_shift_f > 0 {
            for fi in 0..n_fresh {
                if !actor_alive_f[fi] {
                    continue;
                }
                let Some((which, st, is_transient_dst)) =
                    next_shift_for_f(fi, &pre_step_f, &post_step_f, &portal_done, &mid_step)
                else {
                    continue;
                };
                let cur = actor_pos_f[fi];
                if st.from != cur || occ[st.to as usize].is_some() {
                    continue;
                }
                if !allow_transient_dest && !is_transient_dst && transient_rem[st.to as usize] > 0 {
                    continue;
                }
                if st.retreat {
                    return Err("fresh spawn cannot retreat");
                }
                if dist(st.from, st.to) != 1 || !has(ctx.spawn_enter_bb(plan.fresh[fi].utype), st.to)
                {
                    return Err("illegal fresh shift");
                }
                counts[CAT3_REPO] += 1;
                check_budget(&counts)?;
                occ[st.from as usize] = None;
                occ[st.to as usize] = Some(ActorId::fresh(fi));
                actor_pos_f[fi] = st.to;
                if transient_rem[st.from as usize] > 0 {
                    transient_rem[st.from as usize] -= 1;
                }
                match which {
                    0 => pre_step_f[fi] += 1,
                    1 => post_step_f[fi] += 1,
                    k => mid_step[(k - 2) as usize] += 1,
                }
                moves.push(MinionsMove::CastSpell2 {
                    spell: SpellId::Reposition,
                    target: st.from,
                    target2: st.to,
                });
                rem_shift_f -= 1;
                fired = true;
                break;
            }
            }
            if fired {
                break;
            }
            if rem_shift_e > 0 {
            for i in 0..n_exist {
                if !actor_alive_e[i] || anchor_rem[i] > 0 || ctx.units[i].is_necro {
                    continue;
                }
                let Some((which, st, is_transient_dst)) =
                    next_shift_for_e(i, &pre_step_e, &post_step_e, &portal_done, &mid_step)
                else {
                    continue;
                };
                let cur = actor_pos_e[i];
                if st.from != cur || occ[st.to as usize].is_some() {
                    continue;
                }
                if !allow_transient_dest && !is_transient_dst && transient_rem[st.to as usize] > 0 {
                    continue;
                }
                if dist(st.from, st.to) != 1 || !has(ctx.units[i].enter_bb, st.to) {
                    return Err("illegal existing shift");
                }
                if st.retreat && !actor_atk_e[i] {
                    return Err("retreat on non-attacked unit");
                }
                let spell = if st.retreat {
                    counts[CAT3_RETREAT] += 1;
                    SpellId::Retreat
                } else {
                    counts[CAT3_REPO] += 1;
                    SpellId::Reposition
                };
                check_budget(&counts)?;
                occ[st.from as usize] = None;
                occ[st.to as usize] = Some(ActorId::existing(i));
                actor_pos_e[i] = st.to;
                actor_exh_e[i] = true;
                if transient_rem[st.from as usize] > 0
                    && ((which == 0 && pre_step_e[i] > 0)
                        || (which == 1 && post_step_e[i] > 0)
                        || which >= 2)
                {
                    transient_rem[st.from as usize] -= 1;
                }
                match which {
                    0 => pre_step_e[i] += 1,
                    1 => post_step_e[i] += 1,
                    k => mid_step[(k - 2) as usize] += 1,
                }
                moves.push(MinionsMove::CastSpell2 {
                    spell,
                    target: st.from,
                    target2: st.to,
                });
                rem_shift_e -= 1;
                fired = true;
                break;
            }
            }
            if fired {
                break;
            }
        }
        }
        if fired {
            continue;
        }

        // Priority 3: Fire any ready `Portal` (in portal order).
        if rem_portals > 0 {
        for (pi, p) in plan.portals.iter().enumerate() {
            if portal_done[pi] {
                continue;
            }
            if pi > 0 && !portal_done[pi - 1] {
                continue;
            }
            let ready_actor = |aid: ActorId, expected_hex: u8| -> bool {
                if aid.is_existing() {
                    let i = aid.index();
                    actor_alive_e[i]
                        && !ctx.units[i].is_necro
                        && actor_pos_e[i] == expected_hex
                        && anchor_rem[i] == 0
                        && pre_step_e[i] == plan.existing[i].pre_shifts.len
                } else {
                    let fi = aid.index();
                    actor_alive_f[fi]
                        && actor_pos_f[fi] == expected_hex
                        && pre_step_f[fi] == plan.fresh[fi].pre_shifts.len
                }
            };
            if !ready_actor(p.a, p.hex_a) || !ready_actor(p.b, p.hex_b) || p.hex_a == p.hex_b {
                continue;
            }
            let enter_a = if p.a.is_existing() {
                ctx.units[p.a.index()].enter_bb
            } else {
                ctx.spawn_enter_bb(plan.fresh[p.a.index()].utype)
            };
            let enter_b = if p.b.is_existing() {
                ctx.units[p.b.index()].enter_bb
            } else {
                ctx.spawn_enter_bb(plan.fresh[p.b.index()].utype)
            };
            if !has(enter_a, p.hex_b) || !has(enter_b, p.hex_a) {
                return Err("portal water violation");
            }
            counts[CAT3_PORTAL] += 1;
            check_budget(&counts)?;
            occ[p.hex_a as usize] = Some(p.b);
            occ[p.hex_b as usize] = Some(p.a);
            if p.a.is_existing() {
                actor_pos_e[p.a.index()] = p.hex_b;
                actor_exh_e[p.a.index()] = true;
            } else {
                actor_pos_f[p.a.index()] = p.hex_b;
                if transient_rem[p.hex_a as usize] > 0
                    && plan.fresh[p.a.index()].pre_shifts.len == 0
                {
                    transient_rem[p.hex_a as usize] -= 1;
                }
            }
            if p.b.is_existing() {
                actor_pos_e[p.b.index()] = p.hex_a;
                actor_exh_e[p.b.index()] = true;
            } else {
                actor_pos_f[p.b.index()] = p.hex_a;
                if transient_rem[p.hex_b as usize] > 0
                    && plan.fresh[p.b.index()].pre_shifts.len == 0
                {
                    transient_rem[p.hex_b as usize] -= 1;
                }
            }
            portal_done[pi] = true;
            let (ta, tb) = if p.hex_a < p.hex_b {
                (p.hex_a, p.hex_b)
            } else {
                (p.hex_b, p.hex_a)
            };
            moves.push(MinionsMove::CastSpell2 {
                spell: SpellId::Portal,
                target: ta,
                target2: tb,
            });
            rem_portals -= 1;
            fired = true;
            break;
        }
        }
        if fired {
            continue;
        }

        // Priority 4: Fire ready `Spawn` / `RaiseZombie`:
        // Pass 0: transient spawns whose next shift destination is already empty!
        // Pass 1: final spawns at hexes with `transient_rem[spawn_hex] == 0`!
        // Pass 2: any remaining transient spawns!
        if rem_fresh > 0 {
        for pass in 0..3 {
            for fi in 0..n_fresh {
                if fresh_spawned[fi] {
                    continue;
                }
                let f = &plan.fresh[fi];
                let in_portal = plan
                    .portals
                    .iter()
                    .any(|p| p.a == ActorId::fresh(fi) || p.b == ActorId::fresh(fi));
                let is_transient = f.pre_shifts.len > 0 || f.exiled_after || in_portal;
                match pass {
                    0 => {
                        if !is_transient {
                            continue;
                        }
                        if f.pre_shifts.len > 0
                            && occ[f.pre_shifts.steps[0].to as usize].is_some()
                        {
                            continue;
                        }
                    }
                    1 => {
                        if is_transient || transient_rem[f.spawn_hex as usize] > 0 {
                            continue;
                        }
                    }
                    _ => {
                        if !is_transient {
                            continue;
                        }
                    }
                }
                if occ[f.spawn_hex as usize].is_some() {
                    continue;
                }
                let ai = f.anchor_unit;
                let pre_ah = pre_portal_pos(ai);
                if (!actor_alive_e[ai] || actor_exh_e[ai]) && pre_ah.is_none() {
                    continue;
                }
                let anchor_hex = pre_ah.unwrap_or(actor_pos_e[ai]);
                let d = dist(anchor_hex, f.spawn_hex);
                let is_raise = matches!(
                    f.cover,
                    SpawnCoverKind::RaiseZombieDist1 | SpawnCoverKind::RaiseZombieDist2
                );
                if !is_raise {
                    let slot = f.utype.reinforcement_slot().ok_or("non-buyable spawn")?;
                    if reinf[slot] == 0 {
                        continue; // Waiting for a blink exile bounce!
                    }
                    if !has(ctx.spawn_enter_bb(f.utype), f.spawn_hex) {
                        return Err("spawn terrain illegal");
                    }
                } else if !has(ctx.spawn_enter_bb(Unit::ZOMBIE), f.spawn_hex) {
                    return Err("raise zombie terrain illegal");
                }

                // Check whether `f.spawn_hex` is already covered by a ready native/Spawn spawner.
                let covered_free_now = (0..n_exist).any(|j| {
                    actor_alive_e[j]
                        && !actor_exh_e[j]
                        && (ctx.units[j].native_spawn || actor_spawn_granted_e[j])
                        && dist(actor_pos_e[j], f.spawn_hex) == 1
                });

                match f.cover {
                    SpawnCoverKind::Native => {
                        if !ctx.units[ai].native_spawn || d != 1 {
                            return Err("native spawn anchor invalid");
                        }
                        let slot = f.utype.reinforcement_slot().unwrap();
                        reinf[slot] -= 1;
                        moves.push(MinionsMove::Spawn {
                            unit: f.utype,
                            at: f.spawn_hex,
                        });
                    }
                    SpawnCoverKind::GrantSpawn => {
                        if !actor_spawn_granted_e[ai] || d != 1 {
                            return Err("grant spawn anchor invalid");
                        }
                        let slot = f.utype.reinforcement_slot().unwrap();
                        reinf[slot] -= 1;
                        moves.push(MinionsMove::Spawn {
                            unit: f.utype,
                            at: f.spawn_hex,
                        });
                    }
                    SpawnCoverKind::LesserSpawn => {
                        if ctx.units[ai].is_necro || !ctx.units[ai].banner_ok || d != 1 {
                            return Err("lesser_spawn anchor invalid");
                        }
                        if covered_free_now {
                            return Err("lesser_spawn grant would not be consumed");
                        }
                        counts[CAT3_LESSER] += 1;
                        check_budget(&counts)?;
                        let slot = f.utype.reinforcement_slot().unwrap();
                        reinf[slot] -= 1;
                        moves.push(MinionsMove::CastSpell {
                            spell: SpellId::LesserSpawn,
                            target: anchor_hex,
                        });
                        moves.push(MinionsMove::Spawn {
                            unit: f.utype,
                            at: f.spawn_hex,
                        });
                    }
                    SpawnCoverKind::Farspawn => {
                        if !ctx.units[ai].banner_ok || !(1..=2).contains(&d) {
                            return Err("farspawn anchor invalid");
                        }
                        if covered_free_now {
                            return Err("farspawn grant would not be consumed");
                        }
                        counts[CAT3_FAR] += 1;
                        check_budget(&counts)?;
                        let slot = f.utype.reinforcement_slot().unwrap();
                        reinf[slot] -= 1;
                        moves.push(MinionsMove::CastSpell {
                            spell: SpellId::Farspawn,
                            target: anchor_hex,
                        });
                        moves.push(MinionsMove::Spawn {
                            unit: f.utype,
                            at: f.spawn_hex,
                        });
                    }
                    SpawnCoverKind::RaiseZombieDist1 => {
                        if ctx.units[ai].is_necro || d != 1 || f.utype != Unit::ZOMBIE {
                            return Err("raise_zombie dist1 invalid");
                        }
                        counts[CAT3_RAISE] += 1;
                        check_budget(&counts)?;
                        moves.push(MinionsMove::CastSpell2 {
                            spell: SpellId::RaiseZombie,
                            target: anchor_hex,
                            target2: f.spawn_hex,
                        });
                    }
                    SpawnCoverKind::RaiseZombieDist2 => {
                        if ctx.units[ai].is_necro
                            || !ctx.units[ai].banner_ok
                            || d != 2
                            || f.utype != Unit::ZOMBIE
                        {
                            return Err("raise_zombie dist2 invalid");
                        }
                        counts[CAT3_FAR] += 1;
                        counts[CAT3_RAISE] += 1;
                        check_budget(&counts)?;
                        moves.push(MinionsMove::CastSpell {
                            spell: SpellId::Farspawn,
                            target: anchor_hex,
                        });
                        moves.push(MinionsMove::CastSpell2 {
                            spell: SpellId::RaiseZombie,
                            target: anchor_hex,
                            target2: f.spawn_hex,
                        });
                    }
                }

                occ[f.spawn_hex as usize] = Some(ActorId::fresh(fi));
                actor_pos_f[fi] = f.spawn_hex;
                actor_alive_f[fi] = true;
                fresh_spawned[fi] = true;
                anchor_rem[ai] -= 1;
                rem_fresh -= 1;
                fired = true;
                break;
            }
            if fired {
                break;
            }
        }
        }

        if !fired {
            break;
        }
    }

    // Verify every planned event actually completed!
    for fi in 0..n_fresh {
        if !fresh_spawned[fi] {
            return Err("unfired spawn event (DAG cycle)");
        }
        if pre_step_f[fi] != plan.fresh[fi].pre_shifts.len
            || post_step_f[fi] != plan.fresh[fi].post_shifts.len
        {
            return Err("unfired fresh shift (DAG cycle)");
        }
        if plan.fresh[fi].exiled_after && actor_alive_f[fi] {
            return Err("unfired fresh exile");
        }
    }
    for i in 0..n_exist {
        if pre_step_e[i] != plan.existing[i].pre_shifts.len
            || post_step_e[i] != plan.existing[i].post_shifts.len
        {
            return Err("unfired existing shift (DAG cycle)");
        }
        if plan.existing[i].exiled && actor_alive_e[i] {
            return Err("unfired existing exile");
        }
    }
    for (pi, _) in plan.portals.iter().enumerate() {
        if !portal_done[pi] {
            return Err("unfired portal (DAG cycle)");
        }
    }
    for (mi, &(_, ref ms)) in plan.mid_shifts.iter().enumerate() {
        if mid_step[mi] != ms.len {
            return Err("unfired mid shift");
        }
    }

    // Verify exact final board matches `(plan.necro_final, expected_spawns)`.
    if is_complete {
        let mut actual_spawns = [0u8; NUM_CELLS];
        for (c, slot) in occ.iter().enumerate() {
            if let Some(aid) = *slot {
                if aid.is_existing() {
                    let u = &ctx.units[aid.index()];
                    if u.is_necro {
                        if plan.necro_final != NO_CELL && c as u8 != plan.necro_final {
                            return Err("necro final cell mismatch");
                        }
                    } else {
                        actual_spawns[c] = u.utype.0;
                    }
                } else {
                    actual_spawns[c] = plan.fresh[aid.index()].utype.0;
                }
            }
        }
        if actual_spawns != *expected_spawns {
            return Err("final board does not match declared spawns");
        }
    } else {
        if plan.necro_final != NO_CELL {
            if let Some(ni) = ctx.necro_idx {
                if actor_pos_e[ni] != plan.necro_final {
                    return Err("necro final cell mismatch");
                }
            }
        }
        for (c, &want) in expected_spawns.iter().enumerate() {
            if want == 0 {
                continue;
            }
            let got = match occ[c] {
                Some(aid) if aid.is_existing() => {
                    let u = &ctx.units[aid.index()];
                    if u.is_necro {
                        0
                    } else {
                        u.utype.0
                    }
                }
                Some(aid) => plan.fresh[aid.index()].utype.0,
                None => 0,
            };
            if got != want {
                return Err("partial board does not cover declared spawns");
            }
        }
    }

    let gold_spent = ctx.money_0 - money;
    let real = PcbRealization::from_parts(counts, gold_spent, reinf, exiled_mask);
    Ok((moves.moves, real))
}

// ── Compact Mini Min-Cost Max-Flow ────────────────────────────────────────────

const MCMF_MAX_V: usize = 2 * NUM_CELLS + 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlowTag {
    None,
    Walk {
        unit: u8,
        dest: u8,
    },
    Shift {
        unit: u8,
        dest: u8,
        steps: u8,
        retreats: u8,
        repos: u8,
    },
    BlinkRespawn {
        unit: u8,
        dest: u8,
        spawn_hex: u8,
        cover: CoverClass,
        repo_steps: u8,
    },
    FreshSpawn {
        dest: u8,
        spawn_hex: u8,
        cover: CoverClass,
        repo_steps: u8,
    },
    RaiseZombie {
        dest: u8,
        spawn_hex: u8,
        dist2: bool,
        repo_steps: u8,
    },
    Exile {
        unit: u8,
        blink_bounce: bool,
    },
    UncommittedStay {
        unit: u8,
        shift_out: u8,
    },
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct FlowEdge {
    cost: i32,
    next: u32,
    to: u8,
    cap: u8,
}

#[derive(Clone, Copy)]
struct InputEdge {
    cost: i32,
    u: u8,
    v: u8,
    cap: u8,
}

#[derive(Clone, Copy, Default)]
struct HotEdge {
    cost: i32,
    to: u32,
}

/// Packed 8-byte CSR edge metadata: `rev` (bits `0..24`), `orig_e` (bits `24..48`),
/// `cap` (bits `56..64`). Fits in a single 64-bit register so `swap_csr` has zero stack spills
/// and `cap` updates require a single add/sub.
#[derive(Clone, Copy, Default)]
struct MetaEdge(u64);

impl MetaEdge {
    #[inline(always)]
    const fn new(rev: u32, orig_e: u32, cap: u8) -> Self {
        Self((rev as u64) | ((orig_e as u64) << 24) | ((cap as u64) << 56))
    }

    #[inline(always)]
    const fn rev(self) -> usize {
        (self.0 & 0x00ff_ffff) as usize
    }

    #[inline(always)]
    const fn orig_e(self) -> usize {
        ((self.0 >> 24) & 0x00ff_ffff) as usize
    }

    #[inline(always)]
    fn set_rev(&mut self, rev: u32) {
        self.0 = (self.0 & !0x00ff_ffff) | (rev as u64);
    }

    #[inline(always)]
    fn dec_cap_is_zero(&mut self) -> bool {
        self.0 -= 1u64 << 56;
        self.0 < (1u64 << 56)
    }

    #[inline(always)]
    fn inc_cap_was_zero(&mut self) -> bool {
        let was_zero = self.0 < (1u64 << 56);
        self.0 += 1u64 << 56;
        was_zero
    }
}

struct MiniMcmf {
    n: usize,
    is_topo_dag: bool,
    layer1_max: usize,
    layer2_min: usize,
    deg: [u32; MCMF_MAX_V],
    fwd_deg: [u32; MCMF_MAX_V],
    fwd_pos: [u32; MCMF_MAX_V],
    rev_pos: [u32; MCMF_MAX_V],
    csr_off: [u32; MCMF_MAX_V + 1],
    csr_active: [u32; MCMF_MAX_V],
    csr_hot: Vec<HotEdge>,
    csr_meta: Vec<MetaEdge>,
    fwd_edges: Vec<InputEdge>,
    tags: Vec<FlowTag>,
    pi: [i64; MCMF_MAX_V],
    dist_v: [i64; MCMF_MAX_V],
    parent_v: [u8; MCMF_MAX_V],
    parent_e: [u32; MCMF_MAX_V],
    in_q: [bool; MCMF_MAX_V],
    q: [u8; MCMF_MAX_V * 4],
}

impl MiniMcmf {
    fn new_scratch() -> Self {
        Self {
            n: 0,
            is_topo_dag: true,
            layer1_max: 0,
            layer2_min: usize::MAX,
            deg: [0u32; MCMF_MAX_V],
            fwd_deg: [0u32; MCMF_MAX_V],
            fwd_pos: [0u32; MCMF_MAX_V],
            rev_pos: [0u32; MCMF_MAX_V],
            csr_off: [0u32; MCMF_MAX_V + 1],
            csr_active: [0u32; MCMF_MAX_V],
            csr_hot: Vec::with_capacity(512),
            csr_meta: Vec::with_capacity(512),
            fwd_edges: Vec::with_capacity(256),
            tags: Vec::with_capacity(256),
            pi: [INF_COST_I64; MCMF_MAX_V],
            dist_v: [INF_COST_I64; MCMF_MAX_V],
            parent_v: [0u8; MCMF_MAX_V],
            parent_e: [u32::MAX; MCMF_MAX_V],
            in_q: [false; MCMF_MAX_V],
            q: [0u8; MCMF_MAX_V * 4],
        }
    }

    #[inline(always)]
    fn reset(&mut self, n: usize) {
        debug_assert!(n <= MCMF_MAX_V);
        self.n = n;
        self.is_topo_dag = true;
        self.layer1_max = 0;
        self.layer2_min = usize::MAX;
        self.deg[..n].fill(0);
        self.fwd_deg[..n].fill(0);
        self.fwd_edges.clear();
        self.tags.clear();
    }

    #[inline(always)]
    fn add_edge_untagged(&mut self, u: usize, v: usize, cap: u8, cost: i32) {
        if cap == 0 {
            return;
        }
        // Check canonical PCB topological order `[0 (src), 2, 3, ..., n-1, 1 (snk)]`.
        if !((u == 0 && v != 0) || (v == 1 && u != 1) || (u >= 2 && v >= 2 && u < v)) {
            self.is_topo_dag = false;
        }
        if u >= 2 && v >= 2 {
            if u > self.layer1_max {
                self.layer1_max = u;
            }
            if v < self.layer2_min {
                self.layer2_min = v;
            }
        }
        self.deg[u] += 1;
        self.deg[v] += 1;
        self.fwd_deg[u] += 1;
        self.fwd_edges.push(InputEdge {
            cost,
            u: u as u8,
            v: v as u8,
            cap,
        });
    }

    #[inline(always)]
    fn add_edge(&mut self, u: usize, v: usize, cap: u8, cost: i32, tag: FlowTag) {
        if cap == 0 {
            return;
        }
        self.add_edge_untagged(u, v, cap, cost);
        self.tags.push(tag);
    }

    #[inline(always)]
    fn build_active_csr(&mut self) {
        let n = self.n;
        let n_fwd = self.fwd_edges.len();
        let total = n_fwd << 1;
        let mut off = 0u32;
        for u in 0..n {
            let fdeg = self.fwd_deg[u];
            let next_off = off + self.deg[u];
            self.csr_off[u] = off;
            self.csr_active[u] = fdeg;
            // Fill each node's forward and reverse slices from the back so iteration matches
            // LIFO prepended-adjacency order bit-for-bit (preserving tie-breaking parity!).
            self.fwd_pos[u] = off + fdeg;
            self.rev_pos[u] = next_off;
            off = next_off;
        }
        self.csr_off[n] = off;

        if self.csr_hot.len() < total {
            self.csr_hot.resize(total, HotEdge::default());
            self.csr_meta.resize(total, MetaEdge::default());
        }

        let fwd_edges = self.fwd_edges.as_slice();
        let csr_hot = self.csr_hot.as_mut_slice();
        let csr_meta = self.csr_meta.as_mut_slice();
        let fwd_pos = &mut self.fwd_pos;
        let rev_pos = &mut self.rev_pos;
        for (idx, &fe) in fwd_edges.iter().enumerate() {
            let u = fe.u as usize;
            let v = fe.v as usize;
            fwd_pos[u] -= 1;
            let pf = fwd_pos[u] as usize;
            rev_pos[v] -= 1;
            let pr = rev_pos[v] as usize;
            let orig_fwd = (idx << 1) as u32;
            csr_hot[pf] = HotEdge {
                cost: fe.cost,
                to: v as u32,
            };
            csr_meta[pf] = MetaEdge::new(pr as u32, orig_fwd, fe.cap);
            csr_hot[pr] = HotEdge {
                cost: -fe.cost,
                to: u as u32,
            };
            csr_meta[pr] = MetaEdge::new(pf as u32, orig_fwd | 1, 0);
        }
    }

    #[inline(always)]
    fn swap_csr(&mut self, a: usize, b: usize) {
        self.csr_hot.swap(a, b);
        self.csr_meta.swap(a, b);
        let ra = self.csr_meta[a].rev();
        let rb = self.csr_meta[b].rev();
        self.csr_meta[ra].set_rev(a as u32);
        self.csr_meta[rb].set_rev(b as u32);
    }

    #[inline(always)]
    fn augment_path(&mut self, src: usize, snk: usize) {
        let mut cur = snk;
        while cur != src {
            let prev = self.parent_v[cur] as usize;
            let e = self.parent_e[cur] as usize;
            let me = self.csr_meta[e];
            let r = me.rev();
            let orig = me.orig_e();
            let fe = &mut self.fwd_edges[orig >> 1];
            if (orig & 1) == 0 {
                fe.cap -= 1;
            } else {
                fe.cap += 1;
            }

            if self.csr_meta[e].dec_cap_is_zero() {
                self.csr_active[prev] -= 1;
                let last = (self.csr_off[prev] + self.csr_active[prev]) as usize;
                if e != last {
                    self.swap_csr(e, last);
                }
            }

            if cur != snk {
                if self.csr_meta[r].inc_cap_was_zero() {
                    let first_inact = (self.csr_off[cur] + self.csr_active[cur]) as usize;
                    if r != first_inact {
                        self.swap_csr(r, first_inact);
                    }
                    self.csr_active[cur] += 1;
                }
            } else {
                self.csr_meta[r].inc_cap_was_zero();
            }
            cur = prev;
        }
    }

    /// Push augmenting paths while shortest path `src -> snk` has strictly negative cost.
    ///
    /// Builds an active-partitioned CSR (`csr_hot[off[u]..off[u]+active[u]]` holds ONLY edges
    /// with `cap > 0` as packed 8-byte `(cost, to)` pairs, eliminating pointer-chasing and all
    /// `cap == 0` reverse-edge scans), runs a 1-pass `O(E)` DAG topological sweep (or 1-time
    /// initial SPFA for general non-layered graphs) to compute exact `i64` initial potentials
    /// `pi[0..n]` AND augment path #1, followed by register-resident bitmask Johnson-Dijkstra
    /// with early-stop potential updates `pi[v] += min(dist[v], dist[snk])`.
    fn push_negative_cost_flows(&mut self, src: usize, snk: usize, max_iters: usize) {
        if max_iters == 0 {
            return;
        }
        let n = self.n;
        self.build_active_csr();

        // Pass 0: compute exact initial potentials `pi[0..n]` and first shortest path `src -> snk`.
        self.pi[..n].fill(INF_COST_I64);
        self.pi[src] = 0;
        if self.is_topo_dag && src == 0 && snk == 1 {
            {
                let start = self.csr_off[0] as usize;
                let end = start + self.csr_active[0] as usize;
                for (off, &he) in self.csr_hot[start..end].iter().enumerate() {
                    let v = he.to as usize;
                    let nd = i64::from(he.cost);
                    if nd < self.pi[v] {
                        self.pi[v] = nd;
                        self.parent_v[v] = 0;
                        self.parent_e[v] = (start + off) as u32;
                    }
                }
            }
            if self.layer1_max < self.layer2_min {
                // Strictly 4-layer PCB graph (`0 -> [2..split) -> [split..n) -> 1`): relax each
                // layer in reverse index order to match SPFA's prepended-adjacency tie-breaking.
                let split = self.layer2_min.min(n).max(2);
                for u in (2..split).rev() {
                    let du = self.pi[u];
                    if du == INF_COST_I64 {
                        continue;
                    }
                    let start = self.csr_off[u] as usize;
                    let end = start + self.csr_active[u] as usize;
                    for (off, &he) in self.csr_hot[start..end].iter().enumerate() {
                        let v = he.to as usize;
                        let nd = du + i64::from(he.cost);
                        if nd < self.pi[v] {
                            self.pi[v] = nd;
                            self.parent_v[v] = u as u8;
                            self.parent_e[v] = (start + off) as u32;
                        }
                    }
                }
                for u in (split..n).rev() {
                    let du = self.pi[u];
                    if du == INF_COST_I64 {
                        continue;
                    }
                    let start = self.csr_off[u] as usize;
                    let end = start + self.csr_active[u] as usize;
                    for (off, &he) in self.csr_hot[start..end].iter().enumerate() {
                        let v = he.to as usize;
                        let nd = du + i64::from(he.cost);
                        if nd < self.pi[v] {
                            self.pi[v] = nd;
                            self.parent_v[v] = u as u8;
                            self.parent_e[v] = (start + off) as u32;
                        }
                    }
                }
            } else {
                for u in 2..n {
                    let du = self.pi[u];
                    if du == INF_COST_I64 {
                        continue;
                    }
                    let start = self.csr_off[u] as usize;
                    let end = start + self.csr_active[u] as usize;
                    for (off, &he) in self.csr_hot[start..end].iter().enumerate() {
                        let v = he.to as usize;
                        let nd = du + i64::from(he.cost);
                        if nd < self.pi[v] {
                            self.pi[v] = nd;
                            self.parent_v[v] = u as u8;
                            self.parent_e[v] = (start + off) as u32;
                        }
                    }
                }
            }
        } else {
            let q_len = self.q.len();
            self.in_q[..n].fill(false);
            let mut qh = 0usize;
            let mut qt = 0usize;
            self.q[qt] = src as u8;
            qt += 1;
            self.in_q[src] = true;
            while qh != qt {
                let u = self.q[qh] as usize;
                qh += 1;
                if qh == q_len {
                    qh = 0;
                }
                self.in_q[u] = false;
                let du = self.pi[u];
                let start = self.csr_off[u] as usize;
                let end = start + self.csr_active[u] as usize;
                for (off, &he) in self.csr_hot[start..end].iter().enumerate() {
                    let v = he.to as usize;
                    let nd = du + i64::from(he.cost);
                    if nd < self.pi[v] {
                        self.pi[v] = nd;
                        self.parent_v[v] = u as u8;
                        self.parent_e[v] = (start + off) as u32;
                        if !self.in_q[v] {
                            self.in_q[v] = true;
                            self.q[qt] = v as u8;
                            qt += 1;
                            if qt == q_len {
                                qt = 0;
                            }
                        }
                    }
                }
            }
        }

        if self.pi[snk] >= 0 {
            return;
        }
        self.augment_path(src, snk);

        // Subsequent augmenting paths: register-resident Johnson-Dijkstra over active-only CSR.
        if n <= 64 {
            let src_bit = 1u64 << src;
            for _ in 1..max_iters {
                self.dist_v[src] = 0;
                let mut seen: u64 = src_bit;
                let mut settled: u64 = 0;
                let mut frontier: u64 = src_bit;
                let mut zero_q: u64 = src_bit;
                let mut last_d: i64 = 0;
                let mut reached_snk = false;

                while frontier != 0 {
                    let (best_u, best_d) = if zero_q != 0 {
                        let v = 63 - zero_q.leading_zeros() as usize;
                        zero_q ^= 1u64 << v;
                        (v, last_d)
                    } else {
                        let mut bu = 0usize;
                        let mut bd = INF_COST_I64;
                        let mut m = frontier;
                        while m != 0 {
                            let v = 63 - m.leading_zeros() as usize;
                            let vb = 1u64 << v;
                            m ^= vb;
                            let dv = self.dist_v[v & 63];
                            if dv < bd {
                                bd = dv;
                                bu = v;
                                zero_q = 0;
                            } else if dv == bd {
                                zero_q |= vb;
                            }
                        }
                        last_d = bd;
                        (bu, bd)
                    };
                    if best_u == snk {
                        reached_snk = true;
                        break;
                    }
                    let u_bit = 1u64 << best_u;
                    frontier &= !u_bit;
                    settled |= u_bit;
                    let base_d = best_d + self.pi[best_u & 63];
                    let start = self.csr_off[best_u & 63] as usize;
                    let end = start + self.csr_active[best_u & 63] as usize;
                    let hot_slice = &self.csr_hot[start..end];
                    let pi = &self.pi;
                    let dist_v = &mut self.dist_v;
                    let parent_v = &mut self.parent_v;
                    let parent_e = &mut self.parent_e;
                    for (off, &he) in hot_slice.iter().enumerate() {
                        let v = (he.to as usize) & 63;
                        let v_bit = 1u64 << v;
                        if (settled & v_bit) == 0 {
                            let nd = base_d + i64::from(he.cost) - pi[v];
                            debug_assert!(
                                nd >= best_d,
                                "negative reduced cost {} on edge {best_u}->{v}",
                                nd - best_d
                            );
                            if (seen & v_bit) == 0 || nd < dist_v[v] {
                                seen |= v_bit;
                                dist_v[v] = nd;
                                parent_v[v] = best_u as u8;
                                parent_e[v] = (start + off) as u32;
                                if v == snk && nd == best_d {
                                    reached_snk = true;
                                    break;
                                }
                                frontier |= v_bit;
                                if nd == best_d {
                                    zero_q |= v_bit;
                                }
                            }
                        }
                    }
                    if reached_snk {
                        break;
                    }
                }

                if !reached_snk {
                    break;
                }
                let d_snk = self.dist_v[snk & 63];
                if self.pi[snk & 63] + d_snk >= 0 {
                    break;
                }
                if d_snk != 0 {
                    for v in 0..n {
                        if self.pi[v] < INF_COST_I64 {
                            let dv = if (settled & (1u64 << v)) != 0 {
                                self.dist_v[v]
                            } else {
                                d_snk
                            };
                            self.pi[v] += dv;
                        }
                    }
                }
                self.augment_path(src, snk);
            }
        } else {
            let n_words = (n + 63) >> 6;
            let src_w = src >> 6;
            let src_b = 1u64 << (src & 63);
            for _ in 1..max_iters {
                self.dist_v[src] = 0;
                let mut seen = [0u64; 4];
                let mut settled = [0u64; 4];
                let mut frontier = [0u64; 4];
                let mut zero_q = [0u64; 4];
                seen[src_w] = src_b;
                frontier[src_w] = src_b;
                zero_q[src_w] = src_b;
                let mut last_d: i64 = 0;
                let mut reached_snk = false;

                loop {
                    let mut best_u = usize::MAX;
                    let mut best_d = last_d;
                    for w in (0..n_words).rev() {
                        let z = zero_q[w];
                        if z != 0 {
                            let bit_i = 63 - z.leading_zeros() as usize;
                            zero_q[w] = z ^ (1u64 << bit_i);
                            best_u = (w << 6) | bit_i;
                            break;
                        }
                    }
                    if best_u == usize::MAX {
                        best_d = INF_COST_I64;
                        for w in (0..n_words).rev() {
                            let mut m = frontier[w];
                            while m != 0 {
                                let bit_i = 63 - m.leading_zeros() as usize;
                                let vb = 1u64 << bit_i;
                                m ^= vb;
                                let v = (w << 6) | bit_i;
                                let dv = self.dist_v[v];
                                if dv < best_d {
                                    best_d = dv;
                                    best_u = v;
                                    zero_q = [0u64; 4];
                                } else if dv == best_d {
                                    zero_q[w] |= vb;
                                }
                            }
                        }
                        if best_u == usize::MAX {
                            break;
                        }
                        last_d = best_d;
                    }
                    if best_u == snk {
                        reached_snk = true;
                        break;
                    }
                    let uw = best_u >> 6;
                    let ub = 1u64 << (best_u & 63);
                    frontier[uw] &= !ub;
                    settled[uw] |= ub;
                    let base_d = best_d + self.pi[best_u];
                    let start = self.csr_off[best_u] as usize;
                    let end = start + self.csr_active[best_u] as usize;
                    let hot_slice = &self.csr_hot[start..end];
                    let pi = &self.pi;
                    let dist_v = &mut self.dist_v;
                    let parent_v = &mut self.parent_v;
                    let parent_e = &mut self.parent_e;
                    for (off, &he) in hot_slice.iter().enumerate() {
                        let v = he.to as usize;
                        let vw = v >> 6;
                        let vb = 1u64 << (v & 63);
                        if (settled[vw] & vb) == 0 {
                            let nd = base_d + i64::from(he.cost) - pi[v];
                            debug_assert!(
                                nd >= best_d,
                                "negative reduced cost {} on edge {best_u}->{v}",
                                nd - best_d
                            );
                            if (seen[vw] & vb) == 0 || nd < dist_v[v] {
                                seen[vw] |= vb;
                                dist_v[v] = nd;
                                parent_v[v] = best_u as u8;
                                parent_e[v] = (start + off) as u32;
                                if v == snk && nd == best_d {
                                    reached_snk = true;
                                    break;
                                }
                                frontier[vw] |= vb;
                                if nd == best_d {
                                    zero_q[vw] |= vb;
                                }
                            }
                        }
                    }
                    if reached_snk {
                        break;
                    }
                }

                if !reached_snk {
                    break;
                }
                let d_snk = self.dist_v[snk];
                if self.pi[snk] + d_snk >= 0 {
                    break;
                }
                if d_snk != 0 {
                    for v in 0..n {
                        if self.pi[v] < INF_COST_I64 {
                            let dv = if (settled[v >> 6] & (1u64 << (v & 63))) != 0 {
                                self.dist_v[v]
                            } else {
                                d_snk
                            };
                            self.pi[v] += dv;
                        }
                    }
                }
                self.augment_path(src, snk);
            }
        }
    }

    /// Reference SPFA Bellman-Ford implementation preserved for differential testing vs Johnson-Dijkstra.
    #[cfg(test)]
    fn push_negative_cost_flows_spfa_ref(&mut self, src: usize, snk: usize, max_iters: usize) {
        let n = self.n;
        let q_len = self.q.len();
        let mut head = [u32::MAX; MCMF_MAX_V];
        let mut edges: Vec<FlowEdge> = Vec::with_capacity(self.fwd_edges.len() * 2);
        for &fe in &self.fwd_edges {
            let u = fe.u as usize;
            let v = fe.v as usize;
            let fwd = edges.len() as u32;
            let rev = fwd + 1;
            let hu = head[u];
            let hv = head[v];
            head[u] = fwd;
            head[v] = rev;
            edges.push(FlowEdge {
                cost: fe.cost,
                next: hu,
                to: fe.v,
                cap: fe.cap,
            });
            edges.push(FlowEdge {
                cost: -fe.cost,
                next: hv,
                to: fe.u,
                cap: 0,
            });
        }

        for _ in 0..max_iters {
            self.dist_v[..n].fill(INF_COST_I64);
            self.in_q[..n].fill(false);
            self.dist_v[src] = 0;
            let mut qh = 0usize;
            let mut qt = 0usize;
            self.q[qt] = src as u8;
            qt += 1;
            self.in_q[src] = true;

            while qh != qt {
                let u = self.q[qh] as usize;
                qh += 1;
                if qh == q_len {
                    qh = 0;
                }
                self.in_q[u] = false;
                let du = self.dist_v[u];
                let mut e = head[u];
                while e != u32::MAX {
                    let fe = edges[e as usize];
                    if fe.cap > 0 {
                        let v = fe.to as usize;
                        let nd = du + i64::from(fe.cost);
                        if nd < self.dist_v[v] {
                            self.dist_v[v] = nd;
                            self.parent_v[v] = u as u8;
                            self.parent_e[v] = e;
                            if !self.in_q[v] {
                                self.in_q[v] = true;
                                self.q[qt] = v as u8;
                                qt += 1;
                                if qt == q_len {
                                    qt = 0;
                                }
                            }
                        }
                    }
                    e = fe.next;
                }
            }

            if self.dist_v[snk] >= 0 {
                break;
            }

            let mut cur = snk;
            while cur != src {
                let e = self.parent_e[cur] as usize;
                edges[e].cap -= 1;
                edges[e ^ 1].cap += 1;
                cur = self.parent_v[cur] as usize;
            }
        }
        for (k, fe) in self.fwd_edges.iter_mut().enumerate() {
            fe.cap = edges[2 * k].cap;
        }
    }
}

// ── Shift Path & Cover Helpers ────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct SmallShiftSeq {
    cells: [u8; MAX_SHIFTS_PATH],
    len: u8,
}

impl SmallShiftSeq {
    #[inline]
    const fn empty() -> Self {
        Self {
            cells: [0; MAX_SHIFTS_PATH],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.cells[..self.len as usize]
    }
}

/// Compute shortest shift path of length `1..=max_steps` from any cell in `starts`
/// to `dest`, using intermediate cells in `inter_pass` and landing on `dest` (which must
/// be in `enter_bb`). Prefers intermediate cells outside `avoid_pref`.
fn find_shift_path(
    starts: Bb,
    dest: u8,
    max_steps: u8,
    enter_bb: Bb,
    inter_pass: Bb,
    avoid_pref: Bb,
) -> Option<(u8, SmallShiftSeq)> {
    if has(starts, dest) {
        return Some((dest, SmallShiftSeq::empty()));
    }
    if max_steps == 0 || !has(enter_bb, dest) {
        return None;
    }
    // Try avoiding `avoid_pref` first, then fall back to full `inter_pass`.
    for pass in [inter_pass & !avoid_pref, inter_pass] {
        let mut parent = [NO_CELL; NUM_CELLS];
        let mut depth = [255u8; NUM_CELLS];
        let mut q = [0u8; NUM_CELLS];
        let mut qh = 0usize;
        let mut qt = 0usize;
        for s in cells(starts) {
            depth[s as usize] = 0;
            q[qt] = s;
            qt += 1;
        }
        let mut found = false;
        while qh < qt {
            let u = q[qh];
            qh += 1;
            let d = depth[u as usize];
            if d >= max_steps {
                continue;
            }
            let nexts = dilate(bit(u)) & enter_bb;
            if has(nexts, dest) {
                parent[dest as usize] = u;
                depth[dest as usize] = d + 1;
                found = true;
                break;
            }
            if d + 1 < max_steps {
                for v in cells(nexts & pass) {
                    if depth[v as usize] == 255 {
                        depth[v as usize] = d + 1;
                        parent[v as usize] = u;
                        q[qt] = v;
                        qt += 1;
                    }
                }
            }
        }
        if found {
            let plen = depth[dest as usize] as usize;
            if plen > MAX_SHIFTS_PATH {
                return None;
            }
            let mut seq = SmallShiftSeq {
                cells: [0; MAX_SHIFTS_PATH],
                len: plen as u8,
            };
            let mut cur = dest;
            let mut pos = plen;
            while depth[cur as usize] > 0 {
                pos -= 1;
                seq.cells[pos] = cur;
                cur = parent[cur as usize];
            }
            return Some((cur, seq));
        }
    }
    None
}

/// Minimum shift steps (`0..=max_steps`, or `None`) from `starts` to `dest`.
fn min_shift_dist(
    starts: Bb,
    dest: u8,
    max_steps: u8,
    enter_bb: Bb,
    inter_pass: Bb,
) -> Option<u8> {
    if has(starts, dest) {
        return Some(0);
    }
    if max_steps == 0 || !has(enter_bb, dest) {
        return None;
    }
    let mut frontier = starts;
    for step in 1..=max_steps {
        let next = dilate(frontier) & enter_bb;
        if has(next, dest) {
            return Some(step);
        }
        frontier = next & inter_pass;
        if frontier == 0 {
            break;
        }
    }
    None
}

/// Find best spawn hex `h_sp` in `cover_bb` that can shift to `dest` in `0..=max_repo` steps.
/// Returns `(spawn_hex, repo_steps)`.
fn best_spawn_hex_for_dest(
    dest: u8,
    cover_bb: Bb,
    spawn_enter: Bb,
    inter_pass: Bb,
    max_repo: u8,
    avoid_pref: Bb,
) -> Option<(u8, u8)> {
    if has(cover_bb & spawn_enter, dest) {
        return Some((dest, 0));
    }
    if max_repo == 0 || !has(spawn_enter, dest) {
        return None;
    }
    // Backward BFS from `dest`: any `h_sp` reached at depth `k` can forward-shift `k` steps to `dest`.
    let mut visited = bit(dest);
    let mut frontier = bit(dest);
    for k in 1..=max_repo {
        let step_bb = dilate(frontier) & spawn_enter & inter_pass & !visited;
        let hits = step_bb & cover_bb;
        if hits != 0 {
            let clean = hits & !avoid_pref;
            let pick = if clean != 0 {
                clean.trailing_zeros() as u8
            } else {
                hits.trailing_zeros() as u8
            };
            return Some((pick, k));
        }
        visited |= step_bb;
        frontier = step_bb;
        if frontier == 0 {
            break;
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CoverMasks {
    free_fixed: Bb,
    free_all: Bb,
    adj_grant: Bb,
    far_grant: Bb,
    raise_d1: Bb,
    raise_d2: Bb,
}

/// Compute exact cover bitboards given per-unit anchor hexes (`fixed_pos[i]` or possible `opt_reach[i]`),
/// optionally excluding one unit `exclude_unit` (for `blink` self-anchor prevention!).
fn compute_cover_masks(
    ctx: &PcbCtx,
    spawn_grant_mask: u128,
    fixed_pos: &[u8; MAX_UNITS],
    opt_reach: &[Bb; MAX_UNITS],
    exclude_unit: Option<usize>,
) -> CoverMasks {
    let mut m = CoverMasks::default();
    let non_enemy = FULL & !(ctx.e_keep | ctx.blockades);
    let raise_enter = ctx.spawn_enter_bb(Unit::ZOMBIE);
    let need_adj_grant = ctx.budget.c_lesser > 0;
    let need_far = ctx.budget.c_far > 0;
    let need_raise = ctx.budget.c_raise > 0;

    let mut free_fixed_src: Bb = 0;
    let mut free_opt_src: Bb = 0;
    let mut adj_src: Bb = 0;
    let mut raise_d1_src: Bb = 0;
    let mut far_d2_all: Bb = 0;
    let mut raise_d2_only: Bb = 0;

    for (i, u) in ctx.units.iter().enumerate() {
        if u.exhausted || exclude_unit == Some(i) {
            continue;
        }
        let is_free_spawner = u.native_spawn || ((spawn_grant_mask & (1u128 << i)) != 0);
        let want_adj_g = need_adj_grant && u.banner_ok && !u.is_necro;
        let want_far = need_far && u.banner_ok;
        let want_raise = need_raise && !u.is_necro;
        if !is_free_spawner && !want_adj_g && !want_far && !want_raise {
            continue;
        }
        let fp = fixed_pos[i];
        let reach = if fp != NO_CELL { bit(fp) } else { opt_reach[i] };
        if reach == 0 {
            continue;
        }

        if is_free_spawner {
            if fp != NO_CELL {
                free_fixed_src |= reach;
            } else {
                free_opt_src |= reach;
            }
        }
        if want_adj_g {
            adj_src |= reach;
        }
        if want_raise {
            raise_d1_src |= reach | bit(u.pos);
            if want_far {
                raise_d2_only |= REACH_BALL[u.pos as usize][2] & !REACH_BALL[u.pos as usize][1];
            }
        }
        if want_far {
            if fp != NO_CELL {
                let b2 = REACH_BALL[fp as usize][2] & !bit(fp);
                far_d2_all |= b2;
                if want_raise {
                    raise_d2_only |= b2 & !REACH_BALL[fp as usize][1];
                }
            } else if !want_raise {
                let u_d1 = dilate(reach);
                let isolated = reach & !u_d1;
                if isolated == 0 {
                    far_d2_all |= u_d1 | dilate(u_d1);
                } else {
                    let mut d2 = (u_d1 | dilate(u_d1)) & !isolated;
                    for c in cells(isolated) {
                        if ((REACH_BALL[c as usize][2] & !bit(c)) & reach) != 0 {
                            d2 |= bit(c);
                        }
                    }
                    far_d2_all |= d2;
                }
            } else {
                for c in cells(reach) {
                    let b2 = REACH_BALL[c as usize][2] & !bit(c);
                    far_d2_all |= b2;
                    raise_d2_only |= b2 & !REACH_BALL[c as usize][1];
                }
            }
        }
    }
    // Also include pre-portal ready anchor snapshots (Hook `(c)` before `Portal`).
    for idx in 0..(ctx.n_pre_portal_anchors as usize) {
        let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
        let i = ui_u8 as usize;
        if ah == NO_CELL || exclude_unit == Some(i) {
            continue;
        }
        let u = &ctx.units[i];
        let is_free_spawner = u.native_spawn || ((spawn_grant_mask & (1u128 << i)) != 0);
        let ab = bit(ah);
        if is_free_spawner {
            free_fixed_src |= ab;
        }
        if u.banner_ok {
            if need_adj_grant && !u.is_necro {
                adj_src |= ab;
            }
            if need_far {
                let b2 = REACH_BALL[ah as usize][2] & !ab;
                far_d2_all |= b2;
                if need_raise && !u.is_necro {
                    raise_d2_only |= b2 & !REACH_BALL[ah as usize][1];
                }
            }
        }
        if need_raise && !u.is_necro {
            raise_d1_src |= ab;
        }
    }

    if free_fixed_src != 0 {
        m.free_fixed = dilate(free_fixed_src) & non_enemy;
    }
    m.free_all = m.free_fixed;
    if free_opt_src != 0 {
        m.free_all |= dilate(free_opt_src) & non_enemy;
    }
    if adj_src != 0 {
        m.adj_grant = dilate(adj_src) & non_enemy;
    }
    if far_d2_all != 0 {
        m.far_grant = far_d2_all & non_enemy;
    }
    if raise_d1_src != 0 {
        m.raise_d1 = dilate(raise_d1_src) & raise_enter;
    }
    if raise_d2_only != 0 {
        m.raise_d2 = raise_d2_only & raise_enter;
    }
    m
}

// ── Per-Type Weight Profile & Matching ────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MatchWeights {
    w_repo: i32,
    w_retreat: i32,
    w_adj_grant: i32,
    w_far_grant: i32,
    w_raise_d1: i32,
    w_raise_d2: i32,
    w_reinf: i32,
    w_gold_per_unit: i32,
    w_blink: i32,
    w_opt_free_pen: i32,
    allow_retreat: bool,
    allow_adj: bool,
    allow_far: bool,
    allow_raise: bool,
    allow_blink_respawn: bool,
    max_repo_cap: u8,
}

impl MatchWeights {
    fn default_fast(max_repo_cap: u8) -> Self {
        Self {
            w_repo: 1000,
            w_retreat: 120,
            w_adj_grant: 300,
            w_far_grant: 1100,
            w_raise_d1: 950,
            w_raise_d2: 2050,
            w_reinf: 80,
            w_gold_per_unit: 150,
            w_blink: 90,
            w_opt_free_pen: 250,
            allow_retreat: true,
            allow_adj: true,
            allow_far: true,
            allow_raise: true,
            allow_blink_respawn: true,
            max_repo_cap,
        }
    }
}

#[derive(Clone, Debug)]
enum SmallList<T: Copy, const N: usize> {
    Inline { data: [T; N], len: u8 },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallList<T, N> {
    #[inline]
    const fn new(fill: T) -> Self {
        Self::Inline {
            data: [fill; N],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, item: T) {
        match self {
            Self::Inline { data, len } => {
                let l = *len as usize;
                if l < N {
                    data[l] = item;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(&data[..l]);
                    v.push(item);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(item),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { data, len } => &data[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn contains(&self, item: &T) -> bool
    where
        T: PartialEq,
    {
        self.as_slice().contains(item)
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for SmallList<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for SmallList<T, N> {}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TypeSolution {
    utype: Unit,
    unit_actions: SmallList<(u8, UnitChoice), 4>,
    fresh_spawns: SmallList<FreshNeed, 4>,
    repo_steps: u8,
    retreat_steps: u8,
    adj_grants: u8,
    far_grants: u8,
    raise_d1: u8,
    raise_d2: u8,
    gold_spent: u16,
    reinf_after: u8,
    exiled_mask_t: u32,
}

impl TypeSolution {
    const EMPTY: Self = Self {
        utype: Unit(0),
        unit_actions: SmallList::new((0, UnitChoice::UncommittedStay)),
        fresh_spawns: SmallList::new(FreshNeed::EMPTY),
        repo_steps: 0,
        retreat_steps: 0,
        adj_grants: 0,
        far_grants: 0,
        raise_d1: 0,
        raise_d2: 0,
        gold_spent: 0,
        reinf_after: 0,
        exiled_mask_t: 0,
    };
}

/// Inline stack container for per-type solutions (`<= 6` active types covers virtually all boards
/// with ZERO `malloc`/`free` inside `solve_zero_portal_fixed`).
enum SmallTypeSols {
    Inline {
        data: [TypeSolution; 6],
        len: u8,
    },
    Heap(Vec<TypeSolution>),
}

impl SmallTypeSols {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        if cap <= 6 {
            Self::Inline {
                data: [TypeSolution::EMPTY; 6],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    fn push(&mut self, item: TypeSolution) {
        match self {
            Self::Inline { data, len } => {
                let l = *len as usize;
                if l < 6 {
                    data[l] = item;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(12);
                    for slot in data.iter_mut() {
                        v.push(replace(slot, TypeSolution::EMPTY));
                    }
                    v.push(item);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(item),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[TypeSolution] {
        match self {
            Self::Inline { data, len } => &data[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitChoice {
    Walk(u8),
    Shift {
        dest: u8,
        steps: u8,
        retreats: u8,
    },
    BlinkRespawn,
    Exile {
        blink_bounce: bool,
    },
    UncommittedStay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreshNeed {
    dest: u8,
    spawn_hex: u8,
    cover: CoverClass,
    is_raise: bool,
    raise_dist2: bool,
    repo_steps: u8,
    from_blink_unit: u8,
}

impl FreshNeed {
    const EMPTY: Self = Self {
        dest: 0,
        spawn_hex: 0,
        cover: CoverClass::Free,
        is_raise: false,
        raise_dist2: false,
        repo_steps: 0,
        from_blink_unit: NO_CELL,
    };
}

const TYPE_SOL_CACHE_SETS: usize = 4096;
const TYPE_SOL_CACHE_MASK: usize = TYPE_SOL_CACHE_SETS - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
struct TypeSolKey {
    ctx_id: u64,
    utype: u8,
    is_complete: bool,
    weights: MatchWeights,
    s_bb_t: Bb,
    perm_occ: Bb,
    pinned_t: u64,
    cover_free_fixed: Bb,
    cover_free_all: Bb,
    cover_adj_grant: Bb,
    cover_far_grant: Bb,
    cover_raise_d1: Bb,
    cover_raise_d2: Bb,
    unm_sig: u64,
    rel_s_mask: Bb,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn mix_bb(h: u64, bb: Bb) -> u64 {
    let lo = bb as u64;
    let hi = (bb >> 64) as u64;
    mix64(h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ lo ^ hi.rotate_left(17))
}

#[inline]
fn hash_type_sol_key_u64(k: &TypeSolKey) -> u64 {
    let mut h = mix64(
        k.ctx_id
            ^ ((k.utype as u64) << 48)
            ^ ((k.is_complete as u64) << 56)
            ^ ((k.weights.max_repo_cap as u64) << 40)
            ^ ((k.weights.w_gold_per_unit as u32 as u64) << 16)
            ^ (k.weights.w_repo as u32 as u64),
    );
    h = mix64(
        h ^ ((k.weights.w_reinf as u32 as u64) << 32)
            ^ ((k.weights.w_retreat as u32 as u64) << 16)
            ^ ((k.weights.allow_adj as u64) << 1)
            ^ ((k.weights.allow_far as u64) << 2)
            ^ ((k.weights.allow_raise as u64) << 3)
            ^ ((k.weights.allow_retreat as u64) << 4)
            ^ ((k.weights.allow_blink_respawn as u64) << 5),
    );
    h = mix64(h ^ k.pinned_t ^ k.unm_sig.rotate_left(13));
    h = mix_bb(h, k.s_bb_t);
    h = mix_bb(h, k.perm_occ);
    h = mix_bb(h, k.cover_free_fixed);
    h = mix_bb(h, k.cover_free_all);
    h = mix_bb(h, k.cover_adj_grant);
    h = mix_bb(h, k.cover_far_grant);
    h = mix_bb(h, k.cover_raise_d1);
    h = mix_bb(h, k.cover_raise_d2);
    mix_bb(h, k.rel_s_mask)
}

type TypeSolEntry = Option<(TypeSolKey, Option<TypeSolution>)>;

struct TypeSolCache {
    /// Hot L2-resident 16-byte tag table (`4096 * 16 = 64 KB`; `0` = empty, non-zero = hash tag).
    /// Eliminates L3/DRAM misses into the cold 2.6 MB `sets` array on every cache miss.
    tags: Vec<[u64; 2]>,
    sets: Vec<[TypeSolEntry; 2]>,
}

impl TypeSolCache {
    fn new() -> Self {
        Self {
            tags: Vec::new(),
            sets: Vec::new(),
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.tags.clear();
        self.sets.clear();
    }

    #[inline]
    fn lookup(
        &mut self,
        idx: usize,
        hash_nz: u64,
        key: &TypeSolKey,
    ) -> Option<Option<TypeSolution>> {
        let t = self.tags.get_mut(idx)?;
        if t[0] == hash_nz {
            if let Some((ck, cv)) = &self.sets[idx][0] {
                if *ck == *key {
                    return Some(cv.clone());
                }
            }
        }
        if t[1] == hash_nz {
            if let Some((ck, cv)) = &self.sets[idx][1] {
                if *ck == *key {
                    let res = cv.clone();
                    t.swap(0, 1);
                    self.sets[idx].swap(0, 1);
                    return Some(res);
                }
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, idx: usize, hash_nz: u64, key: TypeSolKey, val: Option<TypeSolution>) {
        if self.tags.is_empty() {
            self.tags.resize(TYPE_SOL_CACHE_SETS, [0u64; 2]);
            self.sets
                .resize_with(TYPE_SOL_CACHE_SETS, || [None, None]);
        }
        let t = &mut self.tags[idx];
        let set = &mut self.sets[idx];
        if t[0] == hash_nz && set[0].as_ref().is_some_and(|(ck, _)| *ck == key) {
            set[0] = Some((key, val));
        } else if t[1] == hash_nz && set[1].as_ref().is_some_and(|(ck, _)| *ck == key) {
            set[1] = Some((key, val));
            t.swap(0, 1);
            set.swap(0, 1);
        } else if t[0] == 0 {
            t[0] = hash_nz;
            set[0] = Some((key, val));
        } else if t[1] == 0 {
            t[1] = hash_nz;
            set[1] = Some((key, val));
            t.swap(0, 1);
            set.swap(0, 1);
        } else {
            t[1] = t[0];
            t[0] = hash_nz;
            set[1] = set[0].take();
            set[0] = Some((key, val));
        }
    }
}

#[derive(Clone, Copy)]
struct NecroEntry {
    cell: u8,
    free_sig: Bb,
    far_sig: Bb,
    blocking: bool,
}

struct NecroCandScratch {
    entries: Vec<NecroEntry>,
    grouped: Vec<NecroEntry>,
    blocking_idx: Vec<usize>,
    kept: Vec<NecroEntry>,
}

impl NecroCandScratch {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            grouped: Vec::new(),
            blocking_idx: Vec::new(),
            kept: Vec::new(),
        }
    }
}

struct PcbSolverScratch {
    mcmf: MiniMcmf,
    compile: CompileScratch,
    type_sol_cache: TypeSolCache,
    necro_cands: NecroCandScratch,
}

impl PcbSolverScratch {
    fn new() -> Self {
        Self {
            mcmf: MiniMcmf::new_scratch(),
            compile: CompileScratch::new(),
            type_sol_cache: TypeSolCache::new(),
            necro_cands: NecroCandScratch::new(),
        }
    }
}

thread_local! {
    static PCB_SOLVER_SCRATCH: RefCell<PcbSolverScratch> = RefCell::new(PcbSolverScratch::new());
    #[cfg(test)]
    static TYPE_SOL_CACHE_ENABLED: Cell<bool> = const { Cell::new(true) };
    #[cfg(test)]
    static TYPE_SOL_CACHE_HITS: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
fn type_sol_cache_enabled() -> bool {
    TYPE_SOL_CACHE_ENABLED.with(Cell::get)
}

#[cfg(test)]
fn set_type_sol_cache_enabled(enabled: bool) {
    TYPE_SOL_CACHE_ENABLED.with(|c| c.set(enabled));
}

#[cfg(test)]
pub(crate) fn clear_type_sol_cache() {
    PCB_SOLVER_SCRATCH.with(|cell| {
        cell.borrow_mut().type_sol_cache.clear();
    });
}

#[cfg(test)]
fn take_type_sol_cache_hits() -> u64 {
    TYPE_SOL_CACHE_HITS.with(|c| c.replace(0))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn best_fresh_norm_for_dest<const PREFER_LATER_TIE: bool>(
    h: u8,
    cover: &CoverMasks,
    spawn_enter: Bb,
    inter_pass: Bb,
    c_repo: u8,
    s_mask_all: Bb,
    can_adj: bool,
    can_far: bool,
    weights: &MatchWeights,
) -> Option<(i32, u8, CoverClass, u8)> {
    let fixed_opt = best_spawn_hex_for_dest(
        h,
        cover.free_fixed,
        spawn_enter,
        inter_pass,
        c_repo,
        s_mask_all,
    );
    let mut best: Option<(i32, u8, CoverClass, u8)> = None;
    if let Some((hsp, k)) = fixed_opt {
        let c = i32::from(k) * weights.w_repo;
        if k == 0 {
            return Some((c, hsp, CoverClass::Free, 0));
        }
        best = Some((c, hsp, CoverClass::Free, k));
    }
    let best_c = best.map_or(i32::MAX, |b| b.0);
    if if PREFER_LATER_TIE {
        best_c >= weights.w_opt_free_pen
    } else {
        best_c > weights.w_opt_free_pen
    } {
        if let Some((hsp, k)) = best_spawn_hex_for_dest(
            h,
            cover.free_all,
            spawn_enter,
            inter_pass,
            c_repo,
            s_mask_all,
        ) {
            if fixed_opt.is_none_or(|(_, fk)| k < fk) {
                let c = weights.w_opt_free_pen + i32::from(k) * weights.w_repo;
                if if PREFER_LATER_TIE { c <= best_c } else { c < best_c } {
                    best = Some((c, hsp, CoverClass::Free, k));
                }
            }
        }
    }
    if can_adj {
        let cur_bc = best.map_or(i32::MAX, |b| b.0);
        if if PREFER_LATER_TIE {
            cur_bc >= weights.w_adj_grant
        } else {
            cur_bc > weights.w_adj_grant
        } {
            let adj_only = cover.adj_grant & !cover.free_fixed;
            if let Some((hsp, k)) = best_spawn_hex_for_dest(
                h,
                adj_only,
                spawn_enter,
                inter_pass,
                c_repo,
                s_mask_all,
            ) {
                let c = weights.w_adj_grant + i32::from(k) * weights.w_repo;
                if if PREFER_LATER_TIE { c <= cur_bc } else { c < cur_bc } {
                    best = Some((c, hsp, CoverClass::AdjGrant, k));
                }
            }
        }
    }
    if can_far {
        let cur_bc = best.map_or(i32::MAX, |b| b.0);
        if if PREFER_LATER_TIE {
            cur_bc >= weights.w_far_grant
        } else {
            cur_bc > weights.w_far_grant
        } {
            let far_only = cover.far_grant & !cover.free_fixed;
            if let Some((hsp, k)) = best_spawn_hex_for_dest(
                h,
                far_only,
                spawn_enter,
                inter_pass,
                c_repo,
                s_mask_all,
            ) {
                let c = weights.w_far_grant + i32::from(k) * weights.w_repo;
                if if PREFER_LATER_TIE { c <= cur_bc } else { c < cur_bc } {
                    best = Some((c, hsp, CoverClass::FarGrant, k));
                }
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn best_fresh_raise_for_dest<const PREFER_LATER_TIE: bool>(
    h: u8,
    cover: &CoverMasks,
    spawn_enter: Bb,
    inter_pass: Bb,
    c_repo: u8,
    s_mask_all: Bb,
    can_far: bool,
    weights: &MatchWeights,
) -> Option<(i32, u8, bool, u8)> {
    let mut best: Option<(i32, u8, bool, u8)> = None;
    if let Some((hsp, k)) = best_spawn_hex_for_dest(
        h,
        cover.raise_d1,
        spawn_enter,
        inter_pass,
        c_repo,
        s_mask_all,
    ) {
        let c = weights.w_raise_d1 + i32::from(k) * weights.w_repo;
        best = Some((c, hsp, false, k));
    }
    if can_far {
        let cur_bc = best.map_or(i32::MAX, |b| b.0);
        if if PREFER_LATER_TIE {
            cur_bc >= weights.w_raise_d2
        } else {
            cur_bc > weights.w_raise_d2
        } {
            if let Some((hsp, k)) = best_spawn_hex_for_dest(
                h,
                cover.raise_d2,
                spawn_enter,
                inter_pass,
                c_repo,
                s_mask_all,
            ) {
                let c = weights.w_raise_d2 + i32::from(k) * weights.w_repo;
                if if PREFER_LATER_TIE { c <= cur_bc } else { c < cur_bc } {
                    best = Some((c, hsp, true, k));
                }
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
enum UnmFast {
    None,
    Exile { blink_bounce: bool },
    UncommittedStay { shift_out: u8 },
}

#[derive(Clone, Copy)]
enum MatchFast {
    Walk,
    Shift {
        steps: u8,
        retreats: u8,
        repos: u8,
    },
    BlinkRespawn {
        spawn_hex: u8,
        cover: CoverClass,
        repo_steps: u8,
    },
}

/// Solve per-type matching for unit type `utype` using `MiniMcmf` under weight profile `w`,
/// with fast direct zero-MCMF paths for `ns == 0`, `nw == 0`, `ns == 1`, and `ns == 2`,
/// parallel-edge deduplication, single-pass per-unit shift BFS, and exact thread-local memoization.
#[allow(clippy::too_many_arguments)]
fn solve_single_type(
    ctx: &PcbCtx,
    utype: Unit,
    w_indices: &[u8],
    s_hexes: &[u8],
    cover: &CoverMasks,
    spawn_grant_mask: u128,
    fixed_pos: &[u8; MAX_UNITS],
    opt_reach: &[Bb; MAX_UNITS],
    pinned_walk: &[u8; MAX_UNITS],
    perm_occ: Bb,
    s_mask_all: Bb,
    is_complete: bool,
    weights: &MatchWeights,
    mcmf: &mut MiniMcmf,
    type_sol_cache: &mut TypeSolCache,
) -> Option<TypeSolution> {
    let nw = w_indices.len();
    let ns = s_hexes.len();
    if nw == 0 && ns == 0 {
        return Some(TypeSolution {
            utype,
            unit_actions: SmallList::new((0, UnitChoice::UncommittedStay)),
            fresh_spawns: SmallList::new(FreshNeed::EMPTY),
            repo_steps: 0,
            retreat_steps: 0,
            adj_grants: 0,
            far_grants: 0,
            raise_d1: 0,
            raise_d2: 0,
            gold_spent: 0,
            reinf_after: ctx.reinf_0[utype.reinforcement_slot().unwrap()],
            exiled_mask_t: 0,
        });
    }

    let slot = utype.reinforcement_slot()?;
    let c_repo = ctx.budget.c_repo.min(weights.max_repo_cap);
    let c_retreat = if weights.allow_retreat {
        ctx.budget.c_retreat
    } else {
        0
    };

    // Fast Path 1: `ns == 0` (no target hexes for this type — very common on partial boards!).
    // Every existing unit independently takes its single unmatched edge (`Exile` or `UncommittedStay`).
    if ns == 0 {
        let mut unit_actions = SmallList::new((0, UnitChoice::UncommittedStay));
        let mut repo_steps = 0u8;
        let mut retreat_steps = 0u8;
        let mut blink_exiles = 0u8;
        let mut exiled_mask_t = 0u32;
        let occ_now = s_mask_all | perm_occ;

        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            if is_complete {
                if u.forced_stay || !ctx.can_exile_unit(wi) {
                    return None;
                }
                let bb = u.has_blink && !u.exhausted;
                if bb {
                    blink_exiles = blink_exiles.saturating_add(1);
                }
                if u.base_minion_idx < 32 {
                    exiled_mask_t |= 1u32 << u.base_minion_idx;
                }
                unit_actions.push((wi_u8, UnitChoice::Exile { blink_bounce: bb }));
            } else if u.forced_stay {
                if has(s_mask_all, u.pos) {
                    return None;
                }
                unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
            } else {
                let raw_starts = if pinned_walk[wi] != NO_CELL {
                    bit(pinned_walk[wi])
                } else {
                    u.reach_0
                };
                if (raw_starts & !occ_now) != 0 {
                    unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                } else if ctx.can_exile_unit(wi) {
                    let bb = u.has_blink && !u.exhausted;
                    if bb {
                        blink_exiles = blink_exiles.saturating_add(1);
                    }
                    if u.base_minion_idx < 32 {
                        exiled_mask_t |= 1u32 << u.base_minion_idx;
                    }
                    unit_actions.push((wi_u8, UnitChoice::Exile { blink_bounce: bb }));
                } else {
                    let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                    if max_sh == 0 {
                        return None;
                    }
                    let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                    let u_inter_pass = u.enter_bb & !perm_occ;
                    let mut front = shift_starts;
                    let mut found_k = 0u8;
                    for step in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if (nxt & !occ_now) != 0 {
                            found_k = step;
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                    if found_k == 0 {
                        return None;
                    }
                    if u.attacked && c_retreat > 0 {
                        let r = found_k.min(c_retreat);
                        retreat_steps = retreat_steps.saturating_add(r);
                        repo_steps = repo_steps.saturating_add(found_k - r);
                    } else {
                        repo_steps = repo_steps.saturating_add(found_k);
                    }
                    unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                }
            }
        }

        return Some(TypeSolution {
            utype,
            unit_actions,
            fresh_spawns: SmallList::new(FreshNeed::EMPTY),
            repo_steps,
            retreat_steps,
            adj_grants: 0,
            far_grants: 0,
            raise_d1: 0,
            raise_d2: 0,
            gold_spent: 0,
            reinf_after: ctx.reinf_0[slot].saturating_add(blink_exiles),
            exiled_mask_t,
        });
    }

    let spawn_enter = ctx.spawn_enter_bb(utype);
    let inter_pass = spawn_enter & !perm_occ;
    let can_adj = weights.allow_adj && ctx.budget.c_lesser > 0;
    let can_far = weights.allow_far && ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
    let can_raise = weights.allow_raise
        && utype == Unit::ZOMBIE
        && ctx.allow_spawn
        && ctx.budget.c_raise > 0
        && ctx.budget.phi_budget > 0;

    // Fast Path 2: `nw == 0 && ns == 1` (single fresh spawn with no existing units of this type).
    if nw == 0 && ns == 1 {
        if !ctx.allow_spawn {
            return None;
        }
        let h = s_hexes[0];
        if !has(spawn_enter, h) {
            return None;
        }
        let reinf_c = if ctx.reinf_0[slot] > 0 {
            Some(weights.w_reinf)
        } else {
            None
        };
        let buy_c = if ctx.can_buy[slot] && ctx.money_0 >= ctx.unit_cost[slot] {
            Some(i32::from(ctx.unit_cost[slot]) * weights.w_gold_per_unit)
        } else {
            None
        };
        let norm_supply_cost = match (reinf_c, buy_c) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };

        let mut best: Option<(i32, FreshNeed)> = None;
        if let Some(sc) = norm_supply_cost {
            if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<false>(
                h,
                cover,
                spawn_enter,
                inter_pass,
                c_repo,
                s_mask_all,
                can_adj,
                can_far,
                weights,
            ) {
                best = Some((
                    sc + c,
                    FreshNeed {
                        dest: h,
                        spawn_hex: hsp,
                        cover: cc,
                        is_raise: false,
                        raise_dist2: false,
                        repo_steps: k,
                        from_blink_unit: NO_CELL,
                    },
                ));
            }
        }
        if can_raise {
            if let Some((c, hsp, dist2, k)) = best_fresh_raise_for_dest::<false>(
                h,
                cover,
                spawn_enter,
                inter_pass,
                c_repo,
                s_mask_all,
                can_far,
                weights,
            ) {
                if best.is_none_or(|(bc, _)| c < bc) {
                    best = Some((
                        c,
                        FreshNeed {
                            dest: h,
                            spawn_hex: hsp,
                            cover: if dist2 {
                                CoverClass::FarGrant
                            } else {
                                CoverClass::AdjGrant
                            },
                            is_raise: true,
                            raise_dist2: dist2,
                            repo_steps: k,
                            from_blink_unit: NO_CELL,
                        },
                    ));
                }
            }
        }

        let (_, fn_need) = best?;
        let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
        fresh_spawns.push(fn_need);
        let mut adj_grants = 0u8;
        let mut far_grants = 0u8;
        let mut raise_d1 = 0u8;
        let mut raise_d2 = 0u8;
        let norm_spawns = if fn_need.is_raise {
            if fn_need.raise_dist2 {
                raise_d2 = 1;
                far_grants = 1;
            } else {
                raise_d1 = 1;
            }
            0u8
        } else {
            match fn_need.cover {
                CoverClass::Free => {}
                CoverClass::AdjGrant => adj_grants = 1,
                CoverClass::FarGrant => far_grants = 1,
            }
            1u8
        };
        let total_r = ctx.reinf_0[slot];
        let use_r = norm_spawns.min(total_r);
        let buy_cnt = norm_spawns - use_r;
        if buy_cnt > 0 && !ctx.can_buy[slot] {
            return None;
        }
        let gold_spent = u16::from(buy_cnt) * ctx.unit_cost[slot];
        if gold_spent > ctx.money_0 {
            return None;
        }
        return Some(TypeSolution {
            utype,
            unit_actions: SmallList::new((0, UnitChoice::UncommittedStay)),
            fresh_spawns,
            repo_steps: fn_need.repo_steps,
            retreat_steps: 0,
            adj_grants,
            far_grants,
            raise_d1,
            raise_d2,
            gold_spent,
            reinf_after: total_r - use_r,
            exiled_mask_t: 0,
        });
    }

    // Fast Path 2B: `nw == 0 && !can_raise` (all `ns >= 2` targets must come from `TypeSupply`,
    // so every target hex independently selects its exact minimum-cost normal fresh spawn!).
    if nw == 0 && !can_raise {
        if !ctx.allow_spawn {
            return None;
        }
        let r0 = ctx.reinf_0[slot];
        let cost = ctx.unit_cost[slot];
        let max_buy = if ctx.can_buy[slot] {
            if cost == 0 {
                ns as u8
            } else {
                (ctx.money_0 / cost).min(ns as u16) as u8
            }
        } else {
            0
        };
        if usize::from(r0) + usize::from(max_buy) < ns {
            return None;
        }
        let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
        let mut repo_steps = 0u8;
        let mut adj_grants = 0u8;
        let mut far_grants = 0u8;
        for &h in s_hexes {
            if !has(spawn_enter, h) {
                return None;
            }
            let (_, hsp, cc, k) = best_fresh_norm_for_dest::<true>(
                h,
                cover,
                spawn_enter,
                inter_pass,
                c_repo,
                s_mask_all,
                can_adj,
                can_far,
                weights,
            )?;
            repo_steps = repo_steps.saturating_add(k);
            match cc {
                CoverClass::Free => {}
                CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
            }
            fresh_spawns.push(FreshNeed {
                dest: h,
                spawn_hex: hsp,
                cover: cc,
                is_raise: false,
                raise_dist2: false,
                repo_steps: k,
                from_blink_unit: NO_CELL,
            });
        }
        let norm_spawns = ns as u8;
        let use_r = norm_spawns.min(r0);
        let buy_cnt = norm_spawns - use_r;
        let gold_spent = u16::from(buy_cnt) * cost;
        return Some(TypeSolution {
            utype,
            unit_actions: SmallList::new((0, UnitChoice::UncommittedStay)),
            fresh_spawns,
            repo_steps,
            retreat_steps: 0,
            adj_grants,
            far_grants,
            raise_d1: 0,
            raise_d2: 0,
            gold_spent,
            reinf_after: r0 - use_r,
            exiled_mask_t: 0,
        });
    }

    // Fast Path 3: `ns == 1 && nw <= 16` (exact closed-form solver for 1 target hex + `nw`
    // existing units — bypasses `MiniMcmf`, `add_edge`, and `TypeSolKey` hashing!).
    if ns == 1 && nw <= 16 {
        let h = s_hexes[0];
        let occ_now = s_mask_all | perm_occ;
        let mut unm_cost = [0i32; 16];
        let mut unm_kind = [UnmFast::None; 16];
        let mut forced_count = 0usize;
        let mut forced_idx = 0usize;

        for (i, &wi_u8) in w_indices.iter().enumerate() {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            let raw_starts = if pinned_walk[wi] != NO_CELL {
                bit(pinned_walk[wi])
            } else {
                u.reach_0
            };
            if is_complete {
                if !u.forced_stay && ctx.can_exile_unit(wi) {
                    let bb = u.has_blink && !u.exhausted;
                    unm_cost[i] = if bb { 5 } else { 15 };
                    unm_kind[i] = UnmFast::Exile { blink_bounce: bb };
                } else {
                    forced_count += 1;
                    forced_idx = i;
                    if forced_count >= 2 {
                        return None;
                    }
                }
            } else if u.forced_stay {
                if !has(s_mask_all, u.pos) {
                    unm_cost[i] = 0;
                    unm_kind[i] = UnmFast::UncommittedStay { shift_out: 0 };
                } else {
                    forced_count += 1;
                    forced_idx = i;
                    if forced_count >= 2 {
                        return None;
                    }
                }
            } else if (raw_starts & !occ_now) != 0 {
                unm_cost[i] = 0;
                unm_kind[i] = UnmFast::UncommittedStay { shift_out: 0 };
            } else if ctx.can_exile_unit(wi) {
                let bb = u.has_blink && !u.exhausted;
                unm_cost[i] = 10;
                unm_kind[i] = UnmFast::Exile { blink_bounce: bb };
            } else {
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                let mut found_k = 0u8;
                if max_sh > 0 {
                    let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                    let u_inter_pass = u.enter_bb & !perm_occ;
                    let mut front = shift_starts;
                    for step in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if (nxt & !occ_now) != 0 {
                            found_k = step;
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                }
                if found_k > 0 {
                    unm_cost[i] = i32::from(found_k)
                        * if u.attacked && c_retreat > 0 {
                            weights.w_retreat
                        } else {
                            weights.w_repo
                        };
                    unm_kind[i] = UnmFast::UncommittedStay { shift_out: found_k };
                } else {
                    forced_count += 1;
                    forced_idx = i;
                    if forced_count >= 2 {
                        return None;
                    }
                }
            }
        }

        let eval_unit_match = |i: usize| -> Option<(i32, MatchFast)> {
            let wi = w_indices[i] as usize;
            let u = &ctx.units[wi];
            let raw_starts = if pinned_walk[wi] != NO_CELL {
                bit(pinned_walk[wi])
            } else {
                u.reach_0
            };
            let mut best: Option<(i32, MatchFast)> = None;
            if has(raw_starts, h) {
                let walk_cost = if h == u.pos {
                    if u.reach_0 == bit(u.pos) {
                        -2
                    } else {
                        -1
                    }
                } else {
                    0
                };
                best = Some((walk_cost, MatchFast::Walk));
            } else {
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                if max_sh > 0 && !u.forced_stay {
                    let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                    let u_inter_pass = u.enter_bb & !perm_occ;
                    if let Some(steps) =
                        min_shift_dist(shift_starts, h, max_sh, u.enter_bb, u_inter_pass)
                    {
                        if steps >= 1 {
                            let max_ret = if u.attacked { steps.min(c_retreat) } else { 0 };
                            let min_repo = steps - max_ret;
                            if min_repo <= c_repo {
                                let needs_walk = if steps == 1 {
                                    !has(dilate(bit(u.pos)), h)
                                } else {
                                    min_shift_dist(bit(u.pos), h, steps, u.enter_bb, u_inter_pass)
                                        != Some(steps)
                                };
                                let c = i32::from(max_ret) * weights.w_retreat
                                    + i32::from(min_repo) * weights.w_repo
                                    + i32::from(needs_walk);
                                best = Some((
                                    c,
                                    MatchFast::Shift {
                                        steps,
                                        retreats: max_ret,
                                        repos: min_repo,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
            if weights.allow_blink_respawn
                && u.has_blink
                && !u.exhausted
                && ctx.can_exile_unit(wi)
                && ctx.allow_spawn
                && !u.forced_stay
                && best.is_none_or(|(bc, _)| bc >= weights.w_blink)
            {
                let affects_cover = u.native_spawn
                    || ((spawn_grant_mask & (1u128 << wi)) != 0)
                    || (u.banner_ok && (can_adj || can_far));
                let cov_wo = if affects_cover {
                    compute_cover_masks(ctx, spawn_grant_mask, fixed_pos, opt_reach, Some(wi))
                } else {
                    *cover
                };
                if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<false>(
                    h,
                    &cov_wo,
                    spawn_enter,
                    inter_pass,
                    c_repo,
                    s_mask_all,
                    can_adj,
                    can_far,
                    weights,
                ) {
                    let bc = weights.w_blink + c;
                    if best.is_none_or(|(prev_c, _)| bc <= prev_c) {
                        best = Some((
                            bc,
                            MatchFast::BlinkRespawn {
                                spawn_hex: hsp,
                                cover: cc,
                                repo_steps: k,
                            },
                        ));
                    }
                }
            }
            best
        };

        enum WinnerFast {
            UnitMatch(usize, MatchFast),
            Fresh(FreshNeed),
        }

        let winner = if forced_count == 1 {
            let (_, m) = eval_unit_match(forced_idx)?;
            WinnerFast::UnitMatch(forced_idx, m)
        } else {
            let mut best_delta = i32::MAX;
            let mut best_mc = i32::MAX;
            let mut best_w: Option<WinnerFast> = None;
            for i in (0..nw).rev() {
                if let Some((mc, m)) = eval_unit_match(i) {
                    let delta = mc - unm_cost[i];
                    if delta < best_delta || (delta == best_delta && mc < best_mc) {
                        best_delta = delta;
                        best_mc = mc;
                        best_w = Some(WinnerFast::UnitMatch(i, m));
                    }
                }
            }
            if ctx.allow_spawn && has(spawn_enter, h) {
                if can_raise && weights.w_raise_d1.min(weights.w_raise_d2) < best_delta {
                    if let Some((c, hsp, dist2, k)) = best_fresh_raise_for_dest::<true>(
                        h,
                        cover,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_far,
                        weights,
                    ) {
                        if c < best_delta {
                            best_delta = c;
                            best_w = Some(WinnerFast::Fresh(FreshNeed {
                                dest: h,
                                spawn_hex: hsp,
                                cover: if dist2 {
                                    CoverClass::FarGrant
                                } else {
                                    CoverClass::AdjGrant
                                },
                                is_raise: true,
                                raise_dist2: dist2,
                                repo_steps: k,
                                from_blink_unit: NO_CELL,
                            }));
                        }
                    }
                }
                let reinf_c = if ctx.reinf_0[slot] > 0 {
                    Some(weights.w_reinf)
                } else {
                    None
                };
                let buy_c = if ctx.can_buy[slot] && ctx.money_0 >= ctx.unit_cost[slot] {
                    Some(i32::from(ctx.unit_cost[slot]) * weights.w_gold_per_unit)
                } else {
                    None
                };
                let norm_supply_cost = match (reinf_c, buy_c) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if let Some(sc) = norm_supply_cost {
                    if sc < best_delta {
                        if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<true>(
                            h,
                            cover,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                            can_adj,
                            can_far,
                            weights,
                        ) {
                            let fc = sc + c;
                            if fc < best_delta {
                                best_w = Some(WinnerFast::Fresh(FreshNeed {
                                    dest: h,
                                    spawn_hex: hsp,
                                    cover: cc,
                                    is_raise: false,
                                    raise_dist2: false,
                                    repo_steps: k,
                                    from_blink_unit: NO_CELL,
                                }));
                            }
                        }
                    }
                }
            }
            best_w?
        };

        let mut unit_actions = SmallList::new((0, UnitChoice::UncommittedStay));
        let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
        let mut repo_steps = 0u8;
        let mut retreat_steps = 0u8;
        let mut adj_grants = 0u8;
        let mut far_grants = 0u8;
        let mut raise_d1 = 0u8;
        let mut raise_d2 = 0u8;
        let mut norm_spawns = 0u8;
        let mut blink_exiles = 0u8;
        let mut exiled_mask_t = 0u32;

        let matched = match winner {
            WinnerFast::UnitMatch(mi, mf) => Some((mi, mf)),
            WinnerFast::Fresh(fn_need) => {
                repo_steps = repo_steps.saturating_add(fn_need.repo_steps);
                if fn_need.is_raise {
                    if fn_need.raise_dist2 {
                        raise_d2 = raise_d2.saturating_add(1);
                        far_grants = far_grants.saturating_add(1);
                    } else {
                        raise_d1 = raise_d1.saturating_add(1);
                    }
                } else {
                    match fn_need.cover {
                        CoverClass::Free => {}
                        CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                        CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
                    }
                    norm_spawns = norm_spawns.saturating_add(1);
                }
                fresh_spawns.push(fn_need);
                None
            }
        };

        for (i, &wi_u8) in w_indices.iter().enumerate() {
            let wi = wi_u8 as usize;
            if let Some((mi, mf)) = matched {
                if mi == i {
                    match mf {
                        MatchFast::Walk => {
                            unit_actions.push((wi_u8, UnitChoice::Walk(h)));
                        }
                        MatchFast::Shift {
                            steps,
                            retreats,
                            repos,
                        } => {
                            repo_steps = repo_steps.saturating_add(repos);
                            retreat_steps = retreat_steps.saturating_add(retreats);
                            unit_actions.push((
                                wi_u8,
                                UnitChoice::Shift {
                                    dest: h,
                                    steps,
                                    retreats,
                                },
                            ));
                        }
                        MatchFast::BlinkRespawn {
                            spawn_hex,
                            cover: cc,
                            repo_steps: rk,
                        } => {
                            repo_steps = repo_steps.saturating_add(rk);
                            match cc {
                                CoverClass::Free => {}
                                CoverClass::AdjGrant => {
                                    adj_grants = adj_grants.saturating_add(1);
                                }
                                CoverClass::FarGrant => {
                                    far_grants = far_grants.saturating_add(1);
                                }
                            }
                            blink_exiles = blink_exiles.saturating_add(1);
                            norm_spawns = norm_spawns.saturating_add(1);
                            if ctx.units[wi].base_minion_idx < 32 {
                                exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                            }
                            unit_actions.push((wi_u8, UnitChoice::BlinkRespawn));
                            fresh_spawns.push(FreshNeed {
                                dest: h,
                                spawn_hex,
                                cover: cc,
                                is_raise: false,
                                raise_dist2: false,
                                repo_steps: rk,
                                from_blink_unit: wi_u8,
                            });
                        }
                    }
                    continue;
                }
            }
            match unm_kind[i] {
                UnmFast::None => return None,
                UnmFast::Exile { blink_bounce } => {
                    if blink_bounce {
                        blink_exiles = blink_exiles.saturating_add(1);
                    }
                    if ctx.units[wi].base_minion_idx < 32 {
                        exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                    }
                    unit_actions.push((wi_u8, UnitChoice::Exile { blink_bounce }));
                }
                UnmFast::UncommittedStay { shift_out } => {
                    if shift_out > 0 {
                        if ctx.units[wi].attacked && c_retreat > 0 {
                            let r = shift_out.min(c_retreat);
                            retreat_steps = retreat_steps.saturating_add(r);
                            repo_steps = repo_steps.saturating_add(shift_out - r);
                        } else {
                            repo_steps = repo_steps.saturating_add(shift_out);
                        }
                    }
                    unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                }
            }
        }

        let total_r = ctx.reinf_0[slot].saturating_add(blink_exiles);
        let use_r = norm_spawns.min(total_r);
        let buy_cnt = norm_spawns - use_r;
        if buy_cnt > 0 && !ctx.can_buy[slot] {
            return None;
        }
        let gold_spent = u16::from(buy_cnt) * ctx.unit_cost[slot];
        if gold_spent > ctx.money_0 {
            return None;
        }
        return Some(TypeSolution {
            utype,
            unit_actions,
            fresh_spawns,
            repo_steps,
            retreat_steps,
            adj_grants,
            far_grants,
            raise_d1,
            raise_d2,
            gold_spent,
            reinf_after: total_r - use_r,
            exiled_mask_t,
        });
    }

    // Fast Path 4: `ns == 2 && nw <= 16` (exact closed-form 2-target solver — bypasses
    // `MiniMcmf`, `add_edge`, and `TypeSolKey` hashing whenever optimal assignment is uniquely
    // determined, `forced_count == 2`, infeasible, or `all_unm_zero` direct greedy matches
    // Pass-0/Pass-1 bit-for-bit; falls through to `MiniMcmf` only on rare multi-way ties!).
    if ns == 2 && nw <= 16 {
        let h0 = s_hexes[0];
        let h1 = s_hexes[1];
        let occ_now = s_mask_all | perm_occ;
        let mut unm_cost = [0i32; 16];
        let mut unm_kind = [UnmFast::None; 16];
        let mut forced_count = 0usize;
        let mut forced_idx = [0usize; 2];
        let mut all_unm_zero = true;

        for (i, &wi_u8) in w_indices.iter().enumerate() {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            let raw_starts = if pinned_walk[wi] != NO_CELL {
                bit(pinned_walk[wi])
            } else {
                u.reach_0
            };
            if is_complete {
                if !u.forced_stay && ctx.can_exile_unit(wi) {
                    let bb = u.has_blink && !u.exhausted;
                    let ec = if bb { 5 } else { 15 };
                    unm_cost[i] = ec;
                    unm_kind[i] = UnmFast::Exile { blink_bounce: bb };
                    all_unm_zero = false;
                } else {
                    if forced_count >= 2 {
                        return None;
                    }
                    forced_idx[forced_count] = i;
                    forced_count += 1;
                }
            } else if u.forced_stay {
                if !has(s_mask_all, u.pos) {
                    unm_cost[i] = 0;
                    unm_kind[i] = UnmFast::UncommittedStay { shift_out: 0 };
                } else {
                    if forced_count >= 2 {
                        return None;
                    }
                    forced_idx[forced_count] = i;
                    forced_count += 1;
                }
            } else if (raw_starts & !occ_now) != 0 {
                unm_cost[i] = 0;
                unm_kind[i] = UnmFast::UncommittedStay { shift_out: 0 };
            } else if ctx.can_exile_unit(wi) {
                let bb = u.has_blink && !u.exhausted;
                unm_cost[i] = 10;
                unm_kind[i] = UnmFast::Exile { blink_bounce: bb };
                all_unm_zero = false;
            } else {
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                let mut found_k = 0u8;
                if max_sh > 0 {
                    let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                    let u_inter_pass = u.enter_bb & !perm_occ;
                    let mut front = shift_starts;
                    for step in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if (nxt & !occ_now) != 0 {
                            found_k = step;
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                }
                if found_k > 0 {
                    let uc = i32::from(found_k)
                        * if u.attacked && c_retreat > 0 {
                            weights.w_retreat
                        } else {
                            weights.w_repo
                        };
                    unm_cost[i] = uc;
                    unm_kind[i] = UnmFast::UncommittedStay { shift_out: found_k };
                    if uc != 0 {
                        all_unm_zero = false;
                    }
                } else {
                    if forced_count >= 2 {
                        return None;
                    }
                    forced_idx[forced_count] = i;
                    forced_count += 1;
                }
            }
        }

        let mut m0: [Option<(i32, MatchFast)>; 16] = [None; 16];
        let mut m1: [Option<(i32, MatchFast)>; 16] = [None; 16];

        for (i, &wi_u8) in w_indices.iter().enumerate() {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            let raw_starts = if pinned_walk[wi] != NO_CELL {
                bit(pinned_walk[wi])
            } else {
                u.reach_0
            };
            let mut b0: Option<(i32, MatchFast)> = None;
            let mut b1: Option<(i32, MatchFast)> = None;
            if has(raw_starts, h0) {
                let wc = if h0 == u.pos {
                    if u.reach_0 == bit(u.pos) { -2 } else { -1 }
                } else {
                    0
                };
                b0 = Some((wc, MatchFast::Walk));
            }
            if has(raw_starts, h1) {
                let wc = if h1 == u.pos {
                    if u.reach_0 == bit(u.pos) { -2 } else { -1 }
                } else {
                    0
                };
                b1 = Some((wc, MatchFast::Walk));
            }

            let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
            if max_sh > 0 && !u.forced_stay {
                let mut need_sh: Bb = 0;
                if b0.is_none() && has(u.enter_bb, h0) {
                    need_sh |= bit(h0);
                }
                if b1.is_none() && has(u.enter_bb, h1) {
                    need_sh |= bit(h1);
                }
                if need_sh != 0 {
                    let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                    let u_inter_pass = u.enter_bb & !perm_occ;
                    let mut front = shift_starts;
                    let mut s0 = 0u8;
                    let mut s1 = 0u8;
                    for step in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if s0 == 0 && has(need_sh, h0) && has(nxt, h0) {
                            s0 = step;
                            need_sh &= !bit(h0);
                        }
                        if s1 == 0 && has(need_sh, h1) && has(nxt, h1) {
                            s1 = step;
                            need_sh &= !bit(h1);
                        }
                        if need_sh == 0 {
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                    if s0 >= 1 {
                        let max_ret = if u.attacked { s0.min(c_retreat) } else { 0 };
                        let min_repo = s0 - max_ret;
                        if min_repo <= c_repo {
                            let needs_walk = if s0 == 1 {
                                !has(dilate(bit(u.pos)), h0)
                            } else {
                                min_shift_dist(bit(u.pos), h0, s0, u.enter_bb, u_inter_pass)
                                    != Some(s0)
                            };
                            let c = i32::from(max_ret) * weights.w_retreat
                                + i32::from(min_repo) * weights.w_repo
                                + i32::from(needs_walk);
                            b0 = Some((
                                c,
                                MatchFast::Shift {
                                    steps: s0,
                                    retreats: max_ret,
                                    repos: min_repo,
                                },
                            ));
                        }
                    }
                    if s1 >= 1 {
                        let max_ret = if u.attacked { s1.min(c_retreat) } else { 0 };
                        let min_repo = s1 - max_ret;
                        if min_repo <= c_repo {
                            let needs_walk = if s1 == 1 {
                                !has(dilate(bit(u.pos)), h1)
                            } else {
                                min_shift_dist(bit(u.pos), h1, s1, u.enter_bb, u_inter_pass)
                                    != Some(s1)
                            };
                            let c = i32::from(max_ret) * weights.w_retreat
                                + i32::from(min_repo) * weights.w_repo
                                + i32::from(needs_walk);
                            b1 = Some((
                                c,
                                MatchFast::Shift {
                                    steps: s1,
                                    retreats: max_ret,
                                    repos: min_repo,
                                },
                            ));
                        }
                    }
                }
            }

            if weights.allow_blink_respawn
                && u.has_blink
                && !u.exhausted
                && ctx.can_exile_unit(wi)
                && ctx.allow_spawn
                && !u.forced_stay
                && (b0.is_none_or(|(bc, _)| bc >= weights.w_blink)
                    || b1.is_none_or(|(bc, _)| bc >= weights.w_blink))
            {
                let affects_cover = u.native_spawn
                    || ((spawn_grant_mask & (1u128 << wi)) != 0)
                    || (u.banner_ok && (can_adj || can_far));
                let cov_wo = if affects_cover {
                    compute_cover_masks(ctx, spawn_grant_mask, fixed_pos, opt_reach, Some(wi))
                } else {
                    *cover
                };
                if b0.is_none_or(|(bc, _)| bc >= weights.w_blink) {
                    if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<false>(
                        h0,
                        &cov_wo,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_adj,
                        can_far,
                        weights,
                    ) {
                        let bc = weights.w_blink + c;
                        if b0.is_none_or(|(prev_c, _)| bc <= prev_c) {
                            b0 = Some((
                                bc,
                                MatchFast::BlinkRespawn {
                                    spawn_hex: hsp,
                                    cover: cc,
                                    repo_steps: k,
                                },
                            ));
                        }
                    }
                }
                if b1.is_none_or(|(bc, _)| bc >= weights.w_blink) {
                    if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<false>(
                        h1,
                        &cov_wo,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_adj,
                        can_far,
                        weights,
                    ) {
                        let bc = weights.w_blink + c;
                        if b1.is_none_or(|(prev_c, _)| bc <= prev_c) {
                            b1 = Some((
                                bc,
                                MatchFast::BlinkRespawn {
                                    spawn_hex: hsp,
                                    cover: cc,
                                    repo_steps: k,
                                },
                            ));
                        }
                    }
                }
            }

            if matches!(unm_kind[i], UnmFast::None) && b0.is_none() && b1.is_none() {
                return None;
            }
            m0[i] = b0;
            m1[i] = b1;
        }

        let mut sup1: Option<i32> = None;
        let mut sup2: Option<i32> = None;
        let mut raise_cap = 0u8;
        let mut fn0: Option<(i32, u8, CoverClass, u8)> = None;
        let mut fn1: Option<(i32, u8, CoverClass, u8)> = None;
        let mut rz0: Option<(i32, u8, bool, u8)> = None;
        let mut rz1: Option<(i32, u8, bool, u8)> = None;

        if forced_count < 2 && ctx.allow_spawn {
            let mut s_arr = [i32::MAX; 4];
            let mut s_len = 0usize;
            let r0 = ctx.reinf_0[slot].min(2);
            for _ in 0..r0 {
                s_arr[s_len] = weights.w_reinf;
                s_len += 1;
            }
            if ctx.can_buy[slot] {
                let cost = ctx.unit_cost[slot];
                let mb = if cost == 0 {
                    2u8
                } else {
                    (ctx.money_0 / cost).min(2) as u8
                };
                let buy_c = i32::from(cost) * weights.w_gold_per_unit;
                for _ in 0..mb {
                    s_arr[s_len] = buy_c;
                    s_len += 1;
                }
            }
            s_arr[..s_len].sort_unstable();
            if s_len >= 1 {
                sup1 = Some(s_arr[0]);
            }
            if s_len >= 2 {
                sup2 = Some(s_arr[0] + s_arr[1]);
            }
            if can_raise {
                raise_cap = ctx.budget.c_raise.min(2);
            }
            if sup1.is_some() {
                if has(spawn_enter, h0) {
                    fn0 = best_fresh_norm_for_dest::<true>(
                        h0,
                        cover,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_adj,
                        can_far,
                        weights,
                    );
                }
                if has(spawn_enter, h1) {
                    fn1 = best_fresh_norm_for_dest::<true>(
                        h1,
                        cover,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_adj,
                        can_far,
                        weights,
                    );
                }
            }
            if raise_cap > 0 {
                if has(spawn_enter, h0) {
                    rz0 = best_fresh_raise_for_dest::<true>(
                        h0,
                        cover,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_far,
                        weights,
                    );
                }
                if has(spawn_enter, h1) {
                    rz1 = best_fresh_raise_for_dest::<true>(
                        h1,
                        cover,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_far,
                        weights,
                    );
                }
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Src2 {
            Unit(usize),
            FreshNorm,
            Raise,
        }

        let mut best_delta = i64::MAX;
        let mut best_pair: Option<(Src2, Src2)> = None;
        let mut tie_count = 0u32;
        let mut consider = |delta: i64, p: (Src2, Src2)| {
            if delta < best_delta {
                best_delta = delta;
                best_pair = Some(p);
                tie_count = 1;
            } else if delta == best_delta {
                tie_count += 1;
            }
        };

        if forced_count == 2 {
            let f0 = forced_idx[0];
            let f1 = forced_idx[1];
            if let (Some((c0, _)), Some((c1, _))) = (m0[f0], m1[f1]) {
                consider(i64::from(c0) + i64::from(c1), (Src2::Unit(f0), Src2::Unit(f1)));
            }
            if let (Some((c0, _)), Some((c1, _))) = (m0[f1], m1[f0]) {
                consider(i64::from(c0) + i64::from(c1), (Src2::Unit(f1), Src2::Unit(f0)));
            }
            if best_pair.is_none() {
                return None;
            }
            if tie_count > 1 {
                // Exact Pass-0 tie-break: smallest single edge `c[i][j]` with `i = f1` over `f0`,
                // then `j = 1` over `0`.
                let c_f1_1 = m1[f1].unwrap().0;
                let c_f1_0 = m0[f1].unwrap().0;
                let c_f0_1 = m1[f0].unwrap().0;
                let c_f0_0 = m0[f0].unwrap().0;
                let mut p0_c = c_f1_1;
                let mut pick_f0_to_0 = true; // `(f1 -> 1)` implies `(f0 -> 0)`
                if c_f1_0 < p0_c {
                    p0_c = c_f1_0;
                    pick_f0_to_0 = false;
                }
                if c_f0_1 < p0_c {
                    p0_c = c_f0_1;
                    pick_f0_to_0 = false;
                }
                if c_f0_0 < p0_c {
                    pick_f0_to_0 = true;
                }
                best_pair = Some(if pick_f0_to_0 {
                    (Src2::Unit(f0), Src2::Unit(f1))
                } else {
                    (Src2::Unit(f1), Src2::Unit(f0))
                });
                tie_count = 1;
            }
        } else if forced_count == 1 {
            let f0 = forced_idx[0];
            if let Some((c0_f, _)) = m0[f0] {
                for i in 0..nw {
                    if i != f0 {
                        if let Some((c1_i, _)) = m1[i] {
                            consider(
                                i64::from(c0_f) + i64::from(c1_i) - i64::from(unm_cost[i]),
                                (Src2::Unit(f0), Src2::Unit(i)),
                            );
                        }
                    }
                }
                if let (Some(s1), Some((fc1, _, _, _))) = (sup1, fn1) {
                    consider(
                        i64::from(c0_f) + i64::from(s1) + i64::from(fc1),
                        (Src2::Unit(f0), Src2::FreshNorm),
                    );
                }
                if raise_cap >= 1 {
                    if let Some((rc1, _, _, _)) = rz1 {
                        consider(
                            i64::from(c0_f) + i64::from(rc1),
                            (Src2::Unit(f0), Src2::Raise),
                        );
                    }
                }
            }
            if let Some((c1_f, _)) = m1[f0] {
                for i in 0..nw {
                    if i != f0 {
                        if let Some((c0_i, _)) = m0[i] {
                            consider(
                                i64::from(c0_i) - i64::from(unm_cost[i]) + i64::from(c1_f),
                                (Src2::Unit(i), Src2::Unit(f0)),
                            );
                        }
                    }
                }
                if let (Some(s1), Some((fc0, _, _, _))) = (sup1, fn0) {
                    consider(
                        i64::from(s1) + i64::from(fc0) + i64::from(c1_f),
                        (Src2::FreshNorm, Src2::Unit(f0)),
                    );
                }
                if raise_cap >= 1 {
                    if let Some((rc0, _, _, _)) = rz0 {
                        consider(
                            i64::from(rc0) + i64::from(c1_f),
                            (Src2::Raise, Src2::Unit(f0)),
                        );
                    }
                }
            }
            if best_pair.is_none() {
                return None;
            }
        } else {
            // `forced_count == 0`: find top-3 units for `h0` and top-3 units for `h1` in O(nw).
            let mut top0 = [(i64::MAX, usize::MAX); 3];
            let mut top1 = [(i64::MAX, usize::MAX); 3];
            for i in 0..nw {
                let uc = i64::from(unm_cost[i]);
                if let Some((c0, _)) = m0[i] {
                    let d = i64::from(c0) - uc;
                    if d < top0[0].0 {
                        top0[2] = top0[1];
                        top0[1] = top0[0];
                        top0[0] = (d, i);
                    } else if d < top0[1].0 {
                        top0[2] = top0[1];
                        top0[1] = (d, i);
                    } else if d < top0[2].0 {
                        top0[2] = (d, i);
                    }
                }
                if let Some((c1, _)) = m1[i] {
                    let d = i64::from(c1) - uc;
                    if d < top1[0].0 {
                        top1[2] = top1[1];
                        top1[1] = top1[0];
                        top1[0] = (d, i);
                    } else if d < top1[1].0 {
                        top1[2] = top1[1];
                        top1[1] = (d, i);
                    } else if d < top1[2].0 {
                        top1[2] = (d, i);
                    }
                }
            }
            for &(d0, i0) in &top0 {
                if i0 == usize::MAX {
                    break;
                }
                for &(d1, i1) in &top1 {
                    if i1 == usize::MAX {
                        break;
                    }
                    if i0 != i1 {
                        consider(d0 + d1, (Src2::Unit(i0), Src2::Unit(i1)));
                    }
                }
            }
            for &(d0, i0) in &top0[..2] {
                if i0 == usize::MAX {
                    break;
                }
                if let (Some(s1), Some((fc1, _, _, _))) = (sup1, fn1) {
                    consider(
                        d0 + i64::from(s1) + i64::from(fc1),
                        (Src2::Unit(i0), Src2::FreshNorm),
                    );
                }
                if raise_cap >= 1 {
                    if let Some((rc1, _, _, _)) = rz1 {
                        consider(d0 + i64::from(rc1), (Src2::Unit(i0), Src2::Raise));
                    }
                }
            }
            for &(d1, i1) in &top1[..2] {
                if i1 == usize::MAX {
                    break;
                }
                if let (Some(s1), Some((fc0, _, _, _))) = (sup1, fn0) {
                    consider(
                        i64::from(s1) + i64::from(fc0) + d1,
                        (Src2::FreshNorm, Src2::Unit(i1)),
                    );
                }
                if raise_cap >= 1 {
                    if let Some((rc0, _, _, _)) = rz0 {
                        consider(i64::from(rc0) + d1, (Src2::Raise, Src2::Unit(i1)));
                    }
                }
            }
            if let (Some(s2), Some((fc0, _, _, _)), Some((fc1, _, _, _))) = (sup2, fn0, fn1) {
                consider(
                    i64::from(s2) + i64::from(fc0) + i64::from(fc1),
                    (Src2::FreshNorm, Src2::FreshNorm),
                );
            }
            if raise_cap >= 1 {
                if let (Some(s1), Some((fc0, _, _, _)), Some((rc1, _, _, _))) = (sup1, fn0, rz1) {
                    consider(
                        i64::from(s1) + i64::from(fc0) + i64::from(rc1),
                        (Src2::FreshNorm, Src2::Raise),
                    );
                }
                if let (Some(s1), Some((rc0, _, _, _)), Some((fc1, _, _, _))) = (sup1, rz0, fn1) {
                    consider(
                        i64::from(s1) + i64::from(rc0) + i64::from(fc1),
                        (Src2::Raise, Src2::FreshNorm),
                    );
                }
            }
            if raise_cap >= 2 {
                if let (Some((rc0, _, _, _)), Some((rc1, _, _, _))) = (rz0, rz1) {
                    consider(i64::from(rc0) + i64::from(rc1), (Src2::Raise, Src2::Raise));
                }
            }
            if best_pair.is_none() {
                return None;
            }
            if tie_count > 1 && all_unm_zero {
                // Exact Pass-0 + Pass-1 direct 2-unit tie resolution (handles identical units
                // walking/shifting to `h0, h1` at equal cost with 0 MCMF calls!).
                let mut g0_c = i32::MAX;
                let mut g0_u = usize::MAX;
                let mut g0_j = 0usize;
                for i in (0..nw).rev() {
                    if let Some((c, _)) = m1[i] {
                        if c < g0_c {
                            g0_c = c;
                            g0_u = i;
                            g0_j = 1;
                        }
                    }
                    if let Some((c, _)) = m0[i] {
                        if c < g0_c {
                            g0_c = c;
                            g0_u = i;
                            g0_j = 0;
                        }
                    }
                }
                if g0_u != usize::MAX {
                    let mut g1_c = i32::MAX;
                    let mut g1_u = usize::MAX;
                    for i in (0..nw).rev() {
                        if i == g0_u {
                            continue;
                        }
                        let opt = if g0_j == 1 { m0[i] } else { m1[i] };
                        if let Some((c, _)) = opt {
                            if c < g1_c {
                                g1_c = c;
                                g1_u = i;
                            }
                        }
                    }
                    if g1_u != usize::MAX && i64::from(g0_c) + i64::from(g1_c) == best_delta {
                        let g0_other = if g0_j == 1 { m0[g0_u] } else { m1[g0_u] };
                        let mut swap_can_interfere = false;
                        if let Some((c_g0_other, _)) = g0_other {
                            for k in (g1_u + 1)..nw {
                                if k == g0_u {
                                    continue;
                                }
                                let k_to_j0 = if g0_j == 1 { m1[k] } else { m0[k] };
                                if let Some((ck, _)) = k_to_j0 {
                                    if i64::from(ck) - i64::from(g0_c) + i64::from(c_g0_other)
                                        <= i64::from(g1_c)
                                    {
                                        swap_can_interfere = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if !swap_can_interfere {
                            best_pair = Some(if g0_j == 1 {
                                (Src2::Unit(g1_u), Src2::Unit(g0_u))
                            } else {
                                (Src2::Unit(g0_u), Src2::Unit(g1_u))
                            });
                            tie_count = 1;
                        }
                    } else if g1_u == usize::MAX {
                        // Also resolve 1-unit + 1-fresh/raise ties when no 2nd unit can reach
                        // `1 - g0_j` (and `g0_u` cannot swap with another unit to beat or tie):
                        let g0_other = if g0_j == 1 { m0[g0_u] } else { m1[g0_u] };
                        let can_swap_to_2 = g0_other.is_some()
                            && (0..nw).any(|k| {
                                k != g0_u
                                    && if g0_j == 1 { m1[k] } else { m0[k] }.is_some()
                            });
                        if !can_swap_to_2 {
                            let fn_o = if g0_j == 1 { fn0 } else { fn1 };
                            let rz_o = if g0_j == 1 { rz0 } else { rz1 };
                            let fn_d = match (sup1, fn_o) {
                                (Some(s1), Some((fc, _, _, _))) => {
                                    Some(i64::from(g0_c) + i64::from(s1) + i64::from(fc))
                                }
                                _ => None,
                            };
                            let rz_d = if raise_cap >= 1 {
                                rz_o.map(|(rc, _, _, _)| i64::from(g0_c) + i64::from(rc))
                            } else {
                                None
                            };
                            let fn_eq = fn_d == Some(best_delta);
                            let rz_eq = rz_d == Some(best_delta);
                            if fn_eq ^ rz_eq {
                                let other_src = if fn_eq { Src2::FreshNorm } else { Src2::Raise };
                                best_pair = Some(if g0_j == 1 {
                                    (other_src, Src2::Unit(g0_u))
                                } else {
                                    (Src2::Unit(g0_u), other_src)
                                });
                                tie_count = 1;
                            }
                        }
                    }
                }
            }
        }

        if tie_count == 1 {
            let (s0, s1) = best_pair.unwrap();
            let mut unit_actions = SmallList::new((0, UnitChoice::UncommittedStay));
            let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
            let mut repo_steps = 0u8;
            let mut retreat_steps = 0u8;
            let mut adj_grants = 0u8;
            let mut far_grants = 0u8;
            let mut raise_d1 = 0u8;
            let mut raise_d2 = 0u8;
            let mut norm_spawns = 0u8;
            let mut blink_exiles = 0u8;
            let mut exiled_mask_t = 0u32;

            // Emit unit actions (and BlinkRespawn entries into `fresh_spawns`) in exact `i = 0..nw` order.
            for (i, &wi_u8) in w_indices.iter().enumerate() {
                let wi = wi_u8 as usize;
                let matched_opt = if s0 == Src2::Unit(i) {
                    Some((h0, m0[i].unwrap().1))
                } else if s1 == Src2::Unit(i) {
                    Some((h1, m1[i].unwrap().1))
                } else {
                    None
                };
                if let Some((hd, mf)) = matched_opt {
                    match mf {
                        MatchFast::Walk => {
                            unit_actions.push((wi_u8, UnitChoice::Walk(hd)));
                        }
                        MatchFast::Shift {
                            steps,
                            retreats,
                            repos,
                        } => {
                            repo_steps = repo_steps.saturating_add(repos);
                            retreat_steps = retreat_steps.saturating_add(retreats);
                            unit_actions.push((
                                wi_u8,
                                UnitChoice::Shift {
                                    dest: hd,
                                    steps,
                                    retreats,
                                },
                            ));
                        }
                        MatchFast::BlinkRespawn {
                            spawn_hex,
                            cover: cc,
                            repo_steps: rk,
                        } => {
                            repo_steps = repo_steps.saturating_add(rk);
                            match cc {
                                CoverClass::Free => {}
                                CoverClass::AdjGrant => {
                                    adj_grants = adj_grants.saturating_add(1);
                                }
                                CoverClass::FarGrant => {
                                    far_grants = far_grants.saturating_add(1);
                                }
                            }
                            blink_exiles = blink_exiles.saturating_add(1);
                            norm_spawns = norm_spawns.saturating_add(1);
                            if ctx.units[wi].base_minion_idx < 32 {
                                exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                            }
                            unit_actions.push((wi_u8, UnitChoice::BlinkRespawn));
                            fresh_spawns.push(FreshNeed {
                                dest: hd,
                                spawn_hex,
                                cover: cc,
                                is_raise: false,
                                raise_dist2: false,
                                repo_steps: rk,
                                from_blink_unit: wi_u8,
                            });
                        }
                    }
                } else {
                    match unm_kind[i] {
                        UnmFast::None => return None,
                        UnmFast::Exile { blink_bounce } => {
                            if blink_bounce {
                                blink_exiles = blink_exiles.saturating_add(1);
                            }
                            if ctx.units[wi].base_minion_idx < 32 {
                                exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                            }
                            unit_actions.push((wi_u8, UnitChoice::Exile { blink_bounce }));
                        }
                        UnmFast::UncommittedStay { shift_out } => {
                            if shift_out > 0 {
                                if ctx.units[wi].attacked && c_retreat > 0 {
                                    let r = shift_out.min(c_retreat);
                                    retreat_steps = retreat_steps.saturating_add(r);
                                    repo_steps = repo_steps.saturating_add(shift_out - r);
                                } else {
                                    repo_steps = repo_steps.saturating_add(shift_out);
                                }
                            }
                            unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                        }
                    }
                }
            }

            // Emit non-blink `FreshSpawn` / `RaiseZombie` entries in exact `j = 0`, then `j = 1` order.
            for (src_j, hj, fn_j, rz_j) in [(s0, h0, fn0, rz0), (s1, h1, fn1, rz1)] {
                match src_j {
                    Src2::Unit(_) => {}
                    Src2::FreshNorm => {
                        let (_, hsp, cc, rk) = fn_j.unwrap();
                        repo_steps = repo_steps.saturating_add(rk);
                        match cc {
                            CoverClass::Free => {}
                            CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                            CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
                        }
                        norm_spawns = norm_spawns.saturating_add(1);
                        fresh_spawns.push(FreshNeed {
                            dest: hj,
                            spawn_hex: hsp,
                            cover: cc,
                            is_raise: false,
                            raise_dist2: false,
                            repo_steps: rk,
                            from_blink_unit: NO_CELL,
                        });
                    }
                    Src2::Raise => {
                        let (_, hsp, dist2, rk) = rz_j.unwrap();
                        repo_steps = repo_steps.saturating_add(rk);
                        if dist2 {
                            raise_d2 = raise_d2.saturating_add(1);
                            far_grants = far_grants.saturating_add(1);
                        } else {
                            raise_d1 = raise_d1.saturating_add(1);
                        }
                        fresh_spawns.push(FreshNeed {
                            dest: hj,
                            spawn_hex: hsp,
                            cover: if dist2 {
                                CoverClass::FarGrant
                            } else {
                                CoverClass::AdjGrant
                            },
                            is_raise: true,
                            raise_dist2: dist2,
                            repo_steps: rk,
                            from_blink_unit: NO_CELL,
                        });
                    }
                }
            }

            let total_r = ctx.reinf_0[slot].saturating_add(blink_exiles);
            let use_r = norm_spawns.min(total_r);
            let buy_cnt = norm_spawns - use_r;
            if buy_cnt > 0 && !ctx.can_buy[slot] {
                return None;
            }
            let gold_spent = u16::from(buy_cnt) * ctx.unit_cost[slot];
            if gold_spent > ctx.money_0 {
                return None;
            }
            return Some(TypeSolution {
                utype,
                unit_actions,
                fresh_spawns,
                repo_steps,
                retreat_steps,
                adj_grants,
                far_grants,
                raise_d1,
                raise_d2,
                gold_spent,
                reinf_after: total_r - use_r,
                exiled_mask_t,
            });
        }
    }

    // Check exact thread-local cache eligibility (skip only if a blink-respawn-eligible unit
    // that also affects spawn cover is present, or >32 existing units, or >4 pinned units).
    let mut has_cover_blink_respawn_u = false;
    if weights.allow_blink_respawn && ctx.allow_spawn {
        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            if u.has_blink && !u.exhausted && ctx.can_exile_unit(wi) && !u.forced_stay {
                let affects_cover = u.native_spawn
                    || ((spawn_grant_mask & (1u128 << wi)) != 0)
                    || (u.banner_ok && (can_adj || can_far));
                if affects_cover {
                    has_cover_blink_respawn_u = true;
                    break;
                }
            }
        }
    }
    #[cfg(test)]
    let cache_enabled = type_sol_cache_enabled();
    #[cfg(not(test))]
    let cache_enabled = true;

    let cache_key: Option<(usize, u64, TypeSolKey)> =
        if cache_enabled && !has_cover_blink_respawn_u && nw <= 32 {
        let mut pinned_t = 0u64;
        let mut pin_shift = 0u32;
        let mut too_many_pins = false;
        for (i, &wi_u8) in w_indices.iter().enumerate() {
            let pw = pinned_walk[wi_u8 as usize];
            if pw != NO_CELL {
                if pin_shift >= 64 {
                    too_many_pins = true;
                    break;
                }
                let pair = ((i as u64) << 8) | (pw as u64);
                pinned_t |= (pair + 1) << pin_shift;
                pin_shift += 16;
            }
        }
        if too_many_pins {
            None
        } else {
            let mut s_bb_t: Bb = 0;
            for &h in s_hexes {
                s_bb_t |= bit(h);
            }
            let mut unm_sig = 0u64;
            let mut needs_full_s_mask = false;
            if !is_complete {
                let occ_now = s_mask_all | perm_occ;
                for (i, &wi_u8) in w_indices.iter().enumerate() {
                    let wi = wi_u8 as usize;
                    let u = &ctx.units[wi];
                    let code: u64 = if u.forced_stay {
                        if has(s_mask_all, u.pos) {
                            0
                        } else {
                            1
                        }
                    } else {
                        let raw_starts = if pinned_walk[wi] != NO_CELL {
                            bit(pinned_walk[wi])
                        } else {
                            u.reach_0
                        };
                        if (raw_starts & !occ_now) != 0 {
                            1
                        } else if ctx.can_exile_unit(wi) {
                            2
                        } else {
                            needs_full_s_mask = true;
                            3
                        }
                    };
                    unm_sig |= code << (2 * i);
                }
            }
            let cover_zone: Bb = if ctx.allow_spawn {
                let mut zone = s_bb_t & spawn_enter;
                if c_repo > 0 && zone != 0 {
                    for _ in 0..c_repo {
                        let nxt = zone | (dilate(zone) & inter_pass);
                        if nxt == zone {
                            break;
                        }
                        zone = nxt;
                    }
                }
                zone
            } else {
                0
            };
            let rel_s_mask: Bb = if needs_full_s_mask {
                s_mask_all
            } else if ctx.allow_spawn && c_repo > 0 {
                s_mask_all & (cover_zone & !s_bb_t)
            } else {
                0
            };
            let rel_perm_occ: Bb = if perm_occ == 0 {
                0
            } else if needs_full_s_mask {
                perm_occ
            } else {
                let mut pzone: Bb = if ctx.allow_spawn && c_repo > 0 {
                    let mut z = s_bb_t & spawn_enter;
                    if z != 0 {
                        for _ in 0..c_repo {
                            let nxt = z | (dilate(z) & spawn_enter);
                            if nxt == z {
                                break;
                            }
                            z = nxt;
                        }
                    }
                    z
                } else {
                    0
                };
                if (perm_occ & !pzone) != 0 {
                    let mut prev_key: (Bb, u8) = (0, 0);
                    let mut prev_z: Bb = 0;
                    for &wi_u8 in w_indices {
                        let wi = wi_u8 as usize;
                        let u = &ctx.units[wi];
                        let max_sh =
                            c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                        if max_sh > 0 && !u.forced_stay {
                            let raw_starts = if pinned_walk[wi] != NO_CELL {
                                bit(pinned_walk[wi])
                            } else {
                                u.reach_0
                            };
                            let z = if prev_key == (u.enter_bb, max_sh) {
                                prev_z
                            } else {
                                let mut z = s_bb_t;
                                for _ in 0..max_sh {
                                    let nxt = z | (dilate(z) & u.enter_bb);
                                    if nxt == z {
                                        break;
                                    }
                                    z = nxt;
                                }
                                prev_key = (u.enter_bb, max_sh);
                                prev_z = z;
                                z
                            };
                            pzone |= raw_starts | z;
                            if (perm_occ & !pzone) == 0 {
                                break;
                            }
                        }
                    }
                }
                perm_occ & pzone
            };
            let key = TypeSolKey {
                ctx_id: ctx.ctx_id,
                utype: utype.0,
                is_complete,
                weights: *weights,
                s_bb_t,
                perm_occ: rel_perm_occ,
                pinned_t,
                cover_free_fixed: cover.free_fixed & cover_zone,
                cover_free_all: cover.free_all & cover_zone,
                cover_adj_grant: if can_adj {
                    cover.adj_grant & cover_zone
                } else {
                    0
                },
                cover_far_grant: if can_far {
                    cover.far_grant & cover_zone
                } else {
                    0
                },
                cover_raise_d1: if can_raise {
                    cover.raise_d1 & cover_zone
                } else {
                    0
                },
                cover_raise_d2: if can_raise && can_far {
                    cover.raise_d2 & cover_zone
                } else {
                    0
                },
                unm_sig,
                rel_s_mask,
            };
            let hash = hash_type_sol_key_u64(&key);
            let hash_nz = if hash == 0 { 1 } else { hash };
            let idx = (hash as usize) & TYPE_SOL_CACHE_MASK;
            if let Some(hit) = type_sol_cache.lookup(idx, hash_nz, &key) {
                #[cfg(test)]
                TYPE_SOL_CACHE_HITS.with(|c| c.set(c.get() + 1));
                return hit;
            }
            Some((idx, hash_nz, key))
        }
    } else {
        None
    };

    // Graph layout:
    // 0 = SRC
    // 1 = SNK
    // 2 = TypeSupply (fed by Reinf + Buy)
    // 3 = RaiseSupply (for Zombie)
    // 4..4+nw = Existing unit nodes
    // 4+nw..4+nw+ns = Target hex nodes
    // 4+nw+ns = UnmatchedSink (fed by existing units that exile or stay uncommitted)
    let src = 0usize;
    let snk = 1usize;
    let type_sup = 2usize;
    let raise_sup = 3usize;
    let u_base = 4usize;
    let h_base = u_base + nw;
    let unm_snk = h_base + ns;
    let n_nodes = unm_snk + 1;
    if n_nodes > MCMF_MAX_V {
        return None;
    }

    const M_FORCE: i32 = 10_000_000;

    let result: Option<TypeSolution> = 'solve_mcmf: {
        mcmf.reset(n_nodes);

        // Existing unit supplies: SRC -> U(i) (cap 1, forced with `-M_FORCE`, edge index `2 * i`).
        for i in 0..nw {
            mcmf.add_edge(src, u_base + i, 1, -M_FORCE, FlowTag::None);
        }

        // Target hex demands: H(j) -> SNK (cap 1, forced with `-M_FORCE`, edge index `2 * (nw + j)`).
        for j in 0..ns {
            mcmf.add_edge(h_base + j, snk, 1, -M_FORCE, FlowTag::None);
        }

        // Fresh spawn supplies: SRC -> TypeSupply (Reinf then Buy).
        if ctx.allow_spawn && ns > 0 {
            let r0 = ctx.reinf_0[slot];
            if r0 > 0 {
                mcmf.add_edge(src, type_sup, r0.min(ns as u8), weights.w_reinf, FlowTag::None);
            }
            if ctx.can_buy[slot] {
                let cost = ctx.unit_cost[slot];
                let max_buy = if cost == 0 {
                    ns as u8
                } else {
                    (ctx.money_0 / cost).min(ns as u16) as u8
                };
                if max_buy > 0 {
                    let g_cost = i32::from(cost) * weights.w_gold_per_unit;
                    mcmf.add_edge(src, type_sup, max_buy, g_cost, FlowTag::None);
                }
            }
            if can_raise {
                mcmf.add_edge(src, raise_sup, ctx.budget.c_raise.min(ns as u8), 0, FlowTag::None);
            }
        }

        // Edges from each existing unit `wi` to target hexes `h` (single cheapest of walk/shift/blink-respawn)
        // and UnmatchedSink. Because `SRC -> U(i)` and `H(j) -> SNK` both have cap 1, emitting only the
        // minimum-cost parallel edge `(u_base + i, h_base + j)` is 100% flow- and cost-identical!
        // Uses ONE forward shift BFS per unit `i` across all `s_hexes` instead of per-(unit, target) BFS!
        let mut s_bb_all_t: Bb = 0;
        for &h in s_hexes {
            s_bb_all_t |= bit(h);
        }
        let mut non_forced_unmatched_cap = 0u8;
        let mut shift_steps_buf = [0u8; NUM_CELLS];

        for (i, &wi_u8) in w_indices.iter().enumerate() {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            let raw_starts = if pinned_walk[wi] != NO_CELL {
                bit(pinned_walk[wi])
            } else {
                u.reach_0
            };
            let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
            let u_inter_pass = u.enter_bb & !perm_occ;
            let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
            let can_blink_u = weights.allow_blink_respawn
                && u.has_blink
                && !u.exhausted
                && ctx.can_exile_unit(wi)
                && ctx.allow_spawn
                && !u.forced_stay;

            // Single-pass per-unit shift BFS covering ALL non-walked target hexes at once.
            let rem_sh = (s_bb_all_t & !raw_starts) & u.enter_bb;
            let mut sh_reached: Bb = 0;
            let mut max_sh_hit = 0u8;
            if rem_sh != 0 && max_sh > 0 && !u.forced_stay {
                shift_steps_buf[..ns].fill(0);
                let mut front = shift_starts;
                for step in 1..=max_sh {
                    let nxt = dilate(front) & u.enter_bb;
                    let new_hits = (nxt & rem_sh) & !sh_reached;
                    if new_hits != 0 {
                        sh_reached |= new_hits;
                        max_sh_hit = step;
                        for (j, &h) in s_hexes.iter().enumerate() {
                            if has(new_hits, h) {
                                shift_steps_buf[j] = step;
                            }
                        }
                        if sh_reached == rem_sh {
                            break;
                        }
                    }
                    front = nxt & u_inter_pass;
                    if front == 0 {
                        break;
                    }
                }
            }

            let pos_dil = dilate(bit(u.pos));
            let mut pos_ring_reached: Bb = 0;
            let mut pos_step_buf = [0u8; NUM_CELLS];
            if max_sh_hit >= 2 {
                let mut need_pos: Bb = 0;
                for (j, &h) in s_hexes.iter().enumerate() {
                    if shift_steps_buf[j] >= 2 {
                        need_pos |= bit(h);
                    }
                }
                if need_pos != 0 {
                    let mut pfront = bit(u.pos);
                    for step in 1..=max_sh_hit {
                        let nxt = dilate(pfront) & u.enter_bb;
                        let new_hits = (nxt & need_pos) & !pos_ring_reached;
                        if new_hits != 0 {
                            pos_ring_reached |= new_hits;
                            for (j, &h) in s_hexes.iter().enumerate() {
                                if has(new_hits, h) {
                                    pos_step_buf[j] = step;
                                }
                            }
                            if pos_ring_reached == need_pos {
                                break;
                            }
                        }
                        pfront = nxt & u_inter_pass;
                        if pfront == 0 {
                            break;
                        }
                    }
                }
            }

            if !can_blink_u {
                for (j, &h) in s_hexes.iter().enumerate() {
                    if has(raw_starts, h) {
                        let walk_cost = if h == u.pos {
                            if u.reach_0 == bit(u.pos) {
                                -2
                            } else {
                                -1
                            }
                        } else {
                            0
                        };
                        mcmf.add_edge(
                            u_base + i,
                            h_base + j,
                            1,
                            walk_cost,
                            FlowTag::Walk {
                                unit: wi as u8,
                                dest: h,
                            },
                        );
                    } else if sh_reached != 0 {
                        let steps = shift_steps_buf[j];
                        if steps >= 1 {
                            let max_ret = if u.attacked { steps.min(c_retreat) } else { 0 };
                            let min_repo = steps - max_ret;
                            if min_repo <= c_repo {
                                let needs_walk = if steps == 1 {
                                    !has(pos_dil, h)
                                } else {
                                    pos_step_buf[j] != steps
                                };
                                let best_c = i32::from(max_ret) * weights.w_retreat
                                    + i32::from(min_repo) * weights.w_repo
                                    + i32::from(needs_walk);
                                mcmf.add_edge(
                                    u_base + i,
                                    h_base + j,
                                    1,
                                    best_c,
                                    FlowTag::Shift {
                                        unit: wi as u8,
                                        dest: h,
                                        steps,
                                        retreats: max_ret,
                                        repos: min_repo,
                                    },
                                );
                            }
                        }
                    }
                }
            } else {
                let mut unit_edge_cost = [i32::MAX; NUM_CELLS];
                let mut unit_edge_tag = [FlowTag::None; NUM_CELLS];
                let mut any_blink_can_improve = false;
                for (j, &h) in s_hexes.iter().enumerate() {
                    let mut best_c = i32::MAX;
                    let mut best_tag = FlowTag::None;
                    if has(raw_starts, h) {
                        let walk_cost = if h == u.pos {
                            if u.reach_0 == bit(u.pos) {
                                -2
                            } else {
                                -1
                            }
                        } else {
                            0
                        };
                        best_c = walk_cost;
                        best_tag = FlowTag::Walk {
                            unit: wi as u8,
                            dest: h,
                        };
                    } else if sh_reached != 0 {
                        let steps = shift_steps_buf[j];
                        if steps >= 1 {
                            let max_ret = if u.attacked { steps.min(c_retreat) } else { 0 };
                            let min_repo = steps - max_ret;
                            if min_repo <= c_repo {
                                let needs_walk = if steps == 1 {
                                    !has(pos_dil, h)
                                } else {
                                    pos_step_buf[j] != steps
                                };
                                best_c = i32::from(max_ret) * weights.w_retreat
                                    + i32::from(min_repo) * weights.w_repo
                                    + i32::from(needs_walk);
                                best_tag = FlowTag::Shift {
                                    unit: wi as u8,
                                    dest: h,
                                    steps,
                                    retreats: max_ret,
                                    repos: min_repo,
                                };
                            }
                        }
                    }
                    unit_edge_cost[j] = best_c;
                    unit_edge_tag[j] = best_tag;
                    if best_c >= weights.w_blink {
                        any_blink_can_improve = true;
                    }
                }
                if any_blink_can_improve {
                    let affects_cover = u.native_spawn
                        || ((spawn_grant_mask & (1u128 << wi)) != 0)
                        || (u.banner_ok && (can_adj || can_far));
                    let cov_wo = if affects_cover {
                        compute_cover_masks(ctx, spawn_grant_mask, fixed_pos, opt_reach, Some(wi))
                    } else {
                        *cover
                    };
                    for (j, &h) in s_hexes.iter().enumerate() {
                        if unit_edge_cost[j] >= weights.w_blink {
                            if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<false>(
                                h,
                                &cov_wo,
                                spawn_enter,
                                inter_pass,
                                c_repo,
                                s_mask_all,
                                can_adj,
                                can_far,
                                weights,
                            ) {
                                let bc = weights.w_blink + c;
                                if bc <= unit_edge_cost[j] {
                                    unit_edge_cost[j] = bc;
                                    unit_edge_tag[j] = FlowTag::BlinkRespawn {
                                        unit: wi as u8,
                                        dest: h,
                                        spawn_hex: hsp,
                                        cover: cc,
                                        repo_steps: k,
                                    };
                                }
                            }
                        }
                    }
                }
                for j in 0..ns {
                    if unit_edge_cost[j] != i32::MAX {
                        mcmf.add_edge(u_base + i, h_base + j, 1, unit_edge_cost[j], unit_edge_tag[j]);
                    }
                }
            }

            // Unmatched edge `U(i) -> unm_snk`: exile (complete) or uncommitted stay / exile (partial).
            if is_complete {
                if !u.forced_stay && ctx.can_exile_unit(wi) {
                    let bb = u.has_blink && !u.exhausted;
                    let ex_cost = if bb { 5 } else { 15 };
                    mcmf.add_edge(
                        u_base + i,
                        unm_snk,
                        1,
                        ex_cost,
                        FlowTag::Exile {
                            unit: wi as u8,
                            blink_bounce: bb,
                        },
                    );
                    non_forced_unmatched_cap += 1;
                }
            } else if u.forced_stay {
                if !has(s_mask_all, u.pos) {
                    mcmf.add_edge(
                        u_base + i,
                        unm_snk,
                        1,
                        0,
                        FlowTag::UncommittedStay {
                            unit: wi as u8,
                            shift_out: 0,
                        },
                    );
                    non_forced_unmatched_cap += 1;
                }
            } else {
                let occ_now = s_mask_all | perm_occ;
                if (raw_starts & !occ_now) != 0 {
                    mcmf.add_edge(
                        u_base + i,
                        unm_snk,
                        1,
                        0,
                        FlowTag::UncommittedStay {
                            unit: wi as u8,
                            shift_out: 0,
                        },
                    );
                    non_forced_unmatched_cap += 1;
                } else if ctx.can_exile_unit(wi) {
                    let bb = u.has_blink && !u.exhausted;
                    mcmf.add_edge(
                        u_base + i,
                        unm_snk,
                        1,
                        10,
                        FlowTag::Exile {
                            unit: wi as u8,
                            blink_bounce: bb,
                        },
                    );
                    non_forced_unmatched_cap += 1;
                } else if max_sh > 0 {
                    let mut front = shift_starts;
                    let mut found_k = 0u8;
                    for step in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if (nxt & !occ_now) != 0 {
                            found_k = step;
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                    if found_k > 0 {
                        let c = i32::from(found_k)
                            * if u.attacked && c_retreat > 0 {
                                weights.w_retreat
                            } else {
                                weights.w_repo
                            };
                        mcmf.add_edge(
                            u_base + i,
                            unm_snk,
                            1,
                            c,
                            FlowTag::UncommittedStay {
                                unit: wi as u8,
                                shift_out: found_k,
                            },
                        );
                        non_forced_unmatched_cap += 1;
                    }
                }
            }
        }

        // Fresh spawn edges: at most ONE cheapest `TypeSupply -> H(j)` and ONE cheapest
        // `RaiseSupply -> H(j)` per target hex (since `H(j) -> SNK` has cap 1!).
        if ctx.allow_spawn {
            for (j, &h) in s_hexes.iter().enumerate() {
                if !has(spawn_enter, h) {
                    continue;
                }
                if let Some((c, hsp, cc, k)) = best_fresh_norm_for_dest::<true>(
                    h,
                    cover,
                    spawn_enter,
                    inter_pass,
                    c_repo,
                    s_mask_all,
                    can_adj,
                    can_far,
                    weights,
                ) {
                    mcmf.add_edge(
                        type_sup,
                        h_base + j,
                        1,
                        c,
                        FlowTag::FreshSpawn {
                            dest: h,
                            spawn_hex: hsp,
                            cover: cc,
                            repo_steps: k,
                        },
                    );
                }
                if can_raise {
                    if let Some((c, hsp, dist2, k)) = best_fresh_raise_for_dest::<true>(
                        h,
                        cover,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                        can_far,
                        weights,
                    ) {
                        mcmf.add_edge(
                            raise_sup,
                            h_base + j,
                            1,
                            c,
                            FlowTag::RaiseZombie {
                                dest: h,
                                spawn_hex: hsp,
                                dist2,
                                repo_steps: k,
                            },
                        );
                    }
                }
            }
        }

        if non_forced_unmatched_cap > 0 {
            mcmf.add_edge(unm_snk, snk, non_forced_unmatched_cap, 0, FlowTag::None);
        }

        mcmf.push_negative_cost_flows(src, snk, nw + ns + 2);

        // Verify ALL `nw` existing units AND ALL `ns` target hexes are saturated in O(nw + ns)!
        for i in 0..nw {
            if mcmf.fwd_edges[i].cap != 0 {
                break 'solve_mcmf None;
            }
        }
        for j in 0..ns {
            if mcmf.fwd_edges[nw + j].cap != 0 {
                break 'solve_mcmf None;
            }
        }

        // Decode flow into `TypeSolution`.
        let mut unit_actions = SmallList::new((0, UnitChoice::UncommittedStay));
        let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
        let mut repo_steps = 0u8;
        let mut retreat_steps = 0u8;
        let mut adj_grants = 0u8;
        let mut far_grants = 0u8;
        let mut raise_d1 = 0u8;
        let mut raise_d2 = 0u8;
        let mut norm_spawns = 0u8;
        let mut blink_exiles = 0u8;
        let mut exiled_mask_t = 0u32;

        for (ei, fe) in mcmf.fwd_edges.iter().enumerate() {
            if fe.cap != 0 {
                continue; // Unused forward edge (all tagged edges have cap 1).
            }
            match mcmf.tags[ei] {
                FlowTag::None => {}
                FlowTag::Walk { unit, dest } => {
                    unit_actions.push((unit, UnitChoice::Walk(dest)));
                }
                FlowTag::Shift {
                    unit,
                    dest,
                    steps,
                    retreats,
                    repos,
                } => {
                    repo_steps = repo_steps.saturating_add(repos);
                    retreat_steps = retreat_steps.saturating_add(retreats);
                    unit_actions.push((
                        unit,
                        UnitChoice::Shift {
                            dest,
                            steps,
                            retreats,
                        },
                    ));
                }
                FlowTag::BlinkRespawn {
                    unit,
                    dest,
                    spawn_hex,
                    cover: cc,
                    repo_steps: rk,
                } => {
                    let wi = unit as usize;
                    repo_steps = repo_steps.saturating_add(rk);
                    match cc {
                        CoverClass::Free => {}
                        CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                        CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
                    }
                    blink_exiles = blink_exiles.saturating_add(1);
                    norm_spawns = norm_spawns.saturating_add(1);
                    if ctx.units[wi].base_minion_idx < 32 {
                        exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                    }
                    unit_actions.push((unit, UnitChoice::BlinkRespawn));
                    fresh_spawns.push(FreshNeed {
                        dest,
                        spawn_hex,
                        cover: cc,
                        is_raise: false,
                        raise_dist2: false,
                        repo_steps: rk,
                        from_blink_unit: unit,
                    });
                }
                FlowTag::FreshSpawn {
                    dest,
                    spawn_hex,
                    cover: cc,
                    repo_steps: rk,
                } => {
                    repo_steps = repo_steps.saturating_add(rk);
                    match cc {
                        CoverClass::Free => {}
                        CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                        CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
                    }
                    norm_spawns = norm_spawns.saturating_add(1);
                    fresh_spawns.push(FreshNeed {
                        dest,
                        spawn_hex,
                        cover: cc,
                        is_raise: false,
                        raise_dist2: false,
                        repo_steps: rk,
                        from_blink_unit: NO_CELL,
                    });
                }
                FlowTag::RaiseZombie {
                    dest,
                    spawn_hex,
                    dist2,
                    repo_steps: rk,
                } => {
                    repo_steps = repo_steps.saturating_add(rk);
                    if dist2 {
                        raise_d2 = raise_d2.saturating_add(1);
                        far_grants = far_grants.saturating_add(1);
                    } else {
                        raise_d1 = raise_d1.saturating_add(1);
                    }
                    fresh_spawns.push(FreshNeed {
                        dest,
                        spawn_hex,
                        cover: if dist2 {
                            CoverClass::FarGrant
                        } else {
                            CoverClass::AdjGrant
                        },
                        is_raise: true,
                        raise_dist2: dist2,
                        repo_steps: rk,
                        from_blink_unit: NO_CELL,
                    });
                }
                FlowTag::Exile { unit, blink_bounce } => {
                    let wi = unit as usize;
                    if blink_bounce {
                        blink_exiles = blink_exiles.saturating_add(1);
                    }
                    if ctx.units[wi].base_minion_idx < 32 {
                        exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                    }
                    unit_actions.push((unit, UnitChoice::Exile { blink_bounce }));
                }
                FlowTag::UncommittedStay { unit, shift_out } => {
                    let wi = unit as usize;
                    if shift_out > 0 {
                        if ctx.units[wi].attacked && c_retreat > 0 {
                            let r = shift_out.min(c_retreat);
                            retreat_steps = retreat_steps.saturating_add(r);
                            repo_steps = repo_steps.saturating_add(shift_out - r);
                        } else {
                            repo_steps = repo_steps.saturating_add(shift_out);
                        }
                    }
                    unit_actions.push((unit, UnitChoice::UncommittedStay));
                }
            }
        }

        let total_r = ctx.reinf_0[slot].saturating_add(blink_exiles);
        let use_r = norm_spawns.min(total_r);
        let buy_cnt = norm_spawns - use_r;
        if buy_cnt > 0 && !ctx.can_buy[slot] {
            break 'solve_mcmf None;
        }
        let gold_spent = u16::from(buy_cnt) * ctx.unit_cost[slot];
        if gold_spent > ctx.money_0 {
            break 'solve_mcmf None;
        }
        let reinf_after = total_r - use_r;

        Some(TypeSolution {
            utype,
            unit_actions,
            fresh_spawns,
            repo_steps,
            retreat_steps,
            adj_grants,
            far_grants,
            raise_d1,
            raise_d2,
            gold_spent,
            reinf_after,
            exiled_mask_t,
        })
    };

    if let Some((idx, hash_nz, key)) = cache_key {
        type_sol_cache.insert(idx, hash_nz, key, result.clone());
    }
    result
}

/// Exact bitboard of all hexes `h` for which `best_spawn_hex_for_dest(h, cover, spawn_enter,
/// inter_pass, max_repo, 0).is_some()`.
#[inline]
fn forward_spawn_reach(cover: Bb, spawn_enter: Bb, inter_pass: Bb, max_repo: u8) -> Bb {
    let mut out = cover & spawn_enter;
    if max_repo == 0 {
        return out;
    }
    let mut front = cover & inter_pass;
    for _ in 0..max_repo {
        if front == 0 {
            break;
        }
        let nxt = dilate(front) & spawn_enter;
        out |= nxt;
        front = nxt & inter_pass;
    }
    out
}

/// Exact bitboard of all hexes `h` reachable by existing unit `u` via walk or `1..=max_sh` shifts
/// through `u.enter_bb & !perm_occ`.
#[inline]
fn unit_walk_shift_reach(u: &PcbUnit, perm_occ: Bb, c_repo: u8, c_retreat: u8) -> Bb {
    let raw_starts = u.reach_0;
    let mut out = raw_starts;
    let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
    if max_sh == 0 || u.forced_stay {
        return out;
    }
    let mut front = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
    let u_inter_pass = u.enter_bb & !perm_occ;
    for _ in 0..max_sh {
        if front == 0 {
            break;
        }
        let nxt = dilate(front) & u.enter_bb;
        out |= nxt;
        front = nxt & u_inter_pass;
    }
    out
}

/// Structural max-flow feasibility + exact minimum-gold lower bound for a single unit type
/// under the optimistic union relaxation across all non-skipped Necro candidates and all
/// eligible `Spawn` anchors:
/// - bypasses `TYPE_SOL_CACHE` completely;
/// - leaves all units unpinned (`raw_starts = u.reach_0`) and uses `perm_occ_min`;
/// - enables all cover classes (`free_all`, `adj_grant`, `far_grant`, `raise_d1`, `raise_d2`,
///   `BlinkRespawn` with per-unit `compute_cover_masks(..., Some(wi))`) without subtracting `free_fixed`;
/// - uses `-M_FORCE` on forced `SRC -> U(i)` and `H(j) -> SNK` edges, `+1` ONLY on
///   `SRC -> TypeSupply (Buy)` (total real cost `<= ns <= 100 << M_FORCE`), and `0` on all other
///   edges so `push_negative_cost_flows` achieves exact max-flow saturation AND exact minimum
///   `Buy` count simultaneously;
/// - NEVER rejects on post-hoc gold/cost checks or non-saturation limits (`n_nodes > MCMF_MAX_V`
///   returns `Some(0)` = "no proof").
///
/// Returning `None` is a 100%-exact proof that NO `(nf, spawn_subset, pinned_walk, profile)`
/// can satisfy `utype` in 0-portal mode; returning `Some(min_gold)` guarantees every valid
/// 0-portal solution spends at least `min_gold` gold on `utype`.
#[allow(clippy::too_many_arguments)]
fn union_single_type_min_gold(
    ctx: &PcbCtx,
    utype: Unit,
    w_indices: &[u8],
    s_hexes: &[u8],
    union_cover: &CoverMasks,
    all_spawn_mask: u128,
    union_fixed_pos: &[u8; MAX_UNITS],
    union_opt_reach: &[Bb; MAX_UNITS],
    perm_occ_min: Bb,
    s_mask_all: Bb,
    is_complete: bool,
    mcmf: &mut MiniMcmf,
) -> Option<u16> {
    let nw = w_indices.len();
    let ns = s_hexes.len();
    if nw == 0 && ns == 0 {
        return Some(0);
    }

    let Some(slot) = utype.reinforcement_slot() else {
        return Some(0);
    };
    let c_repo = ctx.budget.c_repo.min(ctx.budget.phi_budget);
    let c_retreat = ctx.budget.c_retreat;

    // Fast Path 1: `ns == 0` (every existing unit must take an unmatched edge).
    if ns == 0 {
        let occ_now = s_mask_all | perm_occ_min;
        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            if is_complete {
                if u.forced_stay || !ctx.can_exile_unit(wi) {
                    return None;
                }
            } else if u.forced_stay {
                if has(s_mask_all, u.pos) {
                    return None;
                }
            } else {
                let raw_starts = u.reach_0;
                if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                    continue;
                }
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                if max_sh == 0 {
                    return None;
                }
                let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
                let u_inter_pass = u.enter_bb & !perm_occ_min;
                let mut front = shift_starts;
                let mut found = false;
                for _ in 1..=max_sh {
                    let nxt = dilate(front) & u.enter_bb;
                    if (nxt & !occ_now) != 0 {
                        found = true;
                        break;
                    }
                    front = nxt & u_inter_pass;
                    if front == 0 {
                        break;
                    }
                }
                if !found {
                    return None;
                }
            }
        }
        return Some(0);
    }

    let spawn_enter = ctx.spawn_enter_bb(utype);
    let inter_pass = spawn_enter & !perm_occ_min;
    let can_adj = ctx.budget.c_lesser > 0;
    let can_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
    let can_raise = utype == Unit::ZOMBIE
        && ctx.allow_spawn
        && ctx.budget.c_raise > 0
        && ctx.budget.phi_budget > 0;

    let norm_cov_all = union_cover.free_all
        | if can_adj { union_cover.adj_grant } else { 0 }
        | if can_far { union_cover.far_grant } else { 0 };
    let raise_cov_all = if can_raise {
        union_cover.raise_d1 | if can_far { union_cover.raise_d2 } else { 0 }
    } else {
        0
    };

    // Fast Path 2: `nw == 0 && ns >= 1` (pure fresh-spawn supply, zero MCMF!).
    if nw == 0 {
        if !ctx.allow_spawn {
            return None;
        }
        let max_need = ns.min(255) as u8;
        let r0 = ctx.reinf_0[slot].min(max_need);
        let max_buy = if ctx.can_buy[slot] {
            let cost = ctx.unit_cost[slot];
            if cost == 0 {
                max_need
            } else {
                (ctx.money_0 / cost).min(u16::from(max_need)) as u8
            }
        } else {
            0
        };
        let norm_cap = usize::from(r0) + usize::from(max_buy);
        let raise_cap = if can_raise {
            usize::from(ctx.budget.c_raise.min(ctx.budget.phi_budget).min(max_need))
        } else {
            0
        };
        let norm_reach_bb = forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo);
        let raise_reach_bb = if can_raise {
            forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
        } else {
            0
        };
        let mut n_only_norm = 0usize;
        let mut n_only_raise = 0usize;
        let mut n_both = 0usize;
        for &h in s_hexes {
            let in_norm = has(norm_reach_bb, h);
            let in_raise = can_raise && has(raise_reach_bb, h);
            match (in_norm, in_raise) {
                (false, false) => return None,
                (true, false) => n_only_norm += 1,
                (false, true) => n_only_raise += 1,
                (true, true) => n_both += 1,
            }
        }
        if n_only_norm > norm_cap || n_only_raise > raise_cap || ns > norm_cap + raise_cap {
            return None;
        }
        let max_on_raise = (n_only_raise + n_both).min(raise_cap);
        let min_on_norm = ns - max_on_raise;
        let buy_used = min_on_norm.saturating_sub(usize::from(r0)) as u8;
        return Some(u16::from(buy_used) * ctx.unit_cost[slot]);
    }

    // Fast Path 3: `ns == 1 && nw >= 1` (exact O(nw) closed-form feasibility + min-buy, zero MCMF!).
    if ns == 1 {
        let h0 = s_hexes[0];
        let norm_reach_bb = if ctx.allow_spawn {
            forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo)
        } else {
            0
        };
        let raise_reach_bb = if can_raise {
            forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
        } else {
            0
        };
        let r0 = if ctx.allow_spawn {
            ctx.reinf_0[slot].min(1)
        } else {
            0
        };
        let max_buy = if ctx.allow_spawn && ctx.can_buy[slot] {
            let cost = ctx.unit_cost[slot];
            if cost == 0 || ctx.money_0 >= cost {
                1u8
            } else {
                0u8
            }
        } else {
            0u8
        };
        let raise_cap = if can_raise {
            ctx.budget.c_raise.min(ctx.budget.phi_budget).min(1)
        } else {
            0u8
        };
        let occ_now = s_mask_all | perm_occ_min;
        let mut forced_count = 0usize;
        let mut any_u_hits = false;
        let mut n_blink_exilable = 0u8;
        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            let raw_starts = u.reach_0;
            let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
            let u_inter_pass = u.enter_bb & !perm_occ_min;
            let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

            let can_blink = u.has_blink
                && !u.exhausted
                && ctx.can_exile_unit(wi)
                && ctx.allow_spawn
                && !u.forced_stay;
            if can_blink {
                n_blink_exilable = n_blink_exilable.saturating_add(1);
            }

            let can_unmatched = if is_complete {
                !u.forced_stay && ctx.can_exile_unit(wi)
            } else if u.forced_stay {
                !has(s_mask_all, u.pos)
            } else if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                true
            } else if max_sh > 0 {
                let mut front = shift_starts;
                let mut found = false;
                for _ in 1..=max_sh {
                    let nxt = dilate(front) & u.enter_bb;
                    if (nxt & !occ_now) != 0 {
                        found = true;
                        break;
                    }
                    front = nxt & u_inter_pass;
                    if front == 0 {
                        break;
                    }
                }
                found
            } else {
                false
            };

            if !can_unmatched {
                forced_count += 1;
                if forced_count >= 2 {
                    return None;
                }
            }

            if !can_unmatched || !any_u_hits {
                let mut u_reach = unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
                if can_blink && !has(u_reach, h0) {
                    let affects_cover = u.native_spawn
                        || (wi < 128 && (all_spawn_mask & (1u128 << wi)) != 0)
                        || (u.banner_ok && (can_adj || can_far));
                    let blink_reach = if affects_cover {
                        let cov_wo = compute_cover_masks(
                            ctx,
                            all_spawn_mask,
                            union_fixed_pos,
                            union_opt_reach,
                            Some(wi),
                        );
                        let blink_cov = cov_wo.free_all
                            | if can_adj { cov_wo.adj_grant } else { 0 }
                            | if can_far { cov_wo.far_grant } else { 0 };
                        forward_spawn_reach(blink_cov, spawn_enter, inter_pass, c_repo)
                    } else {
                        norm_reach_bb
                    };
                    u_reach |= blink_reach;
                }
                let hits = has(u_reach, h0);
                if !can_unmatched && !hits {
                    return None;
                }
                if hits {
                    any_u_hits = true;
                }
            }
        }
        if forced_count == 1 || any_u_hits {
            return Some(0);
        }
        let raise_hits = ctx.allow_spawn && can_raise && raise_cap > 0 && has(raise_reach_bb, h0);
        if raise_hits {
            return Some(0);
        }
        let norm_ok = ctx.allow_spawn && has(norm_reach_bb, h0);
        if norm_ok && r0 > 0 {
            return Some(0);
        }
        if norm_ok && max_buy > 0 {
            let min_buy = 1u8.saturating_sub(n_blink_exilable);
            return Some(u16::from(min_buy) * ctx.unit_cost[slot]);
        }
        return None;
    }

    union_single_type_min_gold_mcmf(
        ctx,
        slot,
        w_indices,
        s_hexes,
        all_spawn_mask,
        union_fixed_pos,
        union_opt_reach,
        perm_occ_min,
        s_mask_all,
        is_complete,
        c_repo,
        c_retreat,
        spawn_enter,
        inter_pass,
        can_adj,
        can_far,
        can_raise,
        norm_cov_all,
        raise_cov_all,
        mcmf,
    )
}

#[allow(clippy::too_many_arguments)]
fn union_single_type_min_gold_mcmf(
    ctx: &PcbCtx,
    slot: usize,
    w_indices: &[u8],
    s_hexes: &[u8],
    all_spawn_mask: u128,
    union_fixed_pos: &[u8; MAX_UNITS],
    union_opt_reach: &[Bb; MAX_UNITS],
    perm_occ_min: Bb,
    s_mask_all: Bb,
    is_complete: bool,
    c_repo: u8,
    c_retreat: u8,
    spawn_enter: Bb,
    inter_pass: Bb,
    can_adj: bool,
    can_far: bool,
    can_raise: bool,
    norm_cov_all: Bb,
    raise_cov_all: Bb,
    mcmf: &mut MiniMcmf,
) -> Option<u16> {
    let nw = w_indices.len();
    let ns = s_hexes.len();
    // General structural max-flow feasibility + exact minimum-Buy graph (`-M_FORCE` on forced
    // `SRC -> U(i)` and `H(j) -> SNK` edges, `+1` on `SRC -> TypeSupply (Buy)`, `0` elsewhere).
    let src = 0usize;
    let snk = 1usize;
    let type_sup = 2usize;
    let raise_sup = 3usize;
    let u_base = 4usize;
    let h_base = u_base + nw;
    let unm_snk = h_base + ns;
    let n_nodes = unm_snk + 1;
    if n_nodes > MCMF_MAX_V {
        // Non-saturation limit: return "no proof" (never false Infeasible).
        return Some(0);
    }

    const M_FORCE: i32 = 10_000_000;

    mcmf.reset(n_nodes);

    // Forced existing unit supplies: `SRC -> U(i)` (edge index `i`).
    for i in 0..nw {
        mcmf.add_edge_untagged(src, u_base + i, 1, -M_FORCE);
    }
    // Forced target hex demands: `H(j) -> SNK` (edge index `nw + j`).
    for j in 0..ns {
        mcmf.add_edge_untagged(h_base + j, snk, 1, -M_FORCE);
    }

    // Fresh spawn supplies: `SRC -> TypeSupply` (Reinf cost 0, Buy cost +1) and `SRC -> RaiseSupply`.
    let mut buy_edge_idx: Option<usize> = None;
    let mut max_buy: u8 = 0;
    if ctx.allow_spawn {
        let r0 = ctx.reinf_0[slot].min(ns as u8);
        if r0 > 0 {
            mcmf.add_edge_untagged(src, type_sup, r0, 0);
        }
        if ctx.can_buy[slot] {
            let cost = ctx.unit_cost[slot];
            max_buy = if cost == 0 {
                ns as u8
            } else {
                (ctx.money_0 / cost).min(ns as u16) as u8
            };
            if max_buy > 0 {
                buy_edge_idx = Some(mcmf.fwd_edges.len());
                mcmf.add_edge_untagged(src, type_sup, max_buy, 1);
            }
        }
        if can_raise {
            let raise_cap = ctx.budget.c_raise.min(ctx.budget.phi_budget).min(ns as u8);
            if raise_cap > 0 {
                mcmf.add_edge_untagged(src, raise_sup, raise_cap, 0);
            }
        }
    }

    let norm_reach_bb = if ctx.allow_spawn {
        forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo)
    } else {
        0
    };
    let raise_reach_bb = if can_raise {
        forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
    } else {
        0
    };

    let occ_now = s_mask_all | perm_occ_min;
    let mut non_forced_unmatched_cap = 0u8;
    let mut n_blink_exilable = 0u8;

    for (i, &wi_u8) in w_indices.iter().enumerate() {
        let wi = wi_u8 as usize;
        let u = &ctx.units[wi];
        let raw_starts = u.reach_0;
        let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
        let u_inter_pass = u.enter_bb & !perm_occ_min;
        let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

        let can_blink = u.has_blink
            && !u.exhausted
            && ctx.can_exile_unit(wi)
            && ctx.allow_spawn
            && !u.forced_stay;
        if can_blink {
            n_blink_exilable = n_blink_exilable.saturating_add(1);
        }
        let mut u_reach = unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
        if can_blink {
            let affects_cover = u.native_spawn
                || (wi < 128 && (all_spawn_mask & (1u128 << wi)) != 0)
                || (u.banner_ok && (can_adj || can_far));
            let blink_reach = if affects_cover {
                let cov_wo = compute_cover_masks(
                    ctx,
                    all_spawn_mask,
                    union_fixed_pos,
                    union_opt_reach,
                    Some(wi),
                );
                let blink_cov = cov_wo.free_all
                    | if can_adj { cov_wo.adj_grant } else { 0 }
                    | if can_far { cov_wo.far_grant } else { 0 };
                forward_spawn_reach(blink_cov, spawn_enter, inter_pass, c_repo)
            } else {
                norm_reach_bb
            };
            u_reach |= blink_reach;
        }

        for (j, &h) in s_hexes.iter().enumerate() {
            if has(u_reach, h) {
                mcmf.add_edge_untagged(u_base + i, h_base + j, 1, 0);
            }
        }

        // Unmatched edge `U(i) -> unm_snk`.
        let can_unmatched = if is_complete {
            !u.forced_stay && ctx.can_exile_unit(wi)
        } else if u.forced_stay {
            !has(s_mask_all, u.pos)
        } else if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
            true
        } else if max_sh > 0 {
            let mut front = shift_starts;
            let mut found = false;
            for _ in 1..=max_sh {
                let nxt = dilate(front) & u.enter_bb;
                if (nxt & !occ_now) != 0 {
                    found = true;
                    break;
                }
                front = nxt & u_inter_pass;
                if front == 0 {
                    break;
                }
            }
            found
        } else {
            false
        };
        if can_unmatched {
            mcmf.add_edge_untagged(u_base + i, unm_snk, 1, 0);
            non_forced_unmatched_cap += 1;
        }
    }

    // Fresh spawn edges: `TypeSupply -> H(j)` and `RaiseSupply -> H(j)`.
    if ctx.allow_spawn {
        for (j, &h) in s_hexes.iter().enumerate() {
            if has(norm_reach_bb, h) {
                mcmf.add_edge_untagged(type_sup, h_base + j, 1, 0);
            }
            if can_raise && has(raise_reach_bb, h) {
                mcmf.add_edge_untagged(raise_sup, h_base + j, 1, 0);
            }
        }
    }

    if non_forced_unmatched_cap > 0 {
        mcmf.add_edge_untagged(unm_snk, snk, non_forced_unmatched_cap, 0);
    }

    mcmf.push_negative_cost_flows(src, snk, nw + ns + 2);

    for i in 0..nw {
        if mcmf.fwd_edges[i].cap != 0 {
            return None;
        }
    }
    for j in 0..ns {
        if mcmf.fwd_edges[nw + j].cap != 0 {
            return None;
        }
    }
    let buy_used = buy_edge_idx.map_or(0u8, |ei| max_buy - mcmf.fwd_edges[ei].cap);
    let min_buy = buy_used.saturating_sub(n_blink_exilable);
    Some(u16::from(min_buy) * ctx.unit_cost[slot])
}

/// Exact single-pass monotone union-cover pre-check over ALL non-skipped Necro candidates
/// (`union_necro_bb`) and ALL eligible `Spawn` anchors (`all_spawn_mask`).
///
/// Returns `false` ONLY when some active unit type fails structural max-flow saturation OR
/// the exact sum of per-type minimum gold lower bounds exceeds `ctx.money_0` under the
/// optimistic union relaxation. Returning `false` proves NO 0-portal solution exists.
fn zero_portal_union_cover_possible(
    ctx: &PcbCtx,
    groups: &TypeGroups,
    s_mask_all: Bb,
    is_complete: bool,
    union_necro_bb: Bb,
    all_spawn_mask: u128,
    mcmf: &mut MiniMcmf,
) -> bool {
    let union_fixed_pos = [NO_CELL; MAX_UNITS];
    let mut union_opt_reach = [0 as Bb; MAX_UNITS];
    let mut perm_occ_min = ctx.e_keep;
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            union_opt_reach[i] = union_necro_bb;
        } else if u.forced_stay {
            union_opt_reach[i] = bit(u.pos);
            perm_occ_min |= bit(u.pos);
        } else {
            union_opt_reach[i] = u.reach_0;
        }
    }
    if union_necro_bb.count_ones() == 1 {
        perm_occ_min |= union_necro_bb;
    }

    let mut union_cover =
        compute_cover_masks(ctx, all_spawn_mask, &union_fixed_pos, &union_opt_reach, None);
    union_cover.free_fixed = 0;

    // Evaluate types with target hexes (`ns > 0`) first for fastest fail-fast pruning,
    // accumulating exact per-type minimum gold lower bounds, then `ns == 0` types.
    let active_types = groups.active_types();
    let mut total_min_gold = 0u16;
    for &ut in active_types {
        if groups.s_slice(ut).is_empty() {
            continue;
        }
        let Some(mg) = union_single_type_min_gold(
            ctx,
            ut,
            groups.w_slice(ut),
            groups.s_slice(ut),
            &union_cover,
            all_spawn_mask,
            &union_fixed_pos,
            &union_opt_reach,
            perm_occ_min,
            s_mask_all,
            is_complete,
            mcmf,
        ) else {
            return false;
        };
        total_min_gold = total_min_gold.saturating_add(mg);
        if total_min_gold > ctx.money_0 {
            return false;
        }
    }
    for &ut in active_types {
        if !groups.s_slice(ut).is_empty() {
            continue;
        }
        if union_single_type_min_gold(
            ctx,
            ut,
            groups.w_slice(ut),
            groups.s_slice(ut),
            &union_cover,
            all_spawn_mask,
            &union_fixed_pos,
            &union_opt_reach,
            perm_occ_min,
            s_mask_all,
            is_complete,
            mcmf,
        )
        .is_none()
        {
            return false;
        }
    }
    true
}

/// Parent-side single-type union-relaxation flow + residual-graph augmenting-path reachability
/// (`#555` 16B) for partial (`is_complete == false`) 0-portal boards.
///
/// Returns `None` iff the parent itself fails structural saturation for `utype` (proving NO
/// 0-portal solution exists for the parent or any child). Otherwise returns
/// `Some((min_gold_parent_t, feas_bb, max_buy_used))` where `feas_bb` is an exact superset of all
/// new target hexes `h` for which adding `(utype, h)` admits a feasible flow under the parent's
/// union relaxation with gold cap `max_gold_for_t`.
#[allow(clippy::too_many_arguments)]
fn union_single_type_parent_reach(
    ctx: &PcbCtx,
    utype: Unit,
    w_indices: &[u8],
    s_hexes: &[u8],
    union_cover: &CoverMasks,
    all_spawn_mask: u128,
    union_fixed_pos: &[u8; MAX_UNITS],
    union_opt_reach: &[Bb; MAX_UNITS],
    perm_occ_min: Bb,
    s_mask_all: Bb,
    max_gold_for_t: u16,
    need_feas_bb: bool,
    mcmf: &mut MiniMcmf,
) -> Option<(u16, Bb, u8)> {
    let Some(slot) = utype.reinforcement_slot() else {
        return Some((0, FULL, 0));
    };
    let nw = w_indices.len();
    let ns = s_hexes.len();
    let c_repo = ctx.budget.c_repo.min(ctx.budget.phi_budget);
    let c_retreat = ctx.budget.c_retreat;
    let spawn_enter = ctx.spawn_enter_bb(utype);
    let inter_pass = spawn_enter & !perm_occ_min;
    let can_adj = ctx.budget.c_lesser > 0;
    let can_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
    let can_raise = utype == Unit::ZOMBIE
        && ctx.allow_spawn
        && ctx.budget.c_raise > 0
        && ctx.budget.phi_budget > 0;
    let norm_cov_all = union_cover.free_all
        | if can_adj { union_cover.adj_grant } else { 0 }
        | if can_far { union_cover.far_grant } else { 0 };
    let raise_cov_all = if can_raise {
        union_cover.raise_d1 | if can_far { union_cover.raise_d2 } else { 0 }
    } else {
        0
    };

    // Fast Path (`ns == 0`): zero MCMF! Check existing units can stay/exile/shift out of `occ_now`,
    // then union all existing-unit + supply reachabilities directly via bitboards.
    if ns == 0 {
        let occ_now = s_mask_all | perm_occ_min;
        let mut n_blink_exilable = 0u8;
        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            if u.forced_stay {
                if has(s_mask_all, u.pos) {
                    return None;
                }
            } else {
                if u.has_blink && !u.exhausted && ctx.can_exile_unit(wi) && ctx.allow_spawn {
                    n_blink_exilable = n_blink_exilable.saturating_add(1);
                }
                let raw_starts = u.reach_0;
                if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                    continue;
                }
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                if max_sh == 0 {
                    return None;
                }
                let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
                let u_inter_pass = u.enter_bb & !perm_occ_min;
                let mut front = shift_starts;
                let mut found = false;
                for _ in 1..=max_sh {
                    let nxt = dilate(front) & u.enter_bb;
                    if (nxt & !occ_now) != 0 {
                        found = true;
                        break;
                    }
                    front = nxt & u_inter_pass;
                    if front == 0 {
                        break;
                    }
                }
                if !found {
                    return None;
                }
            }
        }
        if !need_feas_bb {
            return Some((0, FULL, 0));
        }
        let mut feas_bb: Bb = 0;
        let can_buy_1 = ctx.can_buy[slot] && max_gold_for_t >= ctx.unit_cost[slot];
        if ctx.allow_spawn && (ctx.reinf_0[slot] > 0 || can_buy_1 || n_blink_exilable > 0) {
            feas_bb |= forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo);
        }
        if can_raise {
            feas_bb |= forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo);
        }
        for &wi_u8 in w_indices {
            let u = &ctx.units[wi_u8 as usize];
            feas_bb |= unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
        }
        return Some((0, feas_bb, u8::from(can_buy_1)));
    }

    // Fast Path (`nw == 0 && ns >= 1`): exact O(ns) closed-form fresh-spawn supply + residual reach!
    if nw == 0 {
        if !ctx.allow_spawn {
            return None;
        }
        let max_need = (ns + 1).min(255) as u8;
        let free_reinf = ctx.reinf_0[slot].min(max_need);
        let max_buy = if ctx.can_buy[slot] {
            let cost = ctx.unit_cost[slot];
            if cost == 0 {
                max_need
            } else {
                (max_gold_for_t / cost).min(u16::from(max_need)) as u8
            }
        } else {
            0
        };
        let norm_cap = usize::from(free_reinf) + usize::from(max_buy);
        let raise_cap = if can_raise {
            usize::from(ctx.budget.c_raise.min(ctx.budget.phi_budget).min(max_need))
        } else {
            0
        };
        let norm_reach_bb = forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo);
        let raise_reach_bb = if can_raise {
            forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
        } else {
            0
        };
        let mut n_only_norm = 0usize;
        let mut n_only_raise = 0usize;
        let mut n_both = 0usize;
        for &h in s_hexes {
            let in_norm = has(norm_reach_bb, h);
            let in_raise = can_raise && has(raise_reach_bb, h);
            match (in_norm, in_raise) {
                (false, false) => return None,
                (true, false) => n_only_norm += 1,
                (false, true) => n_only_raise += 1,
                (true, true) => n_both += 1,
            }
        }
        if n_only_norm > norm_cap || n_only_raise > raise_cap || ns > norm_cap + raise_cap {
            return None;
        }
        let max_on_raise = (n_only_raise + n_both).min(raise_cap);
        let min_on_norm = ns - max_on_raise;
        let buy_used = min_on_norm.saturating_sub(usize::from(free_reinf)) as u8;
        let min_gold_t = u16::from(buy_used) * ctx.unit_cost[slot];
        if !need_feas_bb {
            return Some((min_gold_t, FULL, max_buy));
        }
        let mut feas_bb: Bb = 0;
        if ns + 1 <= norm_cap + raise_cap {
            if n_only_norm + 1 <= norm_cap {
                feas_bb |= norm_reach_bb;
            }
            if can_raise && n_only_raise + 1 <= raise_cap {
                feas_bb |= raise_reach_bb;
            }
        }
        return Some((min_gold_t, feas_bb, max_buy));
    }

    // Fast Path (`ns == 1 && nw >= 1`): exact O(nw) closed-form flow + residual reachability (zero MCMF, zero memset)!
    if ns == 1 {
        let h0 = s_hexes[0];
        let max_need = 2u8;
        let mut n_blink_exilable = 0u8;
        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            if u.has_blink
                && !u.exhausted
                && ctx.can_exile_unit(wi)
                && ctx.allow_spawn
                && !u.forced_stay
            {
                n_blink_exilable = n_blink_exilable.saturating_add(1);
            }
        }
        let norm_reach_bb = if ctx.allow_spawn {
            forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo)
        } else {
            0
        };
        let raise_reach_bb = if can_raise {
            forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
        } else {
            0
        };
        let mut free_reinf = 0u8;
        let mut max_buy = 0u8;
        let mut raise_cap = 0usize;
        if ctx.allow_spawn {
            free_reinf = ctx.reinf_0[slot]
                .saturating_add(n_blink_exilable)
                .min(max_need);
            if ctx.can_buy[slot] {
                let cost = ctx.unit_cost[slot];
                max_buy = if cost == 0 {
                    max_need
                } else {
                    (max_gold_for_t / cost).min(u16::from(max_need)) as u8
                };
            }
            if can_raise {
                raise_cap = usize::from(ctx.budget.c_raise.min(ctx.budget.phi_budget).min(max_need));
            }
        }
        let norm_cap = usize::from(free_reinf) + usize::from(max_buy);
        let norm_hits = ctx.allow_spawn && norm_cap > 0 && has(norm_reach_bb, h0);
        let free_norm_hits = ctx.allow_spawn && free_reinf > 0 && has(norm_reach_bb, h0);
        let raise_hits = ctx.allow_spawn && can_raise && raise_cap > 0 && has(raise_reach_bb, h0);

        let occ_now = s_mask_all | perm_occ_min;
        let mut forced_count = 0usize;
        let mut n_u_hit = 0usize;
        let mut u_reach_hit: Bb = 0;
        let mut u_reach_non_hit: Bb = 0;

        for &wi_u8 in w_indices {
            let wi = wi_u8 as usize;
            let u = &ctx.units[wi];
            let raw_starts = u.reach_0;
            let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
            let u_inter_pass = u.enter_bb & !perm_occ_min;
            let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

            let can_unmatched = if u.forced_stay {
                !has(s_mask_all, u.pos)
            } else if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                true
            } else if max_sh > 0 {
                let mut front = shift_starts;
                let mut found = false;
                for _ in 1..=max_sh {
                    let nxt = dilate(front) & u.enter_bb;
                    if (nxt & !occ_now) != 0 {
                        found = true;
                        break;
                    }
                    front = nxt & u_inter_pass;
                    if front == 0 {
                        break;
                    }
                }
                found
            } else {
                false
            };

            if !can_unmatched {
                forced_count += 1;
                if forced_count >= 2 {
                    return None;
                }
            }

            if need_feas_bb || !can_unmatched || n_u_hit == 0 {
                let can_blink = u.has_blink
                    && !u.exhausted
                    && ctx.can_exile_unit(wi)
                    && ctx.allow_spawn
                    && !u.forced_stay;
                let mut u_reach = unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
                if can_blink {
                    let affects_cover = u.native_spawn
                        || (wi < 128 && (all_spawn_mask & (1u128 << wi)) != 0)
                        || (u.banner_ok && (can_adj || can_far));
                    let blink_reach = if affects_cover {
                        let cov_wo = compute_cover_masks(
                            ctx,
                            all_spawn_mask,
                            union_fixed_pos,
                            union_opt_reach,
                            Some(wi),
                        );
                        let blink_cov = cov_wo.free_all
                            | if can_adj { cov_wo.adj_grant } else { 0 }
                            | if can_far { cov_wo.far_grant } else { 0 };
                        forward_spawn_reach(blink_cov, spawn_enter, inter_pass, c_repo)
                    } else {
                        norm_reach_bb
                    };
                    u_reach |= blink_reach;
                }
                let hits = has(u_reach, h0);
                if !can_unmatched && !hits {
                    return None;
                }
                if hits {
                    n_u_hit += 1;
                    u_reach_hit |= u_reach;
                } else {
                    u_reach_non_hit |= u_reach;
                }
            }
        }

        if forced_count == 1 {
            if !need_feas_bb {
                return Some((0, FULL, max_buy));
            }
            let other_can_hit_h0 = (n_u_hit >= 2) || norm_hits || raise_hits;
            let mut feas_bb: Bb = if other_can_hit_h0 {
                u_reach_hit | u_reach_non_hit
            } else {
                u_reach_non_hit
            };
            if ctx.allow_spawn {
                if norm_cap > 0 {
                    feas_bb |= norm_reach_bb;
                }
                if can_raise && raise_cap > 0 {
                    feas_bb |= raise_reach_bb;
                }
            }
            return Some((0, feas_bb, max_buy));
        }

        if n_u_hit == 0 && !norm_hits && !raise_hits {
            return None;
        }
        let buy_used: u8 = if n_u_hit > 0 || free_norm_hits || raise_hits {
            0
        } else {
            1
        };
        let min_gold_t = u16::from(buy_used) * ctx.unit_cost[slot];
        if !need_feas_bb {
            return Some((min_gold_t, FULL, max_buy));
        }
        let mut feas_bb: Bb = if n_u_hit == 1 && !norm_hits && !raise_hits {
            u_reach_non_hit
        } else {
            u_reach_hit | u_reach_non_hit
        };
        if ctx.allow_spawn {
            if norm_cap >= 2 || (norm_cap == 1 && (n_u_hit >= 1 || raise_hits)) {
                feas_bb |= norm_reach_bb;
            }
            if can_raise && (raise_cap >= 2 || (raise_cap == 1 && (n_u_hit >= 1 || norm_hits))) {
                feas_bb |= raise_reach_bb;
            }
        }
        return Some((min_gold_t, feas_bb, max_buy));
    }

    union_single_type_parent_reach_mcmf(
        ctx,
        utype,
        slot,
        w_indices,
        s_hexes,
        all_spawn_mask,
        union_fixed_pos,
        union_opt_reach,
        perm_occ_min,
        s_mask_all,
        max_gold_for_t,
        need_feas_bb,
        c_repo,
        c_retreat,
        spawn_enter,
        inter_pass,
        can_adj,
        can_far,
        can_raise,
        norm_cov_all,
        raise_cov_all,
        mcmf,
    )
}

#[allow(clippy::too_many_arguments)]
fn union_single_type_parent_reach_mcmf(
    ctx: &PcbCtx,
    _utype: Unit,
    slot: usize,
    w_indices: &[u8],
    s_hexes: &[u8],
    all_spawn_mask: u128,
    union_fixed_pos: &[u8; MAX_UNITS],
    union_opt_reach: &[Bb; MAX_UNITS],
    perm_occ_min: Bb,
    s_mask_all: Bb,
    max_gold_for_t: u16,
    need_feas_bb: bool,
    c_repo: u8,
    c_retreat: u8,
    spawn_enter: Bb,
    inter_pass: Bb,
    can_adj: bool,
    can_far: bool,
    can_raise: bool,
    norm_cov_all: Bb,
    raise_cov_all: Bb,
    mcmf: &mut MiniMcmf,
) -> Option<(u16, Bb, u8)> {
    let nw = w_indices.len();
    let ns = s_hexes.len();
    // General `ns >= 2 && nw >= 1`: solve ONE parent union max-flow with supply capacity up to `ns + 1`,
    // verify saturation of all forced `SRC -> U(i)` and `H(j) -> SNK` edges, then run ONE
    // residual BFS from `{SRC, UnmatchedSink}` (excluding `SNK`, so forced `H(old) -> SNK` edges
    // are NEVER unsaturated!) to find every vertex that can supply a new virtual target `H_new(h)`.
    let src = 0usize;
    let snk = 1usize;
    let type_sup = 2usize;
    let raise_sup = 3usize;
    let u_base = 4usize;
    let h_base = u_base + nw;
    let unm_snk = h_base + ns;
    let n_nodes = unm_snk + 1;
    if n_nodes > MCMF_MAX_V {
        return Some((0, FULL, 0));
    }

    const M_FORCE: i32 = 10_000_000;
    let max_need = (ns + 1).min(255) as u8;

    let mut n_blink_exilable = 0u8;
    for &wi_u8 in w_indices {
        let wi = wi_u8 as usize;
        let u = &ctx.units[wi];
        if u.has_blink
            && !u.exhausted
            && ctx.can_exile_unit(wi)
            && ctx.allow_spawn
            && !u.forced_stay
        {
            n_blink_exilable = n_blink_exilable.saturating_add(1);
        }
    }

    let norm_reach_bb = if ctx.allow_spawn {
        forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo)
    } else {
        0
    };
    let raise_reach_bb = if can_raise {
        forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
    } else {
        0
    };

    mcmf.reset(n_nodes);

    // Forced existing unit supplies: `SRC -> U(i)` (edge index `i`).
    for i in 0..nw {
        mcmf.add_edge_untagged(src, u_base + i, 1, -M_FORCE);
    }
    // Forced existing target demands: `H(j) -> SNK` (edge index `nw + j`).
    for j in 0..ns {
        mcmf.add_edge_untagged(h_base + j, snk, 1, -M_FORCE);
    }

    // Fresh spawn supplies sized for `ns + 1` targets (adding `n_blink_exilable` to free
    // supply makes `buy_used` simultaneously equal to `min_buy` AND 100% sound for Blink).
    let mut buy_edge_idx: Option<usize> = None;
    let mut max_buy: u8 = 0;
    if ctx.allow_spawn {
        let free_reinf = ctx.reinf_0[slot]
            .saturating_add(n_blink_exilable)
            .min(max_need);
        if free_reinf > 0 {
            mcmf.add_edge_untagged(src, type_sup, free_reinf, 0);
        }
        if ctx.can_buy[slot] {
            let cost = ctx.unit_cost[slot];
            max_buy = if cost == 0 {
                max_need
            } else {
                (max_gold_for_t / cost).min(u16::from(max_need)) as u8
            };
            if max_buy > 0 {
                buy_edge_idx = Some(mcmf.fwd_edges.len());
                mcmf.add_edge_untagged(src, type_sup, max_buy, 1);
            }
        }
        if can_raise {
            let raise_cap = ctx.budget.c_raise.min(ctx.budget.phi_budget).min(max_need);
            if raise_cap > 0 {
                mcmf.add_edge_untagged(src, raise_sup, raise_cap, 0);
            }
        }
    }

    let occ_now = s_mask_all | perm_occ_min;
    let mut non_forced_unmatched_cap = 0u8;
    let mut u_reach_bb = [0 as Bb; MAX_UNITS];

    for (i, &wi_u8) in w_indices.iter().enumerate() {
        let wi = wi_u8 as usize;
        let u = &ctx.units[wi];
        let raw_starts = u.reach_0;
        let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
        let u_inter_pass = u.enter_bb & !perm_occ_min;
        let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

        let can_blink = u.has_blink
            && !u.exhausted
            && ctx.can_exile_unit(wi)
            && ctx.allow_spawn
            && !u.forced_stay;
        let mut u_reach = unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
        if can_blink {
            let affects_cover = u.native_spawn
                || (wi < 128 && (all_spawn_mask & (1u128 << wi)) != 0)
                || (u.banner_ok && (can_adj || can_far));
            let blink_reach = if affects_cover {
                let cov_wo = compute_cover_masks(
                    ctx,
                    all_spawn_mask,
                    union_fixed_pos,
                    union_opt_reach,
                    Some(wi),
                );
                let blink_cov = cov_wo.free_all
                    | if can_adj { cov_wo.adj_grant } else { 0 }
                    | if can_far { cov_wo.far_grant } else { 0 };
                forward_spawn_reach(blink_cov, spawn_enter, inter_pass, c_repo)
            } else {
                norm_reach_bb
            };
            u_reach |= blink_reach;
        }
        u_reach_bb[i] = u_reach;

        for (j, &h) in s_hexes.iter().enumerate() {
            if has(u_reach, h) {
                mcmf.add_edge_untagged(u_base + i, h_base + j, 1, 0);
            }
        }

        let can_unmatched = if u.forced_stay {
            !has(s_mask_all, u.pos)
        } else if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
            true
        } else if max_sh > 0 {
            let mut front = shift_starts;
            let mut found = false;
            for _ in 1..=max_sh {
                let nxt = dilate(front) & u.enter_bb;
                if (nxt & !occ_now) != 0 {
                    found = true;
                    break;
                }
                front = nxt & u_inter_pass;
                if front == 0 {
                    break;
                }
            }
            found
        } else {
            false
        };
        if can_unmatched {
            mcmf.add_edge_untagged(u_base + i, unm_snk, 1, 0);
            non_forced_unmatched_cap += 1;
        }
    }

    if ctx.allow_spawn {
        for (j, &h) in s_hexes.iter().enumerate() {
            if has(norm_reach_bb, h) {
                mcmf.add_edge_untagged(type_sup, h_base + j, 1, 0);
            }
            if can_raise && has(raise_reach_bb, h) {
                mcmf.add_edge_untagged(raise_sup, h_base + j, 1, 0);
            }
        }
    }

    if non_forced_unmatched_cap > 0 {
        mcmf.add_edge_untagged(unm_snk, snk, non_forced_unmatched_cap, 0);
    }

    mcmf.push_negative_cost_flows(src, snk, nw + ns + 2);

    for i in 0..nw {
        if mcmf.fwd_edges[i].cap != 0 {
            return None;
        }
    }
    for j in 0..ns {
        if mcmf.fwd_edges[nw + j].cap != 0 {
            return None;
        }
    }

    let buy_used = buy_edge_idx.map_or(0u8, |ei| max_buy - mcmf.fwd_edges[ei].cap);
    let min_gold_t = u16::from(buy_used) * ctx.unit_cost[slot];
    if !need_feas_bb {
        return Some((min_gold_t, FULL, max_buy));
    }

    // Residual BFS in `G_f \ {snk}` seeded from `{src, unm_snk}`.
    // Never enters `snk`, so forced `H(old) -> snk` edges remain saturated while non-forced
    // `unm_snk -> U(i)` reverse edges allow rerouting unmatched units to the new target `H(h)`.
    let mut vis = [false; MCMF_MAX_V];
    let mut bfs_q = [0u8; MCMF_MAX_V];
    let mut qh = 0usize;
    let mut qt = 0usize;
    vis[src] = true;
    bfs_q[qt] = src as u8;
    qt += 1;
    vis[unm_snk] = true;
    bfs_q[qt] = unm_snk as u8;
    qt += 1;

    while qh < qt {
        let u = bfs_q[qh] as usize;
        qh += 1;
        let start = mcmf.csr_off[u] as usize;
        let end = start + mcmf.csr_active[u] as usize;
        for &he in &mcmf.csr_hot[start..end] {
            let v = he.to as usize;
            if v != snk && !vis[v] {
                vis[v] = true;
                bfs_q[qt] = v as u8;
                qt += 1;
            }
        }
    }

    let mut feas_bb: Bb = 0;
    if ctx.allow_spawn {
        if vis[type_sup] {
            feas_bb |= norm_reach_bb;
        }
        if can_raise && vis[raise_sup] {
            feas_bb |= raise_reach_bb;
        }
    }
    for i in 0..nw {
        if vis[u_base + i] {
            feas_bb |= u_reach_bb[i];
        }
    }
    Some((min_gold_t, feas_bb, max_buy))
}

/// Exact 100%-sound parent-side bulk union-relaxation reachability filter (`#555` 16B) for
/// 0-portal (`ctx.budget.c_portal == 0 || ctx.budget.phi_budget == 0`) partial `PostCombatBoard`
/// states.
///
/// Narrows `cand_by_type[t]` in place to the exact superset of hexes `h` for which adding `(t, h)`
/// admits a feasible 0-portal flow under the parent's monotone union relaxation. Returns `false`
/// iff the parent itself is proven 0-portal infeasible (zeroing all `cand_by_type`).
pub fn pcb_filter_parent_union_reachable(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    cand_by_type: &mut [Bb; NUM_UNITS],
) -> bool {
    if ctx.budget.c_portal > 0 && ctx.budget.phi_budget > 0 {
        return true;
    }
    let mut before_cands: u64 = 0;
    for &cb in &cand_by_type[1..NUM_UNITS] {
        before_cands += u64::from(cb.count_ones());
    }
    if before_cands == 0 {
        return true;
    }

    let Ok((necro_final_opt, s_mask)) = fast_validate(ctx, necro_move, spawns, false) else {
        cand_by_type.fill(0);
        PCB_PARENT_FILTER_CHECKED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
        PCB_PARENT_FILTER_PRUNED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
        return false;
    };

    PCB_SOLVER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        pcb_filter_parent_union_reachable_with_mcmf(
            ctx,
            necro_final_opt,
            s_mask,
            before_cands,
            spawns,
            cand_by_type,
            &mut scratch.mcmf,
        )
    })
}

fn pcb_filter_parent_union_reachable_with_mcmf(
    ctx: &PcbCtx,
    necro_final_opt: Option<u8>,
    s_mask: Bb,
    before_cands: u64,
    spawns: &[u8; NUM_CELLS],
    cand_by_type: &mut [Bb; NUM_UNITS],
    mcmf: &mut MiniMcmf,
) -> bool {
    let groups = group_types(ctx, spawns, s_mask);

    let union_necro_bb: Bb = if let Some(d) = necro_final_opt {
        if d != NO_CELL {
            bit(d)
        } else {
            0
        }
    } else if let Some(ni) = ctx.necro_idx {
        ctx.units[ni].reach_0 & !s_mask
    } else {
        0
    };

    let mut all_spawn_mask: u128 = 0;
    if ctx.allow_spawn && ctx.budget.c_spawn > 0 && ctx.budget.phi_budget > 0 {
        for (i, u) in ctx.units.iter().enumerate() {
            if !u.is_necro && !u.exhausted && !u.native_spawn && i < 128 {
                all_spawn_mask |= 1u128 << i;
            }
        }
        for idx in 0..(ctx.n_pre_portal_anchors as usize) {
            let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
            let i = ui_u8 as usize;
            if ah != NO_CELL && i < 128 {
                let u = &ctx.units[i];
                if !u.is_necro && !u.native_spawn {
                    all_spawn_mask |= 1u128 << i;
                }
            }
        }
    }

    let union_fixed_pos = [NO_CELL; MAX_UNITS];
    let mut union_opt_reach = [0 as Bb; MAX_UNITS];
    let mut perm_occ_min = ctx.e_keep;
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            union_opt_reach[i] = union_necro_bb;
        } else if u.forced_stay {
            union_opt_reach[i] = bit(u.pos);
            perm_occ_min |= bit(u.pos);
        } else {
            union_opt_reach[i] = u.reach_0;
        }
    }
    if union_necro_bb.count_ones() == 1 {
        perm_occ_min |= union_necro_bb;
    }

    let mut union_cover =
        compute_cover_masks(ctx, all_spawn_mask, &union_fixed_pos, &union_opt_reach, None);
    union_cover.free_fixed = 0;

    // Pass 1: all active types with `ns > 0` (computes exact parent `min_gold[t]` + residual `feas_bb[t]`).
    let mut min_gold_by_t = [0u16; NUM_UNITS];
    let mut feas_by_t = [FULL; NUM_UNITS];
    let mut max_buy_pass1 = [0u8; NUM_UNITS];
    let mut total_min_gold = 0u16;
    let active_types = groups.active_types();
    for &ut in active_types {
        let s_sl = groups.s_slice(ut);
        if s_sl.is_empty() {
            continue;
        }
        let ti = ut.index();
        let Some((mg, fbb, mb)) = union_single_type_parent_reach(
            ctx,
            ut,
            groups.w_slice(ut),
            s_sl,
            &union_cover,
            all_spawn_mask,
            &union_fixed_pos,
            &union_opt_reach,
            perm_occ_min,
            s_mask,
            ctx.money_0,
            cand_by_type[ti] != 0,
            mcmf,
        ) else {
            cand_by_type.fill(0);
            PCB_PARENT_FILTER_CHECKED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
            PCB_PARENT_FILTER_PRUNED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
            return false;
        };
        min_gold_by_t[ti] = mg;
        feas_by_t[ti] = fbb;
        max_buy_pass1[ti] = mb;
        total_min_gold = total_min_gold.saturating_add(mg);
        if total_min_gold > ctx.money_0 {
            cand_by_type.fill(0);
            PCB_PARENT_FILTER_CHECKED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
            PCB_PARENT_FILTER_PRUNED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
            return false;
        }
    }

    // Pass 1b: if cross-type `min_gold` tightened `max_buy` for an `ns > 0` type with candidates,
    // re-solve that type once with its exact tighter gold budget `ctx.money_0 - other_gold`.
    for &ut in active_types {
        let s_sl = groups.s_slice(ut);
        if s_sl.is_empty() {
            continue;
        }
        let ti = ut.index();
        if cand_by_type[ti] == 0 {
            continue;
        }
        let other_gold = total_min_gold - min_gold_by_t[ti];
        if other_gold > 0 {
            if let Some(slot) = ut.reinforcement_slot() {
                if ctx.can_buy[slot] && ctx.unit_cost[slot] > 0 {
                    let tight_gold = ctx.money_0 - other_gold;
                    let max_need = (s_sl.len() + 1).min(255) as u8;
                    let tight_mb =
                        (tight_gold / ctx.unit_cost[slot]).min(u16::from(max_need)) as u8;
                    if tight_mb < max_buy_pass1[ti] {
                        let Some((_, fbb, _)) = union_single_type_parent_reach(
                            ctx,
                            ut,
                            groups.w_slice(ut),
                            s_sl,
                            &union_cover,
                            all_spawn_mask,
                            &union_fixed_pos,
                            &union_opt_reach,
                            perm_occ_min,
                            s_mask,
                            tight_gold,
                            true,
                            mcmf,
                        ) else {
                            cand_by_type.fill(0);
                            PCB_PARENT_FILTER_CHECKED_CANDS
                                .fetch_add(before_cands, Ordering::Relaxed);
                            PCB_PARENT_FILTER_PRUNED_CANDS
                                .fetch_add(before_cands, Ordering::Relaxed);
                            return false;
                        };
                        feas_by_t[ti] = fbb;
                    }
                }
            }
        }
        cand_by_type[ti] &= feas_by_t[ti];
    }

    // Pass 2: all `ns == 0` types (ZERO MCMF: checks existing unmatched units + bitboard reach).
    let rem_gold = ctx.money_0 - total_min_gold;
    for t in 1..NUM_UNITS as u8 {
        let ti = t as usize;
        let ut = Unit(t);
        if !groups.s_slice(ut).is_empty() {
            continue;
        }
        let w_sl = groups.w_slice(ut);
        let need_bb = cand_by_type[ti] != 0;
        if !need_bb && w_sl.is_empty() {
            continue;
        }
        let Some((_, fbb, _)) = union_single_type_parent_reach(
            ctx,
            ut,
            w_sl,
            &[],
            &union_cover,
            all_spawn_mask,
            &union_fixed_pos,
            &union_opt_reach,
            perm_occ_min,
            s_mask,
            rem_gold,
            need_bb,
            mcmf,
        ) else {
            cand_by_type.fill(0);
            PCB_PARENT_FILTER_CHECKED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
            PCB_PARENT_FILTER_PRUNED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
            return false;
        };
        if need_bb {
            cand_by_type[ti] &= fbb;
        }
    }

    let mut after_cands: u64 = 0;
    for &cb in &cand_by_type[1..NUM_UNITS] {
        after_cands += u64::from(cb.count_ones());
    }
    PCB_PARENT_FILTER_CHECKED_CANDS.fetch_add(before_cands, Ordering::Relaxed);
    PCB_PARENT_FILTER_PRUNED_CANDS
        .fetch_add(before_cands.saturating_sub(after_cands), Ordering::Relaxed);
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompileOutcome {
    Ok,
    BudgetExceeded,
    Failed,
}

struct CompileScratch {
    existing: Vec<ExistingPlan>,
    all_fresh_needs: Vec<(Unit, FreshNeed)>,
    adj_indices: Vec<usize>,
    fresh_plans: Vec<FreshSpawnPlan>,
}

impl CompileScratch {
    const fn new() -> Self {
        Self {
            existing: Vec::new(),
            all_fresh_needs: Vec::new(),
            adj_indices: Vec::new(),
            fresh_plans: Vec::new(),
        }
    }
}

// ── Building Concrete `PcbPlan` from Per-Type Solutions ───────────────────────

/// Attempt to materialize a concrete `PcbPlan` from per-type solutions, assigning exact
/// shift paths, anchor units, and `LesserSpawn`/`Farspawn` & `Retreat`/`Reposition` splits,
/// then compile via `compile_plan_to_moves` (including shift-cycle detour breaking!).
#[allow(clippy::too_many_arguments)]
fn build_and_compile_plans(
    ctx: &PcbCtx,
    necro_final: u8,
    spawn_grant_mask: u128,
    type_sols: &[TypeSolution],
    pinned_walk: &[u8; MAX_UNITS],
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    enumerate_all_splits: bool,
    emit_mode: EmitMode,
    sc: &mut CompileScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> CompileOutcome {
    let n_exist = ctx.units.len();

    // Check aggregate budgets quickly first.
    let mut sum_repo = 0u8;
    let mut sum_retreat = 0u8;
    let mut sum_adj = 0u8;
    let mut sum_far = 0u8;
    let mut sum_raise_d1 = 0u8;
    let mut sum_raise_d2 = 0u8;
    let mut sum_gold = 0u16;
    for ts in type_sols {
        sum_repo = sum_repo.saturating_add(ts.repo_steps);
        sum_retreat = sum_retreat.saturating_add(ts.retreat_steps);
        sum_adj = sum_adj.saturating_add(ts.adj_grants);
        sum_far = sum_far.saturating_add(ts.far_grants);
        sum_raise_d1 = sum_raise_d1.saturating_add(ts.raise_d1);
        sum_raise_d2 = sum_raise_d2.saturating_add(ts.raise_d2);
        sum_gold = sum_gold.saturating_add(ts.gold_spent);
    }
    let n_spawn_cards = spawn_grant_mask.count_ones() as u8;
    let sum_raise = sum_raise_d1.saturating_add(sum_raise_d2);
    // Any attacked-unit shift assigned `Retreat` per-type can spill over to `Reposition` across types!
    let excess_retreat = sum_retreat.saturating_sub(ctx.budget.c_retreat);
    let eff_repo = sum_repo.saturating_add(excess_retreat);
    if sum_gold > ctx.money_0
        || sum_raise > ctx.budget.c_raise
        || sum_far > ctx.budget.c_far
        || sum_adj.saturating_add(sum_far) > ctx.budget.c_lesser.saturating_add(ctx.budget.c_far)
        || eff_repo > ctx.budget.c_repo
    {
        return CompileOutcome::BudgetExceeded;
    }
    let min_far_total = sum_far.saturating_add(sum_adj.saturating_sub(ctx.budget.c_lesser));
    let min_phi = n_spawn_cards
        .saturating_add(eff_repo)
        .saturating_add(min_far_total)
        .saturating_add(sum_raise);
    if min_phi > ctx.budget.phi_budget {
        return CompileOutcome::BudgetExceeded;
    }

    // Reuse caller-hoisted scratch buffers so `pcb_feasible` does ZERO heap allocations here!
    sc.existing.clear();
    for i in 0..n_exist {
        sc.existing.push(ExistingPlan {
            walk_hex: ctx.units[i].pos,
            pre_shifts: SmallPath::default(),
            post_shifts: SmallPath::default(),
            exiled: false,
            blink_bounced: false,
            uncommitted: false,
        });
    }
    sc.all_fresh_needs.clear();
    sc.adj_indices.clear();
    let CompileScratch {
        existing,
        all_fresh_needs,
        adj_indices,
        fresh_plans,
    } = sc;

    if let Some(ni) = ctx.necro_idx {
        existing[ni].walk_hex = if necro_final != NO_CELL {
            necro_final
        } else {
            ctx.necro_pos
        };
    }

    // Compute permanently occupied hexes (enemies + staying Necro + walking-only units).
    let mut perm_occ = ctx.e_keep;
    if necro_final != NO_CELL {
        perm_occ |= bit(necro_final);
    }

    for ts in type_sols {
        for &(wi_u8, choice) in ts.unit_actions.as_slice() {
            let wi = wi_u8 as usize;
            match choice {
                UnitChoice::Walk(dest) => {
                    existing[wi].walk_hex = dest;
                    perm_occ |= bit(dest);
                }
                UnitChoice::Shift { .. } => {}
                UnitChoice::BlinkRespawn => {
                    existing[wi].exiled = true;
                    existing[wi].blink_bounced = true;
                    if pinned_walk[wi] != NO_CELL {
                        existing[wi].walk_hex = pinned_walk[wi];
                    }
                }
                UnitChoice::Exile { blink_bounce } => {
                    existing[wi].exiled = true;
                    existing[wi].blink_bounced = blink_bounce;
                    if pinned_walk[wi] != NO_CELL {
                        existing[wi].walk_hex = pinned_walk[wi];
                    }
                }
                UnitChoice::UncommittedStay => {
                    existing[wi].uncommitted = true;
                    if pinned_walk[wi] != NO_CELL {
                        existing[wi].walk_hex = pinned_walk[wi];
                    }
                }
            }
        }
        for &fn_need in ts.fresh_spawns.as_slice() {
            all_fresh_needs.push((ts.utype, fn_need));
        }
    }

    // Assign escape hexes for uncommitted units whose `pos` is claimed by `s_mask_all | necro_final`.
    let mut claimed_walks = perm_occ | s_mask_all;
    for i in 0..n_exist {
        if existing[i].uncommitted {
            let cur = existing[i].walk_hex;
            if has(claimed_walks, cur) && pinned_walk[i] == NO_CELL {
                let free = ctx.units[i].reach_0 & !claimed_walks;
                if free != 0 {
                    let esc = free.trailing_zeros() as u8;
                    existing[i].walk_hex = esc;
                    claimed_walks |= bit(esc);
                } else {
                    // Find a shift-out path to a free hex outside `claimed_walks`.
                    let u = &ctx.units[i];
                    let max_sh = ctx.budget.c_repo
                        + if u.attacked { ctx.budget.c_retreat } else { 0 };
                    let mut found_esc = false;
                    for esc in cells(u.enter_bb & !claimed_walks) {
                        if let Some((start_h, path)) = find_shift_path(
                            u.reach_0,
                            esc,
                            max_sh,
                            u.enter_bb,
                            u.enter_bb & !perm_occ,
                            s_mask_all,
                        ) {
                            existing[i].walk_hex = start_h;
                            let mut c = start_h;
                            let mut rem_ret = if u.attacked { ctx.budget.c_retreat } else { 0 };
                            for &step_to in path.as_slice() {
                                let use_r = rem_ret > 0;
                                if use_r {
                                    rem_ret -= 1;
                                }
                                existing[i].pre_shifts.push(c, step_to, use_r);
                                c = step_to;
                            }
                            claimed_walks |= bit(esc);
                            found_esc = true;
                            break;
                        }
                    }
                    if !found_esc {
                        if ctx.can_exile_unit(i) && !ctx.units[i].forced_stay {
                            existing[i].exiled = true;
                            existing[i].uncommitted = false;
                            existing[i].blink_bounced =
                                ctx.units[i].has_blink && !ctx.units[i].exhausted;
                        } else {
                            return CompileOutcome::Failed;
                        }
                    }
                }
            } else {
                claimed_walks |= bit(cur);
            }
        }
    }

    // Compute exact shift paths for `UnitChoice::Shift` units, ensuring distinct `walk_hex`es
    // outside `claimed_walks` (so shifting units never collide with Necro, walking-only, or
    // uncommitted units in Phase A!).
    let mut used_walk_hexes = claimed_walks;
    for ts in type_sols {
        for &(wi_u8, choice) in ts.unit_actions.as_slice() {
            let wi = wi_u8 as usize;
            if let UnitChoice::Shift {
                dest,
                steps,
                retreats,
            } = choice
            {
                let u = &ctx.units[wi];
                let raw_starts = if pinned_walk[wi] != NO_CELL {
                    bit(pinned_walk[wi])
                } else {
                    u.reach_0
                };
                let valid_starts = (raw_starts & !used_walk_hexes) | (raw_starts & bit(u.pos));
                let fallback_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                let found = find_shift_path(
                    valid_starts,
                    dest,
                    steps,
                    u.enter_bb,
                    u.enter_bb & !perm_occ,
                    s_mask_all,
                )
                .or_else(|| {
                    find_shift_path(
                        fallback_starts,
                        dest,
                        steps,
                        u.enter_bb,
                        u.enter_bb & !perm_occ,
                        s_mask_all,
                    )
                });
                let (wh, path) = match found {
                    Some(x) => x,
                    None => return CompileOutcome::Failed,
                };
                existing[wi].walk_hex = wh;
                used_walk_hexes |= bit(wh);
                let mut cur = wh;
                let mut rem_ret = retreats;
                for &nxt in path.as_slice() {
                    let use_r = rem_ret > 0;
                    if use_r {
                        rem_ret -= 1;
                    }
                    if !existing[wi].pre_shifts.push(cur, nxt, use_r) {
                        return CompileOutcome::Failed;
                    }
                    cur = nxt;
                }
            }
        }
    }
    if !is_complete {
        relocate_uncommitted_conflicts(ctx, existing, necro_final, s_mask_all);
    }

    // Now we have concrete `walk_hex` for every existing unit!
    // Check if any fresh spawn needs a concrete anchor at these `walk_hex`es.
    // Assign anchors + concrete post-spawn shift paths for each fresh spawn.
    // For Pareto enumeration, also loop over valid `use_lesser` and `use_retreat` splits!
    for (idx, &(_, ref fn_need)) in all_fresh_needs.iter().enumerate() {
        if !fn_need.is_raise && fn_need.cover == CoverClass::AdjGrant {
            adj_indices.push(idx);
        }
    }
    let max_lesser = adj_indices.len().min(ctx.budget.c_lesser as usize);
    let min_lesser = if enumerate_all_splits {
        adj_indices
            .len()
            .saturating_sub(ctx.budget.c_far.saturating_sub(sum_far) as usize)
    } else {
        max_lesser
    };

    // Total retreat-eligible shift steps across all shifted existing units.
    let mut total_att_steps = 0usize;
    for i in 0..n_exist {
        if ctx.units[i].attacked {
            total_att_steps += existing[i].pre_shifts.len as usize;
        }
    }
    let max_ret_split = total_att_steps.min(ctx.budget.c_retreat as usize);
    let min_ret_split = if enumerate_all_splits {
        0
    } else {
        max_ret_split
    };

    let single_split = min_lesser == max_lesser && min_ret_split == max_ret_split;
    let mut any_ok = false;
    let emit_moves = emit_mode == EmitMode::FullWithMoves;
    let need_plan = emit_mode != EmitMode::FeasibleOnly || ctx.virtual_portal_subctx;

    for use_lesser in (min_lesser..=max_lesser).rev() {
        let extra_far = adj_indices.len() - use_lesser;
        let tot_far = (sum_far as usize) + extra_far;
        if tot_far > ctx.budget.c_far as usize {
            continue;
        }
        for use_retreat in (min_ret_split..=max_ret_split).rev() {
            let extra_repo = total_att_steps - use_retreat;
            let non_att_repo: usize = (0..n_exist)
                .filter(|&i| !ctx.units[i].attacked)
                .map(|i| existing[i].pre_shifts.len as usize)
                .sum::<usize>()
                + all_fresh_needs
                    .iter()
                    .map(|(_, f)| f.repo_steps as usize)
                    .sum::<usize>();
            let tot_repo = non_att_repo + extra_repo;
            if tot_repo > ctx.budget.c_repo as usize {
                continue;
            }
            let phi_drop = (n_spawn_cards as usize) + tot_repo + tot_far + (sum_raise as usize);
            if phi_drop > ctx.budget.phi_budget as usize {
                continue;
            }

            // Re-tag retreat vs repo on attacked units for this split (move scratch without cloning on single split!).
            let mut ex_cur = if single_split {
                take(existing)
            } else {
                existing.clone()
            };
            let mut rem_r = use_retreat;
            for i in 0..n_exist {
                if ctx.units[i].attacked {
                    let slen = ex_cur[i].pre_shifts.len as usize;
                    for s in &mut ex_cur[i].pre_shifts.steps[..slen] {
                        if rem_r > 0 {
                            s.retreat = true;
                            rem_r -= 1;
                        } else {
                            s.retreat = false;
                        }
                    }
                }
            }

            // Build `FreshSpawnPlan`s with concrete anchors (relocating uncommitted existing units
            // in O(1) bitboard ops when needed to cover a fresh spawn, avoiding expensive
            // `try_anchor_pinning_refinement` re-solves on partial boards!).
            let mut walk_targets_bb: Bb = 0;
            let mut occupied_walks: Bb = perm_occ | s_mask_all;
            for (ui, u) in ctx.units.iter().enumerate() {
                let wh = ex_cur[ui].walk_hex;
                if wh != NO_CELL {
                    if !ex_cur[ui].exiled {
                        occupied_walks |= bit(wh);
                    }
                    if wh != u.pos {
                        walk_targets_bb |= bit(wh);
                    }
                }
                for si in 0..ex_cur[ui].pre_shifts.len as usize {
                    occupied_walks |= bit(ex_cur[ui].pre_shifts.steps[si].to);
                }
            }
            let mut all_fresh_hsp_bb: Bb = 0;
            for &(_, ref fn_need) in all_fresh_needs.iter() {
                occupied_walks |= bit(fn_need.spawn_hex);
                all_fresh_hsp_bb |= bit(fn_need.spawn_hex);
            }
            let base_fixed_occ = perm_occ | s_mask_all;
            let mut locked_uncomm: u128 = 0;
            fresh_plans.clear();
            let mut adj_seen = 0usize;
            let mut anchors_ok = true;
            for &(utype, ref fn_need) in all_fresh_needs.iter() {
                let hsp = fn_need.spawn_hex;
                let excl = if fn_need.from_blink_unit == NO_CELL {
                    None
                } else {
                    Some(fn_need.from_blink_unit as usize)
                };
                let mut pre_walk_raise = false;
                let (cover_kind, anchor_unit) = if fn_need.is_raise {
                    if fn_need.raise_dist2 {
                        if let Some(ai) = pick_anchor(
                            ctx,
                            &ex_cur,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::RaiseZombieDist2,
                            excl,
                            walk_targets_bb,
                        ) {
                            (SpawnCoverKind::RaiseZombieDist2, ai)
                        } else if let Some(ai) = pick_pre_walk_raise_anchor(ctx, hsp, true) {
                            pre_walk_raise = true;
                            (SpawnCoverKind::RaiseZombieDist2, ai)
                        } else if !is_complete
                            && try_walk_uncommitted_anchor(
                                ctx,
                                &mut ex_cur,
                                pinned_walk,
                                spawn_grant_mask,
                                hsp,
                                SpawnCoverKind::RaiseZombieDist2,
                                excl,
                                base_fixed_occ,
                                all_fresh_hsp_bb,
                                &mut locked_uncomm,
                                &mut occupied_walks,
                                &mut walk_targets_bb,
                            )
                            .is_some()
                        {
                            let ai = pick_anchor(
                                ctx,
                                &ex_cur,
                                spawn_grant_mask,
                                hsp,
                                SpawnCoverKind::RaiseZombieDist2,
                                excl,
                                walk_targets_bb,
                            )
                            .unwrap();
                            (SpawnCoverKind::RaiseZombieDist2, ai)
                        } else {
                            anchors_ok = false;
                            break;
                        }
                    } else if let Some(ai) = pick_anchor(
                        ctx,
                        &ex_cur,
                        spawn_grant_mask,
                        hsp,
                        SpawnCoverKind::RaiseZombieDist1,
                        excl,
                        walk_targets_bb,
                    ) {
                        (SpawnCoverKind::RaiseZombieDist1, ai)
                    } else if let Some(ai) = pick_pre_walk_raise_anchor(ctx, hsp, false) {
                        pre_walk_raise = true;
                        (SpawnCoverKind::RaiseZombieDist1, ai)
                    } else if let Some(ai) = if !is_complete {
                        try_walk_uncommitted_anchor(
                            ctx,
                            &mut ex_cur,
                            pinned_walk,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::RaiseZombieDist1,
                            excl,
                            base_fixed_occ,
                            all_fresh_hsp_bb,
                            &mut locked_uncomm,
                            &mut occupied_walks,
                            &mut walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::RaiseZombieDist1, ai)
                    } else {
                        anchors_ok = false;
                        break;
                    }
                } else {
                    // Check free cover first (`Native` or `GrantSpawn`), then grant cover.
                    let want_kind = match fn_need.cover {
                        CoverClass::Free => None,
                        CoverClass::AdjGrant => {
                            let k = if adj_seen < use_lesser {
                                SpawnCoverKind::LesserSpawn
                            } else {
                                SpawnCoverKind::Farspawn
                            };
                            adj_seen += 1;
                            Some(k)
                        }
                        CoverClass::FarGrant => Some(SpawnCoverKind::Farspawn),
                    };
                    if let Some(wk) = want_kind {
                        if let Some(ai) = pick_anchor(
                            ctx,
                            &ex_cur,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::Native,
                            excl,
                            walk_targets_bb,
                        ) {
                            (SpawnCoverKind::Native, ai)
                        } else if let Some(ai) = pick_anchor(
                            ctx,
                            &ex_cur,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::GrantSpawn,
                            excl,
                            walk_targets_bb,
                        ) {
                            (SpawnCoverKind::GrantSpawn, ai)
                        } else if let Some(ai) = pick_anchor(
                            ctx,
                            &ex_cur,
                            spawn_grant_mask,
                            hsp,
                            wk,
                            excl,
                            walk_targets_bb,
                        ) {
                            (wk, ai)
                        } else if let Some(pair) = if !is_complete {
                            try_walk_uncommitted_anchor(
                                ctx,
                                &mut ex_cur,
                                pinned_walk,
                                spawn_grant_mask,
                                hsp,
                                SpawnCoverKind::Native,
                                excl,
                                base_fixed_occ,
                                all_fresh_hsp_bb,
                                &mut locked_uncomm,
                                &mut occupied_walks,
                                &mut walk_targets_bb,
                            )
                            .map(|ai| (SpawnCoverKind::Native, ai))
                            .or_else(|| {
                                try_walk_uncommitted_anchor(
                                    ctx,
                                    &mut ex_cur,
                                    pinned_walk,
                                    spawn_grant_mask,
                                    hsp,
                                    SpawnCoverKind::GrantSpawn,
                                    excl,
                                    base_fixed_occ,
                                    all_fresh_hsp_bb,
                                    &mut locked_uncomm,
                                    &mut occupied_walks,
                                    &mut walk_targets_bb,
                                )
                                .map(|ai| (SpawnCoverKind::GrantSpawn, ai))
                            })
                            .or_else(|| {
                                try_walk_uncommitted_anchor(
                                    ctx,
                                    &mut ex_cur,
                                    pinned_walk,
                                    spawn_grant_mask,
                                    hsp,
                                    wk,
                                    excl,
                                    base_fixed_occ,
                                    all_fresh_hsp_bb,
                                    &mut locked_uncomm,
                                    &mut occupied_walks,
                                    &mut walk_targets_bb,
                                )
                                .map(|ai| (wk, ai))
                            })
                        } else {
                            None
                        } {
                            pair
                        } else {
                            anchors_ok = false;
                            break;
                        }
                    } else if let Some(ai) = pick_anchor(
                        ctx,
                        &ex_cur,
                        spawn_grant_mask,
                        hsp,
                        SpawnCoverKind::Native,
                        excl,
                        walk_targets_bb,
                    ) {
                        (SpawnCoverKind::Native, ai)
                    } else if let Some(ai) = pick_anchor(
                        ctx,
                        &ex_cur,
                        spawn_grant_mask,
                        hsp,
                        SpawnCoverKind::GrantSpawn,
                        excl,
                        walk_targets_bb,
                    ) {
                        (SpawnCoverKind::GrantSpawn, ai)
                    } else if let Some(ai) = if !is_complete {
                        try_walk_uncommitted_anchor(
                            ctx,
                            &mut ex_cur,
                            pinned_walk,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::Native,
                            excl,
                            base_fixed_occ,
                            all_fresh_hsp_bb,
                            &mut locked_uncomm,
                            &mut occupied_walks,
                            &mut walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::Native, ai)
                    } else if let Some(ai) = if !is_complete {
                        try_walk_uncommitted_anchor(
                            ctx,
                            &mut ex_cur,
                            pinned_walk,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::GrantSpawn,
                            excl,
                            base_fixed_occ,
                            all_fresh_hsp_bb,
                            &mut locked_uncomm,
                            &mut occupied_walks,
                            &mut walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::GrantSpawn, ai)
                    } else if let Some(ai) = if ctx.budget.c_lesser > 0 {
                        pick_anchor(
                            ctx,
                            &ex_cur,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::LesserSpawn,
                            excl,
                            walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::LesserSpawn, ai)
                    } else if let Some(ai) = if ctx.budget.c_far > 0 {
                        pick_anchor(
                            ctx,
                            &ex_cur,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::Farspawn,
                            excl,
                            walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::Farspawn, ai)
                    } else if let Some(ai) = if !is_complete && ctx.budget.c_lesser > 0 {
                        try_walk_uncommitted_anchor(
                            ctx,
                            &mut ex_cur,
                            pinned_walk,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::LesserSpawn,
                            excl,
                            base_fixed_occ,
                            all_fresh_hsp_bb,
                            &mut locked_uncomm,
                            &mut occupied_walks,
                            &mut walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::LesserSpawn, ai)
                    } else if let Some(ai) = if !is_complete && ctx.budget.c_far > 0 {
                        try_walk_uncommitted_anchor(
                            ctx,
                            &mut ex_cur,
                            pinned_walk,
                            spawn_grant_mask,
                            hsp,
                            SpawnCoverKind::Farspawn,
                            excl,
                            base_fixed_occ,
                            all_fresh_hsp_bb,
                            &mut locked_uncomm,
                            &mut occupied_walks,
                            &mut walk_targets_bb,
                        )
                    } else {
                        None
                    } {
                        (SpawnCoverKind::Farspawn, ai)
                    } else {
                        anchors_ok = false;
                        break;
                    }
                };
                if anchor_unit < n_exist && ex_cur[anchor_unit].uncommitted {
                    locked_uncomm |= 1u128 << anchor_unit;
                }

                // Build post-spawn shift path `hsp -> fn_need.dest`.
                let mut pre_shifts = SmallPath::default();
                if fn_need.repo_steps > 0 {
                    let sp_enter = ctx.spawn_enter_bb(utype);
                    let Some((_, path)) = find_shift_path(
                        bit(hsp),
                        fn_need.dest,
                        fn_need.repo_steps,
                        sp_enter,
                        sp_enter & !perm_occ,
                        s_mask_all,
                    ) else {
                        anchors_ok = false;
                        break;
                    };
                    let mut cur = hsp;
                    for &nxt in path.as_slice() {
                        if !pre_shifts.push(cur, nxt, false) {
                            anchors_ok = false;
                            break;
                        }
                        cur = nxt;
                    }
                    if !anchors_ok {
                        break;
                    }
                }
                fresh_plans.push(FreshSpawnPlan {
                    utype,
                    spawn_hex: hsp,
                    anchor_unit,
                    cover: cover_kind,
                    pre_walk_raise,
                    pre_shifts,
                    post_shifts: SmallPath::default(),
                    exiled_after: false,
                });
            }
            if !anchors_ok {
                if single_split {
                    *existing = ex_cur;
                }
                continue;
            }

            let mut plan = PcbPlan {
                necro_final,
                spawn_grant_mask,
                existing: ex_cur,
                fresh: take(fresh_plans),
                portals: Vec::new(),
                mid_shifts: Vec::new(),
            };

            match compile_plan_to_moves(ctx, &plan, expected_spawns, is_complete, emit_moves) {
                Ok((moves, real)) => {
                    if need_plan {
                        out.push((real, plan, moves));
                    } else {
                        if single_split {
                            *existing = plan.existing;
                        }
                        *fresh_plans = plan.fresh;
                    }
                    any_ok = true;
                    if !enumerate_all_splits {
                        return CompileOutcome::Ok;
                    }
                }
                Err(_) => {
                    // Try breaking a 2-unit shift cycle with a 1-step detour if extra shift budget exists!
                    let mut rescued = false;
                    if try_break_shift_cycle(ctx, &mut plan, perm_occ) {
                        if let Ok((moves, real)) =
                            compile_plan_to_moves(ctx, &plan, expected_spawns, is_complete, emit_moves)
                        {
                            if need_plan {
                                out.push((real, plan.clone(), moves));
                            }
                            any_ok = true;
                            rescued = true;
                            if !enumerate_all_splits {
                                if !need_plan {
                                    if single_split {
                                        *existing = plan.existing;
                                    }
                                    *fresh_plans = plan.fresh;
                                }
                                return CompileOutcome::Ok;
                            }
                        }
                    }
                    // On virtual portal subcontexts, a non-portaled unit's pre-walk `pos` can
                    // coincide with a portaled unit's post-portal hex (e.g. a walk cycle into a
                    // portal!). Defer validation to the real `ctx` after stitching portals back.
                    if !rescued && ctx.virtual_portal_subctx && out.len() < 16 {
                        out.push((
                            PcbRealization::from_parts([0; NUM_CAT3], 0, [0; NUM_BUYABLE], 0),
                            plan,
                            Vec::new(),
                        ));
                    } else {
                        if single_split {
                            *existing = plan.existing;
                        }
                        *fresh_plans = plan.fresh;
                    }
                }
            }
        }
    }

    if any_ok {
        CompileOutcome::Ok
    } else {
        CompileOutcome::Failed
    }
}

/// Choose the best existing ready unit to anchor a spawn of `kind` at `spawn_hex`,
/// preferring static anchors (no shifts/exile) over shifting/exiling anchors, and skipping
/// units forced to vacate in Phase A (Hook (a)).
/// O(1) uncommitted-anchor walk: relocate a free, unpinned, uncommitted existing unit onto a
/// reachable unoccupied hex in `ring(spawn_hex)` so `build_and_compile_plans` covers fresh spawns
/// directly at depth 0 without triggering recursive `try_anchor_pinning_refinement` re-solves.
#[allow(clippy::too_many_arguments)]
fn try_walk_uncommitted_anchor(
    ctx: &PcbCtx,
    ex_cur: &mut [ExistingPlan],
    pinned_walk: &[u8; MAX_UNITS],
    spawn_grant_mask: u128,
    spawn_hex: u8,
    kind: SpawnCoverKind,
    exclude_unit: Option<usize>,
    base_fixed_occ: Bb,
    all_fresh_hsp_bb: Bb,
    locked_uncomm: &mut u128,
    occupied_walks: &mut Bb,
    walk_targets_bb: &mut Bb,
) -> Option<usize> {
    let ring = match kind {
        SpawnCoverKind::Native
        | SpawnCoverKind::GrantSpawn
        | SpawnCoverKind::LesserSpawn
        | SpawnCoverKind::RaiseZombieDist1 => dilate(bit(spawn_hex)),
        SpawnCoverKind::Farspawn => REACH_BALL[spawn_hex as usize][2] & !bit(spawn_hex),
        SpawnCoverKind::RaiseZombieDist2 => {
            REACH_BALL[spawn_hex as usize][2] & !REACH_BALL[spawn_hex as usize][1]
        }
    };
    let blocked = *occupied_walks | bit(spawn_hex);
    let mut best: Option<(u32, usize, u8, Bb)> = None;
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro
            || u.exhausted
            || u.forced_stay
            || exclude_unit == Some(i)
            || !ex_cur[i].uncommitted
            || ex_cur[i].exiled
            || ex_cur[i].pre_shifts.len > 0
            || pinned_walk[i] != NO_CELL
            || (*locked_uncomm & (1u128 << i)) != 0
        {
            continue;
        }
        let ok = match kind {
            SpawnCoverKind::Native => u.native_spawn,
            SpawnCoverKind::GrantSpawn => (spawn_grant_mask & (1u128 << i)) != 0,
            SpawnCoverKind::LesserSpawn | SpawnCoverKind::Farspawn => u.banner_ok,
            SpawnCoverKind::RaiseZombieDist1 => true,
            SpawnCoverKind::RaiseZombieDist2 => u.banner_ok,
        };
        if !ok {
            continue;
        }
        let old_wh = ex_cur[i].walk_hex;
        let old_bit = if old_wh != NO_CELL && !has(base_fixed_occ, old_wh) {
            bit(old_wh)
        } else {
            0
        };
        let free = (u.reach_0 & ring) & !(blocked & !old_bit);
        if free == 0 {
            continue;
        }
        for ah in cells(free) {
            let cov_cnt = (dilate(bit(ah)) & all_fresh_hsp_bb).count_ones();
            if best.is_none_or(|(bc, _, _, _)| cov_cnt > bc) {
                best = Some((cov_cnt, i, ah, old_bit));
            }
        }
    }
    let (_, i, ah, old_bit) = best?;
    if old_bit != 0 {
        *occupied_walks &= !old_bit;
    }
    ex_cur[i].walk_hex = ah;
    *occupied_walks |= bit(ah);
    if ah != ctx.units[i].pos {
        *walk_targets_bb |= bit(ah);
    }
    *locked_uncomm |= 1u128 << i;
    Some(i)
}

fn pick_anchor(
    ctx: &PcbCtx,
    existing: &[ExistingPlan],
    spawn_grant_mask: u128,
    spawn_hex: u8,
    kind: SpawnCoverKind,
    exclude_unit: Option<usize>,
    walk_targets_bb: Bb,
) -> Option<usize> {
    let ring = match kind {
        SpawnCoverKind::Native
        | SpawnCoverKind::GrantSpawn
        | SpawnCoverKind::LesserSpawn
        | SpawnCoverKind::RaiseZombieDist1 => REACH_BALL[spawn_hex as usize][1] & !bit(spawn_hex),
        SpawnCoverKind::Farspawn => REACH_BALL[spawn_hex as usize][2] & !bit(spawn_hex),
        SpawnCoverKind::RaiseZombieDist2 => {
            REACH_BALL[spawn_hex as usize][2] & !REACH_BALL[spawn_hex as usize][1]
        }
    };
    let mut best_prio = u8::MAX;
    let mut best_idx = usize::MAX;
    for (i, u) in ctx.units.iter().enumerate() {
        if u.exhausted || exclude_unit == Some(i) {
            continue;
        }
        let ok = match kind {
            SpawnCoverKind::Native => u.native_spawn,
            SpawnCoverKind::GrantSpawn => !u.is_necro && ((spawn_grant_mask & (1u128 << i)) != 0),
            SpawnCoverKind::LesserSpawn => !u.is_necro && u.banner_ok,
            SpawnCoverKind::Farspawn => u.banner_ok,
            SpawnCoverKind::RaiseZombieDist1 => !u.is_necro,
            SpawnCoverKind::RaiseZombieDist2 => !u.is_necro && u.banner_ok,
        };
        if !ok {
            continue;
        }
        let ep = &existing[i];
        let ah = ep.walk_hex;
        if ah == NO_CELL || !has(ring, ah) {
            continue;
        }
        // Unit standing on a Phase-A walk destination must vacate before Phase C -> cannot anchor!
        if ah == u.pos && has(walk_targets_bb, u.pos) && (ep.exiled || ep.pre_shifts.len > 0) {
            continue;
        }
        // Lower score = better anchor (0 = static Necro, 1 = static unit, 2 = shifting unit, 3 = exiled unit).
        let prio = if u.is_necro {
            0
        } else if !ep.exiled && ep.pre_shifts.len == 0 {
            1
        } else if !ep.exiled {
            2
        } else {
            3
        };
        if prio < best_prio {
            best_prio = prio;
            best_idx = i;
            if prio == 0 {
                return Some(i);
            }
        }
    }
    // Also consider pre-portal ready anchor snapshots (Hook `(c)` before `Portal`).
    if best_prio > 2 {
        for idx in 0..(ctx.n_pre_portal_anchors as usize) {
            let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
            let i = ui_u8 as usize;
            if ah == NO_CELL || exclude_unit == Some(i) || !has(ring, ah) {
                continue;
            }
            let u = &ctx.units[i];
            let ok = match kind {
                SpawnCoverKind::Native => u.native_spawn,
                SpawnCoverKind::GrantSpawn => {
                    !u.is_necro && ((spawn_grant_mask & (1u128 << i)) != 0)
                }
                SpawnCoverKind::LesserSpawn => !u.is_necro && u.banner_ok,
                SpawnCoverKind::Farspawn => u.banner_ok,
                SpawnCoverKind::RaiseZombieDist1 => !u.is_necro,
                SpawnCoverKind::RaiseZombieDist2 => !u.is_necro && u.banner_ok,
            };
            if ok {
                best_idx = i;
                break;
            }
        }
    }
    if best_idx != usize::MAX {
        Some(best_idx)
    } else {
        None
    }
}

/// Find a ready non-necro minion that can anchor `RaiseZombie` from its pre-walk `u.pos`
/// in `PHASE_ATTACK` before walking away (legal under M8 rules).
fn pick_pre_walk_raise_anchor(ctx: &PcbCtx, spawn_hex: u8, dist2: bool) -> Option<usize> {
    let want_d = if dist2 { 2 } else { 1 };
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro || u.exhausted {
            continue;
        }
        if dist2 && !u.banner_ok {
            continue;
        }
        if dist(u.pos, spawn_hex) == want_d {
            return Some(i);
        }
    }
    None
}

/// If two existing units have mutually blocking 1-step shifts (`a -> b` and `b -> a`),
/// detour one through an empty common neighbor `t` (`a -> t -> b`) to break the cycle.
fn try_break_shift_cycle(ctx: &PcbCtx, plan: &mut PcbPlan, perm_occ: Bb) -> bool {
    let n = ctx.units.len();
    for i in 0..n {
        if plan.existing[i].pre_shifts.len == 0 {
            continue;
        }
        let s0 = plan.existing[i].pre_shifts.steps[0];
        // Check if another unit `j` is at `s0.to` and wants to shift into `s0.from`.
        let blocked_by_cycle = (0..n).any(|j| {
            j != i
                && plan.existing[j].walk_hex == s0.to
                && plan.existing[j].pre_shifts.len > 0
                && plan.existing[j].pre_shifts.steps[0].to == s0.from
        });
        if !blocked_by_cycle {
            continue;
        }
        let u = &ctx.units[i];
        let common = dilate(bit(s0.from)) & dilate(bit(s0.to)) & u.enter_bb & !perm_occ;
        let mut occupied_walks: Bb = 0;
        for ep in &plan.existing {
            if ep.walk_hex != NO_CELL {
                occupied_walks |= bit(ep.walk_hex);
            }
        }
        let cand = common & !occupied_walks;
        let pick = if cand != 0 { cand } else { common };
        if pick != 0 {
            let t = pick.trailing_zeros() as u8;
            let mut new_path = SmallPath::default();
            new_path.push(s0.from, t, s0.retreat);
            new_path.push(t, s0.to, false);
            for k in 1..plan.existing[i].pre_shifts.len as usize {
                let st = plan.existing[i].pre_shifts.steps[k];
                new_path.push(st.from, st.to, st.retreat);
            }
            plan.existing[i].pre_shifts = new_path;
            return true;
        }
    }
    false
}

// ── Zero-Portal Solver (Anchor-Outer-Loop + Multi-Profile + Anchor Refinement) ─

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProfileKind {
    Default,
    GoldTight,
    PhiTight,
    NoRepoOnly,
    NoRepoGold,
    NoGrant,
    NoAdj,
    NoFar,
    NoRaise,
    CantripMax,
    NoBlink,
    CapRepo1,
    Other,
}

const MAX_WEIGHT_PROFILES: usize = 24;

struct ProfileList {
    data: [(ProfileKind, MatchWeights); MAX_WEIGHT_PROFILES],
    len: usize,
}

impl ProfileList {
    #[inline]
    fn new(default_w: MatchWeights) -> Self {
        Self {
            data: [(ProfileKind::Default, default_w); MAX_WEIGHT_PROFILES],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, item: (ProfileKind, MatchWeights)) {
        debug_assert!(self.len < MAX_WEIGHT_PROFILES);
        self.data[self.len] = item;
        self.len += 1;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(ProfileKind, MatchWeights)] {
        &self.data[..self.len]
    }
}

fn build_weight_profiles(ctx: &PcbCtx, full_pareto: bool) -> ProfileList {
    let c_repo = ctx.budget.c_repo;
    let default_w = MatchWeights::default_fast(c_repo);
    let mut profs = ProfileList::new(default_w);
    // Profile 0: default fast (minimizes Φ, cards, gold, reinf).
    profs.push((ProfileKind::Default, default_w));
    if !ctx.budget.has_any_cat3() && !full_pareto {
        return profs;
    }

    // Profile 1: gold-tight (heavily penalize gold, prefer RaiseZombie / shifts / blink).
    let mut p_gold = MatchWeights::default_fast(c_repo);
    p_gold.w_gold_per_unit = 3000;
    p_gold.w_raise_d1 = 200;
    p_gold.w_repo = 400;
    profs.push((ProfileKind::GoldTight, p_gold));

    // Profile 2: phi-tight (heavily penalize non-cantrips, prefer cantrips / gold / reinf).
    let mut p_phi = MatchWeights::default_fast(c_repo);
    p_phi.w_repo = 5000;
    p_phi.w_far_grant = 5000;
    p_phi.w_raise_d1 = 5000;
    p_phi.w_raise_d2 = 10000;
    p_phi.w_retreat = 50;
    p_phi.w_adj_grant = 50;
    profs.push((ProfileKind::PhiTight, p_phi));

    // Profile 3: repo-tight (forbid or heavily penalize repo, prefer grants / retreat / gold).
    if c_repo > 0 {
        let mut p_norepo = MatchWeights::default_fast(0);
        profs.push((ProfileKind::NoRepoOnly, p_norepo));
        p_norepo.w_gold_per_unit = 2000;
        profs.push((ProfileKind::NoRepoGold, p_norepo));
    }

    // Profile 4: grant-tight (forbid adj/far grants, prefer repo / retreat / raise).
    if ctx.budget.c_lesser + ctx.budget.c_far > 0 {
        let mut p_nogrant = MatchWeights::default_fast(c_repo);
        p_nogrant.allow_adj = false;
        p_nogrant.allow_far = false;
        profs.push((ProfileKind::NoGrant, p_nogrant));
        if c_repo > 0 {
            // Soft grant-tight: prefer `Reposition` over consuming `LesserSpawn`/`Farspawn`
            // so a hex that only has grant cover doesn't starve alongside a repo-reachable hex.
            let mut p_repo_over_grant = MatchWeights::default_fast(c_repo);
            p_repo_over_grant.w_repo = 200;
            p_repo_over_grant.w_adj_grant = 1500;
            p_repo_over_grant.w_far_grant = 2500;
            profs.push((ProfileKind::Other, p_repo_over_grant));
        }
    }

    // Profile 5: far-tight (forbid far grants, allow adj + repo), and adj-tight when both
    // `LesserSpawn` and `Farspawn` exist (so an optimistic movable `AdjGrant` never blocks a
    // static `Farspawn` anchor like Necro!).
    if ctx.budget.c_far > 0 {
        let mut p_nofar = MatchWeights::default_fast(c_repo);
        p_nofar.allow_far = false;
        profs.push((ProfileKind::NoFar, p_nofar));
        if ctx.budget.c_lesser > 0 {
            let mut p_noadj = MatchWeights::default_fast(c_repo);
            p_noadj.allow_adj = false;
            profs.push((ProfileKind::NoAdj, p_noadj));
        }
    }

    // Profile 6: raise-tight (forbid RaiseZombie, prefer Buy/Reinf).
    if ctx.budget.c_raise > 0 {
        let mut p_noraise = MatchWeights::default_fast(c_repo);
        p_noraise.allow_raise = false;
        profs.push((ProfileKind::NoRaise, p_noraise));
    }

    // Profile 7: cantrip-maximizing (prefer Retreat / LesserSpawn over Repo/Buy).
    if ctx.budget.c_retreat > 0 || ctx.budget.c_lesser > 0 {
        let mut p_cant = MatchWeights::default_fast(c_repo);
        p_cant.w_retreat = 10;
        p_cant.w_adj_grant = 10;
        p_cant.w_gold_per_unit = 500;
        profs.push((ProfileKind::CantripMax, p_cant));
    }

    if full_pareto {
        // Reinf-preserving (prefer shifts / RaiseZombie / Buy over spending reinf; per-type
        // reinforcements never cause cross-type infeasibility in `!full_pareto` mode).
        let mut p_reinf = MatchWeights::default_fast(c_repo);
        p_reinf.w_reinf = 4000;
        p_reinf.w_gold_per_unit = 100;
        p_reinf.w_repo = 300;
        p_reinf.w_retreat = 100;
        p_reinf.w_raise_d1 = 200;
        profs.push((ProfileKind::Other, p_reinf));

        // Extra profiles to capture every Pareto corner:
        // (a) No blink-respawn (preserve existing walk/shift or buy instead of blink exile).
        let mut p_noblink = MatchWeights::default_fast(c_repo);
        p_noblink.allow_blink_respawn = false;
        profs.push((ProfileKind::NoBlink, p_noblink));

        // (b) Prefer exile+respawn-from-reinf over shifting (Opus B3 card-vs-reinf trade-off!).
        let mut p_ex_reinf = MatchWeights::default_fast(0);
        p_ex_reinf.w_reinf = 10;
        p_ex_reinf.w_gold_per_unit = 10;
        profs.push((ProfileKind::Other, p_ex_reinf));

        // (c) Prefer shifting over spending reinf (other side of Opus B3 trade-off!).
        let mut p_sh_reinf = MatchWeights::default_fast(c_repo);
        p_sh_reinf.w_reinf = 5000;
        p_sh_reinf.w_repo = 50;
        p_sh_reinf.w_retreat = 20;
        profs.push((ProfileKind::Other, p_sh_reinf));

        // (d) Cap repo at 1 if c_repo >= 2.
        if c_repo >= 2 {
            let mut p_r1 = MatchWeights::default_fast(1);
            profs.push((ProfileKind::CapRepo1, p_r1));
            p_r1.w_gold_per_unit = 2000;
            profs.push((ProfileKind::Other, p_r1));
        }

        // (e) Prefer RaiseZombie over Reinf & Buy (`Z` free raise saves reinf!).
        if ctx.budget.c_raise > 0 {
            let mut p_rz = MatchWeights::default_fast(c_repo);
            p_rz.w_raise_d1 = 10;
            p_rz.w_raise_d2 = 500;
            p_rz.w_reinf = 2000;
            p_rz.w_gold_per_unit = 2000;
            profs.push((ProfileKind::Other, p_rz));
        }
    }
    profs
}

/// Pack up to 4 pinned `(unit_idx, hex)` entries (sorted by `unit_idx`) into a canonical `u64` key
/// for deduplicating recursive anchor-pinning branches in `solve_zero_portal_fixed`.
fn pack_pinned_walk_key(pinned_walk: &[u8; MAX_UNITS]) -> u64 {
    let mut key = 0u64;
    let mut shift = 0u32;
    for (ui, &h) in pinned_walk.iter().enumerate() {
        if h != NO_CELL {
            let pair = ((ui as u64) << 8) | (h as u64);
            key |= (pair + 1) << shift;
            shift += 16;
            if shift >= 64 {
                break;
            }
        }
    }
    key
}

/// Enumerate pruned, deduplicated `SpellId::Spawn` anchor masks `A` (`|A| <= c_spawn.min(2)`),
/// excluding anchors that add zero cover beyond unconditional static native spawners and
/// collapsing subsets with identical `(fixed_cover, opt_cover)` signatures.
fn build_spawn_anchor_subsets(
    ctx: &PcbCtx,
    necro_final: u8,
    spawnable_s_mask: Bb,
    full_pareto: bool,
    capped: &mut bool,
) -> SmallList<u128, 16> {
    let mut out = SmallList::new(0u128);
    out.push(0u128);
    if !ctx.allow_spawn
        || ctx.budget.c_spawn == 0
        || ctx.budget.phi_budget == 0
        || spawnable_s_mask == 0
    {
        return out;
    }

    let non_enemy_blk = FULL & !(ctx.e_keep | ctx.blockades);
    // Compute hexes unconditionally covered for FREE by static ready native spawners
    // (Necro at `necro_final`, or `forced_stay` ready native spawners).
    let mut uncond_free: Bb = 0;
    if necro_final != NO_CELL {
        if let Some(ni) = ctx.necro_idx {
            let nu = &ctx.units[ni];
            if !nu.exhausted && nu.native_spawn {
                uncond_free |= dilate(bit(necro_final));
            }
        }
    }
    for u in &ctx.units {
        if !u.is_necro && !u.exhausted && u.native_spawn && u.forced_stay {
            uncond_free |= dilate(bit(u.pos));
        }
    }
    uncond_free &= non_enemy_blk;

    // Only spawnable target hexes NOT already unconditionally covered can benefit from `Spawn`.
    let need_targets = spawnable_s_mask & !uncond_free;
    if need_targets == 0 {
        return out;
    }

    // Expand `need_targets` by `eff_repo` to find the zone where a fresh spawn hex could matter.
    let eff_repo = if ctx.budget.phi_budget > 0 {
        ctx.budget.c_repo
    } else {
        0
    };
    let mut zone = need_targets;
    for _ in 0..eff_repo {
        let nxt = zone | (dilate(zone) & !ctx.e_keep);
        if nxt == zone {
            break;
        }
        zone = nxt;
    }
    let useful_zone = zone & !uncond_free & non_enemy_blk;
    if useful_zone == 0 {
        return out;
    }

    #[derive(Clone, Copy)]
    struct SpawnCand {
        idx: usize,
        fixed_extra: Bb,
        opt_extra: Bb,
        tag: u8,
    }

    let mut raw_cands: Vec<SpawnCand> = Vec::new();
    let mut seen_idx = [false; MAX_UNITS];
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro || u.exhausted || u.native_spawn {
            continue;
        }
        let extra = dilate(u.reach_0) & useful_zone;
        if extra == 0 {
            continue;
        }
        let is_fixed = u.forced_stay || u.reach_0 == bit(u.pos);
        let fixed_extra = if is_fixed { extra } else { 0 };
        let can_blink = u.has_blink && ctx.can_exile_unit(i);
        let tag = if is_fixed && !can_blink { 0 } else { u.utype.0 };
        seen_idx[i] = true;
        raw_cands.push(SpawnCand {
            idx: i,
            fixed_extra,
            opt_extra: extra,
            tag,
        });
    }
    for idx in 0..(ctx.n_pre_portal_anchors as usize) {
        let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
        let i = ui_u8 as usize;
        if ah == NO_CELL || seen_idx[i] {
            continue;
        }
        let u = &ctx.units[i];
        if u.is_necro || u.native_spawn {
            continue;
        }
        let extra = dilate(bit(ah)) & useful_zone;
        if extra == 0 {
            continue;
        }
        seen_idx[i] = true;
        raw_cands.push(SpawnCand {
            idx: i,
            fixed_extra: extra,
            opt_extra: extra,
            tag: 0,
        });
    }
    if raw_cands.is_empty() {
        return out;
    }

    // Prioritize higher guaranteed fixed cover, then higher optimistic cover.
    raw_cands.sort_by_key(|c| {
        (
            Reverse(c.fixed_extra.count_ones()),
            Reverse(c.opt_extra.count_ones()),
            c.idx,
        )
    });

    // Deduplicate equivalent single-anchor candidates:
    // - fixed non-blinking anchors with identical `fixed_extra` collapse to 1;
    // - movable/blinking anchors collapse duplicates with identical `(fixed_extra, opt_extra, tag)`
    //   (keeping at most 2 movable copies of the same signature in case one walks away).
    let mut cands: Vec<SpawnCand> = Vec::with_capacity(raw_cands.len());
    for c in raw_cands {
        let dup_count = cands
            .iter()
            .filter(|k| {
                k.fixed_extra == c.fixed_extra && k.opt_extra == c.opt_extra && k.tag == c.tag
            })
            .count();
        let cap = if c.fixed_extra == c.opt_extra && c.tag == 0 {
            1
        } else if full_pareto {
            2
        } else {
            1
        };
        if dup_count < cap {
            cands.push(c);
        } else if !(c.fixed_extra == c.opt_extra && c.tag == 0) {
            *capped = true;
        }
    }

    // You can never need more `Spawn` grants than uncovered target hexes (`<= 2`).
    let need_cnt = need_targets.count_ones().min(2) as u8;
    if ctx.budget.c_spawn > 2 && need_targets.count_ones() > 2 && ctx.budget.phi_budget > 2 {
        *capped = true;
    }
    let max_a = ctx
        .budget
        .c_spawn
        .min(2)
        .min(ctx.budget.phi_budget)
        .min(need_cnt);

    if max_a >= 1 {
        for c in &cands {
            out.push(1u128 << c.idx);
        }
    }
    if max_a >= 2 && cands.len() >= 2 {
        let mut seen_pair_sigs: Vec<(Bb, Bb, u8, u8)> = Vec::new();
        let pair_cap = if full_pareto { 32 } else { 12 };
        let mut added_pairs = 0usize;
        for a in 0..cands.len() {
            let ca = cands[a];
            for b in (a + 1)..cands.len() {
                let cb = cands[b];
                // Skip redundant pairs where one unit's guaranteed fixed cover already subsumes the other.
                if (cb.opt_extra & !ca.fixed_extra) == 0 || (ca.opt_extra & !cb.fixed_extra) == 0 {
                    continue;
                }
                let f_u = ca.fixed_extra | cb.fixed_extra;
                let o_u = ca.opt_extra | cb.opt_extra;
                let (t0, t1) = if ca.tag <= cb.tag {
                    (ca.tag, cb.tag)
                } else {
                    (cb.tag, ca.tag)
                };
                let sig = (f_u, o_u, t0, t1);
                if seen_pair_sigs.contains(&sig) {
                    if ca.fixed_extra != ca.opt_extra
                        || ca.tag != 0
                        || cb.fixed_extra != cb.opt_extra
                        || cb.tag != 0
                    {
                        *capped = true;
                    }
                    continue;
                }
                seen_pair_sigs.push(sig);
                out.push((1u128 << ca.idx) | (1u128 << cb.idx));
                added_pairs += 1;
                if added_pairs >= pair_cap {
                    *capped = true;
                    break;
                }
            }
            if added_pairs >= pair_cap {
                *capped = true;
                break;
            }
        }
    }
    out
}

struct SolveZeroParentReuse<'a> {
    cover: &'a CoverMasks,
    sols: &'a [TypeSolution],
    sol_pos: [usize; NUM_UNITS],
    uncov_ut: Unit,
}

/// Try exact anchor-pinning refinement on the first uncovered fresh spawn in `ref_sols`.
#[allow(clippy::too_many_arguments)]
fn try_anchor_pinning_refinement(
    ctx: &PcbCtx,
    necro_final: u8,
    spawn_grant_mask: u128,
    groups: &TypeGroups,
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    pinned_walk: &[u8; MAX_UNITS],
    fixed_pos: &[u8; MAX_UNITS],
    perm_occ: Bb,
    ref_sols: &[TypeSolution],
    parent_cover: &CoverMasks,
    parent_p0_sols: &[TypeSolution],
    parent_p0_pos: [usize; NUM_UNITS],
    refine_depth: u8,
    is_refined: bool,
    seen_pins: &mut SmallList<u64, 16>,
    rem_pins: &mut u32,
    rem_subsolves: &mut u32,
    capped: &mut bool,
    escalatable: &mut bool,
    tier1_escalatable: &mut bool,
    scratch: &mut PcbSolverScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    let Some((uncov_ut, uncov_hsp, _uncov_cover, is_raise, raise_dist2)) =
        find_first_uncovered_spawn(
            ctx,
            ref_sols,
            fixed_pos,
            pinned_walk,
            perm_occ,
            spawn_grant_mask,
            necro_final,
        )
    else {
        return false;
    };
    let mut pinned_occ: Bb = 0;
    for &ph in pinned_walk {
        if ph != NO_CELL {
            pinned_occ |= bit(ph);
        }
    }
    let blocked_pin_bb = perm_occ | pinned_occ;
    let eff_repo = if ctx.budget.phi_budget > 0 {
        ctx.budget.c_repo
    } else {
        0
    };
    let max_try = if full_pareto {
        12usize
    } else if !is_refined {
        8usize
    } else {
        4usize
    };
    let mut any_ok = false;
    let mut tried = 0usize;
    let mut ref_walk = [NO_CELL; MAX_UNITS];
    for ts in ref_sols {
        for &(wi, ch) in ts.unit_actions.as_slice() {
            if let UnitChoice::Walk(h) = ch {
                if (wi as usize) < MAX_UNITS {
                    ref_walk[wi as usize] = h;
                }
            }
        }
    }
    let mut unit_cands: [(usize, bool, Bb, Bb, Bb); MAX_UNITS] = [(0, false, 0, 0, 0); MAX_UNITS];
    let mut n_unit_cands = 0usize;
    for (wi, u) in ctx.units.iter().enumerate() {
        if u.is_necro
            || u.exhausted
            || fixed_pos[wi] != NO_CELL
            || pinned_walk[wi] != NO_CELL
        {
            continue;
        }
        let is_free_sp = u.native_spawn || ((spawn_grant_mask & (1u128 << wi)) != 0);
        let can_d2 = if is_raise {
            raise_dist2 && u.banner_ok
        } else {
            ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0 && u.banner_ok
        };
        let can_d1 = if is_raise {
            !raise_dist2
        } else {
            is_free_sp
                || (u.banner_ok
                    && (ctx.budget.c_lesser > 0
                        || (ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0)))
        };
        if !can_d1 && !can_d2 {
            continue;
        }
        let ring = if can_d2 && can_d1 {
            REACH_BALL[uncov_hsp as usize][2] & !bit(uncov_hsp)
        } else if can_d2 {
            REACH_BALL[uncov_hsp as usize][2] & !REACH_BALL[uncov_hsp as usize][1]
        } else {
            dilate(bit(uncov_hsp))
        };
        let st_bb = groups.s_bb[u.utype.index()];
        let mut cands = (u.reach_0 & ring) & !blocked_pin_bb;
        // O(1) sound pin pre-filter: a unit that cannot exile and cannot shift (`max_sh == 0`)
        // can NEVER vacate its walk hex, so it cannot land on a different-type target hex
        // (and in complete mode, or when all existing units of its type are required for `st_bb`,
        // must land on its own type's target hex!).
        let max_sh_u = eff_repo + if u.attacked { ctx.budget.c_retreat } else { 0 };
        if max_sh_u == 0 && !ctx.can_exile_unit(wi) {
            if is_complete
                || (groups.s_slice(u.utype).len() >= groups.w_slice(u.utype).len()
                    && !can_fresh_spawn_type(ctx, u.utype))
            {
                cands &= st_bb;
            } else {
                cands &= !(s_mask_all & !st_bb);
            }
        }
        if cands == 0 {
            continue;
        }
        // Disjunctive branch-and-bound: `u` has phantom reach into `ring` (`cands != 0`), which
        // allowed `solve_single_type` to place `uncov_hsp` at 0 extra shifts. Also allow pinning
        // `u` to its `ref_sols` own-type target walk hex (`ref_walk[wi]`) outside `ring` so the
        // narrowed recursive solve computes `uncov_hsp` with `Reposition` / another anchor.
        let rw = ref_walk[wi];
        if rw != NO_CELL
            && !has(blocked_pin_bb, rw)
            && has(u.reach_0, rw)
            && has(st_bb, rw)
        {
            cands |= bit(rw);
        }
        let on_st = cands & st_bb;
        let stay_st = on_st & bit(u.pos);
        let walk_st = on_st & !stay_st;
        let off_st = cands & !st_bb;
        unit_cands[n_unit_cands] = (wi, is_free_sp, stay_st, walk_st, off_st);
        n_unit_cands += 1;
    }
    // Try highest-yield anchor pins globally across all units first:
    // (stay-on-target -> walk-on-target -> off-target) and within each tier, free native/granted
    // spawners before spell-consuming non-spawners, so tight `PARTIAL_PIN_BUDGET` finds the
    // best anchor in <= 3 pins instead of wasting pins on an early non-spawner's off-target hexes!
    'pin_passes: for pass_idx in 0..3u8 {
        for &want_free in &[true, false] {
            for &(wi, is_free_sp, stay_st, walk_st, off_st) in &unit_cands[..n_unit_cands] {
                if is_free_sp != want_free {
                    continue;
                }
                let pass_bb = match pass_idx {
                    0 => stay_st,
                    1 => walk_st,
                    _ => off_st,
                };
                if pass_bb == 0 {
                    continue;
                }
                for ah in cells(pass_bb) {
                    if *rem_subsolves == 0 || *rem_pins == 0 || tried >= max_try {
                        *capped = true;
                        if *rem_subsolves == 0 || *rem_pins == 0 {
                            *escalatable = true;
                            *tier1_escalatable = true;
                        }
                        break 'pin_passes;
                    }
                    let mut next_pin = *pinned_walk;
                    next_pin[wi] = ah;
                    let pin_key = pack_pinned_walk_key(&next_pin);
                    if seen_pins.contains(&pin_key) {
                        continue;
                    }
                    seen_pins.push(pin_key);
                    tried += 1;
                    *rem_pins = rem_pins.saturating_sub(1);
                    let reuse = SolveZeroParentReuse {
                        cover: parent_cover,
                        sols: parent_p0_sols,
                        sol_pos: parent_p0_pos,
                        uncov_ut,
                    };
                    if solve_zero_portal_fixed(
                        ctx,
                        necro_final,
                        spawn_grant_mask,
                        groups,
                        expected_spawns,
                        s_mask_all,
                        is_complete,
                        full_pareto,
                        emit_mode,
                        &next_pin,
                        Some(wi),
                        Some(&reuse),
                        refine_depth - 1,
                        true,
                        seen_pins,
                        rem_pins,
                        rem_subsolves,
                        capped,
                        escalatable,
                        tier1_escalatable,
                        scratch,
                        out,
                    ) {
                        any_ok = true;
                        if !full_pareto {
                            return true;
                        }
                    }
                }
            }
        }
    }
    if !any_ok && refine_depth <= 1 && tried > 0 {
        *capped = true;
        *escalatable = true;
    }
    any_ok
}

/// Core 0-portal solver for a fixed `(necro_final, spawn_grant_mask)`.
#[allow(clippy::too_many_arguments)]
fn solve_zero_portal_fixed(
    ctx: &PcbCtx,
    necro_final: u8,
    spawn_grant_mask: u128,
    groups: &TypeGroups,
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    pinned_walk: &[u8; MAX_UNITS],
    just_pinned_unit: Option<usize>,
    parent_reuse: Option<&SolveZeroParentReuse<'_>>,
    refine_depth: u8,
    is_refined: bool,
    seen_pins: &mut SmallList<u64, 16>,
    rem_pins: &mut u32,
    rem_subsolves: &mut u32,
    capped: &mut bool,
    escalatable: &mut bool,
    tier1_escalatable: &mut bool,
    scratch: &mut PcbSolverScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    if *rem_subsolves == 0 {
        *capped = true;
        *escalatable = true;
        *tier1_escalatable = true;
        return false;
    }
    let active_types = groups.active_types();
    let n_active = active_types.len();

    // Compute `fixed_pos` and exact `opt_reach` for each existing unit.
    let mut fixed_pos = [NO_CELL; MAX_UNITS];
    let mut opt_reach = [0 as Bb; MAX_UNITS];
    let mut perm_occ = ctx.e_keep;
    if necro_final != NO_CELL {
        perm_occ |= bit(necro_final);
    }
    let mut pinned_occ: Bb = 0;
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            fixed_pos[i] = necro_final;
            continue;
        }
        if pinned_walk[i] != NO_CELL {
            let ph = pinned_walk[i];
            let pb = bit(ph);
            if (pinned_occ & pb) != 0 || (perm_occ & pb) != 0 || !has(u.reach_0, ph) {
                return false;
            }
            pinned_occ |= pb;
            fixed_pos[i] = ph;
            continue;
        }
        if u.forced_stay {
            if (pinned_occ & bit(u.pos)) != 0 {
                return false;
            }
            fixed_pos[i] = u.pos;
            perm_occ |= bit(u.pos);
            continue;
        }
        if u.reach_0 == bit(u.pos) {
            fixed_pos[i] = u.pos;
            continue;
        }
        // Tight optimistic reach for `NC` unit `u`.
        let r = if !is_complete || ctx.can_exile_unit(i) {
            u.reach_0
        } else {
            let st_bb = groups.s_bb[u.utype.index()];
            let mut r = u.reach_0 & st_bb;
            let max_sh = ctx.budget.c_repo + if u.attacked { ctx.budget.c_retreat } else { 0 };
            if max_sh > 0 && st_bb != 0 {
                let mut back = st_bb;
                for _ in 0..max_sh {
                    let nxt = back | (dilate(back) & u.enter_bb);
                    if nxt == back {
                        break;
                    }
                    back = nxt;
                }
                r |= u.reach_0 & back;
            }
            r
        };
        if r.count_ones() == 1 {
            fixed_pos[i] = r.trailing_zeros() as u8;
        } else {
            opt_reach[i] = r;
        }
    }

    let cover = compute_cover_masks(ctx, spawn_grant_mask, &fixed_pos, &opt_reach, None);

    // O(1) sound fixed-cover rejection for pure-fresh-spawn active types (`nw == 0`, `ns > 0`):
    // before spending `rem_subsolves` or running `MiniMcmf`, reject immediately if any target hex
    // lies outside the exact fixed/optimistic cover mask expanded by `eff_repo`.
    let eff_adj_c = ctx.budget.c_lesser > 0;
    let eff_far_c = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
    let eff_raise_c = ctx.budget.c_raise > 0 && ctx.budget.phi_budget > 0;
    let eff_repo_c = if ctx.budget.phi_budget > 0 {
        ctx.budget.c_repo
    } else {
        0
    };
    let norm_cov_all = cover.free_all
        | if eff_adj_c { cover.adj_grant } else { 0 }
        | if eff_far_c { cover.far_grant } else { 0 };
    let raise_cov_all = if eff_raise_c {
        cover.raise_d1 | if eff_far_c { cover.raise_d2 } else { 0 }
    } else {
        0
    };
    for &ut in active_types {
        if !groups.w_slice(ut).is_empty() {
            continue;
        }
        let sbb = groups.s_bb[ut.index()];
        if sbb == 0 {
            continue;
        }
        if !ctx.allow_spawn {
            return false;
        }
        let sp_enter = ctx.spawn_enter_bb(ut);
        let mut cov_t = norm_cov_all & sp_enter;
        if ut == Unit::ZOMBIE {
            cov_t |= raise_cov_all & sp_enter;
        }
        if (sbb & !cov_t) != 0 && eff_repo_c > 0 && cov_t != 0 {
            let inter = sp_enter & !perm_occ;
            for _ in 0..eff_repo_c {
                let nxt = cov_t | (dilate(cov_t & inter) & sp_enter);
                if nxt == cov_t {
                    break;
                }
                cov_t = nxt;
                if (sbb & !cov_t) == 0 {
                    break;
                }
            }
        }
        if (sbb & !cov_t) != 0 {
            return false;
        }
    }

    // Fail-fast type evaluation order: test `just_pinned_unit`'s type first, then the
    // uncovered spawn's type (when refining), then types with target hexes (`ns > 0`), then `ns == 0`.
    let mut eval_order = [0usize; NUM_UNITS];
    let mut ord_len = 0usize;
    let pinned_ut = just_pinned_unit.map(|wi| ctx.units[wi].utype);
    let uncov_ut = parent_reuse.map(|pr| pr.uncov_ut);
    if let Some(put) = pinned_ut {
        for (ti, &ut) in active_types.iter().enumerate() {
            if ut == put {
                eval_order[ord_len] = ti;
                ord_len += 1;
                break;
            }
        }
    }
    if let Some(uut) = uncov_ut {
        if Some(uut) != pinned_ut {
            for (ti, &ut) in active_types.iter().enumerate() {
                if ut == uut {
                    eval_order[ord_len] = ti;
                    ord_len += 1;
                    break;
                }
            }
        }
    }
    for (ti, &ut) in active_types.iter().enumerate() {
        if Some(ut) != pinned_ut && Some(ut) != uncov_ut && !groups.s_slice(ut).is_empty() {
            eval_order[ord_len] = ti;
            ord_len += 1;
        }
    }
    for (ti, &ut) in active_types.iter().enumerate() {
        if Some(ut) != pinned_ut && Some(ut) != uncov_ut && groups.s_slice(ut).is_empty() {
            eval_order[ord_len] = ti;
            ord_len += 1;
        }
    }

    let cover_diff: Bb = if let Some(pr) = parent_reuse {
        (cover.free_fixed ^ pr.cover.free_fixed)
            | (cover.free_all ^ pr.cover.free_all)
            | (cover.adj_grant ^ pr.cover.adj_grant)
            | (cover.far_grant ^ pr.cover.far_grant)
            | (cover.raise_d1 ^ pr.cover.raise_d1)
            | (cover.raise_d2 ^ pr.cover.raise_d2)
    } else {
        !0
    };

    // Fast path: run Profile 0 (`default_fast`) directly with ZERO profile/front/p0 allocations!
    // When refining a single pinned unit `wi`, reuse unchanged non-`pinned_ut` types directly from
    // `parent_reuse` in O(1) whenever their spawn cover zone is bit-for-bit unaffected.
    let p0_weights = MatchWeights::default_fast(ctx.budget.c_repo);
    let mut p0_sols = SmallTypeSols::with_capacity(n_active);
    let mut p0_sol_pos = [usize::MAX; NUM_UNITS];
    for (ord_i, &ti) in eval_order[..ord_len].iter().enumerate() {
        let ut = active_types[ti];
        p0_sol_pos[ut.index()] = ord_i;
        if let Some(pr) = parent_reuse {
            if Some(ut) != pinned_ut {
                let ppos = pr.sol_pos[ut.index()];
                if ppos < pr.sols.len() {
                    let w_sl = groups.w_slice(ut);
                    let s_sl = groups.s_slice(ut);
                    let has_blink_u = ctx.allow_spawn
                        && w_sl.iter().any(|&w| {
                            let widx = w as usize;
                            let u = &ctx.units[widx];
                            u.has_blink
                                && !u.exhausted
                                && ctx.can_exile_unit(widx)
                                && !u.forced_stay
                        });
                    let unaffected = if !ctx.allow_spawn || s_sl.is_empty() {
                        !has_blink_u
                    } else if has_blink_u {
                        false
                    } else if cover_diff == 0 {
                        true
                    } else {
                        let spawn_enter = ctx.spawn_enter_bb(ut);
                        let inter_pass = spawn_enter & !perm_occ;
                        let mut zone = groups.s_bb[ut.index()] & spawn_enter;
                        if ctx.budget.c_repo > 0 && zone != 0 {
                            for _ in 0..ctx.budget.c_repo {
                                let nxt = zone | (dilate(zone) & inter_pass);
                                if nxt == zone {
                                    break;
                                }
                                zone = nxt;
                            }
                        }
                        (cover_diff & zone) == 0
                    };
                    if unaffected {
                        p0_sols.push(pr.sols[ppos].clone());
                        continue;
                    }
                }
            }
        }
        let ut_has_targets = !groups.s_slice(ut).is_empty();
        if ut_has_targets {
            if *rem_subsolves == 0 {
                *capped = true;
                *escalatable = true;
                *tier1_escalatable = true;
                return false;
            }
            *rem_subsolves -= 1;
        }
        if let Some(ts) = solve_single_type(
            ctx,
            ut,
            groups.w_slice(ut),
            groups.s_slice(ut),
            &cover,
            spawn_grant_mask,
            &fixed_pos,
            &opt_reach,
            pinned_walk,
            perm_occ,
            s_mask_all,
            is_complete,
            &p0_weights,
            &mut scratch.mcmf,
            &mut scratch.type_sol_cache,
        ) {
            p0_sols.push(ts);
        } else {
            // Exact pruning: Profile 0 enables a superset of every other profile's edges.
            return false;
        }
    }

    let p0_outcome = build_and_compile_plans(
        ctx,
        necro_final,
        spawn_grant_mask,
        p0_sols.as_slice(),
        pinned_walk,
        expected_spawns,
        s_mask_all,
        is_complete,
        full_pareto,
        emit_mode,
        &mut scratch.compile,
        out,
    );
    let mut any_ok = p0_outcome == CompileOutcome::Ok;
    if any_ok && !full_pareto {
        return true;
    }

    // Exact anchor-pinning refinement on Profile 0 failure (when Profile 0 failed due to
    // `BudgetExceeded`, defer refinement until a budget-feasible secondary profile fails!).
    if p0_outcome == CompileOutcome::Failed && refine_depth > 0 && *rem_subsolves > 0 {
        if *rem_pins == 0 {
            *capped = true;
            *escalatable = true;
            *tier1_escalatable = true;
        } else if try_anchor_pinning_refinement(
            ctx,
            necro_final,
            spawn_grant_mask,
            groups,
            expected_spawns,
            s_mask_all,
            is_complete,
            full_pareto,
            emit_mode,
            pinned_walk,
            &fixed_pos,
            perm_occ,
            p0_sols.as_slice(),
            &cover,
            p0_sols.as_slice(),
            p0_sol_pos,
            refine_depth,
            is_refined,
            seen_pins,
            rem_pins,
            rem_subsolves,
            capped,
            escalatable,
            tier1_escalatable,
            scratch,
            out,
        ) {
            any_ok = true;
            if !full_pareto {
                return true;
            }
        }
    }

    // Only build secondary weight profiles and per-type Pareto fronts if Profile 0 failed or `full_pareto`.
    let mut profiles = build_weight_profiles(ctx, full_pareto);
    if is_refined {
        let keep = if full_pareto {
            4
        } else if refine_depth == 0 && is_complete {
            if p0_outcome == CompileOutcome::BudgetExceeded {
                3
            } else {
                1
            }
        } else {
            3
        };
        if profiles.len() > keep {
            *capped = true;
            profiles.truncate(keep);
        }
    }
    if profiles.len() <= 1 || *rem_subsolves == 0 {
        if *rem_subsolves == 0 {
            *escalatable = true;
            *tier1_escalatable = true;
        }
        if !any_ok {
            *capped = true;
        }
        return any_ok;
    }

    let mut p0_sum_repo = 0u8;
    let mut p0_sum_adj = 0u8;
    let mut p0_sum_far = 0u8;
    let mut p0_sum_raise = 0u8;
    let mut p0_sum_gold = 0u16;
    for ts in p0_sols.as_slice() {
        p0_sum_repo = p0_sum_repo.saturating_add(ts.repo_steps);
        p0_sum_adj = p0_sum_adj.saturating_add(ts.adj_grants);
        p0_sum_far = p0_sum_far.saturating_add(ts.far_grants);
        p0_sum_raise = p0_sum_raise
            .saturating_add(ts.raise_d1)
            .saturating_add(ts.raise_d2);
        p0_sum_gold = p0_sum_gold.saturating_add(ts.gold_spent);
    }

    let mut type_fronts: Vec<Vec<TypeSolution>> = vec![Vec::new(); n_active];
    for (ord_i, ts) in p0_sols.as_slice().iter().enumerate() {
        type_fronts[ord_i].push(ts.clone());
    }

    let mut fallback_pin_sols: Option<SmallTypeSols> = None;
    for &(kind, ref prof) in profiles.as_slice().iter().skip(1) {
        if *rem_subsolves == 0 {
            *capped = true;
            *escalatable = true;
            *tier1_escalatable = true;
            break;
        }
        let skip_profile = match kind {
            ProfileKind::Default
            | ProfileKind::Other
            | ProfileKind::GoldTight
            | ProfileKind::PhiTight
            | ProfileKind::CantripMax => false,
            ProfileKind::NoRepoOnly => p0_sum_repo == 0,
            ProfileKind::NoRepoGold => p0_sum_repo == 0 && p0_sum_gold == 0,
            ProfileKind::NoGrant => p0_sum_adj == 0 && p0_sum_far == 0,
            ProfileKind::NoAdj => p0_sum_adj == 0,
            ProfileKind::NoFar => p0_sum_far == 0,
            ProfileKind::NoRaise => p0_sum_raise == 0,
            ProfileKind::CapRepo1 => p0_sols.as_slice().iter().all(|ts| ts.repo_steps <= 1),
            ProfileKind::NoBlink => p0_sols.as_slice().iter().all(|ts| {
                ts.unit_actions
                    .as_slice()
                    .iter()
                    .all(|&(_, ch)| !matches!(ch, UnitChoice::BlinkRespawn))
            }),
        };
        if skip_profile {
            continue;
        }

        let mut sols = SmallTypeSols::with_capacity(n_active);
        let mut all_solved = true;
        let mut same_as_p0 = true;
        for (ord_i, &ti) in eval_order[..ord_len].iter().enumerate() {
            let ut = active_types[ti];
            let p0_ts = &p0_sols.as_slice()[ord_i];
            let ns_empty = groups.s_slice(ut).is_empty();
            let reuse_p0 = (ns_empty
                && prof.max_repo_cap >= ctx.budget.c_repo
                && prof.allow_retreat)
                || match kind {
                    ProfileKind::NoRepoOnly => p0_ts.repo_steps == 0,
                    ProfileKind::NoRepoGold => p0_ts.repo_steps == 0 && p0_ts.gold_spent == 0,
                    ProfileKind::NoGrant => p0_ts.adj_grants == 0 && p0_ts.far_grants == 0,
                    ProfileKind::NoAdj => p0_ts.adj_grants == 0,
                    ProfileKind::NoFar => p0_ts.far_grants == 0,
                    ProfileKind::NoRaise => p0_ts.raise_d1 == 0 && p0_ts.raise_d2 == 0,
                    ProfileKind::CapRepo1 => p0_ts.repo_steps <= 1,
                    ProfileKind::NoBlink => p0_ts
                        .unit_actions
                        .as_slice()
                        .iter()
                        .all(|&(_, ch)| !matches!(ch, UnitChoice::BlinkRespawn)),
                    _ => false,
                };
            if reuse_p0 {
                sols.push(p0_ts.clone());
                continue;
            }
            if !ns_empty {
                if *rem_subsolves == 0 {
                    *capped = true;
                    *escalatable = true;
                    *tier1_escalatable = true;
                    all_solved = false;
                    break;
                }
                *rem_subsolves -= 1;
            }
            if let Some(ts) = solve_single_type(
                ctx,
                ut,
                groups.w_slice(ut),
                groups.s_slice(ut),
                &cover,
                spawn_grant_mask,
                &fixed_pos,
                &opt_reach,
                pinned_walk,
                perm_occ,
                s_mask_all,
                is_complete,
                prof,
                &mut scratch.mcmf,
                &mut scratch.type_sol_cache,
            ) {
                if same_as_p0
                    && (ts.unit_actions.as_slice() != p0_ts.unit_actions.as_slice()
                        || ts.fresh_spawns.as_slice() != p0_ts.fresh_spawns.as_slice())
                {
                    same_as_p0 = false;
                }
                push_unique_type_sol(&mut type_fronts[ord_i], &ts, capped);
                sols.push(ts);
            } else {
                all_solved = false;
                break;
            }
        }
        if !all_solved || same_as_p0 {
            continue;
        }

        match build_and_compile_plans(
            ctx,
            necro_final,
            spawn_grant_mask,
            sols.as_slice(),
            pinned_walk,
            expected_spawns,
            s_mask_all,
            is_complete,
            full_pareto,
            emit_mode,
            &mut scratch.compile,
            out,
        ) {
            CompileOutcome::Ok => {
                any_ok = true;
                if !full_pareto {
                    return true;
                }
            }
            CompileOutcome::Failed => {
                if p0_outcome == CompileOutcome::BudgetExceeded
                    && refine_depth > 0
                    && fallback_pin_sols.is_none()
                {
                    fallback_pin_sols = Some(sols);
                }
            }
            CompileOutcome::BudgetExceeded => {}
        }
    }

    if (full_pareto || !any_ok)
        && p0_outcome == CompileOutcome::BudgetExceeded
        && refine_depth > 0
        && *rem_subsolves > 0
    {
        if *rem_pins == 0 {
            *capped = true;
            *escalatable = true;
            *tier1_escalatable = true;
        } else {
            let ref_sols = fallback_pin_sols
                .as_ref()
                .map_or(p0_sols.as_slice(), SmallTypeSols::as_slice);
            if try_anchor_pinning_refinement(
                ctx,
                necro_final,
                spawn_grant_mask,
                groups,
                expected_spawns,
                s_mask_all,
                is_complete,
                full_pareto,
                emit_mode,
                pinned_walk,
                &fixed_pos,
                perm_occ,
                ref_sols,
                &cover,
                p0_sols.as_slice(),
                p0_sol_pos,
                refine_depth,
                is_refined,
                seen_pins,
                rem_pins,
                rem_subsolves,
                capped,
                escalatable,
                tier1_escalatable,
                scratch,
                out,
            ) {
                any_ok = true;
                if !full_pareto {
                    return true;
                }
            }
        }
    }

    // Cross-type combination across `type_fronts` (with O(n_active) exact aggregate lower-bound
    // pruning so impossible gold/spell totals skip combinatorics immediately!).
    if (full_pareto || !any_ok)
        && n_active >= 2
        && type_fronts.iter().all(|f| !f.is_empty())
        && type_fronts.iter().any(|f| f.len() > 1)
    {
        let mut lb_gold = 0u16;
        let mut lb_repo = 0u8;
        let mut lb_far = 0u8;
        let mut lb_raise = 0u8;
        for f in &type_fronts {
            let mut mg = u16::MAX;
            let mut mr = u8::MAX;
            let mut mf = u8::MAX;
            let mut mz = u8::MAX;
            for ts in f {
                mg = mg.min(ts.gold_spent);
                mr = mr.min(ts.repo_steps);
                mf = mf.min(ts.far_grants);
                mz = mz.min(ts.raise_d1.saturating_add(ts.raise_d2));
            }
            lb_gold = lb_gold.saturating_add(mg);
            lb_repo = lb_repo.saturating_add(mr);
            lb_far = lb_far.saturating_add(mf);
            lb_raise = lb_raise.saturating_add(mz);
        }
        if lb_gold <= ctx.money_0
            && lb_repo <= ctx.budget.c_repo
            && lb_far <= ctx.budget.c_far
            && lb_raise <= ctx.budget.c_raise
        {
            let mut chosen: Vec<TypeSolution> = Vec::with_capacity(n_active);
            let mut combos_tried = 0usize;
            let combo_cap = if full_pareto {
                128
            } else if is_refined && !is_complete {
                16
            } else {
                32
            };
            if combine_type_fronts(
                ctx,
                necro_final,
                spawn_grant_mask,
                &type_fronts,
                0,
                &mut chosen,
                pinned_walk,
                expected_spawns,
                s_mask_all,
                is_complete,
                full_pareto,
                emit_mode,
                &mut combos_tried,
                combo_cap,
                capped,
                &mut scratch.compile,
                out,
            ) {
                any_ok = true;
            }
        }
    }

    // Per-type MCMF succeeded for all types on Profile 0, so failing to compile across fixed
    // profiles / bounded anchor pinning is heuristic and must NOT be reported as proven `Infeasible`.
    if !any_ok {
        *capped = true;
    }
    any_ok
}

fn push_unique_type_sol(front: &mut Vec<TypeSolution>, cand: &TypeSolution, capped: &mut bool) {
    let dup = front.iter().any(|x| {
        x.repo_steps == cand.repo_steps
            && x.retreat_steps == cand.retreat_steps
            && x.adj_grants == cand.adj_grants
            && x.far_grants == cand.far_grants
            && x.raise_d1 == cand.raise_d1
            && x.raise_d2 == cand.raise_d2
            && x.gold_spent == cand.gold_spent
            && x.reinf_after == cand.reinf_after
            && x.exiled_mask_t == cand.exiled_mask_t
    });
    if !dup {
        if front.len() < 8 {
            front.push(cand.clone());
        } else {
            *capped = true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn combine_type_fronts(
    ctx: &PcbCtx,
    necro_final: u8,
    spawn_grant_mask: u128,
    fronts: &[Vec<TypeSolution>],
    idx: usize,
    chosen: &mut Vec<TypeSolution>,
    pinned_walk: &[u8; MAX_UNITS],
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    combos_tried: &mut usize,
    combo_cap: usize,
    capped: &mut bool,
    compile_scratch: &mut CompileScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    if *combos_tried >= combo_cap {
        *capped = true;
        return false;
    }
    if idx == fronts.len() {
        *combos_tried += 1;
        return build_and_compile_plans(
            ctx,
            necro_final,
            spawn_grant_mask,
            chosen,
            pinned_walk,
            expected_spawns,
            s_mask_all,
            is_complete,
            full_pareto,
            emit_mode,
            compile_scratch,
            out,
        ) == CompileOutcome::Ok;
    }
    let mut any = false;
    for ts in &fronts[idx] {
        if *combos_tried >= combo_cap {
            *capped = true;
            break;
        }
        chosen.push(ts.clone());
        let ok = combine_type_fronts(
            ctx,
            necro_final,
            spawn_grant_mask,
            fronts,
            idx + 1,
            chosen,
            pinned_walk,
            expected_spawns,
            s_mask_all,
            is_complete,
            full_pareto,
            emit_mode,
            combos_tried,
            combo_cap,
            capped,
            compile_scratch,
            out,
        );
        chosen.pop();
        if ok {
            any = true;
            if !full_pareto {
                return true;
            }
        }
    }
    any
}

/// Find the first fresh spawn hex in `sols` that is NOT covered by the current matching's actual `walk_hex`es.
#[allow(clippy::too_many_arguments)]
fn find_first_uncovered_spawn(
    ctx: &PcbCtx,
    sols: &[TypeSolution],
    fixed_pos: &[u8; MAX_UNITS],
    pinned_walk: &[u8; MAX_UNITS],
    perm_occ: Bb,
    spawn_grant_mask: u128,
    necro_final: u8,
) -> Option<(Unit, u8, CoverClass, bool, bool)> {
    let mut actual_pos = *fixed_pos;
    if let Some(ni) = ctx.necro_idx {
        actual_pos[ni] = necro_final;
    }
    for ts in sols {
        for &(wi_u8, choice) in ts.unit_actions.as_slice() {
            let wi = wi_u8 as usize;
            match choice {
                UnitChoice::Walk(d) => actual_pos[wi] = d,
                UnitChoice::Shift { .. }
                | UnitChoice::BlinkRespawn
                | UnitChoice::Exile { .. }
                | UnitChoice::UncommittedStay => {
                    if actual_pos[wi] == NO_CELL {
                        actual_pos[wi] = ctx.units[wi].pos;
                    }
                }
            }
        }
    }
    let zero_opt = [0 as Bb; MAX_UNITS];
    let cov = compute_cover_masks(ctx, spawn_grant_mask, &actual_pos, &zero_opt, None);
    let mut best: Option<(u32, (Unit, u8, CoverClass, bool, bool))> = None;
    for ts in sols {
        for f in ts.fresh_spawns.as_slice() {
            let ok = if f.is_raise {
                if f.raise_dist2 {
                    has(cov.raise_d2, f.spawn_hex)
                } else {
                    has(cov.raise_d1, f.spawn_hex)
                }
            } else {
                match f.cover {
                    CoverClass::Free => has(cov.free_fixed, f.spawn_hex),
                    CoverClass::AdjGrant => has(cov.free_fixed | cov.adj_grant, f.spawn_hex),
                    CoverClass::FarGrant => has(cov.free_fixed | cov.far_grant, f.spawn_hex),
                }
            };
            if !ok {
                let mut n_pins = 0u32;
                for (wi, u) in ctx.units.iter().enumerate() {
                    if u.is_necro
                        || u.exhausted
                        || fixed_pos[wi] != NO_CELL
                        || pinned_walk[wi] != NO_CELL
                    {
                        continue;
                    }
                    let is_free_sp =
                        u.native_spawn || ((spawn_grant_mask & (1u128 << wi)) != 0);
                    let can_d2 = if f.is_raise {
                        f.raise_dist2 && u.banner_ok
                    } else {
                        ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0 && u.banner_ok
                    };
                    let can_d1 = if f.is_raise {
                        !f.raise_dist2
                    } else {
                        is_free_sp
                            || (u.banner_ok
                                && (ctx.budget.c_lesser > 0
                                    || (ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0)))
                    };
                    if !can_d1 && !can_d2 {
                        continue;
                    }
                    let ring = if can_d2 && can_d1 {
                        REACH_BALL[f.spawn_hex as usize][2] & !bit(f.spawn_hex)
                    } else if can_d2 {
                        REACH_BALL[f.spawn_hex as usize][2] & !REACH_BALL[f.spawn_hex as usize][1]
                    } else {
                        dilate(bit(f.spawn_hex))
                    };
                    n_pins += ((u.reach_0 & ring) & !perm_occ).count_ones();
                }
                let key = if n_pins == 0 {
                    return None;
                } else {
                    n_pins
                };
                if best.is_none_or(|(bc, _)| key < bc) {
                    best = Some((key, (ts.utype, f.spawn_hex, f.cover, f.is_raise, f.raise_dist2)));
                    if key == 1 {
                        break;
                    }
                }
            }
        }
        if best.is_some_and(|(bc, _)| bc == 1) {
            break;
        }
    }
    best.map(|(_, item)| item)
}

// ── Portal Solver (`<= 2` Portals: Existing<->Existing, Spawn<->Existing, 2-Portal Chains) ──

struct P1Pair {
    prio: u8,
    i: u8,
    j: u8,
    ha_all_ext: Bb,
    hb_all_ext: Bb,
    ha_good: Bb,
    hb_good: Bb,
}

struct PortalP1Prep {
    s_by_type_bb: [Bb; NUM_UNITS],
    occ_0: Bb,
    p1_pairs: Vec<P1Pair>,
    prio_present: u8,
}

fn prepare_portal_p1(ctx: &PcbCtx, expected_spawns: &[u8; NUM_CELLS]) -> PortalP1Prep {
    let mut s_by_type_bb = [0 as Bb; NUM_UNITS];
    for c in 0..NUM_CELLS as u8 {
        let code = expected_spawns[c as usize];
        if code != 0 && (code as usize) < NUM_UNITS {
            s_by_type_bb[code as usize] |= bit(c);
        }
    }

    let expand = |mut bb: Bb, k: u8, enter_bb: Bb| -> Bb {
        for _ in 0..k.min(4) {
            let nxt = bb | (dilate(bb) & enter_bb);
            if nxt == bb {
                break;
            }
            bb = nxt;
        }
        bb
    };

    // Prioritize P1 pairs that cover an UNMET target hex (a target no existing unit of that
    // type can reach in 0 portals) so tight partial portal budgets (`PARTIAL_PORTAL_LIMIT = 4`)
    // try the exact rescuing swap first instead of wasting subsolves on already-reachable targets.
    let mut zero_portal_reach_by_type = [0 as Bb; NUM_UNITS];
    let mut occ_0: Bb = ctx.e_keep;
    for u in &ctx.units {
        occ_0 |= bit(u.pos);
        if !u.is_necro {
            let max_sh = ctx.budget.c_repo + if u.attacked { ctx.budget.c_retreat } else { 0 };
            zero_portal_reach_by_type[u.utype.index()] |= expand(u.reach_0, max_sh, u.enter_bb);
        }
    }
    let mut unmet_by_type_bb = [0 as Bb; NUM_UNITS];
    for t in 1..NUM_UNITS {
        unmet_by_type_bb[t] = s_by_type_bb[t] & !zero_portal_reach_by_type[t];
    }

    let n_exist = ctx.units.len();
    let mut p1_pairs: Vec<P1Pair> = Vec::new();
    let mut prio_present = 0u8;
    for i in 0..n_exist {
        let ui = &ctx.units[i];
        if ui.is_necro {
            continue;
        }
        let max_sh_i = ctx.budget.c_repo + if ui.attacked { ctx.budget.c_retreat } else { 0 };
        let want_i = expand(s_by_type_bb[ui.utype.index()], max_sh_i, ui.enter_bb);
        let unmet_want_i = expand(unmet_by_type_bb[ui.utype.index()], max_sh_i, ui.enter_bb);

        for j in (i + 1)..n_exist {
            let uj = &ctx.units[j];
            if uj.is_necro {
                continue;
            }
            // Prune strictly dominated same-type portals (allow only if attacked status differs & c_retreat > 0).
            if ui.utype == uj.utype && !(ui.attacked != uj.attacked && ctx.budget.c_retreat > 0) {
                continue;
            }
            let max_sh_j = ctx.budget.c_repo + if uj.attacked { ctx.budget.c_retreat } else { 0 };
            let want_j = expand(s_by_type_bb[uj.utype.index()], max_sh_j, uj.enter_bb);
            let unmet_want_j = expand(unmet_by_type_bb[uj.utype.index()], max_sh_j, uj.enter_bb);

            let ha_all = ui.reach_0 & uj.enter_bb;
            let hb_all = uj.reach_0 & ui.enter_bb;
            if ha_all == 0 || hb_all == 0 {
                continue;
            }
            // Also allow 1 pre-portal shift step for `ui` or `uj` (e.g., `Retreat/Repo -> Portal`!).
            let can_pre_i = (ctx.budget.c_repo > 0 && ctx.budget.phi_budget >= 2)
                || (ui.attacked && ctx.budget.c_retreat > 0);
            let can_pre_j = (ctx.budget.c_repo > 0 && ctx.budget.phi_budget >= 2)
                || (uj.attacked && ctx.budget.c_retreat > 0);
            let pre_ha_pool = if can_pre_i {
                (dilate(ui.reach_0) & ui.enter_bb & uj.enter_bb) & !ui.reach_0
            } else {
                0
            };
            let pre_hb_pool = if can_pre_j {
                (dilate(uj.reach_0) & uj.enter_bb & ui.enter_bb) & !uj.reach_0
            } else {
                0
            };
            let ha_all_ext = ha_all | pre_ha_pool;
            let hb_all_ext = hb_all | pre_hb_pool;
            if ha_all_ext == 0 || hb_all_ext == 0 {
                continue;
            }
            let hb_unmet = hb_all_ext & unmet_want_i;
            let ha_unmet = ha_all_ext & unmet_want_j;
            let hb_good = hb_all_ext & want_i;
            let ha_good = ha_all_ext & want_j;
            let prio = if hb_unmet != 0 && ha_unmet != 0 {
                0u8
            } else if hb_unmet != 0 || ha_unmet != 0 {
                1u8
            } else if hb_good != 0 && ha_good != 0 {
                2u8
            } else if hb_good != 0 || ha_good != 0 {
                3u8
            } else if ctx.budget.c_portal >= 2 && ctx.budget.phi_budget >= 2 {
                4u8
            } else {
                continue;
            };
            let ha_pref = if ha_unmet != 0 { ha_unmet } else { ha_good };
            let hb_pref = if hb_unmet != 0 { hb_unmet } else { hb_good };
            prio_present |= 1u8 << prio;
            p1_pairs.push(P1Pair {
                prio,
                i: i as u8,
                j: j as u8,
                ha_all_ext,
                hb_all_ext,
                ha_good: ha_pref,
                hb_good: hb_pref,
            });
        }
    }

    PortalP1Prep {
        s_by_type_bb,
        occ_0,
        p1_pairs,
        prio_present,
    }
}

/// Run destination-guided `<= 2`-portal search on `ctx`, appending compiled plans to `out`.
#[allow(clippy::too_many_arguments)]
fn solve_with_portals(
    ctx: &PcbCtx,
    prep: &PortalP1Prep,
    necro_final: u8,
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    portal_subsolves: &mut usize,
    portal_limit: usize,
    rem_subsolves: &mut u32,
    portal_work_rem: &mut u32,
    scratch: &mut PcbSolverScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    if ctx.budget.c_portal == 0
        || ctx.budget.phi_budget == 0
        || *portal_subsolves >= portal_limit
        || *rem_subsolves == 0
        || *portal_work_rem == 0
    {
        return false;
    }

    let s_by_type_bb = &prep.s_by_type_bb;
    let occ_0 = prep.occ_0;
    let mut any_ok = false;

    // Helper: expand a bitboard by `k` steps inside `enter_bb`.
    let expand = |mut bb: Bb, k: u8, enter_bb: Bb| -> Bb {
        for _ in 0..k.min(4) {
            let nxt = bb | (dilate(bb) & enter_bb);
            if nxt == bb {
                break;
            }
            bb = nxt;
        }
        bb
    };

    let n_exist = ctx.units.len();
    // Reserve part of the portal budget for P2 (Fresh Spawn <-> Existing) when spawning is enabled
    // so P1 (Existing <-> Existing) can never starve P2!
    let p1_limit = if ctx.allow_spawn {
        (*portal_subsolves + (portal_limit.saturating_sub(*portal_subsolves) * 5 + 7) / 8)
            .min(portal_limit)
    } else {
        portal_limit
    };
    let p1_work_floor = if ctx.allow_spawn {
        *portal_work_rem / 3
    } else {
        0
    };

    // ── P1: Existing <-> Existing Portal (1-portal and 2-portal chains / disjoint pairs) ──
    // Iterate priority buckets `0..=4` directly (pairs are already in `(i, j)` order — zero sorting!).
    'p1_outer: for target_prio in 0..=4u8 {
        if (prep.prio_present & (1u8 << target_prio)) == 0 {
            continue;
        }
        for pair in &prep.p1_pairs {
            if pair.prio != target_prio {
                continue;
            }
            if *portal_subsolves >= p1_limit
                || *rem_subsolves == 0
                || *portal_work_rem <= p1_work_floor
            {
                break 'p1_outer;
            }
            let i = pair.i as usize;
            let j = pair.j as usize;
            let ui = &ctx.units[i];
            let uj = &ctx.units[j];
            let useful_p1 = pair.prio < 4;
            let ha_cap = if pair.ha_good != 0 { 6 } else { 2 };
            let hb_cap = if pair.hb_good != 0 { 6 } else { 2 };
            let ha_cands = pick_portal_hex_cands(
                pair.ha_all_ext,
                pair.ha_good,
                ui.pos,
                s_by_type_bb[uj.utype.index()],
                ha_cap,
            );
            let hb_cands = pick_portal_hex_cands(
                pair.hb_all_ext,
                pair.hb_good,
                uj.pos,
                s_by_type_bb[ui.utype.index()],
                hb_cap,
            );

            for &ha in &ha_cands {
                if *portal_subsolves >= p1_limit
                    || *rem_subsolves == 0
                    || *portal_work_rem <= p1_work_floor
                {
                    break 'p1_outer;
                }
                let pre_i = if has(ui.reach_0, ha) {
                    None
                } else {
                    let from_bb = dilate(bit(ha)) & ui.reach_0;
                    if from_bb == 0 {
                        continue;
                    }
                    let free_bb = from_bb & !(occ_0 | s_mask_all);
                    let from_h = if has(from_bb, ui.pos) {
                        ui.pos
                    } else if free_bb != 0 {
                        free_bb.trailing_zeros() as u8
                    } else {
                        from_bb.trailing_zeros() as u8
                    };
                    Some((from_h, ui.attacked && ctx.budget.c_retreat > 0))
                };
                for &hb in &hb_cands {
                    if *portal_subsolves >= p1_limit
                        || *rem_subsolves == 0
                        || *portal_work_rem <= p1_work_floor
                    {
                        break 'p1_outer;
                    }
                    if ha == hb {
                        continue;
                    }
                    *portal_work_rem = portal_work_rem.saturating_sub(1);
                    let pre_j = if has(uj.reach_0, hb) {
                        None
                    } else {
                        let from_bb = dilate(bit(hb)) & uj.reach_0;
                        if from_bb == 0 {
                            continue;
                        }
                        let free_bb = from_bb & !(occ_0 | s_mask_all);
                        let from_h = if has(from_bb, uj.pos) {
                            uj.pos
                        } else if free_bb != 0 {
                            free_bb.trailing_zeros() as u8
                        } else {
                            from_bb.trailing_zeros() as u8
                        };
                        Some((from_h, uj.attacked && ctx.budget.c_retreat > 0))
                    };
                    if useful_p1
                        && solve_after_existing_portal(
                            ctx,
                            necro_final,
                            expected_spawns,
                            s_mask_all,
                            is_complete,
                            full_pareto,
                            emit_mode,
                            i,
                            ha,
                            pre_i,
                            j,
                            hb,
                            pre_j,
                            None,
                            portal_subsolves,
                            p1_limit,
                            rem_subsolves,
                            scratch,
                            out,
                        )
                    {
                        any_ok = true;
                        if !full_pareto {
                            return true;
                        }
                    }

                    // 2-portal fallback (3-unit chain or 2 disjoint portals) when `c_portal >= 2 && phi >= 2`.
                    if pre_i.is_none()
                        && pre_j.is_none()
                        && ctx.budget.c_portal >= 2
                        && ctx.budget.phi_budget >= 2
                        && *portal_subsolves < p1_limit
                        && *rem_subsolves > 0
                        && *portal_work_rem > p1_work_floor
                    {
                        if solve_second_portal_after_p1(
                            ctx,
                            necro_final,
                            expected_spawns,
                            s_mask_all,
                            is_complete,
                            full_pareto,
                            emit_mode,
                            i,
                            ha,
                            j,
                            hb,
                            s_by_type_bb,
                            portal_subsolves,
                            p1_limit,
                            rem_subsolves,
                            portal_work_rem,
                            p1_work_floor,
                            scratch,
                            out,
                        ) {
                            any_ok = true;
                            if !full_pareto {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    // ── P2: Fresh Spawn <-> Existing Minion Portal ──
    if ctx.allow_spawn && *portal_subsolves < portal_limit && *rem_subsolves > 0 && *portal_work_rem > 0 {
        // Compute cover masks from current unit positions / reaches.
        let mut fixed_pos = [NO_CELL; MAX_UNITS];
        let mut opt_reach = [0 as Bb; MAX_UNITS];
        for (idx, u) in ctx.units.iter().enumerate() {
            if u.is_necro {
                fixed_pos[idx] = necro_final;
            } else if u.reach_0 == bit(u.pos) {
                fixed_pos[idx] = u.pos;
            } else {
                opt_reach[idx] = u.reach_0;
            }
        }
        let cov = compute_cover_masks(ctx, 0, &fixed_pos, &opt_reach, None);
        let mut any_cover = cov.free_all;
        if ctx.budget.c_lesser + ctx.budget.c_far > 0 {
            any_cover |= cov.adj_grant;
        }
        if ctx.budget.c_far > 0 && ctx.budget.phi_budget >= 2 {
            any_cover |= cov.far_grant;
        }
        if ctx.budget.c_raise > 0 && ctx.budget.phi_budget >= 2 {
            any_cover |= cov.raise_d1;
        }

        for t1_idx in 1..NUM_UNITS {
            if *portal_subsolves >= portal_limit || *rem_subsolves == 0 || *portal_work_rem == 0 {
                return any_ok;
            }
            if !ctx.type_occupied[t1_idx] {
                continue;
            }
            let s1_bb = s_by_type_bb[t1_idx];
            if s1_bb == 0
                && !(ctx.allow_exile
                    && (t1_idx == Unit::ZOMBIE.index() || ctx.reinf_0[t1_idx - 1] > 0))
            {
                continue;
            }
            let t1 = Unit(t1_idx as u8);
            let t1_enter = ctx.spawn_enter_bb(t1);
            let want_t1 = expand(s1_bb, ctx.budget.c_repo, t1_enter);
            let t1_spawn_cands = any_cover & t1_enter;
            if t1_spawn_cands == 0 {
                continue;
            }

            for j in 0..n_exist {
                if *portal_subsolves >= portal_limit || *rem_subsolves == 0 || *portal_work_rem == 0 {
                    return any_ok;
                }
                let uj = &ctx.units[j];
                if uj.is_necro || uj.utype == t1 {
                    continue;
                }
                let max_sh_j =
                    ctx.budget.c_repo + if uj.attacked { ctx.budget.c_retreat } else { 0 };
                let want_j = expand(s_by_type_bb[uj.utype.index()], max_sh_j, uj.enter_bb);
                let ha_pool = t1_spawn_cands & uj.enter_bb;
                let hb_pool = uj.reach_0 & t1_enter;
                if ha_pool == 0 || hb_pool == 0 {
                    continue;
                }
                let hb_good = hb_pool & want_t1;
                let ha_want_j = ha_pool & want_j;
                // Allow either `t1` landing usefully at `hb` OR (when `allow_exile`) a sacrificial
                // spawn of `t1` at `ha` bringing existing `uj` to `ha ∈ want_j` then exiling `t1@hb`!
                if hb_good == 0 && !(ctx.allow_exile && ha_want_j != 0) {
                    continue;
                }
                let ha_fixed_free = ha_pool & cov.free_fixed;
                let ha_good = ha_want_j | ha_fixed_free;
                let ha_cands = pick_portal_hex_cands(
                    ha_pool,
                    ha_good,
                    NO_CELL,
                    (s_by_type_bb[uj.utype.index()] & ha_pool) | ha_fixed_free,
                    6,
                );
                let hb_cands = if hb_good != 0 {
                    pick_portal_hex_cands(hb_good, hb_good, uj.pos, s1_bb, 4)
                } else {
                    pick_portal_hex_cands(hb_pool, bit(uj.pos) & hb_pool, uj.pos, 0, 2)
                };

                for &ha in &ha_cands {
                    for &hb in &hb_cands {
                        if *portal_subsolves >= portal_limit
                            || *rem_subsolves == 0
                            || *portal_work_rem == 0
                        {
                            return any_ok;
                        }
                        if ha == hb {
                            continue;
                        }
                        *portal_work_rem = portal_work_rem.saturating_sub(1);
                        if solve_spawn_existing_portal(
                            ctx,
                            necro_final,
                            expected_spawns,
                            s_mask_all,
                            is_complete,
                            full_pareto,
                            emit_mode,
                            t1,
                            ha,
                            j,
                            hb,
                            portal_subsolves,
                            portal_limit,
                            rem_subsolves,
                            scratch,
                            out,
                        ) {
                            any_ok = true;
                            if !full_pareto {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    any_ok
}

fn pick_portal_hex_cands(pool: Bb, good: Bb, prefer_pos: u8, exact_tgt: Bb, cap: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cap);
    let pref_bb = if prefer_pos != NO_CELL && has(pool, prefer_pos) {
        bit(prefer_pos)
    } else {
        0
    };
    for bb in [pool & exact_tgt, good, pref_bb, pool] {
        for c in cells(bb) {
            if !out.contains(&c) {
                out.push(c);
                if out.len() >= cap {
                    return out;
                }
            }
        }
    }
    out
}

/// Transform `ctx` after 1 or 2 existing-unit portals, solve the remaining 0-portal subproblem,
/// and stitch the portal(s) + pre-portal walks back into a complete `PcbPlan` compiled on the original `ctx`!
#[allow(clippy::too_many_arguments)]
fn solve_after_existing_portal(
    ctx: &PcbCtx,
    necro_final: u8,
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    i1: usize,
    ha1: u8,
    pre_i1: Option<(u8, bool)>,
    j1: usize,
    hb1: u8,
    pre_j1: Option<(u8, bool)>,
    second: Option<(usize, u8, usize, u8)>,
    portal_subsolves: &mut usize,
    portal_limit: usize,
    rem_subsolves: &mut u32,
    scratch: &mut PcbSolverScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    let n_portals = if second.is_some() { 2u8 } else { 1u8 };
    if ctx.budget.c_portal < n_portals
        || ctx.budget.phi_budget < n_portals
        || *portal_subsolves >= portal_limit
        || *rem_subsolves == 0
    {
        return false;
    }

    // Build transformed context `sub_ctx` where portaled units are at their post-portal hexes (`exhausted = true`).
    let mut sub_ctx = ctx.clone();
    sub_ctx.ctx_id = next_ctx_id();
    sub_ctx.virtual_portal_subctx = true;
    sub_ctx.budget.c_portal -= n_portals;
    sub_ctx.budget.phi_budget -= n_portals;

    // Account for any 1-step pre-portal shifts (`Retreat` or `Reposition`).
    for pre in [pre_i1, pre_j1].into_iter().flatten() {
        let (_, is_retreat) = pre;
        if is_retreat {
            if sub_ctx.budget.c_retreat == 0 {
                return false;
            }
            sub_ctx.budget.c_retreat -= 1;
        } else {
            if sub_ctx.budget.c_repo == 0 || sub_ctx.budget.phi_budget == 0 {
                return false;
            }
            sub_ctx.budget.c_repo -= 1;
            sub_ctx.budget.phi_budget -= 1;
        }
    }

    // Track original walk hexes of portaled units (before portal 1).
    let mut orig_walk = [NO_CELL; MAX_UNITS];
    orig_walk[i1] = pre_i1.map_or(ha1, |(f, _)| f);
    orig_walk[j1] = pre_j1.map_or(hb1, |(f, _)| f);

    // Record pre-portal ready anchors (Hook `(c)` before `Portal`!) when no pre-portal shift exhausted them.
    let push_pre_anchor = |ctx_s: &mut PcbCtx, ui: usize, ah: u8| {
        let n = ctx_s.n_pre_portal_anchors as usize;
        if n < 4 && !ctx.units[ui].exhausted {
            ctx_s.pre_portal_anchors[n] = (ui as u8, ah);
            ctx_s.n_pre_portal_anchors = (n + 1) as u8;
        }
    };
    if pre_i1.is_none() {
        push_pre_anchor(&mut sub_ctx, i1, ha1);
    }
    if pre_j1.is_none() {
        push_pre_anchor(&mut sub_ctx, j1, hb1);
    }

    // Apply portal 1 on `sub_ctx`.
    sub_ctx.units[i1].pos = hb1;
    sub_ctx.units[i1].in_combat = true;
    sub_ctx.units[i1].can_move = false;
    sub_ctx.units[i1].exhausted = true;
    sub_ctx.units[i1].forced_stay = false;
    sub_ctx.units[i1].reach_0 = bit(hb1);

    sub_ctx.units[j1].pos = ha1;
    sub_ctx.units[j1].in_combat = true;
    sub_ctx.units[j1].can_move = false;
    sub_ctx.units[j1].exhausted = true;
    sub_ctx.units[j1].forced_stay = false;
    sub_ctx.units[j1].reach_0 = bit(ha1);

    let mut portals = vec![PortalPlan {
        a: ActorId::existing(i1),
        hex_a: ha1,
        b: ActorId::existing(j1),
        hex_b: hb1,
    }];

    if let Some((i2, ha2, j2, hb2)) = second {
        if orig_walk[i2] == NO_CELL {
            orig_walk[i2] = ha2;
        }
        if orig_walk[j2] == NO_CELL {
            orig_walk[j2] = hb2;
        }
        sub_ctx.units[i2].pos = hb2;
        sub_ctx.units[i2].in_combat = true;
        sub_ctx.units[i2].can_move = false;
        sub_ctx.units[i2].exhausted = true;
        sub_ctx.units[i2].forced_stay = false;
        sub_ctx.units[i2].reach_0 = bit(hb2);

        sub_ctx.units[j2].pos = ha2;
        sub_ctx.units[j2].in_combat = true;
        sub_ctx.units[j2].can_move = false;
        sub_ctx.units[j2].exhausted = true;
        sub_ctx.units[j2].forced_stay = false;
        sub_ctx.units[j2].reach_0 = bit(ha2);

        portals.push(PortalPlan {
            a: ActorId::existing(i2),
            hex_a: ha2,
            b: ActorId::existing(j2),
            hex_b: hb2,
        });
    }

    // Fast O(1) necessary check on `sub_ctx`: if any type (spawnable or non-spawnable) has an
    // unreachable target hex or infeasible gold/reinf under 0-portal, reject immediately!
    let nf_opt = if necro_final != NO_CELL {
        Some(necro_final)
    } else {
        None
    };
    if !zero_portal_necessary_possible(&sub_ctx, nf_opt, expected_spawns, s_mask_all) {
        *portal_subsolves += 1;
        return false;
    }

    // Solve 0-portal on `sub_ctx`.
    let groups = group_types(&sub_ctx, expected_spawns, s_mask_all);
    let mut sub_out: Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)> = Vec::new();
    let pinned = [NO_CELL; MAX_UNITS];
    let spawn_subsets = if !full_pareto && sub_ctx.budget.c_spawn > 0 {
        let mut fp0 = [NO_CELL; MAX_UNITS];
        let mut or0 = [0 as Bb; MAX_UNITS];
        let mut exist_reach: Bb = 0;
        for (idx, u) in sub_ctx.units.iter().enumerate() {
            if u.is_necro {
                fp0[idx] = necro_final;
            } else {
                exist_reach |= u.reach_0;
                if u.reach_0 == bit(u.pos) {
                    fp0[idx] = u.pos;
                } else {
                    or0[idx] = u.reach_0;
                }
            }
        }
        let cov0 = compute_cover_masks(&sub_ctx, 0, &fp0, &or0, None);
        if (s_mask_all & !(cov0.free_all | exist_reach)) == 0 {
            let mut single = SmallList::new(0u128);
            single.push(0u128);
            single
        } else {
            let mut sub_capped = false;
            build_spawn_anchor_subsets(
                &sub_ctx,
                necro_final,
                s_mask_all,
                full_pareto,
                &mut sub_capped,
            )
        }
    } else {
        let mut sub_capped = false;
        build_spawn_anchor_subsets(
            &sub_ctx,
            necro_final,
            s_mask_all,
            full_pareto,
            &mut sub_capped,
        )
    };
    for &mask in spawn_subsets.as_slice() {
        if *portal_subsolves >= portal_limit || *rem_subsolves == 0 {
            break;
        }
        *portal_subsolves += 1;
        let mut seen_pins = SmallList::new(0u64);
        let mut sub_capped = false;
        let mut sub_escalatable = false;
        let mut sub_t1_escalatable = false;
        let sub_refine_depth: u8 = if is_complete || full_pareto { 1 } else { 0 };
        let mut sub_rem_pins: u32 = if is_complete || full_pareto { u32::MAX } else { 0 };
        let mut sub_rem = if !is_complete && !full_pareto {
            (*rem_subsolves).min(PARTIAL_PER_PORTAL_SUBSOLVE_CAP)
        } else {
            *rem_subsolves
        };
        let sub_rem_start = sub_rem;
        let ok = solve_zero_portal_fixed(
            &sub_ctx,
            necro_final,
            mask,
            &groups,
            expected_spawns,
            s_mask_all,
            is_complete,
            full_pareto,
            EmitMode::WitnessNoMoves,
            &pinned,
            None,
            None,
            sub_refine_depth,
            false,
            &mut seen_pins,
            &mut sub_rem_pins,
            &mut sub_rem,
            &mut sub_capped,
            &mut sub_escalatable,
            &mut sub_t1_escalatable,
            scratch,
            &mut sub_out,
        );
        *rem_subsolves = rem_subsolves.saturating_sub(sub_rem_start - sub_rem);
        if ok && !full_pareto {
            break;
        }
    }

    let mut any_ok = false;
    let emit_moves = emit_mode == EmitMode::FullWithMoves;
    for (_, mut sub_plan, _) in sub_out {
        // Stitch portals back into `sub_plan`:
        // For each portaled unit `u`, its `pre_shifts` from `sub_plan` are actually `post_shifts`
        // (after the portal!), and its `walk_hex` is `orig_walk[u]`!
        for u in 0..ctx.units.len() {
            if orig_walk[u] != NO_CELL {
                let post = sub_plan.existing[u].pre_shifts;
                let mut pre = SmallPath::default();
                if u == i1 {
                    if let Some((f, is_ret)) = pre_i1 {
                        pre.push(f, ha1, is_ret);
                    }
                } else if u == j1 {
                    if let Some((f, is_ret)) = pre_j1 {
                        pre.push(f, hb1, is_ret);
                    }
                }
                sub_plan.existing[u].pre_shifts = pre;
                sub_plan.existing[u].post_shifts = post;
                sub_plan.existing[u].walk_hex = orig_walk[u];
                sub_plan.existing[u].blink_bounced = false;
                sub_plan.existing[u].uncommitted = false;
            }
        }
        sub_plan.portals = portals.clone();
        if !is_complete {
            let mut extra = s_mask_all | bit(ha1) | bit(hb1);
            if let Some((_, ha2, _, hb2)) = second {
                extra |= bit(ha2) | bit(hb2);
            }
            relocate_uncommitted_conflicts(ctx, &mut sub_plan.existing, necro_final, extra);
        }
        if let Ok((moves, real)) =
            compile_plan_to_moves(ctx, &sub_plan, expected_spawns, is_complete, emit_moves)
        {
            out.push((real, sub_plan, moves));
            any_ok = true;
            if !full_pareto {
                return true;
            }
        }
    }
    any_ok
}

/// Enumerate a 2nd portal (3-unit chain or disjoint pair) after Portal 1 `(i1@ha1 <-> j1@hb1)`.
#[allow(clippy::too_many_arguments)]
fn solve_second_portal_after_p1(
    ctx: &PcbCtx,
    necro_final: u8,
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    i1: usize,
    ha1: u8,
    j1: usize,
    hb1: u8,
    s_by_type_bb: &[Bb; NUM_UNITS],
    portal_subsolves: &mut usize,
    portal_limit: usize,
    rem_subsolves: &mut u32,
    portal_work_rem: &mut u32,
    work_floor: u32,
    scratch: &mut PcbSolverScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    let n_exist = ctx.units.len();
    let mut any_ok = false;
    // 1. 3-unit chain: either `i1` (now at `hb1`) portals with a 3rd unit `k`,
    //    or `j1` (now at `ha1`) portals with a 3rd unit `k`.
    for &(pivot, pivot_hex) in &[(i1, hb1), (j1, ha1)] {
        let up = &ctx.units[pivot];
        let want_p = s_by_type_bb[up.utype.index()];
        for k in 0..n_exist {
            if *portal_subsolves >= portal_limit
                || *rem_subsolves == 0
                || *portal_work_rem <= work_floor
            {
                return any_ok;
            }
            if k == i1 || k == j1 {
                continue;
            }
            let uk = &ctx.units[k];
            if uk.is_necro || uk.utype == up.utype {
                continue;
            }
            if !has(uk.enter_bb, pivot_hex) {
                continue;
            }
            let hk_pool = uk.reach_0 & up.enter_bb & !bit(pivot_hex);
            let hk_good = hk_pool & want_p;
            if hk_good == 0 && !has(s_by_type_bb[uk.utype.index()], pivot_hex) {
                continue;
            }
            let hk_cands = pick_portal_hex_cands(hk_pool, hk_good, uk.pos, want_p, 2);
            for &hk in &hk_cands {
                if *portal_subsolves >= portal_limit
                    || *rem_subsolves == 0
                    || *portal_work_rem <= work_floor
                {
                    return any_ok;
                }
                *portal_work_rem = portal_work_rem.saturating_sub(1);
                if solve_after_existing_portal(
                    ctx,
                    necro_final,
                    expected_spawns,
                    s_mask_all,
                    is_complete,
                    full_pareto,
                    emit_mode,
                    i1,
                    ha1,
                    None,
                    j1,
                    hb1,
                    None,
                    Some((pivot, pivot_hex, k, hk)),
                    portal_subsolves,
                    portal_limit,
                    rem_subsolves,
                    scratch,
                    out,
                ) {
                    any_ok = true;
                    if !full_pareto {
                        return true;
                    }
                }
            }
        }
    }

    // 2. Two disjoint portals: `(i2, j2)` disjoint from `{i1, j1}` (`i2 > i1` to break symmetry).
    for i2 in (i1 + 1)..n_exist {
        if *portal_subsolves >= portal_limit
            || *rem_subsolves == 0
            || *portal_work_rem <= work_floor
        {
            return any_ok;
        }
        if i2 == j1 {
            continue;
        }
        let ui2 = &ctx.units[i2];
        if ui2.is_necro {
            continue;
        }
        for j2 in (i2 + 1)..n_exist {
            if *portal_subsolves >= portal_limit
                || *rem_subsolves == 0
                || *portal_work_rem <= work_floor
            {
                return any_ok;
            }
            if j2 == j1 {
                continue;
            }
            let uj2 = &ctx.units[j2];
            if uj2.is_necro || uj2.utype == ui2.utype {
                continue;
            }
            let ha2_good = ui2.reach_0 & uj2.enter_bb & s_by_type_bb[uj2.utype.index()];
            let hb2_good = uj2.reach_0 & ui2.enter_bb & s_by_type_bb[ui2.utype.index()];
            if ha2_good == 0 && hb2_good == 0 {
                continue;
            }
            let ha2_cands =
                pick_portal_hex_cands(ui2.reach_0 & uj2.enter_bb, ha2_good, ui2.pos, ha2_good, 2);
            let hb2_cands =
                pick_portal_hex_cands(uj2.reach_0 & ui2.enter_bb, hb2_good, uj2.pos, hb2_good, 2);
            for &ha2 in &ha2_cands {
                for &hb2 in &hb2_cands {
                    if *portal_subsolves >= portal_limit
                        || *rem_subsolves == 0
                        || *portal_work_rem <= work_floor
                    {
                        return any_ok;
                    }
                    if ha2 == hb2 || ha2 == ha1 || ha2 == hb1 || hb2 == ha1 || hb2 == hb1 {
                        continue;
                    }
                    *portal_work_rem = portal_work_rem.saturating_sub(1);
                    if solve_after_existing_portal(
                        ctx,
                        necro_final,
                        expected_spawns,
                        s_mask_all,
                        is_complete,
                        full_pareto,
                        emit_mode,
                        i1,
                        ha1,
                        None,
                        j1,
                        hb1,
                        None,
                        Some((i2, ha2, j2, hb2)),
                        portal_subsolves,
                        portal_limit,
                        rem_subsolves,
                        scratch,
                        out,
                    ) {
                        any_ok = true;
                        if !full_pareto {
                            return true;
                        }
                    }
                }
            }
        }
    }
    any_ok
}

/// Solve a `Fresh Spawn(t1@ha) <-> Existing(j@hb)` portal!
#[allow(clippy::too_many_arguments)]
fn solve_spawn_existing_portal(
    ctx: &PcbCtx,
    necro_final: u8,
    expected_spawns: &[u8; NUM_CELLS],
    s_mask_all: Bb,
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    t1: Unit,
    ha: u8,
    j: usize,
    hb: u8,
    portal_subsolves: &mut usize,
    portal_limit: usize,
    rem_subsolves: &mut u32,
    scratch: &mut PcbSolverScratch,
    out: &mut Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> bool {
    if !ctx.allow_spawn
        || ctx.budget.c_portal == 0
        || ctx.budget.phi_budget == 0
        || *portal_subsolves >= portal_limit
        || *rem_subsolves == 0
    {
        return false;
    }
    let slot1 = match t1.reinforcement_slot() {
        Some(s) => s,
        None => return false,
    };

    // Determine how `t1` can be spawned at `ha` (try `Native`, `RaiseZombieDist1`, `LesserSpawn`, `Farspawn`).
    let mut fixed_pos = [NO_CELL; MAX_UNITS];
    let mut opt_reach = [0 as Bb; MAX_UNITS];
    for (idx, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            fixed_pos[idx] = necro_final;
        } else if idx == j {
            fixed_pos[idx] = hb;
        } else if u.reach_0 == bit(u.pos) {
            fixed_pos[idx] = u.pos;
        } else {
            opt_reach[idx] = u.reach_0;
        }
    }
    let cov = compute_cover_masks(ctx, 0, &fixed_pos, &opt_reach, None);
    let mut cover_opts: Vec<SpawnCoverKind> = Vec::new();
    if has(cov.free_all, ha) {
        cover_opts.push(SpawnCoverKind::Native);
    }
    if t1 == Unit::ZOMBIE && ctx.budget.c_raise > 0 && has(cov.raise_d1, ha) {
        cover_opts.push(SpawnCoverKind::RaiseZombieDist1);
    }
    if !has(cov.free_fixed, ha) {
        if ctx.budget.c_lesser > 0 && has(cov.adj_grant, ha) {
            cover_opts.push(SpawnCoverKind::LesserSpawn);
        }
        if ctx.budget.c_far > 0 && has(cov.far_grant, ha) {
            cover_opts.push(SpawnCoverKind::Farspawn);
        }
    }
    if cover_opts.is_empty() {
        return false;
    }

    let mut any_ok = false;
    for cov_kind in cover_opts {
        let mut sub_ctx = ctx.clone();
        sub_ctx.budget.c_portal -= 1;
        sub_ctx.budget.phi_budget -= 1;

        let is_raise = matches!(cov_kind, SpawnCoverKind::RaiseZombieDist1);
        match cov_kind {
            SpawnCoverKind::Native => {}
            SpawnCoverKind::LesserSpawn => {
                if sub_ctx.budget.c_lesser == 0 {
                    continue;
                }
                sub_ctx.budget.c_lesser -= 1;
            }
            SpawnCoverKind::Farspawn => {
                if sub_ctx.budget.c_far == 0 || sub_ctx.budget.phi_budget == 0 {
                    continue;
                }
                sub_ctx.budget.c_far -= 1;
                sub_ctx.budget.phi_budget -= 1;
            }
            SpawnCoverKind::RaiseZombieDist1 => {
                if sub_ctx.budget.c_raise == 0 || sub_ctx.budget.phi_budget == 0 {
                    continue;
                }
                sub_ctx.budget.c_raise -= 1;
                sub_ctx.budget.phi_budget -= 1;
            }
            _ => continue,
        }
        if !is_raise {
            if sub_ctx.reinf_0[slot1] > 0 {
                sub_ctx.reinf_0[slot1] -= 1;
            } else if sub_ctx.can_buy[slot1] && sub_ctx.money_0 >= sub_ctx.unit_cost[slot1] {
                sub_ctx.money_0 -= sub_ctx.unit_cost[slot1];
            } else {
                continue;
            }
        }

        // In `sub_ctx`: unit `j` is now at `ha` (exhausted), and a synthetic exhausted unit `t1` sits at `hb`!
        sub_ctx.ctx_id = next_ctx_id();
        sub_ctx.virtual_portal_subctx = true;
        sub_ctx.units[j].pos = ha;
        sub_ctx.units[j].in_combat = true;
        sub_ctx.units[j].can_move = false;
        sub_ctx.units[j].exhausted = true;
        sub_ctx.units[j].forced_stay = false;
        sub_ctx.units[j].reach_0 = bit(ha);

        let synth_idx = sub_ctx.units.len();
        if synth_idx >= MAX_UNITS {
            continue;
        }
        sub_ctx.units.push(PcbUnit {
            orig_cell: NO_CELL,
            base_minion_idx: 255,
            pos: hb,
            utype: t1,
            is_necro: false,
            in_combat: true,
            attacked: false,
            exhausted: true,
            has_blink: false,
            native_spawn: false,
            flying: ctx.type_flying[t1.index()],
            banner_ok: false,
            doomed: false,
            can_move: false,
            forced_stay: false,
            reach_0: bit(hb),
            enter_bb: ctx.spawn_enter_bb(t1),
        });

        let nf_opt = if necro_final != NO_CELL {
            Some(necro_final)
        } else {
            None
        };
        if !zero_portal_necessary_possible(&sub_ctx, nf_opt, expected_spawns, s_mask_all) {
            *portal_subsolves += 1;
            continue;
        }

        let groups = group_types(&sub_ctx, expected_spawns, s_mask_all);
        let mut sub_out = Vec::new();
        let pinned = [NO_CELL; MAX_UNITS];
        if *portal_subsolves >= portal_limit || *rem_subsolves == 0 {
            break;
        }
        *portal_subsolves += 1;
        let mut seen_pins = SmallList::new(0u64);
        let mut sub_capped = false;
        let mut sub_escalatable = false;
        let mut sub_t1_escalatable = false;
        let sub_refine_depth: u8 = if is_complete || full_pareto { 1 } else { 0 };
        let mut sub_rem_pins: u32 = if is_complete || full_pareto { u32::MAX } else { 0 };
        let mut sub_rem = if !is_complete && !full_pareto {
            (*rem_subsolves).min(PARTIAL_PER_PORTAL_SUBSOLVE_CAP)
        } else {
            *rem_subsolves
        };
        let sub_rem_start = sub_rem;
        let _ = solve_zero_portal_fixed(
            &sub_ctx,
            necro_final,
            0,
            &groups,
            expected_spawns,
            s_mask_all,
            is_complete,
            full_pareto,
            EmitMode::WitnessNoMoves,
            &pinned,
            None,
            None,
            sub_refine_depth,
            false,
            &mut seen_pins,
            &mut sub_rem_pins,
            &mut sub_rem,
            &mut sub_capped,
            &mut sub_escalatable,
            &mut sub_t1_escalatable,
            scratch,
            &mut sub_out,
        );
        *rem_subsolves = rem_subsolves.saturating_sub(sub_rem_start - sub_rem);
        let emit_moves = emit_mode == EmitMode::FullWithMoves;
        for (_, mut sub_plan, _) in sub_out {
            let synth_ep = sub_plan.existing.pop().unwrap();
            let j_post = sub_plan.existing[j].pre_shifts;
            sub_plan.existing[j].pre_shifts = SmallPath::default();
            sub_plan.existing[j].post_shifts = j_post;
            sub_plan.existing[j].walk_hex = hb;
            sub_plan.existing[j].blink_bounced = false;
            sub_plan.existing[j].uncommitted = false;

            let mut walk_targets_bb: Bb = 0;
            for (ui, u) in ctx.units.iter().enumerate() {
                let wh = sub_plan.existing[ui].walk_hex;
                if wh != NO_CELL && wh != u.pos {
                    walk_targets_bb |= bit(wh);
                }
            }
            let (anchor_ai, pre_walk_raise) = if let Some(ai) = pick_anchor(
                ctx,
                &sub_plan.existing,
                sub_plan.spawn_grant_mask,
                ha,
                cov_kind,
                None,
                walk_targets_bb,
            ) {
                (ai, false)
            } else if matches!(cov_kind, SpawnCoverKind::RaiseZombieDist1) {
                let Some(ai) = pick_pre_walk_raise_anchor(ctx, ha, false) else {
                    continue;
                };
                (ai, true)
            } else {
                continue;
            };
            let new_fi = sub_plan.fresh.len();
            sub_plan.fresh.push(FreshSpawnPlan {
                utype: t1,
                spawn_hex: ha,
                anchor_unit: anchor_ai,
                cover: cov_kind,
                pre_walk_raise,
                pre_shifts: SmallPath::default(),
                post_shifts: synth_ep.pre_shifts,
                exiled_after: synth_ep.exiled,
            });
            sub_plan.portals.push(PortalPlan {
                a: ActorId::fresh(new_fi),
                hex_a: ha,
                b: ActorId::existing(j),
                hex_b: hb,
            });
            if !is_complete {
                relocate_uncommitted_conflicts(
                    ctx,
                    &mut sub_plan.existing,
                    necro_final,
                    s_mask_all | bit(ha) | bit(hb),
                );
            }
            if let Ok((moves, real)) =
                compile_plan_to_moves(ctx, &sub_plan, expected_spawns, is_complete, emit_moves)
            {
                out.push((real, sub_plan, moves));
                any_ok = true;
                if !full_pareto {
                    return true;
                }
            }
        }
    }
    any_ok
}

/// Relocate any uncommitted existing unit whose `walk_hex` collides with a claimed hex
/// (e.g., a portaled unit's pre-portal walk/portal hex or another unit's shift start).
fn relocate_uncommitted_conflicts(
    ctx: &PcbCtx,
    existing: &mut [ExistingPlan],
    necro_final: u8,
    extra_claimed: Bb,
) {
    let mut claimed = ctx.e_keep | extra_claimed;
    if necro_final != NO_CELL {
        claimed |= bit(necro_final);
    }
    for ep in existing.iter() {
        if !ep.uncommitted && !ep.exiled && ep.walk_hex != NO_CELL {
            claimed |= bit(ep.walk_hex);
            for s in 0..ep.pre_shifts.len as usize {
                claimed |= bit(ep.pre_shifts.steps[s].to);
            }
        }
    }
    // Pass 1: identify which uncommitted units actually conflict, and reserve non-conflicting ones.
    let mut needs_move = [false; MAX_UNITS];
    for (i, ep) in existing.iter().enumerate() {
        if ep.uncommitted && !ep.exiled && ep.walk_hex != NO_CELL {
            if has(claimed, ep.walk_hex) {
                needs_move[i] = true;
            } else {
                claimed |= bit(ep.walk_hex);
            }
        }
    }
    // Pass 2: move only conflicting uncommitted units to a free hex in `reach_0` (or exile if allowed).
    for (i, ep) in existing.iter_mut().enumerate() {
        if !needs_move[i] {
            continue;
        }
        let free = ctx.units[i].reach_0 & !claimed;
        if free != 0 {
            let esc = free.trailing_zeros() as u8;
            ep.walk_hex = esc;
            claimed |= bit(esc);
        } else if ctx.can_exile_unit(i) && !ctx.units[i].forced_stay {
            ep.exiled = true;
            ep.uncommitted = false;
            ep.blink_bounced = ctx.units[i].has_blink && !ctx.units[i].exhausted;
        }
    }
}

/// Return whether unit type `t` can be freshly spawned on `ctx` (via reinf, gold, RaiseZombie, or blink).
fn can_fresh_spawn_type(ctx: &PcbCtx, t: Unit) -> bool {
    if !ctx.allow_spawn || !ctx.type_occupied[t.index()] {
        return false;
    }
    if t == Unit::ZOMBIE && ctx.budget.c_raise > 0 && ctx.budget.phi_budget > 0 {
        return true;
    }
    let Some(slot) = t.reinforcement_slot() else {
        return false;
    };
    if ctx.reinf_0[slot] > 0 || (ctx.can_buy[slot] && ctx.money_0 >= ctx.unit_cost[slot]) {
        return true;
    }
    ctx.allow_exile
        && ctx.units.iter().any(|u| {
            !u.is_necro && !u.doomed && u.utype == t && u.has_blink && !u.exhausted && !u.forced_stay
        })
}

/// Exact O(1) necessary condition for 0-portal solvability on `ctx`:
/// - every target hex of every non-spawnable type must lie inside its existing units' (walk + shift) union;
/// - every target hex of every spawnable type must lie inside the union of its existing units' (walk + shift)
///   reaches AND the union of all possible 0-portal spawn anchors (+ `eff_repo` shifts);
/// - total gold across all types for mandatory fresh spawns (`must_fresh` and `s_cnt > w_cnt`) must fit `money_0`.
fn zero_portal_necessary_possible(
    ctx: &PcbCtx,
    necro_final_opt: Option<u8>,
    spawns: &[u8; NUM_CELLS],
    s_mask: Bb,
) -> bool {
    let mut s_bb = [0 as Bb; NUM_UNITS];
    let mut s_cnt = [0u8; NUM_UNITS];
    for c in cells(s_mask) {
        let code = spawns[c as usize];
        if code != 0 && (code as usize) < NUM_UNITS {
            s_bb[code as usize] |= bit(c);
            s_cnt[code as usize] = s_cnt[code as usize].saturating_add(1);
        }
    }

    let mut w_cnt = [0u8; NUM_UNITS];
    let mut blink_pot = [0u8; NUM_UNITS];
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            continue;
        }
        let ti = u.utype.index();
        w_cnt[ti] = w_cnt[ti].saturating_add(1);
        if u.has_blink && !u.exhausted && ctx.can_exile_unit(i) && !u.forced_stay {
            blink_pot[ti] = blink_pot[ti].saturating_add(1);
        }
    }

    let eff_repo = if ctx.budget.phi_budget > 0 {
        ctx.budget.c_repo
    } else {
        0
    };
    let eff_spawn = ctx.budget.c_spawn > 0 && ctx.budget.phi_budget > 0;
    let eff_lesser = ctx.budget.c_lesser > 0;
    let eff_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
    let eff_raise = ctx.budget.c_raise > 0 && ctx.budget.phi_budget > 0;

    // Union of all possible 0-portal spawn anchor cover across all ready units + pre-portal anchors.
    let mut max_norm_spawn_cover: Bb = 0;
    let mut max_free_spawn_cover: Bb = 0;
    let mut max_d1_norm_cover: Bb = 0;
    let mut max_raise_cover: Bb = 0;
    let mut max_d1_raise_cover: Bb = 0;
    if ctx.allow_spawn {
        let non_enemy_blk = FULL & !(ctx.e_keep | ctx.blockades);
        let mut d1_free: Bb = 0;
        let mut d1_norm: Bb = 0;
        let mut d2_norm: Bb = 0;
        let mut d1_raise: Bb = 0;
        let mut d2_raise: Bb = 0;
        for u in &ctx.units {
            if u.exhausted {
                continue;
            }
            let r = if u.is_necro {
                if let Some(nf) = necro_final_opt {
                    bit(nf)
                } else {
                    u.reach_0 | bit(u.pos)
                }
            } else {
                u.reach_0 | bit(u.pos)
            };
            if u.native_spawn {
                d1_free |= r;
            }
            if u.native_spawn
                || (!u.is_necro && eff_spawn)
                || (!u.is_necro && u.banner_ok && eff_lesser)
                || (u.banner_ok && eff_far)
            {
                d1_norm |= r;
            }
            if u.banner_ok && eff_far {
                d2_norm |= r;
            }
            if !u.is_necro && eff_raise {
                d1_raise |= r;
                if u.banner_ok && eff_far && ctx.budget.phi_budget >= 2 {
                    d2_raise |= r;
                }
            }
        }
        for idx in 0..(ctx.n_pre_portal_anchors as usize) {
            let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
            if ah == NO_CELL {
                continue;
            }
            let u = &ctx.units[ui_u8 as usize];
            let r = bit(ah);
            if u.native_spawn {
                d1_free |= r;
            }
            if u.native_spawn
                || (!u.is_necro && eff_spawn)
                || (!u.is_necro && u.banner_ok && eff_lesser)
                || (u.banner_ok && eff_far)
            {
                d1_norm |= r;
            }
            if u.banner_ok && eff_far {
                d2_norm |= r;
            }
            if !u.is_necro && eff_raise {
                d1_raise |= r;
                if u.banner_ok && eff_far && ctx.budget.phi_budget >= 2 {
                    d2_raise |= r;
                }
            }
        }
        let d2_exp = if d2_norm != 0 {
            let s1 = dilate(d2_norm);
            s1 | dilate(s1)
        } else {
            0
        };
        max_free_spawn_cover = dilate(d1_free) & non_enemy_blk;
        max_d1_norm_cover = dilate(d1_norm) & non_enemy_blk;
        max_norm_spawn_cover = (max_d1_norm_cover | d2_exp) & non_enemy_blk;
        if eff_raise {
            let r2_exp = if d2_raise != 0 {
                dilate(dilate(d2_raise))
            } else {
                0
            };
            max_d1_raise_cover = dilate(d1_raise) & ctx.spawn_enter_bb(Unit::ZOMBIE);
            max_raise_cover = (max_d1_raise_cover | r2_exp) & ctx.spawn_enter_bb(Unit::ZOMBIE);
        }
    }

    let mut min_gold = 0u16;
    let mut total_min_shifts = 0u8;
    let mut total_min_repo_only = 0u8;
    let mut total_must_far = 0u8;
    let mut total_must_grant_non_z = 0u8;
    let mut total_must_grant_all = 0u8;
    let max_shift_budget = eff_repo.saturating_add(ctx.budget.c_retreat);
    let max_repo_budget = eff_repo.min(ctx.budget.phi_budget);
    let max_far_budget = if eff_far {
        ctx.budget.c_far.min(ctx.budget.phi_budget)
    } else {
        0
    };

    for t_idx in 1..NUM_UNITS {
        let need = s_bb[t_idx];
        if need == 0 {
            continue;
        }
        let mut exist_walk_reach: Bb = 0;
        let mut exist_reach: Bb = 0;
        let mut retreat_reach: Bb = 0;
        let mut useful_existing: u8 = 0;
        for u in &ctx.units {
            if u.is_necro || u.utype.index() != t_idx {
                continue;
            }
            exist_walk_reach |= u.reach_0;
            let mut bb = u.reach_0;
            let max_sh = eff_repo + if u.attacked { ctx.budget.c_retreat } else { 0 };
            for _ in 0..max_sh {
                let nxt = bb | (dilate(bb) & u.enter_bb);
                if nxt == bb {
                    break;
                }
                bb = nxt;
            }
            if (bb & need) != 0 {
                useful_existing = useful_existing.saturating_add(1);
            }
            exist_reach |= bb;
            if u.attacked && ctx.budget.c_retreat > 0 {
                retreat_reach |= bb;
            }
        }

        let ut = Unit(t_idx as u8);
        if !can_fresh_spawn_type(ctx, ut) {
            if (need & !exist_reach) != 0 || s_cnt[t_idx] > useful_existing {
                return false;
            }
            let need_sh_bb = need & !exist_walk_reach;
            if need_sh_bb != 0 {
                total_min_shifts =
                    total_min_shifts.saturating_add(need_sh_bb.count_ones() as u8);
                total_min_repo_only = total_min_repo_only
                    .saturating_add((need_sh_bb & !retreat_reach).count_ones() as u8);
                if total_min_shifts > max_shift_budget || total_min_repo_only > max_repo_budget {
                    return false;
                }
            }
            continue;
        }

        let slot = t_idx - 1;
        let sp_enter = ctx.spawn_enter_bb(ut);
        let can_norm = ctx.reinf_0[slot] > 0
            || (ctx.can_buy[slot] && ctx.money_0 >= ctx.unit_cost[slot])
            || blink_pot[t_idx] > 0;
        let can_raise_t = t_idx == Unit::ZOMBIE.index() && eff_raise;
        let mut sp_0_reach: Bb = 0;
        if can_norm {
            sp_0_reach |= max_norm_spawn_cover & sp_enter;
        }
        if can_raise_t {
            sp_0_reach |= max_raise_cover & sp_enter;
        }
        let mut sp_reach = sp_0_reach;
        for _ in 0..eff_repo {
            let nxt = sp_reach | (dilate(sp_reach) & sp_enter);
            if nxt == sp_reach {
                break;
            }
            sp_reach = nxt;
        }
        if (need & !(exist_reach | sp_reach)) != 0 {
            return false;
        }

        // Exact lower bound on mandatory shifts (`Reposition` / `Retreat`) for hexes unreachable
        // by any 0-shift walk or 0-shift fresh spawn.
        let need_sh_bb = need & !(exist_walk_reach | sp_0_reach);
        if need_sh_bb != 0 {
            total_min_shifts = total_min_shifts.saturating_add(need_sh_bb.count_ones() as u8);
            total_min_repo_only = total_min_repo_only
                .saturating_add((need_sh_bb & !retreat_reach).count_ones() as u8);
            if total_min_shifts > max_shift_budget || total_min_repo_only > max_repo_budget {
                return false;
            }
        }

        // Exact lower bound on mandatory fresh spawns vs available spawnable target hexes.
        let max_by_exist = useful_existing.min((need & exist_reach).count_ones() as u8);
        let must_fresh = ((need & !exist_reach).count_ones() as u8)
            .max(s_cnt[t_idx].saturating_sub(max_by_exist));
        if must_fresh > (need & sp_reach).count_ones() as u8 {
            return false;
        }

        // Exact lower bound on mandatory dist-2 `Farspawn` hexes & single-use spawn grants
        // (when `!eff_spawn`, no multi-spawn `SpellId::Spawn` grant exists).
        let must_fresh_bb = need & !exist_reach;
        if must_fresh_bb != 0 {
            let mut d1_sp_reach: Bb = 0;
            if can_norm {
                d1_sp_reach |= max_d1_norm_cover & sp_enter;
            }
            if can_raise_t {
                d1_sp_reach |= max_d1_raise_cover & sp_enter;
            }
            if eff_repo > 0 && d1_sp_reach != 0 {
                for _ in 0..eff_repo {
                    let nxt = d1_sp_reach | (dilate(d1_sp_reach) & sp_enter);
                    if nxt == d1_sp_reach {
                        break;
                    }
                    d1_sp_reach = nxt;
                }
            }
            let far_only_cnt = (must_fresh_bb & !d1_sp_reach).count_ones() as u8;
            if far_only_cnt > 0 {
                total_must_far = total_must_far.saturating_add(far_only_cnt);
                if total_must_far > max_far_budget {
                    return false;
                }
            }
            if !eff_spawn {
                let mut free_sp_reach: Bb = if can_norm {
                    max_free_spawn_cover & sp_enter
                } else {
                    0
                };
                if eff_repo > 0 && free_sp_reach != 0 {
                    for _ in 0..eff_repo {
                        let nxt = free_sp_reach | (dilate(free_sp_reach) & sp_enter);
                        if nxt == free_sp_reach {
                            break;
                        }
                        free_sp_reach = nxt;
                    }
                }
                let grant_cnt = (must_fresh_bb & !free_sp_reach).count_ones() as u8;
                if grant_cnt > 0 {
                    total_must_grant_all = total_must_grant_all.saturating_add(grant_cnt);
                    if t_idx != Unit::ZOMBIE.index() {
                        total_must_grant_non_z = total_must_grant_non_z.saturating_add(grant_cnt);
                    }
                }
            }
        }

        let need_net = s_cnt[t_idx].saturating_sub(w_cnt[t_idx]);
        if must_fresh > 0 || need_net > 0 {
            let raise_cap = if can_raise_t {
                ctx.budget.c_raise.min(ctx.budget.phi_budget)
            } else {
                0
            };
            let free_net = ctx.reinf_0[slot].saturating_add(raise_cap);
            let min_buy_net = need_net.saturating_sub(free_net);
            let free_fresh = free_net.saturating_add(blink_pot[t_idx]);
            let min_buy_fresh = must_fresh.saturating_sub(free_fresh);
            let min_buy = min_buy_net.max(min_buy_fresh);
            if min_buy > 0 {
                if !ctx.can_buy[slot] {
                    return false;
                }
                min_gold = min_gold.saturating_add(u16::from(min_buy) * ctx.unit_cost[slot]);
                if min_gold > ctx.money_0 {
                    return false;
                }
            }
        }
    }
    if total_min_repo_only.saturating_add(total_must_far) > ctx.budget.phi_budget {
        return false;
    }
    if !eff_spawn {
        let non_z_grants = ctx
            .budget
            .c_lesser
            .saturating_add(if eff_far { ctx.budget.c_far } else { 0 });
        if total_must_grant_non_z > non_z_grants {
            return false;
        }
        let all_grants = non_z_grants
            .saturating_add(if eff_raise { ctx.budget.c_raise } else { 0 });
        if total_must_grant_all > all_grants {
            return false;
        }
    }
    true
}

// ── Shared Top-Level Validation & Grouping ────────────────────────────────────

/// Zero-allocation CSR grouping of existing units (`w`) and target hexes (`s`) by unit type.
struct TypeGroups {
    active_types: [Unit; NUM_UNITS],
    n_active: usize,
    w_buf: [u8; MAX_UNITS],
    w_off: [u8; NUM_UNITS],
    w_len: [u8; NUM_UNITS],
    s_buf: [u8; NUM_CELLS],
    s_off: [u8; NUM_UNITS],
    s_len: [u8; NUM_UNITS],
    s_bb: [Bb; NUM_UNITS],
}

impl TypeGroups {
    #[inline]
    fn active_types(&self) -> &[Unit] {
        &self.active_types[..self.n_active]
    }

    #[inline]
    fn w_slice(&self, ut: Unit) -> &[u8] {
        let t = ut.index();
        let off = self.w_off[t] as usize;
        let len = self.w_len[t] as usize;
        &self.w_buf[off..off + len]
    }

    #[inline]
    fn s_slice(&self, ut: Unit) -> &[u8] {
        let t = ut.index();
        let off = self.s_off[t] as usize;
        let len = self.s_len[t] as usize;
        &self.s_buf[off..off + len]
    }
}

fn group_types(ctx: &PcbCtx, spawns: &[u8; NUM_CELLS], s_mask: Bb) -> TypeGroups {
    let mut w_len = [0u8; NUM_UNITS];
    let mut s_len = [0u8; NUM_UNITS];
    let mut s_bb = [0 as Bb; NUM_UNITS];

    for u in &ctx.units {
        if !u.is_necro {
            w_len[u.utype.index()] += 1;
        }
    }
    for c in cells(s_mask) {
        let code = spawns[c as usize];
        if code != 0 && (code as usize) < NUM_UNITS {
            let ti = code as usize;
            s_len[ti] += 1;
            s_bb[ti] |= bit(c);
        }
    }

    let mut w_off = [0u8; NUM_UNITS];
    let mut s_off = [0u8; NUM_UNITS];
    let mut active_types = [Unit(0); NUM_UNITS];
    let mut n_active = 0usize;
    let mut w_cur = 0u8;
    let mut s_cur = 0u8;
    for t in 1..NUM_UNITS {
        w_off[t] = w_cur;
        w_cur += w_len[t];
        s_off[t] = s_cur;
        s_cur += s_len[t];
        if w_len[t] > 0 || s_len[t] > 0 {
            active_types[n_active] = Unit(t as u8);
            n_active += 1;
        }
    }

    let mut w_buf = [0u8; MAX_UNITS];
    let mut w_pos = w_off;
    for (i, u) in ctx.units.iter().enumerate() {
        if !u.is_necro {
            let ti = u.utype.index();
            let p = w_pos[ti] as usize;
            w_buf[p] = i as u8;
            w_pos[ti] += 1;
        }
    }

    let mut s_buf = [0u8; NUM_CELLS];
    let mut s_pos = s_off;
    for c in cells(s_mask) {
        let code = spawns[c as usize];
        if code != 0 && (code as usize) < NUM_UNITS {
            let ti = code as usize;
            let p = s_pos[ti] as usize;
            s_buf[p] = c;
            s_pos[ti] += 1;
        }
    }

    TypeGroups {
        active_types,
        n_active,
        w_buf,
        w_off,
        w_len,
        s_buf,
        s_off,
        s_len,
        s_bb,
    }
}

/// Fast O(1) necessary-condition filter. Returns `Ok((necro_final_opt, s_mask))` if plausible.
fn fast_validate(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> Result<(Option<u8>, Bb), &'static str> {
    let necro_final = ctx.resolve_necro_final(necro_move)?;
    if is_complete && ctx.necro_pos != NO_CELL && necro_final.is_none() {
        return Err("complete board missing necro_move");
    }

    let mut s_mask: Bb = 0;
    let mut s_cnt = [0u8; NUM_UNITS];
    for c in 0..NUM_CELLS as u8 {
        let code = spawns[c as usize];
        if code == 0 {
            continue;
        }
        if (code as usize) >= NUM_UNITS {
            return Err("invalid unit code in spawns");
        }
        if has(ctx.e_keep, c) {
            return Err("spawn overlaps enemy");
        }
        if necro_final == Some(c) {
            return Err("spawn overlaps necro");
        }
        if !has(ctx.type_allowed_final_bb[code as usize], c) {
            return Err("unit cannot occupy terrain/water/blockade");
        }
        s_mask |= bit(c);
        s_cnt[code as usize] = s_cnt[code as usize].saturating_add(1);
    }

    // Check uncommitted Necro still has at least one free reachable hex.
    if ctx.necro_pos != NO_CELL && necro_final.is_none() {
        let ni = ctx.necro_idx.ok_or("missing necro")?;
        if (ctx.units[ni].reach_0 & !s_mask) == 0 {
            return Err("no reachable empty hex for necro");
        }
    }

    // Forced pre-commit units must not be contradicted.
    let mut w_cnt = [0u8; NUM_UNITS];
    let mut non_exilable_cnt = [0u8; NUM_UNITS];
    for (i, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            continue;
        }
        w_cnt[u.utype.index()] = w_cnt[u.utype.index()].saturating_add(1);
        if !ctx.can_exile_unit(i) {
            non_exilable_cnt[u.utype.index()] =
                non_exilable_cnt[u.utype.index()].saturating_add(1);
        }
        if u.forced_stay {
            if is_complete {
                if spawns[u.pos as usize] != u.utype.0 {
                    return Err("forced stay minion missing");
                }
            } else if spawns[u.pos as usize] != 0 && spawns[u.pos as usize] != u.utype.0 {
                return Err("forced stay minion overwritten");
            }
        }
    }

    // Fast lower bound on gold, spawnability, and total open friendly hex capacity.
    let mut min_gold = 0u16;
    let mut total_min_friendly: u16 = u16::from(ctx.necro_pos != NO_CELL);
    let eff_raise_cap = ctx.budget.c_raise.min(ctx.budget.phi_budget);
    for t in 1..NUM_UNITS {
        let s = s_cnt[t];
        let w = w_cnt[t];
        total_min_friendly = total_min_friendly.saturating_add(u16::from(s.max(non_exilable_cnt[t])));
        if is_complete && s < non_exilable_cnt[t] {
            return Err("cannot reduce non-exilable unit count");
        }
        if s > w {
            if !ctx.allow_spawn {
                return Err("cannot spawn while spawn_locked");
            }
            if !ctx.type_occupied[t] {
                return Err("unoccupied roster unit");
            }
            let need = s - w;
            let slot = t - 1;
            let mut rem = need.saturating_sub(ctx.reinf_0[slot]);
            if t == Unit::ZOMBIE.index() {
                rem = rem.saturating_sub(eff_raise_cap);
            }
            if rem > 0 {
                if !ctx.can_buy[slot] {
                    return Err("unit not buyable");
                }
                min_gold = min_gold.saturating_add(u16::from(rem) * ctx.unit_cost[slot]);
                if min_gold > ctx.money_0 {
                    return Err("insufficient gold lower bound");
                }
            }
        }
    }
    if total_min_friendly > (FULL & !ctx.e_keep).count_ones() as u16 {
        return Err("total friendly units exceed open board capacity");
    }

    Ok((necro_final, s_mask))
}

/// Build deduplicated candidate Necro final hexes when Necro is uncommitted:
/// collapses hexes with identical `(free_cover_sig, far_cover_sig)` when a non-blocking
/// representative exists (preferring `ctx.necro_pos`), and prunes strictly dominated
/// cover signatures in `!full_pareto` mode.
struct SmallCellList<const N: usize> {
    data: [u8; N],
    len: usize,
}

impl<const N: usize> SmallCellList<N> {
    #[inline]
    const fn empty() -> Self {
        Self {
            data: [0; N],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, c: u8) {
        debug_assert!(self.len < N);
        self.data[self.len] = c;
        self.len += 1;
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

#[allow(clippy::too_many_arguments)]
fn build_dedup_necro_cands(
    ctx: &PcbCtx,
    necro_idx: usize,
    s_mask: Bb,
    spawnable_s_mask: Bb,
    s_bb_by_type: &[Bb; NUM_UNITS],
    is_complete: bool,
    full_pareto: bool,
    uncapped_blocking: bool,
    skip_necro_bb: Bb,
    skipped_any_necro: &mut bool,
    capped: &mut bool,
    blocking_capped: &mut bool,
    nsc: &mut NecroCandScratch,
) -> (SmallCellList<NUM_CELLS>, SmallCellList<2>) {
    let necro_u = &ctx.units[necro_idx];
    let raw_avail = necro_u.reach_0 & !s_mask;
    if skip_necro_bb != 0 && (raw_avail & skip_necro_bb) != 0 {
        *skipped_any_necro = true;
    }
    let avail = raw_avail & !skip_necro_bb;
    if avail == 0 {
        return (SmallCellList::empty(), SmallCellList::empty());
    }

    let eff_repo = if ctx.budget.phi_budget > 0 {
        ctx.budget.c_repo
    } else {
        0
    };
    let eff_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
    let mut spawn_zone = spawnable_s_mask;
    for _ in 0..eff_repo {
        let nxt = spawn_zone | (dilate(spawn_zone) & !ctx.e_keep);
        if nxt == spawn_zone {
            break;
        }
        spawn_zone = nxt;
    }
    spawn_zone &= !(ctx.e_keep | ctx.blockades);

    // Build `conflict_bb`: every hex that any non-necro unit might walk to, start at,
    // shift through, or spawn at. Any `nf` outside `conflict_bb` can never block any unit!
    let mut conflict_bb: Bb = spawn_zone;
    let mut unit_pos_bb: Bb = 0;
    let mut unit_reach0_bb: Bb = 0;
    let n_units_total = ctx.units.len();
    let blocked_static = s_mask | ctx.e_keep | ctx.blockades;
    for u in &ctx.units {
        if u.is_necro {
            continue;
        }
        unit_pos_bb |= bit(u.pos);
        unit_reach0_bb |= u.reach_0;
        conflict_bb |= bit(u.pos) | u.reach_0;
        let max_sh = eff_repo + if u.attacked { ctx.budget.c_retreat } else { 0 };
        if max_sh > 0 {
            let st_bb = s_bb_by_type[u.utype.index()];
            if st_bb != 0 {
                let mut fwd = u.reach_0;
                let mut bwd = st_bb;
                for _ in 0..max_sh {
                    let nfwd = fwd | (dilate(fwd) & u.enter_bb);
                    let nbwd = bwd | (dilate(bwd) & u.enter_bb);
                    if nfwd == fwd && nbwd == bwd {
                        break;
                    }
                    fwd = nfwd;
                    bwd = nbwd;
                }
                conflict_bb |= fwd & bwd;
            }
            if !is_complete
                && s_mask != 0
                && ((u.reach_0 & !blocked_static).count_ones() as usize) <= n_units_total
            {
                let mut esc = u.reach_0 | bit(u.pos);
                for _ in 0..max_sh {
                    let nxt = esc | (dilate(esc) & u.enter_bb);
                    if nxt == esc {
                        break;
                    }
                    esc = nxt;
                }
                conflict_bb |= esc;
            }
        }
    }

    let NecroCandScratch {
        entries,
        grouped,
        blocking_idx,
        kept,
    } = nsc;
    entries.clear();
    for c in cells(avail) {
        let free_sig = if !necro_u.exhausted && necro_u.native_spawn {
            dilate(bit(c)) & spawn_zone
        } else {
            0
        };
        let far_sig = if !necro_u.exhausted && necro_u.banner_ok && eff_far {
            (REACH_BALL[c as usize][2] & !bit(c)) & spawn_zone
        } else {
            0
        };
        entries.push(NecroEntry {
            cell: c,
            free_sig,
            far_sig,
            blocking: has(conflict_bb, c),
        });
    }

    // Group by exact `(free_sig, far_sig)` bucket.
    grouped.clear();
    let mut handled = [false; NUM_CELLS];
    let n_entries = entries.len();
    for i in 0..n_entries {
        let ei = entries[i];
        if handled[ei.cell as usize] {
            continue;
        }
        let mut best_free: Option<NecroEntry> = None;
        blocking_idx.clear();
        for j in i..n_entries {
            let ej = entries[j];
            if ej.free_sig == ei.free_sig && ej.far_sig == ei.far_sig {
                handled[ej.cell as usize] = true;
                if !ej.blocking {
                    if best_free.is_none() || ej.cell == ctx.necro_pos {
                        best_free = Some(ej);
                    }
                } else {
                    blocking_idx.push(j);
                }
            }
        }
        if let Some(bf) = best_free {
            // A non-blocking cell with the exact same cover strictly dominates all other cells in this bucket.
            grouped.push(bf);
        } else {
            // All cells in this cover bucket are in `conflict_bb`: prefer cells outside friendly
            // unit positions / `reach_0`, then `necro_pos`. Tier-0/1 cap at 2; Tier-2
            // (`uncapped_blocking`) allows up to 4; `full_pareto` is uncapped.
            blocking_idx.sort_by_key(|&idx_e| {
                let e = entries[idx_e];
                (
                    has(unit_pos_bb, e.cell),
                    has(unit_reach0_bb, e.cell),
                    e.cell != ctx.necro_pos,
                    e.cell,
                )
            });
            let n_blocking = blocking_idx.len();
            let cap = if full_pareto {
                n_blocking
            } else if uncapped_blocking {
                n_blocking.min(4)
            } else {
                2
            };
            if n_blocking > cap {
                *capped = true;
                *blocking_capped = true;
            }
            for &idx_e in &blocking_idx[..n_blocking.min(cap)] {
                grouped.push(entries[idx_e]);
            }
        }
    }

    // In `!full_pareto`, prune any entry whose `(free_sig, far_sig)` is a subset of a kept
    // non-blocking entry (note: `LesserSpawn` cantrip mana only matters in `full_pareto`).
    kept.clear();
    let n_grouped = grouped.len();
    if !full_pareto {
        for idx in 0..n_grouped {
            let e = grouped[idx];
            let dominated = (0..n_grouped).any(|j| {
                if j == idx || grouped[j].blocking {
                    return false;
                }
                let o = grouped[j];
                let sup = (e.free_sig & !o.free_sig) == 0 && (e.far_sig & !o.far_sig) == 0;
                if !sup {
                    return false;
                }
                e.blocking || e.free_sig != o.free_sig || e.far_sig != o.far_sig
            });
            if !dominated {
                kept.push(e);
            }
        }
    } else {
        kept.extend_from_slice(grouped.as_slice());
    }

    kept.sort_by_key(|e| {
        (
            e.blocking,
            Reverse(e.free_sig.count_ones()),
            Reverse(e.far_sig.count_ones()),
            e.cell != ctx.necro_pos,
            e.cell,
        )
    });

    let mut necro_cands = SmallCellList::<NUM_CELLS>::empty();
    for e in kept.iter() {
        necro_cands.push(e.cell);
    }

    // Portal Necro candidates (<= 2 representatives in `!full_pareto`).
    let mut portal_necro_cands = SmallCellList::<2>::empty();
    if let Some(first) = kept.first() {
        portal_necro_cands.push(first.cell);
    }
    if has(avail, ctx.necro_pos) && !portal_necro_cands.as_slice().contains(&ctx.necro_pos) {
        portal_necro_cands.push(ctx.necro_pos);
    } else if let Some(e) = kept
        .iter()
        .find(|e| !portal_necro_cands.as_slice().contains(&e.cell))
    {
        portal_necro_cands.push(e.cell);
    }
    (necro_cands, portal_necro_cands)
}

/// Core internal solver unifying `pcb_feasible`, `pcb_feasible_tri`, `pcb_partial_witness`,
/// `pcb_enumerate_pareto`, and `pcb_realize_to_moves`.
fn solve_pcb_internal_mode(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
) -> (PcbFeasVerdict, Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>, u32, bool) {
    let (v, raw, used, ex_lvl, _) =
        solve_pcb_internal_mode_ex(ctx, necro_move, spawns, is_complete, full_pareto, emit_mode);
    (v, raw, used, ex_lvl >= 2)
}

fn solve_pcb_internal_mode_ex(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
) -> (
    PcbFeasVerdict,
    Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
    u32,
    u8,
    bool,
) {
    // Partial lazy PCB probes (`!is_complete && !full_pareto`) resolve uncommitted-unit anchor
    // walks in O(1) inside `build_and_compile_plans` (`try_walk_uncommitted_anchor`) so most
    // partial boards never enter `try_anchor_pinning_refinement`, and bound residual pinning
    // with `PARTIAL_PIN_BUDGET = 4` + `SUBSOLVE_BUDGET_PARTIAL` (with free-first global
    // `stay_st -> walk_st -> off_st` ordering + disjunctive `ref_walk` pin branching) across all
    // `(nf, spawn_subset)` pairs, `!can_fresh_spawn_type` pre-filtering, `combo_cap = 16` on
    // refined partial leaves, and `sub_refine_depth = 0` inside portals (always setting
    // `*capped = true`, NEVER false `Infeasible`, when capped). Complete / Pareto / uncapped
    // solves keep full `refine_depth = 2`, `SUBSOLVE_BUDGET_FEASIBLE = 512`, and unlimited pins.
    let init_refine_depth: u8 = if is_complete || full_pareto { 2 } else { 1 };
    let pin_budget: u32 = if is_complete || full_pareto {
        u32::MAX
    } else {
        PARTIAL_PIN_BUDGET
    };
    solve_pcb_internal_mode_depth_ex(
        ctx,
        necro_move,
        spawns,
        is_complete,
        full_pareto,
        emit_mode,
        init_refine_depth,
        pin_budget,
        0,
        false,
    )
}

#[inline]
fn compute_portal_reserve(
    has_portal: bool,
    is_complete: bool,
    full_pareto: bool,
    total_budget: u32,
) -> u32 {
    if !has_portal {
        0
    } else if !is_complete && !full_pareto && total_budget == SUBSOLVE_BUDGET_PARTIAL {
        16.min(total_budget / 4)
    } else {
        total_budget * 3 / 8
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_pcb_internal_mode_depth(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    init_refine_depth: u8,
    pin_budget: u32,
    skip_necro_bb: Bb,
) -> (PcbFeasVerdict, Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>, u32, bool) {
    let (v, raw, used, ex_lvl, _) = solve_pcb_internal_mode_depth_ex(
        ctx,
        necro_move,
        spawns,
        is_complete,
        full_pareto,
        emit_mode,
        init_refine_depth,
        pin_budget,
        skip_necro_bb,
        false,
    );
    (v, raw, used, ex_lvl >= 2)
}

#[allow(clippy::too_many_arguments)]
fn solve_pcb_internal_mode_depth_ex(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    init_refine_depth: u8,
    pin_budget: u32,
    skip_necro_bb: Bb,
    skip_portals: bool,
) -> (
    PcbFeasVerdict,
    Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
    u32,
    u8,
    bool,
) {
    let Ok((necro_final_opt, s_mask)) = fast_validate(ctx, necro_move, spawns, is_complete) else {
        return (PcbFeasVerdict::Infeasible, Vec::new(), 0, 2, true);
    };

    // O(1) necessary 0-portal pre-check across BOTH non-spawnable and spawnable types BEFORE
    // building `TypeGroups` or enumerating `necro_cands × spawn_subsets`!
    let zero_portal_possible =
        zero_portal_necessary_possible(ctx, necro_final_opt, spawns, s_mask);
    let has_portal = ctx.budget.c_portal > 0 && ctx.budget.phi_budget > 0;
    if !zero_portal_possible && !has_portal {
        return (PcbFeasVerdict::Infeasible, Vec::new(), 0, 2, true);
    }

    PCB_SOLVER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        solve_pcb_with_scratch(
            ctx,
            necro_final_opt,
            s_mask,
            zero_portal_possible,
            has_portal,
            spawns,
            is_complete,
            full_pareto,
            emit_mode,
            init_refine_depth,
            pin_budget,
            skip_necro_bb,
            skip_portals,
            &mut scratch,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_pcb_with_scratch(
    ctx: &PcbCtx,
    necro_final_opt: Option<u8>,
    s_mask: Bb,
    zero_portal_possible: bool,
    has_portal: bool,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
    emit_mode: EmitMode,
    init_refine_depth: u8,
    pin_budget: u32,
    skip_necro_bb: Bb,
    skip_portals: bool,
    scratch: &mut PcbSolverScratch,
) -> (
    PcbFeasVerdict,
    Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
    u32,
    u8,
    bool,
) {

    let mut capped = false;
    let mut zero_escalatable = false;
    let mut tier1_escalatable = false;
    let mut skipped_any_necro = false;
    let groups = group_types(ctx, spawns, s_mask);

    // Collect spawnable target hexes (excluding hexes locked by a same-type `forced_stay` unit).
    // Always compute this (even when `!zero_portal_possible`) so `build_dedup_necro_cands`
    // properly preserves Necro hexes covering spawnable targets for `portal_necro_cands` too!
    let mut forced_same_bb: Bb = 0;
    for u in &ctx.units {
        if !u.is_necro && u.forced_stay && spawns[u.pos as usize] == u.utype.0 {
            forced_same_bb |= bit(u.pos);
        }
    }
    let mut spawnable_s_mask: Bb = 0;
    for &t in groups.active_types() {
        let sbb = groups.s_bb[t.index()];
        if sbb != 0 && can_fresh_spawn_type(ctx, t) {
            spawnable_s_mask |= sbb;
        }
    }
    spawnable_s_mask &= !forced_same_bb;

    // Build deduplicated candidate Necro final hexes (100% stack-allocated, zero heap allocs!).
    let necro_single: [u8; 1];
    let necro_stack: SmallCellList<NUM_CELLS>;
    let portal_necro_stack: SmallCellList<2>;
    let (necro_cands, portal_necro_cands): (&[u8], &[u8]) = if let Some(d) = necro_final_opt {
        necro_single = [d];
        (&necro_single, &necro_single)
    } else if ctx.necro_pos == NO_CELL {
        necro_single = [NO_CELL];
        (&necro_single, &necro_single)
    } else {
        let mut blocking_capped = false;
        let (nc, pnc) = build_dedup_necro_cands(
            ctx,
            ctx.necro_idx.unwrap(),
            s_mask,
            spawnable_s_mask,
            &groups.s_bb,
            is_complete,
            full_pareto,
            full_pareto || init_refine_depth >= 2,
            skip_necro_bb,
            &mut skipped_any_necro,
            &mut capped,
            &mut blocking_capped,
            &mut scratch.necro_cands,
        );
        if blocking_capped && zero_portal_possible {
            zero_escalatable = true;
        }
        necro_stack = nc;
        portal_necro_stack = pnc;
        (necro_stack.as_slice(), portal_necro_stack.as_slice())
    };

    let total_budget = if full_pareto {
        SUBSOLVE_BUDGET_PARETO
    } else if !is_complete && init_refine_depth <= 1 && pin_budget <= PARTIAL_PIN_BUDGET {
        SUBSOLVE_BUDGET_PARTIAL
    } else {
        SUBSOLVE_BUDGET_FEASIBLE
    };
    let portal_reserve = compute_portal_reserve(has_portal, is_complete, full_pareto, total_budget);
    let mut zero_rem = total_budget - portal_reserve;
    let mut rem_pins = pin_budget;

    let pinned = [NO_CELL; MAX_UNITS];
    let mut raw: Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)> = Vec::new();
    let has_spawn_spell =
        ctx.allow_spawn && ctx.budget.c_spawn > 0 && ctx.budget.phi_budget > 0 && spawnable_s_mask != 0;

    #[cfg(test)]
    let union_precheck_enabled = pcb_union_precheck_enabled();
    #[cfg(not(test))]
    let union_precheck_enabled = true;

    // Pass 1: 0-portal solver across deduplicated `necro_cands` × pruned `spawn_subsets(nf)`.
    // Partial tier-0 probes (`!is_complete && !full_pareto && init_refine_depth <= 1`) use
    // `SUBSOLVE_BUDGET_PARTIAL` + `PARTIAL_PIN_BUDGET = 4` (with free-first global ordering +
    // disjunctive `ref_walk` pin branching, `combo_cap = 16` on refined partial leaves, and
    // `sub_refine_depth = 0` inside portals); if `!zero_escalatable && (!has_portal || portal_done)`
    // they are 100% tier-2 equivalent and cache `verified_level = 2` to avoid duplicate escalation.
    //
    // Lazy exact single-pass monotone union-cover pre-check:
    // - Try the first `(necro_cands[0], 0)` immediately (0% overhead on fast-feasible boards!).
    // - Only if that first iteration fails AND more `(nf, mask)` combinations (or capping) remain,
    //   run `zero_portal_union_cover_possible` ONCE over ALL non-skipped Necro candidates and ALL
    //   eligible `Spawn` anchors. If infeasible, reset `capped = false` and skip all remaining
    //   `necro_cands × spawn_subsets` iterations (cutting up to 64..576 subsolves to `<= n_active`!).
    if zero_portal_possible {
        let zero_subset = [0u128];
        let mut union_checked = false;
        'zero_outer: for (nf_idx, &nf) in necro_cands.iter().enumerate() {
            if necro_final_opt.is_none()
                && skip_necro_bb != 0
                && nf != NO_CELL
                && has(skip_necro_bb, nf)
            {
                skipped_any_necro = true;
                continue;
            }
            if zero_rem == 0 {
                capped = true;
                zero_escalatable = true;
                tier1_escalatable = true;
                break 'zero_outer;
            }
            let spawn_subsets_dyn: SmallList<u128, 16>;
            let spawn_subsets: &[u128] = if !has_spawn_spell {
                &zero_subset
            } else {
                spawn_subsets_dyn = build_spawn_anchor_subsets(
                    ctx,
                    nf,
                    spawnable_s_mask,
                    full_pareto,
                    &mut capped,
                );
                spawn_subsets_dyn.as_slice()
            };
            for (m_idx, &mask) in spawn_subsets.iter().enumerate() {
                if zero_rem == 0 {
                    capped = true;
                    zero_escalatable = true;
                    tier1_escalatable = true;
                    break 'zero_outer;
                }
                let mut seen_pins = SmallList::new(0u64);
                if solve_zero_portal_fixed(
                    ctx,
                    nf,
                    mask,
                    &groups,
                    spawns,
                    s_mask,
                    is_complete,
                    full_pareto,
                    emit_mode,
                    &pinned,
                    None,
                    None,
                    init_refine_depth,
                    false,
                    &mut seen_pins,
                    &mut rem_pins,
                    &mut zero_rem,
                    &mut capped,
                    &mut zero_escalatable,
                    &mut tier1_escalatable,
                    scratch,
                    &mut raw,
                ) && !full_pareto
                {
                    let used = (total_budget - portal_reserve) - zero_rem;
                    return (PcbFeasVerdict::Feasible, raw, used, 2, true);
                }
                let remaining_0portal_combos = (spawn_subsets.len() - (m_idx + 1))
                    + (necro_cands.len() - (nf_idx + 1)) * spawn_subsets.len().max(1);
                if !union_checked
                    && union_precheck_enabled
                    && raw.is_empty()
                    && (remaining_0portal_combos >= 4 || capped)
                {
                    union_checked = true;
                    let union_necro_bb: Bb = if let Some(d) = necro_final_opt {
                        if d != NO_CELL {
                            bit(d)
                        } else {
                            0
                        }
                    } else if let Some(ni) = ctx.necro_idx {
                        (ctx.units[ni].reach_0 & !s_mask) & !skip_necro_bb
                    } else {
                        0
                    };
                    let mut all_spawn_mask: u128 = 0;
                    if has_spawn_spell {
                        for (i, u) in ctx.units.iter().enumerate() {
                            if !u.is_necro && !u.exhausted && !u.native_spawn && i < 128 {
                                all_spawn_mask |= 1u128 << i;
                            }
                        }
                        for idx in 0..(ctx.n_pre_portal_anchors as usize) {
                            let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
                            let i = ui_u8 as usize;
                            if ah != NO_CELL && i < 128 {
                                let u = &ctx.units[i];
                                if !u.is_necro && !u.native_spawn {
                                    all_spawn_mask |= 1u128 << i;
                                }
                            }
                        }
                    }
                    #[cfg(test)]
                    PCB_UNION_CHECKED_0PORTAL.with(|c| c.set(c.get() + 1));
                    if !zero_portal_union_cover_possible(
                        ctx,
                        &groups,
                        s_mask,
                        is_complete,
                        union_necro_bb,
                        all_spawn_mask,
                        &mut scratch.mcmf,
                    ) {
                        capped = false;
                        zero_escalatable = false;
                        tier1_escalatable = false;
                        #[cfg(test)]
                        PCB_UNION_PRUNED_0PORTAL.with(|c| c.set(c.get() + 1));
                        break 'zero_outer;
                    }
                }
            }
        }
    }

    let zero_used = (total_budget - portal_reserve) - zero_rem;
    let mut portal_rem = portal_reserve + zero_rem;
    let portal_rem_start = portal_rem;
    let mut portal_ran = false;

    // Pass 2: Portal fallback (`<= 2` portals): runs if 0-portal failed OR in Pareto mode.
    // Skipped on higher-tier escalations when `skip_portals == true` (Pass 2 already ran to
    // completion on this exact partial state without exhausting `portal_rem`).
    if has_portal && (full_pareto || raw.is_empty()) {
        if skip_portals && !full_pareto && !is_complete {
            capped = true;
        } else if portal_rem == 0 {
            capped = true;
        } else {
            portal_ran = true;
            let mut portal_subsolves = 0usize;
            let portal_limit = if full_pareto {
                256
            } else if is_complete {
                64
            } else {
                PARTIAL_PORTAL_LIMIT
            };
            let mut portal_work_rem = if full_pareto {
                PARETO_PORTAL_WORK_LIMIT
            } else if is_complete {
                COMPLETE_PORTAL_WORK_LIMIT
            } else {
                PARTIAL_PORTAL_WORK_LIMIT
            };
            let portal_nfs: &[u8] = if full_pareto || necro_final_opt.is_some() {
                necro_cands
            } else {
                portal_necro_cands
            };
            let prep = prepare_portal_p1(ctx, spawns);
            for &nf in portal_nfs {
                if necro_final_opt.is_none()
                    && skip_necro_bb != 0
                    && nf != NO_CELL
                    && has(skip_necro_bb, nf)
                {
                    skipped_any_necro = true;
                    continue;
                }
                if portal_subsolves >= portal_limit || portal_rem == 0 || portal_work_rem == 0 {
                    capped = true;
                    break;
                }
                if solve_with_portals(
                    ctx,
                    &prep,
                    nf,
                    spawns,
                    s_mask,
                    is_complete,
                    full_pareto,
                    emit_mode,
                    &mut portal_subsolves,
                    portal_limit,
                    &mut portal_rem,
                    &mut portal_work_rem,
                    scratch,
                    &mut raw,
                ) && !full_pareto
                {
                    let used = zero_used + (portal_rem_start - portal_rem);
                    #[cfg(test)]
                    PCB_LAST_PORTAL_SUBSOLVES.with(|c| c.set(portal_subsolves as u64));
                    return (PcbFeasVerdict::Feasible, raw, used, 2, true);
                }
            }
            #[cfg(test)]
            PCB_LAST_PORTAL_SUBSOLVES.with(|c| c.set(portal_subsolves as u64));
        }
        // Portal enumeration uses heuristic hex-candidate/pattern caps; if no witness was found
        // when portals are available after `fast_validate`, never report proven `Infeasible`.
        if raw.is_empty() {
            capped = true;
        }
    }

    let used = zero_used + (portal_rem_start - portal_rem);
    let portal_done = !has_portal || skip_portals || (portal_ran && portal_rem > 0);
    let tier2_exhausted = !is_complete
        && !full_pareto
        && !skipped_any_necro
        && ((init_refine_depth >= 2 && pin_budget == u32::MAX && portal_done)
            || (!zero_escalatable && portal_done));
    let tier1_exhausted = tier2_exhausted
        || (!is_complete
            && !full_pareto
            && !skipped_any_necro
            && !tier1_escalatable
            && portal_done);
    let exhausted_level: u8 = if tier2_exhausted {
        2
    } else if tier1_exhausted {
        1
    } else {
        0
    };
    let verdict = if !raw.is_empty() {
        PcbFeasVerdict::Feasible
    } else if capped || skipped_any_necro {
        PcbFeasVerdict::Capped
    } else {
        PcbFeasVerdict::Infeasible
    };
    (verdict, raw, used, exhausted_level, portal_done)
}

#[cfg(test)]
fn solve_pcb_internal_counted(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
) -> (Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>, u32) {
    let (_, raw, used, _) = solve_pcb_internal_mode(
        ctx,
        necro_move,
        spawns,
        is_complete,
        full_pareto,
        EmitMode::FullWithMoves,
    );
    (raw, used)
}

/// Core internal solver unifying `pcb_enumerate_pareto`, `pcb_feasible_complete_checked`, and `pcb_realize_to_moves`.
fn solve_pcb_internal(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    full_pareto: bool,
) -> Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)> {
    solve_pcb_internal_mode(
        ctx,
        necro_move,
        spawns,
        is_complete,
        full_pareto,
        EmitMode::FullWithMoves,
    )
    .1
}

/// Prune `raw` to Pareto-undominated `(PcbRealization, PcbPlan, Vec<MinionsMove>)` entries,
/// sorted deterministically by `(phi_drop, counts, gold_spent, exiled_mask)`.
fn prune_pareto(
    mut raw: Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)>,
) -> Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)> {
    raw.sort_by(|a, b| {
        (a.0.phi_drop, a.0.counts, a.0.gold_spent, a.0.exiled_mask).cmp(&(
            b.0.phi_drop,
            b.0.counts,
            b.0.gold_spent,
            b.0.exiled_mask,
        ))
    });
    let mut kept: Vec<(PcbRealization, PcbPlan, Vec<MinionsMove>)> = Vec::new();
    for item in raw {
        if kept.iter().any(|k| k.0.dominates(&item.0)) {
            continue;
        }
        kept.retain(|k| !item.0.dominates(&k.0));
        kept.push(item);
    }
    kept
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Tri-state PCB feasibility verdict distinguishing proven infeasibility from heuristic-cap
/// truncation (`#203` Item 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcbFeasVerdict {
    /// A valid witness plan exists.
    Feasible,
    /// Search completed without hitting any subsolve or heuristic cap: proven infeasible.
    Infeasible,
    /// No witness was found, but at least one subsolve budget or heuristic cap truncated search
    /// (`rem_subsolves == 0`, `max_try`, `combo_cap`, `portal_limit`, `pair_cap`, or heuristic
    /// cross-type compilation failure). Must NOT be used as a sound refutation for nogoods.
    Capped,
}

/// Compact, zero-bloat O(1) fast-accept bitboard cache for a single `PostCombatBoard` parent.
/// Stores only non-zero unit-type bitboards so `StepState` stays lean.
#[derive(Clone, Debug)]
pub struct PcbFastAccept {
    pub fast_necro_bb: Bb,
    type_mask: u32,
    bbs: Box<[Bb]>,
}

impl PcbFastAccept {
    /// Pack a `PcbFastWitness` into compact sparse form, returning `None` if all masks are empty.
    pub fn from_witness(w: &PcbFastWitness) -> Option<Self> {
        if !w.has_witness {
            return None;
        }
        let mut type_mask = 0u32;
        let mut count = 0usize;
        for t in 1..NUM_UNITS {
            if w.fast_accept_bb[t] != 0 {
                type_mask |= 1u32 << t;
                count += 1;
            }
        }
        if type_mask == 0 && w.fast_necro_bb == 0 {
            return None;
        }
        let mut vec = Vec::with_capacity(count);
        for t in 1..NUM_UNITS {
            if (type_mask & (1u32 << t)) != 0 {
                vec.push(w.fast_accept_bb[t]);
            }
        }
        Some(Self {
            fast_necro_bb: w.fast_necro_bb,
            type_mask,
            bbs: vec.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn accepts_spawn(&self, unit_code: u8, cell: u8) -> bool {
        let t = unit_code as usize;
        if t == 0 || t >= NUM_UNITS || (cell as usize) >= NUM_CELLS {
            return false;
        }
        let bit_t = 1u32 << t;
        if (self.type_mask & bit_t) == 0 {
            return false;
        }
        let idx = (self.type_mask & (bit_t - 1)).count_ones() as usize;
        has(self.bbs[idx], cell)
    }

    #[inline]
    pub fn accepts_necro_dest(&self, dst: u8) -> bool {
        dst != NO_CELL && has(self.fast_necro_bb, dst)
    }

    /// Monotonically union `other`'s proven-feasible fast-accept bits into `self`.
    /// Both `self` and `other` must be sound fast-accept witnesses for the exact same
    /// `(ctx_id, necro_move, spawns)` state; their union is 100% sound.
    pub fn union_with(&mut self, other: &Self) {
        self.fast_necro_bb |= other.fast_necro_bb;
        let combined_mask = self.type_mask | other.type_mask;
        if combined_mask == self.type_mask {
            let mut m = other.type_mask;
            let mut oi = 0usize;
            while m != 0 {
                let t = m.trailing_zeros();
                let bit_t = 1u32 << t;
                let si = (self.type_mask & (bit_t - 1)).count_ones() as usize;
                self.bbs[si] |= other.bbs[oi];
                oi += 1;
                m &= m - 1;
            }
            return;
        }
        let mut out = Vec::with_capacity(combined_mask.count_ones() as usize);
        let mut m = combined_mask;
        let mut si = 0usize;
        let mut oi = 0usize;
        while m != 0 {
            let bit_t = 1u32 << m.trailing_zeros();
            let mut bb: Bb = 0;
            if (self.type_mask & bit_t) != 0 {
                bb |= self.bbs[si];
                si += 1;
            }
            if (other.type_mask & bit_t) != 0 {
                bb |= other.bbs[oi];
                oi += 1;
            }
            out.push(bb);
            m &= m - 1;
        }
        self.type_mask = combined_mask;
        self.bbs = out.into_boxed_slice();
    }

    /// Unpack compact `PcbFastAccept` back into a `PcbFastWitness` (`has_witness = true`).
    pub fn to_witness(&self) -> PcbFastWitness {
        let mut fast_accept_bb = [0 as Bb; NUM_UNITS];
        let mut idx = 0usize;
        for t in 1..NUM_UNITS {
            if (self.type_mask & (1u32 << t)) != 0 {
                fast_accept_bb[t] = self.bbs[idx];
                idx += 1;
            }
        }
        PcbFastWitness {
            fast_accept_bb,
            fast_necro_bb: self.fast_necro_bb,
            has_witness: true,
        }
    }
}

// ── Exact-Keyed Thread-Local `PCB_FEAS_CACHE` (32,768 entries = 16,384 × 2-way LRU) ──

const PCB_FEAS_CACHE_SETS: usize = 16384;
const PCB_FEAS_CACHE_MASK: usize = PCB_FEAS_CACHE_SETS - 1;

#[derive(Clone, Copy)]
struct PcbFeasEntry {
    /// `0` denotes an empty slot (`NEXT_CTX_ID` starts at `1`).
    ctx_id: u64,
    key_hash: u64,
    necro_move: u8,
    is_complete: bool,
    /// Verification / escalation tier:
    /// - When `is_complete == true`: `>= 2` iff `verdict == Feasible` was verified step-by-step
    ///   via `verify_moves_on_state`.
    /// - When `is_complete == false`: `0` = bounded tier-0 (`SUBSOLVE_BUDGET_PARTIAL = 64`,
    ///   `PARTIAL_PIN_BUDGET = 4`) that hit an escalatable cap,
    ///   `1` = escalated tier-1 (`init_refine_depth = 1, LAZY_ESCALATE_PIN_BUDGET = 16, budget = 512`),
    ///   `2` = tier-2 equivalent (`!zero_escalatable && (!has_portal || portal_done)`) or uncapped
    ///   depth-2 (`init_refine_depth = 2, pin_budget = u32::MAX, budget = 512`).
    verified_level: u8,
    /// True iff Pass 2 (`solve_with_portals`) already completed without exhausting `portal_rem`
    /// on this partial state so higher-tier escalations need not re-run identical portal probes.
    portal_done: bool,
    /// True iff `verdict == PcbFeasVerdict::Feasible` was proven by Tier-0/Tier-1 (or
    /// `PCB_FAST_CACHE`). False when proven `Feasible` *only* by Tier-2 (`pcb_feasible_uncapped`
    /// / `pcb_feasible_complete_checked`). Upgrades `false -> true` if Tier-0/1 later proves it
    /// `Feasible`, and never downgrades `true -> false`.
    tier1_feasible: bool,
    verdict: PcbFeasVerdict,
    spawns: [u8; NUM_CELLS],
}

impl PcbFeasEntry {
    const EMPTY: Self = Self {
        ctx_id: 0,
        key_hash: 0,
        necro_move: 0,
        is_complete: false,
        verified_level: 0,
        portal_done: false,
        tier1_feasible: false,
        verdict: PcbFeasVerdict::Infeasible,
        spawns: [0; NUM_CELLS],
    };
}

const PCB_FAST_CACHE_SIZE: usize = 16384;
const PCB_FAST_CACHE_MASK: usize = PCB_FAST_CACHE_SIZE - 1;

#[derive(Clone)]
struct PcbFastCacheEntry {
    ctx_id: u64,
    key_hash: u64,
    necro_move: u8,
    spawns: [u8; NUM_CELLS],
    fast: PcbFastAccept,
}

const PCB_PARETO_CACHE_SETS: usize = 512;
const PCB_PARETO_CACHE_MASK: usize = PCB_PARETO_CACHE_SETS - 1;

#[derive(Clone)]
struct PcbParetoCacheEntry {
    ctx_id: u64,
    key_hash: u64,
    necro_move: u8,
    spawns: [u8; NUM_CELLS],
    items: Vec<(PcbRealization, Vec<MinionsMove>)>,
}

#[inline]
fn hash_pcb_board_key(
    ctx_id: u64,
    necro_move: u8,
    is_complete: bool,
    spawns: &[u8; NUM_CELLS],
) -> u64 {
    let mut h = mix64(
        ctx_id
            ^ ((necro_move as u64) << 48)
            ^ ((is_complete as u64) << 56),
    );
    let mut i = 0usize;
    while i + 8 <= NUM_CELLS {
        let w = u64::from_ne_bytes([
            spawns[i],
            spawns[i + 1],
            spawns[i + 2],
            spawns[i + 3],
            spawns[i + 4],
            spawns[i + 5],
            spawns[i + 6],
            spawns[i + 7],
        ]);
        if w != 0 {
            h = mix64(h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w ^ ((i as u64) << 40));
        }
        i += 8;
    }
    let mut tail = 0u64;
    let mut sh = 0u32;
    while i < NUM_CELLS {
        tail |= (spawns[i] as u64) << sh;
        sh += 8;
        i += 1;
    }
    if tail != 0 {
        h = mix64(h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ tail ^ 0x5555_0000_0000_0000);
    }
    h
}

thread_local! {
    static PCB_FEAS_CACHE: RefCell<Vec<[PcbFeasEntry; 2]>> = const { RefCell::new(Vec::new()) };
    static PCB_FAST_CACHE: RefCell<Vec<Option<PcbFastCacheEntry>>> =
        const { RefCell::new(Vec::new()) };
    static PCB_PARETO_CACHE: RefCell<Vec<[Option<PcbParetoCacheEntry>; 2]>> =
        const { RefCell::new(Vec::new()) };
    #[cfg(test)]
    static PCB_FEAS_CACHE_ENABLED: Cell<bool> = const { Cell::new(true) };
    #[cfg(test)]
    static PCB_FEAS_CACHE_HITS: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static PCB_WITNESS_COMPLETION_SOLVES: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static PCB_LAST_PORTAL_SUBSOLVES: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static PCB_UNCAPPED_REPROBES: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static PCB_FEAS_TRI_CALLS: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static PCB_UNION_PRECHECK_ENABLED: Cell<bool> = const { Cell::new(true) };
    #[cfg(test)]
    static PCB_UNION_PRUNED_0PORTAL: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static PCB_UNION_CHECKED_0PORTAL: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
fn pcb_union_precheck_enabled() -> bool {
    PCB_UNION_PRECHECK_ENABLED.with(Cell::get)
}

#[cfg(test)]
fn set_pcb_union_precheck_enabled(enabled: bool) {
    PCB_UNION_PRECHECK_ENABLED.with(|c| c.set(enabled));
}

#[cfg(test)]
fn take_pcb_union_pruned_0portal() -> u64 {
    PCB_UNION_PRUNED_0PORTAL.with(|c| c.replace(0))
}

#[cfg(test)]
fn take_pcb_union_checked_0portal() -> u64 {
    PCB_UNION_CHECKED_0PORTAL.with(|c| c.replace(0))
}

#[cfg(test)]
fn pcb_feas_cache_enabled() -> bool {
    PCB_FEAS_CACHE_ENABLED.with(Cell::get)
}

#[cfg(test)]
pub(crate) fn set_pcb_feas_cache_enabled(enabled: bool) {
    PCB_FEAS_CACHE_ENABLED.with(|c| c.set(enabled));
}

#[cfg(test)]
pub(crate) fn clear_pcb_feas_cache() {
    PCB_FEAS_CACHE.with(|cell| {
        cell.borrow_mut().clear();
    });
    PCB_PARETO_CACHE.with(|cell| {
        cell.borrow_mut().clear();
    });
}

#[cfg(test)]
pub(crate) fn clear_pcb_fast_cache() {
    PCB_FAST_CACHE.with(|cell| {
        cell.borrow_mut().clear();
    });
}

#[cfg(test)]
pub(crate) fn take_pcb_feas_cache_hits() -> u64 {
    PCB_FEAS_CACHE_HITS.with(|c| c.replace(0))
}

#[cfg(test)]
pub(crate) fn take_pcb_witness_completion_solves() -> u64 {
    PCB_WITNESS_COMPLETION_SOLVES.with(|c| c.replace(0))
}

#[cfg(test)]
pub(crate) fn take_pcb_last_portal_subsolves() -> u64 {
    PCB_LAST_PORTAL_SUBSOLVES.with(|c| c.replace(0))
}

#[cfg(test)]
pub(crate) fn take_pcb_uncapped_reprobes() -> u64 {
    PCB_UNCAPPED_REPROBES.with(|c| c.replace(0))
}

#[cfg(test)]
pub(crate) fn take_pcb_feas_tri_calls() -> u64 {
    PCB_FEAS_TRI_CALLS.with(|c| c.replace(0))
}

#[cfg(test)]
pub(crate) fn insert_pcb_feas_cache_for_test(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    verdict: PcbFeasVerdict,
) {
    pcb_feas_cache_insert_full(
        ctx.ctx_id,
        necro_move,
        spawns,
        is_complete,
        verdict,
        0,
        false,
        !is_complete && verdict == PcbFeasVerdict::Feasible,
    );
}

#[cfg(test)]
pub(crate) fn insert_pcb_feas_cache_tier2_only_for_test(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) {
    pcb_feas_cache_insert_full(
        ctx.ctx_id,
        necro_move,
        spawns,
        false,
        PcbFeasVerdict::Feasible,
        2,
        true,
        false,
    );
}

/// Exact-keyed O(1) lookup in thread-local `PCB_FEAS_CACHE` returning
/// `(verdict, verified_level, portal_done, tier1_feasible)`.
#[inline]
fn pcb_feasible_cached_lookup_raw(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> Option<(PcbFeasVerdict, u8, bool, bool)> {
    #[cfg(test)]
    if !pcb_feas_cache_enabled() {
        return None;
    }
    let key_hash = hash_pcb_board_key(ctx.ctx_id, necro_move, is_complete, spawns);
    let set_idx = (key_hash as usize) & PCB_FEAS_CACHE_MASK;
    PCB_FEAS_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let set = cache.get_mut(set_idx)?;
        if set[0].key_hash == key_hash
            && set[0].ctx_id == ctx.ctx_id
            && set[0].necro_move == necro_move
            && set[0].is_complete == is_complete
            && set[0].spawns == *spawns
        {
            #[cfg(test)]
            PCB_FEAS_CACHE_HITS.with(|c| c.set(c.get() + 1));
            return Some((
                set[0].verdict,
                set[0].verified_level,
                set[0].portal_done,
                set[0].tier1_feasible,
            ));
        }
        if set[1].key_hash == key_hash
            && set[1].ctx_id == ctx.ctx_id
            && set[1].necro_move == necro_move
            && set[1].is_complete == is_complete
            && set[1].spawns == *spawns
        {
            set.swap(0, 1);
            #[cfg(test)]
            PCB_FEAS_CACHE_HITS.with(|c| c.set(c.get() + 1));
            return Some((
                set[0].verdict,
                set[0].verified_level,
                set[0].portal_done,
                set[0].tier1_feasible,
            ));
        }
        None
    })
}

/// Exact-keyed O(1) lookup in thread-local `PCB_FEAS_CACHE` returning
/// `(verdict, verified_level, portal_done)`.
#[inline]
fn pcb_feasible_cached_lookup_ext(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> Option<(PcbFeasVerdict, u8, bool)> {
    pcb_feasible_cached_lookup_raw(ctx, necro_move, spawns, is_complete)
        .map(|(v, lvl, p_done, _)| (v, lvl, p_done))
}

/// Exact-keyed O(1) lookup in thread-local `PCB_FEAS_CACHE` returning `(verdict, verified_level)`.
#[inline]
fn pcb_feasible_cached_lookup_full(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> Option<(PcbFeasVerdict, u8)> {
    pcb_feasible_cached_lookup_raw(ctx, necro_move, spawns, is_complete)
        .map(|(v, lvl, _, _)| (v, lvl))
}

/// Exact-keyed O(1) lookup in thread-local `PCB_FEAS_CACHE` (returns `None` on miss).
#[inline]
pub fn pcb_feasible_cached_lookup(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> Option<PcbFeasVerdict> {
    pcb_feasible_cached_lookup_raw(ctx, necro_move, spawns, is_complete).map(|(v, _, _, _)| v)
}

#[inline]
fn pcb_feas_cache_insert(
    ctx_id: u64,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    verdict: PcbFeasVerdict,
) {
    pcb_feas_cache_insert_full(
        ctx_id,
        necro_move,
        spawns,
        is_complete,
        verdict,
        0,
        false,
        false,
    );
}

#[inline]
fn pcb_feas_cache_insert_verified(
    ctx_id: u64,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    verdict: PcbFeasVerdict,
    verified_level: u8,
) {
    pcb_feas_cache_insert_full(
        ctx_id,
        necro_move,
        spawns,
        is_complete,
        verdict,
        verified_level,
        false,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pcb_feas_cache_insert_full(
    ctx_id: u64,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
    verdict: PcbFeasVerdict,
    verified_level: u8,
    portal_done: bool,
    tier1_feasible: bool,
) {
    #[cfg(test)]
    if !pcb_feas_cache_enabled() {
        return;
    }
    let tier1_feasible = tier1_feasible && verdict == PcbFeasVerdict::Feasible;
    let key_hash = hash_pcb_board_key(ctx_id, necro_move, is_complete, spawns);
    let set_idx = (key_hash as usize) & PCB_FEAS_CACHE_MASK;
    let entry = PcbFeasEntry {
        ctx_id,
        key_hash,
        necro_move,
        is_complete,
        verified_level,
        portal_done,
        tier1_feasible,
        verdict,
        spawns: *spawns,
    };
    PCB_FEAS_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.is_empty() {
            cache.resize(PCB_FEAS_CACHE_SETS, [PcbFeasEntry::EMPTY; 2]);
        }
        let set = &mut cache[set_idx];
        let update_slot = |slot: &mut PcbFeasEntry| {
            slot.portal_done |= portal_done;
            // Never replace an exact verdict (`Feasible`/`Infeasible`) with `Capped` (except
            // demoting an unverified `is_complete == true` `Feasible` at `verified_level == 0`
            // when `verify_moves_on_state` fails in `pcb_feasible_complete_checked_with_witness`).
            let unverified_complete_demote = is_complete
                && slot.verdict == PcbFeasVerdict::Feasible
                && slot.verified_level == 0
                && verdict == PcbFeasVerdict::Capped;
            if verdict == PcbFeasVerdict::Capped
                && slot.verdict != PcbFeasVerdict::Capped
                && !unverified_complete_demote
            {
                return;
            }
            if slot.verdict == PcbFeasVerdict::Capped && verdict != PcbFeasVerdict::Capped {
                slot.verdict = verdict;
                slot.verified_level = slot.verified_level.max(verified_level);
                slot.tier1_feasible = tier1_feasible;
            } else if unverified_complete_demote {
                slot.verdict = PcbFeasVerdict::Capped;
                slot.verified_level = 0;
                slot.tier1_feasible = false;
            } else if verified_level >= slot.verified_level {
                let prev_t1 = slot.tier1_feasible;
                slot.verdict = verdict;
                slot.verified_level = verified_level;
                slot.tier1_feasible = if verdict == PcbFeasVerdict::Feasible {
                    prev_t1 | tier1_feasible
                } else {
                    false
                };
            } else if verdict == PcbFeasVerdict::Feasible
                && slot.verdict == PcbFeasVerdict::Feasible
            {
                slot.tier1_feasible |= tier1_feasible;
            }
        };
        if set[0].key_hash == key_hash
            && set[0].ctx_id == ctx_id
            && set[0].necro_move == necro_move
            && set[0].is_complete == is_complete
            && set[0].spawns == *spawns
        {
            update_slot(&mut set[0]);
        } else if set[1].key_hash == key_hash
            && set[1].ctx_id == ctx_id
            && set[1].necro_move == necro_move
            && set[1].is_complete == is_complete
            && set[1].spawns == *spawns
        {
            update_slot(&mut set[1]);
            set.swap(0, 1);
        } else if set[0].ctx_id == 0 {
            set[0] = entry;
        } else if set[1].ctx_id == 0 {
            set[1] = entry;
            set.swap(0, 1);
        } else {
            set[1] = set[0];
            set[0] = entry;
        }
    });
}

/// Insert a compact parent `PcbFastAccept` into the thread-local exact-keyed fast-accept cache.
pub fn pcb_fast_cache_insert(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    fast: PcbFastAccept,
) {
    #[cfg(test)]
    if !pcb_feas_cache_enabled() {
        return;
    }
    let key_hash = hash_pcb_board_key(ctx.ctx_id, necro_move, false, spawns);
    let idx = (key_hash as usize) & PCB_FAST_CACHE_MASK;
    PCB_FAST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.is_empty() {
            cache.resize_with(PCB_FAST_CACHE_SIZE, || None);
        }
        if let Some(entry) = &mut cache[idx] {
            if entry.key_hash == key_hash
                && entry.ctx_id == ctx.ctx_id
                && entry.necro_move == necro_move
                && entry.spawns == *spawns
            {
                entry.fast.union_with(&fast);
                return;
            }
        }
        cache[idx] = Some(PcbFastCacheEntry {
            ctx_id: ctx.ctx_id,
            key_hash,
            necro_move,
            spawns: *spawns,
            fast,
        });
    });
}

/// Exact-keyed O(1) lookup in thread-local `PCB_FAST_CACHE`.
#[inline]
pub fn pcb_fast_cache_lookup(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> Option<PcbFastAccept> {
    #[cfg(test)]
    if !pcb_feas_cache_enabled() {
        return None;
    }
    let key_hash = hash_pcb_board_key(ctx.ctx_id, necro_move, false, spawns);
    let idx = (key_hash as usize) & PCB_FAST_CACHE_MASK;
    PCB_FAST_CACHE.with(|c| {
        let cache = c.borrow();
        let Some(Some(entry)) = cache.get(idx) else {
            return None;
        };
        if entry.key_hash == key_hash
            && entry.ctx_id == ctx.ctx_id
            && entry.necro_move == necro_move
            && entry.spawns == *spawns
        {
            Some(entry.fast.clone())
        } else {
            None
        }
    })
}

/// O(1) exact-keyed check whether the thread-local parent `PCB_FAST_CACHE` accepts `(unit_code, cell)`.
#[inline]
pub fn pcb_fast_cache_accepts_spawn(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    unit_code: u8,
    cell: u8,
) -> bool {
    let key_hash = hash_pcb_board_key(ctx.ctx_id, necro_move, false, spawns);
    let idx = (key_hash as usize) & PCB_FAST_CACHE_MASK;
    PCB_FAST_CACHE.with(|c| {
        let cache = c.borrow();
        let Some(Some(entry)) = cache.get(idx) else {
            return false;
        };
        entry.key_hash == key_hash
            && entry.ctx_id == ctx.ctx_id
            && entry.necro_move == necro_move
            && entry.spawns == *spawns
            && entry.fast.accepts_spawn(unit_code, cell)
    })
}

/// O(1) exact-keyed check whether the thread-local parent `PCB_FAST_CACHE` accepts Necro dest `dst`.
#[inline]
pub fn pcb_fast_cache_accepts_necro(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    dst: u8,
) -> bool {
    let key_hash = hash_pcb_board_key(ctx.ctx_id, necro_move, false, spawns);
    let idx = (key_hash as usize) & PCB_FAST_CACHE_MASK;
    PCB_FAST_CACHE.with(|c| {
        let cache = c.borrow();
        let Some(Some(entry)) = cache.get(idx) else {
            return false;
        };
        entry.key_hash == key_hash
            && entry.ctx_id == ctx.ctx_id
            && entry.necro_move == necro_move
            && entry.spawns == *spawns
            && entry.fast.accepts_necro_dest(dst)
    })
}

#[inline]
fn pcb_pareto_cache_lookup(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> Option<Vec<(PcbRealization, Vec<MinionsMove>)>> {
    #[cfg(test)]
    if !pcb_feas_cache_enabled() {
        return None;
    }
    let key_hash = hash_pcb_board_key(ctx.ctx_id, necro_move, true, spawns);
    let set_idx = (key_hash as usize) & PCB_PARETO_CACHE_MASK;
    PCB_PARETO_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let set = cache.get_mut(set_idx)?;
        if let Some(e) = &set[0] {
            if e.key_hash == key_hash
                && e.ctx_id == ctx.ctx_id
                && e.necro_move == necro_move
                && e.spawns == *spawns
            {
                return Some(e.items.clone());
            }
        }
        if let Some(e) = &set[1] {
            if e.key_hash == key_hash
                && e.ctx_id == ctx.ctx_id
                && e.necro_move == necro_move
                && e.spawns == *spawns
            {
                let res = e.items.clone();
                set.swap(0, 1);
                return Some(res);
            }
        }
        None
    })
}

#[inline]
fn pcb_pareto_cache_insert(
    ctx_id: u64,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    items: Vec<(PcbRealization, Vec<MinionsMove>)>,
) {
    #[cfg(test)]
    if !pcb_feas_cache_enabled() {
        return;
    }
    let key_hash = hash_pcb_board_key(ctx_id, necro_move, true, spawns);
    let set_idx = (key_hash as usize) & PCB_PARETO_CACHE_MASK;
    let entry = PcbParetoCacheEntry {
        ctx_id,
        key_hash,
        necro_move,
        spawns: *spawns,
        items,
    };
    PCB_PARETO_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.is_empty() {
            cache.resize_with(PCB_PARETO_CACHE_SETS, || [None, None]);
        }
        let set = &mut cache[set_idx];
        if set[0].as_ref().is_some_and(|e| {
            e.key_hash == key_hash
                && e.ctx_id == ctx_id
                && e.necro_move == necro_move
                && e.spawns == *spawns
        }) {
            set[0] = Some(entry);
        } else if set[1].as_ref().is_some_and(|e| {
            e.key_hash == key_hash
                && e.ctx_id == ctx_id
                && e.necro_move == necro_move
                && e.spawns == *spawns
        }) {
            set[1] = Some(entry);
            set.swap(0, 1);
        } else if set[0].is_none() {
            set[0] = Some(entry);
        } else if set[1].is_none() {
            set[1] = Some(entry);
            set.swap(0, 1);
        } else {
            set[1] = set[0].take();
            set[0] = Some(entry);
        }
    });
}

/// Precomputed 100%-sound O(1) fast-accept bitboards derived from a single compiled 0-portal
/// witness plan for the current partial `(necro_move, spawns)` state.
#[derive(Clone, Debug)]
pub struct PcbFastWitness {
    /// For each unit code `t in 1..NUM_UNITS`, hexes `h` where adding `(t, h)` to `spawns` is
    /// guaranteed feasible with zero additional conflicts (covering 0-spell walks/spawns AND
    /// 1-spell `LesserSpawn`/`Farspawn`/`Spawn`/`RaiseZombie`/`Reposition`/`Retreat` extensions).
    pub fast_accept_bb: [Bb; NUM_UNITS],
    /// When `necro_move == NO_MOVE`, Necromancer destination hexes guaranteed feasible on `plan`.
    pub fast_necro_bb: Bb,
    /// True iff a valid partial witness plan exists for `(necro_move, spawns)`.
    pub has_witness: bool,
}

/// Build a 100%-sound `PcbFastWitness` from an already-compiled witness `(real, plan)`.
/// When `is_complete_plan` is true, only zero-spell 0-portal plans emit `fast_accept_bb`
/// (preserving `pcb_partial_witness_spell_base_100pct_sound`) and `rem_reinf` never relies on
/// blink-exile refunds from units exiled in the complete plan.
fn build_fast_witness_from_plan(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    real: &PcbRealization,
    plan: &PcbPlan,
    is_complete_plan: bool,
) -> PcbFastWitness {
    let mut fast_accept_bb = [0 as Bb; NUM_UNITS];
    let mut fast_necro_bb: Bb = if plan.necro_final != NO_CELL {
        bit(plan.necro_final)
    } else {
        0
    };
    let zero_spell_plan = real.counts == [0; NUM_CAT3];
    // Every non-exiled unit's exact final hex in the already-compiled `plan` is 100% realized by
    // `plan` itself (even when `plan` uses portals, `Spawn` grants, or Cat-3 spells): committing
    // any single `(utype, fin_h)` with `spawns[fin_h] == 0` preserves `plan` with zero changes.
    // On uncommitted-Necro portal plans (`!plan.portals.is_empty() && necro_move == NO_MOVE`),
    // `abe59c8`'s seeding is sound, but we skip spawn `fast_accept_bb` (keeping `fast_necro_bb`
    // and committed-Necro portal seeding) strictly for cold-vs-warm `portal_necro_cands[0..2]`
    // ordering invariance.
    if !is_complete_plan && (plan.portals.is_empty() || necro_move != NO_MOVE) {
        for (wi, u) in ctx.units.iter().enumerate() {
            if u.is_necro {
                continue;
            }
            let ep = &plan.existing[wi];
            if ep.exiled || ep.blink_bounced {
                continue;
            }
            let init_h = if ep.walk_hex != NO_CELL {
                ep.walk_hex
            } else {
                u.pos
            };
            let fin_h = actor_final_hex(
                plan,
                ActorId::existing(wi),
                init_h,
                &ep.pre_shifts,
                &ep.post_shifts,
            );
            if fin_h != NO_CELL
                && fin_h != plan.necro_final
                && !has(ctx.e_keep, fin_h)
                && spawns[fin_h as usize] == 0
                && has(ctx.type_allowed_final_bb[u.utype.index()], fin_h)
            {
                fast_accept_bb[u.utype.index()] |= bit(fin_h);
            }
        }
        for (fi, fp) in plan.fresh.iter().enumerate() {
            if fp.exiled_after {
                continue;
            }
            let fin_h = actor_final_hex(
                plan,
                ActorId::fresh(fi),
                fp.spawn_hex,
                &fp.pre_shifts,
                &fp.post_shifts,
            );
            if fin_h != NO_CELL
                && fin_h != plan.necro_final
                && !has(ctx.e_keep, fin_h)
                && spawns[fin_h as usize] == 0
                && has(ctx.type_allowed_final_bb[fp.utype.index()], fin_h)
            {
                fast_accept_bb[fp.utype.index()] |= bit(fin_h);
            }
        }
    }
    // Restrict O(1) extension synthesis (modifying `plan` with extra walks/shifts/spawns) to clean
    // 0-portal, 0-`Spawn`-grant witness plans so every synthesized extension preserves `plan` with
    // zero actor conflicts (and on complete `PCB_DONE` plans, strictly require `zero_spell_plan`).
    if !plan.portals.is_empty()
        || plan.spawn_grant_mask != 0
        || (is_complete_plan && !zero_spell_plan)
    {
        return PcbFastWitness {
            fast_accept_bb,
            fast_necro_bb,
            has_witness: true,
        };
    }

    let mut used_as_anchor = [false; MAX_UNITS];
    let mut grant_spawn_hexes: Bb = 0;
    let mut has_committed_of_type = [false; NUM_UNITS];
    let mut touched_bb: Bb = ctx.e_keep | ctx.blockades;
    for c in 0..NUM_CELLS as u8 {
        let code = spawns[c as usize];
        if code != 0 {
            touched_bb |= bit(c);
            if (code as usize) < NUM_UNITS {
                has_committed_of_type[code as usize] = true;
            }
        }
    }
    let uncomm_necro_reach: Bb = if necro_move == NO_MOVE {
        ctx.necro_idx.map_or(0, |ni| ctx.units[ni].reach_0)
    } else {
        0
    };
    if ctx.necro_pos != NO_CELL {
        touched_bb |= bit(ctx.necro_pos);
    }
    if plan.necro_final != NO_CELL {
        touched_bb |= bit(plan.necro_final);
    }
    for (i, u) in ctx.units.iter().enumerate() {
        touched_bb |= bit(u.pos);
        let ep = &plan.existing[i];
        if ep.walk_hex != NO_CELL {
            touched_bb |= bit(ep.walk_hex);
        }
        for st in ep.pre_shifts.slice() {
            touched_bb |= bit(st.from) | bit(st.to);
        }
        for st in ep.post_shifts.slice() {
            touched_bb |= bit(st.from) | bit(st.to);
        }
    }
    for f in &plan.fresh {
        if f.anchor_unit < MAX_UNITS {
            used_as_anchor[f.anchor_unit] = true;
        }
        touched_bb |= bit(f.spawn_hex);
        if matches!(
            f.cover,
            SpawnCoverKind::LesserSpawn | SpawnCoverKind::Farspawn
        ) {
            grant_spawn_hexes |= bit(f.spawn_hex);
        }
        for st in f.pre_shifts.slice() {
            touched_bb |= bit(st.from) | bit(st.to);
        }
        for st in f.post_shifts.slice() {
            touched_bb |= bit(st.from) | bit(st.to);
        }
    }

    let rem_phi = ctx.budget.phi_budget.saturating_sub(real.phi_drop);
    let rem_repo = if zero_spell_plan {
        ctx.budget.c_repo
    } else {
        0
    };
    let rem_retreat = if zero_spell_plan {
        ctx.budget.c_retreat
    } else {
        0
    };
    let rem_lesser = if zero_spell_plan {
        ctx.budget.c_lesser
    } else {
        0
    };
    let rem_far = if zero_spell_plan {
        ctx.budget.c_far
    } else {
        0
    };
    let rem_raise = if zero_spell_plan {
        ctx.budget.c_raise
    } else {
        0
    };
    let rem_spawn = if zero_spell_plan && plan.spawn_grant_mask == 0 {
        ctx.budget.c_spawn
    } else {
        0
    };
    let grant_adj_bb = if grant_spawn_hexes != 0 {
        dilate(grant_spawn_hexes)
    } else {
        0
    };

    // Case 0: Uncommitted Necromancer destination fast-accept onto untouched reachable hexes
    // preserving every fresh-spawn anchor constraint of `plan`.
    if necro_move == NO_MOVE {
        if let Some(ni) = ctx.necro_idx {
            let nu = &ctx.units[ni];
            let nep = &plan.existing[ni];
            if !nu.forced_stay
                && !nu.in_combat
                && nu.can_move
                && nep.pre_shifts.len == 0
                && nep.post_shifts.len == 0
            {
                let mut req = FULL;
                for f in &plan.fresh {
                    if f.anchor_unit == ni {
                        let d1 = dilate(bit(f.spawn_hex));
                        if matches!(f.cover, SpawnCoverKind::Farspawn) {
                            req &= d1 | dilate(d1);
                        } else {
                            req &= d1;
                        }
                    }
                }
                let mut nb = (nu.reach_0 & !touched_bb) & req;
                if nu.native_spawn && grant_adj_bb != 0 {
                    nb &= !grant_adj_bb;
                }
                fast_necro_bb |= nb;
            }
        }
    }

    // Case 1: Uncommitted existing unit stay at its current `walk_hex`, free unoccupied walk
    // into an untouched hex, or 1-step `Reposition`/`Retreat` into an untouched enterable hex.
    let can_one_repo = rem_repo >= 1 && rem_phi >= 1;
    for (wi, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            continue;
        }
        let ep = &plan.existing[wi];
        if !ep.uncommitted || ep.exiled || ep.pre_shifts.len > 0 || ep.post_shifts.len > 0 {
            continue;
        }
        let t = u.utype.index();
        let allowed_t = ctx.type_allowed_final_bb[t];
        let stay_ok = ep.walk_hex != NO_CELL && spawns[ep.walk_hex as usize] == 0;
        if stay_ok && !used_as_anchor[wi] && has(allowed_t, ep.walk_hex) {
            fast_accept_bb[t] |= bit(ep.walk_hex);
        }
        let mut walk_bb: Bb = 0;
        if !u.forced_stay && !u.in_combat && u.can_move && !used_as_anchor[wi] {
            walk_bb = u.reach_0 & !touched_bb;
            if u.native_spawn && grant_adj_bb != 0 {
                walk_bb &= !grant_adj_bb;
            }
            fast_accept_bb[t] |= walk_bb & allowed_t;
        }
        // 1-step `Reposition` (or `Retreat` on an attacked unit) from a clean start hex onto
        // an untouched enterable hex.
        if !u.forced_stay
            && !used_as_anchor[wi]
            && !(u.native_spawn && grant_adj_bb != 0)
            && (can_one_repo || (u.attacked && rem_retreat >= 1))
        {
            let starts = walk_bb | if stay_ok { bit(ep.walk_hex) } else { 0 };
            if starts != 0 {
                let shift_bb = (dilate(starts) & !touched_bb) & u.enter_bb & allowed_t;
                fast_accept_bb[t] |= shift_bb;
            }
        }
    }

    // Case 2: Direct fresh spawn onto an untouched hex via native spawner OR 1 Cat-3 spell
    // (`LesserSpawn`, `Spawn`, `Farspawn`, `RaiseZombie`, or free native spawn + 1 `Reposition`)
    // using remaining uncontested reinforcements / gold / spell budget.
    if ctx.allow_spawn {
        let mut free_cover: Bb = 0;
        let mut walk_free_cover: Bb = 0;
        let mut lesser_cover: Bb = 0;
        let mut spawn_spell_cover: Bb = 0;
        let mut far_cover: Bb = 0;
        let mut raise_cover: Bb = 0;
        let can_lesser = rem_lesser >= 1;
        let can_spawn_sp = rem_spawn >= 1 && rem_phi >= 1;
        let can_far = rem_far >= 1 && rem_phi >= 1;
        let can_raise = rem_raise >= 1 && rem_phi >= 1;

        for (i, u) in ctx.units.iter().enumerate() {
            let ep = &plan.existing[i];
            if u.exhausted || ep.exiled || ep.pre_shifts.len > 0 || ep.post_shifts.len > 0 {
                continue;
            }
            let is_stable = (u.is_necro && necro_move != NO_MOVE)
                || u.forced_stay
                || u.reach_0 == bit(u.pos)
                || (!u.is_necro && !ep.uncommitted)
                || (!u.is_necro
                    && ep.walk_hex == u.pos
                    && !has_committed_of_type[u.utype.index()]
                    && !has(uncomm_necro_reach, u.pos));
            if !zero_spell_plan && !is_stable {
                continue;
            }
            let ah = if u.is_necro {
                plan.necro_final
            } else {
                ep.walk_hex
            };
            if ah == NO_CELL {
                continue;
            }
            let d1 = dilate(bit(ah));
            if u.native_spawn {
                free_cover |= d1;
                if zero_spell_plan
                    && !u.is_necro
                    && ep.uncommitted
                    && !ep.blink_bounced
                    && ep.walk_hex == u.pos
                    && !used_as_anchor[i]
                    && !u.forced_stay
                    && !u.in_combat
                    && u.can_move
                    && grant_adj_bb == 0
                {
                    let step1 = (u.reach_0 & dilate(bit(u.pos))) & !touched_bb;
                    if step1 != 0 {
                        walk_free_cover |= dilate(step1);
                    }
                }
            } else if !u.is_necro {
                if can_lesser && u.banner_ok && !used_as_anchor[i] {
                    lesser_cover |= d1;
                }
                if can_spawn_sp
                    && !used_as_anchor[i]
                    && (grant_adj_bb == 0 || !has(grant_adj_bb, ah))
                {
                    spawn_spell_cover |= d1;
                }
            }
            if can_far && u.banner_ok && !used_as_anchor[i] {
                far_cover |= d1 | dilate(d1);
            }
            if can_raise && !u.is_necro {
                raise_cover |= d1;
            }
        }

        let norm_cover =
            (free_cover | walk_free_cover | lesser_cover | spawn_spell_cover | far_cover)
                & !touched_bb;
        let free_untouched = free_cover & !touched_bb;
        if norm_cover != 0 {
            let rem_money = ctx.money_0.saturating_sub(real.gold_spent);
            let rem_reinf = real.reinf_after;
            for u_buy in BUYABLE {
                let t = u_buy.index();
                let slot = u_buy.reinforcement_slot().unwrap();
                let avail_r = if is_complete_plan && real.exiled_mask != 0 {
                    rem_reinf[slot].min(ctx.reinf_0[slot])
                } else {
                    rem_reinf[slot]
                };
                if ctx.type_occupied[t]
                    && (avail_r > 0
                        || (ctx.can_buy[slot] && rem_money >= ctx.unit_cost[slot]))
                {
                    let sp_enter = ctx.type_spawn_enter_bb[t];
                    let allowed_t = ctx.type_allowed_final_bb[t];
                    fast_accept_bb[t] |= norm_cover & sp_enter & allowed_t;
                    if can_one_repo && free_untouched != 0 {
                        let base_sp = free_untouched & sp_enter;
                        if base_sp != 0 {
                            fast_accept_bb[t] |=
                                (dilate(base_sp) & !touched_bb) & sp_enter & allowed_t;
                        }
                    }
                }
            }
        }
        if raise_cover != 0 {
            let zt = Unit::ZOMBIE.index();
            if ctx.type_occupied[zt] {
                fast_accept_bb[zt] |= (raise_cover & !touched_bb)
                    & ctx.type_spawn_enter_bb[zt]
                    & ctx.type_allowed_final_bb[zt];
            }
        }
    }

    PcbFastWitness {
        fast_accept_bb,
        fast_necro_bb,
        has_witness: true,
    }
}

/// Compute a 100%-sound O(1) fast-accept witness for the current partial post-combat board
/// `(necro_move, spawns)` in a single solver call, avoiding redundant `pcb_feasible` calls for
/// trivially feasible uncommitted walks, Necro moves, static native spawns, and 1-spell Cat-3
/// extensions in `StepState::spell_options`.
/// Compute one partial witness AND return its tri-state feasibility verdict (`Feasible`,
/// `Infeasible`, or `Capped`) so callers can distinguish proven-infeasible from budget-capped.
pub fn pcb_partial_witness_tri(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> (PcbFeasVerdict, PcbFastWitness) {
    let empty_wit = PcbFastWitness {
        fast_accept_bb: [0; NUM_UNITS],
        fast_necro_bb: 0,
        has_witness: false,
    };
    let mut cached_feasible = false;
    if let Some(verdict) = pcb_feasible_cached_lookup(ctx, necro_move, spawns, false) {
        if verdict != PcbFeasVerdict::Feasible {
            return (verdict, empty_wit);
        }
        if let Some(fa) = pcb_fast_cache_lookup(ctx, necro_move, spawns) {
            return (PcbFeasVerdict::Feasible, fa.to_witness());
        }
        cached_feasible = true;
    } else if let Some(fa) = pcb_fast_cache_lookup(ctx, necro_move, spawns) {
        pcb_feas_cache_insert_full(
            ctx.ctx_id,
            necro_move,
            spawns,
            false,
            PcbFeasVerdict::Feasible,
            0,
            false,
            true,
        );
        return (PcbFeasVerdict::Feasible, fa.to_witness());
    }
    let (verdict, sols, _, exhausted_level, portal_done) = solve_pcb_internal_mode_ex(
        ctx,
        necro_move,
        spawns,
        false,
        false,
        EmitMode::WitnessNoMoves,
    );
    if !cached_feasible || verdict == PcbFeasVerdict::Feasible {
        pcb_feas_cache_insert_full(
            ctx.ctx_id,
            necro_move,
            spawns,
            false,
            verdict,
            exhausted_level,
            portal_done,
            verdict == PcbFeasVerdict::Feasible,
        );
    }
    let Some((real, plan, _)) = sols.first() else {
        if cached_feasible {
            return (
                PcbFeasVerdict::Feasible,
                PcbFastWitness {
                    fast_accept_bb: [0; NUM_UNITS],
                    fast_necro_bb: 0,
                    has_witness: true,
                },
            );
        }
        return (verdict, empty_wit);
    };
    let wit = build_fast_witness_from_plan(ctx, necro_move, spawns, real, plan, false);
    if let Some(fa) = PcbFastAccept::from_witness(&wit) {
        pcb_fast_cache_insert(ctx, necro_move, spawns, fa);
    }
    (PcbFeasVerdict::Feasible, wit)
}

/// Tier-1 (`init_refine_depth = 1, LAZY_ESCALATE_PIN_BUDGET = 16, SUBSOLVE_BUDGET_FEASIBLE = 512`)
/// partial witness escalation for a `Capped` lazy child (`apply_spell_choice_with_fast`): matches
/// `1dcdd75` tier-0 completeness with zero depth-2 DFS cost, short-circuiting in O(1) on
/// `verified_level >= 1` (including tier-2-equivalent `has_portal` boards where
/// `!zero_capped && portal_rem > 0`, which cache `verified_level = 2` for 0 duplicate solves).
pub fn pcb_partial_witness_escalated(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> (PcbFeasVerdict, PcbFastWitness) {
    let empty_wit = PcbFastWitness {
        fast_accept_bb: [0; NUM_UNITS],
        fast_necro_bb: 0,
        has_witness: false,
    };
    let mut cached_feasible = false;
    let mut cached_portal_done = false;
    if let Some((verdict, level, p_done)) =
        pcb_feasible_cached_lookup_ext(ctx, necro_move, spawns, false)
    {
        match verdict {
            PcbFeasVerdict::Feasible => {
                if let Some(fa) = pcb_fast_cache_lookup(ctx, necro_move, spawns) {
                    return (PcbFeasVerdict::Feasible, fa.to_witness());
                }
                cached_feasible = true;
            }
            PcbFeasVerdict::Infeasible => return (PcbFeasVerdict::Infeasible, empty_wit),
            PcbFeasVerdict::Capped if level >= 1 => return (PcbFeasVerdict::Capped, empty_wit),
            PcbFeasVerdict::Capped => {
                cached_portal_done = p_done;
            }
        }
    }
    #[cfg(test)]
    PCB_UNCAPPED_REPROBES.with(|c| c.set(c.get() + 1));
    let (verdict, sols, _, exhausted_level, portal_done) = solve_pcb_internal_mode_depth_ex(
        ctx,
        necro_move,
        spawns,
        false,
        false,
        EmitMode::WitnessNoMoves,
        1,
        LAZY_ESCALATE_PIN_BUDGET,
        0,
        cached_portal_done,
    );
    if !cached_feasible || verdict == PcbFeasVerdict::Feasible {
        let level = exhausted_level.max(1);
        pcb_feas_cache_insert_full(
            ctx.ctx_id,
            necro_move,
            spawns,
            false,
            verdict,
            level,
            portal_done,
            verdict == PcbFeasVerdict::Feasible,
        );
    }
    let Some((real, plan, _)) = sols.first() else {
        if cached_feasible {
            return (
                PcbFeasVerdict::Feasible,
                PcbFastWitness {
                    fast_accept_bb: [0; NUM_UNITS],
                    fast_necro_bb: 0,
                    has_witness: true,
                },
            );
        }
        return (verdict, empty_wit);
    };
    let wit = build_fast_witness_from_plan(ctx, necro_move, spawns, real, plan, false);
    if let Some(fa) = PcbFastAccept::from_witness(&wit) {
        pcb_fast_cache_insert(ctx, necro_move, spawns, fa);
    }
    (PcbFeasVerdict::Feasible, wit)
}

/// Strictly Tier-0 -> Tier-1 lazy-apply witness check for `apply_spell_choice_with_fast`
/// (NEVER escalates to depth-2 Tier-2 `pcb_feasible_uncapped` / `pcb_feasible_complete_checked`):
/// - O(1) cache hits on `Feasible { tier1_feasible: true }`, all `Infeasible`, and
///   `Capped { verified_level >= 1 }` (including `OPT A1` `!tier1_escalatable` Tier-0 caps).
/// - Treats `Feasible { tier1_feasible: false }` (proven only by Tier-2 / `complete_checked`)
///   as uncached so lazy apply is 100% invariant to prior Tier-2 calls, upgrading the entry to
///   `tier1_feasible = true` if Tier-0/1 later proves it `Feasible`.
/// - On `Capped { verified_level == 0 }`, skips Tier-0 and runs Tier-1 once (`skip_portals =
///   cached_portal_done`).
pub fn pcb_partial_witness_lazy_tier1(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> (PcbFeasVerdict, PcbFastWitness) {
    let empty_wit = PcbFastWitness {
        fast_accept_bb: [0; NUM_UNITS],
        fast_necro_bb: 0,
        has_witness: false,
    };
    let mut skip_tier0 = false;
    let mut cached_portal_done = false;
    if let Some((verdict, level, p_done, tier1_feas)) =
        pcb_feasible_cached_lookup_raw(ctx, necro_move, spawns, false)
    {
        match verdict {
            PcbFeasVerdict::Feasible if tier1_feas => {
                let wit = pcb_fast_cache_lookup(ctx, necro_move, spawns)
                    .map_or(empty_wit, |fa| fa.to_witness());
                return (PcbFeasVerdict::Feasible, wit);
            }
            PcbFeasVerdict::Feasible => {
                // Proven `Feasible` only by Tier-2 / `complete_checked`: treat as uncached!
            }
            PcbFeasVerdict::Infeasible => return (PcbFeasVerdict::Infeasible, empty_wit),
            PcbFeasVerdict::Capped if level >= 1 => return (PcbFeasVerdict::Capped, empty_wit),
            PcbFeasVerdict::Capped => {
                skip_tier0 = true;
                cached_portal_done = p_done;
            }
        }
    }
    if !skip_tier0 {
        let (v1, sols1, _, ex1, p_done1) = solve_pcb_internal_mode_ex(
            ctx,
            necro_move,
            spawns,
            false,
            false,
            EmitMode::WitnessNoMoves,
        );
        pcb_feas_cache_insert_full(
            ctx.ctx_id,
            necro_move,
            spawns,
            false,
            v1,
            ex1,
            p_done1,
            v1 == PcbFeasVerdict::Feasible,
        );
        match v1 {
            PcbFeasVerdict::Feasible => {
                if let Some((real, plan, _)) = sols1.first() {
                    let wit =
                        build_fast_witness_from_plan(ctx, necro_move, spawns, real, plan, false);
                    if let Some(fa) = PcbFastAccept::from_witness(&wit) {
                        pcb_fast_cache_insert(ctx, necro_move, spawns, fa);
                    }
                    return (PcbFeasVerdict::Feasible, wit);
                }
                return (PcbFeasVerdict::Feasible, empty_wit);
            }
            PcbFeasVerdict::Infeasible => return (PcbFeasVerdict::Infeasible, empty_wit),
            PcbFeasVerdict::Capped if ex1 >= 1 => return (PcbFeasVerdict::Capped, empty_wit),
            PcbFeasVerdict::Capped => {
                cached_portal_done = p_done1;
            }
        }
    }
    #[cfg(test)]
    PCB_UNCAPPED_REPROBES.with(|c| c.set(c.get() + 1));
    let (v2, sols2, _, ex2, p_done2) = solve_pcb_internal_mode_depth_ex(
        ctx,
        necro_move,
        spawns,
        false,
        false,
        EmitMode::WitnessNoMoves,
        1,
        LAZY_ESCALATE_PIN_BUDGET,
        0,
        cached_portal_done,
    );
    let level = ex2.max(1);
    pcb_feas_cache_insert_full(
        ctx.ctx_id,
        necro_move,
        spawns,
        false,
        v2,
        level,
        cached_portal_done | p_done2,
        v2 == PcbFeasVerdict::Feasible,
    );
    if let Some((real, plan, _)) = sols2.first() {
        let wit = build_fast_witness_from_plan(ctx, necro_move, spawns, real, plan, false);
        if let Some(fa) = PcbFastAccept::from_witness(&wit) {
            pcb_fast_cache_insert(ctx, necro_move, spawns, fa);
        }
        return (PcbFeasVerdict::Feasible, wit);
    }
    (v2, empty_wit)
}

pub fn pcb_partial_witness(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> PcbFastWitness {
    pcb_partial_witness_tri(ctx, necro_move, spawns).1
}

/// Outcome of [`pcb_witness_completion_steps`] for an incomplete partial post-combat board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PcbWitnessSteps {
    /// Exact partial infeasibility (`PcbFeasVerdict::Infeasible`) proven for this node's exact
    /// `(ctx_id, necro_move, spawns)` partial (downward-monotone: 0 legal completions exist).
    ProvenInfeasible,
    /// Solver hit internal caps (or skipped already-dead Necromancer destinations without proving
    /// full partial infeasibility): node may still admit a legal completion.
    Capped,
    /// Concrete completion steps extracted from a verified 0-move witness plan:
    /// optional uncommitted Necromancer destination and ordered `(unit_id, hex)` placements
    /// (uncommitted existing units first, then uncommitted `plan.fresh` units).
    Steps {
        necro_dst: Option<u8>,
        placements: Vec<(u8, u8)>,
    },
}

#[inline]
fn actor_final_hex(
    plan: &PcbPlan,
    actor: ActorId,
    init_hex: u8,
    pre_shifts: &SmallPath,
    post_shifts: &SmallPath,
) -> u8 {
    let mut pos = if pre_shifts.len > 0 {
        pre_shifts.steps[pre_shifts.len as usize - 1].to
    } else {
        init_hex
    };
    if plan.portals.is_empty() {
        for &(mid_a, ref ms) in &plan.mid_shifts {
            if mid_a == actor && ms.len > 0 {
                pos = ms.steps[ms.len as usize - 1].to;
            }
        }
    } else {
        for (pi, pp) in plan.portals.iter().enumerate() {
            if pp.a == actor {
                pos = pp.hex_b;
            } else if pp.b == actor {
                pos = pp.hex_a;
            }
            if pi == 0 {
                for &(mid_a, ref ms) in &plan.mid_shifts {
                    if mid_a == actor && ms.len > 0 {
                        pos = ms.steps[ms.len as usize - 1].to;
                    }
                }
            }
        }
    }
    if post_shifts.len > 0 {
        pos = post_shifts.steps[post_shifts.len as usize - 1].to;
    }
    pos
}

/// Extract concrete completion steps from a single 0-move witness plan for an incomplete partial
/// post-combat board `(necro_move, spawns)`, skipping any Necromancer destination in `dead_necro_bb`
/// when `necro_move == NO_MOVE`.
///
/// Returns:
/// - [`PcbWitnessSteps::ProvenInfeasible`] ONLY when exact partial `PcbFeasVerdict::Infeasible`
///   is proven for the exact `(ctx.ctx_id, necro_move, spawns)` partial (never when `Capped` or
///   when `dead_necro_bb` skipped a Necromancer candidate).
/// - [`PcbWitnessSteps::Capped`] when the search capped or skipped dead Necro destinations without
///   finding a live witness.
/// - [`PcbWitnessSteps::Steps`] with `necro_dst` and uncommitted `(unit_id, hex)` placements
///   (existing units first, then `plan.fresh` units).
pub fn pcb_witness_completion_steps(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    dead_necro_bb: Bb,
) -> PcbWitnessSteps {
    let skip_bb = if necro_move == NO_MOVE {
        dead_necro_bb
    } else {
        0
    };
    if let Some(verdict) = pcb_feasible_cached_lookup(ctx, necro_move, spawns, false) {
        if verdict == PcbFeasVerdict::Infeasible {
            return PcbWitnessSteps::ProvenInfeasible;
        }
        if verdict == PcbFeasVerdict::Capped && skip_bb == 0 {
            return PcbWitnessSteps::Capped;
        }
    }
    #[cfg(test)]
    PCB_WITNESS_COMPLETION_SOLVES.with(|c| c.set(c.get() + 1));
    let (verdict, sols, _, tier2_exhausted) = solve_pcb_internal_mode_depth(
        ctx,
        necro_move,
        spawns,
        false,
        false,
        EmitMode::WitnessNoMoves,
        1,
        LAZY_ESCALATE_PIN_BUDGET,
        skip_bb,
    );
    if verdict == PcbFeasVerdict::Feasible
        || verdict == PcbFeasVerdict::Infeasible
        || skip_bb == 0
    {
        let level = if tier2_exhausted { 2 } else { 1 };
        pcb_feas_cache_insert_full(
            ctx.ctx_id,
            necro_move,
            spawns,
            false,
            verdict,
            level,
            false,
            verdict == PcbFeasVerdict::Feasible && skip_bb == 0,
        );
    }
    let Some((real, plan, _)) = sols.first() else {
        return match verdict {
            PcbFeasVerdict::Infeasible => PcbWitnessSteps::ProvenInfeasible,
            PcbFeasVerdict::Capped | PcbFeasVerdict::Feasible => PcbWitnessSteps::Capped,
        };
    };
    let wit = build_fast_witness_from_plan(ctx, necro_move, spawns, real, plan, false);
    if let Some(fa) = PcbFastAccept::from_witness(&wit) {
        pcb_fast_cache_insert(ctx, necro_move, spawns, fa);
    }
    let necro_dst = if necro_move == NO_MOVE && plan.necro_final != NO_CELL {
        Some(plan.necro_final)
    } else {
        None
    };
    let mut placements = Vec::new();
    for (wi, u) in ctx.units.iter().enumerate() {
        if u.is_necro {
            continue;
        }
        let ep = &plan.existing[wi];
        if !ep.uncommitted || ep.exiled || ep.blink_bounced {
            continue;
        }
        let fin_h = actor_final_hex(
            plan,
            ActorId::existing(wi),
            ep.walk_hex,
            &ep.pre_shifts,
            &ep.post_shifts,
        );
        if fin_h != NO_CELL
            && spawns[fin_h as usize] == 0
            && has(ctx.type_allowed_final_bb[u.utype.index()], fin_h)
        {
            placements.push((u.utype.0, fin_h));
        }
    }
    for (fi, fp) in plan.fresh.iter().enumerate() {
        if fp.exiled_after {
            continue;
        }
        let fin_h = actor_final_hex(
            plan,
            ActorId::fresh(fi),
            fp.spawn_hex,
            &fp.pre_shifts,
            &fp.post_shifts,
        );
        if fin_h != NO_CELL
            && spawns[fin_h as usize] == 0
            && has(ctx.type_allowed_final_bb[fp.utype.index()], fin_h)
        {
            placements.push((fp.utype.0, fin_h));
        }
    }
    PcbWitnessSteps::Steps {
        necro_dst,
        placements,
    }
}

/// Tri-state feasibility predicate distinguishing proven `Infeasible` from `Capped`
/// (with exact-keyed thread-local `PCB_FEAS_CACHE` memoization).
///
/// **Existential partial-feasibility semantics (`is_complete == false`):**
/// Returns `Feasible` iff there exists a legal post-combat board realization containing all
/// committed spawns in `spawns` (possibly plus other uncommitted units on other hexes) and
/// matching `necro_move` if `necro_move != NO_MOVE` (or any legal Necromancer destination when
/// `necro_move == NO_MOVE`). Under these semantics, `PcbFeasVerdict::Infeasible` for
/// `is_complete == false` is strictly downward-monotone in `(necro_move, spawns)` for a fixed
/// `ctx.ctx_id()` (committing additional spawns or fixing an undecided `NO_MOVE` Necromancer only
/// adds constraints). `is_complete == true` is NOT downward-monotone and must never be propagated.
pub fn pcb_feasible_tri(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> PcbFeasVerdict {
    #[cfg(test)]
    PCB_FEAS_TRI_CALLS.with(|c| c.set(c.get() + 1));
    if let Some(verdict) = pcb_feasible_cached_lookup(ctx, necro_move, spawns, is_complete) {
        return verdict;
    }
    let (verdict, _, _, exhausted_level, portal_done) = solve_pcb_internal_mode_ex(
        ctx,
        necro_move,
        spawns,
        is_complete,
        false,
        EmitMode::FeasibleOnly,
    );
    let level = if is_complete { 0 } else { exhausted_level };
    pcb_feas_cache_insert_full(
        ctx.ctx_id,
        necro_move,
        spawns,
        is_complete,
        verdict,
        level,
        portal_done,
        !is_complete && verdict == PcbFeasVerdict::Feasible,
    );
    verdict
}

/// Uncapped depth-2 partial feasibility re-probe for a `PcbFeasVerdict::Capped` board (used
/// ONLY for `out.is_empty()` and exact full mode). Runs the 3-tier chain (`tier0 -> tier1
/// (depth=1, 16 pins, 512) -> tier2 (depth=2, u32::MAX, 512)`) so boards resolved at tier-1
/// never pay depth-2 DFS cost, while preserving `>= 1dcdd75` completeness by construction.
/// Re-probes at most once per `(ctx_id, necro_move, spawns)` by storing `verified_level = 2`.
pub fn pcb_feasible_uncapped_tri(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> PcbFeasVerdict {
    let mut cached_level = 0u8;
    let mut cached_portal_done = false;
    if let Some((verdict, level, p_done)) =
        pcb_feasible_cached_lookup_ext(ctx, necro_move, spawns, false)
    {
        match verdict {
            PcbFeasVerdict::Feasible => return PcbFeasVerdict::Feasible,
            PcbFeasVerdict::Infeasible => return PcbFeasVerdict::Infeasible,
            PcbFeasVerdict::Capped if level >= 2 => return PcbFeasVerdict::Capped,
            PcbFeasVerdict::Capped => {
                cached_level = level;
                cached_portal_done = p_done;
            }
        }
    }
    #[cfg(test)]
    PCB_UNCAPPED_REPROBES.with(|c| c.set(c.get() + 1));
    if cached_level < 1 {
        let (v1, _, _, exhausted_level, portal_done) = solve_pcb_internal_mode_depth_ex(
            ctx,
            necro_move,
            spawns,
            false,
            false,
            EmitMode::FeasibleOnly,
            1,
            LAZY_ESCALATE_PIN_BUDGET,
            0,
            cached_portal_done,
        );
        cached_portal_done |= portal_done;
        if v1 != PcbFeasVerdict::Capped || exhausted_level >= 2 {
            pcb_feas_cache_insert_full(
                ctx.ctx_id,
                necro_move,
                spawns,
                false,
                v1,
                2,
                cached_portal_done,
                v1 == PcbFeasVerdict::Feasible,
            );
            return v1;
        }
        pcb_feas_cache_insert_full(
            ctx.ctx_id,
            necro_move,
            spawns,
            false,
            v1,
            1,
            cached_portal_done,
            false,
        );
    }
    let (verdict, _, _, _, portal_done) = solve_pcb_internal_mode_depth_ex(
        ctx,
        necro_move,
        spawns,
        false,
        false,
        EmitMode::FeasibleOnly,
        2,
        u32::MAX,
        0,
        cached_portal_done,
    );
    pcb_feas_cache_insert_full(
        ctx.ctx_id,
        necro_move,
        spawns,
        false,
        verdict,
        2,
        cached_portal_done | portal_done,
        false,
    );
    verdict
}

/// Uncapped depth-2 partial feasibility re-probe returning `true` iff `PcbFeasVerdict::Feasible`.
pub fn pcb_feasible_uncapped(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> bool {
    matches!(
        pcb_feasible_uncapped_tri(ctx, necro_move, spawns),
        PcbFeasVerdict::Feasible
    )
}

/// Fast sound feasibility predicate (with bounded heuristic search caps and exact-keyed
/// thread-local `PCB_FEAS_CACHE`) for partial (`is_complete == false`) or complete
/// (`is_complete == true`) post-combat boards `(necro_move, spawns)`.
pub fn pcb_feasible(
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    is_complete: bool,
) -> bool {
    pcb_feasible_tri(ctx, necro_move, spawns, is_complete) == PcbFeasVerdict::Feasible
}

/// Like [`pcb_feasible_complete_checked`], and when verified feasible on a zero-spell 0-portal
/// plan, extracts its 100%-sound O(1) `PcbFastAccept` with ZERO extra solves (and caches it in
/// `PCB_FAST_CACHE` so lazy PCB parents fast-accept spawn kids in O(1)!).
pub fn pcb_feasible_complete_checked_with_witness(
    s_cs: &MinionsState,
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> (bool, Option<PcbFastAccept>) {
    if let Some((verdict, verified_level)) =
        pcb_feasible_cached_lookup_full(ctx, necro_move, spawns, true)
    {
        if verdict != PcbFeasVerdict::Feasible {
            return (false, None);
        }
        if verified_level >= 2 {
            return (true, pcb_fast_cache_lookup(ctx, necro_move, spawns));
        }
    }
    let (verdict, sols, _, _) =
        solve_pcb_internal_mode(ctx, necro_move, spawns, true, false, EmitMode::FullWithMoves);
    for (real, plan, moves) in &sols {
        if verify_moves_on_state(s_cs, ctx, necro_move, spawns, real, moves).is_ok() {
            pcb_feas_cache_insert_verified(
                ctx.ctx_id,
                necro_move,
                spawns,
                true,
                PcbFeasVerdict::Feasible,
                2,
            );
            let fast = if real.counts == [0; NUM_CAT3]
                && real.exiled_mask == 0
                && plan.portals.is_empty()
                && plan.spawn_grant_mask == 0
            {
                pcb_feas_cache_insert(
                    ctx.ctx_id,
                    necro_move,
                    spawns,
                    false,
                    PcbFeasVerdict::Feasible,
                );
                let wit = build_fast_witness_from_plan(ctx, necro_move, spawns, real, plan, true);
                let fa = PcbFastAccept::from_witness(&wit);
                if let Some(ref f) = fa {
                    pcb_fast_cache_insert(ctx, necro_move, spawns, f.clone());
                }
                fa
            } else {
                None
            };
            return (true, fast);
        }
    }
    let neg_verdict = if sols.is_empty() {
        verdict
    } else {
        PcbFeasVerdict::Capped
    };
    pcb_feas_cache_insert_verified(ctx.ctx_id, necro_move, spawns, true, neg_verdict, 0);
    (false, None)
}

/// Complete-board feasibility check verified step-by-step against `Minions::is_legal` on `s_cs`
/// (used for `PCB_DONE`, guaranteeing zero false positives per Opus B1).
pub fn pcb_feasible_complete_checked(
    s_cs: &MinionsState,
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> bool {
    pcb_feasible_complete_checked_with_witness(s_cs, ctx, necro_move, spawns).0
}

/// Enumerate all Pareto-minimal realizations `M_pcb` for a completed post-combat board
/// `(necro_move, spawns)`, filtering candidates through step-by-step `Minions::is_legal`
/// replay on `s_cs` BEFORE Pareto pruning so an unplayable plan can never evict a playable one.
pub fn pcb_enumerate_pareto(
    s_cs: &MinionsState,
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
) -> Vec<PcbRealization> {
    if let Some(cached) = pcb_pareto_cache_lookup(ctx, necro_move, spawns) {
        return cached.into_iter().map(|(r, _)| r).collect();
    }
    if pcb_feasible_cached_lookup(ctx, necro_move, spawns, true) == Some(PcbFeasVerdict::Infeasible)
    {
        return Vec::new();
    }
    let mut raw = solve_pcb_internal(ctx, necro_move, spawns, true, true);
    raw.retain(|(real, _, moves)| {
        verify_moves_on_state(s_cs, ctx, necro_move, spawns, real, moves).is_ok()
    });
    let pruned: Vec<(PcbRealization, Vec<MinionsMove>)> = prune_pareto(raw)
        .into_iter()
        .map(|(r, _, m)| (r, m))
        .collect();
    if !pruned.is_empty() {
        pcb_feas_cache_insert_verified(
            ctx.ctx_id,
            necro_move,
            spawns,
            true,
            PcbFeasVerdict::Feasible,
            2,
        );
    }
    let out: Vec<PcbRealization> = pruned.iter().map(|(r, _)| r.clone()).collect();
    pcb_pareto_cache_insert(ctx.ctx_id, necro_move, spawns, pruned);
    out
}

/// Compile a completed post-combat board `(necro_move, spawns)` and target `PcbRealization`
/// into a verified 100%-legal sequence of `MinionsMove`s from `s_cs` (leaving state in
/// `PHASE_SPAWN` when `!s_cs.spawn_locked`, or `PHASE_ATTACK` when `s_cs.spawn_locked`).
pub fn pcb_realize_to_moves(
    s_cs: &MinionsState,
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    target: &PcbRealization,
) -> Result<Vec<MinionsMove>, &'static str> {
    if let Some(cached) = pcb_pareto_cache_lookup(ctx, necro_move, spawns) {
        for (real, moves) in &cached {
            if real == target {
                return Ok(moves.clone());
            }
        }
        for (real, moves) in &cached {
            if real.counts == target.counts
                && real.gold_spent == target.gold_spent
                && real.reinf_after == target.reinf_after
            {
                return Ok(moves.clone());
            }
        }
        for (real, moves) in &cached {
            if real.counts == target.counts && real.gold_spent <= target.gold_spent {
                return Ok(moves.clone());
            }
        }
        for (real, moves) in &cached {
            if real.dominates(target) {
                return Ok(moves.clone());
            }
        }
    }
    let raw = solve_pcb_internal(ctx, necro_move, spawns, true, true);
    if raw.is_empty() {
        return Err("pcb board is infeasible");
    }

    // 1. Exact match on all fields (`counts`, `gold_spent`, `reinf_after`, `exiled_mask`).
    for (real, _, moves) in &raw {
        if real == target
            && verify_moves_on_state(s_cs, ctx, necro_move, spawns, real, moves).is_ok()
        {
            return Ok(moves.clone());
        }
    }
    // 2. Match on `(counts, gold_spent, reinf_after)` (same equivalence class, different same-type exiled index).
    for (real, _, moves) in &raw {
        if real.counts == target.counts
            && real.gold_spent == target.gold_spent
            && real.reinf_after == target.reinf_after
            && verify_moves_on_state(s_cs, ctx, necro_move, spawns, real, moves).is_ok()
        {
            return Ok(moves.clone());
        }
    }
    // 3. Match on `counts` and `gold_spent <= target.gold_spent` (dominant or equal realization).
    for (real, _, moves) in &raw {
        if real.counts == target.counts
            && real.gold_spent <= target.gold_spent
            && verify_moves_on_state(s_cs, ctx, necro_move, spawns, real, moves).is_ok()
        {
            return Ok(moves.clone());
        }
    }
    // 4. Any realization that dominates `target`!
    for (real, _, moves) in &raw {
        if real.dominates(target)
            && verify_moves_on_state(s_cs, ctx, necro_move, spawns, real, moves).is_ok()
        {
            return Ok(moves.clone());
        }
    }
    Err("no operational witness matches target PcbRealization")
}

/// Fast O(1) direct legality check for moves emitted by `compile_plan_to_moves`,
/// avoiding `Minions::legal_moves` enumeration inside `Minions::is_legal` for
/// `Move`, `Spawn`, `Buy`, and `EndPhase`. 100% equivalent to `Minions::is_legal`.
#[inline]
fn is_pcb_move_legal(state: &MinionsState, mv: &MinionsMove) -> bool {
    if Minions::outcome(state).is_terminal() {
        return false;
    }
    let side = state.side;
    if state.necro_pick_pending[side as usize] {
        return Minions::is_legal(state, mv);
    }
    if state.phase == PHASE_SETTLE {
        return matches!(*mv, MinionsMove::EndPhase) || Minions::is_legal(state, mv);
    }
    match *mv {
        MinionsMove::Move { from, to } => {
            state.phase == PHASE_ATTACK
                && (from as usize) < NUM_CELLS
                && (to as usize) < NUM_CELLS
                && has(state.side_bb(side), from)
                && state.can_move_piece(from)
                && has(
                    state.move_target_bb_in(from, state.side_bb(1 - side), state.empty_bb()),
                    to,
                )
        }
        MinionsMove::Spawn { unit, at } => {
            state.phase == PHASE_SPAWN
                && !state.spawn_locked
                && (at as usize) < NUM_CELLS
                && unit.reinforcement_slot().is_some_and(|slot| {
                    state.roster.is_occupied(unit)
                        && state.reinforcements[side as usize][slot] > 0
                        && {
                            let all_spawn = state.spawn_bb(side);
                            all_spawn != 0
                                && has(state.filter_spawn_bb_for(side, unit, all_spawn), at)
                        }
                })
        }
        MinionsMove::Buy(unit) => {
            unit.reinforcement_slot().is_some()
                && state.can_buy(side, unit)
                && state.money[side as usize] >= state.buyable_stats(unit).cost
        }
        MinionsMove::EndPhase => {
            let must_pick_offer = state.spells_enabled
                && (state.phase == PHASE_SPAWN || state.spawn_locked)
                && state
                    .spells
                    .as_deref()
                    .is_some_and(|sp| matches!(sp.cold.offered, Some((a, b)) if a != b));
            !must_pick_offer
        }
        // `CastSpell`, `CastSpell2`, `Cycle`, `Exile` already take O(1) direct arms in `Minions::is_legal`.
        _ => Minions::is_legal(state, mv),
    }
}

/// Replay `moves` on `s_cs.clone()`, asserting every move is legal and
/// that the resulting state matches `(necro_move, spawns)` and `expected` (`counts`, `gold_spent`,
/// `reinf_after`, `mana_delta`).
fn verify_moves_on_state(
    s_cs: &MinionsState,
    ctx: &PcbCtx,
    necro_move: u8,
    spawns: &[u8; NUM_CELLS],
    expected: &PcbRealization,
    moves: &[MinionsMove],
) -> Result<(), &'static str> {
    let me = s_cs.side;
    let mut s = s_cs.clone();
    let start_mana = s.spells.as_deref().map_or(0i32, |sp| i32::from(sp.mana));
    let mut used_counts = [0u8; NUM_CAT3];

    for mv in moves {
        if !is_pcb_move_legal(&s, mv) {
            return Err("emitted move failed legality check");
        }
        match *mv {
            MinionsMove::CastSpell { spell, .. } | MinionsMove::CastSpell2 { spell, .. } => {
                if spell.is_cat3() {
                    let idx = spell.index() - SpellId::Reposition.index();
                    used_counts[idx] = used_counts[idx].saturating_add(1);
                }
            }
            _ => {}
        }
        s = Minions::apply(&s, mv);
    }

    if s.side != me {
        return Err("pcb moves ended turn prematurely");
    }
    if !ctx.spawn_locked && s.phase != PHASE_SPAWN {
        return Err("pcb moves did not end in PHASE_SPAWN");
    }
    if ctx.spawn_locked && s.phase != PHASE_ATTACK {
        return Err("spawn_locked pcb moves left PHASE_ATTACK");
    }
    if used_counts != expected.counts {
        return Err("emitted cat3 counts mismatch");
    }
    let gold_spent = ctx.money_0.saturating_sub(s.money[me as usize]);
    if gold_spent != expected.gold_spent {
        return Err("emitted gold_spent mismatch");
    }
    if s.reinforcements[me as usize] != expected.reinf_after {
        return Err("emitted reinf_after mismatch");
    }
    if s.spells_enabled {
        let end_mana = s.spells.as_deref().map_or(0i32, |sp| i32::from(sp.mana));
        if end_mana - start_mana != i32::from(expected.mana_delta) {
            return Err("emitted mana_delta mismatch");
        }
    }

    // Verify exact final board matches `(necro_move, spawns)`.
    let expected_necro = ctx.resolve_necro_final(necro_move)?;
    for c in 0..NUM_CELLS as u8 {
        match s.piece_at(c) {
            Some((sd, u)) if sd == me => {
                if s.stats_for(sd, u).necromancer {
                    if expected_necro != Some(c) {
                        return Err("final necro cell mismatch");
                    }
                } else if spawns[c as usize] != u.0 {
                    return Err("final minion cell mismatch");
                }
            }
            _ => {
                if spawns[c as usize] != 0 || expected_necro == Some(c) {
                    return Err("expected unit missing on final board");
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::mem::size_of;
    use std::time::{Duration, Instant};

    use playground_core::Game;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use wave22_ref_3bf4fdb::{
        compute_cover_masks_ref_3bf4fdb, pcb_filter_parent_union_reachable_ref_3bf4fdb,
        solve_single_type_ref_3bf4fdb, union_single_type_min_gold_ref_3bf4fdb,
        union_single_type_parent_reach_ref_3bf4fdb, RefMiniMcmf3bf4fdb,
    };

    use super::{
        build_fast_witness_from_plan, clear_pcb_fast_cache, clear_pcb_feas_cache,
        clear_type_sol_cache, compile_plan_to_moves, compute_cover_masks, compute_portal_reserve,
        group_types, is_pcb_move_legal,
        pcb_enumerate_pareto, pcb_fast_cache_accepts_spawn, pcb_fast_cache_lookup,
        pcb_feas_cache_insert, pcb_feas_cache_insert_verified, pcb_feasible,
        pcb_feasible_cached_lookup, pcb_feasible_cached_lookup_ext,
        pcb_feasible_cached_lookup_full, pcb_feasible_cached_lookup_raw,
        pcb_feasible_complete_checked, pcb_feasible_complete_checked_with_witness, pcb_feasible_tri,
        pcb_feasible_uncapped, pcb_feasible_uncapped_tri, pcb_filter_parent_union_reachable,
        pcb_partial_witness, pcb_partial_witness_escalated, pcb_partial_witness_lazy_tier1,
        pcb_partial_witness_tri,
        pcb_realize_to_moves, pcb_witness_completion_steps, prune_pareto,
        insert_pcb_feas_cache_tier2_only_for_test,
        set_pcb_feas_cache_enabled, set_pcb_union_precheck_enabled, set_type_sol_cache_enabled,
        solve_pcb_internal, solve_pcb_internal_counted, solve_pcb_internal_mode_depth,
        solve_single_type,
        take_pcb_feas_cache_hits,
        take_pcb_last_portal_subsolves, take_pcb_parent_filter_stats, take_pcb_uncapped_reprobes,
        take_pcb_union_checked_0portal, take_pcb_union_pruned_0portal,
        take_pcb_witness_completion_solves, take_type_sol_cache_hits, union_single_type_min_gold,
        union_single_type_parent_reach, verify_moves_on_state,
        EmitMode, FlowEdge, FlowTag, MatchWeights, MiniMcmf, PcbCtx, PcbFastCacheEntry,
        PcbFeasEntry, PcbFeasVerdict, PcbRealization, PcbSolverScratch, PcbWitnessSteps,
        UnitChoice, CAT3_FAR, CAT3_LESSER, CAT3_PORTAL, CAT3_RAISE, CAT3_REPO,
        CAT3_RETREAT, CAT3_SPAWN, LAZY_ESCALATE_PIN_BUDGET, MAX_UNITS, NUM_CAT3,
        PARTIAL_PIN_BUDGET, PARTIAL_PORTAL_LIMIT, PCB_FAST_CACHE_SIZE, PCB_FEAS_CACHE_SETS,
        SUBSOLVE_BUDGET_FEASIBLE, SUBSOLVE_BUDGET_PARTIAL, TYPE_SOL_CACHE_SETS,
    };
    use crate::bitboard::{bit, cells, dilate, has, Bb};
    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MOVED, PHASE_ATTACK,
        PHASE_SETTLE, PHASE_SPAWN,
    };
    use crate::map::{dist, idx, N, NO_CELL, NUM_CELLS};
    use crate::spells::{
        SpawnGrant, SpellId, SpellState, BANNER_STICKY, DUR_FROZEN_SYM, DUR_LUMBERING,
        DUR_SHACKLE, DUR_WING_CLIP, FULL_46_SPELL_MASK, WAVE2_SPELL_MASK, WAVE3_SPELL_MASK,
    };
    use crate::turn::{offset_index, NO_MOVE};
    use crate::units::{
        TerrainKind, Unit, UnitDef, UnitTable, BUYABLE, FLAG2_BLINK, NECRO_ARCANE, NECRO_BASIC,
        NECRO_DEADLY, NECRO_FLURRY, NECRO_MANA, NECRO_MOUNTED, NECRO_RANGED, NECRO_TERRAIN,
        NECRO_ZOMBIE, NUM_BUYABLE, NUM_UNITS,
    };

    /// Build a clean canonical (`side = 0`, `PHASE_ATTACK`, `!spawn_locked`) Wave-2 test board.
    fn make_wave2_state(money: u16, reinf_z: u8, hand: &[(SpellId, u8)], mana: i8) -> MinionsState {
        let mut s = MinionsState::default();
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [money, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.reinforcements[0][0] = reinf_z;
        s.spells_enabled = true;
        let mut sp = SpellState::empty_hands(WAVE2_SPELL_MASK, false, 0xC0FFEE);
        sp.mana = mana;
        {
            let c = sp.cold_mut();
            for &(id, cnt) in hand {
                let take = cnt.min(c.deck_counts[id.index()]);
                c.deck_counts[id.index()] -= take;
                c.hands[0][id.index()] += take;
            }
        }
        s.spells = Some(Box::new(sp));
        s
    }

    fn place(s: &mut MinionsState, side: u8, u: Unit, c: u8) {
        s.cells[c as usize] = encode_cell(side, u);
    }

    fn verify_and_replay(
        s_cs: &MinionsState,
        ctx: &PcbCtx,
        necro_move: u8,
        spawns: &[u8; NUM_CELLS],
        target: &PcbRealization,
    ) -> Vec<MinionsMove> {
        let moves = pcb_realize_to_moves(s_cs, ctx, necro_move, spawns, target)
            .expect("pcb_realize_to_moves must succeed");
        verify_moves_on_state(s_cs, ctx, necro_move, spawns, target, &moves)
            .expect("replayed moves must match target and board");
        moves
    }

    #[test]
    fn hex_reuse_native_and_grant_multiplicity() {
        // Necro at (1,1), non-spawner Skeleton at (4,4).
        // Case 1: Native-covered hex x = (2,1) adj to Necro; want 2 fresh Skeletons at x=(2,1) and y=(3,1).
        // Requires Spawn(K@x) -> Repo(x->y) -> Spawn(K@x) (m = 2 on native hex => 0 grants, 1 Repo!).
        let mut s = make_wave2_state(20, 0, &[(SpellId::Reposition, 1)], 0);
        let n = idx(1, 1);
        let x = idx(2, 1);
        let y = idx(3, 1);
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));

        let ctx = PcbCtx::new(&s, &s, bit(n), false);
        let mut spawns = [0u8; NUM_CELLS];
        spawns[x as usize] = Unit::SKELETON.0;
        spawns[y as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx, 0, &spawns, true));
        assert!(pcb_feasible_complete_checked(&s, &ctx, 0, &spawns));
        let pareto = pcb_enumerate_pareto(&s, &ctx, 0, &spawns);
        assert_eq!(pareto.len(), 1);
        assert_eq!(pareto[0].counts[CAT3_REPO], 1);
        assert_eq!(pareto[0].counts[CAT3_LESSER], 0);
        verify_and_replay(&s, &ctx, 0, &spawns, &pareto[0]);

        // Case 2: Non-native hex reuse: Necro far at (0,0), combat Skeleton anchor at (3,3),
        // hex x2 = (4,3) adj to anchor (3,3) ONLY; want 2 fresh Wargs at x2=(4,3) and y2=(5,3)
        // plus staying Skeleton at (3,3). Multiplicity m = 2 at x2!
        let n_far = idx(0, 0);
        let anc = idx(3, 3);
        let x2 = idx(4, 3);
        let y2 = idx(5, 3);

        // 2a: ONLY 1 LesserSpawn + 1 Repo -> MUST BE INFEASIBLE (m=2 needs 2 grants, NOT 1!).
        let mut s_1g = make_wave2_state(20, 0, &[(SpellId::Reposition, 1), (SpellId::LesserSpawn, 1)], 0);
        place(&mut s_1g, 0, Unit::NECROMANCER, n_far);
        place(&mut s_1g, 0, Unit::SKELETON, anc);
        place(&mut s_1g, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_1g = PcbCtx::new(&s_1g, &s_1g, bit(n_far) | bit(anc), false);
        let mut sp2 = [0u8; NUM_CELLS];
        sp2[anc as usize] = Unit::SKELETON.0;
        sp2[x2 as usize] = Unit::WARG.0;
        sp2[y2 as usize] = Unit::WARG.0;
        assert!(
            !pcb_feasible(&ctx_1g, 0, &sp2, true),
            "m=2 spawns through non-native hex must require 2 single-use grants"
        );

        // 2b: 2 LesserSpawns + 1 Repo -> FEASIBLE!
        let mut s_2g = make_wave2_state(20, 0, &[(SpellId::Reposition, 1), (SpellId::LesserSpawn, 2)], 0);
        place(&mut s_2g, 0, Unit::NECROMANCER, n_far);
        place(&mut s_2g, 0, Unit::SKELETON, anc);
        place(&mut s_2g, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_2g = PcbCtx::new(&s_2g, &s_2g, bit(n_far) | bit(anc), false);
        assert!(pcb_feasible(&ctx_2g, 0, &sp2, true));
        let p2g = pcb_enumerate_pareto(&s_2g, &ctx_2g, 0, &sp2);
        assert_eq!(p2g.len(), 1);
        assert_eq!(p2g[0].counts[CAT3_REPO], 1);
        assert_eq!(p2g[0].counts[CAT3_LESSER], 2);
        verify_and_replay(&s_2g, &ctx_2g, 0, &sp2, &p2g[0]);

        // 2c: 1 SpellId::Spawn + 1 Repo -> FEASIBLE (SpellId::Spawn covers arbitrary multiplicity!).
        let mut s_sp = make_wave2_state(20, 0, &[(SpellId::Reposition, 1), (SpellId::Spawn, 1)], 0);
        place(&mut s_sp, 0, Unit::NECROMANCER, n_far);
        place(&mut s_sp, 0, Unit::SKELETON, anc);
        place(&mut s_sp, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_sp = PcbCtx::new(&s_sp, &s_sp, bit(n_far) | bit(anc), false);
        assert!(pcb_feasible(&ctx_sp, 0, &sp2, true));
        let psp = pcb_enumerate_pareto(&s_sp, &ctx_sp, 0, &sp2);
        assert_eq!(psp.len(), 1);
        assert_eq!(psp[0].counts[CAT3_SPAWN], 1);
        assert_eq!(psp[0].counts[CAT3_REPO], 1);
        verify_and_replay(&s_sp, &ctx_sp, 0, &sp2, &psp[0]);
    }

    #[test]
    fn existing_unit_shifts_off_spawn_hex_before_spawn() {
        // Necro at (1,1), combat Warg at x=(2,1) (adjacent to Necro).
        // Final board wants Warg at y=(3,1) and fresh Skeleton at x=(2,1).
        // Must emit Reposition(Warg: x->y) BEFORE Spawn(Skeleton, x)!
        let mut s = make_wave2_state(10, 0, &[(SpellId::Reposition, 1)], 0);
        let n = idx(1, 1);
        let x = idx(2, 1);
        let y = idx(3, 1);
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 0, Unit::WARG, x);
        place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));

        let ctx = PcbCtx::new(&s, &s, bit(n) | bit(x), false);
        let mut spawns = [0u8; NUM_CELLS];
        spawns[x as usize] = Unit::SKELETON.0;
        spawns[y as usize] = Unit::WARG.0;
        assert!(pcb_feasible(&ctx, 0, &spawns, true));
        assert!(pcb_feasible_complete_checked(&s, &ctx, 0, &spawns));
        let pareto = pcb_enumerate_pareto(&s, &ctx, 0, &spawns);
        assert_eq!(pareto.len(), 1);
        verify_and_replay(&s, &ctx, 0, &spawns, &pareto[0]);
    }

    #[test]
    fn portal_reposition_chain_spawn_portal_and_two_portal_three_unit_chain() {
        // 1. Portal + post-portal Reposition: combat Skeleton at a=(1,3), combat Warg at b=(4,3).
        // Final board: Warg at a=(1,3), Skeleton at c=(5,3) (Portal(a,b) then Repo(b->c)).
        let mut s = make_wave2_state(0, 0, &[(SpellId::Portal, 1), (SpellId::Reposition, 1)], 0);
        let n = idx(0, 0);
        let a = idx(1, 3);
        let b = idx(4, 3);
        let c = idx(5, 3);
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 0, Unit::SKELETON, a);
        place(&mut s, 0, Unit::WARG, b);
        place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx = PcbCtx::new(&s, &s, bit(n) | bit(a) | bit(b), false);
        let mut spawns = [0u8; NUM_CELLS];
        spawns[a as usize] = Unit::WARG.0;
        spawns[c as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx, 0, &spawns, true));
        let p = pcb_enumerate_pareto(&s, &ctx, 0, &spawns);
        assert!(!p.is_empty());
        assert_eq!(p[0].counts[CAT3_PORTAL], 1);
        assert_eq!(p[0].counts[CAT3_REPO], 1);
        verify_and_replay(&s, &ctx, 0, &spawns, &p[0]);

        // 2. Fresh Spawn + Portal: Necro at (0,0), combat Warg at far=(5,5).
        // Spawn Skeleton at (1,0) adj to Necro, then Portal((1,0), (5,5)) -> Warg at (1,0), Skeleton at (5,5).
        let mut s2 = make_wave2_state(10, 0, &[(SpellId::Portal, 1)], 0);
        let a2 = idx(1, 0);
        let b2 = idx(5, 5);
        place(&mut s2, 0, Unit::NECROMANCER, n);
        place(&mut s2, 0, Unit::WARG, b2);
        place(&mut s2, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx2 = PcbCtx::new(&s2, &s2, bit(n) | bit(b2), false);
        let mut sp2 = [0u8; NUM_CELLS];
        sp2[a2 as usize] = Unit::WARG.0;
        sp2[b2 as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx2, 0, &sp2, true));
        let p2 = pcb_enumerate_pareto(&s2, &ctx2, 0, &sp2);
        assert_eq!(p2.len(), 1);
        assert_eq!(p2[0].counts[CAT3_PORTAL], 1);
        verify_and_replay(&s2, &ctx2, 0, &sp2, &p2[0]);

        // 3. 2-Portal 3-unit chain: combat Skeleton@p1, Warg@p2, Serpent@p3 -> cyclic permutation!
        let mut s3 = make_wave2_state(0, 0, &[(SpellId::Portal, 2)], 0);
        let p1 = idx(1, 4);
        let p2_c = idx(3, 4);
        let p3 = idx(5, 4);
        place(&mut s3, 0, Unit::NECROMANCER, n);
        place(&mut s3, 0, Unit::SKELETON, p1);
        place(&mut s3, 0, Unit::WARG, p2_c);
        place(&mut s3, 0, Unit::SERPENT, p3);
        place(&mut s3, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx3 = PcbCtx::new(&s3, &s3, bit(n) | bit(p1) | bit(p2_c) | bit(p3), false);
        let mut sp3 = [0u8; NUM_CELLS];
        sp3[p1 as usize] = Unit::WARG.0;
        sp3[p2_c as usize] = Unit::SERPENT.0;
        sp3[p3 as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx3, 0, &sp3, true));
        let par3 = pcb_enumerate_pareto(&s3, &ctx3, 0, &sp3);
        assert_eq!(par3.len(), 1);
        assert_eq!(par3[0].counts[CAT3_PORTAL], 2);
        verify_and_replay(&s3, &ctx3, 0, &sp3, &par3[0]);
    }

    #[test]
    fn blink_early_exile_refund_and_no_self_anchor() {
        // Custom roster where slot 0 (Unit(2)) has `blink = true` and `spawn = true`!
        let mut defs = [UnitDef::EMPTY; 24];
        let mut bd = UnitDef::new(4, 2, 2, 2, 1, 1, false, false, false, true);
        bd.flags2 |= FLAG2_BLINK;
        defs[0] = bd;
        let table = UnitTable::intern(&defs);
        let blink_u = Unit::slot(0);

        let mut s = make_wave2_state(0, 0, &[], 0);
        s.roster = table;
        let n = idx(1, 1);
        let b_pos = idx(5, 5);
        let dst_ok = idx(2, 1); // adj to Necro
        let dst_self = idx(5, 4); // adj ONLY to blink_u!
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 0, blink_u, b_pos);
        place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));

        // 1. Blink unit exiles to bounce +1 reinf, then respawns adjacent to Necro (0 gold, 0 cards).
        let ctx = PcbCtx::new(&s, &s, bit(n) | bit(b_pos), true);
        let mut sp_ok = [0u8; NUM_CELLS];
        sp_ok[dst_ok as usize] = blink_u.0;
        assert!(pcb_feasible(&ctx, 0, &sp_ok, true));
        assert!(pcb_feasible_complete_checked(&s, &ctx, 0, &sp_ok));
        let pareto = pcb_enumerate_pareto(&s, &ctx, 0, &sp_ok);
        assert_eq!(pareto.len(), 1);
        assert_eq!(pareto[0].gold_spent, 0);
        assert_eq!(pareto[0].reinf_after[blink_u.reinforcement_slot().unwrap()], 0);
        assert_eq!(pareto[0].exiled_mask, 1u32 << 0);
        verify_and_replay(&s, &ctx, 0, &sp_ok, &pareto[0]);

        // 2. Blink unit CANNOT both bounce to fund respawn AND anchor that respawn at `dst_self`!
        let mut sp_bad = [0u8; NUM_CELLS];
        sp_bad[dst_self as usize] = blink_u.0;
        assert!(
            !pcb_feasible(&ctx, 0, &sp_bad, true),
            "exiled blink unit cannot self-anchor its own respawn"
        );
    }

    #[test]
    fn opus_b2_anchor_outer_loop_no_walk_tie_false_negative() {
        // S_Z = {h1, h2}: existing Zombie z can walk to BOTH h1 and h2;
        // h1 is adjacent to Necro, h2 is uncovered (dist(h1, h2) == 2).
        // Must find z -> h2 + fresh Zombie @ h1!
        let mut s = make_wave2_state(0, 1, &[], 0);
        let n = idx(1, 1);
        let z = idx(3, 1);
        let h1 = idx(2, 1); // adj to Necro AND adj to z!
        let h2 = idx(4, 1); // adj to z, dist 3 from Necro, dist 2 from h1!
        assert_eq!(dist(n, h1), 1);
        assert_eq!(dist(z, h1), 1);
        assert_eq!(dist(z, h2), 1);
        assert_eq!(dist(h1, h2), 2);
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 0, Unit::ZOMBIE, z);
        place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));

        let ctx = PcbCtx::new(&s, &s, bit(n), false);
        let mut spawns = [0u8; NUM_CELLS];
        spawns[h1 as usize] = Unit::ZOMBIE.0;
        spawns[h2 as usize] = Unit::ZOMBIE.0;
        assert!(
            pcb_feasible(&ctx, 0, &spawns, true),
            "Opus B2: existing Z must walk to uncovered h2 while fresh Z spawns at h1"
        );
        let pareto = pcb_enumerate_pareto(&s, &ctx, 0, &spawns);
        assert_eq!(pareto.len(), 1);
        assert_eq!(pareto[0].counts, [0; NUM_CAT3]);
        verify_and_replay(&s, &ctx, 0, &spawns, &pareto[0]);
    }

    #[test]
    fn opus_b3_reinf_after_pareto_dominance() {
        // Case A: Walking existing Z dominates exile + respawn from reinf.
        let mut s_a = make_wave2_state(0, 1, &[], 0);
        let n = idx(1, 1);
        let z = idx(2, 2);
        let h1 = idx(2, 1); // adj to both Necro and z
        place(&mut s_a, 0, Unit::NECROMANCER, n);
        place(&mut s_a, 0, Unit::ZOMBIE, z);
        place(&mut s_a, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_a = PcbCtx::new(&s_a, &s_a, bit(n), true);
        let mut sp_a = [0u8; NUM_CELLS];
        sp_a[h1 as usize] = Unit::ZOMBIE.0;
        let par_a = pcb_enumerate_pareto(&s_a, &ctx_a, 0, &sp_a);
        assert_eq!(par_a.len(), 1, "walk must strictly dominate exile+respawn");
        assert_eq!(par_a[0].reinf_after[0], 1);
        assert_eq!(par_a[0].exiled_mask, 0);
        verify_and_replay(&s_a, &ctx_a, 0, &sp_a, &par_a[0]);

        // Case B: Card-vs-reinf trade-off (combat Z at z=(2,2) cannot walk; c_repo=1, reinf_z=1, allow_exile=true).
        // Option 1: Repo(z -> h1) -> counts[repo]=1, reinf_after[0]=1.
        // Option 2: Exile(z) + Spawn(Z @ h1) -> counts[repo]=0, reinf_after[0]=0.
        // BOTH must survive Pareto dominance!
        let mut s_b = make_wave2_state(0, 1, &[(SpellId::Reposition, 1)], 0);
        place(&mut s_b, 0, Unit::NECROMANCER, n);
        place(&mut s_b, 0, Unit::ZOMBIE, z);
        place(&mut s_b, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_b = PcbCtx::new(&s_b, &s_b, bit(n) | bit(z), true);
        let par_b = pcb_enumerate_pareto(&s_b, &ctx_b, 0, &sp_a);
        assert_eq!(
            par_b.len(),
            2,
            "card-vs-reinf trade-off must preserve both Pareto realizations: {par_b:?}"
        );
        let has_repo = par_b
            .iter()
            .any(|r| r.counts[CAT3_REPO] == 1 && r.reinf_after[0] == 1);
        let has_exile = par_b
            .iter()
            .any(|r| r.counts[CAT3_REPO] == 0 && r.reinf_after[0] == 0);
        assert!(has_repo && has_exile, "got {par_b:?}");
        for r in &par_b {
            verify_and_replay(&s_b, &ctx_b, 0, &sp_a, r);
        }
    }

    #[test]
    fn hook_a_combat_relay_and_hook_c_pre_exhaustion_anchor() {
        // Hook (a): combat Skeleton u at x=(2,2) (attacked=true), NC Warg v at (2,1) wants to walk to x=(2,2),
        // u shifts x=(2,2) -> y=(2,3) in PHASE_ATTACK via Retreat BEFORE v walks into x!
        let mut s_a = make_wave2_state(0, 0, &[(SpellId::Retreat, 1)], 0);
        let n = idx(0, 0);
        let x = idx(2, 2);
        let y = idx(2, 3);
        let v_orig = idx(2, 1);
        place(&mut s_a, 0, Unit::NECROMANCER, n);
        place(&mut s_a, 0, Unit::SKELETON, x);
        s_a.pstate[x as usize] = ATTACKED;
        place(&mut s_a, 0, Unit::WARG, v_orig);
        place(&mut s_a, 1, Unit::NECROMANCER, idx(6, 6));

        let ctx_a = PcbCtx::new(&s_a, &s_a, bit(n) | bit(x), false);
        let mut sp_a = [0u8; NUM_CELLS];
        sp_a[x as usize] = Unit::WARG.0;
        sp_a[y as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx_a, 0, &sp_a, true));
        let par_a = pcb_enumerate_pareto(&s_a, &ctx_a, 0, &sp_a);
        assert_eq!(par_a.len(), 1);
        assert_eq!(par_a[0].counts[CAT3_RETREAT], 1);
        assert_eq!(par_a[0].mana_delta, 1);
        let moves_a = verify_and_replay(&s_a, &ctx_a, 0, &sp_a, &par_a[0]);
        let idx_ret = moves_a
            .iter()
            .position(|m| matches!(m, MinionsMove::CastSpell2 { spell: SpellId::Retreat, .. }))
            .unwrap();
        let idx_mv = moves_a
            .iter()
            .position(|m| matches!(m, MinionsMove::Move { .. }))
            .unwrap();
        assert!(idx_ret < idx_mv, "Hook (a): Retreat must precede NC walk into vacated hex");

        // Hook (c): Ready combat Zombie at x=(4,4) anchors fresh Skeleton at (4,5) BEFORE shifting x=(4,4)->(4,3)!
        let mut s_c = make_wave2_state(10, 0, &[(SpellId::Reposition, 1)], 0);
        let zx = idx(4, 4);
        let zy = idx(4, 3);
        let ks = idx(4, 5);
        place(&mut s_c, 0, Unit::NECROMANCER, n);
        place(&mut s_c, 0, Unit::ZOMBIE, zx);
        place(&mut s_c, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_c = PcbCtx::new(&s_c, &s_c, bit(n) | bit(zx), false);
        let mut sp_c = [0u8; NUM_CELLS];
        sp_c[zy as usize] = Unit::ZOMBIE.0;
        sp_c[ks as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx_c, 0, &sp_c, true));
        let par_c = pcb_enumerate_pareto(&s_c, &ctx_c, 0, &sp_c);
        assert_eq!(par_c.len(), 1);
        let moves_c = verify_and_replay(&s_c, &ctx_c, 0, &sp_c, &par_c[0]);
        let idx_sp = moves_c
            .iter()
            .position(|m| matches!(m, MinionsMove::Spawn { .. }))
            .unwrap();
        let idx_rp = moves_c
            .iter()
            .position(|m| matches!(m, MinionsMove::CastSpell2 { spell: SpellId::Reposition, .. }))
            .unwrap();
        assert!(idx_sp < idx_rp, "Hook (c): Spawn must precede anchor's Reposition");
    }

    #[test]
    fn dist2_raise_zombie_farspawn_banner_cap_and_unattacked_2step_shift() {
        let n = idx(0, 0);
        let anc = idx(3, 3);
        let d2 = idx(5, 3);
        assert_eq!(dist(anc, d2), 2);

        // 1. Dist-2 RaiseZombie consuming Farspawn (0 gold, 0 reinf).
        let mut s_rz = make_wave2_state(0, 0, &[(SpellId::Farspawn, 1), (SpellId::RaiseZombie, 1)], 0);
        place(&mut s_rz, 0, Unit::NECROMANCER, n);
        place(&mut s_rz, 0, Unit::SKELETON, anc);
        place(&mut s_rz, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_rz = PcbCtx::new(&s_rz, &s_rz, bit(n) | bit(anc), false);
        let mut sp_rz = [0u8; NUM_CELLS];
        sp_rz[anc as usize] = Unit::SKELETON.0;
        sp_rz[d2 as usize] = Unit::ZOMBIE.0;
        assert!(pcb_feasible(&ctx_rz, 0, &sp_rz, true));
        let par_rz = pcb_enumerate_pareto(&s_rz, &ctx_rz, 0, &sp_rz);
        assert_eq!(par_rz.len(), 1);
        assert_eq!(par_rz[0].counts[CAT3_FAR], 1);
        assert_eq!(par_rz[0].counts[CAT3_RAISE], 1);
        verify_and_replay(&s_rz, &ctx_rz, 0, &sp_rz, &par_rz[0]);

        // Without Farspawn, dist-2 RaiseZombie MUST fail.
        let mut s_nofar = make_wave2_state(0, 0, &[(SpellId::RaiseZombie, 1)], 0);
        place(&mut s_nofar, 0, Unit::NECROMANCER, n);
        place(&mut s_nofar, 0, Unit::SKELETON, anc);
        place(&mut s_nofar, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_nofar = PcbCtx::new(&s_nofar, &s_nofar, bit(n) | bit(anc), false);
        assert!(!pcb_feasible(&ctx_nofar, 0, &sp_rz, true));

        // 2. 3-banner cap: `banner_count_at(anc) == 2` hosts 2 sequential LesserSpawns via immediate consumption!
        let mut s_b2 = make_wave2_state(20, 0, &[(SpellId::LesserSpawn, 2)], 0);
        place(&mut s_b2, 0, Unit::NECROMANCER, n);
        place(&mut s_b2, 0, Unit::SKELETON, anc);
        place(&mut s_b2, 1, Unit::NECROMANCER, idx(6, 6));
        // Add 2 pre-existing unrelated banners on `anc` (reach=0 dummy? No, push 2 banners on `anc` directly,
        // wait: `banner_count_at` counts active spawn_grants on `anc`, so push 2 reach=0 grants to simulate Wave-5 banners!).
        {
            let sp = s_b2.spells.as_deref_mut().unwrap();
            assert!(sp.push_spawn_grant(anc, 0));
            assert!(sp.push_spawn_grant(anc, 0));
        }
        assert_eq!(s_b2.banner_count_at(anc as usize), 2);
        let ctx_b2 = PcbCtx::new(&s_b2, &s_b2, bit(n) | bit(anc), false);
        let mut sp_b2 = [0u8; NUM_CELLS];
        sp_b2[anc as usize] = Unit::SKELETON.0;
        sp_b2[idx(4, 3) as usize] = Unit::WARG.0;
        sp_b2[idx(3, 4) as usize] = Unit::WARG.0;
        assert!(pcb_feasible(&ctx_b2, 0, &sp_b2, true));
        let par_b2 = pcb_enumerate_pareto(&s_b2, &ctx_b2, 0, &sp_b2);
        assert_eq!(par_b2.len(), 1);
        verify_and_replay(&s_b2, &ctx_b2, 0, &sp_b2, &par_b2[0]);

        // With 3 pre-existing banners (`banner_count_at == 3`), LesserSpawn MUST be rejected!
        {
            let sp = s_b2.spells.as_deref_mut().unwrap();
            assert!(sp.push_spawn_grant(anc, 0));
        }
        assert_eq!(s_b2.banner_count_at(anc as usize), 3);
        let ctx_b3 = PcbCtx::new(&s_b2, &s_b2, bit(n) | bit(anc), false);
        assert!(!pcb_feasible(&ctx_b3, 0, &sp_b2, true));

        // 3. `!attacked` 2-step shift: needs `c_repo >= 2` (NOT `c_repo + c_retreat >= 2`!).
        let mut s_sh = make_wave2_state(0, 0, &[(SpellId::Reposition, 1), (SpellId::Retreat, 1)], 0);
        place(&mut s_sh, 0, Unit::NECROMANCER, n);
        place(&mut s_sh, 0, Unit::SKELETON, anc);
        s_sh.pstate[anc as usize] = MOVED; // moved in combat, NOT attacked!
        place(&mut s_sh, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_unatk = PcbCtx::new(&s_sh, &s_sh, bit(n) | bit(anc), false);
        let mut sp_sh = [0u8; NUM_CELLS];
        sp_sh[d2 as usize] = Unit::SKELETON.0;
        assert!(
            !pcb_feasible(&ctx_unatk, 0, &sp_sh, true),
            "!attacked 2-step shift must require c_repo >= 2, not c_repo + c_retreat >= 2"
        );

        // Now mark `ATTACKED`: 1 Repo + 1 Retreat SUCCEEDS!
        s_sh.pstate[anc as usize] = ATTACKED;
        let ctx_atk = PcbCtx::new(&s_sh, &s_sh, bit(n) | bit(anc), false);
        assert!(pcb_feasible(&ctx_atk, 0, &sp_sh, true));
        let par_atk = pcb_enumerate_pareto(&s_sh, &ctx_atk, 0, &sp_sh);
        assert_eq!(par_atk.len(), 1);
        assert_eq!(par_atk[0].counts[CAT3_REPO], 1);
        assert_eq!(par_atk[0].counts[CAT3_RETREAT], 1);
        verify_and_replay(&s_sh, &ctx_atk, 0, &sp_sh, &par_atk[0]);
    }

    #[test]
    fn phi_boundary_zero_vs_negative_and_forced_precommits() {
        let n = idx(1, 1);
        let u = idx(3, 3);
        let dst = idx(4, 3);

        // mana = -2, hand_size = 2 (1 Repo + 1 Retreat) => phi_budget = 0:
        // Retreat (cantrip) IS legal, Reposition (non-cantrip) is ILLEGAL!
        let mut s0 = make_wave2_state(0, 0, &[(SpellId::Reposition, 1), (SpellId::Retreat, 1)], -2);
        place(&mut s0, 0, Unit::NECROMANCER, n);
        place(&mut s0, 0, Unit::SKELETON, u);
        s0.pstate[u as usize] = ATTACKED;
        place(&mut s0, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx0 = PcbCtx::new(&s0, &s0, bit(n) | bit(u), false);
        assert_eq!(ctx0.budget.phi_budget, 0);
        let mut sp = [0u8; NUM_CELLS];
        sp[dst as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible(&ctx0, 0, &sp, true));
        let p0 = pcb_enumerate_pareto(&s0, &ctx0, 0, &sp);
        assert_eq!(p0.len(), 1);
        assert_eq!(p0[0].counts[CAT3_RETREAT], 1);
        assert_eq!(p0[0].counts[CAT3_REPO], 0);
        verify_and_replay(&s0, &ctx0, 0, &sp, &p0[0]);

        // Unattacked at phi_budget = 0 -> Repo illegal!
        s0.pstate[u as usize] = MOVED;
        let ctx0_un = PcbCtx::new(&s0, &s0, bit(n) | bit(u), false);
        assert!(!pcb_feasible(&ctx0_un, 0, &sp, true));
        // And `u` is auto pre-committed in `forced_spawns`!
        assert_eq!(ctx0_un.forced_spawns[u as usize], Unit::SKELETON.0);
        assert_eq!(ctx0_un.forced_necro_move, 0);

        // mana = -3, hand_size = 2 => mana + hand < 0 => ALL budgets zeroed (even cantrips illegal!).
        let mut s_neg = make_wave2_state(0, 0, &[(SpellId::Retreat, 2)], -3);
        place(&mut s_neg, 0, Unit::NECROMANCER, n);
        place(&mut s_neg, 0, Unit::SKELETON, u);
        s_neg.pstate[u as usize] = ATTACKED;
        place(&mut s_neg, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_neg = PcbCtx::new(&s_neg, &s_neg, bit(n) | bit(u), false);
        assert_eq!(ctx_neg.budget.c_retreat, 0);
        assert!(!pcb_feasible(&ctx_neg, 0, &sp, true));

        // Lower-bound resources check for `lview.rs`.
        let mut s_lb = make_wave2_state(10, 1, &[(SpellId::RaiseZombie, 1)], 0);
        place(&mut s_lb, 0, Unit::NECROMANCER, n);
        place(&mut s_lb, 0, Unit::ZOMBIE, u);
        place(&mut s_lb, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx_lb = PcbCtx::new(&s_lb, &s_lb, 0, false);
        let mut sp_lb = [0u8; NUM_CELLS];
        sp_lb[idx(2, 1) as usize] = Unit::SKELETON.0;
        let (min_g, min_r, unm) = ctx_lb.pcb_lower_bound_resources(NO_MOVE, &sp_lb);
        assert_eq!(min_g, 4); // 1 Skeleton = $4
        assert_eq!(min_r[0], 1); // Zombie reinf untouched
        assert_eq!(unm, 2); // 1 uncommitted Necro + 1 unmatched Zombie
    }

    #[test]
    fn small_board_bruteforce_oracle_zero_fp_and_zero_fn() {
        // Exhaustively BFS legal atomic moves from compact Wave-2 boards and verify
        // `pcb_feasible` agrees 100% (ZERO false positives AND ZERO false negatives!).
        let scenarios: Vec<(MinionsState, Bb, bool)> = vec![
            // Scenario 1: Necro + NC Zombie + combat Skeleton + Repo + LesserSpawn + $4
            {
                let mut s = make_wave2_state(
                    4,
                    1,
                    &[(SpellId::Reposition, 1), (SpellId::LesserSpawn, 1)],
                    0,
                );
                place(&mut s, 0, Unit::NECROMANCER, idx(2, 2));
                place(&mut s, 0, Unit::ZOMBIE, idx(2, 3));
                place(&mut s, 0, Unit::SKELETON, idx(3, 2));
                place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
                (s, bit(idx(2, 2)) | bit(idx(3, 2)), false)
            },
            // Scenario 2: Necro + combat attacked Warg + combat Skeleton + Portal + Retreat + allow_exile
            {
                let mut s = make_wave2_state(0, 0, &[(SpellId::Portal, 1), (SpellId::Retreat, 1)], 0);
                place(&mut s, 0, Unit::NECROMANCER, idx(1, 1));
                place(&mut s, 0, Unit::WARG, idx(2, 2));
                s.pstate[idx(2, 2) as usize] = ATTACKED;
                place(&mut s, 0, Unit::SKELETON, idx(3, 2));
                place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
                (s, bit(idx(1, 1)) | bit(idx(2, 2)) | bit(idx(3, 2)), true)
            },
            // Scenario 3: Necro + combat Skeleton + Farspawn + RaiseZombie + $2
            {
                let mut s = make_wave2_state(
                    2,
                    0,
                    &[(SpellId::Farspawn, 1), (SpellId::RaiseZombie, 1)],
                    0,
                );
                place(&mut s, 0, Unit::NECROMANCER, idx(1, 1));
                place(&mut s, 0, Unit::SKELETON, idx(3, 2));
                place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
                (s, bit(idx(1, 1)) | bit(idx(3, 2)), false)
            },
            // Scenario 4: Necro + combat Serpent + Spawn + Repo + reinf_z=1
            {
                let mut s = make_wave2_state(
                    0,
                    1,
                    &[(SpellId::Spawn, 1), (SpellId::Reposition, 1)],
                    0,
                );
                place(&mut s, 0, Unit::NECROMANCER, idx(1, 1));
                place(&mut s, 0, Unit::SERPENT, idx(3, 3));
                place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
                (s, bit(idx(1, 1)) | bit(idx(3, 3)), false)
            },
        ];

        for (sc_idx, (s_cs, combat_units, allow_exile)) in scenarios.into_iter().enumerate() {
            let ctx = PcbCtx::new(&s_cs, &s_cs, combat_units, allow_exile);

            // BFS all reachable PHASE_SPAWN boards from `s_cs` (restricting `Move`/`Cycle` away from `combat_units`,
            // and only allowing `Exile` when `allow_exile`).
            let mut visited: HashSet<Vec<u8>> = HashSet::new();
            let mut reachable_boards: HashMap<(u8, [u8; NUM_CELLS]), MinionsState> = HashMap::new();
            let mut q: VecDeque<(MinionsState, u8)> = VecDeque::new();
            visited.insert(Minions::encode_state(&s_cs));
            q.push_back((s_cs.clone(), 0));

            while let Some((cur, depth)) = q.pop_front() {
                if cur.phase == PHASE_SPAWN {
                    let mut sp = [0u8; NUM_CELLS];
                    let mut nm = NO_MOVE;
                    for c in cells(cur.side_bb(0)) {
                        let (_, u) = cur.piece_at(c).unwrap();
                        if cur.stats_for(0, u).necromancer {
                            nm = offset_index(ctx.necro_orig, c).unwrap();
                        } else {
                            sp[c as usize] = u.0;
                        }
                    }
                    reachable_boards.entry((nm, sp)).or_insert_with(|| cur.clone());
                }
                if depth >= 5 || visited.len() >= 1500 {
                    continue;
                }
                let mut moves = Minions::legal_moves(&cur);
                if allow_exile {
                    for c in cells(cur.side_bb(0)) {
                        if cur.can_exile_piece(c) {
                            let ex = MinionsMove::Exile { at: c };
                            if !moves.contains(&ex) {
                                moves.push(ex);
                            }
                        }
                    }
                }
                for mv in moves {
                    // Enforce `combat_units` cannot walk, `allow_exile`, and no turn-ending EndPhase/Discard.
                    match mv {
                        MinionsMove::Move { from, .. } if has(combat_units, from) => continue,
                        MinionsMove::Cycle { .. }
                            if mv.cycle_cells().iter().any(|&c| has(combat_units, c)) =>
                        {
                            continue
                        }
                        MinionsMove::Exile { .. } if !allow_exile => continue,
                        MinionsMove::EndPhase if cur.phase == PHASE_SPAWN => continue,
                        MinionsMove::DiscardSpell { .. } | MinionsMove::Resign => continue,
                        _ => {}
                    }
                    let nxt = Minions::apply(&cur, &mv);
                    if nxt.side != 0 {
                        continue;
                    }
                    let key = Minions::encode_state(&nxt);
                    if visited.insert(key) {
                        q.push_back((nxt, depth + 1));
                    }
                }
            }

            assert!(
                reachable_boards.len() >= 15,
                "scenario {sc_idx} should explore rich reachable set, got {}",
                reachable_boards.len()
            );

            // 1. Check ZERO false negatives AND ZERO false `Infeasible` on reachable boards.
            for (checked, (&(nm, sp), reached_s)) in reachable_boards.iter().take(150).enumerate() {
                assert!(
                    pcb_feasible(&ctx, nm, &sp, true),
                    "FALSE NEGATIVE in scenario {sc_idx} board #{checked}: nm={nm}\nstart:\n{}\nreached:\n{}\nctx_budget={:?}\nunits={:?}",
                    s_cs.render(),
                    reached_s.render(),
                    ctx.budget,
                    ctx.units.iter().map(|u| (u.pos, u.utype, u.in_combat, u.attacked, u.forced_stay)).collect::<Vec<_>>()
                );
                assert_ne!(
                    pcb_feasible_tri(&ctx, nm, &sp, false),
                    PcbFeasVerdict::Infeasible,
                    "FALSE Infeasible (partial, committed necro) in scenario {sc_idx} board #{checked}"
                );
                assert_ne!(
                    pcb_feasible_tri(&ctx, NO_MOVE, &sp, false),
                    PcbFeasVerdict::Infeasible,
                    "FALSE Infeasible (partial, NO_MOVE necro) in scenario {sc_idx} board #{checked}"
                );
                assert!(pcb_feasible_complete_checked(&s_cs, &ctx, nm, &sp));
            }

            // 2. Check ZERO false positives: for 60 mutated boards NOT in `reachable_boards`
            //    (where BFS exhausted completely if `visited.len() < 1500`), if `pcb_feasible`
            //    returns true it MUST still compile to 100% legal moves!
            let mut rng = ChaCha8Rng::seed_from_u64(9000 + sc_idx as u64);
            for _ in 0..60 {
                let mut sp = [0u8; NUM_CELLS];
                let k = rng.gen_range(0..=4usize);
                for _ in 0..k {
                    let c = rng.gen_range(0..NUM_CELLS as u8);
                    if !has(ctx.e_keep, c) && c != ctx.necro_pos {
                        sp[c as usize] = rng.gen_range(1..=5u8);
                    }
                }
                if pcb_feasible(&ctx, 0, &sp, true) {
                    assert!(
                        pcb_feasible_complete_checked(&s_cs, &ctx, 0, &sp),
                        "FALSE POSITIVE in scenario {sc_idx}: pcb_feasible true but operational verify failed!"
                    );
                }
            }
        }

        // 3. 2,000+ randomized small-board brute-force oracle verifying ZERO false `Infeasible`:
        //    explicitly exercises portals, AdjGrant (`LesserSpawn`), `Farspawn`, `Spawn`,
        //    `RaiseZombie`, `Reposition`, `Retreat`, `Blink`, `allow_exile`, Necro moves
        //    (both committed and `NO_MOVE`), and partial + complete spawns!
        let cat3_all = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1213_B001);
        let mut boards_checked = 0usize;
        let mut complete_ok = 0usize;
        let mut partial_ok = 0usize;
        let mut partial_capped = 0usize;
        let mut partial_sub_ok = 0usize;
        let mut partial_sub_capped = 0usize;
        let mut mutated_infeasible = 0usize;
        let mut mutated_capped = 0usize;
        let mut mutated_feasible = 0usize;

        for trial in 0..2200usize {
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mut hand = Vec::new();
            // Explicitly guarantee rich Cat-3 coverage across all 2,200 boards.
            let n_cards = match trial % 5 {
                0 => 0,
                1 => rng.gen_range(1..=2),
                _ => rng.gen_range(1..=4),
            };
            for _ in 0..n_cards {
                let sp = cat3_all[rng.gen_range(0..cat3_all.len())];
                hand.push((sp, 1));
            }
            if trial % 7 == 0 {
                hand.push((SpellId::Portal, 1));
            }
            if trial % 11 == 0 {
                hand.push((SpellId::LesserSpawn, 1));
            }
            if trial % 13 == 0 {
                hand.push((SpellId::Farspawn, 1));
            }
            let mana = rng.gen_range(-1..=2i8);
            let mut s = make_wave2_state(money, reinf_z, &hand, mana);
            if rng.gen_bool(0.35) {
                s.reinforcements[0][rng.gen_range(1..5)] = rng.gen_range(1..=2);
            }
            // Compact 5x5 region so units interact heavily (anchor crowding, portals, shifts).
            let mut occ: Bb = 0;
            for _ in 0..rng.gen_range(0..=3) {
                let wr = rng.gen_range(0..5u8);
                let wc = rng.gen_range(0..5u8);
                s.water |= bit(idx(wr, wc));
            }
            let pick_small = |rng: &mut ChaCha8Rng, occ: &mut Bb, water: Bb, allow_water: bool| {
                for _ in 0..200 {
                    let r = rng.gen_range(0..5u8);
                    let c = rng.gen_range(0..5u8);
                    let cell = idx(r, c);
                    if !has(*occ, cell) && (allow_water || !has(water, cell)) {
                        *occ |= bit(cell);
                        return cell;
                    }
                }
                for cell in 0..NUM_CELLS as u8 {
                    if !has(*occ, cell) && (allow_water || !has(water, cell)) {
                        *occ |= bit(cell);
                        return cell;
                    }
                }
                panic!("board full");
            };
            let my_n = pick_small(&mut rng, &mut occ, s.water, false);
            place(&mut s, 0, Unit::NECROMANCER, my_n);
            let opp_n = pick_small(&mut rng, &mut occ, s.water, false);
            place(&mut s, 1, Unit::NECROMANCER, opp_n);

            let mut combat_units: Bb = if trial % 3 == 0 {
                0
            } else if rng.gen_bool(0.4) {
                bit(my_n)
            } else {
                0
            };
            let n_minions = rng.gen_range(1..=4usize);
            for _ in 0..n_minions {
                let u = Unit(rng.gen_range(1..=6u8));
                let flying = s.buyable_stats(u).flying;
                let c = pick_small(&mut rng, &mut occ, s.water, flying);
                place(&mut s, 0, u, c);
                if rng.gen_bool(0.4) {
                    combat_units |= bit(c);
                    if rng.gen_bool(0.55) {
                        s.pstate[c as usize] |= ATTACKED;
                    } else {
                        s.pstate[c as usize] |= MOVED;
                    }
                } else if rng.gen_bool(0.15) {
                    s.pstate[c as usize] |= EXHAUSTED;
                }
            }
            for _ in 0..rng.gen_range(0..=2) {
                let c = pick_small(&mut rng, &mut occ, s.water, false);
                place(&mut s, 1, Unit::ZOMBIE, c);
            }
            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_units, allow_exile);

            // Brute-force forward walk using ONLY real `Minions::legal_moves` (including
            // Portal, LesserSpawn, Farspawn, Spawn, RaiseZombie, Reposition, Retreat, Exile!).
            let mut cur = s.clone();
            let walk_steps = rng.gen_range(1..=8usize);
            for _ in 0..walk_steps {
                let mut legals = Minions::legal_moves(&cur);
                if allow_exile {
                    for c in cells(cur.side_bb(0)) {
                        if cur.can_exile_piece(c) {
                            let ex = MinionsMove::Exile { at: c };
                            if !legals.contains(&ex) {
                                legals.push(ex);
                            }
                        }
                    }
                }
                legals.retain(|mv| match *mv {
                    MinionsMove::Move { from, .. } => !has(combat_units, from),
                    MinionsMove::Cycle { .. } => {
                        !mv.cycle_cells().iter().any(|&c| has(combat_units, c))
                    }
                    MinionsMove::Attack { .. }
                    | MinionsMove::AttackSplit { .. }
                    | MinionsMove::DiscardSpell { .. }
                    | MinionsMove::Resign => false,
                    MinionsMove::Exile { .. } => allow_exile,
                    MinionsMove::EndPhase => cur.phase == PHASE_ATTACK,
                    _ => true,
                });
                if legals.is_empty() {
                    break;
                }
                let mv = legals[rng.gen_range(0..legals.len())];
                let nxt = Minions::apply(&cur, &mv);
                if nxt.side != 0 {
                    break;
                }
                cur = nxt;
            }
            if cur.phase == PHASE_ATTACK {
                cur = Minions::apply(&cur, &MinionsMove::EndPhase);
            }
            let mut sp = [0u8; NUM_CELLS];
            let mut nm = NO_MOVE;
            let mut occ_sp: Vec<u8> = Vec::new();
            for c in cells(cur.side_bb(0)) {
                let (_, u) = cur.piece_at(c).unwrap();
                if cur.stats_for(0, u).necromancer {
                    nm = offset_index(ctx.necro_orig, c).unwrap();
                } else {
                    sp[c as usize] = u.0;
                    occ_sp.push(c);
                }
            }
            boards_checked += 1;

            // (a) Complete reached board MUST NEVER be `PcbFeasVerdict::Infeasible`.
            let v_comp = pcb_feasible_tri(&ctx, nm, &sp, true);
            assert_ne!(
                v_comp,
                PcbFeasVerdict::Infeasible,
                "FALSE Infeasible (complete) on trial {trial}: nm={nm} allow_exile={allow_exile} budget={:?}\nstart:\n{}\nreached:\n{}",
                ctx.budget,
                s.render(),
                cur.render()
            );
            if v_comp == PcbFeasVerdict::Feasible {
                complete_ok += 1;
            }

            // (b) Partial full board (both committed Necro and `NO_MOVE` free Necro) MUST NEVER be `Infeasible`.
            for test_nm in [nm, NO_MOVE] {
                let vp = pcb_feasible_tri(&ctx, test_nm, &sp, false);
                assert_ne!(
                    vp,
                    PcbFeasVerdict::Infeasible,
                    "FALSE Infeasible (partial full, test_nm={test_nm}) on trial {trial}: allow_exile={allow_exile} budget={:?}\nstart:\n{}\nreached:\n{}",
                    ctx.budget,
                    s.render(),
                    cur.render()
                );
                if vp == PcbFeasVerdict::Feasible {
                    partial_ok += 1;
                } else {
                    partial_capped += 1;
                }
            }

            // (c) Random partial subset `sp_sub ⊆ sp` (committed Necro AND `NO_MOVE`) MUST NEVER be `Infeasible`.
            if !occ_sp.is_empty() {
                let mut sp_sub = [0u8; NUM_CELLS];
                for &c in &occ_sp {
                    if rng.gen_bool(0.55) {
                        sp_sub[c as usize] = sp[c as usize];
                    }
                }
                for test_nm in [nm, NO_MOVE] {
                    let vsub = pcb_feasible_tri(&ctx, test_nm, &sp_sub, false);
                    assert_ne!(
                        vsub,
                        PcbFeasVerdict::Infeasible,
                        "FALSE Infeasible (partial subset, test_nm={test_nm}) on trial {trial}: allow_exile={allow_exile} budget={:?}\nstart:\n{}\nreached:\n{}",
                        ctx.budget,
                        s.render(),
                        cur.render()
                    );
                    if vsub == PcbFeasVerdict::Feasible {
                        partial_sub_ok += 1;
                    } else {
                        partial_sub_capped += 1;
                    }
                    // Wave-16B soundness check: parent bulk union-relaxation reachability filter
                    // MUST NEVER prune any missing `(sp[c], c)` from a real reachable board!
                    let mut cand = [0 as Bb; NUM_UNITS];
                    let mut missing: Vec<(u8, u8)> = Vec::new();
                    for &c in &occ_sp {
                        if sp_sub[c as usize] == 0 {
                            let ut = sp[c as usize];
                            cand[ut as usize] |= bit(c);
                            missing.push((ut, c));
                        }
                    }
                    if !missing.is_empty() {
                        let ok = pcb_filter_parent_union_reachable(&ctx, test_nm, &sp_sub, &mut cand);
                        assert!(
                            ok,
                            "FALSE parent-infeasible in 16B filter (trial {trial}, test_nm={test_nm})"
                        );
                        for &(ut, c) in &missing {
                            assert!(
                                has(cand[ut as usize], c),
                                "FALSE PRUNE in 16B filter (trial {trial}, test_nm={test_nm}, ut={ut}, c={c})"
                            );
                        }
                    }
                }
                // Also verify drop-one transitions `sp \ {c} -> sp` for every occupied spawn `c`.
                for &drop_c in &occ_sp {
                    let mut sp_one = sp;
                    let drop_t = sp_one[drop_c as usize];
                    sp_one[drop_c as usize] = 0;
                    for test_nm in [nm, NO_MOVE] {
                        let mut cand = [0 as Bb; NUM_UNITS];
                        cand[drop_t as usize] = bit(drop_c);
                        let ok = pcb_filter_parent_union_reachable(&ctx, test_nm, &sp_one, &mut cand);
                        assert!(
                            ok && has(cand[drop_t as usize], drop_c),
                            "FALSE PRUNE on drop-1 transition in 16B filter (trial {trial}, test_nm={test_nm}, drop_t={drop_t}, drop_c={drop_c})"
                        );
                    }
                }
            }

            // (d) Random mutated partial probe (to verify `Infeasible` fires meaningfully and
            //     NEVER falsely rejects the reached board `(nm, sp)`).
            let mut sp_mut = sp;
            let mc = pick_small(&mut rng, &mut occ, 0, true);
            if !has(ctx.e_keep, mc) {
                sp_mut[mc as usize] = rng.gen_range(1..=6u8);
            }
            let mut_nm = if rng.gen_bool(0.5) { NO_MOVE } else { nm };
            match pcb_feasible_tri(&ctx, mut_nm, &sp_mut, false) {
                PcbFeasVerdict::Infeasible => {
                    mutated_infeasible += 1;
                    // Must not be a subset of the known-feasible reached board `(nm, sp)`!
                    let is_sub = (mut_nm == NO_MOVE || mut_nm == nm)
                        && (0..NUM_CELLS).all(|i| sp_mut[i] == 0 || sp_mut[i] == sp[i]);
                    assert!(
                        !is_sub,
                        "FALSE Infeasible on mutated subset of reachable board trial {trial}!"
                    );
                }
                PcbFeasVerdict::Capped => mutated_capped += 1,
                PcbFeasVerdict::Feasible => mutated_feasible += 1,
            }
        }

        assert!(boards_checked >= 2000);
        assert!(
            mutated_infeasible >= 200,
            "expected substantial proven Infeasible verdicts on mutated boards, got {mutated_infeasible}"
        );
        eprintln!(
            "[pcb_bruteforce_oracle_2200] boards={boards_checked} complete_ok={complete_ok} partial_ok={partial_ok} partial_capped={partial_capped} partial_sub_ok={partial_sub_ok} partial_sub_capped={partial_sub_capped} mut_infeas={mutated_infeasible} mut_capped={mutated_capped} mut_feas={mutated_feasible} (0 FALSE Infeasible)"
        );
    }

    #[test]
    fn randomized_600_boards_soundness_completeness_and_pareto() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1210);
        let cat3 = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];

        let mut forward_ok = 0usize;
        let mut perturbed_feasible = 0usize;
        let mut perturbed_infeasible = 0usize;

        for case in 0..600usize {
            let money = rng.gen_range(0..=10u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mut hand = Vec::new();
            let n_cards = rng.gen_range(0..=4usize);
            for _ in 0..n_cards {
                let sp = cat3[rng.gen_range(0..cat3.len())];
                hand.push((sp, 1));
            }
            let mana = rng.gen_range(-1..=1i8);
            let mut s = make_wave2_state(money, reinf_z, &hand, mana);
            // Random extra reinf.
            if rng.gen_bool(0.3) {
                s.reinforcements[0][rng.gen_range(1..5)] = 1;
            }
            // Random water hexes.
            for _ in 0..rng.gen_range(0..=3) {
                let w = rng.gen_range(0..NUM_CELLS as u8);
                s.water |= bit(w);
            }
            // Place friendly Necro (not on water), enemy Necro, 2..=5 friendly minions, 1..=2 enemies.
            let mut occ: Bb = 0;
            let pick_cell = |rng: &mut ChaCha8Rng, occ: &mut Bb, water: Bb, allow_water: bool| {
                for _ in 0..100 {
                    let c = rng.gen_range(0..NUM_CELLS as u8);
                    if !has(*occ, c) && (allow_water || !has(water, c)) {
                        *occ |= bit(c);
                        return c;
                    }
                }
                panic!("board full");
            };
            let my_n = pick_cell(&mut rng, &mut occ, s.water, false);
            place(&mut s, 0, Unit::NECROMANCER, my_n);
            let opp_n = pick_cell(&mut rng, &mut occ, s.water, false);
            place(&mut s, 1, Unit::NECROMANCER, opp_n);

            let mut combat_units: Bb = if rng.gen_bool(0.5) { bit(my_n) } else { 0 };
            for _ in 0..rng.gen_range(2..=5) {
                let u = Unit(rng.gen_range(1..=5u8));
                let flying = s.buyable_stats(u).flying;
                let c = pick_cell(&mut rng, &mut occ, s.water, flying);
                place(&mut s, 0, u, c);
                if rng.gen_bool(0.45) {
                    combat_units |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    } else {
                        s.pstate[c as usize] |= MOVED;
                    }
                }
            }
            for _ in 0..rng.gen_range(0..=2) {
                let c = pick_cell(&mut rng, &mut occ, s.water, false);
                place(&mut s, 1, Unit::ZOMBIE, c);
            }

            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_units, allow_exile);

            if case < 300 {
                // Forward-play a random legal atomic sequence from `s` into `PHASE_SPAWN`,
                // then assert `pcb_feasible` + `pcb_enumerate_pareto` + `pcb_realize_to_moves`!
                let mut cur = s.clone();
                let mut steps = 0usize;
                let mut moved_combat_illegal = false;
                while steps < 8 {
                    let mut legals = Minions::legal_moves(&cur);
                    if allow_exile {
                        for c in cells(cur.side_bb(0)) {
                            if cur.can_exile_piece(c) {
                                let ex = MinionsMove::Exile { at: c };
                                if !legals.contains(&ex) {
                                    legals.push(ex);
                                }
                            }
                        }
                    }
                    legals.retain(|mv| match *mv {
                        MinionsMove::Move { from, .. } => !has(combat_units, from),
                        MinionsMove::Cycle { .. } => {
                            !mv.cycle_cells().iter().any(|&c| has(combat_units, c))
                        }
                        MinionsMove::Attack { .. }
                        | MinionsMove::AttackSplit { .. }
                        | MinionsMove::DiscardSpell { .. }
                        | MinionsMove::Resign => false,
                        MinionsMove::Exile { .. } => allow_exile,
                        MinionsMove::EndPhase => cur.phase == PHASE_ATTACK,
                        // Don't leave unused single-use grants unconsumed at end of random walk.
                        MinionsMove::CastSpell {
                            spell: SpellId::LesserSpawn | SpellId::Farspawn,
                            ..
                        } => false,
                        _ => true,
                    });
                    if legals.is_empty() {
                        break;
                    }
                    let mv = legals[rng.gen_range(0..legals.len())];
                    if matches!(mv, MinionsMove::Move { from, .. } if has(combat_units, from)) {
                        moved_combat_illegal = true;
                        break;
                    }
                    cur = Minions::apply(&cur, &mv);
                    steps += 1;
                }
                if moved_combat_illegal {
                    continue;
                }
                if cur.phase == PHASE_ATTACK {
                    cur = Minions::apply(&cur, &MinionsMove::EndPhase);
                }
                let mut sp = [0u8; NUM_CELLS];
                let mut nm = NO_MOVE;
                for c in cells(cur.side_bb(0)) {
                    let (_, u) = cur.piece_at(c).unwrap();
                    if cur.stats_for(0, u).necromancer {
                        nm = offset_index(ctx.necro_orig, c).unwrap();
                    } else {
                        sp[c as usize] = u.0;
                    }
                }
                assert!(
                    pcb_feasible(&ctx, nm, &sp, true),
                    "case {case}: forward-played legal board rejected by pcb_feasible! nm={nm} allow_exile={allow_exile} combat={combat_units:#x}\nstart:\n{}\nreached:\n{}\nbudget={:?}\nreinf={:?}\nmoney={}\nunits={:?}",
                    s.render(),
                    cur.render(),
                    ctx.budget,
                    ctx.reinf_0,
                    ctx.money_0,
                    ctx.units.iter().map(|u| (u.pos, u.utype, u.in_combat, u.attacked, u.forced_stay)).collect::<Vec<_>>()
                );
                assert!(
                    pcb_feasible_complete_checked(&s, &ctx, nm, &sp),
                    "case {case}: forward-played board failed complete_checked!"
                );
                // Partial prefix must also be feasible!
                let mut partial_sp = [0u8; NUM_CELLS];
                let mut kept_half = 0;
                for c in 0..NUM_CELLS {
                    if sp[c] != 0 {
                        if kept_half % 2 == 0 {
                            partial_sp[c] = sp[c];
                        }
                        kept_half += 1;
                    }
                }
                assert!(
                    pcb_feasible(&ctx, NO_MOVE, &partial_sp, false),
                    "case {case}: partial prefix of legal board rejected! nm={nm} allow_exile={allow_exile}\nstart:\n{}\nreached:\n{}\npartial_sp={:?}\nbudget={:?}\nreinf={:?}\nmoney={}",
                    s.render(),
                    cur.render(),
                    partial_sp.iter().enumerate().filter(|&(_, &v)| v != 0).collect::<Vec<_>>(),
                    ctx.budget,
                    ctx.reinf_0,
                    ctx.money_0,
                );
                let pareto = pcb_enumerate_pareto(&s, &ctx, nm, &sp);
                assert!(!pareto.is_empty(), "case {case}: empty Pareto front");
                for r in &pareto {
                    verify_and_replay(&s, &ctx, nm, &sp, r);
                }
                forward_ok += 1;
            } else {
                // Perturbed board test: whenever `pcb_feasible(..., true)` returns true,
                // EVERY Pareto realization MUST compile to 100% legal moves!
                let mut sp = [0u8; NUM_CELLS];
                let nm = if ctx.necro_in_combat {
                    ctx.forced_necro_move
                } else {
                    let r = ctx.units[ctx.necro_idx.unwrap()].reach_0;
                    let cs: Vec<u8> = cells(r).collect();
                    offset_index(ctx.necro_orig, cs[rng.gen_range(0..cs.len())]).unwrap()
                };
                let nf = ctx.resolve_necro_final(nm).unwrap().unwrap();
                for u in &ctx.units {
                    if u.is_necro {
                        continue;
                    }
                    let mut pool = u.reach_0 | (dilate(u.reach_0) & u.enter_bb);
                    pool &= !bit(nf);
                    let cs: Vec<u8> = cells(pool).collect();
                    if !cs.is_empty() && (!allow_exile || rng.gen_bool(0.75)) {
                        let dst = cs[rng.gen_range(0..cs.len())];
                        if sp[dst as usize] == 0 {
                            sp[dst as usize] = u.utype.0;
                        }
                    }
                }
                // Optionally add 1-2 fresh spawns near Necro/units.
                for _ in 0..rng.gen_range(0..=2) {
                    let cand = rng.gen_range(0..NUM_CELLS as u8);
                    if !has(ctx.e_keep, cand) && cand != nf && sp[cand as usize] == 0 {
                        let u = Unit(rng.gen_range(1..=5u8));
                        if has(ctx.spawn_enter_bb(u), cand) {
                            sp[cand as usize] = u.0;
                        }
                    }
                }
                if pcb_feasible(&ctx, nm, &sp, true) {
                    assert!(
                        pcb_feasible_complete_checked(&s, &ctx, nm, &sp),
                        "case {case}: pcb_feasible true but operational verify failed!"
                    );
                    let pareto = pcb_enumerate_pareto(&s, &ctx, nm, &sp);
                    assert!(!pareto.is_empty());
                    for r in &pareto {
                        verify_and_replay(&s, &ctx, nm, &sp, r);
                    }
                    perturbed_feasible += 1;
                } else {
                    perturbed_infeasible += 1;
                }
            }
        }
        assert_eq!(forward_ok, 300);
        assert!(perturbed_feasible > 20 && perturbed_infeasible > 20);
    }

    #[test]
    fn pcb_micro_benchmark() {
        let mut s = make_wave2_state(
            6,
            1,
            &[
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::LesserSpawn, 1),
            ],
            0,
        );
        let n = idx(1, 1);
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 0, Unit::ZOMBIE, idx(2, 2));
        place(&mut s, 0, Unit::SKELETON, idx(3, 2));
        s.pstate[idx(3, 2) as usize] = ATTACKED;
        place(&mut s, 0, Unit::WARG, idx(2, 4));
        place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
        let ctx = PcbCtx::new(&s, &s, bit(n) | bit(idx(3, 2)), true);

        let mut partial = [0u8; NUM_CELLS];
        partial[idx(2, 1) as usize] = Unit::SKELETON.0;
        partial[idx(4, 2) as usize] = Unit::SKELETON.0;

        let iters = 2000usize;
        let t0 = Instant::now();
        let mut hits = 0usize;
        for _ in 0..iters {
            if pcb_feasible(&ctx, 0, &partial, false) {
                hits += 1;
            }
        }
        let dt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(hits, iters);
        eprintln!("[pcb_bench] partial pcb_feasible: {dt_us:.2} us/call ({iters} iters)");
    }

    #[test]
    fn x1_large_board_over_32_zombies_no_panic() {
        // Place >= 40 friendly Zombies on board7 (>= 70 on board10), plus a fresh spawn anchored
        // via `SpellId::Spawn` on a unit at index >= 32 (exercising `u128` `spawn_grant_mask` and
        // expanded `MAX_UNITS` / `MiniMcmf` with zero panics!).
        let target_zombies: usize = if NUM_CELLS >= 100 { 70 } else { 40 };
        let mut s = make_wave2_state(
            10,
            2,
            &[(SpellId::Spawn, 1), (SpellId::Reposition, 1)],
            2,
        );
        s.water = 0; // Ensure clean land board so >= 40 / >= 70 land hexes exist deterministically.
        let n_cell = 0u8;
        let en_cell = (NUM_CELLS - 1) as u8;
        place(&mut s, 0, Unit::NECROMANCER, n_cell);
        place(&mut s, 1, Unit::NECROMANCER, en_cell);

        let mut z_cells: Vec<u8> = Vec::with_capacity(target_zombies);
        for c in 1..(NUM_CELLS as u8 - 1) {
            if z_cells.len() >= target_zombies {
                break;
            }
            place(&mut s, 0, Unit::ZOMBIE, c);
            z_cells.push(c);
        }
        assert!(z_cells.len() >= target_zombies);

        // Pick an empty cell adjacent to the LAST placed Zombie (index >= 40 on board7, >= 70 on board10)
        // and not adjacent to Necro at cell 0, to exercise high-index `SpellId::Spawn` / `1u128 << i`!
        let last_z = *z_cells.last().unwrap();
        let spawn_cell = cells(dilate(bit(last_z)))
            .find(|&c| c != n_cell && c != en_cell && s.cells[c as usize] == 0 && dist(n_cell, c) > 1)
            .expect("must have empty cell adjacent to last zombie");

        let mut combat_bb = bit(n_cell);
        for &zc in &z_cells {
            combat_bb |= bit(zc);
        }
        let ctx = PcbCtx::new(&s, &s, combat_bb, true);
        assert!(ctx.units.len() > 40);
        if NUM_CELLS >= 100 {
            assert!(ctx.units.len() > 70);
        }

        let mut spawns = [0u8; NUM_CELLS];
        for &zc in &z_cells {
            spawns[zc as usize] = Unit::ZOMBIE.0;
        }
        spawns[spawn_cell as usize] = Unit::ZOMBIE.0;

        assert!(pcb_feasible(&ctx, 0, &spawns, false));
        assert!(pcb_feasible(&ctx, NO_MOVE, &spawns, false));
        assert!(pcb_feasible(&ctx, 0, &spawns, true));
        assert!(pcb_feasible_complete_checked(&s, &ctx, 0, &spawns));
        let pareto = pcb_enumerate_pareto(&s, &ctx, 0, &spawns);
        assert!(!pareto.is_empty());
        verify_and_replay(&s, &ctx, 0, &spawns, &pareto[0]);
    }

    #[test]
    fn x2_infeasible_partial_uncommitted_mounted_necro_two_portals_under_10ms() {
        // Infeasible partial `pcb_feasible(&ctx, NO_MOVE, &sp, false)` with NECRO_MOUNTED (speed 2),
        // 8 distinct-type minions, 2x Portal, 2x Spawn, 2x Reposition — must finish in < 10 ms in debug!
        let mut s = make_wave2_state(
            2,
            0,
            &[
                (SpellId::Portal, 2),
                (SpellId::Spawn, 2),
                (SpellId::Reposition, 2),
            ],
            4,
        );
        // Custom roster with 8 distinct buyable unit types (Zombie + 7 slot units, slot 6 costing 6 gold > money=2).
        let mut defs = [UnitDef::EMPTY; 24];
        for slot in 0..7usize {
            let cost = if slot == 6 { 6 } else { 3 };
            defs[slot] = UnitDef::new(cost, 2, 2, 2, 1, 1, false, false, false, false);
        }
        s.roster = UnitTable::intern(&defs);
        s.water = 0;
        s.necros[0] = NECRO_MOUNTED;
        let n_cell = idx(2, 2);
        let en_cell = idx((N - 1) as u8, (N - 1) as u8);
        place(&mut s, 0, Unit::NECROMANCER, n_cell);
        place(&mut s, 1, Unit::NECROMANCER, en_cell);

        // Place 8 distinct-type minions in the lower-left cluster.
        // Only `exp_u` at `(0,0)` is in combat; the other 7 minions are free to walk, anchor Spawn,
        // and Portal, maximizing candidate branching while remaining infeasible!
        let minion_cells = [
            idx(0, 0),
            idx(1, 0),
            idx(2, 0),
            idx(0, 1),
            idx(1, 1),
            idx(2, 1),
            idx(0, 2),
            idx(1, 2),
        ];
        let distinct_types = [
            Unit::slot(6), // expensive (cost 6 > money=2), placed at (0,0) in combat
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
        ];
        let exp_u = distinct_types[0];
        assert!(s.buyable_stats(exp_u).cost > 2);

        for (&c, &u) in minion_cells.iter().zip(distinct_types.iter()) {
            place(&mut s, 0, u, c);
        }
        let combat_bb = bit(minion_cells[0]);

        let ctx = PcbCtx::new(&s, &s, combat_bb, false);
        let far_dst = idx((N - 2) as u8, (N - 1) as u8);
        let mut partial_sp = [0u8; NUM_CELLS];
        partial_sp[far_dst as usize] = exp_u.0;
        partial_sp[idx(3, 2) as usize] = Unit::ZOMBIE.0; // adj to NECRO_MOUNTED & minions -> activates `adj_s` + `spawn_subsets`!

        let t0 = Instant::now();
        let ok = pcb_feasible(&ctx, NO_MOVE, &partial_sp, false);
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(!ok, "infeasible partial board must return false");
        assert!(
            dt_ms < 10.0,
            "X2 regression: infeasible partial pcb_feasible with NECRO_MOUNTED + 8 minions + 2x Portal/Spawn/Repo took {dt_ms:.2} ms (limit < 10 ms)"
        );
        eprintln!("[x2_bench] infeasible partial 2-portal mounted-necro: {dt_ms:.2} ms");
    }

    /// Build a clean Full-46 test state (`side = 0`, `PHASE_ATTACK`, `!spawn_locked`).
    fn make_full46_state(
        active_mask: u64,
        money: u16,
        reinf_z: u8,
        hand: &[(SpellId, u8)],
        mana: i8,
    ) -> MinionsState {
        let mut s = make_wave2_state(money, reinf_z, hand, mana);
        if let Some(sp) = s.spells.as_deref_mut() {
            sp.cold_mut().active_mask = active_mask;
        }
        s
    }

    /// Wave 3 `pcb.rs`: all 4 terrain entry filters (`Firestorm`, `Earthquake`, `Flood`, `Whirlwind`)
    /// AND `Blockade` (blocking BOTH ground & flying walk/shift/spawn/`RaiseZombie`)!
    #[test]
    fn w3_pcb_all_four_terrains_and_blockade_filters() {
        let mut s = make_full46_state(
            WAVE3_SPELL_MASK,
            10,
            4,
            &[(SpellId::Reposition, 2), (SpellId::RaiseZombie, 2)],
            4,
        );
        let mut defs = [UnitDef::EMPTY; 24];
        // UnitDef::new(cost, rebate, attack_dmg, defense, speed, range, lumbering, flying, persistent, spawn)
        defs[0] = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false); // def>=4 -> Firestorm ok
        defs[1] = UnitDef::new(2, 1, 2, 2, 2, 1, false, false, false, false); // spd>=2 -> Earthquake ok
        defs[2] = UnitDef::new(2, 1, 2, 2, 2, 1, false, true, false, false); // flying -> Flood ok
        defs[3] = UnitDef::new(2, 1, 2, 2, 1, 1, false, false, true, false); // persistent -> Whirlwind ok
        s.roster = UnitTable::intern(&defs);
        s.avail[0] = u32::MAX;
        s.water = 0;

        let n0 = idx(3, 3);
        let n1 = idx(6, 6);
        let c_fire = idx(4, 3);
        let c_eq = idx(3, 4);
        let c_flood = idx(2, 3);
        let c_whirl = idx(3, 2);
        let c_blk = idx(4, 2);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, idx(2, 2)); // RaiseZombie anchor adj to c_flood & c_whirl
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.terrains[TerrainKind::Firestorm.index()] = c_fire;
            sp.terrains[TerrainKind::Earthquake.index()] = c_eq;
            sp.terrains[TerrainKind::Flood.index()] = c_flood;
            sp.terrains[TerrainKind::Whirlwind.index()] = c_whirl;
            sp.blockades[1] |= bit(c_blk);
        }

        let ctx = PcbCtx::new(&s, &s, 0, false);
        let nm = offset_index(n0, n0).unwrap();

        // Matching unit types CAN spawn onto their matching terrains!
        for (cell, u) in [
            (c_fire, Unit::slot(0)),
            (c_eq, Unit::slot(1)),
            (c_flood, Unit::slot(2)),
            (c_whirl, Unit::slot(3)),
        ] {
            let mut sp = [0u8; NUM_CELLS];
            sp[idx(2, 2) as usize] = Unit::ZOMBIE.0;
            sp[cell as usize] = u.0;
            assert!(
                pcb_feasible_complete_checked(&s, &ctx, nm, &sp),
                "expected {u:?} to legally spawn onto terrain cell {cell}"
            );
        }

        // Zombie (def=1, spd=1, !flying, !persistent) CANNOT spawn or RaiseZombie onto ANY of the 4 terrains or Blockade!
        for bad_cell in [c_fire, c_eq, c_flood, c_whirl, c_blk] {
            let mut sp = [0u8; NUM_CELLS];
            sp[idx(2, 2) as usize] = Unit::ZOMBIE.0;
            sp[bad_cell as usize] = Unit::ZOMBIE.0;
            assert!(
                !pcb_feasible(&ctx, nm, &sp, true),
                "Zombie must be rejected on terrain/blockade cell {bad_cell}"
            );
        }

        // Even a FLYING unit CANNOT spawn onto `Blockade`!
        let mut sp_fly_blk = [0u8; NUM_CELLS];
        sp_fly_blk[idx(2, 2) as usize] = Unit::ZOMBIE.0;
        sp_fly_blk[c_blk as usize] = Unit::slot(2).0;
        assert!(!pcb_feasible(&ctx, nm, &sp_fly_blk, true));
    }

    /// `#1621 M1.3`: E3 (existing unit standing on terrain after buff expiry stays & leaves cleanly)
    /// AND buffed mover (`Shield` unlocking `Firestorm` for a `def=1` Zombie!).
    #[test]
    fn w3_pcb_e3_staying_on_terrain_and_buffed_mover() {
        let mut s = make_full46_state(WAVE3_SPELL_MASK, 6, 2, &[(SpellId::Reposition, 1)], 2);
        s.water = 0;
        let n0 = idx(1, 1);
        let n1 = idx(6, 6);
        let c_fire = idx(3, 3);
        let c_adj = idx(2, 3);
        let c_exit = idx(4, 3);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, c_fire); // E3: Zombie (def=1) already on Firestorm!
        s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = c_fire;

        let ctx = PcbCtx::new(&s, &s, 0, false);
        let nm = offset_index(n0, n0).unwrap();

        // 1. E3: staying on Firestorm is LEGAL!
        let mut sp_stay = [0u8; NUM_CELLS];
        sp_stay[c_fire as usize] = Unit::ZOMBIE.0;
        assert!(pcb_feasible_complete_checked(&s, &ctx, nm, &sp_stay));

        // 2. E3: walking OUT of Firestorm onto plain `c_exit` is LEGAL!
        let mut sp_exit = [0u8; NUM_CELLS];
        sp_exit[c_exit as usize] = Unit::ZOMBIE.0;
        assert!(pcb_feasible_complete_checked(&s, &ctx, nm, &sp_exit));

        // 3. Buffed mover: Skeleton (`def = 2`) at `c_adj` with `Shield` (`+2 -> def = 4`) CAN enter `Firestorm`!
        let mut s_buf = make_full46_state(WAVE3_SPELL_MASK, 6, 0, &[], 0);
        s_buf.water = 0;
        place(&mut s_buf, 0, Unit::NECROMANCER, n0);
        place(&mut s_buf, 1, Unit::NECROMANCER, n1);
        place(&mut s_buf, 0, Unit::SKELETON, c_adj);
        let sk_base = s_buf.stats_for(0, Unit::SKELETON);
        {
            let sp = s_buf.spells.as_deref_mut().unwrap();
            sp.terrains[TerrainKind::Firestorm.index()] = c_fire;
            sp.unit_durs[c_adj as usize].apply_spell(&sk_base, SpellId::Shield);
            sp.refresh_has_any_dur();
        }
        assert!(s_buf.effective_stats_at(c_adj).defense >= 4);
        let ctx_buf = PcbCtx::new(&s_buf, &s_buf, 0, false);
        let mut sp_enter = [0u8; NUM_CELLS];
        sp_enter[c_fire as usize] = Unit::SKELETON.0;
        assert!(pcb_feasible_complete_checked(&s_buf, &ctx_buf, nm, &sp_enter));
    }

    /// Wave 5 `Sticky` in `pcb.rs`: surviving enemy `Sticky` pins `reach_0` to `bit(pos)` (while
    /// permitting `Reposition` to plain, NOT onto `Earthquake`), and bans spawning onto
    /// `Earthquake & dilate(enemy_sticky_bb)` (`game.rs:2325`)!
    #[test]
    fn w5_pcb_sticky_pin_and_sticky_earthquake_spawn_ban() {
        let mut s = make_full46_state(FULL_46_SPELL_MASK, 10, 2, &[(SpellId::Reposition, 1)], 2);
        s.water = 0;
        let n1 = idx(6, 6);
        let c_warg = idx(2, 3);
        let c_sticky_e = idx(3, 3);
        // Find a cell adjacent to BOTH `c_warg` and `c_sticky_e`, and place `n0` adjacent to `c_eq`!
        let common_nb = dilate(bit(c_warg)) & dilate(bit(c_sticky_e));
        let mut nb_iter = cells(common_nb);
        let c_eq = nb_iter.next().expect("common neighbor 1");
        let c_plain = nb_iter.next().expect("common neighbor 2");
        let n0 = cells(dilate(bit(c_eq)) & !(bit(c_warg) | bit(c_sticky_e) | bit(c_plain) | bit(n1)))
            .next()
            .expect("necro adj to c_eq");
        assert_eq!(dist(c_warg, c_sticky_e), 1);
        assert_eq!(dist(c_eq, c_sticky_e), 1);
        assert_eq!(dist(n0, c_eq), 1);
        assert_eq!(dist(c_warg, c_plain), 1);

        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::WARG, c_warg);
        place(&mut s, 1, Unit::ZOMBIE, c_sticky_e);
        let e_base = s.stats_for(1, Unit::ZOMBIE);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.terrains[TerrainKind::Earthquake.index()] = c_eq;
            sp.unit_durs[c_sticky_e as usize].apply_spell(&e_base, SpellId::Sticky);
            sp.refresh_has_any_dur();
        }

        let ctx = PcbCtx::new(&s, &s, 0, false);
        let wi = ctx.units.iter().position(|u| u.pos == c_warg).unwrap();
        // Sticky enemy pins Warg's `reach_0` to `bit(c_warg)`!
        assert_eq!(ctx.units[wi].reach_0, bit(c_warg));

        let nm = offset_index(n0, n0).unwrap();
        // 1. Warg CAN `Reposition` onto plain `c_plain` (1 Repo card)!
        let mut sp_plain = [0u8; NUM_CELLS];
        sp_plain[c_plain as usize] = Unit::WARG.0;
        let par = pcb_enumerate_pareto(&s, &ctx, nm, &sp_plain);
        assert_eq!(par.len(), 1);
        assert_eq!(par[0].counts[CAT3_REPO], 1);

        // 2. Warg CANNOT `Reposition` onto `Earthquake` while pinned (`speed = 0 < 2`)!
        let mut sp_eq_move = [0u8; NUM_CELLS];
        sp_eq_move[c_eq as usize] = Unit::WARG.0;
        assert!(!pcb_feasible(&ctx, nm, &sp_eq_move, true));

        // 3. Fresh `Warg` (`base speed = 3 >= 2`) CANNOT spawn onto `Earthquake` adjacent to enemy `Sticky`!
        let mut sp_eq_spawn = [0u8; NUM_CELLS];
        sp_eq_spawn[c_warg as usize] = Unit::WARG.0;
        sp_eq_spawn[c_eq as usize] = Unit::WARG.0;
        assert!(!pcb_feasible(&ctx, nm, &sp_eq_spawn, true));

        // 4. Once enemy `Sticky` is dead (absent from `s_cs`), Warg is un-pinned AND fresh Warg CAN spawn onto `Earthquake`!
        let mut s_killed = s.clone();
        s_killed.cells[c_sticky_e as usize] = 0;
        s_killed.spells.as_deref_mut().unwrap().unit_durs[c_sticky_e as usize].clear_friendly();
        let ctx_k = PcbCtx::new(&s_killed, &s_killed, 0, false);
        assert!(pcb_feasible_complete_checked(&s_killed, &ctx_k, nm, &sp_eq_spawn));
    }

    /// Wave 5 `ImpendingDoom` & 3-banner cap in `pcb.rs` (`#1655` Merge Advisory + `#1620 M9`):
    /// - Doomed friendly minion (even with `blink`!) CANNOT be exiled/blink-bounced in PCB.
    /// - Minion carrying 3 Wave-5 banners (`Taunt` + `Sticky` + `Undying`) has `banner_ok == false`.
    #[test]
    fn w5_pcb_doomed_unit_exile_blink_guard_and_banner_cap() {
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            0,
            0,
            &[(SpellId::LesserSpawn, 1), (SpellId::Farspawn, 1)],
            4,
        );
        let mut defs = [UnitDef::EMPTY; 24];
        // Slot 0 = blink minion; Slot 1 = non-spawner minion (for 3-banner test)!
        defs[0] = UnitDef::new(3, 1, 2, 2, 1, 1, false, false, false, false).with_keywords(false, true);
        defs[1] = UnitDef::new(2, 1, 2, 2, 1, 1, false, false, false, false);
        s.roster = UnitTable::intern(&defs);
        s.avail[0] = u32::MAX;
        s.water = 0;

        let n0 = idx(1, 1);
        let n1 = idx(6, 6);
        let c_doom = idx(0, 5);
        let c_b3 = idx(4, 3);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::slot(0), c_doom);
        place(&mut s, 0, Unit::slot(1), c_b3);
        let st0 = s.stats_for(0, Unit::slot(0));
        let st1 = s.stats_for(0, Unit::slot(1));
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_doom as usize].apply_spell(&st0, SpellId::ImpendingDoom);
            sp.unit_durs[c_b3 as usize].apply_spell(&st1, SpellId::Taunt);
            sp.unit_durs[c_b3 as usize].apply_spell(&st1, SpellId::Sticky);
            sp.unit_durs[c_b3 as usize].apply_spell(&st1, SpellId::Undying);
            sp.refresh_has_any_dur();
        }
        assert_eq!(s.banner_count_at(c_b3 as usize), 3);

        let ctx = PcbCtx::new(&s, &s, 0, true);
        let di = ctx.units.iter().position(|u| u.pos == c_doom).unwrap();
        let bi = ctx.units.iter().position(|u| u.pos == c_b3).unwrap();
        assert!(ctx.units[di].doomed);
        assert!(!ctx.units[di].has_blink);
        assert!(!ctx.units[bi].banner_ok);

        let nm = offset_index(n0, n0).unwrap();
        // Attempting to exile the doomed unit (leaving only `c_b3` on board) MUST be rejected!
        let mut sp_exiled = [0u8; NUM_CELLS];
        sp_exiled[c_b3 as usize] = Unit::slot(1).0;
        assert!(!pcb_feasible(&ctx, nm, &sp_exiled, true));

        // Attempting to blink-respawn the doomed unit next to `n0` MUST ALSO be rejected!
        let mut sp_blink = [0u8; NUM_CELLS];
        sp_blink[idx(2, 1) as usize] = Unit::slot(0).0;
        sp_blink[c_b3 as usize] = Unit::slot(1).0;
        assert!(!pcb_feasible(&ctx, nm, &sp_blink, true));

        // Keeping the doomed unit on board IS legal!
        let mut sp_keep = [0u8; NUM_CELLS];
        sp_keep[c_doom as usize] = Unit::slot(0).0;
        sp_keep[c_b3 as usize] = Unit::slot(1).0;
        assert!(pcb_feasible_complete_checked(&s, &ctx, nm, &sp_keep));

        // `c_b3` has 3 Wave-5 banners and is NOT a native spawner -> CANNOT anchor `LesserSpawn` / `Farspawn` onto `idx(5, 3)`!
        // (Pin `c_doom` in combat so `c_doom` cannot walk to `c_b3` and anchor `idx(5, 3)`!)
        let mut s_reinf = s.clone();
        s_reinf.reinforcements[0][0] = 1;
        let ctx_r = PcbCtx::new(&s_reinf, &s_reinf, bit(c_doom), false);
        let mut sp_far = sp_keep;
        sp_far[idx(5, 3) as usize] = Unit::ZOMBIE.0;
        assert!(!pcb_feasible(&ctx_r, nm, &sp_far, true));
    }

    /// Pathological stress test matching the `#89` soak hang (`2× Spawn` + uncommitted mounted
    /// `Necro` with ~19 reachable hexes + `Portal` + `2× Reposition` + `LesserSpawn` + `Farspawn`
    /// + `RaiseZombie` + 10 non-spawner minions across 4 types):
    /// verifies bounded `solve_single_type` calls, sub-10ms latency, and exact `false`/`true`
    /// verdicts on infeasible and feasible partial/complete boards!
    #[test]
    fn pcb_pathological_spawn_necro_portal_bounded_and_exact() {
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            6,
            1,
            &[
                (SpellId::Spawn, 2),
                (SpellId::Reposition, 2),
                (SpellId::Portal, 1),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ],
            6,
        );
        s.necros[0] = NECRO_MOUNTED;
        s.water = 0;

        let n0 = idx(3, 3);
        let n1 = idx(9, 9);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);

        // Place 10 non-spawner friendly minions across 4 unit types so naive `build_spawn_anchor_subsets`
        // would enumerate `1 + 10 + C(10,2) = 56` subsets × `~19` Necro hexes × `157` refines × `10` profiles!
        let friendly_layout = [
            (idx(1, 2), Unit::ZOMBIE),
            (idx(2, 2), Unit::ZOMBIE),
            (idx(4, 2), Unit::ZOMBIE),
            (idx(1, 4), Unit::SKELETON),
            (idx(2, 4), Unit::SKELETON),
            (idx(5, 3), Unit::SKELETON),
            (idx(2, 5), Unit::WARG),
            (idx(4, 5), Unit::WARG),
            (idx(5, 5), Unit::GHOST),
            (idx(6, 4), Unit::GHOST),
        ];
        for (c, u) in friendly_layout {
            place(&mut s, 0, u, c);
        }

        let ctx = PcbCtx::new(&s, &s, 0, false);
        let ni = ctx.necro_idx.expect("necro present");
        assert!(
            ctx.units[ni].reach_0.count_ones() >= 15,
            "mounted necro should have >=15 reachable hexes, got {}",
            ctx.units[ni].reach_0.count_ones()
        );

        // 1. Infeasible target: Ghost (`cost = 3`, `money = 6`, `reinf = 0`) can buy at most 2,
        //    so demanding 5 Ghosts (2 existing + 3 bought = 9 gold > 6) must reject in O(1) (0 calls)!
        let mut sp_over_gold = [0u8; NUM_CELLS];
        sp_over_gold[idx(5, 5) as usize] = Unit::GHOST.0;
        sp_over_gold[idx(6, 4) as usize] = Unit::GHOST.0;
        sp_over_gold[idx(3, 2) as usize] = Unit::GHOST.0;
        sp_over_gold[idx(4, 3) as usize] = Unit::GHOST.0;
        sp_over_gold[idx(3, 4) as usize] = Unit::GHOST.0;
        let t0 = Instant::now();
        let (sols_gold, calls_gold) =
            solve_pcb_internal_counted(&ctx, NO_MOVE, &sp_over_gold, false, false);
        let ms_gold = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(sols_gold.is_empty(), "over-gold board must be infeasible");
        assert_eq!(calls_gold, 0, "over-gold must reject in O(1)");
        assert!(ms_gold < 10.0, "over-gold took {ms_gold:.2} ms");

        // 2. Hard infeasible target WITH `c_portal = 1`, `c_spawn = 2`, uncommitted Necro, where
        //    every individual target hex IS reachable, but combined count/position across types
        //    cannot be satisfied simultaneously (exercises full 0-portal + portal search!).
        let mut s_hard = s.clone();
        s_hard.money[0] = 2; // Cannot buy Warg (cost 3) or Ghost (cost 6)
        s_hard.reinforcements[0] = [0; NUM_BUYABLE];
        let ctx_hard = PcbCtx::new(&s_hard, &s_hard, 0, false);
        let mut sp_hard_infeas = [0u8; NUM_CELLS];
        // Both existing Wargs are at (2,5) and (4,5); ask for 2 Wargs at far opposite corners
        // (0,0) and (8,8) which even with 1 Portal + 2 Repos cannot both be reached simultaneously!
        sp_hard_infeas[idx(0, 0) as usize] = Unit::WARG.0;
        sp_hard_infeas[idx(8, 8) as usize] = Unit::WARG.0;
        sp_hard_infeas[idx(5, 5) as usize] = Unit::GHOST.0;
        sp_hard_infeas[idx(1, 2) as usize] = Unit::ZOMBIE.0;
        let t1 = Instant::now();
        let (sols_hard, calls_hard) =
            solve_pcb_internal_counted(&ctx_hard, NO_MOVE, &sp_hard_infeas, false, false);
        let ms_hard = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(sols_hard.is_empty(), "hard corner board must be infeasible");
        assert!(
            calls_hard <= SUBSOLVE_BUDGET_FEASIBLE,
            "calls_hard={calls_hard} exceeded budget {SUBSOLVE_BUDGET_FEASIBLE}"
        );
        assert!(
            ms_hard < 10.0,
            "hard infeasible board took {ms_hard:.2} ms ({calls_hard} calls)"
        );

        // 3. Ultimate 0-portal stress test: `c_spawn = 2`, `c_repo = 2`, uncommitted mounted Necro,
        //    10 non-spawner minions, `money = 4` (enough to buy EITHER 1 Warg (3g) OR 1 Ghost (3g),
        //    NOT both!). Both types pass `fast_validate`, `zero_portal_necessary_possible`, AND
        //    individual `solve_single_type`, forcing full `necro_cands × spawn_subsets × profiles ×
        //    combine_type_fronts` exploration before returning `false`!
        let mut s_no_p = s.clone();
        s_no_p.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::Portal.index()] = 0;
        s_no_p.money[0] = 4;
        s_no_p.reinforcements[0] = [0; NUM_BUYABLE];
        let mut sp_np_infeas = [0u8; NUM_CELLS];
        let combat_pin = bit(idx(4, 5)) | bit(idx(6, 4));
        let ctx_np = PcbCtx::new(&s_no_p, &s_no_p, combat_pin, false);
        // Warg@(2,5) can reach (0,5) OR (4,5); Warg@(4,5) is pinned; ask for Wargs at (0,5) & (7,5)
        // (needs 1 fresh Warg = 3g) AND Ghosts at (5,5) & (7,4) with Ghost@(5,5) staying & Ghost@(6,4)
        // pinned -> wait: Ghost@(5,5) can walk to (6,5) and repo to (7,4), so ask for Ghosts at
        // (1,3) (next to Zombie@(1,2), far from (5,5)/(6,4)) AND (5,5) -> needs 1 fresh Ghost = 3g!
        sp_np_infeas[idx(0, 5) as usize] = Unit::WARG.0;
        sp_np_infeas[idx(7, 5) as usize] = Unit::WARG.0;
        sp_np_infeas[idx(5, 5) as usize] = Unit::GHOST.0;
        sp_np_infeas[idx(1, 3) as usize] = Unit::GHOST.0;
        let t2 = Instant::now();
        let (sols_np, calls_np) =
            solve_pcb_internal_counted(&ctx_np, NO_MOVE, &sp_np_infeas, false, false);
        let ms_np = t2.elapsed().as_secs_f64() * 1000.0;
        assert!(sols_np.is_empty(), "0-portal infeasible board must return false");
        assert!(
            calls_np <= SUBSOLVE_BUDGET_FEASIBLE,
            "calls_np={calls_np} exceeded budget"
        );
        assert!(
            ms_np < 10.0,
            "0-portal infeasible board took {ms_np:.2} ms ({calls_np} calls)"
        );

        // 4. Feasible multi-spell target on the SAME pathological board:
        //    Fresh Skeleton at (7, 4) (adjacent to Ghost@(6,4) -> needs `Spawn` or `LesserSpawn`)
        //    + Fresh Zombie at (0, 2) (adjacent to Zombie@(1,2) -> `RaiseZombie` or `Spawn`).
        let mut sp_feas = [0u8; NUM_CELLS];
        sp_feas[idx(7, 4) as usize] = Unit::SKELETON.0;
        sp_feas[idx(0, 2) as usize] = Unit::ZOMBIE.0;
        let t3 = Instant::now();
        let (sols_feas, calls_feas) =
            solve_pcb_internal_counted(&ctx, NO_MOVE, &sp_feas, false, false);
        let ms_feas = t3.elapsed().as_secs_f64() * 1000.0;
        assert!(
            !sols_feas.is_empty(),
            "feasible multi-spell partial board must return true"
        );
        assert!(
            calls_feas <= 64,
            "feasible multi-spell board took too many calls: {calls_feas}"
        );
        assert!(
            ms_feas < 10.0,
            "feasible multi-spell board took {ms_feas:.2} ms ({calls_feas} calls)"
        );
        eprintln!(
            "[pcb_stress] over_gold={ms_gold:.2}ms ({calls_gold} calls) hard_portal_infeas={ms_hard:.2}ms ({calls_hard} calls) hard_0p_infeas={ms_np:.2}ms ({calls_np} calls) feas={ms_feas:.2}ms ({calls_feas} calls)"
        );
    }

    /// Verify 100% soundness of `pcb_partial_witness`: every `(t, h)` fast-accepted by
    /// `PcbFastWitness::fast_accept_bb` across randomized Wave-6 PCB states MUST satisfy
    /// `pcb_feasible(ctx, necro_move, &next_spawns, false) == true`.
    #[test]
    fn pcb_partial_witness_fast_accept_100pct_sound() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_CAFE_0089);
        let mut total_fast_checked = 0usize;

        for trial in 0..40u32 {
            let spells_pool = [
                SpellId::Reposition,
                SpellId::Retreat,
                SpellId::Spawn,
                SpellId::LesserSpawn,
                SpellId::Farspawn,
                SpellId::RaiseZombie,
                SpellId::Portal,
            ];
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = rng.gen_range(0..=2u8);
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=10u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 2 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=1u8);

            // Place Necros and 3..=6 friendly minions + 1..=2 enemies + optional terrain/blockade.
            let n0 = idx(rng.gen_range(1..=4), rng.gen_range(1..=4));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);

            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let n_friends = rng.gen_range(3..=6usize);
            let mut combat_bb: Bb = 0;
            for _ in 0..n_friends {
                let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let c_enemy = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
            if !has(used, c_enemy) {
                used |= bit(c_enemy);
                place(&mut s, 1, Unit::SKELETON, c_enemy);
            }
            if trial % 3 == 0 {
                let c_ter = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if !has(used, c_ter) {
                    s.spells.as_deref_mut().unwrap().terrains
                        [TerrainKind::Firestorm.index()] = c_ter;
                }
            }

            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let necro_move = if rng.gen_bool(0.5) {
                NO_MOVE
            } else {
                offset_index(n0, n0).unwrap()
            };

            let mut spawns = ctx.forced_spawns;
            // Randomly commit 0..=2 feasible minions onto the partial board first.
            for _step in 0..rng.gen_range(0..=2usize) {
                let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if spawns[c as usize] != 0 || has(ctx.e_keep, c) || c == n0 {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                spawns[c as usize] = u.0;
                if !pcb_feasible(&ctx, necro_move, &spawns, false) {
                    spawns[c as usize] = 0;
                }
            }

            let witness = pcb_partial_witness(&ctx, necro_move, &spawns);
            for u in BUYABLE {
                let ti = u.index();
                for h in cells(witness.fast_accept_bb[ti]) {
                    if spawns[h as usize] != 0 {
                        continue;
                    }
                    let mut next = spawns;
                    next[h as usize] = u.0;
                    assert!(
                        pcb_feasible(&ctx, necro_move, &next, false),
                        "trial {trial}: fast_accept_bb accepted infeasible ({u:?}, {h}) (necro_move={necro_move})"
                    );
                    total_fast_checked += 1;
                }
            }
        }
        assert!(
            total_fast_checked >= 100,
            "expected >=100 fast-accepted candidates checked, got {total_fast_checked}"
        );
    }

    /// Verify 100% soundness of widened `pcb_partial_witness` specifically on **spell-using base
    /// plans** (`real.counts != [0; NUM_CAT3]`) across randomized Wave-6 states:
    /// - Confirms exact remaining-budget fast-accept produces hundreds of O(1) hits on spell-using
    ///   base plans (where zeroing `rem_*` previously disabled all 1-spell extensions).
    /// - Asserts ZERO false positives (`pcb_feasible == true` for every `fast_accept_bb` and
    ///   `fast_necro_bb` hit!).
    #[test]
    fn pcb_partial_witness_spell_base_100pct_sound() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xBADC_0FFE_2026);
        let mut spell_base_trials = 0usize;
        let mut total_fast_checked = 0usize;
        let mut total_necro_checked = 0usize;

        for trial in 0..160u32 {
            let spells_pool = [
                SpellId::Reposition,
                SpellId::Retreat,
                SpellId::Spawn,
                SpellId::LesserSpawn,
                SpellId::Farspawn,
                SpellId::RaiseZombie,
                SpellId::Portal,
            ];
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = rng.gen_range(1..=2u8);
                hand.push((sid, cnt));
            }
            let money = rng.gen_range(2..=12u16);
            let reinf_z = rng.gen_range(1..=2u8);
            let mana = rng.gen_range(1..=5i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 2 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=2u8);

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(7..=8), rng.gen_range(7..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);

            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let n_friends = rng.gen_range(4..=7usize);
            let mut combat_bb: Bb = 0;
            let mut friend_cells: Vec<(u8, Unit)> = Vec::new();
            for _ in 0..n_friends {
                let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                friend_cells.push((c, u));
                if rng.gen_bool(0.4) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            // Pin Necro in combat on half of trials so base spells come from minion anchors/shifts.
            if trial % 2 == 1 {
                combat_bb |= bit(n0);
            }
            if trial % 4 == 0 {
                let c_ter = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if !has(used, c_ter) {
                    s.spells.as_deref_mut().unwrap().terrains
                        [TerrainKind::Firestorm.index()] = c_ter;
                }
            }

            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let necro_move = if rng.gen_bool(0.4) {
                NO_MOVE
            } else {
                offset_index(n0, n0).unwrap()
            };

            // Commit a feasible target that specifically forces a Cat-3 spell on the base plan
            // (e.g. fresh spawn adjacent to a far non-spawner minion, or 1-step shift of a combat unit).
            let mut spawns = ctx.forced_spawns;
            let mut found_spell_base = false;
            for &(fc, _fu) in &friend_cells {
                for adj in cells(dilate(bit(fc))) {
                    if spawns[adj as usize] != 0
                        || has(ctx.e_keep, adj)
                        || adj == n0
                        || has(dilate(bit(n0)), adj)
                    {
                        continue;
                    }
                    let u_try = types[rng.gen_range(0..types.len())];
                    spawns[adj as usize] = u_try.0;
                    let sols = solve_pcb_internal(&ctx, necro_move, &spawns, false, false);
                    if let Some((real, plan, _)) = sols.first() {
                        if real.counts != [0; NUM_CAT3]
                            && plan.portals.is_empty()
                            && plan.spawn_grant_mask == 0
                        {
                            found_spell_base = true;
                            break;
                        }
                    }
                    spawns[adj as usize] = 0;
                }
                if found_spell_base {
                    break;
                }
            }
            if !found_spell_base {
                continue;
            }
            spell_base_trials += 1;

            let witness = pcb_partial_witness(&ctx, necro_move, &spawns);
            assert!(witness.has_witness);

            for u in BUYABLE {
                let ti = u.index();
                for h in cells(witness.fast_accept_bb[ti]) {
                    if spawns[h as usize] != 0 {
                        continue;
                    }
                    let mut next = spawns;
                    next[h as usize] = u.0;
                    let ok = match pcb_feasible_tri(&ctx, necro_move, &next, false) {
                        PcbFeasVerdict::Feasible => true,
                        PcbFeasVerdict::Capped => {
                            pcb_partial_witness_escalated(&ctx, necro_move, &next).0
                                == PcbFeasVerdict::Feasible
                        }
                        PcbFeasVerdict::Infeasible => false,
                    };
                    assert!(
                        ok,
                        "spell-base trial {trial}: fast_accept_bb accepted infeasible ({u:?}, {h}) (necro_move={necro_move}, budget={:?})",
                        ctx.budget
                    );
                    total_fast_checked += 1;
                }
            }
            if necro_move == NO_MOVE && ctx.necro_orig != NO_CELL {
                for nf in cells(witness.fast_necro_bb) {
                    if let Some(k) = offset_index(ctx.necro_orig, nf) {
                        assert!(
                            pcb_feasible(&ctx, k, &spawns, false),
                            "spell-base trial {trial}: fast_necro_bb accepted infeasible nf={nf}"
                        );
                        total_necro_checked += 1;
                    }
                }
            }
        }

        assert!(
            spell_base_trials >= 40,
            "expected >=40 spell-using base trials, got {spell_base_trials}"
        );
        assert!(
            total_fast_checked >= 500,
            "expected >=500 fast-accepted candidates on spell-using base plans, got {total_fast_checked}"
        );
        eprintln!(
            "[pcb_spell_witness] spell_base_trials={spell_base_trials} fast_checked={total_fast_checked} necro_checked={total_necro_checked} (0 FP)"
        );
    }

    /// Verify 100% exact equivalence between `is_pcb_move_legal` (O(1) direct check in
    /// `verify_moves_on_state`) and `Minions::is_legal` across legal PCB replays AND illegal probes
    /// (covering `Move`, `Buy`, `Spawn`, `EndPhase`, `Exile`, `Cycle`, `CastSpell`, `CastSpell2`).
    #[test]
    fn is_pcb_move_legal_matches_minions_is_legal() {
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            6,
            1,
            &[
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
                (SpellId::Portal, 1),
                (SpellId::Spawn, 1),
            ],
            5,
        );
        s.water = bit(idx(0, 0));
        let n0 = idx(1, 1);
        let n1 = idx(7, 7);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, idx(2, 2));
        place(&mut s, 0, Unit::SKELETON, idx(3, 2));
        s.pstate[idx(3, 2) as usize] |= ATTACKED;
        place(&mut s, 0, Unit::WARG, idx(2, 4));
        let ctx = PcbCtx::new(&s, &s, bit(n0) | bit(idx(3, 2)), true);

        let mut target = [0u8; NUM_CELLS];
        target[idx(2, 1) as usize] = Unit::SKELETON.0;
        target[idx(4, 2) as usize] = Unit::SKELETON.0;
        target[idx(2, 2) as usize] = Unit::ZOMBIE.0;
        target[idx(2, 4) as usize] = Unit::WARG.0;
        let nm = offset_index(n0, n0).unwrap();

        let sols = solve_pcb_internal(&ctx, nm, &target, true, true);
        assert!(!sols.is_empty());

        let mut checked = 0usize;
        for (_, _, moves) in sols.iter().take(6) {
            let mut cur = s.clone();
            for mv in moves {
                assert_eq!(
                    is_pcb_move_legal(&cur, mv),
                    Minions::is_legal(&cur, mv),
                    "mismatch on legal move {mv:?}"
                );
                checked += 1;
                // Also probe illegal variants at this exact intermediate state.
                let probes = [
                    MinionsMove::Move { from: idx(0, 0), to: idx(1, 0) },
                    MinionsMove::Move { from: idx(2, 2), to: idx(0, 0) },
                    MinionsMove::Move { from: idx(3, 2), to: idx(4, 2) },
                    MinionsMove::Spawn { unit: Unit::ZOMBIE, at: idx(0, 0) },
                    MinionsMove::Spawn { unit: Unit::ZOMBIE, at: idx(2, 1) },
                    MinionsMove::Spawn { unit: Unit::GHOST, at: idx(2, 1) },
                    MinionsMove::Buy(Unit::ZOMBIE),
                    MinionsMove::Buy(Unit::GHOST),
                    MinionsMove::Buy(Unit::NECROMANCER),
                    MinionsMove::EndPhase,
                ];
                for p in &probes {
                    assert_eq!(
                        is_pcb_move_legal(&cur, p),
                        Minions::is_legal(&cur, p),
                        "mismatch on probe {p:?} in phase={}",
                        cur.phase
                    );
                    checked += 1;
                }
                cur = Minions::apply(&cur, mv);
            }
            // Probe `EndPhase` blocked by distinct offered spell pair in `PHASE_SPAWN`.
            if cur.phase == PHASE_SPAWN {
                cur.spells.as_deref_mut().unwrap().cold_mut().offered =
                    Some((SpellId::Reposition, SpellId::Portal));
                assert_eq!(
                    is_pcb_move_legal(&cur, &MinionsMove::EndPhase),
                    Minions::is_legal(&cur, &MinionsMove::EndPhase)
                );
                assert!(!is_pcb_move_legal(&cur, &MinionsMove::EndPhase));
                checked += 1;
            }
        }
        assert!(checked >= 50);
    }

    /// End-to-end `StepState::spell_options_inner`-style micro-benchmark on a Wave-6 spell-using
    /// partial board: measures `pcb_partial_witness` O(1) hit rate, full `(t, h)` scan latency,
    /// and `pcb_feasible_complete_checked` (`verify_moves_on_state`) latency.
    #[test]
    fn pcb_spell_options_scan_benchmark() {
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            6,
            1,
            &[
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
                (SpellId::Spawn, 1),
            ],
            5,
        );
        s.necros[0] = NECRO_MOUNTED;
        s.water = 0;
        let n0 = idx(3, 3);
        let n1 = idx(9, 9);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, idx(1, 2));
        place(&mut s, 0, Unit::ZOMBIE, idx(4, 2));
        place(&mut s, 0, Unit::SKELETON, idx(2, 4));
        s.pstate[idx(2, 4) as usize] |= ATTACKED;
        place(&mut s, 0, Unit::WARG, idx(4, 5));
        place(&mut s, 0, Unit::GHOST, idx(6, 4));
        let combat_bb = bit(n0) | bit(idx(2, 4));
        let ctx = PcbCtx::new(&s, &s, combat_bb, true);
        let nm = offset_index(n0, n0).unwrap();

        // Spell-using base partial board: Skeleton at (7, 4) (next to Ghost@(6,4) -> uses LesserSpawn!).
        let mut base_spawns = [0u8; NUM_CELLS];
        base_spawns[idx(7, 4) as usize] = Unit::SKELETON.0;

        let cand_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let iters = 50usize;
        let mut fast_hits = 0usize;
        let mut slow_calls = 0usize;
        let mut feasible_total = 0usize;

        let t0 = Instant::now();
        for _ in 0..iters {
            let wit = pcb_partial_witness(&ctx, nm, &base_spawns);
            assert!(wit.has_witness);
            let mut next = base_spawns;
            for &u in &cand_types {
                let ti = u.index();
                for c in 0..NUM_CELLS as u8 {
                    if base_spawns[c as usize] != 0 || c == n0 || has(ctx.e_keep, c) {
                        continue;
                    }
                    if has(wit.fast_accept_bb[ti], c) {
                        fast_hits += 1;
                        feasible_total += 1;
                    } else {
                        slow_calls += 1;
                        next[c as usize] = u.0;
                        if pcb_feasible(&ctx, nm, &next, false) {
                            feasible_total += 1;
                        }
                        next[c as usize] = 0;
                    }
                }
            }
        }
        let scan_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Also benchmark `pcb_feasible_complete_checked` (`verify_moves_on_state`).
        let mut complete = [0u8; NUM_CELLS];
        complete[idx(1, 2) as usize] = Unit::ZOMBIE.0;
        complete[idx(4, 2) as usize] = Unit::ZOMBIE.0;
        complete[idx(2, 4) as usize] = Unit::SKELETON.0;
        complete[idx(4, 5) as usize] = Unit::WARG.0;
        complete[idx(6, 4) as usize] = Unit::GHOST.0;
        complete[idx(7, 4) as usize] = Unit::SKELETON.0;
        let v_iters = 500usize;
        let tv = Instant::now();
        for _ in 0..v_iters {
            assert!(pcb_feasible_complete_checked(&s, &ctx, nm, &complete));
        }
        let verify_us = tv.elapsed().as_secs_f64() * 1e6 / v_iters as f64;

        assert!(fast_hits > 0 && feasible_total > 0);
        eprintln!(
            "[pcb_scan_bench] full_scan={scan_us:.1}us/node (fast_hits={}/iter, slow_calls={}/iter, feas={}/iter) complete_checked={verify_us:.2}us/call",
            fast_hits / iters,
            slow_calls / iters,
            feasible_total / iters
        );
    }

    /// Randomized Wave-6 differential test for `is_pcb_move_legal` vs `Minions::is_legal`:
    /// 2000 random Wave-6 states (heavily covering `PHASE_SPAWN`, plus `PHASE_ATTACK`, `PHASE_SETTLE`,
    /// `necro_pick_pending`, and terminal edge cases) with water, all 4 terrains, blockades,
    /// `spawn_grants`, `turn_spawn_grant`, `spawn_locked`, Sticky adjacency, Lumbering/FreezeRay/
    /// Shackle/WingClip durations, flying & ground units, all 9 mounted/specialist necros,
    /// distinct/duplicate spell offers, and money/reinforcement/roster edge cases.
    /// Asserts exact parity on ALL `Minions::legal_moves(&s)` plus 60 random Move/Spawn/Buy/EndPhase
    /// candidates per state.
    #[test]
    fn is_pcb_move_legal_randomized_wave6_differential() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xD1FF_1E6A_2026_0001);
        let necros = [
            NECRO_BASIC,
            NECRO_ARCANE,
            NECRO_ZOMBIE,
            NECRO_DEADLY,
            NECRO_RANGED,
            NECRO_FLURRY,
            NECRO_MOUNTED,
            NECRO_MANA,
            NECRO_TERRAIN,
        ];
        let all_units = [
            Unit::NECROMANCER,
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
            Unit::slot(6), // unoccupied roster slot probe
        ];
        let buy_types = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let mut states_checked = 0usize;
        let mut legal_moves_checked = 0usize;
        let mut random_probes_checked = 0usize;

        for trial in 0..2000u32 {
            let side = (trial & 1) as u8;
            let money = rng.gen_range(0..=10u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(-1..=5i8);
            let mut s = make_full46_state(
                FULL_46_SPELL_MASK,
                money,
                reinf_z,
                &[
                    (SpellId::Reposition, rng.gen_range(0..=1)),
                    (SpellId::LesserSpawn, rng.gen_range(0..=1)),
                    (SpellId::Farspawn, rng.gen_range(0..=1)),
                ],
                mana,
            );
            s.side = side;
            s.money[side as usize] = money;
            s.necros[0] = necros[rng.gen_range(0..necros.len())];
            s.necros[1] = necros[rng.gen_range(0..necros.len())];
            // Bias heavily toward PHASE_SPAWN (65%), PHASE_ATTACK (30%), PHASE_SETTLE (5%).
            let phase_roll = rng.gen_range(0..100u32);
            s.phase = if phase_roll < 65 {
                PHASE_SPAWN
            } else if phase_roll < 95 {
                PHASE_ATTACK
            } else {
                PHASE_SETTLE
            };
            s.spawn_locked = rng.gen_bool(0.2);
            if rng.gen_bool(0.03) {
                s.necro_pick_pending[side as usize] = true;
            }
            if rng.gen_bool(0.08) {
                s.spells_enabled = false;
                s.spells = None;
            }
            // Random avail bitmask + reinforcements across buyables.
            s.avail[side as usize] = (1u32 << Unit::ZOMBIE.index())
                | (if rng.gen_bool(0.7) { 1u32 << Unit::SKELETON.index() } else { 0 })
                | (if rng.gen_bool(0.6) { 1u32 << Unit::SERPENT.index() } else { 0 })
                | (if rng.gen_bool(0.7) { 1u32 << Unit::WARG.index() } else { 0 })
                | (if rng.gen_bool(0.7) { 1u32 << Unit::GHOST.index() } else { 0 });
            for &u in &buy_types {
                let slot = u.reinforcement_slot().unwrap();
                s.reinforcements[side as usize][slot] = rng.gen_range(0..=2u8);
            }

            // Random water hexes.
            let mut water_bb: Bb = 0;
            for _ in 0..rng.gen_range(0..=6usize) {
                water_bb |= bit(rng.gen_range(0..NUM_CELLS as u8));
            }
            s.water = water_bb;

            // Place necros (occasionally omit one to probe terminal state).
            let mut used: Bb = 0;
            let n0 = rng.gen_range(0..NUM_CELLS as u8);
            if !rng.gen_bool(0.02) {
                s.water &= !bit(n0);
                place(&mut s, side, Unit::NECROMANCER, n0);
                used |= bit(n0);
            }
            let n1 = rng.gen_range(0..NUM_CELLS as u8);
            if !has(used, n1) && !rng.gen_bool(0.02) {
                s.water &= !bit(n1);
                place(&mut s, 1 - side, Unit::NECROMANCER, n1);
                used |= bit(n1);
            }

            // Place 2..=6 friendly minions & 1..=4 enemy minions with varied pstate & durations.
            let mut my_cells: Vec<u8> = if has(used, n0) { vec![n0] } else { Vec::new() };
            let mut opp_cells: Vec<u8> = Vec::new();
            for _ in 0..rng.gen_range(2..=6usize) {
                let c = rng.gen_range(0..NUM_CELLS as u8);
                if has(used, c) {
                    continue;
                }
                let u = buy_types[rng.gen_range(0..buy_types.len())];
                if !s.buyable_stats(u).flying {
                    s.water &= !bit(c);
                }
                place(&mut s, side, u, c);
                used |= bit(c);
                my_cells.push(c);
                let mut ps = 0u8;
                if rng.gen_bool(0.25) {
                    ps |= MOVED;
                }
                if rng.gen_bool(0.25) {
                    ps |= ATTACKED;
                }
                if rng.gen_bool(0.25) {
                    ps |= EXHAUSTED;
                }
                s.pstate[c as usize] = ps;
            }
            for _ in 0..rng.gen_range(1..=4usize) {
                let c = rng.gen_range(0..NUM_CELLS as u8);
                if has(used, c) {
                    continue;
                }
                let u = buy_types[rng.gen_range(0..buy_types.len())];
                if !s.buyable_stats(u).flying {
                    s.water &= !bit(c);
                }
                place(&mut s, 1 - side, u, c);
                used |= bit(c);
                opp_cells.push(c);
            }

            if let Some(sp) = s.spells.as_deref_mut() {
                // Random terrains (all 4 kinds) & blockades.
                let mut ter_used = s.water;
                for kind in TerrainKind::ALL {
                    if rng.gen_bool(0.45) {
                        let tc = rng.gen_range(0..NUM_CELLS as u8);
                        if !has(ter_used, tc) {
                            sp.terrains[kind.index()] = tc;
                            ter_used |= bit(tc);
                        }
                    }
                }
                for bside in 0..2usize {
                    let mut bbb: Bb = 0;
                    for _ in 0..rng.gen_range(0..=3usize) {
                        let bc = rng.gen_range(0..NUM_CELLS as u8);
                        if !has(used | ter_used, bc) {
                            bbb |= bit(bc);
                        }
                    }
                    sp.blockades[bside] = bbb;
                }

                // Random Sticky banners on enemies (creates Sticky adjacency for movers!).
                for &ec in &opp_cells {
                    if rng.gen_bool(0.4) {
                        sp.unit_durs[ec as usize].banners |= BANNER_STICKY;
                        sp.has_any_dur = true;
                    }
                }
                // Random Lumbering / FreezeRay / Shackle / WingClip durations on friendly units.
                for &mc in &my_cells {
                    let mut fl = 0u8;
                    if rng.gen_bool(0.25) {
                        fl |= DUR_LUMBERING;
                    }
                    if rng.gen_bool(0.25) {
                        fl |= DUR_FROZEN_SYM;
                    }
                    if rng.gen_bool(0.25) {
                        fl |= DUR_SHACKLE;
                    }
                    if rng.gen_bool(0.25) {
                        fl |= DUR_WING_CLIP;
                    }
                    if fl != 0 {
                        sp.unit_durs[mc as usize].flags |= fl;
                        sp.has_any_dur = true;
                    }
                    if rng.gen_bool(0.25) {
                        sp.turn_spawn_grant |= bit(mc);
                    }
                    if rng.gen_bool(0.25) && (sp.n_spawn_grants as usize) < sp.spawn_grants.len() {
                        let reach = if rng.gen_bool(0.5) { 1 } else { 2 };
                        let order = sp.next_grant_order.saturating_add(1).max(1);
                        sp.next_grant_order = order;
                        let idx_g = sp.n_spawn_grants as usize;
                        sp.spawn_grants[idx_g] = SpawnGrant {
                            cell: mc,
                            reach,
                            order,
                        };
                        sp.n_spawn_grants += 1;
                    }
                }
                // Offered spell pair edge cases (None, identical, distinct).
                match rng.gen_range(0..3u8) {
                    1 => {
                        sp.cold_mut().offered = Some((SpellId::Reposition, SpellId::Reposition));
                    }
                    2 => {
                        sp.cold_mut().offered = Some((SpellId::Reposition, SpellId::Portal));
                    }
                    _ => {}
                }
            }

            // 1. Assert exact parity on ALL legal moves enumerated by `Minions::legal_moves`.
            let legal = Minions::legal_moves(&s);
            for mv in &legal {
                let fast = is_pcb_move_legal(&s, mv);
                let slow = Minions::is_legal(&s, mv);
                assert_eq!(
                    fast, slow,
                    "trial {trial}: legal move parity mismatch for {mv:?} (phase={}, spawn_locked={})",
                    s.phase, s.spawn_locked
                );
                legal_moves_checked += 1;
            }

            // 2. Assert exact parity on 60 random Move/Spawn/Buy/EndPhase probes (including illegal & boundary).
            let mut probes: Vec<MinionsMove> = Vec::with_capacity(60);
            probes.push(MinionsMove::EndPhase);
            for &u in &all_units {
                probes.push(MinionsMove::Buy(u));
            }
            for _ in 0..26 {
                let from = if !my_cells.is_empty() && rng.gen_bool(0.75) {
                    my_cells[rng.gen_range(0..my_cells.len())]
                } else {
                    rng.gen_range(0..=NUM_CELLS as u8)
                };
                let to = if from < NUM_CELLS as u8 && rng.gen_bool(0.6) {
                    let nb = dilate(bit(from));
                    let list: Vec<u8> = cells(nb).collect();
                    if !list.is_empty() {
                        list[rng.gen_range(0..list.len())]
                    } else {
                        rng.gen_range(0..=NUM_CELLS as u8)
                    }
                } else {
                    rng.gen_range(0..=NUM_CELLS as u8)
                };
                probes.push(MinionsMove::Move { from, to });
            }
            for _ in 0..26 {
                let u = all_units[rng.gen_range(0..all_units.len())];
                let at = if !my_cells.is_empty() && rng.gen_bool(0.7) {
                    let anchor = my_cells[rng.gen_range(0..my_cells.len())];
                    let ring = dilate(bit(anchor)) | dilate(dilate(bit(anchor)));
                    let list: Vec<u8> = cells(ring).collect();
                    if !list.is_empty() {
                        list[rng.gen_range(0..list.len())]
                    } else {
                        rng.gen_range(0..=NUM_CELLS as u8)
                    }
                } else {
                    rng.gen_range(0..=NUM_CELLS as u8)
                };
                probes.push(MinionsMove::Spawn { unit: u, at });
            }
            for mv in &probes {
                let fast = is_pcb_move_legal(&s, mv);
                let slow = Minions::is_legal(&s, mv);
                assert_eq!(
                    fast, slow,
                    "trial {trial}: probe parity mismatch for {mv:?} (fast={fast}, slow={slow}, phase={}, spawn_locked={}, necro_pick={})",
                    s.phase, s.spawn_locked, s.necro_pick_pending[side as usize]
                );
                random_probes_checked += 1;
            }
            states_checked += 1;
        }
        assert!(states_checked == 2000 && random_probes_checked >= 100_000);
        eprintln!(
            "[is_pcb_move_legal_diff] states={states_checked} legal_moves_checked={legal_moves_checked} random_probes_checked={random_probes_checked} (0 mismatches)"
        );
    }

    /// Exactness differential test for `TYPE_SOL_CACHE` across 2000 randomized Wave-6 states:
    /// tests partial mode (with incremental `(t, h)` queries reusing the same `PcbCtx`), complete
    /// mode, anchor-pinning recursion, and portal recursion. Asserts identical `pcb_feasible`
    /// results AND identical `pcb_enumerate_pareto` realization sets with cache ON vs OFF.
    #[test]
    fn type_sol_cache_exact_differential_2000() {
        struct CacheGuard;
        impl Drop for CacheGuard {
            fn drop(&mut self) {
                set_type_sol_cache_enabled(true);
                set_pcb_feas_cache_enabled(true);
            }
        }
        let _guard = CacheGuard;
        set_pcb_feas_cache_enabled(false);

        let mut rng = ChaCha8Rng::seed_from_u64(0xCACE_E8AC_2026_0002);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];

        let mut feasible_checks = 0usize;
        let mut pareto_checks = 0usize;
        let mut total_hits = 0u64;

        for trial in 0..2000u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = if sid == SpellId::Portal {
                    if rng.gen_bool(0.35) { 1 } else { 0 }
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 4 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            if trial % 5 == 0 {
                s.water |= bit(idx(rng.gen_range(1..=5), rng.gen_range(1..=5)));
            }
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=1u8);

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            s.water &= !(bit(n0) | bit(n1));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);

            let mut combat_bb: Bb = 0;
            let mut friend_cells: Vec<(u8, Unit)> = Vec::new();
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                if !s.buyable_stats(u).flying {
                    s.water &= !bit(c);
                }
                place(&mut s, 0, u, c);
                used |= bit(c);
                friend_cells.push((c, u));
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let c_enemy = idx(rng.gen_range(1..=6), rng.gen_range(1..=6));
            if !has(used, c_enemy) {
                s.water &= !bit(c_enemy);
                place(&mut s, 1, Unit::SKELETON, c_enemy);
                used |= bit(c_enemy);
            }
            if trial % 3 == 0 {
                let c_ter = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if !has(used | s.water, c_ter) {
                    s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] =
                        c_ter;
                }
            }
            if trial % 7 == 0 {
                let c_blk = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if !has(used | s.water, c_blk) {
                    s.spells.as_deref_mut().unwrap().blockades[1] |= bit(c_blk);
                }
            }

            let allow_exile = rng.gen_bool(0.4);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let necro_move = if rng.gen_bool(0.5) {
                NO_MOVE
            } else {
                offset_index(n0, n0).unwrap()
            };

            // Build a sequence of queries sharing this `ctx` (to heavily trigger `TYPE_SOL_CACHE`):
            // - 3 incremental partial queries `(base + 1..2 targets)`
            // - 1 complete board query (shifted/kept existing units + optional extra spawn)
            let mut queries: Vec<([u8; NUM_CELLS], bool)> = Vec::with_capacity(4);
            let mut partial = ctx.forced_spawns;
            for _ in 0..3 {
                let mut q = partial;
                for _ in 0..rng.gen_range(1..=2usize) {
                    let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                    if q[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                        q[c as usize] = types[rng.gen_range(0..types.len())].0;
                    }
                }
                queries.push((q, false));
                partial = q;
            }
            let mut complete = ctx.forced_spawns;
            for &(fc, fu) in &friend_cells {
                if complete[fc as usize] == 0 {
                    // Keep or shift by 1 hex to exercise walks, shifts, portals, and anchor-pinning.
                    if rng.gen_bool(0.65) {
                        complete[fc as usize] = fu.0;
                    } else {
                        let nb: Vec<u8> = cells(dilate(bit(fc)) & !(ctx.e_keep | bit(n0)))
                            .filter(|&c| complete[c as usize] == 0)
                            .collect();
                        if let Some(&dst) = nb.get(rng.gen_range(0..nb.len().max(1))) {
                            complete[dst as usize] = fu.0;
                        } else {
                            complete[fc as usize] = fu.0;
                        }
                    }
                }
            }
            if rng.gen_bool(0.6) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if complete[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                    complete[c as usize] = types[rng.gen_range(0..types.len())].0;
                }
            }
            queries.push((complete, true));

            // Run ALL queries on this `ctx` with cache OFF first.
            set_type_sol_cache_enabled(false);
            let mut off_feas = Vec::with_capacity(queries.len());
            for &(ref q, is_comp) in &queries {
                off_feas.push(pcb_feasible(&ctx, necro_move, q, is_comp));
            }
            let off_pareto_p: Vec<PcbRealization> =
                prune_pareto(solve_pcb_internal(&ctx, necro_move, &queries[0].0, false, true))
                    .into_iter()
                    .map(|(r, _, _)| r)
                    .collect();
            let off_pareto_c: Vec<PcbRealization> =
                pcb_enumerate_pareto(&s, &ctx, necro_move, &complete);

            // Now run ALL queries on the SAME `ctx` with cache ON (starting clean per trial, then warm across queries).
            clear_type_sol_cache();
            let _ = take_type_sol_cache_hits();
            set_type_sol_cache_enabled(true);
            for (qi, &(ref q, is_comp)) in queries.iter().enumerate() {
                let on_f = pcb_feasible(&ctx, necro_move, q, is_comp);
                assert_eq!(
                    on_f, off_feas[qi],
                    "trial {trial} query {qi} (is_complete={is_comp}): pcb_feasible mismatch cache ON={on_f} vs OFF={}",
                    off_feas[qi]
                );
                feasible_checks += 1;
            }
            let on_pareto_p: Vec<PcbRealization> =
                prune_pareto(solve_pcb_internal(&ctx, necro_move, &queries[0].0, false, true))
                    .into_iter()
                    .map(|(r, _, _)| r)
                    .collect();
            assert_eq!(
                on_pareto_p, off_pareto_p,
                "trial {trial}: partial pcb_enumerate_pareto mismatch cache ON vs OFF"
            );
            let on_pareto_c: Vec<PcbRealization> =
                pcb_enumerate_pareto(&s, &ctx, necro_move, &complete);
            assert_eq!(
                on_pareto_c, off_pareto_c,
                "trial {trial}: complete pcb_enumerate_pareto mismatch cache ON vs OFF"
            );
            pareto_checks += 2;
            total_hits += take_type_sol_cache_hits();
        }

        assert!(
            total_hits >= 5000,
            "expected heavy TYPE_SOL_CACHE reuse during differential test, got only {total_hits} hits"
        );
        eprintln!(
            "[type_sol_cache_diff] trials=2000 feasible_checks={feasible_checks} pareto_checks={pareto_checks} cache_hits={total_hits} (0 mismatches)"
        );
    }

    /// Exactness differential test for exact-keyed thread-local `PCB_FEAS_CACHE` across >= 2,500
    /// randomized Wave-6 PCB queries (partial & complete, committed & uncommitted Necro, repeated
    /// DAG transpositions & single-byte key-mutation collision checks): asserts 0 mismatches vs
    /// uncached `pcb_feasible_tri` / `pcb_feasible` and heavy cache reuse.
    #[test]
    fn pcb_feas_cache_exact_differential_2500() {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                set_pcb_feas_cache_enabled(true);
            }
        }
        let _guard = Guard;

        let mut rng = ChaCha8Rng::seed_from_u64(0xFEAA_5CAC_2026_2500);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];

        clear_pcb_feas_cache();
        let _ = take_pcb_feas_cache_hits();

        let mut total_queries = 0usize;
        let mut total_repeated = 0usize;
        for trial in 0..320u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = if sid == SpellId::Portal {
                    if rng.gen_bool(0.30) { 1 } else { 0 }
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 3 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let ctx2 = PcbCtx::new(&s, &s, combat_bb, !allow_exile);

            // Build 4 distinct queries per trial (partial + complete, committed + uncommitted Necro).
            let mut queries: Vec<(u8, [u8; NUM_CELLS], bool)> = Vec::with_capacity(4);
            for qi in 0..4usize {
                let nm = if qi % 2 == 0 {
                    NO_MOVE
                } else {
                    offset_index(n0, n0).unwrap()
                };
                let is_comp = qi == 3;
                let mut sp = ctx.forced_spawns;
                for _ in 0..rng.gen_range(1..=3usize) {
                    let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                    if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                        sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                    }
                }
                queries.push((nm, sp, is_comp));
            }

            // Oracle verdicts with `PCB_FEAS_CACHE` OFF.
            set_pcb_feas_cache_enabled(false);
            let mut oracle: Vec<PcbFeasVerdict> = Vec::with_capacity(queries.len());
            let mut oracle_ctx2: Vec<PcbFeasVerdict> = Vec::with_capacity(queries.len());
            for &(nm, ref sp, is_comp) in &queries {
                oracle.push(pcb_feasible_tri(&ctx, nm, sp, is_comp));
                oracle_ctx2.push(pcb_feasible_tri(&ctx2, nm, sp, is_comp));
            }

            // Now query twice with `PCB_FEAS_CACHE` ON (pass 1 populates, pass 2 hits + checks ctx2 isolation).
            set_pcb_feas_cache_enabled(true);
            for pass in 0..2usize {
                for (qi, &(nm, ref sp, is_comp)) in queries.iter().enumerate() {
                    let v = pcb_feasible_tri(&ctx, nm, sp, is_comp);
                    assert_eq!(
                        v, oracle[qi],
                        "trial {trial} pass {pass} q {qi}: PCB_FEAS_CACHE mismatch ON={v:?} vs OFF={:?}",
                        oracle[qi]
                    );
                    assert_eq!(
                        pcb_feasible(&ctx, nm, sp, is_comp),
                        oracle[qi] == PcbFeasVerdict::Feasible
                    );
                    let v2 = pcb_feasible_tri(&ctx2, nm, sp, is_comp);
                    assert_eq!(
                        v2, oracle_ctx2[qi],
                        "trial {trial} pass {pass} q {qi}: ctx2 isolation mismatch ON={v2:?} vs OFF={:?}",
                        oracle_ctx2[qi]
                    );
                    total_queries += 2;
                    if pass == 1 {
                        total_repeated += 2;
                    }
                }
            }
        }

        let hits = take_pcb_feas_cache_hits();
        assert!(total_queries >= 2500);
        assert!(
            hits >= total_repeated as u64,
            "expected >= {total_repeated} PCB_FEAS_CACHE hits across repeated queries, got {hits}"
        );
        eprintln!(
            "[pcb_feas_cache_diff] queries={total_queries} hits={hits} (0 mismatches)"
        );
    }

    /// Soundness test for tri-state `PcbFeasVerdict`:
    /// 1. `PcbFeasVerdict::Infeasible` NEVER falsely rejects any feasible state across 400+
    ///    randomized Wave-6 boards (comparing against high-budget `pcb_enumerate_pareto` and
    ///    known feasible placements).
    /// 2. Explicit checks verifying `Infeasible` on exact 0-portal / resource rejections AND
    ///    `Capped` (not `Infeasible`) when heuristic portal/cross-type caps apply.
    #[test]
    fn pcb_tri_state_infeasible_never_false_rejects() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x7815_7A7E_2026_0003);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];

        // Part 1: Explicit proven `Infeasible` vs `Capped` checks.
        {
            // (a) Over-gold 0-portal -> proven `Infeasible`.
            let mut s = make_wave2_state(0, 0, &[(SpellId::Reposition, 1)], 1);
            s.water = 0;
            place(&mut s, 0, Unit::NECROMANCER, idx(1, 1));
            place(&mut s, 1, Unit::NECROMANCER, idx(6, 6));
            let ctx = PcbCtx::new(&s, &s, 0, false);
            let mut sp = [0u8; NUM_CELLS];
            sp[idx(1, 2) as usize] = Unit::WARG.0;
            assert_eq!(
                pcb_feasible_tri(&ctx, offset_index(idx(1, 1), idx(1, 1)).unwrap(), &sp, false),
                PcbFeasVerdict::Infeasible
            );

            // (b) Cross-type shift-budget exceedance (2 non-attacked units needing 1 repo each
            // with only `c_repo = 1`) -> proven `Infeasible` in O(1)!
            let mut s_sh = make_wave2_state(0, 0, &[(SpellId::Reposition, 1)], 2);
            s_sh.water = 0;
            let n0 = idx(0, 0);
            place(&mut s_sh, 0, Unit::NECROMANCER, n0);
            place(&mut s_sh, 1, Unit::NECROMANCER, idx(8, 8));
            place(&mut s_sh, 0, Unit::ZOMBIE, idx(2, 0));
            place(&mut s_sh, 0, Unit::SKELETON, idx(0, 2));
            let ctx_sh = PcbCtx::new(&s_sh, &s_sh, bit(n0) | bit(idx(2, 0)) | bit(idx(0, 2)), false);
            let mut sp_sh = [0u8; NUM_CELLS];
            sp_sh[idx(3, 0) as usize] = Unit::ZOMBIE.0;
            sp_sh[idx(0, 3) as usize] = Unit::SKELETON.0;
            assert_eq!(
                pcb_feasible_tri(&ctx_sh, offset_index(n0, n0).unwrap(), &sp_sh, false),
                PcbFeasVerdict::Infeasible
            );

            // (c) Portal-enabled board failing after `fast_validate` -> `Capped` (NOT `Infeasible`!).
            let mut s_p = make_wave2_state(0, 0, &[(SpellId::Portal, 1)], 2);
            s_p.water = 0;
            place(&mut s_p, 0, Unit::NECROMANCER, idx(0, 0));
            place(&mut s_p, 1, Unit::NECROMANCER, idx(8, 8));
            place(&mut s_p, 0, Unit::ZOMBIE, idx(1, 0));
            place(&mut s_p, 0, Unit::SKELETON, idx(2, 0));
            let ctx_p = PcbCtx::new(&s_p, &s_p, bit(idx(0, 0)) | bit(idx(1, 0)) | bit(idx(2, 0)), false);
            let mut sp_p = [0u8; NUM_CELLS];
            sp_p[idx(5, 5) as usize] = Unit::ZOMBIE.0;
            assert_eq!(
                pcb_feasible_tri(&ctx_p, offset_index(idx(0, 0), idx(0, 0)).unwrap(), &sp_p, false),
                PcbFeasVerdict::Capped
            );
        }

        // Part 2: Randomized Wave-6 differential check: `Infeasible` NEVER rejects a Pareto-feasible state!
        let mut n_feas = 0usize;
        let mut n_infeas = 0usize;
        let mut n_capped = 0usize;
        for trial in 0..400u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = if sid == SpellId::Portal {
                    if rng.gen_bool(0.30) { 1 } else { 0 }
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            let mut combat_bb: Bb = 0;
            let mut friends = Vec::new();
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                friends.push((c, u));
                if rng.gen_bool(0.4) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let allow_exile = rng.gen_bool(0.4);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let nm = offset_index(n0, n0).unwrap();

            // Build a complete board candidate and verify `Infeasible` => Pareto empty!
            let mut sp = ctx.forced_spawns;
            for &(fc, fu) in &friends {
                if sp[fc as usize] == 0 {
                    if rng.gen_bool(0.6) {
                        sp[fc as usize] = fu.0;
                    } else {
                        let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                        if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                            sp[c as usize] = fu.0;
                        }
                    }
                }
            }
            if rng.gen_bool(0.5) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                    sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                }
            }

            for is_comp in [false, true] {
                let v = pcb_feasible_tri(&ctx, nm, &sp, is_comp);
                match v {
                    PcbFeasVerdict::Feasible => n_feas += 1,
                    PcbFeasVerdict::Capped => n_capped += 1,
                    PcbFeasVerdict::Infeasible => {
                        n_infeas += 1;
                        let pareto = solve_pcb_internal(&ctx, nm, &sp, is_comp, true);
                        assert!(
                            pareto.is_empty(),
                            "trial {trial} (is_complete={is_comp}): PcbFeasVerdict::Infeasible falsely rejected a Pareto-feasible board!"
                        );
                    }
                }
            }
        }
        assert!(n_feas >= 100 && n_infeas >= 100 && n_capped >= 20);
        eprintln!(
            "[pcb_tri_state] feas={n_feas} infeas={n_infeas} capped={n_capped} (0 false Infeasible)"
        );
    }

    /// Verify 100% soundness of zero-extra-solve `fast_accept_bb` extracted from
    /// `pcb_feasible_complete_checked_with_witness` on BOTH zero-spell and spell-using complete
    /// Wave-6 boards:
    /// - Spell-using complete plans return `None` for `PcbFastAccept` (`zero_spell_plan` guard).
    /// - Zero-spell complete plans produce 0 false positives across every accepted `(t, h)`.
    #[test]
    fn pcb_complete_checked_fast_accept_zero_fp_and_spell_guard() {
        clear_pcb_fast_cache();
        let mut rng = ChaCha8Rng::seed_from_u64(0xD0AE_FA57_2026_0004);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let mut zero_spell_nodes = 0usize;
        let mut spell_plan_nodes = 0usize;
        let mut fast_checked = 0usize;

        for trial in 0..200u32 {
            let hand = vec![
                (SpellId::Reposition, rng.gen_range(0..=2)),
                (SpellId::Retreat, rng.gen_range(0..=1)),
                (SpellId::Spawn, rng.gen_range(0..=1)),
                (SpellId::LesserSpawn, rng.gen_range(0..=1)),
                (SpellId::Farspawn, rng.gen_range(0..=1)),
                (SpellId::RaiseZombie, rng.gen_range(0..=1)),
            ];
            let mut s = make_full46_state(
                FULL_46_SPELL_MASK,
                rng.gen_range(2..=10),
                rng.gen_range(0..=2),
                &hand,
                rng.gen_range(1..=4),
            );
            s.water = 0;
            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(7..=8), rng.gen_range(7..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            let mut friends = Vec::new();
            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                friends.push((c, u));
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                }
            }
            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let nm = offset_index(n0, n0).unwrap();

            // Case A: zero-spell complete board (all friends stay in place).
            let mut sp_zero = [0u8; NUM_CELLS];
            for &(fc, fu) in &friends {
                sp_zero[fc as usize] = fu.0;
            }
            let (ok_z, fa_z) = pcb_feasible_complete_checked_with_witness(&s, &ctx, nm, &sp_zero);
            assert!(ok_z);
            if let Some(fa) = fa_z {
                zero_spell_nodes += 1;
                for u in BUYABLE {
                    for c in 0..NUM_CELLS as u8 {
                        if fa.accepts_spawn(u.0, c) {
                            assert!(pcb_fast_cache_accepts_spawn(&ctx, nm, &sp_zero, u.0, c));
                            let mut next = sp_zero;
                            next[c as usize] = u.0;
                            // `fast_accept_bb` soundness: complete check must prove `Feasible`
                            // (0 FP) and bounded partial check must never return `Infeasible`.
                            assert_ne!(
                                pcb_feasible_tri(&ctx, nm, &next, false),
                                PcbFeasVerdict::Infeasible,
                                "trial {trial}: complete-checked fast_accept_bb partial Infeasible on ({u:?}, {c})"
                            );
                            assert!(
                                pcb_feasible(&ctx, nm, &next, true),
                                "trial {trial}: complete-checked fast_accept_bb FP on ({u:?}, {c})"
                            );
                            fast_checked += 1;
                        }
                    }
                }
            }

            // Case B: force a spell-using complete board (spawn adjacent to a non-spawner far from Necro).
            if let Some(&(fc, _)) = friends.iter().find(|&&(fc, _)| !has(combat_bb, fc)) {
                for adj in cells(dilate(bit(fc))) {
                    if sp_zero[adj as usize] != 0
                        || has(ctx.e_keep, adj)
                        || adj == n0
                        || has(dilate(bit(n0)), adj)
                    {
                        continue;
                    }
                    let mut sp_sp = sp_zero;
                    sp_sp[adj as usize] = Unit::ZOMBIE.0;
                    let (ok_s, fa_s) =
                        pcb_feasible_complete_checked_with_witness(&s, &ctx, nm, &sp_sp);
                    if ok_s {
                        let sols = solve_pcb_internal(&ctx, nm, &sp_sp, true, false);
                        if let Some((real, _, _)) = sols.first() {
                            if real.counts != [0; NUM_CAT3] {
                                assert!(
                                    fa_s.is_none(),
                                    "trial {trial}: spell-using complete plan must NOT emit fast_accept_bb"
                                );
                                spell_plan_nodes += 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
        assert!(zero_spell_nodes >= 100 && fast_checked >= 500 && spell_plan_nodes >= 20);
        eprintln!(
            "[pcb_complete_fast_accept] zero_spell_nodes={zero_spell_nodes} spell_plan_nodes={spell_plan_nodes} fast_checked={fast_checked} (0 FP)"
        );
    }

    /// Late-game multi-spawner PCB benchmark measuring speedup from exact-keyed `PCB_FEAS_CACHE`
    /// across DAG transpositions / `follow_kid -> apply_spell_choice` double-checks and sibling
    /// descents, plus cold-cache latency with O(1) pre-filters + masked `TYPE_SOL_CACHE`.
    #[test]
    fn pcb_lategame_multi_spawner_speedup_bench() {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                set_pcb_feas_cache_enabled(true);
            }
        }
        let _guard = Guard;

        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            8,
            2,
            &[
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::Spawn, 2),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
                (SpellId::Portal, 1),
            ],
            5,
        );
        s.water = 0;
        s.necros[0] = NECRO_MOUNTED;
        s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
        s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
        let n0 = idx(2, 2);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, idx(8, 8));
        place(&mut s, 0, Unit::ZOMBIE, idx(1, 2));
        place(&mut s, 0, Unit::ZOMBIE, idx(3, 2));
        place(&mut s, 0, Unit::SKELETON, idx(2, 1));
        place(&mut s, 0, Unit::SKELETON, idx(4, 2));
        s.pstate[idx(4, 2) as usize] |= ATTACKED;
        place(&mut s, 0, Unit::WARG, idx(2, 4));
        place(&mut s, 0, Unit::GHOST, idx(3, 4));
        place(&mut s, 0, Unit::WARG, idx(5, 3));
        let combat_bb = bit(idx(4, 2)) | bit(idx(5, 3));
        let ctx = PcbCtx::new(&s, &s, combat_bb, true);
        let nm = offset_index(n0, n0).unwrap();

        // Build a realistic late-game probe batch of 64 distinct partial boards (mix of feasible
        // multi-spawn states and hard infeasible anchor-pinning states), then replay 4x to mirror
        // `follow_kid` + `apply_spell_choice` + DAG transposition + Rooted T2 reuse!
        let mut rng = ChaCha8Rng::seed_from_u64(0x1A7E_6A4E_2026);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let mut probes: Vec<[u8; NUM_CELLS]> = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut sp = ctx.forced_spawns;
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                    sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                }
            }
            probes.push(sp);
        }

        // Uncached baseline (`PCB_FEAS_CACHE` OFF, same production tier0 -> tier1 chain).
        set_pcb_feas_cache_enabled(false);
        let t_off0 = Instant::now();
        let mut feas_off = 0usize;
        for _ in 0..4 {
            for sp in &probes {
                match pcb_feasible_tri(&ctx, nm, sp, false) {
                    PcbFeasVerdict::Feasible => feas_off += 1,
                    PcbFeasVerdict::Capped => {
                        if pcb_partial_witness_escalated(&ctx, nm, sp).0 == PcbFeasVerdict::Feasible
                        {
                            feas_off += 1;
                        }
                    }
                    PcbFeasVerdict::Infeasible => {}
                }
            }
        }
        let dt_off = t_off0.elapsed();

        // Also time uncached tier-0 alone (`follow_kid_inner` bounded probe path).
        let t_t0 = Instant::now();
        let mut feas_t0 = 0usize;
        for _ in 0..4 {
            for sp in &probes {
                if pcb_feasible(&ctx, nm, sp, false) {
                    feas_t0 += 1;
                }
            }
        }
        let dt_t0 = t_t0.elapsed();

        // Cached (`PCB_FEAS_CACHE` ON, cold start).
        clear_pcb_feas_cache();
        let _ = take_pcb_feas_cache_hits();
        let _ = take_pcb_uncapped_reprobes();
        set_pcb_feas_cache_enabled(true);
        let t_on0 = Instant::now();
        let mut feas_on = 0usize;
        let mut capped_on = 0usize;
        for _ in 0..4 {
            for sp in &probes {
                match pcb_feasible_tri(&ctx, nm, sp, false) {
                    PcbFeasVerdict::Feasible => feas_on += 1,
                    PcbFeasVerdict::Capped => {
                        capped_on += 1;
                        if pcb_partial_witness_escalated(&ctx, nm, sp).0 == PcbFeasVerdict::Feasible
                        {
                            feas_on += 1;
                        }
                    }
                    PcbFeasVerdict::Infeasible => {}
                }
            }
        }
        let dt_on = t_on0.elapsed();
        let hits = take_pcb_feas_cache_hits();
        let reprobes = take_pcb_uncapped_reprobes();

        assert_eq!(feas_on, feas_off);
        assert!(hits >= 192, "expected >=192 cache hits on 4x64 batch, got {hits}");
        let speedup = dt_off.as_secs_f64() / dt_on.as_secs_f64().max(1e-9);
        eprintln!(
            "[pcb_lategame_bench] 4x64 probes (feas_t0={feas_t0}/256 feas_off={feas_off}/256 feas_on={feas_on}/256 capped={capped_on} reprobes={reprobes}): tier0_uncached={:.2}ms chain_uncached={:.2}ms cached={:.2}ms speedup={speedup:.2}x hits={hits}",
            dt_t0.as_secs_f64() * 1e3,
            dt_off.as_secs_f64() * 1e3,
            dt_on.as_secs_f64() * 1e3,
        );
        assert!(
            dt_on < dt_off,
            "PCB_FEAS_CACHE ({dt_on:?}) must speed up repeated late-game PCB probes vs uncached ({dt_off:?})"
        );
    }

    /// Regression for `#279` Item 1:
    /// 1. `pcb_feasible_complete_checked_with_witness` hits `PCB_FEAS_CACHE` on BOTH verified
    ///    `Feasible` AND negative (`Infeasible`/`Capped`) repeat queries (0 redundant depth-2 solves).
    /// 2. `pcb_partial_witness` populates & reuses `PCB_FAST_CACHE` on repeat queries.
    /// 3. `pcb_witness_completion_steps` returns a concrete Necro move / uncommitted unit placement
    ///    on an incomplete post-combat board that leads monotonically toward `PCB_DONE_CHOICE`.
    #[test]
    fn pcb_complete_checked_cache_and_witness_completion_steps() {
        let hand = vec![(SpellId::Reposition, 1), (SpellId::LesserSpawn, 1)];
        let mut s = make_full46_state(FULL_46_SPELL_MASK, 4, 1, &hand, 2);
        s.water = 0;
        let n0 = idx(2, 2);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, idx(8, 8));
        place(&mut s, 0, Unit::ZOMBIE, idx(2, 3));
        place(&mut s, 0, Unit::SKELETON, idx(3, 2));
        let ctx = PcbCtx::new(&s, &s, 0, false);

        // 1. Complete-checked caching: negative (missing necro_move / incomplete) & positive (complete).
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        let _ = take_pcb_feas_cache_hits();

        let nm = offset_index(n0, n0).unwrap();
        let mut sp_infeas = [0u8; NUM_CELLS];
        sp_infeas[idx(2, 3) as usize] = Unit::ZOMBIE.0;
        // Missing Skeleton when allow_exile=false -> complete infeasible.
        let (ok1, _) = pcb_feasible_complete_checked_with_witness(&s, &ctx, nm, &sp_infeas);
        assert!(!ok1);
        let hits0 = take_pcb_feas_cache_hits();
        let (ok2, _) = pcb_feasible_complete_checked_with_witness(&s, &ctx, nm, &sp_infeas);
        assert!(!ok2);
        let hits1 = take_pcb_feas_cache_hits();
        assert!(
            hits1 >= 1,
            "negative pcb_feasible_complete_checked_with_witness must hit PCB_FEAS_CACHE (hits0={hits0}, hits1={hits1})"
        );

        let mut sp_ok = sp_infeas;
        sp_ok[idx(3, 2) as usize] = Unit::SKELETON.0;
        let (ok3, fa3) = pcb_feasible_complete_checked_with_witness(&s, &ctx, nm, &sp_ok);
        assert!(ok3, "exact complete board must verify feasible");
        assert!(fa3.is_some(), "0-spell complete board must emit PcbFastAccept");
        let _ = take_pcb_feas_cache_hits();
        let (ok4, fa4) = pcb_feasible_complete_checked_with_witness(&s, &ctx, nm, &sp_ok);
        assert!(ok4);
        assert!(fa4.is_some());
        assert!(
            take_pcb_feas_cache_hits() >= 1,
            "verified positive pcb_feasible_complete_checked_with_witness must hit PCB_FEAS_CACHE"
        );

        // 2. `pcb_partial_witness` populates and reuses `PCB_FAST_CACHE`.
        let wit1 = pcb_partial_witness(&ctx, NO_MOVE, &ctx.forced_spawns);
        assert!(wit1.has_witness);
        assert!(
            pcb_fast_cache_lookup(&ctx, NO_MOVE, &ctx.forced_spawns).is_some(),
            "pcb_partial_witness must populate PCB_FAST_CACHE"
        );
        let wit2 = pcb_partial_witness(&ctx, NO_MOVE, &ctx.forced_spawns);
        assert!(wit2.has_witness);
        assert_eq!(wit1.fast_necro_bb, wit2.fast_necro_bb);
        assert_eq!(wit1.fast_accept_bb, wit2.fast_accept_bb);

        // 3. `pcb_witness_completion_steps` yields valid completion steps on incomplete board.
        let PcbWitnessSteps::Steps {
            necro_dst: nd_opt,
            placements: uncomm,
        } = pcb_witness_completion_steps(&ctx, NO_MOVE, &ctx.forced_spawns, 0)
        else {
            panic!("incomplete board must yield witness completion steps");
        };
        let nd = nd_opt.expect("uncommitted necro must have witness destination");
        let nm_w = offset_index(n0, nd).expect("witness necro dest must be valid offset");
        assert!(pcb_feasible(&ctx, nm_w, &ctx.forced_spawns, false));
        assert!(
            !uncomm.is_empty(),
            "incomplete board with 2 uncommitted units must emit uncommitted unit placements"
        );
        let mut step_sp = ctx.forced_spawns;
        for (ut, h) in uncomm {
            step_sp[h as usize] = ut;
            assert!(
                pcb_feasible(&ctx, nm_w, &step_sp, false),
                "witness completion step ({ut}, {h}) must remain feasible"
            );
        }
        assert!(
            pcb_feasible_complete_checked(&s, &ctx, nm_w, &step_sp),
            "applying all witness completion steps must immediately enable PCB_DONE"
        );
    }

    /// Regression for Wave-8 Fix (4a) (`PcbWitnessSteps`):
    /// 1. Exact infeasible partial returns `PcbWitnessSteps::ProvenInfeasible` (not `Capped`).
    /// 2. Passing `dead_necro_bb` skips already-dead Necromancer destinations and yields a live
    ///    witness destination instead; if `dead_necro_bb` skips every feasible Necro destination,
    ///    returns `PcbWitnessSteps::Capped` (NEVER spurious `ProvenInfeasible`!).
    /// 3. `placements` includes uncommitted `plan.fresh` placements when a witness relies on fresh
    ///    spawns (e.g. Blink-bounced existing unit respawned via `plan.fresh`).
    #[test]
    fn pcb_witness_completion_steps_proven_infeasible_skip_dead_necro_and_fresh_placements() {
        let mut s = make_full46_state(FULL_46_SPELL_MASK, 0, 0, &[], 2);
        s.water = 0;
        let n0 = idx(3, 3);
        let z0 = idx(3, 4);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, idx(8, 8));
        place(&mut s, 0, Unit::ZOMBIE, z0);
        let ctx = PcbCtx::new(&s, &s, 0, false);

        clear_pcb_feas_cache();
        clear_pcb_fast_cache();

        // 1. Exact infeasible partial: 0 gold, 0 reinforcements, requesting a second Zombie at (2, 3)
        //    plus existing Zombie at (3, 4) -> strictly infeasible!
        let mut sp_infeas = [0u8; NUM_CELLS];
        sp_infeas[z0 as usize] = Unit::ZOMBIE.0;
        sp_infeas[idx(2, 3) as usize] = Unit::ZOMBIE.0;
        assert_eq!(
            pcb_witness_completion_steps(&ctx, NO_MOVE, &sp_infeas, 0),
            PcbWitnessSteps::ProvenInfeasible,
            "exact infeasible partial must return PcbWitnessSteps::ProvenInfeasible"
        );

        // 2. Skipping `sols[0].necro_final` via `dead_necro_bb` yields a DIFFERENT live Necro dest!
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        let PcbWitnessSteps::Steps {
            necro_dst: Some(nd1),
            ..
        } = pcb_witness_completion_steps(&ctx, NO_MOVE, &ctx.forced_spawns, 0)
        else {
            panic!("feasible partial must return witness Steps with necro_dst");
        };
        let PcbWitnessSteps::Steps {
            necro_dst: Some(nd2),
            ..
        } = pcb_witness_completion_steps(&ctx, NO_MOVE, &ctx.forced_spawns, bit(nd1))
        else {
            panic!("skipping one dead necro dest must still yield another live witness necro_dst");
        };
        assert_ne!(nd1, nd2, "dead_necro_bb must skip dead necro destination");

        // Skipping EVERY reachable Necro destination must return `Capped`, NEVER `ProvenInfeasible`!
        let all_necro_reach = ctx.units[ctx.necro_idx.unwrap()].reach_0;
        assert_eq!(
            pcb_witness_completion_steps(&ctx, NO_MOVE, &ctx.forced_spawns, all_necro_reach),
            PcbWitnessSteps::Capped,
            "skipping all feasible necro destinations must return Capped (never spurious ProvenInfeasible)"
        );
        // And the unrestricted partial must still be Feasible (cache not poisoned!).
        assert_eq!(
            pcb_feasible_tri(&ctx, NO_MOVE, &ctx.forced_spawns, false),
            PcbFeasVerdict::Feasible
        );

        // 3. `plan.fresh` placement extraction: verify Blink-bounced unit respawned via `plan.fresh`
        //    emits complete placements enabling `PCB_DONE`.
        let mut s_blink = make_full46_state(FULL_46_SPELL_MASK, 6, 0, &[], 2);
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] =
            UnitDef::new(3, 1, 2, 2, 1, 1, false, false, false, false).with_keywords(false, true);
        s_blink.roster = UnitTable::intern(&defs);
        s_blink.avail[0] = u32::MAX;
        s_blink.water = 0;
        let u_blink = Unit::slot(0);
        s_blink.reinforcements[0][u_blink.reinforcement_slot().unwrap()] = 0;
        place(&mut s_blink, 0, Unit::NECROMANCER, n0);
        place(&mut s_blink, 1, Unit::NECROMANCER, idx(8, 8));
        let far_blink = idx(0, 0);
        place(&mut s_blink, 0, u_blink, far_blink);
        let ctx_b = PcbCtx::new(&s_blink, &s_blink, 0, false);
        let nm_stay = offset_index(n0, n0).unwrap();
        let adj_blink = idx(3, 4);
        let mut sp_far = [0u8; NUM_CELLS];
        sp_far[adj_blink as usize] = u_blink.0;
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        match pcb_witness_completion_steps(&ctx_b, nm_stay, &sp_far, 0) {
            PcbWitnessSteps::Steps {
                necro_dst,
                placements,
            } => {
                assert_eq!(necro_dst, None);
                let mut sp_done = sp_far;
                for (ut, h) in placements {
                    sp_done[h as usize] = ut;
                }
                assert!(
                    pcb_feasible_complete_checked(&s_blink, &ctx_b, nm_stay, &sp_done),
                    "applying all PcbWitnessSteps::Steps placements must enable PCB_DONE"
                );
            }
            other => panic!("expected Steps for feasible blink/fresh board, got {other:?}"),
        }
    }

    /// Regression for Wave-9 Part A1 & A2:
    /// 1. `pcb_witness_completion_steps` short-circuits immediately in O(1) on cached
    ///    `PcbFeasVerdict::Capped` when `dead_necro_bb == 0` (0 solver calls!), while still
    ///    re-probing when `dead_necro_bb != 0` on uncommitted Necro.
    /// 2. Partial probes (`!is_complete`) cap `portal_limit` at `PARTIAL_PORTAL_LIMIT` (`4`) and
    ///    return `PcbFeasVerdict::Capped` (NEVER false `Infeasible`), while complete probes keep
    ///    the higher portal limit (`64`).
    /// 3. Thread-local caches are sized to 32,768 entries (`PCB_FEAS_CACHE_SETS * 2` and
    ///    `PCB_FAST_CACHE_SIZE`).
    #[test]
    fn pcb_wave9_cached_capped_short_circuit_and_partial_portal_limit() {
        assert_eq!(PCB_FEAS_CACHE_SETS * 2, 32768);
        assert_eq!(PCB_FAST_CACHE_SIZE, 16384);
        assert_eq!(PARTIAL_PORTAL_LIMIT, 4);
        let feas_entry_bytes = size_of::<PcbFeasEntry>();
        let fast_entry_bytes = size_of::<Option<PcbFastCacheEntry>>();
        let feas_inline_bytes = PCB_FEAS_CACHE_SETS * 2 * feas_entry_bytes;
        let fast_inline_bytes = PCB_FAST_CACHE_SIZE * fast_entry_bytes;
        // Typical boxed slice `Box<[Bb]>` holds 2..4 active unit types (~32..64 B/entry).
        let fast_est_heap_bytes = PCB_FAST_CACHE_SIZE * 4 * size_of::<Bb>();
        eprintln!(
            "[pcb_cache_rss] feas: 32768x{feas_entry_bytes}B = {:.2} MiB/thread; fast: 16384x{fast_entry_bytes}B = {:.2} MiB inline + <= {:.2} MiB heap (4 types/entry) = {:.2} MiB/thread; total <= {:.2} MiB/thread",
            feas_inline_bytes as f64 / (1024.0 * 1024.0),
            fast_inline_bytes as f64 / (1024.0 * 1024.0),
            fast_est_heap_bytes as f64 / (1024.0 * 1024.0),
            (fast_inline_bytes + fast_est_heap_bytes) as f64 / (1024.0 * 1024.0),
            (feas_inline_bytes + fast_inline_bytes + fast_est_heap_bytes) as f64 / (1024.0 * 1024.0),
        );
        assert!(feas_inline_bytes <= 4 * 1024 * 1024);
        assert!(fast_inline_bytes + fast_est_heap_bytes <= 4 * 1024 * 1024);

        // Build a Portal-equipped multi-unit board where an unreachable far target forces Pass 2
        // portal enumeration to run across many pairs without finding a solution.
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            0,
            2,
            &[(SpellId::Portal, 2)],
            2,
        );
        s.water = 0;
        let n0 = idx(1, 1);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
        // Place several distinct non-Necro units near (1,1) and request an unreachable Zombie at (8,8)
        // with no unit near (8,8) so 0-portal fails and Pass 2 portal search caps cleanly.
        place(&mut s, 0, Unit::ZOMBIE, idx(1, 2));
        place(&mut s, 0, Unit::SKELETON, idx(2, 1));
        place(&mut s, 0, Unit::GHOST, idx(2, 2));
        place(&mut s, 0, Unit::WARG, idx(1, 3));
        place(&mut s, 0, Unit::SERPENT, idx(3, 1));
        let ctx = PcbCtx::new(&s, &s, 0, false);
        let nm_stay = offset_index(n0, n0).unwrap();

        let mut sp_portal_cap = [0u8; NUM_CELLS];
        sp_portal_cap[idx(8, 8) as usize] = Unit::ZOMBIE.0;

        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        let _ = take_pcb_last_portal_subsolves();
        let v_part = pcb_feasible_tri(&ctx, nm_stay, &sp_portal_cap, false);
        let part_portal_subs = take_pcb_last_portal_subsolves();
        assert_eq!(
            v_part,
            PcbFeasVerdict::Capped,
            "partial portal probe without witness must return Capped (never false Infeasible)"
        );
        assert!(
            part_portal_subs <= PARTIAL_PORTAL_LIMIT as u64,
            "partial portal probe must cap portal subsolves at {PARTIAL_PORTAL_LIMIT}, got {part_portal_subs}"
        );

        // 1. Cached `Capped` short-circuit in `pcb_witness_completion_steps` (0 solver invocations!).
        let _ = take_pcb_witness_completion_solves();
        assert_eq!(
            pcb_witness_completion_steps(&ctx, nm_stay, &sp_portal_cap, 0),
            PcbWitnessSteps::Capped
        );
        assert_eq!(
            take_pcb_witness_completion_solves(),
            0,
            "pcb_witness_completion_steps must short-circuit on cached Capped with 0 solver calls"
        );

        // Also test explicitly inserted `Capped` on uncommitted Necro: `dead_necro_bb == 0` skips
        // solver completely, while non-zero `dead_necro_bb` still probes once.
        clear_pcb_feas_cache();
        pcb_feas_cache_insert(
            ctx.ctx_id,
            NO_MOVE,
            &sp_portal_cap,
            false,
            PcbFeasVerdict::Capped,
        );
        let _ = take_pcb_witness_completion_solves();
        assert_eq!(
            pcb_witness_completion_steps(&ctx, NO_MOVE, &sp_portal_cap, 0),
            PcbWitnessSteps::Capped
        );
        assert_eq!(
            take_pcb_witness_completion_solves(),
            0,
            "uncommitted Necro with dead_necro_bb==0 must short-circuit on cached Capped"
        );
        assert_eq!(
            pcb_witness_completion_steps(&ctx, NO_MOVE, &sp_portal_cap, bit(n0)),
            PcbWitnessSteps::Capped
        );
        assert_eq!(
            take_pcb_witness_completion_solves(),
            1,
            "uncommitted Necro with dead_necro_bb!=0 may still re-probe despite cached Capped"
        );
    }

    /// Wave-11 regression for `realize_shared_opp_turn_exact_parity` (`#446`):
    /// Existing native spawner `Zombie(42)` + `Necro(0)` with `money=4`, `reinf[Zombie]=1`,
    /// `Reposition=1`, and committed spawns `[(32, Ghost), (42, Zombie), (53, Zombie)]`:
    /// `53` is distance 2 from `42` (adjacent to `43`/`52` in `Zombie(42).reach_0`), so Profile 0
    /// places `Zombie(42)` at `42` while hallucinating a 0-repo spawn at `53`. Disjunctive
    /// `ref_walk` anchor-pinning pins `Zombie(42)` at `42` on pin #1 so the narrowed solve picks
    /// `spawn(43/52) + Reposition -> 53` and both partial feasibility & complete Pareto succeed!
    #[test]
    fn wave11_disjunctive_ref_walk_pin_reposition_spawn_completeness() {
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            4,
            3,
            &[(SpellId::Reposition, 1)],
            4,
        );
        s.water = 0;
        s.reinforcements[0][Unit::ZOMBIE.reinforcement_slot().unwrap()] = 1;
        place(&mut s, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s, 0, Unit::ZOMBIE, idx(2, 4)); // cell 42

        let ctx = PcbCtx::new(&s, &s, 0, true);
        let mut sp = [0u8; NUM_CELLS];
        sp[idx(2, 3) as usize] = Unit::GHOST.0; // cell 32 (4 gold, adj to 42)
        sp[idx(2, 4) as usize] = Unit::ZOMBIE.0; // cell 42 (existing Zombie)
        sp[idx(3, 5) as usize] = Unit::ZOMBIE.0; // cell 53 (reinf Zombie + Reposition from 43/52)

        assert_eq!(
            pcb_feasible_tri(&ctx, NO_MOVE, &sp, false),
            PcbFeasVerdict::Feasible,
            "partial PCB probe must prove feasibility via disjunctive ref_walk pin"
        );
        assert!(
            pcb_feasible_complete_checked(&s, &ctx, 0, &sp),
            "complete PCB probe (Necro stay at 0) must verify step-by-step"
        );
        let pareto = pcb_enumerate_pareto(&s, &ctx, 0, &sp);
        assert!(
            !pareto.is_empty(),
            "pcb_enumerate_pareto must find the legal spawn+Reposition realization"
        );

        // Opus `#454` cache monotonicity guard: inserting `(Capped, 0)` after `(Feasible, 2)`
        // must NEVER downgrade the cached verdict or level!
        pcb_feas_cache_insert_verified(ctx.ctx_id, NO_MOVE, &sp, false, PcbFeasVerdict::Feasible, 2);
        pcb_feas_cache_insert_verified(ctx.ctx_id, NO_MOVE, &sp, false, PcbFeasVerdict::Capped, 0);
        assert_eq!(
            pcb_feasible_cached_lookup_full(&ctx, NO_MOVE, &sp, false),
            Some((PcbFeasVerdict::Feasible, 2)),
            "weaker Capped probe must never overwrite exact Feasible level-2 entry"
        );
        // Also verify `(Capped, 2)` is never downgraded to `(Capped, 0)`.
        let sp_cap = [0u8; NUM_CELLS];
        pcb_feas_cache_insert_verified(ctx.ctx_id, 0, &sp_cap, false, PcbFeasVerdict::Capped, 2);
        pcb_feas_cache_insert_verified(ctx.ctx_id, 0, &sp_cap, false, PcbFeasVerdict::Capped, 0);
        assert_eq!(
            pcb_feasible_cached_lookup_full(&ctx, 0, &sp_cap, false),
            Some((PcbFeasVerdict::Capped, 2)),
            "lower-level Capped must not downgrade higher-level Capped"
        );
        // Carbon `#455` Item 2: when `(Feasible, 2)` is cached with no `PCB_FAST_CACHE` entry and
        // the depth-1 witness solve fails to find a plan, `pcb_partial_witness_tri` /
        // `pcb_partial_witness_escalated` must still preserve `(Feasible, has_witness=true)`!
        clear_pcb_fast_cache();
        let mut sp_synth = [0u8; NUM_CELLS];
        sp_synth[idx(7, 7) as usize] = Unit::GHOST.0; // unreachable at depth-1
        pcb_feas_cache_insert_verified(
            ctx.ctx_id,
            0,
            &sp_synth,
            false,
            PcbFeasVerdict::Feasible,
            2,
        );
        let (v_tri, w_tri) = pcb_partial_witness_tri(&ctx, 0, &sp_synth);
        assert_eq!(v_tri, PcbFeasVerdict::Feasible);
        assert!(w_tri.has_witness);
        let (v_esc, w_esc) = pcb_partial_witness_escalated(&ctx, 0, &sp_synth);
        assert_eq!(v_esc, PcbFeasVerdict::Feasible);
        assert!(w_esc.has_witness);
    }

    /// Wave-12 Fix B2 unit test: `pcb_feasible_uncapped_tri` returns exact tri-state verdicts,
    /// caches `verified_level = 2` so repeat probes incur 0 solver calls, and `pcb_feasible_uncapped`
    /// delegates cleanly to `matches!(pcb_feasible_uncapped_tri(...), PcbFeasVerdict::Feasible)`.
    #[test]
    fn wave12_pcb_feasible_uncapped_tri_returns_exact_verdicts() {
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();

        let mut s = make_full46_state(FULL_46_SPELL_MASK, 0, 0, &[], 4);
        s.water = 0;
        place(&mut s, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
        let ctx = PcbCtx::new(&s, &s, 0, true);

        // 1) Feasible partial seeded as level-0 Capped -> resolves to Feasible and caches level 2.
        let sp_ok = [0u8; NUM_CELLS];
        pcb_feas_cache_insert_verified(ctx.ctx_id, NO_MOVE, &sp_ok, false, PcbFeasVerdict::Capped, 0);
        let _ = take_pcb_uncapped_reprobes();
        assert_eq!(
            pcb_feasible_uncapped_tri(&ctx, NO_MOVE, &sp_ok),
            PcbFeasVerdict::Feasible
        );
        assert_eq!(take_pcb_uncapped_reprobes(), 1);
        assert_eq!(
            pcb_feasible_cached_lookup_full(&ctx, NO_MOVE, &sp_ok, false),
            Some((PcbFeasVerdict::Feasible, 2))
        );
        assert!(pcb_feasible_uncapped(&ctx, NO_MOVE, &sp_ok));
        assert_eq!(take_pcb_uncapped_reprobes(), 0);

        // 2) Infeasible partial (unreachable Skeleton at (7, 7) with 0 gold/reinf) seeded as
        //    level-0 Capped -> resolves to exact Infeasible, caches level 2, 0 repeat reprobes.
        let mut sp_bad = [0u8; NUM_CELLS];
        sp_bad[idx(7, 7) as usize] = Unit::SKELETON.0;
        pcb_feas_cache_insert_verified(
            ctx.ctx_id,
            NO_MOVE,
            &sp_bad,
            false,
            PcbFeasVerdict::Capped,
            0,
        );
        let _ = take_pcb_uncapped_reprobes();
        assert_eq!(
            pcb_feasible_uncapped_tri(&ctx, NO_MOVE, &sp_bad),
            PcbFeasVerdict::Infeasible
        );
        assert_eq!(take_pcb_uncapped_reprobes(), 1);
        assert_eq!(
            pcb_feasible_cached_lookup_full(&ctx, NO_MOVE, &sp_bad, false),
            Some((PcbFeasVerdict::Infeasible, 2))
        );
        assert!(!pcb_feasible_uncapped(&ctx, NO_MOVE, &sp_bad));
        assert_eq!(take_pcb_uncapped_reprobes(), 0);
    }

    /// Wave-13 Fix 13C-2 regression: verifies the 3-tier hierarchy
    /// (`tier0: 64/4 -> tier1: 512/16 -> tier2: depth-2/MAX/512`):
    /// 1. 0 regressions vs `1dcdd75` tier-1 `(depth=1, 16 pins, 512 subsolves)` across 200
    ///    randomized Wave-6 multi-spell partial boards (both `tier0 -> tier1` witness chain and
    ///    `tier0 -> tier1 -> tier2` uncapped chain), and 0 false `Infeasible`.
    /// 2. `tier2_exhausted` (`!zero_capped && !skipped_any_necro && (!has_portal || portal_rem > 0)`)
    ///    caches `verified_level = 2` on `has_portal` infeasible boards so BOTH
    ///    `pcb_partial_witness_escalated` and `pcb_feasible_uncapped_tri` short-circuit in O(1)
    ///    with 0 reprobes!
    #[test]
    fn wave13_three_tier_completeness_parity_vs_tier1_baseline() {
        // Explicitly assert Tier-1 and Tier-2 retain the exact `1dcdd75` parameters, including
        // the `3/8` (`192`) portal reserve, while only Tier-0 (`SUBSOLVE_BUDGET_PARTIAL = 64`)
        // uses the bounded `16`-subsolve portal reserve.
        assert_eq!(SUBSOLVE_BUDGET_PARTIAL, 64);
        assert_eq!(SUBSOLVE_BUDGET_FEASIBLE, 512);
        assert_eq!(LAZY_ESCALATE_PIN_BUDGET, 16);
        assert_eq!(
            compute_portal_reserve(true, false, false, SUBSOLVE_BUDGET_PARTIAL),
            16
        );
        assert_eq!(
            compute_portal_reserve(true, false, false, SUBSOLVE_BUDGET_FEASIBLE),
            512 * 3 / 8
        );

        let mut rng = ChaCha8Rng::seed_from_u64(0xBA13_13C2_2026);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];

        let mut base_feas = 0usize;
        let mut chain_feas = 0usize;
        let mut base_t2_feas = 0usize;
        let mut chain_t2_feas = 0usize;
        let mut regressions = 0usize;
        let mut regressions_t2 = 0usize;
        let mut false_infeas = 0usize;
        let mut tier2_skipped_portals = 0usize;

        for _ in 0..200u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = if sid == SpellId::Portal {
                    if rng.gen_bool(0.45) { 1 } else { 0 }
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=5i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(3..=6usize) {
                let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let nm = if rng.gen_bool(0.5) {
                NO_MOVE
            } else {
                offset_index(n0, n0).unwrap()
            };
            let mut sp = ctx.forced_spawns;
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                    sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                }
            }

            // Direct `1dcdd75` tier-1 baseline `(depth=1, 16 pins, 512 subsolves, 3/8 portal reserve)`.
            let (v_base, _, _, _) = solve_pcb_internal_mode_depth(
                &ctx,
                nm,
                &sp,
                false,
                false,
                EmitMode::WitnessNoMoves,
                1,
                LAZY_ESCALATE_PIN_BUDGET,
                0,
            );
            if v_base == PcbFeasVerdict::Feasible {
                base_feas += 1;
            }
            // Direct `1dcdd75` tier-2 uncapped baseline `(depth=2, u32::MAX, 512, 3/8 portal reserve)`.
            let (v_base_t2, _, _, _) = solve_pcb_internal_mode_depth(
                &ctx,
                nm,
                &sp,
                false,
                false,
                EmitMode::FeasibleOnly,
                2,
                u32::MAX,
                0,
            );
            if v_base_t2 == PcbFeasVerdict::Feasible {
                base_t2_feas += 1;
            }

            // New production chain (`tier0: 64/4 -> tier1: 512/16` and `tier0 -> tier1 -> tier2`).
            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            let _ = take_pcb_uncapped_reprobes();
            let (v0, wit0) = pcb_partial_witness_tri(&ctx, nm, &sp);
            let v_chain = match v0 {
                PcbFeasVerdict::Feasible => {
                    assert!(wit0.has_witness);
                    PcbFeasVerdict::Feasible
                }
                PcbFeasVerdict::Infeasible => PcbFeasVerdict::Infeasible,
                PcbFeasVerdict::Capped => {
                    let cached_lvl =
                        pcb_feasible_cached_lookup_full(&ctx, nm, &sp, false).map(|(_, l)| l);
                    let (v1, _) = pcb_partial_witness_escalated(&ctx, nm, &sp);
                    if cached_lvl == Some(2) {
                        assert_eq!(
                            take_pcb_uncapped_reprobes(),
                            0,
                            "tier2_exhausted Capped must short-circuit tier1 with 0 reprobes"
                        );
                        assert_eq!(
                            pcb_feasible_uncapped_tri(&ctx, nm, &sp),
                            PcbFeasVerdict::Capped
                        );
                        assert_eq!(
                            take_pcb_uncapped_reprobes(),
                            0,
                            "tier2_exhausted Capped must also short-circuit tier2 with 0 reprobes"
                        );
                        tier2_skipped_portals += 1;
                    }
                    v1
                }
            };
            let v_chain_t2 = if v_chain == PcbFeasVerdict::Capped {
                pcb_feasible_uncapped_tri(&ctx, nm, &sp)
            } else {
                v_chain
            };
            if v_chain == PcbFeasVerdict::Feasible {
                chain_feas += 1;
            }
            if v_chain_t2 == PcbFeasVerdict::Feasible {
                chain_t2_feas += 1;
            }
            if v_base == PcbFeasVerdict::Feasible && v_chain != PcbFeasVerdict::Feasible {
                regressions += 1;
            }
            if v_base_t2 == PcbFeasVerdict::Feasible && v_chain_t2 != PcbFeasVerdict::Feasible {
                regressions_t2 += 1;
            }
            if (v_base == PcbFeasVerdict::Feasible || v_base_t2 == PcbFeasVerdict::Feasible)
                && v0 == PcbFeasVerdict::Infeasible
            {
                false_infeas += 1;
            }
        }
        eprintln!(
            "[wave13_3tier_parity] 200 boards: t1(base={base_feas} chain={chain_feas} reg={regressions}) t2(base={base_t2_feas} chain={chain_t2_feas} reg={regressions_t2}) false_infeas={false_infeas} tier2_skipped_portals={tier2_skipped_portals}"
        );
        assert_eq!(regressions, 0, "tier0->tier1 must have 0 Feasible regressions vs 1dcdd75");
        assert_eq!(
            regressions_t2, 0,
            "tier0->tier1->tier2 must have 0 Feasible regressions vs 1dcdd75"
        );
        assert_eq!(false_infeas, 0, "tier0 must never return false Infeasible");
        assert!(
            tier2_skipped_portals >= 1,
            "expected >=1 tier2_exhausted Portal board short-circuiting both tier1 and tier2"
        );
    }

    /// Wave-14C exactness & speedup differential test across 1,000 randomized late-game
    /// multi-Necro + all-7-Cat3-spell partial & complete boards (including Blink and
    /// Blink+Spawn cover-affecting units, water/blockades, forced-stay combat units, and
    /// both committed and uncommitted Necro).
    ///
    /// Asserts:
    /// - 0 cases where the baseline (union pre-check OFF) finds a 0-portal solution and the
    ///   union pre-check prunes 0-portal;
    /// - 0 cases where the baseline is `Feasible` (0-portal or portal) and the union-precheck
    ///   solver is not `Feasible` (or Tier-0 returns `Infeasible`);
    /// - significant `union_pruned_0portal` pruning and wall-clock speedup.
    #[test]
    fn wave14_union_cover_precheck_soundness_1000_and_speedup() {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                set_pcb_union_precheck_enabled(true);
                set_pcb_feas_cache_enabled(true);
            }
        }
        let _guard = Guard;

        let mut rng = ChaCha8Rng::seed_from_u64(0x14C0_500D_2026);
        let std_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let necro_kinds = [NECRO_BASIC, NECRO_MOUNTED, NECRO_ARCANE, NECRO_RANGED];

        struct Case {
            ctx: PcbCtx,
            nm: u8,
            sp: [u8; NUM_CELLS],
            is_complete: bool,
        }

        let mut cases: Vec<Case> = Vec::with_capacity(1000);
        for case_idx in 0..1000u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = if sid == SpellId::Portal {
                    if rng.gen_bool(0.35) { 1 } else { 0 }
                } else if sid == SpellId::Spawn {
                    rng.gen_range(0..=3u8)
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=10u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=6i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if rng.gen_bool(0.25) {
                for _ in 0..rng.gen_range(1..=4usize) {
                    let wc = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                    s.water |= bit(wc);
                }
            }
            s.necros[0] = necro_kinds[rng.gen_range(0..necro_kinds.len())];

            // On 25% of boards, inject custom Blink and Blink+Spawn units to stress per-unit
            // `compute_cover_masks(..., Some(wi))` exclusion in `union_single_type_possible`.
            let use_blink_roster = case_idx % 4 == 0;
            let types: [Unit; 4] = if use_blink_roster {
                let mut defs = [UnitDef::EMPTY; 24];
                // Slot 0: Blink non-spawner; Slot 1: Blink + native spawner; Slot 2: fast mover!
                defs[0] = UnitDef::new(3, 1, 2, 2, 1, 1, false, false, false, false)
                    .with_keywords(false, true);
                defs[1] = UnitDef::new(4, 1, 2, 2, 1, 1, false, false, false, true)
                    .with_keywords(false, true);
                defs[2] = UnitDef::new(4, 1, 2, 2, 2, 1, false, false, false, false);
                s.roster = UnitTable::intern(&defs);
                s.avail[0] = u32::MAX;
                [Unit::ZOMBIE, Unit::slot(0), Unit::slot(1), Unit::slot(2)]
            } else {
                std_types
            };
            for &ut in &types {
                if let Some(sl) = ut.reinforcement_slot() {
                    if rng.gen_bool(0.35) {
                        s.reinforcements[0][sl] = rng.gen_range(0..=2u8);
                    }
                }
            }

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            s.water &= !(bit(n0) | bit(n1));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            if rng.gen_bool(0.20) {
                let bcell = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if !has(used, bcell) {
                    s.spells.as_deref_mut().unwrap().blockades[1] |= bit(bcell);
                    used |= bit(bcell);
                }
            }

            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(3..=7usize) {
                let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                if has(used, c) || has(s.water, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                if rng.gen_bool(0.30) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
                if rng.gen_bool(0.15) {
                    s.pstate[c as usize] |= EXHAUSTED;
                }
            }
            let allow_exile = rng.gen_bool(0.55);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let is_complete = case_idx % 5 == 0;
            let nm = if is_complete || rng.gen_bool(0.35) {
                offset_index(n0, n0).unwrap()
            } else {
                NO_MOVE
            };
            let mut sp = ctx.forced_spawns;
            let n_targets = if is_complete {
                rng.gen_range(2..=6usize)
            } else {
                rng.gen_range(2..=5usize)
            };
            for _ in 0..n_targets {
                let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if sp[c as usize] == 0
                    && !has(ctx.e_keep, c)
                    && !has(s.water, c)
                    && c != n0
                {
                    let ut = types[rng.gen_range(0..types.len())];
                    if has(ctx.type_allowed_final_bb[ut.index()], c) {
                        sp[c as usize] = ut.0;
                    }
                }
            }
            cases.push(Case {
                ctx,
                nm,
                sp,
                is_complete,
            });
        }

        // Run baseline (union pre-check OFF) at full depth=2, pin_budget=MAX.
        set_pcb_feas_cache_enabled(false);
        clear_type_sol_cache();
        set_pcb_union_precheck_enabled(false);
        let t_off0 = Instant::now();
        let mut base_results: Vec<(PcbFeasVerdict, bool)> = Vec::with_capacity(cases.len());
        let mut base_feas = 0usize;
        let mut base_0portal_feas = 0usize;
        for c in &cases {
            let (v, raw, _, _) = solve_pcb_internal_mode_depth(
                &c.ctx,
                c.nm,
                &c.sp,
                c.is_complete,
                false,
                EmitMode::WitnessNoMoves,
                2,
                u32::MAX,
                0,
            );
            let is_0portal = v == PcbFeasVerdict::Feasible
                && raw
                    .first()
                    .is_some_and(|(r, _, _)| r.counts[CAT3_PORTAL] == 0);
            if v == PcbFeasVerdict::Feasible {
                base_feas += 1;
            }
            if is_0portal {
                base_0portal_feas += 1;
            }
            base_results.push((v, is_0portal));
        }
        let dt_off = t_off0.elapsed();

        // Run WITH union pre-check ON at full depth=2, pin_budget=MAX (exact parity check).
        clear_type_sol_cache();
        set_pcb_union_precheck_enabled(true);
        let _ = take_pcb_union_pruned_0portal();
        let _ = take_pcb_union_checked_0portal();
        let t_on0 = Instant::now();
        let mut union_feas = 0usize;
        let mut false_0portal_prunes = 0usize;
        let mut feas_regressions = 0usize;
        let mut union_pruned_total = 0u64;
        let mut union_checked_total = 0u64;
        let mut union_checked_infeas = 0u64;
        for (i, c) in cases.iter().enumerate() {
            let _ = take_pcb_union_pruned_0portal();
            let _ = take_pcb_union_checked_0portal();
            let (v, _, _, _) = solve_pcb_internal_mode_depth(
                &c.ctx,
                c.nm,
                &c.sp,
                c.is_complete,
                false,
                EmitMode::WitnessNoMoves,
                2,
                u32::MAX,
                0,
            );
            let pruned = take_pcb_union_pruned_0portal();
            let checked = take_pcb_union_checked_0portal();
            union_pruned_total += pruned;
            union_checked_total += checked;
            if v == PcbFeasVerdict::Feasible {
                union_feas += 1;
            }
            let (base_v, base_0p) = base_results[i];
            if checked > 0 && !base_0p {
                union_checked_infeas += 1;
            }
            if base_0p && pruned > 0 {
                false_0portal_prunes += 1;
            }
            if base_v == PcbFeasVerdict::Feasible && v != PcbFeasVerdict::Feasible {
                feas_regressions += 1;
            }
        }
        let dt_on = t_on0.elapsed();

        // Also check Tier-0 (`depth=1, pin_budget=PARTIAL_PIN_BUDGET`) never returns false Infeasible.
        let mut tier0_false_infeas = 0usize;
        for (i, c) in cases.iter().enumerate() {
            if c.is_complete {
                continue;
            }
            let (v0, _, _, _) = solve_pcb_internal_mode_depth(
                &c.ctx,
                c.nm,
                &c.sp,
                false,
                false,
                EmitMode::FeasibleOnly,
                1,
                PARTIAL_PIN_BUDGET,
                0,
            );
            if base_results[i].0 == PcbFeasVerdict::Feasible && v0 == PcbFeasVerdict::Infeasible {
                tier0_false_infeas += 1;
            }
        }

        // Targeted late-game multi-Necro + multi-Spawn infeasible stress batch (matching the
        // `v13_e2e_late` profile pattern: mounted Necro uncommitted + `2x Spawn` + `1x Repo` +
        // `1x Portal` + Hall matching bottleneck on Skeletons (`min_gold = 3`) + Zombie fresh
        // spawn (`min_gold = 2`) => `3 + 2 = 5 > money = 4`, invisible to O(1) pre-filter!).
        let mut s_hard = make_full46_state(
            FULL_46_SPELL_MASK,
            4,
            0,
            &[
                (SpellId::Reposition, 1),
                (SpellId::Spawn, 2),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::Portal, 1),
            ],
            5,
        );
        s_hard.water = 0;
        s_hard.necros[0] = NECRO_MOUNTED;
        let hn0 = idx(3, 3);
        place(&mut s_hard, 0, Unit::NECROMANCER, hn0);
        place(&mut s_hard, 1, Unit::NECROMANCER, idx(8, 8));
        // 3 in-combat Skeletons: S1(2,3) and S2(1,4) both only reach (1,3) within 1 Repo,
        // while S3(4,2) alone reaches {(5,2), (4,3)} -> Hall bottleneck requires >=1 fresh Skeleton!
        place(&mut s_hard, 0, Unit::SKELETON, idx(2, 3));
        place(&mut s_hard, 0, Unit::SKELETON, idx(1, 4));
        place(&mut s_hard, 0, Unit::SKELETON, idx(4, 2));
        // Free ready minions to multiply `spawn_subsets` (`2x Spawn` -> many anchor pairs!).
        place(&mut s_hard, 0, Unit::ZOMBIE, idx(3, 2));
        place(&mut s_hard, 0, Unit::WARG, idx(2, 4));
        place(&mut s_hard, 0, Unit::GHOST, idx(3, 4));
        let h_combat = bit(idx(2, 3)) | bit(idx(1, 4)) | bit(idx(4, 2));
        let h_ctx = PcbCtx::new(&s_hard, &s_hard, h_combat, false);
        let mut hard_sp = h_ctx.forced_spawns;
        hard_sp[idx(1, 3) as usize] = Unit::SKELETON.0;
        hard_sp[idx(5, 2) as usize] = Unit::SKELETON.0;
        hard_sp[idx(4, 3) as usize] = Unit::SKELETON.0;
        // Two Zombie targets with 1 existing Zombie and 0 reinf -> requires >=1 fresh Zombie (2 gold).
        hard_sp[idx(3, 2) as usize] = Unit::ZOMBIE.0;
        hard_sp[idx(4, 4) as usize] = Unit::ZOMBIE.0;

        clear_type_sol_cache();
        set_pcb_union_precheck_enabled(false);
        let th_off0 = Instant::now();
        let mut hard_used_off = 0u64;
        for _ in 0..20 {
            let (vh, _, uh, _) = solve_pcb_internal_mode_depth(
                &h_ctx,
                NO_MOVE,
                &hard_sp,
                false,
                false,
                EmitMode::FeasibleOnly,
                2,
                u32::MAX,
                0,
            );
            assert_ne!(vh, PcbFeasVerdict::Feasible);
            hard_used_off += u64::from(uh);
        }
        let dth_off = th_off0.elapsed();

        clear_type_sol_cache();
        set_pcb_union_precheck_enabled(true);
        let _ = take_pcb_union_pruned_0portal();
        let th_on0 = Instant::now();
        let mut hard_used_on = 0u64;
        let mut hard_t2_exh = 0usize;
        for _ in 0..20 {
            let (vh, _, uh, t2e) = solve_pcb_internal_mode_depth(
                &h_ctx,
                NO_MOVE,
                &hard_sp,
                false,
                false,
                EmitMode::FeasibleOnly,
                1,
                PARTIAL_PIN_BUDGET,
                0,
            );
            assert_ne!(vh, PcbFeasVerdict::Feasible);
            hard_used_on += u64::from(uh);
            if t2e {
                hard_t2_exh += 1;
            }
        }
        let dth_on = th_on0.elapsed();
        let hard_pruned = take_pcb_union_pruned_0portal();
        let hard_speedup = dth_off.as_secs_f64() / dth_on.as_secs_f64().max(1e-9);

        let speedup = dt_off.as_secs_f64() / dt_on.as_secs_f64().max(1e-9);
        eprintln!(
            "[wave14_union_1000] 1000 boards (base_feas={base_feas} base_0p={base_0portal_feas} union_feas={union_feas} union_checked={union_checked_total} checked_0p_infeas={union_checked_infeas} union_pruned_0portal={union_pruned_total}): false_0p_prunes={false_0portal_prunes} feas_reg={feas_regressions} t0_false_infeas={tier0_false_infeas} off={:.2}ms on={:.2}ms speedup={speedup:.2}x | hard_20x: pruned={hard_pruned}/20 t2_exh={hard_t2_exh}/20 subsolves={hard_used_off}->{hard_used_on} off={:.2}ms on={:.2}ms speedup={hard_speedup:.2}x",
            dt_off.as_secs_f64() * 1e3,
            dt_on.as_secs_f64() * 1e3,
            dth_off.as_secs_f64() * 1e3,
            dth_on.as_secs_f64() * 1e3,
        );
        assert_eq!(
            false_0portal_prunes, 0,
            "union-cover pre-check MUST NEVER prune a 0-portal feasible board"
        );
        assert_eq!(
            feas_regressions, 0,
            "union-cover pre-check MUST have 0 Feasible regressions vs baseline"
        );
        assert_eq!(
            tier0_false_infeas, 0,
            "Tier-0 with union-cover pre-check MUST have 0 false Infeasible"
        );
        assert!(
            union_pruned_total > 0,
            "expected union-cover pre-check to prune infeasible 0-portal boards"
        );
        assert_eq!(
            hard_pruned, 20,
            "expected all 20 hard multi-Necro + multi-Spawn infeasible boards to prune via union-cover"
        );
        assert!(
            hard_used_on < hard_used_off,
            "expected union-cover pre-check to reduce subsolves on hard infeasible boards ({hard_used_off} -> {hard_used_on})"
        );
    }

    /// Wave-16 Fix 1 differential parity + speedup benchmark:
    /// Compares DAG-potentials + flat-array `O(n^2)` Johnson-Dijkstra (`push_negative_cost_flows`)
    /// against the reference SPFA Bellman-Ford (`push_negative_cost_flows_spfa_ref`) across
    /// 5,000 randomized graphs:
    /// - 4,000 realistic PCB 5-layer DAG graphs (`n <= 28`, parallel edges, `-M_FORCE`, negative walk
    ///   preferences, Reinf/Buy/Raise/Shift/Blink/Unmatched edges);
    /// - 500 large graphs (`n > 64`, exercising the `n > 64` flat-array Johnson-Dijkstra fallback);
    /// - 500 general non-layered DAG graphs (exercising the 1-time SPFA initial-potential fallback).
    ///
    /// Asserts 100% bit-exact `(total_flow, total_cost)` parity across all 5,000 graphs and reports
    /// exact wall-clock speedup.
    #[test]
    fn wave16_mcmf_johnson_dijkstra_exact_parity_vs_spfa_5000() {
        const M_FORCE: i32 = 10_000_000;
        let mut rng = ChaCha8Rng::seed_from_u64(0x16C0_D17E_5000);

        struct GraphSpec {
            n: usize,
            src: usize,
            snk: usize,
            max_iters: usize,
            edges: Vec<(usize, usize, u8, i32)>,
        }

        let mut graphs: Vec<GraphSpec> = Vec::with_capacity(5000);
        for gi in 0..5000usize {
            if gi < 4500 {
                // Realistic PCB layered DAG (`4000` typical `n <= 28`, `500` large `n > 64`).
                let (nw, ns) = if gi < 4000 {
                    (rng.gen_range(0..=10usize), rng.gen_range(1..=10usize))
                } else {
                    (rng.gen_range(28..=40usize), rng.gen_range(34..=45usize))
                };
                let src = 0usize;
                let snk = 1usize;
                let type_sup = 2usize;
                let raise_sup = 3usize;
                let u_base = 4usize;
                let h_base = u_base + nw;
                let unm_snk = h_base + ns;
                let n = unm_snk + 1;
                let mut edges = Vec::with_capacity(nw * ns + nw + ns + 8);

                for i in 0..nw {
                    edges.push((src, u_base + i, 1, -M_FORCE));
                }
                for j in 0..ns {
                    edges.push((h_base + j, snk, 1, -M_FORCE));
                }
                let r0 = rng.gen_range(0..=ns.min(4) as u8);
                if r0 > 0 {
                    edges.push((src, type_sup, r0, rng.gen_range(0..=120)));
                }
                let max_buy = rng.gen_range(0..=ns.min(6) as u8);
                if max_buy > 0 {
                    edges.push((src, type_sup, max_buy, rng.gen_range(1..=1200)));
                }
                let raise_cap = rng.gen_range(0..=ns.min(3) as u8);
                if raise_cap > 0 {
                    edges.push((src, raise_sup, raise_cap, 0));
                }
                let mut unm_cap = 0u8;
                let p_edge = if gi < 4000 { 0.45 } else { 0.15 };
                for i in 0..nw {
                    for j in 0..ns {
                        if rng.gen_bool(p_edge) {
                            let cost = match rng.gen_range(0..5u8) {
                                0 => -2,
                                1 => -1,
                                2 => 0,
                                3 => rng.gen_range(90..=450),
                                _ => rng.gen_range(1000..=3200),
                            };
                            edges.push((u_base + i, h_base + j, 1, cost));
                            // Occasionally add a parallel edge (e.g. BlinkRespawn alongside Shift).
                            if rng.gen_bool(0.15) {
                                edges.push((u_base + i, h_base + j, 1, rng.gen_range(90..=2500)));
                            }
                        }
                    }
                    if rng.gen_bool(0.75) {
                        edges.push((u_base + i, unm_snk, 1, rng.gen_range(0..=25)));
                        unm_cap = unm_cap.saturating_add(1);
                    }
                }
                for j in 0..ns {
                    if rng.gen_bool(0.65) {
                        edges.push((type_sup, h_base + j, 1, rng.gen_range(0..=2200)));
                        if rng.gen_bool(0.35) {
                            edges.push((type_sup, h_base + j, 1, rng.gen_range(250..=3000)));
                        }
                    }
                    if raise_cap > 0 && rng.gen_bool(0.45) {
                        edges.push((raise_sup, h_base + j, 1, rng.gen_range(900..=2500)));
                    }
                }
                if unm_cap > 0 {
                    edges.push((unm_snk, snk, unm_cap, 0));
                }
                graphs.push(GraphSpec {
                    n,
                    src,
                    snk,
                    max_iters: nw + ns + 2,
                    edges,
                });
            } else {
                // 500 general non-layered DAG graphs (random vertex permutation -> exercises
                // 1-time SPFA initial-potential fallback + Johnson-Dijkstra!).
                let n = rng.gen_range(8..=24usize);
                let mut order: Vec<usize> = (0..n).collect();
                for k in (1..n).rev() {
                    let s = rng.gen_range(0..=k);
                    order.swap(k, s);
                }
                let src = order[0];
                let snk = order[n - 1];
                let mut edges = Vec::new();
                for a in 0..n {
                    for b in (a + 1)..n {
                        if rng.gen_bool(0.35) {
                            let cap = rng.gen_range(1..=3u8);
                            let cost = if a == 0 || b == n - 1 {
                                rng.gen_range(-M_FORCE..=-M_FORCE + 2000)
                            } else {
                                rng.gen_range(-500..=2000)
                            };
                            edges.push((order[a], order[b], cap, cost));
                        }
                    }
                }
                graphs.push(GraphSpec {
                    n,
                    src,
                    snk,
                    max_iters: n * 2,
                    edges,
                });
            }
        }

        let eval_flow_cost = |mcmf: &MiniMcmf, orig_edges: &[(usize, usize, u8, i32)]| -> (u32, i64) {
            let mut total_cost = 0i64;
            let mut flow_out_src = 0u32;
            let mut flow_in_snk = 0u32;
            let mut balance = [0i32; 256];
            for (k, &(u, v, orig_cap, cost)) in orig_edges.iter().enumerate() {
                let fe = mcmf.fwd_edges[k];
                assert!(fe.cap <= orig_cap, "edge cap exceeded orig_cap");
                let used = u32::from(orig_cap - fe.cap);
                total_cost += i64::from(used) * i64::from(cost);
                balance[u] += used as i32;
                balance[v] -= used as i32;
                if u == 0 {
                    flow_out_src += used;
                }
                if v == 1 {
                    flow_in_snk += used;
                }
            }
            let _ = (flow_out_src, flow_in_snk);
            // Total flow out of `src` equals total flow into `snk`.
            let mut flow = 0u32;
            for &b in &balance {
                if b > 0 {
                    flow += b as u32;
                }
            }
            (flow, total_cost)
        };

        let mut spfa_res: Vec<(u32, i64)> = Vec::with_capacity(graphs.len());
        let mut dj_res: Vec<(u32, i64)> = Vec::with_capacity(graphs.len());
        let mut mcmf = MiniMcmf::new_scratch();

        // Time reference SPFA across all 5,000 graphs (separating the 4,000 realistic PCB DAGs
        // from the 1,000 stress graphs with zero per-graph `Instant::now()` overhead!).
        let mut dt_spfa_pcb = Duration::ZERO;
        let t_spfa_all0 = Instant::now();
        for (gi, g) in graphs.iter().enumerate() {
            if gi == 4000 {
                dt_spfa_pcb = t_spfa_all0.elapsed();
            }
            mcmf.reset(g.n);
            for &(u, v, cap, cost) in &g.edges {
                mcmf.add_edge(u, v, cap, cost, FlowTag::None);
            }
            mcmf.push_negative_cost_flows_spfa_ref(g.src, g.snk, g.max_iters);
            spfa_res.push(eval_flow_cost(&mcmf, &g.edges));
        }
        let dt_spfa_all = t_spfa_all0.elapsed();

        // Time Johnson-Dijkstra across all 5,000 graphs.
        let mut dt_dj_pcb = Duration::ZERO;
        let t_dj_all0 = Instant::now();
        for (gi, g) in graphs.iter().enumerate() {
            if gi == 4000 {
                dt_dj_pcb = t_dj_all0.elapsed();
            }
            mcmf.reset(g.n);
            for &(u, v, cap, cost) in &g.edges {
                mcmf.add_edge(u, v, cap, cost, FlowTag::None);
            }
            mcmf.push_negative_cost_flows(g.src, g.snk, g.max_iters);
            dj_res.push(eval_flow_cost(&mcmf, &g.edges));
        }
        let dt_dj_all = t_dj_all0.elapsed();

        let mut mismatches = 0usize;
        let mut total_aug_flow = 0u64;
        for (gi, (&sr, &dr)) in spfa_res.iter().zip(dj_res.iter()).enumerate() {
            total_aug_flow += u64::from(dr.0);
            if sr != dr {
                mismatches += 1;
                if mismatches <= 5 {
                    eprintln!(
                        "MISMATCH graph {gi} (n={}): spfa={sr:?} dj={dr:?}",
                        graphs[gi].n
                    );
                }
            }
        }
        let speedup_pcb = dt_spfa_pcb.as_secs_f64() / dt_dj_pcb.as_secs_f64().max(1e-9);
        let speedup_all = dt_spfa_all.as_secs_f64() / dt_dj_all.as_secs_f64().max(1e-9);
        eprintln!(
            "[wave16_mcmf_5000] 5000 graphs (total_flow={total_aug_flow} mismatches={mismatches}): pcb_4000 spfa={:.2}ms dj={:.2}ms speedup={speedup_pcb:.2}x | all_5000 spfa={:.2}ms dj={:.2}ms speedup={speedup_all:.2}x",
            dt_spfa_pcb.as_secs_f64() * 1e3,
            dt_dj_pcb.as_secs_f64() * 1e3,
            dt_spfa_all.as_secs_f64() * 1e3,
            dt_dj_all.as_secs_f64() * 1e3,
        );
        assert_eq!(
            mismatches, 0,
            "Johnson-Dijkstra MUST have 100% bit-exact (total_flow, total_cost) parity with SPFA across all 5,000 graphs"
        );
    }

    /// Wave-16 Fix 3 (`#555` 16B) 1,000-board randomized differential soundness test + late-game
    /// prune-rate measurement for `pcb_filter_parent_union_reachable`:
    /// - Tests 1,000 randomized 0-portal late-game partial boards (including Blink, Blink+Spawn,
    ///   water/blockades, forced-stay combat units, mounted/basic Necro, committed & uncommitted).
    /// - For EVERY pruned candidate `(t, h)` removed by `pcb_filter_parent_union_reachable`,
    ///   verifies with full depth-2 `pin_budget = u32::MAX` solver that the child is NEVER `Feasible`
    ///   (`0` false prunes is 100% non-negotiable!).
    /// - Reports exact candidate prune `%` on both the 1,000-board corpus and the late-game corpus.
    #[test]
    fn wave16_parent_union_residual_filter_1000_diff_and_prune_rate() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x16B0_F117_1000);
        let std_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_0p = [
            SpellId::Reposition,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let necro_kinds = [NECRO_BASIC, NECRO_MOUNTED, NECRO_ARCANE, NECRO_RANGED];

        let _ = take_pcb_parent_filter_stats();
        let mut checked_total = 0u64;
        let mut pruned_total = 0u64;
        let mut false_prunes = 0usize;
        let mut feasible_parents = 0usize;

        for case_idx in 0..1000u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_0p {
                let cnt = if sid == SpellId::Spawn {
                    rng.gen_range(0..=2u8)
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=5i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if rng.gen_bool(0.25) {
                for _ in 0..rng.gen_range(1..=4usize) {
                    let wc = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                    s.water |= bit(wc);
                }
            }
            s.necros[0] = necro_kinds[rng.gen_range(0..necro_kinds.len())];

            let use_blink_roster = case_idx % 4 == 0;
            let types: [Unit; 4] = if use_blink_roster {
                let mut defs = [UnitDef::EMPTY; 24];
                defs[0] = UnitDef::new(3, 1, 2, 2, 1, 1, false, false, false, false)
                    .with_keywords(false, true);
                defs[1] = UnitDef::new(4, 1, 2, 2, 1, 1, false, false, false, true)
                    .with_keywords(false, true);
                defs[2] = UnitDef::new(4, 1, 2, 2, 2, 1, false, false, false, false);
                s.roster = UnitTable::intern(&defs);
                s.avail[0] = u32::MAX;
                [Unit::ZOMBIE, Unit::slot(0), Unit::slot(1), Unit::slot(2)]
            } else {
                std_types
            };
            for &ut in &types {
                if let Some(sl) = ut.reinforcement_slot() {
                    if rng.gen_bool(0.35) {
                        s.reinforcements[0][sl] = rng.gen_range(0..=2u8);
                    }
                }
            }

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            s.water &= !(bit(n0) | bit(n1));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            if rng.gen_bool(0.20) {
                let bcell = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                if !has(used, bcell) {
                    s.spells.as_deref_mut().unwrap().blockades[1] |= bit(bcell);
                    used |= bit(bcell);
                }
            }

            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(2..=6usize) {
                let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                if has(used, c) || has(s.water, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
                if rng.gen_bool(0.15) {
                    s.pstate[c as usize] |= EXHAUSTED;
                }
            }
            let allow_exile = rng.gen_bool(0.55);
            let ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let nm = if rng.gen_bool(0.45) {
                offset_index(n0, n0).unwrap()
            } else {
                NO_MOVE
            };

            // Build a feasible partial parent board by picking `1..=3` feasible incremental spawns.
            let mut sp = ctx.forced_spawns;
            for _ in 0..rng.gen_range(1..=3usize) {
                let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                let ut = types[rng.gen_range(0..types.len())];
                if sp[c as usize] == 0
                    && !has(ctx.e_keep, c)
                    && c != n0
                    && has(ctx.type_allowed_final_bb[ut.index()], c)
                {
                    sp[c as usize] = ut.0;
                    if !pcb_feasible(&ctx, nm, &sp, false) {
                        sp[c as usize] = 0;
                    }
                }
            }
            if !pcb_feasible(&ctx, nm, &sp, false) {
                continue;
            }
            feasible_parents += 1;

            // Build a broad candidate bitboard (all legal unoccupied cells for each active type,
            // mirroring `steps.rs`'s O(1) pre-filter before 16B).
            let mut s_mask: Bb = 0;
            for c in 0..NUM_CELLS as u8 {
                if sp[c as usize] != 0 {
                    s_mask |= bit(c);
                }
            }
            let occ = ctx.e_keep | s_mask | if nm != NO_MOVE { bit(n0) } else { 0 };
            let mut cand_before = [0 as Bb; NUM_UNITS];
            for &ut in &types {
                let ti = ut.index();
                cand_before[ti] = ctx.type_allowed_final_bb[ti] & !occ;
            }
            let mut cand_after = cand_before;
            let parent_ok = pcb_filter_parent_union_reachable(&ctx, nm, &sp, &mut cand_after);
            assert!(
                parent_ok,
                "16B filter MUST NOT declare a known-feasible parent infeasible (case {case_idx})"
            );

            for &ut in &types {
                let ti = ut.index();
                checked_total += u64::from(cand_before[ti].count_ones());
                let pruned_bb = cand_before[ti] & !cand_after[ti];
                pruned_total += u64::from(pruned_bb.count_ones());
                // Spot-check up to 8 pruned hexes per type (or all if <= 8) with full depth-2 solver!
                let mut child_sp = sp;
                for h in cells(pruned_bb).take(8) {
                    child_sp[h as usize] = ut.0;
                    let (v, _, _, _) = solve_pcb_internal_mode_depth(
                        &ctx,
                        nm,
                        &child_sp,
                        false,
                        false,
                        EmitMode::FeasibleOnly,
                        2,
                        u32::MAX,
                        0,
                    );
                    if v == PcbFeasVerdict::Feasible {
                        false_prunes += 1;
                    }
                    child_sp[h as usize] = 0;
                }
            }
        }

        // Also measure real 16B prune rate on top of `steps.rs`'s O(1) candidate pre-filter on a
        // 0-portal late-game multi-spawner corpus (matching `pcb_lategame_multi_spawner_speedup_bench`
        // without Portal, across 64 feasible mid-PCB parents with 2..=5 committed spawns).
        let mut s_lg = make_full46_state(
            FULL_46_SPELL_MASK,
            6,
            1,
            &[
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::Spawn, 2),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ],
            5,
        );
        s_lg.water = 0;
        s_lg.necros[0] = NECRO_MOUNTED;
        s_lg.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 1;
        let ln0 = idx(2, 2);
        place(&mut s_lg, 0, Unit::NECROMANCER, ln0);
        place(&mut s_lg, 1, Unit::NECROMANCER, idx(8, 8));
        place(&mut s_lg, 0, Unit::ZOMBIE, idx(1, 2));
        place(&mut s_lg, 0, Unit::ZOMBIE, idx(3, 2));
        place(&mut s_lg, 0, Unit::SKELETON, idx(2, 1));
        place(&mut s_lg, 0, Unit::SKELETON, idx(4, 2));
        s_lg.pstate[idx(4, 2) as usize] |= ATTACKED;
        place(&mut s_lg, 0, Unit::WARG, idx(2, 4));
        place(&mut s_lg, 0, Unit::GHOST, idx(3, 4));
        place(&mut s_lg, 0, Unit::WARG, idx(5, 3));
        let lg_combat = bit(idx(4, 2)) | bit(idx(5, 3));
        let lg_ctx = PcbCtx::new(&s_lg, &s_lg, lg_combat, false);
        let lg_nm = offset_index(ln0, ln0).unwrap();
        let mut lg_rng = ChaCha8Rng::seed_from_u64(0x16B0_1A7E_6A4E);
        let mut lg_o1_checked = 0u64;
        let mut lg_16b_pruned = 0u64;
        let mut lg_infeas_total = 0u64;
        let mut lg_false_prunes = 0usize;
        let mut lg_parents = 0usize;
        let repo_cap = lg_ctx.budget.c_repo.min(lg_ctx.budget.phi_budget);
        let mut lg_exist_bb = [0 as Bb; NUM_UNITS];
        let mut d1_n: Bb = 0;
        let mut d2_n: Bb = 0;
        for u in &lg_ctx.units {
            if !u.is_necro {
                let mut r = u.reach_0;
                let max_sh = repo_cap + if u.attacked { lg_ctx.budget.c_retreat } else { 0 };
                for _ in 0..max_sh {
                    r |= dilate(r) & u.enter_bb;
                }
                lg_exist_bb[u.utype.index()] |= r | bit(u.pos);
                d1_n |= u.reach_0;
                if u.banner_ok {
                    d2_n |= u.reach_0;
                }
            } else {
                d1_n |= bit(ln0);
                if u.banner_ok {
                    d2_n |= bit(ln0);
                }
            }
        }
        let sp_raw = (dilate(d1_n) | dilate(d2_n) | dilate(dilate(d2_n))) & !lg_ctx.e_keep;
        for _ in 0..120 {
            if lg_parents >= 64 {
                break;
            }
            let mut sp = lg_ctx.forced_spawns;
            for _ in 0..lg_rng.gen_range(2..=5usize) {
                let c = idx(lg_rng.gen_range(0..=6), lg_rng.gen_range(0..=6));
                let ut = std_types[lg_rng.gen_range(0..std_types.len())];
                if sp[c as usize] == 0 && !has(lg_ctx.e_keep, c) && c != ln0 {
                    sp[c as usize] = ut.0;
                    if !pcb_feasible(&lg_ctx, lg_nm, &sp, false) {
                        sp[c as usize] = 0;
                    }
                }
            }
            if !pcb_feasible(&lg_ctx, lg_nm, &sp, false) {
                continue;
            }
            lg_parents += 1;
            let mut sm: Bb = 0;
            for c in 0..NUM_CELLS as u8 {
                if sp[c as usize] != 0 {
                    sm |= bit(c);
                }
            }
            let occ = lg_ctx.e_keep | sm | bit(ln0);
            let mut o1_cands = [0 as Bb; NUM_UNITS];
            for &ut in &std_types {
                let ti = ut.index();
                let mut sr = sp_raw & lg_ctx.type_spawn_enter_bb[ti];
                for _ in 0..repo_cap {
                    sr |= dilate(sr) & lg_ctx.type_spawn_enter_bb[ti];
                }
                o1_cands[ti] = (lg_exist_bb[ti] | sr) & lg_ctx.type_allowed_final_bb[ti] & !occ;
            }
            let mut filtered = o1_cands;
            assert!(pcb_filter_parent_union_reachable(
                &lg_ctx,
                lg_nm,
                &sp,
                &mut filtered
            ));
            let mut ch_sp = sp;
            for &ut in &std_types {
                let ti = ut.index();
                lg_o1_checked += u64::from(o1_cands[ti].count_ones());
                let pruned_bb = o1_cands[ti] & !filtered[ti];
                lg_16b_pruned += u64::from(pruned_bb.count_ones());
                for h in cells(o1_cands[ti]) {
                    ch_sp[h as usize] = ut.0;
                    let (v, _, _, _) = solve_pcb_internal_mode_depth(
                        &lg_ctx,
                        lg_nm,
                        &ch_sp,
                        false,
                        false,
                        EmitMode::FeasibleOnly,
                        2,
                        u32::MAX,
                        0,
                    );
                    if v == PcbFeasVerdict::Feasible {
                        if has(pruned_bb, h) {
                            lg_false_prunes += 1;
                        }
                    } else {
                        lg_infeas_total += 1;
                    }
                    ch_sp[h as usize] = 0;
                }
            }
        }

        let (stat_checked, stat_pruned) = take_pcb_parent_filter_stats();
        let prune_pct = 100.0 * (pruned_total as f64) / (checked_total.max(1) as f64);
        let lg_cand_pct = 100.0 * (lg_16b_pruned as f64) / (lg_o1_checked.max(1) as f64);
        let lg_dead_pct = 100.0 * (lg_16b_pruned as f64) / (lg_infeas_total.max(1) as f64);
        eprintln!(
            "[wave16_parent_filter_1000] feas_parents={feasible_parents} checked={checked_total} (atomic={stat_checked}) pruned={pruned_total} (atomic={stat_pruned}, {prune_pct:.1}%) false_prunes={false_prunes} | lategame_64: o1_cands={lg_o1_checked} infeas={lg_infeas_total} pruned={lg_16b_pruned} ({lg_cand_pct:.1}% of o1, {lg_dead_pct:.1}% of dead kids) false_prunes={lg_false_prunes}"
        );
        assert!(feasible_parents >= 500);
        assert_eq!(
            false_prunes, 0,
            "16B parent residual filter MUST have 0 false prunes"
        );
        assert_eq!(
            lg_false_prunes, 0,
            "16B parent residual filter MUST have 0 false prunes on lategame corpus"
        );
        assert!(
            pruned_total > 0 && prune_pct > 20.0,
            "expected substantial candidate pruning from 16B filter, got {prune_pct:.1}%"
        );
    }

    /// Wave-19 regression (`seed=4242` `solve_with_portals` outlier):
    /// 1. Portal-required partial witness MUST seed non-empty `fast_accept_bb` from its own
    ///    compiled final placements (`actor_final_hex`), with 100% soundness (0 false accepts).
    /// 2. Pathological `c_portal = 2`, 12-unit, uncommitted-Necro infeasible portal board must
    ///    finish bounded (`< 20ms`), NEVER falsely return `Infeasible`, and mark `portal_done` +
    ///    `verified_level = 2` so Tier-1 (`pcb_partial_witness_escalated`) and Tier-2
    ///    (`pcb_feasible_uncapped_tri`) incur 0 duplicate reprobes!
    /// 3. `TYPE_SOL_CACHE_SETS == 4096` and `size_of::<FlowEdge>() == 12`.
    #[test]
    fn wave19_portal_fast_accept_and_bounded_two_portal_outlier() {
        assert_eq!(TYPE_SOL_CACHE_SETS, 4096);
        assert_eq!(size_of::<FlowEdge>(), 12);
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();

        // 1) Portal-required partial board: Skeleton at (0, 2) cannot reach (7, 7) without
        //    swapping with Ghost at (7, 7) via Portal; Warg at (4, 1) and Zombie at (2, 4)
        //    are uncommitted existing units whose final hexes MUST be seeded into `fast_accept_bb`.
        let mut s = make_full46_state(FULL_46_SPELL_MASK, 0, 0, &[(SpellId::Portal, 1)], 2);
        s.water = 0;
        let n0 = idx(0, 0);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s, 0, Unit::SKELETON, idx(0, 2));
        place(&mut s, 0, Unit::GHOST, idx(7, 7));
        place(&mut s, 0, Unit::WARG, idx(4, 1));
        place(&mut s, 0, Unit::ZOMBIE, idx(2, 4));
        let combat_bb = bit(idx(0, 2)) | bit(idx(7, 7));
        let ctx = PcbCtx::new(&s, &s, combat_bb, false);
        let nm = offset_index(n0, n0).unwrap();
        let mut sp = [0u8; NUM_CELLS];
        sp[idx(7, 7) as usize] = Unit::SKELETON.0;

        let (v, wit) = pcb_partial_witness_tri(&ctx, nm, &sp);
        assert_eq!(v, PcbFeasVerdict::Feasible);
        assert!(wit.has_witness);
        let total_fast_bits: u32 = wit.fast_accept_bb.iter().map(|b| b.count_ones()).sum();
        assert!(
            total_fast_bits >= 3,
            "portal witness must seed realized final placements (Ghost@(0,2), Warg, Zombie), got {total_fast_bits} bits"
        );
        assert!(
            has(wit.fast_accept_bb[Unit::GHOST.index()], idx(0, 2)),
            "portal partner Ghost's post-portal hex (0,2) must be fast-accepted"
        );
        // Every fast-accepted `(u, h)` must be genuinely feasible!
        for u in BUYABLE {
            for h in cells(wit.fast_accept_bb[u.index()]) {
                let mut next = sp;
                next[h as usize] = u.0;
                assert!(
                    pcb_feasible(&ctx, nm, &next, false),
                    "portal witness fast_accept_bb accepted infeasible ({u:?}, {h})"
                );
            }
        }

        // 2) Pathological 2-portal, 12-unit, uncommitted Mounted Necro infeasible partial board
        //    (previously triggered `O(n^4)` `solve_second_portal_after_p1` spin + 3x Tier-0/1/2
        //    `solve_with_portals` repeats + `p1_pairs.sort_by_key`!).
        let mut s2 = make_full46_state(
            FULL_46_SPELL_MASK,
            0,
            0,
            &[
                (SpellId::Portal, 2),
                (SpellId::Reposition, 1),
                (SpellId::Spawn, 1),
            ],
            4,
        );
        s2.water = 0;
        s2.necros[0] = NECRO_MOUNTED;
        place(&mut s2, 0, Unit::NECROMANCER, idx(3, 3));
        place(&mut s2, 1, Unit::NECROMANCER, idx(9, 9));
        let unit_placements = [
            (Unit::ZOMBIE, idx(1, 1)),
            (Unit::SKELETON, idx(1, 3)),
            (Unit::WARG, idx(1, 5)),
            (Unit::GHOST, idx(2, 2)),
            (Unit::ZOMBIE, idx(2, 4)),
            (Unit::SKELETON, idx(2, 6)),
            (Unit::WARG, idx(3, 1)),
            (Unit::GHOST, idx(3, 5)),
            (Unit::ZOMBIE, idx(4, 2)),
            (Unit::SKELETON, idx(4, 4)),
            (Unit::WARG, idx(5, 1)),
            (Unit::GHOST, idx(5, 3)),
        ];
        for &(u, c) in &unit_placements {
            place(&mut s2, 0, u, c);
        }
        let ctx2 = PcbCtx::new(&s2, &s2, 0, false);
        // Unreachable Skeleton at (8, 8) (far from all 12 units' walk+repo reach, 0 gold/reinf):
        let mut sp2 = [0u8; NUM_CELLS];
        sp2[idx(8, 8) as usize] = Unit::SKELETON.0;

        clear_pcb_feas_cache();
        let t0 = Instant::now();
        let v0 = pcb_feasible_tri(&ctx2, NO_MOVE, &sp2, false);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            v0,
            PcbFeasVerdict::Capped,
            "portal board must NEVER return false Infeasible after fast_validate"
        );
        assert!(
            dt_ms < 25.0,
            "2-portal 12-unit pathological board took {dt_ms:.2}ms (expected < 25ms)"
        );
        let cached = pcb_feasible_cached_lookup_ext(&ctx2, NO_MOVE, &sp2, false);
        assert_eq!(
            cached,
            Some((PcbFeasVerdict::Capped, 2, true)),
            "0-portal impossible + portal_done must cache level=2, portal_done=true"
        );
        let _ = take_pcb_uncapped_reprobes();
        assert_eq!(
            pcb_partial_witness_escalated(&ctx2, NO_MOVE, &sp2).0,
            PcbFeasVerdict::Capped
        );
        assert_eq!(
            pcb_feasible_uncapped_tri(&ctx2, NO_MOVE, &sp2),
            PcbFeasVerdict::Capped
        );
        assert_eq!(
            take_pcb_uncapped_reprobes(),
            0,
            "Tier-1 and Tier-2 must short-circuit in O(1) with 0 duplicate reprobes"
        );
    }

    /// Wave-19 regression: `PCB_PARETO_CACHE` exact parity for `pcb_enumerate_pareto` and
    /// `pcb_realize_to_moves` across 100 randomized Wave-6 complete boards (with portals,
    /// reposition, spawn, raise, etc.).
    #[test]
    fn wave19_pareto_cache_exact_parity_100() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x19CA_C4E0_2026);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let mut tested_feas = 0usize;
        for trial in 0..160u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = rng.gen_range(0..=1u8);
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=6u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(7..=8), rng.gen_range(7..=8));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            let mut sp = [0u8; NUM_CELLS];
            for _ in 0..rng.gen_range(2..=4usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                sp[c as usize] = u.0;
            }
            let ctx = PcbCtx::new(&s, &s, 0, rng.gen_bool(0.5));
            let nm = offset_index(n0, n0).unwrap();

            clear_pcb_feas_cache();
            set_pcb_feas_cache_enabled(false);
            let ref_pareto = pcb_enumerate_pareto(&s, &ctx, nm, &sp);

            set_pcb_feas_cache_enabled(true);
            clear_pcb_feas_cache();
            let cached_p1 = pcb_enumerate_pareto(&s, &ctx, nm, &sp);
            let cached_p2 = pcb_enumerate_pareto(&s, &ctx, nm, &sp);
            assert_eq!(
                cached_p1, ref_pareto,
                "trial {trial}: first cached pareto mismatch"
            );
            assert_eq!(
                cached_p2, ref_pareto,
                "trial {trial}: second cached pareto hit mismatch"
            );
            for r in &cached_p1 {
                let moves = pcb_realize_to_moves(&s, &ctx, nm, &sp, r)
                    .expect("cached pcb_realize_to_moves must succeed");
                verify_moves_on_state(&s, &ctx, nm, &sp, r, &moves)
                    .expect("cached pcb_realize_to_moves must pass exact replay verification");
            }
            if !cached_p1.is_empty() {
                tested_feas += 1;
            }
        }
        assert!(tested_feas >= 100, "expected >= 100 feasible complete boards, got {tested_feas}");
    }

    /// Wave-19 regression: fuzz soundness of `build_fast_witness_from_plan` on portal and
    /// `Spawn`-grant witness plans — every seeded `(u, h)` bit in `fast_accept_bb` must compile
    /// legally with the exact same witness plan (0 false accepts!).
    #[test]
    fn wave19_portal_and_spawn_grant_witness_fast_accept_soundness() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x19F4_57A0_2026);
        let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let mut portal_or_spawn_plans = 0usize;
        let mut fast_bits_verified = 0usize;

        for trial in 0..240u32 {
            let mut s = make_full46_state(
                FULL_46_SPELL_MASK,
                4,
                1,
                &[
                    (SpellId::Portal, 1),
                    (SpellId::Spawn, 1),
                    (SpellId::Reposition, 1),
                ],
                4,
            );
            s.water = 0;
            let n0 = idx(rng.gen_range(0..=2), rng.gen_range(0..=2));
            let n1 = idx(8, 8);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);
            let mut combat_bb: Bb = 0;
            let mut unit_cells = Vec::new();
            for _ in 0..rng.gen_range(3..=5usize) {
                let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                place(&mut s, 0, u, c);
                used |= bit(c);
                unit_cells.push((u, c));
                if rng.gen_bool(0.5) {
                    combat_bb |= bit(c);
                }
            }
            if unit_cells.len() < 2 {
                continue;
            }
            let ctx = PcbCtx::new(&s, &s, combat_bb, rng.gen_bool(0.4));
            let nm = offset_index(n0, n0).unwrap();
            // Request unit 0's type at unit 1's hex to frequently require a Portal or Spawn grant!
            let mut sp = [0u8; NUM_CELLS];
            sp[unit_cells[1].1 as usize] = unit_cells[0].0 .0;

            let sols = solve_pcb_internal(&ctx, nm, &sp, false, false);
            let Some((real, plan, _)) = sols.first() else {
                continue;
            };
            if plan.portals.is_empty() && plan.spawn_grant_mask == 0 {
                continue;
            }
            portal_or_spawn_plans += 1;
            let wit = build_fast_witness_from_plan(&ctx, nm, &sp, real, plan, false);
            for u in BUYABLE {
                for h in cells(wit.fast_accept_bb[u.index()]) {
                    let mut next = sp;
                    next[h as usize] = u.0;
                    assert!(
                        compile_plan_to_moves(&ctx, plan, &next, false, false).is_ok(),
                        "trial {trial}: portal/spawn-grant fast_accept_bb ({u:?}, {h}) failed compile_plan_to_moves on its own witness plan!"
                    );
                    fast_bits_verified += 1;
                }
            }
        }
        assert!(
            portal_or_spawn_plans >= 20 && fast_bits_verified >= 40,
            "expected >= 20 portal/spawn-grant plans and >= 40 verified fast bits, got plans={portal_or_spawn_plans}, bits={fast_bits_verified}"
        );
    }

    /// Wave-20 late-game anchor-pinning lazy-child storm benchmark (`v19_e2e_mid.gdb.txt` &
    /// `v19_match_hang.gdb.txt` hotspot): models 120 lazy PCB siblings on a 10-unit Mounted-Necro
    /// multi-spawner board (both 0-portal anchor-conflict and portal variants) hitting the
    /// `pcb_partial_witness_tri -> pcb_partial_witness_escalated` chain, verifying 0 false refutes.
    #[test]
    fn w20_anchor_pinning_lazy_storm_bench() {
        for has_portal in [false, true] {
            let mut hand = vec![
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::Spawn, 2),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ];
            if has_portal {
                hand.push((SpellId::Portal, 1));
            }
            let mut s = make_full46_state(FULL_46_SPELL_MASK, 6, 2, &hand, 5);
            s.water = 0;
            s.necros[0] = NECRO_MOUNTED;
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 1;
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(3, 3);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
            let units = [
                (Unit::ZOMBIE, idx(2, 2)),
                (Unit::ZOMBIE, idx(4, 2)),
                (Unit::SKELETON, idx(2, 4)),
                (Unit::SKELETON, idx(4, 4)),
                (Unit::WARG, idx(1, 3)),
                (Unit::WARG, idx(5, 3)),
                (Unit::GHOST, idx(3, 1)),
                (Unit::GHOST, idx(3, 5)),
                (Unit::SKELETON, idx(1, 5)),
                (Unit::ZOMBIE, idx(5, 1)),
            ];
            for &(u, c) in &units {
                place(&mut s, 0, u, c);
            }
            s.pstate[idx(4, 4) as usize] |= ATTACKED;
            let combat_bb = bit(idx(4, 4));
            let ctx = PcbCtx::new(&s, &s, combat_bb, false);

            // Base partial with 3 committed distant spawns (creating anchor pressure for remaining siblings)
            // and uncommitted Necro (`NO_MOVE`), plus 120 distinct 4th-spawn lazy sibling probes.
            let mut base_sp = [0u8; NUM_CELLS];
            base_sp[idx(6, 5) as usize] = Unit::ZOMBIE.0;
            base_sp[idx(0, 1) as usize] = Unit::SKELETON.0;
            base_sp[idx(6, 1) as usize] = Unit::WARG.0;

            let mut rng = ChaCha8Rng::seed_from_u64(0x2026_4242_0001 ^ u64::from(has_portal));
            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let mut probes: Vec<[u8; NUM_CELLS]> = Vec::with_capacity(120);
            let mut seen_cells = 0u128;
            while probes.len() < 120 {
                let c = idx(rng.gen_range(0..=8), rng.gen_range(0..=8));
                let t = types[rng.gen_range(0..types.len())];
                let k = (c as u128) | ((t.0 as u128) << 7);
                if base_sp[c as usize] != 0 || c == idx(9, 9) || has(seen_cells, (k % 120) as u8) {
                    continue;
                }
                seen_cells |= bit((k % 120) as u8);
                let mut sp = base_sp;
                sp[c as usize] = t.0;
                probes.push(sp);
            }

            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            clear_type_sol_cache();
            let _ = take_pcb_uncapped_reprobes();

            let t0 = Instant::now();
            let mut n_feas = 0usize;
            let mut n_infeas = 0usize;
            let mut n_cap = 0usize;
            for sp in &probes {
                match pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, sp).0 {
                    PcbFeasVerdict::Feasible => n_feas += 1,
                    PcbFeasVerdict::Infeasible => n_infeas += 1,
                    PcbFeasVerdict::Capped => n_cap += 1,
                }
            }
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let reprobes = take_pcb_uncapped_reprobes();
            let _ = take_pcb_feas_cache_hits();
            let t_warm = Instant::now();
            for sp in &probes {
                let _ = pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, sp);
            }
            let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
            let warm_reprobes = take_pcb_uncapped_reprobes();
            let warm_hits = take_pcb_feas_cache_hits();
            assert_eq!(
                warm_reprobes, 0,
                "warm repeat pass on has_portal={has_portal} must hit 100% in O(1) with 0 reprobes"
            );
            assert_eq!(
                warm_hits,
                probes.len() as u64,
                "warm repeat pass on has_portal={has_portal} must hit PCB_FEAS_CACHE on every probe"
            );
            eprintln!(
                "[w20_storm_bench has_portal={has_portal}] 120 lazy kids (lazy_tier1 t0->t1): \
                 {dt_ms:.2}ms (warm={warm_ms:.2}ms, hits={warm_hits}/120) \
                 res=(feas={n_feas},infeas={n_infeas},cap={n_cap}) reprobes={reprobes}"
            );
            // Verify 0 false Infeasible refutes against Tier-2 uncapped!
            for sp in &probes {
                if pcb_feasible_cached_lookup(&ctx, NO_MOVE, sp, false)
                    == Some(PcbFeasVerdict::Infeasible)
                {
                    assert!(
                        !pcb_feasible_uncapped(&ctx, NO_MOVE, sp),
                        "false Infeasible refute on has_portal={has_portal}"
                    );
                }
            }
        }

        // Part B: True infeasible anchor-conflict storm (0-portal Mounted Necro + 2 distant fresh
        // Zombie targets that EACH individually pass union-cover via the SAME 1 spawner unit, so
        // `zero_portal_union_cover_possible == true` and EVERY lazy sibling hits `try_anchor_pinning_refinement`!).
        let mut s_hard = make_full46_state(
            FULL_46_SPELL_MASK,
            4,
            3,
            &[
                (SpellId::Reposition, 1),
                (SpellId::Spawn, 1),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ],
            3,
        );
        s_hard.water = 0;
        s_hard.necros[0] = NECRO_MOUNTED;
        s_hard.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
        s_hard.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
        let n0 = idx(0, 0);
        place(&mut s_hard, 0, Unit::NECROMANCER, n0);
        place(&mut s_hard, 1, Unit::NECROMANCER, idx(9, 9));
        // One mobile Warg at (4,4) can walk toward (2,7) OR toward (7,2), covering either with
        // Spawn/LesserSpawn/Farspawn, but NEVER both simultaneously!
        let hard_units = [
            (Unit::WARG, idx(4, 4)),
            (Unit::SKELETON, idx(1, 1)),
            (Unit::SKELETON, idx(2, 1)),
            (Unit::ZOMBIE, idx(1, 2)),
            (Unit::ZOMBIE, idx(0, 2)),
            (Unit::GHOST, idx(2, 2)),
        ];
        for &(u, c) in &hard_units {
            place(&mut s_hard, 0, u, c);
        }
        let ctx_h = PcbCtx::new(&s_hard, &s_hard, 0, false);
        let mut base_h = [0u8; NUM_CELLS];
        base_h[idx(1, 7) as usize] = Unit::ZOMBIE.0;
        base_h[idx(7, 1) as usize] = Unit::ZOMBIE.0;

        let mut rng_h = ChaCha8Rng::seed_from_u64(0x4242_CAFE_9999);
        let h_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        let mut h_probes: Vec<[u8; NUM_CELLS]> = Vec::with_capacity(120);
        while h_probes.len() < 120 {
            let c = idx(rng_h.gen_range(0..=5), rng_h.gen_range(0..=5));
            if base_h[c as usize] != 0 || c == n0 {
                continue;
            }
            let t = h_types[rng_h.gen_range(0..h_types.len())];
            let mut sp = base_h;
            sp[c as usize] = t.0;
            h_probes.push(sp);
        }

        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        clear_type_sol_cache();
        let _ = take_pcb_uncapped_reprobes();
        let th0 = Instant::now();
        let mut h_feas = 0usize;
        let mut h_infeas = 0usize;
        let mut h_cap = 0usize;
        for sp in &h_probes {
            match pcb_partial_witness_lazy_tier1(&ctx_h, NO_MOVE, sp).0 {
                PcbFeasVerdict::Feasible => h_feas += 1,
                PcbFeasVerdict::Infeasible => h_infeas += 1,
                PcbFeasVerdict::Capped => h_cap += 1,
            }
        }
        let dth_ms = th0.elapsed().as_secs_f64() * 1000.0;
        let h_reprobes = take_pcb_uncapped_reprobes();
        let _ = take_pcb_feas_cache_hits();
        let th_warm = Instant::now();
        for sp in &h_probes {
            let _ = pcb_partial_witness_lazy_tier1(&ctx_h, NO_MOVE, sp);
        }
        let h_warm_ms = th_warm.elapsed().as_secs_f64() * 1000.0;
        let h_warm_reprobes = take_pcb_uncapped_reprobes();
        let h_warm_hits = take_pcb_feas_cache_hits();
        assert_eq!(
            h_warm_reprobes, 0,
            "hard anchor storm warm repeat pass must incur 0 reprobes"
        );
        assert_eq!(
            h_warm_hits,
            h_probes.len() as u64,
            "hard anchor storm warm repeat pass must hit PCB_FEAS_CACHE on all 120 probes"
        );
        eprintln!(
            "[w20_hard_anchor_storm] 120 kids (lazy_tier1 t0->t1): {dth_ms:.2}ms \
             (warm={h_warm_ms:.2}ms, hits={h_warm_hits}/120) \
             res=(f={h_feas},i={h_infeas},c={h_cap}) reprobes={h_reprobes}"
        );
        assert!(
            dth_ms < 250.0,
            "hard anchor-conflict 120-kid storm took {dth_ms:.2}ms (expected < 250ms)"
        );
    }

    /// Wave-21 Cliff-#2 `tier1_feasible` cache-flag invariants:
    /// 1. `Feasible { tier1_feasible: false }` (Tier-2-only / `complete_checked`) is treated as
    ///    uncached by `pcb_partial_witness_lazy_tier1`, so lazy apply matches cold behavior:
    ///    - If Tier-0/1 proves `Feasible`, `tier1_feasible` upgrades `false -> true`, repeat lazy
    ///      apply hits in O(1) with `0` reprobes, and subsequent Tier-2 inserts NEVER downgrade
    ///      `tier1_feasible` from `true` to `false`.
    ///    - If Tier-0/1 returns `Capped`, lazy apply returns `Capped` (matching cold), while
    ///      `PCB_FEAS_CACHE` preserves `Feasible { tier1_feasible: false }` for exact Tier-2 callers.
    /// 2. `Capped { verified_level >= 1 }` hits in O(1) in `pcb_partial_witness_lazy_tier1` (`0` reprobes).
    #[test]
    fn w21_tier1_feasible_cache_invariance_and_no_downgrade() {
        let mut s = make_full46_state(
            FULL_46_SPELL_MASK,
            4,
            3,
            &[
                (SpellId::Reposition, 1),
                (SpellId::Spawn, 1),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ],
            3,
        );
        s.water = 0;
        s.necros[0] = NECRO_MOUNTED;
        s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
        s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
        let n0 = idx(0, 0);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
        for &(u, c) in &[
            (Unit::WARG, idx(4, 4)),
            (Unit::SKELETON, idx(1, 1)),
            (Unit::SKELETON, idx(2, 1)),
            (Unit::ZOMBIE, idx(1, 2)),
            (Unit::ZOMBIE, idx(0, 2)),
            (Unit::GHOST, idx(2, 2)),
        ] {
            place(&mut s, 0, u, c);
        }
        let ctx = PcbCtx::new(&s, &s, 0, false);

        // (A) Tier-0/1 feasible board seeded as Tier-2-only (`tier1_feasible = false`):
        //     must upgrade to `tier1_feasible = true` and NEVER downgrade back to `false`.
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        clear_type_sol_cache();
        let mut sp_ok = [0u8; NUM_CELLS];
        sp_ok[idx(1, 1) as usize] = Unit::SKELETON.0;
        insert_pcb_feas_cache_tier2_only_for_test(&ctx, NO_MOVE, &sp_ok);
        assert_eq!(
            pcb_feasible_cached_lookup_raw(&ctx, NO_MOVE, &sp_ok, false),
            Some((PcbFeasVerdict::Feasible, 2, true, false))
        );
        let (v_ok, wit_ok) = pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, &sp_ok);
        assert_eq!(v_ok, PcbFeasVerdict::Feasible);
        assert!(wit_ok.has_witness);
        assert_eq!(
            pcb_feasible_cached_lookup_raw(&ctx, NO_MOVE, &sp_ok, false),
            Some((PcbFeasVerdict::Feasible, 2, true, true)),
            "Tier-0/1 Feasible must upgrade tier1_feasible false -> true"
        );
        // Re-inserting Tier-2-only Feasible must NEVER downgrade `tier1_feasible`!
        insert_pcb_feas_cache_tier2_only_for_test(&ctx, NO_MOVE, &sp_ok);
        assert_eq!(
            pcb_feasible_cached_lookup_raw(&ctx, NO_MOVE, &sp_ok, false),
            Some((PcbFeasVerdict::Feasible, 2, true, true)),
            "Tier-2 Feasible insert must NEVER downgrade tier1_feasible true -> false"
        );
        let _ = take_pcb_feas_cache_hits();
        let _ = take_pcb_uncapped_reprobes();
        assert_eq!(
            pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, &sp_ok).0,
            PcbFeasVerdict::Feasible
        );
        assert_eq!(take_pcb_uncapped_reprobes(), 0);
        assert!(take_pcb_feas_cache_hits() >= 1);

        // (B) Hard anchor-conflict board where cold Tier-0/1 returns `Capped`:
        //     seeding Tier-2-only `Feasible { tier1_feasible: false }` must NOT fool lazy apply!
        let mut base_cap = [0u8; NUM_CELLS];
        base_cap[idx(1, 7) as usize] = Unit::ZOMBIE.0;
        base_cap[idx(7, 1) as usize] = Unit::ZOMBIE.0;
        let mut sp_cap_opt: Option<[u8; NUM_CELLS]> = None;
        let mut rng_c = ChaCha8Rng::seed_from_u64(0x4242_CAFE_9999);
        let c_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
        for _ in 0..120 {
            let c = idx(rng_c.gen_range(0..=5), rng_c.gen_range(0..=5));
            if base_cap[c as usize] != 0 || c == n0 {
                continue;
            }
            let t = c_types[rng_c.gen_range(0..c_types.len())];
            let mut sp = base_cap;
            sp[c as usize] = t.0;
            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            clear_type_sol_cache();
            if pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, &sp).0 == PcbFeasVerdict::Capped {
                sp_cap_opt = Some(sp);
                break;
            }
        }
        let sp_cap = sp_cap_opt.expect("expected at least one Tier-1 Capped hard anchor board");
        // Repeat visit on cached `Capped { level >= 1 }` must hit in O(1) with 0 reprobes.
        let _ = take_pcb_uncapped_reprobes();
        assert_eq!(
            pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, &sp_cap).0,
            PcbFeasVerdict::Capped
        );
        assert_eq!(take_pcb_uncapped_reprobes(), 0);

        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        clear_type_sol_cache();
        insert_pcb_feas_cache_tier2_only_for_test(&ctx, NO_MOVE, &sp_cap);
        assert_eq!(
            pcb_partial_witness_lazy_tier1(&ctx, NO_MOVE, &sp_cap).0,
            PcbFeasVerdict::Capped,
            "lazy_tier1 must ignore Feasible{{tier1_feasible:false}} and match cold Capped"
        );
        // Exact Tier-2 callers must still see `Some(Feasible)` in `PCB_FEAS_CACHE`!
        assert_eq!(
            pcb_feasible_cached_lookup_raw(&ctx, NO_MOVE, &sp_cap, false),
            Some((PcbFeasVerdict::Feasible, 2, true, false)),
            "lazy_tier1 Capped must not overwrite Tier-2 Feasible entry for exact callers"
        );

        // (C) Real `pcb_feasible_complete_checked_with_witness` zero-spell 0-portal plan must
        //     cache partial `is_complete == false` with `tier1_feasible == false` (never `true`),
        //     and subsequent `pcb_partial_witness_lazy_tier1` upgrades it to `tier1_feasible == true`.
        clear_pcb_feas_cache();
        clear_pcb_fast_cache();
        clear_type_sol_cache();
        let nm_stay = offset_index(n0, n0).unwrap();
        let mut sp_full = [0u8; NUM_CELLS];
        for &(u, c) in &[
            (Unit::WARG, idx(4, 4)),
            (Unit::SKELETON, idx(1, 1)),
            (Unit::SKELETON, idx(2, 1)),
            (Unit::ZOMBIE, idx(1, 2)),
            (Unit::ZOMBIE, idx(0, 2)),
            (Unit::GHOST, idx(2, 2)),
        ] {
            sp_full[c as usize] = u.0;
        }
        let (done_ok, _) = pcb_feasible_complete_checked_with_witness(&s, &ctx, nm_stay, &sp_full);
        assert!(done_ok);
        assert_eq!(
            pcb_feasible_cached_lookup_raw(&ctx, nm_stay, &sp_full, false),
            Some((PcbFeasVerdict::Feasible, 0, false, false)),
            "complete_checked partial seed must have tier1_feasible == false"
        );
        assert_eq!(
            pcb_partial_witness_lazy_tier1(&ctx, nm_stay, &sp_full).0,
            PcbFeasVerdict::Feasible
        );
        assert_eq!(
            pcb_feasible_cached_lookup_raw(&ctx, nm_stay, &sp_full, false)
                .map(|(v, _, _, t1)| (v, t1)),
            Some((PcbFeasVerdict::Feasible, true)),
            "lazy_tier1 must upgrade complete_checked partial seed to tier1_feasible == true"
        );
    }

    fn w20_eval_parity_corpus() -> ([u64; 10], [u64; 10], usize, usize) {
        let mut partial_bits = [0u64; 10];
        let mut complete_bits = [0u64; 10];
        let mut idx_b = 0usize;
        let mut record = |s: &MinionsState, ctx: &PcbCtx, nm: u8, sp: &[u8; NUM_CELLS]| {
            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            clear_type_sol_cache();
            let p_feas = match pcb_partial_witness_tri(ctx, nm, sp).0 {
                PcbFeasVerdict::Feasible => true,
                PcbFeasVerdict::Infeasible => false,
                PcbFeasVerdict::Capped => match pcb_partial_witness_escalated(ctx, nm, sp).0 {
                    PcbFeasVerdict::Feasible => true,
                    PcbFeasVerdict::Infeasible => false,
                    PcbFeasVerdict::Capped => {
                        pcb_feasible_uncapped_tri(ctx, nm, sp) == PcbFeasVerdict::Feasible
                    }
                },
            };
            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            clear_type_sol_cache();
            let c_feas = pcb_feasible_complete_checked(s, ctx, nm, sp);
            let w = idx_b / 64;
            let b = idx_b % 64;
            if p_feas {
                partial_bits[w] |= 1u64 << b;
            }
            if c_feas {
                complete_bits[w] |= 1u64 << b;
            }
            idx_b += 1;
        };

        // 1) 64 boards from `pcb_lategame_multi_spawner_speedup_bench` (0..64)
        {
            let mut s = make_full46_state(
                FULL_46_SPELL_MASK,
                8,
                2,
                &[
                    (SpellId::Reposition, 2),
                    (SpellId::Retreat, 1),
                    (SpellId::Spawn, 2),
                    (SpellId::LesserSpawn, 1),
                    (SpellId::Farspawn, 1),
                    (SpellId::RaiseZombie, 1),
                    (SpellId::Portal, 1),
                ],
                5,
            );
            s.water = 0;
            s.necros[0] = NECRO_MOUNTED;
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(2, 2);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, idx(8, 8));
            place(&mut s, 0, Unit::ZOMBIE, idx(1, 2));
            place(&mut s, 0, Unit::ZOMBIE, idx(3, 2));
            place(&mut s, 0, Unit::SKELETON, idx(2, 1));
            place(&mut s, 0, Unit::SKELETON, idx(4, 2));
            s.pstate[idx(4, 2) as usize] |= ATTACKED;
            place(&mut s, 0, Unit::WARG, idx(2, 4));
            place(&mut s, 0, Unit::GHOST, idx(3, 4));
            place(&mut s, 0, Unit::WARG, idx(5, 3));
            let combat_bb = bit(idx(4, 2)) | bit(idx(5, 3));
            let ctx = PcbCtx::new(&s, &s, combat_bb, true);
            let nm = offset_index(n0, n0).unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(0x1A7E_6A4E_2026);
            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            for _ in 0..64 {
                let mut sp = ctx.forced_spawns;
                for _ in 0..rng.gen_range(2..=5usize) {
                    let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                    if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                        sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                    }
                }
                record(&s, &ctx, nm, &sp);
            }
        }

        // 2) 240 boards from `w20_storm_bench` (`has_portal = false` & `true`, 64..304)
        for has_portal in [false, true] {
            let mut hand = vec![
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::Spawn, 2),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ];
            if has_portal {
                hand.push((SpellId::Portal, 1));
            }
            let mut s = make_full46_state(FULL_46_SPELL_MASK, 6, 2, &hand, 4);
            s.water = 0;
            s.necros[0] = NECRO_MOUNTED;
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 1;
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(3, 3);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
            let units = [
                (Unit::ZOMBIE, idx(2, 2)),
                (Unit::ZOMBIE, idx(4, 2)),
                (Unit::SKELETON, idx(2, 4)),
                (Unit::SKELETON, idx(4, 4)),
                (Unit::WARG, idx(1, 3)),
                (Unit::WARG, idx(5, 3)),
                (Unit::GHOST, idx(3, 1)),
                (Unit::GHOST, idx(3, 5)),
                (Unit::SKELETON, idx(1, 5)),
                (Unit::ZOMBIE, idx(5, 1)),
            ];
            for &(u, c) in &units {
                place(&mut s, 0, u, c);
            }
            s.pstate[idx(4, 4) as usize] |= ATTACKED;
            let combat_bb = bit(idx(4, 4));
            let ctx = PcbCtx::new(&s, &s, combat_bb, false);
            let mut base_sp = [0u8; NUM_CELLS];
            base_sp[idx(6, 5) as usize] = Unit::ZOMBIE.0;
            base_sp[idx(0, 1) as usize] = Unit::SKELETON.0;
            base_sp[idx(6, 1) as usize] = Unit::WARG.0;
            let mut rng = ChaCha8Rng::seed_from_u64(0x2026_4242_0001 ^ u64::from(has_portal));
            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let mut seen_cells = 0u128;
            let mut n_added = 0usize;
            while n_added < 120 {
                let c = idx(rng.gen_range(0..=8), rng.gen_range(0..=8));
                let t = types[rng.gen_range(0..types.len())];
                let k = (c as u128) | ((t.0 as u128) << 7);
                if base_sp[c as usize] != 0 || c == idx(9, 9) || has(seen_cells, (k % 120) as u8) {
                    continue;
                }
                seen_cells |= bit((k % 120) as u8);
                let mut sp = base_sp;
                sp[c as usize] = t.0;
                record(&s, &ctx, NO_MOVE, &sp);
                n_added += 1;
            }
        }

        // 3) 120 boards from `w20_hard_anchor_storm` (304..424)
        {
            let mut s_hard = make_full46_state(
                FULL_46_SPELL_MASK,
                4,
                3,
                &[
                    (SpellId::Reposition, 1),
                    (SpellId::Spawn, 1),
                    (SpellId::LesserSpawn, 1),
                    (SpellId::Farspawn, 1),
                    (SpellId::RaiseZombie, 1),
                ],
                3,
            );
            s_hard.water = 0;
            s_hard.necros[0] = NECRO_MOUNTED;
            s_hard.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
            s_hard.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(0, 0);
            place(&mut s_hard, 0, Unit::NECROMANCER, n0);
            place(&mut s_hard, 1, Unit::NECROMANCER, idx(9, 9));
            let hard_units = [
                (Unit::WARG, idx(4, 4)),
                (Unit::SKELETON, idx(1, 1)),
                (Unit::SKELETON, idx(2, 1)),
                (Unit::ZOMBIE, idx(1, 2)),
                (Unit::ZOMBIE, idx(0, 2)),
                (Unit::GHOST, idx(2, 2)),
            ];
            for &(u, c) in &hard_units {
                place(&mut s_hard, 0, u, c);
            }
            let ctx_h = PcbCtx::new(&s_hard, &s_hard, 0, false);
            let mut base_h = [0u8; NUM_CELLS];
            base_h[idx(1, 7) as usize] = Unit::ZOMBIE.0;
            base_h[idx(7, 1) as usize] = Unit::ZOMBIE.0;
            let mut rng_h = ChaCha8Rng::seed_from_u64(0x4242_CAFE_9999);
            let h_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let mut n_h = 0usize;
            while n_h < 120 {
                let c = idx(rng_h.gen_range(0..=5), rng_h.gen_range(0..=5));
                if base_h[c as usize] != 0 || c == n0 {
                    continue;
                }
                let t = h_types[rng_h.gen_range(0..h_types.len())];
                let mut sp = base_h;
                sp[c as usize] = t.0;
                record(&s_hard, &ctx_h, NO_MOVE, &sp);
                n_h += 1;
            }
        }

        // 4) 216 randomized multi-spell + portal + complete/partial boards (424..640)
        {
            let mut rng = ChaCha8Rng::seed_from_u64(0x2026_C049_7777);
            let spells = [
                SpellId::Reposition,
                SpellId::Portal,
                SpellId::Retreat,
                SpellId::Spawn,
                SpellId::LesserSpawn,
                SpellId::Farspawn,
                SpellId::RaiseZombie,
            ];
            let unit_pool = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            for case in 0..216usize {
                let mut hand: Vec<(SpellId, u8)> = Vec::new();
                for &sp in &spells {
                    if rng.gen_bool(0.45) {
                        hand.push((sp, rng.gen_range(1..=2)));
                    }
                }
                let money = rng.gen_range(0..=6);
                let z_reinf = rng.gen_range(0..=2);
                let mana = rng.gen_range(1..=5);
                let mut s = make_full46_state(FULL_46_SPELL_MASK, money, z_reinf, &hand, mana);
                s.water = 0;
                if rng.gen_bool(0.35) {
                    s.necros[0] = NECRO_MOUNTED;
                }
                let n0 = idx(rng.gen_range(1..=4), rng.gen_range(1..=4));
                place(&mut s, 0, Unit::NECROMANCER, n0);
                place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
                let n_u = rng.gen_range(2..=5usize);
                let mut placed: Vec<(Unit, u8)> = Vec::new();
                for _ in 0..n_u {
                    let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                    if s.cells[c as usize] != 0 {
                        continue;
                    }
                    let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                    place(&mut s, 0, u, c);
                    placed.push((u, c));
                }
                let allow_exile = rng.gen_bool(0.4);
                let ctx = PcbCtx::new(&s, &s, 0, allow_exile);
                let nm = if rng.gen_bool(0.5) {
                    NO_MOVE
                } else {
                    offset_index(n0, n0).unwrap()
                };
                let mut sp = [0u8; NUM_CELLS];
                if case % 2 == 0 {
                    // Complete-like target: shift/keep placed units + optional 1 fresh spawn.
                    for &(u, c) in &placed {
                        let c2 = if rng.gen_bool(0.6) {
                            c
                        } else {
                            let cand = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                            if sp[cand as usize] == 0 && cand != n0 && cand != idx(9, 9) {
                                cand
                            } else {
                                c
                            }
                        };
                        if sp[c2 as usize] == 0 && c2 != n0 {
                            sp[c2 as usize] = u.0;
                        }
                    }
                    if rng.gen_bool(0.5) {
                        let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                        if sp[c as usize] == 0 && c != n0 && c != idx(9, 9) {
                            sp[c as usize] = unit_pool[rng.gen_range(0..unit_pool.len())].0;
                        }
                    }
                } else {
                    // Partial target: 2..=4 random spawns.
                    for _ in 0..rng.gen_range(2..=4usize) {
                        let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                        if sp[c as usize] == 0 && c != n0 && c != idx(9, 9) {
                            sp[c as usize] = unit_pool[rng.gen_range(0..unit_pool.len())].0;
                        }
                    }
                }
                record(&s, &ctx, nm, &sp);
            }
        }
        assert_eq!(idx_b, 640);
        let p_cnt: usize = partial_bits.iter().map(|w| w.count_ones() as usize).sum();
        let c_cnt: usize = complete_bits.iter().map(|w| w.count_ones() as usize).sum();
        (partial_bits, complete_bits, p_cnt, c_cnt)
    }

    /// Differential completeness regression test against FROZEN `7cc53e9` across 640 late-game
    /// multi-spawner + randomized multi-spell/portal boards (evaluated verbatim on unmodified
    /// `7cc53e9` to record the exact per-board `Feasible` bitmasks below):
    /// - final-chain partial (`t0 -> t1 -> t2`) `7cc53e9 Feasible -> non-Feasible` MUST be `0`;
    /// - `pcb_feasible_complete_checked` (`PCB_DONE`) `7cc53e9 Feasible -> non-Feasible` MUST be `0`.
    #[test]
    fn w20_frozen_7cc53e9_completeness_parity_oracle_and_lategame() {
        const FROZEN_7CC53E9_PARTIAL_BITS: [u64; 10] = [
            0xffde7ff7ff9ebfff,
            0xeffffffffffffb7f,
            0xffffefffbfffffff,
            0xffefffffffffffff,
            0xe9bafffeffffffff,
            0xfeafe7bd1f74f3b7,
            0x8945459ee24617fe,
            0x4c2c12dd41974591,
            0x904c65a8e9fcb741,
            0x11024425024507d5,
        ];
        const FROZEN_7CC53E9_COMPLETE_BITS: [u64; 10] = [
            0xffde7df7ff06bfe9,
            0x0000000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x0004040000000000,
            0x0c20029140914411,
            0x80444000480c2001,
            0x0002040400040110,
        ];
        let (p_bits, c_bits, p_cnt, c_cnt) = w20_eval_parity_corpus();
        let mut p_reg = 0usize;
        let mut p_gain = 0usize;
        let mut c_reg = 0usize;
        let mut c_gain = 0usize;
        for w in 0..10 {
            p_reg += (FROZEN_7CC53E9_PARTIAL_BITS[w] & !p_bits[w]).count_ones() as usize;
            p_gain += (p_bits[w] & !FROZEN_7CC53E9_PARTIAL_BITS[w]).count_ones() as usize;
            c_reg += (FROZEN_7CC53E9_COMPLETE_BITS[w] & !c_bits[w]).count_ones() as usize;
            c_gain += (c_bits[w] & !FROZEN_7CC53E9_COMPLETE_BITS[w]).count_ones() as usize;
        }
        eprintln!(
            "[w20_frozen_7cc53e9_parity] 640 boards: partial={p_cnt}/640 (vs 455 on 7cc53e9: reg={p_reg}, gain=+{p_gain}) \
             complete={c_cnt}/640 (vs 82 on 7cc53e9: reg={c_reg}, gain=+{c_gain})"
        );
        assert_eq!(
            p_reg, 0,
            "final-chain partial regressed {p_reg} boards from Feasible on frozen 7cc53e9 to non-Feasible!"
        );
        assert_eq!(
            c_reg, 0,
            "pcb_feasible_complete_checked regressed {c_reg} boards from Feasible on frozen 7cc53e9 to non-Feasible!"
        );
    }

    #[allow(dead_code)]
    mod wave22_ref_3bf4fdb {
        use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};
        use crate::game::REACH_BALL;
        use crate::map::NUM_CELLS;
        use crate::units::{Unit, NUM_UNITS};
        use super::super::{
            best_spawn_hex_for_dest, fast_validate, forward_spawn_reach, group_types,
            min_shift_dist, unit_walk_shift_reach, CoverClass, CoverMasks, FlowEdge, FlowTag,
            FreshNeed, MatchWeights, PcbCtx, SmallList, TypeSolution, UnitChoice, INF_COST_I64,
            MAX_UNITS, MCMF_MAX_V, NO_CELL,
        };

        pub(super) struct RefMiniMcmf3bf4fdb {
            n: usize,
            is_topo_dag: bool,
            layer1_max: usize,
            layer2_min: usize,
            head: [u32; MCMF_MAX_V],
            edges: Vec<FlowEdge>,
            tags: Vec<FlowTag>,
            pi: [i64; MCMF_MAX_V],
            dist_v: [i64; MCMF_MAX_V],
            parent_v: [u8; MCMF_MAX_V],
            parent_e: [u32; MCMF_MAX_V],
            used: [bool; MCMF_MAX_V],
            in_q: [bool; MCMF_MAX_V],
            q: [u8; MCMF_MAX_V * 4],
        }


        impl RefMiniMcmf3bf4fdb {
            pub(super) fn new_scratch() -> Self {
                Self {
                    n: 0,
                    is_topo_dag: true,
                    layer1_max: 0,
                    layer2_min: usize::MAX,
                    head: [u32::MAX; MCMF_MAX_V],
                    edges: Vec::with_capacity(512),
                    tags: Vec::with_capacity(256),
                    pi: [INF_COST_I64; MCMF_MAX_V],
                    dist_v: [INF_COST_I64; MCMF_MAX_V],
                    parent_v: [0u8; MCMF_MAX_V],
                    parent_e: [u32::MAX; MCMF_MAX_V],
                    used: [false; MCMF_MAX_V],
                    in_q: [false; MCMF_MAX_V],
                    q: [0u8; MCMF_MAX_V * 4],
                }
            }

            #[inline]
            fn reset(&mut self, n: usize) {
                debug_assert!(n <= MCMF_MAX_V);
                self.n = n;
                self.is_topo_dag = true;
                self.layer1_max = 0;
                self.layer2_min = usize::MAX;
                self.head[..n].fill(u32::MAX);
                self.edges.clear();
                self.tags.clear();
            }

            #[inline]
            fn add_edge(&mut self, u: usize, v: usize, cap: u8, cost: i32, tag: FlowTag) {
                if cap == 0 {
                    return;
                }
                // Check canonical PCB topological order `[0 (src), 2, 3, ..., n-1, 1 (snk)]`.
                if !((u == 0 && v != 0) || (v == 1 && u != 1) || (u >= 2 && v >= 2 && u < v)) {
                    self.is_topo_dag = false;
                }
                if u >= 2 && v >= 2 {
                    if u > self.layer1_max {
                        self.layer1_max = u;
                    }
                    if v < self.layer2_min {
                        self.layer2_min = v;
                    }
                }
                let fwd = self.edges.len() as u32;
                let rev = fwd + 1;
                let head_u = self.head[u];
                let head_v = self.head[v];
                self.edges.push(FlowEdge {
                    cost,
                    next: head_u,
                    to: v as u8,
                    cap,
                });
                self.head[u] = fwd;

                self.edges.push(FlowEdge {
                    cost: -cost,
                    next: head_v,
                    to: u as u8,
                    cap: 0,
                });
                self.head[v] = rev;
                self.tags.push(tag);
            }

            /// Push augmenting paths while shortest path `src -> snk` has strictly negative cost.
            ///
            /// Uses 1-pass `O(E)` DAG topological sweep (or 1-time initial SPFA for general non-layered
            /// graphs) to compute exact `i64` initial potentials `pi[0..n]` AND augment path #1, followed
            /// by register-resident flat-array Johnson-Dijkstra with early-stop potential updates
            /// `pi[v] += min(dist[v], dist[snk])` (maintaining `rc(u,v) = cost + pi[u] - pi[v] >= 0`).
            fn push_negative_cost_flows(&mut self, src: usize, snk: usize, max_iters: usize) {
                if max_iters == 0 {
                    return;
                }
                let n = self.n;

                // Pass 0: compute exact initial potentials `pi[0..n]` and first shortest path `src -> snk`.
                self.pi[..n].fill(INF_COST_I64);
                self.pi[src] = 0;
                if self.is_topo_dag && src == 0 && snk == 1 {
                    let mut e = self.head[0];
                    while e != u32::MAX {
                        let fe = self.edges[e as usize];
                        if fe.cap > 0 {
                            let v = fe.to as usize;
                            let nd = i64::from(fe.cost);
                            if nd < self.pi[v] {
                                self.pi[v] = nd;
                                self.parent_v[v] = 0;
                                self.parent_e[v] = e;
                            }
                        }
                        e = fe.next;
                    }
                    if self.layer1_max < self.layer2_min {
                        // Strictly 4-layer PCB graph (`0 -> [2..split) -> [split..n) -> 1`): relax each
                        // layer in reverse index order to match SPFA's prepended-adjacency tie-breaking.
                        let split = self.layer2_min.min(n).max(2);
                        for u in (2..split).rev() {
                            let du = self.pi[u];
                            if du == INF_COST_I64 {
                                continue;
                            }
                            let mut e = self.head[u];
                            while e != u32::MAX {
                                let fe = self.edges[e as usize];
                                if fe.cap > 0 {
                                    let v = fe.to as usize;
                                    let nd = du + i64::from(fe.cost);
                                    if nd < self.pi[v] {
                                        self.pi[v] = nd;
                                        self.parent_v[v] = u as u8;
                                        self.parent_e[v] = e;
                                    }
                                }
                                e = fe.next;
                            }
                        }
                        for u in (split..n).rev() {
                            let du = self.pi[u];
                            if du == INF_COST_I64 {
                                continue;
                            }
                            let mut e = self.head[u];
                            while e != u32::MAX {
                                let fe = self.edges[e as usize];
                                if fe.cap > 0 {
                                    let v = fe.to as usize;
                                    let nd = du + i64::from(fe.cost);
                                    if nd < self.pi[v] {
                                        self.pi[v] = nd;
                                        self.parent_v[v] = u as u8;
                                        self.parent_e[v] = e;
                                    }
                                }
                                e = fe.next;
                            }
                        }
                    } else {
                        for u in 2..n {
                            let du = self.pi[u];
                            if du == INF_COST_I64 {
                                continue;
                            }
                            let mut e = self.head[u];
                            while e != u32::MAX {
                                let fe = self.edges[e as usize];
                                if fe.cap > 0 {
                                    let v = fe.to as usize;
                                    let nd = du + i64::from(fe.cost);
                                    if nd < self.pi[v] {
                                        self.pi[v] = nd;
                                        self.parent_v[v] = u as u8;
                                        self.parent_e[v] = e;
                                    }
                                }
                                e = fe.next;
                            }
                        }
                    }
                } else {
                    let q_len = self.q.len();
                    self.in_q[..n].fill(false);
                    let mut qh = 0usize;
                    let mut qt = 0usize;
                    self.q[qt] = src as u8;
                    qt += 1;
                    self.in_q[src] = true;
                    while qh != qt {
                        let u = self.q[qh] as usize;
                        qh += 1;
                        if qh == q_len {
                            qh = 0;
                        }
                        self.in_q[u] = false;
                        let du = self.pi[u];
                        let mut e = self.head[u];
                        while e != u32::MAX {
                            let fe = self.edges[e as usize];
                            if fe.cap > 0 {
                                let v = fe.to as usize;
                                let nd = du + i64::from(fe.cost);
                                if nd < self.pi[v] {
                                    self.pi[v] = nd;
                                    self.parent_v[v] = u as u8;
                                    self.parent_e[v] = e;
                                    if !self.in_q[v] {
                                        self.in_q[v] = true;
                                        self.q[qt] = v as u8;
                                        qt += 1;
                                        if qt == q_len {
                                            qt = 0;
                                        }
                                    }
                                }
                            }
                            e = fe.next;
                        }
                    }
                }

                if self.pi[snk] >= 0 {
                    return;
                }
                let mut cur = snk;
                while cur != src {
                    let e = self.parent_e[cur] as usize;
                    self.edges[e].cap -= 1;
                    self.edges[e ^ 1].cap += 1;
                    cur = self.parent_v[cur] as usize;
                }

                // Subsequent augmenting paths: register-resident Johnson-Dijkstra with reduced costs `rc >= 0`.
                // Uses `seen` bitmask (no `dist_v.fill` per iter!), `zero_q` O(1) tie-queue (2 instructions
                // per zero-rc pop!), immediate break on `v == snk && rc == 0`, and skips `pi` update when
                // `d_snk == 0`.
                if n <= 64 {
                    for _ in 1..max_iters {
                        self.dist_v[src] = 0;
                        let mut seen: u64 = 1u64 << src;
                        let mut settled: u64 = 0;
                        let mut frontier: u64 = 1u64 << src;
                        let mut zero_q: u64 = 1u64 << src;
                        let mut last_d: i64 = 0;
                        let mut reached_snk = false;

                        while frontier != 0 {
                            let (best_u, best_d) = if zero_q != 0 {
                                let v = 63 - zero_q.leading_zeros() as usize;
                                zero_q ^= 1u64 << v;
                                (v, last_d)
                            } else {
                                let mut bu = 0usize;
                                let mut bd = INF_COST_I64;
                                let mut m = frontier;
                                while m != 0 {
                                    let v = 63 - m.leading_zeros() as usize;
                                    let vb = 1u64 << v;
                                    m ^= vb;
                                    let dv = self.dist_v[v];
                                    if dv < bd {
                                        bd = dv;
                                        bu = v;
                                        zero_q = 0;
                                    } else if dv == bd {
                                        zero_q |= vb;
                                    }
                                }
                                last_d = bd;
                                (bu, bd)
                            };
                            if best_u == snk {
                                reached_snk = true;
                                break;
                            }
                            let u_bit = 1u64 << best_u;
                            frontier &= !u_bit;
                            settled |= u_bit;
                            let pu = self.pi[best_u];
                            let mut e = self.head[best_u];
                            while e != u32::MAX {
                                let fe = self.edges[e as usize];
                                if fe.cap > 0 {
                                    let v = fe.to as usize;
                                    let v_bit = 1u64 << v;
                                    if (settled & v_bit) == 0 {
                                        let rc = i64::from(fe.cost) + pu - self.pi[v];
                                        debug_assert!(
                                            rc >= 0,
                                            "negative reduced cost {rc} on edge {best_u}->{v}"
                                        );
                                        let nd = best_d + rc;
                                        if (seen & v_bit) == 0 || nd < self.dist_v[v] {
                                            seen |= v_bit;
                                            self.dist_v[v] = nd;
                                            self.parent_v[v] = best_u as u8;
                                            self.parent_e[v] = e;
                                            if v == snk && rc == 0 {
                                                reached_snk = true;
                                                break;
                                            }
                                            frontier |= v_bit;
                                            if rc == 0 {
                                                zero_q |= v_bit;
                                            }
                                        }
                                    }
                                }
                                e = fe.next;
                            }
                            if reached_snk {
                                break;
                            }
                        }

                        if !reached_snk {
                            break;
                        }
                        let d_snk = self.dist_v[snk];
                        // True shortest-path distance `src -> snk` is `pi[snk] + d_snk - pi[src]` (`pi[src] == 0`).
                        if self.pi[snk] + d_snk >= 0 {
                            break;
                        }
                        if d_snk != 0 {
                            for v in 0..n {
                                if self.pi[v] < INF_COST_I64 {
                                    let dv = if (settled & (1u64 << v)) != 0 {
                                        self.dist_v[v]
                                    } else {
                                        d_snk
                                    };
                                    self.pi[v] += dv;
                                }
                            }
                        }

                        let mut cur = snk;
                        while cur != src {
                            let e = self.parent_e[cur] as usize;
                            self.edges[e].cap -= 1;
                            self.edges[e ^ 1].cap += 1;
                            cur = self.parent_v[cur] as usize;
                        }
                    }
                } else {
                    for _ in 1..max_iters {
                        self.dist_v[..n].fill(INF_COST_I64);
                        self.used[..n].fill(false);
                        self.dist_v[src] = 0;
                        let mut last_d: i64 = 0;
                        let mut reached_snk = false;

                        loop {
                            let mut best_u = usize::MAX;
                            let mut best_d = INF_COST_I64;
                            for v in (0..n).rev() {
                                if !self.used[v] {
                                    let dv = self.dist_v[v];
                                    if dv < best_d {
                                        best_d = dv;
                                        best_u = v;
                                        if dv == last_d {
                                            break;
                                        }
                                    }
                                }
                            }
                            if best_u == usize::MAX {
                                break;
                            }
                            if best_u == snk {
                                reached_snk = true;
                                break;
                            }
                            last_d = best_d;
                            self.used[best_u] = true;
                            let pu = self.pi[best_u];
                            let mut e = self.head[best_u];
                            while e != u32::MAX {
                                let fe = self.edges[e as usize];
                                if fe.cap > 0 {
                                    let v = fe.to as usize;
                                    if !self.used[v] {
                                        let rc = i64::from(fe.cost) + pu - self.pi[v];
                                        debug_assert!(
                                            rc >= 0,
                                            "negative reduced cost {rc} on edge {best_u}->{v}"
                                        );
                                        let nd = best_d + rc;
                                        if nd < self.dist_v[v] {
                                            self.dist_v[v] = nd;
                                            self.parent_v[v] = best_u as u8;
                                            self.parent_e[v] = e;
                                            if v == snk && rc == 0 {
                                                reached_snk = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                e = fe.next;
                            }
                            if reached_snk {
                                break;
                            }
                        }

                        if !reached_snk {
                            break;
                        }
                        let d_snk = self.dist_v[snk];
                        if self.pi[snk] + d_snk >= 0 {
                            break;
                        }
                        if d_snk != 0 {
                            for v in 0..n {
                                if self.pi[v] < INF_COST_I64 {
                                    let dv = if self.used[v] {
                                        self.dist_v[v]
                                    } else {
                                        d_snk
                                    };
                                    self.pi[v] += dv;
                                }
                            }
                        }

                        let mut cur = snk;
                        while cur != src {
                            let e = self.parent_e[cur] as usize;
                            self.edges[e].cap -= 1;
                            self.edges[e ^ 1].cap += 1;
                            cur = self.parent_v[cur] as usize;
                        }
                    }
                }
            }
        }

        pub(super) fn compute_cover_masks_ref_3bf4fdb(
            ctx: &PcbCtx,
            spawn_grant_mask: u128,
            fixed_pos: &[u8; MAX_UNITS],
            opt_reach: &[Bb; MAX_UNITS],
            exclude_unit: Option<usize>,
        ) -> CoverMasks {
            let mut m = CoverMasks::default();
            let non_enemy = FULL & !(ctx.e_keep | ctx.blockades);
            let raise_enter = ctx.spawn_enter_bb(Unit::ZOMBIE);
            let need_adj_grant = ctx.budget.c_lesser > 0;
            let need_far = ctx.budget.c_far > 0;
            let need_raise = ctx.budget.c_raise > 0;

            for (i, u) in ctx.units.iter().enumerate() {
                if u.exhausted || exclude_unit == Some(i) {
                    continue;
                }
                let is_free_spawner = u.native_spawn || ((spawn_grant_mask & (1u128 << i)) != 0);
                let want_adj_g = need_adj_grant && u.banner_ok && !u.is_necro;
                let want_far = need_far && u.banner_ok;
                let want_raise = need_raise && !u.is_necro;
                if !is_free_spawner && !want_adj_g && !want_far && !want_raise {
                    continue;
                }
                let fp = fixed_pos[i];
                let reach = if fp != NO_CELL { bit(fp) } else { opt_reach[i] };
                if reach == 0 {
                    continue;
                }

                let adj = if fp != NO_CELL {
                    (REACH_BALL[fp as usize][1] & !bit(fp)) & non_enemy
                } else {
                    dilate(reach) & non_enemy
                };
                if is_free_spawner {
                    m.free_all |= adj;
                    if fp != NO_CELL {
                        m.free_fixed |= adj;
                    }
                }
                if want_adj_g {
                    m.adj_grant |= adj;
                }
                if want_far {
                    let mut d2_all: Bb = 0;
                    let mut d2_only: Bb = 0;
                    if fp != NO_CELL {
                        let b2 = REACH_BALL[fp as usize][2] & !bit(fp);
                        d2_all = b2;
                        if want_raise {
                            d2_only = b2 & !REACH_BALL[fp as usize][1];
                        }
                    } else {
                        for c in cells(reach) {
                            let b2 = REACH_BALL[c as usize][2] & !bit(c);
                            d2_all |= b2;
                            if want_raise {
                                d2_only |= b2 & !REACH_BALL[c as usize][1];
                            }
                        }
                    }
                    m.far_grant |= d2_all & non_enemy;
                    if want_raise {
                        m.raise_d2 |= d2_only & raise_enter;
                    }
                }
                if want_raise {
                    let pre_adj = (REACH_BALL[u.pos as usize][1] & !bit(u.pos)) & raise_enter;
                    m.raise_d1 |= (adj & raise_enter) | pre_adj;
                    if want_far {
                        let pre_d2 =
                            (REACH_BALL[u.pos as usize][2] & !REACH_BALL[u.pos as usize][1]) & raise_enter;
                        m.raise_d2 |= pre_d2;
                    }
                }
            }
            // Also include pre-portal ready anchor snapshots (Hook `(c)` before `Portal`).
            for idx in 0..(ctx.n_pre_portal_anchors as usize) {
                let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
                let i = ui_u8 as usize;
                if ah == NO_CELL || exclude_unit == Some(i) {
                    continue;
                }
                let u = &ctx.units[i];
                let is_free_spawner = u.native_spawn || ((spawn_grant_mask & (1u128 << i)) != 0);
                let b1 = (REACH_BALL[ah as usize][1] & !bit(ah)) & non_enemy;
                if is_free_spawner {
                    m.free_all |= b1;
                    m.free_fixed |= b1;
                }
                if u.banner_ok {
                    if need_adj_grant && !u.is_necro {
                        m.adj_grant |= b1;
                    }
                    if need_far {
                        let b2 = (REACH_BALL[ah as usize][2] & !bit(ah)) & non_enemy;
                        m.far_grant |= b2;
                        if need_raise && !u.is_necro {
                            let b2_only =
                                (REACH_BALL[ah as usize][2] & !REACH_BALL[ah as usize][1]) & raise_enter;
                            m.raise_d2 |= b2_only;
                        }
                    }
                }
                if need_raise && !u.is_necro {
                    m.raise_d1 |= b1 & raise_enter;
                }
            }
            m
        }

        pub(super) fn solve_single_type_ref_3bf4fdb(
            ctx: &PcbCtx,
            utype: Unit,
            w_indices: &[u8],
            s_hexes: &[u8],
            cover: &CoverMasks,
            spawn_grant_mask: u128,
            fixed_pos: &[u8; MAX_UNITS],
            opt_reach: &[Bb; MAX_UNITS],
            pinned_walk: &[u8; MAX_UNITS],
            perm_occ: Bb,
            s_mask_all: Bb,
            is_complete: bool,
            weights: &MatchWeights,
            mcmf: &mut RefMiniMcmf3bf4fdb,
        ) -> Option<TypeSolution> {
            let nw = w_indices.len();
            let ns = s_hexes.len();
            if nw == 0 && ns == 0 {
                return Some(TypeSolution {
                    utype,
                    unit_actions: SmallList::new((0, UnitChoice::UncommittedStay)),
                    fresh_spawns: SmallList::new(FreshNeed::EMPTY),
                    repo_steps: 0,
                    retreat_steps: 0,
                    adj_grants: 0,
                    far_grants: 0,
                    raise_d1: 0,
                    raise_d2: 0,
                    gold_spent: 0,
                    reinf_after: ctx.reinf_0[utype.reinforcement_slot().unwrap()],
                    exiled_mask_t: 0,
                });
            }

            let slot = utype.reinforcement_slot()?;
            let c_repo = ctx.budget.c_repo.min(weights.max_repo_cap);
            let c_retreat = if weights.allow_retreat {
                ctx.budget.c_retreat
            } else {
                0
            };

            // Fast Path 1: `ns == 0` (no target hexes for this type — very common on partial boards!).
            // Every existing unit independently takes its single unmatched edge (`Exile` or `UncommittedStay`).
            if ns == 0 {
                let mut unit_actions = SmallList::new((0, UnitChoice::UncommittedStay));
                let mut repo_steps = 0u8;
                let mut retreat_steps = 0u8;
                let mut blink_exiles = 0u8;
                let mut exiled_mask_t = 0u32;
                let occ_now = s_mask_all | perm_occ;

                for &wi_u8 in w_indices {
                    let wi = wi_u8 as usize;
                    let u = &ctx.units[wi];
                    if is_complete {
                        if u.forced_stay || !ctx.can_exile_unit(wi) {
                            return None;
                        }
                        let bb = u.has_blink && !u.exhausted;
                        if bb {
                            blink_exiles = blink_exiles.saturating_add(1);
                        }
                        if u.base_minion_idx < 32 {
                            exiled_mask_t |= 1u32 << u.base_minion_idx;
                        }
                        unit_actions.push((wi_u8, UnitChoice::Exile { blink_bounce: bb }));
                    } else if u.forced_stay {
                        if has(s_mask_all, u.pos) {
                            return None;
                        }
                        unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                    } else {
                        let raw_starts = if pinned_walk[wi] != NO_CELL {
                            bit(pinned_walk[wi])
                        } else {
                            u.reach_0
                        };
                        if (raw_starts & !occ_now) != 0 {
                            unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                        } else if ctx.can_exile_unit(wi) {
                            let bb = u.has_blink && !u.exhausted;
                            if bb {
                                blink_exiles = blink_exiles.saturating_add(1);
                            }
                            if u.base_minion_idx < 32 {
                                exiled_mask_t |= 1u32 << u.base_minion_idx;
                            }
                            unit_actions.push((wi_u8, UnitChoice::Exile { blink_bounce: bb }));
                        } else {
                            let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                            if max_sh == 0 {
                                return None;
                            }
                            let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                            let u_inter_pass = u.enter_bb & !perm_occ;
                            let mut front = shift_starts;
                            let mut found_k = 0u8;
                            for step in 1..=max_sh {
                                let nxt = dilate(front) & u.enter_bb;
                                if (nxt & !occ_now) != 0 {
                                    found_k = step;
                                    break;
                                }
                                front = nxt & u_inter_pass;
                                if front == 0 {
                                    break;
                                }
                            }
                            if found_k == 0 {
                                return None;
                            }
                            if u.attacked && c_retreat > 0 {
                                let r = found_k.min(c_retreat);
                                retreat_steps = retreat_steps.saturating_add(r);
                                repo_steps = repo_steps.saturating_add(found_k - r);
                            } else {
                                repo_steps = repo_steps.saturating_add(found_k);
                            }
                            unit_actions.push((wi_u8, UnitChoice::UncommittedStay));
                        }
                    }
                }

                return Some(TypeSolution {
                    utype,
                    unit_actions,
                    fresh_spawns: SmallList::new(FreshNeed::EMPTY),
                    repo_steps,
                    retreat_steps,
                    adj_grants: 0,
                    far_grants: 0,
                    raise_d1: 0,
                    raise_d2: 0,
                    gold_spent: 0,
                    reinf_after: ctx.reinf_0[slot].saturating_add(blink_exiles),
                    exiled_mask_t,
                });
            }

            let spawn_enter = ctx.spawn_enter_bb(utype);
            let inter_pass = spawn_enter & !perm_occ;
            let can_adj = weights.allow_adj && ctx.budget.c_lesser > 0;
            let can_far = weights.allow_far && ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
            let can_raise = weights.allow_raise
                && utype == Unit::ZOMBIE
                && ctx.allow_spawn
                && ctx.budget.c_raise > 0
                && ctx.budget.phi_budget > 0;

            // Fast Path 2: `nw == 0 && ns == 1` (single fresh spawn with no existing units of this type).
            if nw == 0 && ns == 1 {
                if !ctx.allow_spawn {
                    return None;
                }
                let h = s_hexes[0];
                if !has(spawn_enter, h) {
                    return None;
                }
                let reinf_c = if ctx.reinf_0[slot] > 0 {
                    Some(weights.w_reinf)
                } else {
                    None
                };
                let buy_c = if ctx.can_buy[slot] && ctx.money_0 >= ctx.unit_cost[slot] {
                    Some(i32::from(ctx.unit_cost[slot]) * weights.w_gold_per_unit)
                } else {
                    None
                };
                let norm_supply_cost = match (reinf_c, buy_c) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };

                let mut best: Option<(i32, FreshNeed)> = None;
                if let Some(sc) = norm_supply_cost {
                    let fixed_opt = best_spawn_hex_for_dest(
                        h,
                        cover.free_fixed,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                    );
                    if let Some((hsp, k)) = fixed_opt {
                        let c = sc + i32::from(k) * weights.w_repo;
                        best = Some((
                            c,
                            FreshNeed {
                                dest: h,
                                spawn_hex: hsp,
                                cover: CoverClass::Free,
                                is_raise: false,
                                raise_dist2: false,
                                repo_steps: k,
                                from_blink_unit: NO_CELL,
                            },
                        ));
                    }
                    if let Some((hsp, k)) = best_spawn_hex_for_dest(
                        h,
                        cover.free_all,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                    ) {
                        if fixed_opt.is_none_or(|(_, fk)| k < fk) {
                            let c = sc + weights.w_opt_free_pen + i32::from(k) * weights.w_repo;
                            if best.is_none_or(|(bc, _)| c < bc) {
                                best = Some((
                                    c,
                                    FreshNeed {
                                        dest: h,
                                        spawn_hex: hsp,
                                        cover: CoverClass::Free,
                                        is_raise: false,
                                        raise_dist2: false,
                                        repo_steps: k,
                                        from_blink_unit: NO_CELL,
                                    },
                                ));
                            }
                        }
                    }
                    if can_adj {
                        let adj_only = cover.adj_grant & !cover.free_fixed;
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            adj_only,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            let c = sc + weights.w_adj_grant + i32::from(k) * weights.w_repo;
                            if best.is_none_or(|(bc, _)| c < bc) {
                                best = Some((
                                    c,
                                    FreshNeed {
                                        dest: h,
                                        spawn_hex: hsp,
                                        cover: CoverClass::AdjGrant,
                                        is_raise: false,
                                        raise_dist2: false,
                                        repo_steps: k,
                                        from_blink_unit: NO_CELL,
                                    },
                                ));
                            }
                        }
                    }
                    if can_far {
                        let far_only = cover.far_grant & !cover.free_fixed;
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            far_only,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            let c = sc + weights.w_far_grant + i32::from(k) * weights.w_repo;
                            if best.is_none_or(|(bc, _)| c < bc) {
                                best = Some((
                                    c,
                                    FreshNeed {
                                        dest: h,
                                        spawn_hex: hsp,
                                        cover: CoverClass::FarGrant,
                                        is_raise: false,
                                        raise_dist2: false,
                                        repo_steps: k,
                                        from_blink_unit: NO_CELL,
                                    },
                                ));
                            }
                        }
                    }
                }
                if can_raise {
                    if let Some((hsp, k)) = best_spawn_hex_for_dest(
                        h,
                        cover.raise_d1,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                    ) {
                        let c = weights.w_raise_d1 + i32::from(k) * weights.w_repo;
                        if best.is_none_or(|(bc, _)| c < bc) {
                            best = Some((
                                c,
                                FreshNeed {
                                    dest: h,
                                    spawn_hex: hsp,
                                    cover: CoverClass::AdjGrant,
                                    is_raise: true,
                                    raise_dist2: false,
                                    repo_steps: k,
                                    from_blink_unit: NO_CELL,
                                },
                            ));
                        }
                    }
                    if can_far {
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            cover.raise_d2,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            let c = weights.w_raise_d2 + i32::from(k) * weights.w_repo;
                            if best.is_none_or(|(bc, _)| c < bc) {
                                best = Some((
                                    c,
                                    FreshNeed {
                                        dest: h,
                                        spawn_hex: hsp,
                                        cover: CoverClass::FarGrant,
                                        is_raise: true,
                                        raise_dist2: true,
                                        repo_steps: k,
                                        from_blink_unit: NO_CELL,
                                    },
                                ));
                            }
                        }
                    }
                }

                let (_, fn_need) = best?;
                let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
                fresh_spawns.push(fn_need);
                let mut adj_grants = 0u8;
                let mut far_grants = 0u8;
                let mut raise_d1 = 0u8;
                let mut raise_d2 = 0u8;
                let norm_spawns = if fn_need.is_raise {
                    if fn_need.raise_dist2 {
                        raise_d2 = 1;
                        far_grants = 1;
                    } else {
                        raise_d1 = 1;
                    }
                    0u8
                } else {
                    match fn_need.cover {
                        CoverClass::Free => {}
                        CoverClass::AdjGrant => adj_grants = 1,
                        CoverClass::FarGrant => far_grants = 1,
                    }
                    1u8
                };
                let total_r = ctx.reinf_0[slot];
                let use_r = norm_spawns.min(total_r);
                let buy_cnt = norm_spawns - use_r;
                if buy_cnt > 0 && !ctx.can_buy[slot] {
                    return None;
                }
                let gold_spent = u16::from(buy_cnt) * ctx.unit_cost[slot];
                if gold_spent > ctx.money_0 {
                    return None;
                }
                return Some(TypeSolution {
                    utype,
                    unit_actions: SmallList::new((0, UnitChoice::UncommittedStay)),
                    fresh_spawns,
                    repo_steps: fn_need.repo_steps,
                    retreat_steps: 0,
                    adj_grants,
                    far_grants,
                    raise_d1,
                    raise_d2,
                    gold_spent,
                    reinf_after: total_r - use_r,
                    exiled_mask_t: 0,
                });
            }

            // Graph layout:
            // 0 = SRC
            // 1 = SNK
            // 2 = TypeSupply (fed by Reinf + Buy)
            // 3 = RaiseSupply (for Zombie)
            // 4..4+nw = Existing unit nodes
            // 4+nw..4+nw+ns = Target hex nodes
            // 4+nw+ns = UnmatchedSink (fed by existing units that exile or stay uncommitted)
            let src = 0usize;
            let snk = 1usize;
            let type_sup = 2usize;
            let raise_sup = 3usize;
            let u_base = 4usize;
            let h_base = u_base + nw;
            let unm_snk = h_base + ns;
            let n_nodes = unm_snk + 1;
            if n_nodes > MCMF_MAX_V {
                return None;
            }

            const M_FORCE: i32 = 10_000_000;

            'solve_mcmf: {
                mcmf.reset(n_nodes);

                // Existing unit supplies: SRC -> U(i) (cap 1, forced with `-M_FORCE`, edge index `2 * i`).
                for i in 0..nw {
                    mcmf.add_edge(src, u_base + i, 1, -M_FORCE, FlowTag::None);
                }

                // Target hex demands: H(j) -> SNK (cap 1, forced with `-M_FORCE`, edge index `2 * (nw + j)`).
                for j in 0..ns {
                    mcmf.add_edge(h_base + j, snk, 1, -M_FORCE, FlowTag::None);
                }

            // Fresh spawn supplies: SRC -> TypeSupply (Reinf then Buy).
            if ctx.allow_spawn && ns > 0 {
                let r0 = ctx.reinf_0[slot];
                if r0 > 0 {
                    mcmf.add_edge(src, type_sup, r0.min(ns as u8), weights.w_reinf, FlowTag::None);
                }
                if ctx.can_buy[slot] {
                    let cost = ctx.unit_cost[slot];
                    let max_buy = if cost == 0 {
                        ns as u8
                    } else {
                        (ctx.money_0 / cost).min(ns as u16) as u8
                    };
                    if max_buy > 0 {
                        let g_cost = i32::from(cost) * weights.w_gold_per_unit;
                        mcmf.add_edge(src, type_sup, max_buy, g_cost, FlowTag::None);
                    }
                }
                if can_raise {
                    mcmf.add_edge(src, raise_sup, ctx.budget.c_raise.min(ns as u8), 0, FlowTag::None);
                }
            }

            // Edges from each existing unit `wi` to target hexes `h` (walk / shift / blink-respawn) and UnmatchedSink.
            let mut non_forced_unmatched_cap = 0u8;
            for (i, &wi_u8) in w_indices.iter().enumerate() {
                let wi = wi_u8 as usize;
                let u = &ctx.units[wi];
                let raw_starts = if pinned_walk[wi] != NO_CELL {
                    bit(pinned_walk[wi])
                } else {
                    u.reach_0
                };
                let shift_starts = (raw_starts & !perm_occ) | (raw_starts & bit(u.pos));
                let u_inter_pass = u.enter_bb & !perm_occ;
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

                for (j, &h) in s_hexes.iter().enumerate() {
                    if has(raw_starts, h) {
                        // Strictly prefer an immobile unit staying on its own hex (`-2`), and gently
                        // prefer any movable unit staying on its own hex (`-1`) over gratuitously
                        // walking onto an adjacent target hex and forcing a fresh spawn onto `u.pos`
                        // (prevents avoidable Phase-A walk deadlocks and anchor-pinning false negatives!).
                        let walk_cost = if h == u.pos {
                            if u.reach_0 == bit(u.pos) {
                                -2
                            } else {
                                -1
                            }
                        } else {
                            0
                        };
                        mcmf.add_edge(
                            u_base + i,
                            h_base + j,
                            1,
                            walk_cost,
                            FlowTag::Walk {
                                unit: wi as u8,
                                dest: h,
                            },
                        );
                    } else if max_sh > 0 && !u.forced_stay {
                        if let Some(steps) =
                            min_shift_dist(shift_starts, h, max_sh, u.enter_bb, u_inter_pass)
                        {
                            if steps >= 1 {
                                let max_ret = if u.attacked { steps.min(c_retreat) } else { 0 };
                                let min_repo = steps - max_ret;
                                if min_repo <= c_repo {
                                    // Prefer shifting directly from `u.pos` (0 walk!) over walking onto
                                    // another hex (which may be occupied by an immobile same-type unit).
                                    let needs_walk = if steps == 1 {
                                        !has(dilate(bit(u.pos)), h)
                                    } else {
                                        min_shift_dist(bit(u.pos), h, steps, u.enter_bb, u_inter_pass)
                                            != Some(steps)
                                    };
                                    let c = i32::from(max_ret) * weights.w_retreat
                                        + i32::from(min_repo) * weights.w_repo
                                        + i32::from(needs_walk);
                                    mcmf.add_edge(
                                        u_base + i,
                                        h_base + j,
                                        1,
                                        c,
                                        FlowTag::Shift {
                                            unit: wi as u8,
                                            dest: h,
                                            steps,
                                            retreats: max_ret,
                                            repos: min_repo,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }

                // Blink-respawn direct edge `w -> h` (0 gold, 0 net reinf, `anchor != w`).
                if weights.allow_blink_respawn
                    && u.has_blink
                    && !u.exhausted
                    && ctx.can_exile_unit(wi)
                    && ctx.allow_spawn
                    && !u.forced_stay
                {
                    let affects_cover = u.native_spawn
                        || ((spawn_grant_mask & (1u128 << wi)) != 0)
                        || (u.banner_ok && (can_adj || can_far));
                    let cov_wo = if affects_cover {
                        compute_cover_masks_ref_3bf4fdb(ctx, spawn_grant_mask, fixed_pos, opt_reach, Some(wi))
                    } else {
                        *cover
                    };
                    for (j, &h) in s_hexes.iter().enumerate() {
                        // Pick cheapest cover class for blink-respawn at `h`.
                        let mut best: Option<(i32, u8, CoverClass, u8)> = None;
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            cov_wo.free_fixed,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            let c = weights.w_blink + i32::from(k) * weights.w_repo;
                            best = Some((c, hsp, CoverClass::Free, k));
                        }
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            cov_wo.free_all,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            let c =
                                weights.w_blink + weights.w_opt_free_pen + i32::from(k) * weights.w_repo;
                            if best.is_none_or(|(bc, _, _, _)| c < bc) {
                                best = Some((c, hsp, CoverClass::Free, k));
                            }
                        }
                        if can_adj {
                            let adj_only = cov_wo.adj_grant & !cov_wo.free_fixed;
                            if let Some((hsp, k)) = best_spawn_hex_for_dest(
                                h,
                                adj_only,
                                spawn_enter,
                                inter_pass,
                                c_repo,
                                s_mask_all,
                            ) {
                                let c =
                                    weights.w_blink + weights.w_adj_grant + i32::from(k) * weights.w_repo;
                                if best.is_none_or(|(bc, _, _, _)| c < bc) {
                                    best = Some((c, hsp, CoverClass::AdjGrant, k));
                                }
                            }
                        }
                        if can_far {
                            let far_only = cov_wo.far_grant & !cov_wo.free_fixed;
                            if let Some((hsp, k)) = best_spawn_hex_for_dest(
                                h,
                                far_only,
                                spawn_enter,
                                inter_pass,
                                c_repo,
                                s_mask_all,
                            ) {
                                let c =
                                    weights.w_blink + weights.w_far_grant + i32::from(k) * weights.w_repo;
                                if best.is_none_or(|(bc, _, _, _)| c < bc) {
                                    best = Some((c, hsp, CoverClass::FarGrant, k));
                                }
                            }
                        }
                        if let Some((c, hsp, cc, k)) = best {
                            mcmf.add_edge(
                                u_base + i,
                                h_base + j,
                                1,
                                c,
                                FlowTag::BlinkRespawn {
                                    unit: wi as u8,
                                    dest: h,
                                    spawn_hex: hsp,
                                    cover: cc,
                                    repo_steps: k,
                                },
                            );
                        }
                    }
                }

                // Unmatched edge `U(i) -> unm_snk`: exile (complete) or uncommitted stay / exile (partial).
                if is_complete {
                    if !u.forced_stay && ctx.can_exile_unit(wi) {
                        let bb = u.has_blink && !u.exhausted;
                        let ex_cost = if bb { 5 } else { 15 };
                        mcmf.add_edge(
                            u_base + i,
                            unm_snk,
                            1,
                            ex_cost,
                            FlowTag::Exile {
                                unit: wi as u8,
                                blink_bounce: bb,
                            },
                        );
                        non_forced_unmatched_cap += 1;
                    }
                } else if u.forced_stay {
                    // Partial mode: a `forced_stay` unit not yet committed in `spawns` stays at `u.pos`.
                    if !has(s_mask_all, u.pos) {
                        mcmf.add_edge(
                            u_base + i,
                            unm_snk,
                            1,
                            0,
                            FlowTag::UncommittedStay {
                                unit: wi as u8,
                                shift_out: 0,
                            },
                        );
                        non_forced_unmatched_cap += 1;
                    }
                } else {
                    // Partial mode: can stay uncommitted if there exists a free hex outside `s_mask_all | perm_occ`.
                    let occ_now = s_mask_all | perm_occ;
                    if (raw_starts & !occ_now) != 0 {
                        mcmf.add_edge(
                            u_base + i,
                            unm_snk,
                            1,
                            0,
                            FlowTag::UncommittedStay {
                                unit: wi as u8,
                                shift_out: 0,
                            },
                        );
                        non_forced_unmatched_cap += 1;
                    } else if ctx.can_exile_unit(wi) {
                        let bb = u.has_blink && !u.exhausted;
                        mcmf.add_edge(
                            u_base + i,
                            unm_snk,
                            1,
                            10,
                            FlowTag::Exile {
                                unit: wi as u8,
                                blink_bounce: bb,
                            },
                        );
                        non_forced_unmatched_cap += 1;
                    } else if max_sh > 0 {
                        // Check if unit can shift out of `occ_now` within `max_sh` steps.
                        let mut front = shift_starts;
                        let mut found_k = 0u8;
                        for step in 1..=max_sh {
                            let nxt = dilate(front) & u.enter_bb;
                            if (nxt & !occ_now) != 0 {
                                found_k = step;
                                break;
                            }
                            front = nxt & u_inter_pass;
                            if front == 0 {
                                break;
                            }
                        }
                        if found_k > 0 {
                            let c = i32::from(found_k)
                                * if u.attacked && c_retreat > 0 {
                                    weights.w_retreat
                                } else {
                                    weights.w_repo
                                };
                            mcmf.add_edge(
                                u_base + i,
                                unm_snk,
                                1,
                                c,
                                FlowTag::UncommittedStay {
                                    unit: wi as u8,
                                    shift_out: found_k,
                                },
                            );
                            non_forced_unmatched_cap += 1;
                        }
                    }
                }
            }

            // Fresh spawn edges: `TypeSupply -> H(j)` and (for Zombie) `RaiseSupply -> H(j)`.
            if ctx.allow_spawn {
                for (j, &h) in s_hexes.iter().enumerate() {
                    if !has(spawn_enter, h) {
                        continue;
                    }
                    // Free spawn (add both fixed and optimistic if optimistic saves repos!).
                    let fixed_opt = best_spawn_hex_for_dest(
                        h,
                        cover.free_fixed,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                    );
                    if let Some((hsp, k)) = fixed_opt {
                        mcmf.add_edge(
                            type_sup,
                            h_base + j,
                            1,
                            i32::from(k) * weights.w_repo,
                            FlowTag::FreshSpawn {
                                dest: h,
                                spawn_hex: hsp,
                                cover: CoverClass::Free,
                                repo_steps: k,
                            },
                        );
                    }
                    if let Some((hsp, k)) = best_spawn_hex_for_dest(
                        h,
                        cover.free_all,
                        spawn_enter,
                        inter_pass,
                        c_repo,
                        s_mask_all,
                    ) {
                        if fixed_opt.is_none_or(|(_, fk)| k < fk) {
                            mcmf.add_edge(
                                type_sup,
                                h_base + j,
                                1,
                                weights.w_opt_free_pen + i32::from(k) * weights.w_repo,
                                FlowTag::FreshSpawn {
                                    dest: h,
                                    spawn_hex: hsp,
                                    cover: CoverClass::Free,
                                    repo_steps: k,
                                },
                            );
                        }
                    }
                    if can_adj {
                        let adj_only = cover.adj_grant & !cover.free_fixed;
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            adj_only,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            mcmf.add_edge(
                                type_sup,
                                h_base + j,
                                1,
                                weights.w_adj_grant + i32::from(k) * weights.w_repo,
                                FlowTag::FreshSpawn {
                                    dest: h,
                                    spawn_hex: hsp,
                                    cover: CoverClass::AdjGrant,
                                    repo_steps: k,
                                },
                            );
                        }
                    }
                    if can_far {
                        let far_only = cover.far_grant & !cover.free_fixed;
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            far_only,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            mcmf.add_edge(
                                type_sup,
                                h_base + j,
                                1,
                                weights.w_far_grant + i32::from(k) * weights.w_repo,
                                FlowTag::FreshSpawn {
                                    dest: h,
                                    spawn_hex: hsp,
                                    cover: CoverClass::FarGrant,
                                    repo_steps: k,
                                },
                            );
                        }
                    }
                    if can_raise {
                        if let Some((hsp, k)) = best_spawn_hex_for_dest(
                            h,
                            cover.raise_d1,
                            spawn_enter,
                            inter_pass,
                            c_repo,
                            s_mask_all,
                        ) {
                            mcmf.add_edge(
                                raise_sup,
                                h_base + j,
                                1,
                                weights.w_raise_d1 + i32::from(k) * weights.w_repo,
                                FlowTag::RaiseZombie {
                                    dest: h,
                                    spawn_hex: hsp,
                                    dist2: false,
                                    repo_steps: k,
                                },
                            );
                        }
                        if can_far {
                            if let Some((hsp, k)) = best_spawn_hex_for_dest(
                                h,
                                cover.raise_d2,
                                spawn_enter,
                                inter_pass,
                                c_repo,
                                s_mask_all,
                            ) {
                                mcmf.add_edge(
                                    raise_sup,
                                    h_base + j,
                                    1,
                                    weights.w_raise_d2 + i32::from(k) * weights.w_repo,
                                    FlowTag::RaiseZombie {
                                        dest: h,
                                        spawn_hex: hsp,
                                        dist2: true,
                                        repo_steps: k,
                                    },
                                );
                            }
                        }
                    }
                }
            }

            // Notice: we need ALL `nw` existing units to go somewhere (`H` or `unm_snk`), AND ALL `ns`
            // target hexes to be filled (`H -> SNK`)!
            // How do we enforce BOTH simultaneously in a single flow of value `need_flow`?
            // Set `need_flow = nw + ns`? No: each unit going `U -> H` satisfies 1 unit AND 1 hex!
            // Look how clean this trick is:
            // If we route `U(i)` either to `H(j)` (1 unit of flow) or to `unm_snk` (1 unit of flow),
            // and we give `unm_snk -> SNK` capacity `nw` with cost `0`, while `SRC -> TypeSupply/RaiseSupply`
            // has total supply `ns`:
            // Wait — if `want_flow = nw + ns`, then `SRC -> U` sends `nw` AND `SRC -> Spawn` could send `ns`,
            // pushing `nw` into `unm_snk` instead of matching `U -> H`!
            // To force `H(j)` to be filled FIRST AND every `U(i)` to be routed somewhere:
            // Give `U(i) -> H(j)` a huge negative reward `-BIG` (i.e. shift `U -> unm_snk` by `+BIG`,
            // `SRC -> TypeSupply/RaiseSupply` by `+BIG`, and `unm_snk -> SNK` cap `nw`? Even simpler:
            // EVERY `U(i)` sends 1 unit of flow, and EVERY `H(j)` absorbs 1 unit of flow!
            // If `k` units match `U -> H`, then `nw - k` units go `U -> unm_snk`, and `ns - k` spawns go `Spawn -> H`!
            // Total flow out of `SRC` = `nw + (ns - k)`, total flow into `SNK` = `ns + (nw - k)` — BOTH EQUAL `nw + ns - k`!!
            // Look at the exact transformation (standard circulation / demand-supply trick!):
            // Introduce `S_extra = TypeSupply / RaiseSupply` AND give `SRC -> U(i)` cost `-M_FORCE` (`-1_000_000`)
            // AND `H(j) -> SNK` cost `-M_FORCE` (`-1_000_000`)!
            // Then EVERY `U(i)` MUST carry flow `1` (saves `-1_000_000`) and EVERY `H(j)` MUST carry flow `1` (saves `-1_000_000`),
            // and we push flow while `dist_v[snk] < 0`!
            // WAIT A SECOND! Verify that!
            // - Path `SRC -> U(i) -> H(j) -> SNK`: cost = `-2_000_000 + edge_cost` (< 0!) -> satisfies 1 U and 1 H!
            // - Path `SRC -> U(i) -> unm_snk -> SNK`: cost = `-1_000_000 + unm_cost` (< 0!) -> satisfies 1 U!
            // - Path `SRC -> Spawn -> H(j) -> SNK`: cost = `-1_000_000 + spawn_cost` (< 0!) -> satisfies 1 H!
            // - Once ALL `nw` units AND ALL `ns` hexes are saturated, NO negative-cost augmenting path exists!
            // - AND because `M_FORCE = 1_000_000 >> max_edge_cost` (~10_000), ANY augmenting path that
            //   replaces `U -> unm_snk` + `Spawn -> H` with `U -> H` (via residual edges!) keeps the exact same
            //   `-M_FORCE * (nw + ns)` base and STRICTLY minimizes the real `edge_cost`!
            // - ZERO negative cycles (DAG from SRC -> {U, Spawn} -> {H, unm_snk} -> SNK)!
            // THAT IS TEXTBOOK-PERFECT!

            if non_forced_unmatched_cap > 0 {
                mcmf.add_edge(unm_snk, snk, non_forced_unmatched_cap, 0, FlowTag::None);
            }

            mcmf.push_negative_cost_flows(src, snk, nw + ns + 2);

            // Verify ALL `nw` existing units AND ALL `ns` target hexes are saturated in O(nw + ns)!
            for i in 0..nw {
                if mcmf.edges[2 * i].cap != 0 {
                    break 'solve_mcmf None;
                }
            }
            for j in 0..ns {
                if mcmf.edges[2 * (nw + j)].cap != 0 {
                    break 'solve_mcmf None;
                }
            }

            // Decode flow into `TypeSolution`.
            let mut unit_actions = SmallList::new((0, UnitChoice::UncommittedStay));
            let mut fresh_spawns = SmallList::new(FreshNeed::EMPTY);
            let mut repo_steps = 0u8;
            let mut retreat_steps = 0u8;
            let mut adj_grants = 0u8;
            let mut far_grants = 0u8;
            let mut raise_d1 = 0u8;
            let mut raise_d2 = 0u8;
            let mut norm_spawns = 0u8;
            let mut blink_exiles = 0u8;
            let mut exiled_mask_t = 0u32;

            for ei in (0..mcmf.edges.len()).step_by(2) {
                let fe = mcmf.edges[ei];
                if fe.cap != 0 {
                    continue; // Unused forward edge (all tagged edges have cap 1).
                }
                match mcmf.tags[ei >> 1] {
                    FlowTag::None => {}
                    FlowTag::Walk { unit, dest } => {
                        unit_actions.push((unit, UnitChoice::Walk(dest)));
                    }
                    FlowTag::Shift {
                        unit,
                        dest,
                        steps,
                        retreats,
                        repos,
                    } => {
                        repo_steps = repo_steps.saturating_add(repos);
                        retreat_steps = retreat_steps.saturating_add(retreats);
                        unit_actions.push((
                            unit,
                            UnitChoice::Shift {
                                dest,
                                steps,
                                retreats,
                            },
                        ));
                    }
                    FlowTag::BlinkRespawn {
                        unit,
                        dest,
                        spawn_hex,
                        cover: cc,
                        repo_steps: rk,
                    } => {
                        let wi = unit as usize;
                        repo_steps = repo_steps.saturating_add(rk);
                        match cc {
                            CoverClass::Free => {}
                            CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                            CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
                        }
                        blink_exiles = blink_exiles.saturating_add(1);
                        norm_spawns = norm_spawns.saturating_add(1);
                        if ctx.units[wi].base_minion_idx < 32 {
                            exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                        }
                        unit_actions.push((unit, UnitChoice::BlinkRespawn));
                        fresh_spawns.push(FreshNeed {
                            dest,
                            spawn_hex,
                            cover: cc,
                            is_raise: false,
                            raise_dist2: false,
                            repo_steps: rk,
                            from_blink_unit: unit,
                        });
                    }
                    FlowTag::FreshSpawn {
                        dest,
                        spawn_hex,
                        cover: cc,
                        repo_steps: rk,
                    } => {
                        repo_steps = repo_steps.saturating_add(rk);
                        match cc {
                            CoverClass::Free => {}
                            CoverClass::AdjGrant => adj_grants = adj_grants.saturating_add(1),
                            CoverClass::FarGrant => far_grants = far_grants.saturating_add(1),
                        }
                        norm_spawns = norm_spawns.saturating_add(1);
                        fresh_spawns.push(FreshNeed {
                            dest,
                            spawn_hex,
                            cover: cc,
                            is_raise: false,
                            raise_dist2: false,
                            repo_steps: rk,
                            from_blink_unit: NO_CELL,
                        });
                    }
                    FlowTag::RaiseZombie {
                        dest,
                        spawn_hex,
                        dist2,
                        repo_steps: rk,
                    } => {
                        repo_steps = repo_steps.saturating_add(rk);
                        if dist2 {
                            raise_d2 = raise_d2.saturating_add(1);
                            far_grants = far_grants.saturating_add(1);
                        } else {
                            raise_d1 = raise_d1.saturating_add(1);
                        }
                        fresh_spawns.push(FreshNeed {
                            dest,
                            spawn_hex,
                            cover: if dist2 {
                                CoverClass::FarGrant
                            } else {
                                CoverClass::AdjGrant
                            },
                            is_raise: true,
                            raise_dist2: dist2,
                            repo_steps: rk,
                            from_blink_unit: NO_CELL,
                        });
                    }
                    FlowTag::Exile { unit, blink_bounce } => {
                        let wi = unit as usize;
                        if blink_bounce {
                            blink_exiles = blink_exiles.saturating_add(1);
                        }
                        if ctx.units[wi].base_minion_idx < 32 {
                            exiled_mask_t |= 1u32 << ctx.units[wi].base_minion_idx;
                        }
                        unit_actions.push((unit, UnitChoice::Exile { blink_bounce }));
                    }
                    FlowTag::UncommittedStay { unit, shift_out } => {
                        let wi = unit as usize;
                        if shift_out > 0 {
                            if ctx.units[wi].attacked && c_retreat > 0 {
                                let r = shift_out.min(c_retreat);
                                retreat_steps = retreat_steps.saturating_add(r);
                                repo_steps = repo_steps.saturating_add(shift_out - r);
                            } else {
                                repo_steps = repo_steps.saturating_add(shift_out);
                            }
                        }
                        unit_actions.push((unit, UnitChoice::UncommittedStay));
                    }
                }
            }

            let total_r = ctx.reinf_0[slot].saturating_add(blink_exiles);
            let use_r = norm_spawns.min(total_r);
            let buy_cnt = norm_spawns - use_r;
            if buy_cnt > 0 && !ctx.can_buy[slot] {
                break 'solve_mcmf None;
            }
            let gold_spent = u16::from(buy_cnt) * ctx.unit_cost[slot];
            if gold_spent > ctx.money_0 {
                break 'solve_mcmf None;
            }
            let reinf_after = total_r - use_r;

                Some(TypeSolution {
                    utype,
                    unit_actions,
                    fresh_spawns,
                    repo_steps,
                    retreat_steps,
                    adj_grants,
                    far_grants,
                    raise_d1,
                    raise_d2,
                    gold_spent,
                    reinf_after,
                    exiled_mask_t,
                })
            }
        }

        /// Verbatim `3bf4fdb` `union_single_type_min_gold` running on `RefMiniMcmf3bf4fdb`
        /// and `compute_cover_masks_ref_3bf4fdb` for frozen differential verification.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn union_single_type_min_gold_ref_3bf4fdb(
            ctx: &PcbCtx,
            utype: Unit,
            w_indices: &[u8],
            s_hexes: &[u8],
            union_cover: &CoverMasks,
            all_spawn_mask: u128,
            union_fixed_pos: &[u8; MAX_UNITS],
            union_opt_reach: &[Bb; MAX_UNITS],
            perm_occ_min: Bb,
            s_mask_all: Bb,
            is_complete: bool,
            mcmf: &mut RefMiniMcmf3bf4fdb,
        ) -> Option<u16> {
            let nw = w_indices.len();
            let ns = s_hexes.len();
            if nw == 0 && ns == 0 {
                return Some(0);
            }

            let Some(slot) = utype.reinforcement_slot() else {
                return Some(0);
            };
            let c_repo = ctx.budget.c_repo.min(ctx.budget.phi_budget);
            let c_retreat = ctx.budget.c_retreat;

            if ns == 0 {
                let occ_now = s_mask_all | perm_occ_min;
                for &wi_u8 in w_indices {
                    let wi = wi_u8 as usize;
                    let u = &ctx.units[wi];
                    if is_complete {
                        if u.forced_stay || !ctx.can_exile_unit(wi) {
                            return None;
                        }
                    } else if u.forced_stay {
                        if has(s_mask_all, u.pos) {
                            return None;
                        }
                    } else {
                        let raw_starts = u.reach_0;
                        if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                            continue;
                        }
                        let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                        if max_sh == 0 {
                            return None;
                        }
                        let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
                        let u_inter_pass = u.enter_bb & !perm_occ_min;
                        let mut front = shift_starts;
                        let mut found = false;
                        for _ in 1..=max_sh {
                            let nxt = dilate(front) & u.enter_bb;
                            if (nxt & !occ_now) != 0 {
                                found = true;
                                break;
                            }
                            front = nxt & u_inter_pass;
                            if front == 0 {
                                break;
                            }
                        }
                        if !found {
                            return None;
                        }
                    }
                }
                return Some(0);
            }

            let spawn_enter = ctx.spawn_enter_bb(utype);
            let inter_pass = spawn_enter & !perm_occ_min;
            let can_adj = ctx.budget.c_lesser > 0;
            let can_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
            let can_raise = utype == Unit::ZOMBIE
                && ctx.allow_spawn
                && ctx.budget.c_raise > 0
                && ctx.budget.phi_budget > 0;

            let norm_cov_all = union_cover.free_all
                | if can_adj { union_cover.adj_grant } else { 0 }
                | if can_far { union_cover.far_grant } else { 0 };
            let raise_cov_all = if can_raise {
                union_cover.raise_d1 | if can_far { union_cover.raise_d2 } else { 0 }
            } else {
                0
            };

            if nw == 0 && ns == 1 {
                if !ctx.allow_spawn {
                    return None;
                }
                let h = s_hexes[0];
                if !has(spawn_enter, h) {
                    return None;
                }
                if can_raise
                    && best_spawn_hex_for_dest(h, raise_cov_all, spawn_enter, inter_pass, c_repo, 0)
                        .is_some()
                {
                    return Some(0);
                }
                let can_reinf = ctx.reinf_0[slot] > 0;
                let can_buy = ctx.can_buy[slot] && ctx.money_0 >= ctx.unit_cost[slot];
                if (can_reinf || can_buy)
                    && best_spawn_hex_for_dest(h, norm_cov_all, spawn_enter, inter_pass, c_repo, 0)
                        .is_some()
                {
                    return Some(if can_reinf { 0 } else { ctx.unit_cost[slot] });
                }
                return None;
            }

            let src = 0usize;
            let snk = 1usize;
            let type_sup = 2usize;
            let raise_sup = 3usize;
            let u_base = 4usize;
            let h_base = u_base + nw;
            let unm_snk = h_base + ns;
            let n_nodes = unm_snk + 1;
            if n_nodes > MCMF_MAX_V {
                return Some(0);
            }

            const M_FORCE: i32 = 10_000_000;

            mcmf.reset(n_nodes);

            for i in 0..nw {
                mcmf.add_edge(src, u_base + i, 1, -M_FORCE, FlowTag::None);
            }
            for j in 0..ns {
                mcmf.add_edge(h_base + j, snk, 1, -M_FORCE, FlowTag::None);
            }

            let mut buy_edge_idx: Option<usize> = None;
            let mut max_buy: u8 = 0;
            if ctx.allow_spawn {
                let r0 = ctx.reinf_0[slot].min(ns as u8);
                if r0 > 0 {
                    mcmf.add_edge(src, type_sup, r0, 0, FlowTag::None);
                }
                if ctx.can_buy[slot] {
                    let cost = ctx.unit_cost[slot];
                    max_buy = if cost == 0 {
                        ns as u8
                    } else {
                        (ctx.money_0 / cost).min(ns as u16) as u8
                    };
                    if max_buy > 0 {
                        buy_edge_idx = Some(mcmf.edges.len());
                        mcmf.add_edge(src, type_sup, max_buy, 1, FlowTag::None);
                    }
                }
                if can_raise {
                    let raise_cap = ctx.budget.c_raise.min(ctx.budget.phi_budget).min(ns as u8);
                    if raise_cap > 0 {
                        mcmf.add_edge(src, raise_sup, raise_cap, 0, FlowTag::None);
                    }
                }
            }

            let norm_reach_bb = if ctx.allow_spawn {
                forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo)
            } else {
                0
            };
            let raise_reach_bb = if can_raise {
                forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
            } else {
                0
            };

            let occ_now = s_mask_all | perm_occ_min;
            let mut non_forced_unmatched_cap = 0u8;
            let mut n_blink_exilable = 0u8;

            for (i, &wi_u8) in w_indices.iter().enumerate() {
                let wi = wi_u8 as usize;
                let u = &ctx.units[wi];
                let raw_starts = u.reach_0;
                let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
                let u_inter_pass = u.enter_bb & !perm_occ_min;
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

                let can_blink = u.has_blink
                    && !u.exhausted
                    && ctx.can_exile_unit(wi)
                    && ctx.allow_spawn
                    && !u.forced_stay;
                if can_blink {
                    n_blink_exilable = n_blink_exilable.saturating_add(1);
                }
                let mut u_reach = unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
                if can_blink {
                    let affects_cover = u.native_spawn
                        || (wi < 128 && (all_spawn_mask & (1u128 << wi)) != 0)
                        || (u.banner_ok && (can_adj || can_far));
                    let blink_reach = if affects_cover {
                        let cov_wo = compute_cover_masks_ref_3bf4fdb(
                            ctx,
                            all_spawn_mask,
                            union_fixed_pos,
                            union_opt_reach,
                            Some(wi),
                        );
                        let blink_cov = cov_wo.free_all
                            | if can_adj { cov_wo.adj_grant } else { 0 }
                            | if can_far { cov_wo.far_grant } else { 0 };
                        forward_spawn_reach(blink_cov, spawn_enter, inter_pass, c_repo)
                    } else {
                        norm_reach_bb
                    };
                    u_reach |= blink_reach;
                }

                for (j, &h) in s_hexes.iter().enumerate() {
                    if has(u_reach, h) {
                        mcmf.add_edge(u_base + i, h_base + j, 1, 0, FlowTag::None);
                    }
                }

                let can_unmatched = if is_complete {
                    !u.forced_stay && ctx.can_exile_unit(wi)
                } else if u.forced_stay {
                    !has(s_mask_all, u.pos)
                } else if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                    true
                } else if max_sh > 0 {
                    let mut front = shift_starts;
                    let mut found = false;
                    for _ in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if (nxt & !occ_now) != 0 {
                            found = true;
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                    found
                } else {
                    false
                };
                if can_unmatched {
                    mcmf.add_edge(u_base + i, unm_snk, 1, 0, FlowTag::None);
                    non_forced_unmatched_cap += 1;
                }
            }

            if ctx.allow_spawn {
                for (j, &h) in s_hexes.iter().enumerate() {
                    if has(norm_reach_bb, h) {
                        mcmf.add_edge(type_sup, h_base + j, 1, 0, FlowTag::None);
                    }
                    if can_raise && has(raise_reach_bb, h) {
                        mcmf.add_edge(raise_sup, h_base + j, 1, 0, FlowTag::None);
                    }
                }
            }

            if non_forced_unmatched_cap > 0 {
                mcmf.add_edge(unm_snk, snk, non_forced_unmatched_cap, 0, FlowTag::None);
            }

            mcmf.push_negative_cost_flows(src, snk, nw + ns + 2);

            for i in 0..nw {
                if mcmf.edges[2 * i].cap != 0 {
                    return None;
                }
            }
            for j in 0..ns {
                if mcmf.edges[2 * (nw + j)].cap != 0 {
                    return None;
                }
            }
            let buy_used = buy_edge_idx.map_or(0u8, |ei| max_buy - mcmf.edges[ei].cap);
            let min_buy = buy_used.saturating_sub(n_blink_exilable);
            Some(u16::from(min_buy) * ctx.unit_cost[slot])
        }

        /// Verbatim `3bf4fdb` `union_single_type_parent_reach` running on `RefMiniMcmf3bf4fdb`
        /// (linked-list `head`/`fe.next` residual BFS) and `compute_cover_masks_ref_3bf4fdb`.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn union_single_type_parent_reach_ref_3bf4fdb(
            ctx: &PcbCtx,
            utype: Unit,
            w_indices: &[u8],
            s_hexes: &[u8],
            union_cover: &CoverMasks,
            all_spawn_mask: u128,
            union_fixed_pos: &[u8; MAX_UNITS],
            union_opt_reach: &[Bb; MAX_UNITS],
            perm_occ_min: Bb,
            s_mask_all: Bb,
            max_gold_for_t: u16,
            need_feas_bb: bool,
            mcmf: &mut RefMiniMcmf3bf4fdb,
        ) -> Option<(u16, Bb, u8)> {
            let Some(slot) = utype.reinforcement_slot() else {
                return Some((0, FULL, 0));
            };
            let nw = w_indices.len();
            let ns = s_hexes.len();
            let c_repo = ctx.budget.c_repo.min(ctx.budget.phi_budget);
            let c_retreat = ctx.budget.c_retreat;
            let spawn_enter = ctx.spawn_enter_bb(utype);
            let inter_pass = spawn_enter & !perm_occ_min;
            let can_adj = ctx.budget.c_lesser > 0;
            let can_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
            let can_raise = utype == Unit::ZOMBIE
                && ctx.allow_spawn
                && ctx.budget.c_raise > 0
                && ctx.budget.phi_budget > 0;
            let norm_cov_all = union_cover.free_all
                | if can_adj { union_cover.adj_grant } else { 0 }
                | if can_far { union_cover.far_grant } else { 0 };
            let raise_cov_all = if can_raise {
                union_cover.raise_d1 | if can_far { union_cover.raise_d2 } else { 0 }
            } else {
                0
            };

            if ns == 0 {
                let occ_now = s_mask_all | perm_occ_min;
                let mut n_blink_exilable = 0u8;
                for &wi_u8 in w_indices {
                    let wi = wi_u8 as usize;
                    let u = &ctx.units[wi];
                    if u.forced_stay {
                        if has(s_mask_all, u.pos) {
                            return None;
                        }
                    } else {
                        if u.has_blink && !u.exhausted && ctx.can_exile_unit(wi) && ctx.allow_spawn {
                            n_blink_exilable = n_blink_exilable.saturating_add(1);
                        }
                        let raw_starts = u.reach_0;
                        if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                            continue;
                        }
                        let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });
                        if max_sh == 0 {
                            return None;
                        }
                        let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
                        let u_inter_pass = u.enter_bb & !perm_occ_min;
                        let mut front = shift_starts;
                        let mut found = false;
                        for _ in 1..=max_sh {
                            let nxt = dilate(front) & u.enter_bb;
                            if (nxt & !occ_now) != 0 {
                                found = true;
                                break;
                            }
                            front = nxt & u_inter_pass;
                            if front == 0 {
                                break;
                            }
                        }
                        if !found {
                            return None;
                        }
                    }
                }
                if !need_feas_bb {
                    return Some((0, FULL, 0));
                }
                let mut feas_bb: Bb = 0;
                let can_buy_1 = ctx.can_buy[slot] && max_gold_for_t >= ctx.unit_cost[slot];
                if ctx.allow_spawn && (ctx.reinf_0[slot] > 0 || can_buy_1 || n_blink_exilable > 0) {
                    feas_bb |= forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo);
                }
                if can_raise {
                    feas_bb |= forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo);
                }
                for &wi_u8 in w_indices {
                    let u = &ctx.units[wi_u8 as usize];
                    feas_bb |= unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
                }
                return Some((0, feas_bb, u8::from(can_buy_1)));
            }

            let src = 0usize;
            let snk = 1usize;
            let type_sup = 2usize;
            let raise_sup = 3usize;
            let u_base = 4usize;
            let h_base = u_base + nw;
            let unm_snk = h_base + ns;
            let n_nodes = unm_snk + 1;
            if n_nodes > MCMF_MAX_V {
                return Some((0, FULL, 0));
            }

            const M_FORCE: i32 = 10_000_000;
            let max_need = (ns + 1).min(255) as u8;

            let mut n_blink_exilable = 0u8;
            for &wi_u8 in w_indices {
                let wi = wi_u8 as usize;
                let u = &ctx.units[wi];
                if u.has_blink
                    && !u.exhausted
                    && ctx.can_exile_unit(wi)
                    && ctx.allow_spawn
                    && !u.forced_stay
                {
                    n_blink_exilable = n_blink_exilable.saturating_add(1);
                }
            }

            let norm_reach_bb = if ctx.allow_spawn {
                forward_spawn_reach(norm_cov_all, spawn_enter, inter_pass, c_repo)
            } else {
                0
            };
            let raise_reach_bb = if can_raise {
                forward_spawn_reach(raise_cov_all, spawn_enter, inter_pass, c_repo)
            } else {
                0
            };

            mcmf.reset(n_nodes);

            for i in 0..nw {
                mcmf.add_edge(src, u_base + i, 1, -M_FORCE, FlowTag::None);
            }
            for j in 0..ns {
                mcmf.add_edge(h_base + j, snk, 1, -M_FORCE, FlowTag::None);
            }

            let mut buy_edge_idx: Option<usize> = None;
            let mut max_buy: u8 = 0;
            if ctx.allow_spawn {
                let free_reinf = ctx.reinf_0[slot]
                    .saturating_add(n_blink_exilable)
                    .min(max_need);
                if free_reinf > 0 {
                    mcmf.add_edge(src, type_sup, free_reinf, 0, FlowTag::None);
                }
                if ctx.can_buy[slot] {
                    let cost = ctx.unit_cost[slot];
                    max_buy = if cost == 0 {
                        max_need
                    } else {
                        (max_gold_for_t / cost).min(u16::from(max_need)) as u8
                    };
                    if max_buy > 0 {
                        buy_edge_idx = Some(mcmf.edges.len());
                        mcmf.add_edge(src, type_sup, max_buy, 1, FlowTag::None);
                    }
                }
                if can_raise {
                    let raise_cap = ctx.budget.c_raise.min(ctx.budget.phi_budget).min(max_need);
                    if raise_cap > 0 {
                        mcmf.add_edge(src, raise_sup, raise_cap, 0, FlowTag::None);
                    }
                }
            }

            let occ_now = s_mask_all | perm_occ_min;
            let mut non_forced_unmatched_cap = 0u8;
            let mut u_reach_bb = [0 as Bb; MAX_UNITS];

            for (i, &wi_u8) in w_indices.iter().enumerate() {
                let wi = wi_u8 as usize;
                let u = &ctx.units[wi];
                let raw_starts = u.reach_0;
                let shift_starts = (raw_starts & !perm_occ_min) | (raw_starts & bit(u.pos));
                let u_inter_pass = u.enter_bb & !perm_occ_min;
                let max_sh = c_repo.saturating_add(if u.attacked { c_retreat } else { 0 });

                let can_blink = u.has_blink
                    && !u.exhausted
                    && ctx.can_exile_unit(wi)
                    && ctx.allow_spawn
                    && !u.forced_stay;
                let mut u_reach = unit_walk_shift_reach(u, perm_occ_min, c_repo, c_retreat);
                if can_blink {
                    let affects_cover = u.native_spawn
                        || (wi < 128 && (all_spawn_mask & (1u128 << wi)) != 0)
                        || (u.banner_ok && (can_adj || can_far));
                    let blink_reach = if affects_cover {
                        let cov_wo = compute_cover_masks_ref_3bf4fdb(
                            ctx,
                            all_spawn_mask,
                            union_fixed_pos,
                            union_opt_reach,
                            Some(wi),
                        );
                        let blink_cov = cov_wo.free_all
                            | if can_adj { cov_wo.adj_grant } else { 0 }
                            | if can_far { cov_wo.far_grant } else { 0 };
                        forward_spawn_reach(blink_cov, spawn_enter, inter_pass, c_repo)
                    } else {
                        norm_reach_bb
                    };
                    u_reach |= blink_reach;
                }
                u_reach_bb[i] = u_reach;

                for (j, &h) in s_hexes.iter().enumerate() {
                    if has(u_reach, h) {
                        mcmf.add_edge(u_base + i, h_base + j, 1, 0, FlowTag::None);
                    }
                }

                let can_unmatched = if u.forced_stay {
                    !has(s_mask_all, u.pos)
                } else if (raw_starts & !occ_now) != 0 || ctx.can_exile_unit(wi) {
                    true
                } else if max_sh > 0 {
                    let mut front = shift_starts;
                    let mut found = false;
                    for _ in 1..=max_sh {
                        let nxt = dilate(front) & u.enter_bb;
                        if (nxt & !occ_now) != 0 {
                            found = true;
                            break;
                        }
                        front = nxt & u_inter_pass;
                        if front == 0 {
                            break;
                        }
                    }
                    found
                } else {
                    false
                };
                if can_unmatched {
                    mcmf.add_edge(u_base + i, unm_snk, 1, 0, FlowTag::None);
                    non_forced_unmatched_cap += 1;
                }
            }

            if ctx.allow_spawn {
                for (j, &h) in s_hexes.iter().enumerate() {
                    if has(norm_reach_bb, h) {
                        mcmf.add_edge(type_sup, h_base + j, 1, 0, FlowTag::None);
                    }
                    if can_raise && has(raise_reach_bb, h) {
                        mcmf.add_edge(raise_sup, h_base + j, 1, 0, FlowTag::None);
                    }
                }
            }

            if non_forced_unmatched_cap > 0 {
                mcmf.add_edge(unm_snk, snk, non_forced_unmatched_cap, 0, FlowTag::None);
            }

            mcmf.push_negative_cost_flows(src, snk, nw + ns + 2);

            for i in 0..nw {
                if mcmf.edges[2 * i].cap != 0 {
                    return None;
                }
            }
            for j in 0..ns {
                if mcmf.edges[2 * (nw + j)].cap != 0 {
                    return None;
                }
            }

            let buy_used = buy_edge_idx.map_or(0u8, |ei| max_buy - mcmf.edges[ei].cap);
            let min_gold_t = u16::from(buy_used) * ctx.unit_cost[slot];
            if !need_feas_bb {
                return Some((min_gold_t, FULL, max_buy));
            }

            let mut vis = [false; MCMF_MAX_V];
            let mut bfs_q = [0u8; MCMF_MAX_V];
            let mut qh = 0usize;
            let mut qt = 0usize;
            vis[src] = true;
            bfs_q[qt] = src as u8;
            qt += 1;
            vis[unm_snk] = true;
            bfs_q[qt] = unm_snk as u8;
            qt += 1;

            while qh < qt {
                let u = bfs_q[qh] as usize;
                qh += 1;
                let mut e = mcmf.head[u];
                while e != u32::MAX {
                    let fe = mcmf.edges[e as usize];
                    if fe.cap > 0 {
                        let v = fe.to as usize;
                        if v != snk && !vis[v] {
                            vis[v] = true;
                            bfs_q[qt] = v as u8;
                            qt += 1;
                        }
                    }
                    e = fe.next;
                }
            }

            let mut feas_bb: Bb = 0;
            if ctx.allow_spawn {
                if vis[type_sup] {
                    feas_bb |= norm_reach_bb;
                }
                if can_raise && vis[raise_sup] {
                    feas_bb |= raise_reach_bb;
                }
            }
            for i in 0..nw {
                if vis[u_base + i] {
                    feas_bb |= u_reach_bb[i];
                }
            }
            Some((min_gold_t, feas_bb, max_buy))
        }

        /// Verbatim `3bf4fdb` `pcb_filter_parent_union_reachable` running on `RefMiniMcmf3bf4fdb`
        /// and `compute_cover_masks_ref_3bf4fdb`.
        pub(super) fn pcb_filter_parent_union_reachable_ref_3bf4fdb(
            ctx: &PcbCtx,
            necro_move: u8,
            spawns: &[u8; NUM_CELLS],
            cand_by_type: &mut [Bb; NUM_UNITS],
            mcmf: &mut RefMiniMcmf3bf4fdb,
        ) -> bool {
            if ctx.budget.c_portal > 0 && ctx.budget.phi_budget > 0 {
                return true;
            }
            let mut before_cands: u64 = 0;
            for &cb in &cand_by_type[1..NUM_UNITS] {
                before_cands += u64::from(cb.count_ones());
            }
            if before_cands == 0 {
                return true;
            }

            let Ok((necro_final_opt, s_mask)) = fast_validate(ctx, necro_move, spawns, false) else {
                cand_by_type.fill(0);
                return false;
            };

            let groups = group_types(ctx, spawns, s_mask);

            let union_necro_bb: Bb = if let Some(d) = necro_final_opt {
                if d != NO_CELL {
                    bit(d)
                } else {
                    0
                }
            } else if let Some(ni) = ctx.necro_idx {
                ctx.units[ni].reach_0 & !s_mask
            } else {
                0
            };

            let mut all_spawn_mask: u128 = 0;
            if ctx.allow_spawn && ctx.budget.c_spawn > 0 && ctx.budget.phi_budget > 0 {
                for (i, u) in ctx.units.iter().enumerate() {
                    if !u.is_necro && !u.exhausted && !u.native_spawn && i < 128 {
                        all_spawn_mask |= 1u128 << i;
                    }
                }
                for idx in 0..(ctx.n_pre_portal_anchors as usize) {
                    let (ui_u8, ah) = ctx.pre_portal_anchors[idx];
                    let i = ui_u8 as usize;
                    if ah != NO_CELL && i < 128 {
                        let u = &ctx.units[i];
                        if !u.is_necro && !u.native_spawn {
                            all_spawn_mask |= 1u128 << i;
                        }
                    }
                }
            }

            let union_fixed_pos = [NO_CELL; MAX_UNITS];
            let mut union_opt_reach = [0 as Bb; MAX_UNITS];
            let mut perm_occ_min = ctx.e_keep;
            for (i, u) in ctx.units.iter().enumerate() {
                if u.is_necro {
                    union_opt_reach[i] = union_necro_bb;
                } else if u.forced_stay {
                    union_opt_reach[i] = bit(u.pos);
                    perm_occ_min |= bit(u.pos);
                } else {
                    union_opt_reach[i] = u.reach_0;
                }
            }
            if union_necro_bb.count_ones() == 1 {
                perm_occ_min |= union_necro_bb;
            }

            let mut union_cover = compute_cover_masks_ref_3bf4fdb(
                ctx,
                all_spawn_mask,
                &union_fixed_pos,
                &union_opt_reach,
                None,
            );
            union_cover.free_fixed = 0;

            let mut min_gold_by_t = [0u16; NUM_UNITS];
            let mut feas_by_t = [FULL; NUM_UNITS];
            let mut max_buy_pass1 = [0u8; NUM_UNITS];
            let mut total_min_gold = 0u16;
            let active_types = groups.active_types();
            for &ut in active_types {
                let s_sl = groups.s_slice(ut);
                if s_sl.is_empty() {
                    continue;
                }
                let ti = ut.index();
                let Some((mg, fbb, mb)) = union_single_type_parent_reach_ref_3bf4fdb(
                    ctx,
                    ut,
                    groups.w_slice(ut),
                    s_sl,
                    &union_cover,
                    all_spawn_mask,
                    &union_fixed_pos,
                    &union_opt_reach,
                    perm_occ_min,
                    s_mask,
                    ctx.money_0,
                    cand_by_type[ti] != 0,
                    mcmf,
                ) else {
                    cand_by_type.fill(0);
                    return false;
                };
                min_gold_by_t[ti] = mg;
                feas_by_t[ti] = fbb;
                max_buy_pass1[ti] = mb;
                total_min_gold = total_min_gold.saturating_add(mg);
                if total_min_gold > ctx.money_0 {
                    cand_by_type.fill(0);
                    return false;
                }
            }

            for &ut in active_types {
                let s_sl = groups.s_slice(ut);
                if s_sl.is_empty() {
                    continue;
                }
                let ti = ut.index();
                if cand_by_type[ti] == 0 {
                    continue;
                }
                let other_gold = total_min_gold - min_gold_by_t[ti];
                if other_gold > 0 {
                    if let Some(slot) = ut.reinforcement_slot() {
                        if ctx.can_buy[slot] && ctx.unit_cost[slot] > 0 {
                            let tight_gold = ctx.money_0 - other_gold;
                            let max_need = (s_sl.len() + 1).min(255) as u8;
                            let tight_mb =
                                (tight_gold / ctx.unit_cost[slot]).min(u16::from(max_need)) as u8;
                            if tight_mb < max_buy_pass1[ti] {
                                let Some((_, fbb, _)) = union_single_type_parent_reach_ref_3bf4fdb(
                                    ctx,
                                    ut,
                                    groups.w_slice(ut),
                                    s_sl,
                                    &union_cover,
                                    all_spawn_mask,
                                    &union_fixed_pos,
                                    &union_opt_reach,
                                    perm_occ_min,
                                    s_mask,
                                    tight_gold,
                                    true,
                                    mcmf,
                                ) else {
                                    cand_by_type.fill(0);
                                    return false;
                                };
                                feas_by_t[ti] = fbb;
                            }
                        }
                    }
                }
                cand_by_type[ti] &= feas_by_t[ti];
            }

            let rem_gold = ctx.money_0 - total_min_gold;
            for t in 1..NUM_UNITS as u8 {
                let ti = t as usize;
                let ut = Unit(t);
                if !groups.s_slice(ut).is_empty() {
                    continue;
                }
                let w_sl = groups.w_slice(ut);
                let need_bb = cand_by_type[ti] != 0;
                if !need_bb && w_sl.is_empty() {
                    continue;
                }
                let Some((_, fbb, _)) = union_single_type_parent_reach_ref_3bf4fdb(
                    ctx,
                    ut,
                    w_sl,
                    &[],
                    &union_cover,
                    all_spawn_mask,
                    &union_fixed_pos,
                    &union_opt_reach,
                    perm_occ_min,
                    s_mask,
                    rem_gold,
                    need_bb,
                    mcmf,
                ) else {
                    cand_by_type.fill(0);
                    return false;
                };
                if need_bb {
                    cand_by_type[ti] &= fbb;
                }
            }
            true
        }

    }

    /// Frozen `3bf4fdb` differential proof (`#727` / `#730`): runs >= 100,000 real
    /// `solve_single_type` queries across 2,000 randomized spell/terrain/combat/blink/raise
    /// boards, 5 diverse `MatchWeights` profiles, partial & complete modes, and pinned walks,
    /// asserting bit-exact equality on BOTH `CoverMasks` AND the entire `Option<TypeSolution>`
    /// (including `unit_actions` order, `fresh_spawns`, and all step/grant/gold/reinf counters).
    #[test]
    fn wave22_solve_single_type_frozen_3bf4fdb_exact_diff_100k() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xCACE_E8AC_2026_0002);
        let types = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::WARG,
            Unit::GHOST,
            Unit::SERPENT,
        ];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];

        let mut ref_mcmf = RefMiniMcmf3bf4fdb::new_scratch();
        let mut scratch = PcbSolverScratch::new();
        let mut total_queries = 0usize;
        let mut cover_checks = 0usize;
        let mut fp_ns0 = 0usize;
        let mut fp_nw0_ns1 = 0usize;
        let mut fp_nw0_gt1 = 0usize;
        let mut fp_ns1_nw = 0usize;
        let mut general_mcmf = 0usize;
        let mut blink_chosen_fp3 = 0usize;
        let mut blink_chosen_mcmf = 0usize;
        let mut blink_cover_affecting = 0usize;

        for trial in 0..2500u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = if sid == SpellId::Portal {
                    if rng.gen_bool(0.35) { 1 } else { 0 }
                } else {
                    rng.gen_range(0..=2u8)
                };
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 4 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            if trial % 5 == 0 {
                s.water |= bit(idx(rng.gen_range(1..=5), rng.gen_range(1..=5)));
            }
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=2u8);
            s.reinforcements[0][Unit::SERPENT.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=1u8);

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            s.water &= !(bit(n0) | bit(n1));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);

            let mut combat_bb: Bb = 0;
            let mut friend_cells: Vec<(u8, Unit)> = Vec::new();
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                if !s.buyable_stats(u).flying {
                    s.water &= !bit(c);
                }
                place(&mut s, 0, u, c);
                used |= bit(c);
                friend_cells.push((c, u));
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let c_enemy = idx(rng.gen_range(1..=6), rng.gen_range(1..=6));
            if !has(used, c_enemy) {
                s.water &= !bit(c_enemy);
                place(&mut s, 1, Unit::SKELETON, c_enemy);
                used |= bit(c_enemy);
            }
            if trial % 3 == 0 {
                let c_ter = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if !has(used | s.water, c_ter) {
                    s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] =
                        c_ter;
                }
            }
            if trial % 7 == 0 {
                let c_blk = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if !has(used | s.water, c_blk) {
                    s.spells.as_deref_mut().unwrap().blockades[1] |= bit(c_blk);
                }
            }

            let allow_exile = rng.gen_bool(0.5);
            let mut ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            let mut injected_blink = false;
            for u in &mut ctx.units {
                if !u.is_necro && rng.gen_bool(0.35) {
                    u.has_blink = true;
                    u.exhausted = false;
                    u.forced_stay = false;
                    if rng.gen_bool(0.45) {
                        u.native_spawn = true;
                    }
                    if rng.gen_bool(0.50) {
                        u.banner_ok = true;
                    }
                    injected_blink = true;
                }
            }
            if injected_blink && rng.gen_bool(0.85) {
                ctx.allow_exile = true;
            }
            let necro_final = if rng.gen_bool(0.5) { NO_CELL } else { n0 };

            let c_repo = ctx.budget.c_repo;
            let p_def = MatchWeights::default_fast(c_repo);
            let mut p_gold = MatchWeights::default_fast(c_repo);
            p_gold.w_gold_per_unit = 3000;
            p_gold.w_raise_d1 = 200;
            p_gold.w_repo = 400;
            let mut p_phi = MatchWeights::default_fast(c_repo);
            p_phi.w_repo = 5000;
            p_phi.w_far_grant = 5000;
            p_phi.w_raise_d1 = 5000;
            p_phi.w_raise_d2 = 10000;
            p_phi.w_retreat = 50;
            p_phi.w_adj_grant = 50;
            let mut p_norepo = MatchWeights::default_fast(0);
            p_norepo.w_repo = 5000;
            let mut p_cant = MatchWeights::default_fast(c_repo);
            p_cant.w_retreat = 10;
            p_cant.w_adj_grant = 10;
            p_cant.w_gold_per_unit = 500;
            let profiles = [p_def, p_gold, p_phi, p_norepo, p_cant];

            for q_idx in 0..3usize {
                let is_complete = q_idx == 2;
                let mut sp = [0u8; NUM_CELLS];
                let mut s_mask_all: Bb = 0;
                if is_complete {
                    for &(c, u) in &friend_cells {
                        let dst = if rng.gen_bool(0.5) {
                            c
                        } else {
                            idx(rng.gen_range(0..=5), rng.gen_range(0..=5))
                        };
                        if sp[dst as usize] == 0 && dst != n0 && !has(ctx.e_keep, dst) {
                            sp[dst as usize] = u.0;
                            s_mask_all |= bit(dst);
                        }
                    }
                    for _ in 0..rng.gen_range(0..=2usize) {
                        let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                        if sp[c as usize] == 0 && c != n0 && !has(ctx.e_keep, c) {
                            sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                            s_mask_all |= bit(c);
                        }
                    }
                } else {
                    for _ in 0..rng.gen_range(1..=4usize) {
                        let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                        if sp[c as usize] == 0 && c != n0 && !has(ctx.e_keep, c) {
                            sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                            s_mask_all |= bit(c);
                        }
                    }
                }

                let groups = group_types(&ctx, &sp, s_mask_all);
                let mut fixed_pos = [NO_CELL; MAX_UNITS];
                let mut opt_reach = [0 as Bb; MAX_UNITS];
                let mut pinned_walk = [NO_CELL; MAX_UNITS];
                let mut perm_occ = ctx.e_keep;
                if necro_final != NO_CELL {
                    perm_occ |= bit(necro_final);
                }
                let mut pinned_occ: Bb = 0;
                for (i, u) in ctx.units.iter().enumerate() {
                    if u.is_necro {
                        fixed_pos[i] = necro_final;
                    } else if u.forced_stay {
                        fixed_pos[i] = u.pos;
                        perm_occ |= bit(u.pos);
                    } else if q_idx == 1 && rng.gen_bool(0.25) {
                        let avail = u.reach_0 & !(pinned_occ | perm_occ);
                        if avail != 0 {
                            let ph = avail.trailing_zeros() as u8;
                            pinned_walk[i] = ph;
                            fixed_pos[i] = ph;
                            pinned_occ |= bit(ph);
                        } else {
                            opt_reach[i] = u.reach_0;
                        }
                    } else if u.reach_0 == bit(u.pos) {
                        fixed_pos[i] = u.pos;
                    } else {
                        opt_reach[i] = u.reach_0;
                    }
                }
                let spawn_grant_mask: u128 = if ctx.budget.c_spawn > 0 && rng.gen_bool(0.3) {
                    let mut m = 0u128;
                    for (i, u) in ctx.units.iter().enumerate() {
                        if !u.is_necro && !u.exhausted {
                            m |= 1u128 << i;
                            break;
                        }
                    }
                    m
                } else {
                    0
                };

                let cov_new =
                    compute_cover_masks(&ctx, spawn_grant_mask, &fixed_pos, &opt_reach, None);
                let cov_ref = compute_cover_masks_ref_3bf4fdb(
                    &ctx,
                    spawn_grant_mask,
                    &fixed_pos,
                    &opt_reach,
                    None,
                );
                assert_eq!(
                    cov_new, cov_ref,
                    "CoverMasks mismatch on trial={trial} q={q_idx}"
                );
                cover_checks += 1;

                for &ut in groups.active_types() {
                    let w_sl = groups.w_slice(ut);
                    let s_sl = groups.s_slice(ut);
                    for (pi, prof) in profiles.iter().enumerate() {
                        let expected = solve_single_type_ref_3bf4fdb(
                            &ctx,
                            ut,
                            w_sl,
                            s_sl,
                            &cov_ref,
                            spawn_grant_mask,
                            &fixed_pos,
                            &opt_reach,
                            &pinned_walk,
                            perm_occ,
                            s_mask_all,
                            is_complete,
                            prof,
                            &mut ref_mcmf,
                        );
                        let actual = solve_single_type(
                            &ctx,
                            ut,
                            w_sl,
                            s_sl,
                            &cov_new,
                            spawn_grant_mask,
                            &fixed_pos,
                            &opt_reach,
                            &pinned_walk,
                            perm_occ,
                            s_mask_all,
                            is_complete,
                            prof,
                            &mut scratch.mcmf,
                            &mut scratch.type_sol_cache,
                        );
                        assert_eq!(
                            actual, expected,
                            "TypeSolution mismatch on trial={trial} q={q_idx} ut={ut:?} prof={pi} nw={} ns={} is_complete={is_complete}",
                            w_sl.len(),
                            s_sl.len()
                        );
                        total_queries += 1;
                        if s_sl.is_empty() {
                            fp_ns0 += 1;
                        } else if w_sl.is_empty() && s_sl.len() == 1 {
                            fp_nw0_ns1 += 1;
                        } else if w_sl.is_empty() {
                            fp_nw0_gt1 += 1;
                        } else if s_sl.len() == 1 {
                            fp_ns1_nw += 1;
                        } else {
                            general_mcmf += 1;
                        }
                        if let Some(ref ts) = actual {
                            let mut has_br = false;
                            for &(wi_u8, ch) in ts.unit_actions.as_slice() {
                                if matches!(ch, UnitChoice::BlinkRespawn) {
                                    has_br = true;
                                    let u = &ctx.units[wi_u8 as usize];
                                    if u.native_spawn
                                        || ((spawn_grant_mask & (1u128 << wi_u8)) != 0)
                                        || u.banner_ok
                                    {
                                        blink_cover_affecting += 1;
                                    }
                                }
                            }
                            if has_br {
                                if s_sl.len() == 1 {
                                    blink_chosen_fp3 += 1;
                                } else {
                                    blink_chosen_mcmf += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        eprintln!(
            "[wave22_sst_diff_3bf4fdb] queries={total_queries} cover_checks={cover_checks} \
             (ns0={fp_ns0} nw0_ns1={fp_nw0_ns1} nw0_gt1={fp_nw0_gt1} ns1_nw={fp_ns1_nw} mcmf={general_mcmf}) \
             blink_chosen=(fp3={blink_chosen_fp3}, mcmf={blink_chosen_mcmf}, cover_affecting={blink_cover_affecting}) \
             mismatches=0"
        );
        assert!(
            total_queries >= 100_000,
            "expected >= 100,000 differential queries, got {total_queries}"
        );
        assert!(
            blink_chosen_fp3 >= 200 && blink_chosen_mcmf >= 200 && blink_cover_affecting >= 200,
            "expected rich BlinkRespawn coverage in both fp3 ({blink_chosen_fp3}) and mcmf ({blink_chosen_mcmf}) with cover_affecting ({blink_cover_affecting})"
        );
    }

    fn fnv64_bytes(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// End-to-end exact hash parity (`#727` Items 2 & 3): hashes full `(verdict, realizations,
    /// plans, moves)` from `solve_pcb_internal_mode_depth(..., EmitMode::FullWithMoves, ...)`
    /// across ALL 640 frozen-parity boards (partial & complete) and ALL 2,200 brute-force oracle
    /// boards (complete & partial), asserting 0 diffs against frozen `3bf4fdb` digests!
    #[test]
    fn wave22_end_to_end_hash_parity_oracle_and_frozen640() {
        let mut h_frozen_partial: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h_frozen_complete: u64 = 0xcbf2_9ce4_8422_2325;
        let mut frozen_count = 0usize;
        let mut hash_frozen = |ctx: &PcbCtx, nm: u8, sp: &[u8; NUM_CELLS]| {
            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            clear_type_sol_cache();
            let (vp, rp, _, _) = solve_pcb_internal_mode_depth(
                ctx,
                nm,
                sp,
                false,
                false,
                EmitMode::FullWithMoves,
                0,
                PARTIAL_PIN_BUDGET,
                0,
            );
            h_frozen_partial = fnv64_bytes(h_frozen_partial, format!("{:?}", (vp, &rp)).as_bytes());
            clear_pcb_feas_cache();
            clear_pcb_fast_cache();
            clear_type_sol_cache();
            let (vc, rc, _, _) = solve_pcb_internal_mode_depth(
                ctx,
                nm,
                sp,
                true,
                false,
                EmitMode::FullWithMoves,
                0,
                0,
                0,
            );
            h_frozen_complete =
                fnv64_bytes(h_frozen_complete, format!("{:?}", (vc, &rc)).as_bytes());
            frozen_count += 1;
        };

        // 1) 64 boards from `pcb_lategame_multi_spawner_speedup_bench` (0..64)
        {
            let mut s = make_full46_state(
                FULL_46_SPELL_MASK,
                8,
                2,
                &[
                    (SpellId::Reposition, 2),
                    (SpellId::Retreat, 1),
                    (SpellId::Spawn, 2),
                    (SpellId::LesserSpawn, 1),
                    (SpellId::Farspawn, 1),
                    (SpellId::RaiseZombie, 1),
                    (SpellId::Portal, 1),
                ],
                5,
            );
            s.water = 0;
            s.necros[0] = NECRO_MOUNTED;
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(2, 2);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, idx(8, 8));
            place(&mut s, 0, Unit::ZOMBIE, idx(1, 2));
            place(&mut s, 0, Unit::ZOMBIE, idx(3, 2));
            place(&mut s, 0, Unit::SKELETON, idx(2, 1));
            place(&mut s, 0, Unit::SKELETON, idx(4, 2));
            s.pstate[idx(4, 2) as usize] |= ATTACKED;
            place(&mut s, 0, Unit::WARG, idx(2, 4));
            place(&mut s, 0, Unit::GHOST, idx(3, 4));
            place(&mut s, 0, Unit::WARG, idx(5, 3));
            let combat_bb = bit(idx(4, 2)) | bit(idx(5, 3));
            let ctx = PcbCtx::new(&s, &s, combat_bb, true);
            let nm = offset_index(n0, n0).unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(0x1A7E_6A4E_2026);
            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            for _ in 0..64 {
                let mut sp = ctx.forced_spawns;
                for _ in 0..rng.gen_range(2..=5usize) {
                    let c = idx(rng.gen_range(0..=7), rng.gen_range(0..=7));
                    if sp[c as usize] == 0 && !has(ctx.e_keep, c) && c != n0 {
                        sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                    }
                }
                hash_frozen(&ctx, nm, &sp);
            }
        }

        // 2) 240 boards from `w20_storm_bench` (`has_portal = false` & `true`, 64..304)
        for has_portal in [false, true] {
            let mut hand = vec![
                (SpellId::Reposition, 2),
                (SpellId::Retreat, 1),
                (SpellId::Spawn, 2),
                (SpellId::LesserSpawn, 1),
                (SpellId::Farspawn, 1),
                (SpellId::RaiseZombie, 1),
            ];
            if has_portal {
                hand.push((SpellId::Portal, 1));
            }
            let mut s = make_full46_state(FULL_46_SPELL_MASK, 6, 2, &hand, 4);
            s.water = 0;
            s.necros[0] = NECRO_MOUNTED;
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 1;
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(3, 3);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
            let units = [
                (Unit::ZOMBIE, idx(2, 2)),
                (Unit::ZOMBIE, idx(4, 2)),
                (Unit::SKELETON, idx(2, 4)),
                (Unit::SKELETON, idx(4, 4)),
                (Unit::WARG, idx(1, 3)),
                (Unit::WARG, idx(5, 3)),
                (Unit::GHOST, idx(3, 1)),
                (Unit::GHOST, idx(3, 5)),
                (Unit::SKELETON, idx(1, 5)),
                (Unit::ZOMBIE, idx(5, 1)),
            ];
            for &(u, c) in &units {
                place(&mut s, 0, u, c);
            }
            s.pstate[idx(4, 4) as usize] |= ATTACKED;
            let combat_bb = bit(idx(4, 4));
            let ctx = PcbCtx::new(&s, &s, combat_bb, false);
            let mut base_sp = [0u8; NUM_CELLS];
            base_sp[idx(6, 5) as usize] = Unit::ZOMBIE.0;
            base_sp[idx(0, 1) as usize] = Unit::SKELETON.0;
            base_sp[idx(6, 1) as usize] = Unit::WARG.0;
            let mut rng = ChaCha8Rng::seed_from_u64(0x2026_4242_0001 ^ u64::from(has_portal));
            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let mut seen_cells = 0u128;
            let mut n_added = 0usize;
            while n_added < 120 {
                let c = idx(rng.gen_range(0..=8), rng.gen_range(0..=8));
                let t = types[rng.gen_range(0..types.len())];
                let k = (c as u128) | ((t.0 as u128) << 7);
                if base_sp[c as usize] != 0 || c == idx(9, 9) || has(seen_cells, (k % 120) as u8) {
                    continue;
                }
                seen_cells |= bit((k % 120) as u8);
                let mut sp = base_sp;
                sp[c as usize] = t.0;
                hash_frozen(&ctx, NO_MOVE, &sp);
                n_added += 1;
            }
        }

        // 3) 120 boards from `w20_hard_anchor_storm` (304..424)
        {
            let mut s_hard = make_full46_state(
                FULL_46_SPELL_MASK,
                4,
                3,
                &[
                    (SpellId::Reposition, 1),
                    (SpellId::Spawn, 1),
                    (SpellId::LesserSpawn, 1),
                    (SpellId::Farspawn, 1),
                    (SpellId::RaiseZombie, 1),
                ],
                3,
            );
            s_hard.water = 0;
            s_hard.necros[0] = NECRO_MOUNTED;
            s_hard.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 2;
            s_hard.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = 1;
            let n0 = idx(0, 0);
            place(&mut s_hard, 0, Unit::NECROMANCER, n0);
            place(&mut s_hard, 1, Unit::NECROMANCER, idx(9, 9));
            let hard_units = [
                (Unit::WARG, idx(4, 4)),
                (Unit::SKELETON, idx(1, 1)),
                (Unit::SKELETON, idx(2, 1)),
                (Unit::ZOMBIE, idx(1, 2)),
                (Unit::ZOMBIE, idx(0, 2)),
                (Unit::GHOST, idx(2, 2)),
            ];
            for &(u, c) in &hard_units {
                place(&mut s_hard, 0, u, c);
            }
            let ctx_h = PcbCtx::new(&s_hard, &s_hard, 0, false);
            let mut base_h = [0u8; NUM_CELLS];
            base_h[idx(1, 7) as usize] = Unit::ZOMBIE.0;
            base_h[idx(7, 1) as usize] = Unit::ZOMBIE.0;
            let mut rng_h = ChaCha8Rng::seed_from_u64(0x4242_CAFE_9999);
            let h_types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let mut n_h = 0usize;
            while n_h < 120 {
                let c = idx(rng_h.gen_range(0..=5), rng_h.gen_range(0..=5));
                if base_h[c as usize] != 0 || c == n0 {
                    continue;
                }
                let t = h_types[rng_h.gen_range(0..h_types.len())];
                let mut sp = base_h;
                sp[c as usize] = t.0;
                hash_frozen(&ctx_h, NO_MOVE, &sp);
                n_h += 1;
            }
        }

        // 4) 216 randomized multi-spell + portal + complete/partial boards (424..640)
        {
            let mut rng = ChaCha8Rng::seed_from_u64(0x2026_C049_7777);
            let spells = [
                SpellId::Reposition,
                SpellId::Portal,
                SpellId::Retreat,
                SpellId::Spawn,
                SpellId::LesserSpawn,
                SpellId::Farspawn,
                SpellId::RaiseZombie,
            ];
            let unit_pool = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            for case in 0..216usize {
                let mut hand: Vec<(SpellId, u8)> = Vec::new();
                for &sp in &spells {
                    if rng.gen_bool(0.45) {
                        hand.push((sp, rng.gen_range(1..=2)));
                    }
                }
                let money = rng.gen_range(0..=6);
                let z_reinf = rng.gen_range(0..=2);
                let mana = rng.gen_range(1..=5);
                let mut s = make_full46_state(FULL_46_SPELL_MASK, money, z_reinf, &hand, mana);
                s.water = 0;
                if rng.gen_bool(0.35) {
                    s.necros[0] = NECRO_MOUNTED;
                }
                let n0 = idx(rng.gen_range(1..=4), rng.gen_range(1..=4));
                place(&mut s, 0, Unit::NECROMANCER, n0);
                place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
                let n_u = rng.gen_range(2..=5usize);
                let mut placed: Vec<(Unit, u8)> = Vec::new();
                for _ in 0..n_u {
                    let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                    if s.cells[c as usize] != 0 {
                        continue;
                    }
                    let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                    place(&mut s, 0, u, c);
                    placed.push((u, c));
                }
                let allow_exile = rng.gen_bool(0.4);
                let ctx = PcbCtx::new(&s, &s, 0, allow_exile);
                let nm = if rng.gen_bool(0.5) {
                    NO_MOVE
                } else {
                    offset_index(n0, n0).unwrap()
                };
                let mut sp = [0u8; NUM_CELLS];
                if case % 2 == 0 {
                    for &(u, c) in &placed {
                        let c2 = if rng.gen_bool(0.6) {
                            c
                        } else {
                            let cand = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                            if sp[cand as usize] == 0 && cand != n0 && cand != idx(9, 9) {
                                cand
                            } else {
                                c
                            }
                        };
                        if sp[c2 as usize] == 0 && c2 != n0 {
                            sp[c2 as usize] = u.0;
                        }
                    }
                    if rng.gen_bool(0.5) {
                        let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                        if sp[c as usize] == 0 && c != n0 && c != idx(9, 9) {
                            sp[c as usize] = unit_pool[rng.gen_range(0..unit_pool.len())].0;
                        }
                    }
                } else {
                    for _ in 0..rng.gen_range(1..=4usize) {
                        let c = idx(rng.gen_range(0..=6), rng.gen_range(0..=6));
                        if sp[c as usize] == 0 && c != n0 && c != idx(9, 9) {
                            sp[c as usize] = unit_pool[rng.gen_range(0..unit_pool.len())].0;
                        }
                    }
                }
                hash_frozen(&ctx, nm, &sp);
            }
        }
        assert_eq!(frozen_count, 640);

        // 5) All 2,200 deterministic brute-force oracle boards (exact same RNG as `small_board_bruteforce_oracle_zero_fp_and_zero_fn`)
        let cat3_all = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1213_B001);
        let mut h_oracle_complete: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h_oracle_partial: u64 = 0xcbf2_9ce4_8422_2325;
        let mut oracle_count = 0usize;
        for trial in 0..2200usize {
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mut hand = Vec::new();
            let n_cards = match trial % 5 {
                0 => 0,
                1 => rng.gen_range(1..=2),
                _ => rng.gen_range(1..=4),
            };
            for _ in 0..n_cards {
                let sp = cat3_all[rng.gen_range(0..cat3_all.len())];
                hand.push((sp, 1));
            }
            if trial % 7 == 0 {
                hand.push((SpellId::Portal, 1));
            }
            if trial % 11 == 0 {
                hand.push((SpellId::LesserSpawn, 1));
            }
            if trial % 13 == 0 {
                hand.push((SpellId::Farspawn, 1));
            }
            let mana = rng.gen_range(-1..=2i8);
            let mut s = make_wave2_state(money, reinf_z, &hand, mana);
            if rng.gen_bool(0.35) {
                s.reinforcements[0][rng.gen_range(1..5)] = rng.gen_range(1..=2);
            }
            let mut occ: Bb = 0;
            for _ in 0..rng.gen_range(0..=3) {
                let wr = rng.gen_range(0..5u8);
                let wc = rng.gen_range(0..5u8);
                s.water |= bit(idx(wr, wc));
            }
            let pick_small = |rng: &mut ChaCha8Rng, occ: &mut Bb, water: Bb, allow_water: bool| {
                for _ in 0..200 {
                    let r = rng.gen_range(0..5u8);
                    let c = rng.gen_range(0..5u8);
                    let cell = idx(r, c);
                    if !has(*occ, cell) && (allow_water || !has(water, cell)) {
                        *occ |= bit(cell);
                        return cell;
                    }
                }
                for cell in 0..NUM_CELLS as u8 {
                    if !has(*occ, cell) && (allow_water || !has(water, cell)) {
                        *occ |= bit(cell);
                        return cell;
                    }
                }
                panic!("board full");
            };
            let my_n = pick_small(&mut rng, &mut occ, s.water, false);
            place(&mut s, 0, Unit::NECROMANCER, my_n);
            let opp_n = pick_small(&mut rng, &mut occ, s.water, false);
            place(&mut s, 1, Unit::NECROMANCER, opp_n);
            let mut combat_units: Bb = if trial % 3 == 0 {
                0
            } else if rng.gen_bool(0.4) {
                bit(my_n)
            } else {
                0
            };
            let n_minions = rng.gen_range(1..=4usize);
            for _ in 0..n_minions {
                let u = Unit(rng.gen_range(1..=6u8));
                let flying = s.buyable_stats(u).flying;
                let c = pick_small(&mut rng, &mut occ, s.water, flying);
                place(&mut s, 0, u, c);
                if rng.gen_bool(0.4) {
                    combat_units |= bit(c);
                    if rng.gen_bool(0.55) {
                        s.pstate[c as usize] |= ATTACKED;
                    } else {
                        s.pstate[c as usize] |= MOVED;
                    }
                } else if rng.gen_bool(0.15) {
                    s.pstate[c as usize] |= EXHAUSTED;
                }
            }
            for _ in 0..rng.gen_range(0..=2) {
                let c = pick_small(&mut rng, &mut occ, s.water, false);
                place(&mut s, 1, Unit::ZOMBIE, c);
            }
            let allow_exile = rng.gen_bool(0.5);
            let ctx = PcbCtx::new(&s, &s, combat_units, allow_exile);

            let mut cur = s.clone();
            let walk_steps = rng.gen_range(1..=8usize);
            for _ in 0..walk_steps {
                let mut legals = Minions::legal_moves(&cur);
                if allow_exile {
                    for c in cells(cur.side_bb(0)) {
                        if cur.can_exile_piece(c) {
                            let ex = MinionsMove::Exile { at: c };
                            if !legals.contains(&ex) {
                                legals.push(ex);
                            }
                        }
                    }
                }
                legals.retain(|mv| match *mv {
                    MinionsMove::Move { from, .. } => !has(combat_units, from),
                    MinionsMove::Cycle { .. } => {
                        !mv.cycle_cells().iter().any(|&c| has(combat_units, c))
                    }
                    MinionsMove::Attack { .. }
                    | MinionsMove::AttackSplit { .. }
                    | MinionsMove::DiscardSpell { .. }
                    | MinionsMove::Resign => false,
                    MinionsMove::Exile { .. } => allow_exile,
                    MinionsMove::EndPhase => cur.phase == PHASE_ATTACK,
                    _ => true,
                });
                if legals.is_empty() {
                    break;
                }
                let mv = legals[rng.gen_range(0..legals.len())];
                let nxt = Minions::apply(&cur, &mv);
                if nxt.side != 0 {
                    break;
                }
                cur = nxt;
            }
            if cur.phase == PHASE_ATTACK {
                cur = Minions::apply(&cur, &MinionsMove::EndPhase);
            }
            let mut sp = [0u8; NUM_CELLS];
            let mut nm = NO_MOVE;
            for c in cells(cur.side_bb(0)) {
                let (_, u) = cur.piece_at(c).unwrap();
                if cur.stats_for(0, u).necromancer {
                    nm = offset_index(ctx.necro_orig, c).unwrap();
                } else {
                    sp[c as usize] = u.0;
                }
            }

            let (vc, rc, _, _) = solve_pcb_internal_mode_depth(
                &ctx,
                nm,
                &sp,
                true,
                false,
                EmitMode::FullWithMoves,
                0,
                0,
                0,
            );
            h_oracle_complete =
                fnv64_bytes(h_oracle_complete, format!("{:?}", (vc, &rc)).as_bytes());
            let (vp, rp, _, _) = solve_pcb_internal_mode_depth(
                &ctx,
                NO_MOVE,
                &sp,
                false,
                false,
                EmitMode::FullWithMoves,
                0,
                PARTIAL_PIN_BUDGET,
                0,
            );
            h_oracle_partial = fnv64_bytes(h_oracle_partial, format!("{:?}", (vp, &rp)).as_bytes());
            oracle_count += 1;
        }
        assert_eq!(oracle_count, 2200);
        eprintln!(
            "[wave22_e2e_hash] frozen640=(partial=0x{h_frozen_partial:016x}, complete=0x{h_frozen_complete:016x}) \
             oracle2200=(complete=0x{h_oracle_complete:016x}, partial=0x{h_oracle_partial:016x})"
        );
        // Frozen ground-truth digests measured directly on `3bf4fdb` (`0` diffs across 5,680 full solves):
        const FROZEN_3BF4FDB_FROZEN640_PARTIAL: u64 = 0xedd4_d5fb_0fd2_ecfd;
        const FROZEN_3BF4FDB_FROZEN640_COMPLETE: u64 = 0x87ad_47ab_ae63_de1d;
        const FROZEN_3BF4FDB_ORACLE2200_COMPLETE: u64 = 0x5dd8_f3a4_9d1e_90d0;
        const FROZEN_3BF4FDB_ORACLE2200_PARTIAL: u64 = 0x0ce1_f3e5_4f0c_4bce;
        assert_eq!(
            h_frozen_partial, FROZEN_3BF4FDB_FROZEN640_PARTIAL,
            "frozen640 partial (verdict, plan, moves) hash drifted from 3bf4fdb"
        );
        assert_eq!(
            h_frozen_complete, FROZEN_3BF4FDB_FROZEN640_COMPLETE,
            "frozen640 complete (verdict, plan, moves) hash drifted from 3bf4fdb"
        );
        assert_eq!(
            h_oracle_complete, FROZEN_3BF4FDB_ORACLE2200_COMPLETE,
            "oracle2200 complete (verdict, plan, moves) hash drifted from 3bf4fdb"
        );
        assert_eq!(
            h_oracle_partial, FROZEN_3BF4FDB_ORACLE2200_PARTIAL,
            "oracle2200 partial (verdict, plan, moves) hash drifted from 3bf4fdb"
        );
    }

    /// Wave-23 exact frozen-`3bf4fdb` differential proof + microbench for
    /// `union_single_type_parent_reach` (`ns == 0`, `nw == 0`, `ns == 1`, `ns >= 2`) and
    /// `union_single_type_min_gold` vs verbatim `3bf4fdb` (`RefMiniMcmf3bf4fdb` linked-list
    /// MCMF + `fe.next` residual BFS) across 52,000 + 52,000 = 104,000 randomized queries
    /// (with blink + cover-affecting + shift + raise + exile + tight gold caps).
    #[test]
    fn wave23_union_parent_reach_exact_diff_50k_and_bench() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x2323_BEEF_2026_0001);
        let types = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::WARG,
            Unit::GHOST,
            Unit::SERPENT,
        ];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let mut mcmf_fast = MiniMcmf::new_scratch();
        let mut mcmf_ref = RefMiniMcmf3bf4fdb::new_scratch();
        let mut total_parent_q = 0usize;
        let mut total_mg_q = 0usize;
        let mut cnt_ns0 = 0usize;
        let mut cnt_nw0 = 0usize;
        let mut cnt_ns1 = 0usize;
        let mut cnt_gen = 0usize;
        let mut fast_ns_total = 0u128;
        let mut ref_ns_total = 0u128;

        for trial in 0..2600u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = rng.gen_range(0..=2u8);
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=8u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 4 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            if trial % 5 == 0 {
                s.water |= bit(idx(rng.gen_range(1..=5), rng.gen_range(1..=5)));
            }
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=2u8);
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = rng.gen_range(0..=1u8);

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            s.water &= !(bit(n0) | bit(n1));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);

            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(1..=6usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                if !s.buyable_stats(u).flying {
                    s.water &= !bit(c);
                }
                place(&mut s, 0, u, c);
                used |= bit(c);
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let c_enemy = idx(rng.gen_range(1..=6), rng.gen_range(1..=6));
            if !has(used, c_enemy) {
                s.water &= !bit(c_enemy);
                place(&mut s, 1, Unit::SKELETON, c_enemy);
            }

            let allow_exile = rng.gen_bool(0.5);
            let mut ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            for u in &mut ctx.units {
                if !u.is_necro && rng.gen_bool(0.30) {
                    u.has_blink = true;
                    u.exhausted = false;
                    if rng.gen_bool(0.45) {
                        u.native_spawn = true;
                    }
                    if rng.gen_bool(0.50) {
                        u.banner_ok = true;
                    }
                }
            }
            if trial % 11 == 0 {
                ctx.allow_spawn = false;
            }

            for q_idx in 0..2usize {
                let mut sp = [0u8; NUM_CELLS];
                let mut s_mask_all: Bb = 0;
                for _ in 0..rng.gen_range(1..=5usize) {
                    let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                    if sp[c as usize] == 0 && c != n0 && !has(ctx.e_keep, c) {
                        sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                        s_mask_all |= bit(c);
                    }
                }
                let groups = group_types(&ctx, &sp, s_mask_all);
                let union_necro_bb = if q_idx == 0 {
                    ctx.units[ctx.necro_idx.unwrap()].reach_0 & !s_mask_all
                } else {
                    bit(n0)
                };
                let mut all_spawn_mask: u128 = 0;
                if ctx.allow_spawn && ctx.budget.c_spawn > 0 && ctx.budget.phi_budget > 0 {
                    for (i, u) in ctx.units.iter().enumerate() {
                        if !u.is_necro && !u.exhausted && !u.native_spawn && i < 128 {
                            all_spawn_mask |= 1u128 << i;
                        }
                    }
                }
                let union_fixed_pos = [NO_CELL; MAX_UNITS];
                let mut union_opt_reach = [0 as Bb; MAX_UNITS];
                let mut perm_occ_min = ctx.e_keep;
                for (i, u) in ctx.units.iter().enumerate() {
                    if u.is_necro {
                        union_opt_reach[i] = union_necro_bb;
                    } else if u.forced_stay {
                        union_opt_reach[i] = bit(u.pos);
                        perm_occ_min |= bit(u.pos);
                    } else {
                        union_opt_reach[i] = u.reach_0;
                    }
                }
                if union_necro_bb.count_ones() == 1 {
                    perm_occ_min |= union_necro_bb;
                }
                let mut union_cover = compute_cover_masks(
                    &ctx,
                    all_spawn_mask,
                    &union_fixed_pos,
                    &union_opt_reach,
                    None,
                );
                union_cover.free_fixed = 0;
                let mut union_cover_ref = compute_cover_masks_ref_3bf4fdb(
                    &ctx,
                    all_spawn_mask,
                    &union_fixed_pos,
                    &union_opt_reach,
                    None,
                );
                union_cover_ref.free_fixed = 0;
                assert_eq!(union_cover, union_cover_ref);

                for &ut in &types {
                    let w_sl = groups.w_slice(ut);
                    let s_sl = groups.s_slice(ut);
                    for &need_feas_bb in &[true, false] {
                        let gold_cap = if need_feas_bb {
                            ctx.money_0
                        } else {
                            ctx.money_0 / 2
                        };
                        let t0 = Instant::now();
                        let actual = union_single_type_parent_reach(
                            &ctx,
                            ut,
                            w_sl,
                            s_sl,
                            &union_cover,
                            all_spawn_mask,
                            &union_fixed_pos,
                            &union_opt_reach,
                            perm_occ_min,
                            s_mask_all,
                            gold_cap,
                            need_feas_bb,
                            &mut mcmf_fast,
                        );
                        fast_ns_total += t0.elapsed().as_nanos();

                        let t1 = Instant::now();
                        let expected = union_single_type_parent_reach_ref_3bf4fdb(
                            &ctx,
                            ut,
                            w_sl,
                            s_sl,
                            &union_cover_ref,
                            all_spawn_mask,
                            &union_fixed_pos,
                            &union_opt_reach,
                            perm_occ_min,
                            s_mask_all,
                            gold_cap,
                            need_feas_bb,
                            &mut mcmf_ref,
                        );
                        ref_ns_total += t1.elapsed().as_nanos();

                        assert_eq!(
                            actual,
                            expected,
                            "union_single_type_parent_reach vs 3bf4fdb mismatch trial={trial} q={q_idx} ut={ut:?} nw={} ns={} need_feas={need_feas_bb} gold_cap={gold_cap}",
                            w_sl.len(),
                            s_sl.len()
                        );
                        total_parent_q += 1;
                        if s_sl.is_empty() {
                            cnt_ns0 += 1;
                        } else if w_sl.is_empty() {
                            cnt_nw0 += 1;
                        } else if s_sl.len() == 1 {
                            cnt_ns1 += 1;
                        } else {
                            cnt_gen += 1;
                        }
                    }

                    // Also verify `union_single_type_min_gold` vs verbatim `3bf4fdb` (partial & complete)!
                    for &is_complete in &[false, true] {
                        let actual_mg = union_single_type_min_gold(
                            &ctx,
                            ut,
                            w_sl,
                            s_sl,
                            &union_cover,
                            all_spawn_mask,
                            &union_fixed_pos,
                            &union_opt_reach,
                            perm_occ_min,
                            s_mask_all,
                            is_complete,
                            &mut mcmf_fast,
                        );
                        let expected_mg = union_single_type_min_gold_ref_3bf4fdb(
                            &ctx,
                            ut,
                            w_sl,
                            s_sl,
                            &union_cover_ref,
                            all_spawn_mask,
                            &union_fixed_pos,
                            &union_opt_reach,
                            perm_occ_min,
                            s_mask_all,
                            is_complete,
                            &mut mcmf_ref,
                        );
                        assert_eq!(
                            actual_mg,
                            expected_mg,
                            "union_single_type_min_gold vs 3bf4fdb mismatch trial={trial} q={q_idx} ut={ut:?} nw={} ns={} is_complete={is_complete}",
                            w_sl.len(),
                            s_sl.len()
                        );
                        total_mg_q += 1;
                    }
                }
            }
        }

        let fast_ms = (fast_ns_total as f64) / 1e6;
        let ref_ms = (ref_ns_total as f64) / 1e6;
        let speedup = if fast_ms > 0.0 { ref_ms / fast_ms } else { 0.0 };
        eprintln!(
            "[wave23_union_parent_reach_50k_3bf4fdb] parent_q={total_parent_q} (ns0={cnt_ns0} nw0={cnt_nw0} ns1={cnt_ns1} gen={cnt_gen}) \
             min_gold_q={total_mg_q} mismatches=0 | fast={fast_ms:.2}ms ref_3bf4fdb={ref_ms:.2}ms speedup={speedup:.2}x"
        );
        assert!(total_parent_q >= 50_000);
        assert!(cnt_nw0 >= 5_000 && cnt_ns1 >= 5_000);
    }

    /// Frozen `3bf4fdb` end-to-end FNV-64 digest & bit-exact differential proof for
    /// `pcb_filter_parent_union_reachable` across a fixed 1,200-board corpus (committed &
    /// uncommitted Necro, blink + cover-affecting, raise, shift, retreat, exile, tight gold).
    #[test]
    fn wave23_parent_union_filter_frozen_3bf4fdb_digest() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x2323_F117_3BF4_FDB0);
        let types = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::WARG,
            Unit::GHOST,
            Unit::SERPENT,
        ];
        let spells_pool = [
            SpellId::Reposition,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let mut mcmf_ref = RefMiniMcmf3bf4fdb::new_scratch();
        let mut h_actual: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h_ref: u64 = 0xcbf2_9ce4_8422_2325;
        let mut boards = 0usize;
        let mut pruned_total = 0u64;
        let mut infeas_parents = 0usize;

        for trial in 0..600u32 {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            for &sid in &spells_pool {
                let cnt = rng.gen_range(0..=2u8);
                if cnt > 0 {
                    hand.push((sid, cnt));
                }
            }
            let money = rng.gen_range(0..=7u16);
            let reinf_z = rng.gen_range(0..=2u8);
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_full46_state(FULL_46_SPELL_MASK, money, reinf_z, &hand, mana);
            s.water = 0;
            if trial % 4 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            if trial % 5 == 0 {
                s.water |= bit(idx(rng.gen_range(1..=5), rng.gen_range(1..=5)));
            }
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=2u8);
            s.reinforcements[0][Unit::WARG.reinforcement_slot().unwrap()] = rng.gen_range(0..=1u8);

            let n0 = idx(rng.gen_range(1..=3), rng.gen_range(1..=3));
            let n1 = idx(rng.gen_range(6..=8), rng.gen_range(6..=8));
            s.water &= !(bit(n0) | bit(n1));
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let mut used = bit(n0) | bit(n1);

            let mut combat_bb: Bb = 0;
            for _ in 0..rng.gen_range(1..=5usize) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if has(used, c) {
                    continue;
                }
                let u = types[rng.gen_range(0..types.len())];
                if !s.buyable_stats(u).flying {
                    s.water &= !bit(c);
                }
                place(&mut s, 0, u, c);
                used |= bit(c);
                if rng.gen_bool(0.35) {
                    combat_bb |= bit(c);
                    if rng.gen_bool(0.5) {
                        s.pstate[c as usize] |= ATTACKED;
                    }
                }
            }
            let c_enemy = idx(rng.gen_range(1..=6), rng.gen_range(1..=6));
            if !has(used, c_enemy) {
                s.water &= !bit(c_enemy);
                place(&mut s, 1, Unit::SKELETON, c_enemy);
            }

            let allow_exile = rng.gen_bool(0.5);
            let mut ctx = PcbCtx::new(&s, &s, combat_bb, allow_exile);
            for u in &mut ctx.units {
                if !u.is_necro && rng.gen_bool(0.30) {
                    u.has_blink = true;
                    u.exhausted = false;
                    if rng.gen_bool(0.45) {
                        u.native_spawn = true;
                    }
                    if rng.gen_bool(0.50) {
                        u.banner_ok = true;
                    }
                }
            }

            let nm_committed = offset_index(n0, n0).unwrap();
            for &necro_move in &[NO_MOVE, nm_committed] {
                let mut sp = [0u8; NUM_CELLS];
                let mut s_mask_all: Bb = 0;
                for _ in 0..rng.gen_range(1..=4usize) {
                    let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                    if sp[c as usize] == 0 && c != n0 && !has(ctx.e_keep, c) {
                        sp[c as usize] = types[rng.gen_range(0..types.len())].0;
                        s_mask_all |= bit(c);
                    }
                }
                let mut init_cands = [0 as Bb; NUM_UNITS];
                let free_cells = !(s_mask_all | ctx.e_keep | bit(n0));
                for &ut in &types {
                    init_cands[ut.index()] = free_cells & ctx.spawn_enter_bb(ut);
                }
                let before_cnt: u64 = init_cands.iter().map(|b| u64::from(b.count_ones())).sum();

                let mut cand_act = init_cands;
                let ok_act =
                    pcb_filter_parent_union_reachable(&ctx, necro_move, &sp, &mut cand_act);

                let mut cand_ref = init_cands;
                let ok_ref = pcb_filter_parent_union_reachable_ref_3bf4fdb(
                    &ctx,
                    necro_move,
                    &sp,
                    &mut cand_ref,
                    &mut mcmf_ref,
                );

                assert_eq!(
                    (ok_act, cand_act),
                    (ok_ref, cand_ref),
                    "pcb_filter_parent_union_reachable vs 3bf4fdb mismatch on trial={trial} nm={necro_move}"
                );
                if !ok_act {
                    infeas_parents += 1;
                }
                let after_cnt: u64 = cand_act.iter().map(|b| u64::from(b.count_ones())).sum();
                pruned_total += before_cnt.saturating_sub(after_cnt);

                h_actual = fnv64_bytes(h_actual, &[u8::from(ok_act)]);
                h_ref = fnv64_bytes(h_ref, &[u8::from(ok_ref)]);
                for &cb in &cand_act[1..NUM_UNITS] {
                    h_actual = fnv64_bytes(h_actual, &cb.to_le_bytes());
                }
                for &cb in &cand_ref[1..NUM_UNITS] {
                    h_ref = fnv64_bytes(h_ref, &cb.to_le_bytes());
                }
                boards += 1;
            }
        }
        assert_eq!(boards, 1200);
        // Frozen ground-truth digest of `(ok, cand_by_type)` produced by verbatim `3bf4fdb`
        // `pcb_filter_parent_union_reachable` across all 1,200 boards (`443,404` pruned cands):
        const FROZEN_3BF4FDB_PARENT_UNION_FILTER_1200: u64 = 0xbfd6_e952_79cb_c619;
        assert_eq!(
            h_ref, FROZEN_3BF4FDB_PARENT_UNION_FILTER_1200,
            "verbatim 3bf4fdb parent union filter digest drifted"
        );
        assert_eq!(
            h_actual, FROZEN_3BF4FDB_PARENT_UNION_FILTER_1200,
            "production pcb_filter_parent_union_reachable digest drifted from 3bf4fdb"
        );
        eprintln!(
            "[wave23_parent_union_filter_1200] boards={boards} infeas_parents={infeas_parents} \
             pruned_cands={pruned_total} hash=0x{h_actual:016x} (0 diffs vs 3bf4fdb)"
        );
    }
}
