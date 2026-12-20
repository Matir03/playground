//! Wave 3 Combat Terrain Solver (`|T_0| <= 4` Bounded-FPT), Pareto Terrain Card Source Selection,
//! and Unified `EndDurations` Topological Ordering (`#1605` §2 + Carbon FINAL JUDGE `#1621 M2, M3, M6, M7`).
//!
//! ## Paradigm-1 Scope Note (`#1621 M7`)
//! Per `SpellTerrainOrder.lean` Theorem F2c (`L41`, multi-pre-act placement is NP-hard),
//! `Stage::EndDurations` `Blockade`/`TerrainPlace` casts are kept strictly post-PCB ready-anchor
//! (`O(1)`, 100% sound per Theorem F1 `L31`), without backward coupling into `CombatMoves`/`pcb.rs`.
//! `SpellPipelineComplete.lean` Hooks `(c)` (`L13007`), `(d)` (`L13178`), and `(f)` (`L13597`) are
//! explicitly bounded completeness approximations outside Wave-3 Paradigm-1 scope.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use foldhash::quality::FixedState;

use crate::bitboard::{bit, cells, dilate, has, reachable, Bb, FULL};
use crate::direct_spell_dp::{
    direct_spell_dp_enabled, spell_combat_complete_with_disp, try_solve_direct,
    try_solve_direct_with_disp, DirectResult,
};
use crate::game::{Minions, MinionsMove, MinionsState, EXHAUSTED, REACH_BALL};
use crate::legal::{
    check as legal_check, check_disp_t3_only, check_no_disp_t3, decide,
    decide_disp_tier3_after_tier2, decide_without_disp_tier3, disp_tier2_may_help, DestCommit,
    Fate, Plan, Query, Reason, Root, Verdict,
};
use crate::map::{dist, rot, NEIGHBORS, NO_CELL, NUM_CELLS};
use crate::sat::{
    combat_board_hash, combat_board_hash_with_terrains, combat_spell_hand_key, has_cached_pure_sat,
    has_cached_spell_sat, has_combat_spells, has_disp_spells, sat_solver_builds,
    spell_sat_complete, verify as sat_verify, Fix, SatResult,
};
use crate::spells::{
    DurCast, SpellId, SpellTurnSpec, TerrainOp, UnitDur, NUM_SPELLS, TERRAIN_OP_NATIVE,
    TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM,
};
use crate::steps::{spell_hall_feasible_query, spell_hall_feasible_spec};
use crate::turn::{
    attack_part_combat_only_fast, attack_part_combat_only_no_spell_sat, combat_fixpoint_step,
    init_combat_tracker, move_dest_opt, offset_index, CombatFixpointTracker, TurnSpec, MOVE_DEST,
    MOVE_EXILE, NO_MOVE, N_OFFSETS, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{Attack, NecroSpec, TerrainKind, Unit, NUM_BUYABLE, NUM_TERRAINS};
use playground_core::Game;

pub use crate::turn::realize_combat_with_cspell;

// ── M6: Pareto Terrain Card Source Selection ──────────────────────────────────

/// Canonical source to place or relocate terrain `kind` onto empty plain `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TerrainSource {
    /// `TERRAIN_OP_NATIVE` (1), `TERRAIN_OP_SPELL` (2), or `TERRAIN_OP_TERRAFORM` (3).
    pub op: u8,
    /// Anchor unit cell (`dist(anchor, dst) == 1`).
    pub anchor: u8,
    /// Cards spent (`0` for `Native`, `1` for `MatchingSpell` or `Terraform`).
    pub cards: u8,
    /// Raw mana cost without `ManaWell` (`0` for `Native`/`MatchingSpell`, `1 + ward` for `Terraform`).
    pub raw_mana: u8,
    /// Effective `Phi` drop (`0` for `Native`, `1` for `MatchingSpell` or under `inf_mana`,
    /// `2 + ward` for `Terraform` without `inf_mana`).
    pub phi_cost: u8,
    /// True iff `anchor` is an enemy unit (relevant for `Terraform` Ward surcharge).
    pub enemy_anchor: bool,
    /// True iff this source requires hoisting `ManaWell` to `t = 0` to be `Phi`-affordable.
    pub needs_mana_well: bool,
}

impl TerrainSource {
    /// Convert this source into a concrete [`TerrainOp`] for `(kind, dst)`.
    #[inline]
    pub const fn to_terrain_op(self, kind: TerrainKind, dst: u8) -> TerrainOp {
        TerrainOp::new(kind, self.op, dst, self.anchor)
    }
}

/// Pareto-minimal card/native source(s) for placing terrain `kind` at `dst` (`#1621 M6`).
///
/// Dominance rules:
/// - `Native` (`0` cards, `0M`) strictly dominates spending any card -> `primary = Some(Native)`,
///   `alt_terraform = None`.
/// - Friendly `Terraform` (`1` card, `1M`) strictly dominates enemy-Ward `Terraform`.
/// - When BOTH `MatchingSpell(kind)` (`1` card, `0M`) AND friendly `Terraform` (`1` card, `1M`)
///   are in hand and `Phi`-affordable, BOTH Pareto alternatives are returned
///   (`primary = Some(MatchingSpell)`, `alt_terraform = Some(Terraform)`) for `S0_ALT_CARD` (`slot 97`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TerrainSourcePareto {
    pub primary: Option<TerrainSource>,
    pub alt_terraform: Option<TerrainSource>,
}

impl TerrainSourcePareto {
    /// Return all Pareto-minimal sources (`0`, `1`, or `2` items).
    pub fn as_vec(&self) -> Vec<TerrainSource> {
        let mut out = Vec::with_capacity(2);
        if let Some(p) = self.primary {
            out.push(p);
        }
        if let Some(a) = self.alt_terraform {
            out.push(a);
        }
        out
    }
}

/// Convert a concrete [`TerrainOp`] into its atomic [`MinionsMove`].
#[inline]
pub fn terrain_op_to_move(op: TerrainOp) -> Result<MinionsMove, &'static str> {
    let kind = op.terrain_kind().ok_or("invalid terrain kind")?;
    match op.op {
        TERRAIN_OP_NORMALIZE => Ok(MinionsMove::CastSpell {
            spell: SpellId::Normalize,
            target: op.dst,
        }),
        TERRAIN_OP_NATIVE => Ok(MinionsMove::SpawnTerrain {
            unit: op.anchor,
            terrain: kind as u8,
            dst: op.dst,
        }),
        TERRAIN_OP_SPELL => Ok(MinionsMove::CastSpell2 {
            spell: SpellId::from_terrain_kind(kind),
            target: op.anchor,
            target2: op.dst,
        }),
        TERRAIN_OP_TERRAFORM => Ok(MinionsMove::CastSpell3 {
            spell: SpellId::Terraform,
            target: op.anchor,
            target2: op.dst,
            arg: kind as u8,
        }),
        _ => Err("invalid terrain op tag"),
    }
}

/// Select Pareto-minimal source(s) to place terrain `kind` at `dst` on `state` given explicit
/// remaining hand counts, current `Phi` budget (`mana + rem_hand_size`), `inf_mana` flag, and
/// whether `ManaWell` can be hoisted (`#1621 M6`).
pub fn select_terrain_sources(
    state: &MinionsState,
    kind: TerrainKind,
    dst: u8,
    rem_hand: &[u8; NUM_SPELLS],
    phi_budget: i32,
    has_inf_mana: bool,
    can_hoist_mana_well: bool,
) -> TerrainSourcePareto {
    if !state.spells_enabled || !state.is_empty_plain(dst) {
        return TerrainSourcePareto::default();
    }
    let Some(sp) = state.spells.as_deref() else {
        return TerrainSourcePareto::default();
    };
    let me = state.side;
    let active = sp.cold.active_mask;
    let has_tf = (active & SpellId::Terraform.bit()) != 0
        && rem_hand[SpellId::Terraform.index()] > 0;
    // `is_empty_plain(dst)` guarantees `dst < NUM_CELLS` and `dst` is unoccupied, so
    // `REACH_BALL[dst][1] & side_bb` is exact adjacency without `& !bit(dst)`.
    let adj = REACH_BALL[dst as usize][1];
    let my_adj = adj & state.side_bb(me);
    let opp_adj = if has_tf {
        adj & state.side_bb(1 - me)
    } else {
        0
    };
    if (my_adj | opp_adj) == 0 {
        return TerrainSourcePareto::default();
    }

    let necro_banned = sp.terrain_necro_just_picked[me as usize];
    let mut friendly_anchor = NO_CELL;

    // `cells(my_adj)` yields cells in strictly ascending order:
    // - first ready friendly is guaranteed minimum `friendly_anchor`;
    // - first ready native spawner is guaranteed minimum `native_anchor` and strictly dominates
    //   all card-based sources and enemy anchors.
    for nb in cells(my_adj) {
        if (state.pstate[nb as usize] & EXHAUSTED) != 0 {
            continue;
        }
        if friendly_anchor == NO_CELL {
            friendly_anchor = nb;
        }
        if let Some((_, u)) = state.piece_at(nb) {
            if state.unit_def_for(me, u).can_spawn_terrain(kind)
                && !(u == Unit::NECROMANCER && necro_banned)
            {
                return TerrainSourcePareto {
                    primary: Some(TerrainSource {
                        op: TERRAIN_OP_NATIVE,
                        anchor: nb,
                        cards: 0,
                        raw_mana: 0,
                        phi_cost: 0,
                        enemy_anchor: false,
                        needs_mana_well: false,
                    }),
                    alt_terraform: None,
                };
            }
        }
    }

    // 2. Matching single-terrain spell (`1` card, `0M`, requires ready friendly anchor).
    let match_spell = SpellId::from_terrain_kind(kind);
    let matching_opt = if friendly_anchor != NO_CELL
        && phi_budget >= 1
        && (active & match_spell.bit()) != 0
        && rem_hand[match_spell.index()] > 0
    {
        Some(TerrainSource {
            op: TERRAIN_OP_SPELL,
            anchor: friendly_anchor,
            cards: 1,
            raw_mana: 0,
            phi_cost: 1,
            enemy_anchor: false,
            needs_mana_well: false,
        })
    } else {
        None
    };

    // 3. `Terraform` (`1` card, `1M` friendly or `1+ward M` enemy; friendly dominates enemy-Ward).
    let mut tf_opt: Option<TerrainSource> = None;
    let tf_phi_ok = if has_inf_mana {
        phi_budget >= 1
    } else {
        phi_budget >= 2
    };
    if has_tf && tf_phi_ok {
        // Choose canonical best anchor for Terraform: friendly (ward 0) beats enemy.
        let chosen_anchor: Option<(u8, u8, bool)> = if friendly_anchor != NO_CELL {
            Some((friendly_anchor, 0, false))
        } else if opp_adj != 0 {
            let mut best: Option<(u8, u8)> = None;
            for nb in cells(opp_adj) {
                if (state.pstate[nb as usize] & EXHAUSTED) != 0 {
                    continue;
                }
                let w = state.effective_ward_at(nb);
                if best.is_none_or(|(bw, _)| w < bw) {
                    best = Some((w, nb));
                    if w == 0 {
                        break; // `cells(opp_adj)` is ascending; ward 0 is optimal.
                    }
                }
            }
            best.map(|(w, c)| (c, w, true))
        } else {
            None
        };
        if let Some((anchor, ward, is_enemy)) = chosen_anchor {
            let raw_mana = 1u8.saturating_add(ward);
            let phi_no_well = if has_inf_mana {
                1
            } else {
                1u8.saturating_add(raw_mana)
            };
            if i32::from(phi_no_well) <= phi_budget {
                tf_opt = Some(TerrainSource {
                    op: TERRAIN_OP_TERRAFORM,
                    anchor,
                    cards: 1,
                    raw_mana,
                    phi_cost: phi_no_well,
                    enemy_anchor: is_enemy,
                    needs_mana_well: false,
                });
            } else if !has_inf_mana && can_hoist_mana_well && phi_budget >= 2 {
                // Hoisting `ManaWell` (`1` card, `0M`) waives `raw_mana`: `ManaWell + Terraform`
                // drops `Phi` by `2` total (`1` for `ManaWell` + `1` for `Terraform`).
                tf_opt = Some(TerrainSource {
                    op: TERRAIN_OP_TERRAFORM,
                    anchor,
                    cards: 1,
                    raw_mana,
                    phi_cost: 1,
                    enemy_anchor: is_enemy,
                    needs_mana_well: true,
                });
            }
        }
    }

    // Combine under M6 Pareto rules:
    // - If `MatchingSpell` is available AND friendly `Terraform` is affordable without hoisting
    //   `ManaWell` (or already under `inf_mana`), return BOTH Pareto alternatives!
    if let Some(ms) = matching_opt {
        let alt = tf_opt.filter(|tf| !tf.enemy_anchor && !tf.needs_mana_well);
        TerrainSourcePareto {
            primary: Some(ms),
            alt_terraform: alt,
        }
    } else {
        TerrainSourcePareto {
            primary: tf_opt,
            alt_terraform: None,
        }
    }
}

/// Convenience wrapper reading `rem_hand`, `Phi`, `inf_mana`, and `ManaWell` availability directly
/// from `state`.
#[inline]
pub fn select_terrain_sources_on_state(
    state: &MinionsState,
    kind: TerrainKind,
    dst: u8,
) -> TerrainSourcePareto {
    let Some(sp) = state.spells.as_deref() else {
        return TerrainSourcePareto::default();
    };
    let me = state.side;
    let hand = &sp.cold.hands[me as usize];
    let phi = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me));
    let has_inf = state.side_has_inf_mana(me);
    let can_well = !has_inf
        && (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0
        && hand[SpellId::ManaWell.index()] > 0;
    select_terrain_sources(state, kind, dst, hand, phi, has_inf, can_well)
}

// ── M3: Unified EndDurations Topological Sort ─────────────────────────────────

/// One node in the unified `(EndTerrainPlace ∪ Blockade)` topological realization order (`#1621 M3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EndTerrainStep {
    Blockade(u8),
    Place(TerrainOp),
}

/// Compute the exact `#1621 M3` unified topological order over `(EndTerrainPlace ∪ Blockade)`
/// given the terrain positions `cur_terrains` *after* `EndDurations Normalize` casts:
///
/// Precedence edges:
/// - `Place(p_i) < Place(p_j)` if `p_i.old == p_j.dst`,
/// - `Place(p_i) < Blockade(h)` if `p_i.old == h`,
/// - `Blockade(h) < Place(p_j)` if `p_j.dst == h`!
///
/// Cleanly supports Opus R4 same-hex `Blockade(h)` + `TerrainPlace(τ, h)` declared in either order,
/// `TerrainPlace(h_old -> h_new)` + `Blockade(h_old)`, and multi-terrain relocation chains.
/// Returns `None` iff the precedence graph has a cycle or contains duplicate/self-relocation ops.
pub fn end_terrain_topo_sort(
    cur_terrains: [u8; NUM_TERRAINS],
    end_terrain_places: &[TerrainOp],
    end_blockades: &[u8],
) -> Option<Vec<EndTerrainStep>> {
    let n_places = end_terrain_places.len();
    let n_blk = end_blockades.len();
    let n = n_places + n_blk;
    if n == 0 {
        return Some(Vec::new());
    }

    // Validate distinct kinds, valid dsts, no self-relocation (`E2`), and distinct blockade/place dsts.
    let mut seen_kind = 0u8;
    let mut old_of: Vec<u8> = Vec::with_capacity(n_places);
    for (i, p) in end_terrain_places.iter().enumerate() {
        let kind = p.terrain_kind()?;
        if p.op == TERRAIN_OP_NORMALIZE || (p.dst as usize) >= NUM_CELLS {
            return None;
        }
        let kbit = 1u8 << kind.index();
        if (seen_kind & kbit) != 0 {
            return None;
        }
        seen_kind |= kbit;
        let old = cur_terrains[kind.index()];
        if old == p.dst {
            return None; // E2: cannot relocate terrain onto its own hex.
        }
        for prev in &end_terrain_places[..i] {
            if prev.dst == p.dst {
                return None; // Two terrains cannot land on the same hex.
            }
        }
        old_of.push(old);
    }
    for (i, &h) in end_blockades.iter().enumerate() {
        if (h as usize) >= NUM_CELLS {
            return None;
        }
        if end_blockades[..i].contains(&h) {
            return None; // Duplicate blockade on same hex.
        }
    }

    // Build canonical node list: `0..n_places` are `Place`, `n_places..n` are `Blockade`.
    let mut nodes: Vec<EndTerrainStep> = Vec::with_capacity(n);
    for &p in end_terrain_places {
        nodes.push(EndTerrainStep::Place(p));
    }
    for &h in end_blockades {
        nodes.push(EndTerrainStep::Blockade(h));
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<u8> = vec![0; n];
    let mut add_edge = |u: usize, v: usize| {
        if u != v && !adj[u].contains(&v) {
            adj[u].push(v);
            in_deg[v] = in_deg[v].saturating_add(1);
        }
    };

    // Rule 1: `p_i < p_j` if `p_i.old == p_j.dst`.
    for i in 0..n_places {
        let old_i = old_of[i];
        if old_i == NO_CELL {
            continue;
        }
        for j in 0..n_places {
            if i != j && old_i == end_terrain_places[j].dst {
                add_edge(i, j);
            }
        }
    }
    // Rule 2 & 3: `p_i < Blockade(h)` if `p_i.old == h`; `Blockade(h) < p_j` if `p_j.dst == h`.
    for (bi, &h) in end_blockades.iter().enumerate() {
        let b_node = n_places + bi;
        for i in 0..n_places {
            if old_of[i] == h {
                add_edge(i, b_node);
            }
            if end_terrain_places[i].dst == h {
                add_edge(b_node, i);
            }
        }
    }

    // Deterministic Kahn topological sort (smallest `EndTerrainStep` key first).
    let mut emitted = vec![false; n];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let best = (0..n)
            .filter(|&i| !emitted[i] && in_deg[i] == 0)
            .min_by_key(|&i| nodes[i])?;
        emitted[best] = true;
        out.push(nodes[best]);
        for &nxt in &adj[best] {
            in_deg[nxt] -= 1;
        }
    }
    Some(out)
}

/// Partition `spec`'s `EndDurations` casts into canonical `#1621 M3` execution stages:
/// 1. `end_normalizes`: `EndDurations Normalize` casts (`+1M` Cantrip, vacates `h_old`),
/// 2. `topo_steps`: `(EndTerrainPlace ∪ Blockade)` in unified topological order (`end_terrain_topo_sort`),
/// 3. `unit_durs`: all Cat 4a/4b/4c unit durations (`durs_in_realization_order` excluding `Blockade`,
///    including `WingClip`!) executed **AFTER** terrain clears/relocations!
pub fn plan_end_durations_order(
    state: &MinionsState,
    spec: &SpellTurnSpec,
) -> Option<(Vec<TerrainOp>, Vec<EndTerrainStep>, Vec<DurCast>)> {
    let mut end_normalizes = Vec::new();
    let mut end_places = Vec::new();
    let mut cur_terrains = state.terrains();

    for &op in spec.end_terrain_ops_slice() {
        if op.op == TERRAIN_OP_NORMALIZE {
            end_normalizes.push(op);
            if let Some(kind) = state.terrain_at(op.dst).or_else(|| op.terrain_kind()) {
                if cur_terrains[kind.index()] == op.dst {
                    cur_terrains[kind.index()] = NO_CELL;
                }
            }
        } else {
            end_places.push(op);
        }
    }

    let mut end_blockades = Vec::new();
    let mut unit_durs = Vec::new();
    for dc in spec.durs_in_realization_order() {
        if dc.spell_id() == Some(SpellId::Blockade) {
            end_blockades.push(dc.target);
        } else {
            unit_durs.push(dc);
        }
    }

    let topo_steps = end_terrain_topo_sort(cur_terrains, &end_places, &end_blockades)?;
    Some((end_normalizes, topo_steps, unit_durs))
}

// ── |T_0| <= 4 Bounded-FPT Terrain Clearability & Causal Schedules ────────────

/// Resource-level clearability summary for all `<= 16` subsets `M ⊆ T_0` on `base` (`#1605 §2.1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainClearInfo {
    /// On-board singleton terrain hexes at turn start (`NO_CELL` when absent).
    pub t0: [u8; NUM_TERRAINS],
    /// 4-bit bitmask of terrains currently on `base` (`0..16`).
    pub t0_mask: u8,
    /// Mover's `Normalize` copies in hand.
    pub c_normalize: u8,
    /// Mover's single-terrain spell counts `[Firestorm, Earthquake, Flood, Whirlwind]`.
    pub c_terrain_spell: [u8; NUM_TERRAINS],
    /// Mover's `Terraform` copies in hand.
    pub c_terraform: u8,
    /// True iff `ManaWell` is in mover's hand (active) and `inf_mana` is not yet active.
    pub has_mana_well: bool,
    /// True iff mover already has `inf_mana` active.
    pub has_inf_mana: bool,
    /// 4-bit bitmask of terrains natively spawnable by at least one ready friendly unit on `base`
    /// (respecting `E8` `NECRO_TERRAIN` selection-turn ban!).
    pub native_mask: u8,
    /// Initial `Phi = mana + hand_size`.
    pub phi_0: i32,
    /// 16-bit subset bitmask: bit `m` is `1` iff `m ⊆ t0_mask` is resource-clearable within hand +
    /// native `terrain_spawn` + `Phi` budget (including optional `ManaWell` hoisting).
    pub clearable_masks: u16,
    /// Minimum cards needed to clear mask `m` (`u8::MAX` if infeasible).
    pub min_cards_for_mask: [u8; 16],
    /// Minimum `Phi` drop needed to clear mask `m` (`u8::MAX` if infeasible).
    pub min_phi_for_mask: [u8; 16],
}

impl TerrainClearInfo {
    /// Compute resource-clearable subsets `M ⊆ T_0` (`<= 16`) for `base`'s mover (`base.side`).
    pub fn compute(base: &MinionsState) -> Self {
        if base.spells_enabled {
            if let Some(sp) = base.spells.as_deref() {
                if let Some(pool) = sp.cold.offered {
                    let active = sp.cold.active_mask;
                    let touches_terrain = |s: SpellId| -> bool {
                        (active & s.bit()) != 0
                            && ((14..=19).contains(&s.index()) || s == SpellId::ManaWell)
                    };
                    if pool.all_same() {
                        return Self::compute_with_extra(base, pool.get(0), true);
                    }
                    let mut out: Option<Self> = None;
                    let mut cm = pool.canon_mask();
                    while cm != 0 {
                        let i = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        if let Some(spell) = pool.get(i) {
                            if !touches_terrain(spell) {
                                continue;
                            }
                            let cur = Self::compute_with_extra(base, Some(spell), true);
                            match &mut out {
                                None => out = Some(cur),
                                Some(acc) => {
                                    acc.clearable_masks |= cur.clearable_masks;
                                    acc.c_normalize = acc.c_normalize.max(cur.c_normalize);
                                    for ti in 0..NUM_TERRAINS {
                                        acc.c_terrain_spell[ti] =
                                            acc.c_terrain_spell[ti].max(cur.c_terrain_spell[ti]);
                                    }
                                    acc.c_terraform = acc.c_terraform.max(cur.c_terraform);
                                    acc.has_mana_well |= cur.has_mana_well;
                                    for m in 1..16usize {
                                        acc.min_cards_for_mask[m] =
                                            acc.min_cards_for_mask[m].min(cur.min_cards_for_mask[m]);
                                        acc.min_phi_for_mask[m] =
                                            acc.min_phi_for_mask[m].min(cur.min_phi_for_mask[m]);
                                    }
                                }
                            }
                        }
                    }
                    return out.unwrap_or_else(|| Self::compute_with_extra(base, None, true));
                }
            }
        }
        Self::compute_with_extra(base, None, false)
    }

    fn compute_with_extra(base: &MinionsState, extra: Option<SpellId>, has_offer: bool) -> Self {
        let t0 = base.terrains();
        let mut t0_mask = 0u8;
        for (i, &c) in t0.iter().enumerate() {
            if c != NO_CELL && (c as usize) < NUM_CELLS {
                t0_mask |= 1u8 << i;
            }
        }
        let mut info = Self {
            t0,
            t0_mask,
            c_normalize: 0,
            c_terrain_spell: [0; NUM_TERRAINS],
            c_terraform: 0,
            has_mana_well: false,
            has_inf_mana: false,
            native_mask: 0,
            phi_0: 0,
            clearable_masks: 1u16, // mask 0 is always clearable at 0 cost.
            min_cards_for_mask: [u8::MAX; 16],
            min_phi_for_mask: [u8::MAX; 16],
        };
        info.min_cards_for_mask[0] = 0;
        info.min_phi_for_mask[0] = 0;

        if !base.spells_enabled || t0_mask == 0 {
            return info;
        }
        let Some(sp) = base.spells.as_deref() else {
            return info;
        };
        let me = base.side;
        let active = sp.cold.active_mask;
        let hand = &sp.cold.hands[me as usize];
        let cnt = |id: SpellId| -> u8 {
            if (active & id.bit()) != 0 {
                hand[id.index()].saturating_add(u8::from(extra == Some(id)))
            } else {
                0
            }
        };

        info.c_normalize = cnt(SpellId::Normalize);
        for (i, &k) in TerrainKind::ALL.iter().enumerate() {
            info.c_terrain_spell[i] = cnt(SpellId::from_terrain_kind(k));
        }
        info.c_terraform = cnt(SpellId::Terraform);
        info.has_inf_mana = base.side_has_inf_mana(me);
        info.has_mana_well = !info.has_inf_mana && cnt(SpellId::ManaWell) > 0;
        info.phi_0 = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me)) + i32::from(has_offer);

        let necro_banned = sp.terrain_necro_just_picked[me as usize];
        let mut has_ready_friendly = false;
        let mut min_enemy_ward: Option<u8> = None;

        for c in cells(base.side_bb(me)) {
            if (base.pstate[c as usize] & EXHAUSTED) != 0 {
                continue;
            }
            has_ready_friendly = true;
            if let Some((_, u)) = base.piece_at(c) {
                if u == Unit::NECROMANCER && necro_banned {
                    continue;
                }
                info.native_mask |= base.unit_def_for(me, u).terrain_spawn_mask() >> 4;
            }
        }
        if !has_ready_friendly {
            for c in cells(base.side_bb(1 - me)) {
                if (base.pstate[c as usize] & EXHAUSTED) == 0 {
                    let w = base.effective_ward_at(c);
                    min_enemy_ward = Some(min_enemy_ward.map_or(w, |bw| bw.min(w)));
                    if w == 0 {
                        break;
                    }
                }
            }
        }
        if info.phi_0 < 0 {
            return info;
        }
        let tf_min_ward = if has_ready_friendly {
            Some(0u8)
        } else {
            min_enemy_ward
        };
        let mut match_avail_mask = 0u8;
        if has_ready_friendly {
            for i in 0..NUM_TERRAINS {
                if info.c_terrain_spell[i] > 0 {
                    match_avail_mask |= 1u8 << i;
                }
            }
        }
        let dp_tf_no_well = if info.has_inf_mana {
            1u8
        } else {
            2u8.saturating_add(tf_min_ward.unwrap_or(0))
        };

        // Closed-form exact evaluation over only non-zero submasks of `t0_mask`:
        // - Native (`0` cards, `0` Phi) strictly dominates all other options for native terrains.
        // - Every remaining terrain in `m_rem = m & !native_mask` costs exactly `1` card regardless
        //   of option (`Normalize` 0 Phi <= `MatchingSpell` 1 Phi <= `Terraform` dp_tf >= 1 Phi).
        // - Assign `Normalize` greedily to terrains lacking `MatchingSpell` first (avoiding
        //   limited `Terraform` and higher `dp_tf`), then any leftover `Normalize` to terrains
        //   with `MatchingSpell`.
        let mut m = t0_mask;
        while m != 0 {
            let m_rem = m & !info.native_mask;
            let r = m_rem.count_ones() as u8;
            let n_with_match = (m_rem & match_avail_mask).count_ones() as u8;
            let n_no_match = r - n_with_match;
            let norm_on_no_match = n_no_match.min(info.c_normalize);
            let rem_no_match = n_no_match - norm_on_no_match;
            if rem_no_match == 0 || (tf_min_ward.is_some() && info.c_terraform >= rem_no_match) {
                let rem_norm = info.c_normalize - norm_on_no_match;
                let rem_match = n_with_match - n_with_match.min(rem_norm);
                let phi_no_well = rem_match.saturating_add(rem_no_match.saturating_mul(dp_tf_no_well));
                if i32::from(phi_no_well) <= info.phi_0 {
                    info.clearable_masks |= 1u16 << m;
                    info.min_cards_for_mask[m as usize] = r;
                    info.min_phi_for_mask[m as usize] = phi_no_well;
                } else if info.has_mana_well {
                    let phi_well = 1u8
                        .saturating_add(rem_match)
                        .saturating_add(rem_no_match);
                    if i32::from(phi_well) <= info.phi_0 {
                        info.clearable_masks |= 1u16 << m;
                        info.min_cards_for_mask[m as usize] = r + 1;
                        info.min_phi_for_mask[m as usize] = phi_well;
                    }
                }
            }
            m = (m - 1) & t0_mask;
        }

        info
    }

    /// Return all clearable non-zero masks sorted in ascending `(min_cards, min_phi, popcount, mask)` order.
    pub fn sorted_nonzero_clearable_masks(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(15);
        for m in 1u8..16 {
            if (self.clearable_masks & (1u16 << m)) != 0 {
                out.push(m);
            }
        }
        out.sort_by_key(|&m| {
            (
                self.min_cards_for_mask[m as usize],
                self.min_phi_for_mask[m as usize],
                m.count_ones(),
                m,
            )
        });
        out
    }

    /// True iff `mask` requires at least one relocation (cannot be cleared purely by `Normalize` alone).
    #[inline]
    pub fn mask_requires_reloc(&self, mask: u8) -> bool {
        (mask.count_ones() as u8) > self.c_normalize || self.phi_0 < 0
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn eval_mask_assign(
    info: &TerrainClearInfo,
    bits: &[usize],
    idx: usize,
    rem_norm: u8,
    rem_tf: u8,
    has_ready_friendly: bool,
    tf_min_ward: Option<u8>,
    inf_mana: bool,
    cards_so_far: u8,
    phi_so_far: u8,
    best_cards: &mut u8,
    best_phi: &mut u8,
) {
    if i32::from(phi_so_far) > info.phi_0 {
        return;
    }
    if (cards_so_far, phi_so_far) >= (*best_cards, *best_phi) {
        return;
    }
    if idx == bits.len() {
        *best_cards = cards_so_far;
        *best_phi = phi_so_far;
        return;
    }
    let ti = bits[idx];
    // Option 1: Native (`0` cards, `0` Phi).
    if (info.native_mask & (1u8 << ti)) != 0 {
        eval_mask_assign(
            info,
            bits,
            idx + 1,
            rem_norm,
            rem_tf,
            has_ready_friendly,
            tf_min_ward,
            inf_mana,
            cards_so_far,
            phi_so_far,
            best_cards,
            best_phi,
        );
    }
    // Option 2: `Normalize` (`1` card, `0` net Phi; requires `phi_0 >= 0`).
    if rem_norm > 0 && info.phi_0 >= 0 {
        eval_mask_assign(
            info,
            bits,
            idx + 1,
            rem_norm - 1,
            rem_tf,
            has_ready_friendly,
            tf_min_ward,
            inf_mana,
            cards_so_far + 1,
            phi_so_far,
            best_cards,
            best_phi,
        );
    }
    // Option 3: Matching terrain spell (`1` card, `1` Phi; requires ready friendly unit).
    if has_ready_friendly && info.c_terrain_spell[ti] > 0 {
        eval_mask_assign(
            info,
            bits,
            idx + 1,
            rem_norm,
            rem_tf,
            has_ready_friendly,
            tf_min_ward,
            inf_mana,
            cards_so_far + 1,
            phi_so_far.saturating_add(1),
            best_cards,
            best_phi,
        );
    }
    // Option 4: `Terraform` (`1` card, `1` Phi if `inf_mana` else `2 + ward`).
    if rem_tf > 0 {
        if let Some(w) = tf_min_ward {
            let dp = if inf_mana { 1 } else { 2u8.saturating_add(w) };
            eval_mask_assign(
                info,
                bits,
                idx + 1,
                rem_norm,
                rem_tf - 1,
                has_ready_friendly,
                tf_min_ward,
                inf_mana,
                cards_so_far + 1,
                phi_so_far.saturating_add(dp),
                best_cards,
                best_phi,
            );
        }
    }
}

#[inline]
fn mix_u128(mut a: u64, mut b: u64, x: u64) -> (u64, u64) {
    a = (a ^ x).wrapping_mul(0x100000001b3);
    b = (b.rotate_left(13) ^ x).wrapping_mul(0x517cc1b727220a95);
    (a, b)
}

#[inline]
fn finish_u128(a: u64, b: u64) -> u128 {
    let (a, b) = mix_u128(a, b, 0xff51afd7ed558ccd);
    let hi = a ^ (a >> 33);
    let lo = b ^ (b >> 29);
    (u128::from(hi) << 64) | u128::from(lo)
}

/// 128-bit collision-free hash of a `TurnSpec`'s combat fields (`moves` + `targets`).
fn combat_spec_hash(spec: &TurnSpec) -> u128 {
    let mut a = 0xcbf29ce484222325u64;
    let mut b = 0x9e3779b97f4a7c15u64;
    for chunk in spec.moves.chunks(8) {
        let mut w = 0u64;
        for (i, &v) in chunk.iter().enumerate() {
            w |= u64::from(v) << (i * 8);
        }
        (a, b) = mix_u128(a, b, w);
    }
    for chunk in spec.targets.chunks(8) {
        let mut w = 0u64;
        for (i, &v) in chunk.iter().enumerate() {
            w |= u64::from(v) << (i * 8);
        }
        (a, b) = mix_u128(a, b, w);
    }
    finish_u128(a, b)
}

/// Exact bitmask (`bits 0..4` = `TerrainKind::ALL`) of active singleton terrains on `base` that
/// Hand-bounded upper bound on total hex distance any enemy can be displaced in this turn
/// (accounting for active spells, `DoubleStumble` 2-hex reach, `Repeat` in hand, and pre-armed
/// `sp.repeat_spell`, uncapped so `board10` long-channel displacements are never under-bounded).
#[inline]
fn max_disp_radius_for_state(base: &MinionsState) -> u32 {
    if !base.spells_enabled || !has_disp_spells(base) {
        return 0;
    }
    let Some(sp) = base.spells.as_deref() else {
        return 0;
    };
    let act = sp.cold.active_mask;
    let hand = &sp.cold.hands[base.side as usize];
    let radius_with = |extra: Option<SpellId>| -> u32 {
        let cnt = |id: SpellId| -> u32 {
            if (act & id.bit()) != 0 {
                u32::from(hand[id.index()]) + u32::from(extra == Some(id))
            } else {
                0
            }
        };
        let c_st = cnt(SpellId::Stumble);
        let c_ds = cnt(SpellId::DoubleStumble);
        let c_fb = cnt(SpellId::ForceBack);
        let c_wc = cnt(SpellId::WildCard);
        let c_tr = cnt(SpellId::Trap);
        let c_rep = cnt(SpellId::Repeat).saturating_add(u32::from(sp.repeat_spell));
        let rep_r: u32 = if c_ds > 0 || sp.repeat_spell { 2 } else { 1 };
        c_st + c_fb + c_tr + c_wc + 2 * c_ds + rep_r * c_rep
    };
    match sp.cold.offered {
        None => radius_with(None),
        Some(pool) => {
            let mut best = 0u32;
            let mut cm = pool.canon_mask();
            while cm != 0 {
                let i = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                best = best.max(radius_with(pool.get(i)));
            }
            best
        }
    }
}

/// Bitmask (`bits 0..4` = `TerrainKind::ALL`) of active terrains on `base` whose presence
/// can possibly affect combat legality: either within max movement speed of a friendly unit that
/// the terrain blocks (considering both sticky and unsticky stats), or within hand-bounded
/// displacement range of a displaceable enemy unit that the terrain can block when Cat-2a
/// displacement spells are held.
pub(crate) fn relevant_combat_terrain_mask(base: &MinionsState) -> u8 {
    if !base.spells_enabled || base.terrains_bb() == 0 {
        return 0;
    }
    let terrains = base.terrains();
    let mut active_list = [(0u8, 0u8); NUM_TERRAINS];
    let mut n_active = 0usize;
    let mut active_mask = 0u8;
    for (i, &h) in terrains.iter().enumerate() {
        if h != NO_CELL && (h as usize) < NUM_CELLS {
            active_list[n_active] = (i as u8, h);
            n_active += 1;
            active_mask |= 1u8 << i;
        }
    }
    if n_active == 0 {
        return 0;
    }
    let me = base.side;
    let friends = base.side_bb(me);
    let mut rel = 0u8;
    for f in cells(friends) {
        let eff = base.effective_stats_at(f);
        let unst = base.unsticky_stats_at(f);
        let max_spd = u32::from(eff.speed.max(unst.speed));
        for &(ti, h) in &active_list[..n_active] {
            let bit_i = 1u8 << ti;
            if (rel & bit_i) != 0 {
                continue;
            }
            let kind = TerrainKind::ALL[ti as usize];
            if dist(f, h) <= max_spd && (!kind.allows(&eff) || !kind.allows(&unst)) {
                rel |= bit_i;
                if rel == active_mask {
                    return rel;
                }
            }
        }
    }
    let max_disp_r = max_disp_radius_for_state(base);
    if max_disp_r == 0 {
        return rel;
    }
    let (has_wing_clip, has_friendly_sticky) =
        base.spells.as_deref().map_or((false, false), |sp| {
            let act = sp.cold.active_mask;
            let hand = &sp.cold.hands[me as usize];
            let has_offered = |id: SpellId| -> bool {
                sp.cold.offered.is_some_and(|p| p.contains(id))
            };
            let wc = (act & SpellId::WingClip.bit()) != 0
                && (hand[SpellId::WingClip.index()] > 0 || has_offered(SpellId::WingClip));
            let sticky_card = (act & SpellId::Sticky.bit()) != 0
                && (hand[SpellId::Sticky.index()] > 0 || has_offered(SpellId::Sticky));
            let sticky_unit =
                sp.has_any_dur && cells(friends).any(|f| sp.unit_durs[f as usize].has_sticky());
            (wc, sticky_card || sticky_unit)
        });
    let mut allows_immutable = [true; NUM_TERRAINS];
    allows_immutable[TerrainKind::Flood.index()] = !has_wing_clip;
    allows_immutable[TerrainKind::Earthquake.index()] = !has_wing_clip && !has_friendly_sticky;

    let enemies = base.side_bb(1 - me);
    for e in cells(enemies) {
        let mut near_mask = 0u8;
        for &(ti, h) in &active_list[..n_active] {
            let bit_i = 1u8 << ti;
            if (rel & bit_i) == 0 && dist(e, h) <= max_disp_r {
                near_mask |= bit_i;
            }
        }
        if near_mask == 0 {
            continue;
        }
        let eff = base.effective_stats_at(e);
        let unst = base.unsticky_stats_at(e);
        if eff.necromancer || unst.necromancer {
            continue;
        }
        if base.damage_on(e) == 0
            && (eff.defense.max(unst.defense) <= 1 || base.is_force_backed(e))
        {
            continue;
        }
        for &(ti, _) in &active_list[..n_active] {
            let bit_i = 1u8 << ti;
            if (near_mask & bit_i) == 0 {
                continue;
            }
            let kind = TerrainKind::ALL[ti as usize];
            if allows_immutable[ti as usize] && kind.allows(&eff) && kind.allows(&unst) {
                continue;
            }
            rel |= bit_i;
            if rel == active_mask {
                return rel;
            }
        }
    }
    rel
}

/// Exact clearing-schedule relevance bitmask (`bits 0..4` = `TerrainKind::ALL`) for
/// `try_cleared_masks`: starts from `combat_rel = relevant_combat_terrain_mask(base)`, and
/// when `combat_rel != 0`, `>= 2` terrains are active, and at least one terrain relocation op
/// (`Native` / `MatchingSpell` / `Terraform`) exists, also includes any active terrain `h` that
/// could be vacated (`Normalize` / relocated) to open an `is_empty_plain` relocation destination
/// `target2` within `dist(f, h) <= max_spd + 1` of a friendly unit (regardless of `kind.allows`)
/// or within `Terraform` anchor range of an enemy (`dist(e, h) <= 1`, or `<= 7` with disp spells).
pub(crate) fn relevant_clear_mask(
    base: &MinionsState,
    info: &TerrainClearInfo,
    combat_rel: u8,
) -> u8 {
    if combat_rel == 0 || !base.spells_enabled {
        return 0;
    }
    let has_reloc_op = info.native_mask != 0
        || info.c_terraform > 0
        || info.c_terrain_spell.iter().any(|&c| c > 0);
    if info.t0_mask.count_ones() < 2 || !has_reloc_op {
        return combat_rel;
    }
    let terrains = base.terrains();
    let mut rem_list = [(0u8, 0u8); NUM_TERRAINS];
    let mut n_rem = 0usize;
    let mut rem_mask = 0u8;
    for (i, &h) in terrains.iter().enumerate() {
        let bit_i = 1u8 << i;
        if h != NO_CELL && (h as usize) < NUM_CELLS && (combat_rel & bit_i) == 0 {
            rem_list[n_rem] = (i as u8, h);
            n_rem += 1;
            rem_mask |= bit_i;
        }
    }
    if n_rem == 0 {
        return combat_rel;
    }
    let me = base.side;
    let friends = base.side_bb(me);
    let mut rel = combat_rel;
    let target_mask = combat_rel | rem_mask;
    for f in cells(friends) {
        let eff = base.effective_stats_at(f);
        let unst = base.unsticky_stats_at(f);
        let lim = u32::from(eff.speed.max(unst.speed)) + 1;
        for &(ti, h) in &rem_list[..n_rem] {
            let bit_i = 1u8 << ti;
            if (rel & bit_i) == 0 && dist(f, h) <= lim {
                rel |= bit_i;
                if rel == target_mask {
                    return rel;
                }
            }
        }
    }
    if info.c_terraform > 0 {
        let enemies = base.side_bb(1 - me);
        let enemy_r: u32 = 1 + max_disp_radius_for_state(base);
        for e in cells(enemies) {
            for &(ti, h) in &rem_list[..n_rem] {
                let bit_i = 1u8 << ti;
                if (rel & bit_i) == 0 && dist(e, h) <= enemy_r {
                    rel |= bit_i;
                    if rel == target_mask {
                        return rel;
                    }
                }
            }
        }
    }
    rel
}

/// Active terrains of `s` with terrains outside `relevant_combat_terrain_mask(s)` set to `NO_CELL`.
#[inline]
fn stripped_terrains_of(s: &MinionsState) -> [u8; NUM_TERRAINS] {
    let mut terrains = s.terrains();
    if !s.spells_enabled || s.terrains_bb() == 0 {
        return terrains;
    }
    let rel = relevant_combat_terrain_mask(s);
    for (i, t) in terrains.iter_mut().enumerate() {
        if *t != NO_CELL && (rel & (1u8 << i)) == 0 {
            *t = NO_CELL;
        }
    }
    terrains
}

/// Fast O(F + E) `SpellHallBound` pre-reject on a static board `s` (`clearable_masks = 1`)
/// before invoking SAT / `attack_part_combat_only`.
fn quick_hall_reject_spec(s: &MinionsState, spec: &TurnSpec) -> bool {
    if s.side != 0 {
        return false;
    }
    let mut dec_buf = [0u8; NUM_CELLS];
    let mut n_dec = 0usize;
    for f in cells(s.side_bb(0)) {
        if spec.moves[f as usize] != NO_MOVE {
            dec_buf[n_dec] = f;
            n_dec += 1;
        }
    }
    !spell_hall_feasible_spec(s, spec, &dec_buf[..n_dec], 0, 1)
}

/// Hard per-call cap on distinct cold CaDiCaL solver builds inside `terrain_solve`
/// (`has_valid_reloc_schedule` / `try_cleared_masks`) for partial (`has_open`) decision queries.
/// Wave 9 (`#352` Item 3): set to `0` so partial terrain queries route through pure-Rust
/// `direct_spell_dp::try_solve_direct` and return `Unknown`/`Undecided` on `EscalateToSat` instead
/// of constructing/dropping throwaway 25-MB per-mask C++ `TurnSat` solvers. Complete (`!has_open`)
/// queries use `ColdSatBudget::unlimited()` to preserve exact realization (`finish_moves_fail == 0`).
pub(crate) const MAX_TERRAIN_COLD_SAT_BUILDS: u64 = 0;

/// Per-mask node cap for `search_reloc_perm` on partial (`query_has_open`) queries.
/// Complete queries (`!query_has_open` / `query_opt.is_none()`) remain unbounded (`usize::MAX`).
const MAX_PARTIAL_RELOC_NODES: usize = 24;

/// Maximum entries in `TerrainClearCtx::failed_cleared_complete` negative memo.
const MAX_FAILED_CLEARED_COMPLETE: usize = 4096;

#[cfg(test)]
thread_local! {
    static TEST_COLD_SAT_CAP: Cell<Option<u64>> = const { Cell::new(None) };
}

#[inline]
fn terrain_cold_sat_cap() -> u64 {
    #[cfg(test)]
    if let Some(cap) = TEST_COLD_SAT_CAP.with(Cell::get) {
        return cap;
    }
    MAX_TERRAIN_COLD_SAT_BUILDS
}

#[inline]
fn query_has_open(q: &Query) -> bool {
    q.dest.iter().any(|d| matches!(d, DestCommit::Open))
        || q.fate.iter().any(|f| matches!(f, Fate::Open))
}

struct ColdSatBudget {
    cap: u64,
    used: u64,
    hit: bool,
}

impl ColdSatBudget {
    #[inline]
    fn new(cap: u64) -> Self {
        Self {
            cap,
            used: 0,
            hit: false,
        }
    }

    #[inline]
    fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    #[inline]
    fn for_query(q: &Query) -> Self {
        if query_has_open(q) {
            Self::new(terrain_cold_sat_cap())
        } else {
            Self::unlimited()
        }
    }

    #[inline]
    fn is_warm_for(&self, s: &MinionsState) -> bool {
        if has_combat_spells(s) {
            has_cached_spell_sat(s)
        } else {
            has_cached_pure_sat(s)
        }
    }

    #[inline]
    fn allow_sat_for(&mut self, s: &MinionsState) -> bool {
        if self.cap == u64::MAX {
            return true;
        }
        if self.cap == 0 {
            self.hit = true;
            return false;
        }
        if self.used < self.cap || self.is_warm_for(s) {
            return true;
        }
        self.hit = true;
        false
    }

    #[inline]
    fn record_since(&mut self, builds_before: u64) {
        let delta = sat_solver_builds().saturating_sub(builds_before);
        self.used = self.used.saturating_add(delta);
    }
}

/// Tri-state outcome of causal terrain relocation schedule search (`#244`).
/// Distinguishes proven infeasibility (`Impossible`) from cold-SAT budget exhaustion (`Unknown`),
/// so callers never turn a budget cap into a false refutation or nogood.
#[derive(Clone, Debug)]
pub enum RelocScheduleVerdict {
    Found(TerrainRelocSchedule),
    Impossible,
    Unknown,
}

enum StaticTerrainPlanResult {
    /// Verified legal combat witness on `s_m`.
    Found(Plan),
    /// Exact refutation of the FULL query `q` on `s_m` (including open friends & displacements).
    RefutedExact,
    /// Exact refutation of static 0-disp combat (`direct_spell_dp` proved 0-disp UNSAT,
    /// `!has_unencoded_midturn_state`), so displacement may still rescue via `disp_tier3`.
    RefutedStaticZeroDisp,
    /// Single-spec / greedy realization failed (only proves refutation when `!has_open && !disp_may_help`).
    GreedyFailed,
    /// Unknown / escalated / cold-SAT-capped -> caller must return `Verdict::Undecided`.
    Unknown,
}

enum DirectQueryOutcome {
    Witness(Plan),
    RefutedFull,
    RefutedStaticZeroDisp,
    Escalate,
}

/// True iff `s` carries mid-turn spell state (`repeat_spell`, `force_backed`, `crit_stacks`, or
/// pre-existing enemy `ImpendingDoom`) where a `direct_spell_dp` refutation must conservatively
/// escalate rather than hard-reject.
#[inline]
fn has_enemy_damage(s: &MinionsState) -> bool {
    let opp = 1 - s.side;
    cells(s.side_bb(opp)).any(|e| s.damage_on(e) != 0)
}

#[inline]
fn has_unencoded_midturn_state(s: &MinionsState) -> bool {
    let Some(sp) = s.spells.as_deref() else {
        return false;
    };
    if sp.repeat_spell || sp.force_backed != 0 || sp.crit_stacks.iter().any(|&c| c > 0) {
        return true;
    }
    if sp.has_any_dur {
        for e in cells(s.side_bb(1 - s.side)) {
            if sp.unit_durs[e as usize].doom_count() > 0 {
                return true;
            }
        }
    }
    false
}

#[inline]
fn query_has_enemy_necro_kill(root: &Root, q: &Query) -> bool {
    let s = &root.base;
    let opp = 1 - s.side;
    root.enemies
        .iter()
        .enumerate()
        .any(|(ei, e)| q.fate[ei] == Fate::Kill && s.stats_for(opp, e.unit).necromancer)
}

#[inline]
fn spec_has_enemy_necro_kill(s: &MinionsState, spec: &TurnSpec) -> bool {
    let opp = 1 - s.side;
    cells(s.side_bb(opp)).any(|e| {
        spec.targets[e as usize] == TARGET_KILL
            && s.piece_at(e)
                .is_some_and(|(sd, u)| s.stats_for(sd, u).necromancer)
    })
}

/// Convert a [`Query`] into [`Fix`] assumptions for `direct_spell_dp::try_solve_direct`.
/// Returns `None` iff a committed friend move/exile is structurally impossible.
fn query_to_fixes(root: &Root, q: &Query) -> Option<Vec<Fix>> {
    let s = &root.base;
    let me = s.side;
    let mut fixes = Vec::with_capacity(root.friends.len() + root.enemies.len());
    for (ei, e) in root.enemies.iter().enumerate() {
        match q.fate[ei] {
            Fate::Open => {}
            Fate::Stay => fixes.push(Fix::Fate {
                cell: e.cell,
                t: TARGET_STAY,
            }),
            Fate::Kill => fixes.push(Fix::Fate {
                cell: e.cell,
                t: TARGET_KILL,
            }),
            Fate::Unsummon => fixes.push(Fix::Fate {
                cell: e.cell,
                t: TARGET_UNSUMMON,
            }),
        }
    }
    for (fi, f) in root.friends.iter().enumerate() {
        match q.dest[fi] {
            DestCommit::Open => {}
            DestCommit::At(c) => {
                let k = offset_index(f.cell, c)?;
                fixes.push(Fix::Move { cell: f.cell, k });
            }
            DestCommit::Exiled => {
                if s.stats_for(me, f.unit).necromancer {
                    return None;
                }
                fixes.push(Fix::Move {
                    cell: f.cell,
                    k: MOVE_EXILE,
                });
            }
        }
    }
    Some(fixes)
}

/// Build rotated (`side == 0`) [`Fix`] assumptions for a `side == 1` `(root, q)` pair.
fn rotate_fixes_from_query(root: &Root, q: &Query) -> Option<Vec<Fix>> {
    let s = &root.base;
    let me = s.side;
    let mut fixes = Vec::with_capacity(root.friends.len() + root.enemies.len());
    for (ei, e) in root.enemies.iter().enumerate() {
        let rc = rot(e.cell as usize) as u8;
        match q.fate[ei] {
            Fate::Open => {}
            Fate::Stay => fixes.push(Fix::Fate {
                cell: rc,
                t: TARGET_STAY,
            }),
            Fate::Kill => fixes.push(Fix::Fate {
                cell: rc,
                t: TARGET_KILL,
            }),
            Fate::Unsummon => fixes.push(Fix::Fate {
                cell: rc,
                t: TARGET_UNSUMMON,
            }),
        }
    }
    for (fi, f) in root.friends.iter().enumerate() {
        let rf = rot(f.cell as usize) as u8;
        match q.dest[fi] {
            DestCommit::Open => {}
            DestCommit::At(c) => {
                let rd = rot(c as usize) as u8;
                let k = offset_index(rf, rd)?;
                fixes.push(Fix::Move { cell: rf, k });
            }
            DestCommit::Exiled => {
                if s.stats_for(me, f.unit).necromancer {
                    return None;
                }
                fixes.push(Fix::Move {
                    cell: rf,
                    k: MOVE_EXILE,
                });
            }
        }
    }
    Some(fixes)
}

fn plan_spec_matches_query(root: &Root, q: &Query, spec: &TurnSpec) -> bool {
    for (ei, e) in root.enemies.iter().enumerate() {
        let got = spec.targets[e.cell as usize];
        match q.fate[ei] {
            Fate::Open => {}
            Fate::Stay if got != TARGET_STAY => return false,
            Fate::Kill if got != TARGET_KILL => return false,
            Fate::Unsummon if got != TARGET_UNSUMMON => return false,
            _ => {}
        }
    }
    for (fi, f) in root.friends.iter().enumerate() {
        let got = match spec.moves[f.cell as usize] {
            NO_MOVE => 0,
            k => k,
        };
        match q.dest[fi] {
            DestCommit::Open => {}
            DestCommit::Exiled if got != MOVE_EXILE => return false,
            DestCommit::At(c) => {
                let Some(want) = offset_index(f.cell, c) else {
                    return false;
                };
                if got != want {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn replay_direct_order(
    base: &MinionsState,
    order: &[MinionsMove],
) -> Option<(MinionsState, Vec<MinionsMove>, bool)> {
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    let mut cur = base.clone();
    let mut acts = Vec::with_capacity(order.len());
    for &mv in order {
        let reset = (!start_post_reset && cur.post_reset_same_turn) || cur.scores != start_scores;
        if cur.winner != 0 || reset {
            break;
        }
        if matches!(mv, MinionsMove::EndPhase) {
            break;
        }
        if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } = mv {
            if cur.piece_at(to).is_none_or(|(sd, _)| sd == cur.side) {
                continue;
            }
        }
        if !Minions::is_legal(&cur, &mv) {
            return None;
        }
        cur.apply_in_place(&mv);
        acts.push(mv);
    }
    let won = cur.winner != 0
        || (!start_post_reset && cur.post_reset_same_turn)
        || cur.scores != start_scores;
    Some((cur, acts, won))
}

#[cfg(test)]
thread_local! {
    static TERRAIN_FORCE_LEGACY_DISP_ORDER: Cell<bool> = const { Cell::new(false) };
    static TERRAIN_FORCE_LEGACY_RELAXED_SKIP: Cell<bool> = const { Cell::new(false) };
    static TL_SZD_EARLY_UNDECIDED_HITS: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn terrain_legacy_disp_order() -> bool {
    #[cfg(test)]
    {
        TERRAIN_FORCE_LEGACY_DISP_ORDER.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[inline]
fn terrain_legacy_relaxed_skip() -> bool {
    #[cfg(test)]
    {
        TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Pure-Rust `direct_spell_dp::try_solve_direct_with_disp` probe on static board `root.base` for
/// query `q` (must be called under `TerrainSolveGuard` so remaining terrains are treated as fixed).
/// Preserves the 4-way distinction between `RefutedFull` and `RefutedStaticZeroDisp`.
fn try_direct_on_query(root: &Root, q: &Query, q_fixes: &[Fix]) -> DirectQueryOutcome {
    let s = &root.base;
    if !s.spells_enabled || !direct_spell_dp_enabled() || query_has_enemy_necro_kill(root, q) {
        return DirectQueryOutcome::Escalate;
    }
    if s.side == 0 {
        return match try_solve_direct_with_disp(s, q_fixes) {
            (DirectResult::Witness(spec, order), _) => {
                if let Some((end, actions, won)) = replay_direct_order(s, &order) {
                    if (won || sat_verify(s, &spec, &actions).is_ok())
                        && plan_spec_matches_query(root, q, &spec)
                    {
                        return DirectQueryOutcome::Witness(Plan {
                            actions,
                            spec,
                            won,
                            end,
                        });
                    }
                }
                DirectQueryOutcome::Escalate
            }
            (DirectResult::Refuted(_), disp_ex) => {
                if !has_unencoded_midturn_state(s) {
                    if disp_ex {
                        DirectQueryOutcome::RefutedFull
                    } else {
                        DirectQueryOutcome::RefutedStaticZeroDisp
                    }
                } else {
                    DirectQueryOutcome::Escalate
                }
            }
            (DirectResult::EscalateToSat, _) => DirectQueryOutcome::Escalate,
        };
    }

    let Some(rot_fixes) = rotate_fixes_from_query(root, q) else {
        return DirectQueryOutcome::RefutedFull;
    };
    let s_rot = s.rotated();
    match try_solve_direct_with_disp(&s_rot, &rot_fixes) {
        (DirectResult::Witness(spec_r, order_r), _) => {
            if let Some((end_r, acts_r, won)) = replay_direct_order(&s_rot, &order_r) {
                if won || sat_verify(&s_rot, &spec_r, &acts_r).is_ok() {
                    let spec = spec_r.rotated();
                    let actions: Vec<MinionsMove> =
                        acts_r.iter().map(MinionsMove::rotated).collect();
                    let end = end_r.rotated();
                    if verify_actions_legal(s, &actions) && plan_spec_matches_query(root, q, &spec)
                    {
                        return DirectQueryOutcome::Witness(Plan {
                            actions,
                            spec,
                            won,
                            end,
                        });
                    }
                }
            }
            DirectQueryOutcome::Escalate
        }
        (DirectResult::Refuted(_), disp_ex) => {
            if !has_unencoded_midturn_state(&s_rot) {
                if disp_ex {
                    DirectQueryOutcome::RefutedFull
                } else {
                    DirectQueryOutcome::RefutedStaticZeroDisp
                }
            } else {
                DirectQueryOutcome::Escalate
            }
        }
        (DirectResult::EscalateToSat, _) => DirectQueryOutcome::Escalate,
    }
}

fn spec_matches_rem_spec(s_fin: &MinionsState, w: &TurnSpec, rem_spec: &TurnSpec) -> bool {
    for f in cells(s_fin.side_bb(0)) {
        let want = match rem_spec.moves[f as usize] {
            NO_MOVE => 0,
            k => k,
        };
        let got = match w.moves[f as usize] {
            NO_MOVE => 0,
            k => k,
        };
        if got != want {
            return false;
        }
    }
    for e in cells(s_fin.side_bb(1)) {
        if w.targets[e as usize] != rem_spec.targets[e as usize] {
            return false;
        }
    }
    true
}

enum PostTerrainCombatResult {
    Ok(MinionsState, Vec<MinionsMove>),
    Failed,
    BudgetCapped,
}

/// True iff `s` has no mid-turn enemy damage / `CriticalHit` / `last_attack_target` /
/// `force_backed`, making `legal::check_exile(s, ...)` a 100% sound zero-CaDiCaL relaxation
/// (friendly `MOVED`/`ATTACKED`/`EXHAUSTED` flags only restrict actions, so any `Reject` is
/// exact and any `Accept` is replay-verified step-by-step via `Minions::is_legal`).
fn no_midturn_enemy_state(s: &MinionsState) -> bool {
    let enemies = s.side_bb(1 - s.side);
    for e in cells(enemies) {
        if s.damage_on(e) != 0 {
            return false;
        }
    }
    if let Some(sp) = s.spells.as_deref() {
        if sp.force_backed != 0 {
            return false;
        }
        for e in cells(enemies) {
            if sp.crit_stacks[e as usize] != 0 {
                return false;
            }
        }
        if sp.last_attack_target.iter().any(|&c| c != NO_CELL) {
            return false;
        }
    }
    true
}

/// Exact collision-safe combat/spell/hand snapshot of a `MinionsState` (with optional
/// stripping of combat-irrelevant terrains) for `failed_leaves` and `RelocSearchMemo`.
#[derive(Clone, PartialEq, Eq)]
struct CombatSpellSnapshot {
    mana: i8,
    inf_mana: bool,
    has_any_dur: bool,
    turn_spawn_grant: Bb,
    terrains: [u8; NUM_TERRAINS],
    blockades: [Bb; 2],
    terrain_necro_just_picked: bool,
    repeat_spell: bool,
    force_backed: Bb,
    active_mask: u64,
    my_hand: [u8; NUM_SPELLS],
    occ_cells: Vec<(u8, u16, u8, u8, UnitDur)>,
}

#[derive(Clone, PartialEq, Eq)]
struct CombatBoardSnapshot {
    cells: [u8; NUM_CELLS],
    pstate: [u8; NUM_CELLS],
    side: u8,
    phase: u8,
    winner: u8,
    graveyards: Bb,
    water: Bb,
    scores: [u8; 2],
    points_to_win: u8,
    spawn_locked: bool,
    post_reset_same_turn: bool,
    necro_pick_pending: [bool; 2],
    opp_reinf: [u8; NUM_BUYABLE],
    necros: [NecroSpec; 2],
    avail: [u32; 2],
    roster_hash64: u64,
    spells_enabled: bool,
    spells: Option<CombatSpellSnapshot>,
}

impl CombatBoardSnapshot {
    fn from_state(s: &MinionsState, strip_irrelevant_terrains: bool) -> Self {
        let terrains_override = if strip_irrelevant_terrains {
            Some(stripped_terrains_of(s))
        } else {
            None
        };
        Self::from_state_with_terrains(s, terrains_override)
    }

    fn from_state_with_terrains(
        s: &MinionsState,
        terrains_override: Option<[u8; NUM_TERRAINS]>,
    ) -> Self {
        let spells = s.spells.as_deref().map(|sp| {
            let terrains = terrains_override.unwrap_or(sp.terrains);
            let occ = s.side_bb(0) | s.side_bb(1);
            let mut occ_cells = Vec::new();
            for c in cells(occ) {
                let ci = c as usize;
                let dmg_hi = sp.dmg_hi[ci];
                let crit = sp.crit_stacks[ci];
                let last_att = sp.last_attack_target[ci];
                let dur = if sp.has_any_dur {
                    sp.unit_durs[ci]
                } else {
                    UnitDur::default()
                };
                if dmg_hi != 0 || crit != 0 || last_att != NO_CELL || !dur.is_empty() {
                    occ_cells.push((c, dmg_hi, crit, last_att, dur));
                }
            }
            CombatSpellSnapshot {
                mana: sp.mana,
                inf_mana: sp.inf_mana,
                has_any_dur: sp.has_any_dur,
                turn_spawn_grant: sp.turn_spawn_grant,
                terrains,
                blockades: sp.blockades,
                terrain_necro_just_picked: sp.terrain_necro_just_picked[s.side as usize],
                repeat_spell: sp.repeat_spell,
                force_backed: sp.force_backed,
                active_mask: sp.cold.active_mask,
                my_hand: sp.cold.hands[s.side as usize],
                occ_cells,
            }
        });
        Self {
            cells: s.cells,
            pstate: s.pstate,
            side: s.side,
            phase: s.phase,
            winner: s.winner,
            graveyards: s.graveyards,
            water: s.water,
            scores: s.scores,
            points_to_win: s.points_to_win,
            spawn_locked: s.spawn_locked,
            post_reset_same_turn: s.post_reset_same_turn,
            necro_pick_pending: s.necro_pick_pending,
            opp_reinf: s.reinforcements[(1 - s.side) as usize],
            necros: s.necros,
            avail: s.avail,
            roster_hash64: s.roster.hash64,
            spells_enabled: s.spells_enabled,
            spells,
        }
    }
}

/// Collision-safe leaf key for `failed_leaves`: verifies exact board/hand/spec equality on hit.
#[derive(Clone, PartialEq, Eq)]
struct ExactLeafKey {
    hash: u128,
    moves: [u8; NUM_CELLS],
    targets: [u8; NUM_CELLS],
    board: CombatBoardSnapshot,
}

impl Hash for ExactLeafKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

impl ExactLeafKey {
    #[inline]
    fn new(s: &MinionsState, spec: &TurnSpec) -> Self {
        let terrains = stripped_terrains_for_spec(s, spec);
        let bh = stripped_combat_board_hash_for_terrains(s, terrains);
        let hk = combat_spell_hand_key(s);
        let sh = combat_spec_hash(spec);
        let (mut a, mut b) = mix_u128(0xcbf29ce484222325, 0x9e3779b97f4a7c15, bh as u64);
        (a, b) = mix_u128(a, b, (bh >> 64) as u64);
        (a, b) = mix_u128(a, b, hk as u64);
        (a, b) = mix_u128(a, b, (hk >> 64) as u64);
        (a, b) = mix_u128(a, b, sh as u64);
        (a, b) = mix_u128(a, b, (sh >> 64) as u64);
        Self {
            hash: finish_u128(a, b),
            moves: spec.moves,
            targets: spec.targets,
            board: CombatBoardSnapshot::from_state_with_terrains(s, Some(terrains)),
        }
    }
}

/// Collision-safe per-`TerrainClearCtx` negative memo key for `try_build_static_terrain_plan`:
/// within one `TerrainClearCtx`, `ctx.base` is fixed and only `stripped_terrains` + `spec` vary.
#[derive(Clone, PartialEq, Eq, Hash)]
struct StaticSpecKey {
    terrains: [u8; NUM_TERRAINS],
    moves: [u8; NUM_CELLS],
    targets: [u8; NUM_CELLS],
}

/// Outcome of single-entry complete-spec combat realization via `spell_combat_complete_with_disp`
/// (Wave 10 Fix 2A+2B: runs `direct_spell_dp` AT MOST ONCE, skips C++ `TurnSat` on BOTH
/// `RefutedFull` AND `RefutedStaticZeroDisp`, and builds AT MOST ONE cached `TurnSat` on
/// `EscalateToSat` — `pure_sat_complete` if `!has_combat_spells`, `spell_sat_complete` otherwise).
enum CompleteSingleSatOutcome {
    /// Verified legal combat witness (`actions`, `spec`, `won`, `end`).
    Witness(Plan),
    /// Proven UNSAT across ALL static + displacement combat paths (`disp_exhausted == true`,
    /// `!has_unencoded_midturn_state`).
    RefutedFull,
    /// Proven UNSAT for static 0-disp combat (`disp_exhausted == false`,
    /// `!has_unencoded_midturn_state`): displacement may still rescue the query.
    RefutedStaticZeroDisp,
    /// SAT returned `Unknown`, witness replay/verify failed, or `has_unencoded_midturn_state`.
    Unresolved,
}

#[inline]
fn spec_to_fixes_canon(s: &MinionsState, spec: &TurnSpec) -> Vec<Fix> {
    debug_assert_eq!(s.side, 0);
    let mut fixes = Vec::with_capacity(16);
    for f in cells(s.side_bb(0)) {
        let k = match spec.moves[f as usize] {
            NO_MOVE => 0,
            k => k,
        };
        fixes.push(Fix::Move { cell: f, k });
    }
    for e in cells(s.side_bb(1)) {
        fixes.push(Fix::Fate {
            cell: e,
            t: spec.targets[e as usize],
        });
    }
    fixes
}

/// Single-entry complete-spec realization on canonical (`side == 0`) board `s` via
/// `spell_combat_complete_with_disp`. Never builds both `pure_sat` and `spell_sat`, and builds
/// `0` C++ `TurnSat`s on `Witness`, `RefutedFull`, and `RefutedStaticZeroDisp`.
fn complete_combat_single_sat_canon(s: &MinionsState, fixes: &[Fix]) -> CompleteSingleSatOutcome {
    debug_assert_eq!(s.side, 0);
    if has_unencoded_midturn_state(s) {
        return CompleteSingleSatOutcome::Unresolved;
    }
    let (sat_res, disp_ex) = spell_combat_complete_with_disp(s, fixes);
    match sat_res {
        SatResult::Witness(spec, order) => {
            if let Some((end, actions, won)) = replay_direct_order(s, &order) {
                if won || sat_verify(s, &spec, &actions).is_ok() {
                    return CompleteSingleSatOutcome::Witness(Plan {
                        actions,
                        spec,
                        won,
                        end,
                    });
                }
            }
            CompleteSingleSatOutcome::Unresolved
        }
        SatResult::Refuted(_) => {
            if disp_ex {
                CompleteSingleSatOutcome::RefutedFull
            } else {
                CompleteSingleSatOutcome::RefutedStaticZeroDisp
            }
        }
        SatResult::Unknown => CompleteSingleSatOutcome::Unresolved,
    }
}

/// Direct cached SAT-only completion after `try_direct_on_query` has ALREADY returned `Escalate`
/// on `(root, q, q_fixes)` (avoids running `direct_spell_dp` a second time).
fn complete_combat_sat_only_canon(s: &MinionsState, fixes: &[Fix]) -> CompleteSingleSatOutcome {
    debug_assert_eq!(s.side, 0);
    if has_unencoded_midturn_state(s) {
        return CompleteSingleSatOutcome::Unresolved;
    }
    match spell_sat_complete(s, fixes) {
        SatResult::Witness(spec, order) => {
            if let Some((end, actions, won)) = replay_direct_order(s, &order) {
                if won || sat_verify(s, &spec, &actions).is_ok() {
                    return CompleteSingleSatOutcome::Witness(Plan {
                        actions,
                        spec,
                        won,
                        end,
                    });
                }
            }
            CompleteSingleSatOutcome::Unresolved
        }
        SatResult::Refuted(_) => {
            if !has_disp_spells(s) {
                CompleteSingleSatOutcome::RefutedFull
            } else {
                CompleteSingleSatOutcome::RefutedStaticZeroDisp
            }
        }
        SatResult::Unknown => CompleteSingleSatOutcome::Unresolved,
    }
}

fn complete_combat_sat_only_query(
    root: &Root,
    q: &Query,
    q_fixes: &[Fix],
) -> CompleteSingleSatOutcome {
    let s = &root.base;
    if s.side == 0 {
        return match complete_combat_sat_only_canon(s, q_fixes) {
            CompleteSingleSatOutcome::Witness(plan) => {
                if plan_spec_matches_query(root, q, &plan.spec) {
                    CompleteSingleSatOutcome::Witness(plan)
                } else {
                    CompleteSingleSatOutcome::Unresolved
                }
            }
            other => other,
        };
    }
    let Some(rot_fixes) = rotate_fixes_from_query(root, q) else {
        return CompleteSingleSatOutcome::RefutedFull;
    };
    let s_rot = s.rotated();
    match complete_combat_sat_only_canon(&s_rot, &rot_fixes) {
        CompleteSingleSatOutcome::Witness(plan_r) => {
            let spec = plan_r.spec.rotated();
            let actions: Vec<MinionsMove> =
                plan_r.actions.iter().map(MinionsMove::rotated).collect();
            let end = plan_r.end.rotated();
            if verify_actions_legal(s, &actions) && plan_spec_matches_query(root, q, &spec) {
                CompleteSingleSatOutcome::Witness(Plan {
                    actions,
                    spec,
                    won: plan_r.won,
                    end,
                })
            } else {
                CompleteSingleSatOutcome::Unresolved
            }
        }
        other => other,
    }
}

/// Single-entry complete-spec realization for `(root, q)` (handles both `side == 0` and
/// `side == 1` via 180-degree rotation).
fn complete_combat_single_sat_query(
    root: &Root,
    q: &Query,
    q_fixes: &[Fix],
) -> CompleteSingleSatOutcome {
    let s = &root.base;
    if s.side == 0 {
        return match complete_combat_single_sat_canon(s, q_fixes) {
            CompleteSingleSatOutcome::Witness(plan) => {
                if plan_spec_matches_query(root, q, &plan.spec) {
                    CompleteSingleSatOutcome::Witness(plan)
                } else {
                    CompleteSingleSatOutcome::Unresolved
                }
            }
            other => other,
        };
    }
    let Some(rot_fixes) = rotate_fixes_from_query(root, q) else {
        return CompleteSingleSatOutcome::RefutedFull;
    };
    let s_rot = s.rotated();
    match complete_combat_single_sat_canon(&s_rot, &rot_fixes) {
        CompleteSingleSatOutcome::Witness(plan_r) => {
            let spec = plan_r.spec.rotated();
            let actions: Vec<MinionsMove> =
                plan_r.actions.iter().map(MinionsMove::rotated).collect();
            let end = plan_r.end.rotated();
            if verify_actions_legal(s, &actions) && plan_spec_matches_query(root, q, &spec) {
                CompleteSingleSatOutcome::Witness(Plan {
                    actions,
                    spec,
                    won: plan_r.won,
                    end,
                })
            } else {
                CompleteSingleSatOutcome::Unresolved
            }
        }
        other => other,
    }
}

/// Single-entry complete-spec realization for an arbitrary complete `spec` on `root.base`
/// (used when a partial query with a non-zero test cold-SAT cap falls through on its greedy `spec`).
fn complete_combat_single_sat_spec(
    root: &Root,
    q: &Query,
    spec: &TurnSpec,
) -> CompleteSingleSatOutcome {
    let s = &root.base;
    if s.side == 0 {
        let fixes = spec_to_fixes_canon(s, spec);
        return match complete_combat_single_sat_canon(s, &fixes) {
            CompleteSingleSatOutcome::Witness(plan) => {
                if plan_spec_matches_query(root, q, &plan.spec) {
                    CompleteSingleSatOutcome::Witness(plan)
                } else {
                    CompleteSingleSatOutcome::Unresolved
                }
            }
            other => other,
        };
    }
    let s_rot = s.rotated();
    let spec_rot = spec.rotated();
    let rot_fixes = spec_to_fixes_canon(&s_rot, &spec_rot);
    match complete_combat_single_sat_canon(&s_rot, &rot_fixes) {
        CompleteSingleSatOutcome::Witness(plan_r) => {
            let spec_out = plan_r.spec.rotated();
            let actions: Vec<MinionsMove> =
                plan_r.actions.iter().map(MinionsMove::rotated).collect();
            let end = plan_r.end.rotated();
            if verify_actions_legal(s, &actions) && plan_spec_matches_query(root, q, &spec_out) {
                CompleteSingleSatOutcome::Witness(Plan {
                    actions,
                    spec: spec_out,
                    won: plan_r.won,
                    end,
                })
            } else {
                CompleteSingleSatOutcome::Unresolved
            }
        }
        other => other,
    }
}

fn verify_static_plan_actions(
    root: &Root,
    q: &Query,
    spec: TurnSpec,
    end: MinionsState,
    actions: Vec<MinionsMove>,
) -> Option<Plan> {
    let s = &root.base;
    let me = s.side;
    if !verify_actions_legal(s, &actions) {
        return None;
    }
    let won = end.winner != 0
        || (!s.post_reset_same_turn && end.post_reset_same_turn)
        || end.scores != s.scores;
    if !won {
        for (ei, e) in root.enemies.iter().enumerate() {
            match q.fate[ei] {
                Fate::Kill | Fate::Unsummon
                    if end.piece_at(e.cell).is_some_and(|(sd, _)| sd != me) =>
                {
                    return None;
                }
                Fate::Stay if end.piece_at(e.cell).is_none() => {
                    return None;
                }
                _ => {}
            }
        }
        for (fi, f) in root.friends.iter().enumerate() {
            if let DestCommit::At(c) = q.dest[fi] {
                if end.piece_at(c) != Some((me, f.unit)) {
                    return None;
                }
            }
        }
    }
    Some(Plan {
        actions,
        spec,
        won,
        end,
    })
}

/// Pure-Rust pre-filtered, stripped-board-deduplicated, and single-SAT-routed combat solver for
/// candidate post-terrain board `s_fin` (`side == 0`) against residual `rem_spec`.
fn solve_post_terrain_combat(
    s_fin: &MinionsState,
    rem_spec: &TurnSpec,
    failed_leaves: &mut HashSet<ExactLeafKey>,
    budget: &mut ColdSatBudget,
) -> PostTerrainCombatResult {
    let _terrain_guard = TerrainSolveGuard::enter();
    debug_assert_eq!(s_fin.side, 0);
    let midturn_unencoded = has_unencoded_midturn_state(s_fin);
    if !midturn_unencoded && quick_hall_reject_spec(s_fin, rem_spec) {
        return PostTerrainCombatResult::Failed;
    }
    let mut leaf_key_opt: Option<ExactLeafKey> = None;
    if !failed_leaves.is_empty() {
        let key = ExactLeafKey::new(s_fin, rem_spec);
        if failed_leaves.contains(&key) {
            return PostTerrainCombatResult::Failed;
        }
        leaf_key_opt = Some(key);
    }
    // 1. Zero-CaDiCaL fast canonical realizer (`realize_canonical_into`).
    if let Ok((end_state, rem_acts)) = attack_part_combat_only_fast(s_fin, rem_spec) {
        return PostTerrainCombatResult::Ok(end_state, rem_acts);
    }

    let enemy_necro_kill = spec_has_enemy_necro_kill(s_fin, rem_spec);

    // 2. Budget-capped (partial query) zero-CaDiCaL `try_solve_direct` probe before `legal_check`
    //    so partial queries (`cap == 0`) resolve/refute combat spells in pure Rust with 0 SAT builds.
    if budget.cap < u64::MAX
        && s_fin.spells_enabled
        && direct_spell_dp_enabled()
        && !enemy_necro_kill
    {
        let fixes = spec_to_fixes_canon(s_fin, rem_spec);
        match try_solve_direct(s_fin, &fixes) {
            DirectResult::Witness(w, order) => {
                if let Some((cur, acts, won)) = replay_direct_order(s_fin, &order) {
                    if won
                        || (sat_verify(s_fin, &w, &acts).is_ok()
                            && spec_matches_rem_spec(s_fin, &w, rem_spec))
                    {
                        return PostTerrainCombatResult::Ok(cur, acts);
                    }
                }
            }
            DirectResult::Refuted(_) if !midturn_unencoded => {
                failed_leaves.insert(leaf_key_opt.unwrap_or_else(|| ExactLeafKey::new(s_fin, rem_spec)));
                return PostTerrainCombatResult::Failed;
            }
            DirectResult::Refuted(_) | DirectResult::EscalateToSat => {}
        }
    }

    // 3. Zero-CaDiCaL pure-Rust `legal::check` pre-filter (sound relaxation whenever no
    //    mid-turn enemy damage/crit/B3/force_backed or unencoded mid-turn state is present;
    //    replay-verified on Accept, and handles `fpt_spell_lift` + `disp_tier3_search`).
    //    On complete queries with displacement spells + `direct_spell_dp`, defer `disp_tier3_search`
    //    until AFTER Step 4 (`complete_combat_single_sat_canon`) and run it as fallback on
    //    `RefutedStaticZeroDisp`/`Unresolved` (preserving 100% of verdicts).
    let verify_legal_acts = |mut acts: Vec<MinionsMove>| -> Option<(MinionsState, Vec<MinionsMove>)> {
        if matches!(acts.last(), Some(MinionsMove::EndPhase)) && !s_fin.spawn_locked {
            acts.pop();
        }
        let mut cur = s_fin.clone();
        for mv in &acts {
            if !Minions::is_legal(&cur, mv) {
                return None;
            }
            cur.apply_in_place(mv);
        }
        let won_or_reset = cur.winner != 0
            || (!s_fin.post_reset_same_turn && cur.post_reset_same_turn)
            || cur.scores != s_fin.scores;
        if won_or_reset {
            return Some((cur, acts));
        }
        let mut expected_survivors = 0u32;
        for f in cells(s_fin.side_bb(0)) {
            let Some((_, u)) = s_fin.piece_at(f) else {
                continue;
            };
            let k = rem_spec.moves[f as usize];
            if k == MOVE_EXILE {
                continue;
            }
            expected_survivors += 1;
            let dst = if k == NO_MOVE || k == 0 {
                f
            } else {
                move_dest_opt(f as usize, k)? as u8
            };
            if cur.piece_at(dst) != Some((0, u)) {
                return None;
            }
        }
        let enemies_ok = cells(s_fin.side_bb(1)).all(|e| {
            if rem_spec.targets[e as usize] == TARGET_STAY {
                cur.piece_at(e).is_some()
            } else {
                cur.piece_at(e).is_none()
            }
        });
        if enemies_ok && cur.side_bb(0).count_ones() == expected_survivors {
            Some((cur, acts))
        } else {
            None
        }
    };

    let can_run_legal_check = !midturn_unencoded && no_midturn_enemy_state(s_fin);
    let skip_upfront_legal_for_spells = can_run_legal_check
        && s_fin.spells_enabled
        && has_combat_spells(s_fin)
        && direct_spell_dp_enabled()
        && !enemy_necro_kill
        && (budget.cap == u64::MAX || !has_disp_spells(s_fin));
    let defer_disp_t3 = !terrain_legacy_disp_order()
        && can_run_legal_check
        && budget.cap == u64::MAX
        && s_fin.spells_enabled
        && has_disp_spells(s_fin)
        && direct_spell_dp_enabled()
        && !enemy_necro_kill
        && budget.allow_sat_for(s_fin);
    let mut fated_buf = [0u8; NUM_CELLS];
    let mut nf_cnt = 0usize;
    let mut moved_buf = [0u8; NUM_CELLS];
    let mut nm_cnt = 0usize;
    if can_run_legal_check && (!skip_upfront_legal_for_spells || defer_disp_t3) {
        for c in cells(s_fin.side_bb(1)) {
            fated_buf[nf_cnt] = c;
            nf_cnt += 1;
        }
        for c in cells(s_fin.side_bb(0)) {
            moved_buf[nm_cnt] = c;
            nm_cnt += 1;
        }
    }
    if can_run_legal_check && !skip_upfront_legal_for_spells {
        let fated = &fated_buf[..nf_cnt];
        let moved = &moved_buf[..nm_cnt];
        let lc_res = if defer_disp_t3 {
            check_no_disp_t3(s_fin, rem_spec, fated, moved)
        } else {
            legal_check(s_fin, rem_spec, fated, moved)
        };
        match lc_res {
            Some(Ok((_, acts))) => {
                if let Some((cur, verified_acts)) = verify_legal_acts(acts) {
                    return PostTerrainCombatResult::Ok(cur, verified_acts);
                }
            }
            Some(Err(_)) => {
                failed_leaves.insert(leaf_key_opt.unwrap_or_else(|| ExactLeafKey::new(s_fin, rem_spec)));
                return PostTerrainCombatResult::Failed;
            }
            None => {}
        }
    }
    let mut ran_legal_disp_check =
        can_run_legal_check && !skip_upfront_legal_for_spells && !defer_disp_t3;

    // 4. Cold-SAT-gated single-entry `spell_combat_complete_with_disp` (Wave 10 Fix 2A+2B):
    //    runs `direct_spell_dp` AT MOST ONCE on complete queries, returns immediately with 0 C++
    //    `TurnSat` builds on `RefutedFull` AND `RefutedStaticZeroDisp`, and builds AT MOST ONE
    //    cached `TurnSat` on `EscalateToSat` (never double-building `pure_sat` + `spell_sat`).
    if !budget.allow_sat_for(s_fin) {
        return PostTerrainCombatResult::BudgetCapped;
    }
    if !enemy_necro_kill {
        let fixes = spec_to_fixes_canon(s_fin, rem_spec);
        let builds_before = sat_solver_builds();
        let outcome = complete_combat_single_sat_canon(s_fin, &fixes);
        budget.record_since(builds_before);
        match outcome {
            CompleteSingleSatOutcome::Witness(plan) => {
                if plan.won
                    || (sat_verify(s_fin, &plan.spec, &plan.actions).is_ok()
                        && spec_matches_rem_spec(s_fin, &plan.spec, rem_spec))
                {
                    return PostTerrainCombatResult::Ok(plan.end, plan.actions);
                }
            }
            CompleteSingleSatOutcome::RefutedFull => {
                failed_leaves.insert(leaf_key_opt.unwrap_or_else(|| ExactLeafKey::new(s_fin, rem_spec)));
                return PostTerrainCombatResult::Failed;
            }
            CompleteSingleSatOutcome::RefutedStaticZeroDisp => {
                if defer_disp_t3 {
                    if let Some((_, acts)) = check_disp_t3_only(
                        s_fin,
                        rem_spec,
                        &fated_buf[..nf_cnt],
                        &moved_buf[..nm_cnt],
                    ) {
                        if let Some((cur, verified_acts)) = verify_legal_acts(acts) {
                            return PostTerrainCombatResult::Ok(cur, verified_acts);
                        }
                    }
                    ran_legal_disp_check = true;
                }
                // Static 0-disp UNSAT only proves full infeasibility when no displacement spells
                // exist or `disp_tier3_search` already ran (`#416`).
                if !has_disp_spells(s_fin) || ran_legal_disp_check {
                    failed_leaves.insert(leaf_key_opt.unwrap_or_else(|| ExactLeafKey::new(s_fin, rem_spec)));
                    return PostTerrainCombatResult::Failed;
                }
                return PostTerrainCombatResult::BudgetCapped;
            }
            CompleteSingleSatOutcome::Unresolved => {
                if defer_disp_t3 {
                    if let Some((_, acts)) = check_disp_t3_only(
                        s_fin,
                        rem_spec,
                        &fated_buf[..nf_cnt],
                        &moved_buf[..nm_cnt],
                    ) {
                        if let Some((cur, verified_acts)) = verify_legal_acts(acts) {
                            return PostTerrainCombatResult::Ok(cur, verified_acts);
                        }
                    }
                }
            }
        }
    }

    // 5. Rare non-SAT fallback ONLY for enemy Necromancer kills, unencoded mid-turn state, or
    //    `SatResult::Unknown` (never double-builds `pure_sat` + `spell_sat`).
    let builds_before = sat_solver_builds();
    let res = attack_part_combat_only_no_spell_sat(s_fin, rem_spec);
    budget.record_since(builds_before);
    match res {
        Ok((end_state, rem_acts)) => PostTerrainCombatResult::Ok(end_state, rem_acts),
        Err(_) => {
            failed_leaves.insert(leaf_key_opt.unwrap_or_else(|| ExactLeafKey::new(s_fin, rem_spec)));
            PostTerrainCombatResult::Failed
        }
    }
}

/// Collision-safe memo key for `search_reloc_perm` verifying exact state/spec equality on hit.
#[derive(Clone, PartialEq, Eq)]
struct RelocMemoKey {
    hash: u128,
    rem_kinds_mask: u8,
    cards_cur: u8,
    use_well: bool,
    has_plan_actions: bool,
    open_reloc_mask: Bb,
    moves: [u8; NUM_CELLS],
    targets: [u8; NUM_CELLS],
    board: CombatBoardSnapshot,
}

impl Hash for RelocMemoKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

struct RelocSearchMemo {
    seen_states: HashSet<RelocMemoKey>,
    nodes_visited: usize,
    node_limit: usize,
}

impl RelocSearchMemo {
    #[inline]
    fn with_limit(node_limit: usize) -> Self {
        Self {
            seen_states: HashSet::new(),
            nodes_visited: 0,
            node_limit,
        }
    }
}

/// Reusable `MinionsState` scratch buffers across `has_valid_reloc_schedule_in` and
/// `search_reloc_perm`, avoiding `Box<SpellState>` heap allocations via `clone_from`.
#[derive(Default)]
struct RelocScratch {
    s0: Option<MinionsState>,
    leaf_try: Option<MinionsState>,
    leaf_fin: Option<MinionsState>,
    /// Per-depth `(s_next, s_step, s_assist)` slots for `step_idx` in `0..NUM_TERRAINS`.
    depth: [(Option<MinionsState>, Option<MinionsState>, Option<MinionsState>); NUM_TERRAINS],
}

#[inline]
fn clone_state_into<'a>(
    slot: &'a mut Option<MinionsState>,
    src: &MinionsState,
) -> &'a mut MinionsState {
    match slot {
        Some(s) => {
            s.clone_from(src);
            s
        }
        None => slot.insert(src.clone()),
    }
}

/// Return a clone of `base` with all singleton terrains in bitmask `mask` (`bit i` = `TerrainKind::ALL[i]`)
/// removed (`NO_CELL`). Zero-overhead clone when `mask == 0` or `!base.spells_enabled`.
pub fn clear_mask_state(base: &MinionsState, mask: u8) -> MinionsState {
    let mut s = base.clone();
    if mask != 0 && s.spells_enabled {
        if let Some(sp) = s.spells.as_deref_mut() {
            for i in 0..NUM_TERRAINS {
                if (mask & (1u8 << i)) != 0 {
                    sp.terrains[i] = NO_CELL;
                }
            }
        }
    }
    s
}

/// Verified causal pre-PCB terrain clearing & relocation schedule for `mask ⊆ T_0` (`#1621 M2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainRelocSchedule {
    /// Bitmask of terrains cleared (subset of `T_0`).
    pub mask: u8,
    /// True iff `ManaWell` must be hoisted to `t = 0` before `CombatSpells`.
    pub needs_mana_well: bool,
    /// Ordered sequence of `Normalize` (at `t = 0`) followed by causal relocation [`TerrainOp`]s.
    pub ops: Vec<TerrainOp>,
    /// Optional Pareto alternative (`Terraform` instead of `MatchingSpell`, `#1621 M6`) per op.
    pub alt_ops: Vec<Option<TerrainOp>>,
    /// Total cards spent by `ops` (excluding hoisted `ManaWell`).
    pub cards_spent: u8,
    /// Total raw mana spent by `ops` without `ManaWell`.
    pub raw_mana_spent: u8,
    /// Possibly patched witness `TurnSpec` (includes any mid-turn relocator assist move for partial queries).
    pub witness: TurnSpec,
    /// Step-by-step `Minions::is_legal`-verified interleaved combat + terrain action trace from `base`.
    pub actions: Vec<MinionsMove>,
    /// Post-combat state `s_cs` after executing `actions` (in `PHASE_ATTACK`, or win/board reset).
    pub end_state: MinionsState,
}

impl TerrainRelocSchedule {
    /// Rotate this schedule 180 degrees (for side-1 canonicalization).
    pub fn rotated(&self) -> Self {
        Self {
            mask: self.mask,
            needs_mana_well: self.needs_mana_well,
            ops: self.ops.iter().map(|op| op.rotated()).collect(),
            alt_ops: self
                .alt_ops
                .iter()
                .map(|o| o.map(TerrainOp::rotated))
                .collect(),
            cards_spent: self.cards_spent,
            raw_mana_spent: self.raw_mana_spent,
            witness: self.witness.rotated(),
            actions: self.actions.iter().map(MinionsMove::rotated).collect(),
            end_state: self.end_state.rotated(),
        }
    }
}

/// Bitboard of hexes that `wit`'s remaining moves/targets prefer NOT to receive a relocated terrain.
fn witness_avoid_bb(s: &MinionsState, wit: &TurnSpec, pending: Bb) -> Bb {
    let mut avoid: Bb = 0;
    let me = s.side;
    for o in cells(pending) {
        let k = wit.moves[o as usize];
        if k != NO_MOVE && k != MOVE_EXILE && (k as usize) < MOVE_DEST[o as usize].len() {
            let d = MOVE_DEST[o as usize][k as usize];
            if d != NO_CELL {
                avoid |= bit(d);
            }
        }
    }
    for e in cells(s.side_bb(1 - me)) {
        if wit.targets[e as usize] != TARGET_STAY {
            avoid |= bit(e);
        }
    }
    avoid
}

/// Same as [`witness_avoid_bb`] computed directly from `(s, wit)` without building a
/// `CombatFixpointTracker` (matches `init_combat_tracker(s, wit).pending` identically).
fn witness_avoid_bb_direct(s: &MinionsState, wit: &TurnSpec) -> Bb {
    let mut avoid: Bb = 0;
    let me = s.side;
    for o in cells(s.side_bb(me)) {
        let k = wit.moves[o as usize];
        if k != NO_MOVE && k != MOVE_EXILE && (k as usize) < N_OFFSETS {
            let d = MOVE_DEST[o as usize][k as usize];
            if d != NO_CELL && d != o {
                avoid |= bit(d);
            }
        }
    }
    for e in cells(s.side_bb(1 - me)) {
        if wit.targets[e as usize] != TARGET_STAY {
            avoid |= bit(e);
        }
    }
    avoid
}

/// Bitboard of hexes touched by `plan_actions` (in addition to `witness_avoid_bb_direct`),
/// so terrain relocations prefer destinations that never collide with a verified combat plan.
fn witness_avoid_bb_with_actions(
    s: &MinionsState,
    wit: &TurnSpec,
    plan_actions: Option<&[MinionsMove]>,
) -> Bb {
    let mut avoid = witness_avoid_bb_direct(s, wit);
    if let Some(acts) = plan_actions {
        for mv in acts {
            match *mv {
                MinionsMove::Move { from, to } | MinionsMove::Attack { from, to } => {
                    if (from as usize) < NUM_CELLS {
                        avoid |= bit(from);
                    }
                    if (to as usize) < NUM_CELLS {
                        avoid |= bit(to);
                    }
                }
                MinionsMove::AttackSplit { from, to, .. } => {
                    if (from as usize) < NUM_CELLS {
                        avoid |= bit(from);
                    }
                    if (to as usize) < NUM_CELLS {
                        avoid |= bit(to);
                    }
                }
                MinionsMove::Cycle { len, cells: cyc } => {
                    for &c in &cyc[..usize::from(len).min(cyc.len())] {
                        if (c as usize) < NUM_CELLS {
                            avoid |= bit(c);
                        }
                    }
                }
                MinionsMove::CastSpell { target, .. } => {
                    if (target as usize) < NUM_CELLS {
                        avoid |= bit(target);
                    }
                }
                MinionsMove::CastSpell2 {
                    target, target2, ..
                }
                | MinionsMove::CastSpell3 {
                    target, target2, ..
                } => {
                    if (target as usize) < NUM_CELLS {
                        avoid |= bit(target);
                    }
                    if (target2 as usize) < NUM_CELLS {
                        avoid |= bit(target2);
                    }
                }
                _ => {}
            }
        }
    }
    avoid
}

/// True iff placing terrain `kind` on `dst` could possibly block any moving/exiling friendly unit
/// in `wit` (via exact triangle-inequality path ellipse `dist(f, dst) + dist(dst, dest(f)) <= max_spd`,
/// `dist(f, dst) <= max_spd` for `MOVE_EXILE` / enemy-Necromancer win-only step-asides, or any
/// blocked friendly when friendly relocation spells are held) or any displaceable enemy on `s`.
fn terrain_blocks_wit_combat(s: &MinionsState, wit: &TurnSpec, kind: TerrainKind, dst: u8) -> bool {
    let me = s.side;
    let reloc_sp = has_friendly_reloc_spells(s);
    let win_only = spec_has_enemy_necro_kill(s, wit) || has_unencoded_midturn_state(s);
    for f in cells(s.side_bb(me)) {
        let k = wit.moves[f as usize];
        if !reloc_sp && !win_only && (k == NO_MOVE || k == 0) {
            continue;
        }
        let eff = s.effective_stats_at(f);
        let unst = s.unsticky_stats_at(f);
        if kind.allows(&eff) && kind.allows(&unst) {
            continue;
        }
        if reloc_sp {
            return true;
        }
        let max_spd = u32::from(eff.speed.max(unst.speed));
        if k == MOVE_EXILE || (win_only && (k == NO_MOVE || k == 0)) {
            if dist(f, dst) <= max_spd {
                return true;
            }
            continue;
        }
        let Some(d_usize) = move_dest_opt(f as usize, k) else {
            continue;
        };
        let d = d_usize as u8;
        if d != f && dist(f, dst) + dist(dst, d) <= max_spd {
            return true;
        }
    }
    let max_disp_r = max_disp_radius_for_state(s);
    if max_disp_r > 0 {
        for e in cells(s.side_bb(1 - me)) {
            if dist(e, dst) <= max_disp_r {
                let eff = s.effective_stats_at(e);
                let unst = s.unsticky_stats_at(e);
                if !eff.necromancer && !unst.necromancer {
                    return true;
                }
            }
        }
    }
    false
}

/// Active terrains of `s` with terrains that cannot block any move/exile/displacement in `spec`
/// set to `NO_CELL` (so `ExactLeafKey` deduplicates across equivalent relocated destinations).
#[inline]
fn stripped_terrains_for_spec(s: &MinionsState, spec: &TurnSpec) -> [u8; NUM_TERRAINS] {
    let mut terrains = s.terrains();
    if !s.spells_enabled
        || s.terrains_bb() == 0
        || has_friendly_reloc_spells(s)
        || spec_has_enemy_necro_kill(s, spec)
        || has_unencoded_midturn_state(s)
    {
        return terrains;
    }
    for (i, t) in terrains.iter_mut().enumerate() {
        let h = *t;
        if h != NO_CELL
            && (h as usize) < NUM_CELLS
            && !terrain_blocks_wit_combat(s, spec, TerrainKind::ALL[i], h)
        {
            *t = NO_CELL;
        }
    }
    terrains
}

fn stripped_combat_board_hash_for_terrains(
    s: &MinionsState,
    keep_terrains: [u8; NUM_TERRAINS],
) -> u128 {
    if !s.spells_enabled || s.terrains_bb() == 0 {
        return combat_board_hash(s);
    }
    combat_board_hash_with_terrains(s, Some(keep_terrains))
}

/// True iff `base.side` holds any friendly-relocation spell (`Reposition`, `Portal`, `Retreat`)
/// that could move a friendly unit off its committed cell mid-turn.
fn has_friendly_reloc_spells(base: &MinionsState) -> bool {
    if !base.spells_enabled {
        return false;
    }
    let Some(sp) = base.spells.as_deref() else {
        return false;
    };
    let active = sp.cold.active_mask;
    let hand = &sp.cold.hands[base.side as usize];
    let has_sp = |id: SpellId| (active & id.bit()) != 0 && hand[id.index()] > 0;
    has_sp(SpellId::Reposition) || has_sp(SpellId::Portal) || has_sp(SpellId::Retreat)
}

/// Inductive necessary condition for native-only terrain clearing (`c_normalize == 0`,
/// `c_terraform == 0`, `c_terrain_spell == [0; 4]`, `!has_friendly_reloc_spells`):
/// returns `false` ONLY when NO ready native spawner can move and NO neighbor of any ready native
/// spawner is or can become an empty plain hex before any terrain moves — proving ZERO terrains
/// can ever be relocated under `q` in O(F) time (`0` SAT / `0` DP / `0` `has_reloc`).
fn can_ever_do_first_native_reloc(
    base: &MinionsState,
    info: &TerrainClearInfo,
    root0: &Root,
    q: &Query,
) -> bool {
    if info.c_normalize > 0
        || info.c_terraform > 0
        || info.c_terrain_spell.iter().any(|&c| c > 0)
        || has_friendly_reloc_spells(base)
        || has_unencoded_midturn_state(base)
    {
        return true;
    }
    let Some(sp) = base.spells.as_deref() else {
        return false;
    };
    let me = base.side;
    // When the enemy Necromancer is not fixed to `Fate::Stay`, killing it triggers an immediate
    // win/board reset (`win_only`), allowing `DestCommit::At(f)` friends to move and `Fate::Stay`
    // enemies to be killed beforehand.
    for (ei, e) in root0.enemies.iter().enumerate() {
        if base.stats_for(1 - me, e.unit).necromancer && !matches!(q.fate[ei], Fate::Stay) {
            return true;
        }
    }
    let necro_banned = sp.terrain_necro_just_picked[me as usize];
    let t0_bb = base.terrains_bb();
    let non_plain = base.water | base.graveyards | t0_bb;
    let friends_bb = base.side_bb(me);
    let enemies_bb = base.side_bb(1 - me);
    let disp_possible = has_disp_spells(base);

    // Map cell -> DestCommit / Fate for O(1) lookup.
    let mut friend_can_leave: Bb = 0;
    let mut friend_can_move: Bb = 0;
    for (fi, f) in root0.friends.iter().enumerate() {
        match q.dest[fi] {
            DestCommit::Open | DestCommit::Exiled => {
                friend_can_leave |= bit(f.cell);
                if base.can_move_piece(f.cell) {
                    friend_can_move |= bit(f.cell);
                }
            }
            DestCommit::At(d) if d != f.cell => {
                friend_can_leave |= bit(f.cell);
                friend_can_move |= bit(f.cell);
            }
            DestCommit::At(_) => {}
        }
    }
    let mut enemy_can_leave: Bb = 0;
    for (ei, e) in root0.enemies.iter().enumerate() {
        if disp_possible || !matches!(q.fate[ei], Fate::Stay) {
            enemy_can_leave |= bit(e.cell);
        }
    }

    for f in cells(friends_bb) {
        if (base.pstate[f as usize] & EXHAUSTED) != 0 {
            continue;
        }
        let Some((_, u)) = base.piece_at(f) else {
            continue;
        };
        if u == Unit::NECROMANCER && necro_banned {
            continue;
        }
        let ts = base.unit_def_for(me, u).terrain_spawn_mask() >> 4;
        if (ts & info.t0_mask) == 0 {
            continue;
        }
        if has(friend_can_move, f) {
            return true;
        }
        let adj = REACH_BALL[f as usize][1] & !non_plain;
        let empty_plain = adj & !(friends_bb | enemies_bb);
        if empty_plain != 0 || (adj & (friend_can_leave | enemy_can_leave)) != 0 {
            return true;
        }
    }
    false
}

/// Stack-allocated top-4 ranked candidate relocations for `kind` on live state `s`
/// (prioritizing destinations outside `avoid_bb`, then cheapest `(cards, raw_mana, dst)`).
struct TopRelocCands {
    len: usize,
    items: [(TerrainOp, Option<TerrainOp>, TerrainSource); 4],
}

impl TopRelocCands {
    #[inline]
    fn as_slice(&self) -> &[(TerrainOp, Option<TerrainOp>, TerrainSource)] {
        &self.items[..self.len]
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Find ranked candidate `(TerrainOp, Option<TerrainOp>, TerrainSource)` relocations for `kind` on
/// live state `s` (prioritizing destinations outside `avoid_bb`, then cheapest `(cards, raw_mana)`).
#[cfg(test)]
fn candidate_relocs_on_state(
    s: &MinionsState,
    kind: TerrainKind,
    avoid_bb: Bb,
    allow_hoist_well: bool,
) -> TopRelocCands {
    candidate_relocs_on_state_inner(s, None, kind, avoid_bb, allow_hoist_well)
}

/// Like [`candidate_relocs_on_state`], also prioritizing destinations that do not block any
/// moving/exiling friendly unit in `wit` or displaceable enemy.
fn candidate_relocs_for_wit(
    s: &MinionsState,
    wit: &TurnSpec,
    kind: TerrainKind,
    avoid_bb: Bb,
    allow_hoist_well: bool,
) -> TopRelocCands {
    candidate_relocs_on_state_inner(s, Some(wit), kind, avoid_bb, allow_hoist_well)
}

fn candidate_relocs_on_state_inner(
    s: &MinionsState,
    wit_opt: Option<&TurnSpec>,
    kind: TerrainKind,
    avoid_bb: Bb,
    allow_hoist_well: bool,
) -> TopRelocCands {
    let dummy_op = TerrainOp::new(TerrainKind::Firestorm, 0, NO_CELL, NO_CELL);
    let dummy_src = TerrainSource {
        op: 0,
        anchor: NO_CELL,
        cards: u8::MAX,
        raw_mana: u8::MAX,
        phi_cost: u8::MAX,
        enemy_anchor: false,
        needs_mana_well: false,
    };
    let mut out = TopRelocCands {
        len: 0,
        items: [(dummy_op, None, dummy_src); 4],
    };
    let Some(sp) = s.spells.as_deref() else {
        return out;
    };
    let me = s.side;
    let hand = &sp.cold.hands[me as usize];
    let active = sp.cold.active_mask;
    let phi = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me));
    let has_inf = s.side_has_inf_mana(me);
    let can_well = allow_hoist_well
        && !has_inf
        && (active & SpellId::ManaWell.bit()) != 0
        && hand[SpellId::ManaWell.index()] > 0;
    let has_tf = (active & SpellId::Terraform.bit()) != 0
        && hand[SpellId::Terraform.index()] > 0;

    // A legal relocation destination MUST be adjacent to at least one ready friendly unit
    // (or ready enemy unit when `Terraform` is available).
    let mut ready_anchors: Bb = 0;
    for c in cells(s.side_bb(me)) {
        if (s.pstate[c as usize] & EXHAUSTED) == 0 {
            ready_anchors |= bit(c);
        }
    }
    if has_tf {
        for c in cells(s.side_bb(1 - me)) {
            if (s.pstate[c as usize] & EXHAUSTED) == 0 {
                ready_anchors |= bit(c);
            }
        }
    }
    if ready_anchors == 0 {
        return out;
    }

    let plain_mask = FULL
        & !(s.water | s.graveyards | s.terrains_bb() | s.side_bb(0) | s.side_bb(1))
        & dilate(ready_anchors);
    if plain_mask == 0 {
        return out;
    }

    let mut keys = [(u8::MAX, u8::MAX, u8::MAX, u8::MAX, u8::MAX); 4];

    for dst in cells(plain_mask) {
        let par = select_terrain_sources(s, kind, dst, hand, phi, has_inf, can_well);
        let Some(src) = par.primary else {
            continue;
        };
        if src.needs_mana_well {
            // Handled at outer `use_well = true` loop so `ManaWell` is already cast at `t = 0`.
            continue;
        }
        let bad_dst = u8::from(has(avoid_bb, dst));
        let blocks_wit = wit_opt.map_or(0, |wit| u8::from(terrain_blocks_wit_combat(s, wit, kind, dst)));
        let key = (bad_dst, blocks_wit, src.cards, src.raw_mana, dst);
        if out.len == 4 && key >= keys[3] {
            continue;
        }
        let op = src.to_terrain_op(kind, dst);
        let Ok(mv) = terrain_op_to_move(op) else {
            continue;
        };
        if !Minions::is_legal(s, &mv) {
            continue;
        }
        let alt_op = par.alt_terraform.map(|a| a.to_terrain_op(kind, dst));
        // Insert into sorted top-4 stack array.
        let mut pos = out.len;
        if pos < 4 {
            out.len += 1;
        } else {
            pos = 3;
        }
        while pos > 0 && key < keys[pos - 1] {
            keys[pos] = keys[pos - 1];
            out.items[pos] = out.items[pos - 1];
            pos -= 1;
        }
        keys[pos] = key;
        out.items[pos] = (op, alt_op, src);
        // `dst` is strictly increasing; once all 4 slots are `(0, 0, 0, dst)`, no later `dst` can beat them.
        if out.len == 4 && keys[3].0 == 0 && keys[3].1 == 0 && keys[3].2 == 0 {
            break;
        }
    }
    out
}

/// Check if an uncommitted friendly unit (`open_mask`) on live state `s` can legally move to an
/// empty hex adjacent to an empty plain `dst` to unlock relocating `kind` (captures `midturnInst`
/// on partial queries where `legal::decide` on `clear_mask_state` left the relocator stationary!).
fn find_open_relocator_assist(
    s: &MinionsState,
    kind: TerrainKind,
    open_mask: Bb,
    avoid_bb: Bb,
) -> Option<(u8, u8, MinionsMove)> {
    let me = s.side;
    let enemy = s.side_bb(1 - me);
    let empty = s.empty_bb();
    let plain_mask = FULL & !(s.water | s.graveyards | s.terrains_bb() | s.side_bb(0) | enemy);
    let sp = s.spells.as_deref()?;
    let active = sp.cold.active_mask;
    let hand = &sp.cold.hands[me as usize];
    let has_match =
        (active & SpellId::from_terrain_kind(kind).bit()) != 0 && hand[SpellId::from_terrain_kind(kind).index()] > 0;
    let has_tf = (active & SpellId::Terraform.bit()) != 0 && hand[SpellId::Terraform.index()] > 0;
    let necro_banned = sp.terrain_necro_just_picked[me as usize];

    for u_cell in cells(open_mask & s.side_bb(me)) {
        if (s.pstate[u_cell as usize] & EXHAUSTED) != 0 || !s.can_move_piece(u_cell) {
            continue;
        }
        let Some((_, u)) = s.piece_at(u_cell) else {
            continue;
        };
        let can_anchor = has_match
            || has_tf
            || (s.unit_def_for(me, u).can_spawn_terrain(kind)
                && !(u == Unit::NECROMANCER && necro_banned));
        if !can_anchor {
            continue;
        }
        let st = s.effective_stats_at(u_cell);
        let reach = reachable(bit(u_cell), st.speed, s.passable_bb_for_stats(&st, enemy)) & empty;
        // Prefer stepping onto a hex outside `avoid_bb` adjacent to a plain hex outside `avoid_bb`.
        for prefer_clean in [true, false] {
            for to in cells(reach) {
                if prefer_clean && has(avoid_bb, to) {
                    continue;
                }
                let mv = MinionsMove::Move { from: u_cell, to };
                if !Minions::is_legal(s, &mv) {
                    continue;
                }
                let mut adj_plain = false;
                for &nb in &NEIGHBORS[to as usize] {
                    if nb != NO_CELL && has(plain_mask, nb) && (!prefer_clean || !has(avoid_bb, nb)) {
                        adj_plain = true;
                        break;
                    }
                }
                if adj_plain {
                    return Some((u_cell, to, mv));
                }
            }
        }
    }
    // Second pass: if a ready anchor of `kind` is surrounded on all sides, check whether an
    // uncommitted `Open` friendly unit occupying a non-water/non-graveyard/non-terrain hex
    // adjacent to that anchor can step off its hex to vacate an empty plain anchor destination!
    let mut ready_anchors: Bb = 0;
    for a_cell in cells(s.side_bb(me)) {
        if (s.pstate[a_cell as usize] & EXHAUSTED) != 0 {
            continue;
        }
        let Some((_, u)) = s.piece_at(a_cell) else {
            continue;
        };
        let can_anchor = has_match
            || has_tf
            || (s.unit_def_for(me, u).can_spawn_terrain(kind)
                && !(u == Unit::NECROMANCER && necro_banned));
        if can_anchor {
            ready_anchors |= bit(a_cell);
        }
    }
    let vacate_cands =
        dilate(ready_anchors) & open_mask & s.side_bb(me) & !(s.water | s.graveyards | s.terrains_bb());
    for prefer_clean in [true, false] {
        for u_cell in cells(vacate_cands) {
            if prefer_clean && has(avoid_bb, u_cell) {
                continue;
            }
            if (s.pstate[u_cell as usize] & EXHAUSTED) != 0 || !s.can_move_piece(u_cell) {
                continue;
            }
            let st = s.effective_stats_at(u_cell);
            let reach =
                reachable(bit(u_cell), st.speed, s.passable_bb_for_stats(&st, enemy)) & empty;
            for to in cells(reach) {
                if prefer_clean && has(avoid_bb, to) {
                    continue;
                }
                let mv = MinionsMove::Move { from: u_cell, to };
                if Minions::is_legal(s, &mv) {
                    return Some((u_cell, to, mv));
                }
            }
        }
    }
    None
}

/// Verify whether `wit`'s combat core is complete (or enemy Necromancer killed / board reset) on `s`.
fn combat_witness_complete(
    start_post_reset: bool,
    start_scores: [u8; 2],
    s: &MinionsState,
    wit: &TurnSpec,
    pending: Bb,
    exile_pending: Bb,
    done_kills: u32,
    declared_kills: u32,
) -> bool {
    let reset = (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
    if s.winner != 0 || reset {
        return true;
    }
    if pending != 0 || exile_pending != 0 || done_kills < declared_kills {
        return false;
    }
    // Verify every declared kill/unsummon enemy is gone.
    let me = s.side;
    for e in cells(s.side_bb(1 - me)) {
        if wit.targets[e as usize] != TARGET_STAY {
            return false;
        }
    }
    true
}

/// Check if there exists a valid causal terrain clearing/relocation schedule (`<= |M_reloc|! <= 24`
/// permutations) realizing `wit` from `base` while clearing `mask ⊆ T_0` (`#1621 M2`).
///
/// Handles `t = 0` `Normalize`, `t = 0` relocation, mid-turn move-then-relocate (`midturnInst`),
/// enemy-Ward `Terraform` with `ManaWell` hoisting, and step-by-step `Minions::is_legal` verification.
pub fn has_valid_reloc_schedule(
    base: &MinionsState,
    wit: &TurnSpec,
    mask: u8,
) -> Option<TerrainRelocSchedule> {
    match has_valid_reloc_schedule_tri(base, None, wit, mask) {
        RelocScheduleVerdict::Found(sched) => Some(sched),
        RelocScheduleVerdict::Impossible | RelocScheduleVerdict::Unknown => None,
    }
}

/// Extended variant of [`has_valid_reloc_schedule`] taking optional partial [`Query`] (so uncommitted
/// `DestCommit::Open` friendly units may perform mid-turn relocator assists on partial `Stage::Moves`
/// nodes).
pub fn has_valid_reloc_schedule_with_query(
    base: &MinionsState,
    q: &Query,
    wit: &TurnSpec,
    mask: u8,
) -> Option<TerrainRelocSchedule> {
    match has_valid_reloc_schedule_tri(base, Some(q), wit, mask) {
        RelocScheduleVerdict::Found(sched) => Some(sched),
        RelocScheduleVerdict::Impossible | RelocScheduleVerdict::Unknown => None,
    }
}

/// True iff `s` (when active) can affect terrain-clearing or combat verdicts, including
/// Cat-1/2a/2b (`0..=19`), friendly relocators (`20..=22` read by `has_friendly_reloc_spells`),
/// `ManaWell`, `Repeat`, `WingClip`, and `Sticky` (`W43A-7`).
#[inline]
pub(crate) fn spell_touches_terrain_combat(active: u64, s: SpellId) -> bool {
    (active & s.bit()) != 0
        && (s.index() <= 22
            || s == SpellId::ManaWell
            || s == SpellId::Repeat
            || s == SpellId::WingClip
            || s == SpellId::Sticky)
}

/// True iff `actions` cannot legally replay from unpicked `base` without applying a leading
/// `PickSpell` (i.e. at least one cast spell consumes the offered card, `W43A-7`).
pub(crate) fn plan_consumes_offered_card(base: &MinionsState, actions: &[MinionsMove]) -> bool {
    if !base.spells_enabled
        || base
            .spells
            .as_deref()
            .is_none_or(|sp| sp.cold.offered.is_none())
    {
        return false;
    }
    let has_spell_cast = actions.iter().any(|m| {
        matches!(
            m,
            MinionsMove::CastSpell { .. }
                | MinionsMove::CastSpell2 { .. }
                | MinionsMove::CastSpell3 { .. }
        )
    });
    if !has_spell_cast {
        return false;
    }
    let mut s = base.clone();
    for &mv in actions {
        if matches!(mv, MinionsMove::PickSpell { .. }) {
            continue;
        }
        if matches!(mv, MinionsMove::EndPhase) && s.spawn_locked {
            continue;
        }
        if !Minions::is_legal(&s, &mv) {
            return true;
        }
        s.apply_in_place(&mv);
    }
    false
}

/// Tri-state variant of [`has_valid_reloc_schedule_with_query`] distinguishing proven
/// infeasibility (`Impossible`) from cold-SAT budget exhaustion (`Unknown`).
pub fn has_valid_reloc_schedule_tri(
    base: &MinionsState,
    query_opt: Option<&Query>,
    wit: &TurnSpec,
    mask: u8,
) -> RelocScheduleVerdict {
    // Wave 43: if `base` has a pending start-of-turn offer, run on post-pick branch(es) so
    // terrain clearing and inner combat never mix card A with card B.
    if base.spells_enabled {
        if let Some(sp) = base.spells.as_deref() {
            if let Some(pool) = sp.cold.offered {
                let active = sp.cold.active_mask;
                let mut touch_slots: Vec<(u8, SpellId)> = Vec::new();
                let mut cm = pool.canon_mask();
                while cm != 0 {
                    let i = cm.trailing_zeros() as usize;
                    cm &= cm - 1;
                    if let Some(s) = pool.get(i) {
                        if spell_touches_terrain_combat(active, s) {
                            touch_slots.push((i as u8, s));
                        }
                    }
                }
                let run_pick = |pick_idx: u8| -> RelocScheduleVerdict {
                    let mut sb = base.clone();
                    sb.apply_in_place(&MinionsMove::PickSpell { idx: pick_idx });
                    match has_valid_reloc_schedule_tri(&sb, query_opt, wit, mask) {
                        RelocScheduleVerdict::Found(mut sched) => {
                            if plan_consumes_offered_card(base, &sched.actions) {
                                if !matches!(
                                    sched.actions.first(),
                                    Some(MinionsMove::PickSpell { .. })
                                ) {
                                    sched
                                        .actions
                                        .insert(0, MinionsMove::PickSpell { idx: pick_idx });
                                }
                                sched.witness.spells.pick_offer = pick_idx + 1;
                            } else {
                                sched.witness.spells.pick_offer = 0;
                            }
                            RelocScheduleVerdict::Found(sched)
                        }
                        other => other,
                    }
                };
                if touch_slots.len() >= 2 {
                    let mut any_unknown = false;
                    for (pos, &(slot_a, _)) in touch_slots.iter().enumerate() {
                        let va = run_pick(slot_a);
                        if let RelocScheduleVerdict::Found(mut sched_a) = va {
                            // W43A-8: probe remaining touching slots for complementary Terraform /
                            // MatchingSpell so `alt_ops` / `cs_tf_alt_mask` preserves alternatives!
                            for &(slot_b, ob) in &touch_slots[pos + 1..] {
                                let may_have_tf_alt = sched_a.ops.iter().enumerate().any(|(i, op)| {
                                    sched_a.alt_ops.get(i).is_none_or(Option::is_none)
                                        && ((op.op == TERRAIN_OP_SPELL && ob == SpellId::Terraform)
                                            || (op.op == TERRAIN_OP_TERRAFORM
                                                && op.terrain_kind().is_some_and(|k| {
                                                    ob == SpellId::from_terrain_kind(k)
                                                })))
                                });
                                if may_have_tf_alt {
                                    if let RelocScheduleVerdict::Found(sched_b) = run_pick(slot_b) {
                                        if sched_b.mask == sched_a.mask
                                            && sched_b.ops.len() == sched_a.ops.len()
                                        {
                                            for i in 0..sched_a.ops.len() {
                                                let aop = sched_a.ops[i];
                                                let bop = sched_b.ops[i];
                                                if aop.kind == bop.kind && aop.dst == bop.dst {
                                                    if aop.op == TERRAIN_OP_SPELL
                                                        && bop.op == TERRAIN_OP_TERRAFORM
                                                    {
                                                        if let Some(slot) =
                                                            sched_a.alt_ops.get_mut(i)
                                                        {
                                                            *slot = Some(bop);
                                                        }
                                                    } else if aop.op == TERRAIN_OP_TERRAFORM
                                                        && bop.op == TERRAIN_OP_SPELL
                                                    {
                                                        sched_a.ops[i] = bop;
                                                        if let Some(slot) =
                                                            sched_a.alt_ops.get_mut(i)
                                                        {
                                                            *slot = Some(aop);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            return RelocScheduleVerdict::Found(sched_a);
                        }
                        if matches!(va, RelocScheduleVerdict::Unknown) {
                            any_unknown = true;
                        }
                    }
                    return if any_unknown {
                        RelocScheduleVerdict::Unknown
                    } else {
                        RelocScheduleVerdict::Impossible
                    };
                }
                let dom_idx = touch_slots.first().map_or(0u8, |&(i, _)| i);
                return run_pick(dom_idx);
            }
        }
    }
    let mut failed_leaves = HashSet::new();
    let mut budget = match query_opt {
        Some(q) => ColdSatBudget::for_query(q),
        None => ColdSatBudget::unlimited(),
    };
    let node_limit = if query_opt.is_some_and(query_has_open) {
        MAX_PARTIAL_RELOC_NODES
    } else {
        usize::MAX
    };
    let mut memo = RelocSearchMemo::with_limit(node_limit);
    let mut scratch = RelocScratch::default();
    has_valid_reloc_schedule_in(
        base,
        wit,
        None,
        mask,
        query_opt,
        None,
        &mut memo,
        &mut scratch,
        &mut failed_leaves,
        &mut budget,
    )
}

#[allow(clippy::too_many_arguments)]
fn has_valid_reloc_schedule_in(
    base: &MinionsState,
    wit: &TurnSpec,
    plan_actions: Option<&[MinionsMove]>,
    mask: u8,
    query_opt: Option<&Query>,
    info_opt: Option<&TerrainClearInfo>,
    memo: &mut RelocSearchMemo,
    scratch: &mut RelocScratch,
    failed_leaves: &mut HashSet<ExactLeafKey>,
    budget: &mut ColdSatBudget,
) -> RelocScheduleVerdict {
    if base.side == 1 {
        let base_r = base.rotated();
        let wit_r = wit.rotated();
        let rot_acts: Option<Vec<MinionsMove>> =
            plan_actions.map(|acts| acts.iter().map(MinionsMove::rotated).collect());
        let q_rot_storage;
        let q_r = if let Some(q) = query_opt {
            q_rot_storage = rotate_query(base, q);
            Some(&q_rot_storage)
        } else {
            None
        };
        return match has_valid_reloc_schedule_in(
            &base_r,
            &wit_r,
            rot_acts.as_deref(),
            mask,
            q_r,
            info_opt,
            memo,
            scratch,
            failed_leaves,
            budget,
        ) {
            RelocScheduleVerdict::Found(sched) => RelocScheduleVerdict::Found(sched.rotated()),
            RelocScheduleVerdict::Impossible => RelocScheduleVerdict::Impossible,
            RelocScheduleVerdict::Unknown => RelocScheduleVerdict::Unknown,
        };
    }

    let _terrain_guard = TerrainSolveGuard::enter();
    let computed_info;
    let info: &TerrainClearInfo = match info_opt {
        Some(i) => i,
        None => {
            computed_info = TerrainClearInfo::compute(base);
            &computed_info
        }
    };
    let eff_mask = mask & info.t0_mask;
    if eff_mask == 0 {
        let mut fc = *wit;
        fc.spells = SpellTurnSpec::EMPTY;
        return match solve_post_terrain_combat(base, &fc, failed_leaves, budget) {
            PostTerrainCombatResult::Ok(end_state, actions) => {
                RelocScheduleVerdict::Found(TerrainRelocSchedule {
                    mask: 0,
                    needs_mana_well: false,
                    ops: Vec::new(),
                    alt_ops: Vec::new(),
                    cards_spent: 0,
                    raw_mana_spent: 0,
                    witness: fc,
                    actions,
                    end_state,
                })
            }
            PostTerrainCombatResult::BudgetCapped => RelocScheduleVerdict::Unknown,
            PostTerrainCombatResult::Failed => RelocScheduleVerdict::Impossible,
        };
    }
    if (info.clearable_masks & (1u16 << eff_mask)) == 0 {
        return RelocScheduleVerdict::Impossible;
    }

    // Build bitboard of uncommitted (`DestCommit::Open`) friendly units that `wit` left stationary.
    let mut open_reloc_mask: Bb = 0;
    if let Some(q) = query_opt {
        let mut fi = 0usize;
        for c in cells(base.side_bb(0)) {
            if fi < q.dest.len()
                && q.dest[fi] == DestCommit::Open
                && (wit.moves[c as usize] == NO_MOVE || wit.moves[c as usize] == 0)
            {
                open_reloc_mask |= bit(c);
            }
            fi += 1;
        }
    }

    let mut mask_kinds = [TerrainKind::Firestorm; NUM_TERRAINS];
    let mut m_len = 0usize;
    for (i, &k) in TerrainKind::ALL.iter().enumerate() {
        if (eff_mask & (1u8 << i)) != 0 {
            mask_kinds[m_len] = k;
            m_len += 1;
        }
    }

    // Enumerate subsets `norm_sub` of `mask_kinds` cleared via `Normalize` (size <= c_normalize),
    // ordered so cheaper-card plans (e.g. Native 0-card before Normalize 1-card, Normalize before
    // MatchingSpell/Terraform) are tried first.
    let mut norm_subs = [(0u8, 0u8, 0u8); 16]; // (est_cards, norm_cnt, sub_bits)
    let mut n_norm_subs = 0usize;
    for sub in 0u8..(1u8 << m_len) {
        let n_norm = sub.count_ones() as u8;
        if n_norm > info.c_normalize {
            continue;
        }
        let mut est_cards = n_norm;
        for (bit_i, &k) in mask_kinds[..m_len].iter().enumerate() {
            if (sub & (1u8 << bit_i)) == 0 && (info.native_mask & (1u8 << k.index())) == 0 {
                est_cards = est_cards.saturating_add(1);
            }
        }
        norm_subs[n_norm_subs] = (est_cards, n_norm, sub);
        n_norm_subs += 1;
    }
    norm_subs[..n_norm_subs].sort_unstable_by_key(|&(c, nn, sb)| (c, nn, sb));

    let well_modes: &[bool] = if info.has_mana_well {
        &[false, true]
    } else {
        &[false]
    };

    let wit_hash = combat_spec_hash(wit);
    let mut acts_buf: Vec<MinionsMove> = Vec::with_capacity(24);
    let mut ops_buf: Vec<TerrainOp> = Vec::with_capacity(m_len);
    let mut alt_buf: Vec<Option<TerrainOp>> = Vec::with_capacity(m_len);

    for &use_well in well_modes {
        for &(_, _, sub) in &norm_subs[..n_norm_subs] {
            let s0 = clone_state_into(&mut scratch.s0, base);
            acts_buf.clear();
            ops_buf.clear();
            alt_buf.clear();
            let mut norm_cards = 0u8;

            if use_well {
                let mv = MinionsMove::CastSpell {
                    spell: SpellId::ManaWell,
                    target: NO_CELL,
                };
                if !Minions::is_legal(s0, &mv) {
                    continue;
                }
                s0.apply_in_place(&mv);
                acts_buf.push(mv);
            }

            let mut norm_ok = true;
            let mut reloc_kinds = [TerrainKind::Firestorm; NUM_TERRAINS];
            let mut n_reloc = 0usize;
            for (bit_i, &k) in mask_kinds[..m_len].iter().enumerate() {
                if (sub & (1u8 << bit_i)) != 0 {
                    let h_old = s0.terrains()[k.index()];
                    let mv = MinionsMove::CastSpell {
                        spell: SpellId::Normalize,
                        target: h_old,
                    };
                    if h_old == NO_CELL || !Minions::is_legal(s0, &mv) {
                        norm_ok = false;
                        break;
                    }
                    s0.apply_in_place(&mv);
                    acts_buf.push(mv);
                    ops_buf.push(TerrainOp::new(k, TERRAIN_OP_NORMALIZE, h_old, NO_CELL));
                    alt_buf.push(None);
                    norm_cards += 1;
                } else {
                    reloc_kinds[n_reloc] = k;
                    n_reloc += 1;
                }
            }
            if !norm_ok {
                continue;
            }

            // Pure Normalize case (`n_reloc == 0`): run pre-filtered & capped combat on `s0`!
            if n_reloc == 0 {
                let mut fc = *wit;
                fc.spells = SpellTurnSpec::EMPTY;
                match solve_post_terrain_combat(s0, &fc, failed_leaves, budget) {
                    PostTerrainCombatResult::Ok(end_state, combat_acts) => {
                        let mut all_acts = acts_buf.clone();
                        all_acts.extend(combat_acts);
                        if verify_actions_legal(base, &all_acts) {
                            return RelocScheduleVerdict::Found(TerrainRelocSchedule {
                                mask: eff_mask,
                                needs_mana_well: use_well,
                                ops: ops_buf.clone(),
                                alt_ops: alt_buf.clone(),
                                cards_spent: norm_cards,
                                raw_mana_spent: 0,
                                witness: fc,
                                actions: all_acts,
                                end_state,
                            });
                        }
                    }
                    PostTerrainCombatResult::BudgetCapped => {
                        return RelocScheduleVerdict::Unknown;
                    }
                    PostTerrainCombatResult::Failed => {}
                }
                continue;
            }

            // Fast O(len) interleaved `plan_actions` + relocation path before full tree search:
            // advances legal moves from `plan_actions` (e.g. vacating a hex adjacent to a
            // surrounded `NECRO_TERRAIN`) while preserving the rest of `plan_actions` verbatim.
            if let Some(p_acts) = plan_actions {
                if let Some(sched) = try_reloc_interleaved_plan(
                    base,
                    s0,
                    &acts_buf,
                    &ops_buf,
                    &alt_buf,
                    norm_cards,
                    use_well,
                    eff_mask,
                    wit,
                    p_acts,
                    &reloc_kinds[..n_reloc],
                    &mut scratch.leaf_try,
                ) {
                    return RelocScheduleVerdict::Found(sched);
                }
            }

            // Relocation case (`1 <= n_reloc <= 4`): `search_reloc_perm` branches across ALL
            // remaining kinds in `rem_kinds_mask` (covering all `r! <= 24` causal orderings while
            // deduplicating commutative states via `(s_cur, rem_kinds_mask, ...)`).
            let mut rem_kinds_mask = 0u8;
            for &k in &reloc_kinds[..n_reloc] {
                rem_kinds_mask |= 1u8 << k.index();
            }
            match search_reloc_perm(
                base,
                s0,
                &mut acts_buf,
                &mut ops_buf,
                &mut alt_buf,
                norm_cards,
                use_well,
                eff_mask,
                wit,
                plan_actions,
                wit_hash,
                rem_kinds_mask,
                open_reloc_mask,
                memo,
                &mut scratch.depth[..],
                &mut scratch.leaf_try,
                &mut scratch.leaf_fin,
                failed_leaves,
                budget,
            ) {
                RelocScheduleVerdict::Found(sched) => {
                    return RelocScheduleVerdict::Found(sched);
                }
                RelocScheduleVerdict::Unknown => {
                    return RelocScheduleVerdict::Unknown;
                }
                RelocScheduleVerdict::Impossible => {}
            }
        }
    }

    if budget.hit {
        RelocScheduleVerdict::Unknown
    } else {
        RelocScheduleVerdict::Impossible
    }
}

/// Fast O(len) greedy interleaving of `plan_actions` with `reloc_kinds` on `s0`:
/// relocates terrains whenever a clean anchor opens up, advances legal moves from `plan_actions`
/// (in-order, or hoisting a legal vacating `Move` if the front action is terrain-blocked), and
/// verifies the resulting full trace against `base` + `wit` via `verify_actions_legal`.
#[allow(clippy::too_many_arguments)]
fn try_reloc_interleaved_plan(
    base: &MinionsState,
    s0: &MinionsState,
    prefix_acts: &[MinionsMove],
    prefix_ops: &[TerrainOp],
    prefix_alt: &[Option<TerrainOp>],
    norm_cards: u8,
    use_well: bool,
    eff_mask: u8,
    wit: &TurnSpec,
    plan_actions: &[MinionsMove],
    reloc_kinds: &[TerrainKind],
    scratch_slot: &mut Option<MinionsState>,
) -> Option<TerrainRelocSchedule> {
    let trimmed = if !s0.spawn_locked && matches!(plan_actions.last(), Some(MinionsMove::EndPhase))
    {
        &plan_actions[..plan_actions.len() - 1]
    } else {
        plan_actions
    };
    if trimmed.len() > 64 {
        return None;
    }
    let s_cur = clone_state_into(scratch_slot, s0);
    let mut acts = Vec::with_capacity(prefix_acts.len() + trimmed.len() + reloc_kinds.len());
    acts.extend_from_slice(prefix_acts);
    let mut ops = Vec::with_capacity(prefix_ops.len() + reloc_kinds.len());
    ops.extend_from_slice(prefix_ops);
    let mut alt_ops = Vec::with_capacity(prefix_alt.len() + reloc_kinds.len());
    alt_ops.extend_from_slice(prefix_alt);
    let mut cards = norm_cards;
    let mut done_mask: u64 = 0;
    let mut rem_kinds = [TerrainKind::Firestorm; NUM_TERRAINS];
    let n_init = reloc_kinds.len();
    rem_kinds[..n_init].copy_from_slice(reloc_kinds);
    let mut rem_alive = (1u8 << n_init) - 1;
    let mut next_idx = 0usize;

    let rem_avoid = |s: &MinionsState, start: usize, done: u64| -> Bb {
        let mut av = witness_avoid_bb_direct(s, wit);
        for (i, mv) in trimmed.iter().enumerate().skip(start) {
            if (done & (1u64 << i)) != 0 {
                continue;
            }
            match *mv {
                MinionsMove::Move { from, to } | MinionsMove::Attack { from, to } => {
                    if (from as usize) < NUM_CELLS {
                        av |= bit(from);
                    }
                    if (to as usize) < NUM_CELLS {
                        av |= bit(to);
                    }
                }
                MinionsMove::AttackSplit { from, to, .. } => {
                    if (from as usize) < NUM_CELLS {
                        av |= bit(from);
                    }
                    if (to as usize) < NUM_CELLS {
                        av |= bit(to);
                    }
                }
                MinionsMove::Cycle { len, cells: cyc } => {
                    for &c in &cyc[..usize::from(len).min(cyc.len())] {
                        if (c as usize) < NUM_CELLS {
                            av |= bit(c);
                        }
                    }
                }
                MinionsMove::CastSpell { target, .. } => {
                    if (target as usize) < NUM_CELLS {
                        av |= bit(target);
                    }
                }
                MinionsMove::CastSpell2 {
                    target, target2, ..
                }
                | MinionsMove::CastSpell3 {
                    target, target2, ..
                } => {
                    if (target as usize) < NUM_CELLS {
                        av |= bit(target);
                    }
                    if (target2 as usize) < NUM_CELLS {
                        av |= bit(target2);
                    }
                }
                _ => {}
            }
        }
        av
    };

    loop {
        // 1. Relocate as many remaining terrains as currently have a legal candidate (preferring
        //    destinations outside `avoid` and non-blocking).
        let mut relocated_any = true;
        while rem_alive != 0 && relocated_any {
            relocated_any = false;
            let avoid = rem_avoid(s_cur, next_idx, done_mask);
            for idx in 0..n_init {
                if (rem_alive & (1u8 << idx)) == 0 {
                    continue;
                }
                let kind = rem_kinds[idx];
                let cands = candidate_relocs_for_wit(s_cur, wit, kind, avoid, false);
                if let Some(&(op, alt_op, src)) = cands.as_slice().first() {
                    if let Ok(mv) = terrain_op_to_move(op) {
                        if Minions::is_legal(s_cur, &mv) {
                            s_cur.apply_in_place(&mv);
                            acts.push(mv);
                            ops.push(op);
                            alt_ops.push(alt_op);
                            cards = cards.saturating_add(src.cards);
                            rem_alive &= !(1u8 << idx);
                            relocated_any = true;
                        }
                    }
                }
            }
        }
        // Skip already-applied moves.
        while next_idx < trimmed.len() && (done_mask & (1u64 << next_idx)) != 0 {
            next_idx += 1;
        }
        if next_idx >= trimmed.len() {
            break;
        }
        // 2. Apply front move if legal.
        let mv = trimmed[next_idx];
        if Minions::is_legal(s_cur, &mv) {
            s_cur.apply_in_place(&mv);
            acts.push(mv);
            done_mask |= 1u64 << next_idx;
            next_idx += 1;
            continue;
        }
        // 3. Front move is blocked (likely by a remaining terrain): hoist ONE later legal `Move`
        //    from `trimmed` to free a plain hex adjacent to an anchor (or move an anchor).
        let mut hoisted = false;
        if rem_alive != 0 {
            for j in (next_idx + 1)..trimmed.len() {
                if (done_mask & (1u64 << j)) != 0 {
                    continue;
                }
                if matches!(trimmed[j], MinionsMove::Move { .. })
                    && Minions::is_legal(s_cur, &trimmed[j])
                {
                    s_cur.apply_in_place(&trimmed[j]);
                    acts.push(trimmed[j]);
                    done_mask |= 1u64 << j;
                    hoisted = true;
                    break;
                }
            }
        }
        if !hoisted {
            return None;
        }
    }

    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    let won_or_reset = s_cur.winner != 0
        || (!start_post_reset && s_cur.post_reset_same_turn)
        || s_cur.scores != start_scores;
    if rem_alive != 0 && !won_or_reset {
        return None;
    }
    if !won_or_reset {
        let mut fc = *wit;
        fc.spells = SpellTurnSpec::EMPTY;
        let mut expected_survivors = 0u32;
        for f in cells(base.side_bb(0)) {
            let Some((_, u)) = base.piece_at(f) else {
                continue;
            };
            let k = fc.moves[f as usize];
            if k == MOVE_EXILE {
                continue;
            }
            expected_survivors += 1;
            let dst = if k == NO_MOVE || k == 0 {
                f
            } else {
                move_dest_opt(f as usize, k)? as u8
            };
            if s_cur.piece_at(dst) != Some((0, u)) {
                return None;
            }
        }
        let enemies_ok = cells(base.side_bb(1)).all(|e| {
            if fc.targets[e as usize] == TARGET_STAY {
                s_cur.piece_at(e).is_some()
            } else {
                s_cur.piece_at(e).is_none()
            }
        });
        if !enemies_ok || s_cur.side_bb(0).count_ones() != expected_survivors {
            return None;
        }
    }
    if !verify_actions_legal(base, &acts) {
        return None;
    }
    let mut fc = *wit;
    fc.spells = SpellTurnSpec::EMPTY;
    let raw_mana: u8 = ops
        .iter()
        .map(|op| match op.op {
            TERRAIN_OP_TERRAFORM => {
                let w = base
                    .piece_at(op.anchor)
                    .filter(|&(sd, _)| sd != base.side)
                    .map_or(0, |_| base.effective_ward_at(op.anchor));
                1u8.saturating_add(w)
            }
            _ => 0,
        })
        .sum();
    Some(TerrainRelocSchedule {
        mask: eff_mask,
        needs_mana_well: use_well,
        ops,
        alt_ops,
        cards_spent: cards,
        raw_mana_spent: raw_mana,
        witness: fc,
        actions: acts,
        end_state: s_cur.clone(),
    })
}

#[allow(clippy::too_many_arguments)]
fn search_reloc_perm(
    base: &MinionsState,
    s_cur: &MinionsState,
    acts_buf: &mut Vec<MinionsMove>,
    ops_buf: &mut Vec<TerrainOp>,
    alt_buf: &mut Vec<Option<TerrainOp>>,
    cards_cur: u8,
    use_well: bool,
    eff_mask: u8,
    wit: &TurnSpec,
    plan_actions: Option<&[MinionsMove]>,
    wit_hash: u128,
    rem_kinds_mask: u8,
    open_reloc_mask: Bb,
    memo: &mut RelocSearchMemo,
    depth_scratch: &mut [(
        Option<MinionsState>,
        Option<MinionsState>,
        Option<MinionsState>,
    )],
    leaf_try_slot: &mut Option<MinionsState>,
    leaf_fin_slot: &mut Option<MinionsState>,
    failed_leaves: &mut HashSet<ExactLeafKey>,
    budget: &mut ColdSatBudget,
) -> RelocScheduleVerdict {
    let _terrain_guard = TerrainSolveGuard::enter();
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;

    if rem_kinds_mask != 0 {
        let has_plan_actions = plan_actions.is_some();
        let bh = combat_board_hash(s_cur);
        let hk = combat_spell_hand_key(s_cur);
        let (mut a, mut b) = mix_u128(0xcbf29ce484222325, 0x9e3779b97f4a7c15, bh as u64);
        (a, b) = mix_u128(a, b, (bh >> 64) as u64);
        (a, b) = mix_u128(a, b, hk as u64);
        (a, b) = mix_u128(a, b, (hk >> 64) as u64);
        (a, b) = mix_u128(a, b, wit_hash as u64);
        (a, b) = mix_u128(a, b, (wit_hash >> 64) as u64);
        (a, b) = mix_u128(a, b, open_reloc_mask as u64);
        (a, b) = mix_u128(a, b, (open_reloc_mask >> 64) as u64);
        (a, b) = mix_u128(
            a,
            b,
            u64::from(rem_kinds_mask)
                | (u64::from(cards_cur) << 8)
                | (u64::from(use_well) << 16)
                | (u64::from(has_plan_actions) << 17),
        );
        let state_key = RelocMemoKey {
            hash: finish_u128(a, b),
            rem_kinds_mask,
            cards_cur,
            use_well,
            has_plan_actions,
            open_reloc_mask,
            moves: wit.moves,
            targets: wit.targets,
            board: CombatBoardSnapshot::from_state(s_cur, false),
        };
        if memo.nodes_visited >= memo.node_limit {
            return RelocScheduleVerdict::Unknown;
        }
        if !memo.seen_states.insert(state_key) {
            return RelocScheduleVerdict::Impossible;
        }
        memo.nodes_visited += 1;
    }

    // Leaf (`rem_kinds_mask == 0`): first try directly replaying the already-verified combat
    // action plan `plan_actions` on `s_cur` (O(len) fast path handling combat spells with 0
    // `combat_fixpoint_step` / 0 `solve_post_terrain_combat` / 0 SAT); only fall back to
    // `combat_fixpoint_step` + `solve_post_terrain_combat` if direct replay fails.
    if rem_kinds_mask == 0 {
        let mut fc = *wit;
        fc.spells = SpellTurnSpec::EMPTY;
        if let Some(p_acts) = plan_actions {
            let trimmed = if !s_cur.spawn_locked
                && matches!(p_acts.last(), Some(MinionsMove::EndPhase))
            {
                &p_acts[..p_acts.len() - 1]
            } else {
                p_acts
            };
            let s_try = clone_state_into(leaf_try_slot, s_cur);
            let mut all_ok = true;
            for mv in trimmed {
                if !Minions::is_legal(s_try, mv) {
                    all_ok = false;
                    break;
                }
                s_try.apply_in_place(mv);
            }
            if all_ok {
                let won_or_reset = s_try.winner != 0
                    || (!start_post_reset && s_try.post_reset_same_turn)
                    || s_try.scores != start_scores;
                let spec_ok = if won_or_reset {
                    true
                } else {
                    let mut expected_survivors = 0u32;
                    let mut friends_ok = true;
                    for f in cells(base.side_bb(0)) {
                        let Some((_, u)) = base.piece_at(f) else {
                            continue;
                        };
                        let k = fc.moves[f as usize];
                        if k == MOVE_EXILE {
                            continue;
                        }
                        expected_survivors += 1;
                        let dst = if k == NO_MOVE || k == 0 {
                            f
                        } else if let Some(d) = move_dest_opt(f as usize, k) {
                            d as u8
                        } else {
                            friends_ok = false;
                            break;
                        };
                        if s_try.piece_at(dst) != Some((0, u)) {
                            friends_ok = false;
                            break;
                        }
                    }
                    let enemies_ok = friends_ok
                        && cells(base.side_bb(1)).all(|e| {
                            if fc.targets[e as usize] == TARGET_STAY {
                                s_try.piece_at(e).is_some()
                            } else {
                                s_try.piece_at(e).is_none()
                            }
                        });
                    enemies_ok && s_try.side_bb(0).count_ones() == expected_survivors
                };
                if spec_ok {
                    let mut all_acts = Vec::with_capacity(acts_buf.len() + trimmed.len());
                    all_acts.extend_from_slice(acts_buf);
                    all_acts.extend_from_slice(trimmed);
                    if verify_actions_legal(base, &all_acts) {
                        let raw_mana: u8 = ops_buf
                            .iter()
                            .map(|op| match op.op {
                                TERRAIN_OP_TERRAFORM => {
                                    let w = base
                                        .piece_at(op.anchor)
                                        .filter(|&(sd, _)| sd != base.side)
                                        .map_or(0, |_| base.effective_ward_at(op.anchor));
                                    1u8.saturating_add(w)
                                }
                                _ => 0,
                            })
                            .sum();
                        return RelocScheduleVerdict::Found(TerrainRelocSchedule {
                            mask: eff_mask,
                            needs_mana_well: use_well,
                            ops: ops_buf.clone(),
                            alt_ops: alt_buf.clone(),
                            cards_spent: cards_cur,
                            raw_mana_spent: raw_mana,
                            witness: fc,
                            actions: all_acts,
                            end_state: s_try.clone(),
                        });
                    }
                }
            }
        }
        let mut tracker = init_combat_tracker(s_cur, wit);
        let acts_base_len = acts_buf.len();
        let s_fin = clone_state_into(leaf_fin_slot, s_cur);
        combat_fixpoint_step(
            s_fin,
            &fc,
            &mut tracker,
            acts_buf,
            start_post_reset,
            start_scores,
            true,
        );
        if combat_witness_complete(
            start_post_reset,
            start_scores,
            s_fin,
            &fc,
            tracker.pending,
            tracker.exile_pending,
            tracker.fid.done_kills,
            tracker.fid.declared_kills,
        ) {
            let raw_mana: u8 = ops_buf
                .iter()
                .map(|op| match op.op {
                    TERRAIN_OP_TERRAFORM => {
                        let w = base
                            .piece_at(op.anchor)
                            .filter(|&(sd, _)| sd != base.side)
                            .map_or(0, |_| base.effective_ward_at(op.anchor));
                        1u8.saturating_add(w)
                    }
                    _ => 0,
                })
                .sum();
            let fin_acts = acts_buf.clone();
            acts_buf.truncate(acts_base_len);
            return RelocScheduleVerdict::Found(TerrainRelocSchedule {
                mask: eff_mask,
                needs_mana_well: use_well,
                ops: ops_buf.clone(),
                alt_ops: alt_buf.clone(),
                cards_spent: cards_cur,
                raw_mana_spent: raw_mana,
                witness: fc,
                actions: fin_acts,
                end_state: s_fin.clone(),
            });
        }
        if memo.nodes_visited >= memo.node_limit {
            acts_buf.truncate(acts_base_len);
            return RelocScheduleVerdict::Unknown;
        }
        memo.nodes_visited += 1;
        // Pre-filtered, stripped-board-deduplicated, cold-SAT-capped residual combat check.
        let rem_spec = build_residual_combat_spec(s_fin, &fc, &tracker);
        let combat_res = solve_post_terrain_combat(s_fin, &rem_spec, failed_leaves, budget);
        match combat_res {
            PostTerrainCombatResult::Ok(end_state, rem_acts) => {
                let mut all_acts = Vec::with_capacity(acts_buf.len() + rem_acts.len());
                all_acts.extend_from_slice(acts_buf);
                all_acts.extend(rem_acts);
                if verify_actions_legal(base, &all_acts) {
                    let raw_mana: u8 = ops_buf
                        .iter()
                        .map(|op| match op.op {
                            TERRAIN_OP_TERRAFORM => {
                                let w = base
                                    .piece_at(op.anchor)
                                    .filter(|&(sd, _)| sd != base.side)
                                    .map_or(0, |_| base.effective_ward_at(op.anchor));
                                1u8.saturating_add(w)
                            }
                            _ => 0,
                        })
                        .sum();
                    acts_buf.truncate(acts_base_len);
                    return RelocScheduleVerdict::Found(TerrainRelocSchedule {
                        mask: eff_mask,
                        needs_mana_well: use_well,
                        ops: ops_buf.clone(),
                        alt_ops: alt_buf.clone(),
                        cards_spent: cards_cur,
                        raw_mana_spent: raw_mana,
                        witness: fc,
                        actions: all_acts,
                        end_state,
                    });
                }
            }
            PostTerrainCombatResult::BudgetCapped => {
                acts_buf.truncate(acts_base_len);
                return RelocScheduleVerdict::Unknown;
            }
            PostTerrainCombatResult::Failed => {}
        }
        acts_buf.truncate(acts_base_len);
        return RelocScheduleVerdict::Impossible;
    }

    let acts_base_len = acts_buf.len();
    let ops_base_len = ops_buf.len();
    let ((s_next_slot, s_step_slot, s_assist_slot), rest_depth) =
        depth_scratch.split_first_mut().unwrap();

    let mut phase0_empty_mask: u8 = 0;

    // Phase 0 (`advance_first == false`): try relocating EVERY remaining kind in `rem_kinds_mask`
    // BEFORE advancing combat prefix (preserves t=0 anchors and covers all `r! <= 24` causal
    // terrain orderings, deduplicated by `(s_cur, rem_kinds_mask, ...)`).
    {
        let avoid = witness_avoid_bb_with_actions(s_cur, wit, plan_actions);
        for ti in 0..NUM_TERRAINS {
            let bit_i = 1u8 << ti;
            if (rem_kinds_mask & bit_i) == 0 {
                continue;
            }
            let kind = TerrainKind::ALL[ti];
            let next_rem_mask = rem_kinds_mask & !bit_i;
            let cands = candidate_relocs_for_wit(s_cur, wit, kind, avoid, false);
            if cands.is_empty() {
                phase0_empty_mask |= bit_i;
            }
            let mut tried_nonblocking_native = false;
            for &(op, alt_op, src) in cands.as_slice() {
                let Ok(mv) = terrain_op_to_move(op) else {
                    continue;
                };
                // Exact last-terrain non-blocking native dedup: when `next_rem_mask == 0` and
                // `open_reloc_mask == 0`, two `TERRAIN_OP_NATIVE` destinations that are both
                // outside `avoid` and `!terrain_blocks_wit_combat` produce identical reachable
                // sets, greedy steps, and SAT encodings at the leaf (blocking/avoid candidates
                // and Phase 1 are NEVER pruned).
                if next_rem_mask == 0
                    && open_reloc_mask == 0
                    && src.op == TERRAIN_OP_NATIVE
                    && !has(avoid, op.dst)
                    && !terrain_blocks_wit_combat(s_cur, wit, kind, op.dst)
                {
                    if tried_nonblocking_native {
                        continue;
                    }
                    tried_nonblocking_native = true;
                }
                let s_next = clone_state_into(s_next_slot, s_cur);
                s_next.apply_in_place(&mv);
                acts_buf.push(mv);
                ops_buf.push(op);
                alt_buf.push(alt_op);
                let next_cards = cards_cur.saturating_add(src.cards);

                let res = search_reloc_perm(
                    base,
                    s_next,
                    acts_buf,
                    ops_buf,
                    alt_buf,
                    next_cards,
                    use_well,
                    eff_mask,
                    wit,
                    plan_actions,
                    wit_hash,
                    next_rem_mask,
                    open_reloc_mask,
                    memo,
                    rest_depth,
                    leaf_try_slot,
                    leaf_fin_slot,
                    failed_leaves,
                    budget,
                );
                acts_buf.truncate(acts_base_len);
                ops_buf.truncate(ops_base_len);
                alt_buf.truncate(ops_base_len);
                match res {
                    RelocScheduleVerdict::Found(mut found) => {
                        for c in 0..NUM_CELLS {
                            if (found.witness.moves[c] == NO_MOVE || found.witness.moves[c] == 0)
                                && wit.moves[c] != NO_MOVE
                            {
                                found.witness.moves[c] = wit.moves[c];
                            }
                            if found.witness.targets[c] == TARGET_STAY
                                && wit.targets[c] != TARGET_STAY
                            {
                                found.witness.targets[c] = wit.targets[c];
                            }
                        }
                        return RelocScheduleVerdict::Found(found);
                    }
                    RelocScheduleVerdict::Unknown => {
                        return RelocScheduleVerdict::Unknown;
                    }
                    RelocScheduleVerdict::Impossible => {}
                }
            }
            // Phase 0b (`t = 0` open-relocator assist preserving `plan_actions`!):
            // When no `t = 0` relocation is legal yet (e.g. a surrounded `NECRO_TERRAIN`) and
            // `plan_actions` is intact, move an uncommitted `Open` friendly unit (never touched by
            // `plan_actions`) to open a plain anchor hex BEFORE advancing combat, so direct
            // `plan_actions` replay at the leaf succeeds in O(len) even on combat-spell plans!
            if cands.is_empty() && open_reloc_mask != 0 && plan_actions.is_some() {
                let clean_open = open_reloc_mask & !avoid;
                if clean_open != 0 {
                    if let Some((from, to, assist_mv)) =
                        find_open_relocator_assist(s_cur, kind, clean_open, avoid)
                    {
                        if !has(avoid, to) {
                            if let Some(k_assist) = offset_index(from, to) {
                                let s_assist = clone_state_into(s_assist_slot, s_cur);
                                s_assist.apply_in_place(&assist_mv);
                                let mut wit_assist = *wit;
                                wit_assist.moves[from as usize] = k_assist;
                                let wit_assist_hash = combat_spec_hash(&wit_assist);
                                let patched_open = open_reloc_mask & !bit(from);
                                let assist_cands = candidate_relocs_for_wit(
                                    s_assist,
                                    &wit_assist,
                                    kind,
                                    avoid,
                                    false,
                                );
                                acts_buf.push(assist_mv);
                                let acts_assist_len = acts_buf.len();
                                for &(op, alt_op, src) in assist_cands.as_slice() {
                                    let Ok(mv) = terrain_op_to_move(op) else {
                                        continue;
                                    };
                                    let s_next = clone_state_into(s_next_slot, s_assist);
                                    s_next.apply_in_place(&mv);
                                    acts_buf.push(mv);
                                    ops_buf.push(op);
                                    alt_buf.push(alt_op);
                                    let next_cards = cards_cur.saturating_add(src.cards);
                                    let res = search_reloc_perm(
                                        base,
                                        s_next,
                                        acts_buf,
                                        ops_buf,
                                        alt_buf,
                                        next_cards,
                                        use_well,
                                        eff_mask,
                                        &wit_assist,
                                        plan_actions,
                                        wit_assist_hash,
                                        next_rem_mask,
                                        patched_open,
                                        memo,
                                        rest_depth,
                                        leaf_try_slot,
                                        leaf_fin_slot,
                                        failed_leaves,
                                        budget,
                                    );
                                    acts_buf.truncate(acts_assist_len);
                                    ops_buf.truncate(ops_base_len);
                                    alt_buf.truncate(ops_base_len);
                                    match res {
                                        RelocScheduleVerdict::Found(mut found) => {
                                            acts_buf.truncate(acts_base_len);
                                            found.witness.moves[from as usize] = k_assist;
                                            return RelocScheduleVerdict::Found(found);
                                        }
                                        RelocScheduleVerdict::Unknown => {
                                            acts_buf.truncate(acts_base_len);
                                            return RelocScheduleVerdict::Unknown;
                                        }
                                        RelocScheduleVerdict::Impossible => {}
                                    }
                                }
                                acts_buf.truncate(acts_base_len);
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase 1 (`advance_first == true`): advance live combat prefix ONCE (enables mid-turn
    // move/attack-then-relocate like `midturnInst` and attack-unlocked causal chains!), then try
    // EVERY remaining kind in `rem_kinds_mask`.
    {
        let s_step = clone_state_into(s_step_slot, s_cur);
        let mut wit_step = *wit;
        let mut tr = init_combat_tracker(s_step, &wit_step);
        combat_fixpoint_step(
            s_step,
            &wit_step,
            &mut tr,
            acts_buf,
            start_post_reset,
            start_scores,
            false,
        );
        let reset =
            (!start_post_reset && s_step.post_reset_same_turn) || s_step.scores != start_scores;
        if s_step.winner != 0 || reset {
            let win_acts = acts_buf.clone();
            acts_buf.truncate(acts_base_len);
            return RelocScheduleVerdict::Found(TerrainRelocSchedule {
                mask: eff_mask,
                needs_mana_well: use_well,
                ops: ops_buf.clone(),
                alt_ops: alt_buf.clone(),
                cards_spent: cards_cur,
                raw_mana_spent: 0,
                witness: *wit,
                actions: win_acts,
                end_state: s_step.clone(),
            });
        }
        let advanced = acts_buf.len() > acts_base_len;
        if advanced || (phase0_empty_mask != 0 && open_reloc_mask != 0) {
        wit_step = build_residual_combat_spec(s_step, &wit_step, &tr);
        let avoid = witness_avoid_bb(s_step, &wit_step, tr.pending);
        let wit_step_hash = combat_spec_hash(&wit_step);
        let acts_p1_base = acts_buf.len();

        for ti in 0..NUM_TERRAINS {
            let bit_i = 1u8 << ti;
            if (rem_kinds_mask & bit_i) == 0 {
                continue;
            }
            if !advanced && (phase0_empty_mask & bit_i) == 0 {
                continue;
            }
            let kind = TerrainKind::ALL[ti];
            let next_rem_mask = rem_kinds_mask & !bit_i;
            let mut cands = if advanced {
                candidate_relocs_for_wit(s_step, &wit_step, kind, avoid, false)
            } else {
                TopRelocCands {
                    len: 0,
                    items: [(
                        TerrainOp::new(TerrainKind::Firestorm, 0, NO_CELL, NO_CELL),
                        None,
                        TerrainSource {
                            op: 0,
                            anchor: NO_CELL,
                            cards: u8::MAX,
                            raw_mana: u8::MAX,
                            phi_cost: u8::MAX,
                            enemy_anchor: false,
                            needs_mana_well: false,
                        },
                    ); 4],
                }
            };

            // On partial queries (`open_reloc_mask != 0`), if no relocation is legal yet after
            // advancing committed moves, check whether an uncommitted `Open` friendly unit can
            // move into anchor range (using `s_assist_slot` so `s_step` stays clean across `ti`).
            let mut patched_open = open_reloc_mask;
            let mut assist_patch: Option<(u8, u8)> = None;
            let s_branch: &MinionsState = if cands.is_empty() && open_reloc_mask != 0 {
                if let Some((from, to, mv)) =
                    find_open_relocator_assist(s_step, kind, open_reloc_mask, avoid)
                {
                    let s_assist = clone_state_into(s_assist_slot, s_step);
                    s_assist.apply_in_place(&mv);
                    acts_buf.push(mv);
                    patched_open &= !bit(from);
                    if let Some(k) = offset_index(from, to) {
                        assist_patch = Some((from, k));
                    }
                    cands = candidate_relocs_for_wit(s_assist, &wit_step, kind, avoid, false);
                    s_assist
                } else {
                    s_step
                }
            } else {
                s_step
            };
            if !cands.is_empty() {
                let acts_adv_len = acts_buf.len();
                let mut tried_nonblocking_native = false;
                for &(op, alt_op, src) in cands.as_slice() {
                    let Ok(mv) = terrain_op_to_move(op) else {
                        continue;
                    };
                    if next_rem_mask == 0
                        && patched_open == 0
                        && src.op == TERRAIN_OP_NATIVE
                        && !has(avoid, op.dst)
                        && !terrain_blocks_wit_combat(s_branch, &wit_step, kind, op.dst)
                    {
                        if tried_nonblocking_native {
                            continue;
                        }
                        tried_nonblocking_native = true;
                    }
                    let s_next = clone_state_into(s_next_slot, s_branch);
                    s_next.apply_in_place(&mv);
                    acts_buf.push(mv);
                    ops_buf.push(op);
                    alt_buf.push(alt_op);
                    let next_cards = cards_cur.saturating_add(src.cards);

                    let res = search_reloc_perm(
                        base,
                        s_next,
                        acts_buf,
                        ops_buf,
                        alt_buf,
                        next_cards,
                        use_well,
                        eff_mask,
                        &wit_step,
                        None,
                        wit_step_hash,
                        next_rem_mask,
                        patched_open,
                        memo,
                        rest_depth,
                        leaf_try_slot,
                        leaf_fin_slot,
                        failed_leaves,
                        budget,
                    );
                    acts_buf.truncate(acts_adv_len);
                    ops_buf.truncate(ops_base_len);
                    alt_buf.truncate(ops_base_len);
                    match res {
                        RelocScheduleVerdict::Found(mut found) => {
                            acts_buf.truncate(acts_base_len);
                            for c in 0..NUM_CELLS {
                                if (found.witness.moves[c] == NO_MOVE
                                    || found.witness.moves[c] == 0)
                                    && wit.moves[c] != NO_MOVE
                                {
                                    found.witness.moves[c] = wit.moves[c];
                                }
                                if found.witness.targets[c] == TARGET_STAY
                                    && wit.targets[c] != TARGET_STAY
                                {
                                    found.witness.targets[c] = wit.targets[c];
                                }
                            }
                            if let Some((from, k)) = assist_patch {
                                found.witness.moves[from as usize] = k;
                            }
                            return RelocScheduleVerdict::Found(found);
                        }
                        RelocScheduleVerdict::Unknown => {
                            acts_buf.truncate(acts_base_len);
                            return RelocScheduleVerdict::Unknown;
                        }
                        RelocScheduleVerdict::Impossible => {}
                    }
                }
            }
            acts_buf.truncate(acts_p1_base);
        }
        }
        acts_buf.truncate(acts_base_len);
    }

    // Phase 2 (fallback exiled-anchor assist, `Carbon #1616 S4.1`): only when Phase 0 and Phase 1
    // both fail and some terrain kind had no `t = 0` candidate, check whether a ready anchor of
    // `kind` committed to `MOVE_EXILE` (`DestCommit::Exiled`) can `Move` onto a hex adjacent to
    // an empty plain hex, relocate `kind`, and still be exiled at its new hex.
    if phase0_empty_mask != 0 {
        let me = s_cur.side;
        let mut exile_mask: Bb = 0;
        for f in cells(s_cur.side_bb(me)) {
            if wit.moves[f as usize] == MOVE_EXILE && (s_cur.pstate[f as usize] & EXHAUSTED) == 0 {
                exile_mask |= bit(f);
            }
        }
        if exile_mask != 0 {
            let avoid = witness_avoid_bb_direct(s_cur, wit);
            let necro_banned = s_cur
                .spells
                .as_deref()
                .is_some_and(|sp| sp.terrain_necro_just_picked[me as usize]);
            for ti in 0..NUM_TERRAINS {
                let bit_i = 1u8 << ti;
                if (phase0_empty_mask & bit_i) == 0 {
                    continue;
                }
                let kind = TerrainKind::ALL[ti];
                let next_rem_mask = rem_kinds_mask & !bit_i;
                // Only move an exiled unit that itself anchors `kind` (an exiled unit merely
                // adjacent to an anchor already vacates its hex in Phase 1 by exiling directly).
                let mut anchor_exiles: Bb = 0;
                for f in cells(exile_mask) {
                    if let Some((_, u)) = s_cur.piece_at(f) {
                        if s_cur.unit_def_for(me, u).can_spawn_terrain(kind)
                            && !(u == Unit::NECROMANCER && necro_banned)
                        {
                            anchor_exiles |= bit(f);
                        }
                    }
                }
                if anchor_exiles == 0 {
                    continue;
                }
                if let Some((from, to, assist_mv)) =
                    find_open_relocator_assist(s_cur, kind, anchor_exiles, avoid)
                {
                    let s_assist = clone_state_into(s_assist_slot, s_cur);
                    s_assist.apply_in_place(&assist_mv);
                    let mut wit_assist = *wit;
                    wit_assist.moves[from as usize] = NO_MOVE;
                    wit_assist.moves[to as usize] = MOVE_EXILE;
                    let wit_assist_hash = combat_spec_hash(&wit_assist);
                    let assist_cands =
                        candidate_relocs_for_wit(s_assist, &wit_assist, kind, avoid, false);
                    acts_buf.push(assist_mv);
                    let acts_assist_len = acts_buf.len();
                    for &(op, alt_op, src) in assist_cands.as_slice() {
                        let Ok(mv) = terrain_op_to_move(op) else {
                            continue;
                        };
                        let s_next = clone_state_into(s_next_slot, s_assist);
                        s_next.apply_in_place(&mv);
                        acts_buf.push(mv);
                        ops_buf.push(op);
                        alt_buf.push(alt_op);
                        let next_cards = cards_cur.saturating_add(src.cards);
                        let res = search_reloc_perm(
                            base,
                            s_next,
                            acts_buf,
                            ops_buf,
                            alt_buf,
                            next_cards,
                            use_well,
                            eff_mask,
                            &wit_assist,
                            None,
                            wit_assist_hash,
                            next_rem_mask,
                            open_reloc_mask,
                            memo,
                            rest_depth,
                            leaf_try_slot,
                            leaf_fin_slot,
                            failed_leaves,
                            budget,
                        );
                        acts_buf.truncate(acts_assist_len);
                        ops_buf.truncate(ops_base_len);
                        alt_buf.truncate(ops_base_len);
                        match res {
                            RelocScheduleVerdict::Found(mut found) => {
                                acts_buf.truncate(acts_base_len);
                                found.witness.moves[to as usize] = wit.moves[to as usize];
                                found.witness.moves[from as usize] = MOVE_EXILE;
                                for c in 0..NUM_CELLS {
                                    if (found.witness.moves[c] == NO_MOVE
                                        || found.witness.moves[c] == 0)
                                        && wit.moves[c] != NO_MOVE
                                    {
                                        found.witness.moves[c] = wit.moves[c];
                                    }
                                    if found.witness.targets[c] == TARGET_STAY
                                        && wit.targets[c] != TARGET_STAY
                                    {
                                        found.witness.targets[c] = wit.targets[c];
                                    }
                                }
                                return RelocScheduleVerdict::Found(found);
                            }
                            RelocScheduleVerdict::Unknown => {
                                acts_buf.truncate(acts_base_len);
                                return RelocScheduleVerdict::Unknown;
                            }
                            RelocScheduleVerdict::Impossible => {}
                        }
                    }
                    acts_buf.truncate(acts_base_len);
                }
            }
        }
    }

    RelocScheduleVerdict::Impossible
}

/// Build a residual combat `TurnSpec` containing only the moves, exiles, and targets not yet
/// completed in `tracker` on `s`.
fn build_residual_combat_spec(
    s: &MinionsState,
    orig: &TurnSpec,
    tracker: &CombatFixpointTracker,
) -> TurnSpec {
    let mut rem = TurnSpec::empty();
    let me = s.side;
    for o in cells(tracker.pending) {
        let d = tracker.want[o as usize];
        if d != NO_CELL && s.piece_at(o).is_some_and(|(sd, _)| sd == me) {
            if let Some(k) = offset_index(o, d) {
                rem.moves[o as usize] = k;
            }
        }
    }
    for o in cells(tracker.exile_pending) {
        let cur = tracker.exile_at[o as usize];
        if cur != NO_CELL && s.piece_at(cur).is_some_and(|(sd, _)| sd == me) {
            rem.moves[cur as usize] = MOVE_EXILE;
        }
    }
    for e in cells(s.side_bb(1 - me)) {
        if orig.targets[e as usize] != TARGET_STAY {
            rem.targets[e as usize] = orig.targets[e as usize];
        }
    }
    rem
}

/// Replay `actions` from `base` and return `true` iff every single move satisfies `Minions::is_legal`.
pub fn verify_actions_legal(base: &MinionsState, actions: &[MinionsMove]) -> bool {
    let mut s = base.clone();
    for mv in actions {
        if !Minions::is_legal(&s, mv) {
            return false;
        }
        s.apply_in_place(mv);
    }
    true
}

/// Rotate a `Query` 180 degrees to match `base.rotated()`.
fn rotate_query(base: &MinionsState, q: &Query) -> Query {
    let me = base.side;
    let mut orig_f: Vec<(u8, DestCommit)> = Vec::new();
    let mut orig_e: Vec<(u8, Fate)> = Vec::new();
    let mut fi = 0usize;
    let mut ei = 0usize;
    for c in 0..NUM_CELLS as u8 {
        if let Some((sd, _)) = base.piece_at(c) {
            if sd == me {
                let d = match q.dest[fi] {
                    DestCommit::At(h) => DestCommit::At(rot(h as usize) as u8),
                    other => other,
                };
                orig_f.push((rot(c as usize) as u8, d));
                fi += 1;
            } else {
                orig_e.push((rot(c as usize) as u8, q.fate[ei]));
                ei += 1;
            }
        }
    }
    orig_f.sort_by_key(|&(c, _)| c);
    orig_e.sort_by_key(|&(c, _)| c);
    Query {
        fate: orig_e.into_iter().map(|(_, f)| f).collect(),
        dest: orig_f.into_iter().map(|(_, d)| d).collect(),
    }
}

// ── Cached TerrainClearCtx & combat_decide_with_terrain ───────────────────────

/// Collision-safe key for complete queries (`!query_has_open(q)`) in
/// `TerrainClearCtx::failed_cleared_complete`.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CompleteQueryKey {
    fate: Vec<u8>,
    dest: Vec<u8>,
}

impl CompleteQueryKey {
    fn from_query(q: &Query) -> Self {
        let fate = q
            .fate
            .iter()
            .map(|f| match f {
                Fate::Open => 0,
                Fate::Stay => 1,
                Fate::Kill => 2,
                Fate::Unsummon => 3,
            })
            .collect();
        let dest = q
            .dest
            .iter()
            .map(|d| match d {
                DestCommit::At(c) => *c,
                DestCommit::Exiled => 254,
                DestCommit::Open => 255,
            })
            .collect();
        Self { fate, dest }
    }
}

/// Per-turn cached terrain-clearing solver context (`#1605 §2.1`, `#1621 M2`).
/// Lazily constructs `Root`s for each tested subset `M ⊆ T_0` (`<= 16`).
pub struct TerrainClearCtx {
    pub base: MinionsState,
    pub info: TerrainClearInfo,
    /// Active terrains on `base` that can directly affect combat legality (`relevant_combat_terrain_mask`).
    pub base_relevant_terrains: u8,
    /// Active terrains on `base` relevant to clearing/relocation schedules (`relevant_clear_mask`),
    /// including non-blocking terrains that may need vacating to open an `is_empty_plain` target2.
    pub base_clear_relevant_terrains: u8,
    /// Precomputed relevant nonzero clearable masks sorted by `(min_cards, min_phi, popcount, mask)`.
    sorted_rel_masks: [u8; 15],
    n_rel_masks: u8,
    /// Union of `sorted_rel_masks[..n_rel_masks]`.
    relaxed_mask: u8,
    /// Upper bound on cantrip mana gain from `Normalize` when clearing `relaxed_mask`.
    relaxed_norm_gain: u8,
    /// 128-bit uncleared root hash (`combat_board_hash(&base)` mixed with `combat_spell_hand_key(&base)`,
    /// inherently per `base.side` and shared across opponent-hand sibling worlds) used by
    /// `sync_terrain_sat_root` to clear `TERRAIN_*_SAT_CACHE` on turn-root change (`#398` #2C).
    root_sat_key: u128,
    roots: RefCell<[Option<Rc<Root>>; 16]>,
    /// Lazily cached boosted `Root` for `relaxed_mask` when `relaxed_norm_gain > 0`
    /// (preserves `disp_root_hash` and avoids rebuilding `Root::new` per query!).
    relaxed_boosted_root: RefCell<Option<Rc<Root>>>,
    /// Bounded collision-safe per-turn negative memo for `try_build_static_terrain_plan` keyed on
    /// exact `(stripped_terrains, spec.moves, spec.targets)`.
    failed_static_specs: RefCell<HashSet<StaticSpecKey, FixedState>>,
    /// Bounded collision-safe per-turn negative memo for complete queries in `try_cleared_masks`,
    /// mapping `(fate, dest)` -> `is_undecided` (`false` = `Reject`, `true` = `Undecided`).
    failed_cleared_complete: RefCell<HashMap<CompleteQueryKey, bool, FixedState>>,
    /// Wave 43: when `base` has a pending offer and `<= 1` card touches `(terrain ∪ combat)`,
    /// single dominating post-pick context `(dom_idx, ctx)` (0 extra work!).
    offer_dom: Option<(u8, Box<TerrainClearCtx>)>,
    /// Wave 43 / Generaling: when `base` has >= 2 distinct offers touching `(terrain ∪ combat)`,
    /// isolated per-branch contexts `(slot_idx, ctx)` preventing cross-stage slot mixing.
    offer_split: Option<Vec<(u8, TerrainClearCtx)>>,
}

#[inline]
fn terrain_root_sat_key(base: &MinionsState) -> u128 {
    let bh = combat_board_hash(base);
    let hk = combat_spell_hand_key(base);
    let (mut a, mut b) = mix_u128(0xcbf29ce484222325, 0x9e3779b97f4a7c15, bh as u64);
    (a, b) = mix_u128(a, b, (bh >> 64) as u64);
    (a, b) = mix_u128(a, b, hk as u64);
    (a, b) = mix_u128(a, b, (hk >> 64) as u64);
    finish_u128(a, b)
}

impl TerrainClearCtx {
    /// Create a new cached terrain combat context for canonical turn-start state `base`.
    pub fn new(base: &MinionsState) -> Self {
        let info = TerrainClearInfo::compute(base);
        let base_relevant_terrains = relevant_combat_terrain_mask(base);
        let base_clear_relevant_terrains = relevant_clear_mask(base, &info, base_relevant_terrains);
        let mut sorted_rel_masks = [0u8; 15];
        let mut n_rel_masks = 0usize;
        let mut relaxed_mask = 0u8;
        if base_relevant_terrains != 0 {
            let mut m = info.t0_mask;
            while m != 0 {
                if (info.clearable_masks & (1u16 << m)) != 0
                    && (m & !base_clear_relevant_terrains) == 0
                    && (m & base_relevant_terrains) != 0
                {
                    sorted_rel_masks[n_rel_masks] = m;
                    n_rel_masks += 1;
                    relaxed_mask |= m;
                }
                m = (m - 1) & info.t0_mask;
            }
            sorted_rel_masks[..n_rel_masks].sort_unstable_by_key(|&mk| {
                (
                    info.min_cards_for_mask[mk as usize],
                    info.min_phi_for_mask[mk as usize],
                    mk.count_ones(),
                    mk,
                )
            });
        }
        let relaxed_norm_gain = max_normalize_mana_gain(base, relaxed_mask);
        let root_sat_key = terrain_root_sat_key(base);
        let mut offer_dom = None;
        let mut offer_split = None;
        if base.spells_enabled {
            if let Some(sp) = base.spells.as_deref() {
                if let Some(pool) = sp.cold.offered {
                    let active = sp.cold.active_mask;
                    let mut touch_slots: Vec<u8> = Vec::new();
                    let mut cm = pool.canon_mask();
                    while cm != 0 {
                        let i = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        if let Some(s) = pool.get(i) {
                            if spell_touches_terrain_combat(active, s) {
                                touch_slots.push(i as u8);
                            }
                        }
                    }
                    if touch_slots.len() >= 2 {
                        let mut branches = Vec::with_capacity(touch_slots.len());
                        for slot_idx in touch_slots {
                            let mut sb = base.clone();
                            sb.apply_in_place(&MinionsMove::PickSpell { idx: slot_idx });
                            branches.push((slot_idx, TerrainClearCtx::new(&sb)));
                        }
                        offer_split = Some(branches);
                    } else {
                        let dom_idx = touch_slots.first().copied().unwrap_or(0u8);
                        let mut sd = base.clone();
                        sd.apply_in_place(&MinionsMove::PickSpell { idx: dom_idx });
                        offer_dom = Some((dom_idx, Box::new(TerrainClearCtx::new(&sd))));
                    }
                }
            }
        }
        Self {
            base: base.clone(),
            info,
            base_relevant_terrains,
            base_clear_relevant_terrains,
            sorted_rel_masks,
            n_rel_masks: n_rel_masks as u8,
            relaxed_mask,
            relaxed_norm_gain,
            root_sat_key,
            roots: RefCell::new(Default::default()),
            relaxed_boosted_root: RefCell::new(None),
            failed_static_specs: RefCell::new(HashSet::with_hasher(FixedState::default())),
            failed_cleared_complete: RefCell::new(HashMap::with_hasher(FixedState::default())),
            offer_dom,
            offer_split,
        }
    }

    /// True iff `self` split an active distinct offer into two independent branch contexts.
    #[inline]
    pub fn has_offer_split(&self) -> bool {
        self.offer_split.is_some()
    }

    /// Lazily fetch or build `Rc<Root>` for static state `clear_mask_state(&self.base, mask)`.
    pub fn root_for_mask(&self, mask: u8) -> Rc<Root> {
        let idx = (mask & 0x0F) as usize;
        let mut arr = self.roots.borrow_mut();
        if let Some(r) = arr[idx].as_ref() {
            return Rc::clone(r);
        }
        let s_m = clear_mask_state(&self.base, mask & 0x0F);
        let r = Rc::new(Root::new(&s_m));
        arr[idx] = Some(Rc::clone(&r));
        r
    }

    /// Lazily fetch or build `Rc<Root>` for `self.relaxed_mask` with `+self.relaxed_norm_gain` mana.
    fn root_for_relaxed_probe(&self) -> (Rc<Root>, u8) {
        if self.relaxed_norm_gain == 0 {
            return (self.root_for_mask(self.relaxed_mask), 0);
        }
        let mut slot = self.relaxed_boosted_root.borrow_mut();
        if let Some(r) = slot.as_ref() {
            return (Rc::clone(r), self.relaxed_norm_gain);
        }
        let mut s_boost = clear_mask_state(&self.base, self.relaxed_mask);
        if let Some(sp) = s_boost.spells.as_deref_mut() {
            sp.mana = sp.mana.saturating_add(self.relaxed_norm_gain as i8);
        }
        let r = Rc::new(Root::new(&s_boost));
        *slot = Some(Rc::clone(&r));
        (r, self.relaxed_norm_gain)
    }
}

/// Outcome of [`combat_decide_with_terrain`].
#[derive(Clone, Debug)]
pub enum TerrainCombatVerdict {
    /// Accepted with minimal cleared terrain mask `mask` (`0` = no terrain clearing needed).
    /// Whenever `mask != 0`, `schedule` is `Some(sched)` with a verified causal schedule
    /// (preventing partial-`Moves` dead ends per Carbon `#1621 M2` / Opus `A3`).
    Accept {
        mask: u8,
        plan: Box<Plan>,
        schedule: Option<TerrainRelocSchedule>,
    },
    /// Proven infeasible across `M = 0` and all clearable subsets `M ⊆ T_0`.
    Reject(Reason),
    /// Could not be decided on at least one feasible mask.
    Undecided(Reason),
}

thread_local! {
    /// Re-entrancy guard set for the dynamic extent of [`combat_decide_with_terrain`]
    /// and non-terrain combat realization fallbacks (`attack_part_combat_only`).
    static IN_TERRAIN_SOLVE: Cell<bool> = const { Cell::new(false) };
    /// Active uncleared terrain root `root_sat_key` tag attached to every
    /// `TERRAIN_*_SAT_CACHE` entry (`#404` Opus Guardrail 2 + Wave-14 Fix 14B.2).
    /// Tagging each LRU entry directly eliminates the destructive singleton root-switch wipe
    /// so all concurrent games on a worker thread stay hot in the 32-entry terrain SAT LRUs
    /// while preserving 100% exact `root_sat_key` isolation.
    static ACTIVE_TERRAIN_ROOT_TAG: Cell<u128> = const { Cell::new(0) };
}

/// Active `root_sat_key` tag for `TERRAIN_*_SAT_CACHE` isolation.
#[inline]
pub(crate) fn active_terrain_root_tag() -> u128 {
    ACTIVE_TERRAIN_ROOT_TAG.with(Cell::get)
}

/// RAII guard marking the current thread as inside terrain-clearing combat resolution
/// (or a non-terrain combat fallback) so nested `steps::turn_actions` / `combat_check`
/// calls solve combat strictly without re-entering [`combat_decide_with_terrain`] or clearing
/// additional terrains.
pub(crate) struct TerrainSolveGuard {
    prev_in_terrain: bool,
    prev_root_tag: u128,
}

impl TerrainSolveGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        let prev_in_terrain = IN_TERRAIN_SOLVE.with(|c| c.replace(true));
        let prev_root_tag = ACTIVE_TERRAIN_ROOT_TAG.with(Cell::get);
        Self {
            prev_in_terrain,
            prev_root_tag,
        }
    }

    #[inline]
    pub(crate) fn enter_with_root(root_key: u128) -> Self {
        let prev_in_terrain = IN_TERRAIN_SOLVE.with(|c| c.replace(true));
        let prev_root_tag = if prev_in_terrain {
            ACTIVE_TERRAIN_ROOT_TAG.with(Cell::get)
        } else {
            ACTIVE_TERRAIN_ROOT_TAG.with(|c| c.replace(root_key))
        };
        Self {
            prev_in_terrain,
            prev_root_tag,
        }
    }
}

impl Drop for TerrainSolveGuard {
    #[inline]
    fn drop(&mut self) {
        IN_TERRAIN_SOLVE.with(|c| c.set(self.prev_in_terrain));
        ACTIVE_TERRAIN_ROOT_TAG.with(|c| c.set(self.prev_root_tag));
    }
}

/// Returns true while executing inside [`combat_decide_with_terrain`] or a non-terrain
/// combat realization fallback.
#[inline]
pub(crate) fn in_terrain_solve() -> bool {
    IN_TERRAIN_SOLVE.with(Cell::get)
}

/// Decide combat legality of `q` on `ctx` with bounded-FPT terrain clearing (`|T_0| <= 4`, `#1621 M2`):
/// 1. Tests `M = 0` first (0-cost fast path).
/// 2. Only if `M = 0` does not accept, iterates clearable subsets `M ⊆ T_0` in ascending
///    `(cards_needed, phi_needed)` order.
/// 3. For any mask requiring `>= 1` clearing/relocation (and crucially BEFORE returning `Accept`
///    whenever `|M| > c_normalize`), verifies [`has_valid_reloc_schedule_with_query`] so partial
///    `Stage::Moves` nodes never hit dead ends entering `Stage::CombatSpells`!
fn prepend_pick_to_verdict(
    base: &MinionsState,
    v: TerrainCombatVerdict,
    pick_idx: u8,
) -> TerrainCombatVerdict {
    match v {
        TerrainCombatVerdict::Accept {
            mask,
            mut plan,
            mut schedule,
        } => {
            if let Some(ref mut sched) = schedule {
                if plan_consumes_offered_card(base, &sched.actions) {
                    if !matches!(sched.actions.first(), Some(MinionsMove::PickSpell { .. })) {
                        sched
                            .actions
                            .insert(0, MinionsMove::PickSpell { idx: pick_idx });
                    }
                    sched.witness.spells.pick_offer = pick_idx + 1;
                } else {
                    sched.witness.spells.pick_offer = 0;
                }
            }
            if plan_consumes_offered_card(base, &plan.actions) {
                if !matches!(plan.actions.first(), Some(MinionsMove::PickSpell { .. })) {
                    plan.actions
                        .insert(0, MinionsMove::PickSpell { idx: pick_idx });
                }
                plan.spec.spells.pick_offer = pick_idx + 1;
            } else {
                plan.spec.spells.pick_offer = 0;
            }
            TerrainCombatVerdict::Accept {
                mask,
                plan,
                schedule,
            }
        }
        other => other,
    }
}

/// Evaluate `combat_decide_with_terrain` on a single explicit offer branch (`0` or `1`) of
/// `ctx.offer_split` (`W43A-8`: used at complete combat realization so Branch 1 is not dropped
/// when Branch 0 accepts).
pub fn combat_decide_with_terrain_offer_branch(
    ctx: &TerrainClearCtx,
    q: &Query,
    branch_idx: u8,
) -> Option<TerrainCombatVerdict> {
    let branches = ctx.offer_split.as_deref()?;
    let (slot_idx, sub) = branches
        .iter()
        .find(|(s, _)| *s == branch_idx)
        .or_else(|| branches.get(branch_idx as usize))?;
    Some(prepend_pick_to_verdict(
        &ctx.base,
        combat_decide_with_terrain(sub, q),
        *slot_idx,
    ))
}

pub fn combat_decide_with_terrain(ctx: &TerrainClearCtx, q: &Query) -> TerrainCombatVerdict {
    if let Some((dom_idx, sub)) = ctx.offer_dom.as_ref() {
        return prepend_pick_to_verdict(&ctx.base, combat_decide_with_terrain(sub, q), *dom_idx);
    }
    if let Some(branches) = ctx.offer_split.as_deref() {
        let mut first_reject: Option<TerrainCombatVerdict> = None;
        let mut first_undec: Option<TerrainCombatVerdict> = None;
        for &(slot_idx, ref sub) in branches {
            let v = combat_decide_with_terrain(sub, q);
            if matches!(v, TerrainCombatVerdict::Accept { .. }) {
                return prepend_pick_to_verdict(&ctx.base, v, slot_idx);
            }
            match v {
                TerrainCombatVerdict::Undecided(_) if first_undec.is_none() => {
                    first_undec = Some(v);
                }
                _ if first_reject.is_none() => first_reject = Some(v),
                _ => {}
            }
        }
        return first_undec
            .or(first_reject)
            .unwrap_or(TerrainCombatVerdict::Reject(Reason::NoPlan("empty offer_split")));
    }
    let _terrain_guard = TerrainSolveGuard::enter_with_root(ctx.root_sat_key);
    let mut budget = ColdSatBudget::for_query(q);
    // 1. Fast path: test `M = 0` first!
    let v0 = static_decide_on_mask(ctx, 0, q, &mut budget);
    match v0 {
        Verdict::Accept(plan) => {
            return TerrainCombatVerdict::Accept {
                mask: 0,
                plan,
                schedule: None,
            };
        }
        Verdict::Reject(r0) => {
            if ctx.info.t0_mask == 0 || (ctx.info.clearable_masks & !1u16) == 0 {
                return if budget.hit {
                    TerrainCombatVerdict::Undecided(r0)
                } else {
                    TerrainCombatVerdict::Reject(r0)
                };
            }
            return try_cleared_masks(ctx, q, r0, budget.hit, &mut budget, None);
        }
        Verdict::Undecided(r0) => {
            if ctx.info.t0_mask == 0 || (ctx.info.clearable_masks & !1u16) == 0 {
                return TerrainCombatVerdict::Undecided(r0);
            }
            return try_cleared_masks(ctx, q, r0, true, &mut budget, None);
        }
    }
}

/// Decide combat legality across ONLY nonzero relevant clearable masks `m != 0` (used by
/// `verify_complete_combat_spec` after `m = 0` has already been exhaustively ruled out).
pub fn combat_decide_with_terrain_cleared_only(
    ctx: &TerrainClearCtx,
    q: &Query,
) -> TerrainCombatVerdict {
    combat_decide_with_terrain_cleared_only_with_hint(ctx, q, None)
}

/// Like [`combat_decide_with_terrain_cleared_only`], optionally accepting a pre-computed
/// `s_relaxed` witness `(spec, actions)` (when `relaxed_norm_gain == 0`) so partial queries
/// immediately attempt `extract_minimal_blocking_mask` + `has_valid_reloc_schedule` without
/// discarding the SAT witness or re-running `probe_relaxed_mask_refute`.
pub fn combat_decide_with_terrain_cleared_only_with_hint(
    ctx: &TerrainClearCtx,
    q: &Query,
    relaxed_hint: Option<(&TurnSpec, &[MinionsMove])>,
) -> TerrainCombatVerdict {
    if let Some((dom_idx, sub)) = ctx.offer_dom.as_ref() {
        return prepend_pick_to_verdict(
            &ctx.base,
            combat_decide_with_terrain_cleared_only_with_hint(sub, q, None),
            *dom_idx,
        );
    }
    if let Some(branches) = ctx.offer_split.as_deref() {
        let mut first_reject: Option<TerrainCombatVerdict> = None;
        let mut first_undec: Option<TerrainCombatVerdict> = None;
        for &(slot_idx, ref sub) in branches {
            let v = combat_decide_with_terrain_cleared_only_with_hint(sub, q, None);
            if matches!(v, TerrainCombatVerdict::Accept { .. }) {
                return prepend_pick_to_verdict(&ctx.base, v, slot_idx);
            }
            match v {
                TerrainCombatVerdict::Undecided(_) if first_undec.is_none() => {
                    first_undec = Some(v);
                }
                _ if first_reject.is_none() => first_reject = Some(v),
                _ => {}
            }
        }
        return first_undec
            .or(first_reject)
            .unwrap_or(TerrainCombatVerdict::Reject(Reason::NoPlan("empty offer_split")));
    }
    let _terrain_guard = TerrainSolveGuard::enter_with_root(ctx.root_sat_key);
    if ctx.info.t0_mask == 0
        || (ctx.info.clearable_masks & !1u16) == 0
        || ctx.base_relevant_terrains == 0
    {
        return TerrainCombatVerdict::Reject(Reason::NoPlan("no relevant clearable terrain"));
    }
    let mut budget = ColdSatBudget::for_query(q);
    try_cleared_masks(
        ctx,
        q,
        Reason::NoPlan("no cleared mask succeeded"),
        false,
        &mut budget,
        relaxed_hint,
    )
}

enum RelaxedProbe {
    Refuted(Reason),
    Witness(Plan),
    StaticZeroDispRefuted {
        norm_gain: u8,
        probe_root: Rc<Root>,
    },
    NotRefuted,
}

/// Upper bound on extra mana gainable from casting `Normalize` (a +1M cantrip) while clearing
/// terrains in `mask`. Must be added to `s_relaxed.mana` before using `s_relaxed` for refutation!
#[inline]
fn max_normalize_mana_gain(base: &MinionsState, mask: u8) -> u8 {
    if mask == 0 || !base.spells_enabled || base.side_has_inf_mana(base.side) {
        return 0;
    }
    let Some(sp) = base.spells.as_deref() else {
        return 0;
    };
    let h = &sp.cold.hands[base.side as usize];
    let c_norm = h[SpellId::Normalize.index()];
    if c_norm == 0 {
        return 0;
    }
    let c_rep = h[SpellId::Repeat.index()];
    c_norm
        .saturating_add(c_rep)
        .min(mask.count_ones() as u8)
}

/// Fast zero-SAT, zero-`disp_tier3` superset relaxation probe on `s_relaxed = clear_mask_state(base, relaxed_mask)`.
/// Removing terrains strictly relaxes combat legality (terrains only restrict movement/entry/
/// displacement), and adding `max_normalize_mana_gain` soundly upper-bounds any cantrip mana gained
/// from casting `Normalize` to clear terrains, so any `Refuted` verdict here mathematically rules
/// out `mask = 0` and EVERY subset `m ⊆ relaxed_mask` without looping over `m = 1..15`.
fn probe_relaxed_mask_refute(
    ctx: &TerrainClearCtx,
    q: &Query,
    budget: &mut ColdSatBudget,
) -> RelaxedProbe {
    if has_unencoded_midturn_state(&ctx.base) {
        return RelaxedProbe::NotRefuted;
    }
    let (probe_root, norm_gain) = ctx.root_for_relaxed_probe();
    let root: &Root = probe_root.as_ref();
    let s_r = &root.base;
    if let Some(reason) = static_terrain_necessary_reject(root, q) {
        return RelaxedProbe::Refuted(reason);
    }
    if !s_r.has_any_terrain_or_blockade()
        && !root.has_combat_spells
        && !root.has_disp_spells
        && !s_r.has_any_enemy_w5_trigger()
        && !has_enemy_damage(s_r)
    {
        match decide(root, q) {
            Verdict::Reject(r) => return RelaxedProbe::Refuted(r),
            Verdict::Accept(plan) => {
                return if norm_gain == 0 {
                    RelaxedProbe::Witness(*plan)
                } else {
                    RelaxedProbe::NotRefuted
                };
            }
            Verdict::Undecided(_) => {}
        }
    }
    if s_r.spells_enabled && direct_spell_dp_enabled() && !query_has_enemy_necro_kill(root, q) {
        let Some(q_fixes) = query_to_fixes(root, q) else {
            return RelaxedProbe::Refuted(Reason::NoPlan("illegal fix on relaxed terrain"));
        };
        match try_direct_on_query(root, q, &q_fixes) {
            DirectQueryOutcome::RefutedFull => {
                return RelaxedProbe::Refuted(Reason::NoPlan(
                    "refuted by direct spell DP on relaxed terrain",
                ));
            }
            DirectQueryOutcome::RefutedStaticZeroDisp => {
                return RelaxedProbe::StaticZeroDispRefuted {
                    norm_gain,
                    probe_root,
                };
            }
            DirectQueryOutcome::Witness(plan) => {
                return if norm_gain == 0 {
                    RelaxedProbe::Witness(plan)
                } else {
                    RelaxedProbe::NotRefuted
                };
            }
            DirectQueryOutcome::Escalate => {
                // Complete queries (`!query_has_open(q)`): run ONE cached SAT probe on `probe_root`
                // instead of falling through to up to 14 per-mask SAT calls in `try_cleared_masks`!
                if !query_has_open(q) && budget.allow_sat_for(s_r) {
                    let builds_before = sat_solver_builds();
                    let sat_out = complete_combat_sat_only_query(root, q, &q_fixes);
                    budget.record_since(builds_before);
                    match sat_out {
                        CompleteSingleSatOutcome::RefutedFull => {
                            return RelaxedProbe::Refuted(Reason::NoPlan(
                                "refuted by SAT on relaxed terrain",
                            ));
                        }
                        CompleteSingleSatOutcome::RefutedStaticZeroDisp => {
                            return RelaxedProbe::StaticZeroDispRefuted {
                                norm_gain,
                                probe_root,
                            };
                        }
                        CompleteSingleSatOutcome::Witness(plan) => {
                            return if norm_gain == 0 {
                                RelaxedProbe::Witness(plan)
                            } else {
                                RelaxedProbe::NotRefuted
                            };
                        }
                        CompleteSingleSatOutcome::Unresolved => {}
                    }
                }
            }
        }
    }
    RelaxedProbe::NotRefuted
}

/// Extract the exact minimal subset `m_used ⊆ relaxed_mask` of terrains on `base` whose removal
/// keeps `actions` step-by-step legal (adding `norm_gain` mana when probing a boosted plan).
fn extract_minimal_blocking_mask(
    base: &MinionsState,
    relaxed_mask: u8,
    norm_gain: u8,
    actions: &[MinionsMove],
) -> u8 {
    let mut m_used = relaxed_mask;
    for i in 0..NUM_TERRAINS {
        let bit_i = 1u8 << i;
        if (m_used & bit_i) == 0 {
            continue;
        }
        let cand = m_used & !bit_i;
        let mut s_cand = clear_mask_state(base, cand);
        if norm_gain > 0 {
            if let Some(sp) = s_cand.spells.as_deref_mut() {
                sp.mana = sp.mana.saturating_add(norm_gain as i8);
            }
        }
        if verify_actions_legal(&s_cand, actions) {
            m_used = cand;
        }
    }
    m_used
}

enum CombatMaskCache {
    Accept(Plan),
    Reject(Reason),
    Undecided(Reason),
}

#[inline]
fn is_win_or_board_reset(base: &MinionsState, end: &MinionsState) -> bool {
    end.winner != 0
        || (!base.post_reset_same_turn && end.post_reset_same_turn)
        || end.scores != base.scores
}

/// Under `win_only` (`enemy_necro_not_stay`), `legal::decide` returns a single winning witness
/// `spec` that can omit optional `At(c != orig)` movers (`#1623`), omit non-Necromancer
/// `Fate::Kill | Fate::Unsummon` targets (`legal.rs:8813`, `#1631`), or move a mover that could
/// legally stay at its origin (`#1630`, `#1631`). Returns `true` whenever another legal completion
/// on `mc` may exist (treating capped/Undecided static probes as `true`).
fn win_only_plan_incomplete_reloc(
    ctx: &TerrainClearCtx,
    root0: &Root,
    q: &Query,
    mc: u8,
    spec: &TurnSpec,
    budget: &mut ColdSatBudget,
) -> bool {
    // 1. Omitted `DestCommit::At(c != f.cell)` mover left stationary in `spec`.
    if root0.friends.iter().enumerate().any(|(fi, f)| {
        matches!(q.dest[fi], DestCommit::At(c) if c != f.cell)
            && matches!(spec.moves[f.cell as usize], 0 | NO_MOVE)
    }) {
        return true;
    }
    // 2. Omitted non-Necromancer `Fate::Kill | Fate::Unsummon` target (`legal.rs:8813`).
    if root0.enemies.iter().enumerate().any(|(ei, e)| {
        !ctx.base.stats_for(1 - ctx.base.side, e.unit).necromancer
            && matches!(q.fate[ei], Fate::Kill | Fate::Unsummon)
            && spec.targets[e.cell as usize] == TARGET_STAY
    }) {
        return true;
    }
    // 3. Optional `DestCommit::At(c != f.cell)` mover that moved in `spec` (`#1630`):
    //    pin one mover at a time to its origin; any non-`Reject` (incl. capped/Undecided)
    //    means a staying completion may exist.
    for (fi, f) in root0.friends.iter().enumerate() {
        if matches!(q.dest[fi], DestCommit::At(c) if c != f.cell)
            && !matches!(spec.moves[f.cell as usize], 0 | NO_MOVE)
        {
            let mut q_stay = q.clone();
            q_stay.dest[fi] = DestCommit::At(f.cell);
            if !matches!(
                static_decide_on_mask(ctx, mc, &q_stay, budget),
                Verdict::Reject(_)
            ) {
                return true;
            }
        }
    }
    false
}

fn try_cleared_masks(
    ctx: &TerrainClearCtx,
    q: &Query,
    fallback_reason: Reason,
    had_undecided: bool,
    budget: &mut ColdSatBudget,
    relaxed_hint: Option<(&TurnSpec, &[MinionsMove])>,
) -> TerrainCombatVerdict {
    let mut saw_undecided = had_undecided;
    let mut last_reason = fallback_reason;
    let n_rel = ctx.n_rel_masks as usize;
    if n_rel == 0 {
        return if saw_undecided || budget.hit {
            TerrainCombatVerdict::Undecided(last_reason)
        } else {
            TerrainCombatVerdict::Reject(last_reason)
        };
    }
    // Inductive O(F) necessary check for native-only clearing: if NO ready native spawner can move
    // and NO adjacent cell of any ready native spawner is or can become an empty plain hex under
    // `q`, ZERO terrains can ever be relocated!
    if !can_ever_do_first_native_reloc(&ctx.base, &ctx.info, &ctx.root_for_mask(0), q) {
        return if saw_undecided || budget.hit {
            TerrainCombatVerdict::Undecided(last_reason)
        } else {
            TerrainCombatVerdict::Reject(Reason::NoPlan("no native terrain anchor can act"))
        };
    }
    let rel_masks = &ctx.sorted_rel_masks[..n_rel];
    let relaxed_mask = ctx.relaxed_mask;
    let combat_rel = ctx.base_relevant_terrains;
    let is_open = query_has_open(q);
    let root0 = ctx.root_for_mask(0);
    let base_incomplete_reloc = is_open
        || q.dest.iter().any(|d| matches!(d, DestCommit::Exiled))
        || has_friendly_reloc_spells(&ctx.base)
        || has_unencoded_midturn_state(&ctx.base);
    let enemy_necro_not_stay = root0.enemies.iter().enumerate().any(|(ei, e)| {
        ctx.base.stats_for(1 - ctx.base.side, e.unit).necromancer
            && !matches!(q.fate[ei], Fate::Stay)
    });
    let complete_memo_key =
        if !is_open && budget.cap == u64::MAX && !terrain_legacy_relaxed_skip() {
            let key = CompleteQueryKey::from_query(q);
            if let Some(&cached_undec) = ctx.failed_cleared_complete.borrow().get(&key) {
                if !cached_undec || relaxed_hint.is_none() {
                    return if saw_undecided || cached_undec {
                        TerrainCombatVerdict::Undecided(last_reason)
                    } else {
                        TerrainCombatVerdict::Reject(last_reason)
                    };
                }
            }
            Some(key)
        } else {
            None
        };

    let mut failed_leaves: HashSet<ExactLeafKey> = HashSet::new();
    let mut reloc_memo = RelocSearchMemo::with_limit(if is_open {
        MAX_PARTIAL_RELOC_NODES
    } else {
        usize::MAX
    });
    let mut reloc_scratch = RelocScratch::default();
    let mut cached_relaxed_witness: Option<Plan> = None;
    let mut cached_relaxed_min_combat_mask: u8 = 0;
    let mut tried_hint_reloc_mask: u8 = 0;
    let mut used_hint = false;
    if let Some((w_hint, order_hint)) = relaxed_hint {
        if ctx.relaxed_norm_gain == 0 && !terrain_legacy_relaxed_skip() {
            used_hint = true;
            let m_used = extract_minimal_blocking_mask(&ctx.base, relaxed_mask, 0, order_hint);
            if m_used == 0 {
                if let Some((end, actions, won)) = replay_direct_order(&ctx.base, order_hint) {
                    if (won || sat_verify(&ctx.base, w_hint, &actions).is_ok())
                        && plan_spec_matches_query(&ctx.root_for_mask(0), q, w_hint)
                    {
                        return TerrainCombatVerdict::Accept {
                            mask: 0,
                            plan: Box::new(Plan {
                                actions,
                                spec: *w_hint,
                                won,
                                end,
                            }),
                            schedule: None,
                        };
                    }
                }
            } else if (ctx.info.clearable_masks & (1u16 << m_used)) != 0 {
                match has_valid_reloc_schedule_in(
                    &ctx.base,
                    w_hint,
                    Some(order_hint),
                    m_used,
                    Some(q),
                    Some(&ctx.info),
                    &mut reloc_memo,
                    &mut reloc_scratch,
                    &mut failed_leaves,
                    budget,
                ) {
                    RelocScheduleVerdict::Found(sched) => {
                        let out_plan = Box::new(Plan {
                            actions: sched.actions.clone(),
                            spec: sched.witness,
                            won: is_win_or_board_reset(&ctx.base, &sched.end_state),
                            end: sched.end_state.clone(),
                        });
                        return TerrainCombatVerdict::Accept {
                            mask: m_used,
                            plan: out_plan,
                            schedule: Some(sched),
                        };
                    }
                    RelocScheduleVerdict::Impossible => {
                        tried_hint_reloc_mask = m_used;
                        saw_undecided = true;
                        reloc_memo.seen_states.clear();
                        reloc_memo.nodes_visited = 0;
                    }
                    RelocScheduleVerdict::Unknown => {
                        if budget.hit {
                            return TerrainCombatVerdict::Undecided(Reason::NoPlan(
                                "terrain cold SAT budget exhausted",
                            ));
                        }
                        saw_undecided = true;
                        reloc_memo.seen_states.clear();
                        reloc_memo.nodes_visited = 0;
                    }
                }
            }
            let root_r = ctx.root_for_mask(relaxed_mask);
            if let Some((end, actions, won)) = replay_direct_order(&root_r.base, order_hint) {
                if (won || sat_verify(&root_r.base, w_hint, &actions).is_ok())
                    && plan_spec_matches_query(&root_r, q, w_hint)
                {
                    cached_relaxed_min_combat_mask = m_used & combat_rel;
                    cached_relaxed_witness = Some(Plan {
                        actions,
                        spec: *w_hint,
                        won,
                        end,
                    });
                }
            }
        }
    }
    if !used_hint && n_rel >= 2 && !terrain_legacy_relaxed_skip() {
        match probe_relaxed_mask_refute(ctx, q, budget) {
            RelaxedProbe::Refuted(reason) => {
                if let Some(key) = complete_memo_key {
                    let mut memo_map = ctx.failed_cleared_complete.borrow_mut();
                    if memo_map.len() < MAX_FAILED_CLEARED_COMPLETE {
                        memo_map.insert(key, false);
                    }
                }
                return TerrainCombatVerdict::Reject(reason);
            }
            RelaxedProbe::StaticZeroDispRefuted {
                norm_gain,
                probe_root,
            } => {
                let root_r: &Root = probe_root.as_ref();
                if !disp_tier2_may_help(root_r, q) {
                    if let Some(key) = complete_memo_key {
                        let mut memo_map = ctx.failed_cleared_complete.borrow_mut();
                        if memo_map.len() < MAX_FAILED_CLEARED_COMPLETE {
                            memo_map.insert(key, false);
                        }
                    }
                    return TerrainCombatVerdict::Reject(Reason::NoPlan(
                        "static zero-disp refuted and disp cannot help on relaxed terrain",
                    ));
                }
                if let Some(plan_r) = decide_disp_tier3_after_tier2(root_r, q, true) {
                    let m_used = extract_minimal_blocking_mask(
                        &ctx.base,
                        relaxed_mask,
                        norm_gain,
                        &plan_r.actions,
                    );
                    if m_used == 0 {
                        if let Some((end, actions, won)) =
                            replay_direct_order(&ctx.base, &plan_r.actions)
                        {
                            if (won || sat_verify(&ctx.base, &plan_r.spec, &actions).is_ok())
                                && plan_spec_matches_query(&ctx.root_for_mask(0), q, &plan_r.spec)
                            {
                                return TerrainCombatVerdict::Accept {
                                    mask: 0,
                                    plan: Box::new(Plan {
                                        actions,
                                        spec: plan_r.spec,
                                        won,
                                        end,
                                    }),
                                    schedule: None,
                                };
                            }
                        }
                    } else if (ctx.info.clearable_masks & (1u16 << m_used)) != 0 {
                        match has_valid_reloc_schedule_in(
                            &ctx.base,
                            &plan_r.spec,
                            Some(&plan_r.actions),
                            m_used,
                            Some(q),
                            Some(&ctx.info),
                            &mut reloc_memo,
                            &mut reloc_scratch,
                            &mut failed_leaves,
                            budget,
                        ) {
                            RelocScheduleVerdict::Found(sched) => {
                                let mut out_plan = Box::new(plan_r);
                                out_plan.spec = sched.witness;
                                out_plan.actions = sched.actions.clone();
                                out_plan.won = is_win_or_board_reset(&ctx.base, &sched.end_state);
                                out_plan.end = sched.end_state.clone();
                                return TerrainCombatVerdict::Accept {
                                    mask: m_used,
                                    plan: out_plan,
                                    schedule: Some(sched),
                                };
                            }
                            RelocScheduleVerdict::Unknown => {
                                saw_undecided = true;
                                reloc_memo.seen_states.clear();
                                reloc_memo.nodes_visited = 0;
                            }
                            RelocScheduleVerdict::Impossible => {
                                reloc_memo.seen_states.clear();
                                reloc_memo.nodes_visited = 0;
                            }
                        }
                    }
                    // `plan_r` existed on `root_relaxed` but its touched mask was not schedulable
                    // on `&ctx.base`; fall through to the mask loop so another mask can still Accept.
                } else if (ctx.info.clearable_masks & (1u16 << relaxed_mask)) != 0 {
                    // Even with ALL relevant terrains cleared (and `+norm_gain` mana when
                    // `Normalize` is held), static 0-disp is UNSAT and `decide_disp_tier3_only`
                    // found no displacement witness -> return `Undecided` immediately (`<= 1`
                    // relaxed probe, never looping 15 nonzero masks!).
                    #[cfg(test)]
                    TL_SZD_EARLY_UNDECIDED_HITS.with(|c| c.set(c.get() + 1));
                    if let Some(key) = complete_memo_key {
                        let mut memo_map = ctx.failed_cleared_complete.borrow_mut();
                        if memo_map.len() < MAX_FAILED_CLEARED_COMPLETE {
                            memo_map.insert(key, true);
                        }
                    }
                    return TerrainCombatVerdict::Undecided(Reason::NoPlan(
                        "static zero-disp refuted on relaxed terrain",
                    ));
                }
            }
            RelaxedProbe::Witness(plan) => {
                let m_used =
                    extract_minimal_blocking_mask(&ctx.base, relaxed_mask, 0, &plan.actions);
                if m_used != 0 && (ctx.info.clearable_masks & (1u16 << m_used)) != 0 {
                    match has_valid_reloc_schedule_in(
                        &ctx.base,
                        &plan.spec,
                        Some(&plan.actions),
                        m_used,
                        Some(q),
                        Some(&ctx.info),
                        &mut reloc_memo,
                        &mut reloc_scratch,
                        &mut failed_leaves,
                        budget,
                    ) {
                        RelocScheduleVerdict::Found(sched) => {
                            let mut out_plan = Box::new(plan);
                            out_plan.spec = sched.witness;
                            out_plan.actions = sched.actions.clone();
                            out_plan.won = is_win_or_board_reset(&ctx.base, &sched.end_state);
                            out_plan.end = sched.end_state.clone();
                            return TerrainCombatVerdict::Accept {
                                mask: m_used,
                                plan: out_plan,
                                schedule: Some(sched),
                            };
                        }
                        RelocScheduleVerdict::Unknown => {
                            saw_undecided = true;
                            reloc_memo.seen_states.clear();
                            reloc_memo.nodes_visited = 0;
                        }
                        RelocScheduleVerdict::Impossible => {
                            tried_hint_reloc_mask = m_used;
                            let mc_used = m_used & combat_rel;
                            let root_m = ctx.root_for_mask(mc_used);
                            if base_incomplete_reloc
                                || root_m.has_combat_spells
                                || root_m.has_disp_spells
                                || (enemy_necro_not_stay
                                    && win_only_plan_incomplete_reloc(
                                        ctx, &root0, q, mc_used, &plan.spec, budget,
                                    ))
                            {
                                saw_undecided = true;
                            }
                            reloc_memo.seen_states.clear();
                            reloc_memo.nodes_visited = 0;
                        }
                    }
                }
                cached_relaxed_min_combat_mask = m_used & combat_rel;
                cached_relaxed_witness = Some(plan);
            }
            RelaxedProbe::NotRefuted => {}
        }
    }

    let mut combat_cache: [Option<CombatMaskCache>; 16] = Default::default();
    let mut rejected_combat: u16 = 0;
    let mut last_reloc_mc: Option<u8> = None;

    for &m in rel_masks {
        let mc = m & combat_rel;
        // Monotonic downward-reject pruning: if any superset `r_mc ⊇ mc` was proven `Reject`,
        // `mc` (and therefore `m`) is guaranteed `Reject`.
        if rejected_combat != 0 {
            let mut sub_rejected = false;
            let mut rem_r = rejected_combat;
            while rem_r != 0 {
                let r_mc = rem_r.trailing_zeros() as u8;
                rem_r &= rem_r - 1;
                if (mc & r_mc) == mc {
                    sub_rejected = true;
                    break;
                }
            }
            if sub_rejected {
                continue;
            }
        }
        let reused_relaxed_for_mc = combat_cache[mc as usize].is_none()
            && cached_relaxed_witness.is_some()
            && (mc == (relaxed_mask & combat_rel)
                || (used_hint
                    && cached_relaxed_min_combat_mask != 0
                    && (mc & cached_relaxed_min_combat_mask) == cached_relaxed_min_combat_mask));
        if reused_relaxed_for_mc {
            if let Some(ref rplan) = cached_relaxed_witness {
                combat_cache[mc as usize] = Some(CombatMaskCache::Accept(rplan.clone()));
            }
        }
        if combat_cache[mc as usize].is_none() {
            let verdict = static_decide_on_mask(ctx, mc, q, budget);
            combat_cache[mc as usize] = Some(match verdict {
                Verdict::Accept(plan) => CombatMaskCache::Accept(*plan),
                Verdict::Reject(r) => {
                    rejected_combat |= 1u16 << mc;
                    CombatMaskCache::Reject(r)
                }
                Verdict::Undecided(r) => CombatMaskCache::Undecided(r),
            });
        }
        if m == tried_hint_reloc_mask && reused_relaxed_for_mc {
            let root_m = ctx.root_for_mask(mc);
            if !saw_undecided
                && (base_incomplete_reloc
                    || root_m.has_combat_spells
                    || root_m.has_disp_spells
                    || (enemy_necro_not_stay
                        && cached_relaxed_witness.as_ref().is_some_and(|rplan| {
                            win_only_plan_incomplete_reloc(ctx, &root0, q, mc, &rplan.spec, budget)
                        })))
            {
                saw_undecided = true;
            }
            last_reason = Reason::NoPlan("no valid terrain relocation schedule");
            if budget.hit {
                break;
            }
            continue;
        }
        match combat_cache[mc as usize].as_ref().unwrap() {
            CombatMaskCache::Accept(plan) => {
                // Only share `reloc_memo.seen_states` across masks that use the exact same
                // `combat_cache[mc]` `Plan` (same `plan.actions` for leaf replay & avoid_bb).
                if last_reloc_mc != Some(mc) {
                    reloc_memo.seen_states.clear();
                    last_reloc_mc = Some(mc);
                }
                // CRITICAL `#1621 M2` / Opus `A3`: verify causal clearing/relocation schedule
                // BEFORE returning `Accept`!
                match has_valid_reloc_schedule_in(
                    &ctx.base,
                    &plan.spec,
                    Some(&plan.actions),
                    m,
                    Some(q),
                    Some(&ctx.info),
                    &mut reloc_memo,
                    &mut reloc_scratch,
                    &mut failed_leaves,
                    budget,
                ) {
                    RelocScheduleVerdict::Found(sched) => {
                        let out_plan = Box::new(Plan {
                            actions: sched.actions.clone(),
                            spec: sched.witness,
                            won: is_win_or_board_reset(&ctx.base, &sched.end_state),
                            end: sched.end_state.clone(),
                        });
                        return TerrainCombatVerdict::Accept {
                            mask: m,
                            plan: out_plan,
                            schedule: Some(sched),
                        };
                    }
                    RelocScheduleVerdict::Unknown => {
                        saw_undecided = true;
                        last_reason = Reason::NoPlan("terrain cold SAT budget exhausted");
                        reloc_memo.seen_states.clear();
                        reloc_memo.nodes_visited = 0;
                        if budget.hit {
                            break;
                        }
                    }
                    RelocScheduleVerdict::Impossible => {
                        // Static `clear_mask` succeeded, but no valid causal relocation schedule
                        // exists for this particular completion `plan.spec`; whenever another
                        // legal completion / relocation path may exist (`base_incomplete_reloc`,
                        // `win_only_plan_incomplete_reloc`, or combat/disp spells), mark undecided
                        // rather than hard-rejecting.
                        let root_m = ctx.root_for_mask(mc);
                        if !saw_undecided
                            && (base_incomplete_reloc
                                || root_m.has_combat_spells
                                || root_m.has_disp_spells
                                || (enemy_necro_not_stay
                                    && win_only_plan_incomplete_reloc(
                                        ctx, &root0, q, mc, &plan.spec, budget,
                                    )))
                        {
                            saw_undecided = true;
                        }
                        reloc_memo.nodes_visited = 0;
                        last_reason = Reason::NoPlan("no valid terrain relocation schedule");
                        if budget.hit {
                            break;
                        }
                    }
                }
            }
            CombatMaskCache::Reject(r) => {
                last_reason = r.clone();
            }
            CombatMaskCache::Undecided(r) => {
                saw_undecided = true;
                last_reason = r.clone();
            }
        }
    }

    if let Some(key) = complete_memo_key {
        if !had_undecided && !budget.hit {
            let mut memo_map = ctx.failed_cleared_complete.borrow_mut();
            if memo_map.len() < MAX_FAILED_CLEARED_COMPLETE {
                memo_map.insert(key, saw_undecided);
            }
        }
    }
    if saw_undecided || budget.hit {
        TerrainCombatVerdict::Undecided(last_reason)
    } else {
        TerrainCombatVerdict::Reject(last_reason)
    }
}

/// Infer `disp_tier2_may_help(root, q)` directly from `decide_without_disp_tier3`'s raw verdict
/// when possible so `static_decide_on_mask` avoids redundant `disp_tier2_may_help` calls.
#[inline]
fn infer_disp_may_help(root: &Root, defer_disp: bool, raw_verdict: &Verdict) -> Option<bool> {
    if !root.has_disp_spells {
        return Some(false);
    }
    if defer_disp {
        match raw_verdict {
            Verdict::Undecided(Reason::NoPlan("disp_tier3_escalate")) => Some(true),
            Verdict::Undecided(Reason::NoPlan("disp_static_undecided" | "spell_w456_escalate")) => {
                Some(false)
            }
            _ => None,
        }
    } else {
        None
    }
}

/// Static terrain/blockade-aware decision for a single mask `m` (`clear_mask_state(&ctx.base, m)`).
/// Guarantees 100% soundness (`verify_actions_legal`) even when `legal.rs::Root::new` does not yet
/// encode terrain/blockade reachability, and runs zero extra work when `!s_m.has_any_terrain_or_blockade()`.
fn static_decide_on_mask(
    ctx: &TerrainClearCtx,
    mask: u8,
    q: &Query,
    budget: &mut ColdSatBudget,
) -> Verdict {
    let root = ctx.root_for_mask(mask);
    let s_m = &root.base;
    let midturn_unencoded = has_unencoded_midturn_state(s_m);
    let legal_reject_unencoded = midturn_unencoded || has_enemy_damage(s_m);
    if !s_m.has_any_terrain_or_blockade() {
        let defer_disp = !terrain_legacy_disp_order()
            && mask != 0
            && root.has_disp_spells
            && direct_spell_dp_enabled();
        let raw_v = if defer_disp {
            decide_without_disp_tier3(&root, q)
        } else {
            decide(&root, q)
        };
        let mut disp_may_help_cache = infer_disp_may_help(&root, defer_disp, &raw_v);
        let v = match raw_v {
            Verdict::Reject(r) if legal_reject_unencoded => Verdict::Undecided(r),
            other => other,
        };
        if mask == 0 || !matches!(v, Verdict::Undecided(_)) {
            return v;
        }
        let Verdict::Undecided(r) = v else {
            unreachable!();
        };
        let has_open = query_has_open(q);
        let mut get_disp_may_help = || -> bool {
            *disp_may_help_cache
                .get_or_insert_with(|| root.has_disp_spells && disp_tier2_may_help(&root, q))
        };
        return match try_build_static_terrain_plan(ctx, &root, q, budget) {
            StaticTerrainPlanResult::Found(alt_plan) => Verdict::Accept(Box::new(alt_plan)),
            StaticTerrainPlanResult::RefutedExact => {
                Verdict::Reject(Reason::NoPlan("refuted by direct spell DP"))
            }
            StaticTerrainPlanResult::Unknown => {
                if defer_disp && get_disp_may_help() {
                    if let Some(plan) = decide_disp_tier3_after_tier2(&root, q, false) {
                        return Verdict::Accept(Box::new(plan));
                    }
                }
                Verdict::Undecided(r)
            }
            StaticTerrainPlanResult::RefutedStaticZeroDisp => {
                let disp_may_help = get_disp_may_help();
                if defer_disp && disp_may_help {
                    if let Some(plan) = decide_disp_tier3_after_tier2(&root, q, true) {
                        return Verdict::Accept(Box::new(plan));
                    }
                }
                if !has_open && !disp_may_help && !midturn_unencoded {
                    Verdict::Reject(Reason::NoPlan("blocked by terrain or blockade"))
                } else {
                    Verdict::Undecided(r)
                }
            }
            StaticTerrainPlanResult::GreedyFailed => {
                let disp_may_help = get_disp_may_help();
                if defer_disp && disp_may_help {
                    if let Some(plan) = decide_disp_tier3_after_tier2(&root, q, false) {
                        return Verdict::Accept(Box::new(plan));
                    }
                }
                if !has_open && !disp_may_help && !midturn_unencoded {
                    Verdict::Reject(Reason::NoPlan("blocked by terrain or blockade"))
                } else {
                    Verdict::Undecided(r)
                }
            }
        };
    }

    // Fast exact static terrain/blockade necessary filter before calling `legal::decide`.
    if !midturn_unencoded {
        if let Some(reason) = static_terrain_necessary_reject(&root, q) {
            return Verdict::Reject(reason);
        }
    }

    let has_open = query_has_open(q);
    let defer_disp =
        !terrain_legacy_disp_order() && root.has_disp_spells && direct_spell_dp_enabled();
    let raw_v = if defer_disp {
        decide_without_disp_tier3(&root, q)
    } else {
        decide(&root, q)
    };
    let mut disp_may_help_cache = infer_disp_may_help(&root, defer_disp, &raw_v);
    let mut get_disp_may_help = || -> bool {
        *disp_may_help_cache
            .get_or_insert_with(|| root.has_disp_spells && disp_tier2_may_help(&root, q))
    };
    let base_verdict = match raw_v {
        Verdict::Reject(r) if legal_reject_unencoded => Verdict::Undecided(r),
        other => other,
    };
    match base_verdict {
        Verdict::Accept(plan) => {
            if verify_actions_legal(s_m, &plan.actions) {
                Verdict::Accept(plan)
            } else {
                match try_build_static_terrain_plan(ctx, &root, q, budget) {
                    StaticTerrainPlanResult::Found(alt_plan) => Verdict::Accept(Box::new(alt_plan)),
                    StaticTerrainPlanResult::RefutedExact => {
                        Verdict::Reject(Reason::NoPlan("refuted by direct spell DP"))
                    }
                    StaticTerrainPlanResult::Unknown => {
                        if defer_disp && get_disp_may_help() {
                            if let Some(dplan) = decide_disp_tier3_after_tier2(&root, q, false) {
                                if verify_actions_legal(s_m, &dplan.actions) {
                                    return Verdict::Accept(Box::new(dplan));
                                }
                            }
                        }
                        Verdict::Undecided(Reason::NoPlan("terrain cold SAT budget exhausted"))
                    }
                    StaticTerrainPlanResult::RefutedStaticZeroDisp => {
                        let disp_may_help = get_disp_may_help();
                        if defer_disp && disp_may_help {
                            if let Some(dplan) = decide_disp_tier3_after_tier2(&root, q, true) {
                                if verify_actions_legal(s_m, &dplan.actions) {
                                    return Verdict::Accept(Box::new(dplan));
                                }
                            }
                        }
                        if has_open || disp_may_help || midturn_unencoded {
                            Verdict::Undecided(Reason::NoPlan("blocked by terrain or blockade"))
                        } else {
                            Verdict::Reject(Reason::NoPlan("blocked by terrain or blockade"))
                        }
                    }
                    StaticTerrainPlanResult::GreedyFailed => {
                        let disp_may_help = get_disp_may_help();
                        if defer_disp && disp_may_help {
                            if let Some(dplan) = decide_disp_tier3_after_tier2(&root, q, false) {
                                if verify_actions_legal(s_m, &dplan.actions) {
                                    return Verdict::Accept(Box::new(dplan));
                                }
                            }
                        }
                        if has_open || disp_may_help || midturn_unencoded {
                            Verdict::Undecided(Reason::NoPlan("blocked by terrain or blockade"))
                        } else {
                            Verdict::Reject(Reason::NoPlan("blocked by terrain or blockade"))
                        }
                    }
                }
            }
        }
        Verdict::Reject(r) => Verdict::Reject(r),
        Verdict::Undecided(r) => match try_build_static_terrain_plan(ctx, &root, q, budget) {
            StaticTerrainPlanResult::Found(alt_plan) => Verdict::Accept(Box::new(alt_plan)),
            StaticTerrainPlanResult::RefutedExact => {
                Verdict::Reject(Reason::NoPlan("refuted by direct spell DP"))
            }
            StaticTerrainPlanResult::Unknown => {
                if defer_disp && get_disp_may_help() {
                    if let Some(dplan) = decide_disp_tier3_after_tier2(&root, q, false) {
                        if verify_actions_legal(s_m, &dplan.actions) {
                            return Verdict::Accept(Box::new(dplan));
                        }
                    }
                }
                Verdict::Undecided(r)
            }
            StaticTerrainPlanResult::RefutedStaticZeroDisp => {
                let disp_may_help = get_disp_may_help();
                if defer_disp && disp_may_help {
                    if let Some(dplan) = decide_disp_tier3_after_tier2(&root, q, true) {
                        if verify_actions_legal(s_m, &dplan.actions) {
                            return Verdict::Accept(Box::new(dplan));
                        }
                    }
                }
                if !has_open && !disp_may_help && !midturn_unencoded {
                    Verdict::Reject(Reason::NoPlan("blocked by terrain or blockade"))
                } else {
                    Verdict::Undecided(r)
                }
            }
            StaticTerrainPlanResult::GreedyFailed => {
                let disp_may_help = get_disp_may_help();
                if defer_disp && disp_may_help {
                    if let Some(dplan) = decide_disp_tier3_after_tier2(&root, q, false) {
                        if verify_actions_legal(s_m, &dplan.actions) {
                            return Verdict::Accept(Box::new(dplan));
                        }
                    }
                }
                if !has_open && !disp_may_help && !midturn_unencoded {
                    Verdict::Reject(Reason::NoPlan("blocked by terrain or blockade"))
                } else {
                    Verdict::Undecided(r)
                }
            }
        },
    }
}

/// Exact O(F + E) necessary check on static `s_m` respecting `all_blockades()`, all 4 terrains,
/// post-fates `Sticky` un-pinning (`#1620 M3.3`), `SoulCatcher`, and Full-46 combat/disp spells
/// via [`spell_hall_feasible_query`] (`clearable_masks = 1`).
fn static_terrain_necessary_reject(root: &Root, q: &Query) -> Option<Reason> {
    spell_hall_feasible_query(root, q, 1)
}

/// Terrain/blockade-aware witness builder for static `root.base` when `legal::decide` returns
/// `Undecided` (e.g. a ground unit detouring around a `Flood` hex before `legal.rs::Root::new`
/// includes terrain obstacles, or combat-spell assistance).
///
/// - **Partial queries (`has_open`)**: routes through pure-Rust `direct_spell_dp::try_solve_direct`
///   FIRST (`0` C++ `TurnSat` builds), tries only the zero-SAT fast realizer on `EscalateToSat`,
///   and returns `Unknown` (`Verdict::Undecided`) without constructing throwaway per-mask C++
///   `TurnSat` solvers (`MAX_TERRAIN_COLD_SAT_BUILDS = 0`).
/// - **Complete queries (`!has_open`)** (Wave 10 Fix 2A+2B): tries zero-SAT
///   `attack_part_combat_only_fast` FIRST, then runs ONE `spell_combat_complete_with_disp` call
///   (`direct_spell_dp` AT MOST ONCE per mask `s_m`, `0` C++ `TurnSat` builds on BOTH
///   `RefutedFull` AND `RefutedStaticZeroDisp`, and AT MOST ONE cached `TurnSat` on `EscalateToSat`
///   — `pure_sat_complete` if `!has_combat_spells`, `spell_sat_complete` otherwise — NEVER building
///   both!). `(Refuted, true)` maps to `RefutedExact`; `(Refuted, false)` maps to `GreedyFailed`
///   so the `!has_open && !disp_may_help && !midturn_unencoded` gate is preserved (`#404`).
fn try_build_static_terrain_plan(
    ctx: &TerrainClearCtx,
    root: &Root,
    q: &Query,
    budget: &mut ColdSatBudget,
) -> StaticTerrainPlanResult {
    let _terrain_guard = TerrainSolveGuard::enter();
    let Some(q_fixes) = query_to_fixes(root, q) else {
        return StaticTerrainPlanResult::RefutedExact;
    };
    let has_open = query_has_open(q);

    // 1. On partial queries (`has_open`), run pure-Rust `direct_spell_dp::try_solve_direct` FIRST
    //    (`0` C++ `TurnSat` builds, never escalating into CaDiCaL under `cap == 0`).
    //    Complete queries (`!has_open`) skip this redundant DP pass and run `attack_part_combat_only_fast`
    //    followed by a single `spell_combat_complete_with_disp` call below.
    if has_open {
        match try_direct_on_query(root, q, &q_fixes) {
            DirectQueryOutcome::Witness(plan) => return StaticTerrainPlanResult::Found(plan),
            DirectQueryOutcome::RefutedFull => return StaticTerrainPlanResult::RefutedExact,
            DirectQueryOutcome::RefutedStaticZeroDisp => {
                return StaticTerrainPlanResult::RefutedStaticZeroDisp;
            }
            DirectQueryOutcome::Escalate => {}
        }
    }

    let s = &root.base;
    let me = s.side;
    let midturn_unencoded = has_unencoded_midturn_state(s);
    let mut stay_enemies: Bb = 0;
    let mut spec = TurnSpec::empty();
    let mut claimed: Bb = 0;

    for (ei, e) in root.enemies.iter().enumerate() {
        match q.fate[ei] {
            Fate::Stay => stay_enemies |= bit(e.cell),
            Fate::Kill => spec.targets[e.cell as usize] = TARGET_KILL,
            Fate::Unsummon => spec.targets[e.cell as usize] = TARGET_UNSUMMON,
            Fate::Open => {}
        }
    }

    for (fi, f) in root.friends.iter().enumerate() {
        match q.dest[fi] {
            DestCommit::At(c) => {
                let Some(k) = offset_index(f.cell, c) else {
                    return StaticTerrainPlanResult::RefutedExact;
                };
                spec.moves[f.cell as usize] = k;
                claimed |= bit(c);
            }
            DestCommit::Exiled => {
                if s.stats_for(me, f.unit).necromancer {
                    return StaticTerrainPlanResult::RefutedExact;
                }
                spec.moves[f.cell as usize] = MOVE_EXILE;
            }
            DestCommit::Open => {
                claimed |= bit(f.cell);
            }
        }
    }

    // Greedily route uncommitted (`Open`) friends into attack range of committed targets if needed.
    if has_open {
        for (ei, e) in root.enemies.iter().enumerate() {
            if !matches!(q.fate[ei], Fate::Kill | Fate::Unsummon) {
                continue;
            }
            let est = s.effective_stats_at(e.cell);
            for (fi, f) in root.friends.iter().enumerate() {
                if q.dest[fi] != DestCommit::Open {
                    continue;
                }
                if spec.moves[f.cell as usize] != NO_MOVE {
                    continue;
                }
                let fst = s.post_fates_move_stats_at(f.cell, stay_enemies);
                if fst.lumbering || !s.can_move_piece(f.cell) {
                    continue;
                }
                let useful = match q.fate[ei] {
                    Fate::Kill => matches!(fst.attack, Attack::Damage(d) if d > 0)
                        || (est.persistent && matches!(fst.attack, Attack::Unsummon(k) if k > 0)),
                    Fate::Unsummon => !est.persistent && matches!(fst.attack, Attack::Unsummon(_)),
                    _ => false,
                };
                if !useful || dist(f.cell, e.cell) <= u32::from(fst.range) {
                    continue;
                }
                let pass = s.passable_bb_for_stats(&fst, stay_enemies);
                let ring = reachable(bit(e.cell), fst.range, FULL) & !bit(e.cell);
                let cands =
                    reachable(bit(f.cell), fst.speed, pass) & ring & !claimed & !stay_enemies;
                if let Some(dst) = cells(cands).next() {
                    if let Some(k) = offset_index(f.cell, dst) {
                        spec.moves[f.cell as usize] = k;
                        claimed = (claimed & !bit(f.cell)) | bit(dst);
                    }
                }
            }
        }
    }

    if !midturn_unencoded && quick_hall_reject_spec(s, &spec) {
        return StaticTerrainPlanResult::GreedyFailed;
    }
    let mut memo_key_opt: Option<StaticSpecKey> = None;
    {
        let cache = ctx.failed_static_specs.borrow();
        if !cache.is_empty() {
            let key = StaticSpecKey {
                terrains: stripped_terrains_of(s),
                moves: spec.moves,
                targets: spec.targets,
            };
            if cache.contains(&key) {
                return StaticTerrainPlanResult::GreedyFailed;
            }
            memo_key_opt = Some(key);
        }
    }

    // 2. Zero-DP, zero-SAT fast pure-unit canonical realizer.
    if let Ok((end, actions)) = attack_part_combat_only_fast(s, &spec) {
        if let Some(plan) = verify_static_plan_actions(root, q, spec, end, actions) {
            return StaticTerrainPlanResult::Found(plan);
        }
    }

    // 3. Cold-SAT gate: partial queries (`cap == 0`) return `Unknown` immediately with 0 SAT builds.
    if !budget.allow_sat_for(s) {
        return StaticTerrainPlanResult::Unknown;
    }

    let enemy_necro_kill = query_has_enemy_necro_kill(root, q);
    let mut memo_fail = || {
        let mut cache = ctx.failed_static_specs.borrow_mut();
        if cache.len() < 2048 {
            let key = memo_key_opt.take().unwrap_or_else(|| StaticSpecKey {
                terrains: stripped_terrains_of(s),
                moves: spec.moves,
                targets: spec.targets,
            });
            cache.insert(key);
        }
    };

    // 4. Single-entry `spell_combat_complete_with_disp` (Wave 10 Fix 2A+2B):
    //    runs `direct_spell_dp` ONCE, skips C++ `TurnSat` on `RefutedFull` AND
    //    `RefutedStaticZeroDisp`, and builds AT MOST ONE cached `TurnSat` on `EscalateToSat`.
    if !enemy_necro_kill {
        let builds_before = sat_solver_builds();
        let outcome = if has_open {
            complete_combat_single_sat_spec(root, q, &spec)
        } else {
            complete_combat_single_sat_query(root, q, &q_fixes)
        };
        budget.record_since(builds_before);
        match outcome {
            CompleteSingleSatOutcome::Witness(plan) => {
                return StaticTerrainPlanResult::Found(plan);
            }
            CompleteSingleSatOutcome::RefutedFull => {
                memo_fail();
                return if has_open {
                    StaticTerrainPlanResult::GreedyFailed
                } else {
                    StaticTerrainPlanResult::RefutedExact
                };
            }
            CompleteSingleSatOutcome::RefutedStaticZeroDisp => {
                memo_fail();
                return if has_open {
                    StaticTerrainPlanResult::GreedyFailed
                } else {
                    StaticTerrainPlanResult::RefutedStaticZeroDisp
                };
            }
            CompleteSingleSatOutcome::Unresolved => {}
        }
    }

    // 5. Rare non-SAT fallback ONLY for enemy Necromancer kills, unencoded mid-turn state, or
    //    `SatResult::Unknown` (never double-builds `pure_sat` + `spell_sat`).
    let builds_before = sat_solver_builds();
    let res = attack_part_combat_only_no_spell_sat(s, &spec);
    budget.record_since(builds_before);
    match res {
        Ok((end, actions)) => {
            if let Some(plan) = verify_static_plan_actions(root, q, spec, end, actions) {
                StaticTerrainPlanResult::Found(plan)
            } else {
                memo_fail();
                StaticTerrainPlanResult::GreedyFailed
            }
        }
        Err(_) => {
            memo_fail();
            StaticTerrainPlanResult::GreedyFailed
        }
    }
}

/// Realize `EndDurations` in exact `#1621 M3` unified topological order on `s` (canonical or side-1):
/// 1. Hoisted `ManaWell` (if `spec.use_mana_well != 0` and not already active),
/// 2. `EndDurations Normalize` casts (`+1M` Cantrip, vacates `h_old`),
/// 3. `(EndTerrainPlace ∪ Blockade)` in unified topological order (`end_terrain_topo_sort`),
/// 4. All Cat 4a/4b/4c unit durations (`durs_in_realization_order` excl. `Blockade`, incl. `WingClip`!)
///    AFTER terrain clears/relocations,
/// 5. Voluntary non-cantrip `discards`,
/// 6. `PickSpell` (1-of-2 offer).
pub fn apply_end_durations_and_settlement(
    s: &mut MinionsState,
    spec: &SpellTurnSpec,
    mut out: Option<&mut SpellTurnSpec>,
    mut actions: Option<&mut Vec<MinionsMove>>,
) -> Result<(), &'static str> {
    if !s.spells_enabled {
        return Ok(());
    }
    // Step 0 (Wave 43): canonical Move-#0 `PickSpell` if start-of-turn offer is still pending.
    if let Some(pool) = s.spells.as_deref().and_then(|sp| sp.cold.offered) {
        let idx = if pool.all_same() {
            0u8
        } else if spec.pick_offer >= 1 && (spec.pick_offer as usize) <= pool.len() {
            pool.canon_idx(spec.pick_offer - 1)
        } else {
            0u8
        };
        let mv = MinionsMove::PickSpell { idx };
        if Minions::is_legal(s, &mv) {
            s.apply_in_place(&mv);
            if let Some(ref mut acts) = actions {
                acts.push(mv);
            }
            if let Some(ref mut o) = out {
                o.pick_offer = idx + 1;
            }
        }
    }
    if spec.use_mana_well != 0 && !s.side_has_inf_mana(s.side) {
        let mv = MinionsMove::CastSpell {
            spell: SpellId::ManaWell,
            target: NO_CELL,
        };
        if Minions::is_legal(s, &mv) {
            s.apply_in_place(&mv);
            if let Some(ref mut a) = actions {
                a.push(mv);
            }
            if let Some(ref mut o) = out {
                o.use_mana_well = 1;
            }
        }
    }

    let strict = out.is_none();
    let unit_durs = match plan_end_durations_order(s, spec) {
        Some((end_norms, topo_steps, unit_durs)) => {
            // Step 2: `EndDurations Normalize` (`+1M` Cantrip, vacates `h_old`).
            for op in end_norms {
                let mv = match terrain_op_to_move(op) {
                    Ok(m) => m,
                    Err(e) if strict => return Err(e),
                    Err(_) => continue,
                };
                if Minions::is_legal(s, &mv) {
                    s.apply_in_place(&mv);
                    if let Some(ref mut a) = actions {
                        a.push(mv);
                    }
                    if let Some(ref mut o) = out {
                        let _ = o.push_end_terrain_op(op);
                    }
                }
            }

            // Step 3: `(EndTerrainPlace ∪ Blockade)` in unified topological order!
            for step in topo_steps {
                match step {
                    EndTerrainStep::Blockade(h) => {
                        let mv = MinionsMove::CastSpell {
                            spell: SpellId::Blockade,
                            target: h,
                        };
                        if Minions::is_legal(s, &mv) {
                            s.apply_in_place(&mv);
                            if let Some(ref mut a) = actions {
                                a.push(mv);
                            }
                            if let Some(ref mut o) = out {
                                let _ = o.push_dur(DurCast::new(SpellId::Blockade, h));
                            }
                        }
                    }
                    EndTerrainStep::Place(op) => {
                        let mv = match terrain_op_to_move(op) {
                            Ok(m) => m,
                            Err(e) if strict => return Err(e),
                            Err(_) => continue,
                        };
                        if Minions::is_legal(s, &mv) {
                            s.apply_in_place(&mv);
                            if let Some(ref mut a) = actions {
                                a.push(mv);
                            }
                            if let Some(ref mut o) = out {
                                let _ = o.push_end_terrain_op(op);
                            }
                        }
                    }
                }
            }
            unit_durs
        }
        None if strict => return Err("cyclic or invalid end_terrain_ops"),
        None => {
            // Best-effort (`realize_spells` / `turn::realize`): never skip Steps 4–6 (`unit_durs`,
            // `discards`, `PickSpell`) when a noisy/duplicate `end_terrain_ops` fails topo sort (`X3`).
            for &op in spec.end_terrain_ops_slice() {
                if op.op != TERRAIN_OP_NORMALIZE {
                    continue;
                }
                if let Ok(mv) = terrain_op_to_move(op) {
                    if Minions::is_legal(s, &mv) {
                        s.apply_in_place(&mv);
                        if let Some(ref mut a) = actions {
                            a.push(mv);
                        }
                        if let Some(ref mut o) = out {
                            let _ = o.push_end_terrain_op(op);
                        }
                    }
                }
            }
            for dc in spec.durs_in_realization_order() {
                if dc.spell_id() != Some(SpellId::Blockade) {
                    continue;
                }
                let mv = MinionsMove::CastSpell {
                    spell: SpellId::Blockade,
                    target: dc.target,
                };
                if Minions::is_legal(s, &mv) {
                    s.apply_in_place(&mv);
                    if let Some(ref mut a) = actions {
                        a.push(mv);
                    }
                    if let Some(ref mut o) = out {
                        let _ = o.push_dur(dc);
                    }
                }
            }
            for &op in spec.end_terrain_ops_slice() {
                if op.op == TERRAIN_OP_NORMALIZE {
                    continue;
                }
                if let Ok(mv) = terrain_op_to_move(op) {
                    if Minions::is_legal(s, &mv) {
                        s.apply_in_place(&mv);
                        if let Some(ref mut a) = actions {
                            a.push(mv);
                        }
                        if let Some(ref mut o) = out {
                            let _ = o.push_end_terrain_op(op);
                        }
                    }
                }
            }
            spec.durs_in_realization_order()
                .into_iter()
                .filter(|dc| dc.spell_id() != Some(SpellId::Blockade))
                .collect()
        }
    };

    // Step 4: All Cat 4a/4b/4c unit durations (including `WingClip`!) AFTER terrain clears/relocations!
    for dc in unit_durs {
        let Some(spell) = dc.spell_id() else {
            continue;
        };
        let mv = MinionsMove::CastSpell {
            spell,
            target: dc.target,
        };
        if Minions::is_legal(s, &mv) {
            s.apply_in_place(&mv);
            if let Some(ref mut a) = actions {
                a.push(mv);
            }
            if let Some(ref mut o) = out {
                let _ = o.push_dur(dc);
            }
        }
    }

    // Step 5: Voluntary non-cantrip discards.
    for &d_id in spec.discards_slice() {
        let Some(spell) = SpellId::from_u8(d_id) else {
            continue;
        };
        let mv = MinionsMove::DiscardSpell { spell };
        if Minions::is_legal(s, &mv) {
            s.apply_in_place(&mv);
            if let Some(ref mut a) = actions {
                a.push(mv);
            }
            if let Some(ref mut o) = out {
                let _ = o.push_discard(spell);
            }
        }
    }

    if spec.settle_random != 0 {
        if let Some(ref mut o) = out {
            o.settle_random = 1;
        }
    }

    if let Some(o) = out {
        o.canonicalize();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashSet;
    use std::time::Instant;

    use playground_core::Game;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::{
        apply_end_durations_and_settlement, can_ever_do_first_native_reloc, clear_mask_state,
        combat_decide_with_terrain, combat_decide_with_terrain_cleared_only, end_terrain_topo_sort,
        has_valid_reloc_schedule, has_valid_reloc_schedule_tri, max_disp_radius_for_state,
        plan_end_durations_order, realize_combat_with_cspell, relevant_combat_terrain_mask,
        select_terrain_sources_on_state, solve_post_terrain_combat, static_decide_on_mask,
        static_terrain_necessary_reject, stripped_terrains_for_spec, terrain_blocks_wit_combat,
        verify_actions_legal, win_only_plan_incomplete_reloc, ColdSatBudget, EndTerrainStep,
        PostTerrainCombatResult,
        RelocScheduleVerdict, TerrainClearCtx, TerrainClearInfo, TerrainCombatVerdict,
        TerrainSolveGuard, MAX_TERRAIN_COLD_SAT_BUILDS, TERRAIN_FORCE_LEGACY_DISP_ORDER,
        TERRAIN_FORCE_LEGACY_RELAXED_SKIP, TEST_COLD_SAT_CAP, TL_SZD_EARLY_UNDECIDED_HITS,
    };
    use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};
    use crate::direct_spell_dp::{
        disp_zone_decline_stats, spell_combat_complete_with_disp, tl_direct_spell_dp_inner_calls,
        try_solve_direct, DirectResult,
    };
    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, EXHAUSTED, PHASE_ATTACK, PHASE_SPAWN,
    };
    use crate::legal::{DestCommit, Fate, Query, Root, Verdict};
    use crate::map::{dist, idx, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::pcb::{pcb_enumerate_pareto, PcbCtx};
    use crate::sat::{
        clear_sat_lru_caches, has_cached_pure_sat, has_cached_spell_sat,
        main_pure_sat_cache_contains, main_spell_sat_cache_contains, pure_sat_complete,
        sat_lru_lens, sat_solver_builds, spell_sat_complete, Fix, SatResult,
        TERRAIN_PURE_SAT_LRU_CAP, TERRAIN_SPELL_SAT_LRU_CAP,
    };
    use crate::spells::{
        DurCast, OfferPool, SpellId, SpellState, TerrainOp, FULL_46_SPELL_MASK, TERRAIN_OP_NATIVE,
        TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, WAVE3_SPELL_MASK,
    };
    use crate::steps::{attack_part, exact_sat_fallback_count, finish_moves_fail_count};
    use crate::turn::{
        offset_index, realize, realize_pcb_turn, TurnSpec, MOVE_EXILE, NO_MOVE, TARGET_KILL,
        TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{
        TerrainKind, Unit, UnitDef, UnitTable, NECRO_TERRAIN, NUM_BUYABLE, NUM_TERRAINS,
    };

    /// Build a clean canonical (`side = 0`, `PHASE_ATTACK`, `!spawn_locked`) Wave-3/Full-46 board.
    fn make_w3_state(
        active_mask: u64,
        hand: &[(SpellId, u8)],
        mana: i8,
        money: u16,
    ) -> MinionsState {
        let mut s = MinionsState::with_bid(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.water = 0;
        s.graveyards = 0;
        s.cells.fill(0);
        s.pstate.fill(0);
        s.money = [money, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.spells_enabled = true;
        let mut sp = SpellState::new(active_mask, false, 0x5EED);
        sp.mana = mana;
        {
            let c = sp.cold_mut();
            c.hands = [[0; 46]; 2];
            for &(id, cnt) in hand {
                c.hands[0][id.index()] = cnt;
            }
            c.offered = None;
        }
        s.spells = Some(Box::new(sp));
        s
    }

    fn place(s: &mut MinionsState, side: u8, u: Unit, cell: u8) {
        s.cells[cell as usize] = encode_cell(side, u);
        s.pstate[cell as usize] = 0;
    }

    fn set_terrain(s: &mut MinionsState, kind: TerrainKind, cell: u8) {
        s.spells.as_deref_mut().unwrap().terrains[kind.index()] = cell;
    }

    fn assert_legal_replay(base: &MinionsState, acts: &[MinionsMove]) -> MinionsState {
        let mut s = base.clone();
        for mv in acts {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal move {mv} in:\n{}",
                s.render()
            );
            s = Minions::apply(&s, mv);
        }
        s
    }

    /// Lean witness 1: `bridgeInst` (`SpellTerrainOrder.lean:3294`):
    /// Linear corridor `3 - 0 - 1 - 2` (rest water), Flood at `1`, ground attacker at `0`,
    /// 1-HP enemy Necromancer at `2`, empty plain hex `3` adjacent to `0`.
    #[test]
    fn lean_witness_bridge_inst() {
        let c3 = idx(1, 3);
        let c0 = idx(2, 3);
        let c1 = idx(3, 3);
        let c2 = idx(4, 3);
        assert_eq!(dist(c3, c0), 1);
        assert_eq!(dist(c0, c1), 1);
        assert_eq!(dist(c1, c2), 1);
        let corridor = bit(c3) | bit(c0) | bit(c1) | bit(c2);

        let build = |hand: &[(SpellId, u8)]| -> MinionsState {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, hand, 1, 0);
            let mut defs = [UnitDef::EMPTY; 24];
            // Attacker with atk=7 (>= enemy Necro's 7 defense!), def=2, spd=1, range=1, ground.
            defs[0] = UnitDef::new(2, 1, 7, 2, 1, 1, false, false, false, false);
            s.roster = UnitTable::intern(&defs);
            s.water = FULL & !corridor;
            place(&mut s, 0, Unit::slot(0), c0);
            place(&mut s, 1, Unit::NECROMANCER, c2);
            set_terrain(&mut s, TerrainKind::Flood, c1);
            s
        };

        // 1. Empty hand -> M=0 blocked by Flood, no clearable non-zero masks -> Reject!
        let s_none = build(&[]);
        let ctx_none = TerrainClearCtx::new(&s_none);
        assert_eq!(ctx_none.info.t0_mask, 1u8 << TerrainKind::Flood.index());
        assert_eq!(ctx_none.info.clearable_masks, 1u16);
        let q = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::At(c1)],
        };
        assert!(matches!(
            combat_decide_with_terrain(&ctx_none, &q),
            TerrainCombatVerdict::Reject(_)
        ));

        // 2. Hand with `Normalize` -> Accept with Normalize(Flood @ c1), kills enemy Necro!
        let s_norm = build(&[(SpellId::Normalize, 1)]);
        let ctx_norm = TerrainClearCtx::new(&s_norm);
        match combat_decide_with_terrain(&ctx_norm, &q) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert_eq!(sched.ops.len(), 1);
                assert_eq!(sched.ops[0].op, TERRAIN_OP_NORMALIZE);
                let end = assert_legal_replay(&s_norm, &sched.actions);
                assert_eq!(end.winner, 1);

                // Roundtrip via `realize_combat_with_cspell`:
                let mut spec = sched.witness;
                let _ = spec.spells.push_cs_terrain_op(sched.ops[0]);
                let (end2, acts2) = realize_combat_with_cspell(&s_norm, &spec)
                    .expect("realize_combat_with_cspell Normalize ok");
                assert!(verify_actions_legal(&s_norm, &acts2));
                assert_eq!(end2.winner, 1);
            }
            other => panic!("expected Accept with Normalize on bridgeInst, got {other:?}"),
        }

        // 3. Hand with `Flood` spell (relocation 1 -> 3!) -> Accept with relocation schedule!
        let s_reloc = build(&[(SpellId::Flood, 1)]);
        let ctx_reloc = TerrainClearCtx::new(&s_reloc);
        match combat_decide_with_terrain(&ctx_reloc, &q) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert_eq!(sched.ops.len(), 1);
                assert_eq!(sched.ops[0].op, TERRAIN_OP_SPELL);
                assert_eq!(sched.ops[0].dst, c3);
                let end = assert_legal_replay(&s_reloc, &sched.actions);
                assert_eq!(end.winner, 1);

                let mut spec = sched.witness;
                let _ = spec.spells.push_cs_terrain_op(sched.ops[0]);
                let (end2, acts2) = realize_combat_with_cspell(&s_reloc, &spec)
                    .expect("realize_combat_with_cspell Flood reloc ok");
                assert!(verify_actions_legal(&s_reloc, &acts2));
                assert_eq!(end2.winner, 1);
            }
            other => panic!("expected Accept with Flood reloc on bridgeInst, got {other:?}"),
        }
    }

    /// Lean witness 2: `deadEndInst` (`SpellTerrainOrder.lean:3640`):
    /// Disjoint corridors `0-1-2` (Firestorm at `1`) and `3-4-5` (Flood at `4`); only 1 `Normalize`
    /// in hand. Each mover alone succeeds, BOTH together MUST reject!
    #[test]
    fn lean_witness_dead_end_inst() {
        let a0 = idx(1, 1);
        let a1 = idx(2, 1);
        let a2 = idx(3, 1);
        let b0 = idx(1, 5);
        let b1 = idx(2, 5);
        let b2 = idx(3, 5);
        let land = bit(a0) | bit(a1) | bit(a2) | bit(b0) | bit(b1) | bit(b2);

        let build = |n_norm: u8| -> MinionsState {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[(SpellId::Normalize, n_norm)], 0, 0);
            s.water = FULL & !land;
            // Two speed-2 ground units with def < 4 (Serpent: def=2, spd=2, !flying).
            place(&mut s, 0, Unit::SERPENT, a0);
            place(&mut s, 0, Unit::SERPENT, b0);
            set_terrain(&mut s, TerrainKind::Firestorm, a1);
            set_terrain(&mut s, TerrainKind::Flood, b1);
            s
        };

        let s1 = build(1);
        let ctx1 = TerrainClearCtx::new(&s1);
        let f_order: Vec<u8> = cells(s1.side_bb(0)).collect();
        let ia = f_order.iter().position(|&c| c == a0).unwrap();
        let ib = f_order.iter().position(|&c| c == b0).unwrap();

        // Mover A alone -> Accept!
        let mut qa = Query {
            fate: vec![],
            dest: vec![DestCommit::Open; 2],
        };
        qa.dest[ia] = DestCommit::At(a2);
        assert!(matches!(
            combat_decide_with_terrain(&ctx1, &qa),
            TerrainCombatVerdict::Accept { .. }
        ));

        // Mover B alone -> Accept!
        let mut qb = Query {
            fate: vec![],
            dest: vec![DestCommit::Open; 2],
        };
        qb.dest[ib] = DestCommit::At(b2);
        assert!(matches!(
            combat_decide_with_terrain(&ctx1, &qb),
            TerrainCombatVerdict::Accept { .. }
        ));

        // BOTH movers together with only 1 Normalize -> MUST Reject!
        let mut qboth = Query {
            fate: vec![],
            dest: vec![DestCommit::Open; 2],
        };
        qboth.dest[ia] = DestCommit::At(a2);
        qboth.dest[ib] = DestCommit::At(b2);
        assert!(matches!(
            combat_decide_with_terrain(&ctx1, &qboth),
            TerrainCombatVerdict::Reject(_)
        ));

        // With 2 Normalizes -> BOTH movers together -> Accept!
        let s2 = build(2);
        let ctx2 = TerrainClearCtx::new(&s2);
        match combat_decide_with_terrain(&ctx2, &qboth) {
            TerrainCombatVerdict::Accept {
                schedule: Some(sched),
                ..
            } => {
                let end = assert_legal_replay(&s2, &sched.actions);
                assert_eq!(end.piece_at(a2), Some((0, Unit::SERPENT)));
                assert_eq!(end.piece_at(b2), Some((0, Unit::SERPENT)));
            }
            other => panic!("expected Accept with 2 Normalizes on deadEndInst, got {other:?}"),
        }
    }

    /// Lean witness 3: `midturnInst` (`SpellTerrainOrder.lean:3980`):
    /// - Component A: `0 - 1 - 2` where `1` is water, `2` is the ONLY empty plain hex on the board,
    ///   flying unit `0` starts at `0`.
    /// - Component B: `3 - 4 - 5` where `Flood` sits at `4`, ground attacker `1` starts at `3`,
    ///   exhausted enemy Necromancer sits at `5`.
    /// At `t = 0`, ZERO `PlaceTerrain` actions are legal; yet `[Move(0->1), Flood(1->2), Move(3->4), Attack(4->5)]` WINS!
    #[test]
    fn lean_witness_midturn_inst() {
        let c0 = idx(1, 1);
        let c1 = idx(2, 1);
        let c2 = idx(3, 1);
        let c3 = idx(1, 5);
        let c4 = idx(2, 5);
        let c5 = idx(3, 5);
        assert_eq!(dist(c0, c1), 1);
        assert_eq!(dist(c1, c2), 1);
        assert_eq!(dist(c3, c4), 1);
        assert_eq!(dist(c4, c5), 1);

        let mut s = make_w3_state(WAVE3_SPELL_MASK, &[(SpellId::Flood, 1)], 1, 0);
        // UnitDef::new(cost, rebate, attack_dmg, defense, speed, range, lumbering, flying, persistent, spawn)
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 1, 1, 2, 1, 1, false, true, false, false); // flying relocator
        defs[1] = UnitDef::new(2, 1, 7, 2, 1, 1, false, false, false, false); // ground killer (atk 7 >= Necro def 7)
        s.roster = UnitTable::intern(&defs);
        let fly_u = Unit::slot(0);
        let grd_u = Unit::slot(1);

        // `c2` is the ONLY empty plain hex on the entire board! `c0` and `c1` are water (flying unit
        // starts on water `c0` and moves to water `c1`), `c3`/`c4`/`c5` are occupied/Flood!
        let non_water = bit(c2) | bit(c3) | bit(c4) | bit(c5);
        s.water = FULL & !non_water;
        place(&mut s, 0, fly_u, c0);
        place(&mut s, 0, grd_u, c3);
        place(&mut s, 1, Unit::NECROMANCER, c5);
        s.pstate[c5 as usize] |= EXHAUSTED;
        set_terrain(&mut s, TerrainKind::Flood, c4);

        // Verify at `t = 0`: ZERO `Flood` casts are legal anywhere on the board!
        for anchor in 0..NUM_CELLS as u8 {
            for dst in 0..NUM_CELLS as u8 {
                assert!(!Minions::is_legal(
                    &s,
                    &MinionsMove::CastSpell2 {
                        spell: SpellId::Flood,
                        target: anchor,
                        target2: dst,
                    }
                ));
            }
        }

        let ctx = TerrainClearCtx::new(&s);
        let friends: Vec<u8> = cells(s.side_bb(0)).collect();
        let i_fly = friends.iter().position(|&c| c == c0).unwrap();
        let i_grd = friends.iter().position(|&c| c == c3).unwrap();

        // 1. Pinning flying unit at `c0` -> NO causal relocation schedule exists -> MUST Reject!
        let mut q_pinned = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::Open; 2],
        };
        q_pinned.dest[i_fly] = DestCommit::At(c0);
        q_pinned.dest[i_grd] = DestCommit::At(c4);
        assert!(matches!(
            combat_decide_with_terrain(&ctx, &q_pinned),
            TerrainCombatVerdict::Reject(_)
        ));

        // 2. Partial query (`fly = Open`, `grd = At(c4)`) -> Accept via mid-turn relocator assist!
        let mut q_partial = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::Open; 2],
        };
        q_partial.dest[i_grd] = DestCommit::At(c4);
        match combat_decide_with_terrain(&ctx, &q_partial) {
            TerrainCombatVerdict::Accept {
                schedule: Some(sched),
                ..
            } => {
                let end = assert_legal_replay(&s, &sched.actions);
                assert_eq!(end.winner, 1);
                assert_eq!(end.terrain_at(c2), Some(TerrainKind::Flood));
            }
            other => panic!("expected Accept on partial midturnInst, got {other:?}"),
        }

        // 3. Complete query (`fly = At(c1)`, `grd = At(c4)`) -> Accept + `realize_combat_with_cspell` + `realize_pcb_turn`!
        let mut q_full = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::Open; 2],
        };
        q_full.dest[i_fly] = DestCommit::At(c1);
        q_full.dest[i_grd] = DestCommit::At(c4);
        match combat_decide_with_terrain(&ctx, &q_full) {
            TerrainCombatVerdict::Accept {
                schedule: Some(sched),
                ..
            } => {
                let end = assert_legal_replay(&s, &sched.actions);
                assert_eq!(end.winner, 1);

                let mut spec = TurnSpec::empty();
                spec.moves[c0 as usize] = offset_index(c0, c1).unwrap();
                spec.moves[c3 as usize] = offset_index(c3, c4).unwrap();
                spec.targets[c5 as usize] = TARGET_KILL;
                spec.spells.pcb_mode = 1;
                let _ = spec.spells.push_cs_terrain_op(TerrainOp::new(
                    TerrainKind::Flood,
                    TERRAIN_OP_SPELL,
                    c2,
                    c1,
                ));
                let (end2, acts2) = realize_combat_with_cspell(&s, &spec)
                    .expect("realize_combat_with_cspell midturnInst ok");
                assert!(verify_actions_legal(&s, &acts2));
                assert_eq!(end2.winner, 1);

                let pcb_acts =
                    realize_pcb_turn(&s, &spec).expect("realize_pcb_turn midturnInst ok");
                let end3 = assert_legal_replay(&s, &pcb_acts);
                assert_eq!(end3.winner, 1);
            }
            other => panic!("expected Accept on complete midturnInst, got {other:?}"),
        }
    }

    /// Lean witness 4: `deadlockInst` (`SpellTerrainOrder.lean:1187`):
    /// Exact Theorem F2a deadlock on a 5-hex corridor `h1 - h2 - h3 - h4` + side pocket `h_side`
    /// (rest water):
    /// - Enemy `0` at `h1` (`def = 1`, `dist(h1, h3) == 2`).
    /// - Unit `0` (`speed = 1, atk = 2`) starts at `h2` (adj to `h3`) -> moves `h2 -> h_side`
    ///   (non-adj to `h3`) and kills enemy at `h1`!
    /// - Unit `1` (`speed = 3`) starts at `h4` (adj to `h3`) -> moves `h4 -> h3 -> h2 -> h1`
    ///   (landing on `h1`, non-adj to `h3`)!
    /// Verifies exact Theorem F2a: `Moves` alone succeeds, `Blockade(h3)` at `t=0` is legal,
    /// yet post-`Moves` `Blockade(h3)` is illegal AND pre-`Moves` `Blockade(h3)` makes `Moves` reject!
    #[test]
    fn lean_witness_deadlock_inst() {
        let h1 = idx(1, 3);
        let h2 = idx(2, 3);
        let h3 = idx(3, 3);
        let h4 = idx(4, 3);
        assert_eq!(dist(h1, h2), 1);
        assert_eq!(dist(h2, h3), 1);
        assert_eq!(dist(h3, h4), 1);
        assert_eq!(dist(h1, h3), 2);
        // Common neighbor of `h1` and `h2` at distance 2 from `h3`:
        let h_side = cells(dilate(bit(h1)) & dilate(bit(h2)) & !dilate(bit(h3)))
            .next()
            .expect("side pocket adj to h1 & h2, non-adj to h3");
        assert_eq!(dist(h2, h_side), 1);
        assert_eq!(dist(h_side, h1), 1);
        assert!(dist(h_side, h3) >= 2);
        let land: Bb = bit(h1) | bit(h2) | bit(h3) | bit(h4) | bit(h_side);

        let mut s = make_w3_state(WAVE3_SPELL_MASK, &[(SpellId::Blockade, 1)], 0, 0);
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 1, 2, 2, 1, 1, false, false, false, false); // u0: speed 1, atk 2
        defs[1] = UnitDef::new(2, 1, 1, 2, 3, 1, false, false, false, false); // u1: speed 3
        defs[2] = UnitDef::new(1, 1, 1, 1, 1, 1, false, false, false, false); // enemy: def 1
        s.roster = UnitTable::intern(&defs);
        s.water = FULL & !land;
        place(&mut s, 1, Unit::slot(2), h1);
        place(&mut s, 0, Unit::slot(0), h2);
        place(&mut s, 0, Unit::slot(1), h4);

        // 1. `Blockade(h3)` is legal at `t = 0` (`u0` at `h2` and `u1` at `h4` are adj to `h3`).
        let blk_mv = MinionsMove::CastSpell {
            spell: SpellId::Blockade,
            target: h3,
        };
        assert!(Minions::is_legal(&s, &blk_mv));

        // 2. `Moves` alone IS realizable (`u0: move h2->h_side, atk h_side->h1`, `u1: move h4->h1`)!
        let friends: Vec<u8> = cells(s.side_bb(0)).collect();
        let i0 = friends.iter().position(|&c| c == h2).unwrap();
        let i1 = friends.iter().position(|&c| c == h4).unwrap();
        let mut q = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::Open; 2],
        };
        q.dest[i0] = DestCommit::At(h_side);
        q.dest[i1] = DestCommit::At(h1);

        let ctx_ok = TerrainClearCtx::new(&s);
        let s_after = match combat_decide_with_terrain(&ctx_ok, &q) {
            TerrainCombatVerdict::Accept { mask: 0, plan, .. } => {
                assert_legal_replay(&s, &plan.actions)
            }
            other => panic!("expected Accept for Moves alone on deadlockInst, got {other:?}"),
        };
        // After `Moves`, `u0` is at `h_side` and `u1` is at `h1` -> NEITHER adjacent to `h3` -> `Blockade(h3)` ILLEGAL!
        assert!(!Minions::is_legal(&s_after, &blk_mv));

        // 3. Casting `Blockade(h3)` BEFORE `Moves` causes `u1` (`h4 -> h1`) to be blocked -> `combat_decide_with_terrain` REJECTS!
        let s_blk = Minions::apply(&s, &blk_mv);
        let ctx_blk = TerrainClearCtx::new(&s_blk);
        assert!(matches!(
            combat_decide_with_terrain(&ctx_blk, &q),
            TerrainCombatVerdict::Reject(_)
        ));
    }

    /// Opus R4 + `#1621 M3`: same-hex `Blockade(h)` + `TerrainPlace(τ, h)` declared in EITHER order
    /// always orders `Blockade(h)` BEFORE `Place(τ, h)` and executes 100% legally in `realize_pcb_turn`!
    #[test]
    fn m3_opus_r4_same_hex_blockade_and_terrain_place_both_orders() {
        let anchor = idx(2, 2);
        let h = idx(3, 2);
        let en = idx(5, 5);
        assert_eq!(dist(anchor, h), 1);

        let base_state = || {
            let mut s = make_w3_state(
                WAVE3_SPELL_MASK,
                &[(SpellId::Blockade, 1), (SpellId::Firestorm, 1)],
                2,
                0,
            );
            place(&mut s, 0, Unit::NECROMANCER, anchor);
            place(&mut s, 1, Unit::NECROMANCER, en);
            s
        };

        let op_place = TerrainOp::new(TerrainKind::Firestorm, TERRAIN_OP_SPELL, h, anchor);
        let cur_t = [NO_CELL; NUM_TERRAINS];
        // Direct topo-sort check: Blockade(h) MUST precede Place(Firestorm, h).
        let ord = end_terrain_topo_sort(cur_t, &[op_place], &[h]).expect("topo sort ok");
        assert_eq!(
            ord,
            vec![EndTerrainStep::Blockade(h), EndTerrainStep::Place(op_place)]
        );

        // Full `realize_pcb_turn` check in both declaration orders (with Blockade in `durs` and
        // TerrainPlace in `end_terrain_ops`, and verifying state after `apply_end_durations_and_settlement`).
        for order_idx in 0..2 {
            let mut s = base_state();
            let mut spec = TurnSpec::empty();
            spec.moves[anchor as usize] = 0;
            spec.spells.pcb_mode = 1;
            if order_idx == 0 {
                let _ = spec.spells.push_dur(DurCast::new(SpellId::Blockade, h));
                let _ = spec.spells.push_end_terrain_op(op_place);
            } else {
                let _ = spec.spells.push_end_terrain_op(op_place);
                let _ = spec.spells.push_dur(DurCast::new(SpellId::Blockade, h));
            }
            let acts = realize_pcb_turn(&s, &spec).expect("realize_pcb_turn Opus R4 ok");
            let end = assert_legal_replay(&s, &acts);
            // Blockade persists on side 0 (expires at side 0's NEXT turn start, not opponent's!)
            assert!(has(end.all_blockades(), h));
            assert_eq!(end.terrain_at(h), Some(TerrainKind::Firestorm));

            // Also verify direct `apply_end_durations_and_settlement` in `PHASE_SPAWN`.
            s.phase = PHASE_SPAWN;
            let mut eot_acts = Vec::new();
            apply_end_durations_and_settlement(&mut s, &spec.spells, None, Some(&mut eot_acts))
                .expect("eot apply ok");
            assert_eq!(
                eot_acts[0],
                MinionsMove::CastSpell {
                    spell: SpellId::Blockade,
                    target: h
                }
            );
            assert_eq!(
                eot_acts[1],
                MinionsMove::CastSpell2 {
                    spell: SpellId::Firestorm,
                    target: anchor,
                    target2: h
                }
            );
        }
    }

    /// `#1621 M3` case (a): `TerrainPlace(h_old -> h_new)` + `Blockade(h_old)` -> `Place` MUST run
    /// BEFORE `Blockade(h_old)` so `h_old` is vacated first!
    #[test]
    fn m3_relocate_vacate_then_blockade_old_hex() {
        let anchor = idx(2, 2);
        let h_old = idx(3, 2);
        let h_new = idx(2, 3);
        let en = idx(5, 5);
        assert_eq!(dist(anchor, h_old), 1);
        assert_eq!(dist(anchor, h_new), 1);

        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Firestorm, 1), (SpellId::Blockade, 1)],
            2,
            0,
        );
        place(&mut s, 0, Unit::NECROMANCER, anchor);
        place(&mut s, 1, Unit::NECROMANCER, en);
        set_terrain(&mut s, TerrainKind::Firestorm, h_old);

        let op_reloc = TerrainOp::new(TerrainKind::Firestorm, TERRAIN_OP_SPELL, h_new, anchor);
        let ord =
            end_terrain_topo_sort(s.terrains(), &[op_reloc], &[h_old]).expect("topo sort ok");
        assert_eq!(
            ord,
            vec![
                EndTerrainStep::Place(op_reloc),
                EndTerrainStep::Blockade(h_old)
            ]
        );

        let mut spec = TurnSpec::empty();
        spec.moves[anchor as usize] = 0;
        spec.spells.pcb_mode = 1;
        let _ = spec.spells.push_dur(DurCast::new(SpellId::Blockade, h_old));
        let _ = spec.spells.push_end_terrain_op(op_reloc);

        let acts = realize_pcb_turn(&s, &spec).expect("reloc then blockade ok");
        let end = assert_legal_replay(&s, &acts);
        assert_eq!(end.terrain_at(h_new), Some(TerrainKind::Firestorm));
        assert_eq!(end.terrain_at(h_old), None);
        assert!(has(end.all_blockades(), h_old));
    }

    /// `#1621 M3` case (b): `TerrainPlace(h_old -> h_new)` + `WingClip(enemy @ h_old)` ->
    /// `Place` MUST run BEFORE `WingClip(h_old)` (since `WingClip` rejects enemies on terrain per E4)!
    #[test]
    fn m3_relocate_vacate_then_wing_clip_old_hex() {
        let anchor = idx(2, 2);
        let h_new = idx(2, 3);
        let h_old = idx(4, 4);
        let en_necro = idx(5, 5);
        assert_eq!(dist(anchor, h_new), 1);

        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Firestorm, 1), (SpellId::WingClip, 1)],
            2,
            0,
        );
        // Custom enemy flying minion with def=4 so it legitimately stands on Firestorm.
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(3, 1, 2, 4, 2, 1, false, true, false, false);
        s.roster = UnitTable::intern(&defs);
        place(&mut s, 0, Unit::NECROMANCER, anchor);
        place(&mut s, 1, Unit::slot(0), h_old);
        place(&mut s, 1, Unit::NECROMANCER, en_necro);
        set_terrain(&mut s, TerrainKind::Firestorm, h_old);

        // Verify E4: WingClip on `h_old` is ILLEGAL while Firestorm is on `h_old`!
        let wc_mv = MinionsMove::CastSpell {
            spell: SpellId::WingClip,
            target: h_old,
        };
        assert!(!Minions::is_legal(&s, &wc_mv));

        let op_reloc = TerrainOp::new(TerrainKind::Firestorm, TERRAIN_OP_SPELL, h_new, anchor);
        let mut spec = TurnSpec::empty();
        spec.moves[anchor as usize] = 0;
        spec.spells.pcb_mode = 1;
        let _ = spec.spells.push_end_terrain_op(op_reloc);
        let _ = spec.spells.push_dur(DurCast::new(SpellId::WingClip, h_old));

        let (norms, topo, unit_durs) =
            plan_end_durations_order(&s, &spec.spells).expect("plan ok");
        assert!(norms.is_empty());
        assert_eq!(topo, vec![EndTerrainStep::Place(op_reloc)]);
        assert_eq!(unit_durs.len(), 1);
        assert_eq!(unit_durs[0].spell_id(), Some(SpellId::WingClip));

        let acts = realize_pcb_turn(&s, &spec).expect("reloc then wing_clip ok");
        let end = assert_legal_replay(&s, &acts);
        assert_eq!(end.terrain_at(h_new), Some(TerrainKind::Firestorm));
        assert_eq!(end.terrain_at(h_old), None);
        assert!(!end.effective_stats_at(h_old).flying);
    }

    #[test]
    fn m3_cyclic_relocation_rejected() {
        let h1 = idx(1, 1);
        let h2 = idx(3, 3);
        let a1 = idx(1, 2);
        let a2 = idx(3, 2);
        let mut cur = [NO_CELL; NUM_TERRAINS];
        cur[TerrainKind::Firestorm.index()] = h1;
        cur[TerrainKind::Flood.index()] = h2;
        let p1 = TerrainOp::new(TerrainKind::Firestorm, TERRAIN_OP_SPELL, h2, a2);
        let p2 = TerrainOp::new(TerrainKind::Flood, TERRAIN_OP_SPELL, h1, a1);
        assert!(end_terrain_topo_sort(cur, &[p1, p2], &[]).is_none());
    }

    /// `ManaWell` hoisting with enemy-Ward `Terraform` (`#1605 §2.2`, `#1621 M2`):
    /// `mana = 0`, hand = `[Terraform, ManaWell]` (`Phi = 2`), only anchor is an enemy with `ward = 1`
    /// (`Terraform` costs `1 + 1 = 2M` -> `Phi_drop = 3 > 2` without `ManaWell`, `2 <= 2` WITH `ManaWell`).
    #[test]
    fn manawell_hoisting_enemy_ward_terraform() {
        let c0 = idx(1, 3);
        let c1 = idx(2, 3);
        let c2 = idx(3, 3);
        let e_ward = idx(5, 1);
        let c_plain = idx(5, 2);
        assert_eq!(dist(c0, c1), 1);
        assert_eq!(dist(c1, c2), 1);
        assert_eq!(dist(e_ward, c_plain), 1);

        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Terraform, 1), (SpellId::ManaWell, 2)],
            0,
            0,
        );
        // Put 1 ManaWell first to verify exact Phi = 2 boundary!
        s.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::ManaWell.index()] = 1;
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(3, 1, 2, 3, 1, 1, false, false, false, false).with_ward(true);
        defs[1] = UnitDef::new(2, 1, 7, 2, 1, 1, false, false, false, false); // ground killer (atk 7 >= Necro def 7)
        s.roster = UnitTable::intern(&defs);

        // Only `c_plain` is an empty plain hex, adjacent ONLY to enemy ward unit `e_ward`!
        let non_water = bit(c0) | bit(c1) | bit(c2) | bit(e_ward) | bit(c_plain);
        s.water = FULL & !non_water;
        place(&mut s, 0, Unit::slot(1), c0);
        place(&mut s, 1, Unit::NECROMANCER, c2);
        place(&mut s, 1, Unit::slot(0), e_ward);
        set_terrain(&mut s, TerrainKind::Flood, c1);

        // Without ManaWell, Terraform on `e_ward` is ILLEGAL (`mana=0, rem_cards=1, cost=2 -> -2 < -1`).
        let tf_mv = MinionsMove::CastSpell3 {
            spell: SpellId::Terraform,
            target: e_ward,
            target2: c_plain,
            arg: TerrainKind::Flood as u8,
        };
        assert!(!Minions::is_legal(&s, &tf_mv));

        let ctx = TerrainClearCtx::new(&s);
        let enemies: Vec<u8> = cells(s.side_bb(1)).collect();
        let i_necro = enemies.iter().position(|&c| c == c2).unwrap();
        let mut q = Query {
            fate: vec![Fate::Open; enemies.len()],
            dest: vec![DestCommit::At(c1)],
        };
        q.fate[i_necro] = Fate::Kill;

        match combat_decide_with_terrain(&ctx, &q) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(sched.needs_mana_well);
                assert_eq!(
                    sched.actions[0],
                    MinionsMove::CastSpell {
                        spell: SpellId::ManaWell,
                        target: NO_CELL
                    }
                );
                assert_eq!(sched.ops[0].op, TERRAIN_OP_TERRAFORM);
                assert_eq!(sched.ops[0].anchor, e_ward);
                assert_eq!(sched.ops[0].dst, c_plain);
                let end = assert_legal_replay(&s, &sched.actions);
                assert_eq!(end.winner, 1);

                // Also verify with 2 copies of ManaWell in hand: `realize_pcb_turn` casts ManaWell ONLY ONCE!
                let mut s2 = s.clone();
                s2.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::ManaWell.index()] = 2;
                let mut spec = TurnSpec::empty();
                spec.moves[c0 as usize] = offset_index(c0, c1).unwrap();
                spec.targets[c2 as usize] = TARGET_KILL;
                spec.spells.pcb_mode = 1;
                spec.spells.use_mana_well = 1;
                let _ = spec.spells.push_cs_terrain_op(sched.ops[0]);
                let acts = realize_pcb_turn(&s2, &spec).expect("realize_pcb_turn ok");
                let well_casts = acts
                    .iter()
                    .filter(|m| {
                        matches!(
                            m,
                            MinionsMove::CastSpell {
                                spell: SpellId::ManaWell,
                                ..
                            }
                        )
                    })
                    .count();
                assert_eq!(well_casts, 1, "ManaWell must never be double-cast");
                let end2 = assert_legal_replay(&s2, &acts);
                assert_eq!(end2.winner, 1);
            }
            other => panic!("expected Accept with hoisted ManaWell, got {other:?}"),
        }
    }

    /// `#1621 M6` Pareto terrain source selection:
    /// - `Native` strictly dominates spending any card,
    /// - Friendly `Terraform` strictly dominates enemy-Ward `Terraform`,
    /// - BOTH `MatchingSpell(τ)` AND friendly `Terraform` returned when both in hand & Phi-affordable,
    /// - `NECRO_TERRAIN` selection-turn ban (`terrain_necro_just_picked`) skips `Native` cleanly!
    #[test]
    fn m6_pareto_terrain_source_selection_and_necro_ban() {
        let u_cell = idx(2, 2);
        let dst = idx(3, 2);
        let e_cell = idx(4, 2);
        assert_eq!(dist(u_cell, dst), 1);
        assert_eq!(dist(e_cell, dst), 1);

        // 1. Native `Ghost` (`Flood`) dominates `Flood` spell + `Terraform`.
        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Flood, 1), (SpellId::Terraform, 1)],
            2,
            0,
        );
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 1, 1, 2, 1, 1, false, true, false, false)
            .with_terrain(TerrainKind::Flood);
        defs[1] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false).with_ward(true);
        s.roster = UnitTable::intern(&defs);
        place(&mut s, 0, Unit::slot(0), u_cell);
        place(&mut s, 1, Unit::slot(1), e_cell);

        let par_nat = select_terrain_sources_on_state(&s, TerrainKind::Flood, dst);
        assert_eq!(par_nat.primary.unwrap().op, TERRAIN_OP_NATIVE);
        assert_eq!(par_nat.primary.unwrap().cards, 0);
        assert!(par_nat.alt_terraform.is_none());

        // 2. Non-native unit + BOTH `Firestorm` spell (`0M`) AND friendly `Terraform` (`1M`) -> BOTH returned!
        s.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::Firestorm.index()] = 1;
        let par_both = select_terrain_sources_on_state(&s, TerrainKind::Firestorm, dst);
        let p = par_both.primary.expect("primary matching spell");
        let a = par_both.alt_terraform.expect("alt friendly terraform");
        assert_eq!(p.op, TERRAIN_OP_SPELL);
        assert_eq!(p.raw_mana, 0);
        assert_eq!(a.op, TERRAIN_OP_TERRAFORM);
        assert_eq!(a.raw_mana, 1);
        assert!(!a.enemy_anchor);
        assert_eq!(par_both.as_vec().len(), 2);

        // 3. Friendly `Terraform` dominates enemy-Ward `Terraform`.
        s.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::Firestorm.index()] = 0;
        let par_tf = select_terrain_sources_on_state(&s, TerrainKind::Firestorm, dst);
        let tf = par_tf.primary.expect("friendly terraform");
        assert_eq!(tf.op, TERRAIN_OP_TERRAFORM);
        assert_eq!(tf.anchor, u_cell);
        assert!(!tf.enemy_anchor);
        assert_eq!(tf.raw_mana, 1);

        // 4. `NECRO_TERRAIN` selection-turn ban (`E8`): skips `Native` on turn picked, allows `MatchingSpell`!
        let mut s_nt = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Earthquake, 1), (SpellId::Terraform, 1)],
            2,
            0,
        );
        s_nt.necros[0] = NECRO_TERRAIN;
        s_nt.spells.as_deref_mut().unwrap().terrain_necro_just_picked[0] = true;
        place(&mut s_nt, 0, Unit::NECROMANCER, u_cell);
        let par_banned = select_terrain_sources_on_state(&s_nt, TerrainKind::Earthquake, dst);
        assert_eq!(par_banned.primary.unwrap().op, TERRAIN_OP_SPELL);
        assert_eq!(par_banned.alt_terraform.unwrap().op, TERRAIN_OP_TERRAFORM);
        // Clear selection-turn ban -> `Native` immediately dominates!
        s_nt.spells.as_deref_mut().unwrap().terrain_necro_just_picked[0] = false;
        let par_unbanned = select_terrain_sources_on_state(&s_nt, TerrainKind::Earthquake, dst);
        assert_eq!(par_unbanned.primary.unwrap().op, TERRAIN_OP_NATIVE);
        assert!(par_unbanned.alt_terraform.is_none());
    }

    /// 520 randomized terrain + PCB boards verifying `combat_decide_with_terrain` +
    /// `realize_combat_with_cspell` + `realize_pcb_turn` step-by-step `Minions::is_legal`!
    #[test]
    fn randomized_520_terrain_plus_pcb_boards_step_by_step_is_legal() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xCAFE_BEEF_3333);
        let mut defs = [UnitDef::EMPTY; 24];
        // Diverse roster covering all 4 terrain predicates + native terrain_spawn + ward + blink:
        defs[0] = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false); // def>=4 (Firestorm)
        defs[1] = UnitDef::new(2, 1, 2, 2, 2, 1, false, false, false, false); // spd>=2 (Earthquake)
        defs[2] = UnitDef::new(3, 1, 2, 2, 2, 1, false, true, false, false)
            .with_terrain(TerrainKind::Flood); // flying + native Flood
        defs[3] = UnitDef::new(3, 1, 2, 2, 1, 1, false, false, true, false)
            .with_terrain(TerrainKind::Firestorm); // persistent + native Firestorm
        defs[4] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false).with_ward(true);
        let table = UnitTable::intern(&defs);
        let pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
        ];

        let mut accepted_total = 0usize;
        let mut accepted_nonzero_mask = 0usize;
        let mut realized_full_pcb = 0usize;

        for case_idx in 0..520usize {
            let side = (case_idx % 2) as u8;
            let mut s = make_w3_state(FULL_46_SPELL_MASK, &[], rng.gen_range(0..=3i8), rng.gen_range(2..=6));
            s.roster = table;
            s.side = 0; // Build canonically, then rotate for side == 1!

            // Random hand of Wave-3 + Cat-3 + EndDurations spells.
            {
                let sp = s.spells.as_deref_mut().unwrap();
                let spell_pool = [
                    SpellId::Normalize,
                    SpellId::Firestorm,
                    SpellId::Earthquake,
                    SpellId::Flood,
                    SpellId::Whirlwind,
                    SpellId::Terraform,
                    SpellId::Blockade,
                    SpellId::ManaWell,
                    SpellId::Reposition,
                    SpellId::Spawn,
                    SpellId::LesserSpawn,
                    SpellId::RaiseZombie,
                    SpellId::Shield,
                    SpellId::WingClip,
                ];
                let n_cards = rng.gen_range(2..=6usize);
                let c = sp.cold_mut();
                for _ in 0..n_cards {
                    let id = spell_pool[rng.gen_range(0..spell_pool.len())];
                    if c.hands[0][id.index()] < 2 {
                        c.hands[0][id.index()] += 1;
                    }
                }
            }

            let mut occ: Bb = 0;
            let pick_free = |rng: &mut ChaCha8Rng, occ: &mut Bb| -> u8 {
                loop {
                    let q = rng.gen_range(0..7u8);
                    let r = rng.gen_range(0..7u8);
                    let c = idx(q, r);
                    if !has(*occ, c) {
                        *occ |= bit(c);
                        return c;
                    }
                }
            };

            // 1–4 water hexes.
            for _ in 0..rng.gen_range(0..=4usize) {
                let w = pick_free(&mut rng, &mut occ);
                s.water |= bit(w);
            }

            // Friendly & enemy Necros + 2–4 friendly minions + 1–3 enemy minions.
            let n0 = pick_free(&mut rng, &mut occ);
            let n1 = pick_free(&mut rng, &mut occ);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);

            let mut f_cells = vec![n0];
            for _ in 0..rng.gen_range(2..=4usize) {
                let c = pick_free(&mut rng, &mut occ);
                let u = pool[rng.gen_range(0..pool.len())];
                place(&mut s, 0, u, c);
                f_cells.push(c);
            }
            let mut e_cells = vec![n1];
            for _ in 0..rng.gen_range(1..=3usize) {
                let c = pick_free(&mut rng, &mut occ);
                let u = if rng.gen_bool(0.35) {
                    Unit::slot(4)
                } else {
                    Unit::ZOMBIE
                };
                place(&mut s, 1, u, c);
                e_cells.push(c);
            }

            // Place 1–3 random terrains on empty plain hexes (often adjacent to a friendly unit!).
            let n_terr = rng.gen_range(1..=3usize);
            for t_i in 0..n_terr {
                let kind = TerrainKind::ALL[t_i];
                let mut placed_c = NO_CELL;
                if rng.gen_bool(0.65) {
                    let fc = f_cells[rng.gen_range(0..f_cells.len())];
                    for &nb in &NEIGHBORS[fc as usize] {
                        if nb != NO_CELL && s.is_empty_plain(nb) && !has(occ, nb) {
                            placed_c = nb;
                            occ |= bit(nb);
                            break;
                        }
                    }
                }
                if placed_c == NO_CELL {
                    for _ in 0..16 {
                        let c = idx(rng.gen_range(0..7u8), rng.gen_range(0..7u8));
                        if s.is_empty_plain(c) {
                            placed_c = c;
                            occ |= bit(c);
                            break;
                        }
                    }
                }
                if placed_c != NO_CELL {
                    set_terrain(&mut s, kind, placed_c);
                }
            }

            // Optional 0–1 Blockade on an empty plain hex.
            if rng.gen_bool(0.35) {
                for _ in 0..16 {
                    let c = idx(rng.gen_range(0..7u8), rng.gen_range(0..7u8));
                    if s.is_empty_plain(c) && !has(s.all_blockades(), c) {
                        s.spells.as_deref_mut().unwrap().blockades[1] |= bit(c);
                        break;
                    }
                }
            }

            // Build a combat query on `s`: pick 1 friendly unit to move 1 step (possibly onto a terrain!).
            let friends_sorted: Vec<u8> = cells(s.side_bb(0)).collect();
            let enemies_sorted: Vec<u8> = cells(s.side_bb(1)).collect();
            let mut q = Query {
                fate: vec![Fate::Open; enemies_sorted.len()],
                dest: vec![DestCommit::Open; friends_sorted.len()],
            };
            let pick_fi = rng.gen_range(0..friends_sorted.len());
            let f_from = friends_sorted[pick_fi];
            let mut target_dst = f_from;
            for &nb in &NEIGHBORS[f_from as usize] {
                if nb != NO_CELL && s.cells[nb as usize] == 0 && !has(s.water, nb) {
                    target_dst = nb;
                    if s.terrain_at(nb).is_some() {
                        break;
                    }
                }
            }
            q.dest[pick_fi] = DestCommit::At(target_dst);

            let ctx = TerrainClearCtx::new(&s);
            let info_check = TerrainClearInfo::compute(&s);
            assert_eq!(ctx.info, info_check);
            assert_eq!(clear_mask_state(&s, 0).terrains(), s.terrains());

            if let TerrainCombatVerdict::Accept {
                mask,
                plan,
                schedule,
            } = combat_decide_with_terrain(&ctx, &q)
            {
                accepted_total += 1;
                if mask != 0 {
                    accepted_nonzero_mask += 1;
                }
                let mut spec = plan.spec;
                spec.spells.pcb_mode = 1;
                if let Some(sched) = schedule {
                    assert!(
                        verify_actions_legal(&s, &sched.actions),
                        "case {case_idx}: schedule actions illegal"
                    );
                    if sched.needs_mana_well {
                        spec.spells.use_mana_well = 1;
                    }
                    for &op in &sched.ops {
                        let _ = spec.spells.push_cs_terrain_op(op);
                    }
                    // Also check direct `has_valid_reloc_schedule` on `sched.witness`!
                    assert!(has_valid_reloc_schedule(&s, &sched.witness, mask).is_some());
                }

                // Verify `realize_combat_with_cspell` (on side 0 or rotated side 1!).
                let (test_s, test_spec) = if side == 1 {
                    (s.rotated(), spec.rotated())
                } else {
                    (s.clone(), spec)
                };
                let (s_cs, cs_acts) = realize_combat_with_cspell(&test_s, &test_spec)
                    .expect("realize_combat_with_cspell must succeed on accepted witness");
                assert!(
                    verify_actions_legal(&test_s, &cs_acts),
                    "case {case_idx}: realize_combat_with_cspell illegal"
                );

                // Now build a complete PCB + optional EndDurations spec and verify `realize_pcb_turn`!
                let mut full_spec = test_spec;
                let mut spawns = [0u8; NUM_CELLS];
                let mut necro_move = NO_MOVE;
                let pcb_ctx = PcbCtx::new(&test_s, &s_cs, s_cs.side_bb(test_s.side));
                for u in &pcb_ctx.units {
                    if u.is_necro {
                        necro_move = offset_index(pcb_ctx.necro_orig, u.pos).unwrap_or(0);
                    } else {
                        spawns[u.pos as usize] = u.utype.0;
                    }
                }
                // Try adding 1 legal fresh Zombie spawn next to a native spawner if affordable.
                if !s_cs.spawn_locked && s_cs.money[test_s.side as usize] >= 1 {
                    let sb = s_cs.spawn_bb_for(test_s.side, Unit::ZOMBIE);
                    if let Some(sh) = cells(sb).next() {
                        spawns[sh as usize] = Unit::ZOMBIE.0;
                    }
                }
                let pareto = pcb_enumerate_pareto(&s_cs, &pcb_ctx, necro_move, &spawns);
                if let Some(best) = pareto.first() {
                    full_spec.spawns = spawns;
                    if pcb_ctx.necro_orig != NO_CELL && necro_move != NO_MOVE {
                        full_spec.moves[pcb_ctx.necro_orig as usize] = necro_move;
                    }
                    full_spec.spells.pcb_cards = best.counts;
                    full_spec.spells.set_pcb_money_spent(best.gold_spent);
                    full_spec.spells.set_pcb_exiled_mask(best.exiled_mask);

                    // Optionally add a legal EndDurations `Blockade` or `Normalize` if in hand!
                    let post_sp = s_cs.spells.as_deref().unwrap();
                    let rem_blk = post_sp.cold.hands[test_s.side as usize][SpellId::Blockade.index()];
                    let phi_rem = i32::from(post_sp.mana)
                        + i32::from(post_sp.cold.hand_size(test_s.side))
                        - i32::from(best.phi_drop);
                    if rem_blk > 0 && phi_rem >= 1 {
                        'find_blk: for u in &pcb_ctx.units {
                            if u.exhausted {
                                continue;
                            }
                            for &nb in &NEIGHBORS[u.pos as usize] {
                                if nb != NO_CELL
                                    && spawns[nb as usize] == 0
                                    && s_cs.is_empty_plain(nb)
                                    && !has(s_cs.all_blockades(), nb)
                                {
                                    let _ = full_spec
                                        .spells
                                        .push_dur(DurCast::new(SpellId::Blockade, nb));
                                    break 'find_blk;
                                }
                            }
                        }
                    }

                    let full_acts = realize_pcb_turn(&test_s, &full_spec)
                        .expect("realize_pcb_turn must succeed on verified PCB+terrain board");
                    assert!(
                        verify_actions_legal(&test_s, &full_acts),
                        "case {case_idx}: realize_pcb_turn illegal"
                    );
                    realized_full_pcb += 1;
                }
            }
        }

        assert!(
            accepted_total >= 350,
            "expected rich accepted coverage across 520 boards, got {accepted_total}"
        );
        assert!(
            accepted_nonzero_mask >= 40,
            "expected non-zero terrain clearing coverage across 520 boards, got {accepted_nonzero_mask}"
        );
        assert!(
            realized_full_pcb >= 350,
            "expected full PCB+terrain realization coverage, got {realized_full_pcb}"
        );
    }

    /// `X1` regression: `static_terrain_necessary_reject` must NOT false-reject Full-46 turns
    /// with active terrain/blockade when (a) a `Sticky` enemy is killed/un-pinning a mover,
    /// (b) an enemy has `SoulCatcher` (`Fate::Unsummon` via lethal damage), or (c) an enemy has
    /// `CriticalHit` (`2x` damage).
    #[test]
    fn x1_static_terrain_sticky_soulcatcher_criticalhit_no_false_reject() {
        let blk_cell = idx(0, 0);

        // (a) Killed `Sticky` enemy un-pins adjacent friendly mover!
        let mut s_st = make_w3_state(FULL_46_SPELL_MASK, &[], 0, 0);
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 1, 3, 2, 2, 1, false, false, false, false); // atk 3, spd 2
        defs[1] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false); // def 2
        s_st.roster = UnitTable::intern(&defs);
        let c_killer = idx(2, 2);
        let c_sticky = idx(3, 2);
        let c_mover = idx(4, 2);
        let c_dst = idx(5, 2);
        assert_eq!(dist(c_killer, c_sticky), 1);
        assert_eq!(dist(c_mover, c_sticky), 1);
        assert_eq!(dist(c_mover, c_dst), 1);
        place(&mut s_st, 0, Unit::slot(0), c_killer);
        place(&mut s_st, 0, Unit::slot(0), c_mover);
        place(&mut s_st, 1, Unit::slot(1), c_sticky);
        let est_st = s_st.stats_for(1, Unit::slot(1));
        {
            let sp = s_st.spells.as_deref_mut().unwrap();
            sp.blockades[1] |= bit(blk_cell);
            sp.unit_durs[c_sticky as usize].apply_spell(&est_st, SpellId::Sticky);
            sp.refresh_has_any_dur();
        }
        let friends: Vec<u8> = cells(s_st.side_bb(0)).collect();
        let im = friends.iter().position(|&c| c == c_mover).unwrap();
        let mut q_st = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::Open; 2],
        };
        q_st.dest[im] = DestCommit::At(c_dst);
        let ctx_st = TerrainClearCtx::new(&s_st);
        let root_st = ctx_st.root_for_mask(0);
        assert!(
            static_terrain_necessary_reject(&root_st, &q_st).is_none(),
            "killed Sticky enemy must un-pin mover in static_terrain_necessary_reject"
        );

        // (b) `SoulCatcher` enemy with `Fate::Unsummon` and only damage attacker (no `*` unit)!
        let mut s_sc = make_w3_state(FULL_46_SPELL_MASK, &[], 0, 0);
        s_sc.roster = UnitTable::intern(&defs);
        place(&mut s_sc, 0, Unit::slot(0), c_killer);
        place(&mut s_sc, 1, Unit::slot(1), c_sticky);
        {
            let sp = s_sc.spells.as_deref_mut().unwrap();
            sp.blockades[1] |= bit(blk_cell);
            sp.unit_durs[c_sticky as usize].apply_spell(&est_st, SpellId::SoulCatcher);
            sp.refresh_has_any_dur();
        }
        let q_sc = Query {
            fate: vec![Fate::Unsummon],
            dest: vec![DestCommit::At(c_killer)],
        };
        let ctx_sc = TerrainClearCtx::new(&s_sc);
        let root_sc = ctx_sc.root_for_mask(0);
        assert!(
            static_terrain_necessary_reject(&root_sc, &q_sc).is_none(),
            "SoulCatcher enemy with damage killer must not be false-rejected for Fate::Unsummon"
        );

        // (c) `CriticalHit` enemy (`def = 4`, `crit_stacks = 1`) killed by single `atk = 2` unit (`2 * 2 = 4`)!
        let mut s_cr = make_w3_state(FULL_46_SPELL_MASK, &[], 0, 0);
        let mut defs_cr = [UnitDef::EMPTY; 24];
        defs_cr[0] = UnitDef::new(2, 1, 2, 2, 1, 1, false, false, false, false); // atk 2
        defs_cr[1] = UnitDef::new(2, 1, 1, 4, 1, 1, false, false, false, false); // def 4
        s_cr.roster = UnitTable::intern(&defs_cr);
        place(&mut s_cr, 0, Unit::slot(0), c_killer);
        place(&mut s_cr, 1, Unit::slot(1), c_sticky);
        {
            let sp = s_cr.spells.as_deref_mut().unwrap();
            sp.blockades[1] |= bit(blk_cell);
            sp.crit_stacks[c_sticky as usize] = 1;
        }
        let q_cr = Query {
            fate: vec![Fate::Kill],
            dest: vec![DestCommit::At(c_killer)],
        };
        let ctx_cr = TerrainClearCtx::new(&s_cr);
        let root_cr = ctx_cr.root_for_mask(0);
        assert!(
            static_terrain_necessary_reject(&root_cr, &q_cr).is_none(),
            "CriticalHit 2x damage must not be false-rejected in static_terrain_necessary_reject"
        );
    }

    /// `X2` regression: `realize_combat_with_cspell` must test per-step `advance_mask` (`0..(1<<k)`):
    /// - `reloc_0` (`Firestorm`) MUST fire at `t = 0` (`advance = false` on step 0) before its sole
    ///   anchor `u0` walks away from `dst_0`;
    /// - `reloc_1` (`Flood`) IS legal at `t = 0` onto `dst_1`, yet `u1` MUST cross `dst_1` FIRST
    ///   (`advance = true` on step 1) before `reloc_1` places `Flood` onto `dst_1`!
    #[test]
    fn x2_realize_combat_with_cspell_mixed_per_step_advance_mask() {
        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Firestorm, 1), (SpellId::Flood, 1)],
            4,
            0,
        );
        // Component A: `u0` (ground, def=2, spd=2) at `a0` -> moves to `a2` across `a1` (`Firestorm`!),
        // with `dst_0` adjacent ONLY to `a0` (so `reloc_0` MUST fire at `t=0` before `u0` leaves `a0`!).
        // Component B: `u1` (ground, def=2, spd=2) at `b0` -> moves `b0 -> dst_1 -> b2` across `dst_1`
        // (and `b2` is blocked by `Flood`? No: `u2` at `b_anc` is adjacent to `dst_1`, and `Flood` sits
        // on `c_old` while `dst_1` is the corridor hex between `b0` and `b2`!).
        let a0 = idx(1, 1);
        let a1 = idx(2, 1);
        let a2 = idx(3, 1);
        let dst0 = idx(0, 1); // adj ONLY to a0 in Component A!
        let b0 = idx(1, 5);
        let dst1 = idx(2, 5); // corridor hex between b0 and b2!
        let b2 = idx(3, 5);
        let b_anc = idx(2, 4); // stationary anchor adj to dst1 (dist(b_anc, dst1) == 1)
        let flood_old = idx(5, 5);
        assert_eq!(dist(dst0, a0), 1);
        assert_eq!(dist(a0, a1), 1);
        assert_eq!(dist(a1, a2), 1);
        assert_eq!(dist(b0, dst1), 1);
        assert_eq!(dist(dst1, b2), 1);
        assert_eq!(dist(b_anc, dst1), 1);
        // Surround everything else with water so `b0 -> dst1 -> b2` is the ONLY path!
        let land = bit(dst0)
            | bit(a0)
            | bit(a1)
            | bit(a2)
            | bit(b0)
            | bit(dst1)
            | bit(b2)
            | bit(b_anc)
            | bit(flood_old);
        s.water = FULL & !land;

        place(&mut s, 0, Unit::SERPENT, a0); // u0: spd 2, def 2 (!Firestorm)
        place(&mut s, 0, Unit::SERPENT, b0); // u1: spd 2, def 2 (!Flood)
        place(&mut s, 0, Unit::ZOMBIE, b_anc); // u2: stays at b_anc to anchor reloc_1 onto dst1
        set_terrain(&mut s, TerrainKind::Firestorm, a1);
        set_terrain(&mut s, TerrainKind::Flood, flood_old);

        let mut spec = TurnSpec::empty();
        spec.moves[a0 as usize] = offset_index(a0, a2).unwrap();
        spec.moves[b0 as usize] = offset_index(b0, b2).unwrap();
        // `reloc_0`: Firestorm `a1 -> dst0` (anchor `a0` — MUST run BEFORE `u0` leaves `a0`!).
        let _ = spec.spells.push_cs_terrain_op(TerrainOp::new(
            TerrainKind::Firestorm,
            TERRAIN_OP_SPELL,
            dst0,
            a0,
        ));
        // `reloc_1`: Flood `flood_old -> dst1` (anchor `b_anc` — ALREADY legal at `t=0`, but MUST
        // run AFTER `u1` crosses `dst1` to `b2`, otherwise `Flood` blocks `u1`!).
        let _ = spec.spells.push_cs_terrain_op(TerrainOp::new(
            TerrainKind::Flood,
            TERRAIN_OP_SPELL,
            dst1,
            b_anc,
        ));

        let (end, acts) = realize_combat_with_cspell(&s, &spec)
            .expect("X2: mixed per-step advance_mask must succeed");
        let end_check = assert_legal_replay(&s, &acts);
        assert_eq!(end_check.piece_at(a2), Some((0, Unit::SERPENT)));
        assert_eq!(end_check.piece_at(b2), Some((0, Unit::SERPENT)));
        assert_eq!(end.terrain_at(dst0), Some(TerrainKind::Firestorm));
        assert_eq!(end.terrain_at(dst1), Some(TerrainKind::Flood));
    }

    /// `X3` regression: best-effort `realize` (`pcb_mode == 0`) with cyclic/invalid `end_terrain_ops`
    /// MUST still execute `unit_durs`, `discards`, and `PickSpell` so final `EndPhase` is 100% legal,
    /// while strict `apply_end_durations_and_settlement(..., None, ...)` still returns `Err`.
    #[test]
    fn x3_realize_spells_best_effort_invalid_end_terrain_still_picks_offer() {
        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Shield, 1), (SpellId::Firestorm, 1), (SpellId::Flood, 1)],
            2,
            0,
        );
        let n0 = idx(2, 2);
        let u0 = idx(3, 2);
        let n1 = idx(6, 6);
        let h1 = idx(2, 3);
        let h2 = idx(3, 3);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 0, Unit::ZOMBIE, u0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        set_terrain(&mut s, TerrainKind::Firestorm, h1);
        set_terrain(&mut s, TerrainKind::Flood, h2);
        s.spells.as_deref_mut().unwrap().cold_mut().offered =
            Some(OfferPool::from_pair(SpellId::Shield, SpellId::Nerf));

        let mut spec = TurnSpec::empty();
        // Cyclic `end_terrain_ops` (`Firestorm: h1->h2`, `Flood: h2->h1`):
        let _ = spec.spells.push_end_terrain_op(TerrainOp::new(
            TerrainKind::Firestorm,
            TERRAIN_OP_SPELL,
            h2,
            n0,
        ));
        let _ = spec.spells.push_end_terrain_op(TerrainOp::new(
            TerrainKind::Flood,
            TERRAIN_OP_SPELL,
            h1,
            u0,
        ));
        let _ = spec.spells.push_dur(DurCast::new(SpellId::Shield, u0));
        spec.spells.pick_offer = 1;

        // 1. Strict mode (`out = None`, used by `realize_pcb_turn`) rejects cyclic `end_terrain_ops`!
        let mut s_strict = s.clone();
        s_strict.phase = PHASE_SPAWN;
        assert!(apply_end_durations_and_settlement(&mut s_strict, &spec.spells, None, None).is_err());

        // 2. Best-effort `realize` (`pcb_mode = 0`) STILL executes `Shield` + `PickSpell` + legal `EndPhase`!
        let r = realize(&s, &spec);
        let end = assert_legal_replay(&s, &r.actions);
        assert_eq!(end.side, 1, "turn must close cleanly with legal EndPhase");
        assert!(r
            .actions
            .iter()
            .any(|m| matches!(m, MinionsMove::PickSpell { idx: 0 })));
        assert!(r.actions.iter().any(|m| {
            matches!(
                m,
                MinionsMove::CastSpell {
                    spell: SpellId::Shield,
                    ..
                }
            )
        }));
    }

    /// Verify `TERRAIN_SPELL_SAT_CACHE` / `TERRAIN_PURE_SAT_CACHE` isolation: probing >32 distinct
    /// modified post-terrain boards inside `TerrainSolveGuard` NEVER evicts the turn's root
    /// `SPELL_SAT_CACHE` or `PURE_SAT_CACHE` entries, and read-through reuses root entries with
    /// zero extra CaDiCaL builds.
    #[test]
    fn terrain_sat_cache_isolation_never_evicts_main_root() {
        clear_sat_lru_caches();
        let mut s_root = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Fester, 1), (SpellId::Normalize, 1)],
            2,
            0,
        );
        place(&mut s_root, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_root, 0, Unit::ZOMBIE, idx(2, 2));
        place(&mut s_root, 1, Unit::NECROMANCER, idx(7, 7));
        place(&mut s_root, 1, Unit::ZOMBIE, idx(3, 2));

        let _ = spell_sat_complete(&s_root, &[]);
        let _ = pure_sat_complete(&s_root, &[]);
        assert!(main_spell_sat_cache_contains(&s_root));
        assert!(main_pure_sat_cache_contains(&s_root));

        // Probe 40 distinct modified boards (> SAT_LRU_CAP=32) inside `TerrainSolveGuard`.
        {
            let _tg = TerrainSolveGuard::enter();
            let builds_root_before = sat_solver_builds();
            let _ = spell_sat_complete(&s_root, &[]);
            let _ = pure_sat_complete(&s_root, &[]);
            assert_eq!(
                sat_solver_builds(),
                builds_root_before,
                "read-through hit on root must construct 0 CaDiCaL solvers"
            );

            let mut probed = 0usize;
            for c in 0..NUM_CELLS as u8 {
                if s_root.cells[c as usize] != 0 || has(s_root.water | s_root.graveyards, c) {
                    continue;
                }
                let mut s_mod = s_root.clone();
                set_terrain(&mut s_mod, TerrainKind::Flood, c);
                let _ = spell_sat_complete(&s_mod, &[]);
                let _ = pure_sat_complete(&s_mod, &[]);
                probed += 1;
                if probed >= 40 {
                    break;
                }
            }
            assert!(probed >= 40);
        }

        assert!(
            main_spell_sat_cache_contains(&s_root),
            "terrain_solve must never evict main SPELL_SAT_CACHE root"
        );
        assert!(
            main_pure_sat_cache_contains(&s_root),
            "terrain_solve must never evict main PURE_SAT_CACHE root"
        );
        let builds_after = sat_solver_builds();
        let _ = spell_sat_complete(&s_root, &[]);
        let _ = pure_sat_complete(&s_root, &[]);
        assert_eq!(
            sat_solver_builds(),
            builds_after,
            "main root solvers must still hit with 0 rebuilds after 40 terrain probes"
        );
    }

    /// Verify `relevant_combat_terrain_mask` filters out distant/allowed terrains and
    /// `combat_decide_with_terrain_cleared_only` accepts clearing a relevant blocking terrain.
    #[test]
    fn relevant_terrain_mask_and_cleared_only_exact() {
        let mut s = make_w3_state(
            WAVE3_SPELL_MASK,
            &[(SpellId::Normalize, 1)],
            0,
            0,
        );
        let n0 = idx(0, 0);
        let u0 = idx(2, 2);
        let h_block = idx(3, 2);
        let h_far = idx(9, 9);
        let n1 = idx(7, 7);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 0, Unit::ZOMBIE, u0); // speed 1, non-flying -> blocked by Flood at h_block
        place(&mut s, 1, Unit::NECROMANCER, n1);
        set_terrain(&mut s, TerrainKind::Flood, h_block);
        set_terrain(&mut s, TerrainKind::Firestorm, h_far);

        let rel = relevant_combat_terrain_mask(&s);
        assert_eq!(
            rel,
            1u8 << TerrainKind::Flood.index(),
            "only reachable blocking Flood should be relevant, not distant Firestorm"
        );

        let ctx = TerrainClearCtx::new(&s);
        assert_eq!(ctx.base_relevant_terrains, rel);
        let root0 = ctx.root_for_mask(0);
        let mut dest = vec![DestCommit::Open; root0.friends.len()];
        for (fi, f) in root0.friends.iter().enumerate() {
            if f.cell == u0 {
                dest[fi] = DestCommit::At(h_block);
            }
        }
        let q = Query {
            fate: vec![Fate::Stay; root0.enemies.len()],
            dest,
        };
        match combat_decide_with_terrain_cleared_only(&ctx, &q) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(_),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
            }
            other => panic!("expected Accept with cleared Flood schedule, got {other:?}"),
        }

        // Remove Flood -> only distant Firestorm remains -> relevant mask must be 0.
        let s_no_flood = clear_mask_state(&s, 1u8 << TerrainKind::Flood.index());
        assert_eq!(relevant_combat_terrain_mask(&s_no_flood), 0);
    }

    /// Regression for Carbon-3 `#219` soundness counterexample:
    /// Friendly native-`Flood` unit `u_flood` at `(9, 9)` (`def = 4 >= 4` -> `Firestorm.allows == true`)
    /// is surrounded by water except `(8, 8)` which holds `Firestorm`. Friendly native-`Firestorm`
    /// unit `u_fire` at `(0, 9)` is surrounded by water except plain hex `(1, 9)`. Across the board,
    /// friendly Zombie `u0` at `(2, 2)` is blocked by `Flood` at `(2, 3)`. Empty hand, `mana = 0`.
    /// `u_fire` cannot relocate `Flood`, and `u_flood` cannot relocate `Flood` onto `(8, 8)` while
    /// `Firestorm` occupies it. Unique legal schedule (`mask = bit(Flood) | bit(Firestorm)`):
    /// `SpawnTerrain(Firestorm, u_fire, (1,9))` -> `SpawnTerrain(Flood, u_flood, (8,8))` -> `Move(u0, (2,3))`.
    /// `try_cleared_masks` MUST NOT prune `mask = bit(Flood) | bit(Firestorm)`!
    #[test]
    fn reloc_vacate_nonblocking_terrain_is_not_pruned() {
        let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0);
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 1, 1, 4, 1, 1, false, false, false, false)
            .with_terrain(TerrainKind::Flood);
        defs[1] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false)
            .with_terrain(TerrainKind::Firestorm);
        s.roster = UnitTable::intern(&defs);

        let u_flood = idx(9, 9);
        let h_fire = idx(9, 8);
        let u_fire = idx(0, 9);
        let h_plain = idx(1, 9);
        let u0 = idx(2, 2);
        let h_flood = idx(2, 3);
        let n0 = idx(5, 9);
        let n1 = idx(5, 5);
        assert_eq!(dist(u_flood, h_fire), 1);
        assert_eq!(dist(u_fire, h_plain), 1);
        assert_eq!(dist(u0, h_flood), 1);

        let keep_land = bit(u_flood)
            | bit(h_fire)
            | bit(u_fire)
            | bit(h_plain)
            | bit(u0)
            | bit(h_flood)
            | bit(n0)
            | bit(n1);
        s.water = FULL & !keep_land;

        place(&mut s, 0, Unit::slot(0), u_flood);
        place(&mut s, 0, Unit::slot(1), u_fire);
        place(&mut s, 0, Unit::ZOMBIE, u0);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        set_terrain(&mut s, TerrainKind::Firestorm, h_fire);
        set_terrain(&mut s, TerrainKind::Flood, h_flood);

        let m_flood = 1u8 << TerrainKind::Flood.index();
        let m_fire = 1u8 << TerrainKind::Firestorm.index();
        // `Firestorm` does NOT block `u_flood` (`def = 4 >= 4`), so `combat_rel` only has `Flood`,
        // while `clear_rel` MUST include BOTH `Flood` and `Firestorm`!
        assert_eq!(relevant_combat_terrain_mask(&s), m_flood);
        let ctx = TerrainClearCtx::new(&s);
        assert_eq!(ctx.base_relevant_terrains, m_flood);
        assert_eq!(ctx.base_clear_relevant_terrains, m_flood | m_fire);

        let root0 = ctx.root_for_mask(0);
        let mut dest = vec![DestCommit::Open; root0.friends.len()];
        for (fi, f) in root0.friends.iter().enumerate() {
            if f.cell == u0 {
                dest[fi] = DestCommit::At(h_flood);
            }
        }
        let q = Query {
            fate: vec![Fate::Stay; root0.enemies.len()],
            dest,
        };
        match combat_decide_with_terrain_cleared_only(&ctx, &q) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(
                    mask,
                    m_flood | m_fire,
                    "must accept clearing both Flood and vacating Firestorm"
                );
                assert!(verify_actions_legal(&s, &sched.actions));
            }
            other => panic!("Carbon-3 #219 counterexample must Accept with mask=Flood|Firestorm, got {other:?}"),
        }
    }

    /// Wave-14 Fix 14B.2 (`#515`, `#516`, `#404` Opus Guardrail 2):
    /// Verify `root_sat_key`-tagged `TERRAIN_*_SAT_CACHE` keeps multiple
    /// concurrent game roots hot simultaneously without wiping on root switch while
    /// preserving exact `root_sat_key` isolation across:
    /// - sibling worlds differing ONLY in opponent's private hand (same tag -> warm hit),
    /// - switching to another root `ctx_b` or rotated `side == 1` (isolated tag, root A stays hot!).
    #[test]
    fn terrain_sat_cache_root_sync_preserves_same_turn_and_clears_on_root_change() {
        clear_sat_lru_caches();

        let mut s_a = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Fester, 1), (SpellId::Normalize, 1)],
            2,
            0,
        );
        place(&mut s_a, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_a, 0, Unit::ZOMBIE, idx(2, 2));
        place(&mut s_a, 1, Unit::NECROMANCER, idx(7, 7));
        place(&mut s_a, 1, Unit::ZOMBIE, idx(3, 2));
        set_terrain(&mut s_a, TerrainKind::Flood, idx(2, 3));

        // Seed main caches so we also verify terrain solves NEVER evict main LRU entries.
        let _ = pure_sat_complete(&s_a, &[]);
        let _ = spell_sat_complete(&s_a, &[]);
        assert!(main_pure_sat_cache_contains(&s_a));
        assert!(main_spell_sat_cache_contains(&s_a));

        let ctx_a = TerrainClearCtx::new(&s_a);
        let root_a = ctx_a.root_for_mask(0);
        let q_stay_a = Query {
            fate: vec![Fate::Stay; root_a.enemies.len()],
            dest: vec![DestCommit::Open; root_a.friends.len()],
        };
        let _ = combat_decide_with_terrain(&ctx_a, &q_stay_a);

        // Populate both TERRAIN_PURE_SAT_CACHE and TERRAIN_SPELL_SAT_CACHE under root A.
        let mut s_mod = s_a.clone();
        set_terrain(&mut s_mod, TerrainKind::Flood, idx(4, 4));
        {
            let _tg = TerrainSolveGuard::enter_with_root(ctx_a.root_sat_key);
            let _ = pure_sat_complete(&s_mod, &[]);
            let _ = spell_sat_complete(&s_mod, &[]);
        }
        let (_, _, tp1, ts1) = sat_lru_lens();
        assert_eq!(tp1, 1);
        assert_eq!(ts1, 1);
        assert!(tp1 <= TERRAIN_PURE_SAT_LRU_CAP && ts1 <= TERRAIN_SPELL_SAT_LRU_CAP);

        // 1. Sibling world differing ONLY in enemy hidden hand shares the exact same `root_sat_key`:
        //    switching between sibling world / cleared_only hits warm with 0 new builds!
        let mut s_a_sibling = s_a.clone();
        s_a_sibling
            .spells
            .as_deref_mut()
            .unwrap()
            .cold_mut()
            .hands[1][SpellId::Stumble.index()] = 2;
        let ctx_a_sibling = TerrainClearCtx::new(&s_a_sibling);
        assert_eq!(ctx_a_sibling.root_sat_key, ctx_a.root_sat_key);
        let _ = combat_decide_with_terrain(&ctx_a_sibling, &q_stay_a);
        let _ = combat_decide_with_terrain_cleared_only(&ctx_a, &q_stay_a);
        assert_eq!(sat_lru_lens().2, 1, "same root + sibling world must keep TERRAIN_PURE_SAT_CACHE");
        assert_eq!(sat_lru_lens().3, 1, "same root + sibling world must keep TERRAIN_SPELL_SAT_CACHE");

        let builds_before_hit = sat_solver_builds();
        {
            let _tg = TerrainSolveGuard::enter_with_root(ctx_a_sibling.root_sat_key);
            let _ = pure_sat_complete(&s_mod, &[]);
            let _ = spell_sat_complete(&s_mod, &[]);
        }
        assert_eq!(
            sat_solver_builds(),
            builds_before_hit,
            "same turn root must hit warm terrain LRU with 0 new CaDiCaL builds"
        );

        // 2. Switching to different root `ctx_b` and rotated `side == 1` (`ctx_rot`) keeps root A hot
        //    while isolating `ctx_b` and `ctx_rot` under their own `root_sat_key` tags!
        let mut s_b = s_a.clone();
        s_b.cells[idx(2, 2) as usize] = 0;
        place(&mut s_b, 0, Unit::ZOMBIE, idx(2, 1));
        let ctx_b = TerrainClearCtx::new(&s_b);
        assert_ne!(ctx_b.root_sat_key, ctx_a.root_sat_key);
        let root_b = ctx_b.root_for_mask(0);
        let q_stay_b = Query {
            fate: vec![Fate::Stay; root_b.enemies.len()],
            dest: vec![DestCommit::Open; root_b.friends.len()],
        };
        let _ = combat_decide_with_terrain(&ctx_b, &q_stay_b);
        {
            let _tg = TerrainSolveGuard::enter_with_root(ctx_b.root_sat_key);
            assert!(
                !has_cached_pure_sat(&s_mod),
                "ctx_b must NOT hit ctx_a's tagged terrain cache entry"
            );
            let _ = pure_sat_complete(&s_mod, &[]);
            let _ = spell_sat_complete(&s_mod, &[]);
        }
        assert_eq!(sat_lru_lens().2, 2);
        assert_eq!(sat_lru_lens().3, 2);

        let s_rot = s_b.rotated();
        assert_eq!(s_rot.side, 1);
        let ctx_rot = TerrainClearCtx::new(&s_rot);
        assert_ne!(ctx_rot.root_sat_key, ctx_b.root_sat_key);
        let root_rot = ctx_rot.root_for_mask(0);
        let q_stay_rot = Query {
            fate: vec![Fate::Stay; root_rot.enemies.len()],
            dest: vec![DestCommit::Open; root_rot.friends.len()],
        };
        let _ = combat_decide_with_terrain(&ctx_rot, &q_stay_rot);

        // Returning to root A (`ctx_a`) MUST still hit warm with 0 new builds!
        let builds_return_a = sat_solver_builds();
        {
            let _tg = TerrainSolveGuard::enter_with_root(ctx_a.root_sat_key);
            assert!(has_cached_pure_sat(&s_mod));
            assert!(has_cached_spell_sat(&s_mod));
            let _ = pure_sat_complete(&s_mod, &[]);
            let _ = spell_sat_complete(&s_mod, &[]);
        }
        assert_eq!(
            sat_solver_builds(),
            builds_return_a,
            "returning to root A after root B / side=1 switches must hit warm terrain LRU with 0 builds"
        );

        // Main turn-root caches must remain untouched across all terrain root switches.
        assert!(main_pure_sat_cache_contains(&s_a));
        assert!(main_spell_sat_cache_contains(&s_a));
    }

    struct ResetTestCapGuard;
    impl Drop for ResetTestCapGuard {
        fn drop(&mut self) {
            TEST_COLD_SAT_CAP.with(|c| c.set(None));
        }
    }

    /// Verify `MAX_TERRAIN_COLD_SAT_BUILDS` applies ONLY to partial (`has_open`) queries (returning
    /// tri-state `Unknown`/`Undecided` and NEVER false-rejecting), while complete (`!has_open`)
    /// queries bypass `ColdSatBudget` so `sat_fallback == 0` and `finish_moves_fail == 0`, AND
    /// pure-Rust `direct_spell_dp` avoids cold CaDiCaL builds on post-terrain combat.
    #[test]
    fn terrain_cold_sat_cap_partial_only_and_complete_zero_sat_fallback() {
        clear_sat_lru_caches();
        let sat_fb_before = exact_sat_fallback_count();
        let fm_fail_before = finish_moves_fail_count();

        // Construct a genuinely FEASIBLE board with ZERO combat spells and ZERO disp spells
        // (`Normalize` + `Flood` only, plus `Earthquake` far away), where a ground mover needs
        // `Flood` cleared AND post-terrain combat requires a non-trivial move-attack-exile relay
        // (`b=(2,2)->d=(2,1)`, `f_ex=(3,2)->b->kill(1,2)->exile`, `f_3=(2,3)->b`) that greedy
        // `attack_part_combat_only_fast` fails on!
        let mut s = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Normalize, 2)],
            2,
            0,
        );
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let h_flood = idx(1, 0);
        let h_eq = idx(4, 0);
        let f_mover = idx(0, 1);
        let d = idx(2, 1);
        let b = idx(2, 2);
        let a = idx(3, 2);
        let e_cell = idx(2, 3);
        let e_tgt = idx(1, 2);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, f_mover);
        place(&mut s, 0, Unit::ZOMBIE, b);
        place(&mut s, 0, Unit::SKELETON, a);
        place(&mut s, 0, Unit::ZOMBIE, e_cell);
        place(&mut s, 1, Unit::GHOST, e_tgt);
        set_terrain(&mut s, TerrainKind::Flood, h_flood);
        set_terrain(&mut s, TerrainKind::Earthquake, h_eq);

        let mut spec = TurnSpec::empty();
        spec.targets[e_tgt as usize] = TARGET_KILL;
        spec.moves[n0 as usize] = 0;
        spec.moves[f_mover as usize] = offset_index(f_mover, h_flood).unwrap();
        spec.moves[b as usize] = offset_index(b, d).unwrap();
        spec.moves[a as usize] = MOVE_EXILE;
        spec.moves[e_cell as usize] = offset_index(e_cell, b).unwrap();

        let ctx = TerrainClearCtx::new(&s);
        let root0 = ctx.root_for_mask(0);
        let mut dest = vec![DestCommit::Open; root0.friends.len()];
        for (fi, f) in root0.friends.iter().enumerate() {
            let k = spec.moves[f.cell as usize];
            dest[fi] = if k == MOVE_EXILE {
                DestCommit::Exiled
            } else if k == 0 || k == NO_MOVE {
                DestCommit::At(f.cell)
            } else {
                let dst = match f.cell {
                    c if c == f_mover => h_flood,
                    c if c == b => d,
                    c if c == e_cell => b,
                    c => c,
                };
                DestCommit::At(dst)
            };
        }
        let mut fate = vec![Fate::Stay; root0.enemies.len()];
        for (ei, e) in root0.enemies.iter().enumerate() {
            if e.cell == e_tgt {
                fate[ei] = Fate::Kill;
            }
        }
        let q = Query {
            fate,
            dest,
        };
        assert!(!root0.has_combat_spells && !root0.has_disp_spells);
        assert!(q.dest.iter().all(|d| !matches!(d, DestCommit::Open)));
        assert!(q.fate.iter().all(|f| !matches!(f, Fate::Open)));

        // Second feasible board requiring spell-assisted combat after clearing Flood
        // (Warg atk 1 + Fester 1 = 2 against pre-damaged Ghost def 4 - 2 = 2, while ground Zombie crosses Flood).
        let mut s_sp = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Normalize, 1), (SpellId::Fester, 1)],
            2,
            0,
        );
        place(&mut s_sp, 0, Unit::NECROMANCER, n0);
        place(&mut s_sp, 1, Unit::NECROMANCER, n1);
        place(&mut s_sp, 0, Unit::ZOMBIE, f_mover);
        place(&mut s_sp, 0, Unit::WARG, idx(4, 4));
        place(&mut s_sp, 1, Unit::GHOST, idx(4, 5));
        s_sp.set_damage_on(idx(4, 5), 2);
        set_terrain(&mut s_sp, TerrainKind::Flood, h_flood);
        set_terrain(&mut s_sp, TerrainKind::Earthquake, idx(8, 8));

        let ctx_sp = TerrainClearCtx::new(&s_sp);
        let root_sp = ctx_sp.root_for_mask(0);
        let mut dest_sp = vec![DestCommit::Open; root_sp.friends.len()];
        let mut dest_sp_partial = vec![DestCommit::Open; root_sp.friends.len()];
        for (fi, f) in root_sp.friends.iter().enumerate() {
            if f.cell == f_mover {
                dest_sp[fi] = DestCommit::At(h_flood);
                dest_sp_partial[fi] = DestCommit::At(h_flood);
            } else {
                dest_sp[fi] = DestCommit::At(f.cell);
                // Keep Necromancer open in `q_sp_partial` so `query_has_open == true`.
                dest_sp_partial[fi] = if f.cell == n0 {
                    DestCommit::Open
                } else {
                    DestCommit::At(f.cell)
                };
            }
        }
        let mut fate_sp = vec![Fate::Stay; root_sp.enemies.len()];
        for (ei, e) in root_sp.enemies.iter().enumerate() {
            if e.cell == idx(4, 5) {
                fate_sp[ei] = Fate::Kill;
            }
        }
        let q_sp = Query {
            fate: fate_sp.clone(),
            dest: dest_sp,
        };
        let q_sp_partial = Query {
            fate: fate_sp,
            dest: dest_sp_partial,
        };
        let mut spec_sp = TurnSpec::empty();
        spec_sp.moves[n0 as usize] = 0;
        spec_sp.moves[f_mover as usize] = offset_index(f_mover, h_flood).unwrap();
        spec_sp.moves[idx(4, 4) as usize] = 0;
        spec_sp.targets[idx(4, 5) as usize] = TARGET_KILL;

        // 1. With Wave-9 direct_spell_dp routing and `cap = 0` on cold caches:
        //    (a) Direct-DP-solvable partial query `q_sp_partial` resolves directly to `Found` /
        //        `Accept` with 0 CaDiCaL builds!
        //    (b) COMPLETE queries (`!has_open`) MUST bypass ColdSatBudget -> `Accept` / `Found`,
        //        AND `attack_part` MUST succeed with 0 `sat_fallback`!
        clear_sat_lru_caches();
        {
            let _reset = ResetTestCapGuard;
            TEST_COLD_SAT_CAP.with(|c| c.set(Some(0)));
            let builds_0 = sat_solver_builds();
            let reloc_partial = has_valid_reloc_schedule_tri(
                &s_sp,
                Some(&q_sp_partial),
                &spec_sp,
                1u8 << TerrainKind::Flood.index(),
            );
            assert!(
                matches!(reloc_partial, RelocScheduleVerdict::Found(_)),
                "direct-DP solvable partial query must resolve to Found with 0 SAT builds, got {reloc_partial:?}"
            );
            assert_eq!(
                sat_solver_builds(),
                builds_0,
                "cap=0 on partial query must construct 0 CaDiCaL solvers"
            );

            match combat_decide_with_terrain(&ctx_sp, &q_sp_partial) {
                TerrainCombatVerdict::Accept {
                    mask,
                    schedule: Some(sched),
                    ..
                } => {
                    assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                    assert!(verify_actions_legal(&s_sp, &sched.actions));
                }
                other => panic!(
                    "direct-DP solvable partial query must Accept with 0 SAT builds, got {other:?}"
                ),
            }
            assert_eq!(
                sat_solver_builds(),
                builds_0,
                "cap=0 partial combat_decide_with_terrain must construct 0 CaDiCaL solvers"
            );

            // Complete queries MUST bypass ColdSatBudget even when cap=0!
            let reloc_complete = has_valid_reloc_schedule_tri(
                &s_sp,
                Some(&q_sp),
                &spec_sp,
                1u8 << TerrainKind::Flood.index(),
            );
            assert!(
                matches!(reloc_complete, RelocScheduleVerdict::Found(_)),
                "complete query must bypass ColdSatBudget cap=0, got {reloc_complete:?}"
            );
            // Both `realize_combat_with_pure_sat` (0-spell refute) and `realize_combat_with_spells_sat`
            // (Fester witness) run through pure-Rust `direct_spell_dp`, constructing 0 CaDiCaL solvers!
            assert_eq!(
                sat_solver_builds(),
                builds_0,
                "pure-Rust direct_spell_dp front-end should solve s_sp with 0 CaDiCaL builds"
            );

            match combat_decide_with_terrain(&ctx_sp, &q_sp) {
                TerrainCombatVerdict::Accept {
                    mask,
                    schedule: Some(sched),
                    ..
                } => {
                    assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                    assert!(verify_actions_legal(&s_sp, &sched.actions));
                }
                other => panic!("complete q_sp must Accept even under cap=0, got {other:?}"),
            }

            match combat_decide_with_terrain(&ctx, &q) {
                TerrainCombatVerdict::Accept {
                    mask,
                    schedule: Some(sched),
                    ..
                } => {
                    assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                    assert!(verify_actions_legal(&s, &sched.actions));
                }
                other => panic!("complete q must Accept even under cap=0, got {other:?}"),
            }

            // End-to-end `attack_part` -> `exact_complete` -> `combat_check` on
            // complete terrain queries MUST succeed with ZERO `sat_fallback`!
            assert!(
                attack_part(&s_sp, &spec_sp).is_some(),
                "attack_part must realize complete terrain+spell spec"
            );
            assert!(
                attack_part(&s, &spec).is_some(),
                "attack_part must realize complete terrain+exile spec"
            );
        }

        // 2. With default `MAX_TERRAIN_COLD_SAT_BUILDS` (0): partial query `q_sp_partial` STILL
        //    accepts via pure-Rust `direct_spell_dp` with 0 CaDiCaL builds!
        clear_sat_lru_caches();
        let builds_before_norm = sat_solver_builds();
        match combat_decide_with_terrain(&ctx_sp, &q_sp_partial) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(verify_actions_legal(&s_sp, &sched.actions));
            }
            other => panic!("expected Accept under default cap on q_sp_partial, got {other:?}"),
        }
        let builds_used_sp = sat_solver_builds() - builds_before_norm;
        assert_eq!(
            builds_used_sp, MAX_TERRAIN_COLD_SAT_BUILDS,
            "q_sp_partial must construct 0 CaDiCaL solvers (MAX_TERRAIN_COLD_SAT_BUILDS={MAX_TERRAIN_COLD_SAT_BUILDS}), built {builds_used_sp}"
        );

        assert_eq!(exact_sat_fallback_count(), sat_fb_before, "0 sat_fallback");
        assert_eq!(finish_moves_fail_count(), fm_fail_before, "0 finish_moves_fail");
    }

    /// Wave-9 regression (`#352` Item 3, `#357` Guardrail 2):
    /// 1. On a multi-mask partial terrain query (3 clearable terrains = 8 masks) where
    ///    `direct_spell_dp::try_solve_direct` returns `EscalateToSat`, `combat_decide_with_terrain`
    ///    MUST return `TerrainCombatVerdict::Undecided(_)` (NEVER `Reject`) with **`0` C++ `TurnSat`
    ///    builds** (`sat_solver_builds` delta == 0).
    /// 2. On the corresponding COMPLETE query (`!has_open`), `combat_decide_with_terrain` and
    ///    `attack_part_exile` MUST still realize the legal turn via SAT fallback with `0`
    ///    `finish_moves_fail` and `0` `sat_fallback`.
    #[test]
    fn wave9_multi_mask_partial_escalate_zero_turnsat_builds() {
        clear_sat_lru_caches();
        let sat_fb_before = exact_sat_fallback_count();
        let fm_fail_before = finish_moves_fail_count();

        // 3 clearable terrains (Flood, Earthquake, Firestorm -> 8 masks) + 2x Sunder + Normalize x2.
        // Two pre-damaged Ghosts (def 4, dmg 1 -> need 3 dmg each) at `e_a=(4,5)` and `e_b=(5,4)`,
        // flanked by two Wargs (atk 1 each) at `f_atk1=(4,4)` and `f_atk2=(5,5)`:
        // - `f_atk1` attacks `e_a` (1 dmg -> 2) and `Sunder(f_atk1, e_b)` (2 dmg),
        // - `f_atk2` attacks `e_b` (1 dmg -> 4, kills `e_b`) and `Sunder(f_atk2, e_a)` (2 dmg -> 4, kills `e_a`).
        // Needs TWO B3 `Sunder` casts so single-B3 `direct_spell_dp::try_solve_direct` escalates
        // (`EscalateToSat`), while `TurnSat::new_with_spells` realizes the complete query cleanly!
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let h_flood = idx(1, 0);
        let h_eq = idx(8, 8);
        let h_fs = idx(7, 8);
        let f_mover = idx(0, 1);
        let f_atk1 = idx(4, 4);
        let f_atk2 = idx(5, 5);
        let f_atk3 = idx(2, 4);
        let f_atk4 = idx(3, 5);
        let e_a = idx(4, 5);
        let e_b = idx(5, 4);
        let e_c = idx(2, 5);
        let e_d = idx(3, 4);

        let mut s = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Normalize, 2), (SpellId::Sunder, 4)],
            12,
            0,
        );
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, f_mover);
        place(&mut s, 0, Unit::WARG, f_atk1);
        place(&mut s, 0, Unit::WARG, f_atk2);
        place(&mut s, 0, Unit::WARG, f_atk3);
        place(&mut s, 0, Unit::WARG, f_atk4);
        place(&mut s, 1, Unit::GHOST, e_a);
        place(&mut s, 1, Unit::GHOST, e_b);
        place(&mut s, 1, Unit::GHOST, e_c);
        place(&mut s, 1, Unit::GHOST, e_d);
        s.set_damage_on(e_a, 1);
        s.set_damage_on(e_b, 1);
        s.set_damage_on(e_c, 1);
        s.set_damage_on(e_d, 1);
        set_terrain(&mut s, TerrainKind::Flood, h_flood);
        set_terrain(&mut s, TerrainKind::Earthquake, h_eq);
        set_terrain(&mut s, TerrainKind::Firestorm, h_fs);

        // Verify precondition: on the Flood-cleared mask, `direct_spell_dp::try_solve_direct`
        // returns `DirectResult::EscalateToSat` on the partial query (`4x Sunder > B3_WITNESS_MAX_DEPTH=3`)!
        let s_cleared = clear_mask_state(&s, 1u8 << TerrainKind::Flood.index());
        let pre_fixes = vec![
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e_a,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: e_b,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: e_c,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: e_d,
                t: TARGET_KILL,
            },
            Fix::Move {
                cell: f_mover,
                k: offset_index(f_mover, h_flood).unwrap(),
            },
            Fix::Move { cell: f_atk1, k: 0 },
            Fix::Move { cell: f_atk2, k: 0 },
            Fix::Move { cell: f_atk3, k: 0 },
            Fix::Move { cell: f_atk4, k: 0 },
        ];
        {
            let _tg = TerrainSolveGuard::enter();
            assert!(
                matches!(
                    try_solve_direct(&s_cleared, &pre_fixes),
                    DirectResult::EscalateToSat
                ),
                "precondition: direct_spell_dp must escalate on 4x Sunder partial query"
            );
        }

        let ctx = TerrainClearCtx::new(&s);
        let root0 = ctx.root_for_mask(0);
        let mut dest_partial = vec![DestCommit::Open; root0.friends.len()];
        let mut dest_complete = vec![DestCommit::Open; root0.friends.len()];
        for (fi, f) in root0.friends.iter().enumerate() {
            if f.cell == f_mover {
                dest_partial[fi] = DestCommit::At(h_flood);
                dest_complete[fi] = DestCommit::At(h_flood);
            } else if f.cell == n0 {
                dest_partial[fi] = DestCommit::Open;
                dest_complete[fi] = DestCommit::At(n0);
            } else {
                dest_partial[fi] = DestCommit::At(f.cell);
                dest_complete[fi] = DestCommit::At(f.cell);
            }
        }
        let mut fate = vec![Fate::Stay; root0.enemies.len()];
        for (ei, e) in root0.enemies.iter().enumerate() {
            if e.cell == e_a || e.cell == e_b || e.cell == e_c || e.cell == e_d {
                fate[ei] = Fate::Kill;
            }
        }
        let q_partial = Query {
            fate: fate.clone(),
            dest: dest_partial,
        };
        let q_complete = Query {
            fate,
            dest: dest_complete,
        };

        // 1. Partial multi-mask query: MUST return `Undecided` (NEVER `Reject`) with `0` TurnSat builds!
        let builds_before = sat_solver_builds();
        let v_partial = combat_decide_with_terrain(&ctx, &q_partial);
        let builds_delta = sat_solver_builds() - builds_before;
        assert!(
            matches!(v_partial, TerrainCombatVerdict::Undecided(_)),
            "escalating multi-mask partial query must return Undecided (never Reject), got {v_partial:?}"
        );
        assert_eq!(
            builds_delta, 0,
            "escalating multi-mask partial query must construct 0 C++ TurnSat solvers, built {builds_delta}"
        );

        // 2. Complete query on the exact same board MUST still realize legally (`finish_moves_fail == 0`).
        match combat_decide_with_terrain(&ctx, &q_complete) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(verify_actions_legal(&s, &sched.actions));
            }
            other => panic!("complete query must still realize via SAT fallback, got {other:?}"),
        }

        let mut spec = TurnSpec::empty();
        spec.moves[n0 as usize] = 0;
        spec.moves[f_mover as usize] = offset_index(f_mover, h_flood).unwrap();
        spec.moves[f_atk1 as usize] = 0;
        spec.moves[f_atk2 as usize] = 0;
        spec.targets[e_a as usize] = TARGET_KILL;
        spec.targets[e_b as usize] = TARGET_KILL;
        assert!(
            attack_part(&s, &spec).is_some(),
            "attack_part must realize complete escalating multi-mask terrain turn"
        );
        assert_eq!(exact_sat_fallback_count(), sat_fb_before, "0 sat_fallback");
        assert_eq!(finish_moves_fail_count(), fm_fail_before, "0 finish_moves_fail");
    }

    /// Wave-9 regression (`#352` Item 3, `#357` Guardrails 1 & 3):
    /// 1. Multi-mask partial query solvable by `direct_spell_dp` (including an uncommitted `Open`
    ///    friendly attacker + `Normalize` + `Fester`) resolves to `Accept` with legal witness and
    ///    `0` C++ `TurnSat` builds.
    /// 2. Opus Guardrail 1 (Phi-budget soundness): when `clear_mask_state` makes `Dismember` look
    ///    affordable for free by discarding `Normalize`, replaying `Normalize` on real `base` leaves
    ///    insufficient `Phi` -> MUST NOT return `Accept`, with `0` C++ `TurnSat` builds.
    /// 3. Multi-mask partial query refutable by `direct_spell_dp` across all masks returns `Reject`
    ///    with `0` C++ `TurnSat` builds.
    /// 4. Opus Guardrail 3 (midturn unencoded state): when `crit_stacks > 0` / `repeat_spell` is
    ///    present, a mask-level `direct_spell_dp` refutation MUST NOT hard-reject (`Undecided` or
    ///    `Accept`, `0` C++ `TurnSat` builds).
    #[test]
    fn wave9_multi_mask_partial_direct_dp_witness_phi_refute_and_midturn() {
        clear_sat_lru_caches();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let h_flood = idx(1, 0);
        let h_eq = idx(8, 8);
        let h_fs = idx(7, 8);
        let f_mover = idx(0, 1);
        let f_open = idx(4, 3);
        let e_tgt = idx(4, 5);

        // Part 1: Solvable multi-mask partial query (`f_open` Warg is Open at (4,3), must move to
        // (4,4) to attack pre-damaged Ghost(def 4, dmg 2) at (4,5) + Fester, while Zombie crosses Flood).
        let mut s_ok = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Normalize, 1), (SpellId::Fester, 1)],
            2,
            0,
        );
        place(&mut s_ok, 0, Unit::NECROMANCER, n0);
        place(&mut s_ok, 1, Unit::NECROMANCER, n1);
        place(&mut s_ok, 0, Unit::ZOMBIE, f_mover);
        place(&mut s_ok, 0, Unit::WARG, f_open);
        place(&mut s_ok, 1, Unit::GHOST, e_tgt);
        s_ok.set_damage_on(e_tgt, 2);
        set_terrain(&mut s_ok, TerrainKind::Flood, h_flood);
        set_terrain(&mut s_ok, TerrainKind::Earthquake, h_eq);
        set_terrain(&mut s_ok, TerrainKind::Firestorm, h_fs);

        let ctx_ok = TerrainClearCtx::new(&s_ok);
        let root_ok = ctx_ok.root_for_mask(0);
        let mut dest_ok = vec![DestCommit::Open; root_ok.friends.len()];
        for (fi, f) in root_ok.friends.iter().enumerate() {
            if f.cell == f_mover {
                dest_ok[fi] = DestCommit::At(h_flood);
            }
        }
        let mut fate_ok = vec![Fate::Stay; root_ok.enemies.len()];
        for (ei, e) in root_ok.enemies.iter().enumerate() {
            if e.cell == e_tgt {
                fate_ok[ei] = Fate::Kill;
            }
        }
        let q_ok = Query {
            fate: fate_ok,
            dest: dest_ok,
        };

        let builds_0 = sat_solver_builds();
        match combat_decide_with_terrain(&ctx_ok, &q_ok) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(
                    verify_actions_legal(&s_ok, &sched.actions),
                    "direct-DP terrain schedule must replay step-by-step legally on real base"
                );
            }
            other => panic!("solvable multi-mask partial query must Accept, got {other:?}"),
        }
        assert_eq!(
            sat_solver_builds(),
            builds_0,
            "solvable multi-mask partial query must construct 0 C++ TurnSat solvers"
        );

        // Part 2 (Opus Guardrail 1 — Phi-budget soundness):
        // With mana = 0, hand = [Flood(1), Dismember(1)], Phi = 0 + 2 = 2:
        // - On `clear_mask_state(Flood)` (free clear): Phi = 2 -> discard Flood (+1M -> 1M) +
        //   cast Dismember (1M, 1 card) kills Ghost (Warg 1 + Dismember 3 = 4)!
        // - On real `base`: relocating Flood spends the Flood card (0M, -1 card -> mana = 0,
        //   hand = [Dismember(1)], Phi = 1 < 2) -> Dismember (1M) CANNOT be cast!
        let mut s_phi = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Flood, 1), (SpellId::Dismember, 1)],
            0,
            0,
        );
        place(&mut s_phi, 0, Unit::NECROMANCER, n0);
        place(&mut s_phi, 1, Unit::NECROMANCER, n1);
        place(&mut s_phi, 0, Unit::ZOMBIE, f_mover);
        place(&mut s_phi, 0, Unit::WARG, idx(4, 4));
        place(&mut s_phi, 1, Unit::GHOST, e_tgt); // def 4: Warg(1) + Dismember(3) = 4
        set_terrain(&mut s_phi, TerrainKind::Flood, h_flood);

        let ctx_phi = TerrainClearCtx::new(&s_phi);
        let root_phi = ctx_phi.root_for_mask(0);
        let mut dest_phi = vec![DestCommit::Open; root_phi.friends.len()];
        for (fi, f) in root_phi.friends.iter().enumerate() {
            if f.cell == f_mover {
                dest_phi[fi] = DestCommit::At(h_flood);
            } else if f.cell == idx(4, 4) {
                dest_phi[fi] = DestCommit::At(idx(4, 4));
            }
        }
        let mut fate_phi = vec![Fate::Stay; root_phi.enemies.len()];
        for (ei, e) in root_phi.enemies.iter().enumerate() {
            if e.cell == e_tgt {
                fate_phi[ei] = Fate::Kill;
            }
        }
        let q_phi = Query {
            fate: fate_phi,
            dest: dest_phi,
        };
        let builds_phi = sat_solver_builds();
        let v_phi = combat_decide_with_terrain(&ctx_phi, &q_phi);
        assert!(
            !matches!(v_phi, TerrainCombatVerdict::Accept { .. }),
            "Opus Guardrail 1: free-clear Dismember witness MUST NOT Accept when Flood relocation consumes Phi, got {v_phi:?}"
        );
        assert_eq!(
            sat_solver_builds(),
            builds_phi,
            "Phi-budget soundness check must construct 0 C++ TurnSat solvers"
        );

        // Part 3: Refutable multi-mask partial query (`Ghost` def 4 undamaged, only Warg atk 1 +
        // Fester 1 = 2 < 4, Necro open at (0,0) far away) -> MUST return `Reject` with `0` TurnSat builds!
        let mut s_ref = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Normalize, 2), (SpellId::Fester, 1)],
            2,
            0,
        );
        place(&mut s_ref, 0, Unit::NECROMANCER, n0);
        place(&mut s_ref, 1, Unit::NECROMANCER, n1);
        place(&mut s_ref, 0, Unit::ZOMBIE, f_mover);
        place(&mut s_ref, 0, Unit::WARG, idx(4, 4));
        place(&mut s_ref, 1, Unit::GHOST, e_tgt); // def 4, dmg 0 -> impossible even clearing all terrains
        set_terrain(&mut s_ref, TerrainKind::Flood, h_flood);
        set_terrain(&mut s_ref, TerrainKind::Earthquake, h_eq);
        set_terrain(&mut s_ref, TerrainKind::Firestorm, h_fs);

        let ctx_ref = TerrainClearCtx::new(&s_ref);
        let root_ref = ctx_ref.root_for_mask(0);
        let mut dest_ref = vec![DestCommit::Open; root_ref.friends.len()];
        for (fi, f) in root_ref.friends.iter().enumerate() {
            if f.cell == f_mover {
                dest_ref[fi] = DestCommit::At(h_flood);
            } else if f.cell == idx(4, 4) {
                dest_ref[fi] = DestCommit::At(idx(4, 4));
            }
        }
        let mut fate_ref = vec![Fate::Stay; root_ref.enemies.len()];
        for (ei, e) in root_ref.enemies.iter().enumerate() {
            if e.cell == e_tgt {
                fate_ref[ei] = Fate::Kill;
            }
        }
        let q_ref = Query {
            fate: fate_ref,
            dest: dest_ref,
        };
        let builds_ref = sat_solver_builds();
        let v_ref = combat_decide_with_terrain(&ctx_ref, &q_ref);
        assert!(
            matches!(v_ref, TerrainCombatVerdict::Reject(_)),
            "refutable multi-mask partial query must return Reject, got {v_ref:?}"
        );
        assert_eq!(
            sat_solver_builds(),
            builds_ref,
            "refutable multi-mask partial query must construct 0 C++ TurnSat solvers"
        );

        // Part 4 (Opus Guardrail 3 — midturn unencoded state):
        // With `crit_stacks[e_tgt] = 3` (Warg's 1-dmg attack becomes 4 dmg -> lethal!),
        // `combat_decide_with_terrain` MUST NOT falsely `Reject`, and MUST construct `0` TurnSat builds!
        let mut s_mid = s_ref.clone();
        s_mid.spells.as_deref_mut().unwrap().crit_stacks[e_tgt as usize] = 3;
        let ctx_mid = TerrainClearCtx::new(&s_mid);
        let builds_mid = sat_solver_builds();
        let v_mid = combat_decide_with_terrain(&ctx_mid, &q_ref);
        assert!(
            !matches!(v_mid, TerrainCombatVerdict::Reject(_)),
            "Opus Guardrail 3: unencoded midturn crit_stacks must NOT falsely Reject, got {v_mid:?}"
        );
        assert_eq!(
            sat_solver_builds(),
            builds_mid,
            "midturn unencoded partial query must construct 0 C++ TurnSat solvers"
        );

        // Part 5 (`carbon-3` `#361` guardrail — 0-combat-spell `[Flood]` partial query):
        // When `h_reloc` is the sole empty plain hex on the board and is reachable by an `Open`
        // attacker `f_atk`, if one arbitrary completion of `q` moves `f_atk` onto `h_reloc`
        // (blocking `Flood` relocation), `try_cleared_masks` MUST NOT falsely `Reject` (must
        // return `Accept` or `Undecided`), with `0` C++ `TurnSat` builds!
        let h_reloc = idx(4, 3);
        let h_atk0 = idx(4, 4);
        let h_enemy = idx(4, 5);
        let h_mv0 = idx(1, 1);
        let h_fl = idx(2, 1);
        let mut s_rel = make_w3_state(FULL_46_SPELL_MASK, &[(SpellId::Flood, 1)], 0, 0);
        let non_water = bit(n0)
            | bit(n1)
            | bit(h_mv0)
            | bit(h_fl)
            | bit(h_atk0)
            | bit(h_enemy)
            | bit(h_reloc);
        s_rel.water = FULL & !non_water;
        place(&mut s_rel, 0, Unit::NECROMANCER, n0);
        place(&mut s_rel, 1, Unit::NECROMANCER, n1);
        place(&mut s_rel, 0, Unit::ZOMBIE, h_mv0);
        place(&mut s_rel, 0, Unit::SKELETON, h_atk0); // atk 5 >= Ghost def 4 from h_atk0, can also step onto h_reloc
        place(&mut s_rel, 1, Unit::GHOST, h_enemy);
        set_terrain(&mut s_rel, TerrainKind::Flood, h_fl);

        let ctx_rel = TerrainClearCtx::new(&s_rel);
        let root_rel = ctx_rel.root_for_mask(0);
        assert!(!root_rel.has_combat_spells && !root_rel.has_disp_spells);
        let mut dest_rel = vec![DestCommit::Open; root_rel.friends.len()];
        for (fi, f) in root_rel.friends.iter().enumerate() {
            if f.cell == h_mv0 {
                dest_rel[fi] = DestCommit::At(h_fl);
            } else if f.cell == n0 {
                dest_rel[fi] = DestCommit::At(n0);
            }
            // Leave `h_atk0` (Skeleton) as `DestCommit::Open`!
        }
        let mut fate_rel = vec![Fate::Stay; root_rel.enemies.len()];
        for (ei, e) in root_rel.enemies.iter().enumerate() {
            if e.cell == h_enemy {
                fate_rel[ei] = Fate::Kill;
            }
        }
        let q_rel = Query {
            fate: fate_rel,
            dest: dest_rel,
        };
        let builds_rel = sat_solver_builds();
        let v_rel = combat_decide_with_terrain(&ctx_rel, &q_rel);
        assert!(
            !matches!(v_rel, TerrainCombatVerdict::Reject(_)),
            "0-combat-spell [Flood] partial query with Open attacker near sole h_reloc must NOT Reject, got {v_rel:?}"
        );
        assert_eq!(
            sat_solver_builds(),
            builds_rel,
            "0-combat-spell [Flood] partial query must construct 0 C++ TurnSat solvers"
        );
    }

    /// Regression for `#295` Item 3 (`terrain_solve.rs:1513` `TerrainSolveGuard` leak):
    /// calling `has_valid_reloc_schedule_tri` with `eff_mask == 0` (e.g. mid-turn relocated
    /// boards) MUST run under `TerrainSolveGuard` and NEVER insert into or evict the main
    /// turn-root `PURE_SAT_CACHE` / `SPELL_SAT_CACHE`.
    #[test]
    fn has_valid_reloc_schedule_eff_mask_zero_does_not_evict_main_sat_lru() {
        clear_sat_lru_caches();

        let make_board = |extra_q: u8, extra_r: u8| {
            let mut s = make_w3_state(FULL_46_SPELL_MASK, &[(SpellId::Fester, 1)], 2, 0);
            place(&mut s, 0, Unit::NECROMANCER, idx(0, 0));
            place(&mut s, 1, Unit::NECROMANCER, idx(9, 9));
            place(&mut s, 0, Unit::ZOMBIE, idx(2, 2));
            place(&mut s, 1, Unit::SKELETON, idx(extra_q, extra_r));
            s
        };

        let s_root = make_board(2, 3);
        let _ = pure_sat_complete(&s_root, &[]);
        let _ = spell_sat_complete(&s_root, &[]);
        assert!(main_pure_sat_cache_contains(&s_root));
        assert!(main_spell_sat_cache_contains(&s_root));

        // Probe > PURE_SAT_LRU_CAP / SPELL_SAT_LRU_CAP distinct boards via `has_valid_reloc_schedule_tri`
        // with `mask = 0` (`eff_mask == 0`), where fast pure-unit combat fails so SAT is invoked.
        for i in 0..12u8 {
            let e_cell = idx(3 + (i % 5), 3 + (i / 5));
            let s_mod = make_board(3 + (i % 5), 3 + (i / 5));
            let mut wit = TurnSpec::empty();
            wit.targets[e_cell as usize] = TARGET_KILL;
            let _ = has_valid_reloc_schedule_tri(&s_mod, None, &wit, 0);
        }

        assert!(
            main_pure_sat_cache_contains(&s_root),
            "eff_mask == 0 reloc checks MUST NOT evict main PURE_SAT_CACHE!"
        );
        assert!(
            main_spell_sat_cache_contains(&s_root),
            "eff_mask == 0 reloc checks MUST NOT evict main SPELL_SAT_CACHE!"
        );
        let (mp, ms, tp, ts) = sat_lru_lens();
        assert_eq!(mp, 1, "eff_mask == 0 must not insert into main PURE_SAT_CACHE");
        assert_eq!(ms, 1, "eff_mask == 0 must not insert into main SPELL_SAT_CACHE");
        assert!(tp <= TERRAIN_PURE_SAT_LRU_CAP);
        assert!(ts <= TERRAIN_SPELL_SAT_LRU_CAP);
    }

    /// Wave-10 Fix 2A regression (`#398` #2A, `#401` #3, `#404` Opus Guardrail 1):
    /// 1. On a complete query (`!has_open`) with displacement-only spells (`2x Stumble` + `Normalize`)
    ///    where `direct_spell_dp` returns `RefutedStaticZeroDisp` (static 0-disp UNSAT, while 2x
    ///    Stumble pull chain could still rescue it), `combat_decide_with_terrain_cleared_only` MUST:
    ///    - NOT escalate to C++ `TurnSat` (`DIRECT_SPELL_DP_ESCALATE` delta == 0, `DISP_ZONE_DECLINE[5]`
    ///      delta >= 1, and in release builds `sat_solver_builds()` delta == 0!), and
    ///    - map `(Refuted, false)` to `GreedyFailed` -> `TerrainCombatVerdict::Undecided(_)` (NEVER
    ///      false `Reject`, satisfying Opus Guardrail 1).
    /// 2. With only `1x Stumble` on the exact same board (`r = 1` cannot reach distance-3 attacker),
    ///    `direct_spell_dp` returns `RefutedFull` (`(Refuted, true)`) -> `RefutedExact` ->
    ///    `TerrainCombatVerdict::Reject(_)` with **`0` C++ `TurnSat` builds** even in debug mode!
    #[test]
    fn wave10_refuted_static_zero_disp_complete_terrain_zero_turnsat_builds() {
        clear_sat_lru_caches();

        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let h_flood = idx(1, 0);
        let f_mover = idx(0, 1);
        let f_atk = idx(3, 5);
        let e_tgt = idx(3, 2);

        let make_board = |n_stumble: u8| {
            let mut s = make_w3_state(
                FULL_46_SPELL_MASK,
                &[(SpellId::Normalize, 1), (SpellId::Stumble, n_stumble)],
                3,
                0,
            );
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            place(&mut s, 0, Unit::ZOMBIE, f_mover);
            place(&mut s, 0, Unit::SKELETON, f_atk); // atk 5 >= Ghost def 4, distance 3 from e_tgt
            place(&mut s, 1, Unit::GHOST, e_tgt);
            s.set_damage_on(e_tgt, 1); // Stumble requires target to have damage_on > 0!
            set_terrain(&mut s, TerrainKind::Flood, h_flood);
            s
        };

        let build_complete_query = |ctx: &TerrainClearCtx| {
            let root0 = ctx.root_for_mask(0);
            let mut dest = vec![DestCommit::Open; root0.friends.len()];
            for (fi, f) in root0.friends.iter().enumerate() {
                if f.cell == f_mover {
                    dest[fi] = DestCommit::At(h_flood);
                } else {
                    dest[fi] = DestCommit::At(f.cell);
                }
            }
            let mut fate = vec![Fate::Stay; root0.enemies.len()];
            for (ei, e) in root0.enemies.iter().enumerate() {
                if e.cell == e_tgt {
                    fate[ei] = Fate::Kill;
                }
            }
            Query {
                fate,
                dest,
            }
        };

        // Part 1: `2x Stumble` -> `RefutedStaticZeroDisp` (`(Refuted, false)`).
        // Verify precondition deterministically on the cleared mask (thread-local, parallel-safe):
        // `try_solve_direct` maps `RefutedStaticZeroDisp` -> `EscalateToSat`, whereas
        // `spell_combat_complete_with_disp` returns `(SatResult::Refuted(_), false)` via
        // `DISP_ZONE_DECLINE[5]` (`static_zero_disp_bypass`) without calling `TurnSat` in release.
        let s2 = make_board(2);
        let s2_cleared = clear_mask_state(&s2, 1u8 << TerrainKind::Flood.index());
        let pre_fixes = vec![
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e_tgt,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move {
                cell: f_mover,
                k: offset_index(f_mover, h_flood).unwrap(),
            },
            Fix::Move { cell: f_atk, k: 0 },
        ];
        {
            let _tg = TerrainSolveGuard::enter();
            assert!(
                matches!(
                    try_solve_direct(&s2_cleared, &pre_fixes),
                    DirectResult::EscalateToSat
                ),
                "precondition: try_solve_direct maps RefutedStaticZeroDisp to EscalateToSat"
            );
            let bypass_pre = disp_zone_decline_stats()[5];
            let (pre_res, pre_disp_ex) = spell_combat_complete_with_disp(&s2_cleared, &pre_fixes);
            assert!(
                matches!(pre_res, SatResult::Refuted(_)) && !pre_disp_ex,
                "precondition: spell_combat_complete_with_disp must return (Refuted, false)"
            );
            assert!(
                disp_zone_decline_stats()[5] > bypass_pre,
                "precondition: must hit DISP_ZONE_DECLINE[5] (RefutedStaticZeroDisp)"
            );
        }

        clear_sat_lru_caches();
        let ctx2 = TerrainClearCtx::new(&s2);
        let q2 = build_complete_query(&ctx2);

        let bypass_before = disp_zone_decline_stats()[5];
        let builds_before = sat_solver_builds();

        let v2 = combat_decide_with_terrain_cleared_only(&ctx2, &q2);

        let bypass_after = disp_zone_decline_stats()[5];
        let builds_delta = sat_solver_builds() - builds_before;

        assert!(
            matches!(v2, TerrainCombatVerdict::Undecided(_)),
            "RefutedStaticZeroDisp ((Refuted, false)) with disp_may_help must return Undecided (never Reject), got {v2:?}"
        );
        assert!(
            bypass_after > bypass_before,
            "combat_decide_with_terrain_cleared_only must hit RefutedStaticZeroDisp (static_zero_disp_bypass delta > 0)"
        );
        assert_eq!(
            sat_lru_lens().3,
            0,
            "0-combat-spell RefutedStaticZeroDisp must never construct a spell TurnSat"
        );
        #[cfg(not(debug_assertions))]
        assert_eq!(
            builds_delta, 0,
            "release mode RefutedStaticZeroDisp must construct 0 C++ TurnSat solvers, built {builds_delta}"
        );
        #[cfg(debug_assertions)]
        assert!(
            builds_delta <= 1,
            "debug mode RefutedStaticZeroDisp may only run the single debug_assert cross-check (<= 1), built {builds_delta}"
        );

        // Part 1b: Combat-spell + disp-spell (`Fester` + `2x Stumble` + `Normalize`, `has_combat_spells == true`):
        // Fester(1) still cannot kill Ghost(def 4, dmg 1 -> 3 HP) statically, so `RefutedStaticZeroDisp`
        // fires with `0` TurnSat builds in release and NEVER builds a throwaway `pure_sat`!
        let mut s2_sp = make_w3_state(
            FULL_46_SPELL_MASK,
            &[
                (SpellId::Normalize, 1),
                (SpellId::Stumble, 2),
                (SpellId::Fester, 1),
            ],
            3,
            0,
        );
        place(&mut s2_sp, 0, Unit::NECROMANCER, n0);
        place(&mut s2_sp, 1, Unit::NECROMANCER, n1);
        place(&mut s2_sp, 0, Unit::ZOMBIE, f_mover);
        place(&mut s2_sp, 0, Unit::SKELETON, f_atk);
        place(&mut s2_sp, 1, Unit::GHOST, e_tgt);
        s2_sp.set_damage_on(e_tgt, 1);
        set_terrain(&mut s2_sp, TerrainKind::Flood, h_flood);

        clear_sat_lru_caches();
        let ctx2_sp = TerrainClearCtx::new(&s2_sp);
        let q2_sp = build_complete_query(&ctx2_sp);
        let builds_before_sp = sat_solver_builds();
        let v2_sp = combat_decide_with_terrain_cleared_only(&ctx2_sp, &q2_sp);
        let builds_delta_sp = sat_solver_builds() - builds_before_sp;
        assert!(
            matches!(v2_sp, TerrainCombatVerdict::Undecided(_)),
            "combat-spell RefutedStaticZeroDisp must return Undecided (never Reject), got {v2_sp:?}"
        );
        assert_eq!(
            sat_lru_lens().2,
            0,
            "combat-spell RefutedStaticZeroDisp must never build a pure_sat solver"
        );
        #[cfg(not(debug_assertions))]
        assert_eq!(
            builds_delta_sp, 0,
            "release mode combat-spell RefutedStaticZeroDisp must construct 0 C++ TurnSat solvers, built {builds_delta_sp}"
        );
        #[cfg(debug_assertions)]
        assert!(
            builds_delta_sp <= 1,
            "debug mode combat-spell RefutedStaticZeroDisp may only run the single debug_assert cross-check (<= 1), built {builds_delta_sp}"
        );

        // Part 2: `1x Stumble` -> `RefutedFull` (`(Refuted, true)`) -> exact Reject with 0 TurnSat builds!
        let s1 = make_board(1);
        let ctx1 = TerrainClearCtx::new(&s1);
        let q1 = build_complete_query(&ctx1);

        let builds_before_1 = sat_solver_builds();
        let v1 = combat_decide_with_terrain_cleared_only(&ctx1, &q1);
        let builds_delta_1 = sat_solver_builds() - builds_before_1;

        assert!(
            matches!(v1, TerrainCombatVerdict::Reject(_)),
            "RefutedFull ((Refuted, true)) must return exact Reject even with Stumble in hand, got {v1:?}"
        );
        assert_eq!(
            builds_delta_1, 0,
            "RefutedFull complete terrain query must construct 0 C++ TurnSat solvers, built {builds_delta_1}"
        );

        // Part 3 (`#416` Opus guardrail): on a mid-turn enemy-damage board (`damage_on(e_tgt) == 1`,
        // skipping `legal_check_exile`) with `2x Stumble` where the 2-Stumble displacement
        // realization exists, `solve_post_terrain_combat` MUST NOT return `Failed` or poison
        // `failed_leaves` on `RefutedStaticZeroDisp`!
        let mut rem_spec = TurnSpec::empty();
        rem_spec.moves[n0 as usize] = 0;
        rem_spec.moves[f_mover as usize] = offset_index(f_mover, h_flood).unwrap();
        rem_spec.moves[f_atk as usize] = 0;
        rem_spec.targets[e_tgt as usize] = TARGET_KILL;
        let mut failed_leaves = HashSet::new();
        let mut budget = ColdSatBudget::unlimited();
        let post_res =
            solve_post_terrain_combat(&s2_cleared, &rem_spec, &mut failed_leaves, &mut budget);
        assert!(
            !matches!(post_res, PostTerrainCombatResult::Failed),
            "midturn enemy-damage board with realizable 2x Stumble must not return Failed on RefutedStaticZeroDisp"
        );
        assert!(
            failed_leaves.is_empty(),
            "RefutedStaticZeroDisp without disp check must not poison failed_leaves"
        );
    }

    /// Wave-10 Fix 2B + 2C regression (`#398` #2B, #2C, `#401` #3):
    /// On a 3-terrain root (`Flood`, `Earthquake`, `Firestorm`) where a complete query genuinely
    /// escalates from `direct_spell_dp` to C++ `TurnSat` (`2x Sunder` + `2x Normalize`):
    /// 1. Candidate move 1 constructs AT MOST ONE `TurnSat` per mask (`TERRAIN_SPELL_SAT_CACHE == 1`
    ///    and `TERRAIN_PURE_SAT_CACHE == 0` — NEVER building both `pure_sat` and `spell_sat`!).
    /// 2. Candidate move 2 on the SAME uncleared root (`combat_decide_with_terrain_cleared_only`
    ///    and `combat_decide_with_terrain`) reuses the cached terrain `TurnSat` with **`0` new
    ///    builds** (`sat_builds_delta == 0`)!
    #[test]
    fn wave10_complete_escalating_single_turnsat_per_mask_and_root_cache_reuse() {
        clear_sat_lru_caches();

        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let h_flood = idx(1, 0);
        let h_eq = idx(8, 8);
        let h_fs = idx(7, 8);
        let f_mover = idx(0, 1);
        let f_atk1 = idx(4, 4);
        let f_atk2 = idx(5, 5);
        let f_atk3 = idx(2, 4);
        let f_atk4 = idx(3, 5);
        let e_a = idx(4, 5);
        let e_b = idx(5, 4);
        let e_c = idx(2, 5);
        let e_d = idx(3, 4);

        let mut s = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Normalize, 2), (SpellId::Sunder, 4)],
            12,
            0,
        );
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);
        place(&mut s, 0, Unit::ZOMBIE, f_mover);
        place(&mut s, 0, Unit::WARG, f_atk1);
        place(&mut s, 0, Unit::WARG, f_atk2);
        place(&mut s, 0, Unit::WARG, f_atk3);
        place(&mut s, 0, Unit::WARG, f_atk4);
        place(&mut s, 1, Unit::GHOST, e_a);
        place(&mut s, 1, Unit::GHOST, e_b);
        place(&mut s, 1, Unit::GHOST, e_c);
        place(&mut s, 1, Unit::GHOST, e_d);
        s.set_damage_on(e_a, 1);
        s.set_damage_on(e_b, 1);
        s.set_damage_on(e_c, 1);
        s.set_damage_on(e_d, 1);
        set_terrain(&mut s, TerrainKind::Flood, h_flood);
        set_terrain(&mut s, TerrainKind::Earthquake, h_eq);
        set_terrain(&mut s, TerrainKind::Firestorm, h_fs);

        let ctx = TerrainClearCtx::new(&s);
        let root0 = ctx.root_for_mask(0);

        let make_complete_query = |n0_dst: u8| {
            let mut dest = vec![DestCommit::Open; root0.friends.len()];
            for (fi, f) in root0.friends.iter().enumerate() {
                if f.cell == f_mover {
                    dest[fi] = DestCommit::At(h_flood);
                } else if f.cell == n0 {
                    dest[fi] = DestCommit::At(n0_dst);
                } else {
                    dest[fi] = DestCommit::At(f.cell);
                }
            }
            let mut fate = vec![Fate::Stay; root0.enemies.len()];
            for (ei, e) in root0.enemies.iter().enumerate() {
                if e.cell == e_a || e.cell == e_b || e.cell == e_c || e.cell == e_d {
                    fate[ei] = Fate::Kill;
                }
            }
            Query {
                fate,
                dest,
            }
        };

        // Candidate move 1 (`n0` stays at `(0,0)`): clears `Flood` and genuinely escalates to SAT.
        // MUST build at most ONE `TurnSat` (`spell_sat` ONLY, `TERRAIN_PURE_SAT_CACHE == 0`!).
        let q_move1 = make_complete_query(n0);
        let builds_before_1 = sat_solver_builds();
        match combat_decide_with_terrain_cleared_only(&ctx, &q_move1) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(verify_actions_legal(&s, &sched.actions));
            }
            other => panic!("move 1 complete query must Accept via single spell TurnSat, got {other:?}"),
        }
        let builds_move1 = sat_solver_builds() - builds_before_1;
        let (_, _, tp1, ts1) = sat_lru_lens();
        assert_eq!(
            tp1, 0,
            "combat-spell mask must NEVER build a throwaway pure_sat alongside spell_sat (tp1={tp1})"
        );
        assert!(
            ts1 >= 1 && builds_move1 <= ts1 as u64,
            "each escalated mask must build at most 1 TurnSat (builds={builds_move1}, ts1={ts1})"
        );

        // Candidate move 2 (`n0` steps to `f_mover`'s vacated hex `(0,1)` on the SAME uncleared
        // 3-terrain root): MUST reuse the cached terrain `TurnSat` with `0` new builds!
        let q_move2 = make_complete_query(f_mover);
        let builds_before_2 = sat_solver_builds();
        match combat_decide_with_terrain_cleared_only(&ctx, &q_move2) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(verify_actions_legal(&s, &sched.actions));
            }
            other => panic!("move 2 complete query must Accept via warm cached TurnSat, got {other:?}"),
        }
        let builds_move2 = sat_solver_builds() - builds_before_2;
        assert_eq!(
            builds_move2, 0,
            "candidate move 2 on the same 3-terrain root must hit cached terrain TurnSat (0 builds), built {builds_move2}"
        );

        // Also calling `combat_decide_with_terrain` (same root) must NOT clear
        // the cache and must reuse the exact same cached mask solver (0 new builds for cleared mask).
        let builds_before_3 = sat_solver_builds();
        match combat_decide_with_terrain(&ctx, &q_move2) {
            TerrainCombatVerdict::Accept {
                mask,
                schedule: Some(sched),
                ..
            } => {
                assert_eq!(mask, 1u8 << TerrainKind::Flood.index());
                assert!(verify_actions_legal(&s, &sched.actions));
            }
            other => panic!("combat_decide_with_terrain on same root must Accept, got {other:?}"),
        }
        // Mask `m = 0` rejects immediately on `static_terrain_necessary_reject` (Flood blocks
        // `f_mover`), and `m = Flood` hits the warm terrain LRU -> 0 new builds!
        assert_eq!(
            sat_solver_builds() - builds_before_3,
            0,
            "same-turn combat_decide_with_terrain after cleared_only must keep terrain LRU warm (0 builds)"
        );
    }

    /// Wave 30 Track 3 ordering differential (`#1150` Opus audit requirement):
    /// compares legacy order (`legal::decide`/`legal_check` before `direct_spell_dp`) vs new order
    /// (`direct_spell_dp` before `disp_tier3_search` with `disp_tier3_search` fallback) on BOTH
    /// `static_decide_on_mask` (partial & complete, `mask != 0` & active terrain/blockade) AND
    /// `solve_post_terrain_combat` (complete `cap == u64::MAX`) across `>= 2,000` disp-holding
    /// queries, verifying **0 Accept->Reject / Ok->Failed / Reject->Accept / Failed->Ok** flips!
    #[test]
    fn w30_terrain_ordering_differential_2k() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x30_73_08de_2026);
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let extra_spells = [
            SpellId::ManaWell,
            SpellId::Repeat,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Normalize,
        ];
        let units = [Unit::ZOMBIE, Unit::SKELETON, Unit::SERPENT, Unit::WARG, Unit::GHOST];
        let terrain_kinds = [
            TerrainKind::Flood,
            TerrainKind::Earthquake,
            TerrainKind::Firestorm,
            TerrainKind::Whirlwind,
        ];

        // Confusion matrices:
        // `static_decide_on_mask`: 0 = Accept, 1 = Reject, 2 = Undecided
        let mut static_cm = [[0usize; 3]; 3];
        // `solve_post_terrain_combat`: 0 = Ok, 1 = Failed, 2 = BudgetCapped
        let mut post_cm = [[0usize; 3]; 3];

        let verdict_idx = |v: &Verdict| -> usize {
            match v {
                Verdict::Accept(_) => 0,
                Verdict::Reject(_) => 1,
                Verdict::Undecided(_) => 2,
            }
        };
        let post_idx = |r: &PostTerrainCombatResult| -> usize {
            match r {
                PostTerrainCombatResult::Ok(_, _) => 0,
                PostTerrainCombatResult::Failed => 1,
                PostTerrainCombatResult::BudgetCapped => 2,
            }
        };

        let mut static_queries = 0usize;
        let mut post_queries = 0usize;
        let mut boards = 0usize;

        while (static_queries < 1_400 || post_queries < 700) && boards < 4_000 {
            boards += 1;
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let n_disp = rng.gen_range(1..=3);
            for _ in 0..n_disp {
                hand.push((disp_spells[rng.gen_range(0..disp_spells.len())], rng.gen_range(1..=2)));
            }
            if rng.gen_bool(0.55) {
                hand.push((extra_spells[rng.gen_range(0..extra_spells.len())], 1));
            }
            if rng.gen_bool(0.35) {
                hand.push((SpellId::Normalize, 1));
            }
            let mana = rng.gen_range(0..=5);
            let mut s = make_w3_state(FULL_46_SPELL_MASK, &hand, mana, 0);
            let mut used: Bb = 0;
            let mut pick_cell = |rng: &mut ChaCha8Rng, lo: u8, hi: u8| -> u8 {
                loop {
                    let c = idx(rng.gen_range(lo..=hi), rng.gen_range(lo..=hi));
                    if !has(used, c) {
                        used |= bit(c);
                        return c;
                    }
                }
            };
            let n0 = pick_cell(&mut rng, 1, 7);
            let n1 = pick_cell(&mut rng, 1, 7);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let nf = rng.gen_range(2..=4);
            let ne = rng.gen_range(2..=4);
            for _ in 0..nf {
                let c = pick_cell(&mut rng, 2, 6);
                place(&mut s, 0, units[rng.gen_range(0..units.len())], c);
            }
            for _ in 0..ne {
                let c = pick_cell(&mut rng, 2, 6);
                place(&mut s, 1, units[rng.gen_range(0..units.len())], c);
                if rng.gen_bool(0.45) {
                    s.set_damage_on(c, 1);
                }
            }
            // Place 1-2 terrains (so `mask != 0` and active terrain/blockade are both exercised).
            let t1 = terrain_kinds[rng.gen_range(0..terrain_kinds.len())];
            let tc1 = pick_cell(&mut rng, 2, 6);
            set_terrain(&mut s, t1, tc1);
            let mut mask_for_static = 1u8 << t1.index();
            if rng.gen_bool(0.45) {
                let t2 = terrain_kinds[(t1.index() + 1) % terrain_kinds.len()];
                let tc2 = pick_cell(&mut rng, 2, 6);
                set_terrain(&mut s, t2, tc2);
                if rng.gen_bool(0.5) {
                    mask_for_static |= 1u8 << t2.index();
                }
            }
            if rng.gen_bool(0.25) {
                let bc = pick_cell(&mut rng, 2, 6);
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.blockades[1] |= bit(bc);
                }
            }

            // 1. `static_decide_on_mask` queries (partial AND complete, both `mask != 0` cleared
            //    and `mask = 0` with active terrain/blockade).
            if static_queries < 1_400 {
                let ctx = TerrainClearCtx::new(&s);
                let mask_choice = if (static_queries & 1) == 0 {
                    mask_for_static
                } else {
                    0u8
                };
                let root_m = ctx.root_for_mask(mask_choice);
                if root_m.has_disp_spells {
                    for q_kind in 0..2 {
                        if static_queries >= 1_400 {
                            break;
                        }
                        let is_complete = q_kind == 1;
                        let mut q = Query::open(&root_m);
                        for (ei, en) in root_m.enemies.iter().enumerate() {
                            if en.unit == Unit::NECROMANCER {
                                q.fate[ei] = Fate::Stay;
                            } else if is_complete {
                                q.fate[ei] = match rng.gen_range(0..10) {
                                    0..=4 => Fate::Kill,
                                    5 => Fate::Unsummon,
                                    _ => Fate::Stay,
                                };
                            } else {
                                q.fate[ei] = match rng.gen_range(0..10) {
                                    0..=3 => Fate::Kill,
                                    4 => Fate::Unsummon,
                                    5..=7 => Fate::Stay,
                                    _ => Fate::Open,
                                };
                            }
                        }
                        for (fi, fr) in root_m.friends.iter().enumerate() {
                            if is_complete {
                                if rng.gen_bool(0.1) && fr.unit != Unit::NECROMANCER {
                                    q.dest[fi] = DestCommit::Exiled;
                                } else {
                                    let d =
                                        &root_m.reach[fi][rng.gen_range(0..root_m.reach[fi].len())];
                                    q.dest[fi] = DestCommit::At(d.cell);
                                }
                            } else {
                                q.dest[fi] = match rng.gen_range(0..10) {
                                    0..=4 => {
                                        let d = &root_m.reach[fi]
                                            [rng.gen_range(0..root_m.reach[fi].len())];
                                        DestCommit::At(d.cell)
                                    }
                                    5 if fr.unit != Unit::NECROMANCER => DestCommit::Exiled,
                                    _ => DestCommit::Open,
                                };
                            }
                        }

                        ctx.failed_static_specs.borrow_mut().clear();
                        let mut b_old = if is_complete {
                            ColdSatBudget::unlimited()
                        } else {
                            ColdSatBudget::new(0)
                        };
                        TERRAIN_FORCE_LEGACY_DISP_ORDER.with(|c| c.set(true));
                        let v_old = static_decide_on_mask(&ctx, mask_choice, &q, &mut b_old);

                        ctx.failed_static_specs.borrow_mut().clear();
                        let mut b_new = if is_complete {
                            ColdSatBudget::unlimited()
                        } else {
                            ColdSatBudget::new(0)
                        };
                        TERRAIN_FORCE_LEGACY_DISP_ORDER.with(|c| c.set(false));
                        let v_new = static_decide_on_mask(&ctx, mask_choice, &q, &mut b_new);

                        let oi = verdict_idx(&v_old);
                        let ni = verdict_idx(&v_new);
                        static_cm[oi][ni] += 1;
                        assert!(
                            !(oi == 0 && ni == 1),
                            "static_decide_on_mask SOUNDNESS REGRESSION: Accept -> Reject (mask={mask_choice}, complete={is_complete})"
                        );
                        assert!(
                            !(oi == 1 && ni == 0),
                            "static_decide_on_mask SOUNDNESS REGRESSION: Reject -> Accept (mask={mask_choice}, complete={is_complete})"
                        );
                        static_queries += 1;
                    }
                }
            }

            // 2. `solve_post_terrain_combat` queries (complete `cap == u64::MAX`, disp-holding).
            if post_queries < 700 {
                // Use cleared state (post-terrain) with no midturn enemy damage so `can_run_legal_check` is true!
                let mut s_fin = clear_mask_state(&s, mask_for_static);
                for e in cells(s_fin.side_bb(1)) {
                    s_fin.set_damage_on(e, 0);
                }
                let root_f = Root::new(&s_fin);
                if root_f.has_disp_spells {
                    let mut rem_spec = TurnSpec::empty();
                    for en in &root_f.enemies {
                        if en.unit == Unit::NECROMANCER {
                            rem_spec.targets[en.cell as usize] = TARGET_STAY;
                        } else {
                            rem_spec.targets[en.cell as usize] = match rng.gen_range(0..10) {
                                0..=4 => TARGET_KILL,
                                5 => TARGET_UNSUMMON,
                                _ => TARGET_STAY,
                            };
                        }
                    }
                    for (fi, fr) in root_f.friends.iter().enumerate() {
                        if rng.gen_bool(0.1) && fr.unit != Unit::NECROMANCER {
                            rem_spec.moves[fr.cell as usize] = MOVE_EXILE;
                        } else {
                            let d = &root_f.reach[fi][rng.gen_range(0..root_f.reach[fi].len())];
                            if let Some(k) = offset_index(fr.cell, d.cell) {
                                rem_spec.moves[fr.cell as usize] = k;
                            } else {
                                rem_spec.moves[fr.cell as usize] = 0;
                            }
                        }
                    }
                    let mut fl_old = HashSet::new();
                    let mut b_old = ColdSatBudget::unlimited();
                    TERRAIN_FORCE_LEGACY_DISP_ORDER.with(|c| c.set(true));
                    let r_old =
                        solve_post_terrain_combat(&s_fin, &rem_spec, &mut fl_old, &mut b_old);

                    let mut fl_new = HashSet::new();
                    let mut b_new = ColdSatBudget::unlimited();
                    TERRAIN_FORCE_LEGACY_DISP_ORDER.with(|c| c.set(false));
                    let r_new =
                        solve_post_terrain_combat(&s_fin, &rem_spec, &mut fl_new, &mut b_new);

                    let oi = post_idx(&r_old);
                    let ni = post_idx(&r_new);
                    post_cm[oi][ni] += 1;
                    assert!(
                        !(oi == 0 && ni == 1),
                        "solve_post_terrain_combat SOUNDNESS REGRESSION: Ok -> Failed"
                    );
                    assert!(
                        !(oi == 1 && ni == 0),
                        "solve_post_terrain_combat SOUNDNESS REGRESSION: Failed -> Ok"
                    );
                    post_queries += 1;
                }
            }
        }
        TERRAIN_FORCE_LEGACY_DISP_ORDER.with(|c| c.set(false));
        let total = static_queries + post_queries;
        assert!(total >= 2_000, "expected >= 2,000 queries, got {total}");
        eprintln!(
            "[w30_terrain_ordering_2k] total={total} (static={static_queries}, post={post_queries}) | \
             static_cm(A,R,U x A,R,U)={static_cm:?} | post_cm(Ok,Fail,Cap x Ok,Fail,Cap)={post_cm:?}"
        );
        assert_eq!(static_cm[0][1], 0, "static Accept->Reject must be 0");
        assert_eq!(static_cm[1][0], 0, "static Reject->Accept must be 0");
        assert_eq!(post_cm[0][1], 0, "post Ok->Failed must be 0");
        assert_eq!(post_cm[1][0], 0, "post Failed->Ok must be 0");
    }

    /// Wave-31 Track 1 differential test (`>= 2,000` `clearable_masks > 1` terrain queries,
    /// partial + complete): compares legacy `try_cleared_masks` (looping over all `m = 1..15`
    /// without `s_relaxed` superset bound) vs new (`s_relaxed` union bound + lazy single
    /// `disp_tier2_may_help`), proving **0 Accept->Reject / 0 Reject->Accept** and measuring wall speedup.
    #[test]
    fn w31_t1_terrain_relaxed_differential_2k() {
        struct RelaxedSkipGuard(bool);
        impl Drop for RelaxedSkipGuard {
            fn drop(&mut self) {
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(self.0));
            }
        }
        let _guard = RelaxedSkipGuard(TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(Cell::get));

        let mut rng = ChaCha8Rng::seed_from_u64(0x31_01_7e22_2026);
        let combat_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::ManaWell,
            SpellId::Repeat,
        ];
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let clear_spells = [
            SpellId::Normalize,
            SpellId::Terraform,
            SpellId::Flood,
            SpellId::Earthquake,
            SpellId::Firestorm,
            SpellId::Whirlwind,
        ];
        let units = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let terrain_kinds = [
            TerrainKind::Flood,
            TerrainKind::Earthquake,
            TerrainKind::Firestorm,
            TerrainKind::Whirlwind,
        ];

        let verdict_idx = |v: &TerrainCombatVerdict| -> usize {
            match v {
                TerrainCombatVerdict::Accept { .. } => 0,
                TerrainCombatVerdict::Reject(_) => 1,
                TerrainCombatVerdict::Undecided(_) => 2,
            }
        };

        // 0 = Accept, 1 = Reject, 2 = Undecided
        let mut cm_full = [[0usize; 3]; 3];
        let mut cm_cleared = [[0usize; 3]; 3];
        let mut uncapped_u2r_checked_full = 0usize;
        let mut uncapped_u2r_checked_cleared = 0usize;
        let mut uncapped_u2r_accepts = 0usize;
        let mut total_queries = 0usize;
        let mut partial_queries = 0usize;
        let mut complete_queries = 0usize;
        let mut old_ns = 0u128;
        let mut new_ns = 0u128;
        let mut boards = 0usize;

        while total_queries < 2_200 && boards < 3_000 {
            boards += 1;
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            hand.push((SpellId::Normalize, rng.gen_range(1..=2)));
            if rng.gen_bool(0.7) {
                hand.push((clear_spells[rng.gen_range(0..clear_spells.len())], 1));
            }
            if rng.gen_bool(0.55) {
                hand.push((clear_spells[rng.gen_range(0..clear_spells.len())], 1));
            }
            if rng.gen_bool(0.7) {
                hand.push((combat_spells[rng.gen_range(0..combat_spells.len())], 1));
            }
            if rng.gen_bool(0.65) {
                hand.push((disp_spells[rng.gen_range(0..disp_spells.len())], 1));
            }
            let mana = rng.gen_range(1..=5);
            let mut s = make_w3_state(FULL_46_SPELL_MASK, &hand, mana, 0);
            if rng.gen_bool(0.35) {
                s.necros[0] = NECRO_TERRAIN;
            }
            let mut used: Bb = 0;
            let mut pick_cell = |rng: &mut ChaCha8Rng, lo: u8, hi: u8| -> u8 {
                loop {
                    let c = idx(rng.gen_range(lo..=hi), rng.gen_range(lo..=hi));
                    if !has(used, c) {
                        used |= bit(c);
                        return c;
                    }
                }
            };
            let n0 = pick_cell(&mut rng, 1, 7);
            let n1 = pick_cell(&mut rng, 1, 7);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);
            let nf = rng.gen_range(2..=4);
            let ne = rng.gen_range(2..=4);
            for _ in 0..nf {
                let c = pick_cell(&mut rng, 2, 6);
                place(&mut s, 0, units[rng.gen_range(0..units.len())], c);
            }
            for _ in 0..ne {
                let c = pick_cell(&mut rng, 2, 6);
                place(&mut s, 1, units[rng.gen_range(0..units.len())], c);
                if rng.gen_bool(0.3) && s.effective_stats_at(c).defense > 1 {
                    s.set_damage_on(c, 1);
                }
            }
            // Place 2-3 terrains near units so multiple nonzero clearable masks are relevant.
            let n_terr = rng.gen_range(2..=3);
            let start_t = rng.gen_range(0..terrain_kinds.len());
            for ti in 0..n_terr {
                let tk = terrain_kinds[(start_t + ti) % terrain_kinds.len()];
                let tc = pick_cell(&mut rng, 2, 6);
                set_terrain(&mut s, tk, tc);
            }
            if rng.gen_bool(0.2) {
                let bc = pick_cell(&mut rng, 2, 6);
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.blockades[1] |= bit(bc);
                }
            }

            let ctx = TerrainClearCtx::new(&s);
            if ctx.info.clearable_masks <= 1 || ctx.base_relevant_terrains == 0 {
                continue;
            }
            let root0 = ctx.root_for_mask(0);
            for q_kind in 0..2 {
                if total_queries >= 2_200 {
                    break;
                }
                let is_complete = q_kind == 1;
                let mut q = Query::open(&root0);
                for (ei, en) in root0.enemies.iter().enumerate() {
                    if en.unit == Unit::NECROMANCER {
                        q.fate[ei] = Fate::Stay;
                    } else if is_complete {
                        q.fate[ei] = match rng.gen_range(0..10) {
                            0..=4 => Fate::Kill,
                            5 => Fate::Unsummon,
                            _ => Fate::Stay,
                        };
                    } else {
                        q.fate[ei] = match rng.gen_range(0..10) {
                            0..=3 => Fate::Kill,
                            4 => Fate::Unsummon,
                            5..=6 => Fate::Stay,
                            _ => Fate::Open,
                        };
                    }
                }
                for (fi, fr) in root0.friends.iter().enumerate() {
                    if is_complete {
                        if rng.gen_bool(0.08) && fr.unit != Unit::NECROMANCER {
                            q.dest[fi] = DestCommit::Exiled;
                        } else {
                            let d = &root0.reach[fi][rng.gen_range(0..root0.reach[fi].len())];
                            q.dest[fi] = DestCommit::At(d.cell);
                        }
                    } else if rng.gen_bool(0.45) {
                        let d = &root0.reach[fi][rng.gen_range(0..root0.reach[fi].len())];
                        q.dest[fi] = DestCommit::At(d.cell);
                    }
                }

                // 1. Compare `combat_decide_with_terrain`
                let t0 = Instant::now();
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(true));
                let v_old = combat_decide_with_terrain(&ctx, &q);
                old_ns += t0.elapsed().as_nanos();

                let t1 = Instant::now();
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(false));
                let v_new = combat_decide_with_terrain(&ctx, &q);
                new_ns += t1.elapsed().as_nanos();

                if let TerrainCombatVerdict::Accept { ref plan, .. } = v_new {
                    assert!(
                        verify_actions_legal(&s, &plan.actions),
                        "new combat_decide_with_terrain returned illegal actions!"
                    );
                }
                let oi = verdict_idx(&v_old);
                let ni = verdict_idx(&v_new);
                cm_full[oi][ni] += 1;
                assert!(
                    !(oi == 0 && ni == 1),
                    "combat_decide_with_terrain FALSE REFUTATION: Accept -> Reject (complete={is_complete})"
                );
                assert!(
                    !(oi == 1 && ni == 0),
                    "combat_decide_with_terrain FALSE ACCEPT: Reject -> Accept (complete={is_complete}, board={boards}, old={v_old:?}, new={v_new:?})"
                );
                if oi == 2 && ni == 1 {
                    // Opus `#1213` audit: re-run every `Undecided -> Reject` case through the
                    // legacy per-mask loop with an uncapped cold-SAT budget (`u64::MAX`) to prove
                    // 0 `Accept` across `m = 0..15`.
                    let prev_cap = TEST_COLD_SAT_CAP.with(|c| c.replace(Some(u64::MAX)));
                    TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(true));
                    let v_uncapped = combat_decide_with_terrain(&ctx, &q);
                    TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(false));
                    TEST_COLD_SAT_CAP.with(|c| c.set(prev_cap));
                    uncapped_u2r_checked_full += 1;
                    if matches!(v_uncapped, TerrainCombatVerdict::Accept { .. }) {
                        uncapped_u2r_accepts += 1;
                    }
                    assert!(
                        !matches!(v_uncapped, TerrainCombatVerdict::Accept { .. }),
                        "Opus #1213 SOUNDNESS VIOLATION: full Undecided->Reject accepted under uncapped legacy loop (board={boards}, complete={is_complete}, v_uncapped={v_uncapped:?})"
                    );
                }

                // 2. Compare `combat_decide_with_terrain_cleared_only`
                let t2 = Instant::now();
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(true));
                let vc_old = combat_decide_with_terrain_cleared_only(&ctx, &q);
                old_ns += t2.elapsed().as_nanos();

                let t3 = Instant::now();
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(false));
                let vc_new = combat_decide_with_terrain_cleared_only(&ctx, &q);
                new_ns += t3.elapsed().as_nanos();

                if let TerrainCombatVerdict::Accept { ref plan, .. } = vc_new {
                    assert!(
                        verify_actions_legal(&s, &plan.actions),
                        "new combat_decide_with_terrain_cleared_only returned illegal actions!"
                    );
                }
                let coi = verdict_idx(&vc_old);
                let cni = verdict_idx(&vc_new);
                cm_cleared[coi][cni] += 1;
                assert!(
                    !(coi == 0 && cni == 1),
                    "cleared_only FALSE REFUTATION: Accept -> Reject (complete={is_complete})"
                );
                assert!(
                    !(coi == 1 && cni == 0),
                    "cleared_only FALSE ACCEPT: Reject -> Accept (complete={is_complete})"
                );
                if coi == 2 && cni == 1 {
                    let prev_cap = TEST_COLD_SAT_CAP.with(|c| c.replace(Some(u64::MAX)));
                    TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(true));
                    let vc_uncapped = combat_decide_with_terrain_cleared_only(&ctx, &q);
                    TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(false));
                    TEST_COLD_SAT_CAP.with(|c| c.set(prev_cap));
                    uncapped_u2r_checked_cleared += 1;
                    if matches!(vc_uncapped, TerrainCombatVerdict::Accept { .. }) {
                        uncapped_u2r_accepts += 1;
                    }
                    assert!(
                        !matches!(vc_uncapped, TerrainCombatVerdict::Accept { .. }),
                        "Opus #1213 SOUNDNESS VIOLATION: cleared_only Undecided->Reject accepted under uncapped legacy loop (board={boards}, complete={is_complete}, vc_uncapped={vc_uncapped:?})"
                    );
                }

                total_queries += 2;
                if is_complete {
                    complete_queries += 2;
                } else {
                    partial_queries += 2;
                }
            }
        }
        let speedup = (old_ns as f64) / (new_ns.max(1) as f64);
        eprintln!(
            "[w31_t1_terrain_relaxed_2k] total={total_queries} (partial={partial_queries}, complete={complete_queries}) | \
             full_cm(A,R,U)={cm_full:?} | cleared_cm(A,R,U)={cm_cleared:?} | \
             uncapped_u2r_checked=({uncapped_u2r_checked_full}+{uncapped_u2r_checked_cleared}, accepts={uncapped_u2r_accepts}) | \
             old={:.1}ms new={:.1}ms speedup={:.2}x",
            old_ns as f64 / 1e6,
            new_ns as f64 / 1e6,
            speedup
        );
        assert!(total_queries >= 2_000);
        assert_eq!(cm_full[0][1], 0, "full Accept->Reject must be 0");
        assert_eq!(cm_full[1][0], 0, "full Reject->Accept must be 0");
        assert_eq!(cm_cleared[0][1], 0, "cleared Accept->Reject must be 0");
        assert_eq!(cm_cleared[1][0], 0, "cleared Reject->Accept must be 0");
        assert_eq!(uncapped_u2r_accepts, 0, "uncapped legacy loop on Undecided->Reject must have 0 Accept");
    }

    /// Wave-32 Track 1 direct regression test:
    /// 1. Pathological `NECRO_TERRAIN` (`clearable_masks == 0xFFFF`, `n_terr == 4`) + `42` units
    ///    (`21` friendly + `21` enemy) + Cat-2a displacement spells (`DoubleStumble`, `ForceBack`,
    ///    `Stumble`) + `Absorb(2)` enemy targets: both partial AND complete queries through
    ///    `combat_decide_with_terrain` and `combat_decide_with_terrain_cleared_only` MUST finish
    ///    in `< 50 ms` with `0` false refutations and `0` C++ SAT builds on partial queries.
    /// 2. `choose_doom_chips` Absorb factorial-blowup immunity + `crit_stacks` Absorb-consumption
    ///    exactness (`rem_crit == 1, abs_cnt == 1` -> `final_crit_mult == 1`).
    /// 3. `relevant_combat_terrain_mask` guardrails: `Repeat + DoubleStumble` (`dist == 4`),
    ///    `WingClip`/`Sticky` mid-combat flips on `Flood`/`Earthquake`, and tight skipping of
    ///    distant / `necromancer` / 1-HP / `ForceBacked` / immutable-allowed enemies.
    #[test]
    fn w32_t1_pathological_terrain_disp_absorb_and_soundness_regression() {
        // Part 1: Pathological `['deadly','terrain']` / `['terrain','mana']` board:
        // `n_terr = 4`, `clearable_masks = 0xFFFF`, `42` units, Cat-2a disp spells + `Absorb(2)`.
        let mut s = make_w3_state(
            FULL_46_SPELL_MASK,
            &[
                (SpellId::DoubleStumble, 1),
                (SpellId::ForceBack, 2),
                (SpellId::Stumble, 1),
                (SpellId::Fester, 1),
            ],
            5,
            0,
        );
        s.necros[0] = NECRO_TERRAIN;
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        place(&mut s, 0, Unit::NECROMANCER, n0);
        place(&mut s, 1, Unit::NECROMANCER, n1);

        // Place 20 friendly units (total 21 friendly) in rows 1..=3.
        let mut f_cells = Vec::new();
        let f_roster = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::SERPENT, Unit::GHOST];
        let mut f_idx = 0usize;
        for y in 1..=3u8 {
            for x in 1..=7u8 {
                if f_cells.len() == 20 {
                    break;
                }
                let c = idx(x, y);
                place(&mut s, 0, f_roster[f_idx % f_roster.len()], c);
                f_cells.push(c);
                f_idx += 1;
            }
        }
        // Place 20 enemy units (total 21 enemy -> 42 total units) in rows 5..=8, with Absorb(2) on frontline.
        let mut e_cells = Vec::new();
        let e_roster = [Unit::GHOST, Unit::WARG, Unit::SKELETON, Unit::SERPENT, Unit::ZOMBIE];
        let mut e_idx = 0usize;
        for y in 5..=7u8 {
            for x in 1..=7u8 {
                if e_cells.len() == 20 {
                    break;
                }
                let c = idx(x, y);
                place(&mut s, 1, e_roster[e_idx % e_roster.len()], c);
                if y == 5 && (x == 3 || x == 4 || x == 5) {
                    let st_e = s.stats_for(1, e_roster[e_idx % e_roster.len()]);
                    if let Some(sp) = s.spells.as_deref_mut() {
                        sp.unit_durs[c as usize].apply_spell(&st_e, SpellId::Absorb);
                        sp.unit_durs[c as usize].apply_spell(&st_e, SpellId::Absorb);
                        sp.refresh_has_any_dur();
                    }
                }
                e_cells.push(c);
                e_idx += 1;
            }
        }
        assert_eq!(f_cells.len() + 1 + e_cells.len() + 1, 42);

        // Place all 4 active terrains right in the combat corridor (row 4).
        let t_cells = [idx(2, 4), idx(4, 4), idx(6, 4), idx(8, 4)];
        set_terrain(&mut s, TerrainKind::Flood, t_cells[0]);
        set_terrain(&mut s, TerrainKind::Earthquake, t_cells[1]);
        set_terrain(&mut s, TerrainKind::Firestorm, t_cells[2]);
        set_terrain(&mut s, TerrainKind::Whirlwind, t_cells[3]);

        let info = TerrainClearInfo::compute(&s);
        assert_eq!(
            info.clearable_masks, 0xFFFF,
            "NECRO_TERRAIN with 4 terrains must have all 16 masks clearable"
        );
        let ctx = TerrainClearCtx::new(&s);
        let root0 = ctx.root_for_mask(0);

        // Build a hard partial query (demanding Kills on two Absorb(2) frontline enemies while
        // leaving most friends Open -> triggers RefutedStaticZeroDisp + disp_tier3 + 4 terrains).
        let mut q_partial = Query {
            fate: vec![Fate::Open; root0.enemies.len()],
            dest: vec![DestCommit::Open; root0.friends.len()],
        };
        for (ei, e) in root0.enemies.iter().enumerate() {
            if e.cell == idx(3, 5) || e.cell == idx(4, 5) {
                q_partial.fate[ei] = Fate::Kill;
            } else if e.cell == idx(5, 5) {
                q_partial.fate[ei] = Fate::Stay;
            }
        }
        for (fi, f) in root0.friends.iter().enumerate() {
            if f.cell == n0 {
                q_partial.dest[fi] = DestCommit::At(n0);
            }
        }

        // Complete query (every enemy fated, every friend committed).
        let mut q_complete = Query {
            fate: vec![Fate::Stay; root0.enemies.len()],
            dest: root0.friends.iter().map(|f| DestCommit::At(f.cell)).collect(),
        };
        for (ei, e) in root0.enemies.iter().enumerate() {
            if e.cell == idx(3, 5) || e.cell == idx(4, 5) {
                q_complete.fate[ei] = Fate::Kill;
            }
        }

        clear_sat_lru_caches();
        let builds_0 = sat_solver_builds();
        let dp_0 = tl_direct_spell_dp_inner_calls();
        let t0 = Instant::now();
        let v_part_full = combat_decide_with_terrain(&ctx, &q_partial);
        let part_full_ms = t0.elapsed().as_secs_f64() * 1e3;
        let dp_part_full = tl_direct_spell_dp_inner_calls() - dp_0;
        let dp_1 = tl_direct_spell_dp_inner_calls();
        let t0b = Instant::now();
        let v_part_clr = combat_decide_with_terrain_cleared_only(&ctx, &q_partial);
        let part_clr_ms = t0b.elapsed().as_secs_f64() * 1e3;
        let dp_part_clr = tl_direct_spell_dp_inner_calls() - dp_1;
        let builds_part = sat_solver_builds() - builds_0;

        let builds_c0 = sat_solver_builds();
        let dp_c0 = tl_direct_spell_dp_inner_calls();
        let t1 = Instant::now();
        let v_comp_full = combat_decide_with_terrain(&ctx, &q_complete);
        let v_comp_clr = combat_decide_with_terrain_cleared_only(&ctx, &q_complete);
        let comp_ms = t1.elapsed().as_secs_f64() * 1e3;
        let builds_comp = sat_solver_builds() - builds_c0;
        let dp_comp = tl_direct_spell_dp_inner_calls() - dp_c0;

        eprintln!(
            "[w32_t1_pathological_42u] partial_full={part_full_ms:.2}ms(dp={dp_part_full}) partial_clr={part_clr_ms:.2}ms(dp={dp_part_clr}) (sat_builds={builds_part}, full={v_part_full:?}, clr={v_part_clr:?}) | \
             complete={comp_ms:.2}ms(dp={dp_comp},sat={builds_comp}) (full={v_comp_full:?}, clr={v_comp_clr:?})"
        );
        assert_eq!(
            builds_part, 0,
            "partial pathological query must construct 0 C++ TurnSat solvers"
        );
        assert_eq!(
            builds_comp, 0,
            "complete pathological query must construct 0 C++ TurnSat solvers"
        );
        assert!(
            dp_part_full <= 20 && dp_part_clr <= 20,
            "partial pathological 4-terrain Absorb(2) queries must stay within <= 20 DP calls and 0 SAT builds (got full={dp_part_full}, clr={dp_part_clr})"
        );
        assert!(
            dp_comp <= 4,
            "complete pathological 4-terrain queries must stay within DP budget <= 4 (got {dp_comp})"
        );
        assert!(
            part_full_ms < 2000.0 && part_clr_ms < 2000.0 && comp_ms < 2000.0,
            "pathological 42-unit 4-terrain disp queries exceeded 2000 ms safety ceiling (full={part_full_ms:.2}ms, clr={part_clr_ms:.2}ms, comp={comp_ms:.2}ms)"
        );

        // Part 1b: Same 42-unit `NECRO_TERRAIN` (`clearable_masks == 0xFFFF`, `n_terr == 4`)
        // board without Absorb on the target so `probe_relaxed_mask_refute` hits
        // `RelaxedProbe::StaticZeroDispRefuted` directly -> collapses 16 masks to <= 1 probe!
        let mut s_szd = s.clone();
        if let Some(sp) = s_szd.spells.as_deref_mut() {
            for c in 0..NUM_CELLS {
                sp.unit_durs[c] = Default::default();
            }
            sp.refresh_has_any_dur();
        }
        let ctx_szd = TerrainClearCtx::new(&s_szd);
        let root_szd = ctx_szd.root_for_mask(0);
        let mut q_szd = Query {
            fate: vec![Fate::Stay; root_szd.enemies.len()],
            dest: vec![DestCommit::Open; root_szd.friends.len()],
        };
        for (ei, e) in root_szd.enemies.iter().enumerate() {
            if e.cell == idx(3, 5) {
                q_szd.fate[ei] = Fate::Kill;
            }
        }
        let builds_szd0 = sat_solver_builds();
        let dp_szd0 = tl_direct_spell_dp_inner_calls();
        let szd_hits0 = TL_SZD_EARLY_UNDECIDED_HITS.with(Cell::get);
        let t_szd = Instant::now();
        let v_szd_clr = combat_decide_with_terrain_cleared_only(&ctx_szd, &q_szd);
        let szd_ms = t_szd.elapsed().as_secs_f64() * 1e3;
        let builds_szd = sat_solver_builds() - builds_szd0;
        let dp_szd = tl_direct_spell_dp_inner_calls() - dp_szd0;
        let szd_hits = TL_SZD_EARLY_UNDECIDED_HITS.with(Cell::get) - szd_hits0;
        eprintln!(
            "[w32_t1_pathological_42u_szd] cleared_only={szd_ms:.2}ms dp={dp_szd} sat={builds_szd} szd_hits={szd_hits} verdict={v_szd_clr:?}"
        );
        assert_eq!(
            builds_szd, 0,
            "pathological 42-unit StaticZeroDispRefuted query must construct 0 C++ TurnSat solvers"
        );
        assert!(
            dp_szd <= 2,
            "pathological 42-unit StaticZeroDispRefuted query must collapse 16 masks to <= 2 DP calls (got {dp_szd})"
        );
        assert!(
            szd_ms < 2000.0,
            "pathological 42-unit StaticZeroDispRefuted query exceeded 2000 ms safety ceiling, took {szd_ms:.2} ms"
        );

        // Part 2a: `choose_doom_chips` Absorb factorial-blowup immunity:
        // 5 lethal attackers (`Skeleton` dmg 5 >= def 4) + 1 weak chipper (`Zombie` dmg 1 < def 4)
        // surrounding a `Ghost` (def 4) with `Absorb(3)`: old weakest-first DFS wasted permutations,
        // new strongest/lethal-first pops Absorb(3) with lethal attackers and chips with Zombie!
        let mut s_abs = make_w3_state(FULL_46_SPELL_MASK, &[], 0, 0);
        let tgt = idx(5, 5);
        place(&mut s_abs, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_abs, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_abs, 1, Unit::GHOST, tgt); // def 4
        let ring1: Vec<u8> = NEIGHBORS[tgt as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        assert_eq!(ring1.len(), 6);
        place(&mut s_abs, 0, Unit::ZOMBIE, ring1[0]); // non-lethal 1 dmg chipper
        for &c in &ring1[1..] {
            place(&mut s_abs, 0, Unit::SKELETON, c); // lethal 5 dmg (>= def 4)
        }
        let st_g = s_abs.stats_for(1, Unit::GHOST);
        if let Some(sp) = s_abs.spells.as_deref_mut() {
            for _ in 0..3 {
                sp.unit_durs[tgt as usize].apply_spell(&st_g, SpellId::Absorb);
            }
            sp.refresh_has_any_dur();
        }
        let t_abs = Instant::now();
        let chips = Minions::choose_doom_chips(&s_abs, &[tgt])
            .expect("3 lethal Absorb poppers + 1 non-lethal chipper must succeed");
        let abs_ms = t_abs.elapsed().as_secs_f64() * 1e3;
        assert_eq!(chips.len(), 4, "3 Absorb pops + 1 chip = 4 strikes");
        assert!(
            abs_ms < 1000.0,
            "choose_doom_chips Absorb exceeded 1000 ms safety ceiling, took {abs_ms:.2} ms"
        );

        // Part 2b: `crit_stacks` Absorb-consumption soundness (`rem_crit == 1, abs_cnt == 1`):
        // Ghost (def 4) has `Absorb(1)` + `crit_stacks = 1`.
        // Two friendly Serpents (dmg 3): strike 1 pops Absorb AND consumes `crit_stacks` (1 -> 0);
        // strike 2 deals `3 * 1 = 3 < 4` (NON-LETHAL chip! Under crit it would be 6 >= 4 lethal).
        let mut s_crit_abs = make_w3_state(FULL_46_SPELL_MASK, &[], 0, 0);
        place(&mut s_crit_abs, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_crit_abs, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_crit_abs, 1, Unit::GHOST, tgt); // def 4
        place(&mut s_crit_abs, 0, Unit::SERPENT, ring1[0]); // dmg 3
        place(&mut s_crit_abs, 0, Unit::SERPENT, ring1[1]); // dmg 3
        let st_gc = s_crit_abs.stats_for(1, Unit::GHOST);
        if let Some(sp) = s_crit_abs.spells.as_deref_mut() {
            sp.unit_durs[tgt as usize].apply_spell(&st_gc, SpellId::Absorb);
            sp.crit_stacks[tgt as usize] = 1;
            sp.refresh_has_any_dur();
        }
        let crit_chips = Minions::choose_doom_chips(&s_crit_abs, &[tgt])
            .expect("Absorb(1) consumes crit_stacks(1), leaving dmg 3 < def 4 as legal chip");
        assert_eq!(crit_chips.len(), 2);
        let mut s_replay = s_crit_abs.clone();
        for mv in &crit_chips {
            assert!(Minions::is_legal(&s_replay, mv));
            s_replay.apply_in_place(mv);
        }
        assert!(s_replay.piece_at(tgt).is_some_and(|(sd, _)| sd == 1));
        assert_eq!(s_replay.damage_on(tgt), 3);

        // Part 3: `relevant_combat_terrain_mask` guardrails:
        // (a) `1 DoubleStumble + 1 Repeat` -> max_disp_r = 4 (NOT 3!): terrain at dist 4 MUST be relevant!
        //     Skeleton has `def = 2, speed = 1`, so `Earthquake` (`speed >= 2`) blocks it!
        let mut s_r4 = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::DoubleStumble, 1), (SpellId::Repeat, 1)],
            4,
            0,
        );
        place(&mut s_r4, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_r4, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_r4, 1, Unit::SKELETON, idx(4, 5)); // def 2, speed 1 -> blocked by Earthquake
        set_terrain(&mut s_r4, TerrainKind::Earthquake, idx(8, 5)); // dist((4,5),(8,5)) == 4
        assert_ne!(
            relevant_combat_terrain_mask(&s_r4) & (1u8 << TerrainKind::Earthquake.index()),
            0,
            "1 DoubleStumble + 1 Repeat must reach dist == 4"
        );
        // Without Repeat (only 1 DoubleStumble -> max_disp_r = 2), dist 4 Earthquake is NOT relevant!
        let mut s_r2 = make_w3_state(FULL_46_SPELL_MASK, &[(SpellId::DoubleStumble, 1)], 4, 0);
        place(&mut s_r2, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_r2, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_r2, 1, Unit::SKELETON, idx(4, 5));
        set_terrain(&mut s_r2, TerrainKind::Earthquake, idx(8, 5));
        assert_eq!(
            relevant_combat_terrain_mask(&s_r2) & (1u8 << TerrainKind::Earthquake.index()),
            0,
            "single DoubleStumble (max_disp_r == 2) must not mark dist == 4 Earthquake relevant"
        );
        // (b) `WingClip` guard on `Flood` for flying enemy (`Ghost` is flying, normally allowed on Flood,
        //     but holding `WingClip` can strip flying -> Flood MUST stay relevant!).
        let mut s_wc = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Stumble, 1), (SpellId::WingClip, 1)],
            4,
            0,
        );
        place(&mut s_wc, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_wc, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_wc, 1, Unit::GHOST, idx(5, 5)); // flying, def 4
        set_terrain(&mut s_wc, TerrainKind::Flood, idx(6, 5)); // dist == 1
        assert_ne!(
            relevant_combat_terrain_mask(&s_wc) & (1u8 << TerrainKind::Flood.index()),
            0,
            "WingClip in hand must keep Flood relevant for adjacent flying enemy"
        );
        // Without WingClip, flying Ghost is allowed on Flood -> Flood is NOT relevant!
        let mut s_nowc = make_w3_state(FULL_46_SPELL_MASK, &[(SpellId::Stumble, 1)], 4, 0);
        place(&mut s_nowc, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_nowc, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_nowc, 1, Unit::GHOST, idx(5, 5));
        set_terrain(&mut s_nowc, TerrainKind::Flood, idx(6, 5));
        assert_eq!(
            relevant_combat_terrain_mask(&s_nowc) & (1u8 << TerrainKind::Flood.index()),
            0,
            "without WingClip, flying Ghost is allowed on Flood so Flood must not be relevant"
        );
        // (c) `Sticky` guard on `Earthquake` for speed>=2, def>=2 enemy (normally allowed on
        //     Earthquake, but holding `Sticky` can drop speed to 1 -> Earthquake MUST stay relevant!).
        let fast_tank = UnitDef::new(4, 2, 2, 4, 2, 1, false, false, false, false);
        let fast_roster = UnitTable::from_slice(&[fast_tank]);
        let mut s_st = make_w3_state(
            FULL_46_SPELL_MASK,
            &[(SpellId::Stumble, 1), (SpellId::Sticky, 1)],
            4,
            0,
        );
        s_st.roster = fast_roster;
        place(&mut s_st, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_st, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_st, 1, Unit::slot(0), idx(5, 5)); // speed 2, def 4
        set_terrain(&mut s_st, TerrainKind::Earthquake, idx(6, 5)); // dist == 1
        assert_ne!(
            relevant_combat_terrain_mask(&s_st) & (1u8 << TerrainKind::Earthquake.index()),
            0,
            "Sticky in hand must keep Earthquake relevant for adjacent speed>=2 enemy"
        );
        // Without Sticky or WingClip, speed>=2 fast_tank is allowed on Earthquake -> NOT relevant!
        let mut s_nost = make_w3_state(FULL_46_SPELL_MASK, &[(SpellId::Stumble, 1)], 4, 0);
        s_nost.roster = fast_roster;
        place(&mut s_nost, 0, Unit::NECROMANCER, idx(0, 0));
        place(&mut s_nost, 1, Unit::NECROMANCER, idx(9, 9));
        place(&mut s_nost, 1, Unit::slot(0), idx(5, 5));
        set_terrain(&mut s_nost, TerrainKind::Earthquake, idx(6, 5));
        assert_eq!(
            relevant_combat_terrain_mask(&s_nost) & (1u8 << TerrainKind::Earthquake.index()),
            0,
            "without Sticky/WingClip, speed>=2 enemy is allowed on Earthquake"
        );
    }

    /// Opus `#1285` completeness differential for the `RelaxedProbe::StaticZeroDispRefuted`
    /// early-`Undecided` collapse: collects `>= 250` actual hits of `TL_SZD_EARLY_UNDECIDED_HITS`
    /// across randomized multi-terrain (`n_terr = 2..4`, `NECRO_TERRAIN` + Cat-2a disp spells)
    /// partial & complete queries and compares every hit against the legacy 15-mask loop
    /// (`TERRAIN_FORCE_LEGACY_RELAXED_SKIP = true`), verifying `0` legacy `Accept`s!
    #[test]
    fn w32_t1_szd_early_undecided_differential_200_plus() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5732_715A_0001_2026);
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::Trap,
            SpellId::WildCard,
        ];
        let combat_spells = [SpellId::Fester, SpellId::Dismember, SpellId::Unsummon];
        let units = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let terrain_kinds = [
            TerrainKind::Flood,
            TerrainKind::Earthquake,
            TerrainKind::Firestorm,
            TerrainKind::Whirlwind,
        ];

        let mut szd_hits = 0usize;
        let mut szd_partial_hits = 0usize;
        let mut szd_complete_hits = 0usize;
        let mut szd_legacy_accepts = 0usize;
        let mut szd_legacy_rejects = 0usize;
        let mut szd_legacy_undecided = 0usize;
        let mut total_queries = 0usize;
        let mut accept_to_non_accept = 0usize;
        let mut reject_to_accept = 0usize;
        let mut boards = 0usize;
        let mut old_ns = 0u128;
        let mut new_ns = 0u128;

        while szd_hits < 250 && boards < 8_000 {
            boards += 1;
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            // Always give 2-3 Cat-2a disp spells (so `RefutedStaticZeroDisp` triggers frequently!).
            hand.push((disp_spells[rng.gen_range(0..disp_spells.len())], 2));
            if rng.gen_bool(0.75) {
                hand.push((disp_spells[rng.gen_range(0..disp_spells.len())], 1));
            }
            if rng.gen_bool(0.45) {
                hand.push((combat_spells[rng.gen_range(0..combat_spells.len())], 1));
            }
            if rng.gen_bool(0.30) {
                hand.push((SpellId::Normalize, 1));
            }
            let mana = rng.gen_range(2..=6);
            let mut s = make_w3_state(FULL_46_SPELL_MASK, &hand, mana, 0);
            s.necros[0] = NECRO_TERRAIN;

            let mut used: Bb = 0;
            let mut pick_cell = |rng: &mut ChaCha8Rng, lo: u8, hi: u8| -> u8 {
                loop {
                    let c = idx(rng.gen_range(lo..=hi), rng.gen_range(lo..=hi));
                    if !has(used, c) {
                        used |= bit(c);
                        return c;
                    }
                }
            };
            let n0 = pick_cell(&mut rng, 1, 7);
            let n1 = pick_cell(&mut rng, 1, 7);
            place(&mut s, 0, Unit::NECROMANCER, n0);
            place(&mut s, 1, Unit::NECROMANCER, n1);

            let nf = rng.gen_range(2..=5);
            let ne = rng.gen_range(2..=5);
            for _ in 0..nf {
                let c = pick_cell(&mut rng, 2, 6);
                place(&mut s, 0, units[rng.gen_range(0..units.len())], c);
            }
            for _ in 0..ne {
                let c = pick_cell(&mut rng, 2, 6);
                let u = if rng.gen_bool(0.55) {
                    Unit::GHOST
                } else {
                    units[rng.gen_range(0..units.len())]
                };
                place(&mut s, 1, u, c);
                if rng.gen_bool(0.45) && s.stats_for(1, u).defense > 1 {
                    s.set_damage_on(c, 1);
                }
            }
            let n_terr = rng.gen_range(2..=4);
            for &tk in &terrain_kinds[..n_terr] {
                let c = pick_cell(&mut rng, 2, 6);
                set_terrain(&mut s, tk, c);
            }
            let rel = relevant_combat_terrain_mask(&s);
            if rel.count_ones() < 2 {
                continue;
            }
            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);

            for q_idx in 0..4usize {
                let is_complete = q_idx % 2 == 1;
                let mut q = Query {
                    fate: vec![Fate::Open; root0.enemies.len()],
                    dest: vec![DestCommit::Open; root0.friends.len()],
                };
                for (ei, e) in root0.enemies.iter().enumerate() {
                    if s.stats_for(1, e.unit).necromancer {
                        q.fate[ei] = Fate::Stay;
                    } else if is_complete {
                        let r = rng.gen_range(0..10u8);
                        q.fate[ei] = if r < 5 {
                            Fate::Stay
                        } else if r < 9 {
                            Fate::Kill
                        } else {
                            Fate::Unsummon
                        };
                    } else {
                        let r = rng.gen_range(0..10u8);
                        q.fate[ei] = if r < 3 {
                            Fate::Open
                        } else if r < 6 {
                            Fate::Stay
                        } else {
                            Fate::Kill
                        };
                    }
                }
                for (fi, f) in root0.friends.iter().enumerate() {
                    if is_complete {
                        let d = &root0.reach[fi][rng.gen_range(0..root0.reach[fi].len())];
                        q.dest[fi] = DestCommit::At(d.cell);
                    } else if rng.gen_bool(0.55) {
                        let d = &root0.reach[fi][rng.gen_range(0..root0.reach[fi].len())];
                        q.dest[fi] = DestCommit::At(d.cell);
                    } else if f.cell == n0 {
                        q.dest[fi] = DestCommit::At(n0);
                    }
                }

                // Test `combat_decide_with_terrain_cleared_only` (directly exercises `try_cleared_masks`).
                let before_hits = TL_SZD_EARLY_UNDECIDED_HITS.with(Cell::get);
                let t_new = Instant::now();
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(false));
                let v_new = combat_decide_with_terrain_cleared_only(&ctx, &q);
                new_ns += t_new.elapsed().as_nanos();
                let after_hits = TL_SZD_EARLY_UNDECIDED_HITS.with(Cell::get);
                let hit_szd = after_hits > before_hits;

                let t_old = Instant::now();
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(true));
                let v_old = combat_decide_with_terrain_cleared_only(&ctx, &q);
                TERRAIN_FORCE_LEGACY_RELAXED_SKIP.with(|c| c.set(false));
                old_ns += t_old.elapsed().as_nanos();

                total_queries += 1;
                if matches!(v_old, TerrainCombatVerdict::Accept { .. })
                    && !matches!(v_new, TerrainCombatVerdict::Accept { .. })
                {
                    accept_to_non_accept += 1;
                }
                if matches!(v_old, TerrainCombatVerdict::Reject(_))
                    && matches!(v_new, TerrainCombatVerdict::Accept { .. })
                {
                    reject_to_accept += 1;
                }
                if hit_szd {
                    szd_hits += 1;
                    if is_complete {
                        szd_complete_hits += 1;
                    } else {
                        szd_partial_hits += 1;
                    }
                    match v_old {
                        TerrainCombatVerdict::Accept { .. } => szd_legacy_accepts += 1,
                        TerrainCombatVerdict::Reject(_) => szd_legacy_rejects += 1,
                        TerrainCombatVerdict::Undecided(_) => szd_legacy_undecided += 1,
                    }
                }
            }
        }
        let speedup = (old_ns as f64) / (new_ns.max(1) as f64);
        eprintln!(
            "[w32_t1_szd_early_undecided_diff] boards={boards} total_queries={total_queries} | \
             szd_hits={szd_hits} (partial={szd_partial_hits}, complete={szd_complete_hits}) | \
             on_szd_hit legacy=(Accept={szd_legacy_accepts}, Reject={szd_legacy_rejects}, Undecided={szd_legacy_undecided}) | \
             all: A->nonA={accept_to_non_accept} R->A={reject_to_accept} | \
             old={:.1}ms new={:.1}ms speedup={speedup:.2}x",
            old_ns as f64 / 1e6,
            new_ns as f64 / 1e6,
        );
        assert!(
            szd_hits >= 200,
            "must exercise >= 200 StaticZeroDispRefuted early-Undecided hits, got {szd_hits}"
        );
        assert_eq!(
            szd_legacy_accepts, 0,
            "StaticZeroDispRefuted early-Undecided must have 0 legacy Accept regressions"
        );
        assert_eq!(accept_to_non_accept, 0, "overall Accept->non-Accept must be 0");
        assert_eq!(reject_to_accept, 0, "overall Reject->Accept must be 0");
    }

    /// Regression for Opus `#1614` D1 counterexample: native `NECRO_TERRAIN` has plain neighbors
    /// `{dst, x, y}` (`dst < x < y`), where `Flood@w` blocks ground `V`, `Whirlwind@z` blocks
    /// flying non-persistent `U` on unique straight-line path `u_from -> z -> y -> u_to`, and
    /// `W` moves to `x`. Placing `Flood -> dst` steals `Whirlwind`'s only safe cell, whereas
    /// `Flood -> y` (Flood allows flying `U`), `Whirlwind -> dst` is legal -> MUST `Accept`.
    #[test]
    fn w41_opus_d1_flood_whirlwind_reloc_no_false_reject() {
        let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0).with_necros([
            NECRO_TERRAIN,
            NECRO_TERRAIN,
        ]);
        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 1, 1, 2, 3, 1, false, true, false, false); // flying non-persistent U (spd 3)
        defs[1] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false); // ground non-persistent V/W (spd 1)
        s.roster = UnitTable::intern(&defs);
        let fly_u = Unit::slot(0);
        let grd_u = Unit::slot(1);

        let n = idx(3, 4) as u8;
        let dst = idx(2, 4) as u8;
        let x = idx(2, 5) as u8;
        let y = idx(4, 4) as u8;
        let z = idx(4, 3) as u8;
        let u_from = idx(4, 2) as u8;
        let u_to = idx(4, 5) as u8;
        let w_from = idx(1, 5) as u8;
        let v_from = idx(0, 1) as u8;
        let w_cell = idx(0, 2) as u8;
        let e_necro = idx(0, 6) as u8;

        assert_eq!(dist(n, dst), 1);
        assert_eq!(dist(n, x), 1);
        assert_eq!(dist(n, y), 1);
        assert_eq!(dist(u_from, u_to), 3);
        assert!(dst < y);

        let keep = bit(n)
            | bit(dst)
            | bit(x)
            | bit(y)
            | bit(z)
            | bit(u_from)
            | bit(u_to)
            | bit(w_from)
            | bit(v_from)
            | bit(w_cell)
            | bit(e_necro);
        s.water = FULL & !keep;
        place(&mut s, 0, Unit::NECROMANCER, n);
        place(&mut s, 0, fly_u, u_from);
        place(&mut s, 0, grd_u, w_from);
        place(&mut s, 0, grd_u, v_from);
        place(&mut s, 1, Unit::NECROMANCER, e_necro);
        set_terrain(&mut s, TerrainKind::Flood, w_cell);
        set_terrain(&mut s, TerrainKind::Whirlwind, z);

        let ctx = TerrainClearCtx::new(&s);
        let root0 = ctx.root_for_mask(0);
        let mut q = Query {
            fate: vec![Fate::Stay; root0.enemies.len()],
            dest: vec![DestCommit::Open; root0.friends.len()],
        };
        for (fi, f) in root0.friends.iter().enumerate() {
            q.dest[fi] = if f.cell == n {
                DestCommit::At(n)
            } else if f.cell == u_from {
                DestCommit::At(u_to)
            } else if f.cell == w_from {
                DestCommit::At(x)
            } else if f.cell == v_from {
                DestCommit::At(w_cell)
            } else {
                DestCommit::At(f.cell)
            };
        }
        match combat_decide_with_terrain(&ctx, &q) {
            TerrainCombatVerdict::Accept {
                mask,
                plan,
                schedule,
            } => {
                assert_ne!(mask, 0);
                assert!(verify_actions_legal(&s, &plan.actions));
                let sched = schedule.expect("must return verified TerrainRelocSchedule");
                assert!(verify_actions_legal(&s, &sched.actions));
            }
            other => panic!(
                "Opus D1 Flood->y / Whirlwind->dst schedule must Accept, got {other:?}"
            ),
        }
    }

    /// Regressions for Carbon `#1616` S1 (`points_to_win >= 2` mid-turn Necromancer-kill board
    /// reset must set `plan.won == true`), S3 (multi-terrain causal chain where `Flood` MUST
    /// relocate onto `p_shared` BEFORE `Earthquake` relocates onto `h_L`), and S4 (`DestCommit::Exiled`
    /// native spawner moving onto a graveyard to relocate before exiling).
    #[test]
    fn w41_carbon_s1_s3_s4_soundness_regressions() {
        // --- S3: Earthquake | Flood causal order (`Flood` before `Earthquake`) ---
        {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0);
            let mut defs = [UnitDef::EMPTY; 24];
            // slot 0: Flood spawner (Ghost-like, speed 1, def 2)
            defs[0] = UnitDef::new(2, 1, 1, 2, 1, 1, false, true, false, false)
                .with_terrain(TerrainKind::Flood);
            // slot 1: Earthquake spawner (Haunt-like, speed 1, def 2)
            defs[1] = UnitDef::new(2, 1, 1, 2, 1, 1, false, true, false, false)
                .with_terrain(TerrainKind::Earthquake);
            // slot 2: non-flying Warg (speed 3 -> Earthquake.allows == true, Flood.allows == false)
            defs[2] = UnitDef::new(2, 1, 1, 2, 3, 1, false, false, false, false);
            // slot 3: Zombie (speed 1 -> Earthquake.allows == false)
            defs[3] = UnitDef::new(1, 0, 1, 1, 1, 1, false, false, false, false);
            s.roster = UnitTable::intern(&defs);
            let u_flood = Unit::slot(0);
            let u_eq = Unit::slot(1);
            let u_warg = Unit::slot(2);
            let u_zom = Unit::slot(3);

            // Geometry:
            //   p_shared = (2, 3), g = (1, 3), u = (2, 2), h_l = (3, 2) [Flood],
            //   w2 = (3, 1) -> d2 = (3, 3) across h_l=(3,2), z1 = (5, 2) -> h_e = (5, 3) [Earthquake].
            let p_shared = idx(2, 3) as u8;
            let g = idx(1, 3) as u8;
            let u = idx(2, 2) as u8;
            let h_l = idx(3, 2) as u8;
            let w2 = idx(3, 1) as u8;
            let d2 = idx(3, 3) as u8;
            let z1 = idx(5, 2) as u8;
            let h_e = idx(5, 3) as u8;
            let f_necro = idx(0, 0) as u8;
            let e_necro = idx(0, 6) as u8;
            assert_eq!(dist(g, p_shared), 1);
            assert_eq!(dist(u, p_shared), 1);
            assert_eq!(dist(u, h_l), 1);
            assert_eq!(dist(w2, h_l), 1);
            assert_eq!(dist(h_l, d2), 1);
            assert_eq!(dist(z1, h_e), 1);
            assert!(dist(g, h_l) > 1);

            let keep = bit(p_shared)
                | bit(g)
                | bit(u)
                | bit(h_l)
                | bit(w2)
                | bit(d2)
                | bit(z1)
                | bit(h_e)
                | bit(f_necro)
                | bit(e_necro);
            s.water = FULL & !keep;
            place(&mut s, 0, Unit::NECROMANCER, f_necro);
            place(&mut s, 0, u_flood, g);
            place(&mut s, 0, u_eq, u);
            place(&mut s, 0, u_warg, w2);
            place(&mut s, 0, u_zom, z1);
            place(&mut s, 1, Unit::NECROMANCER, e_necro);
            set_terrain(&mut s, TerrainKind::Flood, h_l);
            set_terrain(&mut s, TerrainKind::Earthquake, h_e);

            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);
            let mut q = Query {
                fate: vec![Fate::Stay; root0.enemies.len()],
                dest: vec![DestCommit::Open; root0.friends.len()],
            };
            for (fi, f) in root0.friends.iter().enumerate() {
                q.dest[fi] = if f.cell == w2 {
                    DestCommit::At(d2)
                } else if f.cell == z1 {
                    DestCommit::At(h_e)
                } else {
                    DestCommit::At(f.cell)
                };
            }
            match combat_decide_with_terrain(&ctx, &q) {
                TerrainCombatVerdict::Accept {
                    mask,
                    plan,
                    schedule,
                } => {
                    assert_ne!(mask, 0);
                    assert!(verify_actions_legal(&s, &plan.actions));
                    let sched = schedule.expect("S3 must return verified schedule");
                    assert!(verify_actions_legal(&s, &sched.actions));
                }
                other => panic!("Carbon S3 Flood-before-Earthquake chain must Accept, got {other:?}"),
            }
        }

        // --- S4: DestCommit::Exiled native spawner moving onto graveyard to relocate before exiling ---
        {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0);
            let mut defs = [UnitDef::EMPTY; 24];
            // slot 0: Firestorm spawner (Cerberus-like, speed 3, exilable)
            defs[0] = UnitDef::new(2, 1, 1, 2, 3, 1, false, false, false, false)
                .with_terrain(TerrainKind::Firestorm);
            // slot 1: Zombie (def 1 < 4 -> Firestorm blocks)
            defs[1] = UnitDef::new(1, 0, 1, 1, 1, 1, false, false, false, false);
            s.roster = UnitTable::intern(&defs);
            let u_cerb = Unit::slot(0);
            let u_zom = Unit::slot(1);

            let cerb = idx(2, 2) as u8;
            let gy = idx(2, 3) as u8;
            let plain = idx(2, 4) as u8;
            let z_from = idx(5, 2) as u8;
            let h_f = idx(5, 3) as u8;
            let f_necro = idx(0, 0) as u8;
            let e_necro = idx(0, 6) as u8;
            assert_eq!(dist(cerb, gy), 1);
            assert_eq!(dist(gy, plain), 1);
            assert!(dist(cerb, plain) > 1);

            let keep =
                bit(cerb) | bit(gy) | bit(plain) | bit(z_from) | bit(h_f) | bit(f_necro) | bit(e_necro);
            s.water = FULL & !keep;
            s.graveyards = bit(gy);
            place(&mut s, 0, Unit::NECROMANCER, f_necro);
            place(&mut s, 0, u_cerb, cerb);
            place(&mut s, 0, u_zom, z_from);
            place(&mut s, 1, Unit::NECROMANCER, e_necro);
            set_terrain(&mut s, TerrainKind::Firestorm, h_f);

            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);
            let mut q = Query {
                fate: vec![Fate::Stay; root0.enemies.len()],
                dest: vec![DestCommit::Open; root0.friends.len()],
            };
            for (fi, f) in root0.friends.iter().enumerate() {
                q.dest[fi] = if f.cell == cerb {
                    DestCommit::Exiled
                } else if f.cell == z_from {
                    DestCommit::At(h_f)
                } else {
                    DestCommit::At(f.cell)
                };
            }
            assert!(
                can_ever_do_first_native_reloc(&ctx.base, &ctx.info, &root0, &q),
                "Carbon S4: DestCommit::Exiled native spawner must be allowed to move before exiling"
            );
            match combat_decide_with_terrain(&ctx, &q) {
                TerrainCombatVerdict::Accept { plan, .. } => {
                    assert!(verify_actions_legal(&s, &plan.actions));
                }
                other => panic!("Carbon S4 Exiled native spawner must Accept, got {other:?}"),
            }
        }

        // --- S1: points_to_win >= 2 mid-turn Necromancer-kill board reset sets `plan.won == true` ---
        {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0).with_necros([
                NECRO_TERRAIN,
                NECRO_TERRAIN,
            ]);
            s.points_to_win = 2;
            s.scores = [0, 0];
            let mut defs = [UnitDef::EMPTY; 24];
            defs[0] = UnitDef::new(2, 1, 10, 2, 2, 1, false, false, false, false); // killer (atk 10 >= NECRO_TERRAIN def 10)
            s.roster = UnitTable::intern(&defs);
            let killer_u = Unit::slot(0);

            let f_necro = idx(2, 2) as u8;
            let plain = idx(2, 3) as u8;
            let k_from = idx(4, 2) as u8;
            let h_f = idx(4, 3) as u8;
            let e_necro = idx(4, 4) as u8;
            let keep = bit(f_necro) | bit(plain) | bit(k_from) | bit(h_f) | bit(e_necro);
            s.water = FULL & !keep;
            place(&mut s, 0, Unit::NECROMANCER, f_necro);
            place(&mut s, 0, killer_u, k_from);
            place(&mut s, 1, Unit::NECROMANCER, e_necro);
            set_terrain(&mut s, TerrainKind::Firestorm, h_f);

            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);
            let mut q = Query {
                fate: vec![Fate::Kill; root0.enemies.len()],
                dest: vec![DestCommit::Open; root0.friends.len()],
            };
            for (fi, f) in root0.friends.iter().enumerate() {
                q.dest[fi] = if f.cell == k_from {
                    DestCommit::At(h_f)
                } else {
                    DestCommit::At(f.cell)
                };
            }
            match combat_decide_with_terrain(&ctx, &q) {
                TerrainCombatVerdict::Accept { plan, .. } => {
                    assert!(verify_actions_legal(&s, &plan.actions));
                    assert!(
                        plan.won,
                        "Carbon S1: points_to_win=2 mid-turn Necromancer-kill board reset MUST set plan.won=true (winner={}, post_reset={}, scores={:?})",
                        plan.end.winner, plan.end.post_reset_same_turn, plan.end.scores
                    );
                }
                other => panic!("Carbon S1 Necromancer-kill reset must Accept, got {other:?}"),
            }
        }

        // --- B4 (S2): `max_disp_radius_for_state` is NOT capped at 6 (covers board10 dist >= 7) ---
        {
            let mut s = make_w3_state(
                FULL_46_SPELL_MASK,
                &[(SpellId::Stumble, 6), (SpellId::DoubleStumble, 1)],
                10,
                0,
            );
            assert!(
                max_disp_radius_for_state(&s) >= 8,
                "B4: 6 Stumble + 1 DoubleStumble must have displacement radius >= 8, got {}",
                max_disp_radius_for_state(&s)
            );
            #[cfg(feature = "board10")]
            {
                let mut defs = [UnitDef::EMPTY; 24];
                defs[0] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false);
                s.roster = UnitTable::intern(&defs);
                let e_cell = idx(0, 9) as u8;
                let flood_cell = idx(7, 2) as u8;
                assert_eq!(dist(e_cell, flood_cell), 7);
                place(&mut s, 0, Unit::NECROMANCER, idx(9, 0) as u8);
                place(&mut s, 1, Unit::NECROMANCER, idx(0, 0) as u8);
                place(&mut s, 1, Unit::slot(0), e_cell);
                s.set_damage_on(e_cell, 1);
                set_terrain(&mut s, TerrainKind::Flood, flood_cell);
                let rel = relevant_combat_terrain_mask(&s);
                assert_ne!(
                    rel & (1u8 << TerrainKind::Flood.index()),
                    0,
                    "B4: Flood at dist 7 from displaceable enemy must be in relevant_combat_terrain_mask"
                );
            }
        }

        // --- B5 (S5): `terrain_blocks_wit_combat` & `stripped_terrains_for_spec` stay conservative
        //     under `Portal` (friendly relocation) and enemy-Necromancer `TARGET_KILL` (`win_only`) ---
        {
            let mut s_p = make_w3_state(FULL_46_SPELL_MASK, &[(SpellId::Portal, 1)], 4, 0);
            let mut defs = [UnitDef::EMPTY; 24];
            defs[0] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false);
            s_p.roster = UnitTable::intern(&defs);
            let f_cell = idx(0, 0) as u8;
            let far_h = idx(5, 5) as u8;
            place(&mut s_p, 0, Unit::NECROMANCER, idx(0, 1) as u8);
            place(&mut s_p, 0, Unit::slot(0), f_cell);
            place(&mut s_p, 1, Unit::NECROMANCER, idx(6, 6) as u8);
            set_terrain(&mut s_p, TerrainKind::Firestorm, far_h);
            let spec_stay = TurnSpec::empty();
            assert!(
                terrain_blocks_wit_combat(&s_p, &spec_stay, TerrainKind::Firestorm, far_h),
                "B5: Portal in hand must treat any blocked friendly's terrain as relevant regardless of max_spd"
            );
            assert_eq!(
                stripped_terrains_for_spec(&s_p, &spec_stay)[TerrainKind::Firestorm.index()],
                far_h,
                "B5: stripped_terrains_for_spec must not strip terrains when Portal is held"
            );

            let mut s_nk = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0);
            s_nk.roster = UnitTable::intern(&defs);
            let adj_h = idx(0, 2) as u8;
            place(&mut s_nk, 0, Unit::NECROMANCER, idx(0, 1) as u8);
            place(&mut s_nk, 0, Unit::slot(0), f_cell);
            let en = idx(6, 6) as u8;
            place(&mut s_nk, 1, Unit::NECROMANCER, en);
            set_terrain(&mut s_nk, TerrainKind::Firestorm, adj_h);
            let mut spec_nk = TurnSpec::empty();
            spec_nk.targets[en as usize] = TARGET_KILL;
            assert!(
                terrain_blocks_wit_combat(&s_nk, &spec_nk, TerrainKind::Firestorm, idx(1, 0) as u8),
                "B5: enemy-Necro TARGET_KILL must treat stationary friend step-aside hex as blocked"
            );
            assert_eq!(
                stripped_terrains_for_spec(&s_nk, &spec_nk)[TerrainKind::Firestorm.index()],
                adj_h,
                "B5: stripped_terrains_for_spec must not strip terrains on enemy-Necro TARGET_KILL"
            );
        }

        // --- B7 (`#1623`): `win_only` enemy-Necro kill omitting a `DestCommit::At(c != orig)`
        // native anchor move must NEVER false-`Reject` ---
        {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0).with_necros([
                NECRO_TERRAIN,
                NECRO_TERRAIN,
            ]);
            let mut defs = [UnitDef::EMPTY; 24];
            defs[0] = UnitDef::new(2, 1, 10, 2, 1, 1, false, false, false, false); // ground killer (atk 10 >= NECRO_TERRAIN def 10)
            s.roster = UnitTable::intern(&defs);
            let killer_u = Unit::slot(0);

            let c0 = idx(1, 1) as u8;
            let c1 = idx(2, 1) as u8;
            let c2 = idx(3, 1) as u8;
            let c3 = idx(1, 5) as u8;
            let c4 = idx(2, 5) as u8;
            let c5 = idx(3, 5) as u8;
            let keep = bit(c0) | bit(c1) | bit(c2) | bit(c3) | bit(c4) | bit(c5);
            s.water = FULL & !keep;
            place(&mut s, 0, Unit::NECROMANCER, c0);
            place(&mut s, 0, killer_u, c3);
            place(&mut s, 1, Unit::NECROMANCER, c5);
            s.pstate[c5 as usize] |= EXHAUSTED;
            set_terrain(&mut s, TerrainKind::Firestorm, c4);

            // Prove the legal winning sequence exists:
            let winning_seq = [
                MinionsMove::Move { from: c0, to: c1 },
                MinionsMove::SpawnTerrain {
                    unit: c1,
                    terrain: TerrainKind::Firestorm.index() as u8,
                    dst: c2,
                },
                MinionsMove::Move { from: c3, to: c4 },
                MinionsMove::Attack { from: c4, to: c5 },
            ];
            assert!(verify_actions_legal(&s, &winning_seq));

            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);
            let mut q = Query {
                fate: vec![Fate::Kill; root0.enemies.len()],
                dest: vec![DestCommit::Open; root0.friends.len()],
            };
            for (fi, f) in root0.friends.iter().enumerate() {
                q.dest[fi] = if f.cell == c0 {
                    DestCommit::At(c1)
                } else if f.cell == c3 {
                    DestCommit::At(c4)
                } else {
                    DestCommit::At(f.cell)
                };
            }
            assert!(
                !matches!(
                    combat_decide_with_terrain(&ctx, &q),
                    TerrainCombatVerdict::Reject(_)
                ),
                "B7: win_only omitted DestCommit::At(c != orig) anchor move must NEVER false-Reject"
            );
        }

        // --- B7b (`Opus #1630`): `win_only` enemy-Necro kill with >= 2 `DestCommit::At(c != orig)`
        // movers where a second mover `f -> c` occupies the spawner's sole empty plain neighbor `c`
        // must NEVER false-`Reject` (since `f` can legally stay at `orig` under `win_only`) ---
        {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0).with_necros([
                NECRO_TERRAIN,
                NECRO_TERRAIN,
            ]);
            let mut defs = [UnitDef::EMPTY; 24];
            defs[0] = UnitDef::new(2, 1, 10, 2, 1, 1, false, false, false, false); // ground killer (blocked by Firestorm)
            defs[1] = UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false); // non-essential mover f (blocked by Firestorm)
            s.roster = UnitTable::intern(&defs);
            let killer_u = Unit::slot(0);
            let mover_u = Unit::slot(1);

            let s_cell = idx(1, 1) as u8;
            let c = idx(2, 1) as u8;
            let f_orig = idx(3, 1) as u8;
            let k_orig = idx(1, 5) as u8;
            let t = idx(2, 5) as u8;
            let e_necro = idx(3, 5) as u8;
            let keep = bit(s_cell) | bit(c) | bit(f_orig) | bit(k_orig) | bit(t) | bit(e_necro);
            s.water = FULL & !keep;
            place(&mut s, 0, Unit::NECROMANCER, s_cell);
            place(&mut s, 0, mover_u, f_orig);
            place(&mut s, 0, killer_u, k_orig);
            place(&mut s, 1, Unit::NECROMANCER, e_necro);
            s.pstate[e_necro as usize] |= EXHAUSTED;
            set_terrain(&mut s, TerrainKind::Firestorm, t);

            let winning_seq = [
                MinionsMove::SpawnTerrain {
                    unit: s_cell,
                    terrain: TerrainKind::Firestorm.index() as u8,
                    dst: c,
                },
                MinionsMove::Move { from: k_orig, to: t },
                MinionsMove::Attack {
                    from: t,
                    to: e_necro,
                },
            ];
            assert!(verify_actions_legal(&s, &winning_seq));

            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);
            let mut q = Query {
                fate: vec![Fate::Kill; root0.enemies.len()],
                dest: vec![DestCommit::Open; root0.friends.len()],
            };
            for (fi, f) in root0.friends.iter().enumerate() {
                q.dest[fi] = if f.cell == f_orig {
                    DestCommit::At(c)
                } else if f.cell == k_orig {
                    DestCommit::At(t)
                } else {
                    DestCommit::At(f.cell)
                };
            }
            // Directly exercise Part 3 (`#1630`, `#1631`): even when `spec` moves BOTH `f -> c`
            // and `K -> t` (so Part 1 & Part 2 are false), single-pinning `f` at `f_orig` stays
            // non-`Reject` so `win_only_plan_incomplete_reloc` returns `true`.
            let mut spec_f_moved = TurnSpec::empty();
            spec_f_moved.moves[f_orig as usize] = offset_index(f_orig, c).unwrap();
            spec_f_moved.moves[k_orig as usize] = offset_index(k_orig, t).unwrap();
            spec_f_moved.targets[e_necro as usize] = TARGET_KILL;
            let mut bud = ColdSatBudget::unlimited();
            assert!(
                win_only_plan_incomplete_reloc(
                    &ctx,
                    &root0,
                    &q,
                    1u8 << TerrainKind::Firestorm.index(),
                    &spec_f_moved,
                    &mut bud,
                ),
                "B7b Part 3 (Opus #1630): moving optional f->c must still flag incomplete under single-pin"
            );
            assert!(
                !matches!(
                    combat_decide_with_terrain(&ctx, &q),
                    TerrainCombatVerdict::Reject(_)
                ),
                "B7b (Opus #1630): win_only with optional moving friend f->c must NEVER false-Reject"
            );
        }

        // --- B7c (`Carbon #1631`, `legal.rs:8813`): `win_only` enemy-Necro kill omitting a
        // non-Necromancer `Fate::Kill` enemy that occupies an immobile spawner's sole empty plain
        // neighbor must NEVER false-`Reject` ---
        {
            let mut s = make_w3_state(WAVE3_SPELL_MASK, &[], 0, 0).with_necros([
                NECRO_TERRAIN,
                NECRO_TERRAIN,
            ]);
            let mut defs = [UnitDef::EMPTY; 24];
            defs[0] = UnitDef::new(2, 1, 10, 2, 1, 1, false, false, false, false); // ground killer K (blocked by Firestorm)
            defs[1] = UnitDef::new(2, 1, 2, 2, 1, 1, false, false, false, false); // stationary attacker a (kills Zombie e1)
            s.roster = UnitTable::intern(&defs);
            let killer_u = Unit::slot(0);
            let atk_u = Unit::slot(1);

            let s_cell = idx(1, 1) as u8;
            let adj = idx(2, 1) as u8;
            let a_cell = idx(3, 1) as u8;
            let k_orig = idx(1, 5) as u8;
            let t = idx(2, 5) as u8;
            let e_necro = idx(3, 5) as u8;
            let keep = bit(s_cell) | bit(adj) | bit(a_cell) | bit(k_orig) | bit(t) | bit(e_necro);
            s.water = FULL & !keep;
            place(&mut s, 0, Unit::NECROMANCER, s_cell);
            place(&mut s, 1, Unit::ZOMBIE, adj);
            s.pstate[adj as usize] |= EXHAUSTED;
            place(&mut s, 0, atk_u, a_cell);
            place(&mut s, 0, killer_u, k_orig);
            place(&mut s, 1, Unit::NECROMANCER, e_necro);
            s.pstate[e_necro as usize] |= EXHAUSTED;
            set_terrain(&mut s, TerrainKind::Firestorm, t);

            let winning_seq = [
                MinionsMove::Attack {
                    from: a_cell,
                    to: adj,
                },
                MinionsMove::SpawnTerrain {
                    unit: s_cell,
                    terrain: TerrainKind::Firestorm.index() as u8,
                    dst: adj,
                },
                MinionsMove::Move { from: k_orig, to: t },
                MinionsMove::Attack {
                    from: t,
                    to: e_necro,
                },
            ];
            assert!(verify_actions_legal(&s, &winning_seq));

            let ctx = TerrainClearCtx::new(&s);
            let root0 = ctx.root_for_mask(0);
            let mut q = Query {
                fate: vec![Fate::Kill; root0.enemies.len()],
                dest: vec![DestCommit::Open; root0.friends.len()],
            };
            for (fi, f) in root0.friends.iter().enumerate() {
                q.dest[fi] = if f.cell == k_orig {
                    DestCommit::At(t)
                } else {
                    DestCommit::At(f.cell)
                };
            }
            assert!(
                !matches!(
                    combat_decide_with_terrain(&ctx, &q),
                    TerrainCombatVerdict::Reject(_)
                ),
                "B7c (Carbon #1631 / legal.rs:8813): win_only omitted non-Necro Fate::Kill must NEVER false-Reject"
            );
        }
    }
}

#[cfg(test)]
mod w37_t3_terrain_diff_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        candidate_relocs_on_state, eval_mask_assign, max_disp_radius_for_state,
        relevant_clear_mask, relevant_combat_terrain_mask, select_terrain_sources,
        terrain_op_to_move, TerrainClearInfo, TerrainSource, TerrainSourcePareto,
    };
    use crate::bitboard::{bit, cells, has, Bb, FULL};
    use crate::game::{encode_cell, Minions, MinionsState, EXHAUSTED, PHASE_ATTACK};
    use crate::map::{dist, idx, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::spells::{
        SpellId, TerrainOp, FULL_46_SPELL_MASK, NUM_SPELLS, TERRAIN_OP_NATIVE, TERRAIN_OP_SPELL,
        TERRAIN_OP_TERRAFORM,
    };
    use crate::units::{TerrainKind, Unit, NECRO_TERRAIN, NUM_TERRAINS};
    use playground_core::Game;

    fn terrain_clear_info_ref(base: &MinionsState) -> TerrainClearInfo {
        let t0 = base.terrains();
        let mut t0_mask = 0u8;
        for (i, &c) in t0.iter().enumerate() {
            if c != NO_CELL && (c as usize) < NUM_CELLS {
                t0_mask |= 1u8 << i;
            }
        }
        let mut info = TerrainClearInfo {
            t0,
            t0_mask,
            c_normalize: 0,
            c_terrain_spell: [0; NUM_TERRAINS],
            c_terraform: 0,
            has_mana_well: false,
            has_inf_mana: false,
            native_mask: 0,
            phi_0: 0,
            clearable_masks: 1u16,
            min_cards_for_mask: [u8::MAX; 16],
            min_phi_for_mask: [u8::MAX; 16],
        };
        info.min_cards_for_mask[0] = 0;
        info.min_phi_for_mask[0] = 0;
        if !base.spells_enabled || t0_mask == 0 {
            return info;
        }
        let Some(sp) = base.spells.as_deref() else {
            return info;
        };
        let me = base.side;
        let active = sp.cold.active_mask;
        let hand = &sp.cold.hands[me as usize];
        let cnt = |id: SpellId| -> u8 {
            if (active & id.bit()) != 0 {
                hand[id.index()]
            } else {
                0
            }
        };
        info.c_normalize = cnt(SpellId::Normalize);
        for (i, &k) in TerrainKind::ALL.iter().enumerate() {
            info.c_terrain_spell[i] = cnt(SpellId::from_terrain_kind(k));
        }
        info.c_terraform = cnt(SpellId::Terraform);
        info.has_inf_mana = base.side_has_inf_mana(me);
        info.has_mana_well = !info.has_inf_mana && cnt(SpellId::ManaWell) > 0;
        info.phi_0 = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me));

        let necro_banned = sp.terrain_necro_just_picked[me as usize];
        let mut has_ready_friendly = false;
        let mut min_enemy_ward: Option<u8> = None;
        for c in cells(base.side_bb(me)) {
            if (base.pstate[c as usize] & EXHAUSTED) != 0 {
                continue;
            }
            has_ready_friendly = true;
            if let Some((_, u)) = base.piece_at(c) {
                if u == Unit::NECROMANCER && necro_banned {
                    continue;
                }
                info.native_mask |= base.unit_def_for(me, u).terrain_spawn_mask() >> 4;
            }
        }
        if !has_ready_friendly {
            for c in cells(base.side_bb(1 - me)) {
                if (base.pstate[c as usize] & EXHAUSTED) == 0 {
                    let w = base.effective_stats_at(c).ward;
                    min_enemy_ward = Some(min_enemy_ward.map_or(w, |bw| bw.min(w)));
                }
            }
        }
        let tf_min_ward = if has_ready_friendly {
            Some(0u8)
        } else {
            min_enemy_ward
        };
        for m in 1u8..16 {
            if (m & !t0_mask) != 0 {
                continue;
            }
            let mut bits = [0usize; NUM_TERRAINS];
            let mut k = 0usize;
            for i in 0..NUM_TERRAINS {
                if (m & (1u8 << i)) != 0 {
                    bits[k] = i;
                    k += 1;
                }
            }
            let mut best_cards = u8::MAX;
            let mut best_phi = u8::MAX;
            let well_modes: &[bool] = if info.has_mana_well {
                &[false, true]
            } else {
                &[false]
            };
            for &use_well in well_modes {
                let inf = info.has_inf_mana || use_well;
                let base_cards = u8::from(use_well);
                let base_phi = u8::from(use_well);
                if i32::from(base_phi) > info.phi_0 {
                    continue;
                }
                eval_mask_assign(
                    &info,
                    &bits[..k],
                    0,
                    info.c_normalize,
                    info.c_terraform,
                    has_ready_friendly,
                    tf_min_ward,
                    inf,
                    base_cards,
                    base_phi,
                    &mut best_cards,
                    &mut best_phi,
                );
            }
            if best_cards != u8::MAX {
                info.clearable_masks |= 1u16 << m;
                info.min_cards_for_mask[m as usize] = best_cards;
                info.min_phi_for_mask[m as usize] = best_phi;
            }
        }
        info
    }

    fn select_terrain_sources_ref(
        state: &MinionsState,
        kind: TerrainKind,
        dst: u8,
        rem_hand: &[u8; NUM_SPELLS],
        phi_budget: i32,
        has_inf_mana: bool,
        can_hoist_mana_well: bool,
    ) -> TerrainSourcePareto {
        if !state.spells_enabled || !state.is_empty_plain(dst) {
            return TerrainSourcePareto::default();
        }
        let Some(sp) = state.spells.as_deref() else {
            return TerrainSourcePareto::default();
        };
        let me = state.side;
        let active = sp.cold.active_mask;
        let necro_banned = sp.terrain_necro_just_picked[me as usize];
        let mut native_anchor = NO_CELL;
        let mut friendly_anchor = NO_CELL;
        let mut enemy_anchor: Option<(u8, u8)> = None;
        for &nb in &NEIGHBORS[dst as usize] {
            if nb == NO_CELL {
                continue;
            }
            let Some((sd, u)) = state.piece_at(nb) else {
                continue;
            };
            if (state.pstate[nb as usize] & EXHAUSTED) != 0 {
                continue;
            }
            if sd == me {
                if friendly_anchor == NO_CELL || nb < friendly_anchor {
                    friendly_anchor = nb;
                }
                let native_ok = state.unit_def_for(me, u).can_spawn_terrain(kind)
                    && !(u == Unit::NECROMANCER && necro_banned);
                if native_ok && (native_anchor == NO_CELL || nb < native_anchor) {
                    native_anchor = nb;
                }
            } else {
                let w = state.effective_stats_at(nb).ward;
                if enemy_anchor.is_none_or(|(bw, bc)| (w, nb) < (bw, bc)) {
                    enemy_anchor = Some((w, nb));
                }
            }
        }
        if native_anchor != NO_CELL {
            return TerrainSourcePareto {
                primary: Some(TerrainSource {
                    op: TERRAIN_OP_NATIVE,
                    anchor: native_anchor,
                    cards: 0,
                    raw_mana: 0,
                    phi_cost: 0,
                    enemy_anchor: false,
                    needs_mana_well: false,
                }),
                alt_terraform: None,
            };
        }
        let match_spell = SpellId::from_terrain_kind(kind);
        let has_match_spell =
            (active & match_spell.bit()) != 0 && rem_hand[match_spell.index()] > 0;
        let matching_opt = if has_match_spell && friendly_anchor != NO_CELL && phi_budget >= 1 {
            Some(TerrainSource {
                op: TERRAIN_OP_SPELL,
                anchor: friendly_anchor,
                cards: 1,
                raw_mana: 0,
                phi_cost: 1,
                enemy_anchor: false,
                needs_mana_well: false,
            })
        } else {
            None
        };
        let has_tf =
            (active & SpellId::Terraform.bit()) != 0 && rem_hand[SpellId::Terraform.index()] > 0;
        let mut tf_opt: Option<TerrainSource> = None;
        if has_tf {
            let chosen_anchor: Option<(u8, u8, bool)> = if friendly_anchor != NO_CELL {
                Some((friendly_anchor, 0, false))
            } else {
                enemy_anchor.map(|(w, c)| (c, w, true))
            };
            if let Some((anchor, ward, is_enemy)) = chosen_anchor {
                let raw_mana = 1u8.saturating_add(ward);
                let phi_no_well = if has_inf_mana {
                    1
                } else {
                    1u8.saturating_add(raw_mana)
                };
                if i32::from(phi_no_well) <= phi_budget {
                    tf_opt = Some(TerrainSource {
                        op: TERRAIN_OP_TERRAFORM,
                        anchor,
                        cards: 1,
                        raw_mana,
                        phi_cost: phi_no_well,
                        enemy_anchor: is_enemy,
                        needs_mana_well: false,
                    });
                } else if !has_inf_mana && can_hoist_mana_well && phi_budget >= 2 {
                    tf_opt = Some(TerrainSource {
                        op: TERRAIN_OP_TERRAFORM,
                        anchor,
                        cards: 1,
                        raw_mana,
                        phi_cost: 1,
                        enemy_anchor: is_enemy,
                        needs_mana_well: true,
                    });
                }
            }
        }
        if let Some(ms) = matching_opt {
            let alt = tf_opt.filter(|tf| !tf.enemy_anchor && !tf.needs_mana_well);
            TerrainSourcePareto {
                primary: Some(ms),
                alt_terraform: alt,
            }
        } else {
            TerrainSourcePareto {
                primary: tf_opt,
                alt_terraform: None,
            }
        }
    }

    fn candidate_relocs_ref(
        s: &MinionsState,
        kind: TerrainKind,
        avoid_bb: Bb,
        allow_hoist_well: bool,
    ) -> Vec<(TerrainOp, Option<TerrainOp>, TerrainSource)> {
        let Some(sp) = s.spells.as_deref() else {
            return Vec::new();
        };
        let me = s.side;
        let hand = &sp.cold.hands[me as usize];
        let phi = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me));
        let has_inf = s.side_has_inf_mana(me);
        let can_well = allow_hoist_well
            && !has_inf
            && (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0
            && hand[SpellId::ManaWell.index()] > 0;
        let mut cands = Vec::new();
        let plain_mask =
            FULL & !(s.water | s.graveyards | s.terrains_bb() | s.side_bb(0) | s.side_bb(1));
        for dst in cells(plain_mask) {
            let par = select_terrain_sources_ref(s, kind, dst, hand, phi, has_inf, can_well);
            let Some(src) = par.primary else {
                continue;
            };
            if src.needs_mana_well {
                continue;
            }
            let op = src.to_terrain_op(kind, dst);
            let Ok(mv) = terrain_op_to_move(op) else {
                continue;
            };
            if !Minions::is_legal(s, &mv) {
                continue;
            }
            let alt_op = par.alt_terraform.map(|a| a.to_terrain_op(kind, dst));
            let bad_dst = u8::from(has(avoid_bb, dst));
            cands.push((bad_dst, src.cards, src.raw_mana, dst, op, alt_op, src));
        }
        cands.sort_by_key(|&(bad, cards, mana, dst, _, _, _)| (bad, cards, mana, dst));
        cands
            .into_iter()
            .take(4)
            .map(|(_, _, _, _, op, alt, src)| (op, alt, src))
            .collect()
    }

    fn relevant_combat_terrain_mask_ref(base: &MinionsState) -> u8 {
        if !base.spells_enabled {
            return 0;
        }
        let terrains = base.terrains();
        let me = base.side;
        let friends = base.side_bb(me);
        let enemies = base.side_bb(1 - me);
        let max_disp_r = max_disp_radius_for_state(base);
        let (has_wing_clip, has_friendly_sticky) = if max_disp_r > 0 {
            base.spells.as_deref().map_or((false, false), |sp| {
                let act = sp.cold.active_mask;
                let hand = &sp.cold.hands[me as usize];
                let wc = (act & SpellId::WingClip.bit()) != 0 && hand[SpellId::WingClip.index()] > 0;
                let sticky_card =
                    (act & SpellId::Sticky.bit()) != 0 && hand[SpellId::Sticky.index()] > 0;
                let sticky_unit =
                    sp.has_any_dur && cells(friends).any(|f| sp.unit_durs[f as usize].has_sticky());
                (wc, sticky_card || sticky_unit)
            })
        } else {
            (false, false)
        };
        let mut rel = 0u8;
        for (i, &h) in terrains.iter().enumerate() {
            if h == NO_CELL || (h as usize) >= NUM_CELLS {
                continue;
            }
            let kind = TerrainKind::ALL[i];
            let mut needed = false;
            for f in cells(friends) {
                let eff = base.effective_stats_at(f);
                let unst = base.unsticky_stats_at(f);
                let max_spd = eff.speed.max(unst.speed);
                if dist(f, h) <= u32::from(max_spd) && (!kind.allows(&eff) || !kind.allows(&unst)) {
                    needed = true;
                    break;
                }
            }
            if !needed && max_disp_r > 0 {
                let allows_immutable = match kind {
                    TerrainKind::Firestorm | TerrainKind::Whirlwind => true,
                    TerrainKind::Flood => !has_wing_clip,
                    TerrainKind::Earthquake => !has_wing_clip && !has_friendly_sticky,
                };
                for e in cells(enemies) {
                    if dist(e, h) > max_disp_r {
                        continue;
                    }
                    let eff = base.effective_stats_at(e);
                    let unst = base.unsticky_stats_at(e);
                    if eff.necromancer || unst.necromancer {
                        continue;
                    }
                    if base.damage_on(e) == 0
                        && (eff.defense.max(unst.defense) <= 1 || base.is_force_backed(e))
                    {
                        continue;
                    }
                    if allows_immutable && kind.allows(&eff) && kind.allows(&unst) {
                        continue;
                    }
                    needed = true;
                    break;
                }
            }
            if needed {
                rel |= 1u8 << i;
            }
        }
        rel
    }

    fn make_rand_board(rng: &mut ChaCha8Rng, seed: u64) -> MinionsState {
        let mut s = MinionsState::with_bid(0).with_spells_empty_hands(FULL_46_SPELL_MASK, false, seed);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = rng.gen_range(0..=1);
        s.phase = PHASE_ATTACK;
        if rng.gen_bool(0.35) {
            s.necros[s.side as usize] = NECRO_TERRAIN;
        }
        let spell_pool = [
            SpellId::Normalize,
            SpellId::Firestorm,
            SpellId::Earthquake,
            SpellId::Flood,
            SpellId::Whirlwind,
            SpellId::Terraform,
            SpellId::ManaWell,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::WingClip,
            SpellId::Sticky,
        ];
        if let Some(sp) = s.spells.as_deref_mut() {
            sp.mana = rng.gen_range(-2..=6);
            sp.inf_mana = rng.gen_bool(0.2);
            sp.terrain_necro_just_picked[s.side as usize] = rng.gen_bool(0.3);
            let cold = Arc::make_mut(&mut sp.cold);
            for &id in &spell_pool {
                if rng.gen_bool(0.35) {
                    cold.hands[s.side as usize][id.index()] = rng.gen_range(1..=2);
                }
            }
        }
        let units = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let mut used: Bb = 0;
        let mut pick = |rng: &mut ChaCha8Rng| -> u8 {
            loop {
                let c = idx(rng.gen_range(0..10), rng.gen_range(0..10));
                if !has(used, c) {
                    used |= bit(c);
                    return c;
                }
            }
        };
        let n0 = pick(rng);
        let n1 = pick(rng);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        if rng.gen_bool(0.25) {
            s.pstate[n0 as usize] |= EXHAUSTED;
        }
        if rng.gen_bool(0.25) {
            s.pstate[n1 as usize] |= EXHAUSTED;
        }
        let nf = rng.gen_range(0..=5);
        let ne = rng.gen_range(0..=5);
        for _ in 0..nf {
            let c = pick(rng);
            s.cells[c as usize] = encode_cell(0, units[rng.gen_range(0..units.len())]);
            if rng.gen_bool(0.3) {
                s.pstate[c as usize] |= EXHAUSTED;
            }
        }
        for _ in 0..ne {
            let c = pick(rng);
            s.cells[c as usize] = encode_cell(1, units[rng.gen_range(0..units.len())]);
            if rng.gen_bool(0.3) {
                s.pstate[c as usize] |= EXHAUSTED;
            }
            if rng.gen_bool(0.35) {
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.unit_durs[c as usize].ward_bonus = rng.gen_range(1..=3);
                    sp.has_any_dur = true;
                }
            }
        }
        for k in TerrainKind::ALL {
            if rng.gen_bool(0.6) {
                let c = pick(rng);
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.terrains[k.index()] = c;
                }
            }
        }
        s
    }

    #[test]
    fn w37_t3_terrain_clear_info_and_sources_diff_bench() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x37_03_7E44_A110);
        let boards: Vec<MinionsState> = (0..2_000)
            .map(|i| make_rand_board(&mut rng, 0x3703 ^ (i as u64)))
            .collect();

        // 1. Differential + microbench for `TerrainClearInfo::compute` vs recursive `eval_mask_assign`.
        let t_ref = Instant::now();
        let ref_infos: Vec<TerrainClearInfo> =
            boards.iter().map(terrain_clear_info_ref).collect();
        let dt_ref = t_ref.elapsed();

        let t_opt = Instant::now();
        let opt_infos: Vec<TerrainClearInfo> =
            boards.iter().map(TerrainClearInfo::compute).collect();
        let dt_opt = t_opt.elapsed();

        for (i, (r, o)) in ref_infos.iter().zip(opt_infos.iter()).enumerate() {
            assert_eq!(r, o, "TerrainClearInfo mismatch on board {i}");
        }

        // 2. Differential + microbench for `select_terrain_sources` across 200,000+ (board, kind, cell) calls.
        let mut ref_src_hits = 0usize;
        let t_sref = Instant::now();
        let mut ref_srcs = Vec::with_capacity(boards.len() * 4 * 40);
        for (bi, s) in boards.iter().take(600).enumerate() {
            let sp = s.spells.as_deref().unwrap();
            let me = s.side;
            let hand = &sp.cold.hands[me as usize];
            let phi = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me));
            let inf = s.side_has_inf_mana(me);
            let well = !inf
                && (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0
                && hand[SpellId::ManaWell.index()] > 0;
            let kind = TerrainKind::ALL[bi % NUM_TERRAINS];
            for dst in 0..NUM_CELLS as u8 {
                let p = select_terrain_sources_ref(s, kind, dst, hand, phi, inf, well);
                if p.primary.is_some() {
                    ref_src_hits += 1;
                }
                ref_srcs.push(p);
            }
        }
        let dt_sref = t_sref.elapsed();

        let t_sopt = Instant::now();
        let mut opt_idx = 0usize;
        for (bi, s) in boards.iter().take(600).enumerate() {
            let sp = s.spells.as_deref().unwrap();
            let me = s.side;
            let hand = &sp.cold.hands[me as usize];
            let phi = i32::from(sp.mana) + i32::from(sp.cold.hand_size(me));
            let inf = s.side_has_inf_mana(me);
            let well = !inf
                && (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0
                && hand[SpellId::ManaWell.index()] > 0;
            let kind = TerrainKind::ALL[bi % NUM_TERRAINS];
            for dst in 0..NUM_CELLS as u8 {
                let p = select_terrain_sources(s, kind, dst, hand, phi, inf, well);
                assert_eq!(
                    p, ref_srcs[opt_idx],
                    "select_terrain_sources mismatch on board {bi} dst={dst}"
                );
                opt_idx += 1;
            }
        }
        let dt_sopt = t_sopt.elapsed();

        // 3. Differential for `relevant_combat_terrain_mask`, `relevant_clear_mask`, and `candidate_relocs_on_state`.
        let mut reloc_checked = 0usize;
        for (bi, s) in boards.iter().take(600).enumerate() {
            let r_rel = relevant_combat_terrain_mask_ref(s);
            let o_rel = relevant_combat_terrain_mask(s);
            assert_eq!(r_rel, o_rel, "relevant_combat_terrain_mask mismatch on board {bi}");
            let _ = relevant_clear_mask(s, &opt_infos[bi], o_rel);
            let kind = TerrainKind::ALL[bi % NUM_TERRAINS];
            let avoid = bit(idx((bi % 10) as u8, ((bi / 10) % 10) as u8));
            let c_ref = candidate_relocs_ref(s, kind, avoid, false);
            let c_opt = candidate_relocs_on_state(s, kind, avoid, false);
            assert_eq!(
                c_opt.as_slice(),
                c_ref.as_slice(),
                "candidate_relocs_on_state mismatch on board {bi}"
            );
            reloc_checked += 1;
        }

        let sp_info = dt_ref.as_secs_f64() / dt_opt.as_secs_f64().max(1e-9);
        let sp_src = dt_sref.as_secs_f64() / dt_sopt.as_secs_f64().max(1e-9);
        eprintln!(
            "[w37_t3_terrain_diff] TerrainClearInfo(2000): ref={:.2}ms opt={:.2}ms ({sp_info:.2}x) 0 diffs | \
             select_terrain_sources(60000, hits={ref_src_hits}): ref={:.2}ms opt={:.2}ms ({sp_src:.2}x) 0 diffs | \
             rel_mask+cand_relocs({reloc_checked}): 0 diffs",
            dt_ref.as_secs_f64() * 1e3,
            dt_opt.as_secs_f64() * 1e3,
            dt_sref.as_secs_f64() * 1e3,
            dt_sopt.as_secs_f64() * 1e3,
        );
    }
}
