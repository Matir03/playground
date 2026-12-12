//! A turn as a sequence of small, exhaustively enumerable decisions — the
//! action space of the best-first "steps" search (see `docs/minions-steps.md`).
//!
//! The whole-turn [`TurnSpec`] is built one variable at a time, in three stages:
//!
//! 1. **Fates** — every enemy piece, in a shuffled order fixed for the turn, is
//!    declared stay / kill / unsummon.
//! 2. **Moves** — every friendly unit, in a shuffled order fixed for the turn,
//!    picks one of its 37 destination offsets.
//! 3. **Spawns** — every open spawn cell, in a shuffled order, gets nothing or
//!    one affordable unit.
//!
//! Between stages 2 and 3 the attack part is realized, and a declaration the
//! realizer cannot carry out in full is dropped as a dead end, so every complete
//! path through the step tree is exactly one legal turn. Within stages 1 and 2 a
//! child is offered only if a relaxed attack-assignment bound (movement ignores
//! blocking) still admits every declared kill; the realizer is the exact check.
//!
//! Steps with a single legal option within a turn become nodes of their own
//! but are never evaluated (`bfs::build_one`); [`StepState::collapse_forced`]
//! folds them instead, for older saved trees and the expansion benchmark.
//!
//! Everything runs in the mover's canonical frame (the mover is side 0).

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::env::{self, var as env_var};
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::hash::{Hash, Hasher};
use std::iter::once;
use std::mem::{replace, size_of, take, ManuallyDrop, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::{addr_of_mut, drop_in_place, eq as ptr_eq};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::arena::{give_back, take_set, CellList, InlineStack};
use crate::assign::{self, hall_violated, Attacker, Target};
use crate::bitboard::{self, bit, cells, dilate, has, reachable, Bb, FULL};
use crate::clock::Tick;
use crate::game::{
    attack_ring, byte_mask, encode_cell, Minions, MinionsMove, MinionsState, ADJ_WINDOW,
    ATTACKED, EXHAUSTED, MAX_CYCLE, MAX_TURNS, MOVED, PHASE_ATTACK, PHASE_SPAWN, REACH_BALL,
};
use crate::lattice::{flip_applies, flip_arm};
use crate::legal::{
    check_exile as legal_check_exile, check_exile_with_end, construct_only_exile, ctx_of,
    ctx_record, dis_on as legal_dis_on, disprove_spec_exile, eager as legal_eager, fate_try,
    inc_on, inc_verify, inc_verify_on, move_fast_raw, move_try, move_try_edits_exile,
    move_try_exile, move_try_into_exile, on as legal_on, plan_pos, query_from_exile, Edits,
    FateTryCtx, MoveDisproveCtx, NodeMoveCellCtx, NodeMoveDisproveCtx, Reason,
};
use crate::steps::cand_log::{
    Local as CandLogLocal, BUILT as CL_BUILT, CHEAP as CL_CHEAP, EXACT_NO as CL_EXACT_NO,
    EXACT_OK as CL_EXACT_OK, FAST as CL_FAST, LAST_NO as CL_LAST_NO, LAST_OK as CL_LAST_OK,
    NOGOOD as CL_NOGOOD, OWN as CL_OWN, PENDING as CL_PENDING, POOL as CL_POOL,
    RELAXED as CL_RELAXED,
};
use crate::map::{cell_name, dist, rot, NECRO_START, NO_CELL, NUM_CELLS};
use crate::pcb::{
    pcb_enumerate_pareto, pcb_feasible, pcb_feasible_complete_checked, pcb_partial_witness,
    pcb_realize_to_moves, PcbCtx, PcbRealization, CAT3_FAR, CAT3_LESSER, CAT3_PORTAL, CAT3_RAISE,
    CAT3_REPO, CAT3_RETREAT, CAT3_SPAWN, NUM_CAT3,
};
use crate::sat::{
    enumerate_combat_pareto, has_combat_spells, has_disp_spells, verify as sat_verify, Fix,
    SatResult, TurnSat,
};
use crate::spells::{
    canonicalize_repeat_bounced, is_canonical_noop_cast, multiset_total, CombatSpellPlan, DurCast,
    EnemyDisp, PhiEval, SpellColdState, SpellId, SpellTurnSpec, TerrainOp, UnitDur,
    CAT2A_SPELL_MASK, CAT3_SPELL_MASK, MAX_CS_TERRAIN_OPS, MAX_DUR_CASTS, MAX_END_TERRAIN_OPS,
    MAX_ENEMY_DISPS, MAX_VOLUNTARY_DISCARDS, NUM_SPELLS, TERRAIN_OP_NATIVE, TERRAIN_OP_NORMALIZE,
    TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM,
};
use crate::tally::{
    add as tally_add, COMBAT as TALLY_COMBAT, INC as TALLY_INC, LAZY as TALLY_LAZY,
    NC as TALLY_NC, NODECTX as TALLY_NODECTX,
};
use crate::terrain_solve::{
    apply_end_durations_and_settlement, combat_decide_with_terrain, end_terrain_topo_sort,
    in_terrain_solve, select_terrain_sources, TerrainClearCtx, TerrainClearInfo,
    TerrainCombatVerdict, TerrainSourcePareto,
};
use crate::turn::{
    attack_part_combat_only, declared_cycles, kill_damage_against_cells, move_dest_opt,
    offset_index, realize, realize_attack, realize_attack_quiet, realize_combat_with_cspell,
    realize_pcb_turn, TurnSpec, MOVE_DEST, MOVE_EXILE, MOVE_OFF, NO_MOVE, NO_NECRO_PICK,
    N_MOVE_CHOICES, N_OFFSETS, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{
    Attack, TerrainKind, Unit, UnitStats, ADV_NECRO_FULL_NAMES, BUYABLE, LEGACY_NUM_BUYABLE,
    LEGACY_NUM_UNITS, NUM_TERRAINS, NUM_UNITS,
};
use playground_core::Game;

mod plan;
use plan::{plan_realize_exile, plan_realize_scaled_exile, Plan};
use prof::add as prof_add;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Fates,
    Moves,
    Spawns,
    /// The game is over.
    Terminal,
    /// 1-level micro-turn selecting an unused advanced Necromancer on a freshly reset board.
    PickNecro,
    /// Spell Era EOT unit-targeted (`4a`) and global (`4b` `drain`) duration multiset selection.
    EndDurations,
    /// Spell Era EOT card settlement: S0 (alt card), S1 (`mana_well`), S2 (debt discards), S3 (offer pick).
    CardSettlement,
    /// Spell Era Wave 2+ unified post-combat board placement (non-combat moves + spawns + Cat 3).
    PostCombatBoard,
    /// Spell Era Wave 3+ combat-phase spells (terrain / doom / enemy displacement; stubbed in Wave 2).
    CombatSpells,
}

impl Stage {
    /// True for EOT Spell Era stages (`EndDurations` or `CardSettlement`), which operate as
    /// single-variable joint decisions (`var = 0`, keyed by `(choice, cell)`).
    #[inline]
    pub const fn is_spell_stage(self) -> bool {
        matches!(self, Stage::EndDurations | Stage::CardSettlement)
    }

    /// True for all single-variable joint stages (`PostCombatBoard`, `CombatSpells`,
    /// `EndDurations`, `CardSettlement`), all keyed by `(choice, cell)` with `var = 0`.
    #[inline]
    pub const fn is_joint_stage(self) -> bool {
        matches!(
            self,
            Stage::PostCombatBoard
                | Stage::CombatSpells
                | Stage::EndDurations
                | Stage::CardSettlement
        )
    }
}

/// True iff `base` runs the Wave 2+ unified `Stage::PostCombatBoard` pipeline.
#[inline]
pub fn use_pcb_for(base: &MinionsState) -> bool {
    base.spells_enabled
        && base
            .spells
            .as_deref()
            .is_some_and(|sp| (sp.cold.active_mask & CAT3_SPELL_MASK) != 0)
}

/// Sub-phase of `StepState` within `Stage::CardSettlement` (`0` elsewhere).
pub const SPELL_PHASE_NONE: u8 = 0;
pub const SPELL_PHASE_S0_ALT_CARD: u8 = 1;
pub const SPELL_PHASE_S1_WELL: u8 = 2;
pub const SPELL_PHASE_S2_DEBT: u8 = 3;
pub const SPELL_PHASE_S3_OFFER: u8 = 4;
pub const SPELL_PHASE_DONE: u8 = 5;

/// Choice codes for `Stage::PostCombatBoard` (`var = 0`):
/// - `0`: `PCB_DONE_CHOICE` (`slot 75`, `cell = 0`)
/// - `1..=25`: place minion `Unit(choice)` at hex `cell` (`slot 40 + choice`)
/// - `32..=68`: move Necromancer by offset `k = choice - 32` (`slot 3 + k`, `cell = necro_orig`)
pub const PCB_DONE_CHOICE: u8 = 0;
pub const PCB_NECRO_BASE_CHOICE: u8 = 32;

/// Choice codes for `Stage::CombatSpells` (`var = 0`, frozen across Waves 3–6 `#1621 M4`):
/// - `0`: `CS_DONE_CHOICE` (`slot 75`, `cell = 0`)
/// - `1`: `CS_NORMALIZE_CHOICE` (`slot 98`, `cell = h_old`)
/// - `2..=5`: `CS_RELOCATE_BASE_CHOICE + τ` (`slots 99..=102`, `cell = h_new`)
/// - `6`: `CS_DOOM_CHOICE` (`slot 103`, `cell = enemy_cell`)
/// - `7..=42`: `CS_DISP_BASE_CHOICE + k` (`k in 1..=36`, `slots 4..=39`, `cell = enemy_cell`)
pub const CS_DONE_CHOICE: u8 = 0;
pub const CS_NORMALIZE_CHOICE: u8 = 1;
pub const CS_RELOCATE_BASE_CHOICE: u8 = 2;
pub const CS_DOOM_CHOICE: u8 = 6;
pub const CS_DISP_BASE_CHOICE: u8 = 6;

/// Choice codes for `Stage::EndDurations` (`slot = 75 + choice`):
/// - `0`: `END_DUR_DONE` (`slot 75`, `cell = 0`)
/// - `1..=10`: Cat 4a duration `SpellId(27 + choice - 1)` (`slot 76..86`, `cell = target`)
/// - `11`: `Drain` (`SpellId::Drain = 37`, `slot 86`, `cell = 0`)
/// - `12..=16`: Wave-5 Cat 4c `Taunt..SoulCatcher` (`SpellId(38..=42)`, `slot 87..=91`, `cell = target`)
/// - `17`: `Blockade` (`SpellId::Blockade = 43`, `slot 92`, `cell = empty_hex`)
/// - `23`: `Normalize` (`SpellId::Normalize = 14`, `slot 98`, `cell = terrain_hex`)
/// - `24..=27`: `TerrainPlace(τ)` (`τ = choice - 24`, `slot 99..=102`, `cell = dst_hex`)
/// - `28`: `ImpendingDoom` (`SpellId::ImpendingDoom = 13`, `slot 103`, `cell = enemy_hex`)
pub const END_DUR_DONE_CHOICE: u8 = 0;
pub const END_DUR_DRAIN_CHOICE: u8 = 11;
pub const END_DUR_W5_BASE_CHOICE: u8 = 12;
pub const END_DUR_BLOCKADE_CHOICE: u8 = 17;
pub const END_DUR_NORMALIZE_CHOICE: u8 = 23;
pub const END_DUR_TERRAIN_BASE_CHOICE: u8 = 24;
pub const END_DUR_DOOM_CHOICE: u8 = 28;

/// Choice codes for `Stage::CardSettlement` (`slot = 93 + choice`):
/// - `0`: `SETTLE_USE_MANA_WELL` (`slot 93`, `cell = 0`)
/// - `1`: `SETTLE_SKIP_OR_RANDOM_CHOICE` (S0 finalize / S1 skip / S2 random) (`slot 94`, `cell = 0`)
/// - `2`: `SETTLE_DISCARD_CHOICE` (`slot 95`, `cell = spell_id`)
/// - `3`: `SETTLE_PICK_OFFER_CHOICE` (`slot 96`, `cell = spell_id`)
/// - `4`: `SETTLE_ALT_CARD_CHOICE` (S0 Cat 3 disambiguation) (`slot 97`, `cell = spell_id in 20..27`)
pub const SETTLE_USE_WELL_CHOICE: u8 = 0;
pub const SETTLE_SKIP_OR_RANDOM_CHOICE: u8 = 1;
pub const SETTLE_DISCARD_CHOICE: u8 = 2;
pub const SETTLE_PICK_OFFER_CHOICE: u8 = 3;
pub const SETTLE_ALT_CARD_CHOICE: u8 = 4;

/// Multi-realization Pareto frontier carried from `PCB_DONE` through `EndDurations` into
/// `Stage::CardSettlement` `SPELL_PHASE_S0_ALT_CARD` (allocated only when `|M_pcb| > 1`).
#[derive(Clone, Debug)]
pub(crate) struct PcbParetoState {
    /// Post-combat `PHASE_ATTACK` state from which `r*` is materialized once S0 resolves.
    pub s_cs: MinionsState,
    /// All Pareto-minimal realizations `M_pcb` (`|realizations| >= 2`).
    pub realizations: Vec<PcbRealization>,
    /// `min_phi_drop - forced_phi_drop`: subtracted from `phi_no`/`phi_well` in `EndDurations` (`M7`).
    pub extra_phi_drop: u8,
}

/// Per-plan extracted W5/W6 combat fields & post-bounce `Phi` deltas (`B8`, `B10`).
#[derive(Clone, Debug, Default)]
pub(crate) struct CombatPlanExtra {
    /// Enemy Ward ONLY for Cat 1 (`0..8`) + non-disp combat `Trap`/`WildCard(0xFE/0xFD)` (excludes Doom & disp Ward!).
    pub combat_ward_mana: u8,
    pub combat_dooms: u8,
    pub combat_doom_ward_mana: u8,
    /// Non-displacement combat Cat 2a (`Trap` / `WildCard(0xFE/0xFD)`) card spends (`!repeat_spell`).
    pub combat_cat2a_nondisp: [u8; 5],
    /// Displacement combat Cat 2a (`CastSpell2` with `target2 < NUM_CELLS`) card spends (`!repeat_spell`).
    pub combat_cat2a_disp: [u8; 5],
    /// Unrepeated combat spells' `Phi` drop after the last combat bounce (for `PhiEval::compute_with_repeat`).
    pub delta_after_no_well: i32,
    pub delta_after_with_well: i32,
}

/// Multi-realization combat spell Pareto frontier carried from `Moves` into `S0_ALT_CARD` (`#1617 M6`).
#[derive(Clone, Debug)]
pub(crate) struct CombatParetoState {
    /// All Pareto-minimal combat plans (canonically sorted).
    pub plans: Vec<CombatSpellPlan>,
    /// Per-plan extracted W5/W6 combat fields aligned 1:1 with `plans` (`B8`).
    pub extras: Vec<CombatPlanExtra>,
    /// Extra `Phi` drop beyond forced-minimum committed combat cards (`min_phi_drop - forced_phi_drop`).
    pub extra_phi_drop: u8,
    /// Union of `attacked_mask` across all plans (`#1617 M6.3`, for PCB `Retreat`).
    pub attacked_union: Bb,
}

/// Pre-PCB `Stage::CombatSpells` & Wave-3/6 tracking state carried through `PostCombatBoard`,
/// `EndDurations`, and `CardSettlement` (`None` on classic / Wave 1–2 turns).
#[derive(Clone, Debug)]
pub(crate) struct CsState {
    /// Original turn-start cell of each currently-surviving enemy (`orig_of[cur_cell] = orig_cell`).
    pub orig_of: [u8; NUM_CELLS],
    /// Bitboard of all hexes already visited by enemy `e` (keyed by `orig_cell`, `#1618 M4.2`).
    pub trail: [Bb; NUM_CELLS],
    /// Surviving combat units (`committed_combat_dests & s_cs.side_bb(0)`).
    pub combat_units_alive: Bb,
    /// Ready friendly units already assigned to chip an undamaged `Keep` enemy during `CombatSpells`.
    pub used_chippers: Bb,
    /// Bitmask of `cs_terrain_ops` indices that have a friendly `Terraform` alternative (`#1621 M6`).
    pub cs_tf_alt_mask: u8,
    /// Bitmask of `end_terrain_ops` indices that have a friendly `Terraform` alternative (`#1621 M6`).
    pub end_tf_alt_mask: u8,
    /// Current cells of displaced enemies eligible for Hook (f2) pre-displacement `WingClip` (`#1618 M3.3`).
    pub hook_f2_eligible: Bb,
    /// Pre-displacement `dmg_after_chip` per surviving enemy's `orig_cell` (for multi-Trap lethality guard `#1618 M5`).
    pub dmg_after_chip: [u16; NUM_CELLS],
    /// Monotonically committed terrain alt counts `[Firestorm..Whirlwind, Terraform]` during `S0_ALT_CARD`.
    pub terr_alt_committed: [u8; 5],
    /// Number of displacements emitted during combat (before `Stage::CombatSpells`, `B8`/`B11`).
    pub combat_n_disps: u8,
    /// Fixed combat Cat 2a spends (non-disp + combat-disp) when `combat_pareto` has `<= 1` plan (`B8c`).
    pub combat_cat2a_fixed: [u8; 5],
    /// Fixed combat `Repeat` spend when `combat_pareto` is `None` (e.g. `disp_tier3_search`, `R2`).
    pub combat_repeat_fixed: u8,
    /// Unrepeated combat spells' `Phi` drop after the last combat bounce (`max` across plans before S0,
    /// exact chosen-plan delta after `finalize_s0_alt_candidate`, `R3a`).
    pub combat_delta_after_no_well: i32,
    pub combat_delta_after_with_well: i32,
    /// Post-combat origin cells on `s_cs` of units retreated by a unique `|M_pcb| == 1` realization (`B10a/b`).
    pub pcb_retreated_orig_bb: Bb,
}

impl CsState {
    pub(crate) fn from_post_combat(s_cs: &MinionsState, combat_units_alive: Bb) -> Self {
        let mut orig_of = [NO_CELL; NUM_CELLS];
        let mut trail = [0 as Bb; NUM_CELLS];
        let mut dmg_after_chip = [0u16; NUM_CELLS];
        for e in cells(s_cs.side_bb(1)) {
            orig_of[e as usize] = e;
            trail[e as usize] = bit(e);
            dmg_after_chip[e as usize] = s_cs.damage_on(e);
        }
        Self {
            orig_of,
            trail,
            combat_units_alive,
            used_chippers: 0,
            cs_tf_alt_mask: 0,
            end_tf_alt_mask: 0,
            hook_f2_eligible: 0,
            dmg_after_chip,
            terr_alt_committed: [0; 5],
            combat_n_disps: 0,
            combat_cat2a_fixed: [0; 5],
            combat_repeat_fixed: 0,
            combat_delta_after_no_well: 0,
            combat_delta_after_with_well: 0,
            pcb_retreated_orig_bb: 0,
        }
    }
}

/// Extracted combat spell spends + replay state from a `PHASE_ATTACK` action trace (`B6c`, `B8`, `B10`).
struct ExtractedCombatSpends {
    post_state: MinionsState,
    combat_cards: [u8; 8],
    repeat_spent: u8,
    repeat_bounced_plus1: [u8; 2],
    combat_disps: Vec<EnemyDisp>,
    extra: CombatPlanExtra,
}

/// Replay `actions` from `base` (stopping at `EndPhase` or `winner != 0`) and extract exact,
/// non-double-counted combat spell spends, disjoint Wards, `Repeat`-bounced casts, and post-bounce
/// `Phi` deltas (`B6c`, `B8a/b/c/d`, `B10c`).
fn extract_combat_plan_spends(
    base: &MinionsState,
    actions: &[MinionsMove],
    stop_at_end_phase: bool,
) -> Option<ExtractedCombatSpends> {
    let mut cur = base.clone();
    let mut combat_cards = [0u8; 8];
    let mut repeat_spent = 0u8;
    let mut bounced = [0u8; 2];
    let mut n_bounced = 0usize;
    let mut combat_ward_mana = 0u8;
    let mut combat_dooms = 0u8;
    let mut combat_doom_ward_mana = 0u8;
    let mut combat_cat2a_nondisp = [0u8; 5];
    let mut combat_cat2a_disp = [0u8; 5];
    let mut combat_disps: Vec<EnemyDisp> = Vec::new();
    // Buffer `(src, dst, ci, rep, ward_at_cast)` and emit to `combat_disps` ONLY if the enemy
    // survives combat (`#1618 M2.1`, `R1`).
    let mut pending_disps: Vec<(u8, u8, usize, bool, u8)> = Vec::new();
    let mut last_bounce_idx: Option<usize> = None;

    for (idx, &mv) in actions.iter().enumerate() {
        if cur.winner != 0 {
            break;
        }
        if stop_at_end_phase && matches!(mv, MinionsMove::EndPhase) {
            break;
        }
        if !Minions::is_legal(&cur, &mv) {
            return None;
        }
        match mv {
            MinionsMove::CastSpell { spell, target } => {
                let rep = cur.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                    && !spell.is_duration();
                if spell == SpellId::Repeat {
                    repeat_spent = repeat_spent.saturating_add(1);
                } else if spell == SpellId::ManaWell && rep {
                    last_bounce_idx = Some(idx);
                    if n_bounced < 2 {
                        bounced[n_bounced] = (spell as u8) + 1;
                        n_bounced += 1;
                    }
                } else if spell.is_cat1() {
                    let ward = if (target as usize) < NUM_CELLS
                        && cur.piece_at(target).is_some_and(|(sd, _)| sd == 1)
                    {
                        cur.effective_stats_at(target).ward
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    if rep {
                        last_bounce_idx = Some(idx);
                        if n_bounced < 2 {
                            bounced[n_bounced] = (spell as u8) + 1;
                            n_bounced += 1;
                        }
                    } else {
                        combat_cards[spell.index()] =
                            combat_cards[spell.index()].saturating_add(1);
                    }
                } else if spell == SpellId::ImpendingDoom {
                    combat_dooms = combat_dooms.saturating_add(1);
                    if (target as usize) < NUM_CELLS
                        && cur.piece_at(target).is_some_and(|(sd, _)| sd == 1)
                    {
                        combat_doom_ward_mana = combat_doom_ward_mana
                            .saturating_add(cur.effective_stats_at(target).ward);
                    }
                } else if spell == SpellId::Trap {
                    let ward = if (target as usize) < NUM_CELLS
                        && cur.piece_at(target).is_some_and(|(sd, _)| sd == 1)
                    {
                        cur.effective_stats_at(target).ward
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    if rep {
                        last_bounce_idx = Some(idx);
                        if n_bounced < 2 {
                            bounced[n_bounced] = (spell as u8) + 1;
                            n_bounced += 1;
                        }
                    } else {
                        combat_cat2a_nondisp[4] = combat_cat2a_nondisp[4].saturating_add(1);
                    }
                }
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } => {
                let rep = cur.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                    && !spell.is_duration();
                if spell.is_cat1() {
                    let ward = if (target2 as usize) < NUM_CELLS
                        && cur.piece_at(target2).is_some_and(|(sd, _)| sd == 1)
                    {
                        cur.effective_stats_at(target2).ward
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    if rep {
                        last_bounce_idx = Some(idx);
                        if n_bounced < 2 {
                            bounced[n_bounced] = (spell as u8) + 1;
                            n_bounced += 1;
                        }
                    } else {
                        combat_cards[spell.index()] =
                            combat_cards[spell.index()].saturating_add(1);
                    }
                } else if spell.is_cat2a_disp() {
                    let ci = spell.index() - 8;
                    let is_disp = (target as usize) < NUM_CELLS && (target2 as usize) < NUM_CELLS;
                    let ward_at_cast = if (target as usize) < NUM_CELLS
                        && cur.piece_at(target).is_some_and(|(sd, _)| sd == 1)
                    {
                        cur.effective_stats_at(target).ward
                    } else {
                        0
                    };
                    if rep {
                        last_bounce_idx = Some(idx);
                        if n_bounced < 2 {
                            bounced[n_bounced] = (spell as u8) + 1;
                            n_bounced += 1;
                        }
                    }
                    if !is_disp {
                        // Non-displacement combat WildCard(0xFE/0xFD): charge Ward in `combat_ward_mana`
                        // since it has NO entry in `disps_slice()` (`B8a/c`).
                        combat_ward_mana = combat_ward_mana.saturating_add(ward_at_cast);
                        if !rep {
                            combat_cat2a_nondisp[ci] = combat_cat2a_nondisp[ci].saturating_add(1);
                        }
                    } else {
                        pending_disps.push((target, target2, ci, rep, ward_at_cast));
                    }
                }
            }
            _ => {}
        }
        cur = Minions::apply(&cur, &mv);
    }

    // Reconcile buffered combat displacements against final `cur` (`#1618 M2.1`, `R1`):
    // ONLY surviving enemies are recorded in `combat_disps`; killed/unsummoned enemies keep
    // their Ward in `combat_ward_mana` and card spend in `combat_cat2a_nondisp`.
    for (di, &(src, dst, ci, rep, ward_at_cast)) in pending_disps.iter().enumerate() {
        let mut h_final = dst;
        for &(ns, nd, _, _, _) in &pending_disps[(di + 1)..] {
            if ns == h_final {
                h_final = nd;
            }
        }
        let survived = (h_final as usize) < NUM_CELLS
            && cur.piece_at(h_final).is_some_and(|(sd, _)| sd == 1);
        if survived {
            combat_disps.push(EnemyDisp::new(src, dst));
            if !rep {
                combat_cat2a_disp[ci] = combat_cat2a_disp[ci].saturating_add(1);
            }
        } else {
            combat_ward_mana = combat_ward_mana.saturating_add(ward_at_cast);
            if !rep {
                combat_cat2a_nondisp[ci] = combat_cat2a_nondisp[ci].saturating_add(1);
            }
        }
    }

    // Compute exact `Phi` drop of unrepeated combat spells after `last_bounce_idx` (`B10c`).
    let mut delta_after_no_well = 0i32;
    let mut delta_after_with_well = 0i32;
    if let Some(bi) = last_bounce_idx {
        let mut s2 = base.clone();
        for (idx, &mv) in actions.iter().enumerate() {
            if s2.winner != 0 || (stop_at_end_phase && matches!(mv, MinionsMove::EndPhase)) {
                break;
            }
            if idx > bi {
                let spell_info: Option<(SpellId, u8)> = match mv {
                    MinionsMove::CastSpell { spell, target } => Some((spell, target)),
                    MinionsMove::CastSpell2 {
                        spell,
                        target,
                        target2,
                    } => {
                        let wt = if spell.is_cat1() { target2 } else { target };
                        Some((spell, wt))
                    }
                    _ => None,
                };
                if let Some((sp_id, wt)) = spell_info {
                    let rep = s2.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                        && !sp_id.is_duration();
                    if !rep && sp_id != SpellId::Repeat && sp_id != SpellId::ManaWell {
                        let is_c = i32::from(sp_id.is_cantrip());
                        let ward = if (wt as usize) < NUM_CELLS
                            && s2.piece_at(wt).is_some_and(|(sd, _)| sd == 1)
                        {
                            i32::from(s2.effective_stats_at(wt).ward)
                        } else {
                            0
                        };
                        let raw_c = i32::from(sp_id.mana_cost()) + ward;
                        delta_after_no_well += 1 + raw_c - is_c;
                        delta_after_with_well += 1 - is_c;
                    }
                }
            }
            s2 = Minions::apply(&s2, &mv);
        }
    }

    Some(ExtractedCombatSpends {
        post_state: cur,
        combat_cards,
        repeat_spent,
        repeat_bounced_plus1: canonicalize_repeat_bounced(bounced),
        combat_disps,
        extra: CombatPlanExtra {
            combat_ward_mana,
            combat_dooms,
            combat_doom_ward_mana,
            combat_cat2a_nondisp,
            combat_cat2a_disp,
            delta_after_no_well,
            delta_after_with_well,
        },
    })
}

/// Reconcile combat-emitted displacements into `cs_st` (`orig_of`, `trail`, and `dmg_after_chip`
/// keyed by turn-start `orig_cell`, `B8e`).
fn reconcile_combat_disps(
    cs_st: &mut CsState,
    base: &MinionsState,
    s_cs: &MinionsState,
    combat_disps: &[EnemyDisp],
) {
    if combat_disps.is_empty() {
        return;
    }
    let mut cur_to_orig = [NO_CELL; NUM_CELLS];
    let mut trail_by_orig = [0 as Bb; NUM_CELLS];
    for e in cells(base.side_bb(1)) {
        cur_to_orig[e as usize] = e;
        trail_by_orig[e as usize] = bit(e);
    }
    for &d in combat_disps {
        if (d.src as usize) < NUM_CELLS && (d.dst as usize) < NUM_CELLS {
            let orig = if cur_to_orig[d.src as usize] != NO_CELL {
                cur_to_orig[d.src as usize]
            } else {
                d.src
            };
            cur_to_orig[d.src as usize] = NO_CELL;
            cur_to_orig[d.dst as usize] = orig;
            trail_by_orig[orig as usize] |= bit(d.src) | bit(d.dst);
        }
    }
    cs_st.orig_of = [NO_CELL; NUM_CELLS];
    cs_st.trail = [0 as Bb; NUM_CELLS];
    cs_st.dmg_after_chip = [0u16; NUM_CELLS];
    for c_cur in cells(s_cs.side_bb(1)) {
        let orig = if cur_to_orig[c_cur as usize] != NO_CELL {
            cur_to_orig[c_cur as usize]
        } else {
            c_cur
        };
        cs_st.orig_of[c_cur as usize] = orig;
        cs_st.trail[orig as usize] = trail_by_orig[orig as usize] | bit(c_cur);
        cs_st.dmg_after_chip[orig as usize] = s_cs.damage_on(c_cur);
    }
}

/// Compute the bitboard of post-combat `s_cs` origin cells for every unit that executed `Retreat`
/// in `moves` (tracking intermediate moves/repositions/portals/retreats accurately, `B10a/b`).
fn retreated_orig_bb_for_moves(moves: &[MinionsMove]) -> Bb {
    let mut orig_at = [NO_CELL; NUM_CELLS];
    for c in 0..NUM_CELLS {
        orig_at[c] = c as u8;
    }
    let mut ret_bb: Bb = 0;
    for &mv in moves {
        match mv {
            MinionsMove::Move { from, to } => {
                if (from as usize) < NUM_CELLS && (to as usize) < NUM_CELLS {
                    orig_at[to as usize] = orig_at[from as usize];
                    orig_at[from as usize] = NO_CELL;
                }
            }
            MinionsMove::Cycle { len, cells: cyc } => {
                let n = (len as usize).min(cyc.len());
                if n >= 2 {
                    let saved = orig_at[cyc[n - 1] as usize];
                    for i in (1..n).rev() {
                        orig_at[cyc[i] as usize] = orig_at[cyc[i - 1] as usize];
                    }
                    orig_at[cyc[0] as usize] = saved;
                }
            }
            MinionsMove::CastSpell2 {
                spell: SpellId::Retreat,
                target,
                target2,
            } => {
                if (target as usize) < NUM_CELLS && (target2 as usize) < NUM_CELLS {
                    let orig = orig_at[target as usize];
                    if (orig as usize) < NUM_CELLS {
                        ret_bb |= bit(orig);
                    }
                    orig_at[target2 as usize] = orig;
                    orig_at[target as usize] = NO_CELL;
                }
            }
            MinionsMove::CastSpell2 {
                spell: SpellId::Reposition | SpellId::Portal,
                target,
                target2,
            } => {
                if (target as usize) < NUM_CELLS && (target2 as usize) < NUM_CELLS {
                    orig_at[target2 as usize] = orig_at[target as usize];
                    orig_at[target as usize] = NO_CELL;
                }
            }
            MinionsMove::Exile { at } => {
                if (at as usize) < NUM_CELLS {
                    orig_at[at as usize] = NO_CELL;
                }
            }
            _ => {}
        }
    }
    ret_bb
}

/// Restore `s`'s turn-local spell economy fields (`hands[0]`, `pub_spent`, `mana`, `inf_mana`,
/// `repeat_spell`, `mana_drains`) back to clean turn-start `base.spells` while preserving all
/// live board spell state (`unit_durs`, `dmg_hi`, `terrains`, `blockades`, `crit_stacks`,
/// `last_attack_target`, `force_backed`, `spawn_grants`) (`#1617 M6.1`, `B10c`).
pub(crate) fn restore_turn_start_spell_economy(s: &mut MinionsState, base: &MinionsState) {
    if !s.spells_enabled || !base.spells_enabled {
        return;
    }
    if let (Some(dst_sp), Some(base_sp)) = (s.spells.as_deref_mut(), base.spells.as_deref()) {
        dst_sp.mana = base_sp.mana;
        dst_sp.inf_mana = base_sp.inf_mana;
        // Preserve consumed pre-armed `repeat_spell` on `post_reset_same_turn` (`B10c`).
        dst_sp.repeat_spell = base_sp.repeat_spell && dst_sp.repeat_spell;
        dst_sp.mana_drains = base_sp.mana_drains;
        let cold = Arc::make_mut(&mut dst_sp.cold);
        cold.hands[0] = base_sp.cold.hands[0];
        cold.pub_spent = base_sp.cold.pub_spent;
        cold.passed[0] = base_sp.cold.passed[0];
        cold.offered = base_sp.cold.offered;
    }
}

/// Evaluated Spell Era context for `Stage::CombatSpells` / `PostCombatBoard` / `EndDurations` /
/// `CardSettlement` and `lview.rs`.
#[derive(Clone, Debug)]
pub(crate) struct SpellEvalCtx {
    pub base_m0: i32,
    pub h0: i32,
    pub base_inf_mana: bool,
    pub count_s: i32,
    pub cantrips_k: i32,
    pub total_cost_c: i32,
    pub extra_phi_drop: u8,
    pub has_repeat: bool,
    pub mw_bounced: bool,
    pub delta_after_no_well: i32,
    pub delta_after_with_well: i32,
    pub rem_hand: [u8; NUM_SPELLS],
    pub phi: PhiEval,
    pub cur_mana: i32,
}

/// Accumulate card/cantrip/mana deltas of one [`TerrainOp`] (Normalize, Native, MatchingSpell, Terraform).
#[inline]
pub(crate) fn terrain_op_economy(
    board: &MinionsState,
    op: TerrainOp,
    rem_hand: &mut [u8; NUM_SPELLS],
    count_s: &mut i32,
    cantrips_k: &mut i32,
    total_cost_c: &mut i32,
    pub_spent: Option<&mut [u8; NUM_SPELLS]>,
) {
    match op.op {
        TERRAIN_OP_NORMALIZE => {
            let sid = SpellId::Normalize.index();
            rem_hand[sid] = rem_hand[sid].saturating_sub(1);
            if let Some(ps) = pub_spent {
                ps[sid] = ps[sid].saturating_add(1);
            }
            *count_s += 1;
            *cantrips_k += 1;
        }
        TERRAIN_OP_NATIVE => {}
        TERRAIN_OP_SPELL => {
            if let Some(kind) = op.terrain_kind() {
                let sid = SpellId::from_terrain_kind(kind).index();
                rem_hand[sid] = rem_hand[sid].saturating_sub(1);
                if let Some(ps) = pub_spent {
                    ps[sid] = ps[sid].saturating_add(1);
                }
                *count_s += 1;
            }
        }
        TERRAIN_OP_TERRAFORM => {
            let sid = SpellId::Terraform.index();
            rem_hand[sid] = rem_hand[sid].saturating_sub(1);
            if let Some(ps) = pub_spent {
                ps[sid] = ps[sid].saturating_add(1);
            }
            *count_s += 1;
            let ward = if (op.anchor as usize) < NUM_CELLS
                && board.piece_at(op.anchor).is_some_and(|(sd, _)| sd == 1)
            {
                board.effective_stats_at(op.anchor).ward
            } else {
                0
            };
            *total_cost_c += 1 + i32::from(ward);
        }
        _ => {}
    }
}

/// Compute net post-turn terrains and blockades after applying `spec.end_terrain_ops` and
/// `SpellId::Blockade` entries in `spec.durs` on top of `board` (`#1621 M6` `lview.rs` parity).
#[inline]
pub(crate) fn project_end_terrains_and_blockades(
    board: &MinionsState,
    spec: &SpellTurnSpec,
) -> ([u8; NUM_TERRAINS], Bb) {
    let (mut terrains, mut blk) = board
        .spells
        .as_deref()
        .map_or(([NO_CELL; NUM_TERRAINS], 0 as Bb), |sp| {
            (sp.terrains, sp.blockades[0] | sp.blockades[1])
        });
    for &op in spec.end_terrain_ops_slice() {
        if op.op == TERRAIN_OP_NORMALIZE {
            for t in &mut terrains {
                if *t == op.dst {
                    *t = NO_CELL;
                }
            }
        }
    }
    for &op in spec.end_terrain_ops_slice() {
        if op.op != TERRAIN_OP_NORMALIZE {
            if let Some(k) = op.terrain_kind() {
                terrains[k as usize] = op.dst;
            }
        }
    }
    for dc in spec.durs_slice() {
        if dc.spell_id() == Some(SpellId::Blockade) && (dc.target as usize) < NUM_CELLS {
            blk |= bit(dc.target);
        }
    }
    (terrains, blk)
}

impl SpellEvalCtx {
    /// Evaluate exact `PhiEval`, remaining hand, and mana starting from clean turn-start
    /// `base.spells` (deducting all committed Wave 1–6 spends ONCE: `combat_cards`, `combat_dooms`,
    /// `cat2a_cards`, `cs_terrain_ops`, `pcb_cards`, `end_terrain_ops`, `durs`, `repeat_spent`,
    /// and settlement if requested), reading enemy ward from `board_for_durs`, and applying
    /// `extra_phi_drop` (`M7` + `#1617 M5.1/M5.2` + `#1621 M6`).
    pub(crate) fn from_base_and_board(
        base: &MinionsState,
        board_for_durs: &MinionsState,
        spec: &SpellTurnSpec,
        include_settlement: bool,
        extra_phi_drop: u8,
    ) -> Option<Self> {
        Self::from_base_and_board_with_combat_delta(
            base,
            board_for_durs,
            spec,
            include_settlement,
            extra_phi_drop,
            0,
            0,
            0,
            [0; 5],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_base_and_board_with_combat_delta(
        base: &MinionsState,
        board_for_durs: &MinionsState,
        spec: &SpellTurnSpec,
        include_settlement: bool,
        extra_phi_drop: u8,
        combat_after_no_well: i32,
        combat_after_with_well: i32,
        combat_n_disps: usize,
        combat_cat2a: [u8; 5],
    ) -> Option<Self> {
        let sp = base.spells.as_deref()?;
        let base_m0 = i32::from(sp.mana);
        let mut rem_hand = sp.cold.hands[0];
        let h0 = i32::from(multiset_total(&rem_hand));
        let base_inf_mana = sp.inf_mana || base.side_has_inf_mana(0);
        let mut count_s = 0i32;
        let mut cantrips_k = 0i32;
        let mut total_cost_c = 0i32;
        let mut delta_after_no_well = combat_after_no_well;
        let mut delta_after_with_well = combat_after_with_well;
        let mut pre_pcb_no_well = 0i32;
        let mut pre_pcb_with_well = 0i32;

        // 1. Wave 4 Cat 1 combat cards `[0..8]` + raw combat Ward mana.
        for i in 0..8usize {
            let c = spec.combat_cards[i];
            if c == 0 {
                continue;
            }
            let sid = SpellId::from_u8(i as u8).expect("cat1 spell");
            let ci = i32::from(c);
            let is_c = i32::from(sid.is_cantrip());
            let mc = i32::from(sid.mana_cost());
            rem_hand[i] = rem_hand[i].saturating_sub(c);
            count_s += ci;
            if is_c != 0 {
                cantrips_k += ci;
            }
            total_cost_c += ci * mc;
            pre_pcb_no_well += ci * (1 + mc - is_c);
            pre_pcb_with_well += ci * (1 - is_c);
        }
        total_cost_c += i32::from(spec.combat_ward_mana);
        pre_pcb_no_well += i32::from(spec.combat_ward_mana);

        // 2. Wave 5 combat-consumed `ImpendingDoom` (`#1620 M6.2`).
        if spec.combat_dooms > 0 {
            let sid = SpellId::ImpendingDoom.index();
            let cd = i32::from(spec.combat_dooms);
            let cdw = i32::from(spec.combat_doom_ward_mana);
            rem_hand[sid] = rem_hand[sid].saturating_sub(spec.combat_dooms);
            count_s += cd;
            total_cost_c += cd + cdw;
            pre_pcb_no_well += 2 * cd + cdw;
            pre_pcb_with_well += cd;
        }

        // 3. Wave 3 pre-PCB `cs_terrain_ops` (`#1621 M6`).
        let mut cs_terr_no = 0i32;
        let mut cs_terr_with = 0i32;
        for &op in spec.cs_terrain_ops_slice() {
            let before_c = total_cost_c;
            let before_s = count_s;
            let before_k = cantrips_k;
            terrain_op_economy(
                base,
                op,
                &mut rem_hand,
                &mut count_s,
                &mut cantrips_k,
                &mut total_cost_c,
                None,
            );
            let ds = count_s - before_s;
            let dk = cantrips_k - before_k;
            let dc = total_cost_c - before_c;
            cs_terr_no += ds + dc - dk;
            cs_terr_with += ds - dk;
        }
        pre_pcb_no_well += cs_terr_no;
        pre_pcb_with_well += cs_terr_with;

        // 4. Wave 6 Cat 2a displacement cards `[8..=12]` + ward on displaced enemy targets.
        let mut cat2a_total_casts = 0u8;
        let mut c2a_no = 0i32;
        let mut c2a_with = 0i32;
        let mut post_c2a_no = 0i32;
        let mut post_c2a_with = 0i32;
        for i in 0..5usize {
            let c = spec.cat2a_cards[i];
            if c == 0 {
                continue;
            }
            let sid = SpellId::from_u8((8 + i) as u8).expect("cat2a spell");
            let ci = i32::from(c);
            let post_ci = i32::from(c.saturating_sub(combat_cat2a[i]));
            let is_c = i32::from(sid.is_cantrip());
            let mc = i32::from(sid.mana_cost());
            rem_hand[sid.index()] = rem_hand[sid.index()].saturating_sub(c);
            count_s += ci;
            cat2a_total_casts = cat2a_total_casts.saturating_add(c);
            if is_c != 0 {
                cantrips_k += ci;
            }
            total_cost_c += ci * mc;
            c2a_no += ci * (1 + mc - is_c);
            c2a_with += ci * (1 - is_c);
            post_c2a_no += post_ci * (1 + mc - is_c);
            post_c2a_with += post_ci * (1 - is_c);
        }
        // Add enemy Ward for each declared displacement in `spec.disps_slice()` (reading ward
        // from the surviving target's final cell on `board_for_durs`, or `base` if earlier).
        // Only post-combat `disps[combat_n_disps..]` contribute to `post_c2a_no` (`R3b`).
        let disps = spec.disps_slice();
        if !disps.is_empty() {
            for (di, &disp) in disps.iter().enumerate() {
                let mut h_final = disp.dst;
                for nxt in &disps[(di + 1)..] {
                    if nxt.src == h_final {
                        h_final = nxt.dst;
                    }
                }
                let w = if (h_final as usize) < NUM_CELLS
                    && board_for_durs.piece_at(h_final).is_some_and(|(sd, _)| sd == 1)
                {
                    board_for_durs.effective_stats_at(h_final).ward
                } else if (disp.src as usize) < NUM_CELLS
                    && base.piece_at(disp.src).is_some_and(|(sd, _)| sd == 1)
                {
                    base.effective_stats_at(disp.src).ward
                } else {
                    0
                };
                total_cost_c += i32::from(w);
                c2a_no += i32::from(w);
                if di >= combat_n_disps {
                    post_c2a_no += i32::from(w);
                }
            }
        }
        pre_pcb_no_well += c2a_no;
        pre_pcb_with_well += c2a_with;

        // 5. Wave 2 Cat 3 PCB cards `[20..27]`.
        for i in 0..NUM_CAT3 {
            let c = spec.pcb_cards[i];
            if c == 0 {
                continue;
            }
            let sid = 20 + i;
            rem_hand[sid] = rem_hand[sid].saturating_sub(c);
            count_s += i32::from(c);
            if i == CAT3_RETREAT || i == CAT3_LESSER {
                cantrips_k += i32::from(c);
            } else {
                // Non-cantrip Cat 3 reduces `Phi` by 1 (both with and without ManaWell).
                delta_after_no_well += i32::from(c);
                delta_after_with_well += i32::from(c);
            }
        }

        // 6. Wave 3 post-PCB `end_terrain_ops` (`#1621 M6`).
        for &op in spec.end_terrain_ops_slice() {
            let before_c = total_cost_c;
            let before_s = count_s;
            let before_k = cantrips_k;
            terrain_op_economy(
                board_for_durs,
                op,
                &mut rem_hand,
                &mut count_s,
                &mut cantrips_k,
                &mut total_cost_c,
                None,
            );
            let ds = count_s - before_s;
            let dk = cantrips_k - before_k;
            let dc = total_cost_c - before_c;
            delta_after_no_well += ds + dc - dk;
            delta_after_with_well += ds - dk;
        }

        // 7. Cat 4a/4b/4c + Blockade + EndDurations ImpendingDoom `durs`.
        for dc in spec.durs_slice() {
            let Some(spell) = dc.spell_id() else {
                continue;
            };
            rem_hand[spell.index()] = rem_hand[spell.index()].saturating_sub(1);
            count_s += 1;
            let is_c = i32::from(spell.is_cantrip());
            cantrips_k += is_c;
            let ward = if spell.is_enemy_target()
                && (dc.target as usize) < NUM_CELLS
                && board_for_durs.piece_at(dc.target).is_some()
            {
                board_for_durs.effective_stats_at(dc.target).ward
            } else {
                0
            };
            let raw_c = i32::from(spell.mana_cost()) + i32::from(ward);
            total_cost_c += raw_c;
            // Separate `delta_after_no_well` vs `delta_after_with_well` (`#1617 M5.1`)!
            delta_after_no_well += 1 + raw_c - is_c;
            delta_after_with_well += 1 - is_c;
        }

        // 8. Wave 4 `Repeat` (`45`) & bounced spells (`repeat_bounced_plus1`, `#1617 M5.1/M5.2`).
        let mut mw_bounced = false;
        let has_repeat = spec.repeat_spent > 0;
        if spec.repeat_spent > 0 {
            let rep_idx = SpellId::Repeat.index();
            rem_hand[rep_idx] = rem_hand[rep_idx].saturating_sub(spec.repeat_spent);
            count_s += i32::from(spec.repeat_spent);
            // Each `Repeat` has printed Sorcery cost 1M (waived under `inf_mana`, except when
            // bouncing `ManaWell` itself — handled by `mw_bounced` inside `compute_with_repeat`).
            let mut non_mw_repeats = spec.repeat_spent;
            for &b_code in &spec.repeat_bounced_plus1 {
                if b_code == 0 {
                    continue;
                }
                if let Some(bsp) = SpellId::from_u8(b_code - 1) {
                    if bsp == SpellId::ManaWell {
                        mw_bounced = true;
                        non_mw_repeats = non_mw_repeats.saturating_sub(1);
                    } else {
                        if bsp.is_cantrip() {
                            cantrips_k += 1;
                        }
                        total_cost_c += i32::from(bsp.mana_cost());
                    }
                }
            }
            total_cost_c += i32::from(non_mw_repeats);
            if mw_bounced && non_mw_repeats == 0 {
                // Hoisted `Repeat -> ManaWell` runs at turn start (`t = 0`), so ALL unrepeated
                // pre-PCB casts (combat, CS terrain, Cat 2a) execute AFTER the bounce (`B10c`)!
                delta_after_no_well += pre_pcb_no_well;
                delta_after_with_well += pre_pcb_with_well;
            } else if non_mw_repeats > 0 && disps.len() > combat_n_disps {
                // ONLY post-combat `Stage::CombatSpells` Cat 2a displacements execute after
                // combat `Repeat` (never double-counting combat Cat 2a or bounced Ward, `R3b`)!
                delta_after_no_well += post_c2a_no;
                delta_after_with_well += post_c2a_with;
            }
        }

        let mut phi = PhiEval::compute_with_repeat(
            base_m0,
            h0,
            base_inf_mana,
            rem_hand[SpellId::ManaWell.index()],
            count_s,
            cantrips_k,
            total_cost_c,
            has_repeat,
            mw_bounced,
            delta_after_no_well,
            delta_after_with_well,
        );
        if extra_phi_drop > 0 {
            phi.phi_no -= i32::from(extra_phi_drop);
            phi.phi_well -= i32::from(extra_phi_drop);
        }
        if include_settlement {
            if spec.use_mana_well != 0 && !mw_bounced {
                let mw = SpellId::ManaWell.index();
                rem_hand[mw] = rem_hand[mw].saturating_sub(1);
            }
            for &d_id in spec.discards_slice() {
                if (d_id as usize) < NUM_SPELLS {
                    rem_hand[d_id as usize] = rem_hand[d_id as usize].saturating_sub(1);
                }
            }
        }
        let eff_inf_mana = base_inf_mana || (include_settlement && spec.use_mana_well != 0);
        // `#1617 M5.2`: under `eff_inf_mana`, Cantrips STILL add `+1` mana and `Repeat -> ManaWell`
        // pays `-1` before `inf_mana` activates (exact in `phi.mana_with_well`!).
        let cur_mana = (if eff_inf_mana {
            phi.mana_with_well
        } else {
            phi.mana_no_well
        }) + if include_settlement {
            spec.discards_slice().len() as i32
        } else {
            0
        };
        let _ = cat2a_total_casts;
        Some(Self {
            base_m0,
            h0,
            base_inf_mana,
            count_s,
            cantrips_k,
            total_cost_c,
            extra_phi_drop,
            has_repeat,
            mw_bounced,
            delta_after_no_well,
            delta_after_with_well,
            rem_hand,
            phi,
            cur_mana,
        })
    }
}

/// Apply `SpellTurnSpec` to canonical `s` (`side == 0`) at `SPELL_PHASE_DONE` (`#1617 M6.1`,
/// `#1618 M3.3`, `#1620 M7`, `#1621 M3`):
/// 1. Applies committed pre-EOT combat/CS/Cat2a/Repeat economy deltas directly to `s.spells`
///    (since dead combat targets cannot be re-targeted on `post` and `s.post` holds clean
///    turn-start economy for combat/CS/Cat2a/Repeat!).
/// 2. Applies Hook (f2) pre-displacement `WingClip` directly onto `s.spells` without re-checking
///    post-displacement terrain (`#1618 M3.3`).
/// 3. Applies Hook (b) `Minions::apply_doom_chips_in_place` on undamaged `ImpendingDoom` targets
///    (`#1620 M7`).
/// 4. Delegates `ManaWell -> EndDurations Normalize -> (EndTerrainPlace ∪ Blockade) -> unit_durs
///    -> discards -> PickSpell` to `apply_end_durations_and_settlement` (`#1621 M3`).
pub(crate) fn apply_spell_turn_spec(
    s: &mut MinionsState,
    sp: &SpellTurnSpec,
    base: Option<&MinionsState>,
    hook_f2_eligible: Bb,
    mut actions: Option<&mut Vec<MinionsMove>>,
) {
    if !s.spells_enabled {
        return;
    }
    let mw_code = (SpellId::ManaWell as u8) + 1;
    let mw_bounced = sp.repeat_bounced_plus1.contains(&mw_code);

    // 1. Handle hoisted / `Repeat -> ManaWell` first (`#1617 M7`, `B10c`).
    let mut eot_sp = *sp;
    if sp.use_mana_well != 0 && !s.side_has_inf_mana(0) {
        if actions.is_none() {
            // In `StepState` simulation (`s` already deducted `PostCombatBoard` `r_pcb` cards,
            // whereas real `turn_actions` hoists `Repeat -> ManaWell` to `t = 0`), apply the
            // hoisted `Repeat -> ManaWell` / `ManaWell` economy directly without post-PCB
            // `Phi >= 3` re-gating (`B10c`).
            if let Some(st_sp) = s.spells.as_deref_mut() {
                let cold = Arc::make_mut(&mut st_sp.cold);
                if mw_bounced {
                    let rep_idx = SpellId::Repeat.index();
                    cold.hands[0][rep_idx] = cold.hands[0][rep_idx].saturating_sub(1);
                    cold.pub_spent[rep_idx] = cold.pub_spent[rep_idx].saturating_add(1);
                    st_sp.mana = st_sp.mana.saturating_sub(1);
                } else {
                    let mw_idx = SpellId::ManaWell.index();
                    cold.hands[0][mw_idx] = cold.hands[0][mw_idx].saturating_sub(1);
                    cold.pub_spent[mw_idx] = cold.pub_spent[mw_idx].saturating_add(1);
                }
                st_sp.inf_mana = true;
            }
        } else {
            if mw_bounced {
                let rep_mv = MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    target: NO_CELL,
                };
                if Minions::is_legal(s, &rep_mv) {
                    *s = Minions::apply(s, &rep_mv);
                    if let Some(ref mut a) = actions {
                        a.push(rep_mv);
                    }
                }
            }
            let mw_mv = MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            };
            if Minions::is_legal(s, &mw_mv) {
                *s = Minions::apply(s, &mw_mv);
                if let Some(ref mut a) = actions {
                    a.push(mw_mv);
                }
            }
        }
        eot_sp.use_mana_well = 0;
    }

    // 2. Apply committed combat / CS terrain / Cat2a / Repeat economy deltas directly to `s.spells`
    //    (only in `StepState` simulation where `actions.is_none()` and `s` had clean turn-start
    //    economy for combat/CS/Cat2a/Repeat!).
    if actions.is_none() {
        let eff_inf = s.side_has_inf_mana(0);
        let base_ref = base.unwrap_or(s);
        let mut cantrip_gain = 0i32;
        let mut raw_mana_cost = 0i32;
        // Precompute enemy wards for `disps` & `cs_terrain_ops` before mutating `s.spells`.
        let mut disp_ward = 0i32;
        let disps = sp.disps_slice();
        for (di, &disp) in disps.iter().enumerate() {
            let mut h_final = disp.dst;
            for nxt in &disps[(di + 1)..] {
                if nxt.src == h_final {
                    h_final = nxt.dst;
                }
            }
            if (h_final as usize) < NUM_CELLS
                && s.piece_at(h_final).is_some_and(|(sd, _)| sd == 1)
            {
                disp_ward += i32::from(s.effective_stats_at(h_final).ward);
            } else if (disp.src as usize) < NUM_CELLS
                && base_ref.piece_at(disp.src).is_some_and(|(sd, _)| sd == 1)
            {
                disp_ward += i32::from(base_ref.effective_stats_at(disp.src).ward);
            }
        }
        let mut cs_terr_ward = 0i32;
        for &op in sp.cs_terrain_ops_slice() {
            if op.op == TERRAIN_OP_TERRAFORM
                && (op.anchor as usize) < NUM_CELLS
                && base_ref.piece_at(op.anchor).is_some_and(|(sd, _)| sd == 1)
            {
                cs_terr_ward += i32::from(base_ref.effective_stats_at(op.anchor).ward);
            }
        }
        if let Some(st_sp) = s.spells.as_deref_mut() {
            let cold = Arc::make_mut(&mut st_sp.cold);
            let spend_card = |cold: &mut SpellColdState, sid: usize, cnt: u8| {
                if cnt > 0 && sid < NUM_SPELLS {
                    cold.hands[0][sid] = cold.hands[0][sid].saturating_sub(cnt);
                    cold.pub_spent[sid] = cold.pub_spent[sid].saturating_add(cnt);
                }
            };
            for i in 0..8usize {
                let c = sp.combat_cards[i];
                if c > 0 {
                    let sid = SpellId::from_u8(i as u8).expect("cat1");
                    spend_card(cold, i, c);
                    if sid.is_cantrip() {
                        cantrip_gain += i32::from(c);
                    }
                    raw_mana_cost += i32::from(c) * i32::from(sid.mana_cost());
                }
            }
            raw_mana_cost += i32::from(sp.combat_ward_mana);
            if sp.combat_dooms > 0 {
                spend_card(cold, SpellId::ImpendingDoom.index(), sp.combat_dooms);
                raw_mana_cost += i32::from(sp.combat_dooms) + i32::from(sp.combat_doom_ward_mana);
            }
            for &op in sp.cs_terrain_ops_slice() {
                match op.op {
                    TERRAIN_OP_NORMALIZE => {
                        spend_card(cold, SpellId::Normalize.index(), 1);
                        cantrip_gain += 1;
                    }
                    TERRAIN_OP_SPELL => {
                        if let Some(k) = op.terrain_kind() {
                            spend_card(cold, SpellId::from_terrain_kind(k).index(), 1);
                        }
                    }
                    TERRAIN_OP_TERRAFORM => {
                        spend_card(cold, SpellId::Terraform.index(), 1);
                        raw_mana_cost += 1;
                    }
                    _ => {}
                }
            }
            raw_mana_cost += cs_terr_ward;
            for i in 0..5usize {
                let c = sp.cat2a_cards[i];
                if c > 0 {
                    let sid = SpellId::from_u8((8 + i) as u8).expect("cat2a");
                    spend_card(cold, sid.index(), c);
                    if sid.is_cantrip() {
                        cantrip_gain += i32::from(c);
                    }
                    raw_mana_cost += i32::from(c) * i32::from(sid.mana_cost());
                }
            }
            raw_mana_cost += disp_ward;
            let rem_rep = sp.repeat_spent.saturating_sub(u8::from(mw_bounced));
            if rem_rep > 0 {
                spend_card(cold, SpellId::Repeat.index(), rem_rep);
                raw_mana_cost += i32::from(rem_rep);
            }
            for &b_code in &sp.repeat_bounced_plus1 {
                if b_code == 0 || b_code == mw_code {
                    continue;
                }
                if let Some(bsp) = SpellId::from_u8(b_code - 1) {
                    if bsp.is_cantrip() {
                        cantrip_gain += 1;
                    }
                    raw_mana_cost += i32::from(bsp.mana_cost());
                }
            }
            let mana_delta = cantrip_gain - if eff_inf { 0 } else { raw_mana_cost };
            st_sp.mana =
                (i32::from(st_sp.mana) + mana_delta).clamp(i8::MIN as i32, i8::MAX as i32) as i8;
        }
    }

    // 3. Hook (f2) pre-displacement `WingClip` directly on `post` (`#1618 M3.3`):
    //    `s` already has the enemy displaced onto terrain `h_2`, so `Minions::is_legal` would
    //    reject `WingClip` on `h_2`! Apply `WingClip` directly to `unit_durs[h_2]` + hand/mana
    //    and strip it from `eot_sp.durs`.
    if actions.is_none() && hook_f2_eligible != 0 {
        let mut kept_durs = [DurCast {
            spell: 0,
            target: 0,
        }; MAX_DUR_CASTS];
        let mut n_kept = 0usize;
        for &dc in eot_sp.durs_slice() {
            if dc.spell_id() == Some(SpellId::WingClip)
                && (dc.target as usize) < NUM_CELLS
                && has(hook_f2_eligible, dc.target)
                && s.terrain_at(dc.target).is_some()
            {
                let base_st = s.piece_at(dc.target).map(|(sd, u)| s.stats_for(sd, u));
                let ward = s.effective_stats_at(dc.target).ward;
                let eff_inf = s.side_has_inf_mana(0);
                if let (Some(base_st), Some(st_sp)) = (base_st, s.spells.as_deref_mut()) {
                    let wc_idx = SpellId::WingClip.index();
                    let cold = Arc::make_mut(&mut st_sp.cold);
                    if cold.hands[0][wc_idx] > 0 {
                        cold.hands[0][wc_idx] -= 1;
                        cold.pub_spent[wc_idx] = cold.pub_spent[wc_idx].saturating_add(1);
                        let cost = if eff_inf { 0i8 } else { ward.min(i8::MAX as u8) as i8 };
                        st_sp.mana = st_sp.mana.saturating_sub(cost);
                        st_sp.unit_durs[dc.target as usize]
                            .apply_spell(&base_st, SpellId::WingClip);
                        st_sp.refresh_has_any_dur();
                        continue;
                    }
                }
            }
            if n_kept < MAX_DUR_CASTS {
                kept_durs[n_kept] = dc;
                n_kept += 1;
            }
        }
        eot_sp.durs = kept_durs;
        eot_sp.n_durs = n_kept as u8;
    }

    // 4. Hook (b) `apply_doom_chips_in_place` on undamaged `EndDurations` `ImpendingDoom` targets
    //    (`#1620 M7`, safe in both `PHASE_ATTACK` and `PHASE_SPAWN`).
    let mut doom_targets: Vec<u8> = Vec::new();
    for dc in eot_sp.durs_slice() {
        if dc.spell_id() == Some(SpellId::ImpendingDoom)
            && (dc.target as usize) < NUM_CELLS
            && s.damage_on(dc.target) == 0
            && !doom_targets.contains(&dc.target)
        {
            doom_targets.push(dc.target);
        }
    }
    if !doom_targets.is_empty() {
        if let Some(chip_moves) = Minions::apply_doom_chips_in_place(s, &doom_targets) {
            if let Some(ref mut a) = actions {
                a.extend(chip_moves);
            }
        }
    }

    // 5. Unified `#1621 M3` `EndDurations` + `CardSettlement` (`Normalize -> topo(TerrainPlace ∪ Blockade) -> unit_durs -> discards -> PickSpell`).
    let _ = apply_end_durations_and_settlement(s, &eot_sp, None, actions);
}

/// Move `unit_durs` and `dmg_hi` in lockstep for batch relocation `movers` (copying from `src`).
#[inline]
fn move_spell_cells_batch(s: &mut MinionsState, src: &MinionsState, movers: &[(u8, u8)]) {
    if !s.spells_enabled {
        return;
    }
    if let (Some(dst_sp), Some(src_sp)) = (s.spells.as_deref_mut(), src.spells.as_deref()) {
        for &(f, _) in movers {
            dst_sp.unit_durs[f as usize] = UnitDur::EMPTY;
            dst_sp.dmg_hi[f as usize] = 0;
        }
        for &(f, d) in movers {
            dst_sp.unit_durs[d as usize] = src_sp.unit_durs[f as usize];
            dst_sp.dmg_hi[d as usize] = src_sp.dmg_hi[f as usize];
        }
        dst_sp.refresh_has_any_dur();
    }
}

/// Canonical cell of side 0's Necromancer (for anchoring `Stage::PickNecro` variable 0).
#[inline]
pub(crate) fn my_necro_cell(base: &MinionsState) -> u8 {
    let start = NECRO_START[0];
    if matches!(base.piece_at(start), Some((0, u)) if base.stats_for(0, u).necromancer) {
        return start;
    }
    for c in cells(side_bb(base, 0)) {
        if matches!(base.piece_at(c), Some((0, u)) if base.stats_for(0, u).necromancer) {
            return c;
        }
    }
    start
}

/// `STEPS_NC=1`: non-combat units' move options from the witness without a replay ([`StepState::move_options`]);
/// `STEPS_NC_VERIFY=1` replays each such accept into [`NC_STATS`] (realized, not).
fn nc_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_NC").is_ok_and(|v| v == "1"))
}
fn nc_verify() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_NC_VERIFY").is_ok_and(|v| v == "1"))
}
pub static NC_STATS: [std::sync::atomic::AtomicU64; crate::tally::NC_N] = [const { std::sync::atomic::AtomicU64::new(0) }; crate::tally::NC_N];

/// Move-stage option work by combat relevance (index +0 relevant, +1 not): [nodes, candidates past the reach filter,
/// candidates past the incremental check (the slow path)], as pairs.
pub static COMBAT_STATS: [std::sync::atomic::AtomicU64; crate::tally::COMBAT_N] = [const { std::sync::atomic::AtomicU64::new(0) }; crate::tally::COMBAT_N];

/// How [`StepState::raw_step`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawStep {
    More,
    Illegal,
    Leaf,
}

/// What the lattice already knows about deciding the current variable one
/// way (see [`StepState::lattice_options_with`]).
pub(crate) enum Known {
    Nothing,
    /// A subset of the decisions with it is infeasible.
    Refuted,
    /// A complete declaration extending the decisions with it realizes.
    Witness(TurnSpec),
}

/// The lattice's knowledge per choice of the current variable.
pub(crate) type Oracle<'a> = &'a dyn Fn(u8) -> Known;

/// Cached per-turn terrain clearability bitmask (`1` when no terrain on board can be cleared).
#[inline]
pub(crate) fn terrain_clear_masks(base: &MinionsState) -> u16 {
    if !base.spells_enabled || base.terrains_bb() == 0 {
        return 1;
    }
    TerrainClearInfo::compute(base).clearable_masks
}

/// 4-bit mask of terrain kinds that appear in at least one clearable subset of `clearable_masks`.
#[inline]
fn clearable_terrain_bits(clearable_masks: u16) -> u8 {
    if clearable_masks <= 1 {
        return 0;
    }
    let mut bits = 0u8;
    let mut m = clearable_masks >> 1;
    let mut mask = 1u8;
    while m != 0 {
        if (m & 1) != 0 {
            bits |= mask;
        }
        m >>= 1;
        mask += 1;
    }
    bits
}

/// Union of board obstacles that CANNOT be cleared before combat (`all_blockades()`, `water` if
/// `!st.flying`, and active terrains impassable for `st` that are not clearable under `clearable_masks`).
/// Used ONLY in outer candidate pre-filters (`#1621 M2.1`).
#[inline]
pub(crate) fn un_clearable_blocked_bb_for_stats(
    base: &MinionsState,
    st: &UnitStats,
    clearable_masks: u16,
) -> Bb {
    let mut blk = base.all_blockades();
    if !st.flying {
        blk |= base.water;
    }
    if base.spells_enabled && base.terrains_bb() != 0 {
        let clear_bits = clearable_terrain_bits(clearable_masks);
        let terrains = base.terrains();
        for (i, &c) in terrains.iter().enumerate() {
            if c != NO_CELL && (c as usize) < NUM_CELLS && (clear_bits & (1u8 << i)) == 0 {
                if let Some(kind) = TerrainKind::from_u8(i as u8) {
                    if !kind.allows(st) {
                        blk |= bit(c);
                    }
                }
            }
        }
    }
    blk
}

/// Outer-filter passability mask respecting `un_clearable_blocked_bb_for_stats` (`#1621 M2.1`).
#[inline]
pub(crate) fn un_clearable_passable_bb_for_stats(
    base: &MinionsState,
    st: &UnitStats,
    enemies: Bb,
    clearable_masks: u16,
) -> Bb {
    let blk = un_clearable_blocked_bb_for_stats(base, st, clearable_masks);
    if st.flying {
        FULL & !blk
    } else {
        FULL & !(blk | enemies)
    }
}

/// True iff canonical side `base.side` holds any lethal-combat or Cat 2a displacement spell
/// (`SpellId 0..=13`) or faces any Wave-5 enemy combat trigger (`#1617 M2.1`, `#1620 M3.2`, `#1618 M2.1`, `B6a`).
#[inline]
pub(crate) fn has_spell_combat_assist(base: &MinionsState) -> bool {
    has_combat_spells(base) || has_disp_spells(base) || base.has_any_enemy_w5_trigger()
}

/// True iff pure-unit DP / sequential realizers must bail out because `base` has Wave-5 enemy
/// combat triggers (`Taunt`/`Sticky`/`Absorb`/`Undying`/`SoulCatcher`/`ImpendingDoom`),
/// `force_backed` targets, or live `crit_stacks` (`B7`).
#[inline]
fn has_dp_unsupported_spell_state(base: &MinionsState) -> bool {
    base.has_any_enemy_w5_trigger()
        || base.spells.as_deref().is_some_and(|sp| {
            sp.force_backed != 0 || sp.crit_stacks.iter().any(|&c| c > 0)
        })
}

/// True iff side `base.side` holds at least one active Cat 2a spell (`8..=12`) that can be afforded
/// under turn-start `Phi` (including optional `ManaWell`) for Hook (e) dynamic chipper promotion
/// (`#1618 M4.1`).
#[inline]
fn has_affordable_cat2a(base: &MinionsState) -> bool {
    if !has_disp_spells(base) {
        return false;
    }
    let Some(sp) = base.spells.as_deref() else {
        return false;
    };
    let me = base.side;
    let hand = &sp.cold.hands[me as usize];
    let active = sp.cold.active_mask & CAT2A_SPELL_MASK;
    let m0 = i32::from(sp.mana);
    let h0 = i32::from(sp.cold.hand_size(me));
    let inf = base.side_has_inf_mana(me);
    let mw = if (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0 {
        hand[SpellId::ManaWell.index()]
    } else {
        0
    };
    for id in 8usize..=12 {
        if (active & (1u64 << id)) == 0 || hand[id] == 0 {
            continue;
        }
        let sid = SpellId::from_u8(id as u8).expect("cat2a");
        let phi = PhiEval::compute(
            m0,
            h0,
            inf,
            mw,
            1,
            i32::from(sid.is_cantrip()),
            i32::from(sid.mana_cost()),
        );
        if phi.is_legal(1) {
            return true;
        }
    }
    false
}

thread_local! {
    static TERRAIN_CTX_CACHE: RefCell<Option<(u128, u128, Rc<TerrainClearCtx>)>> =
        const { RefCell::new(None) };
    static SPELL_SAT_CACHE: RefCell<Option<(u128, u128, bool, TurnSat)>> =
        const { RefCell::new(None) };
}

/// Reusable per-turn spell-aware `TurnSat::new_with_spells` lookup (builds CaDiCaL clauses once
/// per `(base.key(), base.obs_hash(), allow_exile)` and solves incrementally via assumptions).
fn spell_sat_complete(base: &MinionsState, fixes: &[Fix], allow_exile: bool) -> SatResult {
    let bk = base.key();
    let oh = base.obs_hash();
    SPELL_SAT_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let reuse = slot
            .as_ref()
            .is_some_and(|(k, o, ex, _)| *k == bk && *o == oh && *ex == allow_exile);
        if !reuse {
            *slot = Some((bk, oh, allow_exile, TurnSat::new_with_spells(base, allow_exile)));
        }
        let (_, _, _, sat) = slot.as_mut().expect("spell sat");
        sat.complete(fixes)
    })
}

/// Fetch or initialize the cached per-turn `Rc<TerrainClearCtx>`, releasing `TERRAIN_CTX_CACHE`'s
/// `RefCell` borrow before returning so nested calls can never trigger `RefCell already borrowed`.
fn terrain_ctx_for(base: &MinionsState, bk: u128, oh: u128) -> Rc<TerrainClearCtx> {
    TERRAIN_CTX_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let reuse = slot
            .as_ref()
            .is_some_and(|(k, o, _)| *k == bk && *o == oh);
        if !reuse {
            *slot = Some((bk, oh, Rc::new(TerrainClearCtx::new(base))));
        }
        Rc::clone(&slot.as_ref().expect("terrain ctx").2)
    })
}

/// Cached [`combat_decide_with_terrain`] entry that drops `TERRAIN_CTX_CACHE`'s borrow strictly
/// before invoking the terrain solver.
fn decide_with_terrain_cached(
    base: &MinionsState,
    bk: u128,
    oh: u128,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
    allow_exile: bool,
) -> TerrainCombatVerdict {
    let ctx = terrain_ctx_for(base, bk, oh);
    let root0 = ctx.root_for_mask(0);
    let q = query_from_exile(&root0, spec, fated, moved, allow_exile);
    combat_decide_with_terrain(&ctx, &q)
}

/// Unified combat feasibility check routing through `combat_decide_with_terrain` whenever `base`
/// has clearable terrains (`#1621 M2`), and `legal_check_exile` otherwise (or on re-entry from
/// inside `combat_decide_with_terrain` / non-terrain combat fallbacks).
fn combat_check_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
    allow_exile: bool,
) -> Option<Result<(TurnSpec, Vec<MinionsMove>), Reason>> {
    if in_terrain_solve() || terrain_clear_masks(base) <= 1 {
        return legal_check_exile(base, spec, fated, moved, allow_exile);
    }
    let bk = base.key();
    let oh = base.obs_hash();
    match decide_with_terrain_cached(base, bk, oh, spec, fated, moved, allow_exile) {
        TerrainCombatVerdict::Accept { mut plan, .. } => {
            let mut w = plan.spec;
            w.spawns = spec.spawns;
            if !plan.won
                && !matches!(plan.actions.last(), Some(MinionsMove::EndPhase))
            {
                plan.actions.push(MinionsMove::EndPhase);
            }
            Some(Ok((w, plan.actions)))
        }
        TerrainCombatVerdict::Reject(r) => Some(Err(r)),
        TerrainCombatVerdict::Undecided(_) => None,
    }
}

/// (2026-11-17) A turn's start position and the declaration that led to it ([`StepState::base`]); derefs to the
/// position. No `PartialEq`: compare `.state`.
#[derive(Clone, Debug)]
pub struct TurnBase {
    pub state: MinionsState,
    /// The complete declaration of the turn that led to this one, in that turn's canonical frame (empty at a tree's
    /// start): what [`turn_actions`] turns back into atomic moves.
    pub done: TurnSpec,
    /// Cached `state.key()` (computed at most once per turn; deferred on lazy sinks).
    base_key: OnceLock<u128>,
    /// Cached Wave-3 terrain clearability info (computed at most once per turn).
    terrain_info: OnceLock<TerrainClearInfo>,
}

impl TurnBase {
    #[inline]
    fn new(state: MinionsState, done: TurnSpec, key: Option<u128>) -> Self {
        let base_key = match key {
            Some(k) => OnceLock::from(k),
            None => OnceLock::new(),
        };
        TurnBase {
            state,
            done,
            base_key,
            terrain_info: OnceLock::new(),
        }
    }

    /// Cached 128-bit position key of `self.state`.
    #[inline]
    pub(crate) fn base_key(&self) -> u128 {
        *self.base_key.get_or_init(|| self.state.key())
    }

    /// Cached Wave-3 terrain clearability summary of `self.state`.
    #[inline]
    pub(crate) fn terrain_clear_info(&self) -> &TerrainClearInfo {
        self.terrain_info
            .get_or_init(|| TerrainClearInfo::compute(&self.state))
    }
}

impl Deref for TurnBase {
    type Target = MinionsState;
    #[inline]
    fn deref(&self) -> &MinionsState {
        &self.state
    }
}

/// Fixed-capacity stack list of option codes (`<= 40`; max move choices = 38, spawns <= 27, fates <= 3).
#[derive(Clone, Copy)]
pub(crate) struct OptList {
    len: u8,
    v: [u8; 40],
}

const _: () = assert!(N_MOVE_CHOICES <= 40);
const _: () = assert!(1 + BUYABLE.len() <= 40);

impl OptList {
    #[inline]
    pub(crate) const fn new() -> Self {
        OptList { len: 0, v: [0; 40] }
    }

    #[inline]
    pub(crate) fn push(&mut self, x: u8) {
        debug_assert!((self.len as usize) < self.v.len());
        self.v[self.len as usize] = x;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.v[..self.len as usize]
    }

    #[inline]
    pub(crate) fn to_vec(&self) -> Vec<u8> {
        self.as_slice().to_vec()
    }
}

impl Default for OptList {
    #[inline]
    fn default() -> Self {
        OptList::new()
    }
}

impl Deref for OptList {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Debug for OptList {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

/// Per-node amortized legality context shared across all undecided variables at a
/// `Stage::Fates` or `Stage::Moves` node during `prepare_inner` / `prep_compute_inner`:
/// - `Stage::Moves`: shares [`NodeMoveDisproveCtx`] (`Root`, `Query`, `targets`, `stays`,
///   `committed_base`, and lazily-computed parent `cert_base`) across all undecided friends.
/// - `Stage::Fates`: shares [`FateTryCtx`] (precomputed `empty`, `can_atk_here`, `any_threat_bb`,
///   and per-mover `raw_reach`) across all undecided enemies.
/// - Also caches `ctx_of(&base, &witness)` once per node when `StepState::ictx` is absent on `&self`.
#[derive(Default)]
pub(crate) struct NodeOptCtx {
    move_dctx: Option<NodeMoveDisproveCtx>,
    fate_ctx: Option<FateTryCtx>,
    ictx_loaded: bool,
    ictx: Option<MinionsState>,
}

enum MoveDisprover<'a> {
    LazyNode(&'a mut Option<NodeMoveDisproveCtx>),
    ActiveNode(NodeMoveCellCtx<'a>),
    LazyLocal,
    ActiveLocal(MoveDisproveCtx),
}

impl<'a> MoveDisprover<'a> {
    #[inline]
    fn new(slot: Option<&'a mut Option<NodeMoveDisproveCtx>>) -> Self {
        match slot {
            Some(s) => Self::LazyNode(s),
            None => Self::LazyLocal,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn disprove_move(
        &mut self,
        base: &MinionsState,
        spec: &TurnSpec,
        enemies: &[u8],
        decided_before: &[u8],
        c: u8,
        allow_exile: bool,
        k: u8,
        has_more_cands: bool,
    ) -> Option<Reason> {
        match self {
            Self::ActiveNode(ctx) => ctx.disprove_move(k, has_more_cands),
            Self::ActiveLocal(ctx) => ctx.disprove_move(k, has_more_cands),
            Self::LazyNode(_) => {
                let Self::LazyNode(slot) = replace(self, Self::LazyLocal) else {
                    unreachable!()
                };
                let node = slot.get_or_insert_with(|| {
                    NodeMoveDisproveCtx::new(base, spec, enemies, decided_before, allow_exile)
                });
                let mut cell = node.for_cell(c);
                let r = cell.disprove_move(k, has_more_cands);
                *self = Self::ActiveNode(cell);
                r
            }
            Self::LazyLocal => {
                let mut ctx =
                    MoveDisproveCtx::new(base, spec, enemies, decided_before, c, allow_exile);
                let r = ctx.disprove_move(k, has_more_cands);
                *self = Self::ActiveLocal(ctx);
                r
            }
        }
    }
}

/// Snapshot captured right before `SPELL_PHASE_DONE` (`apply_spell_turn_spec` + `EndPhase`)
/// so a root `Lattice` can realize the exact same mover turn across `K` paired PIMC worlds
/// `w_0..w_{K-1}` without replaying combat/moves/PCB (`A1`).
#[derive(Clone, Debug)]
pub(crate) struct PreDoneSpellSink {
    pub(crate) post: Arc<MinionsState>,
    pub(crate) base: Arc<MinionsState>,
    pub(crate) hook_f2: Bb,
    pub(crate) parent_flipped: bool,
}

/// One turn under construction.
#[derive(Clone, Debug)]
pub struct StepState {
    /// Start-of-turn position, canonical (mover = side 0), with the declaration that led to it ([`Self::done`]).
    /// Shared (2026-11-04 node slimming): every state of a turn has the same one. (2026-11-17) One Arc for both
    /// (they are replaced together): half the reference counting per state copy.
    pub base: Arc<TurnBase>,
    /// Whether `base` is the real position rotated (the real mover is side 1).
    pub flipped: bool,
    /// Whether non-necromancer minions may use `MOVE_EXILE` during certification,
    /// `legal::check`/`disprove`, `exact_realize`, and `TurnSat` (`false` for 46-slot models).
    pub allow_exile: bool,
    /// Whether `enemies`/`friends` turn lists have been materialized (`false` only on lazy sinks
    /// created via [`Self::begin_canonical_lazy`] prior to [`Self::ensure_turn_lists`]).
    lists_ready: bool,
    /// Set if [`Self::finish_moves`] failed in release builds so the state is classified as
    /// `Kind::Dead` rather than emitting a bogus `winner == 0` terminal draw.
    pub(crate) invalid: bool,
    /// Turn counter of the search root (used ONLY in [`Self::terminal_value`] so no-cap
    /// searches and `turns_left > MAX_TURNS` tiebreaks measure depth from the current root).
    pub root_turn: u16,
    pub spec: TurnSpec,
    pub enemies: CellList,
    pub friends: CellList,
    pub spawn_cells: CellList,
    pub stage: Stage,
    /// Sub-phase within `Stage::CardSettlement` (`SPELL_PHASE_NONE` elsewhere).
    pub spell_phase: u8,
    pub idx: usize,
    /// Destinations claimed by decided friendly moves.
    pub claimed: Bb,
    /// During `Spawns`/`PostCombatBoard`/`EndDurations`/`CardSettlement`: the active post-attack
    /// or post-PCB state.
    pub post: Option<Arc<MinionsState>>,
    /// Precomputed Wave 2+ `PostCombatBoard` context for the current `(Fates, CombatMoves)` core.
    pub(crate) pcb_ctx: Option<Arc<PcbCtx>>,
    /// Multi-realization Pareto frontier carried from `PCB_DONE` into `S0_ALT_CARD` (`None` when `|M_pcb| <= 1`).
    pub(crate) pcb_pareto: Option<Arc<PcbParetoState>>,
    /// Wave-4/5/6 combat spell Pareto frontier carried from `Moves` into `S0_ALT_CARD`.
    pub(crate) combat_pareto: Option<Arc<CombatParetoState>>,
    /// Wave-3/6 pre-PCB `CombatSpells` tracking (enemy trails, chippers, Terraform alts, Hook f2).
    pub(crate) cs_state: Option<Arc<CsState>>,
    /// Pre-`SPELL_PHASE_DONE` snapshot on completed spell sinks for paired `K`-world realization (`A1`).
    pub(crate) pre_done: Option<Arc<PreDoneSpellSink>>,
    /// Turn-order salt; the same salt and position give the same orders.
    pub salt: u64,
    /// The current step's options and, parallel, a witness for each: a
    /// complete fates+moves declaration that extends the decisions with that
    /// option and realizes in full. Computed once, cached.
    opts: Option<Box<(Vec<u8>, Vec<TurnSpec>)>>,
    /// A realizable completion of the decisions so far (see `opts`). Every
    /// option offered has one, so the step tree has no dead ends.
    witness: TurnSpec,
    /// (2026-11-15) The witness's end-of-plan position (`STEPS_INC`'s context), carried by the
    /// node: derived from the parent's by the same append ([`crate::legal::move_try`] / `fate_try`) that certified
    /// the option, instead of the witness-keyed cache. Not part of the digest (a cache).
    ictx: Option<Arc<MinionsState>>,
}

/// Per-thread `Box<StepState>` pool cap (`512 * ~1 KiB = 512 KiB/thread`, `<= 8 MiB` across 16 threads).
const STEP_POOL_CAP: usize = 512;

thread_local! {
    static STEP_POOL: RefCell<Vec<Box<MaybeUninit<StepState>>>> =
        const { RefCell::new(Vec::new()) };
}

#[inline]
fn alloc_step_uninit() -> Box<MaybeUninit<StepState>> {
    STEP_POOL
        .try_with(|p| p.borrow_mut().pop())
        .ok()
        .flatten()
        .unwrap_or_else(|| Box::<StepState>::new_uninit())
}

/// Heap-allocated [`StepState`] backed by a bounded per-thread slab pool (`STEP_POOL_CAP`/thread).
/// Drops owning fields (`base`/`post`/`opts`/`ictx`) in place on recycle and returns excess slots
/// to the global allocator so `compact_cold` still releases bulk RAM.
#[repr(transparent)]
pub(crate) struct PooledState(ManuallyDrop<Box<StepState>>);

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<PooledState>;
};

impl PooledState {
    #[inline]
    pub(crate) fn new(st: StepState) -> Self {
        let mut b = alloc_step_uninit();
        b.write(st);
        // SAFETY: `b` was just initialized by `write`.
        PooledState(ManuallyDrop::new(unsafe { b.assume_init() }))
    }

    #[inline]
    pub(crate) fn into_box(self) -> Box<StepState> {
        let mut me = ManuallyDrop::new(self);
        // SAFETY: `me` will not run `PooledState::drop`, so taking `me.0` transfers ownership once.
        unsafe { ManuallyDrop::take(&mut me.0) }
    }
}

impl Deref for PooledState {
    type Target = StepState;
    #[inline]
    fn deref(&self) -> &StepState {
        &self.0
    }
}

impl DerefMut for PooledState {
    #[inline]
    fn deref_mut(&mut self) -> &mut StepState {
        &mut self.0
    }
}

impl Clone for PooledState {
    fn clone(&self) -> Self {
        let mut b = alloc_step_uninit();
        let p = b.as_mut_ptr();
        let s: &StepState = self;
        // SAFETY: Every field of `StepState` is initialized below before `assume_init`.
        unsafe {
            s.write_child_raw(p, &s.witness);
            addr_of_mut!((*p).opts).write(s.opts.clone());
            addr_of_mut!((*p).ictx).write(s.ictx.clone());
            PooledState(ManuallyDrop::new(b.assume_init()))
        }
    }
}

impl Debug for PooledState {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(&**self, f)
    }
}

impl Drop for PooledState {
    fn drop(&mut self) {
        // Compile-time exhaustiveness guard: adding a field to `StepState` updates this check.
        let StepState {
            base: _,
            flipped: _,
            allow_exile: _,
            lists_ready: _,
            invalid: _,
            root_turn: _,
            spec: _,
            enemies: _,
            friends: _,
            spawn_cells: _,
            stage: _,
            spell_phase: _,
            idx: _,
            claimed: _,
            post: _,
            pcb_ctx: _,
            pcb_pareto: _,
            combat_pareto: _,
            cs_state: _,
            pre_done: _,
            salt: _,
            opts: _,
            witness: _,
            ictx: _,
        } = &**self.0;
        // SAFETY: `self.0` is taken once inside `Drop`.
        let boxed: Box<StepState> = unsafe { ManuallyDrop::take(&mut self.0) };
        let raw: *mut StepState = Box::into_raw(boxed);
        // SAFETY: `raw` points to an initialized `StepState` allocated via `Box`.
        // `drop_in_place` runs destructors only for owning fields (`base`, `post`, `opts`, `ictx`),
        // then we recycle the raw `Box<MaybeUninit<StepState>>` into TLS up to `STEP_POOL_CAP`.
        unsafe {
            drop_in_place(raw);
            let uninit: Box<MaybeUninit<StepState>> =
                Box::from_raw(raw.cast::<MaybeUninit<StepState>>());
            let _ = STEP_POOL.try_with(|p| {
                let mut pool = p.borrow_mut();
                if pool.len() < STEP_POOL_CAP {
                    pool.push(uninit);
                }
            });
        }
    }
}

const FC_POST_SLOTS: usize = 32;

struct FcPostEntry {
    base_ptr: usize,
    base_key: u128,
    allow_exile: bool,
    combat_mask: Bb,
    fc_targets: [u8; NUM_CELLS],
    fc_moves: [u8; NUM_CELLS],
    spell_sig: Option<Box<(u128, [UnitDur; NUM_CELLS], [u16; NUM_CELLS], [u8; NUM_TERRAINS], [Bb; 2])>>,
    fc_post: MinionsState,
}

thread_local! {
    static FC_POST_CACHE: RefCell<Vec<Option<FcPostEntry>>> =
        const { RefCell::new(Vec::new()) };
}

/// Number of release-mode `finish_moves() == false` fallbacks that marked a `StepState` invalid.
pub(crate) static FINISH_MOVES_FAIL: AtomicU64 = AtomicU64::new(0);

/// Total `finish_moves() == false` invalid-state fallbacks observed process-wide.
pub fn finish_moves_fail_count() -> u64 {
    FINISH_MOVES_FAIL.load(Ordering::Relaxed)
}

/// Number of times `exact_complete_exile` fell back to `TurnSat` after `Exact::Unknown`.
pub(crate) static EXACT_SAT_FALLBACK: AtomicU64 = AtomicU64::new(0);

/// Total `exact_complete_exile` `TurnSat` completeness fallbacks observed process-wide.
pub fn exact_sat_fallback_count() -> u64 {
    EXACT_SAT_FALLBACK.load(Ordering::Relaxed)
}

/// Lattice nodes carry their incremental context (see `StepState::ictx`); `STEPS_NODECTX=0`: the witness-keyed
/// cache only (as before 2026-11-15; same options and nodes, ~6% more tier-2 instructions).
pub fn nodectx_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_NODECTX").map_or(true, |v| v != "0"))
}

/// Features of a node, for the value nets. Sparse indices are `plane * NUM_CELLS + cell`.
pub const SPARSE_PLANES: usize = 26;
pub const SPARSE_DIM: usize = SPARSE_PLANES * NUM_CELLS;
pub const N_SCALARS_S16: usize = 16;
pub const N_SCALARS: usize = 22;

/// Populate the 6 multi-point match scalars `sc[16..22]` from canonical `base`.
#[inline]
pub fn write_mp_scalars(base: &MinionsState, sc: &mut [f32; N_SCALARS]) {
    let pts_left_me = base.points_to_win.saturating_sub(base.scores[0]);
    let pts_left_opp = base.points_to_win.saturating_sub(base.scores[1]);
    sc[16] = u8::from(base.spawn_locked) as f32;
    sc[17] = f32::from(pts_left_me) / 3.0;
    sc[18] = f32::from(pts_left_opp) / 3.0;
    sc[19] = (f32::from(pts_left_opp) - f32::from(pts_left_me)) / 3.0;
    sc[20] = u8::from(pts_left_me > 1) as f32;
    sc[21] = u8::from(pts_left_opp > 1) as f32;
}
#[cfg(not(feature = "board10"))]
pub const MAX_ACTIVE: usize = 96;
/// board10 (2026-11-10): bigger armies on 100 cells.
#[cfg(feature = "board10")]
pub const MAX_ACTIVE: usize = 192;

/// Plane indices.
pub const P_UNITS: usize = 0; // 12 planes: mover units 0..6, opponent 6..12
pub const P_GRAVE: usize = 12;
pub const P_DEC_FRIEND: usize = 13;
pub const P_DEC_ENEMY: usize = 14;
pub const P_DEC_SPAWN: usize = 15;
pub const P_NEXT: usize = 16;
/// Hexes whose enemy is fated this turn: killed, unsummoned, and a one-hot of
/// the unit that stood there (6 planes, by `Unit` index). The projected board
/// has removed it, but which unit it was still constrains the rest of the
/// turn (who attacked it, which hexes it blocked) and cannot be read back.
pub const P_KILLED: usize = 17;
pub const P_UNSUMMONED: usize = 18;
pub const P_GONE_UNIT: usize = 19;
pub const P_WATER: usize = 25;

/// What the value net sees: the turn so far *projected* onto the board (fated
/// enemies removed, decided units at their destinations, spawns placed) plus
/// which variables are decided and which one is next.
#[derive(Clone, Debug)]
pub struct View {
    pub board: MinionsState,
    pub dec_friend: Bb,
    pub dec_enemy: Bb,
    pub dec_spawn: Bb,
    pub next: Bb,
    pub stage: Stage,
    /// Fated enemies (see [`P_KILLED`]): hexes killed, hexes unsummoned, and
    /// per unit type the hexes such a unit was removed from.
    pub killed: Bb,
    pub unsummoned: Bb,
    pub gone_units: [Bb; NUM_UNITS],
}

impl View {
    /// Sparse active indices and dense scalars.
    pub fn features(&self, active: &mut Vec<u16>, scalars: &mut [f32; N_SCALARS]) {
        active.clear();
        let b = &self.board;
        assert!(
            b.is_canonical_classic(),
            "legacy sparse View::features requires canonical classic roster"
        );
        for c in 0..NUM_CELLS as u8 {
            if let Some((side, u)) = b.piece_at(c) {
                let p = P_UNITS + side as usize * LEGACY_NUM_UNITS + u.index();
                active.push((p * NUM_CELLS + c as usize) as u16);
            }
            if has(b.graveyards, c) {
                active.push((P_GRAVE * NUM_CELLS + c as usize) as u16);
            }
            if has(b.water, c) {
                active.push((P_WATER * NUM_CELLS + c as usize) as u16);
            }
        }
        for (p, bb) in [
            (P_DEC_FRIEND, self.dec_friend),
            (P_DEC_ENEMY, self.dec_enemy),
            (P_DEC_SPAWN, self.dec_spawn),
            (P_NEXT, self.next),
            (P_KILLED, self.killed),
            (P_UNSUMMONED, self.unsummoned),
        ] {
            for c in bitboard::cells(bb) {
                active.push((p * NUM_CELLS + c as usize) as u16);
            }
        }
        for (u, &bb) in self.gone_units[..LEGACY_NUM_UNITS].iter().enumerate() {
            for c in bitboard::cells(bb) {
                active.push(((P_GONE_UNIT + u) * NUM_CELLS + c as usize) as u16);
            }
        }
        debug_assert!(active.len() <= MAX_ACTIVE);
        scalars[0] = b.money[0] as f32 / 10.0;
        scalars[1] = b.money[1] as f32 / 10.0;
        for side in 0..2 {
            for slot in 0..LEGACY_NUM_BUYABLE {
                scalars[2 + side * 5 + slot] = b.reinforcements[side][slot] as f32;
            }
        }
        scalars[12] = f32::from(b.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
        scalars[13] = (self.stage == Stage::Fates) as u8 as f32;
        scalars[14] = (self.stage == Stage::Moves) as u8 as f32;
        scalars[15] = (self.stage == Stage::Spawns) as u8 as f32;
        write_mp_scalars(b, scalars);
    }
}

/// Whether the friendly unit on `c` could attack some enemy in `enemies` this
/// turn, optimistically: from any hex within its speed ignoring blockers
/// (from `c` only if lumbering or unable to move).
fn could_attack(base: &MinionsState, c: u8, enemies: Bb) -> bool {
    let Some((_, u)) = base.piece_at(c) else {
        return false;
    };
    if !base.can_attack_piece(c, u) {
        return false;
    }
    let st = base.unsticky_stats_at(c);
    if st.range == 0 {
        return false;
    }
    let moves = !st.lumbering && base.can_move_piece(c);
    let clearable_masks = terrain_clear_masks(base);
    let blk = un_clearable_blocked_bb_for_stats(base, &st, clearable_masks);
    let obstacle_blocks = blk != 0 && moves;
    let r = if !moves {
        st.range as usize
    } else {
        (st.speed + st.range) as usize
    };
    if !obstacle_blocks && r < REACH_BALL[0].len() {
        return enemies & REACH_BALL[c as usize][r] != 0;
    }
    let from = if !moves {
        bit(c)
    } else {
        let pass = FULL & !blk;
        reachable(bit(c), st.speed, pass)
    };
    if enemies & !from & reachable(from, st.range, FULL) != 0 {
        return true;
    }
    cells(enemies & from).any(|e| from & reachable(bit(e), st.range, FULL) & !bit(e) != 0)
}

fn side_bb(s: &MinionsState, side: u8) -> Bb {
    s.side_bb(side)
}

impl StepState {
    /// The step tree of the turn starting at `real` (any seat to move).
    pub fn begin(real: &MinionsState, salt: u64) -> Self {
        Self::begin_after(real, salt, TurnSpec::empty())
    }

    /// The complete declaration of the turn that led to this one (see [`TurnBase::done`]).
    #[inline]
    pub fn done(&self) -> &TurnSpec {
        &self.base.done
    }

    /// (2026-11-17) [`Self::begin`] with `done` as the declaration that led here.
    pub fn begin_after(real: &MinionsState, salt: u64, done: TurnSpec) -> Self {
        let flipped = real.side == 1;
        let base = real.canonical();
        let root_turn = base.turn;
        Self::begin_canonical(base, flipped, None, salt, done, root_turn)
    }

    /// Like [`Self::begin_after`], taking an already-canonical `base` (`side == 0`)
    /// and its `flipped` bit (plus optional precomputed `base_key`) so callers avoid
    /// redundant rotations and double `base.key()` hashes.
    pub(crate) fn begin_canonical(
        base: MinionsState,
        flipped: bool,
        base_key: Option<u128>,
        salt: u64,
        done: TurnSpec,
        root_turn: u16,
    ) -> Self {
        let mut s = Self::begin_canonical_lazy(base, flipped, base_key, salt, done, root_turn);
        s.ensure_turn_lists();
        s
    }

    /// Lazy variant of [`Self::begin_canonical`] for sinks: creates the turn state without
    /// hashing `base.key()`, seeding `ChaCha8Rng`, running `could_attack`, or shuffling
    /// `enemies`/`friends`. Call [`Self::ensure_turn_lists`] before expanding into a lattice
    /// or checking `necro_kill`.
    pub(crate) fn begin_canonical_lazy(
        base: MinionsState,
        flipped: bool,
        base_key: Option<u128>,
        salt: u64,
        done: TurnSpec,
        root_turn: u16,
    ) -> Self {
        let terminal = Minions::outcome(&base).is_terminal();
        let pick_necro = !terminal && base.necro_pick_pending[0];
        let has_enemies = !terminal && !pick_necro && side_bb(&base, 1) != 0;
        let mut friends = CellList::new();
        if pick_necro {
            friends.push(my_necro_cell(&base));
        }
        let mut s = Self {
            base: Arc::new(TurnBase::new(base, done, base_key)),
            flipped,
            allow_exile: true,
            lists_ready: terminal || pick_necro,
            invalid: false,
            root_turn,
            spec: TurnSpec::empty(),
            enemies: CellList::new(),
            friends,
            spawn_cells: CellList::new(),
            stage: if terminal {
                Stage::Terminal
            } else if pick_necro {
                Stage::PickNecro
            } else {
                Stage::Fates
            },
            spell_phase: SPELL_PHASE_NONE,
            idx: 0,
            claimed: 0,
            post: None,
            pcb_ctx: None,
            pcb_pareto: None,
            combat_pareto: None,
            cs_state: None,
            pre_done: None,
            salt,
            opts: None,
            witness: TurnSpec::empty(),
            ictx: None,
        };
        if !terminal && !pick_necro && !has_enemies {
            // Synthetic board with 0 enemies: `settle()` advances past `Stage::Fates`.
            s.ensure_turn_lists();
        }
        s
    }

    /// Whether this completed sink carries a pre-`SPELL_PHASE_DONE` snapshot for `K`-world realization.
    #[inline]
    pub fn has_pre_done(&self) -> bool {
        self.pre_done.is_some()
    }

    /// Release the pre-`SPELL_PHASE_DONE` snapshot once paired `K`-world states have been realized.
    #[inline]
    pub fn clear_pre_done(&mut self) {
        self.pre_done = None;
    }

    /// Realize this completed spell sink against a paired PIMC world `world` (`SpellColdState`),
    /// replaying ONLY `apply_spell_turn_spec` + `EndPhase` (zero combat/move/PCB replay).
    /// Returns `self.clone()` if no `pre_done` snapshot is present (e.g., same-side reset / PickNecro).
    pub fn realize_for_spell_world(&self, world: &SpellColdState, lazy: bool) -> StepState {
        let Some(pre) = self.pre_done.as_deref() else {
            return self.clone();
        };
        let mut s = (*pre.post).clone();
        if let Some(sp) = s.spells.as_deref_mut() {
            let c = Arc::make_mut(&mut sp.cold);
            c.hands[1] = world.hands[1];
            c.passed[1] = world.passed[1];
            c.pub_passed_cnt[1] = world.pub_passed_cnt[1];
            c.deck_counts = world.deck_counts;
            c.deck_seed = world.deck_seed;
        }
        let done = *self.done();
        if s.spells_enabled && s.winner == 0 {
            apply_spell_turn_spec(&mut s, &done.spells, Some(&pre.base), pre.hook_f2, None);
        }
        let next = Minions::apply(&s, &MinionsMove::EndPhase);
        let side_flipped = next.side == 1;
        let flipped = side_flipped ^ pre.parent_flipped;
        let base = if side_flipped { next.rotated() } else { next };
        let use_lazy = lazy && side_flipped;
        let mut out = if use_lazy {
            StepState::begin_canonical_lazy(base, flipped, None, self.salt, done, self.root_turn)
        } else {
            StepState::begin_canonical(base, flipped, None, self.salt, done, self.root_turn)
        };
        out.allow_exile = self.allow_exile;
        out
    }

    /// Whether this state became invalid due to a `finish_moves` failure.
    #[inline]
    pub fn is_invalid(&self) -> bool {
        self.invalid
    }

    /// Whether this turn-start state still has deferred `enemies`/`friends` lists.
    #[inline]
    pub(crate) fn is_lazy_turn(&self) -> bool {
        !self.lists_ready
    }

    /// Materialize `enemies`/`friends` lists and settle if created via [`Self::begin_canonical_lazy`].
    #[inline]
    pub(crate) fn ensure_turn_lists(&mut self) {
        if self.lists_ready {
            return;
        }
        self.populate_turn_lists();
    }

    fn populate_turn_lists(&mut self) {
        self.lists_ready = true;
        if self.stage == Stage::Terminal {
            return;
        }
        if self.stage == Stage::PickNecro {
            if self.friends.is_empty() {
                self.friends.push(my_necro_cell(&self.base));
            }
            return;
        }
        let k = self.base.base_key();
        let mut rng = Self::rng_for_key(k, self.salt, 1);
        let enemies = side_bb(&self.base, 1);
        let mut en: CellList = cells(enemies).collect();
        en.shuffle(&mut rng);
        // The necromancer's fate first: "kill it" ends the game, and "spare
        // it" keeps every later witness from winning its way past the rest.
        if let Some(i) = en.iter().position(|&e| {
            self.base
                .piece_at(e)
                .is_some_and(|(sd, u)| self.base.stats_for(sd, u).necromancer)
        }) {
            let n = en.remove(i);
            en.insert(0, n);
        }
        self.enemies = en;
        // Units that could in theory attack some enemy this turn decide first
        // (their moves constrain the rest most); shuffled within each group.
        let mut threats = CellList::new();
        let mut others = CellList::new();
        for c in cells(side_bb(&self.base, 0)) {
            if could_attack(&self.base, c, enemies) {
                threats.push(c);
            } else {
                others.push(c);
            }
        }
        threats.shuffle(&mut rng);
        others.shuffle(&mut rng);
        for &c in others.iter() {
            threats.push(c);
        }
        self.friends = threats;
        self.settle();
    }

    #[inline]
    fn rng_for_key(k: u128, salt: u64, tag: u64) -> ChaCha8Rng {
        let seed = (k as u64)
            ^ ((k >> 64) as u64).rotate_left(17)
            ^ salt
            ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ChaCha8Rng::seed_from_u64(seed)
    }

    fn rng(&self, tag: u64) -> ChaCha8Rng {
        Self::rng_for_key(self.base.base_key(), self.salt, tag)
    }

    /// The real position this turn started from.
    pub fn real_base(&self) -> MinionsState {
        if self.flipped {
            self.base.rotated()
        } else {
            self.base.state.clone()
        }
    }

    /// Advance past empty stages and auto-apply single-option steps. May move
    /// on to the next turn (a new `StepState` in place), or to `Terminal`.
    pub(crate) fn settle(&mut self) {
        self.settle_inner(false);
    }

    /// Like [`Self::settle`], creating next-turn sinks lazily via [`Self::begin_canonical_lazy`].
    pub(crate) fn settle_lazy(&mut self) {
        self.settle_inner(true);
    }

    fn settle_inner(&mut self, lazy_next: bool) {
        loop {
            if self.invalid || !self.lists_ready {
                return;
            }
            match self.stage {
                Stage::Terminal => return,
                Stage::PickNecro if self.idx >= 1 => {
                    let slot = self.spec.necro_pick;
                    let next = Minions::apply(&self.base, &MinionsMove::PickNecro(slot));
                    self.next_turn(next, lazy_next);
                }
                Stage::Fates if self.idx >= self.enemies.len() => {
                    self.stage = Stage::Moves;
                    self.idx = 0;
                }
                Stage::Moves => {
                    if self.use_pcb() {
                        let (_, open_combat, _, _) = self.combat_move_masks();
                        if open_combat == 0 {
                            if !self.finish_combat_for_pcb(lazy_next) {
                                debug_assert!(false, "settled into an unrealizable combat core");
                                FINISH_MOVES_FAIL.fetch_add(1, Ordering::Relaxed);
                                self.invalid = true;
                                return;
                            }
                        } else {
                            if self.idx < self.friends.len()
                                && !has(open_combat, self.friends[self.idx])
                            {
                                if let Some(rel) = self.friends[self.idx..]
                                    .iter()
                                    .position(|&f| has(open_combat, f))
                                {
                                    self.friends.swap(self.idx, self.idx + rel);
                                }
                            }
                            return;
                        }
                    } else if self.idx >= self.friends.len() {
                        if !self.finish_moves(lazy_next) {
                            // Only reachable if the caller applied an unchecked
                            // step; `children` never offers one.
                            debug_assert!(false, "settled into an unrealizable declaration");
                            FINISH_MOVES_FAIL.fetch_add(1, Ordering::Relaxed);
                            self.invalid = true;
                            return;
                        }
                    } else {
                        return;
                    }
                }
                Stage::PostCombatBoard => {
                    let opts = self.spell_options();
                    if opts.is_empty() {
                        debug_assert!(false, "PostCombatBoard settled with 0 legal options");
                        self.invalid = true;
                        return;
                    }
                    if opts.len() == 1 {
                        let (choice, cell) = opts[0];
                        self.apply_pcb_choice_inner(choice, cell);
                    } else {
                        return;
                    }
                }
                Stage::CombatSpells => {
                    if !self.has_non_done_combat_spell_option() {
                        self.finish_combat_spells(lazy_next);
                    } else {
                        return;
                    }
                }
                Stage::Spawns if self.idx >= self.spawn_cells.len() => {
                    if self.base.spells_enabled {
                        self.stage = Stage::EndDurations;
                        self.spell_phase = SPELL_PHASE_NONE;
                        self.idx = 0;
                    } else {
                        let post = self.post.take().expect("spawn phase state");
                        let next = Minions::apply(&*post, &MinionsMove::EndPhase);
                        self.next_turn(next, lazy_next);
                    }
                }
                Stage::EndDurations => {
                    if !self.has_non_done_end_duration_option() {
                        self.enter_card_settlement();
                    } else {
                        return;
                    }
                }
                Stage::CardSettlement => {
                    if !self.advance_card_settlement_step(lazy_next) {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    /// Start the next turn from `next` (in this turn's canonical frame).
    fn next_turn(&mut self, next: MinionsState, lazy: bool) {
        let side_flipped = next.side == 1;
        let flipped = side_flipped ^ self.flipped;
        let allow_exile = self.allow_exile;
        let base = if side_flipped { next.rotated() } else { next };
        let done = self.spec;
        let root_turn = self.root_turn;
        let use_lazy = lazy && side_flipped;
        *self = if use_lazy {
            StepState::begin_canonical_lazy(base, flipped, None, self.salt, done, root_turn)
        } else {
            StepState::begin_canonical(base, flipped, None, self.salt, done, root_turn)
        };
        self.allow_exile = allow_exile;
    }

    /// Whether this turn runs the Wave 2+ unified `Stage::PostCombatBoard` pipeline.
    #[inline]
    pub fn use_pcb(&self) -> bool {
        use_pcb_for(&self.base)
    }

    /// Additional `Phi` drop from unresolved multi-realization frontiers (`pcb_pareto` +
    /// `combat_pareto`) during `Stage::CombatSpells`/`PostCombatBoard`/`EndDurations` (`M7`, `#1617 M6`).
    #[inline]
    pub(crate) fn pcb_extra_phi_drop(&self) -> u8 {
        let mut extra = 0u8;
        if self.stage == Stage::EndDurations {
            extra = extra.saturating_add(self.pcb_pareto.as_deref().map_or(0, |p| p.extra_phi_drop));
        }
        if matches!(
            self.stage,
            Stage::CombatSpells | Stage::PostCombatBoard | Stage::EndDurations
        ) {
            extra = extra.saturating_add(
                self.combat_pareto
                    .as_deref()
                    .map_or(0, |p| p.extra_phi_drop),
            );
        }
        extra
    }

    /// True if `Stage::CardSettlement` must enter `SPELL_PHASE_S0_ALT_CARD` to disambiguate
    /// combat Pareto plans, Cat 2a displacement cards, `MatchingSpell` vs `Terraform`, PCB Pareto
    /// realizations, or `Repeat -> ManaWell` (`#1617 M6/M7/M9`, `#1621 M6`, `#1618 M5`).
    #[inline]
    pub(crate) fn has_any_s0_alt(&self) -> bool {
        if self.pcb_pareto.is_some() {
            return true;
        }
        if self
            .combat_pareto
            .as_deref()
            .is_some_and(|cp| cp.plans.len() > 1)
        {
            return true;
        }
        if self
            .cs_state
            .as_deref()
            .is_some_and(|cs| cs.cs_tf_alt_mask != 0 || cs.end_tf_alt_mask != 0)
        {
            return true;
        }
        if !self.spec.spells.disps_slice().is_empty() {
            return true;
        }
        // `Repeat -> ManaWell` (`#1617 M7`): if `Repeat` and `ManaWell` are both in hand and not
        // yet under `inf_mana`, enter S0 so `Repeat -> ManaWell` can be considered when ManaWell is useful.
        if let Some(sp) = self.base.spells.as_deref() {
            let active = sp.cold.active_mask;
            let hand = &sp.cold.hands[0];
            if !self.base.side_has_inf_mana(0)
                && (active & SpellId::Repeat.bit()) != 0
                && (active & SpellId::ManaWell.bit()) != 0
                && hand[SpellId::Repeat.index()] > self.spec.spells.repeat_spent
                && hand[SpellId::ManaWell.index()] > 0
            {
                return true;
            }
        }
        false
    }

    /// Current committed Necromancer move offset under `pcb_mode == 1` (or `NO_MOVE` if uncommitted / absent).
    #[inline]
    pub fn pcb_necro_move(&self) -> u8 {
        let Some(ctx) = self.pcb_ctx.as_deref() else {
            return NO_MOVE;
        };
        if ctx.necro_orig == NO_CELL {
            return NO_MOVE;
        }
        self.spec.moves[ctx.necro_orig as usize]
    }

    /// Exit `Stage::CombatSpells` into `Stage::PostCombatBoard` (when `use_pcb_for`),
    /// `Stage::Spawns` (when `!use_pcb_for` and `phase == PHASE_SPAWN`), or `Stage::EndDurations`.
    fn finish_combat_spells(&mut self, lazy_next: bool) {
        if use_pcb_for(&self.base) {
            self.enter_post_combat_board();
            return;
        }
        let Some(post_arc) = self.post.as_ref() else {
            self.invalid = true;
            return;
        };
        if post_arc.phase == PHASE_SPAWN {
            let mut sc: CellList = cells(post_arc.spawn_bb(0)).collect();
            sc.shuffle(&mut self.rng(2));
            self.spawn_cells = sc;
            self.stage = Stage::Spawns;
            self.spell_phase = SPELL_PHASE_NONE;
            self.idx = 0;
        } else if post_arc.spells_enabled {
            self.spawn_cells = CellList::new();
            self.stage = Stage::EndDurations;
            self.spell_phase = SPELL_PHASE_NONE;
            self.idx = 0;
        } else {
            let post = self.post.take().expect("post state");
            self.next_turn((*post).clone(), lazy_next);
        }
    }

    /// Transition from `Stage::CombatSpells` into `Stage::PostCombatBoard`, building `PcbCtx`
    /// with `with_attacked_union` (`#1617 M6.3`) and forced spawns/necro moves.
    fn enter_post_combat_board(&mut self) {
        let Some(s_cs_arc) = self.post.as_ref() else {
            self.invalid = true;
            return;
        };
        let combat_units_alive = self
            .cs_state
            .as_deref()
            .map_or(0, |cs| cs.combat_units_alive)
            & s_cs_arc.side_bb(0);
        // Build a budget-adjusted snapshot of `s_cs` for `PcbCtx` so `Cat3Budget` accounts for
        // already-committed `CombatSpells` / combat cards (and `extra_phi_drop` / `ManaWell` `-1`)
        // while keeping `self.post` economy clean (`#1617 M6.1`, `B9a`).
        let mut s_for_pcb = (**s_cs_arc).clone();
        if let Some(ctx_sp) = self.eval_spell_ctx(
            s_cs_arc,
            &self.spec.spells,
            false,
            self.pcb_extra_phi_drop(),
        ) {
            if let Some(st_sp) = s_for_pcb.spells.as_deref_mut() {
                let cold = Arc::make_mut(&mut st_sp.cold);
                cold.hands[0] = ctx_sp.rem_hand;
                let phi_avail = if ctx_sp.phi.can_use_well {
                    ctx_sp.phi.phi_no.max(ctx_sp.phi.phi_well)
                } else {
                    ctx_sp.phi.phi_no
                };
                let hand_sz = i32::from(multiset_total(&ctx_sp.rem_hand));
                // Inside `PcbCtx::new`, `phi_budget = mana_0 + hand_size_0 == phi_avail` exactly!
                st_sp.mana = (phi_avail - hand_sz).clamp(i8::MIN as i32, i8::MAX as i32) as i8;
            }
        }
        let mut ctx = PcbCtx::new(&self.base, &s_for_pcb, combat_units_alive, self.allow_exile);
        if let Some(cp) = self.combat_pareto.as_deref() {
            if cp.attacked_union != 0 {
                ctx.with_attacked_union(cp.attacked_union);
            }
        }
        self.spec.spawns = ctx.forced_spawns;
        if ctx.necro_orig != NO_CELL && ctx.forced_necro_move != NO_MOVE {
            self.spec.moves[ctx.necro_orig as usize] = ctx.forced_necro_move;
        }
        self.spawn_cells = CellList::new();
        self.pcb_ctx = Some(Arc::new(ctx));
        self.pcb_pareto = None;
        self.stage = Stage::PostCombatBoard;
        self.spell_phase = SPELL_PHASE_NONE;
        self.idx = 0;
    }

    /// Realize the `(Fates, CombatMoves)` core in `PHASE_ATTACK` (supporting Wave 3 terrain
    /// clearing via `combat_decide_with_terrain`/`realize_combat_with_cspell` and Wave 4/5/6
    /// combat spells via `enumerate_combat_pareto`), keep `self.post.spells` at clean turn-start
    /// economy (`#1617 M6.1`), and enter `Stage::CombatSpells` (auto-skipped to
    /// `Stage::PostCombatBoard` when no `CombatSpells` actions are legally available).
    fn finish_combat_for_pcb(&mut self, lazy_next: bool) -> bool {
        let (combat_mask, committed_combat_dests, _, _) = combat_core_masks(&self.base, &self.spec);
        let mut fc_spec = self.spec;
        fc_spec.spawns = [0; NUM_CELLS];
        fc_spec.spells = SpellTurnSpec::EMPTY;
        fc_spec.spells.pcb_mode = 1;

        let mut s_cs_opt: Option<MinionsState> = None;
        let mut cs_ops_used: Vec<TerrainOp> = Vec::new();
        let mut cs_tf_alt_mask = 0u8;
        let mut combat_pareto_opt: Option<CombatParetoState> = None;
        let mut combat_dooms = 0u8;
        let mut combat_doom_ward = 0u8;
        let mut combat_cat2a = [0u8; 5];
        let mut combat_disps: Vec<EnemyDisp> = Vec::new();
        let mut combat_cards = [0u8; 8];
        let mut combat_repeat_spent = 0u8;
        let mut combat_repeat_bounced = [0u8; 2];
        let mut combat_ward_mana = 0u8;

        let has_spells = has_spell_combat_assist(&self.base);
        let has_w5_trigger = self.base.has_any_enemy_w5_trigger();
        let clearable_masks = self.base.terrain_clear_info().clearable_masks;

        // 0. Fast 0-spell static pure-unit path first when no W5 enemy combat trigger is active
        //    (a 0-spell realization strictly dominates every spell-spending combat plan, `#1617 M4`).
        //    Only accept it here when `acts` cast ZERO spells; if `attack_part_combat_only` had to
        //    fall back to spells internally, let `enumerate_combat_pareto` extract the full frontier!
        if !has_w5_trigger {
            if let Ok((s_cs, acts)) = attack_part_combat_only(&self.base, &fc_spec, self.allow_exile)
            {
                let used_spell = acts.iter().any(|m| {
                    matches!(
                        m,
                        MinionsMove::CastSpell { .. }
                            | MinionsMove::CastSpell2 { .. }
                            | MinionsMove::CastSpell3 { .. }
                            | MinionsMove::SpawnTerrain { .. }
                    )
                });
                if !used_spell {
                    s_cs_opt = Some(s_cs);
                }
            }
        }

        // 1. When combat spells or W5 triggers are active and pure-unit did not realize it,
        //    enumerate the combat Pareto frontier (`#1617 M6`, `B8a/b/c/d`).
        let mut combat_cat2a_fixed = [0u8; 5];
        let mut combat_delta_after_no_well = 0i32;
        let mut combat_delta_after_with_well = 0i32;
        if s_cs_opt.is_none() && has_spells {
            let mut fixes: Vec<Fix> = Vec::new();
            for e in cells(side_bb(&self.base, 1)) {
                fixes.push(Fix::Fate {
                    cell: e,
                    t: self.spec.targets[e as usize],
                });
            }
            for f in cells(side_bb(&self.base, 0)) {
                let k = if has(combat_mask, f) {
                    match self.spec.moves[f as usize] {
                        NO_MOVE => 0,
                        k => k,
                    }
                } else {
                    0
                };
                fixes.push(Fix::Move { cell: f, k });
            }
            let plans = enumerate_combat_pareto(&self.base, &fixes, self.allow_exile);
            if !plans.is_empty() {
                let mut valid_plans: Vec<CombatSpellPlan> = Vec::with_capacity(plans.len());
                let mut valid_extras: Vec<CombatPlanExtra> = Vec::with_capacity(plans.len());
                let mut first_ext: Option<ExtractedCombatSpends> = None;
                for p in plans {
                    if let Some(ext) = extract_combat_plan_spends(&self.base, &p.actions, true) {
                        valid_extras.push(ext.extra.clone());
                        valid_plans.push(p);
                        if first_ext.is_none() {
                            first_ext = Some(ext);
                        }
                    }
                }
                if let Some(ext0) = first_ext {
                    s_cs_opt = Some(ext0.post_state);
                    combat_disps = ext0.combat_disps;
                    let p0 = &valid_plans[0];
                    let e0 = &valid_extras[0];
                    let sum_c2a = |e: &CombatPlanExtra| -> [u8; 5] {
                        let mut out = [0u8; 5];
                        for i in 0..5 {
                            out[i] = e.combat_cat2a_nondisp[i].saturating_add(e.combat_cat2a_disp[i]);
                        }
                        out
                    };
                    if valid_plans.len() == 1 {
                        combat_cards = ext0.combat_cards;
                        combat_repeat_spent = ext0.repeat_spent;
                        combat_repeat_bounced = ext0.repeat_bounced_plus1;
                        combat_ward_mana = e0.combat_ward_mana;
                        combat_dooms = e0.combat_dooms;
                        combat_doom_ward = e0.combat_doom_ward_mana;
                        combat_cat2a = sum_c2a(e0);
                        combat_cat2a_fixed = combat_cat2a;
                        combat_delta_after_no_well = e0.delta_after_no_well;
                        combat_delta_after_with_well = e0.delta_after_with_well;
                        let total_cards: u8 = combat_cards
                            .iter()
                            .sum::<u8>()
                            .saturating_add(combat_repeat_spent)
                            .saturating_add(combat_dooms)
                            .saturating_add(combat_cat2a.iter().sum::<u8>());
                        if total_cards > 0 {
                            combat_pareto_opt = Some(CombatParetoState {
                                attacked_union: p0.attacked_mask,
                                extra_phi_drop: 0,
                                plans: valid_plans,
                                extras: valid_extras,
                            });
                        }
                    } else {
                        let mut forced_c = p0.combat_cards;
                        let mut forced_r = p0.repeat_spent;
                        let mut forced_d = e0.combat_dooms;
                        let mut forced_c2a = sum_c2a(e0);
                        let mut min_ward = e0.combat_ward_mana;
                        let mut min_dward = e0.combat_doom_ward_mana;
                        let mut max_da_no = e0.delta_after_no_well;
                        let mut max_da_with = e0.delta_after_with_well;
                        let plan_net = |p: &CombatSpellPlan, e: &CombatPlanExtra| -> u8 {
                            p.total_net_cards()
                                .saturating_add(e.combat_dooms)
                                .saturating_add(sum_c2a(e).iter().sum::<u8>())
                        };
                        let mut min_phi_drop = plan_net(p0, e0);
                        let mut attacked_union = p0.attacked_mask;
                        for (p, e) in valid_plans[1..].iter().zip(valid_extras[1..].iter()) {
                            for i in 0..8 {
                                forced_c[i] = forced_c[i].min(p.combat_cards[i]);
                            }
                            forced_r = forced_r.min(p.repeat_spent);
                            forced_d = forced_d.min(e.combat_dooms);
                            let c2 = sum_c2a(e);
                            for i in 0..5 {
                                forced_c2a[i] = forced_c2a[i].min(c2[i]);
                            }
                            min_ward = min_ward.min(e.combat_ward_mana);
                            min_dward = min_dward.min(e.combat_doom_ward_mana);
                            max_da_no = max_da_no.max(e.delta_after_no_well);
                            max_da_with = max_da_with.max(e.delta_after_with_well);
                            min_phi_drop = min_phi_drop.min(plan_net(p, e));
                            attacked_union |= p.attacked_mask;
                        }
                        let forced_sum: u8 = forced_c
                            .iter()
                            .sum::<u8>()
                            .saturating_add(forced_r)
                            .saturating_add(forced_d)
                            .saturating_add(forced_c2a.iter().sum::<u8>());
                        combat_cards = forced_c;
                        combat_repeat_spent = forced_r;
                        combat_ward_mana = min_ward;
                        combat_dooms = forced_d;
                        combat_doom_ward = min_dward;
                        combat_cat2a = forced_c2a;
                        combat_cat2a_fixed = forced_c2a;
                        combat_delta_after_no_well = max_da_no;
                        combat_delta_after_with_well = max_da_with;
                        combat_pareto_opt = Some(CombatParetoState {
                            plans: valid_plans,
                            extras: valid_extras,
                            extra_phi_drop: min_phi_drop.saturating_sub(forced_sum),
                            attacked_union,
                        });
                    }
                }
            }
        }

        // 2. Static / `disp_tier3_search` fallback (extracting any combat spells/disps from `acts`, `B6c`).
        if s_cs_opt.is_none() {
            if let Ok((s_cs, acts)) = attack_part_combat_only(&self.base, &fc_spec, self.allow_exile)
            {
                if let Some(ext) = extract_combat_plan_spends(&self.base, &acts, true) {
                    combat_cards = ext.combat_cards;
                    combat_repeat_spent = ext.repeat_spent;
                    combat_repeat_bounced = ext.repeat_bounced_plus1;
                    combat_ward_mana = ext.extra.combat_ward_mana;
                    combat_dooms = ext.extra.combat_dooms;
                    combat_doom_ward = ext.extra.combat_doom_ward_mana;
                    for i in 0..5 {
                        combat_cat2a[i] = ext.extra.combat_cat2a_nondisp[i]
                            .saturating_add(ext.extra.combat_cat2a_disp[i]);
                    }
                    combat_cat2a_fixed = combat_cat2a;
                    combat_delta_after_no_well = ext.extra.delta_after_no_well;
                    combat_delta_after_with_well = ext.extra.delta_after_with_well;
                    combat_disps = ext.combat_disps;
                    s_cs_opt = Some(ext.post_state);
                } else {
                    s_cs_opt = Some(s_cs);
                }
            }
        }

        // 3. Wave-3 terrain-clearing combat path (`#1621 M2`).
        if s_cs_opt.is_none() && clearable_masks > 1 && !in_terrain_solve() {
            let fated: Vec<u8> = cells(side_bb(&self.base, 1)).collect();
            let moved: Vec<u8> = cells(combat_mask).collect();
            let bk = self.base.base_key();
            let oh = self.base.obs_hash();
            let sched_res = decide_with_terrain_cached(
                &self.base,
                bk,
                oh,
                &fc_spec,
                &fated,
                &moved,
                self.allow_exile,
            );
            if let TerrainCombatVerdict::Accept {
                schedule: Some(sched),
                ..
            } = sched_res
            {
                for (i, &op) in sched.ops.iter().enumerate() {
                    if i < MAX_CS_TERRAIN_OPS {
                        cs_ops_used.push(op);
                        if sched.alt_ops.get(i).is_some_and(Option::is_some) {
                            cs_tf_alt_mask |= 1u8 << i;
                        }
                    }
                }
                for &op in &cs_ops_used {
                    let _ = fc_spec.spells.push_cs_terrain_op(op);
                }
                if sched.needs_mana_well {
                    fc_spec.spells.use_mana_well = 1;
                }
                if let Ok((s_cs, _)) = realize_combat_with_cspell(&self.base, &fc_spec, self.allow_exile) {
                    s_cs_opt = Some(s_cs);
                } else {
                    s_cs_opt = Some(sched.end_state);
                }
            }
        }

        let Some(mut s_cs) = s_cs_opt else {
            return false;
        };

        self.spec.spells = SpellTurnSpec::EMPTY;
        self.spec.spells.pcb_mode = 1;
        for &op in &cs_ops_used {
            let _ = self.spec.spells.push_cs_terrain_op(op);
        }
        self.spec.spells.combat_cards = combat_cards;
        self.spec.spells.repeat_spent = combat_repeat_spent;
        self.spec.spells.repeat_bounced_plus1 = combat_repeat_bounced;
        self.spec.spells.combat_ward_mana = combat_ward_mana;
        self.spec.spells.combat_dooms = combat_dooms;
        self.spec.spells.combat_doom_ward_mana = combat_doom_ward;
        self.spec.spells.cat2a_cards = combat_cat2a;
        for d in &combat_disps {
            let _ = self.spec.spells.push_disp(*d);
        }

        let board_reset = (!self.base.post_reset_same_turn && s_cs.post_reset_same_turn)
            || s_cs.scores != self.base.scores;
        if s_cs.winner != 0 || board_reset || s_cs.side != 0 {
            self.next_turn(s_cs, lazy_next);
            return true;
        }

        // `#1617 M6.1`: keep `self.post.spells` at clean turn-start economy!
        restore_turn_start_spell_economy(&mut s_cs, &self.base);
        // `#1617 M6.3`: OR `ATTACKED` into `s_cs.pstate[pos]` for `attacked_union` so
        // `pcb.rs::verify_moves_on_state` accepts `Retreat` across combat Pareto plans!
        if let Some(ref cp) = combat_pareto_opt {
            for pos in cells(cp.attacked_union & s_cs.side_bb(0)) {
                s_cs.pstate[pos as usize] |= ATTACKED;
            }
        }

        let combat_units_alive = committed_combat_dests & s_cs.side_bb(0);
        let mut cs_st = CsState::from_post_combat(&s_cs, combat_units_alive);
        cs_st.cs_tf_alt_mask = cs_tf_alt_mask;
        cs_st.combat_n_disps = combat_disps.len().min(MAX_ENEMY_DISPS) as u8;
        cs_st.combat_cat2a_fixed = combat_cat2a_fixed;
        cs_st.combat_repeat_fixed = combat_repeat_spent;
        cs_st.combat_delta_after_no_well = combat_delta_after_no_well;
        cs_st.combat_delta_after_with_well = combat_delta_after_with_well;
        // Reconcile combat-emitted displacements in `cs_st.orig_of`/`trail`/`dmg_after_chip` (`B8e`).
        reconcile_combat_disps(&mut cs_st, &self.base, &s_cs, &combat_disps);

        self.spawn_cells = CellList::new();
        self.post = Some(Arc::new(s_cs));
        self.pcb_ctx = None;
        self.pcb_pareto = None;
        self.combat_pareto = combat_pareto_opt.map(Arc::new);
        self.cs_state = Some(Arc::new(cs_st));
        self.stage = Stage::CombatSpells;
        self.spell_phase = SPELL_PHASE_NONE;
        self.idx = 0;
        true
    }

    /// Realize the fates and moves. On success moves to `Spawns` (or on to the
    /// next turn / `Terminal`); on failure returns false and leaves `self` as is.
    fn finish_moves(&mut self, lazy_next: bool) -> bool {
        let mut post_opt = None;
        let mut combat_pareto_opt: Option<CombatParetoState> = None;
        let mut cs_ops_used: Vec<TerrainOp> = Vec::new();
        let mut cs_tf_alt_mask: u8 = 0;
        let mut combat_cards = [0u8; 8];
        let mut combat_repeat_spent = 0u8;
        let mut combat_repeat_bounced = [0u8; 2];
        let mut combat_ward_mana = 0u8;
        let mut combat_dooms = 0u8;
        let mut combat_doom_ward = 0u8;
        let mut combat_cat2a = [0u8; 5];
        let mut combat_cat2a_fixed = [0u8; 5];
        let mut combat_delta_after_no_well = 0i32;
        let mut combat_delta_after_with_well = 0i32;
        let mut combat_disps: Vec<EnemyDisp> = Vec::new();
        let spell_assist = has_spell_combat_assist(&self.base);
        let clearable = terrain_clear_masks(&self.base) > 1;
        if spell_assist {
            let mut fixes: Vec<Fix> = Vec::new();
            for e in cells(side_bb(&self.base, 1)) {
                fixes.push(Fix::Fate {
                    cell: e,
                    t: self.spec.targets[e as usize],
                });
            }
            for f in cells(side_bb(&self.base, 0)) {
                let k = match self.spec.moves[f as usize] {
                    NO_MOVE => 0,
                    k => k,
                };
                fixes.push(Fix::Move { cell: f, k });
            }
            let plans = enumerate_combat_pareto(&self.base, &fixes, self.allow_exile);
            if !plans.is_empty() {
                let mut valid_plans: Vec<CombatSpellPlan> = Vec::with_capacity(plans.len());
                let mut valid_extras: Vec<CombatPlanExtra> = Vec::with_capacity(plans.len());
                let mut first_ext: Option<ExtractedCombatSpends> = None;
                for p in plans {
                    if let Some(ext) = extract_combat_plan_spends(&self.base, &p.actions, false) {
                        valid_extras.push(ext.extra.clone());
                        valid_plans.push(p);
                        if first_ext.is_none() {
                            first_ext = Some(ext);
                        }
                    }
                }
                if let Some(ext0) = first_ext {
                    let mut st_p = ext0.post_state;
                    if st_p.winner == 0 && st_p.phase == PHASE_ATTACK && !st_p.spawn_locked {
                        st_p = Minions::apply(&st_p, &MinionsMove::EndPhase);
                    }
                    post_opt = Some(st_p);
                    combat_disps = ext0.combat_disps;
                    let p0 = &valid_plans[0];
                    let e0 = &valid_extras[0];
                    let sum_c2a = |e: &CombatPlanExtra| -> [u8; 5] {
                        let mut out = [0u8; 5];
                        for i in 0..5 {
                            out[i] = e.combat_cat2a_nondisp[i].saturating_add(e.combat_cat2a_disp[i]);
                        }
                        out
                    };
                    if valid_plans.len() == 1 {
                        combat_cards = ext0.combat_cards;
                        combat_repeat_spent = ext0.repeat_spent;
                        combat_repeat_bounced = ext0.repeat_bounced_plus1;
                        combat_ward_mana = e0.combat_ward_mana;
                        combat_dooms = e0.combat_dooms;
                        combat_doom_ward = e0.combat_doom_ward_mana;
                        combat_cat2a = sum_c2a(e0);
                        combat_cat2a_fixed = combat_cat2a;
                        combat_delta_after_no_well = e0.delta_after_no_well;
                        combat_delta_after_with_well = e0.delta_after_with_well;
                        let total_cards: u8 = combat_cards
                            .iter()
                            .sum::<u8>()
                            .saturating_add(combat_repeat_spent)
                            .saturating_add(combat_dooms)
                            .saturating_add(combat_cat2a.iter().sum::<u8>());
                        if total_cards > 0 {
                            combat_pareto_opt = Some(CombatParetoState {
                                attacked_union: p0.attacked_mask,
                                extra_phi_drop: 0,
                                plans: valid_plans,
                                extras: valid_extras,
                            });
                        }
                    } else {
                        let mut forced_c = p0.combat_cards;
                        let mut forced_r = p0.repeat_spent;
                        let mut forced_d = e0.combat_dooms;
                        let mut forced_c2a = sum_c2a(e0);
                        let mut min_ward = e0.combat_ward_mana;
                        let mut min_dward = e0.combat_doom_ward_mana;
                        let mut max_da_no = e0.delta_after_no_well;
                        let mut max_da_with = e0.delta_after_with_well;
                        let plan_net = |p: &CombatSpellPlan, e: &CombatPlanExtra| -> u8 {
                            p.total_net_cards()
                                .saturating_add(e.combat_dooms)
                                .saturating_add(sum_c2a(e).iter().sum::<u8>())
                        };
                        let mut min_phi_drop = plan_net(p0, e0);
                        let mut attacked_union = p0.attacked_mask;
                        for (p, e) in valid_plans[1..].iter().zip(valid_extras[1..].iter()) {
                            for i in 0..8 {
                                forced_c[i] = forced_c[i].min(p.combat_cards[i]);
                            }
                            forced_r = forced_r.min(p.repeat_spent);
                            forced_d = forced_d.min(e.combat_dooms);
                            let c2 = sum_c2a(e);
                            for i in 0..5 {
                                forced_c2a[i] = forced_c2a[i].min(c2[i]);
                            }
                            min_ward = min_ward.min(e.combat_ward_mana);
                            min_dward = min_dward.min(e.combat_doom_ward_mana);
                            max_da_no = max_da_no.max(e.delta_after_no_well);
                            max_da_with = max_da_with.max(e.delta_after_with_well);
                            min_phi_drop = min_phi_drop.min(plan_net(p, e));
                            attacked_union |= p.attacked_mask;
                        }
                        let forced_sum: u8 = forced_c
                            .iter()
                            .sum::<u8>()
                            .saturating_add(forced_r)
                            .saturating_add(forced_d)
                            .saturating_add(forced_c2a.iter().sum::<u8>());
                        combat_cards = forced_c;
                        combat_repeat_spent = forced_r;
                        combat_ward_mana = min_ward;
                        combat_dooms = forced_d;
                        combat_doom_ward = min_dward;
                        combat_cat2a = forced_c2a;
                        combat_cat2a_fixed = forced_c2a;
                        combat_delta_after_no_well = max_da_no;
                        combat_delta_after_with_well = max_da_with;
                        combat_pareto_opt = Some(CombatParetoState {
                            plans: valid_plans,
                            extras: valid_extras,
                            extra_phi_drop: min_phi_drop.saturating_sub(forced_sum),
                            attacked_union,
                        });
                    }
                }
            }
            if post_opt.is_none() && !clearable && !has_disp_spells(&self.base) {
                return false;
            }
        }
        if post_opt.is_none() && clearable && !in_terrain_solve() {
            let fated: Vec<u8> = cells(side_bb(&self.base, 1)).collect();
            let moved: Vec<u8> = cells(side_bb(&self.base, 0)).collect();
            let bk = self.base.base_key();
            let oh = self.base.obs_hash();
            let sched_res = decide_with_terrain_cached(
                &self.base,
                bk,
                oh,
                &self.spec,
                &fated,
                &moved,
                self.allow_exile,
            );
            match sched_res {
                TerrainCombatVerdict::Accept {
                    schedule: Some(sched),
                    ..
                } => {
                    for (i, &op) in sched.ops.iter().enumerate() {
                        if i < MAX_CS_TERRAIN_OPS {
                            cs_ops_used.push(op);
                            if sched.alt_ops.get(i).is_some_and(Option::is_some) {
                                cs_tf_alt_mask |= 1u8 << i;
                            }
                        }
                    }
                    let mut cspec = self.spec;
                    cspec.spells = SpellTurnSpec::EMPTY;
                    for &op in &cs_ops_used {
                        let _ = cspec.spells.push_cs_terrain_op(op);
                    }
                    if sched.needs_mana_well {
                        cspec.spells.use_mana_well = 1;
                    }
                    if let Ok((st_after, _)) =
                        realize_combat_with_cspell(&self.base, &cspec, self.allow_exile)
                    {
                        let st_post = if st_after.winner == 0 && st_after.phase == PHASE_ATTACK {
                            Minions::apply(&st_after, &MinionsMove::EndPhase)
                        } else {
                            st_after
                        };
                        post_opt = Some(st_post);
                    } else {
                        let st_post = if sched.end_state.winner == 0
                            && sched.end_state.phase == PHASE_ATTACK
                        {
                            Minions::apply(&sched.end_state, &MinionsMove::EndPhase)
                        } else {
                            sched.end_state
                        };
                        post_opt = Some(st_post);
                    }
                }
                TerrainCombatVerdict::Accept { schedule: None, .. } => {
                    post_opt = attack_part_exile(&self.base, &self.spec, self.allow_exile);
                }
                _ => return false,
            }
            if post_opt.is_none() {
                return false;
            }
        } else if post_opt.is_none() && self.base.winner == 0 && !self.base.spawn_locked {
            let (combat_mask, ccd, staying_enemies, has_necro_kill) =
                combat_core_masks(&self.base, &self.spec);
            let nc_friends = side_bb(&self.base, 0) & !combat_mask;
            let nc_has_disallowed_exile = !self.allow_exile
                && byte_mask(&self.spec.moves, MOVE_EXILE, MOVE_EXILE) & nc_friends != 0;
            if !has_necro_kill && nc_friends != 0 && !nc_has_disallowed_exile {
                let mut fc_spec = self.spec;
                fc_spec.spawns = [0; NUM_CELLS];
                for f in cells(nc_friends) {
                    fc_spec.moves[f as usize] = 0;
                }
                let base_key = self.base.base_key();
                let base_ptr = Arc::as_ptr(&self.base) as usize;
                let mut h = key_hasher();
                base_key.hash(&mut h);
                self.allow_exile.hash(&mut h);
                combat_mask.hash(&mut h);
                fc_spec.targets.hash(&mut h);
                fc_spec.moves.hash(&mut h);
                let slot = (h.finish() as usize) & (FC_POST_SLOTS - 1);
                let obs_h = if self.base.spells_enabled {
                    self.base.obs_hash()
                } else {
                    0
                };
                let spell_sig_matches = |e: &FcPostEntry| -> bool {
                    if !self.base.spells_enabled {
                        return e.spell_sig.is_none();
                    }
                    match (e.spell_sig.as_deref(), self.base.spells.as_deref()) {
                        (Some((oh, durs, dmg, terr, blk)), Some(sp)) => {
                            *oh == obs_h
                                && *durs == sp.unit_durs
                                && *dmg == sp.dmg_hi
                                && *terr == sp.terrains
                                && *blk == sp.blockades
                        }
                        (None, None) => true,
                        _ => false,
                    }
                };
                post_opt = FC_POST_CACHE.with(|cache| {
                    let c = cache.borrow();
                    c.get(slot)
                        .and_then(|e| e.as_ref())
                        .filter(|e| {
                            e.base_ptr == base_ptr
                                && e.base_key == base_key
                                && e.allow_exile == self.allow_exile
                                && e.combat_mask == combat_mask
                                && e.fc_targets == fc_spec.targets
                                && e.fc_moves == fc_spec.moves
                                && spell_sig_matches(e)
                        })
                        .and_then(|e| {
                            apply_noncombat_moves_on_fc_post(
                                &self.base,
                                &e.fc_post,
                                &self.spec,
                                combat_mask,
                                ccd,
                                staying_enemies,
                            )
                        })
                });
                if post_opt.is_none() {
                    if let Some(fc_post) =
                        attack_part_exile(&self.base, &fc_spec, self.allow_exile)
                    {
                        if fc_post.winner == 0
                            && fc_post.side == 0
                            && fc_post.phase == PHASE_SPAWN
                        {
                            post_opt = apply_noncombat_moves_on_fc_post(
                                &self.base,
                                &fc_post,
                                &self.spec,
                                combat_mask,
                                ccd,
                                staying_enemies,
                            );
                            let spell_sig = if self.base.spells_enabled {
                                self.base.spells.as_deref().map(|sp| {
                                    Box::new((
                                        obs_h,
                                        sp.unit_durs,
                                        sp.dmg_hi,
                                        sp.terrains,
                                        sp.blockades,
                                    ))
                                })
                            } else {
                                None
                            };
                            FC_POST_CACHE.with(|cache| {
                                let mut c = cache.borrow_mut();
                                if c.len() < FC_POST_SLOTS {
                                    c.resize_with(FC_POST_SLOTS, || None);
                                }
                                c[slot] = Some(FcPostEntry {
                                    base_ptr,
                                    base_key,
                                    allow_exile: self.allow_exile,
                                    combat_mask,
                                    fc_targets: fc_spec.targets,
                                    fc_moves: fc_spec.moves,
                                    spell_sig,
                                    fc_post,
                                });
                            });
                        }
                    }
                }
            }
        }
        let mut post = match post_opt {
            Some(p) => p,
            None => {
                if self.base.spells_enabled && has_disp_spells(&self.base) {
                    if let Ok((s_cs, acts)) =
                        attack_part_combat_only(&self.base, &self.spec, self.allow_exile)
                    {
                        if let Some(ext) = extract_combat_plan_spends(&self.base, &acts, false) {
                            combat_cards = ext.combat_cards;
                            combat_repeat_spent = ext.repeat_spent;
                            combat_repeat_bounced = ext.repeat_bounced_plus1;
                            combat_ward_mana = ext.extra.combat_ward_mana;
                            combat_dooms = ext.extra.combat_dooms;
                            combat_doom_ward = ext.extra.combat_doom_ward_mana;
                            for i in 0..5 {
                                combat_cat2a[i] = ext.extra.combat_cat2a_nondisp[i]
                                    .saturating_add(ext.extra.combat_cat2a_disp[i]);
                            }
                            combat_cat2a_fixed = combat_cat2a;
                            combat_delta_after_no_well = ext.extra.delta_after_no_well;
                            combat_delta_after_with_well = ext.extra.delta_after_with_well;
                            combat_disps = ext.combat_disps;
                            let mut st_p = ext.post_state;
                            if st_p.winner == 0 && st_p.phase == PHASE_ATTACK && !st_p.spawn_locked
                            {
                                st_p = Minions::apply(&st_p, &MinionsMove::EndPhase);
                            }
                            st_p
                        } else {
                            let mut st_p = s_cs;
                            if st_p.winner == 0 && st_p.phase == PHASE_ATTACK && !st_p.spawn_locked
                            {
                                st_p = Minions::apply(&st_p, &MinionsMove::EndPhase);
                            }
                            st_p
                        }
                    } else {
                        return false;
                    }
                } else {
                    match attack_part_exile(&self.base, &self.spec, self.allow_exile) {
                        Some(p) => p,
                        None => return false,
                    }
                }
            }
        };
        let board_reset = (!self.base.post_reset_same_turn && post.post_reset_same_turn)
            || post.scores != self.base.scores;
        if post.winner != 0 || board_reset || post.side != 0 {
            // Game over, board reset, or spell-less turn 0: `post` is already the next turn.
            self.next_turn(post, lazy_next);
            return true;
        }
        if post.spells_enabled {
            self.spec.spells = SpellTurnSpec::EMPTY;
            for &op in &cs_ops_used {
                let _ = self.spec.spells.push_cs_terrain_op(op);
            }
            self.spec.spells.combat_cards = combat_cards;
            self.spec.spells.repeat_spent = combat_repeat_spent;
            self.spec.spells.repeat_bounced_plus1 = combat_repeat_bounced;
            self.spec.spells.combat_ward_mana = combat_ward_mana;
            self.spec.spells.combat_dooms = combat_dooms;
            self.spec.spells.combat_doom_ward_mana = combat_doom_ward;
            self.spec.spells.cat2a_cards = combat_cat2a;
            for d in &combat_disps {
                let _ = self.spec.spells.push_disp(*d);
            }
            restore_turn_start_spell_economy(&mut post, &self.base);
            let mut cs_st = CsState::from_post_combat(&post, post.side_bb(0));
            cs_st.cs_tf_alt_mask = cs_tf_alt_mask;
            cs_st.combat_n_disps = combat_disps.len().min(MAX_ENEMY_DISPS) as u8;
            cs_st.combat_cat2a_fixed = combat_cat2a_fixed;
            cs_st.combat_repeat_fixed = combat_repeat_spent;
            cs_st.combat_delta_after_no_well = combat_delta_after_no_well;
            cs_st.combat_delta_after_with_well = combat_delta_after_with_well;
            reconcile_combat_disps(&mut cs_st, &self.base, &post, &combat_disps);
            self.combat_pareto = combat_pareto_opt.map(Arc::new);
            self.cs_state = Some(Arc::new(cs_st));
            // Non-PCB turns already in `PHASE_SPAWN` must go straight to `Stage::Spawns`
            // (never entering `Stage::CombatSpells` in `PHASE_SPAWN`, `B11`).
            if post.phase == PHASE_SPAWN {
                let mut sc: CellList = cells(post.spawn_bb(0)).collect();
                sc.shuffle(&mut self.rng(2));
                self.spawn_cells = sc;
                self.post = Some(Arc::new(post));
                self.stage = Stage::Spawns;
                self.spell_phase = SPELL_PHASE_NONE;
                self.idx = 0;
            } else {
                self.spawn_cells = CellList::new();
                self.post = Some(Arc::new(post));
                self.stage = Stage::CombatSpells;
                self.spell_phase = SPELL_PHASE_NONE;
                self.idx = 0;
            }
            return true;
        }
        if post.phase == PHASE_SPAWN {
            let mut sc: CellList = cells(post.spawn_bb(0)).collect();
            sc.shuffle(&mut self.rng(2));
            self.spawn_cells = sc;
            self.post = Some(Arc::new(post));
            self.stage = Stage::Spawns;
            self.spell_phase = SPELL_PHASE_NONE;
            self.idx = 0;
        } else {
            self.next_turn(post, lazy_next);
        }
        true
    }

    pub fn is_terminal(&self) -> bool {
        self.stage == Stage::Terminal
    }

    /// The terminal value for the side to move at `base`, with the depth
    /// reinforcement heuristic (Cohen-Solal, arXiv 2008.01188, section 6.2.2):
    /// quick wins beat slow ones and slow losses beat quick ones. A win on
    /// turn `t` is worth `0.5 + 0.5 * (1 - DEPTH_LAMBDA * t / MAX_TURNS)`, a
    /// loss the mirror image, a draw 0.5.
    pub fn terminal_value(&self) -> f32 {
        let margin = if self.base.turn_cap == 0 {
            let d = self.base.turn.saturating_sub(self.root_turn).min(MAX_TURNS);
            let elapsed_frac = f32::from(d) / f32::from(MAX_TURNS);
            0.5 * (1.0 - DEPTH_LAMBDA * elapsed_frac)
        } else {
            let rem = self.base.turns_left();
            let elapsed_frac =
                f32::from(MAX_TURNS.saturating_sub(rem.min(MAX_TURNS))) / f32::from(MAX_TURNS);
            let tiebreak = if rem > MAX_TURNS {
                1e-4 * f32::from(self.base.turn.saturating_sub(self.root_turn).min(MAX_TURNS))
            } else {
                0.0
            };
            (0.5 * (1.0 - DEPTH_LAMBDA * elapsed_frac) - tiebreak).max(0.25)
        };
        0.5 + margin * f32::from(self.terminal_outcome())
    }

    /// The result for the side to move at `base`: 1 win, -1 loss, 0 draw.
    pub fn terminal_outcome(&self) -> i8 {
        match self.base.winner {
            1 => 1, // canonical side 0 = the mover of `base`
            2 => -1,
            _ => 0,
        }
    }

    /// Heap bytes this state owns: its vectors (including `ictx`), and the cached options and
    /// their witnesses (the second number, separately).
    pub fn heap_bytes(&self) -> (usize, usize) {
        let post = self
            .post
            .as_ref()
            .map_or(0, |a| size_of::<MinionsState>() / Arc::strong_count(a).max(1));
        let ictx = self
            .ictx
            .as_ref()
            .map_or(0, |a| size_of::<MinionsState>() / Arc::strong_count(a).max(1));
        let o = self.opts.as_ref().map_or(0, |x| {
            x.0.capacity() + x.1.capacity() * size_of::<TurnSpec>()
        });
        (post + ictx, o)
    }

    /// Forget the cached options and their witnesses (a node whose children
    /// exist no longer needs them).
    pub fn drop_options(&mut self) {
        self.opts = None;
    }

    /// Options for the current step, computed once and cached.
    pub fn options(&mut self) -> Vec<u8> {
        self.ensure_turn_lists();
        if self.opts.is_none() {
            self.opts = Some(Box::new(self.compute_options()));
        }
        self.opts.as_ref().map(|o| o.0.clone()).unwrap_or_default()
    }

    /// Apply single-option steps while they stay within this mover's turn.
    /// Returns the options of the first real choice (empty = dead end).
    pub fn collapse_forced(&mut self) -> Vec<u8> {
        loop {
            let o = self.options();
            if o.len() != 1 {
                return o;
            }
            let t = self.child(o[0]);
            if t.flipped != self.flipped
                || t.is_terminal()
                || (self.stage == Stage::PickNecro && t.stage != Stage::PickNecro)
            {
                return o; // the forced step ends the turn: keep it as a child
            }
            *self = t;
        }
    }

    /// What option `v` of the current step decides, in the real board's cell
    /// names, for analysis views.
    pub fn step_label(&self, v: u8) -> String {
        debug_assert!(!self.is_lazy_turn(), "step_label called on lazy StepState");
        let cell = |c: u8| {
            let r = if self.flipped {
                rot(c as usize) as u8
            } else {
                c
            };
            cell_name(r)
        };
        let unit = |c: u8| {
            self.base
                .piece_at(c)
                .map_or("?".to_string(), |(sd, u)| self.base.stats_for(sd, u).name.to_string())
        };
        match self.stage {
            Stage::Fates => {
                let e = self.enemies[self.idx];
                let what = match v {
                    TARGET_STAY => "spare",
                    TARGET_KILL => "kill",
                    _ => "unsummon",
                };
                format!("{what} {} {}", unit(e), cell(e))
            }
            Stage::Moves => {
                let c = self.friends[self.idx];
                if v == MOVE_EXILE {
                    format!("exile {} {}", unit(c), cell(c))
                } else {
                    let d = move_dest_opt(c as usize, v).map_or(c, |x| x as u8);
                    if d == c {
                        format!("hold {} {}", unit(c), cell(c))
                    } else {
                        format!("move {} {}{}", unit(c), cell(c), cell(d))
                    }
                }
            }
            Stage::Spawns => {
                let at = self.spawn_cells[self.idx];
                match Unit::from_index(v) {
                    Some(u) if v != 0 => {
                        format!(
                            "{}@{}",
                            self.base.buyable_stats(u).ch.to_ascii_uppercase(),
                            cell(at)
                        )
                    }
                    _ => format!("no spawn {}", cell(at)),
                }
            }
            Stage::Terminal => String::new(),
            Stage::PickNecro => {
                let name = ADV_NECRO_FULL_NAMES.get(v as usize).copied().unwrap_or("?");
                format!("pick {name}")
            }
            Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => self.spell_step_label(v, 0),
        }
    }

    /// The decisions made so far this turn, as [`Self::step_label`] names
    /// them (fates, then moves, then spawns; "spare" fates and "no spawn"s
    /// included), for analysis views.
    pub fn decided_labels(&self) -> Vec<String> {
        if self.stage == Stage::PickNecro {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut s = self.bare_clone();
        let stages = [Stage::Fates, Stage::Moves, Stage::Spawns];
        for st in stages {
            if st as u8 > self.stage as u8 && self.stage != Stage::Terminal {
                break;
            }
            let n = match st {
                Stage::Fates => {
                    if self.stage == st {
                        self.idx
                    } else {
                        self.enemies.len()
                    }
                }
                Stage::Moves => {
                    if self.stage == st {
                        self.idx
                    } else {
                        self.friends.len()
                    }
                }
                _ => {
                    if self.stage == st {
                        self.idx
                    } else {
                        self.spawn_cells.len()
                    }
                }
            };
            s.stage = st;
            for i in 0..n {
                s.idx = i;
                let v = match st {
                    Stage::Fates => self.spec.targets[self.enemies[i] as usize],
                    Stage::Moves => self.spec.moves[self.friends[i] as usize],
                    _ => self.spec.spawns[self.spawn_cells[i] as usize],
                };
                out.push(s.step_label(v));
            }
        }
        out
    }

    /// Legal options for the current step (empty at a dead end or `Terminal`).
    pub fn children(&self) -> Vec<u8> {
        debug_assert!(!self.is_lazy_turn(), "children called on lazy StepState");
        match &self.opts {
            Some(o) => o.0.clone(),
            None => self.compute_options().0,
        }
    }

    fn compute_options(&self) -> (Vec<u8>, Vec<TurnSpec>) {
        self.compute_options_with(None)
    }

    fn compute_options_with(&self, oracle: Option<Oracle>) -> (Vec<u8>, Vec<TurnSpec>) {
        self.compute_options_sparse(oracle, None)
    }

    /// (2026-11-16) [`Self::compute_options_with`], and with `same` the options whose witness is exactly this node's
    /// witness with the option swapped in (`moves[cell] = k` at a move; the witness itself at a spawn) are left out of
    /// the witness list and marked in `*same` by option index instead (the list then holds the others, in order):
    /// [`prep_compute`](crate::lattice::prep_compute) stored and compared a 300-byte copy of each.
    /// `same.ed` marks (by option index) the options whose witness is this node's with `same.edits[j]` applied (the
    /// j-th marked one; `moves` writes): not listed either.
    pub(crate) fn compute_options_sparse(
        &self,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
    ) -> (Vec<u8>, Vec<TurnSpec>) {
        self.compute_options_sparse_inner(oracle, same, false)
    }

    fn compute_options_sparse_inner(
        &self,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
        cell_independent_spawns: bool,
    ) -> (Vec<u8>, Vec<TurnSpec>) {
        let (o, w) = self.compute_options_sparse_at(
            None,
            self.allow_exile,
            oracle,
            same,
            cell_independent_spawns,
            None,
        );
        (o.to_vec(), w)
    }

    fn compute_options_sparse_at(
        &self,
        cur_cell: Option<u8>,
        allow_exile: bool,
        oracle: Option<Oracle>,
        mut same: Option<&mut SparseOut>,
        cell_independent_spawns: bool,
        node_ctx: Option<&mut NodeOptCtx>,
    ) -> (OptList, Vec<TurnSpec>) {
        debug_assert!(
            !self.is_lazy_turn(),
            "compute_options_sparse_at called on lazy StepState"
        );
        if let Some(m) = same.as_deref_mut() {
            m.same = 0;
            m.ed = 0;
            m.edits.clear();
        }
        if self.invalid {
            return (OptList::new(), Vec::new());
        }
        // A lazily offered option's witness is found here, when the node is
        // first expanded; none means the node is a dead end.
        let resolved;
        let wit: &TurnSpec = if is_pending(&self.witness) && defer_level() == 0 {
            match self.resolve_witness() {
                Some(w) => {
                    // not this node's witness: every option keeps its own
                    same = None;
                    resolved = w;
                    &resolved
                }
                None => return (OptList::new(), Vec::new()),
            }
        } else {
            &self.witness
        };
        match self.stage {
            Stage::Terminal => (OptList::new(), Vec::new()),
            Stage::PickNecro => {
                let avail = self.base.avail_adv_necros_mask(0);
                let mut o = OptList::new();
                for k in 0..self.base.adv_necro_count() as u8 {
                    if (avail & (1u8 << k)) != 0 {
                        o.push(k);
                    }
                }
                match same {
                    Some(m) => {
                        m.same = (1u64 << o.len()) - 1;
                        (o, Vec::new())
                    }
                    None => {
                        let w = vec![TurnSpec::empty(); o.len()];
                        (o, w)
                    }
                }
            }
            Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => (OptList::new(), Vec::new()),
            Stage::Fates => {
                let e = cur_cell.unwrap_or_else(|| self.enemies[self.idx]);
                self.fate_options_at(e, allow_exile, wit, oracle, same, node_ctx)
            }
            Stage::Moves => {
                let c = cur_cell.unwrap_or_else(|| self.friends[self.idx]);
                self.move_options_sparse_at(c, allow_exile, wit, oracle, same, node_ctx)
            }
            Stage::Spawns => {
                let o = if cell_independent_spawns {
                    self.spawn_options_all_opt()
                } else {
                    let at = cur_cell.unwrap_or_else(|| self.spawn_cells[self.idx]);
                    self.spawn_options_at_opt(at)
                };
                match same {
                    Some(m) if o.len() <= 64 => {
                        m.same = if o.len() == 64 {
                            u64::MAX
                        } else {
                            (1u64 << o.len()) - 1
                        };
                        (o, Vec::new())
                    }
                    _ => {
                        let w = vec![*wit; o.len()];
                        (o, w)
                    }
                }
            }
        }
    }

    // ── Lattice hooks (`lattice.rs`) ────────────────────────────────────────
    //
    // The lattice decides the current stage's variables in any order: the
    // decided ones are always the prefix `[..idx]` of the stage's list, and
    // every feasibility check reads the decided set, not the order.

    /// The current stage's undecided variables (cells).
    pub(crate) fn undecided(&self) -> &[u8] {
        debug_assert!(!self.is_lazy_turn(), "undecided called on lazy StepState");
        match self.stage {
            Stage::Fates => &self.enemies[self.idx..],
            Stage::Moves | Stage::PickNecro => &self.friends[self.idx..],
            Stage::Spawns => &self.spawn_cells[self.idx..],
            Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => &[],
        }
    }

    /// This state with undecided variable `h` moved to the current slot, so
    /// that [`Self::lattice_options`] and [`Self::lattice_child`] decide it.
    pub(crate) fn with_next(&self, h: u8) -> StepState {
        debug_assert!(!self.is_lazy_turn(), "with_next called on lazy StepState");
        let mut s = self.bare_clone();
        let i = s.idx;
        let list = match s.stage {
            Stage::Fates => &mut s.enemies,
            Stage::Moves | Stage::PickNecro => &mut s.friends,
            Stage::Spawns => &mut s.spawn_cells,
            Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => return s,
        };
        if let Some(j) = list[i..].iter().position(|&x| x == h) {
            list.swap(i, i + j);
        }
        s
    }

    /// (2026-11-15) A working copy for [`Self::options_of`] (one per prepare instead of one per variable).
    #[cfg(test)]
    pub(crate) fn scratch(&self) -> StepState {
        self.bare_clone()
    }

    /// `self.with_next(h).compute_options_sparse(oracle, same)` directly on `&self` without cloning
    /// or swapping `enemies`/`friends`/`spawn_cells`, returning stack-allocated [`OptList`].
    #[cfg(test)]
    pub(crate) fn options_of_in_place(
        &self,
        h: u8,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
    ) -> (OptList, Vec<TurnSpec>) {
        self.options_of_in_place_exile(h, self.allow_exile, oracle, same)
    }

    /// Like [`Self::options_of_in_place`] with an explicit `allow_exile` override (eliminates
    /// [`Self::scratch`] copies in `lattice.rs`).
    pub(crate) fn options_of_in_place_exile(
        &self,
        h: u8,
        allow_exile: bool,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
    ) -> (OptList, Vec<TurnSpec>) {
        self.options_of_in_place_ctx(h, allow_exile, oracle, same, None)
    }

    /// Like [`Self::options_of_in_place_exile`], sharing a per-node [`NodeOptCtx`] across all
    /// undecided variables at the node (`NodeMoveDisproveCtx` / `FateTryCtx` / cached `ictx`).
    pub(crate) fn options_of_in_place_ctx(
        &self,
        h: u8,
        allow_exile: bool,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
        node_ctx: Option<&mut NodeOptCtx>,
    ) -> (OptList, Vec<TurnSpec>) {
        let cur = match self.stage {
            Stage::Fates => Some(if self.enemies[self.idx..].contains(&h) {
                h
            } else {
                self.enemies[self.idx]
            }),
            Stage::Moves | Stage::PickNecro => Some(if self.friends[self.idx..].contains(&h) {
                h
            } else {
                self.friends[self.idx]
            }),
            Stage::Spawns => Some(if self.spawn_cells[self.idx..].contains(&h) {
                h
            } else {
                self.spawn_cells[self.idx]
            }),
            Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => None,
        };
        self.compute_options_sparse_at(cur, allow_exile, oracle, same, false, node_ctx)
    }

    /// `self.with_next(h).compute_options_with(oracle)` in place without swapping lists;
    /// populates `self.ictx` lazily once per prepare when missing.
    #[cfg(test)]
    pub(crate) fn options_of(
        &mut self,
        h: u8,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
    ) -> (Vec<u8>, Vec<TurnSpec>) {
        self.ensure_turn_lists();
        self.ensure_ictx_cached();
        let (o, w) = self.options_of_in_place_exile(h, self.allow_exile, oracle, same);
        (o.to_vec(), w)
    }

    #[cfg(test)]
    #[inline]
    fn ensure_ictx_cached(&mut self) {
        if self.ictx.is_none()
            && nodectx_on()
            && inc_on()
            && matches!(self.stage, Stage::Fates | Stage::Moves)
            && !is_pending(&self.witness)
        {
            if let Some(e) = ctx_of(&self.base, &self.witness) {
                self.ictx = Some(Arc::new(e));
            }
        }
    }

    /// Lazily derive `self.ictx` from `parent` (if provided) or the thread-local witness cache.
    /// Called by prepare paths right before `options_of` / `options_of_in_place` so non-same
    /// children that are never prepared avoid eager `fate_try`/`move_try` and `Arc<MinionsState>`
    /// allocation.
    pub(crate) fn derive_ictx_from_parent(&mut self, parent: Option<(&StepState, Option<u8>, u8)>) {
        if self.ictx.is_some()
            || !nodectx_on()
            || !inc_on()
            || !matches!(self.stage, Stage::Fates | Stage::Moves)
            || is_pending(&self.witness)
        {
            return;
        }
        if let Some((p, h, v)) = parent {
            if !is_pending(&p.witness)
                && matches!(p.stage, Stage::Fates | Stage::Moves)
                && (Arc::ptr_eq(&self.base, &p.base) || self.base.state == p.base.state)
            {
                if self.witness == p.witness {
                    if let Some(e) = &p.ictx {
                        tally_add(TALLY_NODECTX, 1);
                        self.ictx = Some(Arc::clone(e));
                        return;
                    }
                } else if let Some(end) = p.ictx.as_deref() {
                    let r = match p.stage {
                        Stage::Fates => fate_try(&p.witness, end, p.cur_at(h), v),
                        Stage::Moves => {
                            let decided = p.friends[..p.idx].iter().fold(0, |b, &x| b | bit(x));
                            move_try(&p.base, &p.witness, end, p.cur_at(h), v, decided)
                        }
                        _ => None,
                    };
                    if let Some((w2, e2)) = r {
                        if w2 == self.witness {
                            tally_add(TALLY_NODECTX + 1, 1);
                            self.ictx = Some(Arc::new(e2));
                            return;
                        }
                    }
                    tally_add(TALLY_NODECTX + 2, 1);
                }
            }
        }
        if let Some(e) = ctx_of(&self.base, &self.witness) {
            self.ictx = Some(Arc::new(e));
        }
    }

    /// The witness certifying this node's decisions so far.
    pub(crate) fn witness(&self) -> &TurnSpec {
        &self.witness
    }

    /// The current variable's options and their witnesses (uncached).
    pub(crate) fn lattice_options(&self) -> (Vec<u8>, Vec<TurnSpec>) {
        self.compute_options()
    }

    /// [`Self::lattice_options`] with the witnesses equal to the swapped own one left out (see
    /// [`Self::compute_options_sparse`]).
    pub(crate) fn lattice_options_sparse(&self, same: &mut SparseOut) -> (Vec<u8>, Vec<TurnSpec>) {
        self.compute_options_sparse_inner(None, Some(same), true)
    }

    /// The child deciding the current variable as `v`, certified by `w`.
    pub(crate) fn lattice_child(&self, v: u8, w: TurnSpec) -> StepState {
        self.lattice_child_at(None, v, w)
    }

    /// (2026-11-15) `self.with_next(h).lattice_child(v, w)` without the intermediate copy of the state: `h` is
    /// swapped into the current slot of the child's own lists (None: as [`Self::lattice_child`]).
    pub(crate) fn lattice_child_at(&self, h: Option<u8>, v: u8, w: TurnSpec) -> StepState {
        let ictx = if nodectx_on() {
            self.child_ictx_same(&w, None)
        } else {
            None
        };
        let mut c = self.child_with_at(h, v, w);
        self.keep_ictx(&mut c, ictx, &w);
        c
    }

    /// Like [`Self::lattice_child_at_pooled_same`] in a plain `Box<StepState>` (for parity tests).
    #[cfg(test)]
    pub(crate) fn lattice_child_at_box_same(
        &self,
        h: Option<u8>,
        v: u8,
        w: &TurnSpec,
        same_wit: Option<bool>,
    ) -> Box<StepState> {
        let ictx = if nodectx_on() {
            self.child_ictx_same(w, same_wit)
        } else {
            None
        };
        let mut c = self.child_box(h, v, w);
        self.keep_ictx(&mut c, ictx, w);
        c
    }

    /// [`Self::lattice_child_at`] built directly in a thread-local [`PooledState`] slab slot,
    /// accepting an optional precomputed `same_wit` flag to skip the 300-byte witness comparison.
    pub(crate) fn lattice_child_at_pooled_same(
        &self,
        h: Option<u8>,
        v: u8,
        w: &TurnSpec,
        same_wit: Option<bool>,
    ) -> PooledState {
        let ictx = if nodectx_on() {
            self.child_ictx_same(w, same_wit)
        } else {
            None
        };
        let mut c = self.child_raw_pooled(w);
        c.finish_child_inner(h, v, true);
        self.keep_ictx(&mut c, ictx, w);
        c
    }

    #[inline(always)]
    fn keep_ictx(&self, c: &mut StepState, ictx: Option<Arc<MinionsState>>, w: &TurnSpec) {
        // only while the child is in the same turn with that witness (settling may start the next turn)
        if ictx.is_some()
            && (Arc::ptr_eq(&c.base, &self.base) || c.base.state == self.base.state)
            && c.witness == *w
        {
            c.ictx = ictx;
        }
    }

    /// Share `self.ictx` (`Arc::clone`) only when the child keeps `self.witness`.
    /// Non-same children defer `ictx` derivation until `options_of` / [`Self::derive_ictx_from_parent`].
    #[inline]
    fn child_ictx_same(
        &self,
        w: &TurnSpec,
        known_same: Option<bool>,
    ) -> Option<Arc<MinionsState>> {
        if !inc_on()
            || matches!(
                self.stage,
                Stage::Spawns
                    | Stage::Terminal
                    | Stage::PickNecro
                    | Stage::EndDurations
                    | Stage::CardSettlement
                    | Stage::PostCombatBoard
                    | Stage::CombatSpells
            )
            || (self.stage == Stage::Moves && self.idx + 1 >= self.friends.len())
            || is_pending(w)
            || is_pending(&self.witness)
        {
            return None;
        }
        let e = self.ictx.as_ref()?;
        let same = known_same.unwrap_or_else(|| *w == self.witness);
        if same {
            tally_add(TALLY_NODECTX, 1);
            Some(Arc::clone(e))
        } else {
            None
        }
    }

    /// The incremental context for options computed from `wit`: the node's own when `wit` is its witness, else the
    /// cache ([`crate::legal::ctx_of`]).
    fn ictx_for(&self, wit: &TurnSpec) -> Option<Cow<'_, MinionsState>> {
        if !inc_on() || is_pending(wit) {
            return None;
        }
        if nodectx_on() && ptr_eq(wit, &self.witness) {
            if let Some(e) = &self.ictx {
                tally_add(TALLY_NODECTX + 3, 1);
                return Some(Cow::Borrowed(&**e));
            }
        }
        ctx_of(&self.base, wit).map(Cow::Owned)
    }

    /// Take `w` (a known completion of the decisions so far) as this node's
    /// witness, in place of a deferred search.
    pub(crate) fn set_witness(&mut self, w: TurnSpec) {
        if w != self.witness {
            self.ictx = None;
        }
        self.witness = w;
    }

    /// Like [`Self::set_witness`], also populating `self.ictx` from an already-computed
    /// pre-`EndPhase` end state (e.g. from [`check_exile_with_end`]) without re-running `decide`.
    pub(crate) fn set_witness_with_ictx(&mut self, w: TurnSpec, end: Option<MinionsState>) {
        self.witness = w;
        self.ictx = if nodectx_on() && inc_on() {
            end.map(Arc::new)
        } else {
            None
        };
    }

    /// (2026-11-09 lattice state eviction) A digest of everything but the cached options: equal digests mean a
    /// rebuilt state is the evicted one.
    pub(crate) fn digest(&self) -> u64 {
        if !self.lists_ready {
            let mut tmp = self.bare_clone();
            tmp.ensure_turn_lists();
            return tmp.digest();
        }
        // (2026-11-15) foldhash, not SipHash: only compared with itself (the eviction rebuild check)
        let mut h = key_hasher();
        self.base.base_key().hash(&mut h);
        self.flipped.hash(&mut h);
        for t in [&self.spec, self.done(), &self.witness] {
            t.moves.hash(&mut h);
            t.targets.hash(&mut h);
            t.spawns.hash(&mut h);
            t.necro_pick.hash(&mut h);
            if self.base.spells_enabled {
                t.spells.hash(&mut h);
            }
        }
        self.enemies.hash(&mut h);
        self.friends.hash(&mut h);
        self.spawn_cells.hash(&mut h);
        (self.stage as u8).hash(&mut h);
        self.spell_phase.hash(&mut h);
        self.idx.hash(&mut h);
        self.claimed.hash(&mut h);
        self.post.as_ref().map(|p| p.spawn_phase_key()).hash(&mut h);
        self.salt.hash(&mut h);
        h.finish()
    }

    /// Whether [`Self::resolve_pending`] has nothing to do.
    pub(crate) fn resolve_pending_is_noop(&self) -> bool {
        !is_pending(&self.witness)
    }

    /// Run the exact search a lazily offered option deferred to this node.
    /// False: the decisions so far cannot be completed (a dead end).
    pub(crate) fn resolve_pending(&mut self) -> bool {
        if self.invalid {
            return false;
        }
        if !is_pending(&self.witness) || defer_level() > 0 {
            return true;
        }
        match self.resolve_witness_with_end() {
            Some((w, end_opt)) => {
                self.set_witness_with_ictx(w, end_opt);
                true
            }
            None => false,
        }
    }

    fn bare_clone(&self) -> StepState {
        StepState {
            base: self.base.clone(),
            flipped: self.flipped,
            allow_exile: self.allow_exile,
            lists_ready: self.lists_ready,
            invalid: self.invalid,
            root_turn: self.root_turn,
            spec: self.spec,
            enemies: self.enemies.clone(),
            friends: self.friends.clone(),
            spawn_cells: self.spawn_cells.clone(),
            stage: self.stage,
            spell_phase: self.spell_phase,
            idx: self.idx,
            claimed: self.claimed,
            post: self.post.clone(),
            pcb_ctx: self.pcb_ctx.clone(),
            pcb_pareto: self.pcb_pareto.clone(),
            combat_pareto: self.combat_pareto.clone(),
            cs_state: self.cs_state.clone(),
            pre_done: self.pre_done.clone(),
            salt: self.salt,
            opts: None,
            witness: self.witness,
            ictx: self.ictx.clone(),
        }
    }

    /// The budgeted exact search's verdict on this node's decisions so far, as [`Self::resolve_witness`] asks it
    /// (census tests): 0 found, 1 impossible, 2 unknown.
    pub(crate) fn resolve_verdict(&self, budget: u32) -> u8 {
        let n_fated = if self.stage == Stage::Fates { self.idx } else { self.enemies.len() };
        let fated = self.enemies[..n_fated].iter().fold(0, |b, &x| b | bit(x));
        let decided = if self.stage == Stage::Moves {
            self.friends[..self.idx].iter().fold(0, |b, &x| b | bit(x))
        } else {
            0
        };
        match exact_realize(&self.base, &self.spec, decided, fated, budget) {
            Exact::Found(..) => 0,
            Exact::Impossible => 1,
            Exact::Unknown => 2,
        }
    }

    /// The exact search for this node's decisions so far (the query its
    /// parent deferred under [`LAZY_WITNESS`]).
    fn resolve_witness(&self) -> Option<TurnSpec> {
        self.resolve_witness_with_end().map(|(w, _)| w)
    }

    fn resolve_witness_with_end(&self) -> Option<(TurnSpec, Option<MinionsState>)> {
        let n_fated = if self.stage == Stage::Fates {
            self.idx
        } else {
            self.enemies.len()
        };
        let fated = self.enemies[..n_fated].iter().fold(0, |b, &x| b | bit(x));
        let decided = if self.stage == Stage::Moves {
            self.friends[..self.idx].iter().fold(0, |b, &x| b | bit(x))
        } else {
            0
        };
        let clearable_masks = self.base.terrain_clear_info().clearable_masks;
        let spell_assist = has_spell_combat_assist(&self.base);
        if legal_on() || clearable_masks > 1 || spell_assist {
            let moved: &[u8] = if self.stage == Stage::Moves {
                &self.friends[..self.idx]
            } else {
                &[]
            };
            if clearable_masks > 1 {
                match combat_check_exile(
                    &self.base,
                    &self.spec,
                    &self.enemies[..n_fated],
                    moved,
                    self.allow_exile,
                ) {
                    Some(Ok((w, path))) => {
                        exact_cache_put(&self.base, &w, &path);
                        tally_add(TALLY_LAZY + 1, 1);
                        return Some((w, None));
                    }
                    Some(Err(_)) if !spell_assist => {
                        tally_add(TALLY_LAZY + 2, 1);
                        return None;
                    }
                    _ => {}
                }
            } else {
                match check_exile_with_end(
                    &self.base,
                    &self.spec,
                    &self.enemies[..n_fated],
                    moved,
                    self.allow_exile,
                ) {
                    Some(Ok((w, path, end_opt))) => {
                        exact_cache_put(&self.base, &w, &path);
                        tally_add(TALLY_LAZY + 1, 1);
                        return Some((w, end_opt));
                    }
                    Some(Err(_)) if !spell_assist => {
                        tally_add(TALLY_LAZY + 2, 1);
                        return None;
                    }
                    _ => {}
                }
            }
        }
        let t0 = Instant::now();
        let r = exact_realize_exile(
            &self.base,
            &self.spec,
            decided,
            fated,
            exact_budget(),
            self.allow_exile,
        );
        exact_site(usize::from(self.stage != Stage::Fates), t0);
        match r {
            Exact::Found(w, _) => {
                tally_add(TALLY_LAZY + 1, 1);
                Some((w, None))
            }
            Exact::Unknown => {
                if !legal_on() && clearable_masks <= 1 && !spell_assist {
                    let moved: &[u8] = if self.stage == Stage::Moves {
                        &self.friends[..self.idx]
                    } else {
                        &[]
                    };
                    if let Some(Ok((w, path, end_opt))) = check_exile_with_end(
                        &self.base,
                        &self.spec,
                        &self.enemies[..n_fated],
                        moved,
                        self.allow_exile,
                    ) {
                        exact_cache_put(&self.base, &w, &path);
                        tally_add(TALLY_LAZY + 1, 1);
                        return Some((w, end_opt));
                    }
                }
                if spell_assist {
                    let mut fixes: Vec<Fix> = Vec::new();
                    for &e in &self.enemies[..n_fated] {
                        fixes.push(Fix::Fate {
                            cell: e,
                            t: self.spec.targets[e as usize],
                        });
                    }
                    if self.stage == Stage::Moves {
                        for &f in &self.friends[..self.idx] {
                            let k = match self.spec.moves[f as usize] {
                                NO_MOVE => 0,
                                k => k,
                            };
                            fixes.push(Fix::Move { cell: f, k });
                        }
                    }
                    match spell_sat_complete(&self.base, &fixes, self.allow_exile) {
                        SatResult::Witness(w, order) => {
                            if sat_verify(&self.base, &w, &order).is_ok() {
                                tally_add(TALLY_LAZY + 1, 1);
                                return Some((w, None));
                            }
                        }
                        SatResult::Refuted(_)
                            if clearable_masks <= 1 && !has_disp_spells(&self.base) =>
                        {
                            // Proved genuinely impossible even with combat spells; do NOT set UNDECIDED!
                            tally_add(TALLY_LAZY + 2, 1);
                            return None;
                        }
                        _ => {}
                    }
                }
                UNDECIDED.with(|u| u.set(true));
                tally_add(TALLY_LAZY + 2, 1);
                None
            }
            Exact::Impossible => {
                tally_add(TALLY_LAZY + 2, 1);
                None
            }
        }
    }

    /// Apply one option from [`Self::children`], then settle.
    pub fn apply(&mut self, v: u8) {
        self.ensure_turn_lists();
        self.apply_raw(v);
        self.settle();
    }

    fn apply_raw(&mut self, v: u8) {
        // The option's witness becomes the new one; compute the options if a
        // caller applied without asking for them.
        let (o, w) = match self.opts.take() {
            Some(x) => *x,
            None => self.compute_options(),
        };
        if let Some(i) = o.iter().position(|&x| x == v) {
            // (2026-11-15) the node context belongs to the old witness
            if w[i] != self.witness {
                self.ictx = None;
            }
            self.witness = w[i];
        }
        self.apply_step(v);
    }

    /// The state after option `v`, settled. Unlike `clone` + `apply`, this does
    /// not copy this state's option cache (up to 37 witnesses per clone).
    pub fn child(&self, v: u8) -> StepState {
        let witness = match &self.opts {
            Some(x) => x.0.iter().position(|&y| y == v).map(|i| x.1[i]),
            None => {
                let (o, w) = self.compute_options();
                o.iter().position(|&x| x == v).map(|i| w[i])
            }
        };
        self.child_with(v, witness.unwrap_or(self.witness))
    }

    /// Overwrite `self` with `src` minus its option cache, reusing `self`'s allocations (2026-11-01: the cheap
    /// walk values ~30 children per node from one scratch state; a derived clone allocated three vectors and
    /// copied up to 37 cached witnesses each time). For raw steps, which never read the cache.
    pub fn assign_light(&mut self, src: &StepState) {
        self.base.clone_from(&src.base);
        self.flipped = src.flipped;
        self.allow_exile = src.allow_exile;
        self.lists_ready = src.lists_ready;
        self.invalid = src.invalid;
        self.root_turn = src.root_turn;
        self.spec = src.spec;
        self.enemies.clone_from(&src.enemies);
        self.friends.clone_from(&src.friends);
        self.spawn_cells.clone_from(&src.spawn_cells);
        self.stage = src.stage;
        self.spell_phase = src.spell_phase;
        self.idx = src.idx;
        self.claimed = src.claimed;
        match (&mut self.post, &src.post) {
            (Some(d), Some(s)) => d.clone_from(s),
            (d, s) => *d = s.clone(),
        }
        self.pcb_ctx.clone_from(&src.pcb_ctx);
        self.pcb_pareto.clone_from(&src.pcb_pareto);
        self.combat_pareto.clone_from(&src.combat_pareto);
        self.cs_state.clone_from(&src.cs_state);
        self.salt = src.salt;
        self.opts = None;
        self.witness = src.witness;
        self.ictx.clone_from(&src.ictx);
    }

    /// [`Self::child`] without the option search: the witness is left as
    /// this state's, so the result is only good for its view (which no
    /// witness enters) -- e.g. to rebuild a node as it was created, before
    /// its expansion collapsed forced steps into it.
    pub fn child_unchecked(&self, v: u8) -> StepState {
        self.child_with(v, self.witness)
    }

    /// The current variable's cell once `h` is swapped in (as [`Self::with_next`]).
    fn cur_at(&self, h: Option<u8>) -> u8 {
        let list = match self.stage {
            Stage::Fates => &self.enemies,
            Stage::Moves | Stage::PickNecro => &self.friends,
            _ => &self.spawn_cells,
        };
        match h {
            Some(h) if list[self.idx..].contains(&h) => h,
            _ => list[self.idx],
        }
    }

    fn child_with(&self, v: u8, witness: TurnSpec) -> StepState {
        self.child_with_at(None, v, witness)
    }

    fn child_with_at(&self, h: Option<u8>, v: u8, witness: TurnSpec) -> StepState {
        let mut c = self.child_raw(witness);
        c.finish_child(h, v);
        c
    }

    /// (2026-11-16) [`Self::child_with_at`] constructed directly in heap memory (avoids an
    /// intermediate ~1 KB stack copy + 300-byte witness copy on `board10`).
    #[cfg(test)]
    fn child_box(&self, h: Option<u8>, v: u8, witness: &TurnSpec) -> Box<StepState> {
        let mut c = self.child_raw_box(witness);
        c.finish_child(h, v);
        c
    }

    /// Initialize an uninitialized `StepState` at `p` from `self` with `witness`, `opts = None`,
    /// `ictx = None`, copying only the live prefixes of `enemies`/`friends`/`spawn_cells`.
    ///
    /// # Safety
    /// `p` must be valid for writes and non-overlapping with `self`.
    #[inline(always)]
    unsafe fn write_child_raw(&self, p: *mut StepState, witness: &TurnSpec) {
        // Compile-time exhaustiveness guard: adding a field to `StepState` breaks compilation
        // here rather than silently leaving a field uninitialized below.
        let StepState {
            base: _,
            flipped: _,
            allow_exile: _,
            lists_ready: _,
            invalid: _,
            root_turn: _,
            spec: _,
            enemies: _,
            friends: _,
            spawn_cells: _,
            stage: _,
            spell_phase: _,
            idx: _,
            claimed: _,
            post: _,
            pcb_ctx: _,
            pcb_pareto: _,
            combat_pareto: _,
            cs_state: _,
            pre_done: _,
            salt: _,
            opts: _,
            witness: _,
            ictx: _,
        } = self;
        // SAFETY: Every field of `StepState` is initialized below with infallible operations.
        unsafe {
            addr_of_mut!((*p).base).write(self.base.clone());
            addr_of_mut!((*p).flipped).write(self.flipped);
            addr_of_mut!((*p).allow_exile).write(self.allow_exile);
            addr_of_mut!((*p).lists_ready).write(self.lists_ready);
            addr_of_mut!((*p).invalid).write(self.invalid);
            addr_of_mut!((*p).root_turn).write(self.root_turn);
            addr_of_mut!((*p).spec).write(self.spec);
            self.enemies.copy_to_uninit(addr_of_mut!((*p).enemies));
            self.friends.copy_to_uninit(addr_of_mut!((*p).friends));
            self.spawn_cells
                .copy_to_uninit(addr_of_mut!((*p).spawn_cells));
            addr_of_mut!((*p).stage).write(self.stage);
            addr_of_mut!((*p).spell_phase).write(self.spell_phase);
            addr_of_mut!((*p).idx).write(self.idx);
            addr_of_mut!((*p).claimed).write(self.claimed);
            addr_of_mut!((*p).post).write(self.post.clone());
            addr_of_mut!((*p).pcb_ctx).write(self.pcb_ctx.clone());
            addr_of_mut!((*p).pcb_pareto).write(self.pcb_pareto.clone());
            addr_of_mut!((*p).combat_pareto).write(self.combat_pareto.clone());
            addr_of_mut!((*p).cs_state).write(self.cs_state.clone());
            addr_of_mut!((*p).pre_done).write(self.pre_done.clone());
            addr_of_mut!((*p).salt).write(self.salt);
            addr_of_mut!((*p).opts).write(None);
            addr_of_mut!((*p).witness).write(*witness);
            addr_of_mut!((*p).ictx).write(None);
        }
    }

    /// Construct [`Self::child_raw`] directly in a freshly allocated `Box<StepState>`.
    #[cfg(test)]
    #[inline]
    fn child_raw_box(&self, witness: &TurnSpec) -> Box<StepState> {
        let mut boxed = Box::<StepState>::new_uninit();
        // SAFETY: `write_child_raw` initializes every field before `assume_init`.
        unsafe {
            self.write_child_raw(boxed.as_mut_ptr(), witness);
            boxed.assume_init()
        }
    }

    /// Construct [`Self::child_raw`] directly in a thread-local [`PooledState`] slot.
    #[inline]
    fn child_raw_pooled(&self, witness: &TurnSpec) -> PooledState {
        let mut boxed = alloc_step_uninit();
        // SAFETY: `write_child_raw` initializes every field before `assume_init`.
        unsafe {
            self.write_child_raw(boxed.as_mut_ptr(), witness);
            PooledState(ManuallyDrop::new(boxed.assume_init()))
        }
    }

    /// The child's state before its decision: this state with `witness` and no options or context.
    #[inline(always)]
    fn child_raw(&self, witness: TurnSpec) -> StepState {
        StepState {
            base: self.base.clone(),
            flipped: self.flipped,
            allow_exile: self.allow_exile,
            lists_ready: self.lists_ready,
            invalid: self.invalid,
            root_turn: self.root_turn,
            spec: self.spec,
            enemies: self.enemies.clone(),
            friends: self.friends.clone(),
            spawn_cells: self.spawn_cells.clone(),
            stage: self.stage,
            spell_phase: self.spell_phase,
            idx: self.idx,
            claimed: self.claimed,
            post: self.post.clone(),
            pcb_ctx: self.pcb_ctx.clone(),
            pcb_pareto: self.pcb_pareto.clone(),
            combat_pareto: self.combat_pareto.clone(),
            cs_state: self.cs_state.clone(),
            pre_done: self.pre_done.clone(),
            salt: self.salt,
            opts: None,
            witness,
            ictx: None,
        }
    }

    /// The child's decision `v` (with `h` swapped into the current slot first) and settling.
    fn finish_child(&mut self, h: Option<u8>, v: u8) {
        self.finish_child_inner(h, v, false);
    }

    fn finish_child_inner(&mut self, h: Option<u8>, v: u8, lazy_next: bool) {
        if let Some(h) = h {
            let i = self.idx;
            let list = match self.stage {
                Stage::Fates => Some(&mut self.enemies),
                Stage::Moves | Stage::PickNecro => Some(&mut self.friends),
                Stage::Spawns => Some(&mut self.spawn_cells),
                Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => None,
            };
            if let Some(list) = list {
                if let Some(j) = list[i..].iter().position(|&x| x == h) {
                    list.swap(i, i + j);
                }
            }
        }
        self.apply_step(v);
        self.settle_inner(lazy_next);
    }

    /// Record decision `v` for the current variable (no witness bookkeeping).
    fn apply_step(&mut self, v: u8) {
        match self.stage {
            Stage::Fates => {
                let e = self.enemies[self.idx];
                self.spec.targets[e as usize] = v;
                self.idx += 1;
                // Killing the necromancer wins on the spot, whatever else is
                // declared: the option's witness realizes it, and the node is
                // terminal.
                if v != TARGET_STAY
                    && !is_pending(&self.witness)
                    && self
                        .base
                        .piece_at(e)
                        .is_some_and(|(sd, u)| self.base.stats_for(sd, u).necromancer)
                {
                    if let Some(post) = attack_part(&self.base, &self.witness) {
                        if post.winner != 0 {
                            let real = if self.flipped { post.rotated() } else { post };
                            let done = self.witness;
                            let root_turn = self.root_turn;
                            *self = StepState::begin_after(&real, self.salt, done);
                            self.root_turn = root_turn;
                        }
                    }
                }
            }
            Stage::Moves => {
                let c = self.friends[self.idx];
                self.spec.moves[c as usize] = v;
                if let Some(d) = move_dest_opt(c as usize, v) {
                    self.claimed |= bit(d as u8);
                }
                self.idx += 1;
            }
            Stage::Spawns => {
                let at = self.spawn_cells[self.idx];
                if v != 0 {
                    let post = self.post.as_mut().expect("spawn phase state");
                    let unit = Unit::from_index(v).expect("spawn code");
                    let slot = unit.reinforcement_slot().expect("buyable");
                    let next = Arc::make_mut(post);
                    let side = next.side as usize;
                    if next.reinforcements[side][slot] == 0 {
                        let cost = next.buyable_stats(unit).cost;
                        next.money[side] -= cost;
                        next.ply += 1;
                    } else {
                        next.reinforcements[side][slot] -= 1;
                    }
                    next.cells[at as usize] = encode_cell(next.side, unit);
                    next.pstate[at as usize] = EXHAUSTED;
                    next.clear_cell_spell_state(at);
                    next.ply += 1;
                    self.spec.spawns[at as usize] = v;
                }
                self.idx += 1;
            }
            Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => {}
            Stage::PickNecro => {
                self.spec.necro_pick = v;
                self.idx += 1;
            }
        }
    }

    // ── Spell Era (`Stage::PostCombatBoard`, `EndDurations`, `CardSettlement`) ───

    /// Unified `SpellEvalCtx` helper forwarding stored `CsState` combat post-bounce `Phi` deltas
    /// and combat Cat 2a / disp counts so every joint stage and `S1_WELL` uses identical `Repeat`
    /// headroom accounting (`R3a/b`).
    fn eval_spell_ctx(
        &self,
        board_for_durs: &MinionsState,
        spec: &SpellTurnSpec,
        include_settlement: bool,
        extra_phi_drop: u8,
    ) -> Option<SpellEvalCtx> {
        let (da_no, da_with, c_n_disps, c_c2a) =
            self.cs_state.as_deref().map_or((0, 0, 0, [0; 5]), |cs| {
                (
                    cs.combat_delta_after_no_well,
                    cs.combat_delta_after_with_well,
                    cs.combat_n_disps as usize,
                    cs.combat_cat2a_fixed,
                )
            });
        SpellEvalCtx::from_base_and_board_with_combat_delta(
            &self.base,
            board_for_durs,
            spec,
            include_settlement,
            extra_phi_drop,
            da_no,
            da_with,
            c_n_disps,
            c_c2a,
        )
    }

    /// Evaluate exact remaining hand, `PhiEval`, effective mana, and `inf_mana`
    /// for the current pre-spell `self.base` / `self.post` and `self.spec.spells`.
    #[cfg(test)]
    pub(crate) fn spell_eval_ctx(&self) -> Option<SpellEvalCtx> {
        let post = self.post.as_deref()?;
        self.eval_spell_ctx(
            post,
            &self.spec.spells,
            self.stage == Stage::CardSettlement,
            self.pcb_extra_phi_drop(),
        )
    }

    /// True if `Stage::CombatSpells` has at least one legal action besides `CS_DONE_CHOICE`.
    fn has_non_done_combat_spell_option(&self) -> bool {
        self.spell_options().len() > 1
    }

    /// True if `Stage::EndDurations` has at least one legal duration action besides `END_DUR_DONE`.
    fn has_non_done_end_duration_option(&self) -> bool {
        self.spell_options().len() > 1
    }

    /// Find the best ready friendly chipper on `post` to non-lethally chip undamaged enemy `target`
    /// (`#1618 M4.2`: prefers already-`MOVED` units in `C`, then minimum target-degree; checks
    /// `crit_stacks`-doubled damage `0 < eff_chip < eff_def - dmg`).
    fn find_best_keep_chipper(
        post: &MinionsState,
        target: u8,
        combat_units_alive: Bb,
        used_chippers: Bb,
    ) -> Option<(u8, Option<u8>)> {
        if post.piece_at(target).is_none_or(|(sd, _)| sd != 1) || post.is_force_backed(target) {
            return None;
        }
        let def_st = post.effective_stats_at(target);
        if def_st.necromancer {
            return None;
        }
        let cur_dmg = post.damage_on(target);
        let rem_hp = def_st.defense.saturating_sub(cur_dmg);
        if rem_hp <= 1 {
            return None;
        }
        let abs_cnt = post.unit_dur_at(target).absorb_count();
        if abs_cnt > 0 {
            // Absorb-protected undamaged target: delegate to `Minions::choose_doom_chips` if possible.
            let moves = Minions::choose_doom_chips(post, &[target])?;
            let first = *moves.first()?;
            return match first {
                MinionsMove::Attack { from, .. } if !has(used_chippers, from) => Some((from, None)),
                MinionsMove::AttackSplit { from, dmg, .. } if !has(used_chippers, from) => {
                    Some((from, Some(dmg)))
                }
                _ => None,
            };
        }
        let rem_crit = post
            .spells
            .as_deref()
            .map_or(0, |sp| sp.crit_stacks[target as usize]);
        let crit_mult = if rem_crit > 0 { 2u16 } else { 1u16 };
        let enemies = post.side_bb(1);

        let mut best: Option<((u8, u8, u16, u8), u8, Option<u8>)> = None;
        for f in cells(post.side_bb(0) & !used_chippers) {
            let Some((_, fu)) = post.piece_at(f) else {
                continue;
            };
            if !post.can_attack_piece(f, fu) {
                continue;
            }
            let fst = post.effective_stats_at(f);
            if dist(f, target) > u32::from(fst.range) || !post.taunt_allows(f, target) {
                continue;
            }
            let (deal, explicit_dmg) = match fst.attack {
                Attack::Damage(0) => continue,
                Attack::Damage(_) if fst.flurry => {
                    if crit_mult < rem_hp {
                        (crit_mult, Some(1u8))
                    } else {
                        continue;
                    }
                }
                Attack::Damage(d) => {
                    let eff = u16::from(d).saturating_mul(crit_mult);
                    if eff >= 1 && eff < rem_hp {
                        (eff, None)
                    } else {
                        continue;
                    }
                }
                Attack::Unsummon(_) => {
                    if def_st.persistent && crit_mult < rem_hp {
                        (crit_mult, None)
                    } else {
                        continue;
                    }
                }
            };
            // `#1618 M4.2` priority:
            // 0 = already-MOVED unit in `C` (loses no normal move & gains `Retreat` eligibility!)
            // 1 = other unit in `C`
            // 2 = already-MOVED unit outside `C`
            // 3 = unmoved non-combat unit
            let moved = (post.pstate[f as usize] & MOVED) != 0;
            let in_c = has(combat_units_alive, f);
            let tier = match (in_c, moved) {
                (true, true) => 0u8,
                (true, false) => 1u8,
                (false, true) => 2u8,
                (false, false) => 3u8,
            };
            // Target-degree: how many undamaged staying enemies `f` can chip (prefer min degree).
            let deg = (cells(enemies & attack_ring(f, fst.range))
                .filter(|&e| post.damage_on(e) == 0)
                .count())
            .min(255) as u8;
            let key = (tier, deg, deal, f);
            if best.is_none_or(|(bk, _, _)| key < bk) {
                best = Some((key, f, explicit_dmg));
            }
        }
        best.map(|(_, f, ed)| (f, ed))
    }

    /// Pick the minimum-`Phi` legal Cat 2a spell for a single non-lethal displacement of `enemy_cell`
    /// at distance `step_dist` (`1` or `2`), respecting `Trap` non-lethality (`#1618 M5`).
    fn cheapest_cat2a_for_disp(
        post: &MinionsState,
        ctx: &SpellEvalCtx,
        enemy_cell: u8,
        step_dist: u32,
        extra_phi_drop: u8,
    ) -> Option<SpellId> {
        let active = post
            .spells
            .as_deref()
            .map_or(0, |sp| sp.cold.active_mask);
        let est = post.effective_stats_at(enemy_cell);
        let ward = est.ward;
        let cur_dmg = post.damage_on(enemy_cell);
        let trap_non_lethal = cur_dmg.saturating_add(1) < est.defense;
        let order: &[SpellId] = if step_dist == 2 {
            &[SpellId::DoubleStumble]
        } else {
            &[
                SpellId::ForceBack,
                SpellId::Stumble,
                SpellId::WildCard,
                SpellId::Trap,
                SpellId::DoubleStumble,
            ]
        };
        for &sid in order {
            if (active & sid.bit()) == 0 || ctx.rem_hand[sid.index()] == 0 {
                continue;
            }
            if sid == SpellId::Trap && !trap_non_lethal {
                continue;
            }
            let add_c = i32::from(sid.mana_cost()) + i32::from(ward);
            let mut next_phi = PhiEval::compute_with_repeat(
                ctx.base_m0,
                ctx.h0,
                ctx.base_inf_mana,
                ctx.rem_hand[SpellId::ManaWell.index()],
                ctx.count_s + 1,
                ctx.cantrips_k + i32::from(sid.is_cantrip()),
                ctx.total_cost_c + add_c,
                ctx.has_repeat,
                ctx.mw_bounced,
                ctx.delta_after_no_well,
                ctx.delta_after_with_well,
            );
            if extra_phi_drop > 0 {
                next_phi.phi_no -= i32::from(extra_phi_drop);
                next_phi.phi_well -= i32::from(extra_phi_drop);
            }
            if next_phi.is_legal(ctx.count_s + 1) {
                return Some(sid);
            }
        }
        None
    }

    /// Return the current `S0_ALT_CARD` committed card vector across all disambiguatable spell IDs:
    /// Cat 1 (`0..8`), Cat 2a (`8..=12`), Terrain (`15..=19`), Cat 3 (`20..27`), and `Repeat` (`45`).
    pub(crate) fn committed_alt_counts(&self) -> [u8; NUM_SPELLS] {
        let mut v = [0u8; NUM_SPELLS];
        for i in 0..8 {
            v[i] = self.spec.spells.combat_cards[i];
        }
        for i in 0..5 {
            v[8 + i] = self.spec.spells.cat2a_cards[i];
        }
        if self.stage == Stage::CardSettlement && self.spell_phase == SPELL_PHASE_S0_ALT_CARD {
            if let Some(cs) = self.cs_state.as_deref() {
                for k in 0..5 {
                    v[15 + k] = cs.terr_alt_committed[k];
                }
            }
        } else {
            for &op in self
                .spec
                .spells
                .cs_terrain_ops_slice()
                .iter()
                .chain(self.spec.spells.end_terrain_ops_slice().iter())
            {
                match op.op {
                    TERRAIN_OP_SPELL => {
                        if let Some(k) = op.terrain_kind() {
                            let sid = SpellId::from_terrain_kind(k).index();
                            v[sid] = v[sid].saturating_add(1);
                        }
                    }
                    TERRAIN_OP_TERRAFORM => {
                        let sid = SpellId::Terraform.index();
                        v[sid] = v[sid].saturating_add(1);
                    }
                    _ => {}
                }
            }
        }
        for i in 0..NUM_CAT3 {
            v[20 + i] = self.spec.spells.pcb_cards[i];
        }
        v[SpellId::Repeat.index()] = self.spec.spells.repeat_spent;
        v
    }

    /// Enumerate all valid joint `S0_ALT_CARD` candidate assignments (`SpellTurnSpec` + optional
    /// `PcbRealization` index) compatible with `self.spec.spells` (currently committed S0 choices),
    /// `self.pcb_pareto`, `self.combat_pareto`, `self.cs_state`, hand limits, `Retreat`
    /// `attacked_mask` (`#1617 M6.3`), multi-`Trap` lethality (`#1618 M5`), `MatchingSpell` vs
    /// `Terraform` (`#1621 M6`), and `Repeat -> ManaWell` (`#1617 M7`).
    fn enumerate_s0_alt_candidates(
        &self,
    ) -> Vec<(
        SpellTurnSpec,
        Option<PcbRealization>,
        [u8; NUM_SPELLS],
        (i32, i32, [u8; 5]),
    )> {
        let Some(post) = self.post.as_deref() else {
            return Vec::new();
        };
        let Some(base_sp) = self.base.spells.as_deref() else {
            return Vec::new();
        };
        let active = base_sp.cold.active_mask;
        let base_hand = base_sp.cold.hands[0];

        // 1. Combat plan choices (carrying per-plan W5/W6 extracted extras, `B8d`, `B10c`).
        let combat_plans: Vec<Option<(CombatSpellPlan, CombatPlanExtra)>> =
            match self.combat_pareto.as_deref() {
                Some(cp) if !cp.plans.is_empty() => cp
                    .plans
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let ex = cp.extras.get(i).cloned().unwrap_or_default();
                        Some((p.clone(), ex))
                    })
                    .collect(),
                _ => vec![None],
            };

        // 2. PCB realization choices (+ post-combat origin `ret_bb` on `s_cs` even for `|M_pcb| == 1`, `B10a/b`).
        let unique_pcb_ret_bb = self
            .cs_state
            .as_deref()
            .map_or(0, |cs| cs.pcb_retreated_orig_bb);
        let used_chippers = self
            .cs_state
            .as_deref()
            .map_or(0, |cs| cs.used_chippers);
        let pcb_choices: Vec<(Option<PcbRealization>, Bb)> = match self.pcb_pareto.as_deref() {
            Some(pp) if !pp.realizations.is_empty() => {
                let ctx_opt = self.pcb_ctx.as_deref();
                let necro_mv = self.pcb_necro_move();
                pp.realizations
                    .iter()
                    .map(|r| {
                        let mut ret_bb: Bb = 0;
                        if r.counts[CAT3_RETREAT] > 0 {
                            if let Some(ctx) = ctx_opt {
                                if let Ok(mvs) = pcb_realize_to_moves(
                                    &pp.s_cs,
                                    ctx,
                                    necro_mv,
                                    &self.spec.spawns,
                                    r,
                                ) {
                                    ret_bb = retreated_orig_bb_for_moves(&mvs);
                                }
                            }
                        }
                        (Some(r.clone()), ret_bb)
                    })
                    .collect()
            }
            _ => vec![(None, unique_pcb_ret_bb)],
        };

        // 3. Wave-3 `MatchingSpell` vs friendly `Terraform` toggle masks (`#1621 M6`).
        let (cs_tf_mask, end_tf_mask) = self
            .cs_state
            .as_deref()
            .map_or((0u8, 0u8), |cs| (cs.cs_tf_alt_mask, cs.end_tf_alt_mask));
        let mut tf_positions: Vec<(bool, usize)> = Vec::new();
        for i in 0..(self.spec.spells.n_cs_terrain as usize).min(MAX_CS_TERRAIN_OPS) {
            if (cs_tf_mask & (1u8 << i)) != 0 {
                tf_positions.push((true, i));
            }
        }
        for i in 0..(self.spec.spells.n_end_terrain as usize).min(MAX_END_TERRAIN_OPS) {
            if (end_tf_mask & (1u8 << i)) != 0 {
                tf_positions.push((false, i));
            }
        }
        let n_tf_combos = 1usize << tf_positions.len().min(4);

        // 4. Wave-6 post-combat `CS_DISP` Cat 2a card assignments (keeping combat-emitted
        //    Cat 2a / 0-disp `Trap` / `WildCard(0xFE/0xFD)` spends intact, `B8c`, `#1618 M5`).
        let disps = self.spec.spells.disps_slice();
        let combat_n_disps = self
            .cs_state
            .as_deref()
            .map_or(0usize, |cs| (cs.combat_n_disps as usize).min(disps.len()));
        let post_disps = &disps[combat_n_disps..];
        let fixed_combat_c2a = self
            .cs_state
            .as_deref()
            .map_or([0u8; 5], |cs| cs.combat_cat2a_fixed);
        let post_cat2a_options: Vec<[u8; 5]> = if post_disps.is_empty() {
            vec![[0; 5]]
        } else {
            // Compute per-enemy Trap capacity: `traps_assigned_to(e) < eff_def - dmg_after_chip(e)` (`#1618 M5`).
            let mut n_d2 = 0u8;
            let mut n_d1 = 0u8;
            let mut max_traps_total = 0u8;
            let mut disp_cnt_by_orig = [0u8; NUM_CELLS];
            let mut trap_cap_by_orig = [0u8; NUM_CELLS];
            let cs_ref = self.cs_state.as_deref();
            for (pdi, &d) in post_disps.iter().enumerate() {
                let di = combat_n_disps + pdi;
                if dist(d.src, d.dst) >= 2 {
                    n_d2 += 1;
                } else {
                    n_d1 += 1;
                }
                let mut h_final = d.dst;
                for nxt in &disps[(di + 1)..] {
                    if nxt.src == h_final {
                        h_final = nxt.dst;
                    }
                }
                let orig = cs_ref
                    .and_then(|cs| {
                        let o = cs.orig_of[h_final as usize];
                        (o != NO_CELL).then_some(o)
                    })
                    .unwrap_or(d.src);
                disp_cnt_by_orig[orig as usize] = disp_cnt_by_orig[orig as usize].saturating_add(1);
                if (h_final as usize) < NUM_CELLS && post.piece_at(h_final).is_some() {
                    let eff_def = post.effective_stats_at(h_final).defense;
                    let dmg_ac = cs_ref.map_or(post.damage_on(h_final), |cs| {
                        cs.dmg_after_chip[orig as usize]
                    });
                    let cap = eff_def.saturating_sub(dmg_ac).saturating_sub(1).min(255) as u8;
                    trap_cap_by_orig[orig as usize] = cap;
                }
            }
            for o in 0..NUM_CELLS {
                if disp_cnt_by_orig[o] > 0 {
                    max_traps_total =
                        max_traps_total.saturating_add(disp_cnt_by_orig[o].min(trap_cap_by_orig[o]));
                }
            }
            let h_c2 = [
                if (active & SpellId::Stumble.bit()) != 0 { base_hand[8] } else { 0 },
                if (active & SpellId::DoubleStumble.bit()) != 0 { base_hand[9] } else { 0 },
                if (active & SpellId::ForceBack.bit()) != 0 { base_hand[10] } else { 0 },
                if (active & SpellId::WildCard.bit()) != 0 { base_hand[11] } else { 0 },
                if (active & SpellId::Trap.bit()) != 0 {
                    base_hand[12].min(max_traps_total)
                } else {
                    0
                },
            ];
            let mut opts: Vec<[u8; 5]> = Vec::new();
            let total_d = n_d1 + n_d2;
            for c_ds in n_d2..=h_c2[1].min(total_d) {
                let rem1 = total_d - c_ds;
                for c_fb in 0..=h_c2[2].min(rem1) {
                    let rem2 = rem1 - c_fb;
                    for c_st in 0..=h_c2[0].min(rem2) {
                        let rem3 = rem2 - c_st;
                        for c_wc in 0..=h_c2[3].min(rem3) {
                            let c_tr = rem3 - c_wc;
                            if c_tr <= h_c2[4] {
                                opts.push([c_st, c_ds, c_fb, c_wc, c_tr]);
                            }
                        }
                    }
                }
            }
            opts
        };

        let can_repeat_mw = !self.base.side_has_inf_mana(0)
            && (active & SpellId::Repeat.bit()) != 0
            && (active & SpellId::ManaWell.bit()) != 0
            && base_hand[SpellId::ManaWell.index()] > 0;
        let committed_alt = self.committed_alt_counts();
        let mw_code = (SpellId::ManaWell as u8) + 1;

        let mut out: Vec<(
            SpellTurnSpec,
            Option<PcbRealization>,
            [u8; NUM_SPELLS],
            (i32, i32, [u8; 5]),
        )> = Vec::new();
        let (cs_repeat_fixed, cs_delta_no, cs_delta_with) = self
            .cs_state
            .as_deref()
            .map_or((0u8, 0i32, 0i32), |cs| {
                (
                    cs.combat_repeat_fixed,
                    cs.combat_delta_after_no_well,
                    cs.combat_delta_after_with_well,
                )
            });
        for cp_opt in &combat_plans {
            for (pcb_opt, ret_bb) in &pcb_choices {
                if let Some((cp, _)) = cp_opt {
                    // `#1617 M6.3`, `B10a/b`: enforce `retreated_orig_bb & !(p.attacked_mask | used_chippers) == 0`!
                    if (*ret_bb & !(cp.attacked_mask | used_chippers)) != 0 {
                        continue;
                    }
                }
                for tf_mask in 0..n_tf_combos {
                    for &post_c2a in &post_cat2a_options {
                        for &try_mw_bounce in if can_repeat_mw { &[false, true][..] } else { &[false][..] } {
                            let mut cand = self.spec.spells;
                            let (combat_delta_no, combat_delta_with, base_c2a) =
                                if let Some((cp, ex)) = cp_opt {
                                    cand.combat_cards = cp.combat_cards;
                                    cand.repeat_spent = cp.repeat_spent;
                                    cand.repeat_bounced_plus1 =
                                        canonicalize_repeat_bounced(cp.repeat_bounced_plus1);
                                    cand.combat_ward_mana = ex.combat_ward_mana;
                                    cand.combat_dooms = ex.combat_dooms;
                                    cand.combat_doom_ward_mana = ex.combat_doom_ward_mana;
                                    let mut bc = [0u8; 5];
                                    for i in 0..5 {
                                        bc[i] = ex.combat_cat2a_nondisp[i]
                                            .saturating_add(ex.combat_cat2a_disp[i]);
                                    }
                                    (ex.delta_after_no_well, ex.delta_after_with_well, bc)
                                } else {
                                    // `R2`: Preserve non-Pareto combat spends (e.g. `disp_tier3_search`)
                                    // on `cand`, resetting ONLY `repeat_spent` to pre-S0 `cs_repeat_fixed`
                                    // so `Repeat -> ManaWell` S0 increments don't double-count!
                                    cand.repeat_spent = cs_repeat_fixed;
                                    (cs_delta_no, cs_delta_with, fixed_combat_c2a)
                                };
                            if let Some(r) = pcb_opt {
                                cand.pcb_cards = r.counts;
                                cand.set_pcb_money_spent(r.gold_spent);
                                cand.set_pcb_exiled_mask(r.exiled_mask);
                            }
                            for i in 0..5 {
                                cand.cat2a_cards[i] = base_c2a[i].saturating_add(post_c2a[i]);
                            }
                            // Apply `MatchingSpell` vs friendly `Terraform` toggles (`#1621 M6`).
                            for (bit_idx, &(is_cs, op_idx)) in tf_positions.iter().enumerate() {
                                if bit_idx >= 4 {
                                    break;
                                }
                                let use_tf = ((tf_mask >> bit_idx) & 1) != 0;
                                let op_ref = if is_cs {
                                    &mut cand.cs_terrain_ops[op_idx]
                                } else {
                                    &mut cand.end_terrain_ops[op_idx]
                                };
                                if use_tf {
                                    op_ref.op = TERRAIN_OP_TERRAFORM;
                                } else {
                                    op_ref.op = TERRAIN_OP_SPELL;
                                }
                            }
                            if try_mw_bounce {
                                if cand.repeat_spent >= 2 {
                                    continue;
                                }
                                if cand.repeat_bounced_plus1[1] != 0 {
                                    continue;
                                }
                                cand.repeat_spent = cand.repeat_spent.saturating_add(1);
                                cand.repeat_bounced_plus1 = canonicalize_repeat_bounced([
                                    cand.repeat_bounced_plus1[0],
                                    mw_code,
                                ]);
                            }
                            // Check exact hand sufficiency across all 46 spells.
                            let mut spent = [0u8; NUM_SPELLS];
                            let mut alt_vec = [0u8; NUM_SPELLS];
                            for i in 0..8 {
                                spent[i] = spent[i].saturating_add(cand.combat_cards[i]);
                                alt_vec[i] = cand.combat_cards[i];
                            }
                            for i in 0..5 {
                                spent[8 + i] = spent[8 + i].saturating_add(cand.cat2a_cards[i]);
                                alt_vec[8 + i] = cand.cat2a_cards[i];
                            }
                            spent[SpellId::ImpendingDoom.index()] = spent
                                [SpellId::ImpendingDoom.index()]
                            .saturating_add(cand.combat_dooms);
                            for &op in cand
                                .cs_terrain_ops_slice()
                                .iter()
                                .chain(cand.end_terrain_ops_slice().iter())
                            {
                                match op.op {
                                    TERRAIN_OP_NORMALIZE => {
                                        let sid = SpellId::Normalize.index();
                                        spent[sid] = spent[sid].saturating_add(1);
                                    }
                                    TERRAIN_OP_SPELL => {
                                        if let Some(k) = op.terrain_kind() {
                                            let sid = SpellId::from_terrain_kind(k).index();
                                            spent[sid] = spent[sid].saturating_add(1);
                                            alt_vec[sid] = alt_vec[sid].saturating_add(1);
                                        }
                                    }
                                    TERRAIN_OP_TERRAFORM => {
                                        let sid = SpellId::Terraform.index();
                                        spent[sid] = spent[sid].saturating_add(1);
                                        alt_vec[sid] = alt_vec[sid].saturating_add(1);
                                    }
                                    _ => {}
                                }
                            }
                            for i in 0..NUM_CAT3 {
                                spent[20 + i] = spent[20 + i].saturating_add(cand.pcb_cards[i]);
                                alt_vec[20 + i] = cand.pcb_cards[i];
                            }
                            for dc in cand.durs_slice() {
                                if let Some(s_id) = dc.spell_id() {
                                    spent[s_id.index()] = spent[s_id.index()].saturating_add(1);
                                }
                            }
                            spent[SpellId::Repeat.index()] =
                                spent[SpellId::Repeat.index()].saturating_add(cand.repeat_spent);
                            alt_vec[SpellId::Repeat.index()] = cand.repeat_spent;

                            if (0..NUM_SPELLS).any(|s| spent[s] > base_hand[s]) {
                                continue;
                            }
                            // Only offer `Repeat -> ManaWell` when `ManaWell` is actually useful
                            // (saves debt or is required for legality) so we never spam S0 on 0-cost turns!
                            let Some(ev) = SpellEvalCtx::from_base_and_board_with_combat_delta(
                                &self.base,
                                post,
                                &cand,
                                false,
                                0,
                                combat_delta_no,
                                combat_delta_with,
                                combat_n_disps,
                                base_c2a,
                            ) else {
                                continue;
                            };
                            if try_mw_bounce {
                                if !ev.phi.with_well_ok(ev.count_s) {
                                    continue;
                                }
                                // Check whether `ManaWell` is actually needed or saves mana debt
                                // on the un-bounced version:
                                let mut no_b = cand;
                                no_b.repeat_spent = no_b.repeat_spent.saturating_sub(1);
                                for slot in &mut no_b.repeat_bounced_plus1 {
                                    if *slot == mw_code {
                                        *slot = 0;
                                        break;
                                    }
                                }
                                no_b.repeat_bounced_plus1 =
                                    canonicalize_repeat_bounced(no_b.repeat_bounced_plus1);
                                let useful_mw = SpellEvalCtx::from_base_and_board_with_combat_delta(
                                    &self.base,
                                    post,
                                    &no_b,
                                    false,
                                    0,
                                    combat_delta_no,
                                    combat_delta_with,
                                    combat_n_disps,
                                    base_c2a,
                                )
                                .is_some_and(|e0| e0.phi.mana_no_well < 0 || !e0.phi.no_well_ok(e0.count_s));
                                if !useful_mw {
                                    continue;
                                }
                            } else if !ev.phi.is_legal(ev.count_s) {
                                continue;
                            }
                            // Check monotonicity against already-committed S0 counts.
                            let mono_ok = (0..NUM_SPELLS).all(|s| alt_vec[s] >= committed_alt[s]);
                            if !mono_ok {
                                continue;
                            }
                            let delta_meta = (combat_delta_no, combat_delta_with, base_c2a);
                            // Deduplicate identical `alt_vec`, preferring lower gold / lower mana cost.
                            if let Some(pos) = out.iter().position(|(_, _, av, _)| *av == alt_vec) {
                                let cur_gold = out[pos].0.pcb_money_spent();
                                let new_gold = cand.pcb_money_spent();
                                if new_gold < cur_gold
                                    || (new_gold == cur_gold
                                        && cand.combat_ward_mana < out[pos].0.combat_ward_mana)
                                {
                                    out[pos] = (cand, pcb_opt.clone(), alt_vec, delta_meta);
                                }
                            } else {
                                out.push((cand, pcb_opt.clone(), alt_vec, delta_meta));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Finalize a selected unique `S0_ALT_CARD` assignment into `self.spec.spells` and `self.post`.
    fn finalize_s0_alt_candidate(
        &mut self,
        chosen_sp: SpellTurnSpec,
        pcb_opt: Option<&PcbRealization>,
        delta_meta: (i32, i32, [u8; 5]),
    ) -> bool {
        if let Some(r) = pcb_opt {
            if !self.finalize_pcb_realization(r) {
                return false;
            }
        } else {
            self.pcb_pareto = None;
        }
        self.spec.spells = chosen_sp;
        self.combat_pareto = None;
        if let Some(cs_arc) = self.cs_state.as_mut() {
            let cs = Arc::make_mut(cs_arc);
            cs.cs_tf_alt_mask = 0;
            cs.end_tf_alt_mask = 0;
            cs.combat_delta_after_no_well = delta_meta.0;
            cs.combat_delta_after_with_well = delta_meta.1;
            cs.combat_cat2a_fixed = delta_meta.2;
        }
        true
    }

    /// Transition from `Stage::EndDurations` into `Stage::CardSettlement` (`S0_ALT_CARD` or `S1_WELL`).
    fn enter_card_settlement(&mut self) {
        self.stage = Stage::CardSettlement;
        self.idx = 0;
        if self.has_any_s0_alt() {
            let combat_n_disps = self
                .cs_state
                .as_deref()
                .map_or(0usize, |cs| cs.combat_n_disps as usize);
            if self.spec.spells.disps_slice().len() > combat_n_disps {
                // Reset ONLY the optimistic post-combat `CS_DISP` reservation while preserving
                // combat-spent `Trap` / `WildCard(0xFE/0xFD)` / combat-disp counts (`B8c`, `#1618 M5`)!
                let base_c2a = self
                    .cs_state
                    .as_deref()
                    .map_or([0; 5], |cs| cs.combat_cat2a_fixed);
                self.spec.spells.cat2a_cards = base_c2a;
            }
            self.spell_phase = SPELL_PHASE_S0_ALT_CARD;
        } else {
            self.spell_phase = SPELL_PHASE_S1_WELL;
        }
    }

    /// Filter `self.pcb_pareto` realizations to those compatible with `self.spec.spells.pcb_cards`
    /// and the committed `Stage::EndDurations` multiset `S_dur` (`#1575 §2.4`).
    #[allow(dead_code)]
    fn filtered_pcb_realizations(&self) -> Vec<PcbRealization> {
        let Some(pareto) = self.pcb_pareto.as_deref() else {
            return Vec::new();
        };
        let Some(post) = self.post.as_deref() else {
            return Vec::new();
        };
        let committed = self.spec.spells.pcb_cards;
        let has_durs = self.spec.spells.n_durs > 0;
        let mut out = Vec::with_capacity(pareto.realizations.len());
        for r in &pareto.realizations {
            if (0..NUM_CAT3).any(|i| r.counts[i] < committed[i]) {
                continue;
            }
            if has_durs {
                let mut test_sp = self.spec.spells;
                test_sp.pcb_cards = r.counts;
                let ok = self
                    .eval_spell_ctx(post, &test_sp, false, 0)
                    .is_some_and(|c| c.phi.is_legal(c.count_s));
                if !ok {
                    continue;
                }
            }
            out.push(r.clone());
        }
        out
    }

    /// Materialize a selected unique `PcbRealization` `r*` into `self.spec.spells` and `self.post`
    /// (`M6`), clearing `self.pcb_pareto`.
    fn finalize_pcb_realization(&mut self, r: &PcbRealization) -> bool {
        let Some(ctx) = self.pcb_ctx.as_deref() else {
            return false;
        };
        let Some(pareto) = self.pcb_pareto.as_deref() else {
            return false;
        };
        let necro_move = self.pcb_necro_move();
        let Ok(moves) = pcb_realize_to_moves(&pareto.s_cs, ctx, necro_move, &self.spec.spawns, r)
        else {
            return false;
        };
        let mut s_post = pareto.s_cs.clone();
        for mv in &moves {
            if !Minions::is_legal(&s_post, mv) {
                return false;
            }
            s_post = Minions::apply(&s_post, mv);
        }
        self.spec.spells.pcb_cards = r.counts;
        self.spec.spells.set_pcb_money_spent(r.gold_spent);
        self.spec.spells.set_pcb_exiled_mask(r.exiled_mask);
        self.post = Some(Arc::new(s_post));
        self.pcb_pareto = None;
        true
    }

    /// Apply one `(choice, cell)` decision inside `Stage::PostCombatBoard` without settling.
    fn apply_pcb_choice_inner(&mut self, choice: u8, cell: u8) {
        if choice == PCB_DONE_CHOICE {
            let Some(ctx) = self.pcb_ctx.as_deref() else {
                self.invalid = true;
                return;
            };
            let Some(s_cs_arc) = self.post.as_ref() else {
                self.invalid = true;
                return;
            };
            let necro_move = self.pcb_necro_move();
            let m_pcb = pcb_enumerate_pareto(s_cs_arc, ctx, necro_move, &self.spec.spawns);
            if m_pcb.is_empty() {
                self.invalid = true;
                return;
            }
            let mut forced = m_pcb[0].counts;
            let mut min_phi_drop = m_pcb[0].phi_drop;
            let mut min_gold = m_pcb[0].gold_spent;
            for r in &m_pcb[1..] {
                for i in 0..NUM_CAT3 {
                    forced[i] = forced[i].min(r.counts[i]);
                }
                min_phi_drop = min_phi_drop.min(r.phi_drop);
                min_gold = min_gold.min(r.gold_spent);
            }
            let forced_phi_drop = forced[CAT3_REPO]
                + forced[CAT3_PORTAL]
                + forced[CAT3_SPAWN]
                + forced[CAT3_FAR]
                + forced[CAT3_RAISE];
            let extra_phi_drop = min_phi_drop.saturating_sub(forced_phi_drop);

            let Ok(moves) =
                pcb_realize_to_moves(s_cs_arc, ctx, necro_move, &self.spec.spawns, &m_pcb[0])
            else {
                self.invalid = true;
                return;
            };
            let mut s_post = (**s_cs_arc).clone();
            for mv in &moves {
                if !Minions::is_legal(&s_post, mv) {
                    self.invalid = true;
                    return;
                }
                s_post = Minions::apply(&s_post, mv);
            }
            if m_pcb.len() == 1 {
                let r = &m_pcb[0];
                let ret_orig_bb = if r.counts[CAT3_RETREAT] > 0 {
                    retreated_orig_bb_for_moves(&moves)
                } else {
                    0
                };
                if ret_orig_bb != 0 {
                    let cs_arc = self.cs_state.get_or_insert_with(|| {
                        Arc::new(CsState::from_post_combat(s_cs_arc, 0))
                    });
                    Arc::make_mut(cs_arc).pcb_retreated_orig_bb = ret_orig_bb;
                }
                self.spec.spells.pcb_cards = r.counts;
                self.spec.spells.set_pcb_money_spent(r.gold_spent);
                self.spec.spells.set_pcb_exiled_mask(r.exiled_mask);
                self.post = Some(Arc::new(s_post));
                self.pcb_pareto = None;
            } else {
                let s_cs_owned = (**s_cs_arc).clone();
                self.spec.spells.pcb_cards = forced;
                self.spec.spells.set_pcb_money_spent(min_gold);
                self.spec.spells.set_pcb_exiled_mask(m_pcb[0].exiled_mask);
                self.post = Some(Arc::new(s_post));
                self.pcb_pareto = Some(Arc::new(PcbParetoState {
                    s_cs: s_cs_owned,
                    realizations: m_pcb,
                    extra_phi_drop,
                }));
            }
            self.stage = Stage::EndDurations;
            self.spell_phase = SPELL_PHASE_NONE;
            self.idx = 0;
        } else if (1..NUM_UNITS as u8).contains(&choice) {
            if (cell as usize) < NUM_CELLS {
                self.spec.spawns[cell as usize] = choice;
            }
        } else if choice >= PCB_NECRO_BASE_CHOICE
            && ((choice - PCB_NECRO_BASE_CHOICE) as usize) < N_OFFSETS
        {
            if let Some(ctx) = self.pcb_ctx.as_deref() {
                if ctx.necro_orig != NO_CELL {
                    self.spec.moves[ctx.necro_orig as usize] = choice - PCB_NECRO_BASE_CHOICE;
                }
            }
        }
    }

    /// Legal `(choice, cell)` options for `Stage::PostCombatBoard`, `Stage::EndDurations`, or
    /// `Stage::CardSettlement`, sorted by `(choice, cell)` (single joint decision with `var = 0`).
    pub fn spell_options(&self) -> Vec<(u8, u8)> {
        let Some(post) = self.post.as_deref() else {
            return Vec::new();
        };
        if self.stage == Stage::PostCombatBoard {
            let Some(ctx) = self.pcb_ctx.as_deref() else {
                return Vec::new();
            };
            let necro_move = self.pcb_necro_move();
            let mut out = Vec::new();
            if pcb_feasible_complete_checked(post, ctx, necro_move, &self.spec.spawns) {
                out.push((PCB_DONE_CHOICE, 0));
            }

            // Hoist board invariants once per `PostCombatBoard` node.
            let mut s_mask: Bb = 0;
            let mut s_cnt = [0u8; NUM_UNITS];
            let mut only_forced_spawns = true;
            for c in 0..NUM_CELLS {
                let code = self.spec.spawns[c];
                if code != 0 {
                    s_mask |= bit(c as u8);
                    if (code as usize) < NUM_UNITS {
                        s_cnt[code as usize] = s_cnt[code as usize].saturating_add(1);
                    }
                    if ctx.forced_spawns[c] != code {
                        only_forced_spawns = false;
                    }
                }
            }
            let mut non_necro_pos_bb: Bb = 0;
            let mut w_cnt = [0u8; NUM_UNITS];
            let mut has_blink_t = [false; NUM_UNITS];
            for u in &ctx.units {
                if !u.is_necro {
                    non_necro_pos_bb |= bit(u.pos);
                    let ti = u.utype.index();
                    w_cnt[ti] = w_cnt[ti].saturating_add(1);
                    if u.has_blink && !u.exhausted {
                        has_blink_t[ti] = true;
                    }
                }
            }

            if let Some(ni) = ctx.necro_idx {
                if necro_move == NO_MOVE {
                    let reach = ctx.units[ni].reach_0;
                    let n_orig = ctx.necro_orig;
                    for k in 0..N_OFFSETS as u8 {
                        let dst = MOVE_DEST[n_orig as usize][k as usize];
                        if dst == NO_CELL
                            || !has(reach, dst)
                            || self.spec.spawns[dst as usize] != 0
                        {
                            continue;
                        }
                        // O(1) sound fast-accept: when only forced-stay spawns are committed and
                        // `dst` is Necro's own cell or empty, Necro walks cleanly with 0 spells.
                        if (only_forced_spawns
                            && (dst == ctx.necro_pos || !has(non_necro_pos_bb, dst)))
                            || pcb_feasible(ctx, k, &self.spec.spawns, false)
                        {
                            out.push((PCB_NECRO_BASE_CHOICE + k, n_orig));
                        }
                    }
                }
            }

            let necro_final: Option<u8> = if ctx.necro_pos == NO_CELL {
                None
            } else if ctx.necro_orig != NO_CELL
                && necro_move != NO_MOVE
                && (necro_move as usize) < N_OFFSETS
            {
                let ndst = MOVE_DEST[ctx.necro_orig as usize][necro_move as usize];
                if ndst != NO_CELL {
                    Some(ndst)
                } else {
                    None
                }
            } else if ctx.necro_in_combat {
                Some(ctx.necro_pos)
            } else {
                None
            };

            let mut occupied: Bb = ctx.e_keep | s_mask;
            if let Some(nf) = necro_final {
                occupied |= bit(nf);
            }

            let uncommitted_necro_avail: Option<Bb> =
                if necro_final.is_none() && ctx.necro_pos != NO_CELL {
                    ctx.necro_idx.map(|ni| ctx.units[ni].reach_0 & !s_mask)
                } else {
                    None
                };
            if uncommitted_necro_avail == Some(0) {
                out.sort_unstable();
                return out;
            }

            let has_portal = ctx.budget.c_portal > 0 && ctx.budget.phi_budget > 0;
            let repo_cap = if ctx.budget.phi_budget > 0 {
                ctx.budget.c_repo.min(ctx.budget.phi_budget)
            } else {
                0
            };
            let eff_spawn = ctx.budget.c_spawn > 0 && ctx.budget.phi_budget > 0;
            let eff_lesser = ctx.budget.c_lesser > 0;
            let eff_far = ctx.budget.c_far > 0 && ctx.budget.phi_budget > 0;
            let eff_raise = ctx.budget.c_raise > 0 && ctx.budget.phi_budget > 0;
            let raise_cap = if eff_raise {
                ctx.budget.c_raise.min(ctx.budget.phi_budget)
            } else {
                0
            };

            // Compute baseline mandatory gold across all types for O(1) incremental gold fast-reject.
            let mut min_gold_base = 0u16;
            for t in 1..NUM_UNITS {
                let need = s_cnt[t].saturating_sub(w_cnt[t]);
                if need > 0 {
                    let slot = t - 1;
                    let free_cap = ctx.reinf_0[slot].saturating_add(if t == Unit::ZOMBIE.index() {
                        raise_cap
                    } else {
                        0
                    });
                    let rem = need.saturating_sub(free_cap);
                    if rem > 0 {
                        min_gold_base =
                            min_gold_base.saturating_add(u16::from(rem) * ctx.unit_cost[slot]);
                    }
                }
            }

            // Compute exact 0-portal spawn reach bitboards (respecting committed `necro_final` and
            // actual spawn-grant spell availability) + per-type existing unit reach in one pass.
            let mut exist_cand_bb = [0 as Bb; NUM_UNITS];
            let mut d1_norm: Bb = 0;
            let mut d2_norm: Bb = 0;
            let mut d1_raise: Bb = 0;
            let mut d2_raise: Bb = 0;
            for u in &ctx.units {
                if !u.is_necro {
                    let ti = u.utype.index();
                    if has_portal {
                        exist_cand_bb[ti] |= u.enter_bb | bit(u.pos);
                    } else {
                        let mut r = u.reach_0;
                        let max_sh = repo_cap + if u.attacked { ctx.budget.c_retreat } else { 0 };
                        for _ in 0..max_sh {
                            r |= dilate(r) & u.enter_bb;
                        }
                        exist_cand_bb[ti] |= r | bit(u.pos);
                    }
                }
                if ctx.allow_spawn && !u.exhausted {
                    let anchor_r = if u.is_necro {
                        if let Some(nf) = necro_final {
                            bit(nf)
                        } else {
                            u.reach_0 & !s_mask
                        }
                    } else {
                        u.reach_0
                    };
                    if u.native_spawn
                        || (!u.is_necro && eff_spawn)
                        || (!u.is_necro && u.banner_ok && eff_lesser)
                        || (u.banner_ok && eff_far)
                    {
                        d1_norm |= anchor_r;
                    }
                    if u.banner_ok && eff_far {
                        d2_norm |= anchor_r;
                    }
                    if !u.is_necro && eff_raise {
                        d1_raise |= anchor_r;
                        if u.banner_ok && eff_far && ctx.budget.phi_budget >= 2 {
                            d2_raise |= anchor_r;
                        }
                    }
                }
            }
            let non_enemy_blk = FULL & !(ctx.e_keep | ctx.blockades);
            let sp_d2_norm = if d2_norm != 0 {
                let s1 = dilate(d2_norm);
                s1 | dilate(s1)
            } else {
                0
            };
            let sp_norm_raw = (dilate(d1_norm) | sp_d2_norm) & non_enemy_blk;
            let sp_raise_raw = if eff_raise {
                let r2 = if d2_raise != 0 {
                    dilate(dilate(d2_raise))
                } else {
                    0
                };
                (dilate(d1_raise) | r2) & ctx.type_spawn_enter_bb[Unit::ZOMBIE.index()]
            } else {
                0
            };

            // Compute a single 100%-sound O(1) fast-accept witness for the current partial state.
            let witness = pcb_partial_witness(ctx, necro_move, &self.spec.spawns);

            let mut next_spawns = self.spec.spawns;
            for t in 1..NUM_UNITS as u8 {
                let ti = t as usize;
                if !ctx.type_occupied[ti] {
                    continue;
                }
                let unit = Unit(t);
                let slot = unit.reinforcement_slot();

                // O(1) sound fast-reject: adding 1 more unit of type `t` beyond `w_cnt[t]`
                // requires `allow_spawn`, buyability, and incremental gold within `money_0`.
                let next_cnt = s_cnt[ti].saturating_add(1);
                if next_cnt > w_cnt[ti] {
                    if !ctx.allow_spawn {
                        continue;
                    }
                    if let Some(sl) = slot {
                        let need = next_cnt - w_cnt[ti];
                        let free_cap = ctx.reinf_0[sl].saturating_add(if unit == Unit::ZOMBIE {
                            raise_cap
                        } else {
                            0
                        });
                        if need > free_cap {
                            if !ctx.can_buy[sl]
                                || min_gold_base.saturating_add(ctx.unit_cost[sl]) > ctx.money_0
                            {
                                continue;
                            }
                        }
                    }
                }

                let has_existing = w_cnt[ti] > 0;
                let blink_reinf =
                    has_existing && ctx.allow_spawn && ctx.allow_exile && has_blink_t[ti];
                let can_norm_spawn_t = ctx.allow_spawn
                    && (blink_reinf
                        || slot.is_some_and(|sl| {
                            ctx.reinf_0[sl] > 0
                                || (ctx.can_buy[sl] && ctx.unit_cost[sl] <= ctx.money_0)
                        }));
                let can_raise_t = ctx.allow_spawn && unit == Unit::ZOMBIE && eff_raise;

                let mut cand_bb = exist_cand_bb[ti];
                if !has_existing && !can_norm_spawn_t && !can_raise_t {
                    continue;
                }
                if can_norm_spawn_t || can_raise_t {
                    let enter_t = ctx.type_spawn_enter_bb[ti];
                    if has_portal {
                        cand_bb |= enter_t;
                    } else {
                        let mut sr: Bb = 0;
                        if can_norm_spawn_t {
                            sr |= sp_norm_raw;
                        }
                        if can_raise_t {
                            sr |= sp_raise_raw;
                        }
                        sr &= enter_t;
                        for _ in 0..repo_cap {
                            sr |= dilate(sr) & enter_t;
                        }
                        cand_bb |= sr;
                    }
                }
                cand_bb &= ctx.type_allowed_final_bb[ti] & !occupied;
                if let Some(navail) = uncommitted_necro_avail {
                    if navail.count_ones() == 1 {
                        cand_bb &= !navail;
                    }
                }

                let fast_ok_bb = witness.fast_accept_bb[ti];
                for h in cells(cand_bb) {
                    if has(fast_ok_bb, h) {
                        out.push((t, h));
                        continue;
                    }
                    next_spawns[h as usize] = t;
                    if pcb_feasible(ctx, necro_move, &next_spawns, false) {
                        out.push((t, h));
                    }
                    next_spawns[h as usize] = 0;
                }
            }
            out.sort_unstable();
            return out;
        }
        let Some(sp) = post.spells.as_deref() else {
            return Vec::new();
        };
        let extra_phi_drop = self.pcb_extra_phi_drop();
        let Some(ctx) = self.eval_spell_ctx(
            post,
            &self.spec.spells,
            self.stage == Stage::CardSettlement,
            extra_phi_drop,
        ) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        match self.stage {
            Stage::CombatSpells => {
                // `CS_DONE_CHOICE = 0` (`slot 75`) is always legal.
                out.push((CS_DONE_CHOICE, 0));
                if post.phase != PHASE_ATTACK {
                    out.sort_unstable();
                    return out;
                }
                let active = sp.cold.active_mask;
                let phi_avail = if ctx.phi.can_use_well {
                    ctx.phi.phi_no.max(ctx.phi.phi_well)
                } else {
                    ctx.phi.phi_no
                };
                let combat_n_disps = self
                    .cs_state
                    .as_deref()
                    .map_or(0u8, |cs| cs.combat_n_disps);
                let has_post_combat_disp = self.spec.spells.n_disps > combat_n_disps;
                // 1. Wave-3 pre-PCB terrain ops (`CS_NORMALIZE = 1 -> slot 98`, `CS_RELOCATE_τ = 2..=5 -> slots 99..=102`).
                //    `B11`: forbid terrain ops on already-touched terrain kinds and after any post-combat
                //    `CS_DISP` (`realize_pcb_turn` executes all `cs_terrain_ops` before `disps`; post-disp
                //    terrain placements belong in `Stage::EndDurations`).
                if !has_post_combat_disp
                    && (self.spec.spells.n_cs_terrain as usize) < MAX_CS_TERRAIN_OPS
                {
                    let cur_terrains = post.terrains();
                    let base_terrains = self.base.terrains();
                    let mut touched_cs_kinds = 0u8;
                    for &op in self.spec.spells.cs_terrain_ops_slice() {
                        touched_cs_kinds |= 1u8 << op.kind;
                    }
                    if (active & SpellId::Normalize.bit()) != 0
                        && ctx.rem_hand[SpellId::Normalize.index()] > 0
                    {
                        let mut next_phi = PhiEval::compute_with_repeat(
                            ctx.base_m0,
                            ctx.h0,
                            ctx.base_inf_mana,
                            ctx.rem_hand[SpellId::ManaWell.index()],
                            ctx.count_s + 1,
                            ctx.cantrips_k + 1,
                            ctx.total_cost_c,
                            ctx.has_repeat,
                            ctx.mw_bounced,
                            ctx.delta_after_no_well,
                            ctx.delta_after_with_well,
                        );
                        if extra_phi_drop > 0 {
                            next_phi.phi_no -= i32::from(extra_phi_drop);
                            next_phi.phi_well -= i32::from(extra_phi_drop);
                        }
                        if next_phi.is_legal(ctx.count_s + 1) {
                            for (ti, &tc) in cur_terrains.iter().enumerate() {
                                if tc != NO_CELL
                                    && (tc as usize) < NUM_CELLS
                                    && (touched_cs_kinds & (1u8 << ti)) == 0
                                    && base_terrains[ti] == tc
                                {
                                    out.push((CS_NORMALIZE_CHOICE, tc));
                                }
                            }
                        }
                    }
                    // Build pre-CS base terrain board for `t = 0` validation when combat used spells (`B11b`).
                    let combat_used_spells = self.combat_pareto.is_some()
                        || self.spec.spells.combat_dooms > 0
                        || self.spec.spells.n_disps > 0;
                    let mut base_for_cs = self.base.state.clone();
                    if let Some(bsp) = base_for_cs.spells.as_deref_mut() {
                        for &op in self.spec.spells.cs_terrain_ops_slice() {
                            if (op.kind as usize) < NUM_TERRAINS {
                                bsp.terrains[op.kind as usize] = if op.op == TERRAIN_OP_NORMALIZE {
                                    NO_CELL
                                } else {
                                    op.dst
                                };
                            }
                        }
                    }
                    // Pre-PCB relocation of existing active terrains (`2..=5 -> slots 99..=102`).
                    for (ti, &tc) in cur_terrains.iter().enumerate() {
                        if tc == NO_CELL
                            || (tc as usize) >= NUM_CELLS
                            || (touched_cs_kinds & (1u8 << ti)) != 0
                        {
                            continue;
                        }
                        let kind = TerrainKind::ALL[ti];
                        let choice = CS_RELOCATE_BASE_CHOICE + ti as u8;
                        for h in 0..NUM_CELLS as u8 {
                            if !post.is_empty_plain(h) {
                                continue;
                            }
                            if combat_used_spells && !base_for_cs.is_empty_plain(h) {
                                continue;
                            }
                            let board_for_src = if combat_used_spells {
                                &base_for_cs
                            } else {
                                post
                            };
                            let pareto: TerrainSourcePareto = select_terrain_sources(
                                board_for_src,
                                kind,
                                h,
                                &ctx.rem_hand,
                                phi_avail,
                                ctx.base_inf_mana,
                                ctx.phi.can_use_well,
                            );
                            if let Some(src) = pareto.primary {
                                let mut next_phi = PhiEval::compute_with_repeat(
                                    ctx.base_m0,
                                    ctx.h0,
                                    ctx.base_inf_mana,
                                    ctx.rem_hand[SpellId::ManaWell.index()],
                                    ctx.count_s + i32::from(src.cards),
                                    ctx.cantrips_k,
                                    ctx.total_cost_c + i32::from(src.raw_mana),
                                    ctx.has_repeat,
                                    ctx.mw_bounced,
                                    ctx.delta_after_no_well,
                                    ctx.delta_after_with_well,
                                );
                                if extra_phi_drop > 0 {
                                    next_phi.phi_no -= i32::from(extra_phi_drop);
                                    next_phi.phi_well -= i32::from(extra_phi_drop);
                                }
                                if next_phi.is_legal(ctx.count_s + i32::from(src.cards)) {
                                    out.push((choice, h));
                                }
                            }
                        }
                    }
                }

                // 2. Wave-6 non-lethal Cat 2a enemy displacements (`7..=42 -> slots 4..=39`, `#1618 M4.2`).
                if (self.spec.spells.n_disps as usize) < MAX_ENEMY_DISPS
                    && (active & CAT2A_SPELL_MASK) != 0
                {
                    let (combat_alive, used_chippers) = self
                        .cs_state
                        .as_deref()
                        .map_or((0, 0), |cs| (cs.combat_units_alive, cs.used_chippers));
                    for e in cells(post.side_bb(1)) {
                        let Some((_, eu)) = post.piece_at(e) else {
                            continue;
                        };
                        if post.stats_for(1, eu).necromancer {
                            continue;
                        }
                        if post.damage_on(e) == 0
                            && Self::find_best_keep_chipper(post, e, combat_alive, used_chippers)
                                .is_none()
                        {
                            continue;
                        }
                        let can_d1 =
                            Self::cheapest_cat2a_for_disp(post, &ctx, e, 1, extra_phi_drop)
                                .is_some();
                        let can_d2 =
                            Self::cheapest_cat2a_for_disp(post, &ctx, e, 2, extra_phi_drop)
                                .is_some();
                        if !can_d1 && !can_d2 {
                            continue;
                        }
                        let est = post.effective_stats_at(e);
                        let blk = post.blocked_enter_bb_for_stats(&est);
                        let orig = self
                            .cs_state
                            .as_deref()
                            .and_then(|cs| {
                                let o = cs.orig_of[e as usize];
                                (o != NO_CELL).then_some(o)
                            })
                            .unwrap_or(e);
                        let trail = self
                            .cs_state
                            .as_deref()
                            .map_or(bit(e), |cs| cs.trail[orig as usize]);
                        for k in 1..N_OFFSETS as u8 {
                            let dst = MOVE_DEST[e as usize][k as usize];
                            if dst == NO_CELL || has(trail, dst) || post.cells[dst as usize] != 0 {
                                continue;
                            }
                            let d_step = dist(e, dst);
                            if (d_step == 1 && !can_d1)
                                || (d_step == 2 && !can_d2)
                                || d_step > 2
                            {
                                continue;
                            }
                            if has(blk, dst) {
                                continue;
                            }
                            out.push((CS_DISP_BASE_CHOICE + k, e));
                        }
                    }
                }
            }
            Stage::EndDurations => {
                // `END_DUR_DONE` is ALWAYS legal (even when `Phi_0 < 0` per W5 / Opus B5).
                out.push((END_DUR_DONE_CHOICE, 0));
                let active = sp.cold.active_mask;
                let durs = self.spec.spells.durs_slice();
                let (proj_terrains, proj_blk) =
                    project_end_terrains_and_blockades(post, &self.spec.spells);
                let hook_f2 = self
                    .cs_state
                    .as_deref()
                    .map_or(0, |cs| cs.hook_f2_eligible);
                let added_banners_at = |target_c: u8| -> u8 {
                    let mut cnt = 0u8;
                    for dc in durs {
                        if dc.target == target_c
                            && dc.spell_id().is_some_and(SpellId::is_banner)
                        {
                            cnt = cnt.saturating_add(1);
                        }
                    }
                    cnt
                };
                let check_next_phi = |add_cards: i32,
                                      add_cantrip: i32,
                                      add_raw_mana: i32,
                                      add_d_no: i32,
                                      add_d_well: i32|
                 -> bool {
                    let mut next_phi = PhiEval::compute_with_repeat(
                        ctx.base_m0,
                        ctx.h0,
                        ctx.base_inf_mana,
                        ctx.rem_hand[SpellId::ManaWell.index()],
                        ctx.count_s + add_cards,
                        ctx.cantrips_k + add_cantrip,
                        ctx.total_cost_c + add_raw_mana,
                        ctx.has_repeat,
                        ctx.mw_bounced,
                        ctx.delta_after_no_well + add_d_no,
                        ctx.delta_after_with_well + add_d_well,
                    );
                    if extra_phi_drop > 0 {
                        next_phi.phi_no -= i32::from(extra_phi_drop);
                        next_phi.phi_well -= i32::from(extra_phi_drop);
                    }
                    next_phi.is_legal(ctx.count_s + add_cards)
                };

                if (self.spec.spells.n_durs as usize) < MAX_DUR_CASTS {
                    // 1. Cat 4a unit-targeted Wave-1 durations (SpellId 27..=36 -> choice 1..=10, slot 76..86).
                    for idx in 0..10u8 {
                        let spell = SpellId::from_u8(27 + idx).expect("cat4a wave1 spell");
                        if (active & spell.bit()) == 0 || ctx.rem_hand[spell.index()] == 0 {
                            continue;
                        }
                        let choice = 1 + idx;
                        let target_side = if spell.is_friendly_target() { 0u8 } else { 1u8 };
                        let mut noop_cantrip_offered = false;
                        for c in cells(post.side_bb(target_side)) {
                            let Some((sd, u)) = post.piece_at(c) else {
                                continue;
                            };
                            let base_st = post.stats_for(sd, u);
                            if base_st.necromancer {
                                continue;
                            }
                            if spell.is_banner()
                                && post.banner_count_at(c as usize).saturating_add(added_banners_at(c))
                                    >= 3
                            {
                                continue;
                            }
                            // Wave-3 E4 + Wave-6 Hook (f2): `wing_clip` rejects water AND terrain
                            // unless terrain is cleared by `end_terrain_ops` or eligible via Hook (f2)!
                            if spell == SpellId::WingClip {
                                let on_proj_terr = proj_terrains.contains(&c);
                                if has(post.water, c) || (on_proj_terr && !has(hook_f2, c)) {
                                    continue;
                                }
                            }
                            let ward = if target_side == 1 {
                                post.effective_stats_at(c).ward
                            } else {
                                0
                            };
                            let raw_c = i32::from(spell.mana_cost()) + i32::from(ward);
                            let is_c = i32::from(spell.is_cantrip());
                            if !check_next_phi(1, is_c, raw_c, 1 + raw_c - is_c, 1 - is_c) {
                                continue;
                            }
                            let is_noop = is_canonical_noop_cast(
                                &base_st,
                                sp.unit_durs[c as usize],
                                durs,
                                spell,
                                c,
                            );
                            if is_noop {
                                if !spell.is_cantrip() {
                                    continue;
                                }
                                let useful_noop = (ctx.base_inf_mana && ctx.phi.mana_with_well < 0)
                                    || (!ctx.base_inf_mana && ward == 0)
                                    || (ctx.phi.can_use_well && ctx.phi.mana_with_well < 0);
                                if !useful_noop || noop_cantrip_offered {
                                    continue;
                                }
                                noop_cantrip_offered = true;
                            }
                            out.push((choice, c));
                        }
                    }

                    // 2. Cat 4b global `drain` (SpellId 37 -> choice 11, slot 86, cell 0).
                    if (active & SpellId::Drain.bit()) != 0
                        && ctx.rem_hand[SpellId::Drain.index()] > 0
                        && check_next_phi(1, 1, 0, 0, 0)
                    {
                        out.push((END_DUR_DRAIN_CHOICE, 0));
                    }

                    // 3. Wave-5 Cat 4c banners (`Taunt..SoulCatcher`, SpellId 38..=42 -> choice 12..=16, slots 87..=91).
                    //    Note: `Taunt..Undying` (`38..=41`) target friendly minions (`side 0`);
                    //    `SoulCatcher` (`42`) targets enemy minions (`side 1`) and pays enemy Ward!
                    for idx in 0..5u8 {
                        let spell = SpellId::from_u8(38 + idx).expect("cat4c wave5 spell");
                        if (active & spell.bit()) == 0 || ctx.rem_hand[spell.index()] == 0 {
                            continue;
                        }
                        let choice = END_DUR_W5_BASE_CHOICE + idx;
                        let target_side = if spell.is_friendly_target() { 0u8 } else { 1u8 };
                        let mut noop_cantrip_offered = false;
                        for c in cells(post.side_bb(target_side)) {
                            let Some((sd, u)) = post.piece_at(c) else {
                                continue;
                            };
                            let base_st = post.stats_for(sd, u);
                            if base_st.necromancer {
                                continue;
                            }
                            if post.banner_count_at(c as usize).saturating_add(added_banners_at(c))
                                >= 3
                            {
                                continue;
                            }
                            let ward = if target_side == 1 {
                                post.effective_stats_at(c).ward
                            } else {
                                0
                            };
                            let raw_c = i32::from(spell.mana_cost()) + i32::from(ward);
                            let is_c = i32::from(spell.is_cantrip());
                            if !check_next_phi(1, is_c, raw_c, 1 + raw_c - is_c, 1 - is_c) {
                                continue;
                            }
                            let is_noop = is_canonical_noop_cast(
                                &base_st,
                                sp.unit_durs[c as usize],
                                durs,
                                spell,
                                c,
                            );
                            if is_noop {
                                if !spell.is_cantrip() {
                                    continue;
                                }
                                let useful_noop = (ctx.base_inf_mana && ctx.phi.mana_with_well < 0)
                                    || (!ctx.base_inf_mana && ward == 0)
                                    || (ctx.phi.can_use_well && ctx.phi.mana_with_well < 0);
                                if !useful_noop || noop_cantrip_offered {
                                    continue;
                                }
                                noop_cantrip_offered = true;
                            }
                            out.push((choice, c));
                        }
                    }

                    // 4. Wave-3 `Blockade` (`END_DUR_BLOCKADE_CHOICE = 17 -> slot 92`, Opus R4 + `#1621 M3`).
                    if (active & SpellId::Blockade.bit()) != 0
                        && ctx.rem_hand[SpellId::Blockade.index()] > 0
                        && check_next_phi(1, 0, 0, 1, 1)
                    {
                        let mut terrains_after_norm = post.terrains();
                        let mut end_places: Vec<TerrainOp> = Vec::new();
                        for &op in self.spec.spells.end_terrain_ops_slice() {
                            if op.op == TERRAIN_OP_NORMALIZE {
                                for t in &mut terrains_after_norm {
                                    if *t == op.dst {
                                        *t = NO_CELL;
                                    }
                                }
                            } else {
                                end_places.push(op);
                            }
                        }
                        let mut cur_blockades: Vec<u8> = Vec::new();
                        for dc in durs {
                            if dc.spell_id() == Some(SpellId::Blockade)
                                && (dc.target as usize) < NUM_CELLS
                            {
                                cur_blockades.push(dc.target);
                            }
                        }
                        let forbidden = post.water | post.graveyards | proj_blk;
                        for h in 0..NUM_CELLS as u8 {
                            if post.cells[h as usize] != 0 || has(forbidden, h) {
                                continue;
                            }
                            // Check if `h` is occupied by a terrain not relocated away in `end_places`.
                            let blocked_by_static_terr = terrains_after_norm
                                .iter()
                                .enumerate()
                                .any(|(ti, &tc)| {
                                    tc == h && !end_places.iter().any(|op| op.kind == ti as u8)
                                });
                            if blocked_by_static_terr {
                                continue;
                            }
                            cur_blockades.push(h);
                            let topo_ok = end_terrain_topo_sort(
                                terrains_after_norm,
                                &end_places,
                                &cur_blockades,
                            )
                            .is_some();
                            cur_blockades.pop();
                            if topo_ok {
                                out.push((END_DUR_BLOCKADE_CHOICE, h));
                            }
                        }
                    }

                    // 5. Wave-5 `ImpendingDoom` (`END_DUR_DOOM_CHOICE = 28 -> slot 103`, `#1620 M6/M7`).
                    if (active & SpellId::ImpendingDoom.bit()) != 0
                        && ctx.rem_hand[SpellId::ImpendingDoom.index()] > 0
                    {
                        let mut existing_undamaged_dooms: Vec<u8> = Vec::new();
                        for dc in durs {
                            if dc.spell_id() == Some(SpellId::ImpendingDoom)
                                && (dc.target as usize) < NUM_CELLS
                                && post.damage_on(dc.target) == 0
                                && !existing_undamaged_dooms.contains(&dc.target)
                            {
                                existing_undamaged_dooms.push(dc.target);
                            }
                        }
                        for c in cells(post.side_bb(1)) {
                            let Some((_, u)) = post.piece_at(c) else {
                                continue;
                            };
                            let base_st = post.stats_for(1, u);
                            if base_st.necromancer {
                                continue;
                            }
                            if post.banner_count_at(c as usize).saturating_add(added_banners_at(c))
                                >= 3
                            {
                                continue;
                            }
                            let ward = post.effective_stats_at(c).ward;
                            let raw_c = 1 + i32::from(ward);
                            if !check_next_phi(1, 0, raw_c, 1 + raw_c, 1) {
                                continue;
                            }
                            if is_canonical_noop_cast(
                                &base_st,
                                sp.unit_durs[c as usize],
                                durs,
                                SpellId::ImpendingDoom,
                                c,
                            ) {
                                continue;
                            }
                            // Hook (b) (`#1620 M7`): undamaged enemy requires a valid non-lethal chip!
                            if post.damage_on(c) == 0 && !existing_undamaged_dooms.contains(&c) {
                                existing_undamaged_dooms.push(c);
                                let chip_ok =
                                    Minions::choose_doom_chips(post, &existing_undamaged_dooms)
                                        .is_some();
                                existing_undamaged_dooms.pop();
                                if !chip_ok {
                                    continue;
                                }
                            }
                            out.push((END_DUR_DOOM_CHOICE, c));
                        }
                    }
                }

                // 6. Wave-3 `EndDurations` `Normalize` (`choice = 23 -> slot 98`) & `TerrainPlace(τ)`
                //    (`choice = 24..=27 -> slots 99..=102`), strictly post-PCB ready-anchor O(1) (`#1621 M3/M6/M7`).
                if (self.spec.spells.n_end_terrain as usize) < MAX_END_TERRAIN_OPS {
                    let post_terrains = post.terrains();
                    let mut terrains_after_norm = post_terrains;
                    let mut end_places: Vec<TerrainOp> = Vec::new();
                    let mut touched_kinds = 0u8;
                    for &op in self.spec.spells.end_terrain_ops_slice() {
                        touched_kinds |= 1u8 << op.kind;
                        if op.op == TERRAIN_OP_NORMALIZE {
                            for t in &mut terrains_after_norm {
                                if *t == op.dst {
                                    *t = NO_CELL;
                                }
                            }
                        } else {
                            end_places.push(op);
                        }
                    }
                    let mut cur_blockades: Vec<u8> = Vec::new();
                    for dc in durs {
                        if dc.spell_id() == Some(SpellId::Blockade)
                            && (dc.target as usize) < NUM_CELLS
                        {
                            cur_blockades.push(dc.target);
                        }
                    }
                    // 6a. `EndDurations Normalize` (`23 -> slot 98`).
                    if (active & SpellId::Normalize.bit()) != 0
                        && ctx.rem_hand[SpellId::Normalize.index()] > 0
                        && check_next_phi(1, 1, 0, 0, 0)
                    {
                        for (ti, &tc) in post_terrains.iter().enumerate() {
                            if tc != NO_CELL
                                && (tc as usize) < NUM_CELLS
                                && (touched_kinds & (1u8 << ti)) == 0
                            {
                                out.push((END_DUR_NORMALIZE_CHOICE, tc));
                            }
                        }
                    }
                    // 6b. `EndDurations TerrainPlace(τ)` (`24..=27 -> slots 99..=102`).
                    let phi_avail = if ctx.phi.can_use_well {
                        ctx.phi.phi_no.max(ctx.phi.phi_well)
                    } else {
                        ctx.phi.phi_no
                    };
                    // Build lightweight state reflecting `terrains_after_norm` so `select_terrain_sources`
                    // sees normalized hexes as empty plain (and respects E1 same-hex blockade+terrain!).
                    let mut post_for_terr = post.clone();
                    if let Some(tsp) = post_for_terr.spells.as_deref_mut() {
                        tsp.terrains = terrains_after_norm;
                    }
                    for (ti, &kind) in TerrainKind::ALL.iter().enumerate() {
                        if (touched_kinds & (1u8 << ti)) != 0 {
                            continue;
                        }
                        let choice = END_DUR_TERRAIN_BASE_CHOICE + ti as u8;
                        for h in 0..NUM_CELLS as u8 {
                            if post.cells[h as usize] != 0
                                || has(post.water | post.graveyards, h)
                                || terrains_after_norm[ti] == h
                            {
                                continue;
                            }
                            // Allow `h` if plain OR occupied by another terrain that is relocated away in `end_places`.
                            let other_terr_here = terrains_after_norm
                                .iter()
                                .enumerate()
                                .any(|(tj, &tc)| {
                                    tj != ti
                                        && tc == h
                                        && !end_places.iter().any(|op| op.kind == tj as u8)
                                });
                            if other_terr_here {
                                continue;
                            }
                            if end_places.iter().any(|op| op.dst == h) {
                                continue;
                            }
                            // Temporarily clear `h` in `post_for_terr` if occupied by a relocated-away terrain
                            // so `select_terrain_sources` checks anchor & hand availability cleanly.
                            let saved_t = post_for_terr.terrains();
                            if let Some(tsp) = post_for_terr.spells.as_deref_mut() {
                                for (tj, t) in tsp.terrains.iter_mut().enumerate() {
                                    if tj != ti && *t == h {
                                        *t = NO_CELL;
                                    }
                                }
                            }
                            let pareto = select_terrain_sources(
                                &post_for_terr,
                                kind,
                                h,
                                &ctx.rem_hand,
                                phi_avail,
                                ctx.base_inf_mana,
                                ctx.phi.can_use_well,
                            );
                            if let Some(tsp) = post_for_terr.spells.as_deref_mut() {
                                tsp.terrains = saved_t;
                            }
                            let Some(src) = pareto.primary else {
                                continue;
                            };
                            let add_c = i32::from(src.cards);
                            let add_m = i32::from(src.raw_mana);
                            if !check_next_phi(add_c, 0, add_m, add_c + add_m, add_c) {
                                continue;
                            }
                            let cand_op = TerrainOp::new(kind, src.op, h, src.anchor);
                            end_places.push(cand_op);
                            let topo_ok = end_terrain_topo_sort(
                                terrains_after_norm,
                                &end_places,
                                &cur_blockades,
                            )
                            .is_some();
                            end_places.pop();
                            if topo_ok {
                                out.push((choice, h));
                            }
                        }
                    }
                }
            }
            Stage::CardSettlement => match self.spell_phase {
                SPELL_PHASE_S0_ALT_CARD => {
                    let cands = self.enumerate_s0_alt_candidates();
                    let committed = self.committed_alt_counts();
                    for sid in 0..NUM_SPELLS as u8 {
                        let s = sid as usize;
                        if cands.iter().any(|(_, _, av, _)| av[s] > committed[s]) {
                            out.push((SETTLE_ALT_CARD_CHOICE, sid));
                        }
                    }
                    if cands.iter().any(|(_, _, av, _)| *av == committed) {
                        out.push((SETTLE_SKIP_OR_RANDOM_CHOICE, 0));
                    }
                }
                SPELL_PHASE_S1_WELL => {
                    if !ctx.mw_bounced && ctx.phi.mana_well_optional() {
                        out.push((SETTLE_USE_WELL_CHOICE, 0));
                        out.push((SETTLE_SKIP_OR_RANDOM_CHOICE, 0));
                    }
                }
                SPELL_PHASE_S2_DEBT => {
                    if ctx.cur_mana < 0
                        && self.spec.spells.settle_random == 0
                        && (self.spec.spells.n_discards as usize) < MAX_VOLUNTARY_DISCARDS
                    {
                        let rem_total = i32::from(multiset_total(&ctx.rem_hand));
                        if rem_total > 0 && (-ctx.cur_mana) < rem_total {
                            let mut non_cantrips = Vec::new();
                            for sid in 0..NUM_SPELLS as u8 {
                                if ctx.rem_hand[sid as usize] > 0 {
                                    let sp_id = SpellId::from_u8(sid).expect("valid spell id");
                                    if !sp_id.is_cantrip() {
                                        non_cantrips.push(sid);
                                    }
                                }
                            }
                            if !non_cantrips.is_empty() {
                                out.push((SETTLE_SKIP_OR_RANDOM_CHOICE, 0));
                                for sid in non_cantrips {
                                    out.push((SETTLE_DISCARD_CHOICE, sid));
                                }
                            }
                        }
                    }
                }
                SPELL_PHASE_S3_OFFER => {
                    if let Some((a, b)) = sp.cold.offered {
                        if a != b {
                            let lo = (a as u8).min(b as u8);
                            let hi = (a as u8).max(b as u8);
                            out.push((SETTLE_PICK_OFFER_CHOICE, lo));
                            out.push((SETTLE_PICK_OFFER_CHOICE, hi));
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
        out.sort_unstable();
        out
    }

    /// Auto-advance forced micro-steps in `Stage::CardSettlement` (`S0 -> S1 -> S2 -> S3 -> Sink`).
    /// Returns `true` if `self` advanced (caller should keep looping `settle_inner`),
    /// or `false` if stopped at a genuine multi-way `CardSettlement` choice.
    fn advance_card_settlement_step(&mut self, lazy_next: bool) -> bool {
        let Some(post) = self.post.as_deref() else {
            self.invalid = true;
            return false;
        };
        let Some(sp) = post.spells.as_deref() else {
            let post = self.post.take().expect("post state");
            let next = Minions::apply(&*post, &MinionsMove::EndPhase);
            self.next_turn(next, lazy_next);
            return true;
        };
        if self.spell_phase == SPELL_PHASE_S0_ALT_CARD {
            let cands = self.enumerate_s0_alt_candidates();
            if cands.is_empty() {
                self.invalid = true;
                return false;
            }
            let mut common = cands[0].2;
            for (_, _, av, _) in &cands[1..] {
                for s in 0..NUM_SPELLS {
                    common[s] = common[s].min(av[s]);
                }
            }
            for i in 0..8 {
                self.spec.spells.combat_cards[i] = common[i];
            }
            for i in 0..5 {
                self.spec.spells.cat2a_cards[i] = common[8 + i];
            }
            for i in 0..NUM_CAT3 {
                self.spec.spells.pcb_cards[i] = common[20 + i];
            }
            if let Some(cs_arc) = self.cs_state.as_mut() {
                let cs = Arc::make_mut(cs_arc);
                for k in 0..5 {
                    cs.terr_alt_committed[k] = common[15 + k];
                }
            }
            self.spec.spells.repeat_spent = common[SpellId::Repeat.index()];
            let all_same = cands.iter().all(|(_, _, av, _)| *av == common);
            if cands.len() == 1 || all_same {
                let (best_sp, best_pcb, _, best_delta) = cands[0].clone();
                if !self.finalize_s0_alt_candidate(best_sp, best_pcb.as_ref(), best_delta) {
                    self.invalid = true;
                    return false;
                }
                self.spell_phase = SPELL_PHASE_S1_WELL;
                return true;
            }
            return false;
        }
        let Some(ctx) = self.eval_spell_ctx(post, &self.spec.spells, true, 0) else {
            self.invalid = true;
            return false;
        };
        match self.spell_phase {
            SPELL_PHASE_NONE | SPELL_PHASE_S1_WELL => {
                self.spell_phase = SPELL_PHASE_S1_WELL;
                // `B9b`: if neither no-well nor with-well is legal, mark invalid instead of
                // falling through to an illegal `use_mana_well = 0` Sink!
                if !ctx.phi.is_legal(ctx.count_s) {
                    self.invalid = true;
                    return false;
                }
                // `#1617 M6.2`: restrict S1_WELL to the unique chosen plan's `(no_well_ok, with_well_ok)`!
                if ctx.mw_bounced || ctx.phi.mana_well_forced(ctx.count_s) {
                    self.spec.spells.use_mana_well = 1;
                    self.spell_phase = SPELL_PHASE_S2_DEBT;
                    return true;
                }
                if ctx.phi.mana_well_optional() {
                    return false;
                }
                self.spec.spells.use_mana_well = 0;
                self.spell_phase = SPELL_PHASE_S2_DEBT;
                true
            }
            SPELL_PHASE_S2_DEBT => {
                if ctx.cur_mana >= 0
                    || self.spec.spells.settle_random != 0
                    || (self.spec.spells.n_discards as usize) >= MAX_VOLUNTARY_DISCARDS
                {
                    self.spell_phase = SPELL_PHASE_S3_OFFER;
                    return true;
                }
                let rem_total = i32::from(multiset_total(&ctx.rem_hand));
                if rem_total == 0 || (-ctx.cur_mana) >= rem_total {
                    self.spec.spells.settle_random = 1;
                    self.spell_phase = SPELL_PHASE_S3_OFFER;
                    return true;
                }
                let mut distinct_non_cantrips = 0usize;
                let mut only_nc = 0u8;
                let mut has_cantrip = false;
                for sid in 0..NUM_SPELLS as u8 {
                    if ctx.rem_hand[sid as usize] > 0 {
                        let sp_id = SpellId::from_u8(sid).expect("valid spell id");
                        if sp_id.is_cantrip() {
                            has_cantrip = true;
                        } else {
                            distinct_non_cantrips += 1;
                            only_nc = sid;
                        }
                    }
                }
                if distinct_non_cantrips == 0 {
                    // Only cantrips left: cannot voluntarily discard; settle randomly at EOT.
                    self.spec.spells.settle_random = 1;
                    self.spell_phase = SPELL_PHASE_S3_OFFER;
                    return true;
                }
                if distinct_non_cantrips == 1 && !has_cantrip {
                    // Only 1 distinct card type left in hand: every discard path is identical.
                    let _ = self
                        .spec
                        .spells
                        .push_discard(SpellId::from_u8(only_nc).expect("valid spell id"));
                    return true;
                }
                // Genuine choice between voluntary non-cantrip discards and random EOT settlement.
                false
            }
            SPELL_PHASE_S3_OFFER => {
                match sp.cold.offered {
                    Some((a, b)) if a != b => false,
                    Some(_) => {
                        // Identical offer `(a, a)`: auto-collapse picking index 0 (`pick_offer = 1`).
                        self.spec.spells.pick_offer = 1;
                        self.spell_phase = SPELL_PHASE_DONE;
                        true
                    }
                    None => {
                        self.spec.spells.pick_offer = 0;
                        self.spell_phase = SPELL_PHASE_DONE;
                        true
                    }
                }
            }
            _ => {
                // `SPELL_PHASE_DONE`: realize `spec.spells` in canonical order, end phase, advance turn.
                self.spec.spells.canonicalize();
                let hook_f2 = self
                    .cs_state
                    .as_deref()
                    .map_or(0, |cs| cs.hook_f2_eligible);
                let post = self.post.take().expect("spell phase state");
                let pre_done = if post.spells_enabled && post.winner == 0 {
                    Some(Arc::new(PreDoneSpellSink {
                        post: Arc::clone(&post),
                        base: Arc::new(self.base.state.clone()),
                        hook_f2,
                        parent_flipped: self.flipped,
                    }))
                } else {
                    None
                };
                let mut s = (*post).clone();
                if s.spells_enabled && s.winner == 0 {
                    apply_spell_turn_spec(
                        &mut s,
                        &self.spec.spells,
                        Some(&self.base),
                        hook_f2,
                        None,
                    );
                }
                let next = Minions::apply(&s, &MinionsMove::EndPhase);
                self.next_turn(next, lazy_next);
                self.pre_done = pre_done;
                true
            }
        }
    }

    /// Apply one `(choice, cell)` decision within `Stage::CombatSpells`, `Stage::PostCombatBoard`,
    /// `Stage::EndDurations`, or `Stage::CardSettlement` and settle.
    pub(crate) fn apply_spell_choice(&mut self, choice: u8, cell: u8, lazy_next: bool) {
        match self.stage {
            Stage::CombatSpells => {
                if choice == CS_DONE_CHOICE {
                    self.finish_combat_spells(lazy_next);
                } else if choice == CS_NORMALIZE_CHOICE {
                    if let Some(post_arc) = self.post.as_mut() {
                        let post = Arc::make_mut(post_arc);
                        if let Some(kind) = post.terrain_at(cell) {
                            let op = TerrainOp::new(kind, TERRAIN_OP_NORMALIZE, cell, NO_CELL);
                            let _ = self.spec.spells.push_cs_terrain_op(op);
                            if let Some(sp) = post.spells.as_deref_mut() {
                                sp.terrains[kind as usize] = NO_CELL;
                            }
                        }
                    }
                } else if (CS_RELOCATE_BASE_CHOICE..CS_RELOCATE_BASE_CHOICE + NUM_TERRAINS as u8)
                    .contains(&choice)
                {
                    let ti = (choice - CS_RELOCATE_BASE_CHOICE) as usize;
                    let kind = TerrainKind::ALL[ti];
                    let extra_phi = self.pcb_extra_phi_drop();
                    if let Some(post_arc) = self.post.as_ref() {
                        if let Some(ctx) =
                            self.eval_spell_ctx(post_arc, &self.spec.spells, false, extra_phi)
                        {
                            let phi_avail = if ctx.phi.can_use_well {
                                ctx.phi.phi_no.max(ctx.phi.phi_well)
                            } else {
                                ctx.phi.phi_no
                            };
                            let combat_used_spells = self.combat_pareto.is_some()
                                || self.spec.spells.combat_dooms > 0
                                || self.spec.spells.n_disps > 0;
                            let mut base_for_cs = self.base.state.clone();
                            if combat_used_spells {
                                if let Some(bsp) = base_for_cs.spells.as_deref_mut() {
                                    for &op in self.spec.spells.cs_terrain_ops_slice() {
                                        if (op.kind as usize) < NUM_TERRAINS {
                                            bsp.terrains[op.kind as usize] =
                                                if op.op == TERRAIN_OP_NORMALIZE {
                                                    NO_CELL
                                                } else {
                                                    op.dst
                                                };
                                        }
                                    }
                                }
                            }
                            let board_for_src: &MinionsState = if combat_used_spells {
                                &base_for_cs
                            } else {
                                post_arc
                            };
                            let pareto = select_terrain_sources(
                                board_for_src,
                                kind,
                                cell,
                                &ctx.rem_hand,
                                phi_avail,
                                ctx.base_inf_mana,
                                ctx.phi.can_use_well,
                            );
                            if let Some(src) = pareto.primary {
                                let op_idx = self.spec.spells.n_cs_terrain as usize;
                                let op = TerrainOp::new(kind, src.op, cell, src.anchor);
                                if self.spec.spells.push_cs_terrain_op(op) {
                                    if pareto.alt_terraform.is_some() && op_idx < MAX_CS_TERRAIN_OPS {
                                        if let Some(cs_arc) = self.cs_state.as_mut() {
                                            Arc::make_mut(cs_arc).cs_tf_alt_mask |= 1u8 << op_idx;
                                        }
                                    }
                                    if let Some(post_arc_m) = self.post.as_mut() {
                                        let post_m = Arc::make_mut(post_arc_m);
                                        if let Some(sp) = post_m.spells.as_deref_mut() {
                                            sp.terrains[ti] = cell;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if choice > CS_DISP_BASE_CHOICE
                    && ((choice - CS_DISP_BASE_CHOICE) as usize) < N_OFFSETS
                {
                    let k = choice - CS_DISP_BASE_CHOICE;
                    let src = cell;
                    if (src as usize) < NUM_CELLS {
                        let dst = MOVE_DEST[src as usize][k as usize];
                        if dst != NO_CELL && (dst as usize) < NUM_CELLS {
                            let extra_phi = self.pcb_extra_phi_drop();
                            let (combat_alive, used_chippers) = self
                                .cs_state
                                .as_deref()
                                .map_or((0, 0), |cs| (cs.combat_units_alive, cs.used_chippers));
                            // 1. Keep -> Chip if enemy is currently undamaged (`#1618 M4.2`).
                            let mut chipped_by: Option<u8> = None;
                            if let Some(post_arc) = self.post.as_mut() {
                                let post_m = Arc::make_mut(post_arc);
                                if post_m.damage_on(src) == 0 {
                                    if post_m.unit_dur_at(src).absorb_count() > 0 {
                                        if let Some(mvs) =
                                            Minions::apply_doom_chips_in_place(post_m, &[src])
                                        {
                                            for mv in mvs {
                                                match mv {
                                                    MinionsMove::Attack { from, .. }
                                                    | MinionsMove::AttackSplit { from, .. } => {
                                                        chipped_by = Some(from);
                                                    }
                                                    _ => {}
                                                }
                                            }
                                        }
                                    } else if let Some((chipper, exp_dmg)) =
                                        Self::find_best_keep_chipper(
                                            post_m,
                                            src,
                                            combat_alive,
                                            used_chippers,
                                        )
                                    {
                                        let mv = match exp_dmg {
                                            Some(d) => MinionsMove::AttackSplit {
                                                from: chipper,
                                                to: src,
                                                dmg: d,
                                            },
                                            None => MinionsMove::Attack {
                                                from: chipper,
                                                to: src,
                                            },
                                        };
                                        if Minions::is_legal(post_m, &mv) {
                                            *post_m = Minions::apply(post_m, &mv);
                                            chipped_by = Some(chipper);
                                        }
                                    }
                                }
                            }
                            // 2. Pick optimistic minimum-`Phi` Cat 2a card (`#1618 M5`).
                            let chosen_card = self.post.as_deref().and_then(|p| {
                                let ctx =
                                    self.eval_spell_ctx(p, &self.spec.spells, false, extra_phi)?;
                                Self::cheapest_cat2a_for_disp(
                                    p,
                                    &ctx,
                                    src,
                                    dist(src, dst),
                                    extra_phi,
                                )
                            });
                            if let Some(sid) = chosen_card {
                                let ci = sid.index() - SpellId::Stumble.index();
                                self.spec.spells.cat2a_cards[ci] =
                                    self.spec.spells.cat2a_cards[ci].saturating_add(1);
                                let _ = self.spec.spells.push_disp(EnemyDisp::new(src, dst));
                                // 3. Check Hook (f2) `WingClip` transition (`plain -> terrain`, `#1618 M3.3`)
                                //    and displace enemy in place on `self.post`.
                                let mut plain_to_terr = false;
                                let mut dmg_after = 0u16;
                                if let Some(post_arc) = self.post.as_mut() {
                                    let post_m = Arc::make_mut(post_arc);
                                    plain_to_terr = !has(post_m.water, src)
                                        && post_m.terrain_at(src).is_none()
                                        && post_m.terrain_at(dst).is_some();
                                    dmg_after = post_m.damage_on(src);
                                    post_m.displace_enemy_in_place(src as usize, dst as usize);
                                }
                                if let Some(cs_arc) = self.cs_state.as_mut() {
                                    let cs = Arc::make_mut(cs_arc);
                                    if let Some(f) = chipped_by {
                                        cs.used_chippers |= bit(f);
                                    }
                                    let orig = if cs.orig_of[src as usize] != NO_CELL {
                                        cs.orig_of[src as usize]
                                    } else {
                                        src
                                    };
                                    cs.orig_of[src as usize] = NO_CELL;
                                    cs.orig_of[dst as usize] = orig;
                                    cs.trail[orig as usize] |= bit(dst);
                                    if chipped_by.is_some() || cs.dmg_after_chip[orig as usize] == 0
                                    {
                                        cs.dmg_after_chip[orig as usize] = dmg_after;
                                    }
                                    let was_f2 = has(cs.hook_f2_eligible, src);
                                    cs.hook_f2_eligible &= !bit(src);
                                    if plain_to_terr || was_f2 {
                                        cs.hook_f2_eligible |= bit(dst);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Stage::PostCombatBoard => {
                self.apply_pcb_choice_inner(choice, cell);
            }
            Stage::EndDurations => {
                if choice == END_DUR_DONE_CHOICE {
                    self.enter_card_settlement();
                } else if (1..=10).contains(&choice) {
                    let spell = SpellId::from_u8(27 + (choice - 1)).expect("cat4a spell");
                    let ok = self.spec.spells.push_dur(DurCast::new(spell, cell));
                    debug_assert!(ok, "EndDurations exceeded MAX_DUR_CASTS");
                } else if choice == END_DUR_DRAIN_CHOICE {
                    let ok = self
                        .spec
                        .spells
                        .push_dur(DurCast::new(SpellId::Drain, NO_CELL));
                    debug_assert!(ok, "EndDurations exceeded MAX_DUR_CASTS");
                } else if (END_DUR_W5_BASE_CHOICE..END_DUR_W5_BASE_CHOICE + 5).contains(&choice) {
                    let spell =
                        SpellId::from_u8(38 + (choice - END_DUR_W5_BASE_CHOICE)).expect("w5 spell");
                    let ok = self.spec.spells.push_dur(DurCast::new(spell, cell));
                    debug_assert!(ok, "EndDurations exceeded MAX_DUR_CASTS");
                } else if choice == END_DUR_BLOCKADE_CHOICE {
                    let ok = self
                        .spec
                        .spells
                        .push_dur(DurCast::new(SpellId::Blockade, cell));
                    debug_assert!(ok, "EndDurations exceeded MAX_DUR_CASTS");
                } else if choice == END_DUR_DOOM_CHOICE {
                    let ok = self
                        .spec
                        .spells
                        .push_dur(DurCast::new(SpellId::ImpendingDoom, cell));
                    debug_assert!(ok, "EndDurations exceeded MAX_DUR_CASTS");
                } else if choice == END_DUR_NORMALIZE_CHOICE {
                    if let Some(post) = self.post.as_deref() {
                        if let Some(kind) = post.terrain_at(cell) {
                            let op = TerrainOp::new(kind, TERRAIN_OP_NORMALIZE, cell, NO_CELL);
                            let ok = self.spec.spells.push_end_terrain_op(op);
                            debug_assert!(ok, "EndDurations exceeded MAX_END_TERRAIN_OPS");
                        }
                    }
                } else if (END_DUR_TERRAIN_BASE_CHOICE
                    ..END_DUR_TERRAIN_BASE_CHOICE + NUM_TERRAINS as u8)
                    .contains(&choice)
                {
                    let ti = (choice - END_DUR_TERRAIN_BASE_CHOICE) as usize;
                    let kind = TerrainKind::ALL[ti];
                    let extra_phi = self.pcb_extra_phi_drop();
                    if let Some(post) = self.post.as_deref() {
                        if let Some(ctx) =
                            self.eval_spell_ctx(post, &self.spec.spells, false, extra_phi)
                        {
                            let mut terrains_after_norm = post.terrains();
                            let mut end_places: Vec<TerrainOp> = Vec::new();
                            for &op in self.spec.spells.end_terrain_ops_slice() {
                                if op.op == TERRAIN_OP_NORMALIZE {
                                    for t in &mut terrains_after_norm {
                                        if *t == op.dst {
                                            *t = NO_CELL;
                                        }
                                    }
                                } else {
                                    end_places.push(op);
                                }
                            }
                            let mut post_for_terr = post.clone();
                            if let Some(tsp) = post_for_terr.spells.as_deref_mut() {
                                tsp.terrains = terrains_after_norm;
                                for (tj, t) in tsp.terrains.iter_mut().enumerate() {
                                    if tj != ti
                                        && *t == cell
                                        && end_places.iter().any(|op| op.kind == tj as u8)
                                    {
                                        *t = NO_CELL;
                                    }
                                }
                            }
                            let phi_avail = if ctx.phi.can_use_well {
                                ctx.phi.phi_no.max(ctx.phi.phi_well)
                            } else {
                                ctx.phi.phi_no
                            };
                            let pareto = select_terrain_sources(
                                &post_for_terr,
                                kind,
                                cell,
                                &ctx.rem_hand,
                                phi_avail,
                                ctx.base_inf_mana,
                                ctx.phi.can_use_well,
                            );
                            if let Some(src) = pareto.primary {
                                let op_idx = self.spec.spells.n_end_terrain as usize;
                                let op = TerrainOp::new(kind, src.op, cell, src.anchor);
                                if self.spec.spells.push_end_terrain_op(op)
                                    && pareto.alt_terraform.is_some()
                                    && op_idx < MAX_END_TERRAIN_OPS
                                {
                                    let cs_arc = self.cs_state.get_or_insert_with(|| {
                                        Arc::new(CsState::from_post_combat(post, 0))
                                    });
                                    Arc::make_mut(cs_arc).end_tf_alt_mask |= 1u8 << op_idx;
                                }
                            }
                        }
                    }
                }
            }
            Stage::CardSettlement => match self.spell_phase {
                SPELL_PHASE_S0_ALT_CARD => {
                    if choice == SETTLE_ALT_CARD_CHOICE {
                        let sid = cell as usize;
                        if sid < 8 {
                            self.spec.spells.combat_cards[sid] =
                                self.spec.spells.combat_cards[sid].saturating_add(1);
                        } else if (8..=12).contains(&sid) {
                            self.spec.spells.cat2a_cards[sid - 8] =
                                self.spec.spells.cat2a_cards[sid - 8].saturating_add(1);
                        } else if (15..=19).contains(&sid) {
                            // Commit +1 MatchingSpell (`15..=18`) or `Terraform` (`19`) in `S0_ALT_CARD` (`#1621 M6`).
                            if let Some(cs_arc) = self.cs_state.as_mut() {
                                let cs = Arc::make_mut(cs_arc);
                                cs.terr_alt_committed[sid - 15] =
                                    cs.terr_alt_committed[sid - 15].saturating_add(1);
                            }
                        } else if (20..27).contains(&sid) {
                            self.spec.spells.pcb_cards[sid - 20] =
                                self.spec.spells.pcb_cards[sid - 20].saturating_add(1);
                        } else if sid == SpellId::Repeat.index() {
                            self.spec.spells.repeat_spent =
                                self.spec.spells.repeat_spent.saturating_add(1);
                        }
                    } else if choice == SETTLE_SKIP_OR_RANDOM_CHOICE {
                        let committed = self.committed_alt_counts();
                        let cands = self.enumerate_s0_alt_candidates();
                        if let Some((best_sp, best_pcb, _, best_delta)) =
                            cands.into_iter().find(|(_, _, av, _)| *av == committed)
                        {
                            if !self.finalize_s0_alt_candidate(
                                best_sp,
                                best_pcb.as_ref(),
                                best_delta,
                            ) {
                                self.invalid = true;
                            } else {
                                self.spell_phase = SPELL_PHASE_S1_WELL;
                            }
                        } else {
                            self.invalid = true;
                        }
                    }
                }
                SPELL_PHASE_S1_WELL => {
                    self.spec.spells.use_mana_well = u8::from(choice == SETTLE_USE_WELL_CHOICE);
                    self.spell_phase = SPELL_PHASE_S2_DEBT;
                }
                SPELL_PHASE_S2_DEBT => {
                    if choice == SETTLE_SKIP_OR_RANDOM_CHOICE {
                        self.spec.spells.settle_random = 1;
                        self.spell_phase = SPELL_PHASE_S3_OFFER;
                    } else if choice == SETTLE_DISCARD_CHOICE {
                        if let Some(spell) = SpellId::from_u8(cell) {
                            let ok = self.spec.spells.push_discard(spell);
                            debug_assert!(ok, "CardSettlement exceeded MAX_VOLUNTARY_DISCARDS");
                        }
                    }
                }
                SPELL_PHASE_S3_OFFER => {
                    if choice == SETTLE_PICK_OFFER_CHOICE {
                        let offered = self
                            .post
                            .as_deref()
                            .and_then(|p| p.spells.as_deref())
                            .and_then(|sp| sp.cold.offered);
                        self.spec.spells.pick_offer = match offered {
                            Some((a, _)) if a as u8 == cell => 1,
                            Some((_, b)) if b as u8 == cell => 2,
                            _ => 1,
                        };
                        self.spell_phase = SPELL_PHASE_DONE;
                    }
                }
                _ => {}
            },
            _ => {}
        }
        self.settle_inner(lazy_next);
    }

    /// Child state after taking `(choice, cell)` in a joint stage (`PostCombatBoard`, `EndDurations`,
    /// or `CardSettlement`).
    pub fn spell_child(&self, choice: u8, cell: u8) -> StepState {
        let mut c = self.child_raw(self.witness);
        c.apply_spell_choice(choice, cell, false);
        c
    }

    /// Pooled child state after taking `(choice, cell)` in a joint stage.
    pub(crate) fn spell_child_pooled(&self, choice: u8, cell: u8) -> PooledState {
        let mut c = self.child_raw_pooled(&self.witness);
        c.apply_spell_choice(choice, cell, true);
        c
    }

    /// Human-readable label for a `(choice, cell)` action in a joint stage.
    pub fn spell_step_label(&self, choice: u8, cell: u8) -> String {
        let cell_str = |c: u8| {
            let r = if self.flipped {
                rot(c as usize) as u8
            } else {
                c
            };
            cell_name(r)
        };
        match self.stage {
            Stage::PostCombatBoard => {
                if choice == PCB_DONE_CHOICE {
                    "pcb done".to_string()
                } else if (1..NUM_UNITS as u8).contains(&choice) {
                    let ch = Unit::from_index(choice)
                        .map_or('?', |u| self.base.buyable_stats(u).ch.to_ascii_uppercase());
                    format!("pcb {ch}@{}", cell_str(cell))
                } else if choice >= PCB_NECRO_BASE_CHOICE
                    && ((choice - PCB_NECRO_BASE_CHOICE) as usize) < N_OFFSETS
                {
                    let k = choice - PCB_NECRO_BASE_CHOICE;
                    let d = move_dest_opt(cell as usize, k).map_or(cell, |x| x as u8);
                    format!("pcb necro {}->{}", cell_str(cell), cell_str(d))
                } else {
                    format!("pcb({choice},{cell})")
                }
            }
            Stage::CombatSpells => {
                if choice == CS_DONE_CHOICE {
                    "cs done".to_string()
                } else if choice == CS_NORMALIZE_CHOICE {
                    format!("cs normalize {}", cell_str(cell))
                } else if (CS_RELOCATE_BASE_CHOICE..CS_RELOCATE_BASE_CHOICE + NUM_TERRAINS as u8)
                    .contains(&choice)
                {
                    let kind = TerrainKind::ALL[(choice - CS_RELOCATE_BASE_CHOICE) as usize];
                    format!("cs {}->{}", kind.name(), cell_str(cell))
                } else if choice > CS_DISP_BASE_CHOICE
                    && ((choice - CS_DISP_BASE_CHOICE) as usize) < N_OFFSETS
                {
                    let k = choice - CS_DISP_BASE_CHOICE;
                    let d = move_dest_opt(cell as usize, k).map_or(cell, |x| x as u8);
                    format!("cs disp {}->{}", cell_str(cell), cell_str(d))
                } else {
                    format!("combat_spell({choice},{cell})")
                }
            }
            Stage::EndDurations => {
                if choice == END_DUR_DONE_CHOICE {
                    "end_durs done".to_string()
                } else if choice == END_DUR_DRAIN_CHOICE {
                    "cast drain".to_string()
                } else if (1..=10).contains(&choice) {
                    let name = SpellId::from_u8(27 + (choice - 1))
                        .map_or("?", SpellId::name);
                    format!("cast {name} {}", cell_str(cell))
                } else if (END_DUR_W5_BASE_CHOICE..END_DUR_W5_BASE_CHOICE + 5).contains(&choice) {
                    let name = SpellId::from_u8(38 + (choice - END_DUR_W5_BASE_CHOICE))
                        .map_or("?", SpellId::name);
                    format!("cast {name} {}", cell_str(cell))
                } else if choice == END_DUR_BLOCKADE_CHOICE {
                    format!("cast blockade {}", cell_str(cell))
                } else if choice == END_DUR_NORMALIZE_CHOICE {
                    format!("cast normalize {}", cell_str(cell))
                } else if (END_DUR_TERRAIN_BASE_CHOICE
                    ..END_DUR_TERRAIN_BASE_CHOICE + NUM_TERRAINS as u8)
                    .contains(&choice)
                {
                    let kind = TerrainKind::ALL[(choice - END_DUR_TERRAIN_BASE_CHOICE) as usize];
                    format!("terrain {}@{}", kind.name(), cell_str(cell))
                } else if choice == END_DUR_DOOM_CHOICE {
                    format!("cast impending_doom {}", cell_str(cell))
                } else {
                    format!("end_dur({choice},{cell})")
                }
            }
            Stage::CardSettlement => match choice {
                SETTLE_USE_WELL_CHOICE => "cast mana_well".to_string(),
                SETTLE_SKIP_OR_RANDOM_CHOICE => {
                    if self.spell_phase == SPELL_PHASE_S0_ALT_CARD {
                        "pcb alt finalize".to_string()
                    } else if self.spell_phase == SPELL_PHASE_S1_WELL {
                        "skip mana_well".to_string()
                    } else {
                        "settle debt random".to_string()
                    }
                }
                SETTLE_DISCARD_CHOICE => {
                    let name = SpellId::from_u8(cell).map_or("?", SpellId::name);
                    format!("discard {name}")
                }
                SETTLE_PICK_OFFER_CHOICE => {
                    let name = SpellId::from_u8(cell).map_or("?", SpellId::name);
                    format!("pick {name}")
                }
                SETTLE_ALT_CARD_CHOICE => {
                    let name = SpellId::from_u8(cell).map_or("?", SpellId::name);
                    format!("pcb alt {name}")
                }
                _ => format!("settle({choice},{cell})"),
            },
            _ => String::new(),
        }
    }

    /// Debug: describe why this state has no options.
    pub fn debug_dead(&self) -> String {
        let w_ok = self.stage == Stage::Moves && attack_part(&self.base, &self.witness).is_some();
        let mism = self.friends[..self.idx.min(self.friends.len())]
            .iter()
            .filter(|&&f| self.spec.moves[f as usize] != self.witness.moves[f as usize])
            .count();
        let tmism = (0..NUM_CELLS)
            .filter(|&c| self.spec.targets[c] != self.witness.targets[c])
            .count();
        let c = self.friends.get(self.idx).copied().unwrap_or(0);
        let mut extra = String::new();
        if self.stage == Stage::Moves {
            for &f in &self.friends[..self.idx] {
                let k = self.spec.moves[f as usize];
                if move_dest_opt(f as usize, k) == Some(c as usize) {
                    extra += &format!(
                        " claimant {f} {:?} k{k} w_k{}",
                        self.base.piece_at(f),
                        self.witness.moves[f as usize]
                    );
                }
            }
            let r = realize(&self.base, &self.witness);
            extra += &format!(
                " | w acts {:?} fid {:?}",
                r.actions
                    .iter()
                    .filter(|a| matches!(a, MinionsMove::Move{to, ..} if *to == c)
                        || matches!(a, MinionsMove::Move{from, ..} if *from == c))
                    .collect::<Vec<_>>(),
                (
                    r.fidelity.declared_moves,
                    r.fidelity.done_moves,
                    r.fidelity.declared_kills,
                    r.fidelity.done_kills
                )
            );
        }
        format!(
            "stage {:?} idx {} friends {} witness_realizes {} next_w {:?} move_mismatch {} target_mismatch {} next claimed {} can_move {} unit {:?}",
            self.stage, self.idx, self.friends.len(), w_ok,
            (self.stage == Stage::Moves).then(|| self.witness.moves[c as usize]),
            mism, tmism, has(self.claimed, c), self.base.can_move_piece(c), self.base.piece_at(c),
        ) + &extra
    }

    /// Whether the side to move at this node differs from `other`'s.
    pub fn mover_flipped_vs(&self, other: &StepState) -> bool {
        self.flipped != other.flipped
    }

    // ── Fates ────────────────────────────────────────────────────────────────

    #[cfg(test)]
    fn fate_options(&self, wit: &TurnSpec, oracle: Option<Oracle>) -> (Vec<u8>, Vec<TurnSpec>) {
        let (o, w) = self.fate_options_at(
            self.enemies[self.idx],
            self.allow_exile,
            wit,
            oracle,
            None,
            None,
        );
        (o.to_vec(), w)
    }

    /// Verify a complete `(Fates, CombatMoves)` (when `for_pcb`) or complete `(Fates, Moves)`
    /// (when `!for_pcb`) declaration using the exact same solver cascade as `finish_combat_for_pcb` /
    /// `finish_moves`, guaranteeing that no option which immediately settles into combat completion
    /// is ever offered lazily or unrealizably.
    fn verify_complete_combat_spec(
        &self,
        spec: &TurnSpec,
        allow_exile: bool,
        for_pcb: bool,
    ) -> Option<TurnSpec> {
        let (combat_mask, _, _, _) = if for_pcb {
            combat_core_masks(&self.base, spec)
        } else {
            (side_bb(&self.base, 0), 0, 0, false)
        };
        let mut fc_spec = *spec;
        fc_spec.spawns = [0; NUM_CELLS];
        fc_spec.spells = SpellTurnSpec::EMPTY;
        if for_pcb {
            fc_spec.spells.pcb_mode = 1;
            for f in cells(side_bb(&self.base, 0) & !combat_mask) {
                fc_spec.moves[f as usize] = 0;
            }
        }
        let has_spells = has_spell_combat_assist(&self.base);
        let has_w5_trigger = self.base.has_any_enemy_w5_trigger();
        let clearable_masks = self.base.terrain_clear_info().clearable_masks;

        if !has_w5_trigger {
            if for_pcb {
                if attack_part_combat_only(&self.base, &fc_spec, allow_exile).is_ok() {
                    return Some(fc_spec);
                }
            } else if attack_part_exile(&self.base, &fc_spec, allow_exile).is_some() {
                return Some(fc_spec);
            }
        }
        if has_spells {
            let mut fixes: Vec<Fix> = Vec::new();
            for e in cells(side_bb(&self.base, 1)) {
                fixes.push(Fix::Fate {
                    cell: e,
                    t: fc_spec.targets[e as usize],
                });
            }
            for f in cells(side_bb(&self.base, 0)) {
                let k = match fc_spec.moves[f as usize] {
                    NO_MOVE => 0,
                    k => k,
                };
                fixes.push(Fix::Move { cell: f, k });
            }
            if let SatResult::Witness(w, order) =
                spell_sat_complete(&self.base, &fixes, allow_exile)
            {
                if sat_verify(&self.base, &w, &order).is_ok() {
                    return Some(w);
                }
            }
        }
        if has_w5_trigger {
            if for_pcb {
                if attack_part_combat_only(&self.base, &fc_spec, allow_exile).is_ok() {
                    return Some(fc_spec);
                }
            } else if attack_part_exile(&self.base, &fc_spec, allow_exile).is_some() {
                return Some(fc_spec);
            }
        }
        if clearable_masks > 1 && !in_terrain_solve() {
            let fated: Vec<u8> = cells(side_bb(&self.base, 1)).collect();
            let moved: Vec<u8> = cells(combat_mask).collect();
            let bk = self.base.base_key();
            let oh = self.base.obs_hash();
            let accepted = matches!(
                decide_with_terrain_cached(
                    &self.base,
                    bk,
                    oh,
                    &fc_spec,
                    &fated,
                    &moved,
                    allow_exile,
                ),
                TerrainCombatVerdict::Accept { .. }
            );
            if accepted {
                return Some(fc_spec);
            }
        }
        None
    }

    fn fate_options_at(
        &self,
        e: u8,
        allow_exile: bool,
        wit: &TurnSpec,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
        mut node_ctx: Option<&mut NodeOptCtx>,
    ) -> (OptList, Vec<TurnSpec>) {
        let mut lg = CandLogLocal::begin();
        let (_, _t) = self.base.piece_at(e).expect("enemy");
        // The current witness's own fate for `e` is always completable (the
        // witness itself). It is usually "stay", but an exact-search witness
        // may kill an undecided enemy to open a path.
        let own = wit.targets[e as usize];
        let mut out = OptList::new();
        out.push(own);
        let mut ws = wit_vec(if same.is_some() { 0 } else { 3 });
        if let Some(m) = same {
            m.same |= 1;
        } else {
            ws.push(*wit);
        }
        // (2026-11-12) the witness's cached end position: options answered by appending actions (`STEPS_INC=1`)
        let clearable_masks = self.base.terrain_clear_info().clearable_masks;
        let spell_assist = has_spell_combat_assist(&self.base);
        let disable_inc =
            clearable_masks > 1 || spell_assist || self.base.has_any_enemy_w5_trigger();
        let is_last_fate = self.idx + 1 == self.enemies.len();
        let use_pcb = self.use_pcb();
        let same_wit_ptr = ptr_eq(wit, &self.witness);
        let ictx_fallback: Option<Cow<'_, MinionsState>> =
            if disable_inc || !inc_on() || is_pending(wit) {
                None
            } else if nodectx_on() && same_wit_ptr && self.ictx.is_some() {
                tally_add(TALLY_NODECTX + 3, 1);
                self.ictx.as_deref().map(Cow::Borrowed)
            } else if same_wit_ptr {
                if let Some(nc) = node_ctx.as_deref_mut() {
                    if !nc.ictx_loaded {
                        nc.ictx_loaded = true;
                        nc.ictx = ctx_of(&self.base, wit);
                    }
                    None
                } else {
                    ctx_of(&self.base, wit).map(Cow::Owned)
                }
            } else {
                ctx_of(&self.base, wit).map(Cow::Owned)
            };
        let has_ictx = !disable_inc
            && (ictx_fallback.is_some()
                || (same_wit_ptr && node_ctx.as_deref().is_some_and(|nc| nc.ictx.is_some())));
        if inc_on() && !has_ictx {
            tally_add(TALLY_INC + 7, 1);
        }
        lg.mark();
        lg.add(own, CL_OWN);
        let mut fated_buf = [0u8; NUM_CELLS];
        let fated_slice: &[u8] = if e == self.enemies[self.idx] {
            &self.enemies[..=self.idx]
        } else {
            fated_buf[..self.idx].copy_from_slice(&self.enemies[..self.idx]);
            fated_buf[self.idx] = e;
            &fated_buf[..=self.idx]
        };
        let t_st = self.base.effective_stats_at(e);
        let can_unsummon = self.base.can_enemy_have_unsummon_fate(e);
        for v in [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON] {
            if v == own || (v == TARGET_UNSUMMON && !can_unsummon) {
                continue;
            }
            if v == TARGET_KILL
                && t_st.necromancer
                && self.base.scores[0] + 1 < self.base.points_to_win
            {
                continue;
            }
            match oracle.map_or(Known::Nothing, |f| f(v)) {
                Known::Refuted => {
                    lg.add(v, CL_NOGOOD);
                    continue;
                }
                Known::Witness(w) => {
                    out.push(v);
                    ws.push(w);
                    lg.add(v, CL_POOL);
                    continue;
                }
                Known::Nothing => {}
            }
            if has_ictx {
                let tried = if let Some(end) = ictx_fallback.as_deref() {
                    if same_wit_ptr {
                        if let Some(nc) = node_ctx.as_deref_mut() {
                            let fctx =
                                nc.fate_ctx.get_or_insert_with(|| FateTryCtx::new(wit, end));
                            fctx.fate_try(wit, end, e, v)
                        } else {
                            fate_try(wit, end, e, v)
                        }
                    } else {
                        fate_try(wit, end, e, v)
                    }
                } else if let Some(nc) = node_ctx.as_deref_mut() {
                    if let Some(end) = nc.ictx.as_ref() {
                        let fctx = nc.fate_ctx.get_or_insert_with(|| FateTryCtx::new(wit, end));
                        fctx.fate_try(wit, end, e, v)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((w2, e2)) = tried {
                    if !nodectx_on() {
                        ctx_record(&self.base, &w2, e2);
                    }
                    out.push(v);
                    ws.push(w2);
                    lg.add(v, CL_FAST);
                    continue;
                }
                tally_add(TALLY_INC + 5, 1);
            }
            let mut spec = self.spec;
            spec.targets[e as usize] = v;
            let will_finish_combat = is_last_fate
                && if use_pcb {
                    combat_core_masks(&self.base, &spec).0 == 0
                } else {
                    self.friends.is_empty()
                };
            if will_finish_combat {
                if let Some(w) = self.verify_complete_combat_spec(&spec, allow_exile, use_pcb) {
                    out.push(v);
                    ws.push(w);
                    lg.add(v, CL_EXACT_OK);
                } else {
                    lg.add(v, CL_EXACT_NO);
                }
                continue;
            }
            if defer_level() >= 2 && !t_st.necromancer {
                out.push(v);
                ws.push(pending(spec));
                lg.add(v, CL_PENDING);
                continue;
            }
            if fate_disprove_on() && !t_st.necromancer && clearable_masks <= 1 && !spell_assist {
                if disprove_spec_exile(&self.base, &spec, fated_slice, &[], allow_exile).is_some()
                {
                    lg.add(v, CL_RELAXED);
                    continue;
                }
                if (lazy_witness() || defer_level() > 0) && !legal_eager() {
                    out.push(v);
                    ws.push(pending(spec));
                    lg.add(v, CL_PENDING);
                    continue;
                }
            }
            // With the unfated enemies treated as removable the relaxation is
            // a necessary condition; check it before `known_realizable` so
            // relaxed-infeasible candidates skip `attack_part_fast` completely.
            let open = self.enemies[self.idx..]
                .iter()
                .fold(0, |b, &x| b | bit(x))
                & !bit(e);
            if clearable_masks <= 1
                && !spell_assist
                && !relaxed_feasible_exile(&self.base, &spec, &[], open, allow_exile)
            {
                lg.add(v, CL_RELAXED);
                continue; // necessary even with the unfated enemies removable
            }
            let mut cand = *wit;
            cand.targets[e as usize] = v;
            if defer_level() == 0 && !spell_assist && known_realizable(&self.base, &cand) {
                out.push(v);
                ws.push(cand);
                lg.add(v, CL_FAST);
                continue;
            }
            // (2026-11-12) the polynomial three-verdict decision (`STEPS_LEGAL=1`) in place of the searches below;
            // undecided falls through to them. Always consult `legal_check_exile` for necromancer kills when
            // `legal_on()` so winning turns are resolved directly instead of hitting `Exact::Unknown`.
            if legal_eager() || (legal_on() && t_st.necromancer && v == TARGET_KILL) {
                match combat_check_exile(&self.base, &spec, fated_slice, &[], allow_exile) {
                    Some(Ok((w, path))) => {
                        exact_cache_put(&self.base, &w, &path);
                        out.push(v);
                        ws.push(w);
                        lg.add(v, CL_BUILT);
                        continue;
                    }
                    Some(Err(_)) if !spell_assist => {
                        lg.add(v, CL_RELAXED);
                        continue;
                    }
                    _ => {}
                }
            }
            if defer_level() > 0 && !t_st.necromancer {
                out.push(v);
                ws.push(pending(spec));
                lg.add(v, CL_PENDING);
                continue;
            }
            if !(skip_build() && lazy_witness() && !t_st.necromancer)
                && clearable_masks <= 1
                && !spell_assist
                && relaxed_feasible_exile(&self.base, &spec, &[], 0, allow_exile)
            {
                if let Some(w) = build_witness_exile(&self.base, &spec, &[], allow_exile) {
                    out.push(v);
                    ws.push(w);
                    lg.add(v, CL_BUILT);
                    continue;
                }
            }
            // Deferred to the child's first expansion, except the
            // necromancer's fate (a kill must realize on the spot).
            if lazy_witness() && !t_st.necromancer {
                out.push(v);
                ws.push(pending(spec));
                lg.add(v, CL_PENDING);
                continue;
            }
            let fated = self.enemies[..self.idx]
                .iter()
                .fold(bit(e), |b, &x| b | bit(x));
            let t0 = Instant::now();
            let r = exact_realize_exile(
                &self.base,
                &spec,
                0,
                fated,
                exact_budget(),
                allow_exile,
            );
            exact_site(0, t0);
            match r {
                Exact::Found(w, _) => {
                    out.push(v);
                    ws.push(w);
                    lg.add(v, CL_EXACT_OK);
                }
                Exact::Impossible => lg.add(v, CL_EXACT_NO),
                Exact::Unknown => {
                    let mut handled = false;
                    if !legal_eager() && !(legal_on() && t_st.necromancer && v == TARGET_KILL) {
                        match combat_check_exile(&self.base, &spec, fated_slice, &[], allow_exile) {
                            Some(Ok((w, path))) => {
                                exact_cache_put(&self.base, &w, &path);
                                out.push(v);
                                ws.push(w);
                                lg.add(v, CL_EXACT_OK);
                                handled = true;
                            }
                            Some(Err(_)) if !spell_assist => {
                                lg.add(v, CL_EXACT_NO);
                                handled = true;
                            }
                            _ => {}
                        }
                    }
                    if !handled && spell_assist {
                        let mut fixes: Vec<Fix> = Vec::with_capacity(fated_slice.len());
                        for &fe in fated_slice {
                            fixes.push(Fix::Fate {
                                cell: fe,
                                t: spec.targets[fe as usize],
                            });
                        }
                        match spell_sat_complete(&self.base, &fixes, allow_exile) {
                            SatResult::Witness(w, order)
                                if sat_verify(&self.base, &w, &order).is_ok() =>
                            {
                                out.push(v);
                                ws.push(w);
                                lg.add(v, CL_EXACT_OK);
                                handled = true;
                            }
                            SatResult::Refuted(_)
                                if clearable_masks <= 1 && !has_disp_spells(&self.base) =>
                            {
                                lg.add(v, CL_EXACT_NO);
                                handled = true;
                            }
                            _ => {}
                        }
                    }
                    if !handled {
                        out.push(v);
                        ws.push(pending(spec));
                        lg.add(v, CL_PENDING);
                    }
                }
            }
        }
        (out, ws)
    }

    /// Lean-verified (`CombatSplit.lean`) combat-relevant move split for `Stage::Moves`.
    /// Returns `(combat_mask, open_combat, committed_dests, undecided_bb)`:
    /// - `combat_mask`: seed `C₀` (any friend able to reach an attack hex on `removal`,
    ///   respecting `lumbering` and `range`) closed under dynamic displacement
    ///   (`u ∈ C` already decided with `dest(u) == orig(v)` promotes `v` into `C`).
    /// - `open_combat`: undecided friends in `combat_mask` (`!= 0` => Phase 2a, `== 0` => Phase 2b).
    /// - `committed_dests`: final hexes claimed by already-decided friends (`claimed | stayers`).
    /// - `undecided_bb`: origin cells of undecided friends.
    pub(crate) fn combat_move_masks(&self) -> (Bb, Bb, Bb, Bb) {
        debug_assert_eq!(self.stage, Stage::Moves);
        let enemies = side_bb(&self.base, 1);
        let staying_enemies = byte_mask(&self.spec.targets, TARGET_STAY, TARGET_STAY) & enemies;
        let removal = byte_mask(&self.spec.targets, TARGET_KILL, TARGET_UNSUMMON) & enemies;
        let clearable_masks = self.base.terrain_clear_info().clearable_masks;
        let seed_targets = combat_seed_targets(&self.base, staying_enemies, removal);
        let mut all_friends: Bb = 0;
        let mut combat: Bb = 0;
        let mut atk_hexes = [0 as Bb; NUM_CELLS];
        if seed_targets != 0 {
            let dil1 = dilate(seed_targets);
            for &c in &self.friends {
                all_friends |= bit(c);
                let _ = self.base.piece_at(c).expect("friend");
                let st = self.base.unsticky_stats_at(c);
                let atk_from = if st.lumbering || !self.base.can_move_piece(c) {
                    bit(c)
                } else {
                    let pass = un_clearable_passable_bb_for_stats(
                        &self.base,
                        &st,
                        staying_enemies,
                        clearable_masks,
                    );
                    reachable(bit(c), st.speed, pass)
                };
                let zone = if st.range <= 1 {
                    dil1
                } else {
                    reachable(seed_targets, st.range, FULL)
                };
                let ah = atk_from & zone;
                if ah != 0 {
                    combat |= bit(c);
                    atk_hexes[c as usize] = ah;
                }
            }
        } else {
            for &c in &self.friends {
                all_friends |= bit(c);
            }
        }
        // Dynamic displacement closure (`no_combat_onto_noncombat` in CombatSplit.lean):
        // if a decided unit in `combat` ends on another friend's origin (or exiles after
        // attacking from a hex in `atk_hexes[f]`), promote that friend into `combat`.
        let mut stayers: Bb = 0;
        for &f in &self.friends[..self.idx] {
            if self.spec.moves[f as usize] == 0 {
                stayers |= bit(f);
            }
        }
        if combat != 0 {
            loop {
                let mut added: Bb = 0;
                for &f in &self.friends[..self.idx] {
                    if !has(combat, f) {
                        continue;
                    }
                    let k = self.spec.moves[f as usize];
                    if k == MOVE_EXILE {
                        added |= all_friends & atk_hexes[f as usize] & !combat;
                    } else {
                        let d = if k == NO_MOVE || k == 0 {
                            f
                        } else {
                            move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
                        };
                        if d != NO_CELL && has(all_friends, d) && !has(combat, d) {
                            added |= bit(d);
                        }
                    }
                }
                if added == 0 {
                    break;
                }
                combat |= added;
            }
        }
        let mut undecided_bb: Bb = 0;
        for &f in &self.friends[self.idx..] {
            undecided_bb |= bit(f);
        }
        let committed_dests = self.claimed | stayers;
        (combat, undecided_bb & combat, committed_dests, undecided_bb)
    }
}

/// Compute `(combat_mask, committed_combat_dests, staying_enemies, has_necro_kill)`
/// for a complete `TurnSpec` over `base`:
/// - `combat_mask`: seed `C₀` (friends able to reach an attack hex on declared removals)
///   closed under dynamic displacement (`f ∈ combat` with `dest(f) == orig(g)` promotes `g`).
/// - `committed_combat_dests`: union of `dest(f)` over all `f ∈ combat_mask`.
/// - `staying_enemies`: bitboard of enemy units with `TARGET_STAY`.
/// - `has_necro_kill`: true if any declared removal targets an enemy necromancer.
/// Seed target bitboard for `combat_move_masks` and `combat_core_masks`:
/// - All enemies declared `TARGET_KILL | TARGET_UNSUMMON`.
/// - Wave 5 (`#1620 M3.3`): `TARGET_STAY` enemies holding `Sticky + Undying` (poppers stay in `C`).
/// - Wave 6 Hook (e) (`#1618 M4.1`): when hand holds an affordable Cat 2a spell, chippable
///   non-Necro `TARGET_STAY` enemy minions (so walkers moving to chip promote into `C`).
#[inline]
fn combat_seed_targets(base: &MinionsState, staying_enemies: Bb, removal: Bb) -> Bb {
    let mut seed = removal;
    if base.spells_enabled && staying_enemies != 0 {
        let cat2a_chip = has_affordable_cat2a(base);
        if let Some(sp) = base.spells.as_deref() {
            // Wave 4 `Cleave`: attacking a `TARGET_STAY` enemy adjacent to a `TARGET_KILL` enemy
            // splashes 2 damage onto the killed enemy, so attackers of adjacent staying enemies
            // must be promoted into `C`!
            if removal != 0
                && (sp.cold.active_mask & SpellId::Cleave.bit()) != 0
                && sp.cold.hands[base.side as usize][SpellId::Cleave.index()] > 0
            {
                seed |= staying_enemies & dilate(removal);
            }
            for e in cells(staying_enemies) {
                let dur = sp.unit_durs[e as usize];
                if dur.has_sticky() && dur.has_undying() {
                    seed |= bit(e);
                    continue;
                }
                if cat2a_chip
                    && base.damage_on(e) == 0
                    && base
                        .piece_at(e)
                        .is_some_and(|(sd, u)| !base.stats_for(sd, u).necromancer)
                {
                    let est = base.effective_stats_at(e);
                    if est.defense >= 2 || dur.absorb_count() > 0 {
                        seed |= bit(e);
                    }
                }
            }
        }
    }
    seed
}

pub(crate) fn combat_core_masks(base: &MinionsState, spec: &TurnSpec) -> (Bb, Bb, Bb, bool) {
    let enemies = side_bb(base, 1);
    let staying_enemies = byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY) & enemies;
    let removal = byte_mask(&spec.targets, TARGET_KILL, TARGET_UNSUMMON) & enemies;
    let has_necro_kill = cells(removal)
        .any(|e| base.piece_at(e).is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer));
    let clearable_masks = terrain_clear_masks(base);
    let seed_targets = combat_seed_targets(base, staying_enemies, removal);
    let all_friends = side_bb(base, 0);
    let mut combat: Bb = 0;
    let mut atk_hexes = [0 as Bb; NUM_CELLS];
    if seed_targets != 0 {
        let dil1 = dilate(seed_targets);
        for c in cells(all_friends) {
            let _ = base.piece_at(c).expect("friend");
            let st = base.unsticky_stats_at(c);
            let atk_from = if st.lumbering || !base.can_move_piece(c) {
                bit(c)
            } else {
                let pass = un_clearable_passable_bb_for_stats(
                    base,
                    &st,
                    staying_enemies,
                    clearable_masks,
                );
                reachable(bit(c), st.speed, pass)
            };
            let zone = if st.range <= 1 {
                dil1
            } else {
                reachable(seed_targets, st.range, FULL)
            };
            let ah = atk_from & zone;
            if ah != 0 {
                combat |= bit(c);
                atk_hexes[c as usize] = ah;
            }
        }
    }
    if combat != 0 {
        loop {
            let mut added: Bb = 0;
            for f in cells(combat) {
                let k = spec.moves[f as usize];
                if k == MOVE_EXILE {
                    added |= all_friends & atk_hexes[f as usize] & !combat;
                } else {
                    let d = if k == NO_MOVE || k == 0 {
                        f
                    } else if (k as usize) < N_OFFSETS {
                        MOVE_DEST[f as usize][k as usize]
                    } else {
                        NO_CELL
                    };
                    if d != NO_CELL && has(all_friends, d) && !has(combat, d) {
                        added |= bit(d);
                    }
                }
            }
            if added == 0 {
                break;
            }
            combat |= added;
        }
    }
    let mut committed_combat_dests: Bb = 0;
    for f in cells(combat) {
        let k = spec.moves[f as usize];
        let d = if k == NO_MOVE || k == 0 {
            f
        } else if (k as usize) < N_OFFSETS {
            MOVE_DEST[f as usize][k as usize]
        } else {
            NO_CELL
        };
        if d != NO_CELL {
            committed_combat_dests |= bit(d);
        }
    }
    (combat, committed_combat_dests, staying_enemies, has_necro_kill)
}

/// Apply the non-combat move assignments in `spec` (all friends outside `combat_mask`)
/// directly on top of `fc_post` (the post-attack `PHASE_SPAWN` state for `(Fates, CombatMoves)`
/// with all non-combat friends staying).
/// Supports arbitrary acyclic paths and valid cycles (`2..=MAX_CYCLE`) in O(#nc_friends),
/// producing a `MinionsState` bit-exact with `attack_part_fast(base, spec)`.
/// Returns `None` if `fc_post` is not an in-progress `PHASE_SPAWN` state or any non-combat
/// move is illegal (collides with `committed_combat_dests | staying_enemies`, duplicate dest,
/// unreachable, or cycle length > `MAX_CYCLE`).
pub(crate) fn apply_noncombat_moves_on_fc_post(
    base: &MinionsState,
    fc_post: &MinionsState,
    spec: &TurnSpec,
    combat_mask: Bb,
    committed_combat_dests: Bb,
    staying_enemies: Bb,
) -> Option<MinionsState> {
    if base.winner != 0
        || fc_post.winner != 0
        || fc_post.side != 0
        || fc_post.phase != PHASE_SPAWN
    {
        return None;
    }
    let nc_friends = side_bb(base, 0) & !combat_mask;
    let blocked = committed_combat_dests | staying_enemies;
    let mut seen_dest: Bb = 0;
    let mut moving_origins: Bb = 0;
    let mut moving_dests: Bb = 0;
    let mut dest_of = [NO_CELL; NUM_CELLS];
    let mut movers = [(0u8, 0u8); NUM_CELLS];
    let mut nm = 0usize;
    let mut exiles: Bb = 0;
    let mut n_exiles = 0u32;
    for f in cells(nc_friends) {
        let k = spec.moves[f as usize];
        if k == MOVE_EXILE {
            if !base.can_exile_piece(f) {
                return None;
            }
            exiles |= bit(f);
            n_exiles += 1;
            continue;
        }
        let d = if k == NO_MOVE || k == 0 {
            f
        } else if let Some(dst) = move_dest_opt(f as usize, k) {
            dst as u8
        } else {
            return None;
        };
        if has(blocked, d) || has(seen_dest, d) {
            return None;
        }
        seen_dest |= bit(d);
        if d != f {
            if !fc_post.can_move_piece(f) {
                return None;
            }
            let _ = fc_post.piece_at(f)?;
            let st = fc_post.effective_stats_at(f);
            let pass = fc_post.passable_bb_for_stats(&st, staying_enemies);
            if !has(reachable(bit(f), st.speed, pass), d) {
                return None;
            }
            moving_origins |= bit(f);
            moving_dests |= bit(d);
            dest_of[f as usize] = d;
            movers[nm] = (f, d);
            nm += 1;
        }
    }
    let mut n_actions = nm as u32;
    if moving_origins & moving_dests != 0 {
        let mut left = moving_origins;
        let mut visited: Bb = 0;
        while left != 0 {
            let start = left.trailing_zeros() as u8;
            let mut cur = start;
            let mut path_mask: Bb = 0;
            let mut path_cells = [0u8; NUM_CELLS];
            let mut plen = 0usize;
            while has(moving_origins, cur) && !has(visited, cur) {
                if has(path_mask, cur) {
                    let cyc_start = path_cells[..plen].iter().position(|&c| c == cur)?;
                    let cyc_len = plen - cyc_start;
                    if !(2..=MAX_CYCLE).contains(&cyc_len) {
                        return None;
                    }
                    n_actions -= (cyc_len - 1) as u32;
                    break;
                }
                path_mask |= bit(cur);
                path_cells[plen] = cur;
                plen += 1;
                cur = dest_of[cur as usize];
            }
            visited |= path_mask;
            left &= !path_mask;
        }
    }
    let mut s = fc_post.clone();
    for f in cells(exiles) {
        debug_assert_eq!(fc_post.cells[f as usize], base.cells[f as usize]);
        s.exile_cell_in_place(f);
    }
    for &(f, _) in &movers[..nm] {
        debug_assert_eq!(fc_post.cells[f as usize], base.cells[f as usize]);
        s.cells[f as usize] = 0;
        s.pstate[f as usize] = 0;
    }
    for &(f, d) in &movers[..nm] {
        debug_assert_eq!(s.cells[d as usize], 0);
        s.cells[d as usize] = fc_post.cells[f as usize];
        s.pstate[d as usize] = fc_post.pstate[f as usize] | MOVED;
    }
    move_spell_cells_batch(&mut s, fc_post, &movers[..nm]);
    s.ply += n_actions + n_exiles;
    Some(s)
}

impl StepState {

    /// Check-free Phase 2b (`NonCombatMoves`) move options certified by `CombatSplit.lean`:
    /// requires `open_combat == 0`, `committed_dests & undecided_bb == 0`, and a resolved witness.
    /// Returns `None` only on the rare case where a candidate lands on an uncommitted friend `w`
    /// that needs a >=3-unit displacement chain (caller falls back to `options_of`).
    #[cfg(test)]
    pub(crate) fn noncombat_move_options(
        &self,
        c: u8,
        committed_dests: Bb,
        undecided_bb: Bb,
        same: Option<&mut SparseOut>,
    ) -> Option<(Vec<u8>, Vec<TurnSpec>)> {
        self.noncombat_move_options_opt(c, self.allow_exile, committed_dests, undecided_bb, same)
            .map(|(o, w)| (o.to_vec(), w))
    }

    /// Stack-[`OptList`] variant of [`Self::noncombat_move_options`] with explicit `allow_exile`.
    pub(crate) fn noncombat_move_options_opt(
        &self,
        c: u8,
        allow_exile: bool,
        committed_dests: Bb,
        undecided_bb: Bb,
        same: Option<&mut SparseOut>,
    ) -> Option<(OptList, Vec<TurnSpec>)> {
        let wit = self.witness();
        if is_pending(wit) {
            return None;
        }
        if self.base.terrain_clear_info().clearable_masks > 1
            || has_spell_combat_assist(&self.base)
        {
            return None;
        }
        let enemies = side_bb(&self.base, 1);
        let staying_enemies = byte_mask(&self.spec.targets, TARGET_STAY, TARGET_STAY) & enemies;
        let removal = byte_mask(&self.spec.targets, TARGET_KILL, TARGET_UNSUMMON) & enemies;
        // `#1620 M3.3`: if an adjacent staying enemy has `Sticky + Undying`, whether `c` un-freezes
        // depends on whether combat popped `Undying` — fall back to exact `options_of`.
        if self.base.spells_enabled {
            if let Some(sp) = self.base.spells.as_deref() {
                for e in cells(dilate(bit(c)) & staying_enemies) {
                    let dur = sp.unit_durs[e as usize];
                    if dur.has_sticky() && dur.has_undying() {
                        return None;
                    }
                }
            }
        }
        // On necromancer-kill turns, post-win declarations can include unreachable/colliding
        // witness moves; fall back to standard `options_of` to preserve exact option parity.
        for e in cells(removal) {
            if matches!(self.base.piece_at(e), Some((_, Unit::NECROMANCER))) {
                return None;
            }
        }
        let _ = self.base.piece_at(c).expect("friend");
        let st = self.base.post_fates_move_stats_at(c, staying_enemies);
        let pass = self.base.passable_bb_for_stats(&st, staying_enemies);
        let reach = if self.base.can_move_piece(c) {
            reachable(bit(c), st.speed, pass)
        } else {
            bit(c)
        };
        let other_uncomm = undecided_bb & !bit(c);
        // Check if `wit` is already a null completion for all other undecided friends and spawns:
        // then every non-colliding choice's witness is literally `wit` with `moves[c] = k` (`SAME_WIT`),
        // avoiding TurnSpec copies and 300-byte witness diffs in `prep_finish`.
        let own_is_null = wit.spawns == [0; NUM_CELLS]
            && cells(other_uncomm).all(|w| {
                let m = wit.moves[w as usize];
                m == 0 || m == NO_MOVE
            });
        // Lazily materialize null completion outside `C ∪ M` (guaranteed realizable by
        // `null_completion_of_realizable`) so `own_is_null && sm.is_some()` skips the 300-byte copy.
        let mut wit_null_cache: Option<TurnSpec> = None;
        let get_wit_null = |cache: &mut Option<TurnSpec>| -> TurnSpec {
            *cache.get_or_insert_with(|| {
                let mut wn = *wit;
                if !own_is_null {
                    for w in cells(undecided_bb) {
                        wn.moves[w as usize] = 0;
                    }
                    wn.spawns = [0; NUM_CELLS];
                }
                wn
            })
        };

        let mut sm = same.filter(|_| N_MOVE_CHOICES <= 64);
        if let Some(sp) = sm.as_deref_mut() {
            sp.same = 0;
            sp.ed = 0;
            sp.edits.clear();
        }

        let blocked = staying_enemies | committed_dests;
        let mut km: u64 = 0;
        for d in cells(reach & !blocked) {
            let o = MOVE_OFF[c as usize][d as usize];
            if o != 255 {
                km |= 1u64 << o;
            }
        }
        let cap = km.count_ones() as usize + usize::from(allow_exile && !st.necromancer);
        let mut out = OptList::new();
        let mut ws = wit_vec(if own_is_null && sm.is_some() { 0 } else { cap });
        while km != 0 {
            let k = km.trailing_zeros() as u8;
            km &= km - 1;
            let d = MOVE_DEST[c as usize][k as usize];
            if !has(other_uncomm, d) {
                // `partial_noncombat_null_safe`: guaranteed legal with zero legality checks!
                let idx = out.len();
                out.push(k);
                if own_is_null {
                    if let Some(sp) = sm.as_deref_mut() {
                        sp.same |= 1u64 << idx;
                        continue;
                    }
                }
                let mut w2 = get_wit_null(&mut wit_null_cache);
                w2.moves[c as usize] = k;
                ws.push(w2);
            } else {
                // Rare: `c` lands on `orig(w)` of uncommitted non-combat unit `w = d`.
                // Try 2-cycle swap (`c <-> w`) or 1-step escape (`w -> free hex`); else fallback.
                let _ = self.base.piece_at(d).expect("uncommitted friend");
                let stw = self.base.post_fates_move_stats_at(d, staying_enemies);
                if !self.base.can_move_piece(d) {
                    if allow_exile && !stw.necromancer {
                        let mut w2 = get_wit_null(&mut wit_null_cache);
                        w2.moves[c as usize] = k;
                        w2.moves[d as usize] = MOVE_EXILE;
                        out.push(k);
                        ws.push(w2);
                        continue;
                    }
                    continue; // `w` cannot vacate `d`, so `d` is impossible
                }
                let pass_w = self.base.passable_bb_for_stats(&stw, staying_enemies);
                let reach_w = reachable(bit(d), stw.speed, pass_w);
                if has(reach_w, c) {
                    let kw = MOVE_OFF[d as usize][c as usize];
                    if kw != 255 {
                        let mut w2 = get_wit_null(&mut wit_null_cache);
                        w2.moves[c as usize] = k;
                        w2.moves[d as usize] = kw;
                        out.push(k);
                        ws.push(w2);
                        continue;
                    }
                }
                let free_esc = reach_w & !(staying_enemies | committed_dests | undecided_bb);
                if free_esc != 0 {
                    let d2 = free_esc.trailing_zeros() as u8;
                    let kw = MOVE_OFF[d as usize][d2 as usize];
                    if kw != 255 {
                        let mut w2 = get_wit_null(&mut wit_null_cache);
                        w2.moves[c as usize] = k;
                        w2.moves[d as usize] = kw;
                        out.push(k);
                        ws.push(w2);
                        continue;
                    }
                }
                // `w` can only vacate into another uncommitted unit (>=3-unit chain):
                // if exile is allowed and `w` is not our necromancer, exiling `w` vacates `d` in O(1).
                if allow_exile && !stw.necromancer {
                    let mut w2 = get_wit_null(&mut wit_null_cache);
                    w2.moves[c as usize] = k;
                    w2.moves[d as usize] = MOVE_EXILE;
                    out.push(k);
                    ws.push(w2);
                    continue;
                }
                return None;
            }
        }
        // Theorem 1 (Exile monotonicity): non-necromancer minions can always exile in O(1).
        if allow_exile && !st.necromancer {
            let idx = out.len();
            out.push(MOVE_EXILE);
            if own_is_null {
                if let Some(sp) = sm.as_deref_mut() {
                    sp.same |= 1u64 << idx;
                } else {
                    let mut w2 = get_wit_null(&mut wit_null_cache);
                    w2.moves[c as usize] = MOVE_EXILE;
                    ws.push(w2);
                }
            } else {
                let mut w2 = get_wit_null(&mut wit_null_cache);
                w2.moves[c as usize] = MOVE_EXILE;
                ws.push(w2);
            }
        }
        Some((out, ws))
    }

    // ── Moves ────────────────────────────────────────────────────────────────

    #[cfg(test)]
    fn move_options(&self, wit: &TurnSpec, oracle: Option<Oracle>) -> (Vec<u8>, Vec<TurnSpec>) {
        let (o, w) = self.move_options_sparse_at(
            self.friends[self.idx],
            self.allow_exile,
            wit,
            oracle,
            None,
            None,
        );
        (o.to_vec(), w)
    }

    fn move_options_sparse_at(
        &self,
        c: u8,
        allow_exile: bool,
        wit: &TurnSpec,
        oracle: Option<Oracle>,
        same: Option<&mut SparseOut>,
        node_ctx: Option<&mut NodeOptCtx>,
    ) -> (OptList, Vec<TurnSpec>) {
        let mut lg = CandLogLocal::begin();
        let _ = self.base.piece_at(c).expect("friend");
        let enemies = side_bb(&self.base, 1);
        // (2026-11-15) by SIMD byte compares over the target array (a loop over the enemies before)
        let staying_enemies: Bb = byte_mask(&self.spec.targets, TARGET_STAY, TARGET_STAY) & enemies;
        let st = self.base.post_fates_move_stats_at(c, staying_enemies);
        let clearable_masks = self.base.terrain_clear_info().clearable_masks;
        let spell_assist = has_spell_combat_assist(&self.base);
        let use_pcb = self.use_pcb();
        let disable_fast_move =
            clearable_masks > 1 || spell_assist || self.base.has_any_enemy_w5_trigger();
        // Friendly origins already committed to staying.
        let mut stayers: Bb = 0;
        for &f in &self.friends[..self.idx] {
            if self.spec.moves[f as usize] == 0 {
                stayers |= bit(f);
            }
        }
        // Relaxed passability: enemies declared dead are assumed gone; clearable terrains assumed clearable.
        let pass = un_clearable_passable_bb_for_stats(
            &self.base,
            &st,
            staying_enemies,
            clearable_masks,
        );
        let reach = if self.base.can_move_piece(c) {
            reachable(bit(c), st.speed, pass)
        } else {
            bit(c)
        };
        let blocked = self.claimed | staying_enemies | stayers;
        // Combat relevance (2026-11-15 measurement for the user's move-ordering split): the unit can reach a hex next
        // to an enemy committed to removal (then it may attack, or hold a hex an attacker needs).
        const _: () = assert!(TARGET_UNSUMMON == TARGET_KILL + 1);
        let removal: Bb = byte_mask(&self.spec.targets, TARGET_KILL, TARGET_UNSUMMON) & enemies;
        let seed_targets = combat_seed_targets(&self.base, staying_enemies, removal);
        let atk_zone = if st.range <= 1 {
            dilate(seed_targets)
        } else {
            reachable(seed_targets, st.range, FULL)
        };
        let combat = usize::from(reach & atk_zone == 0);
        tally_add(TALLY_COMBAT + combat, 1);
        // STEPS_NC=1 (2026-11-15, the user's move-ordering split): a non-combat unit (it cannot reach a hex next to an
        // enemy committed to removal; not our necromancer) takes any candidate hex no other unit or spawn of the
        // witness ends on, provided nobody ends on its own hex: drop its actions from the witness's realization and
        // move it last, when exactly the staying enemies remain (all fates are decided here), so `reach` is exact.
        let (_, u) = self.base.piece_at(c).expect("move unit");
        let nc_finals: Option<Bb> = (!disable_fast_move
            && nc_on()
            && combat == 1
            && !is_pending(wit)
            && u != Unit::NECROMANCER)
            .then(|| {
                let mut f: Bb = 0;
                let dil1 = if removal != 0 { dilate(removal) } else { 0 };
                for &x in &self.friends {
                    if x == c {
                        continue;
                    }
                    let k = match wit.moves[x as usize] {
                        NO_MOVE => 0,
                        k => k,
                    };
                    if k == MOVE_EXILE {
                        if removal != 0 {
                            let _ = self.base.piece_at(x).expect("friend");
                            let xst = self.base.post_fates_move_stats_at(x, staying_enemies);
                            let x_atk_from = if xst.lumbering || !self.base.can_move_piece(x) {
                                bit(x)
                            } else {
                                let xpass =
                                    self.base.passable_bb_for_stats(&xst, staying_enemies);
                                reachable(bit(x), xst.speed, xpass)
                            };
                            let x_zone = if xst.range <= 1 {
                                dil1
                            } else {
                                reachable(removal, xst.range, FULL)
                            };
                            f |= x_atk_from & x_zone;
                        }
                    } else if let Some(d) = move_dest_opt(x as usize, k) {
                        f |= bit(d as u8);
                    }
                }
                for x in 0..NUM_CELLS {
                    if wit.spawns[x] != 0 {
                        f |= bit(x as u8);
                    }
                }
                f
            })
            .filter(|&f| !has(f, c));
        let last = self.idx + 1 == self.friends.len();
        // The decided units with this one: the same for every candidate.
        let mut dec_buf = [0u8; NUM_CELLS];
        let dec: &[u8] = if c == self.friends[self.idx] {
            &self.friends[..=self.idx]
        } else {
            dec_buf[..self.idx].copy_from_slice(&self.friends[..self.idx]);
            dec_buf[self.idx] = c;
            &dec_buf[..=self.idx]
        };
        // (2026-11-15) at most one option per reachable hex: stack OptList (zero heap alloc for `out`);
        // when `sm.is_some()` nearly all witnesses go via `SAME_WIT`/`EDITS`, so avoid reserving `cap * 300` bytes.
        let cap = reach.count_ones() as usize + usize::from(allow_exile && !st.necromancer);
        // option indices fit the mask (at most one per move choice)
        let mut sm = same.filter(|_| N_MOVE_CHOICES <= 64);
        let mut out = OptList::new();
        let mut ws = wit_vec(if sm.is_some() { 0 } else { cap });
        let wk = match wit.moves[c as usize] {
            NO_MOVE => 0,
            k => k,
        };
        let same_wit_ptr = ptr_eq(wit, &self.witness);
        let (ictx, mut move_dctx): (Option<Cow<'_, MinionsState>>, MoveDisprover<'_>) =
            if let Some(nc) = node_ctx {
                let end = if disable_fast_move || !inc_on() || is_pending(wit) {
                    None
                } else if nodectx_on() && same_wit_ptr && self.ictx.is_some() {
                    tally_add(TALLY_NODECTX + 3, 1);
                    self.ictx.as_deref().map(Cow::Borrowed)
                } else if same_wit_ptr {
                    if !nc.ictx_loaded {
                        nc.ictx_loaded = true;
                        nc.ictx = ctx_of(&self.base, wit);
                    }
                    nc.ictx.as_ref().map(Cow::Borrowed)
                } else {
                    ctx_of(&self.base, wit).map(Cow::Owned)
                };
                (end, MoveDisprover::new(Some(&mut nc.move_dctx)))
            } else {
                (
                    if disable_fast_move {
                        None
                    } else {
                        self.ictx_for(wit)
                    },
                    MoveDisprover::new(None),
                )
            };
        if inc_on() && ictx.is_none() {
            tally_add(TALLY_INC + 8, 1);
        }
        let mut fast_t: Option<Bb> = None;
        // (2026-11-16) with fast_t: c's unmasked reach at the plan's end; c's targets at the turn start (relocations)
        let (mut raw_t, mut base_t): (Option<Bb>, Option<Bb>) = (None, None);
        let own_ok = !is_pending(wit);
        // Lazily computed per-unit caches shared across candidates that miss `move_try_into`:
        // - `move_rctx`: base attacker reach bitboards (BFS once per unit instead of per offset).
        // - `wit_other_dests`: bitboard of every other friendly unit's destination in `wit`
        //   (if `d` collides with it and no enemy necromancer is fated to die, `cand` cannot realize).
        let mut move_rctx: Option<Option<MoveRelaxedCtx>> = None;
        let mut wit_other_dests: Option<Bb> = None;
        let mut own_necro_opt: Option<u8> = None;
        // (2026-11-15) the candidate offsets as a mask from the reachable hexes (and the witness's own choice, which
        // passes without reach), walked in offset order, plus MOVE_EXILE for non-necromancers.
        const _: () = assert!(N_MOVE_CHOICES <= 64);
        // (2026-11-15) the decided friends, once per call (it was rebuilt per candidate)
        let decided: Bb = self.friends[..self.idx].iter().fold(0, |b, &x| b | bit(x));
        let decided_with_c: Bb = decided | bit(c);
        let mut km: u64 = 0;
        for d in cells(reach) {
            let o = MOVE_OFF[c as usize][d as usize];
            if o != 255 {
                km |= 1u64 << o;
            }
        }
        if own_ok
            && ((wk == MOVE_EXILE && allow_exile) || move_dest_opt(c as usize, wk).is_some())
        {
            km |= 1u64 << wk;
        }
        if allow_exile && !st.necromancer {
            km |= 1u64 << MOVE_EXILE;
        }
        lg.mark();
        while km != 0 {
            let k = km.trailing_zeros() as u8;
            km &= km - 1;
            let mut spec_cand = self.spec;
            spec_cand.moves[c as usize] = k;
            let will_finish = if use_pcb {
                (combat_core_masks(&self.base, &spec_cand).0 & !decided_with_c) == 0
            } else {
                last
            };
            // The witness's own choice is certified, whatever the filters below
            // think (a witness may win the game before a conflict matters), EXCEPT under
            // `use_pcb && will_finish && (spell_assist || clearable_masks > 1)` where an
            // earlier witness may have moved a non-combat unit that `finish_combat_for_pcb`
            // fixes to `k = 0`.
            let own_needs_pcb_recheck =
                use_pcb && will_finish && (spell_assist || clearable_masks > 1);
            if k == wk && own_ok && !own_needs_pcb_recheck {
                // (2026-11-16) the swapped own witness exactly when the witness names this offset (NO_MOVE does not)
                match &mut sm {
                    Some(m) if wit.moves[c as usize] == k => m.same |= 1u64 << out.len(),
                    Some(m) => {
                        // the own witness: no edits
                        m.ed |= 1u64 << out.len();
                        m.edits.push(Edits::new());
                    }
                    None => ws.push(*wit),
                }
                out.push(k);
                lg.add(k, CL_OWN);
                continue;
            }
            if k == MOVE_EXILE {
                // Theorem 1: for any non-necromancer at a reachable Stage::Moves node,
                // appending `Exile { at: plan_pos(wit, c) }` always realizes `wit` with `moves[c] = MOVE_EXILE`.
                if own_ok && !own_needs_pcb_recheck {
                    match &mut sm {
                        Some(m) => {
                            m.same |= 1u64 << out.len();
                            if inc_verify_on() {
                                let mut w2 = *wit;
                                w2.moves[c as usize] = MOVE_EXILE;
                                inc_verify(&self.base, &w2);
                            }
                        }
                        None => {
                            let mut w2 = *wit;
                            w2.moves[c as usize] = MOVE_EXILE;
                            inc_verify(&self.base, &w2);
                            ws.push(w2);
                        }
                    }
                    out.push(MOVE_EXILE);
                    lg.add(k, CL_FAST);
                } else {
                    let spec = spec_cand;
                    if will_finish {
                        if let Some(w) =
                            self.verify_complete_combat_spec(&spec, allow_exile, use_pcb)
                        {
                            out.push(MOVE_EXILE);
                            ws.push(w);
                            lg.add(k, CL_LAST_OK);
                        } else {
                            lg.add(k, CL_LAST_NO);
                        }
                    } else if defer_level() >= 2 {
                        out.push(MOVE_EXILE);
                        ws.push(pending(spec));
                        lg.add(k, CL_PENDING);
                    } else if clearable_masks <= 1
                        && !spell_assist
                        && move_dctx
                            .disprove_move(
                                &self.base,
                                &self.spec,
                                &self.enemies,
                                &self.friends[..self.idx],
                                c,
                                allow_exile,
                                MOVE_EXILE,
                                km != 0,
                            )
                            .is_some()
                    {
                        lg.add(k, CL_RELAXED);
                    } else {
                        out.push(MOVE_EXILE);
                        ws.push(pending(spec));
                        lg.add(k, CL_PENDING);
                    }
                }
                continue;
            }
            let Some(d) = move_dest_opt(c as usize, k) else {
                continue;
            };
            let d = d as u8;
            if !has(reach, d) {
                continue;
            }
            tally_add(TALLY_COMBAT + 2 + combat, 1);
            if k == 0 {
                if has(self.claimed, c) {
                    lg.add(k, CL_CHEAP);
                    continue; // someone is moving onto this unit's origin
                }
            } else if has(blocked, d) {
                lg.add(k, CL_CHEAP);
                continue;
            }
            if let Some(f) = nc_finals {
                if !has(f, d) {
                    let mut w2 = *wit;
                    w2.moves[c as usize] = k;
                    if nc_verify() {
                        tally_add(
                            TALLY_NC + usize::from(attack_part(&self.base, &w2).is_none()),
                            1,
                        );
                    }
                    out.push(k);
                    ws.push(w2);
                    lg.add(k, CL_FAST);
                    continue;
                }
            }
            match oracle.map_or(Known::Nothing, |f| f(k)) {
                Known::Refuted => {
                    lg.add(k, CL_NOGOOD);
                    continue;
                }
                Known::Witness(w) => {
                    out.push(k);
                    ws.push(w);
                    lg.add(k, CL_POOL);
                    continue;
                }
                Known::Nothing => {}
            }
            if let Some(end) = &ictx {
                // (2026-11-15) the common append written straight into the output (each 300-byte witness was copied
                // three or four times on its way there)
                if nodectx_on()
                    && has(
                        *fast_t.get_or_insert_with(|| {
                            let (f, r) = move_fast_raw(wit, end, c);
                            raw_t = r;
                            f
                        }),
                        d,
                    )
                {
                    tally_add(TALLY_INC + 4, 1);
                    match &mut sm {
                        // (2026-11-16) a nonzero offset swapped into the own witness: the swapped own witness itself
                        Some(m) if k != 0 => {
                            m.same |= 1u64 << out.len();
                            if inc_verify_on() {
                                let mut w2 = *wit;
                                w2.moves[c as usize] = k;
                                inc_verify(&self.base, &w2);
                            }
                        }
                        Some(m) => {
                            // k = 0: the own witness unchanged (no edits)
                            m.ed |= 1u64 << out.len();
                            m.edits.push(Edits::new());
                            inc_verify(&self.base, wit);
                        }
                        None => {
                            ws.push(*wit);
                            let w2 = ws.last_mut().expect("just pushed");
                            if k != 0 {
                                w2.moves[c as usize] = k;
                            }
                            inc_verify(&self.base, w2);
                        }
                    }
                    out.push(k);
                    lg.add(k, CL_FAST);
                    continue;
                }
                // (2026-11-16) the node-context try builds its witness straight in `ws`
                let ok = if nodectx_on() {
                    match &mut sm {
                        // (2026-11-16) sparse: the witness as its edits of the own one (the swapped own witness
                        // when that is all they are), not built
                        Some(m) => match move_try_edits_exile(
                            &self.base,
                            wit,
                            end,
                            c,
                            k,
                            decided,
                            fast_t,
                            raw_t,
                            &mut base_t,
                            allow_exile,
                        ) {
                            None => false,
                            Some(e) => {
                                if e.only(c, k) {
                                    m.same |= 1u64 << out.len();
                                } else {
                                    m.ed |= 1u64 << out.len();
                                    m.edits.push(e);
                                }
                                if inc_verify_on() {
                                    let mut w2 = *wit;
                                    e.apply(&mut w2);
                                    inc_verify(&self.base, &w2);
                                }
                                true
                            }
                        },
                        None => {
                            let ok = move_try_into_exile(
                                &self.base,
                                wit,
                                end,
                                c,
                                k,
                                decided,
                                fast_t,
                                raw_t,
                                &mut base_t,
                                allow_exile,
                                &mut ws,
                            );
                            if ok {
                                inc_verify(&self.base, ws.last().expect("just pushed"));
                            }
                            ok
                        }
                    }
                } else {
                    match move_try_exile(&self.base, wit, end, c, k, decided, allow_exile) {
                        Some((w2, e2)) => {
                            ctx_record(&self.base, &w2, e2);
                            ws.push(w2);
                            true
                        }
                        None => false,
                    }
                };
                if ok {
                    out.push(k);
                    lg.add(k, CL_FAST);
                    continue;
                }
                tally_add(TALLY_INC + 6, 1);
            }
            tally_add(TALLY_COMBAT + 4 + combat, 1);
            let spec = spec_cand;
            if will_finish {
                if let Some(w) = self.verify_complete_combat_spec(&spec, allow_exile, use_pcb) {
                    out.push(k);
                    ws.push(w);
                    lg.add(k, CL_LAST_OK);
                } else {
                    lg.add(k, CL_LAST_NO);
                }
                continue;
            }
            if defer_level() >= 2 {
                out.push(k);
                ws.push(pending(spec));
                lg.add(k, CL_PENDING);
                continue;
            }
            if legal_dis_on() && clearable_masks <= 1 && !spell_assist {
                // Fast-skip `disprove_spec_exile` when `allow_exile` guarantees feasibility of `c -> d`
                // from the parent witness `wit`: `c` cannot reach any enemy removal ring (`combat == 1`),
                // `d` is not a decided friend's origin, and either `removal == 0` (with our Necromancer safe)
                // or `k != 0` onto a turn-start empty hex not holding our undecided Necromancer.
                let skip_disprove = !disable_fast_move
                    && allow_exile
                    && own_ok
                    && combat == 1
                    && !has(decided, d)
                    && {
                        let own_necro = *own_necro_opt.get_or_insert_with(|| {
                            self.friends
                                .iter()
                                .copied()
                                .find(|&f| {
                                    self.base
                                        .piece_at(f)
                                        .is_some_and(|(sd, u)| self.base.stats_for(sd, u).necromancer)
                                })
                                .unwrap_or(NO_CELL)
                        });
                        if removal == 0 {
                            own_necro == NO_CELL
                                || has(decided, own_necro)
                                || own_necro == c
                                || (d != own_necro && !has(self.claimed, own_necro))
                        } else {
                            k != 0
                                && self.base.piece_at(d).is_none()
                                && (own_necro == NO_CELL
                                    || has(decided, own_necro)
                                    || own_necro == c
                                    || plan_pos(wit, own_necro) != d)
                        }
                    };
                if !skip_disprove
                    && move_dctx
                        .disprove_move(
                            &self.base,
                            &self.spec,
                            &self.enemies,
                            &self.friends[..self.idx],
                            c,
                            allow_exile,
                            k,
                            km != 0,
                        )
                        .is_some()
                {
                    lg.add(k, CL_RELAXED);
                } else {
                    out.push(k);
                    ws.push(pending(spec));
                    lg.add(k, CL_PENDING);
                }
                continue;
            }
            // A necessary condition here: every enemy is fated by now, so
            // the relaxation's "undecided enemies stay" is vacuous.
            // Check it before `known_realizable` using the lazily precomputed
            // per-unit attacker reach cache so relaxed-infeasible candidates
            // never pay for `attack_part_fast` or repeated BFS.
            if clearable_masks <= 1 && !spell_assist {
                let rctx_opt = move_rctx.get_or_insert_with(|| {
                    MoveRelaxedCtx::new(
                        &self.base,
                        &self.spec,
                        &self.friends[..self.idx],
                        c,
                        allow_exile,
                    )
                });
                if let Some(rctx) = rctx_opt.as_ref() {
                    if !rctx.feasible(&self.base, &spec, c, d) {
                        lg.add(k, CL_RELAXED);
                        continue;
                    }
                }
            }
            // The current witness, with this unit's move swapped in.
            if defer_level() == 0 && !spell_assist {
                let clash = has(
                    *wit_other_dests.get_or_insert_with(|| {
                        let base = &self.base;
                        let necro_fated = cells(side_bb(base, 1)).any(|e| {
                            self.spec.targets[e as usize] != TARGET_STAY
                                && base.piece_at(e).is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer)
                        });
                        if necro_fated {
                            return 0;
                        }
                        let mut m: Bb = 0;
                        for f in cells(side_bb(base, 0)) {
                            if f == c {
                                continue;
                            }
                            let mk = wit.moves[f as usize];
                            let fd = if mk == NO_MOVE || mk == 0 {
                                f
                            } else {
                                move_dest_opt(f as usize, mk).map_or(NO_CELL, |x| x as u8)
                            };
                            if fd != NO_CELL {
                                m |= bit(fd);
                            }
                        }
                        m
                    }),
                    d,
                );
                if !clash {
                    let mut cand = *wit;
                    cand.moves[c as usize] = k;
                    if known_realizable(&self.base, &cand) {
                        out.push(k);
                        ws.push(cand);
                        lg.add(k, CL_FAST);
                        continue;
                    }
                }
            }
            if legal_eager() {
                match combat_check_exile(&self.base, &spec, &self.enemies, dec, allow_exile) {
                    Some(Ok((w, path))) => {
                        exact_cache_put(&self.base, &w, &path);
                        out.push(k);
                        ws.push(w);
                        lg.add(k, CL_BUILT);
                        continue;
                    }
                    Some(Err(_)) if !spell_assist => {
                        lg.add(k, CL_RELAXED);
                        continue;
                    }
                    _ => {}
                }
            }
            // Not necessary (it routes evacuating units on vertex-disjoint
            // paths, but friends pass through friends), so it only gates the
            // cheap constructor; the exact search decides.
            if defer_level() > 0 {
                out.push(k);
                ws.push(pending(spec));
                lg.add(k, CL_PENDING);
                continue;
            }
            if !(skip_build() && lazy_witness())
                && self.movers_completable(&spec, self.claimed | bit(d), c, k)
            {
                if let Some(w) = build_witness_exile(&self.base, &spec, dec, allow_exile) {
                    out.push(k);
                    ws.push(w);
                    lg.add(k, CL_BUILT);
                    continue;
                }
            }
            if lazy_witness() {
                out.push(k);
                ws.push(pending(spec));
                lg.add(k, CL_PENDING);
                continue;
            }
            let decided_bb = dec.iter().fold(0, |b, &x| b | bit(x));
            let fated = side_bb(&self.base, 1);
            let t0 = Instant::now();
            let r = exact_realize_exile(
                &self.base,
                &spec,
                decided_bb,
                fated,
                exact_budget(),
                allow_exile,
            );
            exact_site(1, t0);
            match r {
                Exact::Found(w, _) => {
                    out.push(k);
                    ws.push(w);
                    lg.add(k, CL_EXACT_OK);
                }
                Exact::Impossible => lg.add(k, CL_EXACT_NO),
                Exact::Unknown => {
                    let mut handled = false;
                    if !legal_eager() {
                        match combat_check_exile(&self.base, &spec, &self.enemies, dec, allow_exile)
                        {
                            Some(Ok((w, path))) => {
                                exact_cache_put(&self.base, &w, &path);
                                out.push(k);
                                ws.push(w);
                                lg.add(k, CL_EXACT_OK);
                                handled = true;
                            }
                            Some(Err(_)) if !spell_assist => {
                                lg.add(k, CL_EXACT_NO);
                                handled = true;
                            }
                            _ => {}
                        }
                    }
                    if !handled {
                        out.push(k);
                        ws.push(pending(spec));
                        lg.add(k, CL_PENDING);
                    }
                }
            }
        }
        (out, ws)
    }

    /// After tentatively deciding `c` (offset `k`), can every undecided unit
    /// whose origin is now claimed still get out of the way? Each such unit needs
    /// its own path to a hex that ends the turn empty, possibly via the origin
    /// of another undecided unit (which then has to move on in turn). Exact for
    /// the movement constraints as a vertex-disjoint-paths max flow; kills are
    /// not modelled here.
    fn movers_completable(&self, spec: &TurnSpec, claimed: Bb, c: u8, k: u8) -> bool {
        let t0 = crate::clock::Tick::now();
        let r = self.movers_completable_inner(spec, claimed, c, k);
        prof::add(6, t0);
        r
    }

    fn movers_completable_inner(&self, spec: &TurnSpec, claimed: Bb, c: u8, k: u8) -> bool {
        let mut und_buf = [0u8; NUM_CELLS];
        let undecided: &[u8] = if c == self.friends[self.idx] {
            &self.friends[self.idx + 1..]
        } else {
            let mut n_u = 0;
            for &f in &self.friends[self.idx..] {
                if f != c {
                    und_buf[n_u] = f;
                    n_u += 1;
                }
            }
            &und_buf[..n_u]
        };
        if undecided.iter().all(|&u| !has(claimed, u)) {
            return true;
        }
        let mut staying_enemies: Bb = 0;
        let mut enemies: Bb = 0;
        for e in 0..NUM_CELLS as u8 {
            if self.base.piece_at(e).is_some_and(|(sd, _)| sd == 1) {
                enemies |= bit(e);
                if spec.targets[e as usize] == TARGET_STAY {
                    staying_enemies |= bit(e);
                }
            }
        }
        // Decided units' final cells and their vacated origins.
        let mut stayers: Bb = 0;
        let mut friend_now: Bb = 0;
        for &f in self.friends.iter() {
            friend_now |= bit(f);
        }
        for &f in self.friends[..self.idx].iter().chain(once(&c)) {
            let kk = if f == c { k } else { spec.moves[f as usize] };
            if kk == 0 {
                stayers |= bit(f);
            }
        }
        let und_bb: Bb = undecided.iter().fold(0, |b, &u| b | bit(u));
        // Decided moves as origin -> destination, including the tentative one.
        let mut dest_of = [NO_CELL; NUM_CELLS];
        for &f in self.friends[..self.idx].iter().chain(once(&c)) {
            let kk = if f == c { k } else { spec.moves[f as usize] };
            if kk != 0 {
                if let Some(d) = move_dest_opt(f as usize, kk) {
                    dest_of[f as usize] = d as u8;
                }
            }
        }
        // A vacated origin whose chain of decided moves ends on an undecided
        // unit's origin is only free if that unit moves first -- which, when it
        // is the unit being routed, is a cycle. Conservatively not a sink.
        let chain_to_undecided = |x: u8| -> bool {
            let mut y = x;
            for _ in 0..NUM_CELLS {
                let d = dest_of[y as usize];
                if d == NO_CELL {
                    return false;
                }
                if has(und_bb, d) {
                    return true;
                }
                y = d;
            }
            true
        };
        // A cell is a sink if nothing will stand on it at the end: empty now,
        // a removed enemy, or a decided mover's vacated origin -- and unclaimed.
        let blocked = claimed | staying_enemies | stayers;
        let sink = |x: u8| -> bool {
            !has(blocked, x)
                && !has(und_bb, x)
                && !(dest_of[x as usize] != NO_CELL && chain_to_undecided(x))
        };
        // Graph: node per undecided unit (split in/out) and per cell (split).
        // ids: S=0, T=1, unit u (index i): in 2+2i, out 3+2i; cell x: in 2+2n+2x, out 3+2n+2x.
        let n = undecided.len();
        let unit_idx = |x: u8| undecided.iter().position(|&u| u == x);
        let nn = 2 + 2 * n + 2 * NUM_CELLS;
        let mut g = Flow::new(nn);
        let (uin, uout) = (|i: usize| 2 + 2 * i, |i: usize| 3 + 2 * i);
        let (cin, cout) = (
            |x: u8| 2 + 2 * n + 2 * x as usize,
            |x: u8| 3 + 2 * n + 2 * x as usize,
        );
        let mut must = 0;
        for (i, &u) in undecided.iter().enumerate() {
            g.add(uin(i), uout(i), 1);
            if has(claimed, u) {
                g.add(0, uin(i), 1);
                must += 1;
            }
            let _ = self.base.piece_at(u).expect("friend");
            let st = self.base.post_fates_move_stats_at(u, staying_enemies);
            if !st.necromancer {
                // Any non-necromancer minion can always vacate its hex by exiling.
                g.add(uout(i), 1, 1);
            }
            if !self.base.can_move_piece(u) {
                continue;
            }
            let pass = self.base.passable_bb_for_stats(&st, staying_enemies);
            let reach = bitboard::reachable(bit(u), st.speed, pass) & !bit(u);
            for x in bitboard::cells(reach) {
                if has(blocked, x) {
                    continue;
                }
                g.add(uout(i), cin(x), 1);
            }
        }
        for x in 0..NUM_CELLS as u8 {
            g.add(cin(x), cout(x), 1);
            if sink(x) {
                g.add(cout(x), 1, 1);
            } else if let Some(j) = unit_idx(x) {
                if !has(claimed, x) {
                    g.add(cout(x), uin(j), 1); // push that unit on in turn
                }
            }
        }
        let _ = (enemies, friend_now);
        g.max_flow(0, 1, must) >= must
    }

    #[cfg(test)]
    fn reject_reasons(&self) -> [usize; 6] {
        // [unreachable/blocked, flow, relaxed, lookahead, last-realize, ok]
        let c = self.friends[self.idx];
        let _ = self.base.piece_at(c).expect("friend");
        let mut staying_enemies: Bb = 0;
        for e in bitboard::cells(side_bb(&self.base, 1)) {
            if self.spec.targets[e as usize] == TARGET_STAY {
                staying_enemies |= bit(e);
            }
        }
        let mut stayers: Bb = 0;
        for &f in &self.friends[..self.idx] {
            if self.spec.moves[f as usize] == 0 {
                stayers |= bit(f);
            }
        }
        let st = self.base.post_fates_move_stats_at(c, staying_enemies);
        let pass = self.base.passable_bb_for_stats(&st, staying_enemies);
        let reach = bitboard::reachable(bit(c), st.speed, pass);
        let blocked = self.claimed | staying_enemies | stayers;
        let last = self.idx + 1 == self.friends.len();
        let mut r = [0usize; 6];
        for k in 0..N_OFFSETS as u8 {
            let d = MOVE_DEST[c as usize][k as usize];
            if d == NO_CELL || !has(reach, d) {
                continue;
            }
            if (k == 0 && has(self.claimed, c)) || (k != 0 && has(blocked, d)) {
                r[0] += 1;
                continue;
            }
            let mut spec = self.spec;
            spec.moves[c as usize] = k;
            if last {
                if attack_part(&self.base, &spec).is_none() {
                    r[4] += 1;
                } else {
                    r[5] += 1;
                }
                continue;
            }
            if !self.movers_completable(&spec, self.claimed | bit(d), c, k) {
                r[1] += 1;
                continue;
            }
            let mut dec: Vec<u8> = self.friends[..self.idx].to_vec();
            dec.push(c);
            if !relaxed_feasible_exile(&self.base, &spec, &dec, 0, self.allow_exile) {
                r[2] += 1;
                continue;
            }
            r[5] += 1;
        }
        r
    }

    // ── Spawns ───────────────────────────────────────────────────────────────

    /// Zero-allocation check whether any flying unit (`K`, `G`) can be spawned in the current `Stage::Spawns` state.
    #[inline]
    pub(crate) fn can_afford_flying_spawn(&self) -> bool {
        let post = self.post.as_ref().expect("spawn phase state");
        BUYABLE.iter().any(|&u| {
            if !post.roster.is_occupied(u) {
                return false;
            }
            let st = post.buyable_stats(u);
            if !st.flying {
                return false;
            }
            let slot = u.reinforcement_slot().expect("buyable");
            post.reinforcements[0][slot] > 0 || (post.can_buy(0, u) && post.money[0] >= st.cost)
        })
    }

    /// Zero-allocation check whether any unit can be spawned on at least one undecided spawn cell
    /// in the current `Stage::Spawns` state.
    #[inline]
    pub(crate) fn can_afford_any_spawn(&self) -> bool {
        let post = self.post.as_ref().expect("spawn phase state");
        let undecided = &self.spawn_cells[self.idx..];
        if undecided.is_empty() {
            return false;
        }
        if !post.has_any_terrain_or_blockade() {
            let has_land = undecided.iter().any(|&c| !has(post.water, c));
            if !has_land {
                return self.can_afford_flying_spawn();
            }
            return BUYABLE.iter().any(|&u| {
                if !post.roster.is_occupied(u) {
                    return false;
                }
                let slot = u.reinforcement_slot().expect("buyable");
                post.reinforcements[0][slot] > 0
                    || (post.can_buy(0, u) && post.money[0] >= post.buyable_stats(u).cost)
            });
        }
        BUYABLE.iter().any(|&u| {
            if !post.roster.is_occupied(u) {
                return false;
            }
            let slot = u.reinforcement_slot().expect("buyable");
            let affordable = post.reinforcements[0][slot] > 0
                || (post.can_buy(0, u) && post.money[0] >= post.buyable_stats(u).cost);
            affordable && undecided.iter().any(|&c| post.can_spawn_at(u, c))
        })
    }

    /// Collapse all remaining undecided spawn cells as empty (0) and settle into the next turn in place.
    #[inline]
    pub(crate) fn skip_remaining_spawns(&mut self) {
        debug_assert_eq!(self.stage, Stage::Spawns);
        self.idx = self.spawn_cells.len();
        self.settle_lazy();
    }

    /// Cell-independent spawn options: `0` (empty) plus every buyable unit that is reinforced or affordable.
    /// Callers expanding per-cell kids (e.g. `lattice.rs`) filter nonzero choices by terrain (`!water || flying`).
    #[cfg(test)]
    pub(crate) fn spawn_options_all(&self) -> Vec<u8> {
        self.spawn_options_all_opt().to_vec()
    }

    pub(crate) fn spawn_options_all_opt(&self) -> OptList {
        let post = self.post.as_ref().expect("spawn phase state");
        let mut out = OptList::new();
        out.push(0u8);
        for &u in BUYABLE.iter() {
            if !post.roster.is_occupied(u) {
                continue;
            }
            let slot = u.reinforcement_slot().expect("buyable");
            if post.reinforcements[0][slot] > 0
                || (post.can_buy(0, u) && post.money[0] >= post.buyable_stats(u).cost)
            {
                out.push(u.0);
            }
        }
        out
    }

    /// Terrain-exact spawn options at a specific spawn cell `at`.
    pub(crate) fn spawn_options_at(&self, at: u8) -> Vec<u8> {
        self.spawn_options_at_opt(at).to_vec()
    }

    fn spawn_options(&self) -> Vec<u8> {
        self.spawn_options_at(self.spawn_cells[self.idx])
    }

    pub(crate) fn spawn_options_at_opt(&self, at: u8) -> OptList {
        let post = self.post.as_ref().expect("spawn phase state");
        let mut out = OptList::new();
        out.push(0u8);
        for &u in BUYABLE.iter() {
            if !post.roster.is_occupied(u) {
                continue;
            }
            if !post.can_spawn_at(u, at) {
                continue;
            }
            let st = post.buyable_stats(u);
            let slot = u.reinforcement_slot().expect("buyable");
            if post.reinforcements[0][slot] > 0 || (post.can_buy(0, u) && post.money[0] >= st.cost)
            {
                out.push(u.0);
            }
        }
        out
    }

    fn finish_canon_spawn(&self, c: &mut StepState, cell: Option<u8>, unit: u8, lazy_next: bool) {
        let mut skip: CellList = c.spawn_cells[c.idx..]
            .iter()
            .copied()
            .filter(|&x| cell.map_or(true, |h| x < h))
            .collect();
        skip.sort_unstable();
        for &x in skip.iter() {
            c.decide_spawn(x, 0);
        }
        if let Some(h) = cell {
            c.decide_spawn(h, unit);
        }
        c.settle_inner(lazy_next);
    }

    /// (Item 3b) The canonical spawn step from this spawn-stage state, certified by `w`: `Some(cell)` decides every
    /// undecided spawn cell below `cell` empty (ascending), then buys `unit` at `cell`; None (stop) decides every
    /// undecided spawn cell empty, completing the turn. Backed by the thread-local [`PooledState`] slab pool.
    pub(crate) fn canon_spawn_child_pooled(
        &self,
        cell: Option<u8>,
        unit: u8,
        w: &TurnSpec,
    ) -> PooledState {
        debug_assert_eq!(self.stage, Stage::Spawns);
        debug_assert!(cell.map_or(true, |h| self.undecided().contains(&h) && unit != 0));
        let mut c = self.child_raw_pooled(w);
        self.finish_canon_spawn(&mut c, cell, unit, true);
        c
    }

    /// Decide undecided spawn cell `x` as `v` (swapped into the current slot first), without settling.
    pub(crate) fn decide_spawn(&mut self, x: u8, v: u8) {
        let i = self.idx;
        if let Some(j) = self.spawn_cells[i..].iter().position(|&y| y == x) {
            self.spawn_cells.swap(i, i + j);
        }
        self.apply_step(v);
    }

    // ── Random widening without tier 2 (user 2026-10-30; `randwiden.rs`) ─────

    /// The current variable's options under the cheap per-variable filters
    /// alone -- no witness, no joint check: a fate is stay, or kill /
    /// unsummon when some friend could attack it at all (the necromancer
    /// only stays: its kill is tier 1's terminal check); a move is any
    /// destination in reach (enemies fated to stay block) not claimed by a
    /// decided move nor held by a decided stayer or a staying enemy; spawns
    /// as [`Self::spawn_options`].
    pub fn raw_options(&self) -> Vec<u8> {
        debug_assert!(!self.is_lazy_turn(), "raw_options called on lazy StepState");
        match self.stage {
            Stage::Fates => {
                let e = self.enemies[self.idx];
                let _ = self.base.piece_at(e).expect("enemy");
                let t_st = self.base.effective_stats_at(e);
                let mut o = vec![TARGET_STAY];
                if t_st.necromancer {
                    return o;
                }
                if bitboard::cells(side_bb(&self.base, 0))
                    .any(|f| could_attack(&self.base, f, bit(e)))
                {
                    o.push(TARGET_KILL);
                    if self.base.can_enemy_have_unsummon_fate(e) {
                        o.push(TARGET_UNSUMMON);
                    }
                }
                o
            }
            Stage::Moves => {
                let c = self.friends[self.idx];
                let _ = self.base.piece_at(c).expect("friend");
                let mut staying_enemies: Bb = 0;
                for e in bitboard::cells(side_bb(&self.base, 1)) {
                    if self.spec.targets[e as usize] == TARGET_STAY {
                        staying_enemies |= bit(e);
                    }
                }
                let st = self.base.post_fates_move_stats_at(c, staying_enemies);
                let mut stayers: Bb = 0;
                for &f in &self.friends[..self.idx] {
                    if self.spec.moves[f as usize] == 0 {
                        stayers |= bit(f);
                    }
                }
                let clearable_masks = self.base.terrain_clear_info().clearable_masks;
                let pass = un_clearable_passable_bb_for_stats(
                    &self.base,
                    &st,
                    staying_enemies,
                    clearable_masks,
                );
                let reach = if self.base.can_move_piece(c) {
                    bitboard::reachable(bit(c), st.speed, pass)
                } else {
                    bit(c)
                };
                let blocked = self.claimed | staying_enemies | stayers;
                let mut o = Vec::new();
                for k in 0..N_OFFSETS as u8 {
                    let d = MOVE_DEST[c as usize][k as usize];
                    if d == NO_CELL || !has(reach, d) {
                        continue;
                    }
                    if k == 0 && has(self.claimed, c) || k != 0 && has(blocked, d) {
                        continue;
                    }
                    o.push(k);
                }
                o
            }
            Stage::Spawns => self.spawn_options(),
            Stage::Terminal => Vec::new(),
            Stage::PickNecro => {
                let avail = self.base.avail_adv_necros_mask(0);
                (0..self.base.adv_necro_count() as u8)
                    .filter(|&k| (avail & (1u8 << k)) != 0)
                    .collect()
            }
            Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => Vec::new(),
        }
    }

    /// Decide the current variable as `v` with no check. At the end of the
    /// moves the fates+moves declaration is realized when `realize` (the
    /// legality check, which also gives the spawn-phase board): `Illegal`
    /// when it does not realize, `Leaf` without `realize` (a declaration,
    /// unchecked) or once the turn is complete.
    pub fn raw_step(&mut self, v: u8, realize: bool) -> RawStep {
        self.apply_step(v);
        loop {
            match self.stage {
                Stage::Fates if self.idx >= self.enemies.len() => {
                    self.stage = Stage::Moves;
                    self.idx = 0;
                }
                Stage::Moves if self.idx >= self.friends.len() => {
                    if !realize {
                        return RawStep::Leaf;
                    }
                    let Some(post) = attack_part(&self.base, &self.spec) else {
                        return RawStep::Illegal;
                    };
                    if post.winner != 0 || post.phase != PHASE_SPAWN {
                        return RawStep::Leaf;
                    }
                    self.spawn_cells = bitboard::cells(post.spawn_bb(0)).collect();
                    self.post = Some(std::sync::Arc::new(post));
                    self.stage = Stage::Spawns;
                    self.idx = 0;
                }
                Stage::Spawns if self.idx >= self.spawn_cells.len() => return RawStep::Leaf,
                Stage::PickNecro if self.idx >= 1 => return RawStep::Leaf,
                Stage::Terminal => return RawStep::Leaf,
                _ => return RawStep::More,
            }
        }
    }

    /// After [`Self::raw_step`] returned `Leaf` (with `realize`): the next
    /// turn's start (or the terminal position) the complete turn leads to.
    pub fn raw_finish(mut self) -> StepState {
        if self.stage == Stage::Moves
            && self.idx >= self.friends.len()
            && !self.finish_moves(false)
        {
            debug_assert!(false, "raw_finish into an unrealizable declaration");
            FINISH_MOVES_FAIL.fetch_add(1, Ordering::Relaxed);
            self.invalid = true;
            return self;
        }
        self.settle();
        self
    }

    /// [`Self::raw_step`] with the attack phase *assumed* to realize (the
    /// user's cheap tier 2, 2026-10-31): at the end of the moves the
    /// post-attack board is the projected one ([`Self::view`]: movers on
    /// their destinations, fated enemies gone, rebates and unsummons paid),
    /// unchecked, so the spawns can be chosen on it; the check comes later
    /// ([`Self::turn_realizes_from`], at the turn's first tier-1 visit). A
    /// necromancer kill or the opening turn (no spawn phase) is realized for
    /// real. Exact for a legal declaration but for `ply` (the action count;
    /// [`Self::fix_assumed_ply`]).
    ///
    /// `lite` (user 2026-10-31: keep the cheap checks): 1 = the declaration
    /// must pass the kill-reach and Hall bounds ([`Self::lite_feasible`]),
    /// 2 = also the budgeted positional search; failing is `Illegal`
    /// (both are necessary conditions).
    pub fn raw_step_assumed(&mut self, v: u8, lite: u8) -> RawStep {
        self.apply_step(v);
        loop {
            match self.stage {
                Stage::Fates if self.idx >= self.enemies.len() => {
                    self.stage = Stage::Moves;
                    self.idx = 0;
                }
                Stage::Moves if self.idx >= self.friends.len() => {
                    if lite > 0 && !self.lite_feasible(lite >= 2) {
                        if std::env::var("LITE_DEBUG").is_ok() {
                            let atk = attackers(&self.base, &self.spec, &self.friends, 0, 0);
                            eprintln!(
                                "lite reject: real {} kt {:?} atk {}",
                                attack_part(&self.base, &self.spec).is_some(),
                                kill_targets(&self.base, &self.spec, &atk).map(|t| t.len()),
                                atk.len()
                            );
                        }
                        return RawStep::Illegal;
                    }
                    let necro = self.enemies.iter().any(|&e| {
                        self.spec.targets[e as usize] == TARGET_KILL
                            && self
                                .base
                                .piece_at(e)
                                .is_some_and(|(sd, u)| self.base.stats_for(sd, u).necromancer)
                    });
                    let post = if necro || self.base.spawn_locked {
                        let Some(post) = attack_part(&self.base, &self.spec) else {
                            return RawStep::Illegal;
                        };
                        if post.winner != 0 || post.phase != PHASE_SPAWN {
                            return RawStep::Leaf;
                        }
                        post
                    } else {
                        let mut post = self.view().board;
                        post.phase = PHASE_SPAWN;
                        post.ply += 1;
                        post
                    };
                    self.spawn_cells = bitboard::cells(post.spawn_bb(0)).collect();
                    self.post = Some(std::sync::Arc::new(post));
                    self.stage = Stage::Spawns;
                    self.idx = 0;
                }
                Stage::Spawns if self.idx >= self.spawn_cells.len() => return RawStep::Leaf,
                Stage::PickNecro if self.idx >= 1 => return RawStep::Leaf,
                Stage::Terminal => return RawStep::Leaf,
                _ => return RawStep::More,
            }
        }
    }

    /// Cheap necessary conditions for the decisions so far (no exact
    /// search): every declared kill has enough reachable attack and the Hall
    /// deficiency bound holds (unfated enemies count as removable);
    /// `positional`: the budgeted positional search too.
    pub fn lite_feasible(&self, positional: bool) -> bool {
        let n_fated = if self.stage == Stage::Fates {
            self.idx
        } else {
            self.enemies.len()
        };
        let open: Bb = self.enemies[n_fated..].iter().fold(0, |b, &x| b | bit(x));
        let decided: &[u8] = match self.stage {
            Stage::Fates => &[],
            Stage::Moves => &self.friends[..self.idx],
            _ => &self.friends,
        };
        if positional {
            return relaxed_feasible_exile(&self.base, &self.spec, decided, open, self.allow_exile);
        }
        let atk = attackers_exile(&self.base, &self.spec, decided, 0, open, self.allow_exile);
        let Some(targets) = kill_targets(&self.base, &self.spec, &atk) else {
            return false;
        };
        if targets.is_empty() {
            return true;
        }
        let a: Vec<assign::Attacker> = atk
            .iter()
            .map(|&(c, _, _)| assign::Attacker {
                cell: c,
                attacks: 1,
            })
            .collect();
        assign::hall_violation(&targets, &a).is_none()
    }

    /// Whether the turn that led to this state (its `done` spec, in the
    /// parent's frame) realizes from `parent`, the turn start it was declared at.
    pub fn turn_realizes_from(&self, parent: &StepState) -> bool {
        let done = self.done();
        if done.necro_pick != NO_NECRO_PICK {
            return parent.base.necro_pick_pending[0]
                && (done.necro_pick as usize) < parent.base.adv_necro_count()
                && (parent.base.avail_adv_necros_mask(0) & (1u8 << done.necro_pick)) != 0;
        }
        attack_part(&parent.base, done).is_some()
    }

    /// A turn completed by [`Self::raw_step_assumed`] counted its attack
    /// phase as one action: set `ply` to the real realization's count.
    pub fn fix_assumed_ply(&mut self, parent: &StepState) {
        if self.done().necro_pick != NO_NECRO_PICK || parent.base.spawn_locked || self.is_terminal() {
            return;
        }
        if let Some(real) = attack_part(&parent.base, self.done()) {
            let assumed = parent.base.ply + 1;
            let ply = self.base.ply + real.ply - assumed;
            let tb = Arc::make_mut(&mut self.base);
            tb.state.ply = ply;
            tb.base_key = OnceLock::new();
        }
    }

    /// Whether the decisions so far (fates and moves) complete to a turn
    /// that realizes: the exact search (`exact_budget`); unknown counts as
    /// feasible.
    pub fn prefix_feasible(&self) -> bool {
        if self.stage.is_joint_stage() {
            return true;
        }
        let n_fated = if self.stage == Stage::Fates {
            self.idx
        } else {
            self.enemies.len()
        };
        let fated = self.enemies[..n_fated].iter().fold(0, |b, &x| b | bit(x));
        let decided = if self.stage == Stage::Moves {
            self.friends[..self.idx].iter().fold(0, |b, &x| b | bit(x))
        } else {
            0
        };
        !matches!(
            exact_realize(&self.base, &self.spec, decided, fated, exact_budget()),
            Exact::Impossible
        )
    }

    // ── Features ─────────────────────────────────────────────────────────────

    /// The projected position and decision markers.
    pub fn view(&self) -> View {
        let mut v = View {
            board: self.base.state.clone(),
            dec_friend: 0,
            dec_enemy: 0,
            dec_spawn: 0,
            next: 0,
            stage: self.stage,
            killed: 0,
            unsummoned: 0,
            gone_units: [0; NUM_UNITS],
        };
        // Fated enemies, from the start-of-turn position (the spawn stage's
        // board has already removed them).
        let n_fated = match self.stage {
            Stage::Terminal | Stage::PickNecro => 0,
            Stage::Fates => self.idx,
            Stage::Moves
            | Stage::Spawns
            | Stage::PostCombatBoard
            | Stage::CombatSpells
            | Stage::EndDurations
            | Stage::CardSettlement => {
                self.enemies.len()
            }
        };
        for &e in &self.enemies[..n_fated] {
            let t = self.spec.targets[e as usize];
            if t == TARGET_STAY {
                continue;
            }
            if let Some((_, unit)) = self.base.piece_at(e) {
                v.gone_units[unit.index()] |= bit(e);
            }
            if t == TARGET_UNSUMMON {
                v.unsummoned |= bit(e);
            } else {
                v.killed |= bit(e);
            }
        }
        match self.stage {
            Stage::Terminal => {}
            Stage::PickNecro => {
                v.next = self.friends.get(self.idx).map_or(0, |&f| bit(f));
            }
            Stage::Fates | Stage::Moves => {
                let b = &mut v.board;
                let n_fates = if self.stage == Stage::Fates {
                    self.idx
                } else {
                    self.enemies.len()
                };
                for &e in &self.enemies[..n_fates] {
                    v.dec_enemy |= bit(e);
                    let t = self.spec.targets[e as usize];
                    if t == TARGET_STAY {
                        continue;
                    }
                    let (side, unit) = b.piece_at(e).expect("enemy");
                    b.cells[e as usize] = 0;
                    b.pstate[e as usize] = 0;
                    if t == TARGET_UNSUMMON {
                        if let Some(slot) = unit.reinforcement_slot() {
                            b.reinforcements[side as usize][slot] =
                                b.reinforcements[side as usize][slot].saturating_add(1);
                        }
                    } else {
                        b.money[side as usize] += b.stats_for(side, unit).rebate;
                    }
                }
                if self.stage == Stage::Moves {
                    // Lift decided movers first, then place them, so moves onto
                    // another mover's origin project correctly.
                    let mut movers = [(0u8, 0u8, 0u8); NUM_CELLS];
                    let n_mov = self.idx;
                    for (mi, &f) in self.friends[..n_mov].iter().enumerate() {
                        let k = self.spec.moves[f as usize];
                        let d = if k == MOVE_EXILE {
                            NO_CELL
                        } else {
                            move_dest_opt(f as usize, k).map_or(f, |x| x as u8)
                        };
                        movers[mi] = (f, d, b.cells[f as usize]);
                    }
                    for &(f, d, _) in &movers[..n_mov] {
                        if d == NO_CELL {
                            b.exile_cell_in_place(f);
                        } else {
                            b.cells[f as usize] = 0;
                        }
                    }
                    for &(_, d, code) in &movers[..n_mov] {
                        if d != NO_CELL {
                            b.cells[d as usize] = code;
                            v.dec_friend |= bit(d);
                        }
                    }
                    // (all moves decided: the declaration's projected board,
                    // raw_step_assumed)
                    v.next = self.friends.get(self.idx).map_or(0, |&f| bit(f));
                } else if !self.lists_ready {
                    // Lazy turn-start sink (`Stage::Fates`, `idx == 0`): `enemies[0]` is always the
                    // enemy necromancer when present (same as `populate_turn_lists`), avoiding RNG/shuffle.
                    if let Some(e) = cells(side_bb(&self.base, 1)).find(|&e| {
                        self.base
                            .piece_at(e)
                            .is_some_and(|(sd, u)| self.base.stats_for(sd, u).necromancer)
                    }) {
                        v.next = bit(e);
                    } else {
                        let mut tmp = self.bare_clone();
                        tmp.ensure_turn_lists();
                        return tmp.view();
                    }
                } else {
                    v.next = self.enemies.get(self.idx).map_or(0, |&e| bit(e));
                }
            }
            Stage::Spawns => {
                let post = self.post.as_ref().expect("spawn phase state");
                v.board = (**post).clone();
                v.dec_friend = side_bb(post, 0);
                v.dec_enemy = side_bb(post, 1);
                for &at in &self.spawn_cells[..self.idx] {
                    v.dec_spawn |= bit(at);
                }
                v.next = bit(self.spawn_cells[self.idx]);
            }
            Stage::PostCombatBoard
            | Stage::CombatSpells
            | Stage::EndDurations
            | Stage::CardSettlement => {
                let post = self.post.as_ref().expect("spell phase state");
                v.board = (**post).clone();
                v.dec_friend = side_bb(post, 0);
                v.dec_enemy = side_bb(post, 1);
                for &at in &self.spawn_cells {
                    v.dec_spawn |= bit(at);
                }
                v.next = 0;
            }
        }
        v
    }
}

/// A tiny unit-capacity max flow (augmenting DFS), for [`StepState::movers_completable`].
struct Flow {
    head: Vec<u32>,
    to: Vec<u32>,
    cap: Vec<i8>,
    next: Vec<u32>,
}

impl Flow {
    fn new(n: usize) -> Self {
        // Room for ~4 edges a node up front: growing edge by edge was ~3% of
        // the tier-2 phase's CPU in reallocations.
        let m = 8 * n;
        Self {
            head: vec![u32::MAX; n],
            to: Vec::with_capacity(m),
            cap: Vec::with_capacity(m),
            next: Vec::with_capacity(m),
        }
    }

    fn add(&mut self, a: usize, b: usize, c: i8) {
        for (x, y, cc) in [(a, b, c), (b, a, 0)] {
            self.to.push(y as u32);
            self.cap.push(cc);
            self.next.push(self.head[x]);
            self.head[x] = (self.to.len() - 1) as u32;
        }
    }

    fn max_flow(&mut self, s: usize, t: usize, want: usize) -> usize {
        let mut flow = 0;
        let mut seen = vec![false; self.head.len()];
        while flow < want {
            seen.iter_mut().for_each(|v| *v = false);
            if !self.augment(s, t, &mut seen) {
                break;
            }
            flow += 1;
        }
        flow
    }

    fn augment(&mut self, v: usize, t: usize, seen: &mut [bool]) -> bool {
        if v == t {
            return true;
        }
        seen[v] = true;
        let mut e = self.head[v];
        while e != u32::MAX {
            let ei = e as usize;
            let w = self.to[ei] as usize;
            if self.cap[ei] > 0 && !seen[w] && self.augment(w, t, seen) {
                self.cap[ei] -= 1;
                self.cap[ei ^ 1] += 1;
                return true;
            }
            e = self.next[ei];
        }
        false
    }
}

/// Realize the fates and moves of `spec` from `base` (spawns ignored). Returns
/// the position after the attack phase closes — the spawn-phase position, or
/// the next turn on turn 0, or a finished game — or `None` if any declared
/// move or kill did not happen.
/// [`attack_part_fast`], then the exact search when the fast realizers miss:
/// complete up to [`EXACT_BUDGET`]. Every realization the step tree commits
/// to goes through here.
pub fn attack_part(base: &MinionsState, spec: &TurnSpec) -> Option<MinionsState> {
    attack_part_exile(base, spec, true)
}

pub fn attack_part_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    allow_exile: bool,
) -> Option<MinionsState> {
    let _suspend = DeadlineSuspendGuard::suspend();
    if let Some(s) = attack_part_fast(base, spec) {
        return Some(s);
    }
    let path = exact_complete_exile(base, spec, allow_exile)?;
    let mut s = base.clone();
    for mv in &path {
        if matches!(mv, MinionsMove::EndPhase)
            && s.winner == 0
            && s.spells_enabled
            && s.spawn_locked
            && s.phase == PHASE_ATTACK
        {
            break;
        }
        s = Minions::apply(&s, mv);
    }
    Some(s)
}

/// Key of a complete declaration at `base`: the position, every friend's
/// destination and every enemy's fate (spawns ignored).
pub(crate) fn exact_key(base: &MinionsState, spec: &TurnSpec) -> u64 {
    let mut h = key_hasher();
    base.key().hash(&mut h);
    if base.spells_enabled {
        base.obs_hash().hash(&mut h);
    }
    for c in 0..NUM_CELLS as u8 {
        if base.piece_at(c).is_some_and(|(sd, _)| sd == 0) {
            let k = spec.moves[c as usize];
            let d = if k == NO_MOVE || k == 0 {
                c
            } else {
                move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            d.hash(&mut h);
        }
    }
    spec.targets.hash(&mut h);
    h.finish()
}

/// Attack-phase paths of complete declarations the exact search found,
/// so committing a declaration never re-runs a search that could run out of
/// budget where the one that offered it did not.
/// Sharded by key so the self-play workers do not serialize on one lock.
type ExactShard =
    std::sync::Mutex<Option<std::collections::HashMap<u64, Vec<MinionsMove>, KeyBuild>>>;

/// The hasher for transposition and cache keys (foldhash, fixed seed: a
/// key's value never leaves the process).
fn key_hasher() -> impl std::hash::Hasher {
    use std::hash::BuildHasher;
    foldhash::quality::FixedState::with_seed(0x6d69_6e69_6f6e_73).build_hasher()
}

/// Sets and maps keyed by [`key_hasher`] values, which need no second hash.
pub(crate) type KeyBuild = std::hash::BuildHasherDefault<KeyPass>;

#[derive(Default)]
pub(crate) struct KeyPass(u64);

impl std::hash::Hasher for KeyPass {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = k;
    }
}
const EXACT_SHARDS: usize = 64;
static EXACT_CACHE: [ExactShard; EXACT_SHARDS] =
    [const { std::sync::Mutex::new(None) }; EXACT_SHARDS];

fn exact_shard(k: u64) -> &'static ExactShard {
    &EXACT_CACHE[(k >> 58) as usize % EXACT_SHARDS]
}

fn exact_cache_get(base: &MinionsState, spec: &TurnSpec) -> Option<Vec<MinionsMove>> {
    let k = exact_key(base, spec);
    exact_shard(k).lock().unwrap().as_ref()?.get(&k).cloned()
}

fn exact_cache_has(base: &MinionsState, spec: &TurnSpec) -> bool {
    exact_cache_has_key(exact_key(base, spec))
}

/// [`exact_cache_has`] for a key already computed.
fn exact_cache_has_key(k: u64) -> bool {
    exact_shard(k)
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|m| m.contains_key(&k))
}

fn exact_cache_put(base: &MinionsState, spec: &TurnSpec, path: &[MinionsMove]) {
    let k = exact_key(base, spec);
    let mut g = exact_shard(k).lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= 200_000 / EXACT_SHARDS {
        m.clear();
    }
    m.insert(k, path.to_vec());
}

/// The attack-phase actions realizing a complete declaration by the exact
/// search (cached).
fn exact_complete(base: &MinionsState, spec: &TurnSpec) -> Option<Vec<MinionsMove>> {
    exact_complete_exile(base, spec, true)
}

/// Escalated DP node cap for complete-declaration realization in [`exact_complete_exile`]
/// before falling back to atomic DFS or `TurnSat`.
const COMPLETE_DP_MAX_NODES: u32 = 32_768;

/// True when `path` contains a terrain-clearing or non-combat spell move (`SpawnTerrain`,
/// `CastSpell3`, or any `CastSpell`/`CastSpell2` outside the combat-spell whitelist).
#[inline]
fn path_has_terrain_op(path: &[MinionsMove]) -> bool {
    path.iter().any(|mv| match *mv {
        MinionsMove::SpawnTerrain { .. } | MinionsMove::CastSpell3 { .. } => true,
        MinionsMove::CastSpell { spell, .. } => {
            !(spell == SpellId::ManaWell
                || spell == SpellId::Repeat
                || spell.is_cat1()
                || spell == SpellId::ImpendingDoom
                || spell == SpellId::Trap)
        }
        MinionsMove::CastSpell2 { spell, .. } => !(spell.is_cat1() || spell.is_cat2a_disp()),
        _ => false,
    })
}

fn exact_complete_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    allow_exile: bool,
) -> Option<Vec<MinionsMove>> {
    let _suspend = DeadlineSuspendGuard::suspend();
    let in_terrain = in_terrain_solve();
    if let Some(p) = exact_cache_get(base, spec) {
        if !in_terrain || !path_has_terrain_op(&p) {
            return Some(p);
        }
    }
    let mut sp = *spec;
    sp.spawns = [0; NUM_CELLS];
    let spell_assist = has_spell_combat_assist(base);
    let terrain_assist = !in_terrain && terrain_clear_masks(base) > 1;
    let spell_or_terrain_assist = spell_assist || terrain_assist;
    if legal_on() || spell_or_terrain_assist {
        let fated: Vec<u8> = cells(side_bb(base, 1)).collect();
        let moved: Vec<u8> = cells(side_bb(base, 0)).collect();
        match combat_check_exile(base, &sp, &fated, &moved, allow_exile) {
            Some(Ok((_, path))) => {
                exact_cache_put(base, spec, &path);
                return Some(path);
            }
            Some(Err(_)) if !spell_assist => return None,
            _ => {}
        }
    }
    if dp_on() {
        let mut log = Vec::new();
        match dp_decide_outcome_bounded(base, &sp, COMPLETE_DP_MAX_NODES, &mut log) {
            DpOutcome::Realized(_) => {
                exact_cache_put(base, spec, &log);
                return Some(log);
            }
            DpOutcome::Impossible => {
                if !spell_or_terrain_assist {
                    return None;
                }
            }
            DpOutcome::Unsupported | DpOutcome::BudgetExhausted => {}
        }
    }
    let t0 = Instant::now();
    // Skip redundant 4096-node `dp_decide_log` inside `exact_realize_exile`: escalated DP above already ran.
    let r = exact_realize_no_dp_exile(
        base,
        &sp,
        side_bb(base, 0),
        side_bb(base, 1),
        exact_budget(),
        allow_exile,
    );
    exact_site(2, t0);
    match r {
        Exact::Found(_, path) => Some(path),
        Exact::Impossible if !spell_or_terrain_assist => None,
        Exact::Unknown | Exact::Impossible => {
            if !legal_on() && !spell_or_terrain_assist {
                let fated: Vec<u8> = cells(side_bb(base, 1)).collect();
                let moved: Vec<u8> = cells(side_bb(base, 0)).collect();
                if let Some(Ok((_, path))) =
                    combat_check_exile(base, &sp, &fated, &moved, allow_exile)
                {
                    exact_cache_put(base, spec, &path);
                    return Some(path);
                }
            }
            if !dp_on() {
                let mut log = Vec::new();
                if matches!(
                    dp_decide_outcome_bounded(base, &sp, COMPLETE_DP_MAX_NODES, &mut log),
                    DpOutcome::Realized(_)
                ) {
                    exact_cache_put(base, spec, &log);
                    return Some(log);
                }
            }
            sat_complete_fallback(base, &sp, allow_exile)
        }
    }
}

/// Completeness backstop for [`exact_complete_exile`] on `Exact::Unknown`: invokes `TurnSat`
/// (bounded by `sat_conflicts()`, default 50k conflicts) to synthesize a verified legal
/// attack-phase action path for a genuinely realizable complete declaration.
fn sat_complete_fallback(
    base: &MinionsState,
    sp: &TurnSpec,
    allow_exile: bool,
) -> Option<Vec<MinionsMove>> {
    if !in_terrain_solve() && terrain_clear_masks(base) > 1 {
        let fated: Vec<u8> = cells(side_bb(base, 1)).collect();
        let moved: Vec<u8> = cells(side_bb(base, 0)).collect();
        if let Some(Ok((_, path))) = combat_check_exile(base, sp, &fated, &moved, allow_exile) {
            exact_cache_put(base, sp, &path);
            return Some(path);
        }
    }
    let mut fixes = Vec::new();
    let mut norm = *sp;
    norm.spawns = [0; NUM_CELLS];
    for e in cells(side_bb(base, 1)) {
        let t = norm.targets[e as usize];
        if t == TARGET_KILL
            && base
                .piece_at(e)
                .is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer)
        {
            return None;
        }
        fixes.push(Fix::Fate { cell: e, t });
    }
    for f in cells(side_bb(base, 0)) {
        let k = match norm.moves[f as usize] {
            NO_MOVE => 0,
            k => k,
        };
        norm.moves[f as usize] = k;
        fixes.push(Fix::Move { cell: f, k });
    }
    let sat_res = if has_spell_combat_assist(base) {
        spell_sat_complete(base, &fixes, allow_exile)
    } else {
        let mut sat = TurnSat::new_with_exile(base, allow_exile);
        sat.complete(&fixes)
    };
    let SatResult::Witness(_, order) = sat_res else {
        return None;
    };
    if sat_verify(base, &norm, &order).is_err() {
        return None;
    }
    let mut s = base.clone();
    let mut path = Vec::with_capacity(order.len() + 1);
    for mv in order {
        if s.winner != 0 {
            break;
        }
        if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } = mv {
            if s.piece_at(to).is_none_or(|(sd, _)| sd == 0) {
                continue;
            }
        }
        if !Minions::is_legal(&s, &mv) {
            return None;
        }
        s = Minions::apply(&s, &mv);
        path.push(mv);
    }
    if s.winner == 0 && s.phase == PHASE_ATTACK {
        if !Minions::is_legal(&s, &MinionsMove::EndPhase) {
            return None;
        }
        path.push(MinionsMove::EndPhase);
    }
    EXACT_SAT_FALLBACK.fetch_add(1, Ordering::Relaxed);
    exact_cache_put(base, sp, &path);
    Some(path)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastCheck {
    Realized,
    Impossible,
    Unknown,
}

/// Three-way verdict from the fast realizers / exact-path cache (with per-thread memo).
/// `FastCheck::Impossible` is returned only when an exact fast path (`try_move_only_fast` or
/// exhaustive `dp_decide_log`) proved no realization exists; budget/deadline cutoffs return
/// `FastCheck::Unknown` and are never cached as impossible or across deadline aborts.
pub(super) fn known_realizable_status(base: &MinionsState, spec: &TurnSpec) -> FastCheck {
    // 2026-11-03: a per-thread memo of the fast realizer's verdicts (`STEPS_KR_MEMO=0` off). The fast realizer was
    // ~17% of self-play CPU, and witness swaps repeat the same candidate at many nodes of one lattice. Keyed like the
    // exact cache (the position and each unit's destination / fate), which is what the realizer reads.
    static ON: OnceLock<bool> = OnceLock::new();
    let use_dp = dp_on();
    if !*ON.get_or_init(|| env::var("STEPS_KR_MEMO").map_or(true, |v| v != "0")) {
        if exact_cache_has(base, spec) {
            return FastCheck::Realized;
        }
        let t0 = Tick::now();
        let (_, status) = attack_part_fast_status(base, spec);
        prof::add(3, t0);
        return status;
    }
    thread_local! {
        static MEMO: RefCell<HashMap<u64, u8, KeyBuild>> =
            RefCell::new(HashMap::with_hasher(KeyBuild::default()));
    }
    let k = exact_key(base, spec);
    if let Some(code) = MEMO.with(|m| m.borrow().get(&k).copied()) {
        match code {
            1 => {
                KR_MEMO[0].fetch_add(1, Ordering::Relaxed);
                return FastCheck::Realized;
            }
            2 => {
                KR_MEMO[0].fetch_add(1, Ordering::Relaxed);
                return FastCheck::Impossible;
            }
            0 if !use_dp => {
                KR_MEMO[0].fetch_add(1, Ordering::Relaxed);
                return FastCheck::Unknown;
            }
            3 if use_dp => {
                KR_MEMO[0].fetch_add(1, Ordering::Relaxed);
                return FastCheck::Unknown;
            }
            _ => {}
        }
    }
    KR_MEMO[1].fetch_add(1, Ordering::Relaxed);
    let status = if exact_cache_has_key(k) {
        FastCheck::Realized
    } else {
        let t0 = Tick::now();
        let (_, st) = attack_part_fast_status(base, spec);
        prof::add(3, t0);
        st
    };
    if !past_deadline() {
        let code = match status {
            FastCheck::Realized => 1,
            FastCheck::Impossible => 2,
            FastCheck::Unknown => {
                if use_dp {
                    3
                } else {
                    0
                }
            }
        };
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() >= 1 << 20 {
                m.clear();
            }
            m.insert(k, code);
        });
    }
    status
}

/// Like [`known_realizable_status`], capping `dp_decide_log_bounded` to `dp_cap` nodes when
/// `dp_cap < dp_max_nodes()` (used by shallow `plan::verify` calls so tail queries cannot burn
/// `256 * 4096` DP nodes). Capped `Unknown` verdicts are never written into the shared memo.
pub(super) fn known_realizable_status_bounded(
    base: &MinionsState,
    spec: &TurnSpec,
    dp_cap: u32,
) -> FastCheck {
    if dp_cap >= dp_max_nodes() {
        return known_realizable_status(base, spec);
    }
    if exact_cache_has(base, spec) {
        return FastCheck::Realized;
    }
    let t0 = Tick::now();
    let (_, status) = attack_part_fast_status_bounded(base, spec, dp_cap);
    prof_add(3, t0);
    status
}

/// The fast realizers, then the exact-path cache: never searches.
fn known_realizable(base: &MinionsState, spec: &TurnSpec) -> bool {
    known_realizable_status(base, spec) == FastCheck::Realized
}

/// [`known_realizable`]'s memo: hits, misses.
pub static KR_MEMO: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two fast realizers: all kills planned at once, then one kill at a
/// time (six rotations of which target goes first). Incomplete: a miss is not
/// a proof. Cheap enough for the witness swap checks.
pub fn attack_part_fast(base: &MinionsState, spec: &TurnSpec) -> Option<MinionsState> {
    let t0 = crate::clock::Tick::now();
    let r = attack_part_fast_inner(base, spec);
    prof::add(3, t0);
    r
}

/// Fast path for acyclic move-only declarations (no declared kills/unsummons):
/// returns `Some(Some(post))` if realizable, `Some(None)` if provably impossible,
/// or `None` to fall back (has kills, a movement cycle, or unusual offsets).
fn try_move_only_fast(base: &MinionsState, spec: &TurnSpec) -> Option<Option<MinionsState>> {
    if base.winner != 0
        || !spec.targets.iter().all(|&t| t == TARGET_STAY)
        || terrain_clear_masks(base) > 1
        || has_spell_combat_assist(base)
    {
        return None;
    }
    let enemies = side_bb(base, 1);
    let mut seen_dest: Bb = 0;
    let mut moving_origins: Bb = 0;
    let mut moving_dests: Bb = 0;
    let mut dest_of = [NO_CELL; NUM_CELLS];
    let mut movers = [(0u8, 0u8); NUM_CELLS];
    let mut nm = 0usize;
    let mut exiles: Bb = 0;
    let mut n_exiles = 0u32;
    for f in cells(side_bb(base, 0)) {
        let k = spec.moves[f as usize];
        if k == MOVE_EXILE {
            if !base.can_exile_piece(f) {
                return Some(None);
            }
            exiles |= bit(f);
            n_exiles += 1;
            continue;
        }
        let d = if k == NO_MOVE || k == 0 {
            f
        } else if let Some(dst) = move_dest_opt(f as usize, k) {
            dst as u8
        } else {
            return None;
        };
        if has(enemies, d) || has(seen_dest, d) {
            return Some(None);
        }
        seen_dest |= bit(d);
        if d != f {
            if !base.can_move_piece(f) {
                return Some(None);
            }
            let Some((_, _)) = base.piece_at(f) else {
                return Some(None);
            };
            let st = base.effective_stats_at(f);
            let pass = base.passable_bb_for_stats(&st, enemies);
            if !has(reachable(bit(f), st.speed, pass), d) {
                return Some(None);
            }
            moving_origins |= bit(f);
            moving_dests |= bit(d);
            dest_of[f as usize] = d;
            movers[nm] = (f, d);
            nm += 1;
        }
    }
    // Check acyclicity of the mover graph (if a cycle exists, fall back to exact cycle handling).
    if moving_origins & moving_dests != 0 {
        let mut left = moving_origins;
        let mut visited: Bb = 0;
        while left != 0 {
            let start = left.trailing_zeros() as u8;
            let mut cur = start;
            let mut path: Bb = 0;
            while has(moving_origins, cur) && !has(visited, cur) {
                if has(path, cur) {
                    return None;
                }
                path |= bit(cur);
                cur = dest_of[cur as usize];
            }
            visited |= path;
            left &= !path;
        }
    }
    let mut s = base.clone();
    for f in cells(exiles) {
        s.exile_cell_in_place(f);
    }
    for &(f, _) in &movers[..nm] {
        s.cells[f as usize] = 0;
        s.pstate[f as usize] = 0;
    }
    for &(f, d) in &movers[..nm] {
        s.cells[d as usize] = base.cells[f as usize];
        s.pstate[d as usize] = base.pstate[f as usize] | MOVED;
    }
    move_spell_cells_batch(&mut s, base, &movers[..nm]);
    s.ply += nm as u32 + n_exiles;
    if s.phase == PHASE_ATTACK && !s.spawn_locked {
        s.phase = PHASE_SPAWN;
        s.ply += 1;
    } else if s.spells_enabled && s.spawn_locked {
        // Stay in PHASE_ATTACK for EndDurations -> CardSettlement before EndPhase.
    } else {
        s = Minions::apply(&s, &MinionsMove::EndPhase);
    }
    Some(Some(s))
}

fn attack_part_fast_status(base: &MinionsState, spec: &TurnSpec) -> (Option<MinionsState>, FastCheck) {
    attack_part_fast_status_bounded(base, spec, dp_max_nodes())
}

fn attack_part_fast_status_bounded(
    base: &MinionsState,
    spec: &TurnSpec,
    dp_cap: u32,
) -> (Option<MinionsState>, FastCheck) {
    let spell_or_terrain_assist = has_spell_combat_assist(base) || terrain_clear_masks(base) > 1;
    if let Some(res) = try_move_only_fast(base, spec) {
        let status = if res.is_some() {
            FastCheck::Realized
        } else if spell_or_terrain_assist {
            FastCheck::Unknown
        } else {
            FastCheck::Impossible
        };
        return (res, status);
    }
    let mut sp = *spec;
    sp.spawns = [0; NUM_CELLS];
    if dp_on() {
        thread_local! {
            static DP_BUF: RefCell<Vec<MinionsMove>> = RefCell::new(Vec::with_capacity(64));
        }
        let outcome = DP_BUF.with(|b| {
            let mut log = b.borrow_mut();
            log.clear();
            dp_decide_outcome_bounded(base, &sp, dp_cap, &mut log)
        });
        match outcome {
            DpOutcome::Realized(s) => return (Some(s), FastCheck::Realized),
            DpOutcome::Impossible => {
                if !spell_or_terrain_assist {
                    return (None, FastCheck::Impossible);
                }
                return (None, FastCheck::Unknown);
            }
            DpOutcome::BudgetExhausted => {
                if past_deadline() || dp_cap < dp_max_nodes() {
                    return (None, FastCheck::Unknown);
                }
            }
            DpOutcome::Unsupported => {
                // Overlapping multi-attacker: fall through to `realize_attack_quiet`
                // (exact `assign.rs` hybrid max-flow) even on shallow `dp_cap`.
                if past_deadline() {
                    return (None, FastCheck::Unknown);
                }
            }
        }
    }
    let r = realize_attack_quiet(base, &sp);
    let s = r.next;
    if s.winner != 0 {
        return (Some(s), FastCheck::Realized); // a won game needs nothing else declared to happen
    }
    let f = r.fidelity;
    if f.done_moves == f.declared_moves
        && f.done_kills == f.declared_kills
        && r.spec.targets == sp.targets
    {
        return (Some(s), FastCheck::Realized);
    }
    // The realizer plans every kill at once; some turns need one kill to open
    // a hex that a unit moves into before it attacks. Try one kill at a time,
    // each declared target first in turn.
    let n_targets = (0..NUM_CELLS)
        .filter(|&c| sp.targets[c] != TARGET_STAY)
        .count();
    match (0..n_targets.min(6)).find_map(|first| realize_sequential(base, &sp, first, None)) {
        Some(s) => (Some(s), FastCheck::Realized),
        None => (None, FastCheck::Unknown),
    }
}

fn attack_part_fast_inner(base: &MinionsState, spec: &TurnSpec) -> Option<MinionsState> {
    attack_part_fast_status(base, spec).0
}

/// The atomic moves that play `done` -- a complete declaration in the
/// canonical frame of `real`'s mover, as [`StepState::done`] holds it -- from
/// the real position `real`, the way the step tree realized it.
pub fn turn_actions(real: &MinionsState, done: &TurnSpec) -> Result<Vec<MinionsMove>> {
    if done.necro_pick != NO_NECRO_PICK {
        if (done.necro_pick as usize) >= real.adv_necro_count() {
            bail!("invalid necro_pick slot {}", done.necro_pick);
        }
        return Ok(vec![MinionsMove::PickNecro(done.necro_pick)]);
    }
    let base = real.canonical();
    if done.spells.pcb_mode == 1 {
        let mut acts = realize_pcb_turn(&base, done, true)
            .map_err(|e| anyhow!("pcb turn realization failed: {e}"))?;
        if real.side == 1 {
            acts.iter_mut().for_each(|m| *m = m.rotated());
        }
        return Ok(acts);
    }
    let mut sp = *done;
    sp.spawns = [0; NUM_CELLS];
    let dp_res = if dp_on() && try_move_only_fast(&base, &sp).is_none() {
        let mut log = Vec::new();
        match dp_decide_log(&base, &sp, &mut log) {
            Some(Some(s)) => Some((log, s)),
            _ => None,
        }
    } else {
        None
    };
    let (mut acts, mut s) = if let Some(pair) = dp_res {
        pair
    } else {
        let r = realize_attack(&base, &sp);
        let f = r.fidelity;
        if r.next.winner != 0
            || (f.done_moves == f.declared_moves
                && f.done_kills == f.declared_kills
                && r.spec.targets == sp.targets)
        {
            (r.actions, r.next)
        } else {
            let n_targets = (0..NUM_CELLS)
                .filter(|&c| sp.targets[c] != TARGET_STAY)
                .count();
            (0..n_targets.min(6))
                .find_map(|first| {
                    let mut log = Vec::new();
                    realize_sequential(&base, &sp, first, Some(&mut log)).map(|s| (log, s))
                })
                .or_else(|| {
                    let path = exact_complete(&base, &sp)?;
                    let mut s = base.clone();
                    let mut kept = Vec::with_capacity(path.len());
                    for mv in path {
                        if matches!(mv, MinionsMove::EndPhase)
                            && s.winner == 0
                            && s.spells_enabled
                            && s.spawn_locked
                            && s.phase == PHASE_ATTACK
                        {
                            break;
                        }
                        s = Minions::apply(&s, &mv);
                        kept.push(mv);
                    }
                    Some((kept, s))
                })
                .ok_or_else(|| anyhow!("the declared attack part does not realize"))?
        }
    };
    let board_reset =
        (!base.post_reset_same_turn && s.post_reset_same_turn) || s.scores != base.scores;
    if s.winner == 0 && !board_reset && s.phase == PHASE_SPAWN {
        for at in 0..NUM_CELLS as u8 {
            let v = done.spawns[at as usize];
            if v == 0 {
                continue;
            }
            let unit = Unit::from_index(v).ok_or_else(|| anyhow!("bad spawn code {v}"))?;
            let slot = unit
                .reinforcement_slot()
                .ok_or_else(|| anyhow!("{unit:?} is not buyable"))?;
            if s.reinforcements[0][slot] == 0 {
                acts.push(MinionsMove::Buy(unit));
                s = Minions::apply(&s, &MinionsMove::Buy(unit));
            }
            acts.push(MinionsMove::Spawn { unit, at });
            s = Minions::apply(&s, &MinionsMove::Spawn { unit, at });
        }
        if s.spells_enabled {
            apply_spell_turn_spec(&mut s, &done.spells, Some(&base), 0, Some(&mut acts));
        }
        acts.push(MinionsMove::EndPhase);
    } else if s.winner == 0
        && !board_reset
        && s.spells_enabled
        && s.spawn_locked
        && s.phase == PHASE_ATTACK
        && s.side == 0
    {
        apply_spell_turn_spec(&mut s, &done.spells, Some(&base), 0, Some(&mut acts));
        acts.push(MinionsMove::EndPhase);
    }
    if real.side == 1 {
        acts.iter_mut().for_each(|m| *m = m.rotated());
    }
    Ok(acts)
}

/// Exact-search nanoseconds and nodes by outcome (found, impossible,
/// out of budget); `[3][0]` counts repeated queries when [`EXACT_DUP`] is on.
/// Atomic exact-search (dfs) queries by budget class (<=100 = plan's shallow verifies, <=1000 = the step budget,
/// <=10k = plan's deep verifies, more = tools) x outcome (found, impossible, out of budget): queries, budget nodes,
/// nanoseconds (2026-11-04: lazy witness resolution -> plan search -> verify dfs is ~14% of self-play CPU).
pub static EXACT_BY_BUDGET: [[[std::sync::atomic::AtomicU64; 3]; 3]; 4] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 3] }; 4];

pub static EXACT_OUTCOME: [[std::sync::atomic::AtomicU64; 2]; 4] = [
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
];

/// Diagnostics: every exact query's key, to count repeats (set by
/// `STEPS_EXACT_DUP`).
pub static EXACT_DUP: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> =
    std::sync::OnceLock::new();

/// Exact-search calls and nanoseconds by call site: fates options, moves
/// options, complete declarations (last unit / commit).
pub static EXACT_SITES: [[std::sync::atomic::AtomicU64; 2]; 3] = [
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
    [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ],
];

fn exact_site(site: usize, t0: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    EXACT_SITES[site][0].fetch_add(1, Relaxed);
    EXACT_SITES[site][1].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
}

/// How much a win's value shrinks by the turn cap (see
/// [`StepState::terminal_value`]): wins are worth 1.0 on turn 0 down to 0.75
/// at the cap.
pub const DEPTH_LAMBDA: f32 = 0.5;

/// The plan-space search in front of the atomic one (`STEPS_PLAN=0` turns
/// it off).
fn plan_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_PLAN").map_or(true, |v| v != "0"))
}

/// Caps multiplier for a second plan search when the first ends unknown
/// (`STEPS_PLAN_RETRY`, default 0 = go straight to the atomic search).
fn plan_retry_scale() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("STEPS_PLAN_RETRY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// The exact search lists only the actions it would keep (`STEPS_EXACT_FILTERED_GEN`, default on; 0 = every legal
/// move, the reference for byte-for-byte checks).
fn filtered_gen() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_EXACT_FILTERED_GEN").map_or(true, |v| v != "0"))
}

/// End a query the plan-space search left unknown instead of handing it to the atomic search
/// (`STEPS_PLAN_NO_HANDOFF=1`; exact46, 2026-11-04: of 91k hand-offs per 180 s the atomic search found 1140 witnesses
/// (0.09% of the plan's 1.33M) for ~86 thread-s, ~3% of worker time; impossible and unknown are both dead ends).
fn no_handoff() -> bool {
    NO_HANDOFF_TL
        .with(|c| c.get())
        .unwrap_or_else(no_handoff_env)
}

fn no_handoff_env_opt() -> Option<bool> {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("STEPS_PLAN_NO_HANDOFF")
            .ok()
            .and_then(|v| match v.as_str() {
                "1" => Some(true),
                "0" => Some(false),
                _ => None,
            })
    })
}

/// `STEPS_PLAN_NO_HANDOFF=1`.
pub fn no_handoff_env() -> bool {
    no_handoff_env_opt().unwrap_or(false)
}

/// Default no-handoff setting for rooted Tier-2 partial queries (`STEPS_PLAN_NO_HANDOFF` if set,
/// else `STEPS_ROOTED_NO_HANDOFF`, defaulting to `true` to avoid 94%-wasted atomic-DFS handoffs).
fn rooted_no_handoff() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        if let Some(v) = no_handoff_env_opt() {
            v
        } else {
            env_var("STEPS_ROOTED_NO_HANDOFF").map_or(true, |v| v != "0")
        }
    })
}

thread_local! {
    static NO_HANDOFF_TL: Cell<Option<bool>> = const { Cell::new(None) };
}

/// This thread's override of [`no_handoff`] (a player's `t1x=nh=`), set at each entry into its tier-1 search.
pub fn set_no_handoff_tl(v: Option<bool>) {
    NO_HANDOFF_TL.with(|c| c.set(v));
}

/// This thread's current override (see [`set_no_handoff_tl`]).
pub fn get_no_handoff_tl() -> Option<bool> {
    NO_HANDOFF_TL.with(|c| c.get())
}

/// Default per-query exact deadline (microseconds) inside rooted Tier-2 `prepare`/`follow_kid`
/// when `STEPS_EXACT_DEADLINE_US` is not explicitly set in the environment.
pub const ROOTED_EXACT_DEADLINE_US: u64 = 2500;

fn exact_deadline_env() -> Option<u64> {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("STEPS_EXACT_DEADLINE_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
    })
}

thread_local! {
    static EXACT_DEADLINE_US_TL: Cell<Option<u64>> = const { Cell::new(None) };
    static DEADLINE_SUSPENDED: Cell<bool> = const { Cell::new(false) };
    static ROOTED_GUARD_ACTIVE_TL: Cell<bool> = const { Cell::new(false) };
    static EXACT_QUERIES_TL: Cell<u64> = const { Cell::new(0) };
    static EXACT_UNKNOWNS_TL: Cell<u64> = const { Cell::new(0) };
}

/// Returns true while executing inside an active `RootedExactGuard` (`advance_rooted`).
pub fn in_rooted_exact_guard() -> bool {
    ROOTED_GUARD_ACTIVE_TL.with(Cell::get)
}

/// Per-thread counts of uncached top-level `exact_realize_exile` calls and `Exact::Unknown`
/// outcomes (used by `advance_rooted` to cap per-lattice exact query churn without counting
/// cheap `XMEMO` hits).
pub fn thread_exact_counts() -> (u64, u64) {
    (
        EXACT_QUERIES_TL.with(Cell::get),
        EXACT_UNKNOWNS_TL.with(Cell::get),
    )
}

/// Scoped guard for rooted Tier-2 search (`advance_rooted`): arms the default per-query exact
/// deadline (`ROOTED_EXACT_DEADLINE_US = 2500` µs, overridden by `STEPS_EXACT_DEADLINE_US` if set)
/// and skips wasted atomic-DFS handoffs on partial queries (overridden by `STEPS_PLAN_NO_HANDOFF` /
/// `STEPS_ROOTED_NO_HANDOFF`). Complete-declaration realization (`attack_part_exile` /
/// `exact_complete_exile`) suspends the deadline automatically.
pub struct RootedExactGuard {
    prev_deadline_us: Option<u64>,
    prev_no_handoff: Option<bool>,
    prev_active: bool,
}

impl RootedExactGuard {
    pub fn enter() -> Self {
        let prev_deadline_us = EXACT_DEADLINE_US_TL.with(|c| {
            let prev = c.get();
            if prev.is_none() {
                c.set(Some(ROOTED_EXACT_DEADLINE_US));
            }
            prev
        });
        let prev_no_handoff = NO_HANDOFF_TL.with(|c| {
            let prev = c.get();
            c.set(Some(rooted_no_handoff()));
            prev
        });
        let prev_active = ROOTED_GUARD_ACTIVE_TL.with(|c| {
            let prev = c.get();
            c.set(true);
            prev
        });
        Self {
            prev_deadline_us,
            prev_no_handoff,
            prev_active,
        }
    }
}

impl Drop for RootedExactGuard {
    fn drop(&mut self) {
        EXACT_DEADLINE_US_TL.with(|c| c.set(self.prev_deadline_us));
        NO_HANDOFF_TL.with(|c| c.set(self.prev_no_handoff));
        ROOTED_GUARD_ACTIVE_TL.with(|c| c.set(self.prev_active));
    }
}

/// Temporarily suspends any active exact query deadline so complete-declaration realization
/// (`finish_moves` / `attack_part_exile` / `exact_complete_exile`) always runs unbounded.
struct DeadlineSuspendGuard {
    prev_suspended: bool,
    prev_deadline: Option<Instant>,
}

impl DeadlineSuspendGuard {
    fn suspend() -> Self {
        let prev_suspended = DEADLINE_SUSPENDED.with(|c| c.replace(true));
        let prev_deadline = DEADLINE.with(|c| c.replace(None));
        Self {
            prev_suspended,
            prev_deadline,
        }
    }
}

impl Drop for DeadlineSuspendGuard {
    fn drop(&mut self) {
        DEADLINE.with(|c| c.set(self.prev_deadline));
        DEADLINE_SUSPENDED.with(|c| c.set(self.prev_suspended));
    }
}

/// Queries the plan-space search handed on, by the atomic search's outcome (found, impossible, unknown): count,
/// nanoseconds. Says what skipping the atomic search after a plan "unknown" would cost.
pub static PLAN_HANDOFF: [[std::sync::atomic::AtomicU64; 2]; 3] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 3];

/// Plan-space search outcomes: found, impossible, handed to the atomic
/// search.
pub static PLAN_STATS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Validation mode (`STEPS_EXACT_FULL_MOVES=1`): the exact search tries every
/// move of every undecided unit, not only attacking and vacating ones.
fn full_moves() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_EXACT_FULL_MOVES").is_ok_and(|v| v == "1"))
}

/// Wall-clock cap on one top-level exact query, plan search and nested
/// verifications included (`STEPS_EXACT_DEADLINE_US`, default 0 = none outside
/// rooted T2, `ROOTED_EXACT_DEADLINE_US` inside [`RootedExactGuard`]). A
/// query past it ends unknown, which is a dead end like an exhausted budget.
/// Self-play waits for the slowest leaf of each wave, and 1% of queries took
/// 35% of the solver's time (gen 146 corpus).
fn exact_deadline() -> Option<Duration> {
    if DEADLINE_SUSPENDED.with(Cell::get) {
        return None;
    }
    let us = exact_deadline_env()
        .unwrap_or_else(|| EXACT_DEADLINE_US_TL.with(Cell::get).unwrap_or(0));
    (us > 0).then(|| Duration::from_micros(us))
}

thread_local!(static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) });

/// Top-level exact queries that ended unknown because of the deadline.
pub static DEADLINE_HITS: AtomicU64 = AtomicU64::new(0);

/// Whether the current top-level query is past its deadline.
pub(crate) fn past_deadline() -> bool {
    DEADLINE.with(|d| d.get().is_some_and(|t| Instant::now() >= t))
}

/// Arms the deadline for a top-level query (nested calls inherit it) and
/// disarms it when the query that armed it returns.
struct DeadlineGuard(bool);

impl DeadlineGuard {
    fn arm() -> Self {
        let Some(d) = exact_deadline() else {
            return Self(false);
        };
        DEADLINE.with(|c| {
            if c.get().is_some() {
                Self(false)
            } else {
                c.set(Some(Instant::now() + d));
                Self(true)
            }
        })
    }
}

impl Drop for DeadlineGuard {
    fn drop(&mut self) {
        if self.0 {
            DEADLINE.with(|c| c.set(None));
        }
    }
}

/// Whether a fates-stage query the plan search left unknown goes on to the
/// atomic search (`STEPS_FATES_ATOMIC=0` skips it: on the gen 146 corpus it
/// found 6 witnesses in 297 queries for 6.6% of the solver's time).
fn fates_atomic() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_FATES_ATOMIC").map_or(true, |v| v != "0"))
}

/// Budget for the first (declared-targets-only) phase of the exact search:
/// `STEPS_EXACT_TWO_PHASE` as a fraction of the budget (default 0 = one phase).
fn two_phase_budget(budget: u32) -> u32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let f = *V.get_or_init(|| {
        std::env::var("STEPS_EXACT_TWO_PHASE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    });
    (budget as f32 * f) as u32
}

/// Prune on the enemy necromancer's remaining health rather than on its
/// being hittable at all (`STEPS_EXACT_NECRO_BOUND=0` restores the old test).
fn necro_bound() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_EXACT_NECRO_BOUND").map_or(true, |v| v != "0"))
}

/// Benchmark switch: the per-target reachability bound instead of the
/// assignment bound (`STEPS_EXACT_OLD_BOUND`).
fn exact_old_bound() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var("STEPS_EXACT_OLD_BOUND").is_ok())
}

/// Lazy witnesses: options only the exact search could confirm are offered
/// once the (necessary) relaxation passes, and the exact search runs when the
/// child is first expanded -- a dead end then, if it finds nothing. Most
/// children are never expanded, so most of those searches never run.
pub static LAZY_WITNESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lazy witnesses: offered, resolved found, resolved dead.
/// Exact-search timeouts handed to SAT ([`StepState::sat_handoff`]): calls, witnesses, refuted, capped.
pub static SAT_HANDOFF: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

thread_local! {
    static UNDECIDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread's last failed [`StepState::resolve_pending`] ended undecided (out of budget) rather than
/// refuted; reading clears it.
pub(crate) fn take_undecided() -> bool {
    UNDECIDED.with(|c| c.replace(false))
}

/// `STEPS_NODECTX` children: context shared (own witness), re-derived, not re-derived (cache fallback); option
/// calls served by the node's context.
pub static NODECTX_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub static LAZY_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `STEPS_DEFER` (2026-11-03, tier-1 throughput): defer tier 2's intermediate witness checks to the turn's
/// end -- the last mover's exact check (`attack_part`) still certifies every complete turn, so turns stay legal;
/// dead branches are only found later. 1: offer what the relaxation (a necessary condition) passes, without the fast
/// realizer / constructor, and never run a deferred search; 2: skip the relaxation too. 0 (default): off.
pub fn defer_level() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("STEPS_DEFER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

#[cfg(test)]
thread_local! {
    static LAZY_WITNESS_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static FATE_DISPROVE_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static EXACT_MEMO_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn lazy_witness() -> bool {
    #[cfg(test)]
    if let Some(v) = LAZY_WITNESS_OVERRIDE.with(Cell::get) {
        return v;
    }
    LAZY_WITNESS.load(Ordering::Relaxed)
}

/// Opt-in (`STEPS_FATE_DISPROVE=1`, legacy default off): use [`disprove_spec`]
/// in `fate_options` (mirroring `move_options_sparse`) to disprove infeasible
/// fates up front and skip redundant `relaxed_feasible` / `known_realizable` misses.
pub(crate) fn fate_disprove_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FATE_DISPROVE_OVERRIDE.with(Cell::get) {
        return v;
    }
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("STEPS_FATE_DISPROVE").is_ok_and(|v| v == "1")
            && env::var("STEPS_DISPROVE").ok().is_none_or(|v| v != "0")
    })
}

/// With lazy witnesses, an option the fast realizer cannot certify goes
/// straight to the deferred exact search instead of the witness constructor:
/// the constructor's cost was paid for every such candidate, the deferred
/// search is paid only for the children ever expanded. The offered options
/// are the same (the constructor only certifies feasible ones); self-play
/// CPU -8% (2026-10-11, ABBA). STEPS_BUILD=1 restores the constructor.
fn skip_build() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("STEPS_BUILD").is_ok_and(|v| v == "1"))
}

/// Witnesses carry no spawns, so a spawn code no unit has marks a deferred
/// one; the rest of the spec is the decisions it has to extend.
const PENDING_MARK: u8 = u8::MAX;

fn pending(spec: TurnSpec) -> TurnSpec {
    crate::tally::add(crate::tally::LAZY + 0, 1);
    let mut w = spec;
    w.spawns = [0; NUM_CELLS];
    w.spawns[0] = PENDING_MARK;
    w
}

fn is_pending(w: &TurnSpec) -> bool {
    w.spawns[0] == PENDING_MARK
}

/// Whether a witness is a deferred search rather than a declaration.
pub(crate) fn witness_is_pending(w: &TurnSpec) -> bool {
    is_pending(w)
}

/// Per-thread timers for the self-play profile (flushed per move).
pub mod prof {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub const N: usize = 7;
    pub const NAMES: [&str; N] = [
        "options",
        "children",
        "views",
        "fast-realize",
        "build-witness",
        "relaxed",
        "movers",
    ];
    thread_local!(static ACC: Cell<[u64; N]> = const { Cell::new([0; N]) });
    pub static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

    #[inline]
    pub fn add(i: usize, t0: crate::clock::Tick) {
        let ns = t0.ns();
        ACC.with(|a| {
            let mut v = a.get();
            v[i] += ns;
            a.set(v);
        });
    }

    pub fn flush() {
        let v = ACC.with(|a| a.replace([0; N]));
        for (t, x) in TOTAL.iter().zip(v) {
            t.fetch_add(x, Ordering::Relaxed);
        }
    }
}

/// Per-candidate outcomes of the option checks, logged while a lattice
/// prepares a node (`cand_log::on`), for `lattice.rs`'s cost breakdown.
/// (2026-11-16) What a sparse option query ([`StepState::compute_options_sparse`]) reports beside its lists.
#[derive(Default)]
pub(crate) struct SparseOut {
    /// Options whose witness is the node's own with the option swapped in (not listed).
    pub same: u64,
    /// Options whose witness is the node's own with `edits[j]` applied, j counting the marked options (not listed).
    pub ed: u64,
    pub edits: Vec<crate::legal::Edits>,
}

thread_local! {
    static WIT_SPARE: std::cell::RefCell<Vec<Vec<TurnSpec>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// (2026-11-16) An empty witness list with room for `cap`, from the recycled ones when there is one
/// ([`recycle_wits`]; an allocation per option query, freed after its prepare, before).
pub(crate) fn wit_vec(cap: usize) -> Vec<TurnSpec> {
    match WIT_SPARE.with(|p| p.borrow_mut().pop()) {
        Some(mut v) => {
            v.reserve(cap);
            v
        }
        None => Vec::with_capacity(cap),
    }
}

/// (2026-11-16) Witness lists back for [`wit_vec`] (emptied; at most 64 kept per thread).
pub(crate) fn recycle_wits(lists: &mut Vec<Vec<TurnSpec>>) {
    WIT_SPARE.with(|p| {
        let mut p = p.borrow_mut();
        for mut l in lists.drain(..) {
            if p.len() >= 64 {
                break;
            }
            l.clear();
            p.push(l);
        }
    });
}

pub mod cand_log {
    use std::cell::{Cell, RefCell};

    /// Rejected by the cheap filters (reach, claims).
    pub const CHEAP: u8 = 0;
    /// The current witness's own choice.
    pub const OWN: u8 = 1;
    /// The witness with the choice swapped in realizes (fast realizer / cache).
    pub const FAST: u8 = 2;
    /// Rejected by the relaxed bound.
    pub const RELAXED: u8 = 3;
    /// Certified by the constructor.
    pub const BUILT: u8 = 4;
    /// Offered with the exact search deferred.
    pub const PENDING: u8 = 5;
    /// The exact search on the spot: found, or not.
    pub const EXACT_OK: u8 = 6;
    pub const EXACT_NO: u8 = 7;
    /// The stage's last variable: the complete declaration realizes, or not.
    pub const LAST_OK: u8 = 8;
    pub const LAST_NO: u8 = 9;
    /// Certified by a known witness of the lattice (its pool).
    pub const POOL: u8 = 10;
    /// Refuted by a known infeasible subset (the lattice's nogoods).
    pub const NOGOOD: u8 = 11;
    pub const N: usize = 12;
    pub const NAMES: [&str; N] = [
        "cheap", "own", "fast", "relaxed", "built", "pending", "exact+", "exact-", "last+",
        "last-", "pool", "nogood",
    ];
    /// Classes that offer the choice.
    pub fn offers(c: u8) -> bool {
        matches!(c, OWN | FAST | BUILT | PENDING | EXACT_OK | LAST_OK | POOL)
    }

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static LOG: RefCell<Vec<(u8, u8, u32)>> = const { RefCell::new(Vec::new()) };
        static SPARE: RefCell<Vec<Vec<(u8, u8, u32)>>> = const { RefCell::new(Vec::new()) };
    }

    pub fn on(v: bool) {
        ON.with(|o| o.set(v));
        LOG.with(|l| l.borrow_mut().clear());
    }

    /// (2026-11-16) The log held by one option query for its duration (two thread-local lookups and a RefCell borrow
    /// per candidate before); put back, in order, when dropped. Nothing the query calls logs.
    /// (2026-11-16) Candidates are timed in one option query of every [`SAMPLE`] per thread, their times scaled by
    /// it (unbiased totals and shares; the clock reads were ~4% of tier-2 wall time). Times are chained:
    /// [`Local::mark`] once where the candidate loop starts, then each candidate's runs from the previous entry (or
    /// the mark) to its own; the loop's own steps between candidates count to the next one.
    pub struct Local(Option<Vec<(u8, u8, u32)>>, u64, bool);

    pub const SAMPLE: u32 = 16;

    thread_local! {
        static NTH: Cell<u32> = const { Cell::new(0) };
    }

    impl Local {
        #[inline]
        pub fn begin() -> Local {
            if ON.with(|o| o.get()) {
                let timed = NTH.with(|c| {
                    let n = c.get();
                    c.set(if n + 1 == SAMPLE { 0 } else { n + 1 });
                    n == 0
                });
                // (2026-11-17) a timed query's clock starts here: an add before any mark measured from tick 0 (the
                // counter since boot, capped at u32::MAX per candidate), which wrecked latgen's check-time shares
                let t0 = if timed { crate::clock::Tick::now().raw_ticks() } else { 0 };
                Local(Some(LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))), t0, timed)
            } else {
                Local(None, 0, false)
            }
        }

        /// Start the clock for the next candidate.
        #[inline]
        pub fn mark(&mut self) {
            if self.2 {
                self.1 = crate::clock::Tick::now().raw_ticks();
            }
        }

        #[inline]
        pub fn add(&mut self, choice: u8, class: u8) {
            if let Some(v) = &mut self.0 {
                let ns = if self.2 {
                    let now = crate::clock::Tick::now().raw_ticks();
                    let d = now.wrapping_sub(self.1);
                    self.1 = now;
                    d.saturating_mul(u64::from(SAMPLE)).min(u64::from(u32::MAX)) as u32
                } else {
                    0
                };
                v.push((choice, class, ns));
            }
        }
    }

    impl Drop for Local {
        fn drop(&mut self) {
            if let Some(v) = self.0.take() {
                LOG.with(|l| {
                    let mut l = l.borrow_mut();
                    debug_assert!(l.is_empty(), "a nested option query logged");
                    *l = v;
                });
            }
        }
    }

    #[inline]
    pub fn add(choice: u8, class: u8, t0: crate::clock::Tick) {
        if ON.with(|o| o.get()) {
            // (2026-11-15) raw ticks (the per-candidate float conversion was ~0.5% of tier 2); summed then converted
            let ns = t0.ticks().min(u64::from(u32::MAX)) as u32;
            LOG.with(|l| l.borrow_mut().push((choice, class, ns)));
        }
    }

    /// The entries logged since the last take: (choice, class, clock ticks).
    pub fn take() -> Vec<(u8, u8, u32)> {
        // (2026-11-15) the next variable's log starts at the size this one reached (it regrew from empty each time)
        // (2026-11-16) from the recycled logs when there is one (an allocation and a free per variable before)
        let spare = SPARE.with(|p| p.borrow_mut().pop());
        LOG.with(|l| {
            let mut l = l.borrow_mut();
            let next = match spare {
                Some(v) => v,
                None => Vec::with_capacity(l.capacity().max(8)),
            };
            std::mem::replace(&mut *l, next)
        })
    }

    /// (2026-11-16) Logs [`take`] handed out, back for reuse (emptied; at most 64 kept per thread).
    pub fn recycle<T>(logs: Vec<(T, Vec<(u8, u8, u32)>)>) {
        SPARE.with(|p| {
            let mut p = p.borrow_mut();
            for (_, mut l) in logs {
                if p.len() >= 64 {
                    break;
                }
                l.clear();
                p.push(l);
            }
        });
    }
}

/// Search nodes [`exact_realize`] may visit before giving up. An exhausted
/// budget is a dead end, the same as "impossible". Self-play ABBA on gen55
/// (2026-09-28): 5000 -> 1000 is +30% expansions/s for ~7% of exact-found
/// witnesses lost; 400 is another +12% for ~13% lost.
pub const EXACT_BUDGET: u32 = 1_000;

/// Transpositions the exact search may meet per node of budget before it
/// gives up (they are cheap but not free: a clone, an apply and a hash).
/// `STEPS_EXACT_HIT_MULT` overrides it for benchmarks.
pub const EXACT_HIT_MULT: u64 = 4;

fn exact_hit_mult() -> u64 {
    static M: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("STEPS_EXACT_HIT_MULT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(EXACT_HIT_MULT)
    })
}

/// [`EXACT_BUDGET`], or `STEPS_EXACT_BUDGET` if set (for benchmarks).
pub fn exact_budget() -> u32 {
    static B: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    let (a, b) = *B.get_or_init(|| {
        let a = std::env::var("STEPS_EXACT_BUDGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(EXACT_BUDGET);
        let b = std::env::var("STEPS_EXACT_BUDGET2")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(a);
        (a, b)
    });
    // `LATTICE_FLIP_WHAT=xbudget`: arm 1 uses STEPS_EXACT_BUDGET2 (in-process throughput A/B; it changes which options
    // count as legal, so strength is a separate test)
    if crate::lattice::flip_applies("xbudget") && crate::lattice::flip_arm() == 1 {
        b
    } else {
        a
    }
}

/// Outcome of [`exact_realize`].
#[derive(Clone)]
pub enum Exact {
    /// A completed declaration and the attack-phase actions that realize it
    /// (ending with the `EndPhase` into the spawn phase unless the game was
    /// won on the way).
    Found(TurnSpec, Vec<MinionsMove>),
    /// No sequence of legal actions realizes the decisions.
    Impossible,
    /// The budget ran out first.
    Unknown,
}

/// Counters for how often the exact search runs and what it concludes.
pub static EXACT_STATS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0), // found
    std::sync::atomic::AtomicU64::new(0), // impossible
    std::sync::atomic::AtomicU64::new(0), // unknown (budget)
    std::sync::atomic::AtomicU64::new(0), // nanoseconds spent
];

/// Exact-search queries to a file for offline solver work: every
/// `STEPS_EXACT_DUMP_EVERY`-th call (default 1) is appended to the file named
/// by `STEPS_EXACT_DUMP`, as a fixed-size [`encode_query`] record.
/// `STEPS_EXACT_DUMP_MIN_US` keeps only calls that took at least that long.
#[allow(clippy::type_complexity)]
static EXACT_DUMP: std::sync::OnceLock<Option<(std::sync::Mutex<std::fs::File>, u64, u64)>> =
    std::sync::OnceLock::new();
static EXACT_DUMP_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn dump_query(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    outcome: u8,
    nodes: u32,
    ns: u64,
) {
    use std::io::Write;
    let d = EXACT_DUMP.get_or_init(|| {
        let path = std::env::var("STEPS_EXACT_DUMP").ok()?;
        let every = std::env::var("STEPS_EXACT_DUMP_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1u64)
            .max(1);
        let min_ns = std::env::var("STEPS_EXACT_DUMP_MIN_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            * 1000;
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()?;
        Some((std::sync::Mutex::new(f), every, min_ns))
    });
    let Some((f, every, min_ns)) = d else { return };
    if ns < *min_ns {
        return;
    }
    if EXACT_DUMP_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % every != 0 {
        return;
    }
    let rec = encode_query(base, spec, decided, fated, outcome, nodes, ns);
    let _ = f.lock().unwrap().write_all(&rec);
}

/// Legacy bytes per [`encode_query`] record (pre-random-map, no graveyards/water tail).
pub const LEGACY_QUERY_BYTES: usize = NUM_CELLS * 2
    + 4
    + 2 * BUYABLE.len()
    + 4
    + 2 * ADJ_WINDOW
    + 5
    + NUM_CELLS * 3
    + 32
    + 1
    + 4
    + 8;

/// Bytes per [`encode_query`] record (v2: appends 16-byte `graveyards` + 16-byte `water`).
pub const QUERY_BYTES: usize = LEGACY_QUERY_BYTES + 32;

fn query_stride(len: usize) -> usize {
    if len > 0 && len % QUERY_BYTES == 0 {
        QUERY_BYTES
    } else if len > 0 && len % LEGACY_QUERY_BYTES == 0 {
        LEGACY_QUERY_BYTES
    } else {
        QUERY_BYTES
    }
}

/// One exact-search query: the state, the partial declaration, the decided
/// and fated masks, and how the search that met it ended (0 found,
/// 1 impossible, 2 out of budget) with its node count and time.
pub fn encode_query(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    outcome: u8,
    nodes: u32,
    ns: u64,
) -> Vec<u8> {
    let mut r = Vec::with_capacity(QUERY_BYTES);
    r.extend_from_slice(&base.cells);
    r.extend_from_slice(&base.pstate);
    for m in base.money {
        r.extend_from_slice(&m.to_le_bytes());
    }
    for side in base.reinforcements {
        r.extend_from_slice(&side);
    }
    r.push(base.side);
    r.push(base.phase);
    r.extend_from_slice(&base.turn.to_le_bytes());
    for h in base.nw_hist {
        r.extend_from_slice(&h.to_le_bytes());
    }
    r.extend_from_slice(&base.ply.to_le_bytes());
    r.push(base.winner);
    r.extend_from_slice(&spec.moves);
    r.extend_from_slice(&spec.targets);
    r.extend_from_slice(&spec.spawns);
    r.extend_from_slice(&decided.to_le_bytes());
    r.extend_from_slice(&fated.to_le_bytes());
    r.push(outcome);
    r.extend_from_slice(&nodes.to_le_bytes());
    r.extend_from_slice(&ns.to_le_bytes());
    r.extend_from_slice(&base.graveyards.to_le_bytes());
    r.extend_from_slice(&base.water.to_le_bytes());
    debug_assert_eq!(r.len(), QUERY_BYTES);
    r
}

/// Replay a query corpus through [`exact_realize`] at `budget`: outcome counts
/// against the recorded ones, and time. `limit` 0 = all.
pub fn exact_bench(
    path: &std::path::Path,
    budget: u32,
    limit: usize,
    labels_out: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let bytes = std::fs::read(path)?;
    let stride = query_stride(bytes.len());
    let n = bytes.len() / stride;
    let n = if limit > 0 { n.min(limit) } else { n };
    // Rows by ground truth instead of the recorded outcome, if given.
    let truth = std::env::var("EXACT_TRUTH")
        .ok()
        .map(std::fs::read)
        .transpose()?;
    // Score the plan-space search alone (`EXACT_PLAN_ONLY=1`).
    let plan_only = std::env::var("EXACT_PLAN_ONLY").is_ok_and(|v| v == "1");
    let mut bad_witness = 0u64;
    let mut explained = 0;
    let (mut replay_ok, mut replay_bad) = (0u64, 0u64);
    // Validate plan "impossible" claims with the unrestricted exact search
    // (`EXACT_PLAN_VALIDATE=<n>` hard queries; run with STEPS_EXACT_FULL_MOVES=1).
    let mut validate_left: u64 = std::env::var("EXACT_PLAN_VALIDATE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let (mut validate_wrong, mut validate_imp, mut validate_unk) = (0u64, 0u64, 0u64);
    let q_hard = |rec: u8| rec != 0;
    // [recorded][now]: found / impossible / unknown
    let mut table = [[0u64; 3]; 3];
    let mut ns_by = [[0u64; 3]; 3];
    let mut nodes_found = Vec::new();
    let mut labels = Vec::with_capacity(n);
    for (qi, r) in bytes.chunks_exact(stride).take(n).enumerate() {
        let (base, spec, decided, fated, was, _, _) = decode_query(r);
        let was_rec = was;
        let was = truth.as_ref().map_or(was, |t| t[qi]);
        let t0 = std::time::Instant::now();
        let now = if plan_only {
            match plan::plan_realize(&base, &spec, decided, fated) {
                plan::Plan::Found(w) => {
                    // A plan's witness must be a real completion.
                    let ok = (0..NUM_CELLS).all(|c| {
                        (!has(decided, c as u8) || w.moves[c] == spec.moves[c])
                            && (!has(fated, c as u8) || w.targets[c] == spec.targets[c])
                    }) && (attack_part_fast(&base, &w).is_some()
                        || matches!(
                            exact_realize(&base, &w, side_bb(&base, 0), side_bb(&base, 1), 200_000),
                            Exact::Found(..)
                        ));
                    if !ok {
                        bad_witness += 1;
                    }
                    if truth.as_ref().is_some_and(|t| t[qi] != 0) {
                        match replay_check(&base, &w) {
                            Ok(()) => replay_ok += 1,
                            Err(e) => {
                                replay_bad += 1;
                                if replay_bad <= 5 {
                                    println!("replay failed: {e}");
                                }
                            }
                        }
                    }
                    0
                }
                plan::Plan::Impossible => {
                    if validate_left > 0 && q_hard(was_rec) {
                        validate_left -= 1;
                        match exact_realize(&base, &spec, decided, fated, 300_000) {
                            Exact::Found(w, _) => {
                                validate_wrong += 1;
                                if validate_wrong <= 3 {
                                    println!(
                                        "PLAN WRONG: {}",
                                        describe_query(&(
                                            base.clone(),
                                            spec,
                                            decided,
                                            fated,
                                            0,
                                            0,
                                            0
                                        ))
                                    );
                                    println!("  witness moves/targets differ from plan model; replay {:?}", replay_check(&base, &w));
                                }
                            }
                            Exact::Impossible => validate_imp += 1,
                            Exact::Unknown => validate_unk += 1,
                        }
                    }
                    if std::env::var("EXACT_PLAN_EXPLAIN").is_ok()
                        && truth.as_ref().is_some_and(|t| t[qi] == 0)
                        && explained < 12
                    {
                        if let Exact::Found(w, _) =
                            exact_realize(&base, &spec, decided, fated, 200_000)
                        {
                            explained += 1;
                            println!(
                                "MISS (decided {}, fated {}): {}",
                                decided.count_ones(),
                                fated.count_ones(),
                                plan::explain_miss(&base, &spec, decided, fated, &w)
                            );
                        }
                    }
                    1
                }
                plan::Plan::Unknown => 2,
            }
        } else {
            match exact_realize(&base, &spec, decided, fated, budget) {
                Exact::Found(..) => 0,
                Exact::Impossible => 1,
                Exact::Unknown => 2,
            }
        };
        let ns = t0.elapsed().as_nanos() as u64;
        labels.push(now as u8);
        table[was.min(2) as usize][now] += 1;
        ns_by[was.min(2) as usize][now] += ns;
        if now == 0 {
            nodes_found.push(ns);
        }
    }
    if let Some(p) = labels_out {
        std::fs::write(p, &labels)?;
    }
    if plan_only {
        println!("plan witnesses that do not realize or contradict the query: {bad_witness}");
        println!("plan witnesses for queries labelled not-found, replayed move by move: {replay_ok} legal, {replay_bad} not");
        let w: Vec<u64> = plan::INCOMPLETE
            .iter()
            .map(|x| x.load(std::sync::atomic::Ordering::Relaxed))
            .collect();
        println!("plan incomplete reasons: extras over cap {}, placement nodes {}, verifications {}, exact verify out of budget {}", w[0], w[1], w[2], w[3]);
        println!("plan impossible claims checked by the unrestricted search: {validate_imp} confirmed, {validate_wrong} WRONG, {validate_unk} undecided");
    }
    println!("{n} queries at budget {budget} (rows: recorded found/impossible/unknown; cols: now)");
    let name = ["found", "impossible", "unknown"];
    for (i, row) in table.iter().enumerate() {
        println!(
            "  {:>10}: {:>8} {:>8} {:>8}   ms: {:>9.1} {:>9.1} {:>9.1}",
            name[i],
            row[0],
            row[1],
            row[2],
            ns_by[i][0] as f64 * 1e-6,
            ns_by[i][1] as f64 * 1e-6,
            ns_by[i][2] as f64 * 1e-6
        );
    }
    nodes_found.sort_unstable();
    if !nodes_found.is_empty() {
        let q = |f: f64| nodes_found[((nodes_found.len() - 1) as f64 * f) as usize] as f64 * 1e-3;
        println!(
            "  time of found calls, us: p50 {:.0} p90 {:.0} p99 {:.0} max {:.0}",
            q(0.5),
            q(0.9),
            q(0.99),
            q(1.0)
        );
    }
    Ok(())
}

/// Profile a query corpus against ground-truth `labels` (from
/// `steps-exact-bench --labels-out` at a large budget), and score the
/// candidate impossibility checks in [`impossible_checks`]: how many
/// labelled-impossible queries each catches, and how many feasible ones it
/// wrongly rejects (must be 0).
pub fn exact_diag(path: &std::path::Path, labels: &std::path::Path) -> anyhow::Result<()> {
    let bytes = std::fs::read(path)?;
    let labels = std::fs::read(labels)?;
    let stride = query_stride(bytes.len());
    let qs: Vec<Query> = bytes.chunks_exact(stride).map(decode_query).collect();
    anyhow::ensure!(labels.len() <= qs.len(), "more labels than queries");
    // Feature profile of the hard queries (recorded out of budget).
    let name = ["found", "impossible", "unknown"];
    for lab in 0..3u8 {
        let hard: Vec<&Query> = qs
            .iter()
            .zip(&labels)
            .filter(|(q, &l)| q.4 == 2 && l == lab)
            .map(|(q, _)| q)
            .collect();
        if hard.is_empty() {
            continue;
        }
        let n = hard.len() as f64;
        let mean = |f: &dyn Fn(&Query) -> f64| hard.iter().map(|q| f(q)).sum::<f64>() / n;
        let friends = |q: &Query| {
            (0..NUM_CELLS as u8)
                .filter(|&c| q.0.piece_at(c).is_some_and(|(sd, _)| sd == 0))
                .count() as f64
        };
        let enemies = |q: &Query| {
            (0..NUM_CELLS as u8)
                .filter(|&c| q.0.piece_at(c).is_some_and(|(sd, _)| sd != 0))
                .count() as f64
        };
        let kills = |q: &Query| {
            bitboard::cells(q.3)
                .filter(|&e| q.1.targets[e as usize] != TARGET_STAY)
                .count() as f64
        };
        println!(
            "hard {:>10}: {:>5} | moves-stage {:.2} | friends {:.1} enemies {:.1} fated {:.1} kills {:.1} decided {:.1}",
            name[lab as usize],
            hard.len(),
            mean(&|q| f64::from(u8::from(q.2 != 0))),
            mean(&friends),
            mean(&enemies),
            mean(&|q| q.3.count_ones() as f64),
            mean(&kills),
            mean(&|q| q.2.count_ones() as f64),
        );
    }
    // Moves-stage queries: are the ones still needing search those where some
    // friend that could reach a fated target is undecided?
    {
        let relevant_undecided = |q: &Query| -> bool {
            let (base, spec, decided, fated) = (&q.0, &q.1, q.2, q.3);
            let targets: Vec<u8> = bitboard::cells(fated)
                .filter(|&e| spec.targets[e as usize] != TARGET_STAY)
                .collect();
            (0..NUM_CELLS as u8).any(|a| {
                let Some((sd, u)) = base.piece_at(a) else {
                    return false;
                };
                if sd != 0 || has(decided, a) || !base.can_attack_piece(a, u) {
                    return false;
                }
                let st = base.effective_stats_at(a);
                let ends = if base.can_move_piece(a) && !st.lumbering {
                    let pass = base.passable_bb_for_stats(&st, 0);
                    reachable(bit(a), st.speed, pass)
                } else {
                    bit(a)
                };
                targets
                    .iter()
                    .any(|&t| ends & bitboard::reachable(bit(t), st.range, FULL) & !bit(t) != 0)
            })
        };
        let mut rows = [[0u64; 2]; 3];
        let mut ns = [[0u64; 2]; 3];
        let mut shown = 0;
        let show_moves: usize = std::env::var("DIAG_SHOW_MOVES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        for (q, &l) in qs.iter().zip(&labels) {
            if q.2 == 0 {
                continue;
            }
            let r = usize::from(relevant_undecided(q));
            if r == 0 && q.4 == 2 && shown < show_moves {
                shown += 1;
                println!(
                    "truth {}:\n{}",
                    ["found", "impossible", "unknown"][l.min(2) as usize],
                    describe_query(q)
                );
            }
            rows[q.4.min(2) as usize][r] += 1;
            ns[q.4.min(2) as usize][r] += q.6;
            let _ = l;
        }
        for (i, n) in ["found", "impossible", "out of budget"].iter().enumerate() {
            println!(
                "moves-stage, recorded {n:>13}: attack-relevant all decided {} ({:.0} ms) | some undecided {} ({:.0} ms)",
                rows[i][0], ns[i][0] as f64 * 1e-6, rows[i][1], ns[i][1] as f64 * 1e-6
            );
        }
    }
    // Fate-stage hard queries: how many declare the enemy necromancer killed,
    // and how many unfated enemies are still open.
    {
        let mut rows = [[0u64; 2]; 3];
        let mut unf = [0f64; 3];
        for (q, &l) in qs.iter().zip(&labels) {
            if q.2 != 0 || q.4 != 2 {
                continue;
            }
            let necro_kill = bitboard::cells(q.3).any(|e| {
                q.1.targets[e as usize] == TARGET_KILL
                    && q.0
                        .piece_at(e)
                        .is_some_and(|(sd, u)| sd != 0 && q.0.stats_for(sd, u).necromancer)
            });
            rows[l.min(2) as usize][usize::from(necro_kill)] += 1;
            let enemies = (0..NUM_CELLS as u8)
                .filter(|&c| q.0.piece_at(c).is_some_and(|(sd, _)| sd != 0))
                .count();
            unf[l.min(2) as usize] += (enemies - q.3.count_ones() as usize) as f64;
        }
        for (i, n) in name.iter().enumerate() {
            let tot = (rows[i][0] + rows[i][1]).max(1);
            println!(
                "fates-stage hard, truth {n:>10}: {tot} | necromancer KILL declared {} | mean unfated enemies {:.1}",
                rows[i][1],
                unf[i] / tot as f64
            );
        }
    }
    // Candidate checks.
    for (cname, check) in impossible_checks() {
        let (mut caught, mut imp, mut wrong, mut feas) = (0, 0, 0, 0);
        let (mut caught_easy, mut imp_easy) = (0, 0);
        let t0 = std::time::Instant::now();
        for (q, &l) in qs.iter().zip(&labels) {
            let says = check(q);
            match l {
                0 => {
                    feas += 1;
                    if says {
                        wrong += 1;
                    }
                }
                1 if q.4 == 2 => {
                    imp += 1;
                    if says {
                        caught += 1;
                    }
                }
                1 => {
                    imp_easy += 1;
                    if says {
                        caught_easy += 1;
                    }
                }
                _ => {}
            }
        }
        println!(
            "check {cname:>18}: hard impossible caught {caught}/{imp}, easy impossible {caught_easy}/{imp_easy}, feasible wrongly rejected {wrong}/{feas}, {:.1} us/query",
            t0.elapsed().as_secs_f64() * 1e6 / labels.len() as f64
        );
    }
    // A few hard impossible queries, readable.
    let show: usize = std::env::var("DIAG_SHOW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    for q in qs
        .iter()
        .zip(&labels)
        .filter(|(q, &l)| q.4 == 2 && l == 1)
        .map(|(q, _)| q)
        .take(show)
    {
        println!("{}", describe_query(q));
    }
    Ok(())
}

/// A query as text: every piece with its fate or declared move.
pub fn describe_query(q: &Query) -> String {
    let (base, spec, decided, fated) = (&q.0, &q.1, q.2, q.3);
    let mut out = format!("turn {} money {:?}\n", base.turn, base.money);
    for c in 0..NUM_CELLS as u8 {
        let Some((sd, u)) = base.piece_at(c) else {
            continue;
        };
        let what = if sd == 0 {
            if has(decided, c) {
                let k = spec.moves[c as usize];
                if k == MOVE_EXILE {
                    "-> EXILE".to_string()
                } else {
                    let d = if k == NO_MOVE || k == 0 {
                        c
                    } else {
                        move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                    };
                    format!("-> {}", cell_name(d))
                }
            } else {
                "free".to_string()
            }
        } else if has(fated, c) {
            ["stay", "KILL", "UNSUMMON"][spec.targets[c as usize] as usize].to_string()
        } else {
            "unfated".to_string()
        };
        out += &format!(
            "  {} {} {:?} {} {} {}\n",
            if sd == 0 { "F" } else { "E" },
            crate::map::cell_name(c),
            u,
            if sd == 0 { "spent" } else { "dmg" },
            if sd == 0 {
                u16::from(base.attack_spent(c))
            } else {
                base.damage_on(c)
            },
            what
        );
    }
    out
}

/// Candidate necessary conditions: `true` means "provably impossible".
fn impossible_checks() -> Vec<(&'static str, fn(&Query) -> bool)> {
    vec![("none", |_q: &Query| false)]
}

/// Independent check of a complete declaration `w` (debugging): an action
/// sequence from any realizer, replayed move by move against the rules, and
/// the end position checked against every declared fate and destination.
pub(crate) fn replay_check(base: &MinionsState, w: &TurnSpec) -> Result<(), String> {
    let mut sp = *w;
    sp.spawns = [0; NUM_CELLS];
    let r = crate::turn::realize_attack(base, &sp);
    let f = r.fidelity;
    let acts = if r.next.winner != 0
        || (f.done_moves == f.declared_moves
            && f.done_kills == f.declared_kills
            && r.spec.targets == sp.targets)
    {
        r.actions
    } else {
        let n_targets = (0..NUM_CELLS)
            .filter(|&c| sp.targets[c] != TARGET_STAY)
            .count();
        (0..n_targets.min(6))
            .find_map(|first| {
                let mut log = Vec::new();
                realize_sequential(base, &sp, first, Some(&mut log)).map(|_| log)
            })
            .or_else(|| {
                match exact_realize(base, &sp, side_bb(base, 0), side_bb(base, 1), 200_000) {
                    Exact::Found(_, p) => Some(p),
                    _ => None,
                }
            })
            .ok_or("no realizer produced actions")?
    };
    let mut s = base.clone();
    for mv in &acts {
        if !Minions::is_legal(&s, mv) {
            return Err(format!("illegal {mv:?}"));
        }
        s = Minions::apply(&s, mv);
    }
    if s.winner == 1 {
        return Ok(());
    }
    for c in 0..NUM_CELLS as u8 {
        if let Some((sd, u)) = base.piece_at(c) {
            if sd != 0 {
                let here = s.piece_at(c);
                let alive = here.is_some_and(|(sd2, u2)| sd2 != 0 && u2 == u);
                match w.targets[c as usize] {
                    TARGET_STAY if !alive || s.damage_on(c) != 0 => {
                        return Err(format!("{} should stay unhurt", crate::map::cell_name(c)))
                    }
                    TARGET_KILL | TARGET_UNSUMMON if alive => {
                        return Err(format!("{} should be gone", crate::map::cell_name(c)))
                    }
                    _ => {}
                }
            } else {
                let k = w.moves[c as usize];
                if k == MOVE_EXILE {
                    continue;
                }
                let d = if k == NO_MOVE || k == 0 {
                    c
                } else {
                    move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                };
                if d == NO_CELL || !s.piece_at(d).is_some_and(|(sd2, u2)| sd2 == 0 && u2 == u) {
                    return Err(format!(
                        "{:?} from {} not at {}",
                        u,
                        cell_name(c),
                        cell_name(d)
                    ));
                }
            }
        }
    }
    Ok(())
}

/// A query decoded from [`encode_query`]:
/// (state, declaration, decided, fated, outcome, nodes, ns).
pub type Query = (MinionsState, TurnSpec, Bb, Bb, u8, u32, u64);

pub fn decode_query(r: &[u8]) -> Query {
    let mut at = 0;
    let mut take = |n: usize| {
        let s = &r[at..at + n];
        at += n;
        s
    };
    let mut base = MinionsState::with_bid(0);
    base.cells.copy_from_slice(take(NUM_CELLS));
    base.pstate.copy_from_slice(take(NUM_CELLS));
    for m in base.money.iter_mut() {
        *m = u16::from_le_bytes(take(2).try_into().unwrap());
    }
    for side in base.reinforcements.iter_mut() {
        let n = side.len();
        side.copy_from_slice(take(n));
    }
    base.side = take(1)[0];
    base.phase = take(1)[0];
    base.turn = u16::from_le_bytes(take(2).try_into().unwrap());
    base.spawn_locked = base.turn == 0;
    for h in base.nw_hist.iter_mut() {
        *h = i16::from_le_bytes(take(2).try_into().unwrap());
    }
    base.ply = u32::from_le_bytes(take(4).try_into().unwrap());
    base.winner = take(1)[0];
    let mut spec = TurnSpec::empty();
    spec.moves.copy_from_slice(take(NUM_CELLS));
    spec.targets.copy_from_slice(take(NUM_CELLS));
    spec.spawns.copy_from_slice(take(NUM_CELLS));
    let decided = Bb::from_le_bytes(take(16).try_into().unwrap());
    let fated = Bb::from_le_bytes(take(16).try_into().unwrap());
    let outcome = take(1)[0];
    let nodes = u32::from_le_bytes(take(4).try_into().unwrap());
    let ns = u64::from_le_bytes(take(8).try_into().unwrap());
    if r.len() >= QUERY_BYTES {
        base.graveyards = Bb::from_le_bytes(take(16).try_into().unwrap());
        base.water = Bb::from_le_bytes(take(16).try_into().unwrap());
    }
    (base, spec, decided, fated, outcome, nodes, ns)
}

/// Exhaustive search over the attack phase's legal atomic actions for a
/// sequence that realizes the decisions in `spec`: every friend in `decided`
/// ends on its declared hex, every enemy in `fated` meets its declared fate
/// (spared ones untouched), and no enemy is left damaged but alive (a
/// declaration has no "damage only"). Undecided friends may do anything that
/// can matter -- move to where they can attack a remaining target, or vacate a
/// hex that a decided unit or an attacker may need -- and undecided enemies
/// may be killed or unsummoned (a kill that opens a path). Game rules come
/// from `Minions::legal_moves`, so this is complete up to the budget: unlike
/// the fast realizers and the witness constructor it never misses an
/// ordering, an attacker choice or a blocker that has to move.
/// Exact-query memo (2026-11-04, exact39: 23% of exact queries repeat exactly; exact search is ~25% of tier-2 CPU and
/// impossible / out-of-budget answers were never cached): every outcome, keyed by the position, the decided units'
/// moves, the fated enemies' targets and the budget. `STEPS_EXACT_MEMO=1`, or arm 1 of `LATTICE_FLIP_WHAT=xmemo`.
fn exact_memo_on() -> bool {
    #[cfg(test)]
    if let Some(v) = EXACT_MEMO_OVERRIDE.with(Cell::get) {
        return v;
    }
    static V: OnceLock<bool> = OnceLock::new();
    let on = *V.get_or_init(|| env::var("STEPS_EXACT_MEMO").is_ok_and(|v| v == "1"));
    if flip_applies("xmemo") {
        return flip_arm() == 1;
    }
    on
}

/// Per-thread cap for the lock-free exact-query memo (~65k entries/thread, matching
/// the ~1M total entries of the old 64-shard global mutex table across 16 workers).
const XMEMO_MAX: usize = 65_536;
/// Exact memo: hits, misses.
pub static XMEMO_STATS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn exact_query_key(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    budget: u32,
    allow_exile: bool,
) -> u64 {
    let mut h = DefaultHasher::new();
    base.key().hash(&mut h);
    if base.spells_enabled {
        base.obs_hash().hash(&mut h);
    }
    decided.hash(&mut h);
    fated.hash(&mut h);
    budget.hash(&mut h);
    allow_exile.hash(&mut h);
    exact_deadline().map_or(0u64, |d| d.as_micros() as u64).hash(&mut h);
    no_handoff().hash(&mut h);
    for o in cells(decided) {
        spec.moves[o as usize].hash(&mut h);
    }
    for e in cells(fated) {
        spec.targets[e as usize].hash(&mut h);
    }
    h.finish()
}

pub fn exact_realize(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    budget: u32,
) -> Exact {
    exact_realize_with_dp(base, spec, decided, fated, budget, true, true)
}

pub fn exact_realize_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    budget: u32,
    allow_exile: bool,
) -> Exact {
    exact_realize_with_dp(base, spec, decided, fated, budget, true, allow_exile)
}

/// [`exact_realize`] skipping the top-level `dp_decide_log` shortcut (used by `plan::verify` when
/// `known_realizable_status` already ran `dp_decide_log` and hit its node cap).
pub(super) fn exact_realize_no_dp_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    budget: u32,
    allow_exile: bool,
) -> Exact {
    exact_realize_with_dp(base, spec, decided, fated, budget, false, allow_exile)
}

fn exact_realize_with_dp(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    budget: u32,
    try_dp: bool,
    allow_exile: bool,
) -> Exact {
    if !exact_memo_on() {
        if try_dp {
            EXACT_QUERIES_TL.with(|c| c.set(c.get().wrapping_add(1)));
        }
        let e = exact_realize_inner(base, spec, decided, fated, budget, try_dp, allow_exile);
        if try_dp && matches!(e, Exact::Unknown) {
            EXACT_UNKNOWNS_TL.with(|c| c.set(c.get().wrapping_add(1)));
        }
        return e;
    }
    thread_local! {
        static XMEMO: RefCell<HashMap<u64, Exact, KeyBuild>> =
            RefCell::new(HashMap::with_hasher(KeyBuild::default()));
    }
    let k = exact_query_key(base, spec, decided, fated, budget, allow_exile);
    if let Some(e) = XMEMO.with(|m| m.borrow().get(&k).cloned()) {
        XMEMO_STATS[0].fetch_add(1, Ordering::Relaxed);
        return e;
    }
    XMEMO_STATS[1].fetch_add(1, Ordering::Relaxed);
    if try_dp {
        EXACT_QUERIES_TL.with(|c| c.set(c.get().wrapping_add(1)));
    }
    let e = exact_realize_inner(base, spec, decided, fated, budget, try_dp, allow_exile);
    if try_dp && matches!(e, Exact::Unknown) {
        EXACT_UNKNOWNS_TL.with(|c| c.set(c.get().wrapping_add(1)));
    }
    XMEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= XMEMO_MAX {
            m.clear();
        }
        m.insert(k, e.clone());
    });
    e
}

fn exact_realize_inner(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: Bb,
    fated: Bb,
    budget: u32,
    try_dp: bool,
    allow_exile: bool,
) -> Exact {
    let _deadline = DeadlineGuard::arm();
    let spell_or_terrain_assist = has_spell_combat_assist(base) || terrain_clear_masks(base) > 1;
    // A complete declaration without the necromancer declared: the DP realizer is exact (STEPS_DP_REALIZE).
    if try_dp && dp_on() && decided == side_bb(base, 0) && fated == side_bb(base, 1) {
        let mut path = Vec::new();
        match dp_decide_log(base, spec, &mut path) {
            Some(Some(_)) => return Exact::Found(*spec, path),
            Some(None) => {
                return if spell_or_terrain_assist {
                    Exact::Unknown
                } else {
                    Exact::Impossible
                };
            }
            None => {
                if past_deadline() {
                    if _deadline.0 {
                        DEADLINE_HITS.fetch_add(1, Ordering::Relaxed);
                    }
                    return Exact::Unknown;
                }
            }
        }
    }
    if spell_or_terrain_assist {
        // Pure-unit atomic DFS does not cast combat spells or clear terrains; defer to
        // `combat_check_exile` / `TurnSat::new_with_spells` instead of returning a false `Impossible`.
        return Exact::Unknown;
    }
    use std::collections::HashSet;
    use std::hash::{Hash, Hasher};
    struct Ctx<'a> {
        spec: &'a TurnSpec,
        decided: Bb,
        fated: Bb,
        budget: u32,
        allow_exile: bool,
        /// Phase 1 of the two-phase search: attack declared targets only.
        only_fated: bool,
        seen: HashSet<u64, KeyBuild>,
        path: Vec<MinionsMove>,
        found: Option<TurnSpec>,
        out_of_budget: bool,
        hits: u64,
        max_hits: u64,
    }
    // Per cell: the origin of the friendly unit standing there (NO_CELL if
    // none), and per enemy origin how it left the board (0 = present).
    #[derive(Clone)]
    struct St {
        s: MinionsState,
        origin_at: [u8; NUM_CELLS],
        gone: [u8; NUM_CELLS],
        exiled: Bb,
    }
    fn dest_of(spec: &TurnSpec, o: u8) -> u8 {
        let k = spec.moves[o as usize];
        if k == NO_MOVE || k == 0 {
            o
        } else if k == MOVE_EXILE {
            NO_CELL
        } else {
            move_dest_opt(o as usize, k).map_or(NO_CELL, |d| d as u8)
        }
    }
    // Enemies that still have to go: fated kill/unsummon, still present.
    fn remaining(c: &Ctx, st: &St) -> Bb {
        let mut b = 0;
        for e in cells(c.fated) {
            if c.spec.targets[e as usize] != TARGET_STAY && st.gone[e as usize] == 0 {
                b |= bit(e);
            }
        }
        b
    }
    fn goal(c: &Ctx, st: &St) -> bool {
        if st.s.winner != 0 {
            return st.s.winner == 1;
        }
        for o in cells(c.decided) {
            if c.spec.moves[o as usize] == MOVE_EXILE {
                if !has(st.exiled, o) {
                    return false;
                }
            } else {
                let d = dest_of(c.spec, o);
                if d == NO_CELL || st.origin_at[d as usize] != o {
                    return false;
                }
            }
        }
        for e in cells(c.fated | st.s.side_bb(1)) {
            let fate = c.spec.targets[e as usize];
            if has(c.fated, e) && st.gone[e as usize] != fate {
                return false;
            }
            // Damaged but alive: a declaration cannot say that.
            if st.gone[e as usize] == 0
                && st.s.piece_at(e).is_some_and(|(sd, _)| sd == 1)
                && st.s.damage_on(e) > 0
            {
                return false;
            }
        }
        true
    }
    // Cheap dead-end test: a remaining target nobody can still reach -- unless
    // the enemy necromancer can still be hit, since winning makes every other
    // declared fate moot (the game ends mid-turn).
    fn hopeless(c: &Ctx, st: &St, rem: Bb) -> bool {
        let spared: Bb = bitboard::cells(c.fated)
            .filter(|&e| c.spec.targets[e as usize] == TARGET_STAY)
            .fold(0, |b, e| b | bit(e));
        let necro_open = bitboard::cells(st.s.side_bb(1)).any(|e| {
            !has(spared, e)
                && st.s.piece_at(e).is_some_and(|(sd, u)| st.s.stats_for(sd, u).necromancer)
                && if necro_bound() {
                    lethal(c, st, e, spared)
                } else {
                    hittable(c, st, e, spared)
                }
        });
        if necro_open {
            return false;
        }
        if rem == 0 {
            return false;
        }
        if exact_old_bound() {
            return bitboard::cells(rem).any(|t| !hittable(c, st, t, spared));
        }
        // Each friend that can still attack, with the hexes it could end its
        // turn on (ignoring blockers other than spared enemies).
        let s = &st.s;
        let friends = s.side_bb(0);
        // On the stack: this runs at every node of the search.
        let mut atk_buf = [(0u8, Unit::NECROMANCER, 0 as Bb); NUM_CELLS];
        let mut n_atk = 0;
        for a in cells(friends) {
            let Some((_, u)) = s.piece_at(a) else {
                continue;
            };
            if !s.can_attack_piece(a, u) {
                continue;
            }
            let st_ = s.effective_stats_at(a);
            let o = st.origin_at[a as usize];
            let ends = if has(c.decided, o) && c.spec.moves[o as usize] != MOVE_EXILE {
                let d = dest_of(c.spec, o);
                if d == a || !s.can_move_piece(a) {
                    bit(a)
                } else if st_.lumbering || d == NO_CELL {
                    0
                } else {
                    bit(d)
                }
            } else if s.can_move_piece(a) && !st_.lumbering {
                let pass = s.passable_bb_for_stats(&st_, spared);
                reachable(bit(a), st_.speed, pass)
            } else {
                bit(a)
            };
            if ends != 0 {
                atk_buf[n_atk] = (a, u, ends);
                n_atk += 1;
            }
        }
        let atk = &atk_buf[..n_atk];
        // The remaining targets as an assignment problem (remaining capacity per
        // attacker, damage by fate type): a Hall violation proves the rest
        // cannot all happen.
        let mut best = [0u32; NUM_CELLS]; // per attacker, over the targets it reaches
        let mut first = [u8::MAX; NUM_CELLS]; // per attacker, the first target it reaches
        let mut parent = [0u8; NUM_CELLS]; // union-find over targets
        let mut need_of = [0u32; NUM_CELLS];
        fn find(p: &mut [u8; NUM_CELLS], mut x: usize) -> usize {
            while p[x] as usize != x {
                p[x] = p[p[x] as usize];
                x = p[x] as usize;
            }
            x
        }
        let mut n_t = 0;
        for t in cells(rem) {
            let Some((_, _tu)) = s.piece_at(t) else {
                continue;
            };
            let unsummon = c.spec.targets[t as usize] == TARGET_UNSUMMON;
            let ti = n_t;
            n_t += 1;
            parent[ti] = ti as u8;
            let (mut supply, mut reached) = (0u32, false);
            // Range 1 (every unit today): the six neighbours.
            let ring1 = dilate(bit(t));
            for (i, &(a, u, ends)) in atk.iter().enumerate() {
                let ust = s.effective_stats_at(a);
                let range = ust.range;
                let ring = if range == 1 {
                    ring1
                } else {
                    attack_ring(t, range)
                };
                if ends & ring == 0 {
                    continue;
                }
                let dmg = if unsummon {
                    u32::from(matches!(ust.attack, Attack::Unsummon(_)))
                } else {
                    u32::from(s.remaining_kill_damage_against_cell(a, t))
                };
                if dmg == 0 {
                    continue;
                }
                reached = true;
                supply += dmg;
                let comp_cap = match ust.attack {
                    Attack::Unsummon(k) if k > 1 => u32::from(s.remaining_attack_capacity(a, u)),
                    Attack::Damage(_) if ust.flurry => u32::from(s.remaining_attack_capacity(a, u)),
                    _ => dmg,
                };
                best[i] = best[i].max(comp_cap);
                if first[i] == u8::MAX {
                    first[i] = ti as u8;
                } else {
                    let (a, b) = (find(&mut parent, ti), find(&mut parent, first[i] as usize));
                    if a != b {
                        parent[a] = b as u8;
                    }
                }
            }
            if !reached {
                return true;
            }
            let need = if unsummon {
                1
            } else {
                s.effective_stats_at(t).defense.saturating_sub(s.damage_on(t)) as u32
            };
            if supply < need {
                return true;
            }
            need_of[ti] = need;
        }
        let (mut demand, mut supply) = ([0u32; NUM_CELLS], [0u32; NUM_CELLS]);
        for ti in 0..n_t {
            demand[find(&mut parent, ti)] += need_of[ti];
        }
        for i in 0..atk.len() {
            if first[i] != u8::MAX {
                supply[find(&mut parent, first[i] as usize)] += best[i];
            }
        }
        (0..n_t).any(|r| demand[r] > 0 && supply[r] < demand[r])
    }
    // Whether the friends that can still end their turn in range of `t` and
    // attack could together deal its remaining health (one attack each,
    // blockers other than spared enemies ignored): a necessary condition
    // for killing it this turn.
    fn lethal(c: &Ctx, st: &St, t: u8, spared: Bb) -> bool {
        let s = &st.s;
        let Some((_, _tu)) = s.piece_at(t) else {
            return false;
        };
        let need = u32::from(s.effective_stats_at(t).defense.saturating_sub(s.damage_on(t)));
        let mut supply = 0u32;
        for a in cells(s.side_bb(0)) {
            let Some((_, u)) = s.piece_at(a) else {
                continue;
            };
            if !s.can_attack_piece(a, u) {
                continue;
            }
            let st_ = s.effective_stats_at(a);
            let ring = attack_ring(t, st_.range);
            let o = st.origin_at[a as usize];
            let ends = if has(c.decided, o) && c.spec.moves[o as usize] != MOVE_EXILE {
                let d = dest_of(c.spec, o);
                if d == a || !s.can_move_piece(a) {
                    bit(a)
                } else if st_.lumbering || d == NO_CELL {
                    0
                } else {
                    bit(d)
                }
            } else if s.can_move_piece(a) && !st_.lumbering {
                let pass = s.passable_bb_for_stats(&st_, spared);
                reachable(bit(a), st_.speed, pass)
            } else {
                bit(a)
            };
            if ends & ring != 0 {
                supply += u32::from(s.remaining_kill_damage_against_cell(a, t));
                if supply >= need {
                    return true;
                }
            }
        }
        false
    }
    // Whether some friend can still end its turn in range of `t` and attack.
    fn hittable(c: &Ctx, st: &St, t: u8, spared: Bb) -> bool {
        let s = &st.s;
        {
            let mut ok = false;
            for a in cells(s.side_bb(0)) {
                let Some((_, u)) = s.piece_at(a) else {
                    continue;
                };
                if !s.can_attack_piece(a, u) {
                    continue;
                }
                let st_ = s.effective_stats_at(a);
                let ring = attack_ring(t, st_.range);
                let o = st.origin_at[a as usize];
                let ends = if has(c.decided, o) && c.spec.moves[o as usize] != MOVE_EXILE {
                    let d = dest_of(c.spec, o);
                    if d == a || !s.can_move_piece(a) {
                        bit(a)
                    } else if st_.lumbering || d == NO_CELL {
                        0
                    } else {
                        bit(d)
                    }
                } else if s.can_move_piece(a) && !st_.lumbering {
                    let pass = s.passable_bb_for_stats(&st_, spared);
                    bitboard::reachable(bit(a), st_.speed, pass)
                } else {
                    bit(a)
                };
                if ends & ring != 0 {
                    ok = true;
                    break;
                }
            }
            ok
        }
    }
    fn dfs(c: &mut Ctx, st: &St) -> bool {
        if goal(c, st) {
            // The completed declaration: where every friend ended, what
            // happened to every enemy.
            let mut w = *c.spec;
            w.spawns = [0; NUM_CELLS];
            for cell in 0..NUM_CELLS as u8 {
                let o = st.origin_at[cell as usize];
                if o != NO_CELL {
                    w.moves[o as usize] = if o == cell {
                        0
                    } else {
                        offset_index(o, cell).unwrap_or(0)
                    };
                }
            }
            for o in cells(st.exiled) {
                w.moves[o as usize] = MOVE_EXILE;
            }
            for e in 0..NUM_CELLS as u8 {
                if !has(c.fated, e) {
                    w.targets[e as usize] = st.gone[e as usize];
                }
            }
            c.found = Some(w);
            return true;
        }
        if st.s.winner != 0 {
            return false;
        }
        // Transpositions (the same position by another action order) are
        // over half the nodes; they cost a hash, not budget.
        let mut h = key_hasher();
        st.s.key().hash(&mut h);
        st.origin_at.hash(&mut h);
        st.gone.hash(&mut h);
        st.exiled.hash(&mut h);
        if !c.seen.insert(h.finish()) {
            c.hits += 1;
            if c.hits > c.max_hits {
                c.out_of_budget = true;
            }
            return false;
        }
        if c.budget == 0 || c.budget % 32 == 0 && past_deadline() {
            c.out_of_budget = true;
            return false;
        }
        c.budget -= 1;
        let rem = remaining(c, st);
        if hopeless(c, st, rem) {
            return false;
        }
        // Hexes someone may still need: decided units' destinations not yet
        // reached, and every hex from which a remaining (or unfated) target
        // can be hit.
        let mut want: Bb = 0;
        for o in cells(c.decided) {
            let d = dest_of(c.spec, o);
            if d != NO_CELL && st.origin_at[d as usize] != o {
                want |= bit(d);
            }
        }
        let open_targets: Bb = bitboard::cells(st.s.side_bb(1))
            .filter(|&e| {
                st.gone[e as usize] == 0
                    && !(has(c.fated, e) && c.spec.targets[e as usize] == TARGET_STAY)
                    && (!c.only_fated || has(c.fated, e))
            })
            .fold(0, |b, e| b | bit(e));
        let rmax = st.s.max_range();
        let mut open_ring_by_r = [0 as Bb; 4];
        if open_targets != 0 {
            open_ring_by_r[1] = dilate(open_targets);
            if rmax >= 2 {
                for t in cells(open_targets) {
                    open_ring_by_r[2] |= attack_ring(t, 2);
                    if rmax >= 3 {
                        open_ring_by_r[3] |= attack_ring(t, 3);
                    }
                }
            }
        }
        let rings: Bb = if (rmax as usize) < open_ring_by_r.len() {
            open_ring_by_r[rmax as usize]
        } else {
            let mut r: Bb = 0;
            for t in cells(open_targets) {
                r |= attack_ring(t, rmax);
            }
            r
        };
        let in_open_ring = |to: u8, range: u8| -> bool {
            let r = range as usize;
            if r == 0 {
                false
            } else if r == 1 || (r < open_ring_by_r.len() && range <= rmax) {
                has(open_ring_by_r[r], to)
            } else {
                cells(open_targets).any(|t| dist(to, t) <= u32::from(range) && to != t)
            }
        };
        // The candidate actions: `legal_moves` minus those the loop below drops anyway, in the same order (so the
        // search is unchanged), or all of them under `STEPS_EXACT_FILTERED_GEN=0` (the reference).
        let mut legal = if filtered_gen() && !full_moves() {
            if st.s.phase != PHASE_ATTACK || Minions::outcome(&st.s).is_terminal() {
                Vec::new()
            } else {
                let wr = want | rings;
                let mut v = Vec::with_capacity(32);
                st.s.attack_moves_filtered(
                    |from, to| {
                        let o = st.origin_at[from as usize];
                        if has(c.decided, o) {
                            if c.spec.moves[o as usize] == MOVE_EXILE {
                                let Some(_) = st.s.piece_at(from) else {
                                    return false;
                                };
                                let ust = st.s.effective_stats_at(from);
                                if ust.lumbering {
                                    return false;
                                }
                                return in_open_ring(to, ust.range);
                            }
                            return dest_of(c.spec, o) == to && to != o;
                        }
                        if has(wr, from) {
                            return true;
                        }
                        let range = st
                            .s
                            .piece_at(from)
                            .map_or(0, |_| st.s.effective_stats_at(from).range);
                        in_open_ring(to, range)
                    },
                    |to| has(open_targets, to),
                    &mut v,
                );
                v
            }
        } else {
            Minions::legal_moves(&st.s)
        };
        // The declared cycles of any length (legal_moves lists two and three
        // units only): decided units still on their origins whose
        // destinations close a ring.
        {
            let mut want_at = [NO_CELL; NUM_CELLS];
            for o in cells(c.decided) {
                let d = dest_of(c.spec, o);
                if d != NO_CELL && d != o && st.origin_at[o as usize] == o && st.s.can_move_piece(o)
                {
                    want_at[o as usize] = d;
                }
            }
            for mv in declared_cycles(&st.s, &want_at, 0) {
                if mv.cycle_cells().len() > 3 {
                    legal.push(mv);
                }
            }
        }
        let mut attacks = Vec::with_capacity(legal.len());
        let mut moves = Vec::with_capacity(legal.len() + 8);
        for mv in legal {
            match mv {
                MinionsMove::Cycle { .. } => {
                    // Decided members must go where they are declared to.
                    let mut all_decided = true;
                    let mut ok = true;
                    let mut vacates = false;
                    for (from, to) in mv.relocations() {
                        let o = st.origin_at[from as usize];
                        if has(c.decided, o) {
                            if c.spec.moves[o as usize] == MOVE_EXILE {
                                let Some(_) = st.s.piece_at(from) else {
                                    ok = false;
                                    break;
                                };
                                let ust = st.s.effective_stats_at(from);
                                ok &= !ust.lumbering && in_open_ring(to, ust.range);
                            } else {
                                ok &= dest_of(c.spec, o) == to;
                            }
                        } else {
                            all_decided = false;
                            vacates |= has(want | rings, from);
                        }
                    }
                    if !ok {
                        continue;
                    }
                    if all_decided {
                        moves.push((0u8, mv));
                    } else if vacates {
                        moves.push((2, mv));
                    } else if full_moves() {
                        moves.push((4, mv));
                    }
                }
                MinionsMove::Attack { from, to } => {
                    if !has(open_targets, to) {
                        continue;
                    }
                    let (_, au) = st.s.piece_at(from).expect("attacker");
                    let _ = st.s.piece_at(to).expect("target");
                    let aust = st.s.effective_stats_at(from);
                    let unsummons =
                        matches!(aust.attack, Attack::Unsummon(_)) && !st.s.effective_stats_at(to).persistent;
                    if has(c.fated, to) {
                        let fate = c.spec.targets[to as usize];
                        if (fate == TARGET_UNSUMMON) != unsummons {
                            continue;
                        }
                    }
                    attacks.push(mv);
                    // Dominance-pruned `AttackSplit`: only branch `1..min(rem, hp)` when `from`
                    // has >= 2 open `TARGET_KILL` enemies in range AND `rem < sum_open_kill_hp`.
                    if aust.flurry && matches!(aust.attack, Attack::Damage(_)) {
                        let rem_cap = st.s.remaining_attack_capacity(from, au);
                        let rem_hp = st
                            .s
                            .effective_stats_at(to)
                            .defense
                            .saturating_sub(st.s.damage_on(to));
                        let default_dmg = (u16::from(rem_cap).min(rem_hp)) as u8;
                        if default_dmg >= 2 {
                            let in_range = open_targets & attack_ring(from, aust.range);
                            let mut n_open_kill = 0u32;
                            let mut sum_kill_hp = 0u32;
                            for e in cells(in_range) {
                                if !has(c.fated, e) || c.spec.targets[e as usize] == TARGET_KILL {
                                    if st.s.piece_at(e).is_some() {
                                        n_open_kill += 1;
                                        sum_kill_hp += u32::from(
                                            st.s
                                                .effective_stats_at(e)
                                                .defense
                                                .saturating_sub(st.s.damage_on(e)),
                                        );
                                    }
                                }
                            }
                            if n_open_kill >= 2 && u32::from(rem_cap) < sum_kill_hp {
                                for dmg in (1..default_dmg).rev() {
                                    attacks.push(MinionsMove::AttackSplit { from, to, dmg });
                                }
                            }
                        }
                    }
                }
                MinionsMove::Move { from, to } => {
                    let o = st.origin_at[from as usize];
                    let _ = st.s.piece_at(from).expect("mover");
                    let ust = st.s.effective_stats_at(from);
                    let can_hit = in_open_ring(to, ust.range);
                    if has(c.decided, o) {
                        if c.spec.moves[o as usize] == MOVE_EXILE {
                            if !ust.lumbering && can_hit {
                                moves.push((1, mv));
                            }
                        } else if dest_of(c.spec, o) == to && to != o {
                            moves.push((0u8, mv));
                        }
                        continue;
                    }
                    if can_hit {
                        moves.push((1, mv));
                    } else if has(want | rings, from) {
                        // Vacate, preferably to a hex nobody wants.
                        moves.push((if has(want | rings, to) { 3 } else { 2 }, mv));
                    } else if full_moves() {
                        // Validation only: every move of every unit.
                        moves.push((4, mv));
                    }
                }
                _ => {}
            }
        }
        // Exile actions: for decided MOVE_EXILE minions, or undecided minions standing on a wanted/ring hex.
        if c.allow_exile && st.s.phase == PHASE_ATTACK && !Minions::outcome(&st.s).is_terminal() {
            let wr = want | rings;
            for at in cells(st.s.side_bb(0)) {
                if !st.s.can_exile_piece(at) {
                    continue;
                }
                let o = st.origin_at[at as usize];
                if o == NO_CELL {
                    continue;
                }
                let done_attacking = st
                    .s
                    .piece_at(at)
                    .is_none_or(|(_, u)| !st.s.can_attack_piece(at, u));
                if has(c.decided, o) {
                    if c.spec.moves[o as usize] == MOVE_EXILE {
                        let prio = if done_attacking || open_targets == 0 {
                            0
                        } else {
                            2
                        };
                        moves.push((prio, MinionsMove::Exile { at }));
                    }
                } else if has(wr, at) || full_moves() {
                    let prio = if done_attacking { 1 } else { 3 };
                    moves.push((prio, MinionsMove::Exile { at }));
                }
            }
        }
        moves.sort_by_key(|&(p, _)| p);
        for &mv in attacks.iter().chain(moves.iter().map(|(_, m)| m)) {
            let mut nx = st.clone();
            nx.s = Minions::apply(&st.s, &mv);
            match mv {
                MinionsMove::Move { .. } | MinionsMove::Cycle { .. } => {
                    for (from, _) in mv.relocations() {
                        nx.origin_at[from as usize] = NO_CELL;
                    }
                    for (from, to) in mv.relocations() {
                        nx.origin_at[to as usize] = st.origin_at[from as usize];
                    }
                }
                MinionsMove::Attack { from, to } | MinionsMove::AttackSplit { from, to, .. } => {
                    if nx.s.piece_at(to).is_none() {
                        let unsummoned = matches!(st.s.effective_stats_at(from).attack, Attack::Unsummon(_))
                            && !st.s.effective_stats_at(to).persistent;
                        nx.gone[to as usize] = if unsummoned {
                            TARGET_UNSUMMON
                        } else {
                            TARGET_KILL
                        };
                    }
                }
                MinionsMove::Exile { at } => {
                    let o = st.origin_at[at as usize];
                    nx.origin_at[at as usize] = NO_CELL;
                    if o != NO_CELL {
                        nx.exiled |= bit(o);
                    }
                }
                _ => {}
            }
            c.path.push(mv);
            if dfs(c, &nx) {
                return true;
            }
            c.path.pop();
            if c.budget == 0 || c.out_of_budget {
                c.out_of_budget = true;
                return false;
            }
        }
        false
    }
    let mut origin_at = [NO_CELL; NUM_CELLS];
    for cell in 0..NUM_CELLS as u8 {
        if base.piece_at(cell).is_some_and(|(sd, _)| sd == 0) {
            origin_at[cell as usize] = cell;
        }
    }
    let root = St {
        s: base.clone(),
        origin_at,
        gone: [0; NUM_CELLS],
        exiled: 0,
    };
    let mut c = Ctx {
        spec,
        decided,
        fated,
        budget,
        allow_exile,
        only_fated: false,
        seen: HashSet::default(),
        path: Vec::new(),
        found: None,
        out_of_budget: false,
        hits: 0,
        max_hits: u64::from(budget) * exact_hit_mult(),
    };
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(set) = EXACT_DUP.get() {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        base.key().hash(&mut h);
        decided.hash(&mut h);
        fated.hash(&mut h);
        for o in bitboard::cells(decided) {
            spec.moves[o as usize].hash(&mut h);
        }
        for e in bitboard::cells(fated) {
            spec.targets[e as usize].hash(&mut h);
        }
        if !set.lock().unwrap().insert(h.finish()) {
            EXACT_OUTCOME[3][0].fetch_add(1, Relaxed);
        }
    }
    // A partial declaration the relaxed DP refutes is impossible (STEPS_RELAXED_DP; ~2-3 us, never wrong on the
    // corpus, see `relaxed_dp`).
    if relaxed_dp_on() && (decided != side_bb(base, 0) || fated != side_bb(base, 1)) {
        let t0 = std::time::Instant::now();
        let r = relaxed_dp(base, spec, decided, fated, 4096);
        RELAXED_DP_STATS[0].fetch_add(1, Relaxed);
        RELAXED_DP_STATS[2].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        if r == Some(false) {
            RELAXED_DP_STATS[1].fetch_add(1, Relaxed);
            EXACT_STATS[1].fetch_add(1, Relaxed);
            return Exact::Impossible;
        }
    }
    // A partial declaration goes to the plan-space search first (see
    // `plan`); its complete declarations come back here for verification.
    let mut plan_ns = 0;
    if plan_enabled() && (decided != side_bb(base, 0) || fated != side_bb(base, 1)) {
        let t0 = Instant::now();
        let mut r = plan_realize_exile(base, spec, decided, fated, allow_exile);
        let retry = plan_retry_scale();
        if retry > 1 && matches!(r, Plan::Unknown) {
            r = plan_realize_scaled_exile(base, spec, decided, fated, retry, allow_exile);
        }
        let ns = t0.elapsed().as_nanos() as u64;
        let out = match r {
            Plan::Found(w) => {
                let path = exact_cache_get(base, &w).unwrap_or_else(|| {
                    let mut sp = w;
                    sp.spawns = [0; NUM_CELLS];
                    let mut log = Vec::new();
                    if dp_on() && matches!(dp_decide_log(base, &sp, &mut log), Some(Some(_))) {
                        exact_cache_put(base, &w, &log);
                        return log;
                    }
                    let ra = realize_attack(base, &sp);
                    if ra.next.winner != 0
                        || (ra.fidelity.done_moves == ra.fidelity.declared_moves
                            && ra.fidelity.done_kills == ra.fidelity.declared_kills
                            && ra.spec.targets == sp.targets)
                    {
                        exact_cache_put(base, &w, &ra.actions);
                        return ra.actions;
                    }
                    // Empty path is safe here: the plan handoff only runs on partial declarations
                    // (existence queries); callers needing a replayable path pass full declarations.
                    Vec::new()
                });
                Some((0, Exact::Found(w, path)))
            }
            Plan::Impossible => Some((1, Exact::Impossible)),
            Plan::Unknown => None,
        };
        if let Some((o, e)) = out {
            dump_query(base, spec, decided, fated, o as u8, 0, ns);
            EXACT_OUTCOME[o][0].fetch_add(ns, Relaxed);
            EXACT_STATS[3].fetch_add(ns, Relaxed);
            EXACT_STATS[o].fetch_add(1, Relaxed);
            PLAN_STATS[o].fetch_add(1, Relaxed);
            return e;
        }
        PLAN_STATS[2].fetch_add(1, Relaxed);
        plan_ns = ns;
        if past_deadline() || (decided == 0 && !fates_atomic()) || no_handoff() {
            if past_deadline() && _deadline.0 {
                DEADLINE_HITS.fetch_add(1, Relaxed);
            }
            dump_query(base, spec, decided, fated, 2, 0, ns);
            EXACT_OUTCOME[2][0].fetch_add(ns, Relaxed);
            EXACT_STATS[3].fetch_add(ns, Relaxed);
            EXACT_STATS[2].fetch_add(1, Relaxed);
            return Exact::Unknown;
        }
    }
    let t0 = std::time::Instant::now();
    // Two phases: first with only the declared targets attackable (any
    // witness found is a real one), then the full search, where unfated
    // enemies may also be killed to open paths and hexes.
    let first = two_phase_budget(budget);
    let ok = if first > 0 && fated != 0 {
        c.only_fated = true;
        c.budget = first;
        let ok1 = dfs(&mut c, &root);
        if ok1 {
            c.budget += budget - first;
            true
        } else {
            let left = budget - first + c.budget;
            c.only_fated = false;
            c.budget = left;
            c.seen.clear();
            c.hits = 0;
            c.out_of_budget = false;
            dfs(&mut c, &root)
        }
    } else {
        dfs(&mut c, &root)
    };
    let ns = t0.elapsed().as_nanos() as u64;
    EXACT_STATS[3].fetch_add(plan_ns + ns, Relaxed);
    let o = if ok {
        0
    } else if c.out_of_budget {
        2
    } else {
        1
    };
    dump_query(
        base,
        spec,
        decided,
        fated,
        o as u8,
        budget - c.budget,
        plan_ns + ns,
    );
    if plan_ns > 0 {
        PLAN_HANDOFF[o][0].fetch_add(1, Relaxed);
        PLAN_HANDOFF[o][1].fetch_add(ns, Relaxed);
    }
    EXACT_OUTCOME[o][0].fetch_add(ns, Relaxed);
    EXACT_OUTCOME[o][1].fetch_add(u64::from(budget - c.budget), Relaxed);
    {
        let bk = match budget {
            0..=100 => 0,
            101..=1_000 => 1,
            1_001..=10_000 => 2,
            _ => 3,
        };
        EXACT_BY_BUDGET[bk][o][0].fetch_add(1, Relaxed);
        EXACT_BY_BUDGET[bk][o][1].fetch_add(u64::from(budget - c.budget), Relaxed);
        EXACT_BY_BUDGET[bk][o][2].fetch_add(ns, Relaxed);
    }
    EXACT_OUTCOME[3][1].fetch_add(c.hits, Relaxed);
    if ok {
        let mut path = c.path;
        let mut s = base.clone();
        for mv in &path {
            s = Minions::apply(&s, mv);
        }
        if s.winner == 0 {
            path.push(MinionsMove::EndPhase);
        }
        EXACT_STATS[0].fetch_add(1, Relaxed);
        let w = c.found.expect("found");
        exact_cache_put(base, &w, &path);
        Exact::Found(w, path)
    } else if c.out_of_budget {
        if _deadline.0 && past_deadline() {
            DEADLINE_HITS.fetch_add(1, Relaxed);
        }
        EXACT_STATS[2].fetch_add(1, Relaxed);
        Exact::Unknown
    } else {
        EXACT_STATS[1].fetch_add(1, Relaxed);
        Exact::Impossible
    }
}

/// Exact realizer for a complete declaration (2026-11-04, the user's design; `proofs/MinionsRealize`): every
/// possible move first (no realization is lost: `MovesFirst.lean`), then a search over which declared targets
/// are dead and which units have attacked, each step removing one target with a *minimal* group of the
/// attackers available now (unused, not waiting to move, in range from where they stand). Sound by construction
/// (it plays engine actions and checks the result); complete for turns without declared cycles under the model
/// (`Model.lean`), with failures memoized per (dead, used). Returns the position after the attack phase.
pub fn dp_realize(base: &MinionsState, spec: &TurnSpec) -> Option<MinionsState> {
    thread_local! {
        static BUF: RefCell<Vec<MinionsMove>> = RefCell::new(Vec::with_capacity(64));
    }
    BUF.with(|b| {
        let mut log = b.borrow_mut();
        log.clear();
        dp_realize_log(base, spec, &mut log)
    })
}

/// The enemy necromancer is among the declared removals: the only declarations where a won game lets declared
/// movers attack before moving, which [`dp_realize`] does not model (its one exception on the 105k-declaration
/// corpus: all 174 of its misses).
pub fn necro_declared(base: &MinionsState, spec: &TurnSpec) -> bool {
    bitboard::cells(side_bb(base, 1)).any(|e| {
        spec.targets[e as usize] != TARGET_STAY
            && base.piece_at(e).is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer)
    })
}

/// `STEPS_DP_REALIZE=1`: complete declarations without the necromancer declared are decided by [`dp_realize`]
/// (exact there, ~2 us vs ~112 us for the 1000-node search), in the exact search and the fast realizers.
pub fn dp_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    DP_TL.with(|c| c.get()).unwrap_or_else(|| {
        *V.get_or_init(|| std::env::var("STEPS_DP_REALIZE").is_ok_and(|v| v == "1"))
    })
}

thread_local! {
    static DP_TL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// This thread's override of [`dp_on`] (a player's `t1x=dp=`), set with the hand-off switch at each entry into a
/// player's search.
pub fn set_dp_tl(v: Option<bool>) {
    DP_TL.with(|c| c.set(v));
}

thread_local! {
    /// The DP searches' failure memos, reused across calls (allocation-free once warm).
    static DP_FAILED: Cell<HashSet<(u32, u64), KeyBuildPair>> =
        Cell::new(HashSet::default());
    static DP_FAILED_EX: Cell<HashSet<(u32, u64, u64), KeyBuildPair>> =
        Cell::new(HashSet::default());
    static DP_WIN_FAILED: Cell<HashSet<(u32, u64, u64), KeyBuildPair>> =
        Cell::new(HashSet::default());
}

/// Default node cap for [`dp_realize_log_bounded`] and [`dp_decide_log`] (matches `dp_win_log`
/// and `relaxed_dp`). Overrideable with `STEPS_DP_MAX_NODES`.
const DP_MAX_NODES: u32 = 4096;

fn dp_max_nodes() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("STEPS_DP_MAX_NODES")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DP_MAX_NODES)
    })
}

/// [`dp_realize`], appending the actions it plays (moves, attacks, the closing `EndPhase` unless the game was won)
/// to `log` on success.
pub fn dp_realize_log(
    base: &MinionsState,
    spec: &TurnSpec,
    log: &mut Vec<MinionsMove>,
) -> Option<MinionsState> {
    dp_realize_log_bounded(base, spec, dp_max_nodes(), log).flatten()
}

#[derive(Clone, Debug)]
enum DpOutcome {
    Realized(MinionsState),
    Impossible,
    Unsupported,
    BudgetExhausted,
}

impl DpOutcome {
    #[inline]
    fn into_opt(self) -> Option<Option<MinionsState>> {
        match self {
            DpOutcome::Realized(s) => Some(Some(s)),
            DpOutcome::Impossible => Some(None),
            DpOutcome::Unsupported | DpOutcome::BudgetExhausted => None,
        }
    }
}

/// Returns `Some(rem_cap)` (`>= 2`) when active-side piece `unit` at `cell` is a live
/// multi-attacker (`flurry` numeric damage or `Unsummon(k >= 2)`) with `>= 2` remaining capacity.
#[inline]
pub(super) fn is_multi_unit_at(base: &MinionsState, cell: u8, unit: Unit) -> Option<u8> {
    let st = if base.piece_at(cell).is_some() {
        base.effective_stats_at(cell)
    } else {
        base.stats_for(base.side, unit)
    };
    let is_multi = match st.attack {
        Attack::Damage(_) => st.flurry,
        Attack::Unsummon(k) => k > 1,
    };
    if !is_multi {
        return None;
    }
    let cap = base.remaining_attack_capacity(cell, unit);
    (cap >= 2).then_some(cap)
}

/// Query-local single-hex overlapping multi-attacker predicate for `Target`/`atk` slices:
/// true iff some live multi-attacker `i` has a single valid operating hex `h ∈ ends` from
/// which `>= 2` targets in `targets` (where `i ∈ t.reach`) are simultaneously within `st.range`.
pub(super) fn has_overlapping_multi_on_targets(
    base: &MinionsState,
    atk: &[(u8, Unit, Bb)],
    targets: &[Target],
) -> bool {
    if targets.len() < 2 {
        return false;
    }
    for (i, &(c, u, ends)) in atk.iter().enumerate() {
        if ends == 0 || is_multi_unit_at(base, c, u).is_none() {
            continue;
        }
        let range = base.effective_stats_at(c).range;
        let mut once_h: Bb = 0;
        for t in targets {
            if !t.reach.iter().any(|&(ai, _)| ai == i) {
                continue;
            }
            let h_bb = ends & attack_ring(t.cell, range);
            if once_h & h_bb != 0 {
                return true;
            }
            once_h |= h_bb;
        }
    }
    false
}

/// Bounded version of [`dp_realize_log`]: returns `Some(Some(state))` on success, `Some(None)` when
/// the moves-first search exhaustively proved no realization exists, or `None` when stopped early
/// (`max_nodes` exhausted, `past_deadline()`, `>= 63` in-range candidate attackers, `>= 31` targets,
/// or an overlapping multi-attacker is present).
pub fn dp_realize_log_bounded(
    base: &MinionsState,
    spec: &TurnSpec,
    max_nodes: u32,
    log: &mut Vec<MinionsMove>,
) -> Option<Option<MinionsState>> {
    dp_realize_outcome_bounded(base, spec, max_nodes, log).into_opt()
}

fn dp_realize_outcome_bounded(
    base: &MinionsState,
    spec: &TurnSpec,
    max_nodes: u32,
    log: &mut Vec<MinionsMove>,
) -> DpOutcome {
    if has_dp_unsupported_spell_state(base) {
        return DpOutcome::Unsupported;
    }
    let me = 0u8;
    let friends_bb = side_bb(base, me);
    let enemies_bb = side_bb(base, 1);
    let staying_e = byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY) & enemies_bb;
    let targets_bb_init = enemies_bb & !staying_e;
    let exiled_bb = byte_mask(&spec.moves, MOVE_EXILE, MOVE_EXILE) & friends_bb;
    let mut combat_exiles: Bb = 0;
    let mut noncombat_exiles: Bb = 0;
    if exiled_bb != 0 {
        let target_ring1 = if targets_bb_init != 0 {
            targets_bb_init | dilate(targets_bb_init)
        } else {
            0
        };
        for c in cells(exiled_bb) {
            if !base.can_exile_piece(c) {
                return DpOutcome::Impossible;
            }
            let mut is_combat = false;
            if targets_bb_init != 0 {
                if let Some((_, u)) = base.piece_at(c) {
                    if base.can_attack_piece(c, u) {
                        let st = base.effective_stats_at(c);
                        let target_ring = if st.range == 1 {
                            target_ring1
                        } else {
                            reachable(targets_bb_init, st.range, FULL)
                        };
                        let atk_from = if st.lumbering || !base.can_move_piece(c) {
                            bit(c)
                        } else {
                            let pass = base.passable_bb_for_stats(&st, staying_e);
                            reachable(bit(c), st.speed, pass)
                        };
                        if atk_from & target_ring != 0 {
                            is_combat = true;
                        }
                    }
                }
            }
            if is_combat {
                combat_exiles |= bit(c);
            } else {
                noncombat_exiles |= bit(c);
            }
        }
        // Pure non-combat exiles: apply them up front before running DP.
        if noncombat_exiles != 0 {
            let saved_log = log.len();
            let mut base2 = base.clone();
            let mut spec2 = *spec;
            for c in cells(noncombat_exiles) {
                let mv = MinionsMove::Exile { at: c };
                base2 = Minions::apply(&base2, &mv);
                log.push(mv);
                spec2.moves[c as usize] = NO_MOVE;
            }
            let res = dp_realize_outcome_bounded(&base2, &spec2, max_nodes, log);
            if !matches!(res, DpOutcome::Realized(_)) {
                log.truncate(saved_log);
            }
            return res;
        }
    }
    let mut tg = [0u8; 32];
    let mut t_def = [0u16; 32];
    let mut unsummon_mask: u32 = 0;
    let mut nt = 0;
    let mut targets_bb: Bb = 0;
    let mut staying_enemies: Bb = 0;
    let mut has_necro_target = false;
    for e in cells(enemies_bb) {
        if spec.targets[e as usize] != TARGET_STAY {
            if nt == 31 {
                return DpOutcome::Unsupported;
            }
            let _ = base.piece_at(e).expect("target");
            let tu_st = base.effective_stats_at(e);
            if tu_st.necromancer {
                has_necro_target = true;
            }
            if spec.targets[e as usize] == TARGET_UNSUMMON {
                unsummon_mask |= 1u32 << nt;
            }
            tg[nt] = e;
            t_def[nt] = tu_st.defense;
            targets_bb |= bit(e);
            nt += 1;
        } else {
            staying_enemies |= bit(e);
        }
    }
    let mut want = [NO_CELL; NUM_CELLS];
    let mut pending: Bb = 0;
    // Candidate attackers (non-exiled attackers at their destination + combat exiles):
    // non-attackers only participate in movement via `want`/`pending`, so boards with >63 friends never overflow.
    let mut fo = [0u8; 64];
    let mut fd = [0u8; 64];
    let mut fu = [Unit::ZOMBIE; 64];
    let mut fu_dmg = [0u8; 64];
    let mut fu_range = [0u8; 64];
    let mut combat_exile_mask: u64 = 0;
    let mut multi_mask: u64 = 0;
    let mut is_flurry_mask: u64 = 0;
    let mut nf = 0;
    let mut seen_dest: Bb = 0;
    let mut dest_conflict = false;
    let mut bad_mover = false;
    for c in cells(friends_bb & !combat_exiles) {
        let k = spec.moves[c as usize];
        let d = if k == NO_MOVE || k == 0 {
            c
        } else {
            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        if d == NO_CELL {
            return DpOutcome::Impossible;
        }
        if has(seen_dest, d) {
            dest_conflict = true;
        }
        seen_dest |= bit(d);
        let (_, unit) = base.piece_at(c).expect("friend");
        let st = base.effective_stats_at(c);
        if d != c {
            if !base.can_move_piece(c) || has(base.blocked_enter_bb_for_stats(&st), d) {
                bad_mover = true;
            }
            want[c as usize] = d;
            pending |= bit(c);
        }
        let can_atk = base.can_attack_piece(c, unit) && !(st.lumbering && d != c);
        let in_target_range = targets_bb != 0
            && if (st.range as usize) < REACH_BALL[0].len() {
                (REACH_BALL[d as usize][st.range as usize] & targets_bb) != 0
            } else {
                (reachable(bit(d), st.range, FULL) & targets_bb) != 0
            };
        if can_atk && in_target_range {
            if nf == 63 {
                return DpOutcome::Unsupported;
            }
            fo[nf] = c;
            fd[nf] = d;
            fu[nf] = unit;
            fu_range[nf] = st.range;
            fu_dmg[nf] = match st.attack {
                Attack::Damage(_) if st.flurry => base.remaining_attack_capacity(c, unit),
                Attack::Damage(dmg) => dmg,
                Attack::Unsummon(_) => base.remaining_attack_capacity(c, unit),
            };
            if is_multi_unit_at(base, c, unit).is_some() {
                multi_mask |= 1u64 << nf;
                if st.flurry && matches!(st.attack, Attack::Damage(_)) {
                    is_flurry_mask |= 1u64 << nf;
                }
            }
            nf += 1;
        }
    }
    let mut ex_reach_relaxed = [0 as Bb; 64];
    for c in cells(combat_exiles) {
        if nf == 63 {
            return DpOutcome::Unsupported;
        }
        let (_, unit) = base.piece_at(c).expect("combat exile");
        let st = base.effective_stats_at(c);
        let atk_from = if st.lumbering || !base.can_move_piece(c) {
            bit(c)
        } else {
            let pass = base.passable_bb_for_stats(&st, staying_enemies);
            reachable(bit(c), st.speed, pass)
        };
        fo[nf] = c;
        fd[nf] = NO_CELL;
        fu[nf] = unit;
        fu_range[nf] = st.range;
        fu_dmg[nf] = match st.attack {
            Attack::Damage(_) if st.flurry => base.remaining_attack_capacity(c, unit),
            Attack::Damage(dmg) => dmg,
            Attack::Unsummon(_) => base.remaining_attack_capacity(c, unit),
        };
        ex_reach_relaxed[nf] = atk_from;
        combat_exile_mask |= 1u64 << nf;
        if is_multi_unit_at(base, c, unit).is_some() {
            multi_mask |= 1u64 << nf;
            if st.flurry && matches!(st.attack, Attack::Damage(_)) {
                is_flurry_mask |= 1u64 << nf;
            }
        }
        nf += 1;
    }
    if !has_necro_target && (dest_conflict || bad_mover || (seen_dest & staying_enemies) != 0) {
        return DpOutcome::Impossible;
    }
    // Precompute per-target need and attacker bitmask (each attacker in `hit_mask[ti]`
    // deals `fu_dmg[i]` — 1 for unsummon, `rem_cap` for flurry/`k*` vs persistent, `d` for Damage(d)).
    let mut need_t = [0u32; 32];
    let mut hit_mask = [0u64; 32];
    for ti in 0..nt {
        let t = tg[ti];
        let _ = base.piece_at(t).expect("target");
        let tu_st = base.effective_stats_at(t);
        let unsummon = unsummon_mask & (1u32 << ti) != 0;
        let need = if unsummon {
            if tu_st.persistent {
                if !has_necro_target {
                    return DpOutcome::Impossible;
                }
                u32::MAX
            } else {
                1
            }
        } else {
            u32::from(tu_st.defense.saturating_sub(base.damage_on(t)))
        };
        need_t[ti] = need;
        let mut mask = 0u64;
        let mut total = 0u32;
        for i in 0..nf {
            let ust = base.effective_stats_at(fo[i]);
            let can_hit = if combat_exile_mask & (1u64 << i) != 0 {
                (ex_reach_relaxed[i] & attack_ring(t, ust.range)) != 0
            } else {
                fd[i] != t && dist(fd[i], t) <= u32::from(ust.range)
            };
            if !can_hit {
                continue;
            }
            let d = if unsummon {
                u8::from(matches!(ust.attack, Attack::Unsummon(_)))
            } else {
                base.remaining_kill_damage_against_cell(fo[i], t)
            };
            if d > 0 {
                mask |= 1u64 << i;
                total += u32::from(d);
            }
        }
        if !has_necro_target && total < need {
            return DpOutcome::Impossible;
        }
        hit_mask[ti] = mask;
    }
    struct Dp {
        fo: [u8; 64],
        fd: [u8; 64],
        fu: [Unit; 64],
        fu_dmg: [u8; 64],
        fu_range: [u8; 64],
        ex_reach_relaxed: [Bb; 64],
        combat_exile_mask: u64,
        multi_mask: u64,
        is_flurry_mask: u64,
        tg: [u8; 32],
        t_def: [u16; 32],
        unsummon_mask: u32,
        need_t: [u32; 32],
        hit_mask: [u64; 32],
        nt: usize,
        has_necro_target: bool,
        use_memo: bool,
        use_ex_memo: bool,
        failed: HashSet<(u32, u64), KeyBuildPair>,
        failed_ex: HashSet<(u32, u64, u64), KeyBuildPair>,
        nodes: u32,
        max: u32,
        out: bool,
    }
    #[inline]
    fn exile_relay_bb_except(
        dp: &Dp,
        dead: u32,
        used: u64,
        ex_at: &[u8; 64],
        skip_i: usize,
    ) -> Bb {
        let mut rem = dp.combat_exile_mask & !used;
        if skip_i < 64 {
            rem &= !(1u64 << skip_i);
        }
        if rem == 0 {
            return 0;
        }
        let mut bb: Bb = 0;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if ex_at[i] != NO_CELL {
                continue;
            }
            let mut tring: Bb = 0;
            for ti in 0..dp.nt {
                if dead & (1u32 << ti) == 0 && dp.hit_mask[ti] & (1u64 << i) != 0 {
                    tring |= attack_ring(dp.tg[ti], dp.fu_range[i]);
                }
            }
            bb |= dp.ex_reach_relaxed[i] & tring;
        }
        bb
    }
    #[inline]
    fn exile_relay_bb(dp: &Dp, dead: u32, used: u64, ex_at: &[u8; 64]) -> Bb {
        exile_relay_bb_except(dp, dead, used, ex_at, usize::MAX)
    }
    #[inline]
    fn can_move_reach(s: &MinionsState, o: u8, d: u8, _u: Unit, enemy: Bb) -> bool {
        let st = s.effective_stats_at(o);
        let no_tb = !s.has_any_terrain_or_blockade();
        if no_tb && st.flying && (st.speed as usize) < REACH_BALL[0].len() {
            has(REACH_BALL[o as usize][st.speed as usize], d)
        } else if no_tb && st.speed == 1 {
            !has(s.water, d) && has(REACH_BALL[o as usize][1], d)
        } else {
            let pass = s.passable_bb_for_stats(&st, enemy);
            has(reachable(bit(o), st.speed, pass), d)
        }
    }
    #[inline]
    fn attacker_pos(dp: &Dp, pending: Bb, ex_at: &[u8; 64], i: usize) -> u8 {
        if dp.combat_exile_mask & (1u64 << i) != 0 {
            if ex_at[i] != NO_CELL {
                ex_at[i]
            } else {
                dp.fo[i]
            }
        } else if has(pending, dp.fo[i]) {
            dp.fo[i]
        } else {
            dp.fd[i]
        }
    }
    #[inline]
    fn live_dmg(
        dp: &Dp,
        s: &MinionsState,
        pending: Bb,
        ex_at: &[u8; 64],
        i: usize,
        is_unsummon: bool,
    ) -> u32 {
        if dp.multi_mask & (1u64 << i) == 0 {
            if is_unsummon {
                1
            } else {
                u32::from(dp.fu_dmg[i])
            }
        } else {
            let pos = attacker_pos(dp, pending, ex_at, i);
            let cap = s.remaining_attack_capacity(pos, dp.fu[i]);
            if cap == 0 {
                0
            } else if is_unsummon {
                1
            } else {
                u32::from(cap)
            }
        }
    }
    fn exile_strike_hex(s: &MinionsState, orig: u8, u: Unit, target: u8) -> Option<u8> {
        let st = s.effective_stats_at(orig);
        if dist(orig, target) <= u32::from(st.range) && s.can_attack_piece(orig, u) {
            return Some(orig);
        }
        if st.lumbering || !s.can_move_piece(orig) {
            return None;
        }
        let pass = s.passable_bb_for_stats(&st, side_bb(s, 1));
        let reach = reachable(bit(orig), st.speed, pass);
        let cand = reach & s.empty_bb() & attack_ring(target, st.range);
        (cand != 0).then(|| cand.trailing_zeros() as u8)
    }
    /// Enumerate representative strike hexes for a multi-attacker combat exile `i` hitting `ti`,
    /// deduplicated by `(targets_in_range(h) & alive_other)` cover signature (preferring uncontested
    /// hexes over contested ones, highest cover count first).
    fn exile_strike_hexes_multi(
        dp: &Dp,
        s: &MinionsState,
        i: usize,
        ti: usize,
        dead: u32,
        contested: Bb,
    ) -> ([u8; 32], usize) {
        let orig = dp.fo[i];
        let u = dp.fu[i];
        let t = dp.tg[ti];
        let st = s.effective_stats_at(orig);
        let mut cand: Bb = 0;
        if dist(orig, t) <= u32::from(st.range) && s.can_attack_piece(orig, u) {
            cand |= bit(orig);
        }
        if !st.lumbering && s.can_move_piece(orig) {
            let pass = s.passable_bb_for_stats(&st, side_bb(s, 1));
            let reach = reachable(bit(orig), st.speed, pass);
            cand |= reach & s.empty_bb() & attack_ring(t, st.range);
        }
        let mut out = [0u8; 32];
        if cand == 0 {
            return (out, 0);
        }
        if cand & (cand - 1) == 0 {
            out[0] = cand.trailing_zeros() as u8;
            return (out, 1);
        }
        // (h, cover_mask, is_contested, is_orig)
        let mut raw = [(0u8, 0u32, false, false); 64];
        let mut n_raw = 0usize;
        for h in cells(cand) {
            let mut cover = 0u32;
            for tj in 0..dp.nt {
                if tj != ti
                    && dead & (1u32 << tj) == 0
                    && dp.hit_mask[tj] & (1u64 << i) != 0
                    && dist(h, dp.tg[tj]) <= u32::from(st.range)
                {
                    cover |= 1u32 << tj;
                }
            }
            if n_raw < raw.len() {
                raw[n_raw] = (h, cover, has(contested, h), h == orig);
                n_raw += 1;
            }
        }
        raw[..n_raw].sort_unstable_by_key(|&(_, cov, cont, is_orig)| {
            (Reverse(cov.count_ones()), cont, !is_orig, cov)
        });
        let mut n_out = 0usize;
        let mut uncontested_covers = [0u32; 32];
        let mut n_unc = 0usize;
        for &(h, cov, cont, _) in &raw[..n_raw] {
            if n_out >= out.len() {
                break;
            }
            if !cont {
                if uncontested_covers[..n_unc].contains(&cov) {
                    continue;
                }
                if n_unc < uncontested_covers.len() {
                    uncontested_covers[n_unc] = cov;
                    n_unc += 1;
                }
                out[n_out] = h;
                n_out += 1;
            } else {
                // An uncontested hex with the exact same cover strictly dominates a contested hex.
                if uncontested_covers[..n_unc].contains(&cov) {
                    continue;
                }
                out[n_out] = h;
                n_out += 1;
            }
        }
        (out, n_out)
    }
    fn exile_strike_hex_multi(
        dp: &Dp,
        s: &MinionsState,
        i: usize,
        ti: usize,
        dead: u32,
        contested: Bb,
    ) -> Option<u8> {
        let (hexes, n) = exile_strike_hexes_multi(dp, s, i, ti, dead, contested);
        (n > 0).then(|| hexes[0])
    }
    #[allow(clippy::too_many_arguments)]
    fn apply_attack_spend(
        s: &mut MinionsState,
        from: u8,
        to: u8,
        unit: Unit,
        is_flurry: bool,
        is_multi: bool,
        is_unsummon: bool,
        spend: u8,
        log: &mut Vec<MinionsMove>,
    ) {
        if is_flurry && !is_unsummon {
            if s.winner != 0 || s.piece_at(to).is_none() || !s.can_attack_piece(from, unit) {
                return;
            }
            let tgt_rem = s.effective_stats_at(to).defense.saturating_sub(s.damage_on(to));
            let rem = s.remaining_attack_capacity(from, unit);
            let deal = (u16::from(spend.min(rem)).min(tgt_rem)) as u8;
            if deal == 0 {
                return;
            }
            let mv = if u16::from(deal) == u16::from(rem).min(tgt_rem) {
                MinionsMove::Attack { from, to }
            } else {
                MinionsMove::AttackSplit {
                    from,
                    to,
                    dmg: deal,
                }
            };
            *s = Minions::apply(s, &mv);
            log.push(mv);
        } else if is_multi {
            let n = if is_unsummon { 1 } else { spend };
            for _ in 0..n {
                if s.winner != 0 || s.piece_at(to).is_none() || !s.can_attack_piece(from, unit) {
                    break;
                }
                let mv = MinionsMove::Attack { from, to };
                *s = Minions::apply(s, &mv);
                log.push(mv);
            }
        } else {
            while s.winner == 0 && s.piece_at(to).is_some() && s.can_attack_piece(from, unit) {
                let mv = MinionsMove::Attack { from, to };
                *s = Minions::apply(s, &mv);
                log.push(mv);
            }
        }
    }
    fn state_sig(
        dp: &Dp,
        s: &MinionsState,
        pending: Bb,
        ex_at: &[u8; 64],
        dead: u32,
        used: u64,
    ) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for ti in 0..dp.nt {
            if dead & (1u32 << ti) == 0 {
                let d = u64::from(s.damage_on(dp.tg[ti]));
                if d != 0 {
                    h ^= 0x0100_0000 | (u64::from(ti as u8) << 8) | d;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        let mut mm = dp.multi_mask & !used;
        while mm != 0 {
            let i = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let pos = attacker_pos(dp, pending, ex_at, i);
            let cap = u64::from(s.remaining_attack_capacity(pos, dp.fu[i]));
            let ex = u64::from(ex_at[i]);
            h ^= 0x0200_0000 | (u64::from(i as u8) << 16) | (ex << 8) | cap;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        if dp.combat_exile_mask != 0 {
            h ^= pending as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= (pending >> 64) as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
    fn close(
        s: &mut MinionsState,
        want: &mut [u8; NUM_CELLS],
        pending: &mut Bb,
        reserved: Bb,
        log: &mut Vec<MinionsMove>,
    ) {
        while *pending != 0 {
            let mut moved = false;
            let enemy = side_bb(s, 1);
            for o in cells(*pending) {
                let d = want[o as usize];
                if has(reserved, d) {
                    continue;
                }
                let Some((sd, u)) = s.piece_at(o) else {
                    continue;
                };
                if sd != 0 || !s.can_move_piece(o) || s.piece_at(d).is_some() {
                    continue;
                }
                if !can_move_reach(s, o, d, u, enemy) {
                    continue;
                }
                let mv = MinionsMove::Move { from: o, to: d };
                s.move_cell_in_place(o, d);
                s.ply += 1;
                log.push(mv);
                want[o as usize] = NO_CELL;
                *pending &= !bit(o);
                moved = true;
            }
            if !moved {
                for mv in declared_cycles(s, want, 0) {
                    *s = Minions::apply(s, &mv);
                    log.push(mv);
                    for (o, _) in mv.relocations() {
                        want[o as usize] = NO_CELL;
                        *pending &= !bit(o);
                    }
                    moved = true;
                }
                if !moved {
                    break;
                }
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn exec_group_finish(
        dp: &mut Dp,
        mut s2: MinionsState,
        want: [u8; NUM_CELLS],
        pending: Bb,
        next_ex_at: [u8; 64],
        next_dead: u32,
        mut next_used: u64,
        ti: usize,
        picks: &[(usize, u8, u8)],
        log: &mut Vec<MinionsMove>,
    ) -> Option<MinionsState> {
        let t = dp.tg[ti];
        let is_unsummon = dp.unsummon_mask & (1u32 << ti) != 0;
        let gmark = log.len();
        // Pass 2: non-exiled single-attackers first, then non-exiled multi-attackers.
        for &want_multi in &[false, true] {
            for &(i, a, spend) in picks {
                if dp.combat_exile_mask & (1u64 << i) != 0 {
                    continue;
                }
                let is_multi = dp.multi_mask & (1u64 << i) != 0;
                if is_multi != want_multi {
                    continue;
                }
                let is_flurry = dp.is_flurry_mask & (1u64 << i) != 0;
                apply_attack_spend(
                    &mut s2,
                    a,
                    t,
                    dp.fu[i],
                    is_flurry,
                    is_multi,
                    is_unsummon,
                    spend,
                    log,
                );
                if s2.winner != 0 {
                    return Some(s2);
                }
                if !is_multi || s2.remaining_attack_capacity(a, dp.fu[i]) == 0 {
                    next_used |= 1u64 << i;
                }
            }
        }
        if s2.piece_at(t).is_some_and(|(sd, _)| sd != 0) {
            log.truncate(gmark);
            return None;
        }
        if let Some(r) = go(
            dp, s2, want, pending, next_ex_at, next_dead, next_used, log,
        ) {
            return Some(r);
        }
        log.truncate(gmark);
        None
    }
    #[allow(clippy::too_many_arguments)]
    fn exec_group_exiles(
        dp: &mut Dp,
        s: &MinionsState,
        want: [u8; NUM_CELLS],
        pending: Bb,
        ex_at: [u8; 64],
        dead: u32,
        used: u64,
        ti: usize,
        picks: &[(usize, u8, u8)],
        mut pick_idx: usize,
        contested: Bb,
        log: &mut Vec<MinionsMove>,
    ) -> Option<MinionsState> {
        while pick_idx < picks.len()
            && dp.combat_exile_mask & (1u64 << picks[pick_idx].0) == 0
        {
            pick_idx += 1;
        }
        let next_dead = dead | (1u32 << ti);
        if pick_idx >= picks.len() {
            return exec_group_finish(
                dp,
                s.clone(),
                want,
                pending,
                ex_at,
                next_dead,
                used,
                ti,
                picks,
                log,
            );
        }
        let (i, a, spend) = picks[pick_idx];
        let t = dp.tg[ti];
        let orig = dp.fo[i];
        let is_unsummon = dp.unsummon_mask & (1u32 << ti) != 0;
        let is_multi = dp.multi_mask & (1u64 << i) != 0;
        let is_flurry = dp.is_flurry_mask & (1u64 << i) != 0;
        let (cands, n_cands) = if ex_at[i] != NO_CELL {
            let mut arr = [0u8; 32];
            arr[0] = ex_at[i];
            (arr, 1)
        } else if is_multi {
            let rem_cap = s.remaining_attack_capacity(orig, dp.fu[i]);
            let rem_need_t = if is_unsummon {
                1
            } else {
                dp.t_def[ti].saturating_sub(s.damage_on(t))
            };
            let will_spend = if is_unsummon {
                1
            } else {
                (u16::from(spend.min(rem_cap)).min(rem_need_t)) as u8
            };
            let has_other_alive = (0..dp.nt).any(|tj| {
                tj != ti
                    && next_dead & (1u32 << tj) == 0
                    && dp.hit_mask[tj] & (1u64 << i) != 0
            });
            if rem_cap > will_spend && has_other_alive {
                exile_strike_hexes_multi(dp, s, i, ti, dead, contested)
            } else if a == orig || s.piece_at(a).is_none() {
                let mut arr = [0u8; 32];
                arr[0] = a;
                (arr, 1)
            } else if let Some(h2) = exile_strike_hex(s, orig, dp.fu[i], t) {
                let mut arr = [0u8; 32];
                arr[0] = h2;
                (arr, 1)
            } else {
                ([0u8; 32], 0)
            }
        } else if a == orig || s.piece_at(a).is_none() {
            let mut arr = [0u8; 32];
            arr[0] = a;
            (arr, 1)
        } else if let Some(h2) = exile_strike_hex(s, orig, dp.fu[i], t) {
            let mut arr = [0u8; 32];
            arr[0] = h2;
            (arr, 1)
        } else {
            ([0u8; 32], 0)
        };
        for &h in &cands[..n_cands] {
            if dp.out {
                return None;
            }
            if n_cands > 1 {
                dp.nodes += 1;
                if dp.nodes > dp.max || (dp.nodes & 31 == 0 && past_deadline()) {
                    dp.out = true;
                    return None;
                }
            }
            let hmark = log.len();
            let mut s2 = s.clone();
            if ex_at[i] == NO_CELL && h != orig {
                let mv = MinionsMove::Move { from: orig, to: h };
                s2 = Minions::apply(&s2, &mv);
                log.push(mv);
            }
            apply_attack_spend(
                &mut s2,
                h,
                t,
                dp.fu[i],
                is_flurry,
                is_multi,
                is_unsummon,
                spend,
                log,
            );
            if s2.winner != 0 {
                return Some(s2);
            }
            let rem_after = if is_multi {
                s2.remaining_attack_capacity(h, dp.fu[i])
            } else {
                0
            };
            let keep_on_hex = rem_after > 0
                && (0..dp.nt).any(|tj| {
                    next_dead & (1u32 << tj) == 0
                        && dp.hit_mask[tj] & (1u64 << i) != 0
                        && dist(h, dp.tg[tj]) <= u32::from(dp.fu_range[i])
                });
            let mut next_ex_at = ex_at;
            let mut next_used = used;
            if keep_on_hex {
                next_ex_at[i] = h;
            } else {
                let ex_mv = MinionsMove::Exile { at: h };
                s2 = Minions::apply(&s2, &ex_mv);
                log.push(ex_mv);
                next_ex_at[i] = NO_CELL;
                next_used |= 1u64 << i;
            }
            if let Some(r) = exec_group_exiles(
                dp,
                &s2,
                want,
                pending,
                next_ex_at,
                dead,
                next_used,
                ti,
                picks,
                pick_idx + 1,
                contested,
                log,
            ) {
                return Some(r);
            }
            log.truncate(hmark);
        }
        None
    }
    #[allow(clippy::too_many_arguments)]
    fn exec_group(
        dp: &mut Dp,
        s: &MinionsState,
        want: [u8; NUM_CELLS],
        pending: Bb,
        ex_at: [u8; 64],
        dead: u32,
        used: u64,
        ti: usize,
        picks: &[(usize, u8, u8)],
        log: &mut Vec<MinionsMove>,
    ) -> Option<MinionsState> {
        let next_dead = dead | (1u32 << ti);
        if dp.combat_exile_mask == 0 {
            return exec_group_finish(
                dp,
                s.clone(),
                want,
                pending,
                ex_at,
                next_dead,
                used,
                ti,
                picks,
                log,
            );
        }
        let mut contested: Bb = exile_relay_bb(dp, dead, used, &ex_at);
        for o in cells(pending) {
            let d = want[o as usize];
            if d != NO_CELL {
                contested |= bit(d);
            }
        }
        exec_group_exiles(
            dp, s, want, pending, ex_at, dead, used, ti, picks, 0, contested, log,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn alloc_ov(
        dp: &mut Dp,
        s: &MinionsState,
        want: [u8; NUM_CELLS],
        pending: Bb,
        ex_at: [u8; 64],
        dead: u32,
        used: u64,
        ti: usize,
        ov: &[(usize, u8, u32)],
        ov_suffix: &[u32],
        k: usize,
        rem: u32,
        picks: &mut Vec<(usize, u8, u8)>,
        log: &mut Vec<MinionsMove>,
    ) -> Option<MinionsState> {
        if dp.out {
            return None;
        }
        if rem == 0 {
            return exec_group(dp, s, want, pending, ex_at, dead, used, ti, picks, log);
        }
        if k == ov.len() || ov_suffix[k] < rem {
            return None;
        }
        let (i, a, cap) = ov[k];
        let max_s = rem.min(cap) as u8;
        let min_s = rem.saturating_sub(ov_suffix[k + 1]) as u8;
        for sp in (min_s..=max_s).rev() {
            if sp > 0 {
                picks.push((i, a, sp));
            }
            let r = alloc_ov(
                dp,
                s,
                want,
                pending,
                ex_at,
                dead,
                used,
                ti,
                ov,
                ov_suffix,
                k + 1,
                rem - u32::from(sp),
                picks,
                log,
            );
            if sp > 0 {
                picks.pop();
            }
            if r.is_some() || dp.out {
                return r;
            }
        }
        None
    }
    #[allow(clippy::too_many_arguments)]
    fn go(
        dp: &mut Dp,
        mut s: MinionsState,
        mut want: [u8; NUM_CELLS],
        mut pending: Bb,
        ex_at: [u8; 64],
        dead: u32,
        used: u64,
        log: &mut Vec<MinionsMove>,
    ) -> Option<MinionsState> {
        if dp.out {
            return None;
        }
        dp.nodes += 1;
        if dp.nodes > dp.max || (dp.nodes & 31 == 0 && past_deadline()) {
            dp.out = true;
            return None;
        }
        let mark = log.len();
        let reserved = exile_relay_bb(dp, dead, used, &ex_at);
        close(&mut s, &mut want, &mut pending, reserved, log);
        if s.winner != 0 {
            return Some(s);
        }
        let all_dead = dead == (1u32 << dp.nt) - 1;
        let dsig = if dp.use_ex_memo && !all_dead {
            state_sig(dp, &s, pending, &ex_at, dead, used)
        } else {
            0
        };
        if !all_dead && dp.use_memo {
            if dp.use_ex_memo {
                if dp.failed_ex.contains(&(dead, used, dsig)) {
                    log.truncate(mark);
                    return None;
                }
            } else if dp.failed.contains(&(dead, used)) {
                log.truncate(mark);
                return None;
            }
        }
        if all_dead {
            let mut rem_ex = dp.combat_exile_mask & !used;
            if rem_ex != 0 {
                while rem_ex != 0 {
                    let i = rem_ex.trailing_zeros() as usize;
                    rem_ex &= rem_ex - 1;
                    let c = if ex_at[i] != NO_CELL {
                        ex_at[i]
                    } else {
                        dp.fo[i]
                    };
                    if s.can_exile_piece(c) {
                        let mv = MinionsMove::Exile { at: c };
                        s = Minions::apply(&s, &mv);
                        log.push(mv);
                    }
                }
                close(&mut s, &mut want, &mut pending, 0, log);
            }
            if pending == 0 {
                if s.phase == PHASE_ATTACK && !s.spawn_locked {
                    log.push(MinionsMove::EndPhase);
                    s.phase = PHASE_SPAWN;
                    s.ply += 1;
                    return Some(s);
                }
                if s.spells_enabled && s.spawn_locked {
                    return Some(s);
                }
                log.push(MinionsMove::EndPhase);
                return Some(Minions::apply(&s, &MinionsMove::EndPhase));
            }
            log.truncate(mark);
            return None;
        }
        let rem_need_of = |dp: &Dp, s: &MinionsState, ti: usize| -> u32 {
            if dp.unsummon_mask & (1u32 << ti) != 0 {
                dp.need_t[ti]
            } else {
                u32::from(dp.t_def[ti].saturating_sub(s.damage_on(dp.tg[ti])))
            }
        };
        let mut pending_dests: Bb = 0;
        let mut unblock_bb: Bb = 0;
        if pending != 0 {
            let mut alive_targets_bb: Bb = 0;
            for ti in 0..dp.nt {
                if dead & (1u32 << ti) == 0 {
                    alive_targets_bb |= bit(dp.tg[ti]);
                }
            }
            for o in cells(pending) {
                let d = want[o as usize];
                if d != NO_CELL {
                    pending_dests |= bit(d);
                    unblock_bb |= bit(d);
                    if s.piece_at(o).is_some() {
                        let st = s.effective_stats_at(o);
                        if !st.flying && st.speed >= 2 {
                            let spd = u32::from(st.speed);
                            for t in cells(alive_targets_bb) {
                                if dist(o, t) + dist(t, d) <= spd {
                                    unblock_bb |= bit(t);
                                }
                            }
                        }
                    }
                }
            }
        }
        // When the necromancer is not a target, every alive target must die:
        // (1) prune immediately if any alive target lacks total unused live damage (arrived + pending);
        // (2) any alive target whose unused hit_mask uses no pending mover or combat exile and whose
        //     cell unblocks no pending mover commutes with all moves and exiles, so forcing one such
        //     most-constrained target via MRV is exact even when `pending != 0`.
        let mut mrv_ti = dp.nt;
        let mut mrv_key = (usize::MAX, u32::MAX);
        if !dp.has_necro_target {
            for ti in 0..dp.nt {
                if dead & (1 << ti) != 0 {
                    continue;
                }
                let is_unsummon = dp.unsummon_mask & (1u32 << ti) != 0;
                let need = rem_need_of(dp, &s, ti);
                let mut m = dp.hit_mask[ti] & !used;
                let mut total_all = 0u32;
                let mut na_all = 0usize;
                let mut uses_pending_or_exile = false;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if dp.combat_exile_mask & (1u64 << i) != 0 {
                        uses_pending_or_exile = true;
                        if ex_at[i] != NO_CELL
                            && dist(ex_at[i], dp.tg[ti]) > u32::from(dp.fu_range[i])
                        {
                            continue;
                        }
                    } else if has(pending, dp.fo[i]) {
                        uses_pending_or_exile = true;
                    }
                    let d = live_dmg(dp, &s, pending, &ex_at, i, is_unsummon);
                    if d > 0 {
                        total_all += d;
                        na_all += 1;
                    }
                }
                if total_all < need {
                    if dp.use_memo {
                        if dp.use_ex_memo {
                            dp.failed_ex.insert((dead, used, dsig));
                        } else {
                            dp.failed.insert((dead, used));
                        }
                    }
                    log.truncate(mark);
                    return None;
                }
                if !uses_pending_or_exile && !has(unblock_bb, dp.tg[ti]) {
                    let key = (na_all, total_all - need);
                    if key < mrv_key {
                        mrv_key = key;
                        mrv_ti = ti;
                    }
                }
            }
        }
        let (ti_start, ti_end) = if mrv_ti < dp.nt {
            (mrv_ti, mrv_ti + 1)
        } else {
            (0, dp.nt)
        };
        let mut picks_buf: Vec<(usize, u8, u8)> = Vec::new();
        for ti in ti_start..ti_end {
            if dp.out {
                break;
            }
            if dead & (1 << ti) != 0 {
                continue;
            }
            let t = dp.tg[ti];
            let is_unsummon = dp.unsummon_mask & (1u32 << ti) != 0;
            let need = rem_need_of(dp, &s, ti);
            // available attackers: unused non-exiled at final hex + unused combat exiles able to strike `t`
            let mut av = [(0usize, 0u8, 0u32); 64];
            let mut na = 0;
            let mut total = 0;
            let mut ov_mask = 0u64;
            let mut m = dp.hit_mask[ti] & !used;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let is_multi = dp.multi_mask & (1u64 << i) != 0;
                let atk_hex = if dp.combat_exile_mask & (1u64 << i) != 0 {
                    if ex_at[i] != NO_CELL {
                        let h = ex_at[i];
                        if dist(h, t) > u32::from(dp.fu_range[i]) || !s.can_attack_piece(h, dp.fu[i]) {
                            continue;
                        }
                        h
                    } else {
                        let h_opt = if is_multi {
                            exile_strike_hex_multi(dp, &s, i, ti, dead, pending_dests | reserved)
                        } else {
                            exile_strike_hex(&s, dp.fo[i], dp.fu[i], t)
                        };
                        let Some(h) = h_opt else {
                            continue;
                        };
                        h
                    }
                } else {
                    if has(pending, dp.fo[i]) {
                        continue;
                    }
                    dp.fd[i]
                };
                let d = live_dmg(dp, &s, pending, &ex_at, i, is_unsummon);
                if d == 0 {
                    continue;
                }
                if is_multi && !is_unsummon {
                    let hits_other = (0..dp.nt).any(|tj| {
                        tj != ti
                            && dead & (1u32 << tj) == 0
                            && dp.hit_mask[tj] & (1u64 << i) != 0
                            && (dp.combat_exile_mask & (1u64 << i) != 0
                                || dist(atk_hex, dp.tg[tj]) <= u32::from(dp.fu_range[i]))
                    });
                    if hits_other {
                        ov_mask |= 1u64 << i;
                    }
                }
                av[na] = (i, atk_hex, d);
                na += 1;
                total += d;
            }
            if total < need {
                continue;
            }
            if ov_mask == 0 {
                let av = &mut av[..na];
                if na == 2 {
                    if av[0].2 < av[1].2 {
                        av.swap(0, 1);
                    }
                } else if na > 2 {
                    av.sort_by_key(|&(_, _, d)| Reverse(d));
                }
                let mut suffix = [0u32; 65];
                for j in (0..na).rev() {
                    suffix[j] = suffix[j + 1] + av[j].2;
                }
                let mut stack = InlineStack::<(usize, u32, u64, u32), 136>::new();
                stack.push((0, 0, 0, u32::MAX));
                while let Some((j, got, g, mind)) = stack.pop() {
                    if dp.out {
                        break;
                    }
                    if got >= need {
                        if got - mind >= need {
                            continue; // not minimal
                        }
                        picks_buf.clear();
                        for &(i, a, _) in av.iter() {
                            if g & (1u64 << i) != 0 {
                                picks_buf.push((i, a, u8::MAX));
                            }
                        }
                        if let Some(r) =
                            exec_group(dp, &s, want, pending, ex_at, dead, used, ti, &picks_buf, log)
                        {
                            return Some(r);
                        }
                        if dp.out {
                            break;
                        }
                        continue;
                    }
                    if j == na || got + suffix[j] < need {
                        continue;
                    }
                    stack.push((j + 1, got, g, mind));
                    let (i, _, d) = av[j];
                    stack.push((j + 1, got + d, g | (1u64 << i), mind.min(d)));
                }
            } else {
                // Partition into non-overlapping attackers + overlapping splittable multi-attackers.
                let mut non_ov = [(0usize, 0u8, 0u32); 64];
                let mut ov = [(0usize, 0u8, 0u32); 64];
                let mut n_non = 0usize;
                let mut n_ov = 0usize;
                for &entry in &av[..na] {
                    if ov_mask & (1u64 << entry.0) != 0 {
                        ov[n_ov] = entry;
                        n_ov += 1;
                    } else {
                        non_ov[n_non] = entry;
                        n_non += 1;
                    }
                }
                let non_ov = &mut non_ov[..n_non];
                let ov = &mut ov[..n_ov];
                if n_non > 1 {
                    non_ov.sort_by_key(|&(_, _, d)| Reverse(d));
                }
                if n_ov > 1 {
                    ov.sort_by_key(|&(_, _, d)| Reverse(d));
                }
                let mut non_suffix = [0u32; 65];
                for j in (0..n_non).rev() {
                    non_suffix[j] = non_suffix[j + 1] + non_ov[j].2;
                }
                let mut ov_suffix = [0u32; 65];
                for j in (0..n_ov).rev() {
                    ov_suffix[j] = ov_suffix[j + 1] + ov[j].2;
                }
                let ov_total = ov_suffix[0];
                let mut stack = InlineStack::<(usize, u32, u64, u32), 136>::new();
                stack.push((0, 0, 0, u32::MAX));
                while let Some((j, got, g, mind)) = stack.pop() {
                    if dp.out {
                        break;
                    }
                    if got >= need {
                        if got - mind >= need {
                            continue;
                        }
                        picks_buf.clear();
                        for &(i, a, _) in non_ov.iter() {
                            if g & (1u64 << i) != 0 {
                                picks_buf.push((i, a, u8::MAX));
                            }
                        }
                        if let Some(r) =
                            exec_group(dp, &s, want, pending, ex_at, dead, used, ti, &picks_buf, log)
                        {
                            return Some(r);
                        }
                        continue;
                    }
                    if j == n_non {
                        let rem = need - got;
                        if rem > ov_total {
                            continue;
                        }
                        picks_buf.clear();
                        for &(i, a, _) in non_ov.iter() {
                            if g & (1u64 << i) != 0 {
                                picks_buf.push((i, a, u8::MAX));
                            }
                        }
                        if n_ov == 1 {
                            picks_buf.push((ov[0].0, ov[0].1, rem as u8));
                            if let Some(r) = exec_group(
                                dp, &s, want, pending, ex_at, dead, used, ti, &picks_buf, log,
                            ) {
                                return Some(r);
                            }
                        } else if let Some(r) = alloc_ov(
                            dp,
                            &s,
                            want,
                            pending,
                            ex_at,
                            dead,
                            used,
                            ti,
                            ov,
                            &ov_suffix[..=n_ov],
                            0,
                            rem,
                            &mut picks_buf,
                            log,
                        ) {
                            return Some(r);
                        }
                        continue;
                    }
                    if got + non_suffix[j] + ov_total < need {
                        continue;
                    }
                    stack.push((j + 1, got, g, mind));
                    let (i, _, d) = non_ov[j];
                    stack.push((j + 1, got + d, g | (1u64 << i), mind.min(d)));
                }
            }
        }
        // Combat-exile relay leading blows, early exiles, and deferred contested moves
        // (skipped when an independent MRV target was forced: it commutes with all moves/exiles).
        if mrv_ti == dp.nt && !dp.out {
            let rem_ex_all = dp.combat_exile_mask & !used;
            let rem_ex_count = rem_ex_all.count_ones();
            let mut rem_ex = rem_ex_all;
            while rem_ex != 0 && !dp.out {
                let i = rem_ex.trailing_zeros() as usize;
                rem_ex &= rem_ex - 1;
                let orig = dp.fo[i];
                let u = dp.fu[i];
                if ex_at[i] != NO_CELL {
                    // Already moved & attacked on `ex_at[i]`: allow early exile to vacate `ex_at[i]`.
                    let h = ex_at[i];
                    if s.can_exile_piece(h) {
                        let emark = log.len();
                        let emv = MinionsMove::Exile { at: h };
                        let s2 = Minions::apply(&s, &emv);
                        log.push(emv);
                        let mut next_ex_at = ex_at;
                        next_ex_at[i] = NO_CELL;
                        if let Some(r) = go(
                            dp,
                            s2,
                            want,
                            pending,
                            next_ex_at,
                            dead,
                            used | (1u64 << i),
                            log,
                        ) {
                            return Some(r);
                        }
                        log.truncate(emark);
                    }
                    continue;
                }
                if pending == 0 && rem_ex_count <= 1 {
                    continue;
                }
                let dmg = live_dmg(dp, &s, pending, &ex_at, i, false);
                // Leading blow on an alive kill target (damaging it, then immediately exiling to free `orig` and `h`).
                for ti in 0..dp.nt {
                    if dp.out || dead & (1u32 << ti) != 0 || dp.unsummon_mask & (1u32 << ti) != 0 {
                        continue;
                    }
                    if dp.hit_mask[ti] & (1u64 << i) == 0 {
                        continue;
                    }
                    let t = dp.tg[ti];
                    let need = rem_need_of(dp, &s, ti);
                    if dmg == 0 || dmg >= need {
                        continue;
                    }
                    let Some(h) = exile_strike_hex(&s, orig, u, t) else {
                        continue;
                    };
                    let mut s2 = s.clone();
                    let emark = log.len();
                    if h != orig {
                        let mv = MinionsMove::Move { from: orig, to: h };
                        s2 = Minions::apply(&s2, &mv);
                        log.push(mv);
                    }
                    while s2.winner == 0
                        && s2.piece_at(t).is_some()
                        && s2.can_attack_piece(h, u)
                    {
                        let amv = MinionsMove::Attack { from: h, to: t };
                        s2 = Minions::apply(&s2, &amv);
                        log.push(amv);
                    }
                    if s2.winner != 0 {
                        return Some(s2);
                    }
                    let emv = MinionsMove::Exile { at: h };
                    s2 = Minions::apply(&s2, &emv);
                    log.push(emv);
                    if let Some(r) = go(
                        dp,
                        s2,
                        want,
                        pending,
                        ex_at,
                        dead,
                        used | (1u64 << i),
                        log,
                    ) {
                        return Some(r);
                    }
                    log.truncate(emark);
                }
                // Early non-attack exile to free `orig` for a pending mover or another combat exile.
                let other_ex_relay = exile_relay_bb_except(dp, dead, used, &ex_at, i);
                if !dp.out
                    && has(pending_dests | other_ex_relay, orig)
                    && s.can_exile_piece(orig)
                {
                    let emark = log.len();
                    let emv = MinionsMove::Exile { at: orig };
                    let s2 = Minions::apply(&s, &emv);
                    log.push(emv);
                    if let Some(r) = go(
                        dp,
                        s2,
                        want,
                        pending,
                        ex_at,
                        dead,
                        used | (1u64 << i),
                        log,
                    ) {
                        return Some(r);
                    }
                    log.truncate(emark);
                }
            }
            // Explicit branch for non-exiled moves deferred by `reserved` (`exile_relay_bb`):
            // allow `o -> want[o]` when `o` is needed as a non-exiled attacker or vacates a hex
            // wanted by a combat exile or another pending mover.
            if reserved != 0 && pending != 0 && !dp.out {
                let mut live_atk_origs: Bb = 0;
                for ti in 0..dp.nt {
                    if dead & (1u32 << ti) != 0 {
                        continue;
                    }
                    let mut m = dp.hit_mask[ti] & !used & !dp.combat_exile_mask;
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        live_atk_origs |= bit(dp.fo[i]);
                    }
                }
                let need_move_origs = live_atk_origs | reserved | pending_dests;
                let enemy = side_bb(&s, 1);
                for o in cells(pending) {
                    if dp.out {
                        break;
                    }
                    let d = want[o as usize];
                    if d == NO_CELL || !has(reserved, d) || !has(need_move_origs, o) {
                        continue;
                    }
                    let Some((sd, u)) = s.piece_at(o) else {
                        continue;
                    };
                    if sd != 0 || !s.can_move_piece(o) || s.piece_at(d).is_some() {
                        continue;
                    }
                    if !can_move_reach(&s, o, d, u, enemy) {
                        continue;
                    }
                    let dmark = log.len();
                    let mut s2 = s.clone();
                    let mv = MinionsMove::Move { from: o, to: d };
                    s2.move_cell_in_place(o, d);
                    s2.ply += 1;
                    log.push(mv);
                    let mut want2 = want;
                    want2[o as usize] = NO_CELL;
                    let pending2 = pending & !bit(o);
                    if let Some(r) = go(dp, s2, want2, pending2, ex_at, dead, used, log) {
                        return Some(r);
                    }
                    log.truncate(dmark);
                }
            }
        }
        if dp.use_memo && !dp.out {
            if dp.use_ex_memo {
                dp.failed_ex.insert((dead, used, dsig));
            } else {
                dp.failed.insert((dead, used));
            }
        }
        log.truncate(mark);
        None
    }
    let use_memo = nt > 1 || combat_exile_mask != 0;
    let use_ex_memo = combat_exile_mask != 0 || multi_mask != 0;
    // Keep `can_prove_impossible` strictly gated on `combat_exiles == 0` (Option A, #1516):
    // 100% sound with zero risk of false `Impossible` on multi-attacker/cycle/exile-chain edge cases.
    let can_prove_impossible = combat_exiles == 0;
    let mut dp = Dp {
        fo,
        fd,
        fu,
        fu_dmg,
        fu_range,
        ex_reach_relaxed,
        combat_exile_mask,
        multi_mask,
        is_flurry_mask,
        tg,
        t_def,
        unsummon_mask,
        need_t,
        hit_mask,
        nt,
        has_necro_target,
        use_memo,
        use_ex_memo,
        failed: if use_memo && !use_ex_memo {
            DP_FAILED.with(take_set)
        } else {
            HashSet::default()
        },
        failed_ex: if use_memo && use_ex_memo {
            DP_FAILED_EX.with(take_set)
        } else {
            HashSet::default()
        },
        nodes: 0,
        max: max_nodes,
        out: false,
    };
    let mark = log.len();
    let r = go(&mut dp, base.clone(), want, pending, [NO_CELL; 64], 0, 0, log);
    if use_memo {
        if !use_ex_memo {
            DP_FAILED.with(|c| give_back(c, take(&mut dp.failed), 4096));
        } else {
            DP_FAILED_EX.with(|c| give_back(c, take(&mut dp.failed_ex), 4096));
        }
    }
    DP_STATS[0].fetch_add(1, Ordering::Relaxed);
    DP_STATS[1].fetch_add(u64::from(dp.nodes), Ordering::Relaxed);
    if let Some(s) = r {
        return DpOutcome::Realized(s);
    }
    log.truncate(mark);
    if dp.out {
        DpOutcome::BudgetExhausted
    } else if !can_prove_impossible {
        DpOutcome::Unsupported
    } else {
        DpOutcome::Impossible
    }
}

/// The won-game half of a declaration that removes the enemy necromancer (2026-11-04): reaching the necromancer's
/// removal completes the declaration, so declared moves become optional and a unit still waiting to move may
/// attack from where it stands (then it never moves). Search over (dead targets, used units, moved units) with
/// moves as choices and kills as minimal groups (the group argument holds here too: `Groups.lean`), failures
/// memoized; gives up (None, `Some(false)` never claimed) past `max_nodes`. Returns `Some(Some(state))` on a win,
/// `Some(None)` when no win exists, `None` when out of nodes.
pub fn dp_win_log(
    base: &MinionsState,
    spec: &TurnSpec,
    max_nodes: u32,
    log: &mut Vec<MinionsMove>,
) -> Option<Option<MinionsState>> {
    dp_win_outcome_bounded(base, spec, max_nodes, log).into_opt()
}

fn dp_win_outcome_bounded(
    base: &MinionsState,
    spec: &TurnSpec,
    max_nodes: u32,
    log: &mut Vec<MinionsMove>,
) -> DpOutcome {
    if has_dp_unsupported_spell_state(base) {
        return DpOutcome::Unsupported;
    }
    let mut fo = [0u8; 64];
    let mut fd = [0u8; 64];
    let mut fu = [Unit::ZOMBIE; 64];
    let mut exile_mask: u64 = 0;
    let mut nf = 0;
    for c in cells(side_bb(base, 0)) {
        if nf == 63 {
            return DpOutcome::Unsupported;
        }
        let (_, u) = base.piece_at(c).expect("friend");
        let k = spec.moves[c as usize];
        if k == MOVE_EXILE {
            if !base.can_exile_piece(c) {
                return DpOutcome::Unsupported;
            }
            fo[nf] = c;
            fd[nf] = NO_CELL;
            fu[nf] = u;
            exile_mask |= 1u64 << nf;
            nf += 1;
            continue;
        }
        let d = if k == NO_MOVE || k == 0 {
            c
        } else {
            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        if d == NO_CELL {
            return DpOutcome::Unsupported;
        }
        fo[nf] = c;
        fd[nf] = d;
        fu[nf] = u;
        nf += 1;
    }
    let mut tg = [0u8; 32];
    let mut nt = 0;
    for e in cells(side_bb(base, 1)) {
        if spec.targets[e as usize] != TARGET_STAY {
            if nt == 31 {
                return DpOutcome::Unsupported;
            }
            tg[nt] = e;
            nt += 1;
        }
    }
    // Query-local overlapping multi-attacker check (M1/M3).
    if nt >= 2 {
        let staying_e = byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY) & side_bb(base, 1);
        for i in 0..nf {
            if is_multi_unit_at(base, fo[i], fu[i]).is_none() {
                continue;
            }
            let ust = base.effective_stats_at(fo[i]);
            let valid_hexes = if exile_mask & (1u64 << i) != 0 {
                if ust.lumbering || !base.can_move_piece(fo[i]) {
                    bit(fo[i])
                } else {
                    let pass = base.passable_bb_for_stats(&ust, staying_e);
                    reachable(bit(fo[i]), ust.speed, pass)
                }
            } else if fd[i] != fo[i] && !ust.lumbering && base.can_move_piece(fo[i]) {
                bit(fo[i]) | bit(fd[i])
            } else {
                bit(fo[i])
            };
            let mut once_h: Bb = 0;
            for ti in 0..nt {
                let t = tg[ti];
                let Some(_) = base.piece_at(t) else {
                    continue;
                };
                let unsummon = spec.targets[t as usize] == TARGET_UNSUMMON;
                let compat = if unsummon {
                    matches!(ust.attack, Attack::Unsummon(_)) && !base.effective_stats_at(t).persistent
                } else {
                    base.remaining_kill_damage_against_cell(fo[i], t) > 0
                };
                if !compat {
                    continue;
                }
                let h_bb = valid_hexes & attack_ring(t, ust.range);
                if once_h & h_bb != 0 {
                    return DpOutcome::Unsupported;
                }
                once_h |= h_bb;
            }
        }
    }
    struct W<'a> {
        spec: &'a TurnSpec,
        fo: [u8; 64],
        fd: [u8; 64],
        fu: [Unit; 64],
        exile_mask: u64,
        nf: usize,
        tg: [u8; 32],
        nt: usize,
        failed: HashSet<(u32, u64, u64), KeyBuildPair>,
        failed_ex: HashSet<(u32, u64, u64, u64), KeyBuildPair>,
        nodes: u32,
        max: u32,
        out: bool,
    }
    fn win_dmg_sig(w: &W, s: &MinionsState, dead: u32) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for ti in 0..w.nt {
            if dead & (1u32 << ti) == 0 {
                let d = u64::from(s.damage_on(w.tg[ti]));
                if d != 0 {
                    h ^= (u64::from(ti as u8) << 8) | d;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        h
    }
    // where non-exile unit i stands: its destination once moved, else its origin
    fn at(w: &W, moved: u64, i: usize) -> u8 {
        if moved & (1u64 << i) != 0 {
            w.fd[i]
        } else {
            w.fo[i]
        }
    }
    fn win_exile_strike_hex(s: &MinionsState, orig: u8, u: Unit, target: u8) -> Option<u8> {
        let st = s.effective_stats_at(orig);
        if dist(orig, target) <= u32::from(st.range) && s.can_attack_piece(orig, u) {
            return Some(orig);
        }
        if st.lumbering || !s.can_move_piece(orig) {
            return None;
        }
        let pass = s.passable_bb_for_stats(&st, side_bb(s, 1));
        let reach = reachable(bit(orig), st.speed, pass);
        let cand = reach & s.empty_bb() & attack_ring(target, st.range);
        (cand != 0).then(|| cand.trailing_zeros() as u8)
    }
    fn go(
        w: &mut W,
        s: &MinionsState,
        dead: u32,
        used: u64,
        moved: u64,
        log: &mut Vec<MinionsMove>,
    ) -> Option<MinionsState> {
        if s.winner != 0 {
            return Some(s.clone());
        }
        let dsig = if w.exile_mask != 0 {
            win_dmg_sig(w, s, dead)
        } else {
            0
        };
        if w.out {
            return None;
        }
        if w.exile_mask != 0 {
            if w.failed_ex.contains(&(dead, used, moved, dsig)) {
                return None;
            }
        } else if w.failed.contains(&(dead, used, moved)) {
            return None;
        }
        w.nodes += 1;
        if w.nodes > w.max || (w.nodes & 31 == 0 && past_deadline()) {
            w.out = true;
            return None;
        }
        // moves (a choice: moving can take a unit out of range) and origin exiles (vacating a hex)
        let enemy = side_bb(s, 1);
        for i in 0..w.nf {
            if w.out {
                return None;
            }
            if moved & (1u64 << i) != 0 || used & (1u64 << i) != 0 {
                continue;
            }
            let (o, d) = (w.fo[i], w.fd[i]);
            if w.exile_mask & (1u64 << i) != 0 {
                if s.can_exile_piece(o) {
                    let mv = MinionsMove::Exile { at: o };
                    let s2 = Minions::apply(s, &mv);
                    log.push(mv);
                    if let Some(r) = go(w, &s2, dead, used | (1u64 << i), moved | (1u64 << i), log) {
                        return Some(r);
                    }
                    log.pop();
                }
                continue;
            }
            if o == d {
                continue;
            }
            let Some((sd, _u)) = s.piece_at(o) else {
                continue;
            };
            if sd != 0 || !s.can_move_piece(o) || s.piece_at(d).is_some() {
                continue;
            }
            let st = s.effective_stats_at(o);
            let pass = s.passable_bb_for_stats(&st, enemy);
            if !has(reachable(bit(o), st.speed, pass), d) {
                continue;
            }
            let mv = MinionsMove::Move { from: o, to: d };
            let s2 = Minions::apply(s, &mv);
            log.push(mv);
            if let Some(r) = go(w, &s2, dead, used, moved | (1u64 << i), log) {
                return Some(r);
            }
            log.pop();
            if w.out {
                return None;
            }
        }
        // declared cycles among the non-exile units still waiting (one simultaneous action in the engine)
        {
            let mut want = [NO_CELL; NUM_CELLS];
            for i in 0..w.nf {
                if w.exile_mask & (1u64 << i) == 0
                    && w.fo[i] != w.fd[i]
                    && moved & (1u64 << i) == 0
                    && used & (1u64 << i) == 0
                {
                    want[w.fo[i] as usize] = w.fd[i];
                }
            }
            for mv in declared_cycles(s, &want, 0) {
                if w.out {
                    return None;
                }
                let mut m2 = moved;
                for (o, _) in mv.relocations() {
                    if let Some(i) = (0..w.nf).find(|&i| w.fo[i] == o) {
                        m2 |= 1u64 << i;
                    }
                }
                let s2 = Minions::apply(s, &mv);
                log.push(mv);
                if let Some(r) = go(w, &s2, dead, used, m2, log) {
                    return Some(r);
                }
                log.pop();
                if w.out {
                    return None;
                }
            }
        }
        // kills by minimal groups, attackers from where they stand (or exiles relaying via empty ring hex)
        for ti in 0..w.nt {
            if w.out {
                return None;
            }
            if dead & (1 << ti) != 0 {
                continue;
            }
            let t = w.tg[ti];
            let Some((tsd, _tu)) = s.piece_at(t) else {
                continue;
            };
            if tsd == 0 {
                continue;
            }
            let unsummon = w.spec.targets[t as usize] == TARGET_UNSUMMON;
            let need = if unsummon {
                1
            } else {
                u32::from(s.effective_stats_at(t).defense.saturating_sub(s.damage_on(t)))
            };
            let mut av = [(0usize, 0u8, 0u32); 64];
            let mut na = 0;
            let mut total = 0;
            for i in 0..w.nf {
                if used & (1u64 << i) != 0 {
                    continue;
                }
                let (a, _u) = if w.exile_mask & (1u64 << i) != 0 {
                    if moved & (1u64 << i) != 0 {
                        continue;
                    }
                    let u = w.fu[i];
                    let Some(h) = win_exile_strike_hex(s, w.fo[i], u, t) else {
                        continue;
                    };
                    (h, u)
                } else {
                    let a = at(w, moved, i);
                    let Some((sd, u)) = s.piece_at(a) else {
                        continue;
                    };
                    if sd != 0 || !s.can_attack_piece(a, u) || dist(a, t) > u32::from(s.effective_stats_at(a).range) {
                        continue;
                    }
                    (a, u)
                };
                let from_c = if w.exile_mask & (1u64 << i) != 0 {
                    w.fo[i]
                } else {
                    a
                };
                let d = if unsummon {
                    u32::from(matches!(s.effective_stats_at(from_c).attack, Attack::Unsummon(_)))
                } else {
                    u32::from(s.remaining_kill_damage_against_cell(from_c, t))
                };
                if d > 0 {
                    av[na] = (i, a, d);
                    na += 1;
                    total += d;
                }
            }
            if total < need {
                continue;
            }
            let av = &mut av[..na];
            av.sort_by_key(|&(_, _, d)| Reverse(d));
            let mut suffix = [0u32; 65];
            for j in (0..na).rev() {
                suffix[j] = suffix[j + 1] + av[j].2;
            }
            let mut stack = InlineStack::<(usize, u32, u64, u32), 136>::new();
            stack.push((0, 0, 0, u32::MAX));
            while let Some((j, got, g, mind)) = stack.pop() {
                if w.out {
                    return None;
                }
                if got >= need {
                    if got - mind >= need {
                        continue;
                    }
                    let mut s2 = s.clone();
                    let gmark = log.len();
                    let mut m2 = moved;
                    let mut ok_group = true;
                    for &pass_ex in &[true, false] {
                        for &(i, a, _) in av.iter() {
                            if g & (1u64 << i) == 0 {
                                continue;
                            }
                            let is_ex = w.exile_mask & (1u64 << i) != 0;
                            if is_ex != pass_ex {
                                continue;
                            }
                            if is_ex {
                                let orig = w.fo[i];
                                let mut h = a;
                                if h != orig {
                                    if s2.piece_at(h).is_some() {
                                        let Some(h2) = win_exile_strike_hex(&s2, orig, w.fu[i], t) else {
                                            ok_group = false;
                                            break;
                                        };
                                        h = h2;
                                    }
                                    if h != orig {
                                        let mv = MinionsMove::Move { from: orig, to: h };
                                        s2 = Minions::apply(&s2, &mv);
                                        log.push(mv);
                                    }
                                }
                                while s2.winner == 0
                                    && s2.piece_at(t).is_some()
                                    && s2.can_attack_piece(h, w.fu[i])
                                {
                                    let mv = MinionsMove::Attack { from: h, to: t };
                                    s2 = Minions::apply(&s2, &mv);
                                    log.push(mv);
                                }
                                if s2.winner != 0 {
                                    return Some(s2);
                                }
                                let emv = MinionsMove::Exile { at: h };
                                s2 = Minions::apply(&s2, &emv);
                                log.push(emv);
                                m2 |= 1u64 << i;
                            } else {
                                while s2.winner == 0
                                    && s2.piece_at(t).is_some()
                                    && s2.can_attack_piece(a, w.fu[i])
                                {
                                    let mv = MinionsMove::Attack { from: a, to: t };
                                    s2 = Minions::apply(&s2, &mv);
                                    log.push(mv);
                                }
                                if s2.winner != 0 {
                                    return Some(s2);
                                }
                            }
                        }
                        if !ok_group {
                            break;
                        }
                    }
                    if !ok_group || s2.piece_at(t).is_some_and(|(sd, _)| sd != 0) {
                        log.truncate(gmark);
                        continue;
                    }
                    if let Some(r) = go(w, &s2, dead | (1 << ti), used | g, m2, log) {
                        return Some(r);
                    }
                    log.truncate(gmark);
                    if w.out {
                        return None;
                    }
                    continue;
                }
                if j == na || got + suffix[j] < need {
                    continue;
                }
                stack.push((j + 1, got, g, mind));
                let (i, _, d) = av[j];
                stack.push((j + 1, got + d, g | (1u64 << i), mind.min(d)));
            }
        }
        // Exiled relay leading blows: strike an alive kill target and immediately exile so a
        // subsequent attacker (exiled or non-exiled) can step onto the vacated hex.
        let mut rem_ex = w.exile_mask & !used & !moved;
        while rem_ex != 0 && !w.out {
            let i = rem_ex.trailing_zeros() as usize;
            rem_ex &= rem_ex - 1;
            let orig = w.fo[i];
            let u = w.fu[i];
            for ti in 0..w.nt {
                if w.out || dead & (1u32 << ti) != 0 {
                    continue;
                }
                let t = w.tg[ti];
                if w.spec.targets[t as usize] == TARGET_UNSUMMON {
                    continue;
                }
                let Some((tsd, _tu)) = s.piece_at(t) else {
                    continue;
                };
                if tsd == 0 {
                    continue;
                }
                let need = u32::from(s.effective_stats_at(t).defense.saturating_sub(s.damage_on(t)));
                let dmg = u32::from(s.remaining_kill_damage_against_cell(orig, t));
                if dmg == 0 || dmg >= need {
                    continue;
                }
                let Some(h) = win_exile_strike_hex(s, orig, u, t) else {
                    continue;
                };
                let mut s2 = s.clone();
                let emark = log.len();
                if h != orig {
                    let mv = MinionsMove::Move { from: orig, to: h };
                    s2 = Minions::apply(&s2, &mv);
                    log.push(mv);
                }
                while s2.winner == 0
                    && s2.piece_at(t).is_some()
                    && s2.can_attack_piece(h, u)
                {
                    let amv = MinionsMove::Attack { from: h, to: t };
                    s2 = Minions::apply(&s2, &amv);
                    log.push(amv);
                }
                if s2.winner != 0 {
                    return Some(s2);
                }
                let emv = MinionsMove::Exile { at: h };
                s2 = Minions::apply(&s2, &emv);
                log.push(emv);
                if let Some(r) = go(w, &s2, dead, used | (1u64 << i), moved | (1u64 << i), log) {
                    return Some(r);
                }
                log.truncate(emark);
            }
        }
        if !w.out {
            if w.exile_mask != 0 {
                w.failed_ex.insert((dead, used, moved, dsig));
            } else {
                w.failed.insert((dead, used, moved));
            }
        }
        None
    }
    let mut w = W {
        spec,
        fo,
        fd,
        fu,
        exile_mask,
        nf,
        tg,
        nt,
        failed: if exile_mask == 0 {
            DP_WIN_FAILED.with(take_set)
        } else {
            HashSet::default()
        },
        failed_ex: HashSet::default(),
        nodes: 0,
        max: max_nodes,
        out: false,
    };
    let mark = log.len();
    let r = go(&mut w, base, 0, 0, 0, log);
    if exile_mask == 0 {
        DP_WIN_FAILED.with(|c| give_back(c, take(&mut w.failed), 4096));
    }
    DP_STATS[2].fetch_add(1, Ordering::Relaxed);
    DP_STATS[3].fetch_add(u64::from(w.nodes), Ordering::Relaxed);
    if let Some(s) = r {
        return DpOutcome::Realized(s);
    }
    log.truncate(mark);
    if w.out {
        DP_STATS[4].fetch_add(1, Ordering::Relaxed);
        DpOutcome::BudgetExhausted
    } else if exile_mask != 0 {
        DpOutcome::Unsupported
    } else {
        DpOutcome::Impossible
    }
}

/// A cheap refutation for PARTIAL declarations (2026-11-04): the exact DP run on a relaxation of the declaration.
/// Undecided friends attack with their damage from any hex they could reach (no move needed, no hex taken, never
/// in anyone's way); unfated enemies count as already removed (they block nothing and need no attack); decided
/// moves, declared kills and the one-attack-per-unit rule are kept. Every completion of the declaration that
/// realizes is simulated by the relaxation (more damage, more room: `Relax.lean`), so `Some(false)` proves the
/// declaration impossible. Declarations that remove the necromancer are not judged (`Some(true)`: the game can
/// end before the other removals). `None` when out of `max_nodes`.
/// `STEPS_RELAXED_DP=1`: partial declarations go through [`relaxed_dp`] before the plan-space search.
pub fn relaxed_dp_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STEPS_RELAXED_DP").is_ok_and(|v| v == "1"))
}

/// [`relaxed_dp`] pre-checks: calls, refutations, nanoseconds.
pub static RELAXED_DP_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub fn relaxed_dp(base: &MinionsState, spec: &TurnSpec, decided: Bb, fated: Bb, max_nodes: u32) -> Option<bool> {
    if has_dp_unsupported_spell_state(base)
        || has_spell_combat_assist(base)
        || terrain_clear_masks(base) > 1
    {
        return None;
    }
    if necro_declared(base, spec) {
        return Some(true);
    }
    let friends = side_bb(base, 0);
    let enemies = side_bb(base, 1);
    // declared targets (fated, not staying)
    let mut tg = [0u8; 32];
    let mut need = [0u32; 32];
    let mut nt = 0;
    let mut staying: Bb = 0;
    for e in bitboard::cells(enemies & fated) {
        let t = spec.targets[e as usize];
        if t == TARGET_STAY {
            staying |= bit(e);
            continue;
        }
        let Some((_, _tu)) = base.piece_at(e) else {
            continue;
        };
        if nt == 32 {
            return None;
        }
        tg[nt] = e;
        need[nt] = if t == TARGET_UNSUMMON {
            1
        } else {
            u32::from(base.effective_stats_at(e).defense.saturating_sub(base.damage_on(e)))
        };
        nt += 1;
    }
    let declared_mask: u32 = if nt == 32 { u32::MAX } else { (1u32 << nt) - 1 };
    let declared_n = nt;
    // unfated enemies: optional targets (removable by a group, blocking until removed); RELAXED_DP_OPEN=0 treats
    // them as removed already
    let open_optional = std::env::var("RELAXED_DP_OPEN").map_or(true, |v| v != "0");
    let open = enemies & !fated;
    for e in bitboard::cells(open) {
        if !open_optional {
            break;
        }
        let Some((_, _tu)) = base.piece_at(e) else {
            continue;
        };
        if nt == 32 {
            return None;
        }
        tg[nt] = e;
        need[nt] = u32::from(base.effective_stats_at(e).defense.saturating_sub(base.damage_on(e)));
        nt += 1;
    }
    // decided friends: origin, destination
    let mut claimed: Bb = 0;
    let mut claimed_stay: Bb = 0;
    for c in cells(friends & decided) {
        let k = spec.moves[c as usize];
        if k == MOVE_EXILE {
            continue;
        }
        let d = if k == NO_MOVE || k == 0 {
            c
        } else {
            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        if d != NO_CELL {
            claimed |= bit(d);
            if d == c {
                claimed_stay |= bit(d);
            }
        }
    }
    // an undecided non-exilable unit (necromancer) on a decided destination must leave
    for c in cells(friends & !decided & claimed) {
        let Some((_, _u)) = base.piece_at(c) else {
            continue;
        };
        let st = base.effective_stats_at(c);
        if !st.necromancer {
            continue;
        }
        if !base.can_move_piece(c) {
            return Some(false);
        }
        let pass = base.passable_bb_for_stats(&st, staying);
        if reachable(bit(c), st.speed, pass) & !bit(c) & !claimed & !staying == 0 {
            return Some(false);
        }
    }
    // attackers: (origin, final hex for decided movers or NO_CELL, damage per target)
    let mut ao = [0u8; 32];
    let mut ad = [NO_CELL; 32];
    let mut dm = [[0u32; 32]; 32];
    let mut na = 0;
    let mut movers: u32 = 0; // attackers that are decided movers (must move first)
    for c in cells(friends) {
        let Some((_, u)) = base.piece_at(c) else {
            continue;
        };
        if na == 32 {
            return None;
        }
        let st = base.effective_stats_at(c);
        let can_atk = base.can_attack_piece(c, u);
        let dec = has(decided, c);
        let k = spec.moves[c as usize];
        let (dest, ends): (u8, Bb) = if dec && k != MOVE_EXILE {
            let d = if k == NO_MOVE || k == 0 {
                c
            } else {
                move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            (
                d,
                if !can_atk || d == NO_CELL || (st.lumbering && d != c) {
                    0
                } else {
                    bit(d)
                },
            )
        } else {
            let is_exilable = !st.necromancer;
            let excl = if is_exilable { claimed_stay } else { claimed };
            let stay = if has(excl, c) { 0 } else { bit(c) };
            let ends = if !can_atk {
                0
            } else if st.lumbering || !base.can_move_piece(c) {
                stay
            } else {
                let pass = base.passable_bb_for_stats(&st, staying);
                stay | (reachable(bit(c), st.speed, pass) & !bit(c) & !excl & !staying)
            };
            (NO_CELL, ends)
        };
        let i = na;
        na += 1;
        ao[i] = c;
        if dec && dest != NO_CELL && dest != c {
            ad[i] = dest;
            movers |= 1 << i;
        }
        if ends == 0 {
            continue;
        }
        let is_multi = is_multi_unit_at(base, c, u).is_some();
        let mut multi_once_h: Bb = 0;
        for ti in 0..nt {
            let t = tg[ti];
            let ring = attack_ring(t, st.range);
            let h_bb = ends & ring;
            if h_bb == 0 {
                continue;
            }
            let (_, _tu) = base.piece_at(t).expect("target");
            dm[i][ti] = if ti >= declared_n {
                // unfated: removable by a kill or (generously) by any unsummoning attack
                if matches!(st.attack, Attack::Unsummon(_)) {
                    need[ti].max(1)
                } else {
                    u32::from(base.remaining_kill_damage_against_cell(c, t))
                }
            } else if spec.targets[t as usize] == TARGET_UNSUMMON {
                u32::from(matches!(st.attack, Attack::Unsummon(_)))
            } else {
                u32::from(base.remaining_kill_damage_against_cell(c, t))
            };
            if is_multi && dm[i][ti] > 0 {
                if multi_once_h & h_bb != 0 {
                    return None;
                }
                multi_once_h |= h_bb;
            }
        }
    }
    struct R<'a> {
        base: &'a MinionsState,
        staying: Bb,
        tg: [u8; 32],
        need: [u32; 32],
        nt: usize,
        ao: [u8; 32],
        ad: [u8; 32],
        dm: [[u32; 32]; 32],
        na: usize,
        movers: u32,
        decided_stayers: Bb,
        declared: u32,
        failed: std::collections::HashSet<(u32, u32), KeyBuildPair>,
        nodes: u32,
        max: u32,
        out: bool,
    }
    // the decided moves possible once targets `dead` are gone and movers `moved` have left
    fn close(r: &R, dead: u32, mut moved: u32) -> u32 {
        let mut alive = r.staying;
        for ti in 0..r.nt {
            if dead & (1 << ti) == 0 {
                alive |= bit(r.tg[ti]);
            }
        }
        loop {
            let mut any = false;
            for i in 0..r.na {
                if r.movers & (1 << i) == 0 || moved & (1 << i) != 0 {
                    continue;
                }
                let (o, d) = (r.ao[i], r.ad[i]);
                if has(alive, d) || has(r.decided_stayers, d) {
                    continue;
                }
                // a decided mover still standing on d must leave first
                if (0..r.na).any(|j| r.movers & (1 << j) != 0 && moved & (1 << j) == 0 && r.ao[j] == d) {
                    continue;
                }
                let Some((_, _u)) = r.base.piece_at(o) else {
                    continue;
                };
                if !r.base.can_move_piece(o) {
                    continue;
                }
                let st = r.base.effective_stats_at(o);
                let pass = r.base.passable_bb_for_stats(&st, alive);
                if has(bitboard::reachable(bit(o), st.speed, pass), d) {
                    moved |= 1 << i;
                    any = true;
                }
            }
            if !any {
                // declared cycles (one simultaneous action in the engine): every member can reach its hex
                for i in 0..r.na {
                    if r.movers & (1 << i) == 0 || moved & (1 << i) != 0 {
                        continue;
                    }
                    let mut members = 0u32;
                    let mut j = i;
                    let closed = loop {
                        members |= 1 << j;
                        let d = r.ad[j];
                        if has(alive, d) || has(r.decided_stayers, d) {
                            break false;
                        }
                        let Some(_) = r.base.piece_at(r.ao[j]) else {
                            break false;
                        };
                        let st = r.base.effective_stats_at(r.ao[j]);
                        let pass = r.base.passable_bb_for_stats(&st, alive);
                        if !r.base.can_move_piece(r.ao[j])
                            || !has(bitboard::reachable(bit(r.ao[j]), st.speed, pass), d)
                        {
                            break false;
                        }
                        let Some(k) = (0..r.na)
                            .find(|&k| r.movers & (1 << k) != 0 && moved & (1 << k) == 0 && r.ao[k] == d)
                        else {
                            break false;
                        };
                        if k == i {
                            break true;
                        }
                        if members & (1 << k) != 0 {
                            break false;
                        }
                        j = k;
                    };
                    if closed {
                        moved |= members;
                        any = true;
                    }
                }
                if !any {
                    return moved;
                }
            }
        }
    }
    fn go(r: &mut R, dead: u32, used: u32) -> bool {
        let moved = close(r, dead, 0);
        if dead & r.declared == r.declared && moved == r.movers {
            return true;
        }
        let all = if r.nt == 32 { u32::MAX } else { (1u32 << r.nt) - 1 };
        if dead == all {
            return false;
        }
        if r.out || r.failed.contains(&(dead, used)) {
            return false;
        }
        r.nodes += 1;
        if r.nodes > r.max || (r.nodes & 31 == 0 && past_deadline()) {
            r.out = true;
            return false;
        }
        for ti in 0..r.nt {
            if r.out {
                return false;
            }
            if dead & (1 << ti) != 0 {
                continue;
            }
            let need = r.need[ti];
            let mut av = [(0usize, 0u32); 32];
            let mut n = 0;
            let (mut total, mut later) = (0, 0);
            for i in 0..r.na {
                if used & (1 << i) != 0 {
                    continue;
                }
                let d = r.dm[i][ti];
                if r.movers & (1 << i) != 0 && moved & (1 << i) == 0 {
                    later += d; // may arrive once more targets fall
                    continue;
                }
                if d > 0 {
                    av[n] = (i, d);
                    n += 1;
                    total += d;
                }
            }
            if total + later < need {
                if r.declared & (1 << ti) == 0 {
                    continue; // an unfated enemy that cannot be removed simply stays
                }
                // this target can never fall from here: unused attackers only get fewer
                r.failed.insert((dead, used));
                return false;
            }
            if total < need {
                continue;
            }
            let av = &mut av[..n];
            av.sort_by_key(|&(_, d)| std::cmp::Reverse(d));
            let mut suffix = [0u32; 33];
            for j in (0..n).rev() {
                suffix[j] = suffix[j + 1] + av[j].1;
            }
            let mut stack = InlineStack::<(usize, u32, u32, u32), 72>::new();
            stack.push((0, 0, 0, u32::MAX));
            while let Some((j, got, g, mind)) = stack.pop() {
                if r.out {
                    return false;
                }
                if got >= need {
                    if got - mind < need && go(r, dead | (1 << ti), used | g) {
                        return true;
                    }
                    if r.out {
                        return false;
                    }
                    continue;
                }
                if j == n || got + suffix[j] < need {
                    continue;
                }
                stack.push((j + 1, got, g, mind));
                let (i, d) = av[j];
                stack.push((j + 1, got + d, g | (1 << i), mind.min(d)));
            }
        }
        if !r.out {
            r.failed.insert((dead, used));
        }
        false
    }
    let mut decided_stayers: Bb = 0;
    for c in bitboard::cells(friends & decided) {
        let k = spec.moves[c as usize];
        if k == NO_MOVE || k == 0 {
            decided_stayers |= bit(c);
        }
    }
    let mut r = R {
        base,
        staying,
        tg,
        need,
        nt,
        ao,
        ad,
        dm,
        na,
        movers,
        decided_stayers,
        declared: declared_mask,
        failed: std::collections::HashSet::default(),
        nodes: 0,
        max: max_nodes,
        out: false,
    };
    let ok = go(&mut r, 0, 0);
    if ok {
        Some(true)
    } else if r.out {
        None
    } else {
        Some(false)
    }
}

/// A complete declaration decided by the DP realizers: the realization (actions in `log`), or `Some(None)` when
/// none exists; `None` when either DP search stopped early (node cap, deadline, or bitmask limit:
/// `>= 63` in-range candidate attackers or `>= 31` targets).
pub fn dp_decide_log(
    base: &MinionsState,
    spec: &TurnSpec,
    log: &mut Vec<MinionsMove>,
) -> Option<Option<MinionsState>> {
    dp_decide_outcome_bounded(base, spec, dp_max_nodes(), log).into_opt()
}

fn dp_decide_outcome_bounded(
    base: &MinionsState,
    spec: &TurnSpec,
    max_nodes: u32,
    log: &mut Vec<MinionsMove>,
) -> DpOutcome {
    let real_unsupported = match dp_realize_outcome_bounded(base, spec, max_nodes, log) {
        DpOutcome::Realized(s) => return DpOutcome::Realized(s),
        DpOutcome::BudgetExhausted => return DpOutcome::BudgetExhausted,
        DpOutcome::Unsupported => {
            if !necro_declared(base, spec) {
                return DpOutcome::Unsupported;
            }
            true
        }
        DpOutcome::Impossible => {
            if !necro_declared(base, spec) {
                return DpOutcome::Impossible;
            }
            false
        }
    };
    match dp_win_outcome_bounded(base, spec, max_nodes, log) {
        DpOutcome::Impossible if real_unsupported => DpOutcome::Unsupported,
        other => other,
    }
}

/// [`dp_realize`] calls and search nodes.
pub static DP_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// (2026-11-09) The DP failure memos hash small integer tuples: SipHash (DefaultHasher) was ~1.5% of a single game's
/// search thread (perf). An Fx-style multiplicative hash; the memos are only queried, never iterated, so results are
/// unchanged.
#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.add(u64::from(x));
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    #[inline]
    fn write_u128(&mut self, x: u128) {
        self.add(x as u64);
        self.add((x >> 64) as u64);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
}

type KeyBuildPair = std::hash::BuildHasherDefault<FxHasher>;

/// Moves whenever possible, then a single declared kill (targets tried from
/// `first` onward), repeat. Returns the position after the attack phase if every
/// declared move and kill happened.
fn realize_sequential(
    base: &MinionsState,
    spec: &TurnSpec,
    first: usize,
    mut log: Option<&mut Vec<MinionsMove>>,
) -> Option<MinionsState> {
    if has_dp_unsupported_spell_state(base) {
        return None;
    }
    let me = 0u8;
    let mut s = base.clone();
    let mut want = [NO_CELL; NUM_CELLS];
    // Origins with a pending move (`want` set), walked lowest first.
    let mut pending: Bb = 0;
    for c in cells(s.side_bb(me)) {
        let k = spec.moves[c as usize];
        if k == MOVE_EXILE {
            return None;
        }
        if k != NO_MOVE && k != 0 {
            want[c as usize] = move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8);
            if want[c as usize] != NO_CELL {
                pending |= bit(c);
            }
        }
    }
    let mut targets: Vec<u8> = (0..NUM_CELLS as u8)
        .filter(|&c| spec.targets[c as usize] != TARGET_STAY)
        .collect();
    let nt = targets.len().max(1);
    targets.rotate_left(first % nt);
    let mut alive: Vec<bool> = targets
        .iter()
        .map(|&t| s.piece_at(t).is_some_and(|(sd, _)| sd != me))
        .collect();
    for _ in 0..4 * NUM_CELLS {
        // Moves.
        let mut moved = true;
        while moved {
            moved = false;
            let enemy = side_bb(&s, 1);
            for o in bitboard::cells(pending) {
                let d = want[o as usize];
                let Some((sd, _u)) = s.piece_at(o) else {
                    return None;
                };
                if sd != me || !s.can_move_piece(o) || s.piece_at(d).is_some() {
                    continue;
                }
                let st = s.effective_stats_at(o);
                let pass = s.passable_bb_for_stats(&st, enemy);
                if !has(bitboard::reachable(bit(o), st.speed, pass), d) {
                    continue;
                }
                let mv = MinionsMove::Move { from: o, to: d };
                s = Minions::apply(&s, &mv);
                if let Some(l) = log.as_deref_mut() {
                    l.push(mv);
                }
                want[o as usize] = NO_CELL;
                pending &= !bit(o);
                moved = true;
            }
            if !moved {
                // Declared cycles, once single moves stall.
                for mv in crate::turn::declared_cycles(&s, &want, me) {
                    s = Minions::apply(&s, &mv);
                    if let Some(l) = log.as_deref_mut() {
                        l.push(mv);
                    }
                    for (o, _) in mv.relocations() {
                        want[o as usize] = NO_CELL;
                        pending &= !bit(o);
                    }
                    moved = true;
                }
            }
        }
        if s.winner != 0 {
            return Some(s);
        }
        // One kill.
        let mut fired = false;
        for (ti, &t) in targets.iter().enumerate() {
            if !alive[ti] {
                continue;
            }
            let Some((_, _tu)) = s.piece_at(t) else {
                alive[ti] = false;
                continue;
            };
            let unsummon = spec.targets[t as usize] == TARGET_UNSUMMON;
            // Attackers in range, those with no pending move first (a stack
            // buffer, sorted stably like the vector it replaced).
            let mut atk_buf = [(0u8, 0u32); NUM_CELLS];
            let mut n_atk = 0;
            for a in bitboard::cells(s.side_bb(me)) {
                let Some((_, u)) = s.piece_at(a) else {
                    continue;
                };
                if !s.can_attack_piece(a, u) || dist(a, t) > s.effective_stats_at(a).range as u32 {
                    continue;
                }
                let dmg = if unsummon {
                    u32::from(matches!(s.effective_stats_at(a).attack, Attack::Unsummon(_)))
                } else {
                    u32::from(s.remaining_kill_damage_against_cell(a, t))
                };
                if dmg > 0 {
                    atk_buf[n_atk] = (a, dmg);
                    n_atk += 1;
                }
            }
            let atk = &mut atk_buf[..n_atk];
            atk.sort_by_key(|&(a, d)| (want[a as usize] != NO_CELL, Reverse(d)));
            let need = if unsummon {
                1
            } else {
                s.effective_stats_at(t).defense.saturating_sub(s.damage_on(t)) as u32
            };
            let mut got = 0;
            let mut n_use = 0;
            for &(_, d) in atk.iter() {
                if got >= need {
                    break;
                }
                got += d;
                n_use += 1;
            }
            if got < need {
                continue;
            }
            let start_scores = base.scores;
            let start_post_reset = base.post_reset_same_turn;
            for i in 0..n_use {
                let a = atk_buf[i].0;
                while s.winner == 0
                    && s.scores == start_scores
                    && (start_post_reset || !s.post_reset_same_turn)
                    && s.piece_at(t).is_some()
                {
                    let Some((_, u)) = s.piece_at(a) else {
                        break;
                    };
                    if !s.can_attack_piece(a, u) {
                        break;
                    }
                    let mv = MinionsMove::Attack { from: a, to: t };
                    s = Minions::apply(&s, &mv);
                    if let Some(l) = log.as_deref_mut() {
                        l.push(mv);
                    }
                }
                if s.winner != 0
                    || s.scores != start_scores
                    || (!start_post_reset && s.post_reset_same_turn)
                {
                    return Some(s);
                }
                if s.piece_at(t).is_none() {
                    break;
                }
            }
            if s.piece_at(t).is_some() {
                return None;
            }
            alive[ti] = false;
            fired = true;
            break;
        }
        if !fired {
            break;
        }
    }
    if want.iter().any(|&d| d != NO_CELL) || alive.iter().any(|&a| a) {
        return None;
    }
    let s = Minions::apply(&s, &MinionsMove::EndPhase);
    if let Some(l) = log {
        l.push(MinionsMove::EndPhase);
    }
    Some(s)
}

/// Friendly units that can still attack, with the hexes each could end on:
/// a decided unit its destination (none if lumbering and moved); an undecided
/// one its origin (unless claimed) plus reachable hexes not in `block`.
/// Enemies in `open` (not yet fated) may be removed, so they block nothing.
fn attackers(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    block: Bb,
    open: Bb,
) -> Vec<(u8, Unit, Bb)> {
    attackers_exile(base, spec, decided, block, open, true)
}

fn attackers_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    block: Bb,
    open: Bb,
    allow_exile: bool,
) -> Vec<(u8, Unit, Bb)> {
    let mut out = Vec::with_capacity(decided.len() + 4);
    fill_attackers(base, spec, decided, block, open, allow_exile, &mut out);
    out
}

/// The declared kills/unsummons as assignment targets over `atk`, or `None`
/// if one has nobody able to reach it. Attack rings exclude the target's own
/// hex: a unit attacks after it moves, never before.
fn kill_targets(
    base: &MinionsState,
    spec: &TurnSpec,
    atk: &[(u8, Unit, Bb)],
) -> Option<Vec<Target>> {
    let fated_enemies = side_bb(base, 1) & !byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY);
    if fated_enemies == 0 {
        return Some(Vec::new());
    }
    let mut targets = Vec::with_capacity(fated_enemies.count_ones() as usize);
    for e in cells(fated_enemies) {
        let t = spec.targets[e as usize];
        let Some((sd, _tu)) = base.piece_at(e) else {
            continue;
        };
        if sd == 0 {
            continue;
        }
        let mut reach = Vec::new();
        for (i, &(ac, _u, ends)) in atk.iter().enumerate() {
            let ust = base.effective_stats_at(ac);
            let ring = attack_ring(e, ust.range);
            if ends & ring == 0 {
                continue;
            }
            let dmg = if t == TARGET_UNSUMMON {
                u32::from(matches!(ust.attack, Attack::Unsummon(_)))
            } else {
                kill_damage_against_cells(base, ac, e) as u32
            };
            if dmg > 0 {
                reach.push((i, dmg));
            }
        }
        if reach.is_empty() {
            return None;
        }
        let need = if t == TARGET_UNSUMMON {
            1
        } else {
            base.effective_stats_at(e).defense.saturating_sub(base.damage_on(e)) as u32
        };
        targets.push(Target {
            cell: e,
            need,
            reach,
        });
    }
    Some(targets)
}

/// Thread-local reusable buffers for `relaxed_feasible` so the hot option-check path
/// does zero per-candidate heap allocations.
struct RelaxedScratch {
    atk: Vec<(u8, Unit, Bb)>,
    targets: Vec<Target>,
    assign_atk: Vec<Attacker>,
    reach_pool: Vec<Vec<(usize, u32)>>,
}

impl RelaxedScratch {
    fn new() -> Self {
        RelaxedScratch {
            atk: Vec::new(),
            targets: Vec::new(),
            assign_atk: Vec::new(),
            reach_pool: Vec::new(),
        }
    }

    fn recycle_targets(&mut self) {
        for mut t in self.targets.drain(..) {
            t.reach.clear();
            self.reach_pool.push(t.reach);
        }
    }

    fn check(&mut self, base: &MinionsState, spec: &TurnSpec, fated_enemies: Bb, can_exile: u128) -> bool {
        self.recycle_targets();
        self.assign_atk.clear();
        for e in cells(fated_enemies) {
            let t = spec.targets[e as usize];
            let Some((sd, _tu)) = base.piece_at(e) else {
                continue;
            };
            if sd == 0 {
                continue;
            }
            let need = if t == TARGET_UNSUMMON {
                1
            } else {
                base.effective_stats_at(e).defense.saturating_sub(base.damage_on(e)) as u32
            };
            let mut reach = self.reach_pool.pop().unwrap_or_default();
            reach.clear();
            let mut sum_dmg = 0u32;
            for (i, &(ac, _u, ends)) in self.atk.iter().enumerate() {
                let ust = base.effective_stats_at(ac);
                let ring = attack_ring(e, ust.range);
                if ends & ring == 0 {
                    continue;
                }
                let dmg = if t == TARGET_UNSUMMON {
                    u32::from(matches!(ust.attack, Attack::Unsummon(_)))
                } else {
                    kill_damage_against_cells(base, ac, e) as u32
                };
                if dmg > 0 {
                    reach.push((i, dmg));
                    sum_dmg += dmg;
                }
            }
            if reach.is_empty() || sum_dmg < need {
                reach.clear();
                self.reach_pool.push(reach);
                return false;
            }
            self.targets.push(Target {
                cell: e,
                need,
                reach,
            });
        }
        if self.targets.is_empty() {
            return true;
        }
        let has_overlap_multi = has_overlapping_multi_on_targets(base, &self.atk, &self.targets);
        if has_overlap_multi {
            // Normalize multi-attackers to unit-damage (`d = 1`) with `attacks = rem_cap`
            // so `hall_violated` stays 100% sound on `STEPS_LEGAL=0` (M2).
            let mut is_multi_idx = [false; NUM_CELLS];
            for (i, &(c, u, _)) in self.atk.iter().enumerate() {
                let attacks = if let Some(cap) = is_multi_unit_at(base, c, u) {
                    if i < NUM_CELLS {
                        is_multi_idx[i] = true;
                    }
                    cap
                } else {
                    1
                };
                self.assign_atk.push(Attacker { cell: c, attacks });
            }
            for tgt in &mut self.targets {
                for &mut (ai, ref mut dmg) in &mut tgt.reach {
                    if ai < NUM_CELLS && is_multi_idx[ai] {
                        *dmg = 1;
                    }
                }
            }
            if hall_violated(&self.targets, &self.assign_atk) {
                return false;
            }
            return true;
        }
        for &(c, _, _) in &self.atk {
            self.assign_atk.push(Attacker {
                cell: c,
                attacks: 1,
            });
        }
        if hall_violated(&self.targets, &self.assign_atk) {
            return false;
        }
        let mut budget = POSITION_BUDGET;
        positions_exists(base, &self.targets, &self.atk, can_exile, &mut budget) != Some(false)
    }
}

thread_local! {
    static RELAXED_SCRATCH: RefCell<RelaxedScratch> = RefCell::new(RelaxedScratch::new());
}

/// Per-unit cached attacker reach bitboards for `Stage::Moves`: computes `reachable()` BFS
/// ONCE per unit `c` instead of once per candidate offset `k`.
struct MoveRelaxedCtx {
    fated_enemies: Bb,
    /// `(origin, unit, base_ends, is_undecided, is_exilable)`
    base_atk: [(u8, Unit, Bb, bool, bool); NUM_CELLS],
    n_atk: usize,
    c_unit: Option<(Unit, bool)>,
}

impl MoveRelaxedCtx {
    fn new(
        base: &MinionsState,
        spec: &TurnSpec,
        decided_before: &[u8],
        c: u8,
        allow_exile: bool,
    ) -> Option<Self> {
        if has_spell_combat_assist(base) || terrain_clear_masks(base) > 1 {
            return None;
        }
        let fated_enemies = side_bb(base, 1) & !byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY);
        if fated_enemies == 0 {
            return None;
        }
        let staying_enemies: Bb =
            side_bb(base, 1) & byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY);
        let mut claimed: Bb = 0;
        let mut claimed_stay: Bb = 0;
        let mut decided_bb: Bb = 0;
        for &f in decided_before {
            decided_bb |= bit(f);
            let k = spec.moves[f as usize];
            if k == MOVE_EXILE {
                continue;
            }
            let fd = if k == NO_MOVE || k == 0 {
                f
            } else {
                move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            if fd != NO_CELL {
                claimed |= bit(fd);
                if fd == f {
                    claimed_stay |= bit(fd);
                }
            }
        }
        let mut base_atk = [(0u8, Unit::ZOMBIE, 0u128, false, false); NUM_CELLS];
        let mut n_atk = 0usize;
        let mut c_unit = None;
        for f in cells(side_bb(base, 0)) {
            let (_, u) = base.piece_at(f).expect("own unit");
            if !base.can_attack_piece(f, u) {
                continue;
            }
            let st = base.effective_stats_at(f);
            if f == c {
                c_unit = Some((u, st.lumbering));
                continue;
            }
            let is_dec = has(decided_bb, f);
            let k = spec.moves[f as usize];
            let is_exilable = allow_exile && !st.necromancer && (!is_dec || k == MOVE_EXILE);
            let (ends, is_undecided) = if is_dec && k != MOVE_EXILE {
                let fd = if k == NO_MOVE || k == 0 {
                    f
                } else {
                    move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
                };
                let e = if fd == NO_CELL || (st.lumbering && fd != f) {
                    0
                } else {
                    bit(fd)
                };
                (e, false)
            } else {
                let excl = if is_exilable { claimed_stay } else { claimed };
                let stay = if has(excl, f) { 0 } else { bit(f) };
                let e = if st.lumbering || !base.can_move_piece(f) {
                    stay
                } else {
                    let pass = base.passable_bb_for_stats(&st, staying_enemies);
                    let moves = reachable(bit(f), st.speed, pass)
                        & !bit(f)
                        & !excl
                        & !staying_enemies;
                    stay | moves
                };
                (e, !is_dec)
            };
            if ends != 0 {
                base_atk[n_atk] = (f, u, ends, is_undecided, is_exilable);
                n_atk += 1;
            }
        }
        Some(MoveRelaxedCtx {
            fated_enemies,
            base_atk,
            n_atk,
            c_unit,
        })
    }

    fn feasible(&self, base: &MinionsState, spec: &TurnSpec, c: u8, d: u8) -> bool {
        let t0 = Tick::now();
        let d_bit = bit(d);
        let d_is_stay = d == c;
        let r = RELAXED_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.atk.clear();
            let mut can_exile: u128 = 0;
            let mut c_inserted = false;
            for &(f, u, base_ends, is_undecided, is_exilable) in &self.base_atk[..self.n_atk] {
                if !c_inserted && f > c {
                    if let Some((cu, lumbering)) = self.c_unit {
                        if !(lumbering && d != c) {
                            sc.atk.push((c, cu, d_bit));
                        }
                    }
                    c_inserted = true;
                }
                let ends = if is_exilable {
                    if d_is_stay {
                        base_ends & !d_bit
                    } else {
                        base_ends
                    }
                } else if is_undecided {
                    base_ends & !d_bit
                } else {
                    base_ends
                };
                if ends != 0 {
                    let ai = sc.atk.len();
                    if is_exilable && ai < 128 {
                        can_exile |= 1u128 << ai;
                    }
                    sc.atk.push((f, u, ends));
                }
            }
            if !c_inserted {
                if let Some((cu, lumbering)) = self.c_unit {
                    if !(lumbering && d != c) {
                        sc.atk.push((c, cu, d_bit));
                    }
                }
            }
            sc.check(base, spec, self.fated_enemies, can_exile)
        });
        prof::add(5, t0);
        r
    }
}

/// A cheap necessary condition for the declared kills: reach on real end
/// hexes, the deficiency bound, and a positional search (budget-limited).
/// A necessary condition for `spec`'s declared kills and decided moves when
/// the enemies in `open` are still unfated (they may be killed to open paths
/// and hexes, so they are treated as removable).
#[cfg(test)]
fn relaxed_feasible(base: &MinionsState, spec: &TurnSpec, decided: &[u8], open: Bb) -> bool {
    relaxed_feasible_exile(base, spec, decided, open, true)
}

fn relaxed_feasible_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    open: Bb,
    allow_exile: bool,
) -> bool {
    let t0 = Tick::now();
    let r = relaxed_feasible_inner(base, spec, decided, open, allow_exile);
    prof::add(5, t0);
    r
}

fn relaxed_feasible_inner(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    open: Bb,
    allow_exile: bool,
) -> bool {
    if has_spell_combat_assist(base) || terrain_clear_masks(base) > 1 {
        return true;
    }
    let fated_enemies = side_bb(base, 1) & !byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY);
    if fated_enemies == 0 {
        return true;
    }
    RELAXED_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let can_exile = fill_attackers(base, spec, decided, 0, open, allow_exile, &mut sc.atk);
        sc.check(base, spec, fated_enemies, can_exile)
    })
}

fn fill_attackers(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    block: Bb,
    open: Bb,
    allow_exile: bool,
    out: &mut Vec<(u8, Unit, Bb)>,
) -> u128 {
    out.clear();
    let staying_enemies: Bb =
        side_bb(base, 1) & byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY) & !open;
    let mut claimed: Bb = 0;
    let mut claimed_stay: Bb = 0;
    let mut decided_bb: Bb = 0;
    for &f in decided {
        decided_bb |= bit(f);
        let k = spec.moves[f as usize];
        if k == MOVE_EXILE {
            continue;
        }
        let fd = if k == NO_MOVE || k == 0 {
            f
        } else {
            move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        if fd != NO_CELL {
            claimed |= bit(fd);
            if fd == f {
                claimed_stay |= bit(fd);
            }
        }
    }
    let mut can_exile: u128 = 0;
    for c in cells(side_bb(base, 0)) {
        let (_, u) = base.piece_at(c).expect("own unit");
        if !base.can_attack_piece(c, u) {
            continue;
        }
        let st = base.effective_stats_at(c);
        let is_dec = has(decided_bb, c);
        let k = spec.moves[c as usize];
        let is_exilable = allow_exile && !st.necromancer && (!is_dec || k == MOVE_EXILE);
        let ends: Bb = if is_dec && k != MOVE_EXILE {
            let d = if k == NO_MOVE || k == 0 {
                c
            } else {
                move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            if d == NO_CELL || (st.lumbering && d != c) {
                0
            } else {
                bit(d)
            }
        } else {
            let excl = if is_exilable { claimed_stay } else { claimed };
            let stay = if has(excl, c) { 0 } else { bit(c) };
            if st.lumbering || !base.can_move_piece(c) {
                stay
            } else {
                let pass = base.passable_bb_for_stats(&st, staying_enemies);
                let moves = reachable(bit(c), st.speed, pass)
                    & !bit(c)
                    & !excl
                    & !staying_enemies
                    & !block;
                stay | moves
            }
        };
        if ends != 0 {
            let ai = out.len();
            if is_exilable && ai < 128 {
                can_exile |= 1u128 << ai;
            }
            out.push((c, u, ends));
        }
    }
    can_exile
}

/// Build a complete fates+moves declaration that realizes `spec`'s declared
/// kills and decided moves: attackers placed by the positional search, units
/// forced off claimed origins relocated, everyone else staying. `None` if no
/// attempt realizes within the budget.
fn build_witness_exile(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    allow_exile: bool,
) -> Option<TurnSpec> {
    let t0 = Tick::now();
    let r = build_witness_inner(base, spec, decided, allow_exile);
    prof::add(4, t0);
    r
}

fn build_witness_inner(
    base: &MinionsState,
    spec: &TurnSpec,
    decided: &[u8],
    allow_exile: bool,
) -> Option<TurnSpec> {
    let friends: Vec<u8> = (0..NUM_CELLS as u8)
        .filter(|&c| base.piece_at(c).is_some_and(|(sd, _)| sd == 0))
        .collect();
    let undecided: Vec<u8> = friends
        .iter()
        .copied()
        .filter(|f| !decided.contains(f))
        .collect();
    let mut claimed: Bb = 0;
    for &f in decided {
        let k = spec.moves[f as usize];
        if k == MOVE_EXILE {
            continue;
        }
        let d = if k == NO_MOVE || k == 0 {
            f
        } else {
            move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        if d != NO_CELL {
            claimed |= bit(d);
        }
    }
    let und_origins: Bb = undecided.iter().fold(0, |b, &u| b | bit(u));
    let mut staying_enemies: Bb = 0;
    for e in 0..NUM_CELLS as u8 {
        if base.piece_at(e).is_some_and(|(sd, _)| sd != 0)
            && spec.targets[e as usize] == TARGET_STAY
        {
            staying_enemies |= bit(e);
        }
    }
    // Undecided attackers may not step onto another undecided unit's origin
    // (it stays by default) -- conservative, but keeps witnesses simple.
    let mut atk = Vec::with_capacity(decided.len() + 4);
    let can_exile = fill_attackers(base, spec, decided, und_origins, 0, allow_exile, &mut atk);
    let targets = kill_targets(base, spec, &atk)?;
    let mut found = None;
    let mut attempts = 0u32;
    let mut try_positions = |chosen: &[(usize, u8)]| -> bool {
        attempts += 1;
        let mut w = *spec;
        let mut taken = claimed;
        let mut moved: Bb = 0;
        for &(ai, h) in chosen {
            let (a, u, _) = atk[ai];
            if decided.contains(&a) {
                continue;
            }
            if has(taken, h) {
                if !allow_exile || base.stats_for(0, u).necromancer {
                    return false;
                }
                w.moves[a as usize] = MOVE_EXILE;
                moved |= bit(a);
                continue;
            }
            let Some(k) = offset_index(a, h) else {
                return false;
            };
            w.moves[a as usize] = k;
            taken |= bit(h);
            moved |= bit(a);
        }
        // Everyone undecided and unplaced stays -- unless its origin is claimed.
        for &u in &undecided {
            if has(moved, u) {
                continue;
            }
            if !has(claimed, u) {
                w.moves[u as usize] = 0;
                continue;
            }
            let _ = base.piece_at(u).expect("friend");
            let st = base.effective_stats_at(u);
            if base.can_move_piece(u) {
                let pass = base.passable_bb_for_stats(&st, staying_enemies);
                let free = reachable(bit(u), st.speed, pass)
                    & !bit(u)
                    & !taken
                    & !staying_enemies
                    & !(und_origins & !moved);
                if let Some(h) = cells(free).next() {
                    if let Some(k) = offset_index(u, h) {
                        w.moves[u as usize] = k;
                        taken |= bit(h);
                        moved |= bit(u);
                        continue;
                    }
                }
            }
            if allow_exile && !st.necromancer {
                w.moves[u as usize] = MOVE_EXILE;
                moved |= bit(u);
                continue;
            }
            return false;
        }
        if attack_part_fast(base, &w).is_some() {
            found = Some(w);
            true
        } else {
            attempts >= WITNESS_ATTEMPTS
        }
    };
    let mut budget = POSITION_BUDGET;
    if targets.is_empty() {
        try_positions(&[]);
    } else {
        positions(base, &targets, &atk, can_exile, &mut budget, &mut try_positions);
    }
    found
}

/// Budget (search nodes) for [`positions`].
const POSITION_BUDGET: u32 = 4000;
/// Complete positional assignments a witness search realizes before giving up.
const WITNESS_ATTEMPTS: u32 = 24;

fn overlapping_multi_mask(
    base: &MinionsState,
    atk: &[(u8, Unit, Bb)],
    targets: &[Target],
) -> u128 {
    if targets.len() < 2 {
        return 0;
    }
    let mut mask: u128 = 0;
    for (i, &(c, _u, ends)) in atk.iter().enumerate() {
        if i >= 128 || ends == 0 {
            continue;
        }
        let st = base.effective_stats_at(c);
        let is_multi = match st.attack {
            Attack::Damage(_) => st.flurry,
            Attack::Unsummon(k) => k > 1,
        };
        if !is_multi {
            continue;
        }
        let mut once_h: Bb = 0;
        for t in targets {
            if !t.reach.iter().any(|&(ai, _)| ai == i) {
                continue;
            }
            let h_bb = ends & attack_ring(t.cell, st.range);
            if once_h & h_bb != 0 {
                mask |= 1u128 << i;
                break;
            }
            once_h |= h_bb;
        }
    }
    mask
}

fn init_multi_caps(base: &MinionsState, atk: &[(u8, Unit, Bb)]) -> [u8; NUM_CELLS] {
    let mut rem_cap = [1u8; NUM_CELLS];
    for (i, &(c, _u, _)) in atk.iter().take(NUM_CELLS).enumerate() {
        let st = base.effective_stats_at(c);
        rem_cap[i] = match st.attack {
            Attack::Damage(d) if st.flurry => d,
            Attack::Unsummon(k) if k > 1 => k,
            _ => 1,
        };
    }
    rem_cap
}

/// Enumerate assignments of attackers to hexes covering every target.
/// Zero-allocation existence check matching [`positions`] with `&mut |_| true`.
fn positions_exists(
    base: &MinionsState,
    targets: &[Target],
    atk: &[(u8, Unit, Bb)],
    can_exile: u128,
    budget: &mut u32,
) -> Option<bool> {
    let overlap_multi = overlapping_multi_mask(base, atk, targets);
    let mut rem_cap = init_multi_caps(base, atk);
    let mut locked_h = [NO_CELL; NUM_CELLS];
    let n = targets.len();
    let mut order = [0u8; NUM_CELLS];
    for (i, slot) in order.iter_mut().enumerate().take(n) {
        *slot = i as u8;
    }
    order[..n].sort_by_key(|&i| targets[i as usize].reach.len());
    positions_exists_dfs(
        base,
        targets,
        &order[..n],
        0,
        0,
        0,
        atk,
        can_exile,
        overlap_multi,
        0,
        0,
        &mut rem_cap,
        &mut locked_h,
        budget,
    )
}

#[allow(clippy::too_many_arguments)]
fn positions_exists_dfs(
    base: &MinionsState,
    targets: &[Target],
    order: &[u8],
    ti: usize,
    owed: u32,
    min_ai: usize,
    atk: &[(u8, Unit, Bb)],
    can_exile: u128,
    overlap_multi: u128,
    used: u128,
    hexes: Bb,
    rem_cap: &mut [u8; NUM_CELLS],
    locked_h: &mut [u8; NUM_CELLS],
    budget: &mut u32,
) -> Option<bool> {
    if ti == order.len() {
        return Some(true);
    }
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let t = &targets[order[ti] as usize];
    let owed = if owed == 0 { t.need } else { owed };
    let mut unknown = false;
    for (r_idx, &(ai, dmg)) in t.reach.iter().enumerate() {
        if ai < min_ai || ai >= NUM_CELLS || ai >= 128 || used & (1u128 << ai) != 0 {
            continue;
        }
        let is_ov = overlap_multi & (1u128 << ai) != 0;
        if is_ov && rem_cap[ai] == 0 {
            continue;
        }
        let ring = attack_ring(t.cell, base.effective_stats_at(atk[ai].0).range);
        let is_ex = can_exile & (1u128 << ai) != 0;
        if !is_ov {
            let (nti, nowed, nmin) = if dmg >= owed {
                (ti + 1, 0, 0)
            } else {
                (ti, owed - dmg, ai + 1)
            };
            if is_ex {
                if atk[ai].2 & ring != 0 {
                    match positions_exists_dfs(
                        base,
                        targets,
                        order,
                        nti,
                        nowed,
                        nmin,
                        atk,
                        can_exile,
                        overlap_multi,
                        used | (1u128 << ai),
                        hexes,
                        rem_cap,
                        locked_h,
                        budget,
                    ) {
                        Some(true) => return Some(true),
                        None => unknown = true,
                        Some(false) => {}
                    }
                    if *budget == 0 {
                        return None;
                    }
                }
            } else {
                let free = atk[ai].2 & ring & !hexes;
                for h in cells(free) {
                    match positions_exists_dfs(
                        base,
                        targets,
                        order,
                        nti,
                        nowed,
                        nmin,
                        atk,
                        can_exile,
                        overlap_multi,
                        used | (1u128 << ai),
                        hexes | bit(h),
                        rem_cap,
                        locked_h,
                        budget,
                    ) {
                        Some(true) => return Some(true),
                        None => unknown = true,
                        Some(false) => {}
                    }
                    if *budget == 0 {
                        return None;
                    }
                }
            }
        } else {
            let (free, newly_locked) = if locked_h[ai] != NO_CELL {
                let lh = locked_h[ai];
                if !has(ring, lh) {
                    continue;
                }
                (bit(lh), false)
            } else if is_ex {
                (atk[ai].2 & ring, true)
            } else {
                (atk[ai].2 & ring & !hexes, true)
            };
            if free == 0 {
                continue;
            }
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
            for h in cells(free) {
                let next_hexes = if !newly_locked || is_ex {
                    hexes
                } else {
                    hexes | bit(h)
                };
                if newly_locked {
                    locked_h[ai] = h;
                }
                let mut early: Option<Option<bool>> = None;
                for spend in (min_spend..=max_spend).rev() {
                    let (nti, nowed, nmin) = if u32::from(spend) >= owed {
                        (ti + 1, 0, 0)
                    } else {
                        (ti, owed - u32::from(spend), ai + 1)
                    };
                    rem_cap[ai] = cap - spend;
                    let next_used = if rem_cap[ai] == 0 {
                        used | (1u128 << ai)
                    } else {
                        used
                    };
                    let r = positions_exists_dfs(
                        base,
                        targets,
                        order,
                        nti,
                        nowed,
                        nmin,
                        atk,
                        can_exile,
                        overlap_multi,
                        next_used,
                        next_hexes,
                        rem_cap,
                        locked_h,
                        budget,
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
                    if *budget == 0 {
                        early = Some(None);
                        break;
                    }
                }
                if newly_locked {
                    locked_h[ai] = NO_CELL;
                }
                if let Some(res) = early {
                    return res;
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

/// Enumerate disjoint-attacker placements covering `targets` (non-exilable on distinct hexes;
/// exilable attackers may share hexes), calling `found` on each; stops when it returns true.
fn positions(
    base: &MinionsState,
    targets: &[Target],
    atk: &[(u8, Unit, Bb)],
    can_exile: u128,
    budget: &mut u32,
    found: &mut dyn FnMut(&[(usize, u8)]) -> bool,
) -> Option<bool> {
    let overlap_multi = overlapping_multi_mask(base, atk, targets);
    let mut rem_cap = init_multi_caps(base, atk);
    let mut locked_h = [NO_CELL; NUM_CELLS];
    let n = targets.len();
    let mut order = [0u8; NUM_CELLS];
    for (i, slot) in order.iter_mut().enumerate().take(n) {
        *slot = i as u8;
    }
    order[..n].sort_by_key(|&i| targets[i as usize].reach.len());
    let mut chosen = Vec::new();
    positions_dfs(
        base,
        targets,
        &order[..n],
        0,
        0,
        0,
        atk,
        can_exile,
        overlap_multi,
        0,
        0,
        &mut rem_cap,
        &mut locked_h,
        &mut chosen,
        budget,
        found,
    )
}

#[allow(clippy::too_many_arguments)]
fn positions_dfs(
    base: &MinionsState,
    targets: &[Target],
    order: &[u8],
    ti: usize,
    owed: u32,
    min_ai: usize,
    atk: &[(u8, Unit, Bb)],
    can_exile: u128,
    overlap_multi: u128,
    used: u128,
    hexes: Bb,
    rem_cap: &mut [u8; NUM_CELLS],
    locked_h: &mut [u8; NUM_CELLS],
    chosen: &mut Vec<(usize, u8)>,
    budget: &mut u32,
    found: &mut dyn FnMut(&[(usize, u8)]) -> bool,
) -> Option<bool> {
    if ti == order.len() {
        return if found(chosen) {
            Some(true)
        } else {
            Some(false)
        };
    }
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let t = &targets[order[ti] as usize];
    let owed = if owed == 0 { t.need } else { owed };
    let mut unknown = false;
    for (r_idx, &(ai, dmg)) in t.reach.iter().enumerate() {
        if ai < min_ai || ai >= NUM_CELLS || ai >= 128 || used & (1u128 << ai) != 0 {
            continue;
        }
        let is_ov = overlap_multi & (1u128 << ai) != 0;
        if is_ov && rem_cap[ai] == 0 {
            continue;
        }
        let ring = attack_ring(t.cell, base.effective_stats_at(atk[ai].0).range);
        let is_ex = can_exile & (1u128 << ai) != 0;
        let (free, newly_locked) = if is_ov && locked_h[ai] != NO_CELL {
            let lh = locked_h[ai];
            if !has(ring, lh) {
                continue;
            }
            (bit(lh), false)
        } else if is_ex {
            (atk[ai].2 & ring, true)
        } else {
            (atk[ai].2 & ring & !hexes, true)
        };
        if free == 0 {
            continue;
        }
        if !is_ov {
            let (nti, nowed, nmin) = if dmg >= owed {
                (ti + 1, 0, 0)
            } else {
                (ti, owed - dmg, ai + 1)
            };
            for h in cells(free) {
                let next_hexes = if is_ex { hexes } else { hexes | bit(h) };
                chosen.push((ai, h));
                let r = positions_dfs(
                    base,
                    targets,
                    order,
                    nti,
                    nowed,
                    nmin,
                    atk,
                    can_exile,
                    overlap_multi,
                    used | (1u128 << ai),
                    next_hexes,
                    rem_cap,
                    locked_h,
                    chosen,
                    budget,
                    found,
                );
                chosen.pop();
                match r {
                    Some(true) => return Some(true),
                    None => unknown = true,
                    Some(false) => {}
                }
                if *budget == 0 {
                    return None;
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
            for h in cells(free) {
                let next_hexes = if !newly_locked || is_ex {
                    hexes
                } else {
                    hexes | bit(h)
                };
                if newly_locked {
                    locked_h[ai] = h;
                    chosen.push((ai, h));
                }
                let mut early: Option<Option<bool>> = None;
                for spend in (min_spend..=max_spend).rev() {
                    let (nti, nowed, nmin) = if u32::from(spend) >= owed {
                        (ti + 1, 0, 0)
                    } else {
                        (ti, owed - u32::from(spend), ai + 1)
                    };
                    rem_cap[ai] = cap - spend;
                    let next_used = if rem_cap[ai] == 0 {
                        used | (1u128 << ai)
                    } else {
                        used
                    };
                    let r = positions_dfs(
                        base,
                        targets,
                        order,
                        nti,
                        nowed,
                        nmin,
                        atk,
                        can_exile,
                        overlap_multi,
                        next_used,
                        next_hexes,
                        rem_cap,
                        locked_h,
                        chosen,
                        budget,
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
                    if *budget == 0 {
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
    if unknown {
        None
    } else {
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    /// Option-building speed and a checksum of every option list: expands up
    /// to `STEPS_BENCH_NODES` (300) step nodes from each of
    /// `STEPS_BENCH_POSITIONS` (60) random openings, one thread, lazy
    /// witnesses as in self-play. A refactor of the realizers must keep the
    /// checksum. `cargo test --release -p minions-engine --lib expand_bench
    /// -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn expand_bench() {
        use rand::{Rng, SeedableRng};
        let env = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (positions, per) = (
            env("STEPS_BENCH_POSITIONS", 60),
            env("STEPS_BENCH_NODES", 300),
        );
        super::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let starts: Vec<_> = (0..positions)
            .map(|_| crate::selfplay::random_opening(22, 1.0884, &mut rng).0)
            .filter(|s| !crate::game::Minions::outcome(s).is_terminal())
            .collect();
        let t = std::time::Instant::now();
        let (mut sum, mut nodes, mut opts_total) = (0xcbf29ce484222325u64, 0usize, 0usize);
        for (i, real) in starts.iter().enumerate() {
            let mut stack = vec![super::StepState::begin(real, i as u64)];
            let mut n = 0;
            while let Some(mut s) = stack.pop() {
                if n >= per {
                    break;
                }
                n += 1;
                let opts = s.collapse_forced();
                opts_total += opts.len();
                for &v in &opts {
                    sum = (sum ^ u64::from(v)).wrapping_mul(0x100000001b3);
                }
                sum = (sum ^ opts.len() as u64).wrapping_mul(0x100000001b3);
                // Depth first through a few children, so turns get finished.
                let mut kids: Vec<_> = opts
                    .iter()
                    .map(|&v| s.child(v))
                    .filter(|c| !c.is_terminal())
                    .collect();
                while kids.len() > 3 {
                    kids.swap_remove(rng.gen_range(0..kids.len()));
                }
                stack.extend(kids);
            }
            nodes += n;
        }
        println!(
            "expand_bench: {} positions, {nodes} nodes, {opts_total} options, checksum {sum:016x}, {:.2}s",
            starts.len(),
            t.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn query_codec_round_trips() {
        let base = crate::game::MinionsState::with_bid(3);
        let mut spec = TurnSpec::empty();
        spec.moves[7] = 4;
        spec.targets[40] = TARGET_KILL;
        let r = super::encode_query(
            &base,
            &spec,
            1 << 7,
            (1u128 << 40) | (1 << 100),
            2,
            999,
            12345,
        );
        assert_eq!(r.len(), super::QUERY_BYTES);
        let (b, sp, d, f, o, n, ns) = super::decode_query(&r);
        assert_eq!(b, base);
        assert_eq!(sp, spec);
        assert_eq!(
            (d, f, o, n, ns),
            (1 << 7, (1u128 << 40) | (1 << 100), 2, 999, 12345)
        );
    }

    use super::*;
    use crate::legal::set_legal_test_override;
    use crate::selfplay::random_opening;
    use rand::Rng;

    /// Walk random step paths through whole games. Every completed path must
    /// be a legal turn that hands over the move, and dead ends (a step with no
    /// option) must be rare; the search prunes them. Restarts the turn on one.
    /// How many options the witness system drops that the exact search can
    /// realize (run with --ignored --nocapture; a measurement, not a check).
    #[test]
    #[ignore]
    fn witness_drop_rate() {
        use rand::Rng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let (mut steps, mut offered, mut rejected, mut dropped, mut unknown, mut false_offer) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let mut dropped_stage = [0usize; 2];
        let t0 = std::time::Instant::now();
        let mut exact_ns = 0u128;
        let games: u64 = std::env::var("DROP_GAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        for g in 0..games {
            let (real, _) = crate::selfplay::random_opening(16, 1.0884, &mut rng);
            let mut s = StepState::begin(&real, g);
            let mut turns = 0;
            while !s.is_terminal() && turns < 30 {
                let opts = s.children();
                assert!(!opts.is_empty());
                if matches!(s.stage, Stage::Fates | Stage::Moves) {
                    steps += 1;
                    let (cands, fated, decided): (Vec<u8>, Bb, Bb) = match s.stage {
                        Stage::Fates => {
                            let e = s.enemies[s.idx];
                            let fated = s.enemies[..=s.idx].iter().fold(0, |b, &x| b | bit(x));
                            let _ = e;
                            (vec![TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON], fated, 0)
                        }
                        _ => {
                            let c = s.friends[s.idx];
                            let fated = s.enemies.iter().fold(0, |b, &x| b | bit(x));
                            let decided = s.friends[..=s.idx].iter().fold(0, |b, &x| b | bit(x));
                            let ks = (0..N_OFFSETS as u8)
                                .filter(|&k| MOVE_DEST[c as usize][k as usize] != NO_CELL)
                                .collect();
                            (ks, fated, decided)
                        }
                    };
                    for v in cands {
                        let mut spec = s.spec;
                        match s.stage {
                            Stage::Fates => {
                                let e = s.enemies[s.idx];
                                if v == TARGET_UNSUMMON
                                    && s.base
                                        .piece_at(e)
                                        .is_some()
                                    && s.base.effective_stats_at(e).persistent
                                {
                                    continue;
                                }
                                spec.targets[e as usize] = v;
                            }
                            _ => spec.moves[s.friends[s.idx] as usize] = v,
                        }
                        let te = std::time::Instant::now();
                        let r = exact_realize(&s.base, &spec, decided, fated, exact_budget());
                        exact_ns += te.elapsed().as_nanos();
                        let is_offered = opts.contains(&v);
                        match r {
                            Exact::Found(..) => {
                                if is_offered {
                                    offered += 1;
                                } else {
                                    dropped += 1;
                                    dropped_stage[usize::from(s.stage == Stage::Moves)] += 1;
                                    if s.stage == Stage::Moves && dropped <= 8 {
                                        let c = s.friends[s.idx];
                                        let d = MOVE_DEST[c as usize][v as usize];
                                        let mut stay_e: Bb = 0;
                                        for e in bitboard::cells(side_bb(&s.base, 1)) {
                                            if s.spec.targets[e as usize] == TARGET_STAY {
                                                stay_e |= bit(e);
                                            }
                                        }
                                        let stayers = s.friends[..s.idx]
                                            .iter()
                                            .filter(|&&f| s.spec.moves[f as usize] == 0)
                                            .fold(0, |b, &f| b | bit(f));
                                        let mut sp2 = s.spec;
                                        sp2.moves[c as usize] = v;
                                        let dec: Vec<u8> = s.friends[..=s.idx].to_vec();
                                        eprintln!(
                                            "gates: movers_completable {} relaxed_feasible {}",
                                            s.movers_completable(&sp2, s.claimed | bit(d), c, v),
                                            relaxed_feasible(&s.base, &sp2, &dec, 0)
                                        );
                                        eprintln!(
                                            "DROP move c {c} k {v} d {d}: claimed {} stay_enemy {} stayer {} can_move {} last {} witness_k {}",
                                            has(s.claimed, d), has(stay_e, d), has(stayers, d),
                                            s.base.can_move_piece(c),
                                            s.idx + 1 == s.friends.len(), s.witness.moves[c as usize],
                                        );
                                    }
                                }
                            }
                            Exact::Impossible => {
                                if is_offered {
                                    false_offer += 1;
                                    if false_offer <= 6 {
                                        let (o, ws) = match s.stage {
                                            Stage::Fates => s.fate_options(&s.witness, None),
                                            _ => s.move_options(&s.witness, None),
                                        };
                                        let w = ws[o.iter().position(|&x| x == v).unwrap()];
                                        let mut sp = w;
                                        sp.spawns = [0; NUM_CELLS];
                                        let r = crate::turn::realize_attack(&s.base, &sp);
                                        let full = exact_realize(
                                            &s.base,
                                            &w,
                                            side_bb(&s.base, 0),
                                            side_bb(&s.base, 1),
                                            1_000_000,
                                        );
                                        let mut diffs = Vec::new();
                                        for c in 0..NUM_CELLS {
                                            if w.targets[c] != r.spec.targets[c] {
                                                diffs.push(format!(
                                                    "target {c}: decl {} got {}",
                                                    w.targets[c], r.spec.targets[c]
                                                ));
                                            }
                                            if s.base
                                                .piece_at(c as u8)
                                                .is_some_and(|(sd, _)| sd == 0)
                                                && w.moves[c] != r.spec.moves[c]
                                                && !(w.moves[c] == NO_MOVE && r.spec.moves[c] == 0)
                                            {
                                                diffs.push(format!(
                                                    "move {c}: decl {} got {}",
                                                    w.moves[c], r.spec.moves[c]
                                                ));
                                            }
                                        }
                                        eprintln!(
                                            "FALSE OFFER stage {:?} v {v}: witness vs fast realize: fid {:?} winner {} diffs {:?}; exact on full witness: {}; fates {:?}",
                                            s.stage, r.fidelity, r.next.winner, diffs,
                                            match full { Exact::Found(..) => "found", Exact::Impossible => "impossible", Exact::Unknown => "unknown" },
                                            s.enemies[..s.idx.min(s.enemies.len())].iter().map(|&e| (e, s.spec.targets[e as usize])).collect::<Vec<_>>(),
                                        );
                                    }
                                } else {
                                    rejected += 1;
                                }
                            }
                            Exact::Unknown => unknown += 1,
                        }
                    }
                }
                let before = (s.flipped, s.base.turn);
                s = s.child(opts[rng.gen_range(0..opts.len())]);
                if (s.flipped, s.base.turn) != before {
                    turns += 1;
                }
            }
            eprintln!(
                "game {g}: {steps} steps, dropped {dropped}, offered {offered}, false offers {false_offer}, unknown {unknown}, exact {:.1}s",
                exact_ns as f64 * 1e-9
            );
        }
        eprintln!(
            "{steps} fate/move steps: offered+feasible {offered}, rejected+infeasible {rejected}, \
             DROPPED (feasible, not offered) {dropped} [fates {}, moves {}], offered but exact says \
             impossible {false_offer}, exact budget-out {unknown}; exact search {:.1}s of {:.1}s",
            dropped_stage[0],
            dropped_stage[1],
            exact_ns as f64 * 1e-9,
            t0.elapsed().as_secs_f64()
        );
        let g = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "exact nodes: found {} impossible {} out-of-budget {}; memo hits {}",
            g(&EXACT_OUTCOME[0][1]),
            g(&EXACT_OUTCOME[1][1]),
            g(&EXACT_OUTCOME[2][1]),
            g(&EXACT_OUTCOME[3][1])
        );
    }

    /// The cheap check on partial declarations against the exact search (see the body). Ignored (needs a corpus).
    #[test]
    #[ignore]
    fn relaxed_on_corpus() {
        // The cheap necessary condition (`relaxed_feasible`: reach, Hall bound, positional search) on the corpus's
        // PARTIAL declarations, against the exact search: does it ever reject a realizable one (unsound), and
        // which impossible ones does it let through? RELAXED_CORPUS=q.bin, RELAXED_BUDGET (exact, default 200k).
        let Ok(path) = std::env::var("RELAXED_CORPUS") else {
            return;
        };
        let budget: u32 = std::env::var("RELAXED_BUDGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(200_000);
        let bytes = std::fs::read(path).unwrap();
        let mut seen = std::collections::HashSet::new();
        // [relaxed pass, relaxed reject] x [exact found, impossible, unknown]
        let mut m = [[0u64; 3]; 2];
        let mut unsound_necro = 0u64;
        // impossible-but-passed, by (open enemies > 0, undecided friends > 0)
        let mut leak = [[0u64; 2]; 2];
        let mut imp_by = [[0u64; 2]; 2];
        let (mut t_rel, mut t_ex) = (0f64, 0f64);
        let mut t_rdp = 0f64;
        // relaxed_dp: [Some(true), Some(false), None] x [exact found, impossible, unknown]
        let mut rd = [[0u64; 3]; 3];
        let mut rd_shown = 0;
        let mut leak_shown = 0;
        let mut shown = 0;
        for r in bytes.chunks_exact(QUERY_BYTES) {
            let q = decode_query(r);
            let (base, spec, decided, fated) = (&q.0, &q.1, q.2, q.3);
            if decided == side_bb(base, 0) && fated == side_bb(base, 1) {
                continue;
            }
            if !seen.insert((exact_key(base, spec), decided, fated)) {
                continue;
            }
            let dl: Vec<u8> = bitboard::cells(decided).collect();
            let open = side_bb(base, 1) & !fated;
            let t0 = std::time::Instant::now();
            let rel = relaxed_feasible(base, spec, &dl, open);
            let t1 = std::time::Instant::now();
            let rdp = relaxed_dp(base, spec, decided, fated, 4096);
            t_rdp += t1.elapsed().as_secs_f64();
            let ex = exact_realize(base, spec, decided, fated, budget);
            let t2 = std::time::Instant::now();
            t_rel += (t1 - t0).as_secs_f64();
            t_ex += (t2 - t1).as_secs_f64();
            let col = match ex {
                Exact::Found(..) => 0,
                Exact::Impossible => 1,
                _ => 2,
            };
            m[usize::from(!rel)][col] += 1;
            rd[match rdp {
                Some(true) => 0,
                Some(false) => 1,
                None => 2,
            }][col] += 1;
            let n_und = (side_bb(base, 0) & !decided).count_ones();
            if rdp == Some(true) && col == 1 && open == 0 && n_und <= 2 && leak_shown < 4 {
                leak_shown += 1;
                let decl: Vec<(u8, u8)> = bitboard::cells(decided)
                    .map(|c| {
                        let k = spec.moves[c as usize];
                        (c, if k == NO_MOVE || k == 0 { c } else { move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8) })
                    })
                    .collect();
                let tgs: Vec<(u8, u8)> = bitboard::cells(fated)
                    .filter(|&e| spec.targets[e as usize] != TARGET_STAY)
                    .map(|e| (e, spec.targets[e as usize]))
                    .collect();
                println!(
                    "LEAK: undecided {:?} decided moves {decl:?} declared {tgs:?}\n{}",
                    bitboard::cells(side_bb(base, 0) & !decided).collect::<Vec<_>>(),
                    base.render()
                );
            }
            if rdp == Some(false) && col == 0 && rd_shown < 4 {
                rd_shown += 1;
                let path = match &ex {
                    Exact::Found(_, p) => format!("{p:?}"),
                    _ => String::new(),
                };
                let decl: Vec<(u8, u8)> = bitboard::cells(decided)
                    .map(|c| {
                        let k = spec.moves[c as usize];
                        (c, if k == NO_MOVE || k == 0 { c } else { move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8) })
                    })
                    .collect();
                let tgs: Vec<(u8, u8)> =
                    bitboard::cells(fated).map(|e| (e, spec.targets[e as usize])).collect();
                println!(
                    "RELAXED DP UNSOUND: decided moves {decl:?} fated {tgs:?} (stay={TARGET_STAY} kill={TARGET_KILL})\n{}\nexact: {path}",
                    base.render()
                );
            }
            let has_open = usize::from(open != 0);
            let has_und = usize::from(decided != side_bb(base, 0));
            if col == 1 {
                imp_by[has_open][has_und] += 1;
                if rel {
                    leak[has_open][has_und] += 1;
                }
            }
            if !rel && col == 0 {
                if necro_declared(base, spec) {
                    unsound_necro += 1;
                } else if shown < 4 {
                    shown += 1;
                    println!(
                        "UNSOUND: decided {decided:x} fated {fated:x}\n{}\nspec moves {:?}\ntargets {:?}",
                        base.render(),
                        spec.moves,
                        spec.targets
                    );
                }
            }
        }
        let n: u64 = m.iter().flatten().sum();
        println!(
            "relaxed_feasible on {n} partial declarations: pass found {} impossible {} unknown {} | reject found {} \
             (necromancer declared {unsound_necro}) impossible {} unknown {}",
            m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]
        );
        println!(
            "impossible ones let through, by (open enemies, undecided friends): none/none {}/{} none/some {}/{} \
             some/none {}/{} some/some {}/{}; mean us relaxed {:.2} exact {:.2}",
            leak[0][0],
            imp_by[0][0],
            leak[0][1],
            imp_by[0][1],
            leak[1][0],
            imp_by[1][0],
            leak[1][1],
            imp_by[1][1],
            t_rel / n.max(1) as f64 * 1e6,
            t_ex / n.max(1) as f64 * 1e6
        );
        println!(
            "relaxed_dp: pass found {} impossible {} unknown {} | REFUTES found {} impossible {} unknown {} | out of \
             nodes found {} impossible {} unknown {}; mean us {:.2}",
            rd[0][0],
            rd[0][1],
            rd[0][2],
            rd[1][0],
            rd[1][1],
            rd[1][2],
            rd[2][0],
            rd[2][1],
            rd[2][2],
            t_rdp / n.max(1) as f64 * 1e6
        );
    }

    /// Greedy completeness on complete declarations (2026-11-04, user: prove the greedy realizer marks every legal
    /// complete turn legal). On a dumped corpus (`GREEDY_CORPUS`, xcorpus45 q.bin): every complete declaration
    /// (all friends decided, all enemies fated) is checked by the fast realizers and by the exact search at a large
    /// budget; counts where exact finds a witness the greedy misses and prints the first few. Ignored (needs a corpus).
    #[test]
    #[ignore]
    fn greedy_completeness_on_corpus() {
        let Ok(path) = std::env::var("GREEDY_CORPUS") else {
            return;
        };
        let budget: u32 = std::env::var("GREEDY_BUDGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(200_000);
        let show: usize = std::env::var("GREEDY_SHOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let bytes = std::fs::read(path).unwrap();
        let (
            mut n,
            mut fast_ok,
            mut exact_found,
            mut exact_imp,
            mut exact_unk,
            mut miss,
            mut fast_bad,
        ) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut seen = std::collections::HashSet::new();
        // dp vs exact: both found, both impossible, DP MISSES, DP claims a witness exact refutes, exact unknown (dp no/yes)
        let mut dp_agree = [0u64; 6];
        let mut dp_win_miss = 0u64;
        // ns: fast realizers, exact at budget 1000, dp; declarations without the necromancer declared, dp misses there
        let mut ns = [0u64; 3];
        let mut no_necro = [0u64; 2];
        // dp_decide: found & exact found, found & exact not, MISSES (exact found), both none, out of nodes
        let mut decide_agree = [0u64; 5];
        for r in bytes.chunks_exact(QUERY_BYTES) {
            let q = decode_query(r);
            let (base, spec, decided, fated) = (&q.0, &q.1, q.2, q.3);
            if decided != side_bb(base, 0) || fated != side_bb(base, 1) {
                continue;
            }
            let k = exact_key(base, spec);
            if !seen.insert(k) {
                continue;
            }
            n += 1;
            let t0 = std::time::Instant::now();
            let fast = attack_part_fast(base, spec);
            let t1 = std::time::Instant::now();
            let ex = exact_realize(base, spec, decided, fated, 1000);
            let t2 = std::time::Instant::now();
            let mut dlog = Vec::new();
            let dpr = dp_realize_log(base, spec, &mut dlog);
            let t3 = std::time::Instant::now();
            if let Some(end) = &dpr {
                // the logged actions are legal one by one and replay to the same position
                let mut st = base.clone();
                for mv in &dlog {
                    assert!(
                        Minions::is_legal(&st, mv),
                        "dp action {mv:?} illegal\n{}",
                        st.render()
                    );
                    st = Minions::apply(&st, mv);
                }
                assert_eq!(&st, end, "dp log does not replay");
            }
            ns[0] += (t1 - t0).as_nanos() as u64;
            ns[1] += (t2 - t1).as_nanos() as u64;
            ns[2] += (t3 - t2).as_nanos() as u64;
            let ex = if matches!(ex, Exact::Unknown) {
                exact_realize(base, spec, decided, fated, budget)
            } else {
                ex
            };
            {
                let mut wl = Vec::new();
                match (dp_decide_log(base, spec, &mut wl), &ex) {
                    (Some(Some(end)), _) => {
                        decide_agree[usize::from(!matches!(ex, Exact::Found(..)))] += 1;
                        let mut st = base.clone();
                        for mv in &wl {
                            assert!(
                                Minions::is_legal(&st, mv),
                                "dp_decide action {mv:?} illegal\n{}",
                                st.render()
                            );
                            st = Minions::apply(&st, mv);
                        }
                        assert_eq!(st, end, "dp_decide log does not replay");
                    }
                    (Some(None), Exact::Found(_, p)) => {
                        decide_agree[2] += 1;
                        if decide_agree[2] <= 4 {
                            let mut decl = String::new();
                            for c in bitboard::cells(decided) {
                                let k = spec.moves[c as usize];
                                let d = if k == NO_MOVE || k == 0 {
                                    c
                                } else {
                                    MOVE_DEST[c as usize][k as usize]
                                };
                                if d != c {
                                    decl += &format!(" {c}->{d}");
                                }
                            }
                            decl += " |";
                            for e in bitboard::cells(fated) {
                                let t = spec.targets[e as usize];
                                if t != TARGET_STAY {
                                    decl += &format!(
                                        " {e}:{}",
                                        if t == TARGET_KILL { "kill" } else { "unsummon" }
                                    );
                                }
                            }
                            println!("DECIDE MISS:{decl}\n{}\nexact: {p:?}\n", base.render());
                        }
                    }
                    (Some(None), _) => decide_agree[3] += 1,
                    (None, _) => decide_agree[4] += 1,
                }
            }
            let necro_declared = bitboard::cells(fated).any(|e| {
                spec.targets[e as usize] != TARGET_STAY
                    && base.piece_at(e).is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer)
            });
            if !necro_declared {
                no_necro[0] += 1;
                if matches!(ex, Exact::Found(..)) && dpr.is_none() {
                    no_necro[1] += 1;
                }
            }
            match (&ex, dpr.is_some()) {
                (Exact::Found(..), true) => dp_agree[0] += 1,
                (Exact::Impossible, false) => dp_agree[1] += 1,
                (Exact::Found(_, p), false) => {
                    dp_agree[2] += 1;
                    // a won game (the enemy necromancer removed): declared movers may attack from where they stand
                    let mut st = base.clone();
                    for mv in p {
                        st = Minions::apply(&st, mv);
                    }
                    if st.winner != 0 {
                        dp_win_miss += 1;
                    }
                    if dp_agree[2] as usize <= show {
                        let path = match &ex {
                            Exact::Found(_, p) => format!("{p:?}"),
                            _ => String::new(),
                        };
                        println!(
                            "DP MISS {}:\n{}\nexact witness: {path}\n",
                            dp_agree[2],
                            base.render()
                        );
                    }
                }
                (Exact::Impossible, true) => dp_agree[3] += 1,
                (Exact::Unknown, r) => dp_agree[4 + usize::from(r)] += 1,
            }
            match &ex {
                Exact::Found(..) => exact_found += 1,
                Exact::Impossible => exact_imp += 1,
                Exact::Unknown => exact_unk += 1,
            }
            if fast.is_some() {
                fast_ok += 1;
                if matches!(ex, Exact::Impossible) {
                    fast_bad += 1;
                }
            } else if matches!(ex, Exact::Found(..)) {
                miss += 1;
                if (miss as usize) <= show {
                    let mut decl = String::new();
                    for c in bitboard::cells(decided) {
                        let k = spec.moves[c as usize];
                        let d = if k == NO_MOVE || k == 0 {
                            c
                        } else {
                            MOVE_DEST[c as usize][k as usize]
                        };
                        decl += &format!(" {c}->{d}");
                    }
                    decl += " |";
                    for e in bitboard::cells(fated) {
                        let t = spec.targets[e as usize];
                        if t != TARGET_STAY {
                            decl += &format!(
                                " {e}:{}",
                                if t == TARGET_KILL { "kill" } else { "unsummon" }
                            );
                        }
                    }
                    let path = match &ex {
                        Exact::Found(_, p) => format!("{p:?}"),
                        _ => String::new(),
                    };
                    println!(
                        "MISS {miss}: moves/kills{decl}\n{}\nexact witness: {path}\n",
                        base.render()
                    );
                }
            }
        }
        println!(
            "complete declarations {n} (distinct): fast realizes {fast_ok}; exact found {exact_found} impossible \
             {exact_imp} unknown {exact_unk}; GREEDY MISSES (exact found, fast failed) {miss}; fast-but-impossible \
             {fast_bad}"
        );
        println!(
            "dp_realize vs exact: both found {}, both impossible {}, DP MISSES {}, DP-but-exact-impossible {}, exact \
             unknown (dp no {}, dp yes {}); dp nodes per call {:.1}; DP misses that win the game {dp_win_miss}; \
             without the necromancer declared: {} declarations, DP misses {}; mean us: fast {:.2} exact@1000 {:.2} dp {:.2}",
            dp_agree[0],
            dp_agree[1],
            dp_agree[2],
            dp_agree[3],
            dp_agree[4],
            dp_agree[5],
            DP_STATS[1].load(std::sync::atomic::Ordering::Relaxed) as f64
                / DP_STATS[0].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64,
            no_necro[0],
            no_necro[1],
            ns[0] as f64 / n.max(1) as f64 / 1e3,
            ns[1] as f64 / n.max(1) as f64 / 1e3,
            ns[2] as f64 / n.max(1) as f64 / 1e3
        );
        println!(
            "dp_decide vs exact: both found {}, found but exact not {}, MISSES {}, both none {}, won-game search out of \
             nodes {}; win searches {} with {:.1} nodes each",
            decide_agree[0],
            decide_agree[1],
            decide_agree[2],
            decide_agree[3],
            decide_agree[4],
            DP_STATS[2].load(std::sync::atomic::Ordering::Relaxed),
            DP_STATS[3].load(std::sync::atomic::Ordering::Relaxed) as f64
                / DP_STATS[2].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64
        );
    }

    /// `turn_actions` replays each turn the step tree plays: the atomic moves
    /// lead from the turn's real start to the real position the tree reached.
    #[test]
    fn turn_actions_replay_step_turns() {
        use rand::Rng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let (mut turns, mut games) = (0, 0);
        for g in 0..30u64 {
            let (mut real, _) = crate::selfplay::random_opening(8, 1.0884, &mut rng);
            let mut s = StepState::begin(&real, g);
            while !s.is_terminal() && turns < 2000 {
                let ch = s.children();
                assert!(!ch.is_empty(), "dead end");
                let before = s.flipped;
                let turn_no = s.base.turn;
                s = s.child(ch[rng.gen_range(0..ch.len())]);
                if s.flipped != before || s.is_terminal() || s.base.turn != turn_no {
                    let acts = turn_actions(&real, s.done()).unwrap();
                    let mut r = real.clone();
                    for a in &acts {
                        assert!(Minions::is_legal(&r, a), "illegal {a:?} in turn {turns}");
                        r = Minions::apply(&r, a);
                    }
                    assert_eq!(
                        Minions::encode_state(&r),
                        Minions::encode_state(&s.real_base()),
                        "turn {turns}: actions {acts:?}"
                    );
                    real = s.real_base();
                    turns += 1;
                }
            }
            games += 1;
        }
        eprintln!("{turns} turns over {games} games replayed");
        assert!(turns > 200);
    }

    #[test]
    fn random_step_paths_are_legal_turns() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let (mut turns, mut options, mut steps, mut dead, mut stuck) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut dead_at = [0usize; 3];
        let mut cls = [0usize; 4];
        let mut reasons = [0usize; 6];
        for g in 0..40u64 {
            let bid = rng.gen_range(crate::game::BID_MIN..=crate::game::BID_MAX);
            let mut real = MinionsState::with_bid(bid);
            for _ in 0..40 {
                if Minions::outcome(&real).is_terminal() {
                    break;
                }
                let start = StepState::begin(&real, g);
                let mut done = None;
                for _try in 0..50 {
                    let mut s = start.clone();
                    let ok = loop {
                        if s.is_terminal()
                            || s.flipped != start.flipped
                            || s.base.turn != start.base.turn
                        {
                            break true;
                        }
                        let ch = s.children();
                        if ch.is_empty() {
                            if s.stage == Stage::Moves {
                                let rr = s.reject_reasons();
                                if std::env::var("DUMP_DEAD").is_ok()
                                    && s.friends.len() <= 7
                                    && s.idx + 3 <= s.friends.len()
                                {
                                    eprintln!(
                                        "=== DEAD idx {}/{} next unit at {} {:?}",
                                        s.idx,
                                        s.friends.len(),
                                        s.friends[s.idx],
                                        s.base.piece_at(s.friends[s.idx])
                                    );
                                    for cc in 0..NUM_CELLS as u8 {
                                        if let Some(pc) = s.base.piece_at(cc) {
                                            let k = s.spec.moves[cc as usize];
                                            let d = if k == NO_MOVE {
                                                255
                                            } else {
                                                move_dest_opt(cc as usize, k).map_or(NO_CELL, |x| x as u8)
                                            };
                                            let ord = s.friends.iter().position(|&f| f == cc);
                                            eprintln!("  cell {cc:2} (r{} c{}) {:?} order {:?} move->{d} target {}", cc / 7, cc % 7, pc, ord, s.spec.targets[cc as usize]);
                                        }
                                    }
                                    eprintln!(
                                        "  claimed {:?} reasons {:?}",
                                        bitboard::cells(s.claimed).collect::<Vec<_>>(),
                                        rr
                                    );
                                }
                                for (a, b) in reasons.iter_mut().zip(rr) {
                                    *a += b;
                                }
                                let last = s.idx + 1 == s.friends.len();
                                let kills = s.spec.targets.iter().any(|&t| t != TARGET_STAY);
                                cls[usize::from(last) * 2 + usize::from(kills)] += 1;
                            }
                            dead += 1;
                            dead_at[s.stage as usize] += 1;
                            break false;
                        }
                        options += ch.len();
                        steps += 1;
                        s.apply(ch[rng.gen_range(0..ch.len())]);
                    };
                    if ok {
                        done = Some(s);
                        break;
                    }
                }
                let Some(s) = done else {
                    stuck += 1;
                    break;
                };
                let next_real = s.real_base();
                assert!(
                    Minions::outcome(&next_real).is_terminal() || next_real.side != real.side,
                    "a turn must hand over the move"
                );
                real = next_real;
                turns += 1;
            }
        }
        eprintln!(
            "{turns} turns, {steps} choice steps, {:.1} options/step, {dead} dead ends (fates/moves/spawns {dead_at:?}), {stuck} turns never finished; [notlast/nokill, notlast/kill, last/nokill, last/kill] {cls:?}; option rejections [blocked, flow, relaxed, lookahead, last-realize, ok] {reasons:?}",
            options as f64 / steps as f64
        );
        assert!(turns > 200, "played {turns} turns");
        // Every option carries a realizable witness, so dead ends should be
        // (nearly) impossible; the search prunes any that slip through.
        assert!(
            dead * 50 < turns,
            "dead ends too common: {dead} in {turns} turns"
        );
    }

    /// The view's sparse features stay in range and within MAX_ACTIVE.
    #[test]
    fn features_are_in_range() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let mut real = MinionsState::with_bid(0);
        let mut act = Vec::new();
        let mut sc = [0f32; N_SCALARS];
        for _ in 0..30 {
            if Minions::outcome(&real).is_terminal() {
                break;
            }
            let mut s = StepState::begin(&real, 1);
            let f0 = s.flipped;
            while !s.is_terminal() && s.flipped == f0 {
                s.view().features(&mut act, &mut sc);
                assert!(act.len() <= MAX_ACTIVE);
                assert!(act.iter().all(|&i| (i as usize) < SPARSE_DIM));
                let ch = s.children();
                if ch.is_empty() {
                    break;
                }
                s.apply(ch[rng.gen_range(0..ch.len())]);
            }
            if s.flipped == f0 && !s.is_terminal() {
                break; // dead end; enough coverage
            }
            real = s.real_base();
        }
    }

    /// `MoveRelaxedCtx::feasible` and `positions_exists` must match standalone
    /// `relaxed_feasible` and `positions` on every candidate move offset.
    #[test]
    fn move_relaxed_ctx_and_positions_exists_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let mut checked = 0usize;
        for turns in [10u32, 14, 18, 22] {
            for pos_i in 0..4u64 {
                let pos = random_opening(turns, 1.0884, &mut rng).0;
                if Minions::outcome(&pos).is_terminal() {
                    continue;
                }
                let mut s = StepState::begin(&pos, 100 + pos_i);
                while s.stage == Stage::Fates && !s.is_terminal() {
                    let ch = s.children();
                    if ch.is_empty() {
                        break;
                    }
                    // Prefer kills when offered so `fated_enemies != 0` is exercised heavily.
                    let pick = ch
                        .iter()
                        .copied()
                        .find(|&v| v != TARGET_STAY)
                        .unwrap_or(ch[0]);
                    s.apply(pick);
                }
                if s.stage != Stage::Moves || s.is_terminal() {
                    continue;
                }
                while s.stage == Stage::Moves && !s.is_terminal() {
                    let c = s.friends[s.idx];
                    let dec_before = &s.friends[..s.idx];
                    let dec_with = &s.friends[..=s.idx];
                    let rctx = MoveRelaxedCtx::new(&s.base, &s.spec, dec_before, c, true);
                    for k in 0..N_OFFSETS as u8 {
                        let d = MOVE_DEST[c as usize][k as usize];
                        if d == NO_CELL {
                            continue;
                        }
                        let mut spec = s.spec;
                        spec.moves[c as usize] = k;
                        let fast = rctx
                            .as_ref()
                            .map_or(true, |ctx| ctx.feasible(&s.base, &spec, c, d));
                        let ref_ok = relaxed_feasible(&s.base, &spec, dec_with, 0);
                        assert_eq!(
                            fast, ref_ok,
                            "MoveRelaxedCtx mismatch at turns={turns} pos={pos_i} c={c} k={k}"
                        );
                        // Also cross-check `positions_exists` against `positions`.
                        let mut atk = Vec::new();
                        let can_exile = fill_attackers(&s.base, &spec, dec_with, 0, 0, true, &mut atk);
                        if let Some(targets) = kill_targets(&s.base, &spec, &atk) {
                            if !targets.is_empty() {
                                let mut b1 = POSITION_BUDGET;
                                let mut b2 = POSITION_BUDGET;
                                let p1 = positions_exists(&s.base, &targets, &atk, can_exile, &mut b1);
                                let p2 = positions(&s.base, &targets, &atk, can_exile, &mut b2, &mut |_| true);
                                assert_eq!(p1, p2);
                                if can_exile == 0 {
                                    assert_eq!(b1, b2);
                                }
                            }
                        }
                        checked += 1;
                    }
                    let ch = s.children();
                    if ch.is_empty() {
                        break;
                    }
                    s.apply(ch[rng.gen_range(0..ch.len())]);
                }
            }
        }
        assert!(checked > 200, "expected >200 move offsets checked, got {checked}");
    }

    /// Property/equivalence test: on complex multi-unit positions (7x7 and 10x10),
    /// `fate_options` + `resolve_pending` must yield the exact same resolved legal
    /// fate set across all combinations of `STEPS_FATE_DISPROVE={0,1}` and
    /// `STEPS_LEGAL={0,1}` (under both lazy and eager witnesses), with every
    /// accepted child carrying a realizable witness matching its declared fate.
    #[test]
    fn fate_disprove_and_legal_exact_equivalence() {
        struct OverrideGuard {
            prev_lazy: Option<bool>,
            prev_fate_dis: Option<bool>,
            prev_legal: Option<bool>,
        }
        impl OverrideGuard {
            fn set(lazy: bool, fate_dis: bool, legal_on: bool) -> Self {
                Self {
                    prev_lazy: LAZY_WITNESS_OVERRIDE.with(|c| c.replace(Some(lazy))),
                    prev_fate_dis: FATE_DISPROVE_OVERRIDE.with(|c| c.replace(Some(fate_dis))),
                    prev_legal: set_legal_test_override(Some(legal_on)),
                }
            }
        }
        impl Drop for OverrideGuard {
            fn drop(&mut self) {
                LAZY_WITNESS_OVERRIDE.with(|c| c.set(self.prev_lazy));
                FATE_DISPROVE_OVERRIDE.with(|c| c.set(self.prev_fate_dis));
                set_legal_test_override(self.prev_legal);
            }
        }

        fn resolved_fates(
            s: &StepState,
            lazy: bool,
            fate_dis: bool,
            legal_on: bool,
        ) -> (Vec<u8>, usize) {
            let _g = OverrideGuard::set(lazy, fate_dis, legal_on);
            let probe = s.bare_clone();
            let (opts, ws) = probe.compute_options();
            let mut legal_vals = Vec::new();
            let mut pending_resolved = 0usize;
            for (v, w) in opts.into_iter().zip(ws.into_iter()) {
                let was_pending = is_pending(&w);
                let mut child = s.child_with(v, w);
                if child.resolve_pending() {
                    if was_pending {
                        pending_resolved += 1;
                    }
                    // When still inside the same turn, the resolved witness must realize
                    // and agree with every fated enemy decision so far.
                    if child.flipped == s.flipped
                        && child.base.turn == s.base.turn
                        && !child.is_terminal()
                    {
                        assert!(
                            !is_pending(&child.witness),
                            "resolved witness still pending for fate {v}"
                        );
                        assert!(
                            attack_part(&child.base, &child.witness).is_some(),
                            "resolved witness failed attack_part for fate {v}"
                        );
                        let e = s.enemies[s.idx];
                        assert_eq!(
                            child.witness.targets[e as usize], v,
                            "resolved witness target mismatch"
                        );
                    }
                    legal_vals.push(v);
                }
            }
            legal_vals.sort_unstable();
            legal_vals.dedup();
            (legal_vals, pending_resolved)
        }

        let mut rng = ChaCha8Rng::seed_from_u64(0xFA7E_D15B);
        let mut nodes_checked = 0usize;
        let mut multi_option_nodes = 0usize;
        let mut pending_checked = 0usize;
        let mut non_stay_legal = 0usize;

        for turns in [12u32, 18, 24, 30, 36] {
            for pos_i in 0..10u64 {
                let pos = random_opening(turns, 1.0884, &mut rng).0;
                if Minions::outcome(&pos).is_terminal() {
                    continue;
                }
                // Walk two distinct fate trajectories per opening: one preferring
                // kills/unsummons (deep combat prefixes) and one randomized.
                for mode in 0..2u64 {
                    let mut s = StepState::begin(&pos, 1000 + turns as u64 * 32 + pos_i * 2 + mode);
                    let mut depth = 0usize;
                    while s.stage == Stage::Fates && !s.is_terminal() && depth < 10 {
                        let (base_lazy, _) = resolved_fates(&s, true, false, false);
                        let (dis_lazy, p1) = resolved_fates(&s, true, true, false);
                        let (leg_lazy, _) = resolved_fates(&s, true, false, true);
                        let (both_lazy, p2) = resolved_fates(&s, true, true, true);
                        let (base_eager, _) = resolved_fates(&s, false, false, false);
                        let (both_eager, _) = resolved_fates(&s, false, true, true);

                        assert_eq!(
                            base_lazy, dis_lazy,
                            "STEPS_FATE_DISPROVE=1 mismatch at turns={turns} pos={pos_i} mode={mode} depth={depth}"
                        );
                        assert_eq!(
                            base_lazy, leg_lazy,
                            "STEPS_LEGAL=1 mismatch at turns={turns} pos={pos_i} mode={mode} depth={depth}"
                        );
                        assert_eq!(
                            base_lazy, both_lazy,
                            "STEPS_FATE_DISPROVE=1 + STEPS_LEGAL=1 mismatch at turns={turns} pos={pos_i} mode={mode} depth={depth}"
                        );
                        assert_eq!(
                            base_lazy, base_eager,
                            "lazy vs eager mismatch at turns={turns} pos={pos_i} mode={mode} depth={depth}"
                        );
                        assert_eq!(
                            base_lazy, both_eager,
                            "eager STEPS_FATE_DISPROVE=1 + STEPS_LEGAL=1 mismatch at turns={turns} pos={pos_i} mode={mode} depth={depth}"
                        );

                        nodes_checked += 1;
                        pending_checked += p1 + p2;
                        if base_lazy.len() > 1 {
                            multi_option_nodes += 1;
                        }
                        if base_lazy.iter().any(|&v| v != TARGET_STAY) {
                            non_stay_legal += 1;
                        }

                        if base_lazy.is_empty() {
                            break;
                        }
                        let pick = if mode == 0 {
                            base_lazy
                                .iter()
                                .copied()
                                .find(|&v| v != TARGET_STAY)
                                .unwrap_or(base_lazy[0])
                        } else {
                            base_lazy[rng.gen_range(0..base_lazy.len())]
                        };
                        // Advance using baseline eager options so `s` always has a valid witness.
                        let _g = OverrideGuard::set(false, false, false);
                        s.apply(pick);
                        depth += 1;
                    }
                }
            }
        }
        assert!(
            nodes_checked >= 80,
            "expected >=80 Stage::Fates nodes checked, got {nodes_checked}"
        );
        assert!(
            multi_option_nodes >= 15,
            "expected >=15 multi-option combat fate nodes, got {multi_option_nodes}"
        );
        assert!(
            non_stay_legal >= 15,
            "expected >=15 nodes with legal Kill/Unsummon fates, got {non_stay_legal}"
        );
        assert!(
            pending_checked > 0,
            "expected pending fate witnesses to be resolved under STEPS_FATE_DISPROVE=1"
        );
    }

    /// Thread-local `XMEMO` must handle re-entrant `exact_realize -> plan_realize -> verify -> exact_realize`
    /// calls without `RefCell` borrow panics, record memo hits on repeated queries, and match uncached verdicts.
    #[test]
    fn exact_memo_thread_local_reentrant_and_exact_parity() {
        struct MemoGuard(Option<bool>);
        impl Drop for MemoGuard {
            fn drop(&mut self) {
                EXACT_MEMO_OVERRIDE.with(|c| c.set(self.0));
            }
        }
        let _guard = MemoGuard(EXACT_MEMO_OVERRIDE.with(|c| c.replace(Some(true))));

        let mut rng = ChaCha8Rng::seed_from_u64(0xE4AC_7EE0);
        let hits_before = XMEMO_STATS[0].load(Ordering::Relaxed);
        let mut compared = 0usize;
        for turns in [14u32, 20] {
            for pos_i in 0..6u64 {
                let pos = random_opening(turns, 1.0884, &mut rng).0;
                if Minions::outcome(&pos).is_terminal() {
                    continue;
                }
                let s = StepState::begin(&pos, 500 + pos_i);
                if s.stage != Stage::Fates || s.enemies.is_empty() {
                    continue;
                }
                let e = s.enemies[0];
                for v in [TARGET_STAY, TARGET_KILL] {
                    let mut spec = s.spec;
                    spec.targets[e as usize] = v;
                    let fated = bit(e);
                    let budget = 250;

                    EXACT_MEMO_OVERRIDE.with(|c| c.set(Some(false)));
                    let uncached = exact_realize(&s.base, &spec, 0, fated, budget);

                    EXACT_MEMO_OVERRIDE.with(|c| c.set(Some(true)));
                    let first = exact_realize(&s.base, &spec, 0, fated, budget);
                    let second = exact_realize(&s.base, &spec, 0, fated, budget);

                    let tag = |r: &Exact| match r {
                        Exact::Found(..) => 0u8,
                        Exact::Impossible => 1u8,
                        Exact::Unknown => 2u8,
                    };
                    assert_eq!(tag(&uncached), tag(&first));
                    assert_eq!(tag(&uncached), tag(&second));
                    compared += 1;
                }
            }
        }
        let hits_after = XMEMO_STATS[0].load(Ordering::Relaxed);
        assert!(compared >= 10, "expected >=10 exact queries, got {compared}");
        assert!(
            hits_after > hits_before,
            "expected XMEMO hits to increment ({hits_before} -> {hits_after})"
        );
    }
}

#[cfg(test)]
mod water_tests {
    use super::{
        attack_part_fast, could_attack, decode_query, dp_realize_log, encode_query, exact_realize,
        relaxed_feasible, Exact, Stage, StepState, LEGACY_QUERY_BYTES, N_SCALARS, P_WATER,
        QUERY_BYTES,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{MinionsState, PHASE_ATTACK};
    use crate::map::{idx, DEFAULT_GRAVEYARD_BB, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::turn::{offset_index, TurnSpec, TARGET_KILL};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn water_steps_move_attack_spawn_and_query_roundtrip() {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = bit(idx(1, 5));
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_warg = idx(3, 3);
        let c_beyond_target = idx(5, 3); // dist 2 from (3,3), reachable only by moving through neighbors of (3,3)

        let mut ring = 0u128;
        for &nb in &NEIGHBORS[c_warg as usize] {
            if nb != NO_CELL {
                ring |= bit(nb);
            }
        }
        s.water = ring;
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_warg, 0, Unit::WARG);
        put(&mut s, c_beyond_target, 1, Unit::ZOMBIE);

        // 1. Water moat prevents Warg from reaching dist-2 enemy in could_attack, relaxed_feasible, exact_realize, dp_realize_log!
        assert!(!could_attack(&s, c_warg, bit(c_beyond_target)));
        let mut kill_spec = TurnSpec::empty();
        kill_spec.targets[c_beyond_target as usize] = TARGET_KILL;
        assert!(!relaxed_feasible(&s, &kill_spec, &[], 0));
        assert!(matches!(
            exact_realize(&s, &kill_spec, 0, bit(c_beyond_target), 500),
            Exact::Impossible
        ));
        assert!(attack_part_fast(&s, &kill_spec).is_none());

        // Warg trying to move onto water is rejected in dp_realize_log and raw_options.
        let c_water_nb = idx(4, 3);
        let k_bad = offset_index(c_warg, c_water_nb).unwrap();
        let mut bad_move = TurnSpec::empty();
        bad_move.moves[c_warg as usize] = k_bad;
        assert!(dp_realize_log(&s, &bad_move, &mut Vec::new()).is_none());
        let st_moves = StepState::begin(&s, 7);
        assert_eq!(st_moves.stage, Stage::Fates);
        let mut st_m = st_moves.clone();
        while st_m.stage == Stage::Fates {
            st_m = st_m.child(0);
        }
        assert_eq!(st_m.stage, Stage::Moves);
        let w_state = st_m.with_next(c_warg);
        assert_eq!(w_state.raw_options(), vec![0]);

        // 2. Flyer (Skeleton) on c_warg CAN fly onto water and kill c_beyond_target!
        let mut fly_s = s.clone();
        put(&mut fly_s, c_warg, 0, Unit::SKELETON);
        assert!(could_attack(&fly_s, c_warg, bit(c_beyond_target)));
        let mut fly_kill = TurnSpec::empty();
        fly_kill.targets[c_beyond_target as usize] = TARGET_KILL;
        // Put 1-HP Ghost on c_beyond_target so single Skeleton kills it.
        put(&mut fly_s, c_beyond_target, 1, Unit::GHOST);
        assert!(relaxed_feasible(&fly_s, &fly_kill, &[], 0));
        assert!(matches!(
            exact_realize(&fly_s, &fly_kill, 0, bit(c_beyond_target), 500),
            Exact::Found(..)
        ));

        // 3. View::features emits P_WATER = 25 on water hexes.
        let mut act = Vec::new();
        let mut sc = [0f32; N_SCALARS];
        st_moves.view().features(&mut act, &mut sc);
        for c in 0..NUM_CELLS as u8 {
            let feat = (P_WATER * NUM_CELLS + c as usize) as u16;
            assert_eq!(act.contains(&feat), has(s.water, c));
        }

        // 4. Stage::Spawns water filtering: water-only spawn cells with $2 (no flyers) -> can_afford_any_spawn() == false!
        let mut sp_s = MinionsState::with_bid(0);
        sp_s.cells.fill(0);
        sp_s.pstate.fill(0);
        sp_s.graveyards = 0;
        sp_s.turn = 2;
        sp_s.spawn_locked = false;
        sp_s.side = 0;
        sp_s.money = [2, 0];
        put(&mut sp_s, c_n0, 0, Unit::NECROMANCER);
        put(&mut sp_s, c_n1, 1, Unit::NECROMANCER);
        let mut n0_ring = 0u128;
        for &nb in &NEIGHBORS[c_n0 as usize] {
            if nb != NO_CELL {
                n0_ring |= bit(nb);
            }
        }
        sp_s.water = n0_ring;
        let mut st_sp = StepState::begin(&sp_s, 11);
        while st_sp.stage != Stage::Spawns {
            st_sp = st_sp.child(0);
        }
        assert!(!st_sp.can_afford_flying_spawn());
        assert!(!st_sp.can_afford_any_spawn());
        assert_eq!(st_sp.spawn_options_all(), vec![0, Unit::ZOMBIE.0]);
        assert_eq!(st_sp.spawn_options_at(st_sp.spawn_cells[0]), vec![0]);

        // 5. QUERY_BYTES v2 encode/decode round-trip + legacy decode backward compat.
        let encoded = encode_query(&s, &kill_spec, bit(c_warg), bit(c_beyond_target), 1, 42, 999);
        assert_eq!(encoded.len(), QUERY_BYTES);
        let (dec_base, dec_spec, dec_d, dec_f, dec_out, dec_nodes, dec_ns) = decode_query(&encoded);
        assert_eq!(dec_base.graveyards, s.graveyards);
        assert_eq!(dec_base.water, s.water);
        assert_eq!(dec_spec, kill_spec);
        assert_eq!(dec_d, bit(c_warg));
        assert_eq!(dec_f, bit(c_beyond_target));
        assert_eq!((dec_out, dec_nodes, dec_ns), (1, 42, 999));

        let (leg_base, _, _, _, _, _, _) = decode_query(&encoded[..LEGACY_QUERY_BYTES]);
        assert_eq!(leg_base.graveyards, DEFAULT_GRAVEYARD_BB);
        assert_eq!(leg_base.water, 0);
    }
}

#[cfg(test)]
mod turn_cap_steps_tests {
    use super::{Stage, StepState, DEPTH_LAMBDA, MAX_ACTIVE, N_SCALARS};
    use crate::bfs::{MaterialEval, Params, Tree};
    use crate::game::{MinionsState, MAX_TURNS};
    use crate::lattice::tests::HashLatticeEval;
    use crate::lview::node_features_ver;
    use crate::tier1::{T1Params, Tier1};

    #[test]
    fn sc12_and_terminal_value_for_uncapped_and_higher_caps() {
        // 1. No-cap (turn_cap == 0): sc[12] == 1.0 at ALL turns across both View and lview.
        for turn in [0u16, 15, 30, 50, 80] {
            let mut ms = MinionsState::with_bid(3).with_turn_cap(0);
            ms.turn = turn;
            let st = StepState::begin(&ms, 7);
            assert_eq!(st.root_turn, turn);

            let mut act = Vec::with_capacity(MAX_ACTIVE);
            let mut sc_view = [0f32; N_SCALARS];
            st.view().features(&mut act, &mut sc_view);
            assert_eq!(sc_view[12], 1.0, "View sc[12] must stay 1.0 at turn {turn} when cap=0");

            let mut sc_lv = [0f32; N_SCALARS];
            act.clear();
            node_features_ver(&st, true, &mut act, &mut sc_lv);
            assert_eq!(sc_lv[12], 1.0, "lview sc[12] must stay 1.0 at turn {turn} when cap=0");
        }

        // 2. No-cap terminal_value(): immediate win at Turn 80 scores ~1.0, mate-in-1 > mate-in-3!
        let make_win = |turn: u16, root_turn: u16, turn_cap: u16| -> f32 {
            let mut ms = MinionsState::with_bid(3).with_turn_cap(turn_cap);
            ms.turn = turn;
            ms.winner = 1; // side 0 wins
            let mut st = StepState::begin(&ms, 11);
            st.root_turn = root_turn;
            assert_eq!(st.stage, Stage::Terminal);
            st.terminal_value()
        };
        let v_t80_d0 = make_win(80, 80, 0);
        let v_t80_d1 = make_win(81, 80, 0);
        let v_t80_d3 = make_win(83, 80, 0);
        assert!((v_t80_d0 - 1.0).abs() < 1e-6);
        assert!(v_t80_d1 > 0.99 && v_t80_d1 < 1.0);
        assert!(v_t80_d1 > v_t80_d3, "mate-in-1 ({v_t80_d1}) must beat mate-in-3 ({v_t80_d3}) at turn 80");

        // 3. Capped (cap=30): bit-exact with old formula across turns 0..=30.
        for t in 0..=MAX_TURNS {
            let got = make_win(t, 0, MAX_TURNS);
            let expected = 0.5 + 0.5 * (1.0 - DEPTH_LAMBDA * f32::from(t) / f32::from(MAX_TURNS));
            assert_eq!(got.to_bits(), expected.to_bits(), "bit-exact cap=30 mismatch at turn {t}");
        }

        // 4. Capped (cap=40/50 & opening-invariant turn=4, turn_cap=44):
        //    - sc[12] clamps turns_left > 30 to 1.0.
        //    - H=30 terminal_value consistency: rem=5 gives identical value across cap 30/40/50.
        //    - rem > 30 tiebreak orders mate-in-1 > mate-in-3.
        let mut open44 = MinionsState::with_bid(3).with_turn_cap(44);
        open44.turn = 4;
        let st44 = StepState::begin(&open44, 13);
        let mut act = Vec::new();
        let mut sc = [0f32; N_SCALARS];
        node_features_ver(&st44, true, &mut act, &mut sc);
        assert_eq!(sc[12], 1.0, "turns_left=40 must clamp sc[12] to 1.0");

        let v_rem5_c30 = make_win(25, 20, 30);
        let v_rem5_c40 = make_win(35, 30, 40);
        let v_rem5_c50 = make_win(45, 40, 50);
        assert_eq!(v_rem5_c30.to_bits(), v_rem5_c40.to_bits());
        assert_eq!(v_rem5_c30.to_bits(), v_rem5_c50.to_bits());

        let v_early_m1 = make_win(11, 10, 50);
        let v_early_m3 = make_win(13, 10, 50);
        assert!(v_early_m1 > v_early_m3 && v_early_m1 > 0.999);
    }

    #[test]
    fn reroot_advances_root_turn_in_bfs_tree_and_tier1() {
        // Build an uncapped state at turn 50 and advance one turn so child has turn 51, root_turn 50.
        let mut ms = MinionsState::with_bid(3).with_turn_cap(0);
        ms.turn = 50;
        let root = StepState::begin(&ms, 19);
        assert_eq!(root.root_turn, 50);

        // 1. bfs::Tree::reroot advances root_turn on the new root and kept subtree.
        let eval = MaterialEval;
        let mut tree = Tree::new(root.clone(), Params::default(), &eval).expect("bfs tree");
        let mut next_turn_node = None;
        for _ in 0..64 {
            tree.iterate(&eval).expect("bfs iterate");
            for i in 1..tree.nodes.len() as u32 {
                let st = tree.state_of(i);
                if st.base.turn == 51 {
                    next_turn_node = Some(i);
                    break;
                }
            }
            if next_turn_node.is_some() {
                break;
            }
        }
        let n = next_turn_node.expect("expected next-turn node in bfs tree");
        assert_eq!(tree.state_of(n).root_turn, 50);
        let rerooted = tree.reroot(n);
        assert_eq!(rerooted.root.base.turn, 51);
        assert_eq!(rerooted.root.root_turn, 51);

        // 2. Tier1::reroot advances root_turn on the new root and surviving subtree/lattice.
        let mut t1 = Tier1::new(root, T1Params::default());
        t1.run(&HashLatticeEval, 6).expect("tier1 run");
        let pick = t1.nodes[0].children[0];
        assert_eq!(t1.nodes[pick as usize].state.base.turn, 51);
        assert_eq!(t1.nodes[pick as usize].state.root_turn, 50);
        t1.reroot(pick);
        assert_eq!(t1.nodes[0].state.base.turn, 51);
        assert_eq!(t1.nodes[0].state.root_turn, 51);
        if let Some(lat) = t1.nodes[0].lattice.as_ref() {
            assert_eq!(lat.start.root_turn, 51);
        }
    }
}

#[cfg(test)]
mod dp_stall_fix_tests {
    use std::time::{Duration, Instant};

    use super::plan::{plan_realize, Plan};
    use super::{
        dp_decide_log, dp_realize_log_bounded, exact_realize, set_dp_tl, side_bb, Exact, DEADLINE,
    };
    use crate::bitboard::bit;
    use crate::game::{Minions, MinionsState, MOVED, PHASE_ATTACK};
    use crate::map::{idx, N, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::turn::{offset_index, TurnSpec, TARGET_KILL};
    use crate::units::{Unit, NUM_UNITS};
    use playground_core::Game;

    fn put(s: &mut MinionsState, cell: u8, side: u8, u: Unit) {
        s.cells[cell as usize] = side * NUM_UNITS as u8 + u.0 + 1;
    }

    fn clear_board() -> MinionsState {
        let mut s = MinionsState::with_bid(0).with_turn_cap(40);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 38;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s
    }

    /// Build a crowded Turn-38 cluster with many 1-damage attackers surrounding multiple 4-defense
    /// enemy Ghosts: every target individually has >= 4 adjacent attackers (passing static checks),
    /// while `make_realizable == false` makes the joint assignment infeasible (8 targets * 4 = 32
    /// damage needed, far fewer attackers available).
    fn crowded_ghost_cluster(make_realizable: bool) -> (MinionsState, TurnSpec) {
        let mut s = clear_board();
        put(&mut s, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut s, idx(6, 6), 1, Unit::NECROMANCER);

        // Enemy Ghosts placed in a dense central cluster (each def=4, all within 7x7 and board10).
        let targets: &[(u8, u8)] = if make_realizable {
            &[(2, 2), (4, 2), (2, 4), (4, 4)]
        } else {
            &[
                (2, 2),
                (3, 2),
                (4, 2),
                (2, 3),
                (4, 3),
                (2, 4),
                (3, 4),
                (4, 4),
            ]
        };
        let mut spec = TurnSpec::empty();
        for &(x, y) in targets {
            let c = idx(x, y);
            put(&mut s, c, 1, Unit::GHOST);
            spec.targets[c as usize] = TARGET_KILL;
        }
        // Surround every target with friendly 1-damage Zombies (or 3-damage Serpents when realizable).
        let atk_unit = if make_realizable {
            Unit::SERPENT
        } else {
            Unit::ZOMBIE
        };
        for &(x, y) in targets {
            let c = idx(x, y);
            for &nb in &NEIGHBORS[c as usize] {
                if nb != NO_CELL && s.cells[nb as usize] == 0 {
                    put(&mut s, nb, 0, atk_unit);
                }
            }
        }
        (s, spec)
    }

    #[test]
    fn dp_realize_crowded_cluster_fast_and_sound() {
        // 1. Infeasible crowded 8-Ghost cluster finishes in milliseconds (not minutes) and never hangs.
        let (s_imp, spec_imp) = crowded_ghost_cluster(false);
        let t0 = Instant::now();
        let mut log = Vec::new();
        let res = dp_realize_log_bounded(&s_imp, &spec_imp, 4096, &mut log);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "crowded infeasible cluster took {:?}",
            t0.elapsed()
        );
        // Must either prove impossible (Some(None)) or stop cleanly at node cap (None), never Some(Some).
        assert!(!matches!(res, Some(Some(_))));
        assert!(log.is_empty());

        // 2. Realizable crowded cluster finds a legal replayable realization cleanly.
        let (s_ok, spec_ok) = crowded_ghost_cluster(true);
        let mut log_ok = Vec::new();
        let end = dp_realize_log_bounded(&s_ok, &spec_ok, 4096, &mut log_ok)
            .expect("within budget")
            .expect("realizable crowded cluster");
        let mut replay = s_ok.clone();
        for mv in &log_ok {
            assert!(Minions::is_legal(&replay, mv), "illegal move {mv:?}");
            replay = Minions::apply(&replay, mv);
        }
        assert_eq!(replay, end);

        // 3. Pending-move crowded cluster (keeps `pending != 0` so MRV cannot collapse target order):
        //    must also stay strictly bounded by `max_nodes` and never falsely prove impossible.
        let s_pend = s_imp.clone();
        let mut spec_pend = spec_imp;
        let mover = idx(1, 2);
        let dest_cell = idx(2, 2);
        if s_pend.piece_at(mover).is_some_and(|(sd, _)| sd == 0) {
            spec_pend.moves[mover as usize] = offset_index(mover, dest_cell).expect("adjacent");
            let t_pend = Instant::now();
            let mut log_pend = Vec::new();
            let res_pend = dp_realize_log_bounded(&s_pend, &spec_pend, 4096, &mut log_pend);
            assert!(
                t_pend.elapsed() < Duration::from_millis(500),
                "pending crowded cluster took {:?}",
                t_pend.elapsed()
            );
            assert!(!matches!(res_pend, Some(Some(_))));
            assert!(log_pend.is_empty());
        }

        // 4. Budget exhaustion on a realizable declaration MUST return None (indeterminate),
        //    NEVER Some(None) (falsely impossible), and must truncate `log`.
        let mut log_cap = Vec::new();
        let capped = dp_realize_log_bounded(&s_ok, &spec_ok, 1, &mut log_cap);
        assert!(
            capped.is_none(),
            "budget-capped realizable spec must return None (unknown), got {:?}",
            capped.is_some()
        );
        assert!(log_cap.is_empty());
    }

    #[test]
    fn dp_and_plan_respect_expired_deadline_without_false_impossible() {
        let (s_ok, spec_ok) = crowded_ghost_cluster(true);
        let expired = Instant::now() - Duration::from_secs(1);

        // Arm an already-expired deadline on this thread and enable DP.
        DEADLINE.with(|d| d.set(Some(expired)));
        set_dp_tl(Some(true));

        // Direct bounded DP with expired deadline: after <= 32 nodes it aborts -> None (never Some(None)).
        // Construct a pending-move crowded board that requires > 32 nodes if allowed, or verify
        // exact_realize / plan_realize return Unknown rather than Impossible under expired deadline.
        let mut s_pend = s_ok.clone();
        let mut spec_pend = spec_ok;
        // Pick an attacker that needs a target cleared before moving onto its hex so depth > 0.
        let mover_dest = idx(2, 2);
        let mover_from = idx(1, 2);
        let k = offset_index(mover_from, mover_dest).expect("adjacent offset");
        spec_pend.moves[mover_from as usize] = k;
        put(&mut s_pend, mover_from, 0, Unit::WARG);

        // Partial plan query under expired deadline must return Plan::Unknown (never Plan::Impossible).
        let fated = side_bb(&s_pend, 1);
        let pr = plan_realize(&s_pend, &spec_pend, 0, fated);
        assert!(
            matches!(pr, Plan::Unknown),
            "expired deadline must yield Plan::Unknown, never Plan::Impossible"
        );

        // Complete exact_realize query under expired deadline with dp_on()=true:
        // must never claim Exact::Impossible on a realizable position.
        let er = exact_realize(&s_ok, &spec_ok, side_bb(&s_ok, 0), side_bb(&s_ok, 1), 1000);
        assert!(
            !matches!(er, Exact::Impossible),
            "expired deadline must never yield Exact::Impossible on a realizable spec"
        );

        // Restore thread-local state.
        set_dp_tl(None);
        DEADLINE.with(|d| d.set(None));
    }

    #[test]
    fn dp_over_30_friends_returns_unknown_not_impossible() {
        // 32 friendly units (> old 31-unit u32 bitmask cap) + 1 enemy necromancer: fits on 7x7 and board10.
        // With candidate-attacker filtering and u64 attacker masks, a stay-all declaration realizes directly
        // (`Some(Some(_))`) and never returns a false `Some(None)` (impossible).
        let mut s = clear_board();
        put(&mut s, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut s, idx(6, 6), 1, Unit::NECROMANCER);
        let mut placed = 1usize;
        for c in 0..NUM_CELLS as u8 {
            if placed == 32 {
                break;
            }
            if s.cells[c as usize] == 0 {
                put(&mut s, c, 0, Unit::ZOMBIE);
                placed += 1;
            }
        }
        assert_eq!(placed, 32);

        let spec = TurnSpec::empty(); // trivial stay-all declaration (realizable)
        let mut log = Vec::new();
        assert!(
            matches!(dp_realize_log_bounded(&s, &spec, 4096, &mut log), Some(Some(_))),
            "32 staying friends must realize directly via DP (never Some(None))"
        );
        log.clear();
        assert!(
            matches!(dp_decide_log(&s, &spec, &mut log), Some(Some(_))),
            "dp_decide_log on 32 staying friends must realize directly (never Some(None))"
        );
    }

    #[test]
    fn plan_relocate_chain_bounded_by_node_budget() {
        // Fill almost the entire board with friendly Zombies (lumbering, can move speed 1)
        // plus one immobile friend (already moved) blocking escape, so a displaced unit triggers
        // deep relocation chains that must stay bounded by `Budget::nodes` and never stall.
        let mut s = clear_board();
        put(&mut s, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut s, idx(6, 6), 1, Unit::NECROMANCER);
        let target = idx(5, 5);
        put(&mut s, target, 1, Unit::ZOMBIE);

        // Place an attacker at (3, 4) that can move to (4, 5) to hit (5, 5), where (4, 5) is
        // occupied by a friendly stayer surrounded by many friendly stayers.
        let attacker = idx(3, 4);
        put(&mut s, attacker, 0, Unit::SERPENT);
        for y in 1..=5u8 {
            for x in 1..=5u8 {
                let c = idx(x, y);
                if s.cells[c as usize] == 0 {
                    put(&mut s, c, 0, Unit::WARG);
                }
            }
        }
        // Mark border friends as already moved so deep chains dead-end instead of verifying quickly.
        for c in 0..NUM_CELLS as u8 {
            if s.piece_at(c).is_some_and(|(sd, _)| sd == 0) && c != attacker {
                let x = c % (N as u8);
                let y = c / (N as u8);
                if x <= 1 || y <= 1 || x >= 5 || y >= 5 {
                    s.pstate[c as usize] |= MOVED;
                }
            }
        }

        let mut spec = TurnSpec::empty();
        spec.targets[target as usize] = TARGET_KILL;
        let t0 = Instant::now();
        let _ = plan_realize(&s, &spec, 0, bit(target));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "crowded relocate chain took {:?}",
            t0.elapsed()
        );
    }
}

#[cfg(test)]
mod exile_tests {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    use playground_core::Game;

    use super::{
        attack_part_exile, dp_realize_log_bounded, dp_win_log, exact_complete_exile,
        exact_realize, exact_realize_exile, plan_realize_exile, set_dp_tl, turn_actions, Exact,
        Plan, Stage, StepState, SAT_HANDOFF,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{
        Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MOVED, PHASE_ATTACK, PHASE_SPAWN,
    };
    use crate::legal::{
        decide, set_legal_test_override, DestCommit, Fate, Query, Root, Verdict,
    };
    use crate::map::{idx, N, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::sat::{verify, Fix, SatResult, TurnSat};
    use crate::turn::{offset_index, realize, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn lumbering_attack_exile_finisher_relay_all_solvers() {
        // Enemy Ghost (def 4, persistent) at corner (N-1, N-1) with ONLY one open adjacent land hex h.
        // Friendly Zombie (1 dmg, lumbering) stands on h; friendly Serpent (3 dmg, speed 2) starts 2 hexes away.
        // Without exile, Zombie cannot vacate h after attacking (and cannot attack after moving).
        // With exile: Zombie attacks Ghost (1 dmg) -> exiles at h -> Serpent moves to h -> attacks Ghost (3 dmg, KILL).
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;

        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(0, n - 1);
        let c_tgt = idx(n - 1, n - 1);
        let c_h = idx(n - 1, n - 2);
        let c_serp = idx(n - 1, n - 4);

        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_tgt, 1, Unit::GHOST);
        put(&mut s, c_h, 0, Unit::ZOMBIE);
        put(&mut s, c_serp, 0, Unit::SERPENT);

        // Flood all other neighbors of c_tgt with water so non-flying Serpent can ONLY hit c_tgt from c_h.
        for &nb in &NEIGHBORS[c_tgt as usize] {
            if nb != NO_CELL && nb != c_h {
                s.water |= bit(nb);
            }
        }

        let mut spec = TurnSpec::empty();
        spec.targets[c_tgt as usize] = TARGET_KILL;
        spec.moves[c_h as usize] = MOVE_EXILE;

        // 1. exact_realize finds the relay and replays legally.
        let Exact::Found(_, exact_acts) =
            exact_realize(&s, &spec, bit(c_h), bit(c_tgt), 100_000)
        else {
            panic!("exact_realize must find lumbering attack -> exile -> finisher relay");
        };
        assert!(exact_acts.contains(&MinionsMove::Exile { at: c_h }));
        let mut cur = s.clone();
        for mv in &exact_acts {
            assert!(Minions::is_legal(&cur, mv), "illegal exact move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(c_tgt).is_none());

        // 2. TurnSat finds the relay and verify() passes.
        let mut ts = TurnSat::new(&s);
        let sat = ts.complete(&[
            Fix::Fate {
                cell: c_tgt,
                t: TARGET_KILL,
            },
            Fix::Move {
                cell: c_h,
                k: MOVE_EXILE,
            },
        ]);
        let SatResult::Witness(sat_w, sat_order) = sat else {
            panic!("TurnSat must find lumbering attack -> exile -> finisher relay");
        };
        assert!(sat_order.contains(&MinionsMove::Exile { at: c_h }));
        verify(&s, &sat_w, &sat_order).expect("TurnSat witness must verify");

        // 3. legal::decide accepts and replays legally.
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        let ei = root.enemy_at[c_tgt as usize] as usize;
        let fi_z = root.friend_at[c_h as usize] as usize;
        q.fate[ei] = Fate::Kill;
        q.dest[fi_z] = DestCommit::Exiled;
        let Verdict::Accept(plan) = decide(&root, &q) else {
            panic!("legal::decide must accept lumbering attack -> exile -> finisher relay");
        };
        assert!(plan.actions.contains(&MinionsMove::Exile { at: c_h }));
        let mut cur_l = s.clone();
        for mv in &plan.actions {
            assert!(Minions::is_legal(&cur_l, mv), "illegal legal::decide move {mv:?}");
            cur_l = Minions::apply(&cur_l, mv);
        }
        assert!(cur_l.piece_at(c_tgt).is_none());

        // 4. turn::realize (realize_canonical_into) executes the relay cleanly.
        let mut full_spec = spec;
        full_spec.moves[c_serp as usize] = offset_index(c_serp, c_h).expect("offset to h");
        let r = realize(&s, &full_spec);
        assert_eq!(r.fidelity.done_kills, 1);
        assert_eq!(r.fidelity.done_moves, r.fidelity.declared_moves);
        assert!(r.actions.contains(&MinionsMove::Exile { at: c_h }));
        let mut cur_r = s.clone();
        for mv in &r.actions {
            assert!(Minions::is_legal(&cur_r, mv), "illegal realize move {mv:?}");
            cur_r = Minions::apply(&cur_r, mv);
        }
        assert!(cur_r.piece_at(c_tgt).is_none());
    }

    #[test]
    fn spawn_hex_replacement_via_exile() {
        // Necromancer at (0, 0) has neighbor (1, 0) flooded with water and neighbor (0, 1) holding a friendly Zombie.
        // Exiling Zombie in PHASE_ATTACK opens (0, 1) so a Serpent can be bought & spawned onto (0, 1) in PHASE_SPAWN.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = bit(idx(1, 0));
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [10, 10];

        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_z0 = idx(0, 1);
        let c_n1 = idx(n - 1, n - 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);

        let mut spec = TurnSpec::empty();
        spec.moves[c_z0 as usize] = MOVE_EXILE;
        spec.spawns[c_z0 as usize] = Unit::SERPENT.0;

        // 1. turn::realize flushes Exile before EndPhase and spawns Serpent onto c_z0.
        let r = realize(&s, &spec);
        assert_eq!(r.fidelity.done_moves, 1);
        assert_eq!(r.fidelity.done_spawns, 1);
        assert!(r.actions.contains(&MinionsMove::Exile { at: c_z0 }));
        assert!(r
            .actions
            .contains(&MinionsMove::Spawn { unit: Unit::SERPENT, at: c_z0 }));
        let mut cur = s.clone();
        for mv in &r.actions {
            assert!(Minions::is_legal(&cur, mv), "illegal spawn-replacement move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.piece_at(c_z0), Some((0, Unit::SERPENT)));

        // 2. dp_realize_log_bounded realizes attack phase and opens c_z0 in post.spawn_bb(0).
        let mut log = Vec::new();
        let mut atk_spec = spec;
        atk_spec.spawns = [0; NUM_CELLS];
        let post = dp_realize_log_bounded(&s, &atk_spec, 10_000, &mut log)
            .expect("dp decided")
            .expect("dp realizable");
        assert_eq!(post.phase, PHASE_SPAWN);
        assert!(has(post.spawn_bb(0), c_z0), "c_z0 must be open for spawn");

        // 3. StepState reaches Stage::Spawns with c_z0 open, spawns Serpent, and turn_actions matches.
        let mut st = StepState::begin(&s, 42);
        while st.stage == Stage::Fates {
            st = st.child(0);
        }
        assert_eq!(st.stage, Stage::Moves);
        while st.stage == Stage::Moves {
            let cur_f = st.friends[st.idx];
            if cur_f == c_z0 {
                assert!(st.children().contains(&MOVE_EXILE));
                st = st.child(MOVE_EXILE);
            } else {
                st = st.child(0);
            }
        }
        assert_eq!(st.stage, Stage::Spawns);
        assert!(st.spawn_cells.contains(&c_z0));
        while st.stage == Stage::Spawns {
            let cur_sp = st.spawn_cells[st.idx];
            if cur_sp == c_z0 {
                st = st.child(Unit::SERPENT.0);
            } else {
                st = st.child(0);
            }
        }
        let acts = turn_actions(&s, st.done()).expect("turn_actions");
        let mut rep = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&rep, mv));
            rep = Minions::apply(&rep, mv);
        }
        assert_eq!(Minions::encode_state(&rep), Minions::encode_state(&st.real_base()));
        assert_eq!(rep.piece_at(c_z0), Some((0, Unit::SERPENT)));
    }

    #[test]
    fn spawn_phase_digest_ignores_ply_and_pstate_and_tracks_canonical_changes() {
        let mut s = MinionsState::with_bid(0).with_points_to_win(2);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [10, 10];
        s.scores = [1, 0];
        let c_n0 = idx(1, 1);
        let c_n1 = idx(N as u8 - 2, N as u8 - 2);
        let c_z0 = idx(1, 2);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);

        let mut st = StepState::begin(&s, 77);
        while st.stage == Stage::Fates || st.stage == Stage::Moves {
            st = st.child(0);
        }
        assert_eq!(st.stage, Stage::Spawns);
        let base_post = (**st.post.as_ref().expect("spawn phase post")).clone();
        assert_eq!(base_post.phase, PHASE_SPAWN);

        // Two Stage::Spawns states differing ONLY in post.ply and post.pstate must share digest().
        let mut st_alt = st.clone();
        let mut alt_post = base_post.clone();
        alt_post.ply = base_post.ply + 5;
        alt_post.pstate[c_z0 as usize] = MOVED | ATTACKED | EXHAUSTED;
        assert_ne!(alt_post.key(), base_post.key());
        assert_eq!(alt_post.spawn_phase_key(), base_post.spawn_phase_key());
        st_alt.post = Some(Arc::new(alt_post));
        assert_eq!(st.digest(), st_alt.digest());

        // Differing cells, money, reinforcements, or scores must change both spawn_phase_key() and digest().
        let mut post_cells = base_post.clone();
        put(&mut post_cells, idx(2, 2), 0, Unit::ZOMBIE);
        assert_ne!(post_cells.spawn_phase_key(), base_post.spawn_phase_key());
        let mut st_cells = st.clone();
        st_cells.post = Some(Arc::new(post_cells));
        assert_ne!(st_cells.digest(), st.digest());

        let mut post_money = base_post.clone();
        post_money.money[0] += 1;
        assert_ne!(post_money.spawn_phase_key(), base_post.spawn_phase_key());
        let mut st_money = st.clone();
        st_money.post = Some(Arc::new(post_money));
        assert_ne!(st_money.digest(), st.digest());

        let mut post_reinf = base_post.clone();
        post_reinf.reinforcements[0][0] += 1;
        assert_ne!(post_reinf.spawn_phase_key(), base_post.spawn_phase_key());
        let mut st_reinf = st.clone();
        st_reinf.post = Some(Arc::new(post_reinf));
        assert_ne!(st_reinf.digest(), st.digest());

        let mut post_scores = base_post.clone();
        post_scores.scores[1] += 1;
        assert_ne!(post_scores.spawn_phase_key(), base_post.spawn_phase_key());
        let mut st_scores = st.clone();
        st_scores.post = Some(Arc::new(post_scores));
        assert_ne!(st_scores.digest(), st.digest());
    }

    #[test]
    fn dp_realize_handles_over_31_friendly_units() {
        // Place 35 friendly units (> old 31-unit u32 limit) plus an enemy Zombie to kill,
        // and verify `dp_realize_log_bounded` realizes it directly instead of returning `None`.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        let mut placed = 1usize;
        for y in 0..N as u8 {
            for x in 0..N as u8 {
                if placed >= 35 {
                    break;
                }
                let c = idx(x, y);
                if s.piece_at(c).is_none() && y < N as u8 - 2 {
                    put(&mut s, c, 0, Unit::ZOMBIE);
                    placed += 1;
                }
            }
        }
        let c_atk = idx(1, N as u8 - 3);
        let c_en = idx(1, N as u8 - 2);
        put(&mut s, c_atk, 0, Unit::SKELETON);
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        assert!(placed >= 35);

        let mut spec = TurnSpec::empty();
        spec.targets[c_en as usize] = TARGET_KILL;
        let mut log = Vec::new();
        let res = dp_realize_log_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(res, Some(Some(_))),
            "dp_realize_log_bounded must realize >31-friend board directly (got {:?})",
            res.map(|o| o.is_some())
        );
        let mut cur = s.clone();
        for mv in &log {
            assert!(Minions::is_legal(&cur, mv), "illegal DP action {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(c_en).is_none(), "target enemy must be killed");
    }

    #[test]
    fn exact_complete_exile_preserves_midturn_necro_kill_with_legal_on() {
        // Regression for Carbon audit blocker: Skeleton at (3,2) declared to move to (3,1) can still
        // attack enemy Necromancer at (3,3) before moving (together with Serpent at (2,3) -> 5+3=8>=7)
        // to win mid-turn. Under STEPS_LEGAL=1, `exact_complete_exile` must NOT let `legal_check_exile`
        // reject this via `q.dest = At((3,1))` before `dp_decide_log -> dp_win_log` runs.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(3, 3);
        let c_skel = idx(3, 2);
        let c_skel_dst = idx(3, 1);
        let c_serp = idx(2, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_serp, 0, Unit::SERPENT);

        let mut spec = TurnSpec::empty();
        spec.targets[c_n1 as usize] = TARGET_KILL;
        spec.moves[c_skel as usize] = offset_index(c_skel, c_skel_dst).expect("adjacent move");

        set_dp_tl(Some(true));
        let prev = set_legal_test_override(Some(true));
        let path = exact_complete_exile(&s, &spec, true);
        set_legal_test_override(prev);
        set_dp_tl(None);

        let path = path.expect("exact_complete_exile must realize mid-turn necro kill under STEPS_LEGAL=1");
        let mut cur = s.clone();
        for mv in &path {
            assert!(Minions::is_legal(&cur, mv), "illegal action {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.winner, 1, "necro kill must win the game");
    }

    #[test]
    fn g6a_fate_options_offers_necro_kill_via_legal_check_zero_sat() {
        // Enemy Necromancer at (3,3) (def 7) can ONLY be killed via exile relay on its single open
        // land neighbor (2,3): Serpent (dmg 3) + Serpent (dmg 3) + Skeleton (dmg 3) >= 7.
        // With STEPS_LEGAL=1, Stage::Fates must offer TARGET_KILL via `legal_check_exile` with 0 SAT.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(3, 3);
        let c_h = idx(2, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_h, 0, Unit::SERPENT);
        put(&mut s, idx(1, 3), 0, Unit::SERPENT);
        put(&mut s, idx(2, 2), 0, Unit::SKELETON);
        for &nb in &NEIGHBORS[c_n1 as usize] {
            if nb != NO_CELL && nb != c_h {
                s.water |= bit(nb);
            }
        }
        let sat_before = SAT_HANDOFF[0].load(Ordering::Relaxed);
        let prev = set_legal_test_override(Some(true));
        let mut st = StepState::begin(&s, 1);
        let opts = st.options().to_vec();
        set_legal_test_override(prev);
        assert_eq!(
            SAT_HANDOFF[0].load(Ordering::Relaxed),
            sat_before,
            "zero SAT_HANDOFF calls allowed"
        );
        assert_eq!(st.stage, Stage::Fates);
        assert!(
            opts.contains(&TARGET_KILL),
            "fate_options must offer TARGET_KILL on enemy Necromancer via legal_check_exile, got {opts:?}"
        );
    }

    #[test]
    fn g6b_dp_combat_exiles_and_dp_win_exile_realize_directly() {
        // 1. `dp_realize_log_bounded` realizes a combat-exile relay directly (never returning None):
        //    Lumbering Zombie on c_h attacks enemy Ghost (def 4), exiles at c_h, Serpent moves onto
        //    c_h and finishes Ghost (1+3=4).
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(0, n - 1);
        let c_tgt = idx(n - 1, n - 1);
        let c_h = idx(n - 1, n - 2);
        let c_serp = idx(n - 1, n - 4);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_tgt, 1, Unit::GHOST);
        put(&mut s, c_h, 0, Unit::ZOMBIE);
        put(&mut s, c_serp, 0, Unit::SERPENT);
        for &nb in &NEIGHBORS[c_tgt as usize] {
            if nb != NO_CELL && nb != c_h {
                s.water |= bit(nb);
            }
        }
        let mut spec = TurnSpec::empty();
        spec.targets[c_tgt as usize] = TARGET_KILL;
        spec.moves[c_h as usize] = MOVE_EXILE;
        spec.moves[c_serp as usize] = offset_index(c_serp, c_h).unwrap();
        let mut log = Vec::new();
        let res = dp_realize_log_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(res, Some(Some(_))),
            "dp_realize_log_bounded must realize combat-exile relay directly, got {:?}",
            res.map(|o| o.is_some())
        );
        let mut cur = s.clone();
        for mv in &log {
            assert!(Minions::is_legal(&cur, mv), "illegal DP combat-exile action {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(c_tgt).is_none(), "Ghost must be killed");
        assert!(log.contains(&MinionsMove::Exile { at: c_h }));

        // 2. `dp_win_log` realizes a MOVE_EXILE necromancer-kill relay directly.
        let mut sw = MinionsState::with_bid(0);
        sw.cells.fill(0);
        sw.pstate.fill(0);
        sw.graveyards = 0;
        sw.water = 0;
        sw.turn = 2;
        sw.side = 0;
        sw.phase = PHASE_ATTACK;
        let w_n0 = idx(0, 0);
        let w_n1 = idx(3, 3);
        let w_h = idx(2, 3);
        let w_s1 = idx(1, 3);
        let w_s2 = idx(2, 2);
        put(&mut sw, w_n0, 0, Unit::NECROMANCER);
        put(&mut sw, w_n1, 1, Unit::NECROMANCER);
        put(&mut sw, w_h, 0, Unit::SERPENT);
        put(&mut sw, w_s1, 0, Unit::SERPENT);
        put(&mut sw, w_s2, 0, Unit::SKELETON);
        for &nb in &NEIGHBORS[w_n1 as usize] {
            if nb != NO_CELL && nb != w_h {
                sw.water |= bit(nb);
            }
        }
        let mut wspec = TurnSpec::empty();
        wspec.targets[w_n1 as usize] = TARGET_KILL;
        wspec.moves[w_h as usize] = MOVE_EXILE;
        wspec.moves[w_s1 as usize] = MOVE_EXILE;
        wspec.moves[w_s2 as usize] = offset_index(w_s2, w_h).unwrap();
        let mut wlog = Vec::new();
        let wres = dp_win_log(&sw, &wspec, 4096, &mut wlog);
        assert!(
            matches!(wres, Some(Some(_))),
            "dp_win_log must realize MOVE_EXILE necro-kill relay, got {:?}",
            wres.map(|o| o.is_some())
        );
        let mut cur_w = sw.clone();
        for mv in &wlog {
            assert!(Minions::is_legal(&cur_w, mv), "illegal dp_win_log action {mv:?}");
            cur_w = Minions::apply(&cur_w, mv);
        }
        assert_eq!(cur_w.winner, 1, "dp_win_log must win the game");

        // 3. `plan_realize_exile` finds the exile-relay witness AND cleanly proves Impossible
        //    when the finisher is removed (no spurious Plan::Unknown).
        let mut pspec = TurnSpec::empty();
        pspec.targets[c_tgt as usize] = TARGET_KILL;
        let pr = plan_realize_exile(&s, &pspec, 0, bit(c_tgt) | bit(c_n1), true);
        assert!(
            matches!(pr, Plan::Found(_)),
            "plan_realize_exile must find exile-relay witness via place_dfs + verify"
        );
        let mut s_imp = s.clone();
        s_imp.cells[c_serp as usize] = 0; // only Zombie (dmg 1) vs Ghost (def 4)
        let pr_imp = plan_realize_exile(&s_imp, &pspec, 0, bit(c_tgt) | bit(c_n1), true);
        assert!(
            matches!(pr_imp, Plan::Impossible),
            "plan_realize_exile must prove impossible relay Plan::Impossible"
        );
    }

    #[test]
    fn plan_exile_unshared_attacker_frees_escape_for_displaced_necro() {
        // Blocker B1 regression: undecided Serpent A@(2,3) attacks E@(1,3) Zombie (KILL) and must
        // exile from its unshared attack hex (2,3) so undecided Necromancer N0@(3,3) (moated
        // except (2,3) and (4,3), displaced by decided Serpent M1@(5,3)->(3,3) with decided stayer
        // M2@(4,3)->0) can escape onto (2,3).
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        let n = N as u8;
        let c_e = idx(1, 3);
        let c_n1 = idx(n - 1, n - 1);
        let c_a = idx(2, 3);
        let c_n0 = idx(3, 3);
        let c_m2 = idx(4, 3);
        let c_m1 = idx(5, 3);
        put(&mut s, c_e, 1, Unit::ZOMBIE);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_a, 0, Unit::SERPENT);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_m2, 0, Unit::ZOMBIE);
        put(&mut s, c_m1, 0, Unit::SERPENT);
        for &nb in &NEIGHBORS[c_e as usize] {
            if nb != NO_CELL && nb != c_a {
                s.water |= bit(nb);
            }
        }
        for &nb in &NEIGHBORS[c_n0 as usize] {
            if nb != NO_CELL && nb != c_a && nb != c_m2 {
                s.water |= bit(nb);
            }
        }
        // Verify the legal witness sequence directly against game rules.
        let seq = [
            MinionsMove::Attack { from: c_a, to: c_e },
            MinionsMove::Exile { at: c_a },
            MinionsMove::Move { from: c_n0, to: c_a },
            MinionsMove::Move { from: c_m1, to: c_n0 },
            MinionsMove::EndPhase,
        ];
        let mut cur = s.clone();
        for mv in &seq {
            assert!(Minions::is_legal(&cur, mv), "expected legal move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(c_e).is_none(), "E must be killed");

        let mut spec = TurnSpec::empty();
        spec.targets[c_e as usize] = TARGET_KILL;
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.moves[c_m2 as usize] = 0;
        spec.moves[c_m1 as usize] = offset_index(c_m1, c_n0).unwrap();
        let decided = bit(c_m2) | bit(c_m1);
        let fated = bit(c_e) | bit(c_n1);

        let pr = plan_realize_exile(&s, &spec, decided, fated, true);
        assert!(
            matches!(pr, Plan::Found(_)),
            "plan_realize_exile must find legal witness (not Impossible)"
        );
        let er = exact_realize_exile(&s, &spec, decided, fated, 200_000, true);
        let Exact::Found(w, _) = er else {
            panic!("exact_realize_exile must find legal witness (not Impossible/Unknown)");
        };
        assert_eq!(w.moves[c_a as usize], MOVE_EXILE);
        assert_eq!(w.moves[c_n0 as usize], offset_index(c_n0, c_a).unwrap());
        assert!(
            attack_part_exile(&s, &w, true).is_some(),
            "returned witness must realize cleanly"
        );
    }

    #[test]
    fn dp_combat_exile_relay_never_false_impossible() {
        // Blocker B2 regression: Ghost T(def 4) has only 2 land neighbors h1=(2,3) and h2=(1,4).
        // Zombie A stays on h2, Zombie M moves onto h1, Serpent X is MOVE_EXILE. Greedy `close()`
        // in DP moves M->h1 before X can relay through h1; DP must return `None` (unknown), never
        // `Some(None)` (impossible), and exact/plan must realize the legal turn.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(n - 1, n - 1);
        let c_t = idx(1, 3);
        let c_h1 = idx(2, 3);
        let c_h2 = idx(1, 4);
        let c_m = idx(3, 3);
        let c_x = idx(3, 2);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_t, 1, Unit::GHOST);
        put(&mut s, c_h2, 0, Unit::ZOMBIE);
        put(&mut s, c_m, 0, Unit::ZOMBIE);
        put(&mut s, c_x, 0, Unit::SERPENT);
        for &nb in &NEIGHBORS[c_t as usize] {
            if nb != NO_CELL && nb != c_h1 && nb != c_h2 {
                s.water |= bit(nb);
            }
        }
        let seq = [
            MinionsMove::Move { from: c_x, to: c_h1 },
            MinionsMove::Attack { from: c_h1, to: c_t },
            MinionsMove::Exile { at: c_h1 },
            MinionsMove::Move { from: c_m, to: c_h1 },
            MinionsMove::Attack { from: c_h2, to: c_t },
            MinionsMove::EndPhase,
        ];
        let mut cur = s.clone();
        for mv in &seq {
            assert!(Minions::is_legal(&cur, mv), "expected legal move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(c_t).is_none(), "Ghost must be killed");

        let mut spec = TurnSpec::empty();
        spec.targets[c_t as usize] = TARGET_KILL;
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.moves[c_n0 as usize] = 0;
        spec.moves[c_h2 as usize] = 0;
        spec.moves[c_m as usize] = offset_index(c_m, c_h1).unwrap();
        spec.moves[c_x as usize] = MOVE_EXILE;

        let mut log = Vec::new();
        let dp_r = dp_realize_log_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(dp_r, Some(Some(_))),
            "reserved-hex close_uncontested must realize B2 combat-exile relay directly in DP, got {:?}",
            dp_r.map(|o| o.is_some())
        );
        let mut cur_dp = s.clone();
        for mv in &log {
            assert!(Minions::is_legal(&cur_dp, mv), "DP B2 move must be legal: {mv:?}");
            cur_dp = Minions::apply(&cur_dp, mv);
        }
        assert!(cur_dp.piece_at(c_t).is_none(), "DP B2 must kill Ghost");
        assert!(
            matches!(cur_dp.piece_at(c_h1), Some((0, Unit::ZOMBIE))),
            "DP B2 must finish with Zombie M on h1"
        );

        let decided = bit(c_n0) | bit(c_h2) | bit(c_m) | bit(c_x);
        let fated = bit(c_t) | bit(c_n1);
        let er = exact_realize_exile(&s, &spec, decided, fated, 200_000, true);
        assert!(
            matches!(er, Exact::Found(_, _)),
            "exact_realize_exile must return Exact::Found on B2 combat-exile relay"
        );
        let pr = plan_realize_exile(&s, &spec, decided, fated, true);
        assert!(
            !matches!(pr, Plan::Impossible),
            "plan_realize_exile must never return Plan::Impossible on B2 combat-exile relay"
        );
    }
}

#[cfg(test)]
mod arb_tests {
    use super::{
        combat_core_masks, turn_actions, Stage, StepState, N_SCALARS,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{encode_cell, Minions, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, N, NEIGHBORS, NO_CELL};
    use crate::turn::{offset_index, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY};
    use crate::units::{
        Unit, UnitDef, UnitTable, ADOPTED_CATALOG, CAT_RAT, CAT_SERPENT, CAT_WRAITH,
    };
    use playground_core::Game;

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = encode_cell(side, u);
    }

    #[test]
    fn arb_combat_split_range2_and_range3_soundness() {
        let archer_r3 = UnitDef::new(5, 2, 3, 2, 1, 3, true, false, false, false);
        let roster = UnitTable::from_slice(&[archer_r3]);
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_arch = idx(1, 2); // lumbering range-3 archer (cannot reach dist 1!)
        let c_tgt = idx(4, 2); // dist = 3 from c_arch
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_arch, 0, Unit::slot(0));
        put(&mut s, c_tgt, 1, Unit::ZOMBIE);
        // Flood all neighbors of c_tgt so no melee unit can stand adjacent to c_tgt.
        for &nb in &NEIGHBORS[c_tgt as usize] {
            if nb != NO_CELL {
                s.water |= bit(nb);
            }
        }

        let mut st = StepState::begin(&s, 7);
        assert_eq!(st.stage, Stage::Fates);
        let mut killed = false;
        while st.stage == Stage::Fates {
            let e = st.enemies[st.idx];
            let opts = st.options();
            if e == c_tgt {
                assert!(
                    opts.contains(&TARGET_KILL),
                    "range-3 archer must make TARGET_KILL legal on dist-3 enemy, got {opts:?}"
                );
                st.apply(TARGET_KILL);
                killed = true;
            } else {
                st.apply(TARGET_STAY);
            }
        }
        assert!(killed);
        assert_eq!(st.stage, Stage::Moves);

        let (combat_mask, open_combat, _, _) = st.combat_move_masks();
        assert!(
            has(combat_mask, c_arch),
            "CombatSplit must classify dist-3 lumbering archer as COMBAT"
        );
        assert!(has(open_combat, c_arch));

        let mut sp = TurnSpec::empty();
        sp.targets[c_tgt as usize] = TARGET_KILL;
        sp.targets[c_n1 as usize] = TARGET_STAY;
        let (core_combat, _, _, _) = combat_core_masks(&s, &sp);
        assert!(has(core_combat, c_arch));

        // Moving the lumbering archer away from c_arch must NOT be legal (it's the sole killer).
        while st.stage == Stage::Moves {
            let f = st.friends[st.idx];
            let opts = st.options();
            if f == c_arch {
                assert_eq!(
                    opts,
                    vec![0, MOVE_EXILE],
                    "lumbering sole killer must only stay (0) or shoot-then-exile (MOVE_EXILE)"
                );
            }
            st.apply(opts[0]);
        }
        assert_eq!(st.stage, Stage::Spawns);
        while st.stage == Stage::Spawns {
            st.apply(0);
        }
        let acts = turn_actions(&s, st.done()).expect("turn_actions must succeed for range-3 kill");
        let mut cur = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&cur, mv), "illegal move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(c_tgt).is_none());
    }

    #[test]
    fn arb_fast_spawners_and_asymmetric_25_buyable_spawns() {
        let mut defs = Vec::with_capacity(16);
        for entry in ADOPTED_CATALOG.iter().take(15) {
            defs.push(entry.def);
        }
        // 16th slot (slot 15 = Unit(17)): flying cheap unit so water-spawn filtering is tested too.
        defs.push(UnitDef::new(3, 1, 2, 2, 2, 1, false, true, false, false));
        let roster = UnitTable::from_slice(&defs);

        // P0 can buy Zombie + slots 0..10 + slot 15 (12 buyables, NOT slot 14!).
        // P1 can buy Zombie + slots 10..15.
        let mut avail0: u32 = 1 << Unit::ZOMBIE.0;
        for s_idx in 0..10u8 {
            avail0 |= 1 << Unit::slot(s_idx).0;
        }
        avail0 |= 1 << Unit::slot(15).0;
        let mut avail1: u32 = 1 << Unit::ZOMBIE.0;
        for s_idx in 10..15u8 {
            avail1 |= 1 << Unit::slot(s_idx).0;
        }

        let mut s = MinionsState::with_bid(0).with_roster(roster, [avail0, avail1]);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [20, 20];
        // Give P0 a reinforcement of slot 14 (NOT in avail0!) -> must still be spawnable!
        let reinf_only = Unit::slot(14);
        assert!(!s.can_buy(0, reinf_only));
        s.reinforcements[0][reinf_only.reinforcement_slot().unwrap()] = 1;

        // Place fast/flying spawners: CAT_SERPENT (slot 4, s2, spawn), CAT_RAT (slot 8, spawn),
        // CAT_WRAITH (slot 12, s2, fly, spawn).
        assert_eq!(roster.slot_def(4), CAT_SERPENT);
        assert_eq!(roster.slot_def(8), CAT_RAT);
        assert_eq!(roster.slot_def(12), CAT_WRAITH);

        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_serp = idx(2, 2);
        let c_serp_dst = idx(4, 2); // speed 2 move!
        let c_wraith = idx(2, 4);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_serp, 0, Unit::slot(4));
        put(&mut s, c_wraith, 0, Unit::slot(12));
        let water_hex = idx(3, 4);
        s.water |= bit(water_hex);

        let mut st = StepState::begin(&s, 19);
        while st.stage == Stage::Fates {
            st.apply(TARGET_STAY);
        }
        while st.stage == Stage::Moves {
            let f = st.friends[st.idx];
            if f == c_serp {
                let k = offset_index(c_serp, c_serp_dst).unwrap();
                st.apply(k);
            } else {
                st.apply(0);
            }
        }
        assert_eq!(st.stage, Stage::Spawns);
        // Moving Serpent (spawn=true) to (4,2) must open spawn hexes around (4,2)!
        let new_sp_hex = idx(5, 2);
        assert!(
            st.spawn_cells.contains(&new_sp_hex),
            "moving spawn=true Serpent must open spawn hex around destination"
        );
        // All-options check: >= 12 buyables + 1 reinforcement-only unit (slot 14), excluding slot 11/12/13.
        let all_opts = st.spawn_options_all();
        assert!(all_opts.len() >= 13, "expected >=13 spawn options (0 + 12 buy + 1 reinf), got {all_opts:?}");
        assert!(all_opts.contains(&reinf_only.0), "existing reinforcement outside avail[0] must be spawnable");
        assert!(all_opts.contains(&Unit::slot(15).0), "high buyable slot 15 must be offered");
        assert!(!all_opts.contains(&Unit::slot(11).0), "unavailable slot 11 without reinf must NOT be offered");

        // Water hex next to flying Wraith must offer ONLY flying units (plus 0).
        assert!(st.spawn_cells.contains(&water_hex));
        let water_opts = st.spawn_options_at(water_hex);
        assert!(water_opts.contains(&Unit::slot(15).0), "flying slot 15 must be spawnable on water");
        assert!(!water_opts.contains(&Unit::ZOMBIE.0), "ground Zombie must NOT spawn on water");

        // Spawn slot 14 (reinf-only) on land and slot 15 (high-index buy) on water, then verify turn_actions!
        let mut did_14 = false;
        let mut did_15 = false;
        while st.stage == Stage::Spawns {
            let at = st.spawn_cells[st.idx];
            let opts = st.options();
            if !did_14 && at == new_sp_hex && opts.contains(&reinf_only.0) {
                st.apply(reinf_only.0);
                did_14 = true;
            } else if !did_15 && at == water_hex && opts.contains(&Unit::slot(15).0) {
                st.apply(Unit::slot(15).0);
                did_15 = true;
            } else {
                st.apply(0);
            }
        }
        assert!(did_14 && did_15);
        let acts = turn_actions(&s, st.done()).expect("turn_actions must replay arb high-slot spawns");
        let mut cur = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&cur, mv), "illegal spawn-turn move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
    }

    #[test]
    #[should_panic(expected = "legacy sparse View::features requires canonical classic roster")]
    fn arb_legacy_view_features_panics_on_non_canonical_roster() {
        let roster = UnitTable::from_slice(&[CAT_SERPENT, CAT_RAT]);
        let mask = roster.all_buyable_mask();
        let s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        let st = StepState::begin(&s, 3);
        let v = st.view();
        let mut active = Vec::new();
        let mut scalars = [0.0f32; N_SCALARS];
        v.features(&mut active, &mut scalars);
    }
}

#[cfg(test)]
mod opt_tests {
    use std::mem::size_of;

    use playground_core::Game;

    use super::{PooledState, SparseOut, Stage, StepState, STEP_POOL, STEP_POOL_CAP};
    use crate::game::Minions;
    use crate::turn::{TurnSpec, TARGET_STAY};

    #[test]
    fn pooled_state_niche_recycle_cap_and_clone() {
        assert_eq!(size_of::<Option<PooledState>>(), size_of::<usize>());
        assert_eq!(size_of::<PooledState>(), size_of::<Box<StepState>>());
        let s = Minions::initial_state();
        let st = StepState::begin(&s, 42);
        let d0 = st.digest();
        let p1 = PooledState::new(st.clone());
        assert_eq!(p1.digest(), d0);
        let p2 = p1.clone();
        assert_eq!(p2.digest(), d0);
        let b = p2.into_box();
        assert_eq!(b.digest(), d0);
        drop(b);
        drop(p1);
        // Exceed STEP_POOL_CAP to verify excess drops cleanly without leaking or panicking.
        let mut many = Vec::with_capacity(STEP_POOL_CAP + 32);
        for _ in 0..(STEP_POOL_CAP + 32) {
            many.push(PooledState::new(st.clone()));
        }
        many.clear();
        STEP_POOL.with(|pool| assert!(pool.borrow().len() <= STEP_POOL_CAP));
        // Pooled child creation matches boxed child creation bit-for-bit.
        let e = st.enemies[st.idx];
        let c_box = st.lattice_child_at_box_same(Some(e), TARGET_STAY, st.witness(), Some(true));
        let c_pool =
            st.lattice_child_at_pooled_same(Some(e), TARGET_STAY, st.witness(), Some(true));
        assert_eq!(c_box.digest(), c_pool.digest());
    }

    #[test]
    fn lazy_begin_canonical_and_options_in_place_parity() {
        let s = Minions::initial_state();
        let eager = StepState::begin_canonical(s.clone(), false, None, 19, TurnSpec::empty(), 0);
        let mut lazy =
            StepState::begin_canonical_lazy(s.clone(), false, None, 19, TurnSpec::empty(), 0);
        assert!(lazy.is_lazy_turn());
        assert_eq!(lazy.digest(), eager.digest());
        lazy.ensure_turn_lists();
        assert!(!lazy.is_lazy_turn());
        assert_eq!(lazy.enemies, eager.enemies);
        assert_eq!(lazy.friends, eager.friends);
        assert_eq!(lazy.digest(), eager.digest());
        assert_eq!(lazy.base.base_key(), eager.base.base_key());

        // Compare `options_of_in_place` against `scratch() + options_of` across undecided vars.
        let mut cur = eager;
        for _ in 0..3 {
            if cur.stage == Stage::Terminal {
                break;
            }
            let und: Vec<u8> = cur.undecided().to_vec();
            for &h in &und {
                let mut sp_ref = SparseOut::default();
                let mut sc = cur.scratch();
                let (o_ref, w_ref) = sc.options_of(h, None, Some(&mut sp_ref));

                let mut sp_new = SparseOut::default();
                let (o_new, w_new) = cur.options_of_in_place(h, None, Some(&mut sp_new));
                assert_eq!(o_new.as_slice(), o_ref.as_slice());
                assert_eq!(w_new, w_ref);
                assert_eq!(sp_new.same, sp_ref.same);
                assert_eq!(sp_new.ed, sp_ref.ed);
                if cur.stage == Stage::Fates {
                    assert_ne!(sp_new.same & 1, 0, "fate_options must mark own fate SAME_WIT");
                }
            }
            let opts = cur.options();
            if let Some(&first) = opts.first() {
                cur.apply(first);
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod kw_tests {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::plan::{plan_realize_exile, Plan};
    use super::{
        apply_noncombat_moves_on_fc_post, attack_part_exile, attack_part_fast,
        attack_part_fast_status_bounded, combat_core_masks, dp_decide_log, exact_realize_exile,
        fill_attackers, relaxed_dp, set_dp_tl, side_bb, try_move_only_fast, turn_actions, Exact,
        FastCheck, RelaxedScratch, Stage, StepState,
    };
    use crate::bitboard::{bit, cells, Bb};
    use crate::game::{
        byte_mask, Minions, MinionsMove, MinionsState, EXHAUSTED, PHASE_ATTACK, PHASE_SPAWN,
    };
    use crate::legal::set_legal_test_override;
    use crate::map::{idx, NEIGHBORS, NO_CELL, NUM_CELLS, N};
    use crate::sat::{Fix, SatResult, TurnSat};
    use crate::turn::{
        offset_index, realize_attack, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY,
        TARGET_UNSUMMON,
    };
    use crate::units::{Unit, UnitDef, UnitTable, NUM_BUYABLE, NUM_UNITS};
    use playground_core::Game;

    fn blank_with_roster(roster: &'static UnitTable) -> MinionsState {
        let mut s = MinionsState::with_bid(0).with_roster(roster, [roster.all_buyable_mask(); 2]);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.points_to_win = 1;
        s
    }

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = if side == 0 {
            1 + u.index() as u8
        } else {
            1 + NUM_UNITS as u8 + u.index() as u8
        };
    }

    fn replay_path(base: &MinionsState, path: &[MinionsMove]) -> MinionsState {
        let mut s = base.clone();
        for mv in path {
            assert!(Minions::is_legal(&s, mv), "illegal move {mv:?} on replay");
            s = Minions::apply(&s, mv);
        }
        s
    }

    #[test]
    fn kw_flurry_split_relay_and_shallow_dp_fallthrough() {
        // 1. Flurry+blink split relay (`F` flurry 4 on `X` splits 2+2 onto E1(hp5) & E2(hp5),
        //    then blinks from X; U1(3) steps onto X to kill E1; U2(3) finishes E2).
        let flurry_blink = UnitDef::new(5, 2, 4, 2, 1, 1, false, false, false, false).with_keywords(true, true);
        let hitter3 = UnitDef::new(4, 1, 3, 2, 1, 1, false, false, false, false);
        let hp5 = UnitDef::new(5, 1, 1, 5, 1, 1, false, false, false, false);
        let sorcerer = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
        let wight = UnitDef::new(4, 1, 5, 3, 2, 2, true, false, false, false).with_keywords(true, false);
        let roster = UnitTable::from_slice(&[flurry_blink, hitter3, hp5, sorcerer, wight]);

        let mut s = blank_with_roster(roster);
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let cx = idx(3, 3);
        let ce1 = idx(4, 3);
        let ce2 = idx(3, 4);
        let cy = idx(2, 3);
        let cz = idx(2, 4);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, cx, 0, Unit::slot(0)); // flurry 4 + blink
        put(&mut s, cy, 0, Unit::slot(1)); // hitter 3
        put(&mut s, cz, 0, Unit::slot(1)); // hitter 3
        put(&mut s, ce1, 1, Unit::slot(2)); // hp 5
        put(&mut s, ce2, 1, Unit::slot(2)); // hp 5

        let mut spec = TurnSpec::empty();
        spec.targets[ce1 as usize] = TARGET_KILL;
        spec.targets[ce2 as usize] = TARGET_KILL;
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.moves[cx as usize] = MOVE_EXILE;
        spec.moves[cy as usize] = offset_index(cy, cx).unwrap();
        spec.moves[cz as usize] = 0;
        spec.moves[c_n0 as usize] = 0;

        let fated = bit(ce1) | bit(ce2) | bit(c_n1);
        let decided = bit(cx) | bit(cy) | bit(cz) | bit(c_n0);
        let ex = exact_realize_exile(&s, &spec, decided, fated, 4000, true);
        let Exact::Found(_, path) = ex else {
            panic!("exact_realize_exile must realize flurry+blink 2+2 split relay");
        };
        assert!(
            path.iter().any(|m| matches!(m, MinionsMove::AttackSplit { .. })),
            "expected AttackSplit in flurry+blink split relay path: {path:?}"
        );
        let end = replay_path(&s, &path);
        assert!(end.piece_at(ce1).is_none());
        assert!(end.piece_at(ce2).is_none());
        assert_eq!(end.reinforcements[0][Unit::slot(0).reinforcement_slot().unwrap()], 1);

        // 2. M3 regression: shallow `dp_cap = 16 < dp_max_nodes()` on overlapping flurry MUST
        //    distinguish `DpOutcome::Unsupported` from `BudgetExhausted` and fall through to
        //    `realize_attack_quiet` (exact `assign.rs` hybrid max-flow) -> `FastCheck::Realized`!
        let mut s2 = blank_with_roster(roster);
        put(&mut s2, c_n0, 0, Unit::NECROMANCER);
        put(&mut s2, c_n1, 1, Unit::NECROMANCER);
        let cw = idx(3, 3);
        let e1 = idx(4, 3);
        let e2 = idx(3, 4);
        put(&mut s2, cw, 0, Unit::slot(4)); // wight (flurry 5, rng 2, lumb)
        put(&mut s2, e1, 1, Unit::ZOMBIE); // hp 1
        put(&mut s2, e2, 1, Unit::ZOMBIE); // hp 1
        let mut sp2 = TurnSpec::empty();
        sp2.targets[e1 as usize] = TARGET_KILL;
        sp2.targets[e2 as usize] = TARGET_KILL;
        sp2.targets[c_n1 as usize] = TARGET_STAY;
        sp2.moves[cw as usize] = 0;
        sp2.moves[c_n0 as usize] = 0;

        set_dp_tl(Some(true));
        let (post_opt, status) = attack_part_fast_status_bounded(&s2, &sp2, 16);
        set_dp_tl(None);
        assert_eq!(
            status,
            FastCheck::Realized,
            "shallow dp_cap on overlapping flurry must fall through to realize_attack_quiet"
        );
        let post2 = post_opt.expect("post state");
        assert!(post2.piece_at(e1).is_none());
        assert!(post2.piece_at(e2).is_none());

        // 3. Necro-kill with flurry blocker-clear + Sorcerer `**` double-hit on enemy Necromancer!
        let mut s3 = blank_with_roster(roster);
        let ne_c = idx(4, 3);
        let blk_c = idx(3, 3);
        let sorc_c = idx(2, 3);
        let hit5_c = idx(4, 2);
        put(&mut s3, c_n0, 0, Unit::NECROMANCER);
        put(&mut s3, ne_c, 1, Unit::NECROMANCER); // def=7, persistent
        put(&mut s3, blk_c, 1, Unit::ZOMBIE); // blocks sorc_c -> blk_c
        put(&mut s3, sorc_c, 0, Unit::slot(3)); // sorcerer `**` (steps onto blk_c, hits ne_c for 2)
        put(&mut s3, hit5_c, 0, Unit::slot(4)); // wight (flurry 5, rng 2 -> 1 on blk_c + 4 on ne_c)
        put(&mut s3, idx(5, 3), 0, Unit::ZOMBIE); // +1 dmg on ne_c -> 4 + 2 + 1 = 7
        let mut sp3 = TurnSpec::empty();
        sp3.targets[ne_c as usize] = TARGET_KILL;
        sp3.targets[blk_c as usize] = TARGET_KILL;
        sp3.moves[sorc_c as usize] = offset_index(sorc_c, blk_c).unwrap();
        let ex3 = exact_realize_exile(&s3, &sp3, bit(sorc_c), bit(ne_c), 4000, true);
        let Exact::Found(_, path3) = ex3 else {
            panic!("exact_realize must realize flurry blocker-clear + `**` double-hit necro kill");
        };
        let end3 = replay_path(&s3, &path3);
        assert_eq!(end3.winner, 1, "enemy necromancer must be killed");
    }

    #[test]
    fn kw_steps_legal_on_and_off_differential_vs_turnsat() {
        let wight = UnitDef::new(4, 1, 5, 3, 2, 2, true, false, false, false).with_keywords(true, false);
        let sorcerer = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
        let horror = UnitDef::new(3, 0, 10, 6, 1, 1, false, false, false, false).with_keywords(true, true);
        let cerberus = UnitDef::new(5, 3, 2, 3, 3, 1, false, false, true, false).with_keywords(true, false);
        let skel = UnitDef::new(4, 2, 5, 2, 1, 1, false, true, true, false);
        let roster = UnitTable::from_slice(&[wight, sorcerer, horror, cerberus, skel]);
        let pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0x57E9_5D1F_F001u64);
        let mut checked = 0usize;
        let mut realized = 0usize;
        let mut rejected = 0usize;

        for pos_idx in 0..120usize {
            let mut s = blank_with_roster(roster);
            let mut used = [false; NUM_CELLS];
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            used[n0 as usize] = true;
            used[n1 as usize] = true;

            let mid = (N / 2) as u8;
            let pick = |rng: &mut ChaCha8Rng, used: &mut [bool; NUM_CELLS]| -> u8 {
                for _ in 0..200 {
                    let x = mid.saturating_sub(2).saturating_add(rng.gen_range(0..5u8)).min(N as u8 - 1);
                    let y = mid.saturating_sub(2).saturating_add(rng.gen_range(0..5u8)).min(N as u8 - 1);
                    let c = idx(x, y);
                    if !used[c as usize] {
                        used[c as usize] = true;
                        return c;
                    }
                }
                panic!("no cell");
            };
            let mut friends = Vec::new();
            for _ in 0..(2 + pos_idx % 3) {
                let c = pick(&mut rng, &mut used);
                put(&mut s, c, 0, pool[rng.gen_range(0..pool.len())]);
                friends.push(c);
            }
            let mut enemies = Vec::new();
            for _ in 0..(2 + pos_idx % 3) {
                let c = pick(&mut rng, &mut used);
                put(&mut s, c, 1, pool[rng.gen_range(0..pool.len())]);
                enemies.push(c);
            }

            let allow_exile = pos_idx % 2 == 0;
            let mut spec = TurnSpec::empty();
            let mut fated: Bb = bit(n1);
            spec.targets[n1 as usize] = TARGET_STAY;
            let mut fixes = vec![Fix::Fate { cell: n1, t: TARGET_STAY }];
            for &e in &enemies {
                let (_, eu) = s.piece_at(e).unwrap();
                let t = match rng.gen_range(0..4u8) {
                    0 => TARGET_KILL,
                    1 if !s.stats_for(1, eu).persistent => TARGET_UNSUMMON,
                    _ => TARGET_STAY,
                };
                spec.targets[e as usize] = t;
                fated |= bit(e);
                fixes.push(Fix::Fate { cell: e, t });
            }
            let decided: Bb = 0;

            let mut ts = TurnSat::new_with_exile(&s, allow_exile);
            let sat = ts.complete(&fixes);
            let sat_ok = matches!(sat, SatResult::Witness(..));

            // 1. Check `relaxed_dp` soundness (never false reject).
            if let Some(false) = relaxed_dp(&s, &spec, decided, fated, 1024) {
                assert!(!sat_ok, "relaxed_dp WRONG REJECT at pos={pos_idx}");
                rejected += 1;
            }

            // 2. Check `RelaxedScratch::check` (`STEPS_LEGAL=0` path!) soundness.
            let mut scratch = RelaxedScratch::new();
            let can_ex = fill_attackers(&s, &spec, &[], 0, 0, allow_exile, &mut scratch.atk);
            let fated_enemies = side_bb(&s, 1) & fated & !byte_mask(&spec.targets, TARGET_STAY, TARGET_STAY);
            if !scratch.check(&s, &spec, fated_enemies, can_ex) {
                assert!(!sat_ok, "RelaxedScratch::check (STEPS_LEGAL=0) WRONG REJECT at pos={pos_idx}");
                rejected += 1;
            }

            // 3. Check `plan_realize_exile` & `exact_realize_exile` under BOTH STEPS_LEGAL=1 and STEPS_LEGAL=0.
            let prev_legal = set_legal_test_override(Some(pos_idx % 2 == 0));
            set_dp_tl(Some(true));
            let plan = plan_realize_exile(&s, &spec, decided, fated, allow_exile);
            match plan {
                Plan::Found(w) => {
                    let mut log = Vec::new();
                    if let Some(Some(_)) = dp_decide_log(&s, &w, &mut log) {
                        let _ = replay_path(&s, &log);
                    } else {
                        assert!(attack_part_exile(&s, &w, allow_exile).is_some());
                    }
                    realized += 1;
                }
                Plan::Impossible => {
                    assert!(!sat_ok, "plan_realize_exile WRONG REJECT at pos={pos_idx}");
                    rejected += 1;
                }
                Plan::Unknown => {}
            }
            if pos_idx < 40 {
                match exact_realize_exile(&s, &spec, decided, fated, 800, allow_exile) {
                    Exact::Found(_, path) => {
                        let _ = replay_path(&s, &path);
                        realized += 1;
                    }
                    Exact::Impossible => {
                        assert!(!sat_ok, "exact_realize_exile WRONG REJECT at pos={pos_idx}");
                        rejected += 1;
                    }
                    Exact::Unknown => {}
                }
            }
            set_dp_tl(None);
            set_legal_test_override(prev_legal);
            checked += 1;
        }
        assert_eq!(checked, 120);
        assert!(realized >= 20, "realized={realized}");
        assert!(rejected >= 10, "rejected={rejected}");
    }

    #[test]
    fn kw_blink_same_turn_respawn_parity() {
        // Unbuyable `blink` unit (Sorcerer `**` + blink) with $0 money & 0 reinforcements:
        // blinking during attack phase MUST add +1 reinforcement across EVERY path!
        let sorcerer = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
        let roster = UnitTable::from_slice(&[sorcerer]);
        let u_blink = Unit::slot(0);
        let slot = u_blink.reinforcement_slot().unwrap();

        let mut s = blank_with_roster(roster);
        // Make `u_blink` UNBUYABLE so same-turn respawn is ONLY possible via blink reinforcement!
        s.avail = [0, 0];
        assert!(!s.can_buy(0, u_blink));
        let c_n0 = idx(1, 1);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_blink = idx(3, 3);
        let c_spawn = NEIGHBORS[c_n0 as usize]
            .iter()
            .copied()
            .find(|&h| h != NO_CELL && h != c_blink)
            .unwrap();
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_blink, 0, u_blink);

        let mut spec = TurnSpec::empty();
        spec.moves[c_n0 as usize] = 0;
        spec.moves[c_blink as usize] = MOVE_EXILE;
        spec.targets[c_n1 as usize] = TARGET_STAY;

        // 1. `Minions::apply` (Exile + EndPhase)
        let s_ex = Minions::apply(&s, &MinionsMove::Exile { at: c_blink });
        let s_apply = Minions::apply(&s_ex, &MinionsMove::EndPhase);
        assert_eq!(s_apply.reinforcements[0][slot], 1);
        assert_eq!(s_apply.phase, PHASE_SPAWN);

        // 2. `realize_attack` (`attack_part`)
        let s_real = realize_attack(&s, &spec).next;
        assert_eq!(s_real.reinforcements[0][slot], 1);
        assert_eq!(s_real.cells, s_apply.cells);

        // 3. `attack_part_fast`
        let s_fast = attack_part_fast(&s, &spec).expect("attack_part_fast");
        assert_eq!(s_fast.reinforcements[0][slot], 1);
        assert_eq!(s_fast.cells, s_apply.cells);

        // 4. `try_move_only_fast`
        let s_mof = try_move_only_fast(&s, &spec)
            .expect("move_only_fast applicable")
            .expect("move_only_fast realizable");
        assert_eq!(s_mof.reinforcements[0][slot], 1);
        assert_eq!(s_mof.cells, s_apply.cells);

        // 5. `apply_noncombat_moves_on_fc_post`
        let (combat_mask, ccd, se, hnk) = combat_core_masks(&s, &spec);
        assert!(!hnk);
        let mut fc_spec = spec;
        for f in cells(side_bb(&s, 0) & !combat_mask) {
            fc_spec.moves[f as usize] = 0;
        }
        let fc_post = attack_part_fast(&s, &fc_spec).expect("fc_post");
        assert_eq!(fc_post.reinforcements[0][slot], 0);
        let s_nc = apply_noncombat_moves_on_fc_post(&s, &fc_post, &spec, combat_mask, ccd, se)
            .expect("nc_fast_post");
        assert_eq!(s_nc.reinforcements[0][slot], 1);
        assert_eq!(s_nc.cells, s_apply.cells);

        // 6. `StepState::view()` in Stage::Moves after deciding `MOVE_EXILE` AND full Stage::Spawns respawn!
        let mut st = StepState::begin(&s, 11);
        assert_eq!(st.stage, Stage::Fates);
        st.apply(TARGET_STAY);
        assert_eq!(st.stage, Stage::Moves);
        let mut saw_view_reinf = false;
        while st.stage == Stage::Moves {
            let cur = st.friends[st.idx];
            if cur == c_blink {
                assert!(st.options().contains(&MOVE_EXILE));
                st.apply(MOVE_EXILE);
                if st.stage == Stage::Moves {
                    let v = st.view();
                    assert_eq!(
                        v.board.reinforcements[0][slot], 1,
                        "StepState::view() must include blinked reinforcement immediately"
                    );
                    saw_view_reinf = true;
                }
            } else {
                st.apply(0);
            }
        }
        assert_eq!(st.stage, Stage::Spawns);
        assert!(
            saw_view_reinf || st.view().board.reinforcements[0][slot] == 1,
            "StepState::view() must reflect blinked reinforcement"
        );
        let mut respawned = false;
        while st.stage == Stage::Spawns {
            let cur = st.spawn_cells[st.idx];
            let opts = st.options();
            if cur == c_spawn {
                assert!(
                    opts.contains(&(u_blink.index() as u8)),
                    "Stage::Spawns must offer same-turn respawn of blinked unbuyable unit: opts={opts:?}"
                );
                st.apply(u_blink.index() as u8);
                respawned = true;
            } else {
                st.apply(0);
            }
        }
        assert!(respawned);
        assert!(st.flipped, "finishing spawns should advance to next turn");
        let acts = turn_actions(&s, st.done()).expect("turn_actions for blink+respawn");
        let end = replay_path(&s, &acts);
        assert_eq!(end.reinforcements[0][slot], 0);
        assert!(acts.iter().any(|m| matches!(m, MinionsMove::Exile { at } if *at == c_blink)));
        assert!(acts.iter().any(|m| matches!(m, MinionsMove::Spawn { unit, at } if *unit == u_blink && *at == c_spawn)));

        // 7. Exhausted blink unit (`pstate = EXHAUSTED`): blinking MUST NOT return to reinforcements!
        let mut s_exh = s.clone();
        s_exh.pstate[c_blink as usize] = EXHAUSTED;
        let mut tmp_exh = s_exh.clone();
        tmp_exh.exile_cell_in_place(c_blink);
        assert_eq!(tmp_exh.reinforcements[0][slot], 0);
        if s_exh.can_exile_piece(c_blink) {
            let mof_exh = try_move_only_fast(&s_exh, &spec).unwrap().unwrap();
            assert_eq!(mof_exh.reinforcements[0][slot], 0);
            let fc_exh = attack_part_fast(&s_exh, &fc_spec).unwrap();
            let nc_exh = apply_noncombat_moves_on_fc_post(&s_exh, &fc_exh, &spec, combat_mask, ccd, se).unwrap();
            assert_eq!(nc_exh.reinforcements[0][slot], 0);
        }
    }
}

#[cfg(test)]
mod t1_p0_multi_tests {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::plan::{plan_realize_exile, Plan};
    use super::{
        attack_part_exile, combat_core_masks, dp_realize_outcome_bounded, exact_sat_fallback_count,
        fill_attackers, finish_moves_fail_count, kill_targets, positions, positions_exists,
        set_dp_tl, DpOutcome, RelaxedScratch, Stage, StepState,
    };
    use crate::bitboard::{bit, cells, has, Bb};
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::legal::{check_exile as legal_check_exile, set_legal_test_override};
    use crate::map::{idx, NUM_CELLS, N};
    use crate::sat::{Fix, SatResult, TurnSat};
    use crate::turn::{
        move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, NO_MOVE, TARGET_KILL, TARGET_STAY,
        TARGET_UNSUMMON,
    };
    use crate::units::{Unit, UnitDef, UnitTable, NUM_UNITS};
    use playground_core::Game;

    fn blank_with_roster(roster: &'static UnitTable) -> MinionsState {
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0).with_roster(roster, [avail, avail]);
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.cells.fill(0);
        s.pstate.fill(0);
        s.money = [10, 10];
        s.reinforcements = [[0; NUM_UNITS - 1]; 2];
        s
    }

    fn put(s: &mut MinionsState, cell: u8, side: u8, u: Unit) {
        s.cells[cell as usize] = encode_cell(side, u);
        s.pstate[cell as usize] = 0;
    }

    fn replay_legal(base: &MinionsState, path: &[MinionsMove]) -> MinionsState {
        let mut s = base.clone();
        for mv in path {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal move {mv:?} during replay"
            );
            s = Minions::apply(&s, mv);
        }
        s
    }

    /// Root Cause #1 minimal reproducer (`#1377`):
    /// Row 4: `Z(b) L(c, spd=1, rng=2) Z(d, lumb=true, spd=1, rng=1) ~(e) b(f)`.
    /// Target: `E:f = KILL`. When `L(c)` chooses `MOVE_EXILE`, `Z(d)` MUST be promoted into
    /// `combat` by both `combat_move_masks` and `combat_core_masks`, and `Z(d) -> STAY` MUST be
    /// rejected (matching `TurnSat = Refuted`).
    #[test]
    fn root_cause_1_combat_split_exile_range2_promotes_atk_hexes() {
        // slot(0): Lich (spd=1, rng=2, atk=2, def=2)
        let lich = UnitDef::new(5, 2, 2, 2, 1, 2, false, false, false, false);
        // slot(1): Lumbering melee unit (spd=1, rng=1, atk=2, def=2, lumbering=true)
        let lumb = UnitDef::new(4, 1, 2, 2, 1, 1, true, false, false, false);
        // slot(2): Enemy target (def=2, non-persistent)
        let brute = UnitDef::new(4, 1, 2, 2, 1, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[lich, lumb, brute]);
        let u_lich = Unit::slot(0);
        let u_lumb = Unit::slot(1);
        let u_brute = Unit::slot(2);

        let mut s = blank_with_roster(roster);
        let n0 = idx(0, 0);
        let n1 = idx(N as u8 - 1, N as u8 - 1);
        let row = 4u8;
        let cb = idx(1, row);
        let cc = idx(2, row);
        let cd = idx(3, row);
        let cf = idx(5, row);
        put(&mut s, n0, 0, Unit::NECROMANCER);
        put(&mut s, n1, 1, Unit::NECROMANCER);
        put(&mut s, cb, 0, Unit::ZOMBIE);
        put(&mut s, cc, 0, u_lich);
        put(&mut s, cd, 0, u_lumb);
        put(&mut s, cf, 1, u_brute);

        // Verify TurnSat says E:f=KILL, L:c->EXILE, Z:d->STAY is UNSAT, while L:c->EXILE alone is SAT.
        let mut ts = TurnSat::new_with_exile(&s, true);
        let sat_exile = ts.complete(&[
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: cf,
                t: TARGET_KILL,
            },
            Fix::Move {
                cell: cc,
                k: MOVE_EXILE,
            },
        ]);
        assert!(
            matches!(sat_exile, SatResult::Witness(..)),
            "L(c)->EXILE with Z(d) vacating must be SAT"
        );
        let sat_stay = ts.complete(&[
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: cf,
                t: TARGET_KILL,
            },
            Fix::Move {
                cell: cc,
                k: MOVE_EXILE,
            },
            Fix::Move { cell: cd, k: 0 },
        ]);
        assert!(
            matches!(sat_stay, SatResult::Refuted(_)),
            "L(c)->EXILE with Z(d)->STAY must be UNSAT"
        );

        // Check `combat_move_masks`: after deciding E:f=KILL, E:n1=STAY, and L(c)=MOVE_EXILE,
        // Z(d) MUST be promoted into `combat` (so `open_combat` includes `cd`!).
        let mut st = StepState::begin(&s, 1);
        st.allow_exile = true;
        while st.stage == Stage::Fates {
            let e = st.enemies[st.idx];
            let choice = if e == cf { TARGET_KILL } else { TARGET_STAY };
            st.apply(choice);
        }
        assert_eq!(st.stage, Stage::Moves);
        // Move `cc` to current slot so we decide L(c) = MOVE_EXILE first.
        st = st.with_next(cc);
        st.apply(MOVE_EXILE);
        assert_eq!(st.stage, Stage::Moves);
        let (combat, open_combat, _, _) = st.combat_move_masks();
        assert!(
            has(combat, cd),
            "combat_move_masks must promote Z(d) into combat when ranged L(c) chooses MOVE_EXILE"
        );
        assert!(
            has(open_combat, cd),
            "open_combat must still contain undecided Z(d) so nc_fast_ok stays false"
        );

        // Check `combat_core_masks` on complete spec with L(c)=MOVE_EXILE.
        let mut sp = TurnSpec::empty();
        sp.targets[n1 as usize] = TARGET_STAY;
        sp.targets[cf as usize] = TARGET_KILL;
        sp.moves[cc as usize] = MOVE_EXILE;
        sp.moves[cd as usize] = offset_index(cd, idx(3, row - 1)).unwrap();
        let (core_combat, _, _, _) = combat_core_masks(&s, &sp);
        assert!(
            has(core_combat, cd),
            "combat_core_masks must include Z(d) when ranged L(c) has MOVE_EXILE"
        );

        // Check that `StepState` rejects Z(d) -> STAY (`0`) at `cd`!
        let mut st_d = st.with_next(cd);
        let opts_d = st_d.options().to_vec();
        assert!(
            !opts_d.contains(&0),
            "Z(d) must NOT be offered STAY (0) after L(c)=MOVE_EXILE: opts={opts_d:?}"
        );
        // Applying any offered move for remaining friends must succeed with 0 finish_moves fails.
        let fails_before = finish_moves_fail_count();
        for &opt in &opts_d {
            let mut cur = st_d.child(opt);
            while cur.stage == Stage::Moves {
                let first = cur.options()[0];
                cur = cur.child(first);
            }
            assert!(!cur.is_invalid(), "offered move led to invalid StepState");
        }
        assert_eq!(finish_moves_fail_count(), fails_before);
    }

    /// Root Cause #2 & Lean-identified Counterexamples A and B (`#1377` / `#1385`):
    /// Verify pure DP (`dp_realize_outcome_bounded`), `plan_realize_exile`, `legal_check_exile`,
    /// `positions_exists`, and `positions` handle single & multi overlapping flurries + `**`
    /// with 0 false rejects, 0 false accepts, and 0 `EXACT_SAT_FALLBACK` hits.
    #[test]
    fn multi_attacker_counterexamples_a_b_and_combat_exile_split() {
        // slot(0): Flurry-4 (cap=4, spd=1, rng=1)
        let fl4 = UnitDef::new(5, 2, 4, 3, 1, 1, false, false, false, false).with_keywords(true, false);
        // slot(1): Flurry-2 (cap=2, spd=1, rng=1)
        let fl2 = UnitDef::new(4, 1, 2, 2, 1, 1, false, false, false, false).with_keywords(true, false);
        // slot(2): Flurry-3 (cap=3, spd=1, rng=1)
        let fl3 = UnitDef::new(5, 2, 3, 3, 1, 1, false, false, false, false).with_keywords(true, false);
        // slot(3): Single-2 (dmg=2, spd=1, rng=1)
        let s2 = UnitDef::new(3, 1, 2, 2, 1, 1, false, false, false, false);
        // slot(4): Tank-4 (def=4, persistent=true)
        let t4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, true, false, false);
        // slot(5): Tank-3 (def=3, persistent=true)
        let t3 = UnitDef::new(4, 1, 1, 3, 1, 1, false, true, false, false);
        // slot(6): Tank-5 (def=5, persistent=true)
        let t5 = UnitDef::new(5, 1, 1, 5, 1, 1, false, true, false, false);
        // slot(7): Sorcerer `**` (Unsummon(2), spd=1, rng=2)
        let sorc = UnitDef::new_unsummon_k(5, 2, 2, 3, 1, 2, false, false, false, false, true);
        let roster = UnitTable::from_slice(&[fl4, fl2, fl3, s2, t4, t3, t5, sorc]);

        let sat_before = exact_sat_fallback_count();

        // --- Counterexample A: F(flurry=4) hits {e1(4), e2(4)}, N1(2) hits e1, N2(2) hits e2 ---
        {
            let mut s = blank_with_roster(roster);
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            let cf = idx(3, 3);
            let e1 = idx(4, 3);
            let e2 = idx(3, 4);
            let cn1 = idx(5, 3);
            let cn2 = idx(3, 5);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            put(&mut s, cf, 0, Unit::slot(0));
            put(&mut s, cn1, 0, Unit::slot(3));
            put(&mut s, cn2, 0, Unit::slot(3));
            put(&mut s, e1, 1, Unit::slot(4)); // def=4
            put(&mut s, e2, 1, Unit::slot(4)); // def=4

            let mut sp = TurnSpec::empty();
            sp.targets[n1 as usize] = TARGET_STAY;
            sp.targets[e1 as usize] = TARGET_KILL;
            sp.targets[e2 as usize] = TARGET_KILL;

            // Pure DP on complete declaration (all stay):
            let mut log = Vec::new();
            let dp_res = dp_realize_outcome_bounded(&s, &sp, 4096, &mut log);
            assert!(
                matches!(dp_res, DpOutcome::Realized(_)),
                "Counterexample A must be realized by pure DP"
            );
            let end = replay_legal(&s, &log);
            assert!(end.piece_at(e1).is_none() && end.piece_at(e2).is_none());

            // Plan search on partial declaration (fates decided, moves open):
            let fated = bit(n1) | bit(e1) | bit(e2);
            let plan = plan_realize_exile(&s, &sp, 0, fated, true);
            assert!(
                matches!(plan, Plan::Found(_)),
                "Counterexample A must be Found by plan_realize_exile"
            );

            // legal::check_exile on complete declaration:
            let lc = legal_check_exile(&s, &sp, &[n1, e1, e2], &[n0, cf, cn1, cn2], true);
            assert!(
                matches!(lc, Some(Ok(_))),
                "Counterexample A must be Accepted by legal::check_exile"
            );

            // Now make it impossible: e1(def=5), e2(def=4) -> total 9 > 4+2+2=8.
            put(&mut s, e1, 1, Unit::slot(6)); // def=5
            log.clear();
            let dp_imp = dp_realize_outcome_bounded(&s, &sp, 4096, &mut log);
            assert!(
                matches!(dp_imp, DpOutcome::Impossible),
                "Impossible Counterexample A must be proved Impossible by pure DP"
            );
            // Fix all movers so they can't move onto extra hexes:
            let plan_imp = plan_realize_exile(&s, &sp, bit(n0) | bit(cf) | bit(cn1) | bit(cn2), fated, true);
            assert!(
                matches!(plan_imp, Plan::Impossible),
                "Impossible Counterexample A must be Plan::Impossible (NOT Unknown!)"
            );
        }

        // --- Counterexample B: F1(flurry=2) hits {e1(3), e2(1)}, F2(flurry=3) hits {e1(3), e3(1)} ---
        {
            let mut s = blank_with_roster(roster);
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            let e1 = idx(3, 3);
            let f1 = idx(2, 3);
            let f2 = idx(4, 3);
            let e2 = idx(1, 3);
            let e3 = idx(5, 3);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            put(&mut s, f1, 0, Unit::slot(1)); // flurry=2
            put(&mut s, f2, 0, Unit::slot(2)); // flurry=3
            put(&mut s, e1, 1, Unit::slot(5)); // def=3
            put(&mut s, e2, 1, Unit::ZOMBIE); // def=1
            put(&mut s, e3, 1, Unit::ZOMBIE); // def=1

            let mut sp = TurnSpec::empty();
            sp.targets[n1 as usize] = TARGET_STAY;
            sp.targets[e1 as usize] = TARGET_KILL;
            sp.targets[e2 as usize] = TARGET_KILL;
            sp.targets[e3 as usize] = TARGET_KILL;

            let mut log = Vec::new();
            let dp_res = dp_realize_outcome_bounded(&s, &sp, 4096, &mut log);
            assert!(
                matches!(dp_res, DpOutcome::Realized(_)),
                "Counterexample B (2 overlapping flurries splitting e1) must be realized by pure DP"
            );
            let end = replay_legal(&s, &log);
            assert!(
                end.piece_at(e1).is_none()
                    && end.piece_at(e2).is_none()
                    && end.piece_at(e3).is_none()
            );

            let dec = bit(n0) | bit(f1) | bit(f2);
            let fated = bit(n1) | bit(e1) | bit(e2) | bit(e3);
            let plan = plan_realize_exile(&s, &sp, dec, fated, false);
            assert!(
                matches!(plan, Plan::Found(_)),
                "Counterexample B must be Found by plan_realize_exile"
            );

            // Make e2 def=3 (need 3+3+1=7 > 2+3=5): must prove Impossible!
            put(&mut s, e2, 1, Unit::slot(5));
            log.clear();
            let dp_imp = dp_realize_outcome_bounded(&s, &sp, 4096, &mut log);
            assert!(
                matches!(dp_imp, DpOutcome::Impossible),
                "Impossible Counterexample B must be proved Impossible by pure DP"
            );
            let plan_imp = plan_realize_exile(&s, &sp, dec, fated, false);
            assert!(
                matches!(plan_imp, Plan::Impossible),
                "Impossible Counterexample B must be Plan::Impossible (NOT Unknown!)"
            );
        }

        // --- Combat-exiled multi-attacker (`flurry` & `**` Sorcerer) hitting 2 targets then exiling ---
        {
            let mut s = blank_with_roster(roster);
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            let cs = idx(2, 3);
            let e1 = idx(4, 3);
            let e2 = idx(3, 4);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            put(&mut s, cs, 0, Unit::slot(7)); // Sorcerer `**` rng=2, spd=1
            put(&mut s, e1, 1, Unit::slot(3)); // non-persistent
            put(&mut s, e2, 1, Unit::slot(3)); // non-persistent

            let mut sp = TurnSpec::empty();
            sp.targets[n1 as usize] = TARGET_STAY;
            sp.targets[e1 as usize] = TARGET_UNSUMMON;
            sp.targets[e2 as usize] = TARGET_UNSUMMON;
            sp.moves[cs as usize] = MOVE_EXILE;

            let mut log = Vec::new();
            let dp_res = dp_realize_outcome_bounded(&s, &sp, 4096, &mut log);
            assert!(
                matches!(dp_res, DpOutcome::Realized(_)),
                "Combat-exiled Sorcerer `**` bouncing 2 enemies then exiling must be realized by pure DP"
            );
            let end = replay_legal(&s, &log);
            assert!(
                end.piece_at(cs).is_none()
                    && end.piece_at(e1).is_none()
                    && end.piece_at(e2).is_none()
            );

            let lc = legal_check_exile(&s, &sp, &[n1, e1, e2], &[n0, cs], true);
            assert!(
                matches!(lc, Some(Ok(_))),
                "Combat-exiled Sorcerer `**` must be Accepted by legal::check_exile"
            );
        }

        // Verify none of these multi-attacker cases ever needed the TurnSat fallback.
        assert_eq!(exact_sat_fallback_count(), sat_before);
    }

    /// Comprehensive differential fuzz vs `TurnSat` with `allow_exile=true/false`, `range=1..=3`,
    /// `flurry`, `Unsummon(2)`, and `lumbering`:
    /// verifies 0 false rejects & 0 false accepts across `plan_realize_exile`,
    /// `dp_realize_outcome_bounded`, `legal_check_exile`, `positions_exists` / `positions`,
    /// and `combat_move_masks` (`nc_fast_ok` soundness).
    #[test]
    fn differential_multi_range_exile_vs_turnsat() {
        let horror = UnitDef::new(5, 2, 5, 4, 1, 1, false, false, false, false).with_keywords(true, false);
        let cerb = UnitDef::new(4, 2, 3, 3, 2, 1, false, false, true, false).with_keywords(true, false);
        let sorc = UnitDef::new_unsummon_k(5, 2, 2, 3, 1, 2, false, false, false, false, true);
        let archer = UnitDef::new(4, 1, 2, 2, 1, 3, false, false, false, false);
        let lumb = UnitDef::new(4, 1, 3, 3, 1, 1, true, false, false, false);
        let skel = UnitDef::new(4, 2, 2, 3, 1, 1, false, true, false, false);
        let roster = UnitTable::from_slice(&[horror, cerb, sorc, archer, lumb, skel]);
        let pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0x7100_9011_D1FFu64);
        let mut partial_checked = 0usize;
        let mut complete_checked = 0usize;
        let mut plan_found = 0usize;
        let mut plan_imp = 0usize;
        let mut dp_real = 0usize;
        let mut dp_imp = 0usize;
        let mut combat_split_checked = 0usize;

        for pos_idx in 0..100usize {
            let mut s = blank_with_roster(roster);
            let mut used = [false; NUM_CELLS];
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            used[n0 as usize] = true;
            used[n1 as usize] = true;

            let mid = (N / 2) as u8;
            let pick = |rng: &mut ChaCha8Rng, used: &mut [bool; NUM_CELLS]| -> u8 {
                for _ in 0..200 {
                    let x = mid
                        .saturating_sub(2)
                        .saturating_add(rng.gen_range(0..5u8))
                        .min(N as u8 - 1);
                    let y = mid
                        .saturating_sub(2)
                        .saturating_add(rng.gen_range(0..5u8))
                        .min(N as u8 - 1);
                    let c = idx(x, y);
                    if !used[c as usize] {
                        used[c as usize] = true;
                        return c;
                    }
                }
                panic!("no cell");
            };

            let mut friends = vec![n0];
            for _ in 0..(2 + pos_idx % 3) {
                let c = pick(&mut rng, &mut used);
                put(&mut s, c, 0, pool[rng.gen_range(0..pool.len())]);
                friends.push(c);
            }
            let mut enemies = Vec::new();
            for _ in 0..(2 + pos_idx % 3) {
                let c = pick(&mut rng, &mut used);
                put(&mut s, c, 1, pool[rng.gen_range(0..pool.len())]);
                enemies.push(c);
            }

            let allow_exile = pos_idx % 3 != 0;
            let mut spec = TurnSpec::empty();
            let mut fated: Bb = bit(n1);
            spec.targets[n1 as usize] = TARGET_STAY;
            let mut fated_vec = vec![n1];
            let mut fixes = vec![Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            }];
            for &e in &enemies {
                let (_, eu) = s.piece_at(e).unwrap();
                let t = match rng.gen_range(0..4u8) {
                    0 => TARGET_KILL,
                    1 if !s.stats_for(1, eu).persistent => TARGET_UNSUMMON,
                    _ => TARGET_STAY,
                };
                spec.targets[e as usize] = t;
                fated |= bit(e);
                fated_vec.push(e);
                fixes.push(Fix::Fate { cell: e, t });
            }

            // Decide 0..=2 friends' moves (including MOVE_EXILE when allow_exile).
            let mut decided: Bb = 0;
            let mut moved_vec: Vec<u8> = Vec::new();
            let n_dec = rng.gen_range(0..=friends.len().min(3));
            for &f in friends.iter().skip(1).take(n_dec) {
                let (_, fu) = s.piece_at(f).unwrap();
                let k = if allow_exile && !s.stats_for(0, fu).necromancer && rng.gen_range(0..3u8) == 0 {
                    MOVE_EXILE
                } else {
                    0
                };
                spec.moves[f as usize] = k;
                decided |= bit(f);
                moved_vec.push(f);
                fixes.push(Fix::Move { cell: f, k });
            }

            let mut ts = TurnSat::new_with_exile(&s, allow_exile);
            let sat = ts.complete(&fixes);
            let sat_wit = match sat {
                SatResult::Witness(w, _) => Some(w),
                SatResult::Refuted(_) => None,
                SatResult::Unknown => continue,
            };
            let sat_ok = sat_wit.is_some();
            partial_checked += 1;

            // 1. Check `plan_realize_exile` vs TurnSat.
            let prev_legal = set_legal_test_override(Some(true));
            set_dp_tl(Some(true));
            match plan_realize_exile(&s, &spec, decided, fated, allow_exile) {
                Plan::Found(w) => {
                    assert!(sat_ok, "plan_realize_exile FALSE ACCEPT at pos={pos_idx}");
                    assert!(
                        attack_part_exile(&s, &w, allow_exile).is_some(),
                        "plan_realize_exile witness failed attack_part_exile at pos={pos_idx}"
                    );
                    plan_found += 1;
                }
                Plan::Impossible => {
                    assert!(!sat_ok, "plan_realize_exile FALSE REJECT at pos={pos_idx}");
                    plan_imp += 1;
                }
                Plan::Unknown => {}
            }

            // 2. Check `legal_check_exile` vs TurnSat.
            match legal_check_exile(&s, &spec, &fated_vec, &moved_vec, allow_exile) {
                Some(Ok((_, path))) => {
                    assert!(sat_ok, "legal_check_exile FALSE ACCEPT at pos={pos_idx}");
                    let _ = replay_legal(&s, &path);
                }
                Some(Err(reason)) => {
                    assert!(
                        !sat_ok,
                        "legal_check_exile FALSE REJECT ({reason:?}) at pos={pos_idx}"
                    );
                }
                None => {}
            }

            // 3. Check `positions_exists` & `positions` parity and soundness.
            let mut scratch = RelaxedScratch::new();
            let can_ex = fill_attackers(&s, &spec, &moved_vec, 0, 0, allow_exile, &mut scratch.atk);
            if let Some(tgts) = kill_targets(&s, &spec, &scratch.atk) {
                let mut b1 = 2000u32;
                let mut b2 = 2000u32;
                let p1 = positions_exists(&s, &tgts, &scratch.atk, can_ex, &mut b1);
                let p2 = positions(&s, &tgts, &scratch.atk, can_ex, &mut b2, &mut |_| true);
                if p1 == Some(false) {
                    assert!(!sat_ok, "positions_exists FALSE REJECT at pos={pos_idx}");
                }
                if let (Some(a), Some(b)) = (p1, p2) {
                    assert_eq!(a, b, "positions_exists vs positions parity mismatch at pos={pos_idx}");
                }
            }

            // 4. Check `dp_realize_outcome_bounded` on complete declarations (both SAT witness and mutated UNSAT).
            if let Some(w) = sat_wit {
                let mut log = Vec::new();
                match dp_realize_outcome_bounded(&s, &w, 4096, &mut log) {
                    DpOutcome::Realized(_) => {
                        let _ = replay_legal(&s, &log);
                        dp_real += 1;
                    }
                    DpOutcome::Impossible => {
                        panic!("dp_realize_outcome_bounded FALSE REJECT on TurnSat witness at pos={pos_idx}");
                    }
                    DpOutcome::Unsupported | DpOutcome::BudgetExhausted => {}
                }
                complete_checked += 1;

                // Test `combat_move_masks` soundness on a Stage::Moves prefix of `w`.
                let mut st = StepState::begin(&s, pos_idx as u64);
                st.allow_exile = allow_exile;
                for &e in &st.enemies {
                    st.spec.targets[e as usize] = w.targets[e as usize];
                }
                st.stage = Stage::Moves;
                st.idx = 0;
                st.claimed = 0;
                for _ in 0..st.friends.len() {
                    let (_, open_combat, committed_dests, undecided_bb) = st.combat_move_masks();
                    if open_combat == 0 && (committed_dests & undecided_bb) == 0 && undecided_bb != 0
                    {
                        let mut nc_fixes = Vec::new();
                        for &e in &st.enemies {
                            nc_fixes.push(Fix::Fate {
                                cell: e,
                                t: st.spec.targets[e as usize],
                            });
                        }
                        for &f in &st.friends[..st.idx] {
                            let k = match st.spec.moves[f as usize] {
                                NO_MOVE => 0,
                                k => k,
                            };
                            nc_fixes.push(Fix::Move { cell: f, k });
                        }
                        for f in cells(undecided_bb) {
                            nc_fixes.push(Fix::Move { cell: f, k: 0 });
                        }
                        let r_nc = ts.complete(&nc_fixes);
                        assert!(
                            matches!(r_nc, SatResult::Witness(..)),
                            "combat_move_masks UNSOUND nc_fast_ok at pos={pos_idx} (allow_exile={allow_exile})"
                        );
                        combat_split_checked += 1;
                        break;
                    }
                    let f = st.friends[st.idx];
                    let k = match w.moves[f as usize] {
                        NO_MOVE => 0,
                        k => k,
                    };
                    st.spec.moves[f as usize] = k;
                    if k != MOVE_EXILE {
                        if let Some(d) = move_dest_opt(f as usize, k) {
                            if d as u8 != f {
                                st.claimed |= bit(d as u8);
                            }
                        }
                    }
                    st.idx += 1;
                }

                // Mutate one non-staying enemy or friend move to also test DP on UNSAT complete specs.
                let mut w_mut = w;
                let mut mfixes = Vec::new();
                if let Some(&e_stay) = enemies.iter().find(|&&e| w.targets[e as usize] == TARGET_STAY) {
                    w_mut.targets[e_stay as usize] = TARGET_KILL;
                    for &e in &fated_vec {
                        mfixes.push(Fix::Fate {
                            cell: e,
                            t: w_mut.targets[e as usize],
                        });
                    }
                    for &f in &friends {
                        let k = match w_mut.moves[f as usize] {
                            NO_MOVE => 0,
                            k => k,
                        };
                        mfixes.push(Fix::Move { cell: f, k });
                    }
                    if let Ok(mut_sat) = match ts.complete(&mfixes) {
                        SatResult::Witness(..) => Ok(true),
                        SatResult::Refuted(_) => Ok(false),
                        SatResult::Unknown => Err(()),
                    } {
                        log.clear();
                        match dp_realize_outcome_bounded(&s, &w_mut, 4096, &mut log) {
                            DpOutcome::Realized(_) => {
                                assert!(
                                    mut_sat,
                                    "dp_realize_outcome_bounded FALSE ACCEPT at pos={pos_idx}"
                                );
                                let _ = replay_legal(&s, &log);
                            }
                            DpOutcome::Impossible => {
                                assert!(
                                    !mut_sat,
                                    "dp_realize_outcome_bounded FALSE REJECT on mutated spec at pos={pos_idx}"
                                );
                                dp_imp += 1;
                            }
                            DpOutcome::Unsupported | DpOutcome::BudgetExhausted => {}
                        }
                    }
                }
            }

            set_dp_tl(None);
            set_legal_test_override(prev_legal);
        }

        assert!(partial_checked >= 80, "checked={partial_checked}");
        assert!(complete_checked >= 20, "complete_checked={complete_checked}");
        assert!(plan_found > 0 && plan_imp > 0, "plan_found={plan_found} plan_imp={plan_imp}");
        assert!(dp_real > 0 && dp_imp > 0, "dp_real={dp_real} dp_imp={dp_imp}");
        assert!(combat_split_checked > 0, "combat_split_checked={combat_split_checked}");
    }
}

#[cfg(test)]
mod necro_variant_tests {
    use playground_core::Game;

    use super::{
        dp_realize_outcome_bounded, exact_realize, fill_attackers, kill_targets, positions,
        positions_exists, DpOutcome, Exact, Stage, StepState,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, Minions, MinionsState};
    use crate::map::idx;
    use crate::turn::{TurnSpec, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON};
    use crate::units::{
        NecroSpec, Unit, NECRO_BASIC, NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED,
        NUM_BUYABLE,
    };

    fn blank_necro(necros: [NecroSpec; 2]) -> MinionsState {
        let mut s = MinionsState::default().with_necros(necros);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.turn = 2;
        s.spawn_locked = false;
        s
    }

    #[test]
    fn steps_ranged_necro_on_range_1_roster_max_range_and_positions_parity() {
        let mut s = blank_necro([NECRO_RANGED, NECRO_BASIC]);
        assert_eq!(s.roster.max_range, 1);
        assert_eq!(s.max_range(), 2);

        let n0 = idx(1, 2);
        let z_d2 = idx(3, 2); // distance 2 from n0
        let n1 = idx(5, 5);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[z_d2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        // 1. exact_realize & dp_realize must find range-2 attack from n0 without moving.
        let mut sp = TurnSpec::empty();
        sp.moves[n0 as usize] = 0; // stay at n0
        sp.targets[z_d2 as usize] = TARGET_UNSUMMON;
        sp.targets[n1 as usize] = TARGET_STAY;
        let Exact::Found(_, acts) = exact_realize(&s, &sp, bit(n0), bit(z_d2) | bit(n1), 2000)
        else {
            panic!("exact_realize must realize Ranged Necro range-2 unsummon on range-1 roster");
        };
        let mut cur = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&cur, mv));
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.piece_at(z_d2), None);
        assert_eq!(cur.reinforcements[1][0], 1);

        let mut dp_log = Vec::new();
        assert!(
            matches!(
                dp_realize_outcome_bounded(&s, &sp, 2000, &mut dp_log),
                DpOutcome::Realized(_)
            ),
            "dp_realize must realize Ranged Necro range-2 unsummon"
        );

        // 2. positions_exists & positions (`N2`) must accept Ranged Necro at distance 2.
        let mut atk = Vec::new();
        fill_attackers(&s, &sp, &[n0], 0, 0, false, &mut atk);
        let tgts = kill_targets(&s, &sp, &atk).expect("Ranged Necro reaches z_d2");
        let (mut b1, mut b2) = (2000u32, 2000u32);
        assert_eq!(positions_exists(&s, &tgts, &atk, 0, &mut b1), Some(true));
        assert_eq!(positions(&s, &tgts, &atk, 0, &mut b2, &mut |_| true), Some(true));

        // 3. StepState option generator offers TARGET_UNSUMMON for z_d2.
        let mut cur_st = StepState::begin(&s, 1);
        assert_eq!(cur_st.stage, Stage::Fates);
        let mut saw_unsummon = false;
        while cur_st.stage == Stage::Fates {
            let cell = cur_st.undecided()[0];
            let opts = cur_st.options();
            if cell == z_d2 {
                saw_unsummon = opts.contains(&TARGET_UNSUMMON);
            }
            cur_st = cur_st.child(TARGET_STAY);
        }
        assert!(saw_unsummon, "StepState must offer TARGET_UNSUMMON for distance-2 Zombie with Ranged Necro");
    }

    #[test]
    fn steps_flurry_necro_overlapping_multi_targets_and_flying() {
        let mut s = blank_necro([NECRO_FLURRY, NECRO_BASIC]);
        let n0 = idx(2, 2);
        let w = idx(3, 2);
        let (e1, e2, e3) = (idx(4, 2), idx(3, 3), idx(3, 1));
        s.water = bit(w);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[e1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[e2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[e3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp = TurnSpec::empty();
        sp.targets[e1 as usize] = TARGET_UNSUMMON;
        sp.targets[e2 as usize] = TARGET_UNSUMMON;
        sp.targets[e3 as usize] = TARGET_UNSUMMON;
        sp.targets[idx(5, 5) as usize] = TARGET_STAY;

        // `positions_exists` & `positions` (`N2`) must allow Flurry (`***`) to cover all 3 from water hex `w`.
        let mut atk = Vec::new();
        fill_attackers(&s, &sp, &[], 0, 0, false, &mut atk);
        let tgts = kill_targets(&s, &sp, &atk).expect("Flurry Necro covers all 3 targets");
        let (mut b1, mut b2) = (2000u32, 2000u32);
        assert_eq!(positions_exists(&s, &tgts, &atk, 0, &mut b1), Some(true));
        assert_eq!(positions(&s, &tgts, &atk, 0, &mut b2, &mut |_| true), Some(true));

        let Exact::Found(_, acts) = exact_realize(
            &s,
            &sp,
            0,
            bit(e1) | bit(e2) | bit(e3) | bit(idx(5, 5)),
            4000,
        ) else {
            panic!("exact_realize must realize Flurry Necro flying over water + 3x unsummon");
        };
        let mut cur = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&cur, mv));
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.reinforcements[1][0], 3);
    }

    #[test]
    fn steps_deadly_and_mounted_necro_semantics() {
        // Deadly: kills 4-HP Ghost solo, cannot unsummon Zombie.
        let mut s_d = blank_necro([NECRO_DEADLY, NECRO_BASIC]);
        let n0 = idx(2, 2);
        let g1 = idx(3, 2);
        let z1 = idx(2, 3);
        s_d.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_d.cells[g1 as usize] = encode_cell(1, Unit::GHOST);
        s_d.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_d.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp_k = TurnSpec::empty();
        sp_k.targets[g1 as usize] = TARGET_KILL;
        sp_k.targets[z1 as usize] = TARGET_STAY;
        sp_k.targets[idx(5, 5) as usize] = TARGET_STAY;
        assert!(matches!(
            exact_realize(&s_d, &sp_k, 0, bit(g1) | bit(z1) | bit(idx(5, 5)), 2000),
            Exact::Found(..)
        ));

        let mut sp_u = TurnSpec::empty();
        sp_u.targets[z1 as usize] = TARGET_UNSUMMON;
        sp_u.targets[g1 as usize] = TARGET_STAY;
        sp_u.targets[idx(5, 5) as usize] = TARGET_STAY;
        assert!(matches!(
            exact_realize(&s_d, &sp_u, 0, bit(g1) | bit(z1) | bit(idx(5, 5)), 2000),
            Exact::Impossible
        ));

        // Mounted (`spd=2, lumbering`): cannot move+attack distance-3 Zombie.
        let mut s_m = blank_necro([NECRO_MOUNTED, NECRO_BASIC]);
        let z_far = idx(5, 2); // distance 3 from (2,2): reachable only by move 2 + attack 1
        s_m.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_m.cells[z_far as usize] = encode_cell(1, Unit::ZOMBIE);
        s_m.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp_m = TurnSpec::empty();
        sp_m.targets[z_far as usize] = TARGET_UNSUMMON;
        sp_m.targets[idx(5, 5) as usize] = TARGET_STAY;
        assert!(matches!(
            exact_realize(&s_m, &sp_m, 0, bit(z_far) | bit(idx(5, 5)), 2000),
            Exact::Impossible
        ));
    }
}

#[cfg(test)]
mod realizer_zero_tests {
    use std::sync::atomic::Ordering;

    use playground_core::Game;

    use super::{
        attack_part_exile, dp_realize_outcome_bounded, exact_complete_exile, exact_deadline,
        no_handoff, DpOutcome, RootedExactGuard, DP_STATS, EXACT_SAT_FALLBACK,
        ROOTED_EXACT_DEADLINE_US,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, N, NEIGHBORS, NO_CELL};
    use crate::turn::{
        offset_index, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{
        NecroSpec, Unit, UnitDef, UnitTable, NECRO_BASIC, NECRO_FLURRY, NUM_BUYABLE,
    };

    fn blank_state() -> MinionsState {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s
    }

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = encode_cell(side, u);
    }

    fn replay_path(s: &MinionsState, path: &[MinionsMove]) -> MinionsState {
        let mut cur = s.clone();
        for mv in path {
            assert!(Minions::is_legal(&cur, mv), "illegal move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        cur
    }

    #[test]
    fn dp_gap_a_deferred_contested_attacker_and_uncontested_impossible() {
        // Subcase 1 (deferred contested move): Non-exiled Warg M(atk 1, spd 3) moves onto h1=(2,3),
        // which is in combat exile X's relay ring for Ghost T1=(1,3) (def 4). M MUST take the
        // explicit deferred-move branch to h1 so M + staying Serpent A=(1,4) (atk 3) kill T1,
        // freeing T1=(1,3) for combat exile X=(2,2) (Serpent, MOVE_EXILE) to relay onto T1 and
        // kill Zombie T2=(0,3)!
        let mut s = blank_state();
        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(n - 1, n - 1);
        let c_t1 = idx(1, 3); // Ghost (def 4)
        let c_t2 = idx(0, 3); // Zombie (def 1), reachable only after T1 dies via (1,3)!
        let c_h1 = idx(2, 3); // M moves here from (3,3); also in X's relay ring for T1!
        let c_h2 = idx(1, 4); // staying Serpent A (atk 3)
        let c_m = idx(3, 3); // moving Warg M (atk 1, non-lumbering)
        let c_x = idx(2, 2); // Serpent (spd 2, atk 3), MOVE_EXILE
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_t1, 1, Unit::GHOST);
        put(&mut s, c_t2, 1, Unit::ZOMBIE);
        put(&mut s, c_h2, 0, Unit::SERPENT);
        put(&mut s, c_m, 0, Unit::WARG);
        put(&mut s, c_x, 0, Unit::SERPENT);
        // Flood neighbors of T2 except T1 so only T1's hex can strike T2.
        for &nb in &NEIGHBORS[c_t2 as usize] {
            if nb != NO_CELL && nb != c_t1 {
                s.water |= bit(nb);
            }
        }
        let witness_seq = [
            MinionsMove::Move { from: c_m, to: c_h1 },
            MinionsMove::Attack { from: c_h1, to: c_t1 },
            MinionsMove::Attack { from: c_h2, to: c_t1 },
            MinionsMove::Move { from: c_x, to: c_t1 },
            MinionsMove::Attack { from: c_t1, to: c_t2 },
            MinionsMove::Exile { at: c_t1 },
            MinionsMove::EndPhase,
        ];
        let _ = replay_path(&s, &witness_seq);

        let mut spec = TurnSpec::empty();
        spec.targets[c_t1 as usize] = TARGET_KILL;
        spec.targets[c_t2 as usize] = TARGET_KILL;
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.moves[c_n0 as usize] = 0;
        spec.moves[c_h2 as usize] = 0;
        spec.moves[c_m as usize] = offset_index(c_m, c_h1).unwrap();
        spec.moves[c_x as usize] = MOVE_EXILE;

        let mut log = Vec::new();
        let res = dp_realize_outcome_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(res, DpOutcome::Realized(_)),
            "deferred-move branch must allow M->h1 to kill T1 so X can relay onto T1 to kill T2, got {res:?}"
        );
        let end = replay_path(&s, &log);
        assert!(end.piece_at(c_t1).is_none());
        assert!(end.piece_at(c_t2).is_none());
        assert!(matches!(end.piece_at(c_h1), Some((0, Unit::WARG))));

        // Subcase 2 (conservative `can_prove_impossible = combat_exiles == 0`, Option A #1516):
        // An unsolvable combat-exile declaration returns `DpOutcome::Unsupported` (never falsely
        // accepted, and never claiming `Impossible` when `combat_exiles != 0`), while `exact_complete_exile`
        // proves it unrealizable with 0 `sat_fallback`.
        let mut s3 = blank_state();
        let c_z1 = idx(1, 3);
        let c_z2 = idx(3, 1);
        let c_sx = idx(2, 2); // Serpent (spd 2, atk 3, single attack): can kill T1 OR T2, never both!
        put(&mut s3, c_n0, 0, Unit::NECROMANCER);
        put(&mut s3, c_n1, 1, Unit::NECROMANCER);
        put(&mut s3, c_z1, 1, Unit::ZOMBIE);
        put(&mut s3, c_z2, 1, Unit::ZOMBIE);
        put(&mut s3, c_sx, 0, Unit::SERPENT);
        let mut sp3 = TurnSpec::empty();
        sp3.targets[c_z1 as usize] = TARGET_KILL;
        sp3.targets[c_z2 as usize] = TARGET_KILL;
        sp3.targets[c_n1 as usize] = TARGET_STAY;
        sp3.moves[c_n0 as usize] = 0;
        sp3.moves[c_sx as usize] = MOVE_EXILE;
        let sat0 = EXACT_SAT_FALLBACK.load(Ordering::Relaxed);
        let mut log3 = Vec::new();
        let r3 = dp_realize_outcome_bounded(&s3, &sp3, 4096, &mut log3);
        assert!(
            matches!(r3, DpOutcome::Unsupported),
            "combat-exile non-realizable spec must stay conservatively DpOutcome::Unsupported, got {r3:?}"
        );
        assert!(exact_complete_exile(&s3, &sp3, true).is_none());
        assert_eq!(EXACT_SAT_FALLBACK.load(Ordering::Relaxed), sat0);
    }

    #[test]
    fn dp_gap_b_multi_combat_exile_cover_signature_branching() {
        // Multi-attacker combat exile (spd 1, range 2, Unsummon(2)) must choose between
        // distinct cover-signature relay hexes:
        // From orig=(3,2), it covers {T1=(2,3), T2=(5,1)} (cover count 2 + `h==orig`).
        // From h_good=(2,2), it covers {T1=(2,3), T3=(0,3)} (needed so Necro at (5,2) unsummons T2=(5,1)).
        let multi_r2 = UnitDef::new_unsummon_k(5, 2, 2, 3, 1, 2, false, false, false, false, false);
        let roster = UnitTable::from_slice(&[multi_r2]);
        let mask = roster.all_buyable_mask();
        let mut s = blank_state().with_roster(roster, [mask, mask]);
        let n = N as u8;
        let c_n1 = idx(n - 1, n - 1);
        let c_sorc = idx(3, 2); // slot(0): spd 1, range 2, Unsummon(2), MOVE_EXILE
        let c_t1 = idx(2, 3); // Zombie T1 (dist 1 from (3,2) and (2,2))
        let c_n0 = idx(5, 2);
        let c_t2 = idx(5, 1);
        let c_t3 = idx(0, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_sorc, 0, Unit::slot(0));
        put(&mut s, c_t1, 1, Unit::ZOMBIE);
        put(&mut s, c_t2, 1, Unit::ZOMBIE);
        put(&mut s, c_t3, 1, Unit::ZOMBIE);

        let mut spec = TurnSpec::empty();
        spec.targets[c_t1 as usize] = TARGET_UNSUMMON;
        spec.targets[c_t2 as usize] = TARGET_UNSUMMON;
        spec.targets[c_t3 as usize] = TARGET_UNSUMMON;
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.moves[c_n0 as usize] = 0;
        spec.moves[c_sorc as usize] = MOVE_EXILE;

        let mut log = Vec::new();
        let res = dp_realize_outcome_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(res, DpOutcome::Realized(_)),
            "cover-signature branching must try h=(2,2) covering {{T1,T3}} instead of greedy orig=(3,2), got {res:?}"
        );
        let end = replay_path(&s, &log);
        assert!(end.piece_at(c_t1).is_none());
        assert!(end.piece_at(c_t2).is_none());
        assert!(end.piece_at(c_t3).is_none());
    }

    #[test]
    fn dp_gap_c_two_combat_exile_chain_leading_blow_pending_zero() {
        // `pending == 0` (no non-exiled movers at all!). Ghost T=(1,3) (def 4) has ONLY ONE land
        // neighbor h1=(2,3), currently occupied by combat exile R1=(2,3) (Serpent, atk 3, MOVE_EXILE).
        // Combat exile R2=(3,3) (Serpent, spd 2, atk 3, non-lumbering, MOVE_EXILE) can ONLY strike T
        // by moving onto h1 AFTER R1 delivers a leading blow (3 < 4) on T and exiles!
        let mut s = blank_state();
        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(n - 1, n - 1);
        let c_t = idx(1, 3);
        let c_r1 = idx(2, 3);
        let c_r2 = idx(3, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_t, 1, Unit::GHOST);
        put(&mut s, c_r1, 0, Unit::SERPENT);
        put(&mut s, c_r2, 0, Unit::SERPENT);
        for &nb in &NEIGHBORS[c_t as usize] {
            if nb != NO_CELL && nb != c_r1 {
                s.water |= bit(nb);
            }
        }
        let witness_seq = [
            MinionsMove::Attack { from: c_r1, to: c_t },
            MinionsMove::Exile { at: c_r1 },
            MinionsMove::Move { from: c_r2, to: c_r1 },
            MinionsMove::Attack { from: c_r1, to: c_t },
            MinionsMove::Exile { at: c_r1 },
            MinionsMove::EndPhase,
        ];
        let _ = replay_path(&s, &witness_seq);

        let mut spec = TurnSpec::empty();
        spec.targets[c_t as usize] = TARGET_KILL;
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.moves[c_n0 as usize] = 0;
        spec.moves[c_r1 as usize] = MOVE_EXILE;
        spec.moves[c_r2 as usize] = MOVE_EXILE;

        let sat0 = EXACT_SAT_FALLBACK.load(Ordering::Relaxed);
        let mut log = Vec::new();
        let res = dp_realize_outcome_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(res, DpOutcome::Realized(_)),
            "2-exile chain with pending==0 must allow R1 leading blow + exile so R2 relays onto h1, got {res:?}"
        );
        let end = replay_path(&s, &log);
        assert!(end.piece_at(c_t).is_none());
        assert!(end.piece_at(c_r1).is_none());
        assert!(end.piece_at(c_r2).is_none());

        let path = exact_complete_exile(&s, &spec, true).expect("complete spec must realize");
        let _ = replay_path(&s, &path);
        assert_eq!(
            EXACT_SAT_FALLBACK.load(Ordering::Relaxed),
            sat0,
            "2-exile chain must not trigger sat_fallback"
        );
    }

    #[test]
    fn dp_gap_d_independent_mrv_with_pending_and_complete_escalation() {
        // 1. Independent-target MRV while `pending != 0`:
        // One blocked pending mover M=(0,2) wants to land on T_dep=(1,2) (so `pending != 0` until
        // T_dep dies), PLUS 6 independent targets T1..T6 each adjacent to a staying friendly unit
        // whose cell unblocks nothing. Without independent-target MRV, `pending != 0` would cause
        // 7! = 5040 target-order branches (hitting DP_MAX_NODES=4096). With independent-target MRV,
        // DP forces each independent target in O(1) nodes!
        let mut s = blank_state();
        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_n1 = idx(n - 1, n - 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);

        // Dependent target & blocked pending mover (Zombie at (0,2) wants (1,2); staying Zombie at (1,3) kills (1,2)).
        let c_m = idx(0, 2);
        let c_tdep = idx(1, 2);
        let c_dep_atk = idx(1, 3);
        put(&mut s, c_m, 0, Unit::ZOMBIE);
        put(&mut s, c_tdep, 1, Unit::ZOMBIE);
        put(&mut s, c_dep_atk, 0, Unit::ZOMBIE);

        // 5 independent (target, staying-attacker) pairs far from M -> T_dep.
        let pairs = [
            (idx(4, 0), idx(3, 0)),
            (idx(5, 1), idx(4, 1)),
            (idx(5, 3), idx(4, 3)),
            (idx(4, 5), idx(3, 5)),
            (idx(2, 5), idx(2, 4)),
        ];
        let mut spec = TurnSpec::empty();
        spec.targets[c_n1 as usize] = TARGET_STAY;
        spec.targets[c_tdep as usize] = TARGET_KILL;
        spec.moves[c_n0 as usize] = 0;
        spec.moves[c_m as usize] = offset_index(c_m, c_tdep).unwrap();
        spec.moves[c_dep_atk as usize] = 0;
        for &(t, a) in &pairs {
            put(&mut s, t, 1, Unit::ZOMBIE);
            put(&mut s, a, 0, Unit::ZOMBIE);
            spec.targets[t as usize] = TARGET_KILL;
            spec.moves[a as usize] = 0;
        }

        let nodes0 = DP_STATS[1].load(Ordering::Relaxed);
        let mut log = Vec::new();
        let res = dp_realize_outcome_bounded(&s, &spec, 4096, &mut log);
        let used_nodes = DP_STATS[1].load(Ordering::Relaxed) - nodes0;
        assert!(
            matches!(res, DpOutcome::Realized(_)),
            "independent MRV with pending != 0 must realize cleanly, got {res:?}"
        );
        assert!(
            used_nodes < 64,
            "independent MRV must avoid target-order blowup (used_nodes={used_nodes})"
        );
        let end = replay_path(&s, &log);
        assert!(end.piece_at(c_tdep).is_some_and(|(sd, _)| sd == 0));
        for &(t, _) in &pairs {
            assert!(end.piece_at(t).is_none());
        }

        // 2. RootedExactGuard arms 2500us default deadline + no_handoff, while `attack_part_exile`
        // suspends the deadline so complete-declaration realization always runs unbounded.
        let _g = RootedExactGuard::enter();
        assert_eq!(
            exact_deadline().map(|d| d.as_micros() as u64),
            Some(ROOTED_EXACT_DEADLINE_US)
        );
        assert!(no_handoff());
        let sat0 = EXACT_SAT_FALLBACK.load(Ordering::Relaxed);
        let mut sf = blank_state().with_necros([NECRO_FLURRY, NECRO_BASIC]);
        let fn0 = idx(2, 2);
        let (fe1, fe2, fe3) = (idx(3, 2), idx(2, 3), idx(1, 3));
        put(&mut sf, fn0, 0, Unit::NECROMANCER);
        put(&mut sf, c_n1, 1, Unit::NECROMANCER);
        put(&mut sf, fe1, 1, Unit::ZOMBIE);
        put(&mut sf, fe2, 1, Unit::ZOMBIE);
        put(&mut sf, fe3, 1, Unit::ZOMBIE);
        let mut spf = TurnSpec::empty();
        spf.moves[fn0 as usize] = 0;
        spf.targets[fe1 as usize] = TARGET_UNSUMMON;
        spf.targets[fe2 as usize] = TARGET_UNSUMMON;
        spf.targets[fe3 as usize] = TARGET_UNSUMMON;
        spf.targets[c_n1 as usize] = TARGET_STAY;
        let post = attack_part_exile(&sf, &spf, true)
            .expect("attack_part_exile must realize complete spec under RootedExactGuard");
        assert!(post.piece_at(fe1).is_none());
        assert!(post.piece_at(fe2).is_none());
        assert!(post.piece_at(fe3).is_none());
        assert_eq!(EXACT_SAT_FALLBACK.load(Ordering::Relaxed), sat0);
        let _: NecroSpec = NECRO_FLURRY;
    }
}

#[cfg(test)]
mod spells_wave1_tests {
    use std::sync::Arc;

    use super::{
        dp_realize_outcome_bounded, DpOutcome, Stage, StepState, END_DUR_DONE_CHOICE,
        END_DUR_DRAIN_CHOICE, SETTLE_DISCARD_CHOICE, SETTLE_PICK_OFFER_CHOICE,
        SETTLE_SKIP_OR_RANDOM_CHOICE, SETTLE_USE_WELL_CHOICE, SPELL_PHASE_S1_WELL,
        SPELL_PHASE_S3_OFFER,
    };
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, SpellState, UnitDur, WAVE1_SPELL_MASK};
    use crate::turn::{TurnSpec, MOVE_OFF, TARGET_KILL, TARGET_STAY};
    use crate::units::{Attack, Unit, NECRO_BASIC, NECRO_MANA};

    fn spell_post_state(mana: i8, hand: &[SpellId], water_cell: Option<u8>) -> MinionsState {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = water_cell.map_or(0, |c| 1u128 << c);
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = true;
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(0, 1) as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(4, 3) as usize] = encode_cell(1, Unit::GHOST);
        if let Some(wc) = water_cell {
            s.cells[wc as usize] = encode_cell(1, Unit::GHOST);
        }
        let mut sp = SpellState::empty_hands(WAVE1_SPELL_MASK, false, 77);
        sp.mana = mana;
        {
            let c = sp.cold_mut();
            for &id in hand {
                c.hands[0][id as usize] += 1;
            }
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s
    }

    #[test]
    fn end_durations_phi_legality_water_ban_and_cantrip_pruning() {
        // 1. Phi_0 < 0 (mana = -3, hand = [shield, protection], no mana_well => Phi_0 = -3 + 2 = -1 < 0):
        //    Only END_DUR_DONE is legal (non-empty duration sets disallowed).
        let s_neg = spell_post_state(-3, &[SpellId::Shield, SpellId::Protection], None);
        let mut st_neg = StepState::begin(&s_neg, 1);
        st_neg.stage = Stage::EndDurations;
        st_neg.post = Some(Arc::new(s_neg));
        let opts_neg = st_neg.spell_options();
        assert_eq!(opts_neg, vec![(END_DUR_DONE_CHOICE, 0)]);
        assert!(st_neg.spell_eval_ctx().is_some_and(|c| c.phi.phi_no < 0));

        // 2. wing_clip banned on water target, allowed on land target; Necromancers untargetable.
        let wc = idx(2, 2);
        let s = spell_post_state(
            3,
            &[SpellId::WingClip, SpellId::Drain, SpellId::Shield],
            Some(wc),
        );
        let mut st = StepState::begin(&s, 2);
        st.stage = Stage::EndDurations;
        st.post = Some(Arc::new(s));
        let opts = st.spell_options();
        assert!(opts.contains(&(END_DUR_DONE_CHOICE, 0)));
        assert!(opts.contains(&(END_DUR_DRAIN_CHOICE, 0)));
        // Shield targets friendly Zombie at idx(0,1), NEVER friendly Necromancer at idx(0,0).
        let shield_choice = 1 + (SpellId::Shield as u8 - SpellId::Shield as u8);
        assert!(opts.contains(&(shield_choice, idx(0, 1))));
        assert!(!opts.contains(&(shield_choice, idx(0, 0))));
        // WingClip targets enemy Ghost on land idx(4,3), NEVER water cell wc or enemy Necro idx(4,4).
        let wc_choice = 1 + (SpellId::WingClip as u8 - SpellId::Shield as u8);
        assert!(opts.contains(&(wc_choice, idx(4, 3))));
        assert!(!opts.contains(&(wc_choice, wc)));
        assert!(!opts.contains(&(wc_choice, idx(4, 4))));
        // Sorted by (choice, cell).
        assert!(opts.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn card_settlement_s1_s2_s3_and_pick_necro_mana() {
        // S1: mana_well in hand with negative mana -> USE_WELL vs SKIP_WELL
        let s = spell_post_state(
            -1,
            &[SpellId::ManaWell, SpellId::Shield, SpellId::Drain],
            None,
        );
        let mut st = StepState::begin(&s, 3);
        st.stage = Stage::CardSettlement;
        st.spell_phase = SPELL_PHASE_S1_WELL;
        st.post = Some(Arc::new(s));
        let s1_opts = st.spell_options();
        assert_eq!(
            s1_opts,
            vec![(SETTLE_USE_WELL_CHOICE, 0), (SETTLE_SKIP_OR_RANDOM_CHOICE, 0)]
        );
        // Choosing USE_WELL sets spec.spells.use_mana_well = 1; pre-existing drain debt (-1)
        // is NOT erased by mana_well (`game.py:8612`), so S2 still settles the 1 remaining debt.
        let used = st.spell_child(SETTLE_USE_WELL_CHOICE, 0);
        assert_eq!(used.stage, Stage::CardSettlement);
        assert_eq!(used.spec.spells.use_mana_well, 1);
        // When debt comes from a cast spell (e.g. FreezeRay costing 1 with base mana = 0 -> mana_no=-1,
        // mana_well=0 >= 0), choosing USE_WELL eliminates all debt and immediately advances the turn!
        let s_cast = spell_post_state(
            0,
            &[SpellId::ManaWell, SpellId::FreezeRay, SpellId::Drain],
            None,
        );
        let mut st_cast = StepState::begin(&s_cast, 30);
        st_cast.stage = Stage::EndDurations;
        st_cast.post = Some(Arc::new(s_cast));
        let fr_choice = 1 + (SpellId::FreezeRay as u8 - SpellId::Shield as u8);
        let after_fr = st_cast.spell_child(fr_choice, idx(4, 3));
        let at_s1 = after_fr.spell_child(END_DUR_DONE_CHOICE, 0);
        assert_eq!(at_s1.stage, Stage::CardSettlement);
        let after_well = at_s1.spell_child(SETTLE_USE_WELL_CHOICE, 0);
        assert_ne!(after_well.flipped, at_s1.flipped);
        assert_eq!(after_well.done().spells.use_mana_well, 1);

        // Choosing SKIP_WELL moves to S2 (debt = 1): offers voluntary non-cantrip discards + RANDOM_DEBT.
        let skipped = st.spell_child(SETTLE_SKIP_OR_RANDOM_CHOICE, 0);
        assert_eq!(skipped.stage, Stage::CardSettlement);
        let s2_opts = skipped.spell_options();
        assert!(s2_opts.contains(&(SETTLE_SKIP_OR_RANDOM_CHOICE, 0)));
        assert!(s2_opts.contains(&(SETTLE_DISCARD_CHOICE, SpellId::Shield as u8)));
        assert!(s2_opts.contains(&(SETTLE_DISCARD_CHOICE, SpellId::ManaWell as u8)));
        // Cantrips (`Drain`) CANNOT be voluntarily discarded in S2!
        assert!(!s2_opts.contains(&(SETTLE_DISCARD_CHOICE, SpellId::Drain as u8)));

        // S3: distinct offered pair -> 2 choices.
        let mut s_off = spell_post_state(2, &[], None);
        s_off.spells.as_deref_mut().unwrap().cold_mut().offered =
            Some((SpellId::Shield, SpellId::Weaken));
        let mut st_off = StepState::begin(&s_off, 4);
        st_off.stage = Stage::CardSettlement;
        st_off.spell_phase = SPELL_PHASE_S3_OFFER;
        st_off.post = Some(Arc::new(s_off));
        assert_eq!(
            st_off.spell_options(),
            vec![
                (SETTLE_PICK_OFFER_CHOICE, SpellId::Shield as u8),
                (SETTLE_PICK_OFFER_CHOICE, SpellId::Weaken as u8),
            ]
        );

        // PickNecro under spells_enabled offers 7 slots (0..7) including NECRO_MANA (slot 6).
        let mut s_pn = MinionsState::with_map_and_bid(0, 0, 0)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, false])
            .with_spells_wave1(99);
        s_pn.necros = [NECRO_BASIC, NECRO_MANA];
        let st_pn = StepState::begin(&s_pn, 5);
        assert_eq!(st_pn.stage, Stage::PickNecro);
        assert_eq!(st_pn.raw_options(), vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn dp_realize_moves_unit_durs_and_dmg_hi_with_unit() {
        // Opus B1 regression test: friendly Serpent (base atk 3, spd 2) weakened to atk 2 with 1 damage
        // moves from `o` to `d` and attacks enemy at `e` via `dp_realize_outcome_bounded`.
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = true;
        let o = idx(1, 1);
        let d = idx(2, 1);
        let e = idx(3, 1);
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[o as usize] = encode_cell(0, Unit::SERPENT);
        s.cells[e as usize] = encode_cell(1, Unit::GHOST); // def 4 -> with 1 pre-damage needs 3; weakened Serpent deals 2!
        let mut sp = SpellState::empty_hands(WAVE1_SPELL_MASK, false, 19);
        let mut dur = UnitDur::EMPTY;
        let base_serp = s.stats_for(0, Unit::SERPENT);
        dur.apply_spell(&base_serp, SpellId::Weaken);
        sp.unit_durs[o as usize] = dur;
        sp.has_any_dur = true;
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s.set_damage_on(o, 1);
        s.set_damage_on(e, 1);

        let mut spec = TurnSpec::empty();
        spec.moves[idx(0, 0) as usize] = 0;
        spec.moves[o as usize] = MOVE_OFF[o as usize][d as usize];
        spec.targets[idx(4, 4) as usize] = TARGET_STAY;
        spec.targets[e as usize] = TARGET_KILL;

        // 1. Enemy Ghost (def 4, dmg 1 -> need 3) cannot be killed by weakened (atk 2) Serpent after DP moves `o -> d`.
        let mut log = Vec::new();
        let res_no = dp_realize_outcome_bounded(&s, &spec, 4096, &mut log);
        assert!(
            matches!(res_no, DpOutcome::Impossible),
            "weakened Serpent moving in DP must keep atk=2 and fail to kill 3-HP enemy, got {res_no:?}"
        );

        // 2. Def-2 enemy (Skeleton, dmg 0 -> need 2) IS killed, and `post` has moved `unit_durs` + `dmg_hi` from `o` to `d`!
        s.cells[e as usize] = encode_cell(1, Unit::SKELETON);
        s.set_damage_on(e, 0);
        log.clear();
        let res_ok = dp_realize_outcome_bounded(&s, &spec, 4096, &mut log);
        let DpOutcome::Realized(post) = res_ok else {
            panic!("expected Realized against def-2 Skeleton, got {res_ok:?}");
        };
        assert!(post.piece_at(e).is_none());
        assert_eq!(post.effective_stats_at(d).attack, Attack::Damage(2));
        let post_sp = post.spells.as_deref().expect("spell state");
        assert_eq!(post_sp.unit_durs[d as usize], dur);
        assert_eq!(post_sp.unit_durs[o as usize], UnitDur::EMPTY);
        assert_eq!(post_sp.dmg_hi[o as usize], 0);
        assert_eq!(post_sp.dmg_hi[d as usize], 1);
    }
}

#[cfg(test)]
mod spells_wave2_tests {
    use playground_core::Game;

    use super::{
        turn_actions, Stage, StepState, END_DUR_DONE_CHOICE, PCB_DONE_CHOICE,
        PCB_NECRO_BASE_CHOICE, SETTLE_ALT_CARD_CHOICE, SETTLE_SKIP_OR_RANDOM_CHOICE,
        SPELL_PHASE_S0_ALT_CARD,
    };
    use crate::game::{encode_cell, Minions, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::pcb::CAT3_RAISE;
    use crate::spells::{SpellId, SpellState, WAVE2_SPELL_MASK};
    use crate::units::{Unit, NECRO_BASIC, NUM_BUYABLE};

    fn wave2_board(mana: i8, money: u16, hand: &[SpellId], spawn_locked: bool) -> MinionsState {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = spawn_locked;
        s.money = [money, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(WAVE2_SPELL_MASK, false, 777);
        sp.mana = mana;
        {
            let c = sp.cold_mut();
            for &id in hand {
                c.hands[0][id as usize] += 1;
            }
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s
    }

    fn replay_and_assert_legal(base: &MinionsState, sink: &StepState) {
        let acts = turn_actions(base, sink.done()).expect("turn_actions must succeed for pcb sink");
        let mut cur = base.clone();
        for mv in &acts {
            assert!(
                Minions::is_legal(&cur, mv),
                "replayed move {mv:?} illegal on state side={} phase={}",
                cur.side,
                cur.phase
            );
            cur = Minions::apply(&cur, mv);
        }
        let cur_canon = cur.canonical();
        assert_eq!(cur_canon.cells, sink.base.cells);
        assert_eq!(cur_canon.money, sink.base.money);
        assert_eq!(cur_canon.reinforcements, sink.base.reinforcements);
        assert_eq!(cur_canon.winner, sink.base.winner);
        assert_eq!(cur_canon.scores, sink.base.scores);
        assert_eq!(cur_canon.side, sink.base.side);
    }

    fn enter_pcb(s: &MinionsState, seed: u64) -> StepState {
        let mut st = StepState::begin(s, seed);
        st.allow_exile = true;
        while st.stage == Stage::Fates {
            let c = st.undecided()[0];
            let w = *st.witness();
            st = st.lattice_child_at(Some(c), 0, w);
        }
        st
    }

    #[test]
    fn wave2_pcb_activation_options_and_m2_midturn_necro_kill_bypass() {
        // 1. use_pcb is false for plain and Wave 1, true when CAT3_SPELL_MASK bits are active.
        let s_plain = MinionsState::with_bid(2);
        let s_w1 = MinionsState::with_bid(2).with_spells_wave1(11);
        let s_w2 = wave2_board(2, 4, &[SpellId::Reposition, SpellId::RaiseZombie], false);
        assert!(!StepState::begin(&s_plain, 1).use_pcb());
        assert!(!StepState::begin(&s_w1, 1).use_pcb());
        assert!(StepState::begin(&s_w2, 1).use_pcb());

        // 2. With 0 combat enemies (only enemy Necromancer staying), walking Fates settles directly
        //    into Stage::PostCombatBoard and offers PCB_DONE + Necro moves + RaiseZombie placements.
        let st = enter_pcb(&s_w2, 2);
        assert_eq!(st.stage, Stage::PostCombatBoard);
        assert_eq!(st.spec.spells.pcb_mode, 1);
        let opts = st.spell_options();
        assert!(
            !opts.contains(&(PCB_DONE_CHOICE, 0)),
            "PCB_DONE must NOT be offered before Necromancer move is committed"
        );
        assert!(opts.iter().any(|&(ch, cell)| ch >= PCB_NECRO_BASE_CHOICE && cell == idx(0, 0)));
        assert!(opts.iter().any(|&(ch, _)| (1..=25).contains(&ch)));
        assert!(opts.windows(2).all(|w| w[0] < w[1]), "PCB options must be strictly sorted");
        let st_necro = st.spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0));
        assert!(st_necro.spell_options().contains(&(PCB_DONE_CHOICE, 0)));

        // 3. M2: mid-turn enemy Necro kill (both 1-pt game win AND 2-pt board reset) bypasses
        //    PostCombatBoard completely and replays legally!
        let mut s_kill = wave2_board(2, 4, &[SpellId::RaiseZombie], false);
        let e_necro = idx(2, 2);
        let f_killer = idx(2, 1);
        s_kill.cells[idx(4, 4) as usize] = 0;
        s_kill.cells[e_necro as usize] = encode_cell(1, Unit::NECROMANCER);
        s_kill.cells[f_killer as usize] = encode_cell(0, Unit::SERPENT); // atk 3
        // Enemy NECRO_BASIC has def 7 -> 5 pre-damage leaves 2 HP (> 0, <= Serpent atk 3).
        s_kill.set_damage_on(e_necro, 5);
        let mut st_k = StepState::begin(&s_kill, 3);
        st_k.allow_exile = true;
        assert_eq!(st_k.stage, Stage::Fates);
        let f_opts = st_k.options();
        assert!(f_opts.contains(&1), "TARGET_KILL on enemy Necro must be legal: {f_opts:?}");
        let mut cur = st_k.child(1);
        while cur.stage == Stage::Moves {
            let m_opts = cur.options();
            cur = cur.child(m_opts[0]);
        }
        assert_eq!(
            cur.stage,
            Stage::Terminal,
            "M2: 1-pt killing enemy Necro must bypass PostCombatBoard and finish game"
        );
        assert_eq!(cur.base.winner, 1);
        replay_and_assert_legal(&s_kill, &cur);

        // 2-pt board reset mid-turn Necro kill: goes through finish_combat_for_pcb -> next_turn!
        let s_reset = s_kill.clone().with_points_to_win(2);
        let mut st_r = StepState::begin(&s_reset, 5);
        st_r.allow_exile = true;
        let mut cur_r = st_r.child(1);
        while cur_r.stage == Stage::Moves {
            let m_opts = cur_r.options();
            cur_r = cur_r.child(m_opts[0]);
        }
        assert_ne!(
            cur_r.stage,
            Stage::PostCombatBoard,
            "M2: 2-pt board reset Necro kill must NEVER enter PostCombatBoard"
        );
        assert_eq!(cur_r.base.scores, [1, 0]);
        assert_eq!(cur_r.done().spells.pcb_mode, 1);
        replay_and_assert_legal(&s_reset, &cur_r);
    }

    #[test]
    fn wave2_s0_alt_card_multi_realization_and_m7_extra_phi_drop() {
        // Case A: Friendly Skeleton at idx(1,0) + Necro at idx(0,0); spawning a new Zombie at
        // idx(0,1) (adjacent to BOTH Necro and Skeleton) can be paid either by Buy+Spawn
        // (gold=2, cards=[0;7]) OR by RaiseZombie on Skeleton (gold=0, cards[CAT3_RAISE]=1)
        // -> |M_pcb| == 2 -> S0_ALT_CARD!
        let mut s = wave2_board(1, 2, &[SpellId::RaiseZombie], false);
        s.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        let st = enter_pcb(&s, 11);
        assert_eq!(st.stage, Stage::PostCombatBoard);
        let adj = idx(0, 1);
        let z_choice = Unit::ZOMBIE.0;
        let opts = st.spell_options();
        assert!(opts.contains(&(z_choice, adj)));
        let st_necro = st
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0));
        let st_spawn = st_necro.spell_child(z_choice, adj);
        assert_eq!(st_spawn.stage, Stage::PostCombatBoard);
        let st_done = st_spawn.spell_child(PCB_DONE_CHOICE, 0);
        // No EndDurations spells in hand -> auto-skips EndDurations into S0_ALT_CARD!
        assert_eq!(st_done.stage, Stage::CardSettlement);
        assert_eq!(st_done.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let s0_opts = st_done.spell_options();
        assert!(
            s0_opts.contains(&(SETTLE_SKIP_OR_RANDOM_CHOICE, 0)),
            "Buy+Spawn (committed=[0;7]) must be selectable via slot 94: {s0_opts:?}"
        );
        assert!(
            s0_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::RaiseZombie as u8)),
            "RaiseZombie must be selectable via slot 97: {s0_opts:?}"
        );
        let sink_buy = st_done.spell_child(SETTLE_SKIP_OR_RANDOM_CHOICE, 0);
        let sink_raise = st_done.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::RaiseZombie as u8);
        assert_eq!(sink_buy.done().spells.pcb_cards[CAT3_RAISE], 0);
        assert_eq!(sink_raise.done().spells.pcb_cards[CAT3_RAISE], 1);
        assert!(sink_buy.done().spells.pcb_money_spent() > sink_raise.done().spells.pcb_money_spent());
        replay_and_assert_legal(&s, &sink_buy);
        replay_and_assert_legal(&s, &sink_raise);

        // Case B (M7 extra_phi_drop): Friendly Skeleton at idx(2, 0) (dist 2 from Necro at (0,0));
        // spawning a new Zombie at idx(3, 0) (dist 3 from Necro, dist 1 from Skeleton) requires
        // EITHER Spawn (on Skeleton + reinf, phi_drop=1) OR RaiseZombie (on Skeleton, phi_drop=1)!
        // Componentwise min forced_cards = [0; 7] (forced_phi_drop=0) while min_phi_drop=1 =>
        // extra_phi_drop == 1! With mana=-2 and 3 cards in hand (Spawn, RaiseZombie, Shield ->
        // Phi_0 = -2 + 3 = 1), after extra_phi_drop=1 we have phi_no == 0 during EndDurations,
        // so Shield (non-cantrip, phi_drop=1) MUST be pruned in EndDurations!
        let mut s_phi = wave2_board(
            -2,
            0,
            &[SpellId::Spawn, SpellId::RaiseZombie, SpellId::Shield],
            false,
        );
        s_phi.cells[idx(2, 0) as usize] = encode_cell(0, Unit::SKELETON);
        s_phi.reinforcements[0][Unit::ZOMBIE.reinforcement_slot().unwrap()] = 1;
        let st_phi = enter_pcb(&s_phi, 19);
        assert_eq!(st_phi.stage, Stage::PostCombatBoard);
        let far_hex = idx(3, 0);
        let st_far = st_phi
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(2, 0))
            .spell_child(Unit::ZOMBIE.0, far_hex);
        let st_ed = st_far.spell_child(PCB_DONE_CHOICE, 0);
        assert_eq!(st_ed.stage, Stage::CardSettlement);
        assert_eq!(
            st_ed.spell_phase, SPELL_PHASE_S0_ALT_CARD,
            "M7: extra_phi_drop=1 leaves phi_no=0 so Shield is pruned and EndDurations auto-completes into S0_ALT_CARD"
        );
        let far_opts = st_ed.spell_options();
        assert!(far_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Spawn as u8)));
        assert!(far_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::RaiseZombie as u8)));
        assert!(!far_opts.contains(&(SETTLE_SKIP_OR_RANDOM_CHOICE, 0)));

        // Increase mana by +1 (mana=-1, Phi_0 = 2): now extra_phi_drop=1 leaves phi_no=1, so EndDurations
        // stays open with extra_phi_drop == 1 and allows Shield!
        let mut s_phi2 = s_phi.clone();
        s_phi2.spells.as_deref_mut().unwrap().mana = -1;
        let st_phi2 = enter_pcb(&s_phi2, 23);
        let st_ed2 = st_phi2
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(2, 0))
            .spell_child(Unit::ZOMBIE.0, far_hex)
            .spell_child(PCB_DONE_CHOICE, 0);
        assert_eq!(st_ed2.stage, Stage::EndDurations);
        let ctx2 = st_ed2.spell_eval_ctx().expect("EndDurations SpellEvalCtx");
        assert_eq!(ctx2.extra_phi_drop, 1);
        assert_eq!(ctx2.phi.phi_no, 1);
        let after_done = st_ed2.spell_child(END_DUR_DONE_CHOICE, 0);
        assert_eq!(after_done.stage, Stage::CardSettlement);
        assert_eq!(after_done.spell_phase, SPELL_PHASE_S0_ALT_CARD);
    }
}

#[cfg(test)]
mod spells_wave3456_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use playground_core::Game;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        combat_check_exile, combat_core_masks, dp_realize_outcome_bounded, exact_complete_exile,
        extract_combat_plan_spends, known_realizable_status, realize_sequential, relaxed_dp,
        retreated_orig_bb_for_moves, side_bb, terrain_clear_masks, turn_actions, DpOutcome,
        FastCheck, SpellEvalCtx, Stage, StepState, CS_DISP_BASE_CHOICE, CS_DONE_CHOICE,
        CS_NORMALIZE_CHOICE, CS_RELOCATE_BASE_CHOICE, END_DUR_BLOCKADE_CHOICE,
        END_DUR_DONE_CHOICE, END_DUR_DOOM_CHOICE, END_DUR_TERRAIN_BASE_CHOICE,
        END_DUR_W5_BASE_CHOICE, PCB_DONE_CHOICE, PCB_NECRO_BASE_CHOICE, SETTLE_ALT_CARD_CHOICE,
        SETTLE_SKIP_OR_RANDOM_CHOICE, SETTLE_USE_WELL_CHOICE, SPELL_PHASE_S0_ALT_CARD,
        SPELL_PHASE_S1_WELL,
    };
    use crate::bitboard::{bit, cells, has};
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NO_CELL, NUM_CELLS};
    use crate::pcb::{pcb_feasible, pcb_feasible_complete_checked, CAT3_RETREAT};
    use crate::spells::{
        EnemyDisp, SpellId, SpellState, SpellTurnSpec, UnitDur, CAT3_SPELL_MASK, DUR_WING_CLIP,
        FULL_46_SPELL_MASK, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, WILD_CARD_MODE_DAMAGE,
    };
    use crate::turn::{
        attack_part_combat_only, realize_attack, TurnSpec, MOVE_DEST, MOVE_EXILE, MOVE_OFF,
        NO_MOVE, N_OFFSETS, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{TerrainKind, Unit, NECRO_BASIC, NECRO_MOUNTED, NUM_BUYABLE, NUM_UNITS};

    fn full46_board(mana: i8, money: u16, hand: &[SpellId], spawn_locked: bool) -> MinionsState {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = spawn_locked;
        s.money = [money, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 999);
        sp.mana = mana;
        {
            let c = sp.cold_mut();
            for &id in hand {
                c.hands[0][id as usize] += 1;
            }
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s
    }

    fn replay_legal_and_finish(base: &MinionsState, sink: &StepState) -> MinionsState {
        assert_ne!(
            sink.flipped,
            base.side == 1,
            "sink must finish the turn (flipped changed) or be terminal"
        );
        let acts = turn_actions(base, sink.done()).expect("turn_actions must succeed");
        assert!(!acts.is_empty());
        let mut cur = base.clone();
        for mv in &acts {
            assert!(
                Minions::is_legal(&cur, mv),
                "replayed move {mv:?} illegal on state side={} phase={} mana={:?}",
                cur.side,
                cur.phase,
                cur.spells.as_deref().map(|sp| sp.mana),
            );
            cur = Minions::apply(&cur, mv);
        }
        cur
    }

    fn stay_all_to_joint(base: &MinionsState, salt: u64) -> StepState {
        let mut st = StepState::begin(base, salt);
        st.allow_exile = true;
        while st.stage == Stage::Fates {
            let c = st.undecided()[0];
            let w = *st.witness();
            st = st.lattice_child_at(Some(c), TARGET_STAY, w);
        }
        while st.stage == Stage::Moves {
            let c = st.undecided()[0];
            let w = *st.witness();
            st = st.lattice_child_at(Some(c), 0, w);
        }
        st
    }

    #[test]
    fn w3_combat_spells_terrain_end_blockade_both_orders_and_s0_terraform_alt() {
        // 1. Stage::CombatSpells Normalize + Relocate existing Earthquake terrain.
        let mut s_cs = full46_board(4, 0, &[SpellId::Normalize, SpellId::Earthquake], false);
        s_cs.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        s_cs.spells.as_deref_mut().unwrap().terrains[TerrainKind::Earthquake.index()] = idx(2, 0);
        let st = stay_all_to_joint(&s_cs, 31);
        assert_eq!(st.stage, Stage::CombatSpells);
        let cs_opts = st.spell_options();
        assert!(
            cs_opts.contains(&(CS_NORMALIZE_CHOICE, idx(2, 0))),
            "CombatSpells must offer Normalize on Earthquake at (2,0): {cs_opts:?}"
        );
        assert!(
            cs_opts.contains(&(CS_RELOCATE_BASE_CHOICE + TerrainKind::Earthquake as u8, idx(1, 1))),
            "CombatSpells must offer Earthquake relocate onto empty plain (1,1): {cs_opts:?}"
        );
        let st_norm = st.spell_child(CS_NORMALIZE_CHOICE, idx(2, 0));
        assert_eq!(st_norm.spec.spells.n_cs_terrain, 1);
        let st_pcb = st_norm.spell_child(CS_DONE_CHOICE, 0);
        assert_eq!(st_pcb.stage, Stage::PostCombatBoard);

        // 2. Opus R4: Stage::EndDurations same-hex Blockade(h) + TerrainPlace(Firestorm, h) in BOTH orders!
        let mut s_r4 = full46_board(4, 0, &[SpellId::Blockade, SpellId::Firestorm], false);
        s_r4.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        let st_r4 = stay_all_to_joint(&s_r4, 32);
        let st_r4_pcb = if st_r4.stage == Stage::CombatSpells {
            st_r4.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_r4
        };
        assert_eq!(st_r4_pcb.stage, Stage::PostCombatBoard);
        let mut st_ed = st_r4_pcb
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0));
        if st_ed.stage == Stage::PostCombatBoard {
            st_ed = st_ed.spell_child(PCB_DONE_CHOICE, 0);
        }
        assert_eq!(st_ed.stage, Stage::EndDurations);
        let h = idx(2, 0);
        let fire_ch = END_DUR_TERRAIN_BASE_CHOICE + TerrainKind::Firestorm as u8;
        let ed_opts = st_ed.spell_options();
        assert!(ed_opts.contains(&(END_DUR_BLOCKADE_CHOICE, h)));
        assert!(ed_opts.contains(&(fire_ch, h)));

        // Order A: Blockade(h) -> TerrainPlace(Firestorm, h) -> Done.
        let a1 = st_ed.spell_child(END_DUR_BLOCKADE_CHOICE, h);
        assert!(
            a1.spell_options().contains(&(fire_ch, h)),
            "Opus R4: TerrainPlace(Firestorm, h) must stay legal after Blockade(h) on same hex!"
        );
        let sink_a = a1.spell_child(fire_ch, h).spell_child(END_DUR_DONE_CHOICE, 0);
        let after_a = replay_legal_and_finish(&s_r4, &sink_a);
        assert!(has(after_a.all_blockades(), h));
        assert_eq!(after_a.terrain_at(h), Some(TerrainKind::Firestorm));

        // Order B: TerrainPlace(Firestorm, h) -> Blockade(h) -> Done.
        let b1 = st_ed.spell_child(fire_ch, h);
        assert!(
            b1.spell_options().contains(&(END_DUR_BLOCKADE_CHOICE, h)),
            "Opus R4: Blockade(h) must stay legal after TerrainPlace(Firestorm, h) on same hex!"
        );
        let sink_b = b1
            .spell_child(END_DUR_BLOCKADE_CHOICE, h)
            .spell_child(END_DUR_DONE_CHOICE, 0);
        let after_b = replay_legal_and_finish(&s_r4, &sink_b);
        assert!(has(after_b.all_blockades(), h));
        assert_eq!(after_b.terrain_at(h), Some(TerrainKind::Firestorm));

        // 3. MatchingSpell vs Terraform disambiguation in S0_ALT_CARD (#1621 M6).
        let mut s_tf = full46_board(4, 0, &[SpellId::Firestorm, SpellId::Terraform], false);
        s_tf.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        let st_tf = stay_all_to_joint(&s_tf, 33);
        let st_tf_pcb = if st_tf.stage == Stage::CombatSpells {
            st_tf.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_tf
        };
        let mut st_tf_ed = st_tf_pcb
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0));
        if st_tf_ed.stage == Stage::PostCombatBoard {
            st_tf_ed = st_tf_ed.spell_child(PCB_DONE_CHOICE, 0);
        }
        let st_tf_s0 = st_tf_ed
            .spell_child(fire_ch, h)
            .spell_child(END_DUR_DONE_CHOICE, 0);
        assert_eq!(st_tf_s0.stage, Stage::CardSettlement);
        assert_eq!(st_tf_s0.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let s0_opts = st_tf_s0.spell_options();
        assert!(
            s0_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Firestorm as u8)),
            "S0 must offer MatchingSpell Firestorm: {s0_opts:?}"
        );
        assert!(
            s0_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Terraform as u8)),
            "S0 must offer Terraform alternative: {s0_opts:?}"
        );
        let sink_spell = st_tf_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Firestorm as u8);
        let sink_tf = st_tf_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Terraform as u8);
        assert_eq!(sink_spell.done().spells.end_terrain_ops[0].op, TERRAIN_OP_SPELL);
        assert_eq!(sink_tf.done().spells.end_terrain_ops[0].op, TERRAIN_OP_TERRAFORM);
        let after_spell = replay_legal_and_finish(&s_tf, &sink_spell);
        let after_tf = replay_legal_and_finish(&s_tf, &sink_tf);
        assert_eq!(
            after_spell.spells.as_deref().unwrap().cold.hands[0][SpellId::Terraform.index()],
            1
        );
        assert_eq!(
            after_tf.spells.as_deref().unwrap().cold.hands[0][SpellId::Firestorm.index()],
            1
        );
    }

    #[test]
    fn w4_repeat_fester_dismember_mana_well_attacked_retreat_and_s1_coupling() {
        // 1. Repeat(Fester) + Fester kills a 3-def (or 4-def Ghost chipped by Serpent atk=3? Wait:
        //    Warg atk=1 chips enemy Ghost def=4 -> 3? No, Warg atk=1 + Repeat(Fester)+Fester = 1+1+1=3
        //    Wait: Skeleton def=2, Warg atk=1 -> 1 chip + 1 Fester kills. For 2x Fester needed:
        //    put enemy Ghost (def=4, pre-damaged 1 -> rem HP=3) chipped by Warg (atk=1 -> rem HP=2)
        //    and finished by Repeat(Fester)+Fester (1+1=2)!).
        let mut s_rf = full46_board(3, 0, &[SpellId::Fester, SpellId::Repeat], true);
        let f_chip = idx(1, 0);
        let e_cell = idx(2, 0);
        s_rf.cells[f_chip as usize] = encode_cell(0, Unit::WARG); // atk 1
        s_rf.cells[e_cell as usize] = encode_cell(1, Unit::GHOST); // def 4
        s_rf.set_damage_on(e_cell, 1); // 1 existing damage -> Warg(1) + Fester(1) + Repeat(Fester)(1) = 4!
        let mut st = StepState::begin(&s_rf, 41);
        st.allow_exile = true;
        while st.stage == Stage::Fates {
            let c = st.undecided()[0];
            let (opts, wits) = st.with_next(c).lattice_options();
            let want = if c == e_cell { TARGET_KILL } else { TARGET_STAY };
            let pos = opts
                .iter()
                .position(|&o| o == want)
                .unwrap_or_else(|| panic!("cell {c} must offer fate {want}: {opts:?}"));
            st = st.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st.stage == Stage::Moves {
            let c = st.undecided()[0];
            let w = *st.witness();
            st = st.lattice_child_at(Some(c), 0, w);
        }
        if st.stage == Stage::CombatSpells {
            st = st.spell_child(CS_DONE_CHOICE, 0);
        }
        if st.stage == Stage::PostCombatBoard {
            st = st.spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0));
            if st.stage == Stage::PostCombatBoard {
                st = st.spell_child(Unit::WARG.0, f_chip);
            }
            if st.stage == Stage::PostCombatBoard {
                st = st.spell_child(PCB_DONE_CHOICE, 0);
            }
        }
        if st.stage == Stage::EndDurations {
            st = st.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert!(st.done().spells.combat_cards[SpellId::Fester.index()] >= 1);
        assert_eq!(st.done().spells.repeat_spent, 1);
        let after_rf = replay_legal_and_finish(&s_rf, &st);
        assert_eq!(after_rf.cells[e_cell as usize], 0, "enemy Ghost must be dead");

        // 2. Keep-in-hand Repeat(Dismember) vs plain Dismember in S0_ALT_CARD.
        //    Warg (atk 1) chips Ghost (def 4 -> 3 HP left), Dismember deals 3 -> kills Ghost!
        //    With [Dismember, Repeat], S0_ALT_CARD offers plain Dismember vs Repeat(Dismember)!
        let mut s_rd = full46_board(3, 0, &[SpellId::Dismember, SpellId::Repeat], true);
        s_rd.cells[f_chip as usize] = encode_cell(0, Unit::WARG);
        s_rd.cells[e_cell as usize] = encode_cell(1, Unit::GHOST);
        let mut st_rd = StepState::begin(&s_rd, 42);
        st_rd.allow_exile = true;
        while st_rd.stage == Stage::Fates {
            let c = st_rd.undecided()[0];
            let (opts, wits) = st_rd.with_next(c).lattice_options();
            let want = if c == e_cell { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("kill Dismember");
            st_rd = st_rd.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st_rd.stage == Stage::Moves {
            let c = st_rd.undecided()[0];
            let w = *st_rd.witness();
            st_rd = st_rd.lattice_child_at(Some(c), 0, w);
        }
        if st_rd.stage == Stage::CombatSpells {
            st_rd = st_rd.spell_child(CS_DONE_CHOICE, 0);
        }
        if st_rd.stage == Stage::PostCombatBoard {
            st_rd = st_rd.spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0));
            if st_rd.stage == Stage::PostCombatBoard {
                st_rd = st_rd.spell_child(Unit::WARG.0, f_chip);
            }
            if st_rd.stage == Stage::PostCombatBoard {
                st_rd = st_rd.spell_child(PCB_DONE_CHOICE, 0);
            }
        }
        if st_rd.stage == Stage::EndDurations {
            st_rd = st_rd.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert_eq!(st_rd.stage, Stage::CardSettlement);
        assert_eq!(st_rd.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let s0_rd_opts = st_rd.spell_options();
        assert!(
            s0_rd_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Repeat as u8)),
            "keep-in-hand Repeat(Dismember) must be offered in S0_ALT_CARD: {s0_rd_opts:?}"
        );
        let sink_keep = st_rd.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Repeat as u8);
        assert_eq!(sink_keep.done().spells.repeat_spent, 1);
        assert_eq!(
            sink_keep.done().spells.repeat_bounced_plus1[0],
            SpellId::Dismember as u8 + 1
        );
        let after_keep = replay_legal_and_finish(&s_rd, &sink_keep);
        assert_eq!(
            after_keep.spells.as_deref().unwrap().cold.hands[0][SpellId::Dismember.index()],
            1,
            "Dismember must be bounced back into mover's hand by Repeat!"
        );

        // 3. Repeat -> ManaWell under negative mana (Drain, m_0 = -1) (#1617 M5.2 & M7):
        //    - With only 3 cards [ManaWell, Repeat, Shield]: Repeat->ManaWell pays -1 before inf_mana
        //      (`mana_with_well = -2`, `rem_cards_well = 1`, `phi_well = -1 < 0`), so it MUST be pruned!
        //    - With 4 cards [ManaWell, Repeat, Shield, Shield]: `mana_with_well = -2`, `rem_cards_well = 2`,
        //      `phi_well = 0 >= 0`, so Repeat->ManaWell MUST be offered in S0_ALT_CARD and keeps ManaWell!
        let mut s_mw3 = full46_board(
            -1,
            0,
            &[SpellId::ManaWell, SpellId::Repeat, SpellId::Shield],
            true,
        );
        s_mw3.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        let st_mw3 = stay_all_to_joint(&s_mw3, 43);
        let st_mw3 = if st_mw3.stage == Stage::CombatSpells {
            st_mw3.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_mw3
        };
        let mut st_mw3 = st_mw3
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0));
        if st_mw3.stage == Stage::PostCombatBoard {
            st_mw3 = st_mw3.spell_child(PCB_DONE_CHOICE, 0);
        }
        let st_mw3_done = st_mw3
            .spell_child(1, idx(1, 0))
            .spell_child(END_DUR_DONE_CHOICE, 0);
        // With 3 cards & m_0=-1, Repeat->ManaWell is illegal (phi_well = -1 < 0), so no S0 alt!
        assert_ne!(
            st_mw3_done.spell_phase, SPELL_PHASE_S0_ALT_CARD,
            "#1617 M5.2: Repeat->ManaWell must pay -1 before inf_mana (phi_well=-1 < 0 with 3 cards)"
        );

        let mut s_mw = full46_board(
            -1,
            0,
            &[SpellId::ManaWell, SpellId::Repeat, SpellId::Shield, SpellId::Shield],
            true,
        );
        s_mw.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        let st_mw = stay_all_to_joint(&s_mw, 43);
        let st_mw = if st_mw.stage == Stage::CombatSpells {
            st_mw.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_mw
        };
        let mut st_mw = st_mw
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0));
        if st_mw.stage == Stage::PostCombatBoard {
            st_mw = st_mw.spell_child(PCB_DONE_CHOICE, 0);
        }
        let st_mw_s0 = st_mw
            .spell_child(1, idx(1, 0))
            .spell_child(END_DUR_DONE_CHOICE, 0);
        assert_eq!(st_mw_s0.stage, Stage::CardSettlement);
        assert_eq!(st_mw_s0.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let mw_opts = st_mw_s0.spell_options();
        assert!(
            mw_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Repeat as u8)),
            "Repeat->ManaWell must be offered in S0_ALT_CARD: {mw_opts:?}"
        );
        let sink_rmw = st_mw_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Repeat as u8);
        assert_eq!(sink_rmw.done().spells.use_mana_well, 1);
        assert_eq!(
            sink_rmw.done().spells.repeat_bounced_plus1[0],
            SpellId::ManaWell as u8 + 1
        );
        let _after_rmw_tight = replay_legal_and_finish(&s_mw, &sink_rmw);

        // With m_0 = 1 and 2 Undyings cast (1M each -> mana_no_well = -1, mana_with_well = 0 -> 0 EOT debt),
        // Repeat -> ManaWell keeps ManaWell in mover's hand with zero EOT discards!
        let mut s_mw_keep = full46_board(
            1,
            0,
            &[SpellId::ManaWell, SpellId::Repeat, SpellId::Undying, SpellId::Undying],
            true,
        );
        s_mw_keep.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        s_mw_keep.cells[idx(0, 1) as usize] = encode_cell(0, Unit::WARG);
        let st_mwk = stay_all_to_joint(&s_mw_keep, 43);
        let st_mwk = if st_mwk.stage == Stage::CombatSpells {
            st_mwk.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_mwk
        };
        let mut st_mwk = st_mwk
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0))
            .spell_child(Unit::WARG.0, idx(0, 1));
        if st_mwk.stage == Stage::PostCombatBoard {
            st_mwk = st_mwk.spell_child(PCB_DONE_CHOICE, 0);
        }
        let undying_ch = END_DUR_W5_BASE_CHOICE + (SpellId::Undying as u8 - 38);
        let st_mwk_s0 = st_mwk
            .spell_child(undying_ch, idx(1, 0))
            .spell_child(undying_ch, idx(0, 1))
            .spell_child(END_DUR_DONE_CHOICE, 0);
        assert_eq!(st_mwk_s0.stage, Stage::CardSettlement);
        assert_eq!(st_mwk_s0.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let sink_rmwk = st_mwk_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Repeat as u8);
        assert_eq!(sink_rmwk.done().spells.use_mana_well, 1);
        assert_eq!(
            sink_rmwk.done().spells.repeat_bounced_plus1[0],
            SpellId::ManaWell as u8 + 1
        );
        let after_rmw = replay_legal_and_finish(&s_mw_keep, &sink_rmwk);
        assert_eq!(
            after_rmw.spells.as_deref().unwrap().cold.hands[0][SpellId::ManaWell.index()],
            1,
            "ManaWell must remain in mover's hand after Repeat -> ManaWell with 0 EOT debt!"
        );

        // 4. `attacked_mask` PCB `Retreat` (#1617 M6.3): Warg (atk=1) + Crit (x2) kills Skeleton (def=2),
        //    then Retreats via Cat 3 Retreat back to (0,1)!
        let mut s_ret = full46_board(3, 0, &[SpellId::Retreat, SpellId::CriticalHit], true);
        let sk_orig = idx(1, 0);
        let e_sk = idx(2, 0);
        s_ret.cells[sk_orig as usize] = encode_cell(0, Unit::WARG);
        s_ret.cells[e_sk as usize] = encode_cell(1, Unit::SKELETON);
        let mut st_ret = StepState::begin(&s_ret, 44);
        st_ret.allow_exile = true;
        while st_ret.stage == Stage::Fates {
            let c = st_ret.undecided()[0];
            let (opts, wits) = st_ret.with_next(c).lattice_options();
            let want = if c == e_sk { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("Bloodlust kill");
            st_ret = st_ret.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st_ret.stage == Stage::Moves {
            let c = st_ret.undecided()[0];
            let w = *st_ret.witness();
            st_ret = st_ret.lattice_child_at(Some(c), 0, w);
        }
        if st_ret.stage == Stage::CombatSpells {
            st_ret = st_ret.spell_child(CS_DONE_CHOICE, 0);
        }
        assert_eq!(st_ret.stage, Stage::PostCombatBoard);
        let ret_dst = idx(0, 1);
        let mut sink_ret = st_ret
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::WARG.0, ret_dst);
        if sink_ret.stage == Stage::PostCombatBoard {
            sink_ret = sink_ret.spell_child(PCB_DONE_CHOICE, 0);
        }
        if sink_ret.stage == Stage::EndDurations {
            sink_ret = sink_ret.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert_eq!(sink_ret.done().spells.pcb_cards[CAT3_RETREAT], 1);
        let after_ret = replay_legal_and_finish(&s_ret, &sink_ret);
        assert_eq!(after_ret.cells[ret_dst as usize], encode_cell(0, Unit::WARG));

        // 5. S0_ALT_CARD -> S1_WELL coupling (#1617 M6.2): m_0=0, Undying (1M) -> mana_no_well=-1 < 0,
        //    both no_well (phi_no=0) and with_well (phi_well=0) legal => binary S1_WELL choice!
        let mut s_coup = full46_board(0, 0, &[SpellId::ManaWell, SpellId::Undying], true);
        s_coup.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        let st_c = stay_all_to_joint(&s_coup, 45);
        let st_c = if st_c.stage == Stage::CombatSpells {
            st_c.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_c
        };
        let mut st_c_ed = st_c
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0));
        if st_c_ed.stage == Stage::PostCombatBoard {
            st_c_ed = st_c_ed.spell_child(PCB_DONE_CHOICE, 0);
        }
        let mut st_s1 = st_c_ed.spell_child(undying_ch, idx(1, 0));
        if st_s1.stage == Stage::EndDurations {
            st_s1 = st_s1.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert_eq!(st_s1.stage, Stage::CardSettlement);
        assert_eq!(st_s1.spell_phase, SPELL_PHASE_S1_WELL);
        let s1_opts = st_s1.spell_options();
        assert!(s1_opts.contains(&(SETTLE_USE_WELL_CHOICE, 0)));
        assert!(s1_opts.contains(&(SETTLE_SKIP_OR_RANDOM_CHOICE, 0)));

        // 6. Cantrip `+1` mana STILL applies under `inf_mana` when `m_0 < 0` (#1617 M5.2):
        //    `m_0 = -1` (Drained), `inf_mana = true`, hand = `[Retreat, CriticalHit, Shield]`.
        //    Warg kills enemy Skeleton with Crit (0M under inf_mana), Retreats (Cantrip: +1M -> cur_mana = 0!),
        //    so ZERO debt discards happen and `Shield` remains in hand!
        let mut s_inf = full46_board(-1, 0, &[SpellId::Retreat, SpellId::CriticalHit, SpellId::Shield], true);
        s_inf.spells.as_deref_mut().unwrap().inf_mana = true;
        s_inf.cells[sk_orig as usize] = encode_cell(0, Unit::WARG);
        s_inf.cells[e_sk as usize] = encode_cell(1, Unit::SKELETON);
        let mut st_inf = StepState::begin(&s_inf, 46);
        st_inf.allow_exile = true;
        while st_inf.stage == Stage::Fates {
            let c = st_inf.undecided()[0];
            let (opts, wits) = st_inf.with_next(c).lattice_options();
            let want = if c == e_sk { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("crit kill under inf_mana");
            st_inf = st_inf.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st_inf.stage == Stage::Moves {
            let c = st_inf.undecided()[0];
            let w = *st_inf.witness();
            st_inf = st_inf.lattice_child_at(Some(c), 0, w);
        }
        if st_inf.stage == Stage::CombatSpells {
            st_inf = st_inf.spell_child(CS_DONE_CHOICE, 0);
        }
        let mut sink_inf = st_inf
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::WARG.0, ret_dst);
        if sink_inf.stage == Stage::PostCombatBoard {
            sink_inf = sink_inf.spell_child(PCB_DONE_CHOICE, 0);
        }
        if sink_inf.stage == Stage::EndDurations {
            sink_inf = sink_inf.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert_eq!(sink_inf.done().spells.pcb_cards[CAT3_RETREAT], 1);
        assert_eq!(sink_inf.done().spells.n_discards, 0);
        assert_eq!(sink_inf.done().spells.settle_random, 0);
        let after_inf = replay_legal_and_finish(&s_inf, &sink_inf);
        assert_eq!(
            after_inf.spells.as_deref().unwrap().cold.hands[0][SpellId::Shield.index()],
            1,
            "Cantrip Retreat (+1M under inf_mana) must clear -1M Drain debt so Shield is not discarded!"
        );
    }

    #[test]
    fn w5_persistent_soul_catcher_unsummon_sticky_unfreeze_cat4c_hook_b_and_combat_doom() {
        // 1. Persistent + SoulCatcher allows TARGET_UNSUMMON (#1620 M3.1).
        //    Enemy Ghost (persistent=true, def=4) at (1,0) adjacent to friendly Skeleton (atk=5 >= 4) at (0,1)!
        let mut s_sc = full46_board(2, 0, &[], true);
        let e_ghost = idx(1, 0);
        s_sc.cells[idx(0, 1) as usize] = encode_cell(0, Unit::SKELETON);
        s_sc.cells[e_ghost as usize] = encode_cell(1, Unit::GHOST);
        let mut d = UnitDur::EMPTY;
        d.apply_spell(&s_sc.stats_for(1, Unit::GHOST), SpellId::SoulCatcher);
        s_sc.spells.as_deref_mut().unwrap().unit_durs[e_ghost as usize] = d;
        s_sc.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        assert!(s_sc.can_enemy_have_unsummon_fate(e_ghost));
        let st_sc = StepState::begin(&s_sc, 51);
        let (fopts, _) = st_sc.with_next(e_ghost).lattice_options();
        assert!(
            fopts.contains(&TARGET_UNSUMMON),
            "Persistent enemy with SoulCatcher must offer TARGET_UNSUMMON in steps.rs: {fopts:?}"
        );

        // 2. Sticky un-freeze after killing Sticky enemy (#1620 M3.3).
        let mut s_stk = full46_board(2, 0, &[], true);
        let f_pin = idx(1, 0);
        let e_stk = idx(2, 0);
        let f_kill1 = idx(1, 1);
        let f_kill2 = idx(2, 1);
        s_stk.cells[f_pin as usize] = encode_cell(0, Unit::WARG);
        s_stk.cells[e_stk as usize] = encode_cell(1, Unit::SKELETON);
        s_stk.cells[f_kill1 as usize] = encode_cell(0, Unit::WARG);
        s_stk.cells[f_kill2 as usize] = encode_cell(0, Unit::WARG);
        let mut d_stk = UnitDur::EMPTY;
        d_stk.apply_spell(&s_stk.stats_for(1, Unit::SKELETON), SpellId::Sticky);
        s_stk.spells.as_deref_mut().unwrap().unit_durs[e_stk as usize] = d_stk;
        s_stk.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        let mut st_stk = StepState::begin(&s_stk, 52);
        while st_stk.stage == Stage::Fates {
            let c = st_stk.undecided()[0];
            let (opts, wits) = st_stk.with_next(c).lattice_options();
            let want = if c == e_stk { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("kill Sticky");
            st_stk = st_stk.lattice_child_at(Some(c), want, wits[pos]);
        }
        assert_eq!(st_stk.stage, Stage::Moves);
        let (mopts, _) = st_stk.with_next(f_pin).lattice_options();
        let mv_away = MOVE_OFF[f_pin as usize][idx(0, 1) as usize];
        assert!(
            mopts.contains(&mv_away),
            "killing Sticky enemy must un-freeze adjacent friendly unit in Stage::Moves: {mopts:?}"
        );

        // 3. EndDurations Cat 4c (Taunt..SoulCatcher + 2x ImpendingDoom + 3-banner cap) & Hook (b) choose_doom_chips!
        let mut s_doom = full46_board(
            4,
            0,
            &[
                SpellId::ImpendingDoom,
                SpellId::ImpendingDoom,
                SpellId::SoulCatcher,
                SpellId::Taunt,
            ],
            true,
        );
        let f_chip = idx(1, 0);
        let e_t = idx(2, 0);
        s_doom.cells[f_chip as usize] = encode_cell(0, Unit::WARG); // atk = 1
        s_doom.cells[e_t as usize] = encode_cell(1, Unit::GHOST); // def = 4
        let st_d = stay_all_to_joint(&s_doom, 53);
        let st_d = if st_d.stage == Stage::CombatSpells {
            st_d.spell_child(CS_DONE_CHOICE, 0)
        } else {
            st_d
        };
        let mut st_d_ed = st_d
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::WARG.0, f_chip);
        if st_d_ed.stage == Stage::PostCombatBoard {
            st_d_ed = st_d_ed.spell_child(PCB_DONE_CHOICE, 0);
        }
        assert_eq!(st_d_ed.stage, Stage::EndDurations);
        let ed_opts = st_d_ed.spell_options();
        let sc_ch = END_DUR_W5_BASE_CHOICE + (SpellId::SoulCatcher as u8 - 38);
        let taunt_ch = END_DUR_W5_BASE_CHOICE + (SpellId::Taunt as u8 - 38);
        assert!(ed_opts.contains(&(taunt_ch, f_chip)), "Cat 4c Taunt on friend");
        assert!(ed_opts.contains(&(sc_ch, f_chip)), "Cat 4c SoulCatcher on friend");
        assert!(
            ed_opts.contains(&(END_DUR_DOOM_CHOICE, e_t)),
            "Hook (b): ImpendingDoom must be legal on undamaged enemy with ready chipper!"
        );
        let st_d3 = st_d_ed
            .spell_child(END_DUR_DOOM_CHOICE, e_t)
            .spell_child(END_DUR_DOOM_CHOICE, e_t)
            .spell_child(sc_ch, f_chip);
        let sink_d3 = st_d3.spell_child(END_DUR_DONE_CHOICE, 0);
        let _after_d3 = replay_legal_and_finish(&s_doom, &sink_d3);

        // 4. Combat ImpendingDoom kill via leave-play conversion (Warg chips Ghost def=4 with SoulCatcher,
        //    combat ImpendingDoom marks Ghost, Skeleton deals lethal 5 dmg -> SoulCatcher leave-play
        //    converts into instant TARGET_KILL! Verifies no double-deduction of combat_dooms!).
        let mut s_cd = full46_board(3, 0, &[SpellId::ImpendingDoom], true);
        let e_ghost = idx(1, 0);
        let f_warg = idx(0, 1);
        let f_skel = idx(1, 1);
        s_cd.cells[f_warg as usize] = encode_cell(0, Unit::WARG); // atk 1, adjacent to (1,0)
        s_cd.cells[f_skel as usize] = encode_cell(0, Unit::SKELETON); // atk 5, adjacent to (1,0)
        s_cd.cells[e_ghost as usize] = encode_cell(1, Unit::GHOST); // def 4, SoulCatcher
        let mut d_sc = UnitDur::EMPTY;
        d_sc.apply_spell(&s_cd.stats_for(1, Unit::GHOST), SpellId::SoulCatcher);
        s_cd.spells.as_deref_mut().unwrap().unit_durs[e_ghost as usize] = d_sc;
        s_cd.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        let mut st_cd = StepState::begin(&s_cd, 54);
        while st_cd.stage == Stage::Fates {
            let c = st_cd.undecided()[0];
            let (opts, wits) = st_cd.with_next(c).lattice_options();
            let want = if c == e_ghost { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("combat doom kill");
            st_cd = st_cd.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st_cd.stage == Stage::Moves {
            let c = st_cd.undecided()[0];
            let (opts, wits) = st_cd.with_next(c).lattice_options();
            let pos = opts.iter().position(|&o| o == 0).expect("hold move");
            st_cd = st_cd.lattice_child_at(Some(c), 0, wits[pos]);
        }
        if st_cd.stage == Stage::CombatSpells {
            st_cd = st_cd.spell_child(CS_DONE_CHOICE, 0);
        }
        if st_cd.stage == Stage::PostCombatBoard {
            st_cd = st_cd.spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0));
            if st_cd.stage == Stage::PostCombatBoard {
                st_cd = st_cd.spell_child(Unit::WARG.0, f_warg);
            }
            if st_cd.stage == Stage::PostCombatBoard {
                st_cd = st_cd.spell_child(Unit::SKELETON.0, f_skel);
            }
            if st_cd.stage == Stage::PostCombatBoard {
                st_cd = st_cd.spell_child(PCB_DONE_CHOICE, 0);
            }
        }
        if st_cd.stage == Stage::EndDurations {
            st_cd = st_cd.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert_eq!(st_cd.done().spells.combat_dooms, 1);
        let after_cd = replay_legal_and_finish(&s_cd, &st_cd);
        assert_eq!(after_cd.cells[e_ghost as usize], 0, "combat ImpendingDoom must kill enemy");
        assert_eq!(
            after_cd.spells.as_deref().unwrap().cold.hands[0][SpellId::ImpendingDoom.index()],
            0,
            "combat_dooms must be deducted cleanly once"
        );
    }

    #[test]
    fn w6_hook_e_chipper_combat_spells_disp_multi_trap_guard_and_hook_f2_wing_clip() {
        // 1. Hook (e) dynamic chipper promotion (#1618 M4.1).
        let mut s_he_no = full46_board(2, 0, &[], true);
        let sk_cell = idx(0, 2);
        let ghost_cell = idx(2, 2);
        s_he_no.cells[sk_cell as usize] = encode_cell(0, Unit::WARG);
        s_he_no.cells[ghost_cell as usize] = encode_cell(1, Unit::GHOST);
        let mut spec_keep = TurnSpec::empty();
        spec_keep.targets[ghost_cell as usize] = TARGET_STAY;
        spec_keep.targets[idx(4, 4) as usize] = TARGET_STAY;
        let (cm_no, _, _, _) = combat_core_masks(&s_he_no, &spec_keep);
        assert!(!has(cm_no, sk_cell), "without Cat 2a, non-killing walker stays outside C");

        let mut s_he_yes = full46_board(2, 0, &[SpellId::Stumble], true);
        s_he_yes.cells[sk_cell as usize] = encode_cell(0, Unit::WARG);
        s_he_yes.cells[ghost_cell as usize] = encode_cell(1, Unit::GHOST);
        let (cm_yes, _, _, _) = combat_core_masks(&s_he_yes, &spec_keep);
        assert!(
            has(cm_yes, sk_cell),
            "Hook (e): affordable Cat 2a must promote chippable-Keep walker into C!"
        );

        // 2. Stage::CombatSpells non-lethal displacement + trail no-revisit + Hook (f2) WingClip (#1618 M3.3/M4.2/M5).
        let mut s_w6 = full46_board(
            4,
            0,
            &[SpellId::Stumble, SpellId::Trap, SpellId::Trap, SpellId::WingClip],
            true,
        );
        let f_sk = idx(1, 0);
        let c0 = idx(2, 0);
        let c1 = idx(3, 0);
        s_w6.cells[f_sk as usize] = encode_cell(0, Unit::WARG);
        s_w6.cells[c0 as usize] = encode_cell(1, Unit::GHOST); // def = 4
        s_w6.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = c1;
        let st_cs = stay_all_to_joint(&s_w6, 61);
        assert_eq!(st_cs.stage, Stage::CombatSpells);
        let k_01 = MOVE_OFF[c0 as usize][c1 as usize];
        let disp_ch = CS_DISP_BASE_CHOICE + k_01;
        let cs_opts = st_cs.spell_options();
        assert!(
            cs_opts.contains(&(disp_ch, c0)),
            "CombatSpells must offer non-lethal displacement c0->c1: {cs_opts:?}"
        );
        let st_after_disp = st_cs.spell_child(disp_ch, c0);
        let k_10 = MOVE_OFF[c1 as usize][c0 as usize];
        assert!(
            !st_after_disp
                .spell_options()
                .contains(&(CS_DISP_BASE_CHOICE + k_10, c1)),
            "CombatSpells must forbid revisiting prior hex c0 in enemy trail!"
        );
        let mut st_ed = st_after_disp
            .spell_child(CS_DONE_CHOICE, 0)
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0));
        if st_ed.stage == Stage::PostCombatBoard {
            st_ed = st_ed.spell_child(Unit::WARG.0, f_sk);
        }
        if st_ed.stage == Stage::PostCombatBoard {
            st_ed = st_ed.spell_child(PCB_DONE_CHOICE, 0);
        }
        assert_eq!(st_ed.stage, Stage::EndDurations);
        let wc_ch = (SpellId::WingClip as u8) - 27 + 1;
        assert!(
            st_ed.spell_options().contains(&(wc_ch, c1)),
            "Hook (f2): WingClip must be offered on displaced enemy standing on Firestorm terrain!"
        );
        let st_s0 = st_ed
            .spell_child(wc_ch, c1)
            .spell_child(END_DUR_DONE_CHOICE, 0);
        assert_eq!(st_s0.stage, Stage::CardSettlement);
        assert_eq!(st_s0.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let s0_opts = st_s0.spell_options();
        assert!(s0_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Stumble as u8)));
        assert!(s0_opts.contains(&(SETTLE_ALT_CARD_CHOICE, SpellId::Trap as u8)));
        let sink_stumble = st_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Stumble as u8);
        let sink_trap = st_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::Trap as u8);
        let after_stumble = replay_legal_and_finish(&s_w6, &sink_stumble);
        assert_eq!(
            after_stumble.cells[c1 as usize],
            encode_cell(1, Unit::GHOST),
            "displaced enemy Ghost must be at c1 (unrotated side 1)"
        );
        assert_ne!(
            after_stumble.spells.as_deref().unwrap().unit_durs[c1 as usize].flags & DUR_WING_CLIP,
            0,
            "Hook (f2) WingClip must persist onto displaced enemy on Firestorm!"
        );
        let _after_trap = replay_legal_and_finish(&s_w6, &sink_trap);

        // 3. Multi-Trap lethality guard (#1618 M5): Skeleton def=2, chipped 1 by Warg -> rem HP=1 -> 0 Traps allowed!
        let mut s_tg = full46_board(3, 0, &[SpellId::Stumble, SpellId::Trap], true);
        s_tg.cells[f_sk as usize] = encode_cell(0, Unit::WARG);
        s_tg.cells[c0 as usize] = encode_cell(1, Unit::SKELETON);
        let st_tg = stay_all_to_joint(&s_tg, 62);
        let mut st_tg_ed = st_tg
            .spell_child(disp_ch, c0)
            .spell_child(CS_DONE_CHOICE, 0)
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0));
        if st_tg_ed.stage == Stage::PostCombatBoard {
            st_tg_ed = st_tg_ed.spell_child(Unit::WARG.0, f_sk);
        }
        if st_tg_ed.stage == Stage::PostCombatBoard {
            st_tg_ed = st_tg_ed.spell_child(PCB_DONE_CHOICE, 0);
        }
        if st_tg_ed.stage == Stage::EndDurations {
            st_tg_ed = st_tg_ed.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        assert_eq!(st_tg_ed.done().spells.cat2a_cards[SpellId::Stumble.index() - 8], 1);
        assert_eq!(st_tg_ed.done().spells.cat2a_cards[SpellId::Trap.index() - 8], 0);
        let _after_tg = replay_legal_and_finish(&s_tg, &st_tg_ed);
    }

    #[test]
    fn w3456_blockers_b5_to_b11_regression() {
        // B5: Clearable terrain + combat spell (`Fester`) kill must NOT be falsely pruned!
        let mut s_b5 = full46_board(3, 0, &[SpellId::Normalize, SpellId::Fester], true);
        let f_w = idx(1, 0);
        let e_sk = idx(2, 0);
        s_b5.cells[f_w as usize] = encode_cell(0, Unit::WARG); // atk 1
        s_b5.cells[e_sk as usize] = encode_cell(1, Unit::SKELETON); // def 2 -> needs Warg(1)+Fester(1)
        s_b5.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = idx(0, 1);
        let mut st_b5 = StepState::begin(&s_b5, 71);
        while st_b5.stage == Stage::Fates {
            let c = st_b5.undecided()[0];
            let (opts, wits) = st_b5.with_next(c).lattice_options();
            let want = if c == e_sk { TARGET_KILL } else { TARGET_STAY };
            let pos = opts
                .iter()
                .position(|&o| o == want)
                .expect("B5: clearable terrain + Fester kill must NOT be pruned");
            st_b5 = st_b5.lattice_child_at(Some(c), want, wits[pos]);
        }

        // B7: Pure-unit DP & realize_sequential must bail out on Taunt / force_backed!
        let mut s_b7 = full46_board(2, 0, &[], true);
        let f_sk = idx(1, 0);
        let e_z1 = idx(2, 0);
        let e_taunt = idx(1, 1);
        s_b7.cells[f_sk as usize] = encode_cell(0, Unit::SKELETON);
        s_b7.cells[e_z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_b7.cells[e_taunt as usize] = encode_cell(1, Unit::GHOST);
        let mut dt = UnitDur::EMPTY;
        dt.apply_spell(&s_b7.stats_for(1, Unit::GHOST), SpellId::Taunt);
        s_b7.spells.as_deref_mut().unwrap().unit_durs[e_taunt as usize] = dt;
        s_b7.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        let mut sp_b7 = TurnSpec::empty();
        sp_b7.targets[e_z1 as usize] = TARGET_KILL;
        sp_b7.targets[e_taunt as usize] = TARGET_STAY;
        sp_b7.targets[idx(4, 4) as usize] = TARGET_STAY;
        let mut log_b7 = Vec::new();
        assert!(matches!(
            dp_realize_outcome_bounded(&s_b7, &sp_b7, 1024, &mut log_b7),
            DpOutcome::Unsupported
        ));
        assert!(relaxed_dp(&s_b7, &sp_b7, 0, bit(e_z1) | bit(e_taunt), 1024).is_none());
        assert!(realize_sequential(&s_b7, &sp_b7, 0, None).is_none());

        // B8a & B8b: Combat ImpendingDoom Ward is NOT double-counted in combat_ward_mana, and
        // Repeat -> WildCard(0xFE) -> WildCard(0xFE) counts cat2a_cards[WildCard] == 1 (NOT 2)!
        let mut s_b8 = full46_board(8, 0, &[SpellId::Repeat, SpellId::WildCard, SpellId::ImpendingDoom], true);
        s_b8.cells[f_w as usize] = encode_cell(0, Unit::WARG);
        s_b8.cells[e_sk as usize] = encode_cell(1, Unit::GHOST); // def 4
        let mut dw = UnitDur::EMPTY;
        dw.apply_spell(&s_b8.stats_for(1, Unit::GHOST), SpellId::Shield); // +1 Ward, def=8
        s_b8.spells.as_deref_mut().unwrap().unit_durs[e_sk as usize] = dw;
        s_b8.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        let acts_b8 = vec![
            MinionsMove::Attack { from: f_w, to: e_sk },
            MinionsMove::CastSpell { spell: SpellId::ImpendingDoom, target: e_sk },
            MinionsMove::CastSpell { spell: SpellId::Repeat, target: NO_CELL },
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: e_sk,
                target2: WILD_CARD_MODE_DAMAGE,
            },
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: e_sk,
                target2: WILD_CARD_MODE_DAMAGE,
            },
        ];
        let ext_b8 = extract_combat_plan_spends(&s_b8, &acts_b8, true)
            .expect("B8: Repeat->WildCard(0xFE)->WildCard(0xFE) + warded ImpendingDoom");
        assert_eq!(ext_b8.extra.combat_dooms, 1);
        assert_eq!(ext_b8.extra.combat_doom_ward_mana, 1, "Doom ward tracked solely in combat_doom_ward_mana");
        assert_eq!(ext_b8.extra.combat_ward_mana, 2, "Only the two WildCard(0xFE) casts charge combat_ward_mana (1+1)");
        assert_eq!(ext_b8.repeat_spent, 1);
        assert_eq!(
            ext_b8.extra.combat_cat2a_nondisp[SpellId::WildCard.index() - 8],
            1,
            "B8b: Repeat-bounced WildCard must count 1 net card, not 2!"
        );

        // B9a: `enter_post_combat_board` must NOT inflate `PcbCtx.budget.phi_budget` by +1 for ManaWell!
        let mut s_b9 = full46_board(
            0,
            0,
            &[SpellId::ManaWell, SpellId::Dismember, SpellId::Reposition],
            true,
        );
        s_b9.cells[f_w as usize] = encode_cell(0, Unit::WARG); // atk 1
        s_b9.cells[e_sk as usize] = encode_cell(1, Unit::GHOST); // def 4 -> Warg(1)+Dismember(3) kills
        let mut st_b9 = StepState::begin(&s_b9, 72);
        while st_b9.stage == Stage::Fates {
            let c = st_b9.undecided()[0];
            let (opts, wits) = st_b9.with_next(c).lattice_options();
            let want = if c == e_sk { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("Dismember kill");
            st_b9 = st_b9.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st_b9.stage == Stage::Moves {
            let c = st_b9.undecided()[0];
            let (opts, wits) = st_b9.with_next(c).lattice_options();
            let pos = opts.iter().position(|&o| o == 0).expect("hold");
            st_b9 = st_b9.lattice_child_at(Some(c), 0, wits[pos]);
        }
        if st_b9.stage == Stage::CombatSpells {
            st_b9 = st_b9.spell_child(CS_DONE_CHOICE, 0);
        }
        assert_eq!(st_b9.stage, Stage::PostCombatBoard);
        assert_eq!(
            st_b9.pcb_ctx.as_deref().unwrap().budget.phi_budget,
            1,
            "B9a: phi_budget must be exactly 1 (m0=0, h0=3, Dismember spent 1M+1card => phi_no=phi_well=1)"
        );

        // B10b: `retreated_orig_bb_for_moves` tracks a shifted unit back to its post-combat s_cs origin!
        let c_a = idx(1, 0);
        let c_b = idx(1, 1);
        let c_c = idx(0, 1);
        let ret_bb = retreated_orig_bb_for_moves(&[
            MinionsMove::CastSpell2 {
                spell: SpellId::Reposition,
                target: c_a,
                target2: c_b,
            },
            MinionsMove::CastSpell2 {
                spell: SpellId::Retreat,
                target: c_b,
                target2: c_c,
            },
        ]);
        assert_eq!(
            ret_bb,
            bit(c_a),
            "B10b: Retreat after Reposition must record origin cell c_a, not intermediate cell c_b!"
        );

        // B11a & B11b: No CS_NORMALIZE on already-relocated terrain, and no CS terrain ops after post-combat CS_DISP!
        let mut s_b11 = full46_board(
            4,
            0,
            &[
                SpellId::Normalize,
                SpellId::Earthquake,
                SpellId::Stumble,
                SpellId::Stumble,
            ],
            true,
        );
        s_b11.cells[f_w as usize] = encode_cell(0, Unit::WARG);
        s_b11.cells[e_sk as usize] = encode_cell(1, Unit::GHOST);
        s_b11.spells.as_deref_mut().unwrap().terrains[TerrainKind::Earthquake.index()] = idx(0, 2);
        let st_b11 = stay_all_to_joint(&s_b11, 73);
        assert_eq!(st_b11.stage, Stage::CombatSpells);
        // B11a: Relocate Earthquake to (1,1) -> CS_NORMALIZE(1,1) MUST NOT be offered!
        let eq_ch = CS_RELOCATE_BASE_CHOICE + TerrainKind::Earthquake as u8;
        let st_reloc = st_b11.spell_child(eq_ch, idx(1, 1));
        assert!(
            !st_reloc
                .spell_options()
                .contains(&(CS_NORMALIZE_CHOICE, idx(1, 1))),
            "B11a: CS_NORMALIZE must NOT target a terrain kind already relocated in cs_terrain_ops!"
        );
        // B11b: Take a post-combat CS_DISP (2nd Stumble keeps us in CombatSpells) -> NO CS_NORMALIZE / CS_RELOCATE!
        let k_disp = MOVE_OFF[e_sk as usize][idx(2, 1) as usize];
        let st_disp = st_b11.spell_child(CS_DISP_BASE_CHOICE + k_disp, e_sk);
        assert_eq!(st_disp.stage, Stage::CombatSpells);
        assert!(
            st_disp
                .spell_options()
                .iter()
                .all(|&(ch, _)| ch != CS_NORMALIZE_CHOICE
                    && !(CS_RELOCATE_BASE_CHOICE..CS_RELOCATE_BASE_CHOICE + 4).contains(&ch)),
            "B11b: CS_NORMALIZE/CS_RELOCATE must NOT be offered after a post-combat CS_DISP!"
        );

        // R1: Killed displaced enemy MUST NOT be pushed to `combat_disps`, keeping its Ward in
        //     `combat_ward_mana` and card spend in `combat_cat2a_nondisp` (`#1618 M2.1`).
        let mut s_r1 = full46_board(5, 0, &[SpellId::Stumble], true);
        let h_e = idx(2, 0);
        let h_e2 = idx(2, 1);
        let h_fin = idx(3, 1);
        s_r1.cells[f_w as usize] = encode_cell(0, Unit::WARG); // atk 1, adj to (2,0)
        s_r1.cells[h_fin as usize] = encode_cell(0, Unit::SKELETON); // atk 5, adj to (2,1)
        s_r1.cells[h_e as usize] = encode_cell(1, Unit::SKELETON); // def 2 -> 4 with Shield, ward 1
        let mut d_sh = UnitDur::EMPTY;
        d_sh.apply_spell(&s_r1.stats_for(1, Unit::SKELETON), SpellId::Shield);
        s_r1.spells.as_deref_mut().unwrap().unit_durs[h_e as usize] = d_sh;
        s_r1.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        let acts_r1 = vec![
            MinionsMove::Attack { from: f_w, to: h_e },
            MinionsMove::CastSpell2 {
                spell: SpellId::Stumble,
                target: h_e,
                target2: h_e2,
            },
            MinionsMove::Attack {
                from: h_fin,
                to: h_e2,
            },
        ];
        let ext_r1 = extract_combat_plan_spends(&s_r1, &acts_r1, true)
            .expect("R1: chip + Stumble + Skeleton kill");
        assert!(
            ext_r1.combat_disps.is_empty(),
            "R1: killed enemy must be omitted from combat_disps!"
        );
        assert_eq!(ext_r1.extra.combat_ward_mana, 1, "R1: killed enemy's Ward preserved in combat_ward_mana");
        assert_eq!(ext_r1.extra.combat_cat2a_nondisp[0], 1, "R1: Stumble recorded in combat_cat2a_nondisp");
        assert_eq!(ext_r1.extra.combat_cat2a_disp[0], 0);

        // R2: `enumerate_s0_alt_candidates` None branch preserves non-Pareto combat spends (`disp_tier3_search`).
        let mut st_r2 = stay_all_to_joint(&s_b5, 74);
        if st_r2.stage == Stage::CombatSpells {
            st_r2 = st_r2.spell_child(CS_DONE_CHOICE, 0);
        }
        st_r2.combat_pareto = None;
        st_r2.spec.spells.combat_cards[SpellId::Fester.index()] = 1;
        st_r2.spec.spells.combat_ward_mana = 1;
        st_r2.stage = Stage::CardSettlement;
        st_r2.spell_phase = SPELL_PHASE_S0_ALT_CARD;
        let cands_r2 = st_r2.enumerate_s0_alt_candidates();
        assert!(
            !cands_r2.is_empty()
                && cands_r2[0].0.combat_cards[SpellId::Fester.index()] == 1
                && cands_r2[0].0.combat_ward_mana == 1,
            "R2: None combat_pareto branch must preserve non-Pareto combat spends!"
        );

        // R3a: `S1_WELL` must preserve `combat_delta_after_no_well` from `CsState` on legal `Repeat` turns!
        let mut s_r3a = full46_board(
            2,
            0,
            &[SpellId::Repeat, SpellId::Fester, SpellId::Dismember],
            true,
        );
        s_r3a.cells[f_w as usize] = encode_cell(0, Unit::WARG);
        let mut st_r3a = stay_all_to_joint(&s_r3a, 75);
        if st_r3a.stage == Stage::CombatSpells {
            st_r3a = st_r3a.spell_child(CS_DONE_CHOICE, 0);
        }
        st_r3a.spec.spells.repeat_spent = 1;
        st_r3a.spec.spells.repeat_bounced_plus1 = [SpellId::Fester as u8 + 1, 0];
        st_r3a.spec.spells.combat_cards[SpellId::Dismember.index()] = 1;
        if let Some(cs_arc) = st_r3a.cs_state.as_mut() {
            let cs = Arc::make_mut(cs_arc);
            cs.combat_delta_after_no_well = 2; // Dismember(1M) after bounced Fester
            cs.combat_delta_after_with_well = 1;
        }
        st_r3a.stage = Stage::CardSettlement;
        st_r3a.spell_phase = SPELL_PHASE_S1_WELL;
        assert!(
            st_r3a.advance_card_settlement_step(false) && !st_r3a.invalid,
            "R3a: S1_WELL must accept legal Repeat turn using stored combat_delta_after_no_well!"
        );

        // R3b: Bounced combat `Repeat -> Stumble` on a `ward = 1` enemy (`m0 = 1, h0 = 2`) must NOT
        //      double-count its Ward in `delta_after_no_well` (`phi_no = 0`, illegal because
        //      after `Repeat` `mana = 0, rem_cards = 0` so `Stumble(ward=1)` cannot pay `-1 < 0`).
        let mut s_r3b = full46_board(1, 0, &[SpellId::Repeat, SpellId::Stumble], true);
        s_r3b.cells[h_e2 as usize] = encode_cell(1, Unit::GHOST);
        let mut dw3b = UnitDur::EMPTY;
        dw3b.apply_spell(&s_r3b.stats_for(1, Unit::GHOST), SpellId::Shield); // ward = 1
        s_r3b.spells.as_deref_mut().unwrap().unit_durs[h_e2 as usize] = dw3b;
        s_r3b.spells.as_deref_mut().unwrap().refresh_has_any_dur();
        let mut sp_r3b = SpellTurnSpec::EMPTY;
        sp_r3b.repeat_spent = 1;
        sp_r3b.repeat_bounced_plus1 = [SpellId::Stumble as u8 + 1, 0];
        assert!(sp_r3b.push_disp(EnemyDisp::new(h_e, h_e2)));
        let ev_r3b = SpellEvalCtx::from_base_and_board_with_combat_delta(
            &s_r3b,
            &s_r3b,
            &sp_r3b,
            false,
            0,
            0,
            0,
            1,
            [0; 5],
        )
        .expect("eval ctx");
        assert_eq!(ev_r3b.delta_after_no_well, 0, "R3b: bounced combat Stumble Ward must not enter delta_after");
        assert!(
            !ev_r3b.phi.is_legal(ev_r3b.count_s),
            "R3b: m0=1, h0=2 Repeat->Stumble(ward=1) must be illegal!"
        );

        // R4: Non-PCB `spawn_locked = false` turn with `spell_assist` (`Fester`) + non-combat friend
        //     must NOT overwrite `post_opt` in `finish_moves`!
        let mut s_r4 = full46_board(3, 2, &[SpellId::Fester], false);
        s_r4.spells.as_deref_mut().unwrap().cold_mut().active_mask &= !CAT3_SPELL_MASK;
        s_r4.cells[f_w as usize] = encode_cell(0, Unit::WARG); // combat unit
        s_r4.cells[idx(0, 2) as usize] = encode_cell(0, Unit::ZOMBIE); // non-combat unit
        s_r4.cells[e_sk as usize] = encode_cell(1, Unit::SKELETON); // def 2 -> needs Warg(1)+Fester(1)
        let mut st_r4 = StepState::begin(&s_r4, 76);
        while st_r4.stage == Stage::Fates {
            let c = st_r4.undecided()[0];
            let (opts, wits) = st_r4.with_next(c).lattice_options();
            let want = if c == e_sk { TARGET_KILL } else { TARGET_STAY };
            let pos = opts.iter().position(|&o| o == want).expect("R4 Fester kill");
            st_r4 = st_r4.lattice_child_at(Some(c), want, wits[pos]);
        }
        while st_r4.stage == Stage::Moves {
            let c = st_r4.undecided()[0];
            let (opts, wits) = st_r4.with_next(c).lattice_options();
            let pos = opts.iter().position(|&o| o == 0).expect("hold");
            st_r4 = st_r4.lattice_child_at(Some(c), 0, wits[pos]);
        }
        assert_eq!(st_r4.stage, Stage::Spawns, "R4: non-PCB spell-assist turn must enter Stage::Spawns");
        assert_eq!(
            st_r4.spec.spells.combat_cards[SpellId::Fester.index()],
            1,
            "R4: finish_moves must preserve combat_cards[Fester] without clobbering post_opt!"
        );
    }

    /// Reproduces the exact re-entrancy call chain caught by Full-46 soak (`#27`):
    /// `combat_check_exile` -> `combat_decide_with_terrain` -> `attack_part_combat_only` ->
    /// `steps::turn_actions` -> `exact_complete_exile` -> `combat_check_exile` on a state with
    /// multiple clearable terrains where `realize_attack` & `realize_sequential` fall short
    /// (delayed move-attack-exile relay onto `b=(2,2)`: `f_2` at `b` moves to `d=(2,1)` and in
    /// the same greedy `M` pass `f_3` at `e=(2,3)` (`32 > 22`) immediately plugs `b`, blocking
    /// `f_ex` at `a=(3,2)` from staging at `b` to kill `e_tgt=(1,2)` and exile; meanwhile ground
    /// `f_mover` must cross `Flood` cleared via `Normalize(Flood)` while unrelated `Earthquake`
    /// remains clearable on `s0`).
    /// Also verifies zero `EXACT_CACHE` reverse-poisoning and zero `MEMO`/`XMEMO` poisoning.
    #[test]
    fn terrain_reentry_combat_check_exile_no_panic_no_poison() {
        // Two clearable terrains: `Flood` at (1,0) blocks ground Zombie f_mover (0,1)->(1,0);
        // `Earthquake` at (4,0) stays clearable even AFTER `Normalize(Flood)` so
        // `terrain_clear_masks(&s0) > 1` still holds inside `attack_part_combat_only(&s0, &fc, true)`!
        let mut s = full46_board(4, 0, &[SpellId::Normalize, SpellId::Normalize], true);
        let h_flood = idx(1, 0);
        let h_eq = idx(4, 0);
        let f_mover = idx(0, 1); // ground Zombie moving onto Flood (1,0)
        let d = idx(2, 1); // destination of f_2 (cell 12)
        let b = idx(2, 2); // sole common neighbor of a=(3,2) and e_tgt=(1,2) (cell 22)
        let a = idx(3, 2); // f_ex (Skeleton, atk 5, speed 1, blink): moves 23->22, kills 21, exiles
        let e_cell = idx(2, 3); // f_3 (Zombie, cell 32 > 22): declared to end on b=(2,2)
        let e_tgt = idx(1, 2); // enemy Ghost (def 4) at (1,2), out of range of a=(3,2)
        s.cells[f_mover as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[b as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[a as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[e_cell as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[e_tgt as usize] = encode_cell(1, Unit::GHOST);
        {
            let sp = s.spells.as_deref_mut().expect("spells");
            sp.terrains[TerrainKind::Flood.index()] = h_flood;
            sp.terrains[TerrainKind::Earthquake.index()] = h_eq;
        }
        assert!(terrain_clear_masks(&s) > 1, "base must have clearable terrains");

        let mut spec = TurnSpec::empty();
        spec.targets[e_tgt as usize] = TARGET_KILL;
        spec.moves[idx(0, 0) as usize] = 0;
        spec.moves[f_mover as usize] = MOVE_OFF[f_mover as usize][h_flood as usize];
        spec.moves[b as usize] = MOVE_OFF[b as usize][d as usize];
        spec.moves[a as usize] = MOVE_EXILE;
        spec.moves[e_cell as usize] = MOVE_OFF[e_cell as usize][b as usize];

        let fated: Vec<u8> = cells(side_bb(&s, 1)).collect();
        let moved: Vec<u8> = cells(side_bb(&s, 0)).collect();

        // Confirm that even after `Normalize(Flood)`, pure `realize_attack` and
        // `realize_sequential` fall short (greedy `M` plugs `b` with `f_3` before `f_ex` can
        // relay), so `attack_part_combat_only(&s0, ...)` MUST fall through to
        // `steps::turn_actions` -> `exact_complete_exile` -> re-entrant `combat_check_exile`!
        let mv_norm = MinionsMove::CastSpell {
            spell: SpellId::Normalize,
            target: h_flood,
        };
        assert!(Minions::is_legal(&s, &mv_norm), "Normalize(Flood) must be legal");
        let s0_norm = Minions::apply(&s, &mv_norm);
        assert!(
            terrain_clear_masks(&s0_norm) > 1,
            "partial-clear s0 must still have clearable Earthquake"
        );
        let r_fast = realize_attack(&s0_norm, &spec);
        assert!(
            r_fast.next.winner == 0
                && (r_fast.fidelity.done_kills < r_fast.fidelity.declared_kills
                    || r_fast.fidelity.done_moves < r_fast.fidelity.declared_moves),
            "fast realizer must fall short so attack_part_combat_only hits turn_actions fallback"
        );
        assert!(
            realize_sequential(&s0_norm, &spec, 0, None).is_none(),
            "realize_sequential must also fall short so turn_actions hits exact_complete"
        );

        // 1. Pre-check: `attack_part_combat_only` MUST reject `s` (Flood blocks f_mover; must not
        //    silently truncate `Normalize` into `Ok((s, []))` or poison `MEMO`/`XMEMO`).
        let r_pre = attack_part_combat_only(&s, &spec, true);
        assert!(
            r_pre.is_err(),
            "attack_part_combat_only must reject when terrain blocks combat, got: {:?}",
            r_pre.map(|(_, acts)| acts)
        );
        assert_ne!(
            known_realizable_status(&s, &spec),
            FastCheck::Impossible,
            "in_terrain_solve must not poison MEMO with FastCheck::Impossible"
        );

        // 2. Top-level `combat_check_exile` enters `combat_decide_with_terrain`, clears Flood via
        //    `Normalize(Flood)` -> `s0` (still has clearable Earthquake!), calls
        //    `attack_part_combat_only(&s0, &fc, true)` -> `turn_actions` -> `exact_complete_exile`
        //    -> re-entrant `combat_check_exile`: must NOT panic or recurse infinitely!
        let res = combat_check_exile(&s, &spec, &fated, &moved, true)
            .expect("combat_check_exile must decide")
            .expect("combat_check_exile must accept via Normalize(Flood) + delayed exile relay");
        let (_, acts) = res;
        assert!(
            acts.iter().any(|m| matches!(
                m,
                MinionsMove::CastSpell {
                    spell: SpellId::Normalize,
                    target,
                } if *target == h_flood
            )),
            "realized actions must clear Flood via Normalize: {acts:?}"
        );
        assert!(
            !acts.iter().any(|m| matches!(
                m,
                MinionsMove::CastSpell {
                    spell: SpellId::Normalize,
                    target,
                } if *target == h_eq
            )),
            "re-entrant solve must NOT clear unrelated Earthquake: {acts:?}"
        );
        // Replay every realized action through `Minions::is_legal` and check final state.
        let mut cur = s.clone();
        for mv in &acts {
            assert!(
                Minions::is_legal(&cur, mv),
                "replayed move {mv:?} illegal on state"
            );
            cur = Minions::apply(&cur, mv);
        }
        assert!(cur.piece_at(e_tgt).is_none(), "target enemy must be killed");
        assert_eq!(
            cur.piece_at(h_flood),
            Some((0, Unit::ZOMBIE)),
            "f_mover must reach cleared Flood hex"
        );
        assert_eq!(
            cur.piece_at(d),
            Some((0, Unit::ZOMBIE)),
            "f_2 must vacate b to d"
        );
        assert_eq!(
            cur.piece_at(b),
            Some((0, Unit::ZOMBIE)),
            "f_3 must move into b after f_ex exiles"
        );
        assert!(cur.piece_at(a).is_none(), "f_ex must be exiled");
        assert_eq!(
            cur.terrains()[TerrainKind::Earthquake.index()],
            h_eq,
            "Earthquake must remain untouched"
        );

        // 3. Top-level `exact_complete_exile` populates `EXACT_CACHE` with the `Normalize` path;
        //    a subsequent `attack_part_combat_only` MUST still reject (no `EXACT_CACHE` reverse
        //    poisoning!).
        let cached_path =
            exact_complete_exile(&s, &spec, true).expect("top-level exact_complete_exile ok");
        assert!(
            cached_path.iter().any(|m| matches!(
                m,
                MinionsMove::CastSpell {
                    spell: SpellId::Normalize,
                    ..
                }
            )),
            "top-level path must use Normalize"
        );
        assert!(
            attack_part_combat_only(&s, &spec, true).is_err(),
            "attack_part_combat_only must not accept cached Normalize path from EXACT_CACHE"
        );
    }

    /// Exactness & performance test for `StepState::spell_options` in `Stage::PostCombatBoard`:
    /// verifies (1) every fast-accepted and fast-rejected `(choice, cell)` matches the brute-force
    /// `pcb_feasible` reference oracle 100% across randomized Wave-6 PCB states and multi-step
    /// child traversals, and (2) a pathological `2× Spawn + mounted Necro + Portal + Reposition`
    /// node finishes `spell_options()` rapidly without hanging!
    #[test]
    fn spells_wave6_pcb_spell_options_exact_soundness_and_perf() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x9CB0_500D_0089);

        // Helper: brute-force reference `spell_options` directly via `pcb_feasible` (no fast-accept/reject).
        let brute_pcb_options = |st: &StepState| -> Vec<(u8, u8)> {
            let post = st.post.as_deref().expect("post");
            let ctx = st.pcb_ctx.as_deref().expect("pcb_ctx");
            let necro_move = st.pcb_necro_move();
            let mut ref_out = Vec::new();
            if pcb_feasible_complete_checked(post, ctx, necro_move, &st.spec.spawns) {
                ref_out.push((PCB_DONE_CHOICE, 0));
            }
            if let Some(ni) = ctx.necro_idx {
                if necro_move == NO_MOVE {
                    let reach = ctx.units[ni].reach_0;
                    let n_orig = ctx.necro_orig;
                    for k in 0..N_OFFSETS as u8 {
                        let dst = MOVE_DEST[n_orig as usize][k as usize];
                        if dst == NO_CELL
                            || !has(reach, dst)
                            || st.spec.spawns[dst as usize] != 0
                        {
                            continue;
                        }
                        if pcb_feasible(ctx, k, &st.spec.spawns, false) {
                            ref_out.push((PCB_NECRO_BASE_CHOICE + k, n_orig));
                        }
                    }
                }
            }
            let mut occ = ctx.e_keep;
            for c in 0..NUM_CELLS {
                if st.spec.spawns[c] != 0 {
                    occ |= bit(c as u8);
                }
            }
            if ctx.necro_orig != NO_CELL
                && necro_move != NO_MOVE
                && (necro_move as usize) < N_OFFSETS
            {
                let ndst = MOVE_DEST[ctx.necro_orig as usize][necro_move as usize];
                if ndst != NO_CELL {
                    occ |= bit(ndst);
                }
            }
            let mut next = st.spec.spawns;
            for t in 1..NUM_UNITS as u8 {
                if !ctx.type_occupied[t as usize] {
                    continue;
                }
                for h in 0..NUM_CELLS as u8 {
                    if has(occ, h) {
                        continue;
                    }
                    next[h as usize] = t;
                    if pcb_feasible(ctx, necro_move, &next, false) {
                        ref_out.push((t, h));
                    }
                    next[h as usize] = 0;
                }
            }
            ref_out.sort_unstable();
            ref_out
        };

        // 1. Randomized Wave-6 PCB states: verify 100% exact equality between fast `spell_options()`
        //    and brute-force `pcb_feasible` across initial AND stepped PCB nodes!
        let mut nodes_verified = 0usize;
        for trial in 0..16u32 {
            let pool = [
                SpellId::Reposition,
                SpellId::Retreat,
                SpellId::Spawn,
                SpellId::LesserSpawn,
                SpellId::Farspawn,
                SpellId::RaiseZombie,
                SpellId::Portal,
            ];
            let mut hand = vec![SpellId::Reposition];
            for &sid in &pool {
                if rng.gen_bool(0.45) {
                    hand.push(sid);
                }
            }
            let mut s = full46_board(
                rng.gen_range(0..=3),
                rng.gen_range(0..=8),
                &hand,
                trial % 5 == 0,
            );
            if trial % 2 == 0 {
                s.necros[0] = NECRO_MOUNTED;
            }
            s.reinforcements[0][Unit::ZOMBIE.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=2);
            s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] =
                rng.gen_range(0..=1);
            let types = [Unit::ZOMBIE, Unit::SKELETON, Unit::WARG, Unit::GHOST];
            let mut used = bit(idx(0, 0)) | bit(idx(4, 4));
            for _ in 0..rng.gen_range(2..=4) {
                let c = idx(rng.gen_range(0..=5), rng.gen_range(0..=5));
                if !has(used, c) {
                    used |= bit(c);
                    s.cells[c as usize] = encode_cell(0, types[rng.gen_range(0..types.len())]);
                }
            }
            if trial % 3 == 0 {
                let c_ter = idx(rng.gen_range(1..=4), rng.gen_range(1..=4));
                if !has(used, c_ter) {
                    s.spells.as_deref_mut().unwrap().terrains
                        [TerrainKind::Firestorm.index()] = c_ter;
                }
            }

            let mut st = stay_all_to_joint(&s, 900 + u64::from(trial));
            if st.stage == Stage::CombatSpells {
                st = st.spell_child(CS_DONE_CHOICE, 0);
            }
            if st.stage != Stage::PostCombatBoard {
                continue;
            }

            for step in 0..3usize {
                if st.stage != Stage::PostCombatBoard {
                    break;
                }
                let got = st.spell_options();
                let expected = brute_pcb_options(&st);
                assert_eq!(
                    got, expected,
                    "trial {trial} step {step}: spell_options mismatch vs brute-force pcb_feasible!"
                );
                nodes_verified += 1;

                // Pick a random non-DONE option to step deeper into PCB (testing both Necro & spawn commits).
                let non_done: Vec<(u8, u8)> = got
                    .into_iter()
                    .filter(|&(ch, _)| ch != PCB_DONE_CHOICE)
                    .collect();
                if non_done.is_empty() {
                    break;
                }
                let (ch, cell) = non_done[rng.gen_range(0..non_done.len())];
                st = st.spell_child(ch, cell);
            }
        }
        assert!(
            nodes_verified >= 20,
            "expected >=20 Wave-6 PCB nodes verified, got {nodes_verified}"
        );

        // 2. Pathological `#89` soak node: `2× Spawn + 2× Reposition + Portal + LesserSpawn + Farspawn
        //    + RaiseZombie` + uncommitted mounted Necro + 8 minions across 4 types.
        let mut s_path = full46_board(
            6,
            6,
            &[
                SpellId::Spawn,
                SpellId::Spawn,
                SpellId::Reposition,
                SpellId::Reposition,
                SpellId::Portal,
                SpellId::LesserSpawn,
                SpellId::Farspawn,
                SpellId::RaiseZombie,
            ],
            false,
        );
        s_path.necros[0] = NECRO_MOUNTED;
        s_path.cells[idx(0, 0) as usize] = 0;
        s_path.cells[idx(4, 4) as usize] = 0;
        s_path.cells[idx(3, 3) as usize] = encode_cell(0, Unit::NECROMANCER);
        s_path.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        s_path.reinforcements[0][Unit::ZOMBIE.reinforcement_slot().unwrap()] = 1;
        for &(c, u) in &[
            (idx(1, 2), Unit::ZOMBIE),
            (idx(2, 2), Unit::ZOMBIE),
            (idx(1, 4), Unit::SKELETON),
            (idx(5, 3), Unit::SKELETON),
            (idx(2, 5), Unit::WARG),
            (idx(4, 5), Unit::WARG),
            (idx(5, 5), Unit::GHOST),
            (idx(6, 4), Unit::GHOST),
        ] {
            s_path.cells[c as usize] = encode_cell(0, u);
        }
        let mut st_path = stay_all_to_joint(&s_path, 1089);
        if st_path.stage == Stage::CombatSpells {
            st_path = st_path.spell_child(CS_DONE_CHOICE, 0);
        }
        assert_eq!(st_path.stage, Stage::PostCombatBoard);
        let t_start = Instant::now();
        let opts_path = st_path.spell_options();
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        assert!(!opts_path.is_empty());
        assert!(
            elapsed_ms < 250.0,
            "pathological PCB spell_options took {elapsed_ms:.2} ms ({} options)",
            opts_path.len()
        );
        eprintln!(
            "[steps_pcb_perf] verified_nodes={nodes_verified} pathological_spell_options={elapsed_ms:.2}ms ({} options)",
            opts_path.len()
        );
    }
}
