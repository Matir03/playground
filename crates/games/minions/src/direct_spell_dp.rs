//! Direct Pure-Rust Exact Case-Splitting + R2a/R2b FPT DP Spell-Combat Solver.
//!
//! Front-ends `TurnSat::new_with_spells` (`sat::spell_sat_complete`) with a zero-allocation
//! stack fast path for cold near-leaf (`Q = 1`) and hot (`Q >> 1`) Wave-4/5/6 spell-combat
//! queries, avoiding C++ CaDiCaL solver construction/teardown (~1–5 ms) whenever a query can
//! be decided directly in pure Rust (~1–20 µs).
//!
//! ## Asymmetric Trust Contract (`#203` Item 2)
//! - **`DirectResult::Witness(spec, actions)`:** ALWAYS replay-verified by
//!   `sat::verify(base, &spec, &actions).is_ok()` on the caller's own `base` (100% sound
//!   accept, works even outside `DirectCompleteDomain` — e.g., partial fixes, B3, `Repeat`,
//!   Wave-5 triggers, or fixed terrain masks).
//! - **`DirectResult::Refuted(core)`:** Returned ONLY for universal structural impossibilities
//!   (enemy Necromancer kill, contradictory/illegal fixed moves, persistent unsummon under
//!   `!has_w5`) OR inside an explicit, conservative `DirectCompleteDomain` predicate where the
//!   relaxed fixed-destination attack+spell problem is proved exhaustively UNSAT.
//! - **`DirectResult::EscalateToSat`:** Every query outside `DirectCompleteDomain` (or hitting
//!   search caps / move-attack deadlock cycles) without a verified witness cleanly falls
//!   through to `sat::spell_sat_complete` (`0` false refutes, `0` invalid witnesses).
//!
//! Toggle via `LATTICE_DIRECT_SPELL_DP=1` (default ON; `0` bypasses directly to `TurnSat`).

use std::env::var as env_var;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use playground_core::Game;

use crate::bitboard::{bit, cells, has, reachable, Bb};
use crate::game::{attack_ring, Minions, MinionsMove, MinionsState, MAX_CYCLE};
use crate::legal::disp_tier2_may_help_spec;
use crate::map::{dist, NO_CELL, NUM_CELLS};
use crate::sat::{
    has_combat_spells, has_disp_spells, populate_combat_spell_spec, spell_sat_complete,
    verify as sat_verify, Fix, SatResult,
};
use crate::spells::{SpellId, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON};
use crate::terrain_solve::TerrainClearInfo;
use crate::turn::{
    attack_part_combat_only_fast, move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, NO_MOVE,
    TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::Attack;

/// Stack capacity for friends / enemies on `board10` (`NUM_CELLS = 100`).
pub const MAX_UNITS: usize = 32;
/// Maximum simultaneous fixed combat targets (`KILL`/`UNSUMMON`) in exact Stage 3 DP.
pub const MAX_DIRECT_TARGETS: usize = 8;
/// Maximum coupled-attacker branch-and-bound nodes before escalating to `TurnSat`.
pub const NODE_CAP: usize = 2048;
/// Maximum concrete strikes recorded per leaf plan.
const MAX_STRIKES: usize = 64;

/// Live hit counter: queries decided with a `sat_verify`-checked direct witness.
pub static DIRECT_SPELL_DP_WITNESS: AtomicU64 = AtomicU64::new(0);
/// Live hit counter: queries soundly refuted directly without constructing CaDiCaL.
pub static DIRECT_SPELL_DP_REFUTED: AtomicU64 = AtomicU64::new(0);
/// Live hit counter: queries escalated to `TurnSat` (`spell_sat_complete`).
pub static DIRECT_SPELL_DP_ESCALATE: AtomicU64 = AtomicU64::new(0);

/// Returns `(witness, refuted, escalate)` cumulative hit counts.
#[inline]
pub fn direct_spell_dp_stats() -> (u64, u64, u64) {
    (
        DIRECT_SPELL_DP_WITNESS.load(Ordering::Relaxed),
        DIRECT_SPELL_DP_REFUTED.load(Ordering::Relaxed),
        DIRECT_SPELL_DP_ESCALATE.load(Ordering::Relaxed),
    )
}

/// Env toggle `LATTICE_DIRECT_SPELL_DP` (default `true`; set to `0`/`false`/`off` to bypass).
#[inline]
pub fn direct_spell_dp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match env_var("LATTICE_DIRECT_SPELL_DP") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"),
        Err(_) => true,
    })
}

/// Outcome of the direct pure-Rust exact spell-combat solver.
pub enum DirectResult {
    /// Complete combat declaration + legal action sequence verified by `sat::verify`.
    Witness(TurnSpec, Vec<MinionsMove>),
    /// Soundly refuted inside the exact completeness domain (or universal structural check).
    Refuted(Vec<Fix>),
    /// Could not decide directly within the complete domain; escalate to `TurnSat`.
    EscalateToSat,
}

/// Lightweight per-`base` spell-hand classification (`0` heap allocations).
#[derive(Clone, Copy, Debug, Default)]
pub struct CombatSpellProfile {
    pub side_zero: bool,
    pub spells_enabled: bool,
    pub hand_fester: u8,
    pub hand_dismember: u8,
    pub hand_unsummon: u8,
    pub hand_wc: u8,
    pub hand_trap: u8,
    pub hand_crit: u8,
    pub hand_cleave: u8,
    pub hand_sunder: u8,
    pub hand_itv: u8,
    pub hand_um: u8,
    pub hand_doom: u8,
    pub k_1a: u8,
    pub k_1b: u8,
    pub k_1c: u8,
    pub k_disp: u8,
    pub k_mw: u8,
    pub k_rep: u8,
    pub phi_0: i32,
    pub can_cast_any: bool,
    pub base_inf: bool,
    pub has_mode_b: bool,
    pub repeat_armed: bool,
    pub has_crit_stacks: bool,
    pub has_force_backed: bool,
    pub has_enemy_doom: bool,
    pub has_w5_triggers: bool,
}

impl CombatSpellProfile {
    /// Extract combat spell inventory and budget flags directly from `base` on the stack.
    #[inline]
    pub fn from_state(base: &MinionsState) -> Self {
        let mut p = Self {
            side_zero: base.side == 0,
            spells_enabled: base.spells_enabled,
            base_inf: base.side_has_inf_mana(base.side),
            has_w5_triggers: base.has_any_enemy_w5_trigger(),
            ..Self::default()
        };
        if !base.spells_enabled {
            return p;
        }
        let Some(sp) = base.spells.as_deref() else {
            return p;
        };
        let me = base.side;
        let active = sp.cold.active_mask;
        let hand = &sp.cold.hands[me as usize];
        let count_of = |sid: SpellId| -> u8 {
            if (active & sid.bit()) != 0 {
                hand[sid.index()]
            } else {
                0
            }
        };
        p.hand_fester = count_of(SpellId::Fester);
        p.hand_dismember = count_of(SpellId::Dismember);
        p.hand_unsummon = count_of(SpellId::Unsummon);
        p.hand_wc = count_of(SpellId::WildCard);
        p.hand_trap = count_of(SpellId::Trap);
        p.hand_crit = count_of(SpellId::CriticalHit);
        p.hand_cleave = count_of(SpellId::Cleave);
        p.hand_sunder = count_of(SpellId::Sunder);
        p.hand_itv = count_of(SpellId::IntoTheVoid);
        p.hand_um = count_of(SpellId::UnholyMight);
        p.hand_doom = count_of(SpellId::ImpendingDoom);
        p.k_mw = count_of(SpellId::ManaWell);
        p.k_rep = count_of(SpellId::Repeat).min(2);

        p.k_1a = p
            .hand_fester
            .saturating_add(p.hand_dismember)
            .saturating_add(p.hand_unsummon)
            .saturating_add(p.hand_wc)
            .saturating_add(p.hand_trap);
        p.k_1b = p.hand_crit;
        p.k_1c = p
            .hand_cleave
            .saturating_add(p.hand_sunder)
            .saturating_add(p.hand_itv)
            .saturating_add(p.hand_um);
        p.k_disp = count_of(SpellId::Stumble)
            .saturating_add(count_of(SpellId::DoubleStumble))
            .saturating_add(count_of(SpellId::ForceBack))
            .saturating_add(p.hand_wc)
            .saturating_add(p.hand_trap);

        let m0 = i32::from(sp.mana);
        let h0 = i32::from(sp.cold.hand_size(me));
        p.phi_0 = m0 + h0;
        p.can_cast_any = p.phi_0 >= 0;
        p.has_mode_b = p.can_cast_any && !p.base_inf && p.k_mw > 0 && p.phi_0 >= 1;
        p.repeat_armed = sp.repeat_spell;
        p.has_crit_stacks = sp.crit_stacks.iter().any(|&c| c > 0);
        p.has_force_backed = sp.force_backed != 0;
        if sp.has_any_dur {
            for e in cells(base.side_bb(1 - me)) {
                if sp.unit_durs[e as usize].doom_count() > 0 {
                    p.has_enemy_doom = true;
                    break;
                }
            }
        }
        p
    }

    #[inline]
    pub fn has_unencoded_midturn(&self) -> bool {
        self.repeat_armed || self.has_crit_stacks || self.has_force_backed || self.has_enemy_doom
    }

    /// Maximum single-target / total Cat 1a damage possible from hand alone (upper bound).
    #[inline]
    fn max_cat1a_damage(&self, any_persistent: bool) -> u16 {
        if !self.can_cast_any || self.phi_0 <= 0 {
            return 0;
        }
        let u_dmg = if any_persistent {
            u16::from(self.hand_unsummon)
        } else {
            0
        };
        u16::from(self.hand_fester)
            + u16::from(self.hand_dismember) * 3
            + u16::from(self.hand_wc)
            + u16::from(self.hand_trap)
            + u_dmg
    }
}

/// Explicit conservative 16-flag completeness predicate (`#203` Item 2), aligned 1-to-1
/// with `SpellAlgorithmComplexity.lean::DirectCompleteDomainFlags`.
#[derive(Clone, Copy, Debug)]
pub struct DirectCompleteDomain {
    pub side_zero: bool,
    pub spells_enabled: bool,
    pub no_not_fixes: bool,
    pub no_w5_triggers: bool,
    pub no_unencoded_midturn: bool,
    pub no_force_backed: bool,
    pub clearable_masks_le_1: bool,
    pub no_disp_help: bool,
    pub no_repeat_in_hand: bool,
    pub no_cat1c_in_hand: bool,
    pub all_fates_fixed: bool,
    pub all_moves_fixed: bool,
    pub no_move_exile: bool,
    pub within_unit_and_target_caps: bool,
    pub not_search_capped: bool,
    pub no_realize_failure: bool,
}

impl DirectCompleteDomain {
    /// Exact 16-flag completeness predicate (`inDirectCompleteDomain`).
    #[inline]
    pub fn is_direct_complete_domain(&self) -> bool {
        self.side_zero
            && self.spells_enabled
            && self.no_not_fixes
            && self.no_w5_triggers
            && self.no_unencoded_midturn
            && self.no_force_backed
            && self.clearable_masks_le_1
            && self.no_disp_help
            && self.no_repeat_in_hand
            && self.no_cat1c_in_hand
            && self.all_fates_fixed
            && self.all_moves_fixed
            && self.no_move_exile
            && self.within_unit_and_target_caps
            && self.not_search_capped
            && self.no_realize_failure
    }
}

#[derive(Clone, Copy)]
struct FriendInfo {
    cell: u8,
    speed: u8,
    range: u8,
    lumbering: bool,
    necro: bool,
    can_move: bool,
    can_attack: bool,
    attack: Attack,
    flurry: bool,
    rem_cap: u8,
    fixed_move: Option<u8>,
    fixed_dest: u8,
    fix_idx: usize,
}

impl Default for FriendInfo {
    fn default() -> Self {
        Self {
            cell: NO_CELL,
            speed: 0,
            range: 0,
            lumbering: false,
            necro: false,
            can_move: false,
            can_attack: false,
            attack: Attack::Damage(0),
            flurry: false,
            rem_cap: 0,
            fixed_move: None,
            fixed_dest: NO_CELL,
            fix_idx: usize::MAX,
        }
    }
}

#[derive(Clone, Copy)]
struct EnemyInfo {
    cell: u8,
    def: u16,
    init_dmg: u16,
    ward: u8,
    persistent: bool,
    necro: bool,
    fixed_fate: Option<u8>,
    fix_idx: usize,
}

impl Default for EnemyInfo {
    fn default() -> Self {
        Self {
            cell: NO_CELL,
            def: 0,
            init_dmg: 0,
            ward: 0,
            persistent: false,
            necro: false,
            fixed_fate: None,
            fix_idx: usize::MAX,
        }
    }
}

struct ParsedQuery {
    friends: [FriendInfo; MAX_UNITS],
    nf: usize,
    enemies: [EnemyInfo; MAX_UNITS],
    ne: usize,
    friend_idx: [u8; NUM_CELLS],
    enemy_idx: [u8; NUM_CELLS],
    has_not_fixes: bool,
    has_move_exile: bool,
    all_fates_fixed: bool,
    all_moves_fixed: bool,
    exceeded_unit_cap: bool,
}

impl ParsedQuery {
    fn parse(base: &MinionsState, fixes: &[Fix]) -> Result<Self, Vec<Fix>> {
        let mut q = Self {
            friends: [FriendInfo::default(); MAX_UNITS],
            nf: 0,
            enemies: [EnemyInfo::default(); MAX_UNITS],
            ne: 0,
            friend_idx: [NO_CELL; NUM_CELLS],
            enemy_idx: [NO_CELL; NUM_CELLS],
            has_not_fixes: false,
            has_move_exile: false,
            all_fates_fixed: true,
            all_moves_fixed: true,
            exceeded_unit_cap: false,
        };
        let me = base.side;
        for c in 0..NUM_CELLS as u8 {
            let Some((sd, unit)) = base.piece_at(c) else {
                continue;
            };
            if sd == me {
                if q.nf >= MAX_UNITS {
                    q.exceeded_unit_cap = true;
                    continue;
                }
                let ust = base.unsticky_stats_at(c);
                let fi = q.nf;
                q.friend_idx[c as usize] = fi as u8;
                q.friends[fi] = FriendInfo {
                    cell: c,
                    speed: ust.speed,
                    range: ust.range,
                    lumbering: ust.lumbering,
                    necro: ust.necromancer,
                    can_move: base.can_move_piece(c),
                    can_attack: base.can_attack_piece(c, unit),
                    attack: ust.attack,
                    flurry: ust.flurry,
                    rem_cap: base.remaining_attack_capacity(c, unit),
                    fixed_move: None,
                    fixed_dest: NO_CELL,
                    fix_idx: usize::MAX,
                };
                q.nf += 1;
            } else {
                if q.ne >= MAX_UNITS {
                    q.exceeded_unit_cap = true;
                    continue;
                }
                let est = base.effective_stats_at(c);
                let ei = q.ne;
                q.enemy_idx[c as usize] = ei as u8;
                q.enemies[ei] = EnemyInfo {
                    cell: c,
                    def: est.defense,
                    init_dmg: base.damage_on(c),
                    ward: est.ward,
                    persistent: est.persistent,
                    necro: est.necromancer,
                    fixed_fate: None,
                    fix_idx: usize::MAX,
                };
                q.ne += 1;
            }
        }

        for (idx, &f) in fixes.iter().enumerate() {
            match f {
                Fix::Fate { cell, t } => {
                    if (cell as usize) < NUM_CELLS {
                        let ei = q.enemy_idx[cell as usize];
                        if ei != NO_CELL {
                            let e = &mut q.enemies[ei as usize];
                            if e.necro && t == TARGET_KILL {
                                return Err(vec![f]);
                            }
                            if let Some(prev) = e.fixed_fate {
                                if prev != t {
                                    return Err(vec![fixes[e.fix_idx], f]);
                                }
                            } else {
                                e.fixed_fate = Some(t);
                                e.fix_idx = idx;
                            }
                        }
                    }
                }
                Fix::Move { cell, k } => {
                    if (cell as usize) < NUM_CELLS {
                        let fi = q.friend_idx[cell as usize];
                        if fi != NO_CELL {
                            let fr = &mut q.friends[fi as usize];
                            let kn = if k == NO_MOVE { 0 } else { k };
                            if let Some(prev) = fr.fixed_move {
                                if prev != kn {
                                    return Err(vec![fixes[fr.fix_idx], f]);
                                }
                            } else {
                                fr.fixed_move = Some(kn);
                                fr.fix_idx = idx;
                                if kn == MOVE_EXILE {
                                    q.has_move_exile = true;
                                    fr.fixed_dest = NO_CELL;
                                } else if kn == 0 {
                                    fr.fixed_dest = cell;
                                } else if let Some(d) = move_dest_opt(cell as usize, kn) {
                                    fr.fixed_dest = d as u8;
                                } else {
                                    return Err(vec![f]);
                                }
                            }
                        }
                    }
                }
                Fix::NotMove { cell, k } => {
                    q.has_not_fixes = true;
                    if (cell as usize) < NUM_CELLS {
                        let fi = q.friend_idx[cell as usize];
                        if fi != NO_CELL {
                            let fr = &q.friends[fi as usize];
                            let kn = if k == NO_MOVE { 0 } else { k };
                            if fr.fixed_move == Some(kn) {
                                return Err(vec![fixes[fr.fix_idx], f]);
                            }
                        }
                    }
                }
                Fix::NotFate { cell, t } => {
                    q.has_not_fixes = true;
                    if (cell as usize) < NUM_CELLS {
                        let ei = q.enemy_idx[cell as usize];
                        if ei != NO_CELL {
                            let e = &q.enemies[ei as usize];
                            if e.fixed_fate == Some(t) {
                                return Err(vec![fixes[e.fix_idx], f]);
                            }
                        }
                    }
                }
            }
        }

        // Re-check NotMove/NotFate against later positive fixes in `fixes`.
        if q.has_not_fixes {
            for &f in fixes {
                match f {
                    Fix::NotMove { cell, k } if (cell as usize) < NUM_CELLS => {
                        let fi = q.friend_idx[cell as usize];
                        if fi != NO_CELL {
                            let kn = if k == NO_MOVE { 0 } else { k };
                            if q.friends[fi as usize].fixed_move == Some(kn) {
                                return Err(vec![fixes[q.friends[fi as usize].fix_idx], f]);
                            }
                        }
                    }
                    Fix::NotFate { cell, t } if (cell as usize) < NUM_CELLS => {
                        let ei = q.enemy_idx[cell as usize];
                        if ei != NO_CELL && q.enemies[ei as usize].fixed_fate == Some(t) {
                            return Err(vec![fixes[q.enemies[ei as usize].fix_idx], f]);
                        }
                    }
                    _ => {}
                }
            }
        }

        for ei in 0..q.ne {
            if q.enemies[ei].fixed_fate.is_none() {
                q.all_fates_fixed = false;
                break;
            }
        }
        for fi in 0..q.nf {
            if q.friends[fi].fixed_move.is_none() {
                q.all_moves_fixed = false;
                break;
            }
        }
        Ok(q)
    }
}

/// Drop-in replacement front-ending `sat::spell_sat_complete(base, fixes, allow_exile)`.
///
/// Honors `LATTICE_DIRECT_SPELL_DP=0` bypass for clean A/B benchmarking.
pub(crate) fn spell_combat_complete(
    base: &MinionsState,
    fixes: &[Fix],
    allow_exile: bool,
) -> SatResult {
    if !direct_spell_dp_enabled() {
        return spell_sat_complete(base, fixes, allow_exile);
    }
    if !has_combat_spells(base) {
        return spell_sat_complete(base, fixes, allow_exile);
    }
    match try_solve_direct(base, fixes, allow_exile) {
        DirectResult::Witness(spec, order) => {
            DIRECT_SPELL_DP_WITNESS.fetch_add(1, Ordering::Relaxed);
            SatResult::Witness(spec, order)
        }
        DirectResult::Refuted(core) => {
            DIRECT_SPELL_DP_REFUTED.fetch_add(1, Ordering::Relaxed);
            SatResult::Refuted(core)
        }
        DirectResult::EscalateToSat => {
            DIRECT_SPELL_DP_ESCALATE.fetch_add(1, Ordering::Relaxed);
            spell_sat_complete(base, fixes, allow_exile)
        }
    }
}

/// Core multi-stage direct pure-Rust exact spell-combat solver.
pub fn try_solve_direct(
    base: &MinionsState,
    fixes: &[Fix],
    allow_exile: bool,
) -> DirectResult {
    // ── Stage 0a: Parse fixes & universal structural impossibilities ─────────────────────────
    let q = match ParsedQuery::parse(base, fixes) {
        Ok(q) => q,
        Err(core) => return DirectResult::Refuted(core),
    };
    if q.exceeded_unit_cap {
        return DirectResult::EscalateToSat;
    }
    let prof = CombatSpellProfile::from_state(base);
    if !prof.side_zero || !prof.spells_enabled {
        return DirectResult::EscalateToSat;
    }

    if let Some(core) = check_structural_impossibilities(base, &prof, &q, fixes, allow_exile) {
        return DirectResult::Refuted(core);
    }

    // ── Stage 0b: Fast 0-spell pure-unit realization on complete specs ───────────────────────
    if q.all_fates_fixed && q.all_moves_fixed && !q.has_not_fixes && !prof.has_w5_triggers {
        let fc_spec = build_spec_from_fixed(&q);
        if let Ok((_, acts)) = attack_part_combat_only_fast(base, &fc_spec, allow_exile) {
            let mut spec_out = fc_spec;
            populate_combat_spell_spec(base, &acts, &mut spec_out);
            if sat_verify(base, &spec_out, &acts).is_ok() {
                return DirectResult::Witness(spec_out, acts);
            }
        }
    }

    // Compute `clearable_masks` lazily (1 ns when no terrain/blockade is on the board).
    let clearable_masks = if base.has_any_terrain_or_blockade() {
        TerrainClearInfo::compute(base).clearable_masks
    } else {
        1
    };

    // ── Stage 0c: Zero-alloc Static SpellHallBound pre-reject (complete AND partial!) ────────
    if !q.has_not_fixes
        && !prof.has_w5_triggers
        && !prof.has_unencoded_midturn()
        && prof.k_rep == 0
        && prof.k_1c == 0
        && clearable_masks <= 1
    {
        if !static_spell_hall_feasible(base, &prof, &q)
            && !disp_may_help_parsed(base, &q, allow_exile)
        {
            return DirectResult::Refuted(fixes.to_vec());
        }
    }

    // ── Stage 3 (Complete fixed-dest queries) vs Stage 2 (Partial queries) ──────────────────
    if q.all_fates_fixed && q.all_moves_fixed && !q.has_move_exile {
        let mut f_dest = [NO_CELL; MAX_UNITS];
        for fi in 0..q.nf {
            f_dest[fi] = q.friends[fi].fixed_dest;
        }
        let mut e_fate = [TARGET_STAY; MAX_UNITS];
        for ei in 0..q.ne {
            e_fate[ei] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
        }

        let outcome = solve_fixed_dest_exact(base, &prof, &q, &f_dest, &e_fate);
        match outcome {
            FixedSolveOutcome::Witness(spec, acts) => return DirectResult::Witness(spec, acts),
            FixedSolveOutcome::ExhaustedUnsat => {
                // Witness-only Stage 3b lift if Cat 1c (B3) is in hand.
                if prof.k_1c > 0 && !prof.has_w5_triggers && !q.has_not_fixes {
                    if let Some((spec, acts)) =
                        try_single_b3_witness(base, &prof, &q, &f_dest, &e_fate)
                    {
                        return DirectResult::Witness(spec, acts);
                    }
                }
                let m_targets = count_combat_targets(&e_fate, q.ne);
                let domain = DirectCompleteDomain {
                    side_zero: prof.side_zero,
                    spells_enabled: prof.spells_enabled,
                    no_not_fixes: !q.has_not_fixes,
                    no_w5_triggers: !prof.has_w5_triggers,
                    no_unencoded_midturn: !(prof.repeat_armed || prof.has_crit_stacks || prof.has_enemy_doom),
                    no_force_backed: !prof.has_force_backed,
                    clearable_masks_le_1: clearable_masks <= 1,
                    no_disp_help: !disp_may_help_parsed(base, &q, allow_exile),
                    no_repeat_in_hand: prof.k_rep == 0,
                    no_cat1c_in_hand: prof.k_1c == 0,
                    all_fates_fixed: q.all_fates_fixed,
                    all_moves_fixed: q.all_moves_fixed,
                    no_move_exile: !q.has_move_exile,
                    within_unit_and_target_caps: !q.exceeded_unit_cap
                        && m_targets <= MAX_DIRECT_TARGETS,
                    not_search_capped: true,
                    no_realize_failure: true,
                };
                if domain.is_direct_complete_domain() {
                    return DirectResult::Refuted(fixes.to_vec());
                }
                return DirectResult::EscalateToSat;
            }
            FixedSolveOutcome::CappedOrRealizeFailed => {
                return DirectResult::EscalateToSat;
            }
        }
    }

    // ── Stage 2: Partial-query witness completion (Witness-ONLY, never false-refutes!) ───────
    if !q.has_not_fixes && !q.has_move_exile {
        if let Some((spec, acts)) = try_partial_witness(base, &prof, &q) {
            return DirectResult::Witness(spec, acts);
        }
    }

    DirectResult::EscalateToSat
}

/// Stage 0a: Universal structural impossibilities valid for BOTH partial and complete queries.
fn check_structural_impossibilities(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    allow_exile: bool,
) -> Option<Vec<Fix>> {
    // 1. Enemy fate legality (persistent unsummon under `!has_w5`, enemy necro unsummon).
    let mut stay_enemies_bb: Bb = 0;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if let Some(t) = e.fixed_fate {
            if t == TARGET_UNSUMMON && (e.necro || (e.persistent && !prof.has_w5_triggers)) {
                return Some(vec![fixes[e.fix_idx]]);
            }
            if t == TARGET_STAY {
                stay_enemies_bb |= bit(e.cell);
            }
        }
    }

    // 2. Friend move legality & duplicate destination check.
    let mut used_dest_owner = [NO_CELL; NUM_CELLS];
    let clearable_masks = if base.has_any_terrain_or_blockade() {
        TerrainClearInfo::compute(base).clearable_masks
    } else {
        1
    };

    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        let Some(k) = fr.fixed_move else {
            continue;
        };
        if k == MOVE_EXILE {
            if !allow_exile || fr.necro {
                return Some(vec![fixes[fr.fix_idx]]);
            }
            continue;
        }
        let d = fr.fixed_dest;
        if d == NO_CELL || (d as usize) >= NUM_CELLS {
            return Some(vec![fixes[fr.fix_idx]]);
        }
        let prev = used_dest_owner[d as usize];
        if prev != NO_CELL {
            return Some(vec![
                fixes[q.friends[prev as usize].fix_idx],
                fixes[fr.fix_idx],
            ]);
        }
        used_dest_owner[d as usize] = fi as u8;

        if d != fr.cell {
            if !fr.can_move || fr.speed == 0 {
                return Some(vec![fixes[fr.fix_idx]]);
            }
            if dist(fr.cell, d) > u32::from(fr.speed) {
                return Some(vec![fixes[fr.fix_idx]]);
            }
            if clearable_masks <= 1 {
                let ust = base.unsticky_stats_at(fr.cell);
                if has(base.blocked_enter_bb_for_stats(&ust), d) {
                    return Some(vec![fixes[fr.fix_idx]]);
                }
            }
            // Destination occupied by a fixed `TARGET_STAY` enemy or enemy Necromancer.
            let ei_at_d = q.enemy_idx[d as usize];
            if ei_at_d != NO_CELL {
                let e = &q.enemies[ei_at_d as usize];
                if e.necro {
                    return Some(vec![fixes[fr.fix_idx]]);
                }
                if e.fixed_fate == Some(TARGET_STAY)
                    && !disp_may_help_parsed(base, q, allow_exile)
                {
                    return Some(vec![fixes[fr.fix_idx], fixes[e.fix_idx]]);
                }
            }
            // Optimistic BFS reachability avoiding ONLY `STAY` enemies (static board, no W5/disp).
            if clearable_masks <= 1 && !prof.has_w5_triggers && !has_disp_spells(base) {
                let ust = base.unsticky_stats_at(fr.cell);
                let pass_opt = base.passable_bb_for_stats(&ust, stay_enemies_bb);
                let reach = reachable(bit(fr.cell), ust.speed, pass_opt);
                if !has(reach, d) {
                    return Some(vec![fixes[fr.fix_idx]]);
                }
            }
        }
    }
    None
}

/// Check `disp_tier2_may_help_spec` lazily ONLY when `has_disp_spells(base)` is true.
fn disp_may_help_parsed(base: &MinionsState, q: &ParsedQuery, allow_exile: bool) -> bool {
    if !has_disp_spells(base) {
        return false;
    }
    let mut spec = TurnSpec::default();
    spec.moves = [NO_MOVE; NUM_CELLS];
    let mut fated = [0u8; MAX_UNITS];
    let mut nfated = 0usize;
    for ei in 0..q.ne {
        if let Some(t) = q.enemies[ei].fixed_fate {
            spec.targets[q.enemies[ei].cell as usize] = t;
            fated[nfated] = q.enemies[ei].cell;
            nfated += 1;
        }
    }
    let mut moved = [0u8; MAX_UNITS];
    let mut nmoved = 0usize;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            spec.moves[q.friends[fi].cell as usize] = k;
            moved[nmoved] = q.friends[fi].cell;
            nmoved += 1;
        }
    }
    disp_tier2_may_help_spec(base, &spec, &fated[..nfated], &moved[..nmoved], allow_exile)
}

/// Build a `TurnSpec` from a complete `ParsedQuery` (`all_fates_fixed && all_moves_fixed`).
fn build_spec_from_fixed(q: &ParsedQuery) -> TurnSpec {
    let mut spec = TurnSpec::default();
    spec.moves = [NO_MOVE; NUM_CELLS];
    for fi in 0..q.nf {
        let c = q.friends[fi].cell as usize;
        spec.moves[c] = q.friends[fi].fixed_move.unwrap_or(0);
    }
    for ei in 0..q.ne {
        let c = q.enemies[ei].cell as usize;
        spec.targets[c] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
    }
    spec
}

/// Stage 0c: Zero-alloc Static `SpellHallBound` (`Mode A || Mode B`) for `k_rep == 0 && k_1c == 0`.
///
/// Soundly checks necessary per-target and global damage / `Phi` bounds for BOTH complete and
/// partial queries (optimistically allowing open friends to move anywhere within `speed` avoiding
/// only `TARGET_STAY` enemies and permanent obstacles).
fn static_spell_hall_feasible(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
) -> bool {
    let mut stay_enemies_bb: Bb = 0;
    let mut any_fixed_target = false;
    let mut any_persistent_kill = false;
    for ei in 0..q.ne {
        match q.enemies[ei].fixed_fate {
            Some(TARGET_STAY) => stay_enemies_bb |= bit(q.enemies[ei].cell),
            Some(TARGET_KILL) => {
                any_fixed_target = true;
                if q.enemies[ei].persistent {
                    any_persistent_kill = true;
                }
            }
            Some(TARGET_UNSUMMON) => {
                any_fixed_target = true;
            }
            _ => {}
        }
    }
    if !any_fixed_target {
        return true;
    }

    // Optimistic operating-hex bitboard per friend (exact singleton when fixed non-exile).
    let mut op_hexes = [0u128; MAX_UNITS];
    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        if !fr.can_attack || matches!(fr.attack, Attack::Damage(0)) {
            continue;
        }
        match fr.fixed_move {
            Some(k) if k != MOVE_EXILE => {
                let d = fr.fixed_dest;
                if d != NO_CELL && !(fr.lumbering && d != fr.cell) {
                    op_hexes[fi] = bit(d);
                }
            }
            _ => {
                let mut bb = bit(fr.cell);
                if fr.can_move && !fr.lumbering && fr.speed > 0 {
                    let ust = base.unsticky_stats_at(fr.cell);
                    let pass_opt = base.passable_bb_for_stats(&ust, stay_enemies_bb);
                    bb |= reachable(bit(fr.cell), ust.speed, pass_opt)
                        & !base.blocked_enter_bb_for_stats(&ust)
                        & !stay_enemies_bb;
                }
                op_hexes[fi] = bb;
            }
        }
    }

    let max_cat1a_all = prof.max_cat1a_damage(any_persistent_kill);
    let can_bounce_spell = prof.can_cast_any
        && prof.phi_0 >= 1
        && (prof.hand_unsummon > 0 || prof.hand_wc > 0);

    let mut total_need: u32 = 0;
    let mut friend_hits_any_kill = [false; MAX_UNITS];
    let mut friend_top_crit = [0u16; MAX_UNITS];

    // Per-target minimum `Phi` needed under Mode A and Mode B.
    let mut min_phi_a: i32 = 0;
    let mut min_phi_b: i32 = 0;
    let mut need_bounce_spells: u16 = 0;

    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        let Some(fate) = e.fixed_fate else {
            continue;
        };
        if fate == TARGET_STAY {
            continue;
        }

        let mut opt_dmg: u16 = 0;
        let mut opt_can_uns = false;
        let mut opt_can_chip = e.init_dmg > 0;
        let mut best_c0: u16 = 0;
        let mut best_c1: u16 = 0;

        for fi in 0..q.nf {
            if op_hexes[fi] == 0 {
                continue;
            }
            let fr = &q.friends[fi];
            let ring = attack_ring(e.cell, fr.range) & !bit(e.cell);
            if (op_hexes[fi] & ring) == 0 {
                continue;
            }
            match fr.attack {
                Attack::Damage(0) => {}
                Attack::Damage(_) if fr.flurry => {
                    let cap = u16::from(fr.rem_cap);
                    if cap > 0 {
                        if fate == TARGET_KILL {
                            opt_dmg = opt_dmg.saturating_add(cap);
                            opt_can_chip = true;
                            friend_hits_any_kill[fi] = true;
                            push_top2(&mut best_c0, &mut best_c1, cap);
                            if cap > friend_top_crit[fi] {
                                friend_top_crit[fi] = cap;
                            }
                        } else if e.init_dmg + 1 < e.def {
                            opt_can_chip = true;
                        }
                    }
                }
                Attack::Damage(d) => {
                    let d16 = u16::from(d);
                    if fate == TARGET_KILL {
                        opt_dmg = opt_dmg.saturating_add(d16);
                        opt_can_chip = true;
                        friend_hits_any_kill[fi] = true;
                        push_top2(&mut best_c0, &mut best_c1, d16);
                        if d16 > friend_top_crit[fi] {
                            friend_top_crit[fi] = d16;
                        }
                    } else if e.init_dmg + d16 < e.def {
                        opt_can_chip = true;
                    }
                }
                Attack::Unsummon(_) => {
                    let stars = u16::from(fr.rem_cap);
                    if stars > 0 {
                        if e.persistent {
                            if fate == TARGET_KILL {
                                opt_dmg = opt_dmg.saturating_add(stars);
                                opt_can_chip = true;
                                friend_hits_any_kill[fi] = true;
                                push_top2(&mut best_c0, &mut best_c1, 1);
                                if stars >= 2 {
                                    push_top2(&mut best_c0, &mut best_c1, 1);
                                }
                                if 1 > friend_top_crit[fi] {
                                    friend_top_crit[fi] = 1;
                                }
                            }
                        } else if fate == TARGET_UNSUMMON {
                            opt_can_uns = true;
                        }
                    }
                }
            }
        }

        if fate == TARGET_UNSUMMON {
            if !opt_can_uns {
                if !opt_can_chip || !can_bounce_spell {
                    return false;
                }
                need_bounce_spells += 1;
                let w = i32::from(e.ward);
                let cheap_cost = if prof.hand_unsummon > 0 { 0 } else { 1 };
                let cost_a = if prof.base_inf {
                    1
                } else {
                    1 + cheap_cost + w
                };
                min_phi_a = min_phi_a.saturating_add(cost_a);
                min_phi_b = min_phi_b.saturating_add(1);
            }
        } else {
            let need = e.def.saturating_sub(e.init_dmg);
            total_need += u32::from(need);
            if need > opt_dmg {
                if !opt_can_chip && best_c0 == 0 {
                    return false;
                }
                let max_crit = match prof.hand_crit {
                    0 => 0,
                    1 => best_c0,
                    _ => best_c0.saturating_add(best_c1),
                };
                let max_sp_e = prof.max_cat1a_damage(e.persistent).saturating_add(max_crit);
                if opt_dmg.saturating_add(max_sp_e) < need {
                    return false;
                }
                let deficit = need - opt_dmg;
                let (pa, pb) =
                    min_phi_for_kill_deficit(prof, e.persistent, e.ward, deficit, best_c0, best_c1);
                if pa == i32::MAX && pb == i32::MAX {
                    return false;
                }
                min_phi_a = min_phi_a.saturating_add(pa);
                min_phi_b = min_phi_b.saturating_add(pb);
            }
        }
    }

    if need_bounce_spells > u16::from(prof.hand_unsummon) + u16::from(prof.hand_wc) {
        return false;
    }

    // Check Mode A or Mode B `Phi` lower bound.
    let mode_a_ok = prof.can_cast_any && min_phi_a <= prof.phi_0;
    let mode_b_ok = prof.has_mode_b && min_phi_b <= prof.phi_0 - 1;
    if (min_phi_a > 0 || min_phi_b > 0) && !mode_a_ok && !mode_b_ok {
        return false;
    }

    // Global damage capacity bound across all friends hitting any fixed `TARGET_KILL` enemy.
    if total_need > 0 {
        let mut total_unit_cap: u32 = 0;
        let mut g_c0: u16 = 0;
        let mut g_c1: u16 = 0;
        for fi in 0..q.nf {
            if !friend_hits_any_kill[fi] {
                continue;
            }
            let fr = &q.friends[fi];
            let cap = match fr.attack {
                Attack::Damage(0) => 0,
                Attack::Damage(_) if fr.flurry => u32::from(fr.rem_cap),
                Attack::Damage(d) => u32::from(d),
                Attack::Unsummon(_) => u32::from(fr.rem_cap),
            };
            total_unit_cap += cap;
            if matches!(fr.attack, Attack::Unsummon(_)) {
                for _ in 0..fr.rem_cap.min(2) {
                    push_top2(&mut g_c0, &mut g_c1, 1);
                }
            } else {
                push_top2(&mut g_c0, &mut g_c1, friend_top_crit[fi]);
            }
        }
        let max_global_crit = match prof.hand_crit {
            0 => 0u32,
            1 => u32::from(g_c0),
            _ => u32::from(g_c0) + u32::from(g_c1),
        };
        if total_unit_cap + u32::from(max_cat1a_all) + max_global_crit < total_need {
            return false;
        }
    }

    true
}

/// Exact minimum `Phi` needed on a single `TARGET_KILL` target to cover `deficit > 0`
/// in `(mode_a_phi, mode_b_phi)` (`i32::MAX` if impossible in that mode).
fn min_phi_for_kill_deficit(
    prof: &CombatSpellProfile,
    persistent: bool,
    ward: u8,
    deficit: u16,
    b0: u16,
    b1: u16,
) -> (i32, i32) {
    let solve_mode = |inf: bool, budget: i32| -> i32 {
        if budget <= 0 {
            return i32::MAX;
        }
        let w = i32::from(ward);
        let c0 = if inf { 1 } else { 1 + w };
        let c1 = if inf { 1 } else { 2 + w };
        let avail_cr = u8::from(b0 > 0) + u8::from(b1 > 0);
        let max_cr = avail_cr.min(prof.hand_crit);
        let mut best = i32::MAX;
        for cr in 0..=max_cr {
            let cr_cost = i32::from(cr) * c1;
            if cr_cost >= best || cr_cost > budget {
                break;
            }
            let gain = match cr {
                0 => 0,
                1 => b0,
                _ => b0.saturating_add(b1),
            };
            let after_cr = deficit.saturating_sub(gain);
            if after_cr == 0 {
                best = best.min(cr_cost);
                break;
            }
            let max_d = prof.hand_dismember.min(after_cr.div_ceil(3) as u8);
            for d in 0..=max_d {
                let d_cost = i32::from(d) * c1;
                if cr_cost + d_cost >= best || cr_cost + d_cost > budget {
                    break;
                }
                let r = after_cr.saturating_sub(u16::from(d) * 3) as u8;
                let max_tr = if r >= 1 && prof.hand_trap > 0 { 1 } else { 0 };
                for tr in 0..=max_tr {
                    let r1 = r - tr;
                    let u_use = if persistent {
                        prof.hand_unsummon.min(r1)
                    } else {
                        0
                    };
                    let r2 = r1 - u_use;
                    let f_use = prof.hand_fester.min(r2);
                    let r3 = r2 - f_use;
                    let wc_use = prof.hand_wc.min(r3);
                    if wc_use < r3 {
                        continue;
                    }
                    let cost = cr_cost
                        + d_cost
                        + i32::from(tr + wc_use) * c1
                        + i32::from(u_use + f_use) * c0;
                    if cost <= budget && cost < best {
                        best = cost;
                    }
                }
            }
        }
        best
    };

    let pa = if prof.can_cast_any {
        solve_mode(prof.base_inf, prof.phi_0)
    } else {
        i32::MAX
    };
    let pb = if prof.has_mode_b {
        solve_mode(true, prof.phi_0 - 1)
    } else {
        i32::MAX
    };
    (pa, pb)
}

#[inline]
fn push_top2(b0: &mut u16, b1: &mut u16, v: u16) {
    if v >= *b0 {
        *b1 = *b0;
        *b0 = v;
    } else if v > *b1 {
        *b1 = v;
    }
}

#[inline]
fn count_combat_targets(e_fate: &[u8; MAX_UNITS], ne: usize) -> usize {
    let mut m = 0usize;
    for &t in &e_fate[..ne] {
        if t != TARGET_STAY {
            m += 1;
        }
    }
    m
}

// ── Stage 3: Exact R2a/R2b Fixed-Dest Attack + Spell Allocation + Realization ────────────────

#[derive(Clone, Copy, Default)]
struct TargetInfo {
    cell: u8,
    fate: u8,
    def: u16,
    init_dmg: u16,
    need: u16,
    ward: u8,
    persistent: bool,
}

#[derive(Clone, Copy, Default)]
struct CoupledAttacker {
    fi: u8,
    mask: u8,
    is_flurry: bool,
    is_uns: bool,
    dmg: u8,
    rem_cap: u8,
}

#[derive(Clone, Copy, Default)]
struct StrikeEntry {
    fi: u8,
    ti: u8,
    /// For flurry: explicit split damage; for non-flurry Damage: `d`; for Unsummon: `1` (per star).
    amount: u8,
    is_flurry_split: bool,
    is_uns_attack: bool,
    /// Crit bonus (`amount` for damage/flurry, `1` for persistent unsummon star, `0` for non-pers bounce).
    crit_bonus: u16,
}

#[derive(Clone, Copy, Default)]
struct TargetSpellPlan {
    crit: u8,
    dismember: u8,
    trap: u8,
    unsummon: u8,
    fester: u8,
    wc_dmg: u8,
    wc_uns: u8,
}

enum FixedSolveOutcome {
    Witness(TurnSpec, Vec<MinionsMove>),
    ExhaustedUnsat,
    CappedOrRealizeFailed,
}

struct CoupledSearchCtx<'a> {
    base: &'a MinionsState,
    prof: &'a CombatSpellProfile,
    q: &'a ParsedQuery,
    f_dest: &'a [u8; MAX_UNITS],
    e_fate: &'a [u8; MAX_UNITS],
    targets: [TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    coupled: [CoupledAttacker; MAX_UNITS],
    nc: usize,
    rem_max_dmg: [[u16; MAX_DIRECT_TARGETS]; MAX_UNITS + 1],
    rem_can_uns: [[bool; MAX_DIRECT_TARGETS]; MAX_UNITS + 1],
    rem_can_chip: [[bool; MAX_DIRECT_TARGETS]; MAX_UNITS + 1],
    rem_total_dmg: [u32; MAX_UNITS + 1],
    max_global_spell_dmg: u32,
    nodes: usize,
    capped: bool,
    any_plan_failed_realize: bool,
    witness: Option<(TurnSpec, Vec<MinionsMove>)>,
}

struct LeafState {
    unit_dmg: [u16; MAX_DIRECT_TARGETS],
    bounced: [bool; MAX_DIRECT_TARGETS],
    chipped: [bool; MAX_DIRECT_TARGETS],
    crit_top2: [(u16, u16); MAX_DIRECT_TARGETS],
    strikes: [StrikeEntry; MAX_STRIKES],
    n_strikes: usize,
}

impl LeafState {
    fn new(targets: &[TargetInfo; MAX_DIRECT_TARGETS], m: usize) -> Self {
        let mut st = Self {
            unit_dmg: [0; MAX_DIRECT_TARGETS],
            bounced: [false; MAX_DIRECT_TARGETS],
            chipped: [false; MAX_DIRECT_TARGETS],
            crit_top2: [(0, 0); MAX_DIRECT_TARGETS],
            strikes: [StrikeEntry::default(); MAX_STRIKES],
            n_strikes: 0,
        };
        for ti in 0..m {
            st.chipped[ti] = targets[ti].init_dmg > 0;
        }
        st
    }

    #[inline]
    fn push_strike(&mut self, entry: StrikeEntry) -> bool {
        if self.n_strikes >= MAX_STRIKES {
            return false;
        }
        self.strikes[self.n_strikes] = entry;
        self.n_strikes += 1;
        true
    }
}

/// Exact fixed-destination R2a/R2b solver (attack allocation + exact spell DP + realization).
fn solve_fixed_dest_exact(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    f_dest: &[u8; MAX_UNITS],
    e_fate: &[u8; MAX_UNITS],
) -> FixedSolveOutcome {
    // 1. Collect targets with `TARGET_UNSUMMON` ordered strictly before `TARGET_KILL`.
    let mut targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
    let mut m = 0usize;
    for ei in 0..q.ne {
        if e_fate[ei] == TARGET_UNSUMMON {
            if m >= MAX_DIRECT_TARGETS {
                return FixedSolveOutcome::CappedOrRealizeFailed;
            }
            let e = &q.enemies[ei];
            targets[m] = TargetInfo {
                cell: e.cell,
                fate: TARGET_UNSUMMON,
                def: e.def,
                init_dmg: e.init_dmg,
                need: 0,
                ward: e.ward,
                persistent: e.persistent,
            };
            m += 1;
        }
    }
    let n_uns = m;
    let mut any_persistent_kill = false;
    for ei in 0..q.ne {
        if e_fate[ei] == TARGET_KILL {
            if m >= MAX_DIRECT_TARGETS {
                return FixedSolveOutcome::CappedOrRealizeFailed;
            }
            let e = &q.enemies[ei];
            if e.persistent {
                any_persistent_kill = true;
            }
            targets[m] = TargetInfo {
                cell: e.cell,
                fate: TARGET_KILL,
                def: e.def,
                init_dmg: e.init_dmg,
                need: e.def.saturating_sub(e.init_dmg),
                ward: e.ward,
                persistent: e.persistent,
            };
            m += 1;
        }
    }

    // 2. Zero targets: purely realize moves / cycles with 0 attacks and 0 spells!
    if m == 0 {
        let empty_strikes = [StrikeEntry::default(); MAX_STRIKES];
        let empty_spells = [TargetSpellPlan::default(); MAX_DIRECT_TARGETS];
        return match realize_and_verify(
            base,
            q,
            f_dest,
            e_fate,
            &targets,
            0,
            &empty_strikes[..0],
            &empty_spells,
            false,
        ) {
            Some((spec, acts)) => FixedSolveOutcome::Witness(spec, acts),
            None => FixedSolveOutcome::CappedOrRealizeFailed,
        };
    }

    // 3. Build fixed-dest bipartite attack graph and fold Degree-1 attackers immediately.
    let mut leaf = LeafState::new(&targets, m);
    let mut coupled = [CoupledAttacker::default(); MAX_UNITS];
    let mut nc = 0usize;

    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        let d = f_dest[fi];
        if d == NO_CELL || !fr.can_attack || (fr.lumbering && d != fr.cell) {
            continue;
        }
        let (is_uns, is_flurry, dmg) = match fr.attack {
            Attack::Damage(0) => continue,
            Attack::Damage(v) => (false, fr.flurry, v),
            Attack::Unsummon(_) => (true, false, 1),
        };
        if fr.rem_cap == 0 {
            continue;
        }
        let mut mask: u8 = 0;
        for ti in 0..m {
            let t = &targets[ti];
            if d == t.cell || dist(d, t.cell) > u32::from(fr.range) {
                continue;
            }
            let valid = if t.fate == TARGET_UNSUMMON {
                if is_uns {
                    !t.persistent
                } else if t.init_dmg > 0 {
                    // Already damaged: additional damage cannot help bounce.
                    false
                } else if is_flurry {
                    t.def > 1
                } else {
                    u16::from(dmg) < t.def
                }
            } else {
                // `TARGET_KILL`: unsummon attacks only deal damage to `persistent` enemies.
                !is_uns || t.persistent
            };
            if valid {
                mask |= 1u8 << ti;
            }
        }
        if mask == 0 {
            continue;
        }
        if mask.count_ones() == 1 {
            let ti = mask.trailing_zeros() as usize;
            let t = &targets[ti];
            if t.fate == TARGET_UNSUMMON {
                if is_uns {
                    if !leaf.bounced[ti] {
                        leaf.bounced[ti] = true;
                        if !leaf.push_strike(StrikeEntry {
                            fi: fi as u8,
                            ti: ti as u8,
                            amount: 1,
                            is_flurry_split: false,
                            is_uns_attack: true,
                            crit_bonus: 0,
                        }) {
                            return FixedSolveOutcome::CappedOrRealizeFailed;
                        }
                    }
                } else if !leaf.bounced[ti] && !leaf.chipped[ti] {
                    let chip_amt = if is_flurry { 1 } else { dmg };
                    leaf.chipped[ti] = true;
                    leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(chip_amt));
                    if !leaf.push_strike(StrikeEntry {
                        fi: fi as u8,
                        ti: ti as u8,
                        amount: chip_amt,
                        is_flurry_split: is_flurry,
                        is_uns_attack: false,
                        crit_bonus: 0,
                    }) {
                        return FixedSolveOutcome::CappedOrRealizeFailed;
                    }
                }
            } else if is_uns {
                // Persistent `TARGET_KILL`: each star is a 1-damage crit-eligible strike.
                let stars = fr.rem_cap.min(t.need.min(u16::from(u8::MAX)) as u8).max(1);
                leaf.chipped[ti] = true;
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(stars));
                for _ in 0..stars {
                    push_top2(&mut leaf.crit_top2[ti].0, &mut leaf.crit_top2[ti].1, 1);
                    if !leaf.push_strike(StrikeEntry {
                        fi: fi as u8,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 1,
                    }) {
                        return FixedSolveOutcome::CappedOrRealizeFailed;
                    }
                }
            } else if is_flurry {
                let cap = fr.rem_cap;
                leaf.chipped[ti] = true;
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(cap));
                push_top2(
                    &mut leaf.crit_top2[ti].0,
                    &mut leaf.crit_top2[ti].1,
                    u16::from(cap),
                );
                if !leaf.push_strike(StrikeEntry {
                    fi: fi as u8,
                    ti: ti as u8,
                    amount: cap,
                    is_flurry_split: true,
                    is_uns_attack: false,
                    crit_bonus: u16::from(cap),
                }) {
                    return FixedSolveOutcome::CappedOrRealizeFailed;
                }
            } else {
                leaf.chipped[ti] = true;
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(dmg));
                push_top2(
                    &mut leaf.crit_top2[ti].0,
                    &mut leaf.crit_top2[ti].1,
                    u16::from(dmg),
                );
                if !leaf.push_strike(StrikeEntry {
                    fi: fi as u8,
                    ti: ti as u8,
                    amount: dmg,
                    is_flurry_split: false,
                    is_uns_attack: false,
                    crit_bonus: u16::from(dmg),
                }) {
                    return FixedSolveOutcome::CappedOrRealizeFailed;
                }
            }
        } else {
            coupled[nc] = CoupledAttacker {
                fi: fi as u8,
                mask,
                is_flurry,
                is_uns,
                dmg,
                rem_cap: fr.rem_cap,
            };
            nc += 1;
        }
    }

    // Sort coupled attackers: single-attackers first, then smallest degree first.
    coupled[..nc].sort_by_key(|a| {
        let multi = u8::from(a.is_flurry || (a.is_uns && a.rem_cap > 1));
        (multi, a.mask.count_ones() as u8)
    });

    // 4. Precompute suffix upper bounds for exact admissible pruning.
    let mut rem_max_dmg = [[0u16; MAX_DIRECT_TARGETS]; MAX_UNITS + 1];
    let mut rem_can_uns = [[false; MAX_DIRECT_TARGETS]; MAX_UNITS + 1];
    let mut rem_can_chip = [[false; MAX_DIRECT_TARGETS]; MAX_UNITS + 1];
    let mut rem_total_dmg = [0u32; MAX_UNITS + 1];
    let mut max_unit_crit: u16 = 0;

    for idx in (0..nc).rev() {
        let a = coupled[idx];
        rem_max_dmg[idx] = rem_max_dmg[idx + 1];
        rem_can_uns[idx] = rem_can_uns[idx + 1];
        rem_can_chip[idx] = rem_can_chip[idx + 1];
        let a_cap = if a.is_flurry || a.is_uns {
            u16::from(a.rem_cap)
        } else {
            u16::from(a.dmg)
        };
        let mut hits_kill = false;
        for ti in 0..m {
            if ((a.mask >> ti) & 1) == 0 {
                continue;
            }
            if targets[ti].fate == TARGET_UNSUMMON {
                if a.is_uns {
                    rem_can_uns[idx][ti] = true;
                } else {
                    rem_can_chip[idx][ti] = true;
                }
            } else {
                hits_kill = true;
                rem_max_dmg[idx][ti] = rem_max_dmg[idx][ti].saturating_add(a_cap);
                rem_can_chip[idx][ti] = true;
            }
        }
        rem_total_dmg[idx] = rem_total_dmg[idx + 1] + if hits_kill { u32::from(a_cap) } else { 0 };
        let cb = if a.is_uns { 1 } else { a_cap };
        if hits_kill && cb > max_unit_crit {
            max_unit_crit = cb;
        }
    }
    for ti in n_uns..m {
        if leaf.crit_top2[ti].0 > max_unit_crit {
            max_unit_crit = leaf.crit_top2[ti].0;
        }
    }
    let max_global_spell_dmg = u32::from(prof.max_cat1a_damage(any_persistent_kill))
        + u32::from(prof.hand_crit.min(2)) * u32::from(max_unit_crit);

    let mut ctx = CoupledSearchCtx {
        base,
        prof,
        q,
        f_dest,
        e_fate,
        targets,
        m,
        n_uns,
        coupled,
        nc,
        rem_max_dmg,
        rem_can_uns,
        rem_can_chip,
        rem_total_dmg,
        max_global_spell_dmg,
        nodes: 0,
        capped: false,
        any_plan_failed_realize: false,
        witness: None,
    };

    dfs_coupled(&mut ctx, 0, &mut leaf);

    if let Some((spec, acts)) = ctx.witness {
        FixedSolveOutcome::Witness(spec, acts)
    } else if ctx.capped || ctx.any_plan_failed_realize {
        FixedSolveOutcome::CappedOrRealizeFailed
    } else {
        FixedSolveOutcome::ExhaustedUnsat
    }
}

fn dfs_coupled(ctx: &mut CoupledSearchCtx<'_>, idx: usize, leaf: &mut LeafState) {
    if ctx.witness.is_some() || ctx.capped {
        return;
    }
    ctx.nodes += 1;
    if ctx.nodes > NODE_CAP {
        ctx.capped = true;
        return;
    }

    // Admissible pruning against suffix remaining capacity.
    let can_bounce_spell = ctx.prof.can_cast_any
        && ctx.prof.phi_0 >= 1
        && (ctx.prof.hand_unsummon > 0 || ctx.prof.hand_wc > 0);
    for ti in 0..ctx.n_uns {
        if !leaf.bounced[ti]
            && !ctx.rem_can_uns[idx][ti]
            && (!can_bounce_spell || (!leaf.chipped[ti] && !ctx.rem_can_chip[idx][ti]))
        {
            return;
        }
    }
    let mut total_deficit: u32 = 0;
    for ti in ctx.n_uns..ctx.m {
        let need = ctx.targets[ti].need.saturating_sub(leaf.unit_dmg[ti]);
        if need > 0 {
            if !leaf.chipped[ti] && ctx.rem_max_dmg[idx][ti] == 0 {
                return;
            }
            total_deficit += u32::from(need);
        }
    }
    if total_deficit > ctx.rem_total_dmg[idx] + ctx.max_global_spell_dmg {
        return;
    }

    // Leaf: run Exact R2a/R2b Spell Allocator (Mode A, then Mode B if available).
    if idx == ctx.nc {
        evaluate_leaf_spells(ctx, leaf);
        return;
    }

    let a = ctx.coupled[idx];
    if a.is_flurry {
        dfs_flurry_split(ctx, idx, a, 0, a.rem_cap, leaf);
    } else if a.is_uns && a.rem_cap > 1 {
        dfs_multi_uns_split(ctx, idx, a, 0, a.rem_cap, leaf);
    } else {
        // Non-flurry single attacker: choose one valid target `ti` in `a.mask`.
        let mut any_kill_branch = false;
        let mut tried_any = false;
        for ti in 0..ctx.m {
            if ((a.mask >> ti) & 1) == 0 {
                continue;
            }
            let t = ctx.targets[ti];
            if t.fate == TARGET_UNSUMMON {
                if leaf.bounced[ti] || (!a.is_uns && leaf.chipped[ti]) {
                    continue;
                }
                tried_any = true;
                let saved_bounced = leaf.bounced[ti];
                let saved_chipped = leaf.chipped[ti];
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_n = leaf.n_strikes;
                if a.is_uns {
                    leaf.bounced[ti] = true;
                    if leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 0,
                    }) {
                        dfs_coupled(ctx, idx + 1, leaf);
                    } else {
                        ctx.capped = true;
                    }
                } else {
                    leaf.chipped[ti] = true;
                    leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(a.dmg));
                    if leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: a.dmg,
                        is_flurry_split: false,
                        is_uns_attack: false,
                        crit_bonus: 0,
                    }) {
                        dfs_coupled(ctx, idx + 1, leaf);
                    } else {
                        ctx.capped = true;
                    }
                }
                leaf.bounced[ti] = saved_bounced;
                leaf.chipped[ti] = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.n_strikes = saved_n;
                if ctx.witness.is_some() || ctx.capped {
                    return;
                }
            } else {
                any_kill_branch = true;
                tried_any = true;
                let saved_chipped = leaf.chipped[ti];
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top2 = leaf.crit_top2[ti];
                let saved_n = leaf.n_strikes;
                let amt = if a.is_uns { 1 } else { a.dmg };
                leaf.chipped[ti] = true;
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(amt));
                push_top2(
                    &mut leaf.crit_top2[ti].0,
                    &mut leaf.crit_top2[ti].1,
                    u16::from(amt),
                );
                if leaf.push_strike(StrikeEntry {
                    fi: a.fi,
                    ti: ti as u8,
                    amount: amt,
                    is_flurry_split: false,
                    is_uns_attack: a.is_uns,
                    crit_bonus: u16::from(amt),
                }) {
                    dfs_coupled(ctx, idx + 1, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped[ti] = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top2[ti] = saved_top2;
                leaf.n_strikes = saved_n;
                if ctx.witness.is_some() || ctx.capped {
                    return;
                }
            }
        }
        // Only skip attacking if this attacker had no `TARGET_KILL` target (attacking a `KILL`
        // target never hurts, whereas attacking an already-chipped `UNSUMMON` target could kill it).
        if !any_kill_branch || !tried_any {
            dfs_coupled(ctx, idx + 1, leaf);
        }
    }
}

fn dfs_flurry_split(
    ctx: &mut CoupledSearchCtx<'_>,
    idx: usize,
    a: CoupledAttacker,
    ti: usize,
    rem: u8,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.capped {
        return;
    }
    if ti == ctx.m || rem == 0 {
        dfs_coupled(ctx, idx + 1, leaf);
        return;
    }
    if ((a.mask >> ti) & 1) == 0 {
        dfs_flurry_split(ctx, idx, a, ti + 1, rem, leaf);
        return;
    }
    let t = ctx.targets[ti];
    if t.fate == TARGET_UNSUMMON {
        // Either chip 1 (if not bounced/chipped and def > 1) or 0.
        if !leaf.bounced[ti] && !leaf.chipped[ti] && t.def > 1 {
            let saved_chipped = leaf.chipped[ti];
            let saved_dmg = leaf.unit_dmg[ti];
            let saved_n = leaf.n_strikes;
            leaf.chipped[ti] = true;
            leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(1);
            if leaf.push_strike(StrikeEntry {
                fi: a.fi,
                ti: ti as u8,
                amount: 1,
                is_flurry_split: true,
                is_uns_attack: false,
                crit_bonus: 0,
            }) {
                dfs_flurry_split(ctx, idx, a, ti + 1, rem - 1, leaf);
            } else {
                ctx.capped = true;
            }
            leaf.chipped[ti] = saved_chipped;
            leaf.unit_dmg[ti] = saved_dmg;
            leaf.n_strikes = saved_n;
            if ctx.witness.is_some() || ctx.capped {
                return;
            }
        }
        dfs_flurry_split(ctx, idx, a, ti + 1, rem, leaf);
    } else {
        let still_need = t.need.saturating_sub(leaf.unit_dmg[ti]);
        let max_x = rem.min(still_need.min(u16::from(u8::MAX)) as u8);
        // Try largest `x` down to 0 so 0-spell witnesses are found first.
        for x in (0..=max_x).rev() {
            if x == 0 {
                dfs_flurry_split(ctx, idx, a, ti + 1, rem, leaf);
            } else {
                let saved_chipped = leaf.chipped[ti];
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top2 = leaf.crit_top2[ti];
                let saved_n = leaf.n_strikes;
                leaf.chipped[ti] = true;
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(x));
                push_top2(
                    &mut leaf.crit_top2[ti].0,
                    &mut leaf.crit_top2[ti].1,
                    u16::from(x),
                );
                if leaf.push_strike(StrikeEntry {
                    fi: a.fi,
                    ti: ti as u8,
                    amount: x,
                    is_flurry_split: true,
                    is_uns_attack: false,
                    crit_bonus: u16::from(x),
                }) {
                    dfs_flurry_split(ctx, idx, a, ti + 1, rem - x, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped[ti] = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top2[ti] = saved_top2;
                leaf.n_strikes = saved_n;
            }
            if ctx.witness.is_some() || ctx.capped {
                return;
            }
        }
    }
}

fn dfs_multi_uns_split(
    ctx: &mut CoupledSearchCtx<'_>,
    idx: usize,
    a: CoupledAttacker,
    ti: usize,
    rem: u8,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.capped {
        return;
    }
    if ti == ctx.m || rem == 0 {
        dfs_coupled(ctx, idx + 1, leaf);
        return;
    }
    if ((a.mask >> ti) & 1) == 0 {
        dfs_multi_uns_split(ctx, idx, a, ti + 1, rem, leaf);
        return;
    }
    let t = ctx.targets[ti];
    if t.fate == TARGET_UNSUMMON {
        if !leaf.bounced[ti] {
            let saved_bounced = leaf.bounced[ti];
            let saved_n = leaf.n_strikes;
            leaf.bounced[ti] = true;
            if leaf.push_strike(StrikeEntry {
                fi: a.fi,
                ti: ti as u8,
                amount: 1,
                is_flurry_split: false,
                is_uns_attack: true,
                crit_bonus: 0,
            }) {
                dfs_multi_uns_split(ctx, idx, a, ti + 1, rem - 1, leaf);
            } else {
                ctx.capped = true;
            }
            leaf.bounced[ti] = saved_bounced;
            leaf.n_strikes = saved_n;
            if ctx.witness.is_some() || ctx.capped {
                return;
            }
        }
        dfs_multi_uns_split(ctx, idx, a, ti + 1, rem, leaf);
    } else {
        // Persistent `TARGET_KILL`: spend `x` stars (each star = 1 dmg, crit_bonus = 1).
        let still_need = t.need.saturating_sub(leaf.unit_dmg[ti]);
        let max_x = rem.min(still_need.min(u16::from(u8::MAX)) as u8);
        for x in (0..=max_x).rev() {
            if x == 0 {
                dfs_multi_uns_split(ctx, idx, a, ti + 1, rem, leaf);
            } else {
                let saved_chipped = leaf.chipped[ti];
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top2 = leaf.crit_top2[ti];
                let saved_n = leaf.n_strikes;
                leaf.chipped[ti] = true;
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(x));
                let mut ok = true;
                for _ in 0..x {
                    push_top2(&mut leaf.crit_top2[ti].0, &mut leaf.crit_top2[ti].1, 1);
                    if !leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 1,
                    }) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    dfs_multi_uns_split(ctx, idx, a, ti + 1, rem - x, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped[ti] = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top2[ti] = saved_top2;
                leaf.n_strikes = saved_n;
            }
            if ctx.witness.is_some() || ctx.capped {
                return;
            }
        }
    }
}

/// Evaluate Mode A (and Mode B if `ManaWell` is available) at a coupled-attacker leaf.
fn evaluate_leaf_spells(ctx: &mut CoupledSearchCtx<'_>, leaf: &LeafState) {
    let modes: [(bool, bool, i32); 2] = [
        (false, ctx.prof.base_inf, ctx.prof.phi_0),
        (true, true, ctx.prof.phi_0 - 1),
    ];
    let n_modes = if ctx.prof.has_mode_b { 2 } else { 1 };
    for &(use_mw, inf, phi_budget) in &modes[..n_modes] {
        if let Some(plan) = allocate_spells_exact(
            &ctx.targets,
            ctx.m,
            ctx.n_uns,
            leaf,
            ctx.prof,
            inf,
            phi_budget,
        ) {
            // Avoid casting ManaWell unnecessarily if 0 combat spells were actually spent.
            let any_spell_spent = plan[..ctx.m].iter().any(|p| {
                (p.crit | p.dismember | p.trap | p.unsummon | p.fester | p.wc_dmg | p.wc_uns) != 0
            });
            let actual_mw = use_mw && any_spell_spent;
            if let Some(wit) = realize_and_verify(
                ctx.base,
                ctx.q,
                ctx.f_dest,
                ctx.e_fate,
                &ctx.targets,
                ctx.m,
                &leaf.strikes[..leaf.n_strikes],
                &plan,
                actual_mw,
            ) {
                ctx.witness = Some(wit);
                return;
            }
            ctx.any_plan_failed_realize = true;
        }
    }
}

/// Exact R2a/R2b Multi-Target Spell Allocator (stack-only, zero heap allocations).
///
/// Exactness relies on two proved dominance reductions:
/// 1. `TARGET_UNSUMMON` targets processed first: `Unsummon` (cost 0) strictly dominates
///    `WildCard` (cost 1) because `WildCard` is strictly more versatile on remaining `KILL` targets.
/// 2. Remaining `TARGET_KILL` targets: exact branching over `(crit <= 2, dismember <= 2, trap <= 1)`,
///    followed by dominant `+1`-dmg fill (`Unsummon` on persistent < `Fester` < `WildCard`) under
///    exact additive Ward surcharge (`1 + cost + ward` when `!inf`, `1` when `inf`).
fn allocate_spells_exact(
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    leaf: &LeafState,
    prof: &CombatSpellProfile,
    inf: bool,
    phi_budget: i32,
) -> Option<[TargetSpellPlan; MAX_DIRECT_TARGETS]> {
    let mut plan = [TargetSpellPlan::default(); MAX_DIRECT_TARGETS];
    let rem_f = prof.hand_fester;
    let rem_d = prof.hand_dismember;
    let mut rem_u = prof.hand_unsummon;
    let mut rem_wc = prof.hand_wc;
    let rem_tr = prof.hand_trap;
    let rem_cr = prof.hand_crit;
    let mut rem_phi = if prof.can_cast_any {
        phi_budget.max(0)
    } else {
        0
    };

    // Phase 1: `TARGET_UNSUMMON` targets (`0..n_uns`), exact dominance (`Unsummon` < `WildCard`).
    for ti in 0..n_uns {
        if leaf.bounced[ti] {
            continue;
        }
        let t = &targets[ti];
        if !leaf.chipped[ti] || t.init_dmg + leaf.unit_dmg[ti] >= t.def {
            return None;
        }
        let w = i32::from(t.ward);
        if rem_u > 0 {
            let cost = if inf { 1 } else { 1 + w };
            if cost > rem_phi {
                return None;
            }
            rem_u -= 1;
            rem_phi -= cost;
            plan[ti].unsummon = 1;
        } else if rem_wc > 0 {
            let cost = if inf { 1 } else { 2 + w };
            if cost > rem_phi {
                return None;
            }
            rem_wc -= 1;
            rem_phi -= cost;
            plan[ti].wc_uns = 1;
        } else {
            return None;
        }
    }

    // Phase 2: Exact branching over `TARGET_KILL` targets (`n_uns..m`).
    #[allow(clippy::too_many_arguments)]
    fn rec_kill(
        targets: &[TargetInfo; MAX_DIRECT_TARGETS],
        m: usize,
        leaf: &LeafState,
        inf: bool,
        ti: usize,
        rem_f: u8,
        rem_d: u8,
        rem_u: u8,
        rem_wc: u8,
        rem_tr: u8,
        rem_cr: u8,
        rem_phi: i32,
        plan: &mut [TargetSpellPlan; MAX_DIRECT_TARGETS],
    ) -> bool {
        if ti == m {
            return true;
        }
        let t = &targets[ti];
        let need = t.need.saturating_sub(leaf.unit_dmg[ti]);
        if need == 0 {
            plan[ti] = TargetSpellPlan::default();
            return rec_kill(
                targets, m, leaf, inf, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                rem_phi, plan,
            );
        }
        let (b0, b1) = leaf.crit_top2[ti];
        let avail_cr = u8::from(b0 > 0) + u8::from(b1 > 0);
        if !leaf.chipped[ti] && avail_cr == 0 {
            return false;
        }
        let w = i32::from(t.ward);
        let c0 = if inf { 1 } else { 1 + w };
        let c1 = if inf { 1 } else { 2 + w };
        let max_cr = avail_cr.min(rem_cr);

        for cr in 0..=max_cr {
            let cr_cost = i32::from(cr) * c1;
            if cr_cost > rem_phi {
                break;
            }
            let gain = match cr {
                0 => 0,
                1 => b0,
                _ => b0.saturating_add(b1),
            };
            let after_cr = need.saturating_sub(gain);
            if after_cr == 0 {
                plan[ti] = TargetSpellPlan {
                    crit: cr,
                    ..TargetSpellPlan::default()
                };
                if rec_kill(
                    targets,
                    m,
                    leaf,
                    inf,
                    ti + 1,
                    rem_f,
                    rem_d,
                    rem_u,
                    rem_wc,
                    rem_tr,
                    rem_cr - cr,
                    rem_phi - cr_cost,
                    plan,
                ) {
                    return true;
                }
                continue;
            }
            // Any Cat 1a damage spell requires the enemy to be damaged (`leaf.chipped[ti]`).
            if !leaf.chipped[ti] {
                continue;
            }
            let max_d = rem_d.min(after_cr.div_ceil(3) as u8);
            for d in 0..=max_d {
                let d_cost = i32::from(d) * c1;
                if cr_cost + d_cost > rem_phi {
                    break;
                }
                let after_d = after_cr.saturating_sub(u16::from(d) * 3);
                let max_tr = if after_d >= 1 && rem_tr > 0 { 1u8 } else { 0u8 };
                for tr in 0..=max_tr {
                    let r = after_d.saturating_sub(u16::from(tr)) as u8;
                    let u_use = if t.persistent { rem_u.min(r) } else { 0 };
                    let r1 = r - u_use;
                    let f_use = rem_f.min(r1);
                    let r2 = r1 - f_use;
                    let wc_use = rem_wc.min(r2);
                    if wc_use < r2 {
                        continue;
                    }
                    let step_phi = cr_cost
                        + d_cost
                        + i32::from(tr + wc_use) * c1
                        + i32::from(u_use + f_use) * c0;
                    if step_phi > rem_phi {
                        continue;
                    }
                    plan[ti] = TargetSpellPlan {
                        crit: cr,
                        dismember: d,
                        trap: tr,
                        unsummon: u_use,
                        fester: f_use,
                        wc_dmg: wc_use,
                        wc_uns: 0,
                    };
                    if rec_kill(
                        targets,
                        m,
                        leaf,
                        inf,
                        ti + 1,
                        rem_f - f_use,
                        rem_d - d,
                        rem_u - u_use,
                        rem_wc - wc_use,
                        rem_tr - tr,
                        rem_cr - cr,
                        rem_phi - step_phi,
                        plan,
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    if rec_kill(
        targets, m, leaf, inf, n_uns, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr, rem_phi,
        &mut plan,
    ) {
        Some(plan)
    } else {
        None
    }
}

/// Concrete topological realization of `(moves/cycles, ManaWell, attacks, Crits, Cat 1a)`
/// followed by mandatory `sat::verify(base, &spec, &acts)` check.
#[allow(clippy::too_many_arguments)]
fn realize_and_verify(
    base: &MinionsState,
    q: &ParsedQuery,
    f_dest: &[u8; MAX_UNITS],
    e_fate: &[u8; MAX_UNITS],
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    strikes: &[StrikeEntry],
    spell_plan: &[TargetSpellPlan; MAX_DIRECT_TARGETS],
    use_mw: bool,
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut s = base.clone();
    let mut acts: Vec<MinionsMove> = Vec::with_capacity(q.nf + strikes.len() + 8);

    // 1. Hoist ManaWell first when Mode B is chosen.
    if use_mw {
        let mw = MinionsMove::CastSpell {
            spell: SpellId::ManaWell,
            target: NO_CELL,
        };
        if !Minions::is_legal(&s, &mw) {
            return None;
        }
        s = Minions::apply(&s, &mw);
        acts.push(mw);
    }

    let mut moved = [false; MAX_UNITS];
    for fi in 0..q.nf {
        if f_dest[fi] == q.friends[fi].cell {
            moved[fi] = true;
        }
    }
    let mut target_done = [false; MAX_DIRECT_TARGETS];

    let max_rounds = (q.nf + m) * 2 + 4;
    for _ in 0..max_rounds {
        let mut progress = false;

        // (a) Execute any ready individual friendly moves.
        for fi in 0..q.nf {
            if moved[fi] {
                continue;
            }
            let mv = MinionsMove::Move {
                from: q.friends[fi].cell,
                to: f_dest[fi],
            };
            if Minions::is_legal(&s, &mv) {
                s = Minions::apply(&s, &mv);
                acts.push(mv);
                moved[fi] = true;
                progress = true;
            }
        }

        // (b) If no individual move progressed, try executing any pure simultaneous `Move::Cycle`.
        if !progress {
            if let Some(cyc_fis) = find_ready_cycle(&s, q, f_dest, &moved) {
                let mut cyc_cells = [0u8; MAX_CYCLE];
                for (i, &fi) in cyc_fis.iter().enumerate() {
                    cyc_cells[i] = q.friends[fi].cell;
                }
                let mv = MinionsMove::cycle(&cyc_cells[..cyc_fis.len()]);
                if Minions::is_legal(&s, &mv) {
                    s = Minions::apply(&s, &mv);
                    acts.push(mv);
                    for &fi in &cyc_fis {
                        moved[fi] = true;
                    }
                    progress = true;
                }
            }
        }

        // (c) Execute any ready target `ti` whose assigned attackers are all at `f_dest`.
        for ti in 0..m {
            if target_done[ti] {
                continue;
            }
            let all_attackers_in_place = strikes
                .iter()
                .filter(|st| st.ti as usize == ti)
                .all(|st| moved[st.fi as usize]);
            if !all_attackers_in_place {
                continue;
            }
            if !execute_target_plan(&mut s, &mut acts, f_dest, &targets[ti], ti, strikes, &spell_plan[ti]) {
                return None;
            }
            target_done[ti] = true;
            progress = true;
        }

        if !progress {
            break;
        }
    }

    if !moved[..q.nf].iter().all(|&b| b) || !target_done[..m].iter().all(|&b| b) {
        return None;
    }

    // Build complete `TurnSpec` and populate `spec.spells` deterministically.
    let mut spec = TurnSpec::default();
    spec.moves = [NO_MOVE; NUM_CELLS];
    for fi in 0..q.nf {
        let orig = q.friends[fi].cell;
        let dst = f_dest[fi];
        let k = if dst == orig {
            0
        } else {
            offset_index(orig, dst)?
        };
        spec.moves[orig as usize] = k;
    }
    for ei in 0..q.ne {
        spec.targets[q.enemies[ei].cell as usize] = e_fate[ei];
    }
    populate_combat_spell_spec(base, &acts, &mut spec);

    if sat_verify(base, &spec, &acts).is_ok() {
        Some((spec, acts))
    } else {
        None
    }
}

/// Detect a ready pure move cycle among unmoved friends (`orig(f_0) -> orig(f_1) -> ... -> orig(f_0)`).
fn find_ready_cycle(
    s: &MinionsState,
    q: &ParsedQuery,
    f_dest: &[u8; MAX_UNITS],
    moved: &[bool; MAX_UNITS],
) -> Option<Vec<usize>> {
    for start in 0..q.nf {
        if moved[start] {
            continue;
        }
        let mut chain: Vec<usize> = Vec::with_capacity(MAX_CYCLE);
        let mut cur = start;
        let mut ok = false;
        for _ in 0..MAX_CYCLE {
            chain.push(cur);
            let dst = f_dest[cur];
            let next_fi = q.friend_idx[dst as usize];
            if next_fi == NO_CELL || moved[next_fi as usize] {
                break;
            }
            let nf_idx = next_fi as usize;
            if nf_idx == start {
                ok = chain.len() >= 2;
                break;
            }
            if chain.contains(&nf_idx) {
                break;
            }
            cur = nf_idx;
        }
        if ok {
            let mut cyc_cells = [0u8; MAX_CYCLE];
            for (i, &fi) in chain.iter().enumerate() {
                cyc_cells[i] = q.friends[fi].cell;
            }
            if Minions::is_legal(s, &MinionsMove::cycle(&cyc_cells[..chain.len()])) {
                return Some(chain);
            }
        }
    }
    None
}

/// Execute assigned strikes, `CriticalHit`s, and Cat 1a finishers on one target `ti`.
fn execute_target_plan(
    s: &mut MinionsState,
    acts: &mut Vec<MinionsMove>,
    f_dest: &[u8; MAX_UNITS],
    t: &TargetInfo,
    ti: usize,
    strikes: &[StrikeEntry],
    sp: &TargetSpellPlan,
) -> bool {
    let ec = t.cell;
    // Collect strikes for `ti` sorted by `crit_bonus` descending so top `sp.crit` get `CriticalHit`.
    let mut local: [StrikeEntry; MAX_STRIKES] = [StrikeEntry::default(); MAX_STRIKES];
    let mut nl = 0usize;
    for &st in strikes {
        if st.ti as usize == ti {
            local[nl] = st;
            nl += 1;
        }
    }
    if t.fate == TARGET_UNSUMMON {
        local[..nl].sort_by(|a, b| b.is_uns_attack.cmp(&a.is_uns_attack));
    } else {
        local[..nl].sort_by(|a, b| b.crit_bonus.cmp(&a.crit_bonus));
    }

    let mut crits_left = sp.crit;
    for st in &local[..nl] {
        if s.piece_at(ec).is_none_or(|(sd, _)| sd == 0) {
            break;
        }
        if crits_left > 0 && st.crit_bonus > 0 {
            let cmv = MinionsMove::CastSpell {
                spell: SpellId::CriticalHit,
                target: ec,
            };
            if !Minions::is_legal(s, &cmv) {
                return false;
            }
            *s = Minions::apply(s, &cmv);
            acts.push(cmv);
            crits_left -= 1;
        }
        let from = f_dest[st.fi as usize];
        let amv = if st.is_flurry_split {
            MinionsMove::AttackSplit {
                from,
                to: ec,
                dmg: st.amount,
            }
        } else {
            MinionsMove::Attack { from, to: ec }
        };
        if !Minions::is_legal(s, &amv) {
            return false;
        }
        *s = Minions::apply(s, &amv);
        acts.push(amv);
    }

    if s.piece_at(ec).is_none_or(|(sd, _)| sd == 0) {
        return true;
    }

    // Cast Cat 1a finishers in strict non-premature order:
    // +1 dmg (`Unsummon` on persistent, `Fester`, `WildCard(dmg)`), then `Dismember`, then `Trap`,
    // or bounce (`Unsummon` / `WildCard(uns)`) for `TARGET_UNSUMMON`.
    if t.fate == TARGET_UNSUMMON {
        if sp.unsummon > 0 {
            let mv = MinionsMove::CastSpell {
                spell: SpellId::Unsummon,
                target: ec,
            };
            if !Minions::is_legal(s, &mv) {
                return false;
            }
            *s = Minions::apply(s, &mv);
            acts.push(mv);
        } else if sp.wc_uns > 0 {
            let mv = MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: ec,
                target2: WILD_CARD_MODE_UNSUMMON,
            };
            if !Minions::is_legal(s, &mv) {
                return false;
            }
            *s = Minions::apply(s, &mv);
            acts.push(mv);
        }
    } else {
        let mut emit = |mv: MinionsMove, count: u8| -> bool {
            for _ in 0..count {
                if s.piece_at(ec).is_none_or(|(sd, _)| sd == 0) {
                    break;
                }
                if !Minions::is_legal(s, &mv) {
                    return false;
                }
                *s = Minions::apply(s, &mv);
                acts.push(mv);
            }
            true
        };
        if !emit(
            MinionsMove::CastSpell {
                spell: SpellId::Unsummon,
                target: ec,
            },
            sp.unsummon,
        ) {
            return false;
        }
        if !emit(
            MinionsMove::CastSpell {
                spell: SpellId::Fester,
                target: ec,
            },
            sp.fester,
        ) {
            return false;
        }
        if !emit(
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: ec,
                target2: WILD_CARD_MODE_DAMAGE,
            },
            sp.wc_dmg,
        ) {
            return false;
        }
        if !emit(
            MinionsMove::CastSpell {
                spell: SpellId::Dismember,
                target: ec,
            },
            sp.dismember,
        ) {
            return false;
        }
        if !emit(
            MinionsMove::CastSpell {
                spell: SpellId::Trap,
                target: ec,
            },
            sp.trap,
        ) {
            return false;
        }
    }

    s.piece_at(ec).is_none_or(|(sd, _)| sd == 0)
}

// ── Stage 2: Partial-Query Greedy Witness Completion (Witness-Only) ──────────────────────────

/// Attempt to complete a partial query (open friends and/or open enemies) into a concrete
/// fixed-dest query solved by Stage 3 and verified by `sat::verify`. Never refutes!
fn try_partial_witness(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    // 1. Default open enemies to `TARGET_STAY`, unless a fixed friend moves onto an open enemy
    //    (in which case try `TARGET_KILL`, or `TARGET_UNSUMMON` if non-persistent).
    let mut e_fate = [TARGET_STAY; MAX_UNITS];
    let mut fixed_dest_bb: Bb = 0;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            if k != MOVE_EXILE && q.friends[fi].fixed_dest != NO_CELL {
                fixed_dest_bb |= bit(q.friends[fi].fixed_dest);
            }
        }
    }
    let mut stay_enemies_bb: Bb = 0;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        e_fate[ei] = match e.fixed_fate {
            Some(t) => t,
            None => {
                if has(fixed_dest_bb, e.cell) && !e.necro {
                    TARGET_KILL
                } else {
                    TARGET_STAY
                }
            }
        };
        if e_fate[ei] == TARGET_STAY {
            stay_enemies_bb |= bit(e.cell);
        }
    }

    // 2. Build baseline friend destinations: fixed friends keep `fixed_dest`, open friends stay
    //    at `orig` (stepping off if a fixed mover lands on their origin).
    let mut base_dest = [NO_CELL; MAX_UNITS];
    let mut occupied = stay_enemies_bb;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            if k != MOVE_EXILE {
                base_dest[fi] = q.friends[fi].fixed_dest;
                occupied |= bit(base_dest[fi]);
            }
        }
    }
    for fi in 0..q.nf {
        if q.friends[fi].fixed_move.is_some() {
            continue;
        }
        let fr = &q.friends[fi];
        if !has(occupied, fr.cell) {
            base_dest[fi] = fr.cell;
            occupied |= bit(fr.cell);
        } else if fr.can_move && fr.speed > 0 {
            let ust = base.unsticky_stats_at(fr.cell);
            let pass = base.passable_bb_for_stats(&ust, stay_enemies_bb);
            let reach = reachable(bit(fr.cell), ust.speed, pass)
                & !base.blocked_enter_bb_for_stats(&ust)
                & !occupied;
            let dst = cells(reach).next()?;
            base_dest[fi] = dst;
            occupied |= bit(dst);
        } else {
            return None;
        }
    }

    // Attempt 1: baseline open-friend positions (0 extra moves).
    if let FixedSolveOutcome::Witness(spec, acts) =
        solve_fixed_dest_exact(base, prof, q, &base_dest, &e_fate)
    {
        return Some((spec, acts));
    }

    // Attempt 2: greedily move open non-lumbering attackers into range of combat targets!
    let mut greedy_dest = base_dest;
    let mut occ = occupied;
    let mut moved_any_open = false;

    for ei in 0..q.ne {
        if e_fate[ei] == TARGET_STAY {
            continue;
        }
        let ec = q.enemies[ei].cell;
        let is_uns_tgt = e_fate[ei] == TARGET_UNSUMMON;
        for fi in 0..q.nf {
            if q.friends[fi].fixed_move.is_some() {
                continue;
            }
            let fr = &q.friends[fi];
            if !fr.can_move
                || !fr.can_attack
                || fr.lumbering
                || fr.speed == 0
                || matches!(fr.attack, Attack::Damage(0))
            {
                continue;
            }
            if greedy_dest[fi] != fr.cell {
                continue;
            }
            if dist(fr.cell, ec) <= u32::from(fr.range) {
                continue;
            }
            if !is_uns_tgt && matches!(fr.attack, Attack::Unsummon(_)) && !q.enemies[ei].persistent
            {
                continue;
            }
            let ust = base.unsticky_stats_at(fr.cell);
            let pass = base.passable_bb_for_stats(&ust, stay_enemies_bb);
            let ring = attack_ring(ec, fr.range) & !bit(ec);
            let cands = reachable(bit(fr.cell), ust.speed, pass)
                & !base.blocked_enter_bb_for_stats(&ust)
                & !occ
                & ring;
            if let Some(dst) = cells(cands).next() {
                occ &= !bit(fr.cell);
                occ |= bit(dst);
                greedy_dest[fi] = dst;
                moved_any_open = true;
            }
        }
    }

    if moved_any_open {
        if let FixedSolveOutcome::Witness(spec, acts) =
            solve_fixed_dest_exact(base, prof, q, &greedy_dest, &e_fate)
        {
            return Some((spec, acts));
        }
    }

    None
}

// ── Stage 3b: Single-Slot Cat 1c (B3) Witness Lift (Witness-Only) ────────────────────────────

/// Fast witness-only lift when `k_1c > 0` (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`):
/// tries executing moves + normal attacks + 1 legal Cat 1c post-attack strike + Cat 1a finishers,
/// returning `Some` ONLY if `sat::verify(base, &spec, &acts).is_ok()`.
fn try_single_b3_witness(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    f_dest: &[u8; MAX_UNITS],
    e_fate: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut b3_spells = [SpellId::Cleave; 4];
    let mut nb3 = 0usize;
    if prof.hand_sunder > 0 {
        b3_spells[nb3] = SpellId::Sunder;
        nb3 += 1;
    }
    if prof.hand_cleave > 0 {
        b3_spells[nb3] = SpellId::Cleave;
        nb3 += 1;
    }
    if prof.hand_itv > 0 {
        b3_spells[nb3] = SpellId::IntoTheVoid;
        nb3 += 1;
    }
    if prof.hand_um > 0 {
        b3_spells[nb3] = SpellId::UnholyMight;
        nb3 += 1;
    }
    if nb3 == 0 {
        return None;
    }

    let modes: &[bool] = if prof.has_mode_b {
        &[false, true]
    } else {
        &[false]
    };

    for &use_mw in modes {
        // Build base post-move state (only try when all moves execute cleanly before combat).
        let mut s0 = base.clone();
        let mut acts0: Vec<MinionsMove> = Vec::with_capacity(q.nf + 12);
        if use_mw {
            let mw = MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            };
            if !Minions::is_legal(&s0, &mw) {
                continue;
            }
            s0 = Minions::apply(&s0, &mw);
            acts0.push(mw);
        }
        let mut moved = [false; MAX_UNITS];
        for fi in 0..q.nf {
            if f_dest[fi] == q.friends[fi].cell {
                moved[fi] = true;
            }
        }
        for _ in 0..q.nf + 2 {
            let mut prog = false;
            for fi in 0..q.nf {
                if moved[fi] {
                    continue;
                }
                let mv = MinionsMove::Move {
                    from: q.friends[fi].cell,
                    to: f_dest[fi],
                };
                if Minions::is_legal(&s0, &mv) {
                    s0 = Minions::apply(&s0, &mv);
                    acts0.push(mv);
                    moved[fi] = true;
                    prog = true;
                }
            }
            if !prog {
                break;
            }
        }
        if !moved[..q.nf].iter().all(|&b| b) {
            continue;
        }

        // Try each `(src fi, primary target e1, b3 spell, secondary target e2)` (capped at 16 tries).
        let mut tried = 0usize;
        for fi in 0..q.nf {
            let fr = &q.friends[fi];
            let src = f_dest[fi];
            if !fr.can_attack || (fr.lumbering && src != fr.cell) || matches!(fr.attack, Attack::Damage(0)) {
                continue;
            }
            for &b3_sp in &b3_spells[..nb3] {
                if (b3_sp == SpellId::UnholyMight) != fr.necro {
                    continue;
                }
                let b3_range = if fr.necro {
                    u32::from(fr.range.min(1))
                } else {
                    u32::from(fr.range)
                };
                for ei2 in 0..q.ne {
                    if e_fate[ei2] == TARGET_STAY {
                        continue;
                    }
                    let ec2 = q.enemies[ei2].cell;
                    if q.enemies[ei2].necro || dist(src, ec2) > b3_range {
                        continue;
                    }
                    // Pick a primary normal attack target `ei1 != ei2` for `fi` (prefer another
                    // combat target in range, else a safe non-lethal STAY setup hit).
                    for ei1 in 0..q.ne {
                        if ei1 == ei2 {
                            continue;
                        }
                        let ec1 = q.enemies[ei1].cell;
                        if dist(src, ec1) > u32::from(fr.range) {
                            continue;
                        }
                        if e_fate[ei1] == TARGET_STAY {
                            // Setup hit on a STAY enemy must be strictly non-lethal and non-bounce.
                            let e1 = &q.enemies[ei1];
                            let non_lethal = match fr.attack {
                                Attack::Damage(d) if d > 0 => {
                                    if fr.flurry {
                                        e1.init_dmg + 1 < e1.def
                                    } else {
                                        e1.init_dmg + u16::from(d) < e1.def
                                    }
                                }
                                Attack::Unsummon(_) if e1.persistent => e1.init_dmg + 1 < e1.def,
                                _ => false,
                            };
                            if !non_lethal {
                                continue;
                            }
                        }
                        if tried >= 16 {
                            return None;
                        }
                        tried += 1;

                        let mut s = s0.clone();
                        let mut acts = acts0.clone();
                        // 1. Primary attack by `fi` on `ec1`.
                        let prim_mv = if e_fate[ei1] == TARGET_STAY && fr.flurry {
                            MinionsMove::AttackSplit {
                                from: src,
                                to: ec1,
                                dmg: 1,
                            }
                        } else {
                            MinionsMove::Attack { from: src, to: ec1 }
                        };
                        if !Minions::is_legal(&s, &prim_mv) {
                            continue;
                        }
                        s = Minions::apply(&s, &prim_mv);
                        acts.push(prim_mv);

                        // 2. Cast B3 spell (`b3_sp`) from `src` onto `ec2` (with optional Crit).
                        let b3_mv = if b3_sp == SpellId::UnholyMight {
                            MinionsMove::CastSpell {
                                spell: SpellId::UnholyMight,
                                target: ec2,
                            }
                        } else {
                            MinionsMove::CastSpell2 {
                                spell: b3_sp,
                                target: src,
                                target2: ec2,
                            }
                        };
                        if !Minions::is_legal(&s, &b3_mv) {
                            continue;
                        }
                        s = Minions::apply(&s, &b3_mv);
                        acts.push(b3_mv);

                        // 3. Execute remaining friends' normal attacks + greedy Cat 1a finishers.
                        for fj in 0..q.nf {
                            let pj = f_dest[fj];
                            let Some((sd, u)) = s.piece_at(pj) else {
                                continue;
                            };
                            if sd != 0 || !s.can_attack_piece(pj, u) {
                                continue;
                            }
                            for ek in 0..q.ne {
                                if e_fate[ek] == TARGET_STAY {
                                    continue;
                                }
                                let eck = q.enemies[ek].cell;
                                if s.piece_at(eck).is_none_or(|(esd, _)| esd == 0) {
                                    continue;
                                }
                                let amv = MinionsMove::Attack { from: pj, to: eck };
                                if Minions::is_legal(&s, &amv) {
                                    s = Minions::apply(&s, &amv);
                                    acts.push(amv);
                                    break;
                                }
                            }
                        }
                        // Finish damaged remaining targets with Cat 1a spells.
                        for ek in 0..q.ne {
                            if e_fate[ek] == TARGET_STAY {
                                continue;
                            }
                            let eck = q.enemies[ek].cell;
                            let candidates: &[MinionsMove] = if e_fate[ek] == TARGET_UNSUMMON {
                                &[
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Unsummon,
                                        target: eck,
                                    },
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: eck,
                                        target2: WILD_CARD_MODE_UNSUMMON,
                                    },
                                ]
                            } else {
                                &[
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Fester,
                                        target: eck,
                                    },
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Dismember,
                                        target: eck,
                                    },
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: eck,
                                        target2: WILD_CARD_MODE_DAMAGE,
                                    },
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Trap,
                                        target: eck,
                                    },
                                ]
                            };
                            for _ in 0..4 {
                                if s.piece_at(eck).is_none_or(|(esd, _)| esd == 0) {
                                    break;
                                }
                                let mut cast = false;
                                for &cmv in candidates {
                                    if Minions::is_legal(&s, &cmv) {
                                        s = Minions::apply(&s, &cmv);
                                        acts.push(cmv);
                                        cast = true;
                                        break;
                                    }
                                }
                                if !cast {
                                    break;
                                }
                            }
                        }

                        let mut spec = build_spec_from_fixed(q);
                        populate_combat_spell_spec(base, &acts, &mut spec);
                        if sat_verify(base, &spec, &acts).is_ok() {
                            return Some((spec, acts));
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        direct_spell_dp_enabled, try_solve_direct, DirectResult,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::sat::{verify as sat_verify, Fix, SatResult, TurnSat};
    use crate::spells::{SpellId, FULL_46_SPELL_MASK};
    use crate::turn::{
        move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY,
        TARGET_UNSUMMON,
    };
    use crate::units::{RosterRef, TerrainKind, Unit, UnitDef, UnitTable, CAT_SORCERER};

    fn test_w6_roster() -> RosterRef {
        // 0: Grunt (atk 1, def 3, spd 1, rng 1)
        // 1: Brute (atk 2, def 4, spd 1, rng 1)
        // 2: Tank (atk 1, def 5, spd 1, rng 1)
        // 3: Flurry4 (atk 4 flurry, def 3, spd 1, rng 1)
        // 4: PersTank (atk 1, def 4, persistent)
        // 5: Sorcerer (`**`, persistent)
        // 6: Runner (atk 1, def 2, spd 2, rng 1)
        // 7: LumberingHeavy (atk 3, def 4, spd 1, rng 1, lumbering)
        // 8: Archer (atk 1, def 2, spd 1, rng 2)
        // 9: WardTank (atk 1, def 5, spd 1, rng 1, ward = 1)
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let flurry4 = UnitDef::new(4, 1, 4, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        let lumber = UnitDef::new(3, 1, 3, 4, 1, 1, true, false, false, false);
        let archer = UnitDef::new(2, 1, 1, 2, 1, 2, false, false, false, false);
        let ward_tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false).with_ward(true);
        UnitTable::from_slice(&[
            grunt,
            brute,
            tank,
            flurry4,
            pers4,
            CAT_SORCERER,
            runner,
            lumber,
            archer,
            ward_tank,
        ])
    }

    fn make_base(roster: RosterRef, hand: &[(SpellId, u8)], mana: i8) -> MinionsState {
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0)
            .with_roster(roster, [mask, mask])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 77);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 2;
        s.spawn_locked = false;
        if let Some(sp) = s.spells.as_deref_mut() {
            sp.mana = mana;
            let cold = sp.cold_mut();
            for &(id, cnt) in hand {
                cold.hands[0][id.index()] = cnt;
            }
        }
        s
    }

    fn spec_matches_fixes(spec: &TurnSpec, fixes: &[Fix]) -> bool {
        for &f in fixes {
            match f {
                Fix::Fate { cell, t } => {
                    if spec.targets[cell as usize] != t {
                        return false;
                    }
                }
                Fix::Move { cell, k } => {
                    if spec.moves[cell as usize] != k {
                        return false;
                    }
                }
                Fix::NotFate { cell, t } => {
                    if spec.targets[cell as usize] == t {
                        return false;
                    }
                }
                Fix::NotMove { cell, k } => {
                    if spec.moves[cell as usize] == k {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[test]
    fn r2a_single_target_ward_manawell_mode_b() {
        assert!(direct_spell_dp_enabled());
        let roster = test_w6_roster();
        // Enemy Tank (def 5) with Protection (+1 Ward) at (3,3), friendly Brute (atk 2) at (3,2).
        // Hand: ManaWell, Dismember (cost 1, +3 dmg). Mana = 0 -> h0 = 2, phi_0 = 2.
        // Mode A: Dismember costs 1 + 1 + 1(ward) = 3 > phi_0 = 2 (FAIL!).
        // Mode B: ManaWell (1 card) + Dismember under inf (1 card) = 2 <= 2 (SUCCEEDS!).
        let mut s = make_base(roster, &[(SpellId::ManaWell, 1), (SpellId::Dismember, 1)], 0);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let e0 = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(9)); // WardTank def 5, ward 1
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f0, k: 0 },
        ];
        match try_solve_direct(&s, &fixes, false) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
                assert_eq!(spec.spells.use_mana_well, 1);
            }
            _ => panic!("expected Mode B ManaWell direct witness"),
        }

        // Remove ManaWell -> Mode A fails Ward surcharge -> must soundly Refute directly!
        let mut s_no_mw = s.clone();
        s_no_mw.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::ManaWell.index()] = 0;
        match try_solve_direct(&s_no_mw, &fixes, false) {
            DirectResult::Refuted(_) => {
                let mut sat = TurnSat::new_with_spells(&s_no_mw, false);
                assert!(matches!(sat.complete(&fixes), SatResult::Refuted(_)));
            }
            _ => panic!("expected direct Refuted without ManaWell"),
        }
    }

    #[test]
    fn r2b_multi_target_crit_dismember_trap_and_flurry_unsummon() {
        let roster = test_w6_roster();
        // Flurry4 at (3,3) adjacent to:
        // - e0 = Tank (def 5) at (3,4) -> TARGET_KILL
        // - e1 = Grunt (def 3) at (4,3) -> TARGET_UNSUMMON
        // Hand: CriticalHit (1), Unsummon (1), Mana = 1 (phi_0 = 3).
        // Flurry spends 1 on e1 (chip -> Unsummon spell bounces e1) and 3 on e0 with CriticalHit (6 >= 5)!
        let mut s = make_base(
            roster,
            &[(SpellId::CriticalHit, 1), (SpellId::Unsummon, 1)],
            1,
        );
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 3);
        let e0 = idx(3, 4);
        let e1 = idx(4, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(3)); // Flurry4
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
        s.cells[e1 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: e1,
                t: TARGET_UNSUMMON,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f0, k: 0 },
        ];
        match try_solve_direct(&s, &fixes, false) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
            }
            _ => panic!("expected direct witness for Flurry split + Crit + Unsummon"),
        }
    }

    #[test]
    fn asymmetric_trust_escalates_on_repeat_b3_and_w5() {
        let roster = test_w6_roster();
        // Grunt (atk 1) vs Tank (def 5), hand = 1 Dismember + 1 Repeat, mana = 4.
        // Without Repeat, max dmg = 1 + 3 = 4 < 5; WITH Repeat, 1 + 3 + 3 = 7 >= 5!
        // Direct solver MUST escalate (NOT falsely refute!).
        let mut s = make_base(roster, &[(SpellId::Dismember, 1), (SpellId::Repeat, 1)], 4);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let e0 = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f0, k: 0 },
        ];
        match try_solve_direct(&s, &fixes, false) {
            DirectResult::EscalateToSat => {}
            DirectResult::Refuted(_) => {
                panic!("FALSE REFUTE when Repeat in hand makes query SAT!")
            }
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
            }
        }
        let mut sat = TurnSat::new_with_spells(&s, false);
        assert!(matches!(sat.complete(&fixes), SatResult::Witness(_, _)));
    }

    /// Mandatory `>= 5,000`-query randomized Full-46 Wave-6 differential test vs `TurnSat`
    /// (`#203` Item 3 & `#208`):
    /// - 6,000 randomized combat queries spanning clean static Wave-6, terrains + Normalize,
    ///   Cat 2a disp, Repeat, ManaWell, Ward, B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`),
    ///   Wave-5 triggers (`Absorb`/`Undying`/`Taunt`/`Sticky`/`SoulCatcher`), Lumbering, Flurry,
    ///   Persistent, multi-target CriticalHit, complete AND partial fixes, and `allow_exile`.
    /// - Asserts **0 false refutes** (`DirectResult::Refuted => TurnSat::Refuted`) and
    ///   **0 invalid witnesses** (`DirectResult::Witness => sat_verify == Ok`).
    /// - Prints exact coverage %, fallback %, and speedup vs `TurnSat::new_with_spells`.
    #[test]
    fn direct_spell_dp_5000_query_diff_vs_turnsat() {
        let roster = test_w6_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0xD15E_C75D_0006);

        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(4, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(2, 4),
            idx(3, 4),
            idx(4, 4),
        ];
        let units_pool = [
            Unit::slot(0), // Grunt
            Unit::slot(1), // Brute
            Unit::slot(2), // Tank
            Unit::slot(3), // Flurry4
            Unit::slot(4), // PersTank
            Unit::slot(5), // Sorcerer
            Unit::slot(6), // Runner
            Unit::slot(7), // LumberingHeavy
            Unit::slot(8), // Archer
            Unit::slot(9), // WardTank (ward = 1)
        ];
        let clean_spells = [
            SpellId::Fester,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::ManaWell,
        ];
        let full_w6_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
            SpellId::Normalize,
            SpellId::ManaWell,
            SpellId::Repeat,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
        ];
        let terrains = TerrainKind::ALL;

        const TOTAL_QUERIES: usize = 6_000;
        let mut direct_witness = 0usize;
        let mut direct_refuted = 0usize;
        let mut direct_escalate = 0usize;
        let mut sat_witness = 0usize;
        let mut sat_refuted = 0usize;
        let mut clean_total = 0usize;
        let mut clean_decided = 0usize;
        let mut direct_ns: u128 = 0;
        let mut sat_ns: u128 = 0;

        let mut q_idx = 0usize;
        let mut board_idx = 0usize;
        while q_idx < TOTAL_QUERIES {
            board_idx += 1;
            // 55% clean Wave-6 combat boards (realistic hands: Cat 1a/1b + ManaWell + Ward),
            // 45% adversarial Full-46 boards (B3 + Repeat + Cat 2a disp + W5 triggers + terrains).
            let adversarial = (board_idx % 20) >= 11;

            let n0 = if adversarial && rng.gen_bool(0.25) {
                idx(2, 2)
            } else {
                idx(0, 0)
            };
            let n1 = idx(7, 7);
            let mut used = bit(n0) | bit(n1);

            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let n_cards = rng.gen_range(1..=4);
            let pool: &[SpellId] = if adversarial {
                &full_w6_spells
            } else {
                &clean_spells
            };
            for _ in 0..n_cards {
                let sp = pool[rng.gen_range(0..pool.len())];
                let cap = sp.meta().copies.min(2);
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == sp) {
                    if e.1 < cap {
                        e.1 += 1;
                    }
                } else {
                    hand_vec.push((sp, 1));
                }
            }
            let mana = rng.gen_range(-2..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let n_friends = rng.gen_range(1..=3);
            let n_enemies = rng.gen_range(1..=3);
            let mut f_cells = Vec::with_capacity(n_friends);
            let mut e_cells = Vec::with_capacity(n_enemies);

            for _ in 0..n_friends {
                let mut c = arena[rng.gen_range(0..arena.len())];
                let mut tries = 0;
                while has(used, c) && tries < 20 {
                    c = arena[rng.gen_range(0..arena.len())];
                    tries += 1;
                }
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }
            for _ in 0..n_enemies {
                let mut c = arena[rng.gen_range(0..arena.len())];
                let mut tries = 0;
                while has(used, c) && tries < 20 {
                    c = arena[rng.gen_range(0..arena.len())];
                    tries += 1;
                }
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                e_cells.push(c);

                // Randomly apply Shield (+1 def) or pre-damage.
                if rng.gen_bool(0.20) {
                    let base_st = s.stats_for(1, u);
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize].apply_spell(&base_st, SpellId::Shield);
                    sp.has_any_dur = true;
                }
                if rng.gen_bool(0.15) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                // Adversarial Wave-5 banners (`Absorb`, `Undying`, `Taunt`, `Sticky`, `SoulCatcher`).
                if adversarial && rng.gen_bool(0.35) {
                    let nb = rng.gen_range(1..=2);
                    for _ in 0..nb {
                        let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                        let base_st = s.stats_for(1, u);
                        let sp = s.spells.as_deref_mut().unwrap();
                        sp.unit_durs[c as usize].apply_spell(&base_st, b);
                        sp.has_any_dur = true;
                    }
                }
            }
            if f_cells.is_empty() || e_cells.is_empty() {
                continue;
            }
            // Adversarial terrain mask placement (`Fire`/`Earth`/`Water`/`Air`).
            if adversarial && rng.gen_bool(0.30) {
                let tk = terrains[rng.gen_range(0..terrains.len())];
                let tc = arena[rng.gen_range(0..arena.len())];
                if !has(used, tc) {
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.terrains[tk.index()] = tc;
                }
            }

            // Build one `TurnSat::new_with_spells` per board (timed for cold Q=1 comparison)
            // and run 4 queries per board (complete + partial, allow_exile false/true).
            let allow_exile = adversarial && rng.gen_bool(0.25);
            let t_sat_init = Instant::now();
            let mut sat = TurnSat::new_with_spells(&s, allow_exile);
            let sat_init_ns = t_sat_init.elapsed().as_nanos();

            let queries_this_board = 4usize.min(TOTAL_QUERIES - q_idx);
            for qi in 0..queries_this_board {
                let partial = qi == 3;
                let mut fixes: Vec<Fix> = Vec::new();
                // Enemy fates
                fixes.push(Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                });
                for &ec in &e_cells {
                    if partial && rng.gen_bool(0.35) {
                        continue;
                    }
                    let t = match rng.gen_range(0..5) {
                        0 => TARGET_STAY,
                        1..=3 => TARGET_KILL,
                        _ => TARGET_UNSUMMON,
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                }
                // Friend moves
                if !partial || rng.gen_bool(0.5) {
                    fixes.push(Fix::Move { cell: n0, k: 0 });
                }
                for &fc in &f_cells {
                    if partial && rng.gen_bool(0.45) {
                        continue;
                    }
                    let k = if allow_exile && rng.gen_bool(0.10) {
                        MOVE_EXILE
                    } else if rng.gen_bool(0.65) {
                        0
                    } else {
                        let dst = arena[rng.gen_range(0..arena.len())];
                        offset_index(fc, dst)
                            .filter(|&off| move_dest_opt(fc as usize, off) == Some(dst as usize))
                            .unwrap_or(0)
                    };
                    fixes.push(Fix::Move { cell: fc, k });
                }

                let t_dp = Instant::now();
                let dp_res = try_solve_direct(&s, &fixes, allow_exile);
                direct_ns += t_dp.elapsed().as_nanos();

                let t_sat_q = Instant::now();
                let sat_res = sat.complete(&fixes);
                sat_ns += t_sat_q.elapsed().as_nanos()
                    + if qi == 0 { sat_init_ns } else { 0 };

                let sat_has_verified_witness = match &sat_res {
                    SatResult::Witness(w, order) => {
                        sat_witness += 1;
                        sat_verify(&s, w, order).is_ok()
                    }
                    SatResult::Refuted(_) => {
                        sat_refuted += 1;
                        false
                    }
                    SatResult::Unknown => false,
                };

                if !adversarial && !partial {
                    clean_total += 1;
                }

                match dp_res {
                    DirectResult::Witness(w, acts) => {
                        direct_witness += 1;
                        if !adversarial && !partial {
                            clean_decided += 1;
                        }
                        assert!(
                            sat_verify(&s, &w, &acts).is_ok(),
                            "q={q_idx} board={board_idx}: DirectResult::Witness failed sat_verify! err={:?} fixes={fixes:?}",
                            sat_verify(&s, &w, &acts)
                        );
                        assert!(
                            spec_matches_fixes(&w, &fixes),
                            "q={q_idx} board={board_idx}: DirectResult::Witness violated fixes={fixes:?}"
                        );
                    }
                    DirectResult::Refuted(_) => {
                        direct_refuted += 1;
                        if !adversarial && !partial {
                            clean_decided += 1;
                        }
                        assert!(
                            !sat_has_verified_witness,
                            "q={q_idx} board={board_idx}: FALSE REFUTE! DirectResult::Refuted but TurnSat found verified witness! fixes={fixes:?} hand={hand_vec:?} mana={mana} adv={adversarial} partial={partial}"
                        );
                    }
                    DirectResult::EscalateToSat => {
                        direct_escalate += 1;
                    }
                }

                q_idx += 1;
            }
        }

        let cov_all = 100.0 * (direct_witness + direct_refuted) as f64 / TOTAL_QUERIES as f64;
        let esc_all = 100.0 * direct_escalate as f64 / TOTAL_QUERIES as f64;
        let cov_clean = 100.0 * clean_decided as f64 / clean_total.max(1) as f64;
        let dp_us = (direct_ns as f64) / 1000.0 / (TOTAL_QUERIES as f64);
        let sat_us = (sat_ns as f64) / 1000.0 / (TOTAL_QUERIES as f64);
        let speedup = sat_us / dp_us.max(1e-6);

        eprintln!(
            "[direct_spell_dp_5000_query_diff] total={} (boards={}): direct_witness={}, direct_refuted={}, escalate={} | coverage={:.2}% (clean_complete={:.2}% [{}/{}]), fallback={:.2}% | TurnSat: wit={}, ref={} | avg direct={:.2}us vs TurnSat={:.2}us ({:.1}x speedup) | 0 false refutes, 0 invalid witnesses",
            TOTAL_QUERIES,
            board_idx,
            direct_witness,
            direct_refuted,
            direct_escalate,
            cov_all,
            cov_clean,
            clean_decided,
            clean_total,
            esc_all,
            sat_witness,
            sat_refuted,
            dp_us,
            sat_us,
            speedup
        );

        assert_eq!(direct_witness + direct_refuted + direct_escalate, TOTAL_QUERIES);
        assert!(
            cov_clean >= 90.0,
            "clean complete direct coverage too low: {cov_clean:.2}%"
        );
    }

    #[test]
    fn sorcerer_double_crit_persistent_no_false_refute() {
        let roster = test_w6_roster();
        // Single Sorcerer (`**`, 2 stars) vs enemy PersTank (def 4, persistent) with 2x CriticalHit.
        // Each star deals 1 dmg (2 with CriticalHit) -> 2 + 2 = 4 kills PersTank!
        let mut s = make_base(roster, &[(SpellId::CriticalHit, 2)], 4);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let e0 = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer `**`
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(4)); // PersTank def 4 persistent
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f0, k: 0 },
        ];
        match try_solve_direct(&s, &fixes, false) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
            }
            _ => panic!("Sorcerer ** + 2x CriticalHit vs Persistent def 4 must produce direct witness"),
        }
    }

    #[test]
    fn move_cycle_and_enemy_unblock_realization() {
        let roster = test_w6_roster();
        // Two friendly Grunts at (3,2) and (3,3) swap via Move::Cycle while (3,3) is adjacent
        // to enemy Brute (def 4, init_dmg 1 -> needs 3) at (3,4); hand = Dismember (cost 1, +3).
        // After cycle, friend at (3,3) attacks (3,4) (1 dmg) + Dismember (+3) = 4 >= 4!
        let mut s = make_base(roster, &[(SpellId::Dismember, 1)], 2);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let f1 = idx(3, 3);
        let e0 = idx(3, 4);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // Grunt
        s.cells[f1 as usize] = encode_cell(0, Unit::slot(0)); // Grunt
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
        let k01 = offset_index(f0, f1).unwrap();
        let k10 = offset_index(f1, f0).unwrap();
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f0, k: k01 },
            Fix::Move { cell: f1, k: k10 },
        ];
        match try_solve_direct(&s, &fixes, false) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
            }
            _ => panic!("expected direct witness with Move::Cycle + Dismember"),
        }
    }

    #[test]
    fn midturn_crit_stacks_and_clearable_terrain_never_false_refute() {
        let roster = test_w6_roster();
        // 1. Pre-existing `crit_stacks[e0] = 1`: Grunt (atk 1) deals 2 + Dismember (+3) = 5 >= 5.
        // Direct solver MUST NOT return `Refuted` (either verified Witness or EscalateToSat).
        let mut s = make_base(roster, &[(SpellId::Dismember, 1)], 2);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let e0 = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
        s.spells.as_deref_mut().unwrap().crit_stacks[e0 as usize] = 1;
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f0, k: 0 },
        ];
        match try_solve_direct(&s, &fixes, false) {
            DirectResult::Refuted(_) => {
                panic!("FALSE REFUTE with pre-existing crit_stacks[e0] = 1!")
            }
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
            }
            DirectResult::EscalateToSat => {}
        }

        // 2. Clearable terrain (`Normalize` in hand + Firestorm on board): impossible statically
        // because Brute cannot enter Firestorm, but MUST escalate (not Refute) when clearable!
        let mut s_t = make_base(
            roster,
            &[(SpellId::Normalize, 1), (SpellId::Fester, 1)],
            2,
        );
        let dst = idx(3, 2);
        let f_start = idx(2, 2);
        s_t.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_t.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_t.cells[f_start as usize] = encode_cell(0, Unit::slot(1)); // Brute
        s_t.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
        s_t.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = dst;
        let k_move = offset_index(f_start, dst).unwrap();
        let fixes_t = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
            Fix::Move {
                cell: f_start,
                k: k_move,
            },
        ];
        match try_solve_direct(&s_t, &fixes_t, false) {
            DirectResult::Refuted(_) => {
                panic!("FALSE REFUTE when clearable Firestorm terrain blocks move!")
            }
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s_t, &spec, &acts).is_ok());
            }
            DirectResult::EscalateToSat => {}
        }
    }

    #[test]
    fn realistic_board10_midgame_cold_speedup_and_diff() {
        // Realistic board10 mid/late-game combat boards (6 friends, 5 enemies, 4-5 hand cards)
        // measuring cold Q=1 speedup of `try_solve_direct` vs constructing `TurnSat::new_with_spells`.
        let roster = test_w6_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0xB0A2_D100_5001);
        let units_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(7),
            Unit::slot(8),
            Unit::slot(9),
        ];
        let hand_pool = [
            SpellId::Fester,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::ManaWell,
            SpellId::Shield,
        ];

        const N_BOARDS: usize = 200;
        let mut dp_ns: u128 = 0;
        let mut sat_ns: u128 = 0;
        let mut decided = 0usize;
        let mut wit = 0usize;
        let mut refu = 0usize;

        for b in 0..N_BOARDS {
            let n0 = idx(1, 1);
            let n1 = idx(8, 8);
            let mut used = bit(n0) | bit(n1);
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            for _ in 0..rng.gen_range(2..=5) {
                let sp = hand_pool[rng.gen_range(0..hand_pool.len())];
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == sp) {
                    if e.1 < 2 {
                        e.1 += 1;
                    }
                } else {
                    hand_vec.push((sp, 1));
                }
            }
            let mana = rng.gen_range(0..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..6 {
                let mut c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                while has(used, c) {
                    c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }
            for _ in 0..5 {
                let mut c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                while has(used, c) {
                    c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                e_cells.push(c);
            }

            let mut fixes = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Move { cell: n0, k: 0 },
            ];
            for (i, &ec) in e_cells.iter().enumerate() {
                let t = if i < 2 {
                    if rng.gen_bool(0.75) {
                        TARGET_KILL
                    } else {
                        TARGET_UNSUMMON
                    }
                } else {
                    TARGET_STAY
                };
                fixes.push(Fix::Fate { cell: ec, t });
            }
            for &fc in &f_cells {
                fixes.push(Fix::Move { cell: fc, k: 0 });
            }

            let t0 = Instant::now();
            let dp_res = try_solve_direct(&s, &fixes, false);
            dp_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let mut sat = TurnSat::new_with_spells(&s, false);
            let sat_res = sat.complete(&fixes);
            sat_ns += t1.elapsed().as_nanos();

            let sat_ok = matches!(&sat_res, SatResult::Witness(w, o) if sat_verify(&s, w, o).is_ok());
            match dp_res {
                DirectResult::Witness(w, o) => {
                    decided += 1;
                    wit += 1;
                    assert!(sat_verify(&s, &w, &o).is_ok(), "board {b}: invalid witness");
                    assert!(spec_matches_fixes(&w, &fixes));
                }
                DirectResult::Refuted(_) => {
                    decided += 1;
                    refu += 1;
                    assert!(!sat_ok, "board {b}: FALSE REFUTE on midgame board10!");
                }
                DirectResult::EscalateToSat => {}
            }
        }

        let dp_us = (dp_ns as f64) / 1000.0 / (N_BOARDS as f64);
        let sat_us = (sat_ns as f64) / 1000.0 / (N_BOARDS as f64);
        eprintln!(
            "[realistic_board10_midgame_cold] boards={}: decided={}/{} ({:.1}%, wit={}, ref={}) | cold Q=1 avg direct={:.2}us vs TurnSat={:.2}us ({:.1}x speedup)",
            N_BOARDS,
            decided,
            N_BOARDS,
            100.0 * decided as f64 / N_BOARDS as f64,
            wit,
            refu,
            dp_us,
            sat_us,
            sat_us / dp_us.max(1e-6)
        );
        assert_eq!(decided, N_BOARDS);
    }
}
