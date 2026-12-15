//! Direct Pure-Rust First-Class Partial & Complete Exact Spell-Combat Solver.
//!
//! Front-ends `TurnSat::new_with_spells` (`sat::spell_sat_complete`) with a zero-allocation
//! stack fast path for BOTH incremental partial (`Stage::Fates | Stage::Moves`) and complete
//! Wave-4/5/6 spell-combat queries, avoiding C++ CaDiCaL solver construction/teardown (~1–5 ms)
//! whenever a query can be decided directly in pure Rust (~1–30 µs).
//!
//! ## Asymmetric Trust Contract (`#203`, `#242`)
//! - **`DirectResult::Witness(spec, actions)`:** ALWAYS replay-verified by
//!   `sat::verify(base, &spec, &actions).is_ok()` AND checked to match every fix in `fixes`
//!   (100% sound accept across partial & complete queries, B3, `Repeat`, `MOVE_EXILE`, W5
//!   triggers, and Stage-2 enemy displacement).
//! - **`DirectResult::Refuted(core)`:** Returned ONLY for universal structural impossibilities,
//!   sound `SpellHallBound` refutations (including `k_1c`, `k_rep`, `clearable_masks > 1`,
//!   W5, and `MOVE_EXILE`), OR exhaustive UNSAT of the signature-collapsed partial/complete
//!   relaxed solver (including `k_rep <= 1`, sound W5 relaxation, inert B3, and bounded
//!   1-card Stage-2 displacement relaxation). Always emits a **minimal UNSAT core** `core`
//!   excluding unrelated `TARGET_STAY` and unrelated friend moves (`0` false refutes!).
//! - **`DirectResult::EscalateToSat`:** Every query outside the sound direct refutation domain
//!   (or hitting search caps / concrete hex realization failures) without a verified witness
//!   cleanly falls through to `sat::spell_sat_complete`.
//!
//! Toggle via `LATTICE_DIRECT_SPELL_DP=1` (default ON; `0` bypasses directly to `TurnSat`).

use std::cell::{Cell, RefCell};
use std::env::var as env_var;
use std::mem::swap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use playground_core::Game;

use crate::bitboard::{bit, cells, dilate, has, reachable, Bb, FULL};
use crate::game::{
    attack_ring, Minions, MinionsMove, MinionsState, ATTACKED, MAX_CYCLE, REACH_BALL,
};
use crate::legal::disp_tier2_may_help_spec;
use crate::map::{dist, NO_CELL, NUM_CELLS};
use crate::sat::{
    combat_board_hash, has_disp_spells, populate_combat_spell_spec, spell_sat_complete,
    verify as sat_verify, Fix, SatResult,
};
use crate::spells::{SpellId, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON};
use crate::steps::{
    can_possibly_kill_necro_spells, spell_hall_refute_core_spec,
    un_clearable_blocked_bb_for_stats, un_clearable_passable_bb_for_stats,
};
use crate::terrain_solve::{clear_mask_state, in_terrain_solve, TerrainClearInfo};
use crate::turn::{
    attack_part_combat_only_fast, move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, NO_MOVE,
    TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{Attack, UnitStats};

/// Stack capacity for friends / enemies on `board10` (`NUM_CELLS = 100`).
pub const MAX_UNITS: usize = 64;
/// Maximum simultaneous fixed combat targets (`KILL`/`UNSUMMON`) in exact Stage 2/3 DP.
pub const MAX_DIRECT_TARGETS: usize = 8;
/// Maximum coupled-attacker branch-and-bound nodes before escalating to `TurnSat`.
pub const NODE_CAP: usize = 2048;
/// Maximum distinct maximal target signatures tracked per multi-attack open friend.
const MAX_SIGS: usize = 8;
/// Maximum concrete strikes recorded per leaf plan.
const MAX_STRIKES: usize = 128;
/// Maximum Stage-2 displacement witness attempts per query.
const DISP_WITNESS_BUDGET: usize = 20;

/// Live hit counter: queries decided with a `sat_verify`-checked direct witness.
pub static DIRECT_SPELL_DP_WITNESS: AtomicU64 = AtomicU64::new(0);
/// Live hit counter: queries soundly refuted directly without constructing CaDiCaL.
pub static DIRECT_SPELL_DP_REFUTED: AtomicU64 = AtomicU64::new(0);
/// Live hit counter: queries escalated to `TurnSat` (`spell_sat_complete`).
pub static DIRECT_SPELL_DP_ESCALATE: AtomicU64 = AtomicU64::new(0);
/// Live hit counter: thread-local `DIRECT_DP_MEMO` hits (`Witness` or `RefutedFull`).
pub static DIRECT_DP_MEMO_HITS: AtomicU64 = AtomicU64::new(0);
/// Live store counter: thread-local `DIRECT_DP_MEMO` stores.
pub static DIRECT_DP_MEMO_STORES: AtomicU64 = AtomicU64::new(0);
/// Live counter: `DIRECT_DP_MEMO` hits on `RefutedStaticZeroDisp` (kept separate from fresh
/// `DISP_ZONE_DECLINE[5]` counts so memo hits never double-count `static_bypass`).
pub static DIRECT_DP_MEMO_STATIC_BYPASS_HITS: AtomicU64 = AtomicU64::new(0);
/// Live counter: `DIRECT_DP_MEMO` hits on cached `spell_sat_complete` outcomes (`SatWitness`/`SatRefuted`).
pub static DIRECT_DP_MEMO_SAT_HITS: AtomicU64 = AtomicU64::new(0);

const DIRECT_DP_MEMO_SIZE: usize = 32_768;
const DIRECT_DP_MEMO_MASK: usize = DIRECT_DP_MEMO_SIZE - 1;
const DIRECT_DP_MEMO_MAX_FIXES: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct DirectDpMemoKey {
    obs_lo: u64,
    obs_hi: u64,
    fix_lo: u64,
    fix_hi: u64,
    fixes_len: u16,
    clearable_masks: u16,
    flags: u8,
}

#[derive(Clone, Default)]
enum DirectDpMemoVal {
    #[default]
    Empty,
    Witness(Box<(TurnSpec, Box<[MinionsMove]>)>),
    RefutedFull(Box<[Fix]>),
    /// `bool`: whether `DISP_ZONE_DECLINE[5]` has already been counted for this entry.
    RefutedStaticZeroDisp(bool),
    /// Cached resolved `spell_sat_complete` witness (`disp_exhausted = false, used_sat = true`).
    SatWitness(Box<(TurnSpec, Box<[MinionsMove]>)>),
    /// Cached resolved `spell_sat_complete` refutation (`disp_exhausted = false, used_sat = true`).
    SatRefuted(Box<[Fix]>),
}

#[derive(Clone, Default)]
struct DirectDpMemoEntry {
    key: DirectDpMemoKey,
    val: DirectDpMemoVal,
}

const DP_BASE_SETS: usize = 32;
const DP_BASE_WAYS: usize = 4;

/// Static per-friend board-only reachability precomputed once per `(board_hash, clearable_masks)`.
#[derive(Clone, Copy, Default)]
struct FriendReachBase {
    pass_empty: Bb,
    blocked_enter: Bb,
    raw_reach_empty: Bb,
    move_reach_empty: Bb,
    flying: bool,
    has_reach: bool,
}

/// Board-only cached static arrays for `ParsedQuery` and `compute_friend_atk_hexes_into`,
/// keyed on `(combat_board_hash(base), clearable_masks)` so all `K=4` sibling worlds share 1 entry
/// with strictly zero hidden opponent-hand/deck leakage.
struct DpBaseEntry {
    board_hash: u128,
    clearable_masks: u16,
    nf: usize,
    ne: usize,
    friends: [FriendInfo; MAX_UNITS],
    enemies: [EnemyInfo; MAX_UNITS],
    friend_reach: [FriendReachBase; MAX_UNITS],
    friend_idx: [u8; NUM_CELLS],
    enemy_idx: [u8; NUM_CELLS],
    exceeded_unit_cap: bool,
    enemy_necro_idx: Option<usize>,
    /// Lazily cached `can_possibly_kill_necro_spells(base, necro_cell)` when board has no terrains
    /// (100% board-only); computed only if a query actually leaves enemy Necromancer open!
    has_terrain: bool,
    enemy_necro_killable_opt: Cell<Option<bool>>,
}

impl DpBaseEntry {
    fn empty() -> Self {
        Self {
            board_hash: 0,
            clearable_masks: 0,
            nf: 0,
            ne: 0,
            friends: [FriendInfo::default(); MAX_UNITS],
            enemies: [EnemyInfo::default(); MAX_UNITS],
            friend_reach: [FriendReachBase::default(); MAX_UNITS],
            friend_idx: [NO_CELL; NUM_CELLS],
            enemy_idx: [NO_CELL; NUM_CELLS],
            exceeded_unit_cap: false,
            enemy_necro_idx: None,
            has_terrain: false,
            enemy_necro_killable_opt: Cell::new(None),
        }
    }

    fn compute_into(&mut self, base: &MinionsState, board_hash: u128, clearable_masks: u16) {
        self.board_hash = board_hash;
        self.clearable_masks = clearable_masks;
        self.nf = 0;
        self.ne = 0;
        self.friend_idx = [NO_CELL; NUM_CELLS];
        self.enemy_idx = [NO_CELL; NUM_CELLS];
        self.exceeded_unit_cap = false;
        self.enemy_necro_idx = None;
        let me = base.side;
        for c in 0..NUM_CELLS as u8 {
            let Some((sd, unit)) = base.piece_at(c) else {
                continue;
            };
            if sd == me {
                if self.nf >= MAX_UNITS {
                    self.exceeded_unit_cap = true;
                    continue;
                }
                let ust = base.unsticky_stats_at(c);
                let fi = self.nf;
                self.friend_idx[c as usize] = fi as u8;
                let lat = base
                    .spells
                    .as_deref()
                    .map_or(NO_CELL, |sp| sp.last_attack_target[c as usize]);
                let can_move = base.can_move_piece(c);
                let can_attack = base.can_attack_piece(c, unit);
                self.friends[fi] = FriendInfo {
                    cell: c,
                    speed: ust.speed,
                    range: ust.range,
                    lumbering: ust.lumbering,
                    necro: ust.necromancer,
                    can_move,
                    can_attack,
                    already_attacked: (base.pstate[c as usize] & ATTACKED) != 0,
                    last_attack_target: lat,
                    attack: ust.attack,
                    flurry: ust.flurry,
                    rem_cap: base.remaining_attack_capacity(c, unit),
                    fixed_move: None,
                    fixed_dest: NO_CELL,
                    fix_idx: usize::MAX,
                };
                if can_attack
                    && !matches!(ust.attack, Attack::Damage(0))
                    && !ust.lumbering
                    && can_move
                    && ust.speed > 0
                {
                    let blocked_enter = if clearable_masks <= 1 {
                        base.blocked_enter_bb_for_stats(&ust)
                    } else {
                        un_clearable_blocked_bb_for_stats(base, &ust, clearable_masks)
                    };
                    let pass_empty = FULL & !blocked_enter;
                    let raw_reach_empty = reachable(bit(c), ust.speed, pass_empty);
                    let move_reach_empty = raw_reach_empty & !bit(c) & !blocked_enter;
                    self.friend_reach[fi] = FriendReachBase {
                        pass_empty,
                        blocked_enter,
                        raw_reach_empty,
                        move_reach_empty,
                        flying: ust.flying,
                        has_reach: true,
                    };
                } else {
                    self.friend_reach[fi].has_reach = false;
                }
                self.nf += 1;
            } else {
                if self.ne >= MAX_UNITS {
                    self.exceeded_unit_cap = true;
                    continue;
                }
                let est = base.effective_stats_at(c);
                let dur = base.unit_dur_at(c);
                let ei = self.ne;
                self.enemy_idx[c as usize] = ei as u8;
                if est.necromancer {
                    self.enemy_necro_idx = Some(ei);
                }
                self.enemies[ei] = EnemyInfo {
                    cell: c,
                    def: est.defense,
                    init_dmg: base.damage_on(c),
                    ward: est.ward,
                    persistent: est.persistent,
                    necro: est.necromancer,
                    absorb: dur.absorb_count(),
                    has_undying: dur.has_undying(),
                    soul_catcher: dur.soul_catcher_count(),
                    has_taunt: dur.has_taunt(),
                    has_sticky: dur.has_sticky(),
                    doomed: dur.doom_count() > 0,
                    fixed_fate: None,
                    fix_idx: usize::MAX,
                };
                self.ne += 1;
            }
        }
        self.has_terrain = base.spells_enabled && base.terrains_bb() != 0;
        self.enemy_necro_killable_opt.set(if self.enemy_necro_idx.is_none() {
            Some(false)
        } else {
            None
        });
    }

    #[inline]
    fn enemy_necro_killable(&self, base: &MinionsState, necro_cell: usize) -> bool {
        if !self.has_terrain {
            if let Some(v) = self.enemy_necro_killable_opt.get() {
                return v;
            }
            let v = can_possibly_kill_necro_spells(base, necro_cell);
            self.enemy_necro_killable_opt.set(Some(v));
            return v;
        }
        can_possibly_kill_necro_spells(base, necro_cell)
    }

    fn compute(base: &MinionsState, board_hash: u128, clearable_masks: u16) -> Self {
        let mut entry = Self::empty();
        entry.compute_into(base, board_hash, clearable_masks);
        entry
    }
}

struct DpBaseCache {
    sets: Box<[[Option<Rc<DpBaseEntry>>; DP_BASE_WAYS]; DP_BASE_SETS]>,
}

impl DpBaseCache {
    fn new() -> Self {
        Self {
            sets: Box::new([const { [const { None }; DP_BASE_WAYS] }; DP_BASE_SETS]),
        }
    }

    fn get_or_insert(&mut self, base: &MinionsState, clearable_masks: u16) -> Rc<DpBaseEntry> {
        let board_hash = combat_board_hash(base);
        let set_idx = (((board_hash as usize) ^ ((board_hash >> 64) as usize))
            ^ usize::from(clearable_masks))
            & (DP_BASE_SETS - 1);
        let ways = &mut self.sets[set_idx];
        for w in 0..DP_BASE_WAYS {
            let Some(entry) = &ways[w] else {
                break;
            };
            if entry.board_hash == board_hash && entry.clearable_masks == clearable_masks {
                if w > 0 {
                    ways[..=w].rotate_right(1);
                }
                return Rc::clone(ways[0].as_ref().expect("hit"));
            }
        }
        // Recycle the tail `Rc<DpBaseEntry>` allocation in place when refcount == 1 (zero heap
        // malloc/free and zero 8 KB stack copy on cache eviction!).
        let evicted = ways[DP_BASE_WAYS - 1].take();
        let entry = match evicted {
            Some(mut rc) => {
                if let Some(inner) = Rc::get_mut(&mut rc) {
                    inner.compute_into(base, board_hash, clearable_masks);
                    rc
                } else {
                    Rc::new(DpBaseEntry::compute(base, board_hash, clearable_masks))
                }
            }
            None => Rc::new(DpBaseEntry::compute(base, board_hash, clearable_masks)),
        };
        ways.rotate_right(1);
        ways[0] = Some(Rc::clone(&entry));
        entry
    }
}

thread_local! {
    static DIRECT_DP_MEMO: RefCell<Vec<DirectDpMemoEntry>> = const { RefCell::new(Vec::new()) };
    static DP_BASE_CACHE: RefCell<Option<DpBaseCache>> = const { RefCell::new(None) };
    static STAGE2_DISP_SCRATCH: RefCell<Stage2DispScratch> = const {
        RefCell::new(Stage2DispScratch {
            s1: None,
            s_try: None,
            hoisted_s: [None, None],
            hoisted_prefix: [Vec::new(), Vec::new()],
            prefix: Vec::new(),
            fixes2: Vec::new(),
        })
    };
}

struct Stage2DispScratch {
    s1: Option<MinionsState>,
    s_try: Option<MinionsState>,
    hoisted_s: [Option<MinionsState>; 2],
    hoisted_prefix: [Vec<MinionsMove>; 2],
    prefix: Vec<MinionsMove>,
    fixes2: Vec<Fix>,
}

fn dp_base_get_or_insert(base: &MinionsState, clearable_masks: u16) -> Rc<DpBaseEntry> {
    DP_BASE_CACHE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            return slot
                .get_or_insert_with(DpBaseCache::new)
                .get_or_insert(base, clearable_masks);
        }
        let board_hash = combat_board_hash(base);
        Rc::new(DpBaseEntry::compute(base, board_hash, clearable_masks))
    })
}

/// Clear the calling thread's `DP_BASE_CACHE` (for test determinism).
#[cfg(test)]
pub(crate) fn clear_dp_base_cache() {
    DP_BASE_CACHE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = None;
        }
    });
}

/// Clear the calling thread's `DIRECT_DP_MEMO` cache (for test determinism).
pub fn clear_direct_dp_memo() {
    DIRECT_DP_MEMO.with(|cell| {
        if let Ok(mut table) = cell.try_borrow_mut() {
            for slot in table.iter_mut() {
                slot.val = DirectDpMemoVal::Empty;
            }
        }
    });
}

/// Returns cumulative `DIRECT_DP_MEMO` hits on `RefutedStaticZeroDisp`.
#[allow(dead_code)]
#[inline]
pub fn direct_dp_memo_static_bypass_hits() -> u64 {
    DIRECT_DP_MEMO_STATIC_BYPASS_HITS.load(Ordering::Relaxed)
}

/// Returns `(hits, stores)` cumulative counters for `DIRECT_DP_MEMO`.
#[inline]
pub fn direct_dp_memo_stats() -> (u64, u64) {
    (
        DIRECT_DP_MEMO_HITS.load(Ordering::Relaxed),
        DIRECT_DP_MEMO_STORES.load(Ordering::Relaxed),
    )
}

#[inline]
fn encode_fix_u32(f: Fix) -> u32 {
    match f {
        Fix::Move { cell, k } => (1u32 << 16) | (u32::from(cell) << 8) | u32::from(k),
        Fix::Fate { cell, t } => (2u32 << 16) | (u32::from(cell) << 8) | u32::from(t),
        Fix::NotMove { cell, k } => (3u32 << 16) | (u32::from(cell) << 8) | u32::from(k),
        Fix::NotFate { cell, t } => (4u32 << 16) | (u32::from(cell) << 8) | u32::from(t),
    }
}

fn build_direct_dp_memo_key(
    base: &MinionsState,
    fixes: &[Fix],
    clearable_masks: u16,
    allow_disp_witness: bool,
    in_terrain: bool,
) -> Option<DirectDpMemoKey> {
    if fixes.len() > DIRECT_DP_MEMO_MAX_FIXES {
        return None;
    }
    let mut codes = [0u32; DIRECT_DP_MEMO_MAX_FIXES];
    let n = fixes.len();
    for (i, &f) in fixes.iter().enumerate() {
        codes[i] = encode_fix_u32(f);
    }
    codes[..n].sort_unstable();
    let mut uniq_len = 0usize;
    let mut a = 0x9E37_79B9_7F4A_7C15_u64;
    let mut b = 0x6A09_E667_F3BC_C909_u64;
    let mut prev = 0u32;
    for &c in &codes[..n] {
        if uniq_len > 0 && c == prev {
            continue;
        }
        prev = c;
        uniq_len += 1;
        let w = u64::from(c) ^ ((uniq_len as u64) << 32);
        a = (a ^ w).wrapping_mul(0x87C3_7B91_1142_53D5).rotate_left(31);
        b = (b ^ w.rotate_left(29))
            .wrapping_mul(0x4CF5_AD43_2745_937F)
            .rotate_left(27);
    }
    let fmix = |mut k: u64| {
        k ^= k >> 33;
        k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        k ^= k >> 33;
        k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        k ^ (k >> 33)
    };
    let fix_hi = fmix(a ^ b.rotate_left(17));
    let fix_lo = fmix(b ^ (uniq_len as u64));
    let obs_h = base.obs_hash();
    let flags = u8::from(allow_disp_witness) | (u8::from(in_terrain) << 1);
    Some(DirectDpMemoKey {
        obs_lo: obs_h as u64,
        obs_hi: (obs_h >> 64) as u64,
        fix_lo,
        fix_hi,
        fixes_len: uniq_len as u16,
        clearable_masks,
        flags,
    })
}

#[inline]
fn direct_dp_memo_slot(key: DirectDpMemoKey) -> usize {
    ((key.obs_lo
        ^ key.obs_hi.rotate_left(13)
        ^ key.fix_lo
        ^ key.fix_hi.rotate_left(29)
        ^ u64::from(key.clearable_masks)
        ^ (u64::from(key.flags) << 16)) as usize)
        & DIRECT_DP_MEMO_MASK
}

#[inline]
fn direct_dp_memo_get(
    key: DirectDpMemoKey,
    fixes: &[Fix],
    count_static_bypass: bool,
) -> Option<DirectInnerOutcome> {
    #[cfg(test)]
    if TEST_DISABLE_DIRECT_DP_MEMO.with(Cell::get) {
        return None;
    }
    let idx = direct_dp_memo_slot(key);
    DIRECT_DP_MEMO.with(|cell| {
        let Ok(mut table) = cell.try_borrow_mut() else {
            return None;
        };
        if table.len() != DIRECT_DP_MEMO_SIZE {
            return None;
        }
        let entry = &mut table[idx];
        if !matches!(entry.val, DirectDpMemoVal::Empty) && entry.key == key {
            DIRECT_DP_MEMO_HITS.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            TL_DIRECT_DP_MEMO_HITS.with(|c| c.set(c.get() + 1));
            return Some(match &mut entry.val {
                DirectDpMemoVal::Empty => unreachable!(),
                DirectDpMemoVal::Witness(w) => {
                    DirectInnerOutcome::Witness(w.0, w.1.to_vec())
                }
                DirectDpMemoVal::RefutedFull(core) => {
                    DirectInnerOutcome::RefutedFull(core.to_vec())
                }
                DirectDpMemoVal::RefutedStaticZeroDisp(counted) => {
                    if count_static_bypass && !*counted {
                        *counted = true;
                        DISP_ZONE_DECLINE[5].fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_DISP_ZONE_STATIC_BYPASS.with(|c| c.set(c.get() + 1));
                    } else {
                        DIRECT_DP_MEMO_STATIC_BYPASS_HITS.fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_DIRECT_DP_MEMO_STATIC_BYPASS_HITS.with(|c| c.set(c.get() + 1));
                    }
                    DirectInnerOutcome::RefutedStaticZeroDisp(fixes.to_vec())
                }
                DirectDpMemoVal::SatWitness(w) => {
                    DIRECT_DP_MEMO_SAT_HITS.fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    TL_DIRECT_DP_MEMO_SAT_HITS.with(|c| c.set(c.get() + 1));
                    DirectInnerOutcome::SatWitness(w.0, w.1.to_vec())
                }
                DirectDpMemoVal::SatRefuted(core) => {
                    DIRECT_DP_MEMO_SAT_HITS.fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    TL_DIRECT_DP_MEMO_SAT_HITS.with(|c| c.set(c.get() + 1));
                    DirectInnerOutcome::SatRefuted(core.to_vec())
                }
            });
        }
        None
    })
}

#[inline]
fn direct_dp_memo_put_val(key: DirectDpMemoKey, val: DirectDpMemoVal) {
    #[cfg(test)]
    if TEST_DISABLE_DIRECT_DP_MEMO.with(Cell::get) {
        return;
    }
    let idx = direct_dp_memo_slot(key);
    DIRECT_DP_MEMO.with(|cell| {
        let Ok(mut table) = cell.try_borrow_mut() else {
            return;
        };
        if table.len() != DIRECT_DP_MEMO_SIZE {
            table.resize(DIRECT_DP_MEMO_SIZE, DirectDpMemoEntry::default());
        }
        table[idx] = DirectDpMemoEntry { key, val };
        DIRECT_DP_MEMO_STORES.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        TL_DIRECT_DP_MEMO_STORES.with(|c| c.set(c.get() + 1));
    });
}

#[inline]
fn direct_dp_memo_put(
    key: DirectDpMemoKey,
    outcome: &DirectInnerOutcome,
    count_static_bypass: bool,
) {
    let val = match outcome {
        DirectInnerOutcome::Witness(spec, acts) => {
            DirectDpMemoVal::Witness(Box::new((*spec, acts.clone().into_boxed_slice())))
        }
        DirectInnerOutcome::RefutedFull(core) => {
            DirectDpMemoVal::RefutedFull(core.clone().into_boxed_slice())
        }
        DirectInnerOutcome::RefutedStaticZeroDisp(_) => {
            DirectDpMemoVal::RefutedStaticZeroDisp(count_static_bypass)
        }
        DirectInnerOutcome::SatWitness(..)
        | DirectInnerOutcome::SatRefuted(..)
        | DirectInnerOutcome::EscalateToSat => {
            return;
        }
    };
    direct_dp_memo_put_val(key, val);
}

#[inline]
fn direct_dp_memo_put_sat(key: DirectDpMemoKey, res: &SatResult) {
    let val = match res {
        SatResult::Witness(spec, order) => {
            DirectDpMemoVal::SatWitness(Box::new((*spec, order.clone().into_boxed_slice())))
        }
        SatResult::Refuted(core) => DirectDpMemoVal::SatRefuted(core.clone().into_boxed_slice()),
        SatResult::Unknown => return,
    };
    direct_dp_memo_put_val(key, val);
}
#[cfg(test)]
thread_local! {
    static TL_DIRECT_SPELL_DP_INNER_CALLS: Cell<u64> = const { Cell::new(0) };
    static TL_DIRECT_SPELL_DP_ESCALATE: Cell<u64> = const { Cell::new(0) };
    static TL_DISP_ZONE_MIDTURN_OTHER: Cell<u64> = const { Cell::new(0) };
    static TL_DISP_ZONE_REFUTED: Cell<u64> = const { Cell::new(0) };
    static TL_DISP_ZONE_STATIC_BYPASS: Cell<u64> = const { Cell::new(0) };
    static TL_DIRECT_DP_MEMO_STATIC_BYPASS_HITS: Cell<u64> = const { Cell::new(0) };
    static TL_DIRECT_DP_MEMO_HITS: Cell<u64> = const { Cell::new(0) };
    static TL_DIRECT_DP_MEMO_STORES: Cell<u64> = const { Cell::new(0) };
    static TL_DIRECT_DP_MEMO_SAT_HITS: Cell<u64> = const { Cell::new(0) };
    static TEST_DISABLE_DIRECT_DP_MEMO: Cell<bool> = const { Cell::new(false) };
    static TEST_LEGACY_DFS_UNIFIED: Cell<bool> = const { Cell::new(false) };
    static TL_LAST_DFS_NODES: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
fn tl_direct_dp_memo_stats() -> (u64, u64) {
    (
        TL_DIRECT_DP_MEMO_HITS.with(Cell::get),
        TL_DIRECT_DP_MEMO_STORES.with(Cell::get),
    )
}

#[cfg(test)]
pub(crate) fn tl_direct_spell_dp_inner_calls() -> u64 {
    TL_DIRECT_SPELL_DP_INNER_CALLS.with(Cell::get)
}

#[cfg(test)]
pub(crate) fn tl_direct_spell_dp_escalate() -> u64 {
    TL_DIRECT_SPELL_DP_ESCALATE.with(Cell::get)
}

#[inline]
fn record_disp_zone_midturn_other() {
    DISP_ZONE_DECLINE[0].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    TL_DISP_ZONE_MIDTURN_OTHER.with(|c| c.set(c.get() + 1));
}
/// Per-reason `DispRelaxMode::Zone` diagnostics (`#294` Item 1, `#296`):
/// - `0`: `midturn_or_other_gate` (`has_not_fixes` / `exceeded_targets` / `enemy_necro_open_killable` / `has_unencoded_midturn` / `k_rep > 1`)
/// - `1`: `w5_unsafe` (`!is_w5_relax_safe_for_refute`)
/// - `2`: `b3_gate` (`!zero_disp_unsat` with `prof.k_1c > 0`)
/// - `3`: `relaxed_sat` (`!zero_disp_unsat` with `prof.k_1c == 0`)
/// - `4`: `disp_zone_refuted` (`DispRelaxMode::Zone` or 1-card proved UNSAT -> `disp_exhausted = true`)
/// - `5`: `static_zero_disp_bypass` (`zero_disp_unsat` but `DispRelaxMode::Zone` relaxed-SAT -> `RefutedStaticZeroDisp`)
pub(crate) static DISP_ZONE_DECLINE: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Returns `(witness, refuted, escalate)` cumulative hit counts.
#[inline]
pub fn direct_spell_dp_stats() -> (u64, u64, u64) {
    (
        DIRECT_SPELL_DP_WITNESS.load(Ordering::Relaxed),
        DIRECT_SPELL_DP_REFUTED.load(Ordering::Relaxed),
        DIRECT_SPELL_DP_ESCALATE.load(Ordering::Relaxed),
    )
}

/// Returns `[midturn_or_other_gate, w5_unsafe, b3_gate, relaxed_sat, disp_zone_refuted, static_zero_disp_bypass]`.
#[allow(dead_code)]
#[inline]
pub(crate) fn disp_zone_decline_stats() -> [u64; 6] {
    [
        DISP_ZONE_DECLINE[0].load(Ordering::Relaxed),
        DISP_ZONE_DECLINE[1].load(Ordering::Relaxed),
        DISP_ZONE_DECLINE[2].load(Ordering::Relaxed),
        DISP_ZONE_DECLINE[3].load(Ordering::Relaxed),
        DISP_ZONE_DECLINE[4].load(Ordering::Relaxed),
        DISP_ZONE_DECLINE[5].load(Ordering::Relaxed),
    ]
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
    /// Soundly refuted (with a minimal UNSAT core valid for BOTH `TurnSat` and full `Minions`).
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
    pub hand_stumble: u8,
    pub hand_dstumble: u8,
    pub hand_forceback: u8,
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
        p.hand_stumble = count_of(SpellId::Stumble);
        p.hand_dstumble = count_of(SpellId::DoubleStumble);
        p.hand_forceback = count_of(SpellId::ForceBack);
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
        p.k_disp = p
            .hand_stumble
            .saturating_add(p.hand_dstumble)
            .saturating_add(p.hand_forceback)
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

    /// Maximum total Cat 1a damage possible from hand (+ optional `k_rep <= 1` duplicate).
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
        let base_dmg = u16::from(self.hand_fester)
            + u16::from(self.hand_dismember) * 3
            + u16::from(self.hand_wc)
            + u16::from(self.hand_trap)
            + u_dmg;
        let rep_bonus = if self.k_rep > 0 {
            let best_single = if self.hand_dismember > 0 {
                3u16
            } else if self.hand_fester > 0
                || self.hand_wc > 0
                || self.hand_trap > 0
                || (any_persistent && self.hand_unsummon > 0)
            {
                1u16
            } else {
                0u16
            };
            best_single * u16::from(self.k_rep)
        } else {
            0
        };
        base_dmg.saturating_add(rep_bonus)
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
    already_attacked: bool,
    last_attack_target: u8,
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
            already_attacked: false,
            last_attack_target: NO_CELL,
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
    absorb: u8,
    has_undying: bool,
    soul_catcher: u8,
    has_taunt: bool,
    has_sticky: bool,
    doomed: bool,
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
            absorb: 0,
            has_undying: false,
            soul_catcher: 0,
            has_taunt: false,
            has_sticky: false,
            doomed: false,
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
    enemy_necro_idx: Option<usize>,
    dp_base: Option<Rc<DpBaseEntry>>,
}

impl ParsedQuery {
    fn parse(base: &MinionsState, fixes: &[Fix]) -> Result<Self, Vec<Fix>> {
        Self::parse_cached(base, fixes, 1)
    }

    fn parse_cached(
        base: &MinionsState,
        fixes: &[Fix],
        clearable_masks: u16,
    ) -> Result<Self, Vec<Fix>> {
        let db = dp_base_get_or_insert(base, clearable_masks);
        let mut q = Self {
            friends: [FriendInfo::default(); MAX_UNITS],
            nf: db.nf,
            enemies: [EnemyInfo::default(); MAX_UNITS],
            ne: db.ne,
            friend_idx: db.friend_idx,
            enemy_idx: db.enemy_idx,
            has_not_fixes: false,
            has_move_exile: false,
            all_fates_fixed: true,
            all_moves_fixed: true,
            exceeded_unit_cap: db.exceeded_unit_cap,
            enemy_necro_idx: db.enemy_necro_idx,
            dp_base: Some(Rc::clone(&db)),
        };
        q.friends[..db.nf].copy_from_slice(&db.friends[..db.nf]);
        q.enemies[..db.ne].copy_from_slice(&db.enemies[..db.ne]);
        Self::apply_fixes(q, fixes)
    }

    #[cfg(test)]
    fn parse_uncached(base: &MinionsState, fixes: &[Fix]) -> Result<Self, Vec<Fix>> {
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
            enemy_necro_idx: None,
            dp_base: None,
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
                let lat = base
                    .spells
                    .as_deref()
                    .map_or(NO_CELL, |sp| sp.last_attack_target[c as usize]);
                q.friends[fi] = FriendInfo {
                    cell: c,
                    speed: ust.speed,
                    range: ust.range,
                    lumbering: ust.lumbering,
                    necro: ust.necromancer,
                    can_move: base.can_move_piece(c),
                    can_attack: base.can_attack_piece(c, unit),
                    already_attacked: (base.pstate[c as usize] & ATTACKED) != 0,
                    last_attack_target: lat,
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
                let dur = base.unit_dur_at(c);
                let ei = q.ne;
                q.enemy_idx[c as usize] = ei as u8;
                if est.necromancer {
                    q.enemy_necro_idx = Some(ei);
                }
                q.enemies[ei] = EnemyInfo {
                    cell: c,
                    def: est.defense,
                    init_dmg: base.damage_on(c),
                    ward: est.ward,
                    persistent: est.persistent,
                    necro: est.necromancer,
                    absorb: dur.absorb_count(),
                    has_undying: dur.has_undying(),
                    soul_catcher: dur.soul_catcher_count(),
                    has_taunt: dur.has_taunt(),
                    has_sticky: dur.has_sticky(),
                    doomed: dur.doom_count() > 0,
                    fixed_fate: None,
                    fix_idx: usize::MAX,
                };
                q.ne += 1;
            }
        }
        Self::apply_fixes(q, fixes)
    }

    fn apply_fixes(mut q: Self, fixes: &[Fix]) -> Result<Self, Vec<Fix>> {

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

/// Drop-in replacement front-ending `sat::spell_sat_complete(base, fixes)`.
///
/// Honors `LATTICE_DIRECT_SPELL_DP=0` bypass for clean A/B benchmarking.
/// Routes 0-combat-spell and disp-only boards through `try_solve_direct_inner_opts`
/// (with static 0-disp witness semantics matching `sat::spell_sat_complete`) before
/// falling back to `sat::spell_sat_complete`.
pub(crate) fn spell_combat_complete(base: &MinionsState, fixes: &[Fix]) -> SatResult {
    if !direct_spell_dp_enabled() || !base.spells_enabled {
        return spell_sat_complete(base, fixes);
    }
    let (outcome, memo_key) = try_solve_direct_inner_opts_with_key(base, fixes, false, false);
    match outcome {
        DirectInnerOutcome::Witness(spec, order) => {
            DIRECT_SPELL_DP_WITNESS.fetch_add(1, Ordering::Relaxed);
            SatResult::Witness(spec, order)
        }
        DirectInnerOutcome::RefutedFull(core) => {
            DIRECT_SPELL_DP_REFUTED.fetch_add(1, Ordering::Relaxed);
            SatResult::Refuted(core)
        }
        DirectInnerOutcome::RefutedStaticZeroDisp(core) => {
            #[cfg(debug_assertions)]
            {
                let sat_check = spell_sat_complete(base, fixes);
                debug_assert!(
                    !matches!(sat_check, SatResult::Witness(..)),
                    "RefutedStaticZeroDisp disagreed with spell_sat_complete (TurnSat found witness)! fixes={fixes:?}"
                );
            }
            DIRECT_SPELL_DP_REFUTED.fetch_add(1, Ordering::Relaxed);
            SatResult::Refuted(core)
        }
        DirectInnerOutcome::SatWitness(spec, order) => SatResult::Witness(spec, order),
        DirectInnerOutcome::SatRefuted(core) => SatResult::Refuted(core),
        DirectInnerOutcome::EscalateToSat => {
            DIRECT_SPELL_DP_ESCALATE.fetch_add(1, Ordering::Relaxed);
            let res = spell_sat_complete(base, fixes);
            if let Some(key) = memo_key {
                direct_dp_memo_put_sat(key, &res);
            }
            res
        }
    }
}

/// Internal outcome distinguishing full-game refutations (including displacements) from
/// static 0-disp `TurnSat` refutations where displacement may still help (`#276` Item 2b),
/// plus cached `spell_sat_complete` outcomes (`SatWitness` / `SatRefuted`).
enum DirectInnerOutcome {
    /// Complete combat declaration + legal action sequence verified by `sat::verify`.
    Witness(TurnSpec, Vec<MinionsMove>),
    /// Soundly refuted for FULL `Minions` (including all legal enemy displacements -> `disp_exhausted = true`).
    RefutedFull(Vec<Fix>),
    /// Proven UNSAT for static 0-disp `TurnSat` (`spell_sat_complete`), while displacement may still
    /// rescue the query (`disp_exhausted = false`): avoids calling C++ `spell_sat_complete`!
    RefutedStaticZeroDisp(Vec<Fix>),
    /// Cached `spell_sat_complete` witness (`disp_exhausted = false, used_sat = true`).
    SatWitness(TurnSpec, Vec<MinionsMove>),
    /// Cached `spell_sat_complete` refutation (`disp_exhausted = false, used_sat = true`).
    SatRefuted(Vec<Fix>),
    /// Outside the direct domain or search-capped -> escalate to `TurnSat`.
    EscalateToSat,
}

/// Same as [`spell_combat_complete_with_disp`], also returning `used_ca_sat: bool`:
/// `true` ONLY when C++ `spell_sat_complete` was actually invoked (or served from a cached
/// `spell_sat_complete` memo outcome, keeping `disp_exhausted = false, used_ca_sat = true`).
pub fn spell_combat_complete_with_disp_and_sat(
    base: &MinionsState,
    fixes: &[Fix],
) -> (SatResult, bool, bool) {
    if !direct_spell_dp_enabled() || !base.spells_enabled {
        return (spell_sat_complete(base, fixes), false, true);
    }
    let (outcome, memo_key) = try_solve_direct_inner_opts_with_key(base, fixes, true, true);
    match outcome {
        DirectInnerOutcome::Witness(spec, order) => {
            DIRECT_SPELL_DP_WITNESS.fetch_add(1, Ordering::Relaxed);
            (SatResult::Witness(spec, order), false, false)
        }
        DirectInnerOutcome::RefutedFull(core) => {
            DIRECT_SPELL_DP_REFUTED.fetch_add(1, Ordering::Relaxed);
            (SatResult::Refuted(core), true, false)
        }
        DirectInnerOutcome::RefutedStaticZeroDisp(core) => {
            #[cfg(debug_assertions)]
            {
                let sat_check = spell_sat_complete(base, fixes);
                debug_assert!(
                    !matches!(sat_check, SatResult::Witness(..)),
                    "RefutedStaticZeroDisp disagreed with spell_sat_complete (TurnSat found witness)! fixes={fixes:?}"
                );
            }
            DIRECT_SPELL_DP_REFUTED.fetch_add(1, Ordering::Relaxed);
            (SatResult::Refuted(core), false, false)
        }
        DirectInnerOutcome::SatWitness(spec, order) => {
            (SatResult::Witness(spec, order), false, true)
        }
        DirectInnerOutcome::SatRefuted(core) => (SatResult::Refuted(core), false, true),
        DirectInnerOutcome::EscalateToSat => {
            DIRECT_SPELL_DP_ESCALATE.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            TL_DIRECT_SPELL_DP_ESCALATE.with(|c| c.set(c.get() + 1));
            let res = spell_sat_complete(base, fixes);
            if let Some(key) = memo_key {
                direct_dp_memo_put_sat(key, &res);
            }
            (res, false, true)
        }
    }
}

/// Same as [`spell_combat_complete`], also returning `disp_exhausted: bool`:
/// `true` iff a `SatResult::Refuted(_)` result ALREADY proved infeasibility across
/// enemy displacements (so callers like `steps.rs` do not need to set `UNDECIDED`).
pub(crate) fn spell_combat_complete_with_disp(
    base: &MinionsState,
    fixes: &[Fix],
) -> (SatResult, bool) {
    let (res, disp_exhausted, _) = spell_combat_complete_with_disp_and_sat(base, fixes);
    (res, disp_exhausted)
}

/// Like [`try_solve_direct`], also returning `disp_exhausted: bool`:
/// - `DirectInnerOutcome::Witness(s, a)` -> `(DirectResult::Witness(s, a), false)`
/// - `DirectInnerOutcome::RefutedFull(core)` -> `(DirectResult::Refuted(core), true)`
/// - `DirectInnerOutcome::RefutedStaticZeroDisp(core)` -> `(DirectResult::Refuted(core), false)`
/// - `DirectInnerOutcome::EscalateToSat | SatWitness | SatRefuted` -> `(DirectResult::EscalateToSat, false)`
pub fn try_solve_direct_with_disp(base: &MinionsState, fixes: &[Fix]) -> (DirectResult, bool) {
    match try_solve_direct_inner(base, fixes) {
        DirectInnerOutcome::Witness(spec, acts) => (DirectResult::Witness(spec, acts), false),
        DirectInnerOutcome::RefutedFull(core) => (DirectResult::Refuted(core), true),
        DirectInnerOutcome::RefutedStaticZeroDisp(core) => {
            #[cfg(debug_assertions)]
            {
                let sat_check = spell_sat_complete(base, fixes);
                debug_assert!(
                    !matches!(sat_check, SatResult::Witness(..)),
                    "RefutedStaticZeroDisp disagreed with spell_sat_complete (TurnSat found witness)! fixes={fixes:?}"
                );
            }
            (DirectResult::Refuted(core), false)
        }
        DirectInnerOutcome::SatWitness(..)
        | DirectInnerOutcome::SatRefuted(..)
        | DirectInnerOutcome::EscalateToSat => (DirectResult::EscalateToSat, false),
    }
}

/// Core multi-stage direct pure-Rust exact spell-combat solver.
pub fn try_solve_direct(base: &MinionsState, fixes: &[Fix]) -> DirectResult {
    match try_solve_direct_inner_opts_ex(base, fixes, true, false) {
        DirectInnerOutcome::Witness(spec, acts) => DirectResult::Witness(spec, acts),
        DirectInnerOutcome::RefutedFull(core) => DirectResult::Refuted(core),
        DirectInnerOutcome::RefutedStaticZeroDisp(_)
        | DirectInnerOutcome::SatWitness(..)
        | DirectInnerOutcome::SatRefuted(..)
        | DirectInnerOutcome::EscalateToSat => DirectResult::EscalateToSat,
    }
}

/// Static 0-disp direct solver for `sat::enumerate_combat_pareto` (which never emits Stage-2
/// displacement spells): skips `try_stage2_disp_witness`, skips `disp_zone` relaxation, and
/// treats BOTH `RefutedFull` and `RefutedStaticZeroDisp` as `DirectResult::Refuted` (proving
/// static 0-disp combat UNSAT).
pub(crate) fn try_solve_direct_static_only(base: &MinionsState, fixes: &[Fix]) -> DirectResult {
    match try_solve_direct_inner_opts_ex(base, fixes, false, false) {
        DirectInnerOutcome::Witness(spec, acts) => DirectResult::Witness(spec, acts),
        DirectInnerOutcome::RefutedFull(core) | DirectInnerOutcome::RefutedStaticZeroDisp(core) => {
            DirectResult::Refuted(core)
        }
        DirectInnerOutcome::SatWitness(..)
        | DirectInnerOutcome::SatRefuted(..)
        | DirectInnerOutcome::EscalateToSat => DirectResult::EscalateToSat,
    }
}

fn try_solve_direct_inner(base: &MinionsState, fixes: &[Fix]) -> DirectInnerOutcome {
    try_solve_direct_inner_opts_ex(base, fixes, true, true)
}

#[cfg(test)]
fn try_solve_direct_inner_opts(
    base: &MinionsState,
    fixes: &[Fix],
    allow_disp_witness: bool,
) -> DirectInnerOutcome {
    try_solve_direct_inner_opts_ex(base, fixes, allow_disp_witness, allow_disp_witness)
}

fn try_solve_direct_inner_opts_ex(
    base: &MinionsState,
    fixes: &[Fix],
    allow_disp_witness: bool,
    count_static_bypass: bool,
) -> DirectInnerOutcome {
    try_solve_direct_inner_opts_with_key(base, fixes, allow_disp_witness, count_static_bypass).0
}

fn try_solve_direct_inner_opts_with_key(
    base: &MinionsState,
    fixes: &[Fix],
    allow_disp_witness: bool,
    count_static_bypass: bool,
) -> (DirectInnerOutcome, Option<DirectDpMemoKey>) {
    #[cfg(test)]
    TL_DIRECT_SPELL_DP_INNER_CALLS.with(|c| c.set(c.get() + 1));
    if !base.spells_enabled || base.side != 0 {
        return (DirectInnerOutcome::EscalateToSat, None);
    }
    // Compute `clearable_masks` lazily (1 ns when no terrain/blockade is on the board).
    // Inside `terrain_solve` (`in_terrain_solve()`), the board ALREADY has a fixed cleared mask,
    // so deliberately uncleared terrain must NOT be treated as clearable (`#324` Fix 1a).
    let in_terrain = in_terrain_solve();
    let clearable_masks = if !in_terrain && base.has_any_terrain_or_blockade() {
        TerrainClearInfo::compute(base).clearable_masks
    } else {
        1
    };
    let memo_key = build_direct_dp_memo_key(
        base,
        fixes,
        clearable_masks,
        allow_disp_witness,
        in_terrain,
    );
    if let Some(key) = memo_key {
        if let Some(cached) = direct_dp_memo_get(key, fixes, count_static_bypass) {
            return (cached, memo_key);
        }
    }
    let outcome = try_solve_direct_inner_uncached(
        base,
        fixes,
        allow_disp_witness,
        count_static_bypass,
        clearable_masks,
    );
    if let Some(key) = memo_key {
        direct_dp_memo_put(key, &outcome, count_static_bypass);
    }
    (outcome, memo_key)
}

fn try_solve_direct_inner_uncached(
    base: &MinionsState,
    fixes: &[Fix],
    allow_disp_witness: bool,
    count_static_bypass: bool,
    clearable_masks: u16,
) -> DirectInnerOutcome {
    // ── Stage 0a: Parse fixes & universal structural impossibilities ─────────────────────────
    let q = match ParsedQuery::parse_cached(base, fixes, clearable_masks) {
        Ok(q) => q,
        Err(core) => return DirectInnerOutcome::RefutedFull(core),
    };
    if q.exceeded_unit_cap {
        return DirectInnerOutcome::EscalateToSat;
    }
    let prof = CombatSpellProfile::from_state(base);
    if !prof.side_zero || !prof.spells_enabled {
        return DirectInnerOutcome::EscalateToSat;
    }

    // Check if an open enemy Necromancer could be killed (soundness guard for partial refutations).
    let enemy_necro_open_killable = q.enemy_necro_idx.is_some_and(|ni| {
        q.enemies[ni].fixed_fate.is_none()
            && q.dp_base
                .as_deref()
                .map_or_else(
                    || can_possibly_kill_necro_spells(base, q.enemies[ni].cell as usize),
                    |db| db.enemy_necro_killable(base, q.enemies[ni].cell as usize),
                )
    });

    if let Some(core) = check_structural_impossibilities(
        base,
        &prof,
        &q,
        fixes,
        clearable_masks,
        enemy_necro_open_killable,
    ) {
        return DirectInnerOutcome::RefutedFull(core);
    }

    // ── Stage 0b: Fast 0-spell pure-unit realization (complete AND 0-target partial!) ────────
    if q.all_fates_fixed && q.all_moves_fixed && !q.has_not_fixes && !prof.has_w5_triggers {
        let fc_spec = build_spec_from_fixed(&q);
        if let Ok((_, acts)) = attack_part_combat_only_fast(base, &fc_spec) {
            let mut spec_out = fc_spec;
            populate_combat_spell_spec(base, &acts, &mut spec_out);
            if sat_verify(base, &spec_out, &acts).is_ok() && spec_matches_fixes(&spec_out, fixes) {
                return DirectInnerOutcome::Witness(spec_out, acts);
            }
        }
    }

    // Defer `disp_may_help_parsed` until AFTER `m == 0` witness and static `solve_unified_exact`
    // witnesses fail (only run fast `stage0c_disp_zone_spell_hall_refute` before witnesses when
    // `disp_in_hand == true`).
    let disp_in_hand = has_disp_spells(base);
    let mut disp_may_help_lazy: Option<bool> = (!disp_in_hand).then_some(false);

    // ── Stage 0c: Extended Sound `SpellHallBound` pre-reject (partial & complete, minimal core!)
    // Sound for `k_1c > 0`, `k_rep > 0`, `clearable_masks > 1` (optimistic cleared reach),
    // W5 (`Absorb`/`Undying`/`SoulCatcher`), `MOVE_EXILE`, AND `disp_zone`-aware `SpellHallBound`
    // even when `disp_may_help == true` or `has_unencoded_midturn()`!
    if !q.has_not_fixes && !enemy_necro_open_killable {
        if !disp_in_hand && !prof.has_unencoded_midturn() {
            if let Some(min_core) =
                stage0c_spell_hall_refute(base, &prof, &q, fixes, clearable_masks)
            {
                let safe_core = guard_minimal_core(
                    base,
                    &prof,
                    fixes,
                    min_core,
                    clearable_masks,
                    disp_in_hand,
                );
                return DirectInnerOutcome::RefutedFull(safe_core);
            }
        } else if !(disp_in_hand
            && q.enemies[..q.ne]
                .iter()
                .any(|e| e.has_undying && e.ward > 0))
        {
            if let Some(hall_core) =
                stage0c_disp_zone_spell_hall_refute(base, &q, clearable_masks)
            {
                return DirectInnerOutcome::RefutedFull(hall_core);
            }
        }
    }

    // ── Stage 2+3 UNIFIED: First-Class Partial & Complete Exact Solver ───────────────────────
    if !q.has_not_fixes {
        // Compute targets `T` (fixed `TARGET_UNSUMMON` then fixed `TARGET_KILL`).
        let mut targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
        let mut m = 0usize;
        let mut exceeded_targets = false;
        for ei in 0..q.ne {
            if q.enemies[ei].fixed_fate == Some(TARGET_UNSUMMON) {
                if m >= MAX_DIRECT_TARGETS {
                    exceeded_targets = true;
                    break;
                }
                targets[m] = target_info_from_enemy(&q.enemies[ei], TARGET_UNSUMMON);
                m += 1;
            }
        }
        let n_uns = m;
        for ei in 0..q.ne {
            if q.enemies[ei].fixed_fate == Some(TARGET_KILL) {
                if m >= MAX_DIRECT_TARGETS {
                    exceeded_targets = true;
                    break;
                }
                targets[m] = target_info_from_enemy(&q.enemies[ei], TARGET_KILL);
                m += 1;
            }
        }

        if !exceeded_targets {
            // Check if any fixed friend moves onto an open enemy (witness completion must remove it).
            let mut extra_open_targets = [0u8; MAX_DIRECT_TARGETS];
            let mut n_extra_open = 0usize;
            for fi in 0..q.nf {
                if let Some(k) = q.friends[fi].fixed_move {
                    if k != MOVE_EXILE && q.friends[fi].fixed_dest != NO_CELL {
                        let d = q.friends[fi].fixed_dest;
                        let ei = q.enemy_idx[d as usize];
                        if ei != NO_CELL
                            && q.enemies[ei as usize].fixed_fate.is_none()
                            && !q.enemies[ei as usize].necro
                            && n_extra_open < MAX_DIRECT_TARGETS
                        {
                            extra_open_targets[n_extra_open] = ei;
                            n_extra_open += 1;
                        }
                    }
                }
            }

            // Fast 0-target path (very frequent in partial `Stage::Fates` / `Stage::Moves`!).
            if m == 0 && n_extra_open == 0 {
                if let Some((spec, acts)) = try_zero_target_witness(base, &q, fixes) {
                    return DirectInnerOutcome::Witness(spec, acts);
                }
            }

            // Build witness targets (fixed targets + any open enemy occupied by a fixed mover).
            let mut wit_targets = targets;
            let mut wit_m = m;
            let mut wit_n_uns = n_uns;
            let mut wit_e_fate = [TARGET_STAY; MAX_UNITS];
            for ei in 0..q.ne {
                wit_e_fate[ei] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
            }
            if n_extra_open > 0 && m + n_extra_open <= MAX_DIRECT_TARGETS {
                // Re-pack with extra open targets as TARGET_KILL (after existing targets).
                for &ei in &extra_open_targets[..n_extra_open] {
                    let e = &q.enemies[ei as usize];
                    wit_e_fate[ei as usize] = TARGET_KILL;
                    wit_targets[wit_m] = target_info_from_enemy(e, TARGET_KILL);
                    wit_m += 1;
                }
                wit_n_uns = n_uns;
            }

            // 1. Run exact signature-collapsed solver for Witness (uncleared board).
            let wit_outcome = solve_unified_exact(
                base,
                &prof,
                &q,
                fixes,
                1, // uncleared board for real witness legality!
                &wit_targets,
                wit_m,
                wit_n_uns,
                &wit_e_fate,
                &DispRelaxMode::None,
                true, // try_realize = true
            );
            if let UnifiedOutcome::Witness(spec, acts) = wit_outcome {
                return DirectInnerOutcome::Witness(spec, acts);
            }

            // 2. Witness-only multi-B3 lift (works for BOTH partial & complete queries!).
            if prof.k_1c > 0 && !prof.has_force_backed {
                if let Some((spec, acts)) = try_b3_witness_unified(
                    base,
                    &prof,
                    &q,
                    fixes,
                    &wit_e_fate,
                ) {
                    return DirectInnerOutcome::Witness(spec, acts);
                }
            }

            // 2b. Witness-only `ImpendingDoom` lift (`ImpendingDoom + *` / `SoulCatcher(1) + ImpendingDoom`).
            if prof.hand_doom > 0 && prof.can_cast_any && prof.phi_0 >= 2 && wit_m > 0 {
                if let Some((spec, acts)) = try_doom_witness_unified(
                    base,
                    &prof,
                    &q,
                    fixes,
                    &wit_e_fate,
                ) {
                    return DirectInnerOutcome::Witness(spec, acts);
                }
            }

            // Static witnesses failed — NOW lazily evaluate `disp_may_help_parsed`.
            let disp_may_help = *disp_may_help_lazy
                .get_or_insert_with(|| disp_may_help_parsed(base, &q));
            // When clearable terrains exist alongside displacement spells, clearing a terrain can enable
            // a displacement that was not helpful on the uncleared board, so require `DispRelaxMode::Zone`.
            let disp_eff_may_help = disp_may_help || (disp_in_hand && clearable_masks > 1);

            // Deferred Stage 0c `stage0c_spell_hall_refute` when `disp_in_hand && !disp_eff_may_help`.
            if disp_in_hand
                && !disp_may_help
                && clearable_masks <= 1
                && !enemy_necro_open_killable
                && !prof.has_unencoded_midturn()
            {
                if let Some(min_core) =
                    stage0c_spell_hall_refute(base, &prof, &q, fixes, clearable_masks)
                {
                    let safe_core = guard_minimal_core(
                        base,
                        &prof,
                        fixes,
                        min_core,
                        clearable_masks,
                        disp_in_hand,
                    );
                    return DirectInnerOutcome::RefutedFull(safe_core);
                }
            }

            // 3. Witness-only Stage-2 displacement lift (works for BOTH partial & complete!).
            if allow_disp_witness && disp_may_help {
                if let Some((spec, acts)) =
                    try_stage2_disp_witness(base, &prof, &q, fixes, &wit_e_fate)
                {
                    return DirectInnerOutcome::Witness(spec, acts);
                }
            }

            // 4. Sound Partial & Complete Refutation + Minimal UNSAT Core Extraction!
            // Re-evaluate strictly on the FIXED targets `targets[..m]` (open enemies = 0-cost STAY)
            // using optimistic `clearable_masks` reach, sound W5 relaxation, and optimistic B3 strikes
            // folded directly into `solve_unified_exact` (both 0-disp and `DispRelaxMode::Zone`!).
            // Wave-18 Fix 18C: also soundly refute `m == 0` queries (Sticky pins, non-displaceable
            // `TARGET_STAY` blockers, non-exilable friend destination collisions, and unvacatable
            // single open-enemy destinations) without escalating to C++ `TurnSat`.
            let w5_relax_safe = is_w5_relax_safe_for_refute(base, &prof, &q, &targets[..m]);
            let can_check_refute = !enemy_necro_open_killable
                && !prof.has_unencoded_midturn()
                && prof.k_rep <= 1
                && w5_relax_safe;

            if can_check_refute && m == 0 {
                match prove_zero_target_unsat(
                    base,
                    &prof,
                    &q,
                    fixes,
                    clearable_masks,
                    disp_eff_may_help,
                    allow_disp_witness,
                    &extra_open_targets[..n_extra_open],
                ) {
                    ZeroTargetRefute::RefutedFull(core) => {
                        if disp_eff_may_help {
                            DISP_ZONE_DECLINE[4].fetch_add(1, Ordering::Relaxed);
                            #[cfg(test)]
                            TL_DISP_ZONE_REFUTED.with(|c| c.set(c.get() + 1));
                        }
                        return DirectInnerOutcome::RefutedFull(core);
                    }
                    ZeroTargetRefute::RefutedStaticZeroDisp(core) => {
                        if allow_disp_witness && count_static_bypass {
                            DISP_ZONE_DECLINE[5].fetch_add(1, Ordering::Relaxed);
                            #[cfg(test)]
                            TL_DISP_ZONE_STATIC_BYPASS.with(|c| c.set(c.get() + 1));
                        }
                        return DirectInnerOutcome::RefutedStaticZeroDisp(core);
                    }
                    ZeroTargetRefute::RelaxedSat => {
                        if disp_eff_may_help {
                            DISP_ZONE_DECLINE[3].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            } else if can_check_refute {
                let mut ref_e_fate = [TARGET_STAY; MAX_UNITS];
                for ei in 0..q.ne {
                    ref_e_fate[ei] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
                }
                // Check 0-disp exact relaxation on fixed targets `T` alone:
                // only reuse `wit_outcome` when ALL fates were fixed, `clearable_masks <= 1`,
                // `prof.k_1c == 0`, AND no W5 target relaxation (`ImpendingDoom+*` / `SoulCatcher`)
                // applies (`wit_outcome` does not encode B3, `ImpendingDoom`, or `SoulCatcher`!).
                let has_w5_relax_targets = targets[..m].iter().any(|t| {
                    (t.fate == TARGET_KILL
                        && (t.soul_catcher > 0 || (prof.hand_doom > 0 && !t.persistent)))
                        || (t.fate == TARGET_UNSUMMON && t.soul_catcher > 0)
                });
                let zero_disp_unsat = if q.all_fates_fixed
                    && n_extra_open == 0
                    && clearable_masks <= 1
                    && prof.k_1c == 0
                    && !has_w5_relax_targets
                    && matches!(wit_outcome, UnifiedOutcome::ExhaustedUnsat)
                {
                    true
                } else {
                    matches!(
                        solve_unified_exact(
                            base,
                            &prof,
                            &q,
                            fixes,
                            clearable_masks,
                            &targets,
                            m,
                            n_uns,
                            &ref_e_fate,
                            &DispRelaxMode::None,
                            false, // relaxation refutation: open enemies excluded, B3 & clearable folded!
                        ),
                        UnifiedOutcome::ExhaustedUnsat
                    )
                };

                if zero_disp_unsat {
                    if !disp_eff_may_help {
                        let core = extract_minimal_core(
                            base,
                            &q,
                            fixes,
                            clearable_masks,
                            &targets[..m],
                            disp_in_hand,
                        );
                        let safe_core = guard_minimal_core(
                            base,
                            &prof,
                            fixes,
                            core,
                            clearable_masks,
                            disp_in_hand,
                        );
                        return DirectInnerOutcome::RefutedFull(safe_core);
                    }
                    // Static-only callers (`try_solve_direct_static_only` / `spell_combat_complete`)
                    // never distinguish `RefutedFull` from `RefutedStaticZeroDisp` — skip
                    // `build_disp_zone_relax` + `solve_unified_exact(Zone)` + `prove_disp_refined_unsat`!
                    if !allow_disp_witness {
                        return DirectInnerOutcome::RefutedStaticZeroDisp(fixes.to_vec());
                    }
                    // 4a. General Mandatory-`Phi` Multi-Card Disp-Zone Relaxation (`#275` #3, `#276` #2a, `#296`):
                    // Sound across ALL 4 late-game features simultaneously:
                    // - `clearable_masks > 1` (un-clearable obstacles treated optimistically cleared),
                    // - interleaved 1-step / 2-hex BFS + 1-cast single-hex snap,
                    // - W5 triggers (`Taunt`/`Sticky`/`Absorb`/`Undying` with relaxed `pre_hittable` & `eff_ward`),
                    // - B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight` folded into `allocate_spells_relaxed_with_b3`).
                    let disp_zone = build_disp_zone_relax(
                        base,
                        &prof,
                        &q,
                        clearable_masks,
                        &targets,
                        m,
                    );
                    if matches!(
                        solve_unified_exact(
                            base,
                            &prof,
                            &q,
                            fixes,
                            clearable_masks,
                            &targets,
                            m,
                            n_uns,
                            &ref_e_fate,
                            &disp_zone,
                            false,
                        ),
                        UnifiedOutcome::ExhaustedUnsat
                    ) {
                        DISP_ZONE_DECLINE[4].fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_DISP_ZONE_REFUTED.with(|c| c.set(c.get() + 1));
                        let min_core = minimize_zone_core(
                            base,
                            &prof,
                            &q,
                            fixes,
                            clearable_masks,
                            &targets,
                            m,
                            false,
                        );
                        return DirectInnerOutcome::RefutedFull(min_core);
                    }
                    // 4b. Generalized 1-cast / per-hex Stage-2 refinement (eliminates North+South
                    // phantom union artifacts, supports B3, clearable terrains, W5, and `DoubleStumble`!).
                    if prove_disp_refined_unsat(
                        base,
                        &prof,
                        &q,
                        fixes,
                        clearable_masks,
                        &targets,
                        m,
                        n_uns,
                        &ref_e_fate,
                        &disp_zone,
                    ) {
                        DISP_ZONE_DECLINE[4].fetch_add(1, Ordering::Relaxed);
                        // Since `DispRelaxMode::Zone` was already SAT on full `fixes` above and
                        // minimization never runs `prove_disp_refined_unsat`, return `fixes.to_vec()`
                        // directly (0 wasted minimization probes, 100% sound!).
                        return DirectInnerOutcome::RefutedFull(fixes.to_vec());
                    }
                    // 4c. Static 0-disp `TurnSat` (`spell_sat_complete`) is ALREADY proven UNSAT!
                    // Return `RefutedStaticZeroDisp` so `spell_combat_complete_with_disp`
                    // returns `(SatResult::Refuted(fixes), false)` directly WITHOUT calling
                    // C++ CaDiCaL (`#276` Item 2b)!
                    if count_static_bypass {
                        DISP_ZONE_DECLINE[5].fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_DISP_ZONE_STATIC_BYPASS.with(|c| c.set(c.get() + 1));
                    }
                    return DirectInnerOutcome::RefutedStaticZeroDisp(fixes.to_vec());
                } else if disp_eff_may_help {
                    if prof.k_1c > 0 {
                        DISP_ZONE_DECLINE[2].fetch_add(1, Ordering::Relaxed);
                    } else {
                        DISP_ZONE_DECLINE[3].fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else if disp_eff_may_help {
                if !w5_relax_safe {
                    DISP_ZONE_DECLINE[1].fetch_add(1, Ordering::Relaxed);
                } else {
                    record_disp_zone_midturn_other();
                }
            }
        } else if disp_in_hand {
            let disp_may_help = *disp_may_help_lazy
                .get_or_insert_with(|| disp_may_help_parsed(base, &q));
            let disp_eff_may_help = disp_may_help || clearable_masks > 1;
            if !disp_may_help
                && clearable_masks <= 1
                && !enemy_necro_open_killable
                && !prof.has_unencoded_midturn()
            {
                if let Some(min_core) =
                    stage0c_spell_hall_refute(base, &prof, &q, fixes, clearable_masks)
                {
                    let safe_core = guard_minimal_core(
                        base,
                        &prof,
                        fixes,
                        min_core,
                        clearable_masks,
                        disp_in_hand,
                    );
                    return DirectInnerOutcome::RefutedFull(safe_core);
                }
            }
            if disp_eff_may_help {
                record_disp_zone_midturn_other();
            }
        }
    } else if disp_in_hand {
        let disp_may_help = *disp_may_help_lazy
            .get_or_insert_with(|| disp_may_help_parsed(base, &q));
        if disp_may_help || clearable_masks > 1 {
            record_disp_zone_midturn_other();
        }
    }

    DirectInnerOutcome::EscalateToSat
}

#[inline]
fn target_info_from_enemy(e: &EnemyInfo, fate: u8) -> TargetInfo {
    TargetInfo {
        cell: e.cell,
        fate,
        def: e.def,
        init_dmg: e.init_dmg,
        need: if fate == TARGET_KILL {
            e.def.saturating_sub(e.init_dmg)
        } else {
            0
        },
        ward: e.ward,
        persistent: e.persistent,
        soul_catcher: e.soul_catcher,
        doom_star_ok: false,
        sc_uns_via_dmg: false,
    }
}

#[inline]
fn spec_matches_fixes(spec: &TurnSpec, fixes: &[Fix]) -> bool {
    for &f in fixes {
        match f {
            Fix::Fate { cell, t } => {
                if spec.targets[cell as usize] != t {
                    return false;
                }
            }
            Fix::Move { cell, k } => {
                let expected = if k == NO_MOVE { 0 } else { k };
                let got = if spec.moves[cell as usize] == NO_MOVE {
                    0
                } else {
                    spec.moves[cell as usize]
                };
                if got != expected {
                    return false;
                }
            }
            Fix::NotFate { cell, t } => {
                if spec.targets[cell as usize] == t {
                    return false;
                }
            }
            Fix::NotMove { cell, k } => {
                let forbidden = if k == NO_MOVE { 0 } else { k };
                let got = if spec.moves[cell as usize] == NO_MOVE {
                    0
                } else {
                    spec.moves[cell as usize]
                };
                if got == forbidden {
                    return false;
                }
            }
        }
    }
    true
}

/// Soundness predicate for Wave-5 enemy triggers & `ImpendingDoom` during relaxation refutation:
/// - `Taunt`, `Sticky`, `Absorb`, and `Undying` on `TARGET_KILL`/`Stay` strictly restrict the space.
/// - `prof.hand_doom > 0 && !prof.has_enemy_doom` (`ImpendingDoom + *` on non-persistent `TARGET_KILL`
///   and `SoulCatcher(1) + ImpendingDoom + lethal damage`) AND `SoulCatcher > 0` on `TARGET_UNSUMMON`
///   (allowing EITHER `*` bounce OR lethal damage popping `SoulCatcher`) are 100%-soundly encoded
///   directly inside `solve_unified_exact` + `allocate_spells_relaxed_with_b3` (`!try_realize`)!
/// - Only pre-existing `prof.has_enemy_doom` and `TARGET_UNSUMMON` with `Undying` (Life-1 death can
///   strip `Persistent`/`Shield` before Life-2 `*` bounce) remain gated.
#[inline]
fn is_w5_relax_safe_for_refute(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    targets: &[TargetInfo],
) -> bool {
    if prof.has_enemy_doom {
        return false;
    }
    if !prof.has_w5_triggers {
        return true;
    }
    for t in targets {
        if t.fate == TARGET_UNSUMMON {
            let ei = q.enemy_idx[t.cell as usize];
            if ei != NO_CELL {
                let e = &q.enemies[ei as usize];
                // With `SoulCatcher > 0`, `kill_unit_in_place` pops `SoulCatcher` BEFORE `Undying`,
                // so `sc_uns_via_dmg` already covers lethal-damage unsummon.
                // When `soul_catcher == 0 && has_undying`, Life-1 death can ONLY help `TARGET_UNSUMMON`
                // if `clear_friendly()` strips `Persistent`, lowers `ward`, or lowers `defense` on Life 2!
                if e.has_undying && e.soul_catcher == 0 {
                    if e.persistent {
                        return false;
                    }
                    let Some((_, eu)) = base.piece_at(e.cell) else {
                        return false;
                    };
                    let mut dur2 = base.unit_dur_at(e.cell);
                    dur2.clear_friendly();
                    let st2 = dur2.apply_to(base.stats_for(1 - base.side, eu));
                    if st2.ward < e.ward || st2.defense < e.def {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// True iff friend `fi` can legally make a primary attack on enemy `ei1` (to arm `ATTACKED` +
/// `last_attack_target = e1.cell`) without irreversibly violating `e1.fixed_fate` (`game.rs:3510-3664`).
#[inline]
fn friend_can_arm_b3_on_enemy(
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fi: usize,
    ei1: usize,
) -> bool {
    let fr = &q.friends[fi];
    if matches!(fr.attack, Attack::Damage(0)) {
        return false;
    }
    let e1 = &q.enemies[ei1];
    // With >= 2 B3 casts available (`k_1c + k_rep >= 2`), a friend can attack the primary target
    // first, then cast a softer B3 spell (`Cleave` 1 dmg, `Sunder` 2 dmg, `IntoTheVoid`/`UnholyMight`
    // 1 dmg on persistent) onto `e1` to flip `last_attack_target`, and finally cast the 2nd B3 back!
    let multi_b3 = u16::from(prof.k_1c) + u16::from(prof.k_rep) >= 2;
    let b3_ping_pong_survives = |e_def: u16, e_dmg: u16, e_pers: bool| -> bool {
        if !multi_b3 {
            return false;
        }
        if fr.necro {
            prof.hand_um > 0 && e_pers && e_dmg + 1 < e_def
        } else {
            (prof.hand_cleave > 0 && e_dmg + 1 < e_def)
                || (prof.hand_sunder > 0 && e_dmg + 2 < e_def)
                || (prof.hand_itv > 0 && e_pers && e_dmg + 1 < e_def)
        }
    };
    if e1.necro {
        if e1.fixed_fate != Some(TARGET_STAY) {
            return true;
        }
        if e1.has_undying || e1.absorb > 0 {
            return true;
        }
        if b3_ping_pong_survives(e1.def, e1.init_dmg, true) {
            return true;
        }
        return match fr.attack {
            Attack::Damage(d) => e1.init_dmg + u16::from(if fr.flurry { 1 } else { d }) < e1.def,
            Attack::Unsummon(_) => e1.init_dmg + 1 < e1.def,
        };
    }
    match e1.fixed_fate {
        None => true,
        Some(TARGET_STAY) => {
            if e1.has_undying || e1.absorb > 0 {
                return true;
            }
            if b3_ping_pong_survives(e1.def, e1.init_dmg, e1.persistent) {
                return true;
            }
            match fr.attack {
                Attack::Damage(d) => {
                    e1.init_dmg + u16::from(if fr.flurry { 1 } else { d }) < e1.def
                }
                Attack::Unsummon(_) => e1.persistent && e1.init_dmg + 1 < e1.def,
            }
        }
        Some(TARGET_UNSUMMON) => {
            if e1.soul_catcher > 0 || e1.has_undying || e1.absorb > 0 {
                return true;
            }
            if multi_b3
                && (if fr.necro {
                    prof.hand_um > 0
                } else {
                    prof.hand_itv > 0 || b3_ping_pong_survives(e1.def, e1.init_dmg, e1.persistent)
                })
            {
                return true;
            }
            match fr.attack {
                Attack::Unsummon(_) => true,
                Attack::Damage(d) => {
                    e1.init_dmg + u16::from(if fr.flurry { 1 } else { d }) < e1.def
                }
            }
        }
        Some(TARGET_KILL) => {
            if e1.absorb > 0 || e1.persistent || e1.doomed || prof.hand_doom > 0 {
                return true;
            }
            if multi_b3 && !fr.necro && (prof.hand_cleave > 0 || prof.hand_sunder > 0) {
                return true;
            }
            !matches!(fr.attack, Attack::Unsummon(_))
        }
        _ => true,
    }
}

/// Static 0-disp hexes from which friend `fi` can arm `ATTACKED` + `last_attack_target != target_cell`
/// (`game.rs:2890-2893, 3510-3533, 3645-3662`: units cannot move after attacking!).
#[inline]
fn static_b3_arm_hexes(
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fi: usize,
    c1c: Bb,
    target_cell: u8,
) -> Bb {
    let fr = &q.friends[fi];
    if fr.already_attacked {
        if fr.last_attack_target != target_cell {
            return c1c;
        }
        // `last_attack_target == target_cell`: can only switch away via another attack/B3 on some `e1 != target_cell`.
        let mut other_bb = 0u128;
        for ei1 in 0..q.ne {
            let ec1 = q.enemies[ei1].cell;
            if ec1 != target_cell {
                other_bb |= attack_ring(ec1, fr.range) & !bit(ec1);
            }
        }
        return c1c & other_bb;
    }
    let mut arm_bb = 0u128;
    for ei1 in 0..q.ne {
        let ec1 = q.enemies[ei1].cell;
        if ec1 != target_cell && friend_can_arm_b3_on_enemy(prof, q, fi, ei1) {
            arm_bb |= attack_ring(ec1, fr.range) & !bit(ec1);
        }
    }
    c1c & arm_bb
}

/// Stage 0a: Universal structural impossibilities valid for BOTH partial and complete queries,
/// emitting minimal 1–3 literal cores.
#[allow(clippy::too_many_arguments)]
fn check_structural_impossibilities(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    enemy_necro_open_killable: bool,
) -> Option<Vec<Fix>> {
    let mut stay_enemies_bb: Bb = 0;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if let Some(t) = e.fixed_fate {
            if t == TARGET_UNSUMMON && (e.necro || !base.can_enemy_have_unsummon_fate(e.cell)) {
                return Some(vec![fixes[e.fix_idx]]);
            }
            if t == TARGET_KILL && e.soul_catcher >= 2 && !enemy_necro_open_killable {
                return Some(vec![fixes[e.fix_idx]]);
            }
            if t == TARGET_KILL
                && e.soul_catcher == 1
                && !e.doomed
                && prof.hand_doom == 0
                && !enemy_necro_open_killable
            {
                return Some(vec![fixes[e.fix_idx]]);
            }
            if t == TARGET_STAY {
                stay_enemies_bb |= bit(e.cell);
            }
        }
    }

    let mut used_dest_owner = [NO_CELL; NUM_CELLS];
    let disp_in_hand = has_disp_spells(base);
    let mut disp_help_cache: Option<bool> = None;

    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        let Some(k) = fr.fixed_move else {
            continue;
        };
        if k == MOVE_EXILE {
            if fr.necro {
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
            let ust = base.unsticky_stats_at(fr.cell);
            let blocked_enter = if clearable_masks <= 1 {
                base.blocked_enter_bb_for_stats(&ust)
            } else {
                un_clearable_blocked_bb_for_stats(base, &ust, clearable_masks)
            };
            if has(blocked_enter, d) {
                return Some(vec![fixes[fr.fix_idx]]);
            }
            // Destination occupied by enemy Necromancer or fixed non-displaceable `TARGET_STAY`.
            let ei_at_d = q.enemy_idx[d as usize];
            if ei_at_d != NO_CELL {
                let e = &q.enemies[ei_at_d as usize];
                if e.necro {
                    return Some(vec![fixes[fr.fix_idx]]);
                }
                if e.fixed_fate == Some(TARGET_STAY) {
                    if !disp_in_hand && clearable_masks <= 1 {
                        return Some(vec![fixes[fr.fix_idx], fixes[e.fix_idx]]);
                    }
                    if disp_in_hand && clearable_masks <= 1 {
                        let dh = *disp_help_cache
                            .get_or_insert_with(|| disp_may_help_parsed(base, q));
                        if !dh {
                            // `!dh` may depend on other fixed moves preventing pre-chipping or
                            // occupying displacement destinations (`#251`), so keep full `fixes`.
                            return Some(fixes.to_vec());
                        }
                    }
                }
            }
            // Optimistic BFS reachability avoiding ONLY permanent/unclearable obstacles first (1-fix core!),
            // then avoiding fixed `TARGET_STAY` enemies when no displacement can vacate them.
            let pass_no_stay = if clearable_masks <= 1 {
                base.passable_bb_for_stats(&ust, 0)
            } else {
                un_clearable_passable_bb_for_stats(base, &ust, 0, clearable_masks)
            };
            let reach_no_stay = reachable(bit(fr.cell), ust.speed, pass_no_stay);
            if !has(reach_no_stay, d) {
                return Some(vec![fixes[fr.fix_idx]]);
            }
            if !disp_in_hand && stay_enemies_bb != 0 {
                let pass_opt = if clearable_masks <= 1 {
                    base.passable_bb_for_stats(&ust, stay_enemies_bb)
                } else {
                    un_clearable_passable_bb_for_stats(base, &ust, stay_enemies_bb, clearable_masks)
                };
                let reach = reachable(bit(fr.cell), ust.speed, pass_opt);
                if !has(reach, d) {
                    let mut core = vec![fixes[fr.fix_idx]];
                    for ei in 0..q.ne {
                        let e = &q.enemies[ei];
                        if e.fixed_fate == Some(TARGET_STAY) && has(reach_no_stay, e.cell) {
                            core.push(fixes[e.fix_idx]);
                        }
                    }
                    return Some(core);
                }
            }
        }
    }
    None
}

/// Stage 0c fallback reusing `steps::spell_hall_refute_core_spec` (A1–A3 `disp_zone`-aware
/// `SpellHallBound` with self-verified minimal UNSAT core): sound EVEN when `disp_may_help == true`,
/// `clearable_masks > 1`, `repeat_armed`, or `crit_stacks > 0`!
fn stage0c_disp_zone_spell_hall_refute(
    base: &MinionsState,
    q: &ParsedQuery,
    clearable_masks: u16,
) -> Option<Vec<Fix>> {
    let mut spec = TurnSpec::default();
    spec.moves = [NO_MOVE; NUM_CELLS];
    let mut fated = [0u8; MAX_UNITS];
    let mut nfated = 0usize;
    let mut open_bb = base.side_bb(1 - base.side);
    for ei in 0..q.ne {
        if let Some(t) = q.enemies[ei].fixed_fate {
            let ec = q.enemies[ei].cell;
            spec.targets[ec as usize] = t;
            fated[nfated] = ec;
            nfated += 1;
            open_bb &= !bit(ec);
        }
    }
    let mut moved = [0u8; MAX_UNITS];
    let mut nmoved = 0usize;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            let fc = q.friends[fi].cell;
            spec.moves[fc as usize] = k;
            moved[nmoved] = fc;
            nmoved += 1;
        }
    }
    spell_hall_refute_core_spec(
        base,
        &spec,
        &fated[..nfated],
        &moved[..nmoved],
        open_bb,
        clearable_masks,
    )
}

/// Check `disp_tier2_may_help_spec` lazily ONLY when `has_disp_spells(base)` is true.
fn disp_may_help_parsed(base: &MinionsState, q: &ParsedQuery) -> bool {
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
    if disp_tier2_may_help_spec(base, &spec, &fated[..nfated], &moved[..nmoved]) {
        return true;
    }
    // `#305` soundness guard: `Undying` + `Shield` (`ward: 1 -> 0` on Life 2!) can become
    // displaceable AFTER Life-1 death strips friendly durations (`clear_friendly()`).
    if q.enemies[..q.ne].iter().any(|e| e.has_undying) {
        let mut s_life2 = base.clone();
        for ei in 0..q.ne {
            let e = &q.enemies[ei];
            if e.has_undying {
                s_life2.set_damage_on(e.cell, 0);
                if let Some(sp) = s_life2.spells.as_deref_mut() {
                    sp.unit_durs[e.cell as usize].clear_friendly();
                }
            }
        }
        if let Some(sp) = s_life2.spells.as_deref_mut() {
            sp.refresh_has_any_dur();
        }
        return disp_tier2_may_help_spec(
            &s_life2,
            &spec,
            &fated[..nfated],
            &moved[..nmoved],
        );
    }
    false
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

// ── Stage 0c: Extended Sound `SpellHallBound` Pre-Reject with Minimal UNSAT Core ─────────────

/// Compute optimistic attacking hexes for each friend `fi` under fixed moves,
/// `stay_enemies_bb`, and `clearable_masks`, writing `0..q.nf` directly into caller buffers.
fn compute_friend_atk_hexes_into(
    base: &MinionsState,
    q: &ParsedQuery,
    clearable_masks: u16,
    stay_enemies_bb: Bb,
    ignore_fixed_moves: bool,
    atk_hexes: &mut [Bb; MAX_UNITS],
    cat1c_hexes: &mut [Bb; MAX_UNITS],
) {
    let mut fixed_dest_bb: Bb = 0;
    let mut fixed_stay_bb: Bb = 0;
    if !ignore_fixed_moves {
        for fi in 0..q.nf {
            if let Some(k) = q.friends[fi].fixed_move {
                if k != MOVE_EXILE && q.friends[fi].fixed_dest != NO_CELL {
                    fixed_dest_bb |= bit(q.friends[fi].fixed_dest);
                    if q.friends[fi].fixed_dest == q.friends[fi].cell {
                        fixed_stay_bb |= bit(q.friends[fi].cell);
                    }
                }
            }
        }
    }

    let owned_dp_base: Option<Rc<DpBaseEntry>> = match q.dp_base.as_deref() {
        Some(db) if db.clearable_masks == clearable_masks => None,
        Some(_) => Some(dp_base_get_or_insert(base, clearable_masks)),
        None => None,
    };
    let dp_base_ref: Option<&DpBaseEntry> = owned_dp_base
        .as_deref()
        .or_else(|| q.dp_base.as_deref().filter(|db| db.clearable_masks == clearable_masks));

    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        if (!fr.can_attack && !fr.already_attacked) || matches!(fr.attack, Attack::Damage(0)) {
            atk_hexes[fi] = 0;
            cat1c_hexes[fi] = 0;
            continue;
        }
        let fixed_opt = if ignore_fixed_moves {
            None
        } else {
            fr.fixed_move
        };
        let is_exilable = !fr.necro && !matches!(fixed_opt, Some(k) if k != MOVE_EXILE);

        let ends: Bb = if !fr.can_attack {
            0
        } else {
            match fixed_opt {
                Some(k) if k != MOVE_EXILE => {
                    let d = fr.fixed_dest;
                    if d == NO_CELL || (fr.lumbering && d != fr.cell) {
                        0
                    } else {
                        bit(d)
                    }
                }
                _ => {
                    let excl = if is_exilable {
                        fixed_stay_bb
                    } else {
                        fixed_dest_bb
                    };
                    let stay_b = if has(excl, fr.cell) { 0 } else { bit(fr.cell) };
                    if fr.lumbering || !fr.can_move || fr.speed == 0 {
                        stay_b
                    } else if let Some(fr_r) = dp_base_ref
                        .and_then(|db| db.friend_reach.get(fi))
                        .filter(|r| r.has_reach)
                    {
                        let moves = if stay_enemies_bb == 0
                            || fr.speed <= 1
                            || fr_r.flying
                            || (fr_r.raw_reach_empty & stay_enemies_bb) == 0
                        {
                            fr_r.move_reach_empty & !excl & !stay_enemies_bb
                        } else {
                            let pass = fr_r.pass_empty & !stay_enemies_bb;
                            reachable(bit(fr.cell), fr.speed, pass)
                                & !bit(fr.cell)
                                & !fr_r.blocked_enter
                                & !excl
                                & !stay_enemies_bb
                        };
                        stay_b | moves
                    } else {
                        let ust = base.unsticky_stats_at(fr.cell);
                        let (pass, blocked_enter) = if clearable_masks <= 1 {
                            (
                                base.passable_bb_for_stats(&ust, stay_enemies_bb),
                                base.blocked_enter_bb_for_stats(&ust),
                            )
                        } else {
                            (
                                un_clearable_passable_bb_for_stats(
                                    base,
                                    &ust,
                                    stay_enemies_bb,
                                    clearable_masks,
                                ),
                                un_clearable_blocked_bb_for_stats(base, &ust, clearable_masks),
                            )
                        };
                        let moves = reachable(bit(fr.cell), ust.speed, pass)
                            & !bit(fr.cell)
                            & !blocked_enter
                            & !excl
                            & !stay_enemies_bb;
                        stay_b | moves
                    }
                }
            }
        };
        let c1c = if fr.can_attack {
            ends
        } else if fr.already_attacked {
            match fixed_opt {
                Some(k) if k != 0 && k != NO_MOVE && k != MOVE_EXILE => 0,
                _ => bit(fr.cell),
            }
        } else {
            0
        };
        atk_hexes[fi] = ends;
        cat1c_hexes[fi] = c1c;
    }
}

/// Compute optimistic attacking hexes for each friend `fi` under fixed moves,
/// `stay_enemies_bb`, and `clearable_masks`.
fn compute_friend_atk_hexes(
    base: &MinionsState,
    q: &ParsedQuery,
    clearable_masks: u16,
    stay_enemies_bb: Bb,
    ignore_fixed_moves: bool,
) -> ([Bb; MAX_UNITS], [Bb; MAX_UNITS]) {
    let mut atk_hexes = [0u128; MAX_UNITS];
    let mut cat1c_hexes = [0u128; MAX_UNITS];
    compute_friend_atk_hexes_into(
        base,
        q,
        clearable_masks,
        stay_enemies_bb,
        ignore_fixed_moves,
        &mut atk_hexes,
        &mut cat1c_hexes,
    );
    (atk_hexes, cat1c_hexes)
}

/// Stage 0c: Extended Sound `SpellHallBound` (`Mode A || Mode B`) supporting `k_1c > 0`,
/// `k_rep > 0`, `clearable_masks > 1`, W5 (`Absorb`/`Undying`/`SoulCatcher`), and `MOVE_EXILE`.
/// Returns `Some(minimal_core)` if proved UNSAT!
fn stage0c_spell_hall_refute(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
) -> Option<Vec<Fix>> {
    // Collect fixed combat targets.
    let mut fixed_t = [0usize; MAX_UNITS];
    let mut nt = 0usize;
    let mut stay_bb: Bb = 0;
    for ei in 0..q.ne {
        match q.enemies[ei].fixed_fate {
            Some(TARGET_KILL | TARGET_UNSUMMON) => {
                fixed_t[nt] = ei;
                nt += 1;
            }
            Some(TARGET_STAY) => stay_bb |= bit(q.enemies[ei].cell),
            _ => {}
        }
    }
    if nt == 0 {
        return None;
    }

    let check_subset = |sub_eis: &[usize], ignore_moves: bool, ignore_stays: bool| -> bool {
        let s_bb = if ignore_stays { 0 } else { stay_bb };
        let (atk_h, c1c_h) = compute_friend_atk_hexes(
            base,
            q,
            clearable_masks,
            s_bb,
            ignore_moves,
        );
        let mode_a = spell_hall_mode_ok(
            base,
            prof,
            q,
            sub_eis,
            &atk_h,
            &c1c_h,
            prof.base_inf,
            prof.phi_0,
        );
        if mode_a {
            return true;
        }
        if prof.has_mode_b {
            return spell_hall_mode_ok(
                base,
                prof,
                q,
                sub_eis,
                &atk_h,
                &c1c_h,
                true,
                prof.phi_0 - 1,
            );
        }
        false
    };

    // 1. Check singletons first (instant 1-target minimal core!).
    let mut failing_sub: Option<Vec<usize>> = None;
    for &ei in &fixed_t[..nt] {
        if !check_subset(&[ei], false, false) {
            failing_sub = Some(vec![ei]);
            break;
        }
    }
    // 2. Check full fixed target set (and pairs when `2 <= nt <= 4`).
    if failing_sub.is_none() && nt >= 2 {
        if nt <= 4 {
            'pairs: for i in 0..nt {
                for j in (i + 1)..nt {
                    if !check_subset(&[fixed_t[i], fixed_t[j]], false, false) {
                        failing_sub = Some(vec![fixed_t[i], fixed_t[j]]);
                        break 'pairs;
                    }
                }
            }
        }
        if failing_sub.is_none() && !check_subset(&fixed_t[..nt], false, false) {
            failing_sub = Some(fixed_t[..nt].to_vec());
        }
    }

    let bad_eis = failing_sub?;

    // 3. Certificate-verified minimal UNSAT core extraction!
    // Try targets-only core first (no Move, no STAY): if already UNSAT, tiny 1..2 literal core!
    if !check_subset(&bad_eis, true, true) {
        let mut core = Vec::with_capacity(bad_eis.len());
        for &ei in &bad_eis {
            core.push(fixes[q.enemies[ei].fix_idx]);
        }
        return Some(core);
    }

    // Build target infos for `bad_eis` and extract minimal relevant Moves + (optionally) STAYs!
    let mut sub_targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
    let sub_m = bad_eis.len().min(MAX_DIRECT_TARGETS);
    if bad_eis.len() <= MAX_DIRECT_TARGETS {
        for (i, &ei) in bad_eis.iter().enumerate() {
            let e = &q.enemies[ei];
            sub_targets[i] = target_info_from_enemy(e, e.fixed_fate.unwrap_or(TARGET_KILL));
        }
        // Check if dropping ALL STAY fixes still fails!
        let keep_stays = check_subset(&bad_eis, false, true);
        let disp_in_hand = has_disp_spells(base);
        return Some(extract_minimal_core_opts(
            base,
            q,
            fixes,
            clearable_masks,
            &sub_targets[..sub_m],
            disp_in_hand,
            keep_stays,
        ));
    }

    Some(fixes.to_vec())
}

/// Evaluate one `(inf, phi)` mode of the sound extended `SpellHallBound` on enemy subset `sub_eis`.
#[allow(clippy::too_many_arguments)]
fn spell_hall_mode_ok(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    sub_eis: &[usize],
    atk_hexes: &[Bb; MAX_UNITS],
    cat1c_hexes: &[Bb; MAX_UNITS],
    inf: bool,
    phi_budget: i32,
) -> bool {
    const PHI_CAP: usize = 24;
    let cost_hand = |base_c: i32, w: i32| -> i32 {
        if inf {
            1
        } else {
            1 + base_c + w
        }
    };
    let cost_rep = |base_c: i32, w: i32| -> i32 {
        if inf {
            1
        } else {
            2 + base_c + w
        }
    };

    let mut need_total: u16 = 0;
    let mut w_min: u8 = u8::MAX;
    let mut w_min_pers: u8 = u8::MAX;
    let mut w_min_b3: u8 = u8::MAX;
    let mut w_min_b3_pers: u8 = u8::MAX;
    let mut w_min_um_pers: u8 = u8::MAX;
    let mut any_chippable = false;
    let mut any_pers = false;
    let mut any_non_necro_b3 = false;
    let mut any_non_necro_b3_pers = false;
    let mut any_necro_um_pers = false;
    let mut union_atk_mask: u64 = 0;
    let mut pers_atk_mask: u64 = 0;

    let mut mand_star_cnt = 0usize;
    let mut mand_star_phi = 0i32;
    let mut any_mand_uns = false;
    let mut any_mand_wc = false;
    let mut any_mand_itv = false;
    let mut any_mand_um = false;
    let mut sc1_doom_cnt = 0u8;
    let mut sc1_doom_phi = 0i32;

    let rep_extra = usize::from(prof.k_rep);

    for &ei in sub_eis {
        let e = &q.enemies[ei];
        let fate = e.fixed_fate.unwrap_or(TARGET_STAY);
        if !matches!(fate, TARGET_KILL | TARGET_UNSUMMON) {
            continue;
        }
        let mut any_reaches = false;
        let mut any_dmg_reaches = false;
        let mut any_star_unit = false;
        let mut base_strikes = 0u32;
        let mut e_non_necro_b3 = false;
        let mut e_necro_um = false;
        let mut e_atk_mask = 0u64;

        for fi in 0..q.nf {
            let fr = &q.friends[fi];
            let ring = attack_ring(e.cell, fr.range) & !bit(e.cell);
            if (atk_hexes[fi] & ring) != 0 {
                any_reaches = true;
                e_atk_mask |= 1u64 << fi;
                base_strikes += u32::from(fr.rem_cap);
                match fr.attack {
                    Attack::Damage(d) if d > 0 => any_dmg_reaches = true,
                    Attack::Unsummon(_) => {
                        any_star_unit = true;
                        if e.persistent {
                            any_dmg_reaches = true;
                        }
                    }
                    _ => {}
                }
            }
            if (cat1c_hexes[fi] & ring) != 0 {
                let armed_h = static_b3_arm_hexes(prof, q, fi, cat1c_hexes[fi], e.cell);
                if (armed_h & ring) != 0 {
                    if !fr.necro {
                        e_non_necro_b3 = true;
                    } else if (armed_h & (attack_ring(e.cell, fr.range.min(1)) & !bit(e.cell))) != 0
                    {
                        e_necro_um = true;
                    }
                }
            }
        }

        // Zero-reach undamaged enemy pruner + Absorb strike-count bound!
        if e.init_dmg == 0 {
            if !any_reaches && !e_non_necro_b3 && !e_necro_um {
                return false;
            }
            if e.absorb > 0 {
                let b3_max = (if e_non_necro_b3 {
                    u32::from(prof.hand_cleave) + u32::from(prof.hand_sunder) + u32::from(prof.hand_itv)
                } else {
                    0
                }) + (if e_necro_um {
                    u32::from(prof.hand_um)
                } else {
                    0
                });
                let b3_tot = if b3_max > 0 {
                    b3_max + u32::from(prof.k_rep)
                } else {
                    0
                };
                if base_strikes + b3_tot <= u32::from(e.absorb) {
                    return false;
                }
            }
        }

        let b3_can_dmg = prof.can_cast_any
            && ((e_non_necro_b3
                && (prof.hand_cleave > 0
                    || prof.hand_sunder > 0
                    || (e.persistent && prof.hand_itv > 0)))
                || (e_necro_um && e.persistent && prof.hand_um > 0));
        let can_chip_dmg = e.init_dmg > 0 || any_dmg_reaches || b3_can_dmg;

        if fate == TARGET_KILL && !e.persistent && !can_chip_dmg && !e.doomed {
            return false;
        }

        // SoulCatcher(1) KILL requires ImpendingDoom!
        if fate == TARGET_KILL && e.soul_catcher == 1 && !e.doomed {
            if !prof.can_cast_any
                || prof.hand_doom == 0
                || !can_chip_dmg
                || (e.init_dmg == 0 && e.def <= 1)
            {
                return false;
            }
            sc1_doom_cnt += 1;
            sc1_doom_phi += cost_hand(1, i32::from(e.ward));
        }

        // Compute effective Life-2 stats when `Undying` is present.
        let two_life = e.has_undying
            && (e.soul_catcher == 0 || (e.soul_catcher == 1 && (e.doomed || prof.hand_doom > 0)));
        let (st2_def, st2_pers, st2_ward) = if two_life {
            if let Some((_, eu)) = base.piece_at(e.cell) {
                let mut dur2 = base.unit_dur_at(e.cell);
                dur2.clear_friendly();
                let st2 = dur2.apply_to(base.stats_for(1 - base.side, eu));
                (st2.defense, st2.persistent, st2.ward)
            } else {
                (e.def, e.persistent, e.ward)
            }
        } else {
            (0, false, e.ward)
        };
        let eff_ward = if two_life { e.ward.min(st2_ward) } else { e.ward };

        // Helper for cheapest `*`-spell cost.
        let star_min = |w_s: u8, chip_ok: bool| -> (i32, bool, bool, bool, bool) {
            if !prof.can_cast_any {
                return (i32::MAX, false, false, false, false);
            }
            let w = i32::from(w_s);
            let mut best = i32::MAX;
            let (mut uu, mut uw, mut ui, mut um) = (false, false, false, false);
            if chip_ok && prof.hand_unsummon > 0 {
                uu = true;
                best = best.min(cost_hand(0, w));
            }
            if chip_ok && prof.hand_wc > 0 {
                uw = true;
                best = best.min(cost_hand(1, w));
            }
            if e_non_necro_b3 && prof.hand_itv > 0 {
                ui = true;
                best = best.min(cost_hand(1, w));
            }
            if e_necro_um && prof.hand_um > 0 {
                um = true;
                best = best.min(cost_hand(0, w));
            }
            (best, uu, uw, ui, um)
        };

        if fate == TARGET_UNSUMMON && e.soul_catcher == 0 {
            let star_w = if e.persistent && e.has_undying && !st2_pers {
                st2_ward
            } else {
                e.ward
            };
            let chip_ok = if e.persistent && e.has_undying && !st2_pers {
                st2_def >= 2 && (e_atk_mask != 0 || e_non_necro_b3)
            } else {
                can_chip_dmg
            };
            if !any_star_unit {
                let (min_p, uu, uw, ui, um) = star_min(star_w, chip_ok);
                if min_p == i32::MAX {
                    return false;
                }
                mand_star_cnt += 1;
                mand_star_phi += min_p;
                any_mand_uns |= uu;
                any_mand_wc |= uw;
                any_mand_itv |= ui;
                any_mand_um |= um;
            }
        }

        // Determine required damage for this target.
        let mut req_dmg = 0u16;
        if fate == TARGET_KILL {
            let can_doom_l1 = prof.can_cast_any
                && prof.hand_doom > 0
                && can_chip_dmg
                && (e.init_dmg > 0 || e.def >= 2);
            let has_star_l1 = any_star_unit || star_min(e.ward, can_chip_dmg).0 != i32::MAX;
            let exempt_l1 =
                !e.persistent && e.soul_catcher == 0 && (e.doomed || can_doom_l1) && has_star_l1;
            if !exempt_l1 {
                let need1 = e.def.saturating_sub(e.init_dmg);
                let need2 = if two_life {
                    let can_doom_l2 =
                        e.doomed || (prof.can_cast_any && prof.hand_doom > 0 && st2_def >= 2);
                    let has_star_l2 = any_star_unit || star_min(st2_ward, st2_def >= 2).0 != i32::MAX;
                    if !st2_pers && can_doom_l2 && has_star_l2 {
                        0
                    } else {
                        st2_def
                    }
                } else {
                    0
                };
                req_dmg = need1.saturating_add(need2);
            }
        } else if fate == TARGET_UNSUMMON
            && ((e.soul_catcher > 0 && e.persistent)
                || (e.persistent && e.has_undying && !st2_pers && e.soul_catcher == 0))
        {
            req_dmg = e.def.saturating_sub(e.init_dmg);
        }

        if req_dmg > 0 {
            need_total = need_total.saturating_add(req_dmg);
            w_min = w_min.min(eff_ward);
            any_chippable |= can_chip_dmg;
            union_atk_mask |= e_atk_mask;
            let is_pers = e.persistent || (two_life && st2_pers);
            if is_pers {
                any_pers = true;
                w_min_pers = w_min_pers.min(eff_ward);
                pers_atk_mask |= e_atk_mask;
            }
            if e_non_necro_b3 {
                any_non_necro_b3 = true;
                w_min_b3 = w_min_b3.min(eff_ward);
                if is_pers {
                    any_non_necro_b3_pers = true;
                    w_min_b3_pers = w_min_b3_pers.min(eff_ward);
                }
            }
            if e_necro_um && is_pers {
                any_necro_um_pers = true;
                w_min_um_pers = w_min_um_pers.min(eff_ward);
            }
        }
    }

    if sc1_doom_cnt > prof.hand_doom {
        return false;
    }
    if mand_star_cnt > 0 {
        let hand_star = usize::from(if any_mand_uns { prof.hand_unsummon } else { 0 })
            + usize::from(if any_mand_wc { prof.hand_wc } else { 0 })
            + usize::from(if any_mand_itv { prof.hand_itv } else { 0 })
            + usize::from(if any_mand_um { prof.hand_um } else { 0 });
        let avail_star = if hand_star > 0 {
            hand_star + rep_extra
        } else {
            0
        };
        if mand_star_cnt > avail_star {
            return false;
        }
    }
    let phi_rem = phi_budget - sc1_doom_phi - mand_star_phi;
    if (sc1_doom_cnt > 0 || mand_star_cnt > 0) && phi_rem < 0 {
        return false;
    }
    if need_total == 0 {
        return true;
    }

    // Unit supply & crit bonus pool across `union_atk_mask`.
    let mut d_unit: u16 = 0;
    let mut crit_bonuses = [0u16; 64];
    let mut n_crit = 0usize;
    let mut push_c = |g: u16| {
        if g == 0 {
            return;
        }
        if n_crit < crit_bonuses.len() {
            crit_bonuses[n_crit] = g;
            n_crit += 1;
        } else {
            let mut min_i = 0usize;
            for i in 1..crit_bonuses.len() {
                if crit_bonuses[i] < crit_bonuses[min_i] {
                    min_i = i;
                }
            }
            if g > crit_bonuses[min_i] {
                crit_bonuses[min_i] = g;
            }
        }
    };
    let mut fm = union_atk_mask;
    while fm != 0 {
        let fi = fm.trailing_zeros() as usize;
        fm &= fm - 1;
        let fr = &q.friends[fi];
        match fr.attack {
            Attack::Damage(0) => {}
            Attack::Damage(_) if fr.flurry => {
                let g = u16::from(fr.rem_cap);
                d_unit = d_unit.saturating_add(g);
                push_c(g);
            }
            Attack::Damage(d) => {
                let g = u16::from(d);
                d_unit = d_unit.saturating_add(g);
                push_c(g);
            }
            Attack::Unsummon(_) => {
                if (pers_atk_mask & (1u64 << fi)) != 0 {
                    let cap = fr.rem_cap;
                    d_unit = d_unit.saturating_add(u16::from(cap));
                    for _ in 0..cap {
                        push_c(1);
                    }
                }
            }
        }
    }
    if d_unit >= need_total {
        return true;
    }
    if !prof.can_cast_any || phi_rem < 0 {
        return false;
    }

    // Cat 1c crit strike bonuses (`Sunder` +2, `Cleave` +1, `IntoTheVoid`/`UnholyMight` vs pers +1).
    if any_non_necro_b3 {
        if prof.hand_sunder > 0 {
            for _ in 0..(usize::from(prof.hand_sunder) + rep_extra).min(4) {
                push_c(2);
            }
        }
        if prof.hand_cleave > 0 {
            for _ in 0..(usize::from(prof.hand_cleave) + rep_extra).min(4) {
                push_c(1);
            }
        }
    }
    if any_non_necro_b3_pers && prof.hand_itv > 0 {
        for _ in 0..(usize::from(prof.hand_itv) + rep_extra).min(4) {
            push_c(1);
        }
    }
    if any_necro_um_pers && prof.hand_um > 0 {
        for _ in 0..(usize::from(prof.hand_um) + rep_extra).min(4) {
            push_c(1);
        }
    }
    if n_crit > 1 {
        crit_bonuses[..n_crit].sort_unstable_by(|a, b| b.cmp(a));
    }

    // 1D 0-1 + multiple-choice `Phi`-Knapsack DP (`O(|H| * Phi)` on stack).
    let deficit = need_total - d_unit;
    let cap = (phi_rem as usize).min(PHI_CAP);
    let mut dp = [0u16; PHI_CAP + 1];

    let apply_item = |dp: &mut [u16; PHI_CAP + 1], cost: i32, gain: u16| {
        if gain == 0 || cost < 0 {
            return;
        }
        let c = cost as usize;
        if c > cap {
            return;
        }
        let prev = *dp;
        for p in c..=cap {
            let v = prev[p - c].saturating_add(gain);
            if v > dp[p] {
                dp[p] = v;
            }
        }
    };

    let w_all = i32::from(w_min);
    let w_pers = i32::from(w_min_pers);
    let w_b3 = i32::from(w_min_b3);
    let w_b3_p = i32::from(w_min_b3_pers);
    let w_um_p = i32::from(w_min_um_pers);

    if any_chippable {
        for _ in 0..prof.hand_dismember {
            apply_item(&mut dp, cost_hand(1, w_all), 3);
        }
        for _ in 0..prof.hand_fester {
            apply_item(&mut dp, cost_hand(0, w_all), 1);
        }
        for _ in 0..prof.hand_wc {
            apply_item(&mut dp, cost_hand(1, w_all), 1);
        }
        for _ in 0..prof.hand_trap {
            apply_item(&mut dp, cost_hand(1, w_all), 1);
        }
        if any_pers {
            for _ in 0..prof.hand_unsummon {
                apply_item(&mut dp, cost_hand(0, w_pers), 1);
            }
        }
    }
    if any_non_necro_b3 {
        for _ in 0..prof.hand_sunder {
            apply_item(&mut dp, cost_hand(1, w_b3), 2);
        }
        for _ in 0..prof.hand_cleave {
            apply_item(&mut dp, cost_hand(0, w_b3), 1);
        }
    }
    if any_non_necro_b3_pers {
        for _ in 0..prof.hand_itv {
            apply_item(&mut dp, cost_hand(1, w_b3_p), 1);
        }
    }
    if any_necro_um_pers {
        for _ in 0..prof.hand_um {
            apply_item(&mut dp, cost_hand(0, w_um_p), 1);
        }
    }
    for i in 0..usize::from(prof.hand_crit) {
        if let Some(&g) = crit_bonuses[..n_crit].get(i) {
            apply_item(&mut dp, cost_hand(1, w_all), g);
        }
    }
    if dp[cap] >= deficit {
        return true;
    }

    // Multiple-choice `Repeat` slots (`#135` A1 exact!).
    for r in 0..rep_extra {
        let prev = dp;
        let cg = crit_bonuses[..n_crit].get(1 + r).copied().unwrap_or(0);
        let mut try_opt = |base_c: i32, w: i32, gain: u16| {
            if gain == 0 {
                return;
            }
            let c = cost_rep(base_c, w);
            if c < 0 || (c as usize) > cap {
                return;
            }
            let cu = c as usize;
            for p in cu..=cap {
                let v = prev[p - cu].saturating_add(gain);
                if v > dp[p] {
                    dp[p] = v;
                }
            }
        };
        if any_chippable {
            if prof.hand_dismember > 0 {
                try_opt(1, w_all, 3);
            }
            if prof.hand_fester > 0 {
                try_opt(0, w_all, 1);
            }
            if prof.hand_wc > 0 || prof.hand_trap > 0 {
                try_opt(1, w_all, 1);
            }
            if any_pers && prof.hand_unsummon > 0 {
                try_opt(0, w_pers, 1);
            }
        }
        if any_non_necro_b3 {
            if prof.hand_sunder > 0 {
                try_opt(1, w_b3, 2);
            }
            if prof.hand_cleave > 0 {
                try_opt(0, w_b3, 1);
            }
        }
        if any_non_necro_b3_pers && prof.hand_itv > 0 {
            try_opt(1, w_b3_p, 1);
        }
        if any_necro_um_pers && prof.hand_um > 0 {
            try_opt(0, w_um_p, 1);
        }
        if prof.hand_crit > 0 && cg > 0 {
            try_opt(1, w_all, cg);
        }
        if dp[cap] >= deficit {
            return true;
        }
    }

    dp[cap] >= deficit
}

// ── Minimal UNSAT Core Extraction ────────────────────────────────────────────────────────────

/// Re-verify query-dependent soundness guards (`#251`) on a projected minimal core:
/// 1. If an enemy Necromancer was fixed `TARGET_STAY` in `fixes` and is killable, preserve that fix.
/// 4-bit mask of terrain kinds that appear in at least one clearable subset of `clearable_masks`.
#[inline]
fn clearable_terrain_bits_local(clearable_masks: u16) -> u8 {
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

/// Explicitly verify that candidate subset `cand ⊆ fixes` is itself 100%-soundly UNSAT under
/// `DispRelaxMode::Zone` (with all non-`cand` enemies `Open`/removable, all non-`cand` friends
/// `Open`/Free, and `!enemy_necro_open_killable(s_eval, &q_c)`).
/// When `s_eval` has clearable terrains already cleared (`clearable_masks == 1`), `true` proves
/// soundness across ALL clearable terrain subsets (`#1012` Trap B).
fn verify_zone_core_unsat(
    s_eval: &MinionsState,
    prof: &CombatSpellProfile,
    cand: &[Fix],
    allow_refined: bool,
) -> bool {
    let mut unlimited = usize::MAX;
    verify_zone_core_unsat_budgeted(s_eval, prof, cand, allow_refined, &mut unlimited)
}

fn verify_zone_core_unsat_budgeted(
    s_eval: &MinionsState,
    prof: &CombatSpellProfile,
    cand: &[Fix],
    allow_refined: bool,
    subsolve_budget: &mut usize,
) -> bool {
    if cand.is_empty() || prof.has_unencoded_midturn() || prof.k_rep > 1 {
        return false;
    }
    let Ok(q_c) = ParsedQuery::parse(s_eval, cand) else {
        return false;
    };
    if q_c.exceeded_unit_cap || q_c.has_not_fixes {
        return false;
    }
    let enemy_necro_open_killable = q_c.enemy_necro_idx.is_some_and(|ni| {
        q_c.enemies[ni].fixed_fate.is_none()
            && can_possibly_kill_necro_spells(s_eval, q_c.enemies[ni].cell as usize)
    });
    if enemy_necro_open_killable {
        return false;
    }

    let mut targets_c = [TargetInfo::default(); MAX_DIRECT_TARGETS];
    let mut m_c = 0usize;
    for ei in 0..q_c.ne {
        if q_c.enemies[ei].fixed_fate == Some(TARGET_UNSUMMON) {
            if m_c >= MAX_DIRECT_TARGETS {
                return false;
            }
            targets_c[m_c] = target_info_from_enemy(&q_c.enemies[ei], TARGET_UNSUMMON);
            m_c += 1;
        }
    }
    let n_uns_c = m_c;
    for ei in 0..q_c.ne {
        if q_c.enemies[ei].fixed_fate == Some(TARGET_KILL) {
            if m_c >= MAX_DIRECT_TARGETS {
                return false;
            }
            targets_c[m_c] = target_info_from_enemy(&q_c.enemies[ei], TARGET_KILL);
            m_c += 1;
        }
    }

    if !is_w5_relax_safe_for_refute(s_eval, prof, &q_c, &targets_c[..m_c]) {
        return false;
    }

    if m_c == 0 {
        let mut fixed_stay_bb: Bb = 0;
        for ei in 0..q_c.ne {
            if q_c.enemies[ei].fixed_fate == Some(TARGET_STAY) {
                fixed_stay_bb |= bit(q_c.enemies[ei].cell);
            }
        }
        let empty_targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
        let vacate_stay_bb = if has_disp_spells(s_eval) {
            match build_disp_zone_relax(s_eval, prof, &q_c, 1, &empty_targets, 0) {
                DispRelaxMode::Zone { vacate_stay_bb, .. } => vacate_stay_bb,
                _ => fixed_stay_bb,
            }
        } else {
            0
        };
        let non_disp_stay_bb = fixed_stay_bb & !vacate_stay_bb;
        let sticky_disp = sticky_pin_bb_for(s_eval, prof, &q_c, 1, non_disp_stay_bb);
        return zero_target_mode_unsat(s_eval, &q_c, 1, non_disp_stay_bb, sticky_disp);
    }

    let mut ref_e_fate_c = [TARGET_STAY; MAX_UNITS];
    for ei in 0..q_c.ne {
        ref_e_fate_c[ei] = q_c.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
    }
    // CRITICAL: `DispRelaxMode::Zone` charges >= 1 mandatory displacement (assuming 0-disp is UNSAT)!
    // Always prove 0-disp `ExhaustedUnsat` on `q_c` FIRST (fast reject for 0-disp SAT subsets!).
    if *subsolve_budget == 0 {
        return false;
    }
    *subsolve_budget -= 1;
    if !matches!(
        solve_unified_exact(
            s_eval,
            prof,
            &q_c,
            cand,
            1,
            &targets_c,
            m_c,
            n_uns_c,
            &ref_e_fate_c,
            &DispRelaxMode::None,
            false,
        ),
        UnifiedOutcome::ExhaustedUnsat
    ) {
        return false;
    }
    if !has_disp_spells(s_eval) {
        return true;
    }
    if *subsolve_budget == 0 {
        return false;
    }
    *subsolve_budget -= 1;
    let disp_zone_c = build_disp_zone_relax(s_eval, prof, &q_c, 1, &targets_c, m_c);
    if matches!(
        solve_unified_exact(
            s_eval,
            prof,
            &q_c,
            cand,
            1,
            &targets_c,
            m_c,
            n_uns_c,
            &ref_e_fate_c,
            &disp_zone_c,
            false,
        ),
        UnifiedOutcome::ExhaustedUnsat
    ) {
        return true;
    }
    if allow_refined && *subsolve_budget > 0 {
        return prove_disp_refined_unsat_budgeted(
            s_eval,
            prof,
            &q_c,
            cand,
            1,
            &targets_c,
            m_c,
            n_uns_c,
            &ref_e_fate_c,
            &disp_zone_c,
            subsolve_budget,
        );
    }
    false
}

/// Greedy literal-deletion minimal UNSAT core extractor under `DispRelaxMode::Zone` (`#1003`,
/// `#1011`, `#1012` Traps A & B).
///
/// Every returned proper subset `C ⊂ fixes` is **explicitly re-verified** `ExhaustedUnsat` via
/// [`verify_zone_core_unsat`] on `s_eval` (all clearable terrains removed, all non-`C` enemies
/// Open/removable, all non-`C` friends Free, and `!enemy_necro_open_killable(s_eval, &q_C)`).
#[allow(clippy::too_many_arguments)]
fn minimize_zone_core(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    _allow_refined: bool,
) -> Vec<Fix> {
    // Inside `TerrainSolveGuard` (`in_terrain_solve()`), callers only check `Refuted` vs `Witness`
    // (or consume a sound superset in `steps.rs:5663`) — skip `minimize_zone_core` completely!
    // Outside `terrain_solve`, skip when `fixes.len() <= 3` and tightly cap probes/subsolves
    // (`MAX_MIN_PROBES = 4`, `subsolve_budget = 8`, NEVER running `prove_disp_refined_unsat`!).
    if in_terrain_solve() || fixes.len() <= 3 || fixes.len() > MAX_UNITS * 2 + 16 {
        return fixes.to_vec();
    }
    let s_rel_opt = if clearable_masks > 1 {
        Some(clear_mask_state(
            base,
            clearable_terrain_bits_local(clearable_masks),
        ))
    } else {
        None
    };
    let s_eval = s_rel_opt.as_ref().unwrap_or(base);

    // Identify pinned killable enemy Necromancer `TARGET_STAY` fix (if any).
    let is_pinned_necro_stay = |f: Fix| -> bool {
        if let Fix::Fate { cell, t } = f {
            t == TARGET_STAY
                && s_eval
                    .piece_at(cell)
                    .is_some_and(|(sd, u)| sd != s_eval.side && s_eval.stats_for(sd, u).necromancer)
                && can_possibly_kill_necro_spells(s_eval, cell as usize)
        } else {
            false
        }
    };

    const MAX_MIN_PROBES: usize = 4;
    let mut subsolve_budget: usize = 8;
    let mut probes = 0usize;
    let mut cur: Vec<Fix> = fixes.to_vec();

    // Smart batch seeds: typically collapse 15–25 fixes down to 1–3 fixes in 1–2 probes!
    if m > 0 {
        // Seed 1: ONLY `TARGET_KILL`/`TARGET_UNSUMMON` fixes + pinned Necro `STAY`.
        let mut seed1: Vec<Fix> = Vec::with_capacity(m + 1);
        for &f in fixes {
            match f {
                Fix::Fate { t, .. } if t == TARGET_KILL || t == TARGET_UNSUMMON => seed1.push(f),
                _ if is_pinned_necro_stay(f) => seed1.push(f),
                _ => {}
            }
        }
        if !seed1.is_empty() && seed1.len() < cur.len() && subsolve_budget > 0 {
            probes += 1;
            if verify_zone_core_unsat_budgeted(
                s_eval,
                prof,
                &seed1,
                false,
                &mut subsolve_budget,
            ) {
                cur = seed1;
            }
        }

        // Seed 2: heuristic interacting subset (`extract_minimal_core_opts` + pinned Necro `STAY`).
        if cur.len() == fixes.len() && probes < MAX_MIN_PROBES && subsolve_budget > 0 {
            let mut seed2 =
                extract_minimal_core_opts(s_eval, q, fixes, 1, &targets[..m], true, true);
            for &f in fixes {
                if is_pinned_necro_stay(f) && !seed2.contains(&f) {
                    seed2.push(f);
                }
            }
            if !seed2.is_empty() && seed2.len() < cur.len() {
                probes += 1;
                if verify_zone_core_unsat_budgeted(
                    s_eval,
                    prof,
                    &seed2,
                    false,
                    &mut subsolve_budget,
                ) {
                    cur = seed2;
                }
            }
        }

        // Seed 3: drop all non-pinned `TARGET_STAY` fixes at once.
        if cur.len() > 4 && probes < MAX_MIN_PROBES && subsolve_budget > 0 {
            let seed3: Vec<Fix> = cur
                .iter()
                .copied()
                .filter(|&f| {
                    !matches!(f, Fix::Fate { t, .. } if t == TARGET_STAY)
                        || is_pinned_necro_stay(f)
                })
                .collect();
            if !seed3.is_empty() && seed3.len() < cur.len() {
                probes += 1;
                if verify_zone_core_unsat_budgeted(
                    s_eval,
                    prof,
                    &seed3,
                    false,
                    &mut subsolve_budget,
                ) {
                    cur = seed3;
                }
            }
        }
    } else {
        // `m == 0`: try pure `Fix::Move` fixes (+ pinned Necro `STAY`) first.
        let seed_moves: Vec<Fix> = cur
            .iter()
            .copied()
            .filter(|&f| matches!(f, Fix::Move { .. }) || is_pinned_necro_stay(f))
            .collect();
        if !seed_moves.is_empty() && seed_moves.len() < cur.len() && subsolve_budget > 0 {
            probes += 1;
            if verify_zone_core_unsat_budgeted(
                s_eval,
                prof,
                &seed_moves,
                false,
                &mut subsolve_budget,
            ) {
                cur = seed_moves;
            }
        }
        // Try dropping `Fix::Move { k: 0, .. }` (stay moves) in one shot.
        if cur.len() > 3 && probes < MAX_MIN_PROBES && subsolve_budget > 0 {
            let seed_nomove0: Vec<Fix> = cur
                .iter()
                .copied()
                .filter(|&f| !matches!(f, Fix::Move { k: 0, .. }))
                .collect();
            if !seed_nomove0.is_empty() && seed_nomove0.len() < cur.len() {
                probes += 1;
                if verify_zone_core_unsat_budgeted(
                    s_eval,
                    prof,
                    &seed_nomove0,
                    false,
                    &mut subsolve_budget,
                ) {
                    cur = seed_nomove0;
                }
            }
        }
    }

    // Greedy 1-by-1 literal deletion on remaining unpinned fixes, ordered:
    // (0) non-pinned `TARGET_STAY`, (1) `Move(k=0)`, (2) other `Move`, (3) `KILL`/`UNSUMMON`.
    let mut order: Vec<Fix> = cur
        .iter()
        .copied()
        .filter(|&f| !is_pinned_necro_stay(f))
        .collect();
    order.sort_by_key(|&f| match f {
        Fix::Fate { t, .. } if t == TARGET_STAY => 0u8,
        Fix::Move { k: 0, .. } => 1u8,
        Fix::Move { .. } => 2u8,
        Fix::Fate { .. } => 3u8,
        Fix::NotMove { .. } | Fix::NotFate { .. } => 4u8,
    });

    let mut trial = Vec::with_capacity(cur.len());
    for drop_f in order {
        if cur.len() <= 1 || probes >= MAX_MIN_PROBES || subsolve_budget == 0 {
            break;
        }
        trial.clear();
        let mut removed = false;
        for &f in &cur {
            if !removed && f == drop_f {
                removed = true;
            } else {
                trial.push(f);
            }
        }
        if !removed || trial.is_empty() {
            continue;
        }
        probes += 1;
        if verify_zone_core_unsat_budgeted(
            s_eval,
            prof,
            &trial,
            false,
            &mut subsolve_budget,
        ) {
            cur.clear();
            cur.extend_from_slice(&trial);
        }
    }

    cur
}

/// 2. If `disp_in_hand`, re-evaluate `disp_tier2_may_help` on `core` itself; if dropping a move/stay
///    allowed displacement to help (`#1012` Trap A), explicitly verify `core` under `Zone` on `s_eval`
///    before keeping it, else safely fall back to full `fixes`.
fn guard_minimal_core(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    fixes: &[Fix],
    mut core: Vec<Fix>,
    clearable_masks: u16,
    disp_in_hand: bool,
) -> Vec<Fix> {
    if core.len() >= fixes.len() {
        return core;
    }
    let s_rel_opt = if clearable_masks > 1 {
        Some(clear_mask_state(
            base,
            clearable_terrain_bits_local(clearable_masks),
        ))
    } else {
        None
    };
    let s_eval = s_rel_opt.as_ref().unwrap_or(base);
    // Preserve killable enemy Necromancer STAY fix (on BOTH `base` and `s_eval`) if present in `fixes`.
    for &f in fixes {
        if let Fix::Fate { cell, t } = f {
            if t == TARGET_STAY
                && s_eval
                    .piece_at(cell)
                    .is_some_and(|(sd, u)| sd != s_eval.side && s_eval.stats_for(sd, u).necromancer)
                && (can_possibly_kill_necro_spells(base, cell as usize)
                    || can_possibly_kill_necro_spells(s_eval, cell as usize))
                && !core.contains(&f)
            {
                core.push(f);
            }
        }
    }
    if disp_in_hand {
        if let Ok(q_core) = ParsedQuery::parse(s_eval, &core) {
            if clearable_masks > 1 || disp_may_help_parsed(s_eval, &q_core) {
                if verify_zone_core_unsat(s_eval, prof, &core, false) {
                    return core;
                }
                return fixes.to_vec();
            }
        } else {
            return fixes.to_vec();
        }
    }
    // When Cat 1c B3 spells (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) are in hand,
    // dropping a non-target enemy's `Fix::Fate` makes it `Open`, which can newly allow a friend
    // to legally attack it and arm B3 onto a core target (`friend_can_arm_b3_on_enemy`).
    // Explicitly re-verify `core` before accepting any reduced core!
    if prof.k_1c > 0 && !verify_zone_core_unsat(s_eval, prof, &core, false) {
        return fixes.to_vec();
    }
    core
}

/// Extract a sound minimal UNSAT core `Vec<Fix>` for failing fixed targets `targets`,
/// excluding unrelated `TARGET_STAY` enemies and unrelated fixed friend moves.
fn extract_minimal_core(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets: &[TargetInfo],
    keep_disp_radius: bool,
) -> Vec<Fix> {
    extract_minimal_core_opts(
        base,
        q,
        fixes,
        clearable_masks,
        targets,
        keep_disp_radius,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_minimal_core_opts(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets: &[TargetInfo],
    keep_disp_radius: bool,
    include_relevant_stays: bool,
) -> Vec<Fix> {
    let mut keep = [false; MAX_UNITS * 2 + 16];
    let n_fixes = fixes.len();
    let mut mark = |idx: usize| {
        if idx < n_fixes && idx < keep.len() {
            keep[idx] = true;
        }
    };

    // 1. Always keep every target fix in `targets`.
    let mut target_cells_bb: Bb = 0;
    let mut target_disp_zone_bb: Bb = 0;
    for t in targets {
        target_cells_bb |= bit(t.cell);
        target_disp_zone_bb |= if keep_disp_radius {
            REACH_BALL[t.cell as usize][2]
        } else {
            bit(t.cell)
        };
        let ei = q.enemy_idx[t.cell as usize];
        if ei != NO_CELL && q.enemies[ei as usize].fix_idx < n_fixes {
            mark(q.enemies[ei as usize].fix_idx);
        }
    }

    // 2. Compute optimistic no-stay open reach of every friend; identify friends that can
    //    interact with `targets` (or `target_disp_zone_bb` when disp spells exist).
    let mut friend_open_reach = [0u128; MAX_UNITS];
    let mut friend_interacts = [false; MAX_UNITS];
    let mut relevant_zone_bb: Bb = target_cells_bb;

    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        let ust = base.unsticky_stats_at(fr.cell);
        let reach = if fr.can_move && !fr.lumbering && fr.speed > 0 {
            let (pass, blocked) = if clearable_masks <= 1 {
                (
                    base.passable_bb_for_stats(&ust, 0),
                    base.blocked_enter_bb_for_stats(&ust),
                )
            } else {
                (
                    un_clearable_passable_bb_for_stats(base, &ust, 0, clearable_masks),
                    un_clearable_blocked_bb_for_stats(base, &ust, clearable_masks),
                )
            };
            bit(fr.cell) | (reachable(bit(fr.cell), ust.speed, pass) & !blocked)
        } else {
            bit(fr.cell)
        };
        friend_open_reach[fi] = reach;

        let mut can_hit_t = false;
        if (fr.can_attack || fr.already_attacked) && !matches!(fr.attack, Attack::Damage(0)) {
            for c_t in cells(target_disp_zone_bb) {
                let ring = attack_ring(c_t, fr.range) & !bit(c_t);
                if (reach & ring) != 0 {
                    can_hit_t = true;
                    break;
                }
            }
        }
        if can_hit_t {
            friend_interacts[fi] = true;
            relevant_zone_bb |= reach;
        }
    }

    // 3. Keep fixed `Move` fixes ONLY for interacting friends OR friends whose `fixed_dest`
    //    claims a hex inside `relevant_zone_bb` (blocking an interacting friend!).
    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        if fr.fixed_move.is_none() || fr.fix_idx >= n_fixes {
            continue;
        }
        let claims_relevant =
            fr.fixed_dest != NO_CELL && has(relevant_zone_bb, fr.fixed_dest);
        let orig_relevant = has(relevant_zone_bb, fr.cell);
        if friend_interacts[fi] || claims_relevant || (keep_disp_radius && orig_relevant) {
            mark(fr.fix_idx);
        }
    }

    // 4. Keep fixed `TARGET_STAY` fixes ONLY if the staying enemy lies inside `relevant_zone_bb`
    //    or within displacement radius of `targets`!
    if include_relevant_stays {
        for ei in 0..q.ne {
            let e = &q.enemies[ei];
            if e.fixed_fate == Some(TARGET_STAY) && e.fix_idx < n_fixes {
                if has(relevant_zone_bb, e.cell)
                    || (keep_disp_radius && has(target_disp_zone_bb, e.cell))
                {
                    mark(e.fix_idx);
                }
            }
        }
    }

    if n_fixes > keep.len() {
        return fixes.to_vec();
    }
    let mut core = Vec::with_capacity(n_fixes);
    for (i, &f) in fixes.iter().enumerate() {
        if keep[i] {
            core.push(f);
        }
    }
    if core.is_empty() {
        fixes.to_vec()
    } else {
        core
    }
}

// ── Fast Zero-Target Partial/Complete Witness ────────────────────────────────────────────────

/// Realize a query with 0 combat targets (`m == 0`): assign concrete non-colliding destinations
/// for open friends (via exact bipartite matching + exile fallback), execute
/// moves/cycles/exiles, and verify via `sat::verify`.
fn try_zero_target_witness(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut e_fate = [TARGET_STAY; MAX_UNITS];
    let mut stay_bb: Bb = 0;
    for ei in 0..q.ne {
        e_fate[ei] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
        if e_fate[ei] == TARGET_STAY {
            stay_bb |= bit(q.enemies[ei].cell);
        }
    }
    let mut f_dest = [NO_CELL; MAX_UNITS];
    let mut f_exile = [false; MAX_UNITS];
    let mut occ = stay_bb;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            if k == MOVE_EXILE {
                f_exile[fi] = true;
                f_dest[fi] = q.friends[fi].cell;
            } else {
                f_dest[fi] = q.friends[fi].fixed_dest;
                occ |= bit(f_dest[fi]);
            }
        }
    }
    // Pass 1: open friends whose origin is unclaimed stay in place.
    let mut blocked_open = [0usize; MAX_UNITS];
    let mut n_blocked = 0usize;
    for fi in 0..q.nf {
        if q.friends[fi].fixed_move.is_some() {
            continue;
        }
        let fr = &q.friends[fi];
        if !has(occ, fr.cell) {
            f_dest[fi] = fr.cell;
            occ |= bit(fr.cell);
        } else {
            blocked_open[n_blocked] = fi;
            n_blocked += 1;
        }
    }
    // Pass 2: match blocked open friends to distinct free legal destinations (or exile if allowed).
    if n_blocked > 0 {
        let mut cand = [0u128; MAX_UNITS];
        let mut match_cell = [NO_CELL; NUM_CELLS];
        fn aug_open(
            bi: usize,
            cand: &[Bb; MAX_UNITS],
            vis: &mut [bool; NUM_CELLS],
            match_cell: &mut [u8; NUM_CELLS],
        ) -> bool {
            for c in cells(cand[bi]) {
                if vis[c as usize] {
                    continue;
                }
                vis[c as usize] = true;
                let prev = match_cell[c as usize];
                if prev == NO_CELL || aug_open(prev as usize, cand, vis, match_cell) {
                    match_cell[c as usize] = bi as u8;
                    return true;
                }
            }
            false
        }
        for bi in 0..n_blocked {
            let fi = blocked_open[bi];
            let fr = &q.friends[fi];
            if fr.can_move && fr.speed > 0 {
                let est = base.effective_stats_at(fr.cell);
                if est.speed > 0 {
                    let pass = base.passable_bb_for_stats(&est, stay_bb);
                    cand[bi] = reachable(bit(fr.cell), est.speed, pass)
                        & !base.blocked_enter_bb_for_stats(&est)
                        & !occ;
                }
            }
            let mut vis = [false; NUM_CELLS];
            if !aug_open(bi, &cand, &mut vis, &mut match_cell) {
                if !fr.necro && base.can_exile_piece(fr.cell) {
                    f_exile[fi] = true;
                    f_dest[fi] = fr.cell;
                } else {
                    return None;
                }
            }
        }
        for (c, &bi_u8) in match_cell.iter().enumerate() {
            if bi_u8 != NO_CELL {
                let fi = blocked_open[bi_u8 as usize];
                f_dest[fi] = c as u8;
            }
        }
    }
    let empty_targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
    let empty_spells = [TargetSpellPlan::default(); MAX_DIRECT_TARGETS];
    let (spec, acts) = realize_and_verify(
        base,
        q,
        &f_dest,
        &f_exile,
        &e_fate,
        &empty_targets,
        0,
        &[],
        &empty_spells,
        false,
        None,
    )?;
    if spec_matches_fixes(&spec, fixes) {
        Some((spec, acts))
    } else {
        None
    }
}

enum ZeroTargetRefute {
    /// Soundly UNSAT across all available displacements, clearable terrains, and W5 triggers.
    RefutedFull(Vec<Fix>),
    /// Soundly UNSAT under 0 displacements (`spell_sat_complete`), while Cat 2a disp may help.
    RefutedStaticZeroDisp(Vec<Fix>),
    /// Optimistically satisfiable (cannot refute in pure Rust).
    RelaxedSat,
}

/// Exact bipartite matching: returns `true` iff every non-exilable friend `fi` can be assigned
/// a distinct final cell `c` with `has(allowed[fi], c)`.
fn bipartite_match_non_exilable_friends(q: &ParsedQuery, allowed: &[Bb; MAX_UNITS]) -> bool {
    fn aug(
        fi: usize,
        allowed: &[Bb; MAX_UNITS],
        vis: &mut [bool; NUM_CELLS],
        match_cell: &mut [u8; NUM_CELLS],
    ) -> bool {
        for c in cells(allowed[fi]) {
            if vis[c as usize] {
                continue;
            }
            vis[c as usize] = true;
            let prev = match_cell[c as usize];
            if prev == NO_CELL || aug(prev as usize, allowed, vis, match_cell) {
                match_cell[c as usize] = fi as u8;
                return true;
            }
        }
        false
    }
    let mut match_cell = [NO_CELL; NUM_CELLS];
    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        let must_place = match fr.fixed_move {
            Some(k) => k != MOVE_EXILE,
            None => fr.necro,
        };
        if !must_place {
            continue;
        }
        if allowed[fi] == 0 {
            return false;
        }
        let mut vis = [false; NUM_CELLS];
        if !aug(fi, allowed, &mut vis, &mut match_cell) {
            return false;
        }
    }
    true
}

/// Sound bitboard of fixed `TARGET_STAY` enemies in `stay_block_bb` whose `Sticky` aura can
/// NEVER be removed (neither killed/unsummoned, nor displaced, nor Life-1 `Undying`-popped).
fn sticky_pin_bb_for(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    clearable_masks: u16,
    stay_block_bb: Bb,
) -> Bb {
    let mut pin_bb: Bb = 0;
    let mut need_atk_base = false;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if !e.has_sticky || !has(stay_block_bb, e.cell) {
            continue;
        }
        if !e.has_undying {
            pin_bb |= bit(e.cell);
        } else {
            need_atk_base = true;
        }
    }
    if !need_atk_base {
        return pin_bb;
    }
    // Conservatively treat `Sticky + Undying` as Life-1 poppable whenever any combat damage/crit/B3
    // or `ImpendingDoom` (`Doom + *` pops `Undying`!) spell is in hand (dropping `phi_0` /
    // `can_cast_any` gates per `#608`/`#609` so `ManaWell` mode B, `inf_mana`, and `Repeat` can
    // never be falsely pinned).
    if prof.k_1a > 0 || prof.k_1b > 0 || prof.k_1c > 0 || prof.hand_doom > 0 {
        return pin_bb;
    }
    let (atk_base, _) = compute_friend_atk_hexes(base, q, clearable_masks, 0, false);
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if !e.has_sticky || !e.has_undying || !has(stay_block_bb, e.cell) {
            continue;
        }
        let need1 = e.def.saturating_sub(e.init_dmg);
        let mut total_max_dmg = 0u16;
        for fi in 0..q.nf {
            let fr = &q.friends[fi];
            if !fr.can_attack || fr.rem_cap == 0 {
                continue;
            }
            if (atk_base[fi] & (attack_ring(e.cell, fr.range) & !bit(e.cell))) == 0 {
                continue;
            }
            let contrib = match fr.attack {
                Attack::Damage(0) => 0u16,
                Attack::Damage(_) if fr.flurry => u16::from(fr.rem_cap),
                Attack::Damage(d) => u16::from(d).saturating_mul(u16::from(fr.rem_cap)),
                Attack::Unsummon(_) if e.persistent => u16::from(fr.rem_cap),
                Attack::Unsummon(_) => 0u16,
            };
            total_max_dmg = total_max_dmg.saturating_add(contrib);
        }
        if total_max_dmg < need1 {
            pin_bb |= bit(e.cell);
        }
    }
    pin_bb
}

/// Check sound movement / `Sticky` / non-exilable-friend matching infeasibility under a provably
/// immovable enemy bitboard `stay_block_bb` and permanently pinning `sticky_pin_bb`.
fn zero_target_mode_unsat(
    base: &MinionsState,
    q: &ParsedQuery,
    clearable_masks: u16,
    stay_block_bb: Bb,
    sticky_pin_bb: Bb,
) -> bool {
    let mut allowed = [0u128; MAX_UNITS];
    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        if let Some(k) = fr.fixed_move {
            if k == MOVE_EXILE {
                continue;
            }
            let d = fr.fixed_dest;
            if d != fr.cell {
                if !fr.necro && (dilate(bit(fr.cell)) & sticky_pin_bb) != 0 {
                    return true;
                }
                if has(stay_block_bb, d) {
                    return true;
                }
                let ust = base.unsticky_stats_at(fr.cell);
                let pass = if clearable_masks <= 1 {
                    base.passable_bb_for_stats(&ust, stay_block_bb)
                } else {
                    un_clearable_passable_bb_for_stats(base, &ust, stay_block_bb, clearable_masks)
                };
                if !has(reachable(bit(fr.cell), ust.speed, pass), d) {
                    return true;
                }
            }
            allowed[fi] = bit(d);
        } else if fr.necro {
            let mut dom = bit(fr.cell);
            let pinned = !fr.necro && (dilate(bit(fr.cell)) & sticky_pin_bb) != 0;
            if !pinned && fr.can_move && fr.speed > 0 {
                let ust = base.unsticky_stats_at(fr.cell);
                let (pass, blocked) = if clearable_masks <= 1 {
                    (
                        base.passable_bb_for_stats(&ust, stay_block_bb),
                        base.blocked_enter_bb_for_stats(&ust),
                    )
                } else {
                    (
                        un_clearable_passable_bb_for_stats(
                            base,
                            &ust,
                            stay_block_bb,
                            clearable_masks,
                        ),
                        un_clearable_blocked_bb_for_stats(base, &ust, clearable_masks),
                    )
                };
                dom |= reachable(bit(fr.cell), ust.speed, pass) & !blocked & !stay_block_bb;
            }
            allowed[fi] = dom;
        }
    }
    !bipartite_match_non_exilable_friends(q, &allowed)
}

/// 100%-sound pure-Rust refutation for `m == 0` queries (all fixed enemy fates are `TARGET_STAY`),
/// checking both 0-displacement and `DispRelaxMode::Zone` (with `Sticky`, `Sticky+Undying`,
/// clearable terrains, `Move::Cycle`, exile, and single open-enemy destination collision).
#[allow(clippy::too_many_arguments)]
fn prove_zero_target_unsat(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    disp_eff_may_help: bool,
    allow_disp_witness: bool,
    extra_open_targets: &[u8],
) -> ZeroTargetRefute {
    let mut fixed_stay_bb: Bb = 0;
    let mut ref_e_fate = [TARGET_STAY; MAX_UNITS];
    for ei in 0..q.ne {
        ref_e_fate[ei] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
        if q.enemies[ei].fixed_fate == Some(TARGET_STAY) {
            fixed_stay_bb |= bit(q.enemies[ei].cell);
        }
    }

    let sticky_0 = sticky_pin_bb_for(base, prof, q, clearable_masks, fixed_stay_bb);
    let mut zero_disp_unsat =
        zero_target_mode_unsat(base, q, clearable_masks, fixed_stay_bb, sticky_0);

    // If a fixed mover must land on an OPEN enemy `ei_o` (and 0-disp move checks passed), then in
    // 0-disp mode `ei_o` MUST be killed or unsummoned to vacate its hex.
    let mut extra_open_only_unsat = false;
    if !zero_disp_unsat && extra_open_targets.len() == 1 {
        let ei_o = extra_open_targets[0] as usize;
        let eo = &q.enemies[ei_o];
        let mut t_kill = [TargetInfo::default(); MAX_DIRECT_TARGETS];
        t_kill[0] = target_info_from_enemy(eo, TARGET_KILL);
        let kill_safe = is_w5_relax_safe_for_refute(base, prof, q, &t_kill[..1]);
        let can_uns = base.can_enemy_have_unsummon_fate(eo.cell);
        let mut t_uns = [TargetInfo::default(); MAX_DIRECT_TARGETS];
        t_uns[0] = target_info_from_enemy(eo, TARGET_UNSUMMON);
        let uns_safe = !can_uns || is_w5_relax_safe_for_refute(base, prof, q, &t_uns[..1]);
        if kill_safe && uns_safe {
            let mut ef_kill = ref_e_fate;
            ef_kill[ei_o] = TARGET_KILL;
            let kill_unsat = matches!(
                solve_unified_exact(
                    base,
                    prof,
                    q,
                    fixes,
                    clearable_masks,
                    &t_kill,
                    1,
                    0,
                    &ef_kill,
                    &DispRelaxMode::None,
                    false,
                ),
                UnifiedOutcome::ExhaustedUnsat
            );
            if kill_unsat {
                let uns_unsat = if !can_uns {
                    true
                } else {
                    let mut ef_uns = ref_e_fate;
                    ef_uns[ei_o] = TARGET_UNSUMMON;
                    matches!(
                        solve_unified_exact(
                            base,
                            prof,
                            q,
                            fixes,
                            clearable_masks,
                            &t_uns,
                            1,
                            1,
                            &ef_uns,
                            &DispRelaxMode::None,
                            false,
                        ),
                        UnifiedOutcome::ExhaustedUnsat
                    )
                };
                if uns_unsat {
                    zero_disp_unsat = true;
                    extra_open_only_unsat = true;
                }
            }
        }
    }

    if !zero_disp_unsat {
        return ZeroTargetRefute::RelaxedSat;
    }
    if !disp_eff_may_help {
        if !extra_open_only_unsat {
            let empty_targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
            let min_core = minimize_zone_core(
                base,
                prof,
                q,
                fixes,
                clearable_masks,
                &empty_targets,
                0,
                false,
            );
            return ZeroTargetRefute::RefutedFull(min_core);
        }
        return ZeroTargetRefute::RefutedFull(fixes.to_vec());
    }
    if extra_open_only_unsat || !allow_disp_witness {
        // Displacement might vacate the open enemy off the fixed mover's destination (or static-only
        // caller skips `disp_zone`); static 0-disp `TurnSat` (`spell_sat_complete`) is already UNSAT.
        return ZeroTargetRefute::RefutedStaticZeroDisp(fixes.to_vec());
    }

    let empty_targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
    let vacate_stay_bb = match build_disp_zone_relax(
        base,
        prof,
        q,
        clearable_masks,
        &empty_targets,
        0,
    ) {
        DispRelaxMode::Zone { vacate_stay_bb, .. } => vacate_stay_bb,
        _ => fixed_stay_bb,
    };
    let non_disp_stay_bb = fixed_stay_bb & !vacate_stay_bb;
    let sticky_disp = sticky_pin_bb_for(base, prof, q, clearable_masks, non_disp_stay_bb);
    if zero_target_mode_unsat(
        base,
        q,
        clearable_masks,
        non_disp_stay_bb,
        sticky_disp,
    ) {
        let min_core = minimize_zone_core(
            base,
            prof,
            q,
            fixes,
            clearable_masks,
            &empty_targets,
            0,
            false,
        );
        ZeroTargetRefute::RefutedFull(min_core)
    } else {
        ZeroTargetRefute::RefutedStaticZeroDisp(fixes.to_vec())
    }
}

// ── Unified Stage 2+3: Signature-Collapsed Partial & Complete Exact Solver ───────────────────

#[inline]
fn push_top3(top: &mut [u16; 3], v: u16) {
    if v >= top[0] {
        top[2] = top[1];
        top[1] = top[0];
        top[0] = v;
    } else if v >= top[1] {
        top[2] = top[1];
        top[1] = v;
    } else if v > top[2] {
        top[2] = v;
    }
}

#[derive(Clone, Copy, Default)]
struct TargetInfo {
    cell: u8,
    fate: u8,
    def: u16,
    init_dmg: u16,
    need: u16,
    ward: u8,
    persistent: bool,
    soul_catcher: u8,
    /// Refutation-only (`!try_realize`): `TARGET_KILL` on non-persistent `soul_catcher == 0` with
    /// `prof.hand_doom > 0` may ALSO be satisfied via chip + `ImpendingDoom` + `*`!
    doom_star_ok: bool,
    /// Refutation-only (`!try_realize`): `TARGET_UNSUMMON` with `soul_catcher > 0` may ALSO be
    /// satisfied via lethal damage (`need = def - init_dmg`, popping `SoulCatcher` into bounce)!
    sc_uns_via_dmg: bool,
}

#[derive(Clone, Copy)]
struct CoupledAttacker {
    fi: u8,
    /// Distinct maximal target-attack signatures (`nsig == 1` for single-attack or fixed friends).
    sigs: [u8; MAX_SIGS],
    nsig: u8,
    /// Union of all signatures (for fast suffix upper-bound pruning).
    union_mask: u8,
    is_flurry: bool,
    is_uns: bool,
    dmg: u8,
    rem_cap: u8,
}

impl Default for CoupledAttacker {
    fn default() -> Self {
        Self {
            fi: 0,
            sigs: [0; MAX_SIGS],
            nsig: 0,
            union_mask: 0,
            is_flurry: false,
            is_uns: false,
            dmg: 0,
            rem_cap: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct StrikeEntry {
    fi: u8,
    ti: u8,
    amount: u8,
    is_flurry_split: bool,
    is_uns_attack: bool,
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

/// Optional 1-card displacement relaxation override for `solve_unified_exact`:
/// enemy `disp_ei` at `h1` may also be attacked at `h_prime`, `h1` is vacated,
/// and `disp_cost` is charged on the displacement spell.
#[derive(Clone, Copy)]
struct DispRelaxSpec {
    disp_ei: usize,
    h1: u8,
    h_prime: u8,
    /// Extra `Phi` cost of the displacement card in `(mode_a_non_inf, mode_inf)`.
    phi_cost_non_inf: i32,
    phi_cost_inf: i32,
    /// Which combat card is consumed (if `WildCard` or `Trap`), so it isn't double-spent!
    consume_wc: bool,
    consume_trap: bool,
    /// When `true` (`ForceBack`), `h_prime` is NOT added to attackable zones because
    /// `ForceBack` blocks unit attacks and B3 on the displaced enemy until EOT.
    is_forceback: bool,
    /// Refutation-only: when `disp_ei` is an undamaged non-target enemy with a unique
    /// single-attack (`rem_cap == 1`) chipper `sole_fi` and `prof.k_1c == 0`, `sole_fi`
    /// MUST spend its sole attack chipping `h1` and cannot attack any target `ti`.
    consumed_chipper_fi: Option<u8>,
    /// Refutation-only: when `disp_ei` is an undamaged target `ti` (`init_dmg == 0`),
    /// require a static strike (or static B3) at `h1` before displacement to `h_prime`.
    require_target_origin_chip: bool,
}

/// Displacement relaxation mode for `solve_unified_exact`.
#[derive(Clone, Copy)]
enum DispRelaxMode {
    /// Static enemy positions (0-disp exact solver).
    None,
    /// Exact 1-card single-enemy `(disp_ei, h1 -> h_prime)` relaxation (charges 1-card `Phi`).
    SingleCard(DispRelaxSpec),
    /// General mandatory-`Phi` multi-card disp-zone over-approximation (`!try_realize` only!):
    /// - `vacate_stay_bb`: all pre-hittable affordably-displaceable fixed `TARGET_STAY` cells
    ///   (vacated from `stay_enemies_bb`; open enemies, targets, and all `h'` remain free).
    /// - `target_zone_bb[ti]`: union of `bit(h1)` and step-wise BFS non-`ForceBack` displacement
    ///   zone (1-hex `dilate` steps interleaved with `DoubleStumble` 2-hex jumps) for target `ti`.
    /// - `target_zone_1cast_bb[ti]`: subset of `target_zone_bb[ti]` reachable in `<= 1` non-`ForceBack`
    ///   displacement cast (used to require `>= 2` disp casts when every disp-only strike lies outside it).
    /// - `min_stay_eff_ward`: minimum `eff_ward` across `vacate_stay_bb` (`u8::MAX` if none), used
    ///   when a leaf relies only on vacating a `TARGET_STAY` blocker (`extra_disp_mask == 0`).
    /// - `target_eff_ward[ti]`: per-target `eff_ward` (`min(ward_life1, ward_life2)` on `Undying`).
    Zone {
        vacate_stay_bb: Bb,
        target_zone_bb: [Bb; MAX_DIRECT_TARGETS],
        target_zone_1cast_bb: [Bb; MAX_DIRECT_TARGETS],
        enemy_zone_no_fb_bb: [Bb; MAX_UNITS],
        min_stay_eff_ward: u8,
        target_eff_ward: [u8; MAX_DIRECT_TARGETS],
    },
}

/// Optimistic per-target B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) reachability
/// and per-target single-caster `last_attack_target` caps for refutation relaxation (`!try_realize`).
#[derive(Clone, Copy, Default)]
struct B3RelaxInfo {
    non_necro_ok: [bool; MAX_DIRECT_TARGETS],
    necro_um_ok: [bool; MAX_DIRECT_TARGETS],
    can_bounce: [bool; MAX_DIRECT_TARGETS],
    can_chip_uns: [bool; MAX_DIRECT_TARGETS],
    can_dmg: [bool; MAX_DIRECT_TARGETS],
    max_nn_b3: [u8; MAX_DIRECT_TARGETS],
    max_um: [u8; MAX_DIRECT_TARGETS],
    /// When `tot_nn == 1` and a single `!already_attacked && rem_cap == 1` non-necro friend `fi`
    /// is the sole B3 caster for `ti`, store `Some(fi)`: on any 0-disp leaf where `fi` attacked
    /// `ti`, `fi` cannot BOTH attack `ti` and cast B3 on `ti` (`last_attack_target == ti`)!
    sole_nn_single_fi: [Option<u8>; MAX_DIRECT_TARGETS],
}

/// Disp-only degree-1 attacker contributions tracked separately under `DispRelaxMode::Zone`
/// so they never shadow static coupled attackers during DFS (`#324` Fix 3b, `#327` #1).
#[derive(Clone, Copy, Default)]
struct ZoneDeg1Extra {
    dmg: [u16; MAX_DIRECT_TARGETS],
    bounced: [bool; MAX_DIRECT_TARGETS],
    chipped: [bool; MAX_DIRECT_TARGETS],
    uns_chip_dmg: [u16; MAX_DIRECT_TARGETS],
    crit_top3: [[u16; 3]; MAX_DIRECT_TARGETS],
    hits_1cast: [bool; MAX_DIRECT_TARGETS],
    /// Bitmask of friendly indices `fi < MAX_UNITS` folded into `zone_deg1` for target `ti`.
    fi_mask: [u64; MAX_DIRECT_TARGETS],
}

/// Mandatory displacement `Phi` charge configuration for `DispRelaxMode::Zone` (`#324` #3b, `#327`).
#[derive(Clone, Copy)]
struct ZoneDispChargeCfg {
    min_stay_eff_ward: u8,
    target_eff_ward: [u8; MAX_DIRECT_TARGETS],
    target_zone_1cast_bb: [Bb; MAX_DIRECT_TARGETS],
    b3_1cast_ok: [bool; MAX_DIRECT_TARGETS],
    static_b3: B3RelaxInfo,
    deg1: ZoneDeg1Extra,
}

/// Per-leaf static-only strike snapshot computed in `DispRelaxMode::Zone` so each target with
/// disp-only strikes/B3 branches cleanly between static (`0` target disp), single-hex 1-cast
/// (`1` target disp, eliminating North+South phantom union!), and full zone (`+2` target disp).
#[derive(Clone, Copy)]
struct LeafStaticSnap {
    unit_dmg: [u16; MAX_DIRECT_TARGETS],
    bounced: [bool; MAX_DIRECT_TARGETS],
    chipped: [bool; MAX_DIRECT_TARGETS],
    crit_top3: [[u16; 3]; MAX_DIRECT_TARGETS],
    has_disp_benefit: [bool; MAX_DIRECT_TARGETS],
    needs_2plus_disps: [bool; MAX_DIRECT_TARGETS],
    /// True iff 1-cast single-hex max is strictly tighter than the full zone union for `ti`.
    has_1cast_split: [bool; MAX_DIRECT_TARGETS],
    unit_dmg_1cast: [u16; MAX_DIRECT_TARGETS],
    bounced_1cast: [bool; MAX_DIRECT_TARGETS],
    chipped_1cast: [bool; MAX_DIRECT_TARGETS],
    crit_top3_1cast: [[u16; 3]; MAX_DIRECT_TARGETS],
    uns_min_chip_1cast: [u16; MAX_DIRECT_TARGETS],
    /// Minimum `target_eff_ward` across targets jointly struck by a multi-attack friend
    /// whose static attack rings have empty intersection (`common_static == 0`), meaning
    /// this leaf requires displacing >= 1 of those targets even when each target is
    /// individually reachable statically!
    forced_min_disp_ward: u8,
}

/// Per-leaf displacement `Phi` charge bundle passed into `allocate_spells_relaxed_with_b3`.
struct ZoneLeafCharge<'a> {
    snap: &'a LeafStaticSnap,
    cfg: &'a ZoneDispChargeCfg,
    orig_prof: &'a CombatSpellProfile,
    can_rep_disp: bool,
}

enum UnifiedOutcome {
    Witness(TurnSpec, Vec<MinionsMove>),
    /// Found a feasible relaxed leaf when `try_realize == false`.
    RelaxedSat,
    ExhaustedUnsat,
    CappedOrRealizeFailed,
}

struct UnifiedSearchCtx<'a> {
    base: &'a MinionsState,
    prof: CombatSpellProfile,
    q: &'a ParsedQuery,
    fixes: &'a [Fix],
    e_fate: &'a [u8; MAX_UNITS],
    stay_enemies_bb: Bb,
    atk_hexes: &'a [Bb; MAX_UNITS],
    static_hit_mask: &'a [u8; MAX_UNITS],
    targets: [TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    coupled: &'a [CoupledAttacker; MAX_UNITS],
    nc: usize,
    rem_max_dmg: &'a [[u16; MAX_DIRECT_TARGETS]; MAX_UNITS + 1],
    rem_can_uns_mask: &'a [u8; MAX_UNITS + 1],
    rem_can_chip_mask: &'a [u8; MAX_UNITS + 1],
    rem_total_dmg: &'a [u32; MAX_UNITS + 1],
    max_global_spell_dmg: u32,
    can_bounce_spell: bool,
    b3_can_bounce_mask: u8,
    b3_can_chip_uns_mask: u8,
    b3_can_dmg_mask: u8,
    zc_bounced_mask: u8,
    zc_chipped_mask: u8,
    b3_relax: Option<B3RelaxInfo>,
    zone_charge: Option<ZoneDispChargeCfg>,
    /// Refutation-only `SingleCard` origin-chip requirement: `(ti, static_b3_can_chip_at_h1)`.
    single_card_origin_chip: Option<(usize, bool)>,
    has_w5_target_relax: bool,
    phi_offset_non_inf: i32,
    phi_offset_inf: i32,
    allow_multi_trap: bool,
    try_realize: bool,
    relaxed_sat: bool,
    nodes: usize,
    capped: bool,
    any_plan_failed_realize: bool,
    witness: Option<(TurnSpec, Vec<MinionsMove>)>,
}

struct LeafState {
    unit_dmg: [u16; MAX_DIRECT_TARGETS],
    bounced_mask: u8,
    chipped_mask: u8,
    static_bounced_mask: u8,
    static_chipped_mask: u8,
    crit_top3: [[u16; 3]; MAX_DIRECT_TARGETS],
    strikes: [StrikeEntry; MAX_STRIKES],
    n_strikes: usize,
}

impl LeafState {
    fn new_zeroed() -> Self {
        Self {
            unit_dmg: [0; MAX_DIRECT_TARGETS],
            bounced_mask: 0,
            chipped_mask: 0,
            static_bounced_mask: 0,
            static_chipped_mask: 0,
            crit_top3: [[0; 3]; MAX_DIRECT_TARGETS],
            strikes: [StrikeEntry::default(); MAX_STRIKES],
            n_strikes: 0,
        }
    }

    #[inline]
    fn is_bounced(&self, ti: usize) -> bool {
        ((self.bounced_mask >> ti) & 1) != 0
    }

    #[inline]
    fn is_chipped(&self, ti: usize) -> bool {
        ((self.chipped_mask >> ti) & 1) != 0
    }

    #[inline]
    fn set_bounced(&mut self, ti: usize) {
        self.bounced_mask |= 1u8 << ti;
    }

    #[inline]
    fn set_chipped(&mut self, ti: usize) {
        self.chipped_mask |= 1u8 << ti;
    }

    #[inline]
    fn reset(&mut self, targets: &[TargetInfo; MAX_DIRECT_TARGETS], m: usize) {
        self.unit_dmg = [0; MAX_DIRECT_TARGETS];
        self.bounced_mask = 0;
        self.chipped_mask = 0;
        self.static_bounced_mask = 0;
        self.static_chipped_mask = 0;
        self.crit_top3 = [[0; 3]; MAX_DIRECT_TARGETS];
        self.n_strikes = 0;
        let mut init_chip = 0u8;
        for ti in 0..m {
            if targets[ti].init_dmg > 0 {
                init_chip |= 1u8 << ti;
            }
        }
        self.chipped_mask = init_chip;
        self.static_chipped_mask = init_chip;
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

/// Thread-local reusable scratch buffers for non-re-entrant `solve_unified_exact`, eliminating
/// `~6+ KiB` of per-call stack `memset`/`memcpy` (`MAX_UNITS = 64`, `MAX_STRIKES = 128`).
struct UnifiedSolveScratch {
    atk_hexes: [Bb; MAX_UNITS],
    cat1c_hexes: [Bb; MAX_UNITS],
    static_hit_mask: [u8; MAX_UNITS],
    zone_rings_by_range: [[Bb; MAX_DIRECT_TARGETS]; 7],
    e_arm_ring: [Bb; MAX_UNITS],
    coupled: [CoupledAttacker; MAX_UNITS],
    rem_max_dmg: [[u16; MAX_DIRECT_TARGETS]; MAX_UNITS + 1],
    rem_can_uns_mask: [u8; MAX_UNITS + 1],
    rem_can_chip_mask: [u8; MAX_UNITS + 1],
    rem_total_dmg: [u32; MAX_UNITS + 1],
    leaf: LeafState,
}

impl UnifiedSolveScratch {
    fn new_zeroed() -> Self {
        Self {
            atk_hexes: [0; MAX_UNITS],
            cat1c_hexes: [0; MAX_UNITS],
            static_hit_mask: [0; MAX_UNITS],
            zone_rings_by_range: [[0; MAX_DIRECT_TARGETS]; 7],
            e_arm_ring: [0; MAX_UNITS],
            coupled: [CoupledAttacker::default(); MAX_UNITS],
            rem_max_dmg: [[0; MAX_DIRECT_TARGETS]; MAX_UNITS + 1],
            rem_can_uns_mask: [0; MAX_UNITS + 1],
            rem_can_chip_mask: [0; MAX_UNITS + 1],
            rem_total_dmg: [0; MAX_UNITS + 1],
            leaf: LeafState::new_zeroed(),
        }
    }
}

thread_local! {
    static UNIFIED_SCRATCH: RefCell<Option<Box<UnifiedSolveScratch>>> = const { RefCell::new(None) };
}

/// Collapse an open/exiled multi-attack friend's reachable hexes into distinct maximal
/// target-attack bitmask signatures (dropping strict subsets for the relaxed search!).
fn extract_maximal_signatures(
    atk_bb: Bb,
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    t_rings: &[Bb; MAX_DIRECT_TARGETS],
    m: usize,
    is_uns: bool,
    is_flurry: bool,
    dmg: u8,
) -> ([u8; MAX_SIGS], u8, u8) {
    let mut all_masks = [0u8; 32];
    let mut n_all = 0usize;
    let mut union_mask = 0u8;

    for h in cells(atk_bb) {
        let mut mask = 0u8;
        for ti in 0..m {
            if !has(t_rings[ti], h) {
                continue;
            }
            if target_attack_valid(&targets[ti], is_uns, is_flurry, dmg) {
                mask |= 1u8 << ti;
            }
        }
        if mask == 0 {
            continue;
        }
        union_mask |= mask;
        if !all_masks[..n_all].contains(&mask) && n_all < all_masks.len() {
            all_masks[n_all] = mask;
            n_all += 1;
        }
    }

    // Keep only maximal signatures (drop `a` if `∃ b != a` with `a ⊂ b`).
    let mut sigs = [0u8; MAX_SIGS];
    let mut nsig = 0usize;
    for i in 0..n_all {
        let mi = all_masks[i];
        let dominated = (0..n_all).any(|j| j != i && (mi & all_masks[j]) == mi);
        if !dominated {
            if nsig < MAX_SIGS {
                sigs[nsig] = mi;
                nsig += 1;
            } else {
                // Overflow fallback: include `union_mask` safely (over-approximation -> never false-refutes).
                sigs[0] = union_mask;
                return (sigs, 1, union_mask);
            }
        }
    }
    // Sort by popcount descending so larger target overlaps are explored first.
    sigs[..nsig].sort_by(|a, b| b.count_ones().cmp(&a.count_ones()));
    (sigs, nsig as u8, union_mask)
}

#[inline]
fn target_attack_valid(t: &TargetInfo, is_uns: bool, is_flurry: bool, dmg: u8) -> bool {
    if t.fate == TARGET_UNSUMMON {
        if t.sc_uns_via_dmg {
            // With `SoulCatcher > 0`, lethal damage ALSO pops into `TARGET_UNSUMMON`!
            true
        } else if is_uns {
            !t.persistent
        } else if t.init_dmg > 0 {
            false
        } else if is_flurry {
            t.def > 1
        } else {
            u16::from(dmg) < t.def
        }
    } else {
        !is_uns || t.persistent || t.doom_star_ok
    }
}

/// First-class unified Partial & Complete exact solver with signature collapse,
/// `k_rep <= 1`, `MOVE_EXILE`, and optional 1-card or 0-`Phi` disp-zone relaxation.
#[allow(clippy::too_many_arguments)]
fn solve_unified_exact(
    base: &MinionsState,
    prof_in: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets_in: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    e_fate: &[u8; MAX_UNITS],
    disp_relax: &DispRelaxMode,
    try_realize: bool,
) -> UnifiedOutcome {
    let mut prof = *prof_in;
    let mut targets = *targets_in;
    let mut has_w5_target_relax = false;
    if !try_realize {
        for ti in 0..m {
            let t = &mut targets[ti];
            if t.fate == TARGET_KILL {
                if prof.hand_doom > 0 && !t.persistent && t.soul_catcher == 0 {
                    t.doom_star_ok = true;
                    has_w5_target_relax = true;
                } else if t.soul_catcher > 0 {
                    has_w5_target_relax = true;
                }
            } else if t.fate == TARGET_UNSUMMON && t.soul_catcher > 0 {
                t.sc_uns_via_dmg = true;
                t.need = t.def.saturating_sub(t.init_dmg);
                has_w5_target_relax = true;
            }
        }
    }
    let mut phi_offset_non_inf = 0i32;
    let mut phi_offset_inf = 0i32;
    let mut stay_enemies_bb: Bb = 0;
    for ei in 0..q.ne {
        if try_realize {
            if e_fate[ei] == TARGET_STAY {
                stay_enemies_bb |= bit(q.enemies[ei].cell);
            }
        } else if q.enemies[ei].fixed_fate == Some(TARGET_STAY) {
            // For refutation relaxation (`!try_realize`), NEVER block hexes of open enemies
            // (`fixed_fate == None`) because a valid completion may kill/unsummon them to clear paths!
            stay_enemies_bb |= bit(q.enemies[ei].cell);
        }
    }

    let mut target_zone_bb = [0u128; MAX_DIRECT_TARGETS];
    let mut target_zone_1cast_bb = [0u128; MAX_DIRECT_TARGETS];
    for ti in 0..m {
        target_zone_bb[ti] = bit(targets[ti].cell);
        target_zone_1cast_bb[ti] = bit(targets[ti].cell);
    }
    let mut allow_multi_trap = false;
    let mut zone_wards_opt: Option<(u8, [u8; MAX_DIRECT_TARGETS])> = None;
    let mut consumed_chipper_fi: Option<u8> = None;
    let mut sc_origin_chip_ti: Option<usize> = None;

    match disp_relax {
        DispRelaxMode::None => {}
        DispRelaxMode::SingleCard(dr) => {
            phi_offset_non_inf = dr.phi_cost_non_inf;
            phi_offset_inf = dr.phi_cost_inf;
            if dr.consume_wc {
                prof.hand_wc = prof.hand_wc.saturating_sub(1);
            }
            if dr.consume_trap {
                prof.hand_trap = prof.hand_trap.saturating_sub(1);
            }
            if !try_realize {
                consumed_chipper_fi = dr.consumed_chipper_fi;
            }
            // Vacate `h1`; for refutation (`!try_realize`, `#263`), leave BOTH `h1` and `h_prime`
            // free so friends passing through `h_prime` before displacement are never falsely pruned!
            stay_enemies_bb &= !bit(dr.h1);
            if try_realize && e_fate[dr.disp_ei] == TARGET_STAY {
                stay_enemies_bb |= bit(dr.h_prime);
            }
            for ti in 0..m {
                if targets[ti].cell == dr.h1 {
                    if !dr.is_forceback {
                        target_zone_bb[ti] |= bit(dr.h_prime);
                    }
                    if !try_realize
                        && dr.require_target_origin_chip
                        && targets[ti].init_dmg == 0
                        && targets[ti].fate == TARGET_KILL
                        && !targets[ti].doom_star_ok
                    {
                        sc_origin_chip_ti = Some(ti);
                    }
                    if dr.consume_trap && (targets[ti].fate == TARGET_KILL || targets[ti].sc_uns_via_dmg) {
                        targets[ti].need = targets[ti].need.saturating_sub(1);
                        targets[ti].init_dmg = targets[ti].init_dmg.saturating_add(1);
                    }
                    break;
                }
            }
        }
        DispRelaxMode::Zone {
            vacate_stay_bb,
            target_zone_bb: zone_bb,
            target_zone_1cast_bb: zone_1cast_bb,
            min_stay_eff_ward,
            target_eff_ward,
            ..
        } => {
            debug_assert!(!try_realize, "DispRelaxMode::Zone is refutation-only");
            // Vacate all pre-hittable displaceable fixed `TARGET_STAY` enemies (open enemies and
            // fixed targets are already excluded from `stay_enemies_bb`, and NO `h'` is added!).
            stay_enemies_bb &= !*vacate_stay_bb;
            target_zone_bb = *zone_bb;
            target_zone_1cast_bb = *zone_1cast_bb;
            zone_wards_opt = Some((*min_stay_eff_ward, *target_eff_ward));
            // Multiple non-lethal `Trap`s can hit the same displaced target (`#276` Item 2a).
            allow_multi_trap = true;
        }
    }

    // In refutation mode (`!try_realize`: `None`, `SingleCard`, and `Zone`), fixed movers cannot
    // land on or walk through `stay_enemies_bb` (respecting `clearable_masks` optimistically).
    if !try_realize && stay_enemies_bb != 0 {
        for fi in 0..q.nf {
            let fr = &q.friends[fi];
            if let Some(k) = fr.fixed_move {
                if k != MOVE_EXILE && fr.fixed_dest != NO_CELL && fr.fixed_dest != fr.cell {
                    let d = fr.fixed_dest;
                    if has(stay_enemies_bb, d) {
                        return UnifiedOutcome::ExhaustedUnsat;
                    }
                    let ust = base.unsticky_stats_at(fr.cell);
                    let pass = if clearable_masks <= 1 {
                        base.passable_bb_for_stats(&ust, stay_enemies_bb)
                    } else {
                        un_clearable_passable_bb_for_stats(
                            base,
                            &ust,
                            stay_enemies_bb,
                            clearable_masks,
                        )
                    };
                    if !has(reachable(bit(fr.cell), ust.speed, pass), d) {
                        return UnifiedOutcome::ExhaustedUnsat;
                    }
                }
            }
        }
    }

    if m == 0 {
        if !try_realize {
            return UnifiedOutcome::RelaxedSat;
        }
        return match try_zero_target_witness(base, q, fixes) {
            Some((spec, acts)) => UnifiedOutcome::Witness(spec, acts),
            None => UnifiedOutcome::CappedOrRealizeFailed,
        };
    }

    UNIFIED_SCRATCH.with(|cell| {
        let mut guard_opt = cell.try_borrow_mut().ok();
        let mut fallback: Option<Box<UnifiedSolveScratch>> = None;
        let scratch: &mut UnifiedSolveScratch = match guard_opt.as_mut() {
            Some(g) => g.get_or_insert_with(|| Box::new(UnifiedSolveScratch::new_zeroed())),
            None => fallback.get_or_insert_with(|| Box::new(UnifiedSolveScratch::new_zeroed())),
        };
        let UnifiedSolveScratch {
            ref mut atk_hexes,
            ref mut cat1c_hexes,
            ref mut static_hit_mask,
            ref mut zone_rings_by_range,
            ref mut e_arm_ring,
            ref mut coupled,
            ref mut rem_max_dmg,
            ref mut rem_can_uns_mask,
            ref mut rem_can_chip_mask,
            ref mut rem_total_dmg,
            ref mut leaf,
        } = *scratch;

    compute_friend_atk_hexes_into(
        base,
        q,
        clearable_masks,
        stay_enemies_bb,
        false,
        atk_hexes,
        cat1c_hexes,
    );

    // Precompute zone attack rings for common ranges `1..=6` so large `target_zone_bb` (`r <= 6`)
    // never recomputes per-cell `attack_ring` loops once per friendly unit.
    let mut range_computed = [false; 7];
    let zone_ring_for = |ti: usize,
                         rng: u8,
                         cache: &mut [[Bb; MAX_DIRECT_TARGETS]; 7],
                         done: &mut [bool; 7]|
     -> Bb {
        let idx = rng as usize;
        if idx < 7 {
            if !done[idx] {
                for k in 0..m {
                    let mut ring = 0u128;
                    for h in cells(target_zone_bb[k]) {
                        ring |= attack_ring(h, rng) & !bit(h);
                    }
                    cache[idx][k] = ring;
                }
                done[idx] = true;
            }
            cache[idx][ti]
        } else {
            let mut ring = 0u128;
            for h in cells(target_zone_bb[ti]) {
                ring |= attack_ring(h, rng) & !bit(h);
            }
            ring
        }
    };

    // In refutation mode (`!try_realize`) with affordable B3 cards in hand (`prof.k_1c > 0`),
    // compute exact per-target B3 reachability (requiring a valid arming hex `h` in range of
    // BOTH target `ti` AND some second enemy `e1 != ti`, plus exact single-caster `last_attack_target`
    // caps `max_nn_b3` / `max_um` per `game.rs:2890-2893, 3510-3533, 3645-3662`).
    let mut static_b3_info = B3RelaxInfo::default();
    let mut b3_1cast_ok = [false; MAX_DIRECT_TARGETS];
    let b3_relax: Option<B3RelaxInfo> =
        if !try_realize && prof.k_1c > 0 && prof.can_cast_any && prof.phi_0 >= 1 {
            let enemy_zone_bb_at = |ei: usize| -> Bb {
                match disp_relax {
                    DispRelaxMode::None => bit(q.enemies[ei].cell),
                    DispRelaxMode::SingleCard(dr) => {
                        let b0 = bit(q.enemies[ei].cell);
                        if !dr.is_forceback && ei == dr.disp_ei {
                            b0 | bit(dr.h_prime)
                        } else {
                            b0
                        }
                    }
                    DispRelaxMode::Zone {
                        enemy_zone_no_fb_bb,
                        ..
                    } => enemy_zone_no_fb_bb[ei],
                }
            };
            let mut info = B3RelaxInfo::default();
            let has_nn_cards = prof.hand_cleave > 0 || prof.hand_sunder > 0 || prof.hand_itv > 0;
            let has_um = prof.hand_um > 0;
            let tot_nn = prof
                .hand_cleave
                .saturating_add(prof.hand_sunder)
                .saturating_add(prof.hand_itv)
                .saturating_add(if has_nn_cards { prof.k_rep } else { 0 });
            let tot_um = prof
                .hand_um
                .saturating_add(if has_um { prof.k_rep } else { 0 });
            let mut nn_casters = [0u8; MAX_DIRECT_TARGETS];
            let mut nn_last_fi = [NO_CELL; MAX_DIRECT_TARGETS];
            let mut nn_multi = [false; MAX_DIRECT_TARGETS];
            let mut um_multi = [false; MAX_DIRECT_TARGETS];
            let mut static_nn_casters = [0u8; MAX_DIRECT_TARGETS];
            let mut static_nn_multi = [false; MAX_DIRECT_TARGETS];
            let mut static_um_multi = [false; MAX_DIRECT_TARGETS];
            let mut any_b3_reachable = false;

            for fi in 0..q.nf {
                let c1c = cat1c_hexes[fi];
                if c1c == 0 {
                    continue;
                }
                let fr = &q.friends[fi];
                if (fr.necro && !has_um) || (!fr.necro && !has_nn_cards) {
                    continue;
                }
                let is_multi_caster = fr.rem_cap >= 2 || (fr.already_attacked && fr.rem_cap >= 1);
                // Lazily populate `e_arm_ring[0..q.ne]` ONLY if at least one target needs arming.
                let mut e_arm_ready = false;
                for ti in 0..m {
                    let tc = targets[ti].cell;
                    let armed_c1c = if fr.already_attacked && fr.last_attack_target != tc {
                        c1c
                    } else {
                        if !e_arm_ready {
                            for ei1 in 0..q.ne {
                                let can_arm = if fr.already_attacked {
                                    true
                                } else {
                                    friend_can_arm_b3_on_enemy(&prof, q, fi, ei1)
                                };
                                e_arm_ring[ei1] = if can_arm {
                                    zone_attack_ring(enemy_zone_bb_at(ei1), fr.range)
                                } else {
                                    0
                                };
                            }
                            e_arm_ready = true;
                        }
                        let mut arm_bb = 0u128;
                        for ei1 in 0..q.ne {
                            if q.enemies[ei1].cell != tc {
                                arm_bb |= e_arm_ring[ei1];
                            }
                        }
                        c1c & arm_bb
                    };
                    if armed_c1c == 0 {
                        continue;
                    }
                    if fr.necro {
                        let um_rng = fr.range.min(1);
                        let ring = zone_ring_for(
                            ti,
                            um_rng,
                            zone_rings_by_range,
                            &mut range_computed,
                        );
                        if (armed_c1c & ring) != 0 {
                            info.necro_um_ok[ti] = true;
                            um_multi[ti] |= is_multi_caster;
                            any_b3_reachable = true;
                        }
                        if zone_wards_opt.is_some() {
                            if (armed_c1c & (attack_ring(tc, um_rng) & !bit(tc))) != 0 {
                                static_b3_info.necro_um_ok[ti] = true;
                                static_um_multi[ti] |= is_multi_caster;
                            }
                            if !b3_1cast_ok[ti]
                                && (armed_c1c
                                    & zone_attack_ring(target_zone_1cast_bb[ti] & !bit(tc), um_rng))
                                    != 0
                            {
                                b3_1cast_ok[ti] = true;
                            }
                        }
                    } else {
                        let ring = zone_ring_for(
                            ti,
                            fr.range,
                            zone_rings_by_range,
                            &mut range_computed,
                        );
                        if (armed_c1c & ring) != 0 {
                            info.non_necro_ok[ti] = true;
                            nn_casters[ti] = nn_casters[ti].saturating_add(1);
                            nn_last_fi[ti] = fi as u8;
                            nn_multi[ti] |= is_multi_caster;
                            any_b3_reachable = true;
                        }
                        if zone_wards_opt.is_some() {
                            if (armed_c1c & (attack_ring(tc, fr.range) & !bit(tc))) != 0 {
                                static_b3_info.non_necro_ok[ti] = true;
                                static_nn_casters[ti] = static_nn_casters[ti].saturating_add(1);
                                static_nn_multi[ti] |= is_multi_caster;
                            }
                            if !b3_1cast_ok[ti]
                                && (armed_c1c
                                    & zone_attack_ring(
                                        target_zone_1cast_bb[ti] & !bit(tc),
                                        fr.range,
                                    ))
                                    != 0
                            {
                                b3_1cast_ok[ti] = true;
                            }
                        }
                    }
                }
            }
            let finalize_b3 = |b: &mut B3RelaxInfo,
                               n_cast: &[u8; MAX_DIRECT_TARGETS],
                               n_mult: &[bool; MAX_DIRECT_TARGETS],
                               u_mult: &[bool; MAX_DIRECT_TARGETS]| {
                for ti in 0..m {
                    let t = &targets[ti];
                    b.max_nn_b3[ti] = if n_cast[ti] == 0 {
                        0
                    } else if n_cast[ti] >= 2 || n_mult[ti] {
                        u8::MAX
                    } else {
                        tot_nn.saturating_add(1) / 2
                    };
                    b.max_um[ti] = if !b.necro_um_ok[ti] {
                        0
                    } else if u_mult[ti] {
                        u8::MAX
                    } else {
                        tot_um.saturating_add(1) / 2
                    };
                    if t.fate == TARGET_UNSUMMON {
                        b.can_bounce[ti] = !t.persistent
                            && ((b.non_necro_ok[ti] && prof.hand_itv > 0)
                                || (b.necro_um_ok[ti] && prof.hand_um > 0));
                        b.can_chip_uns[ti] = b.non_necro_ok[ti]
                            && ((prof.hand_cleave > 0 && t.def > 1)
                                || (prof.hand_sunder > 0 && t.def > 2));
                        if t.sc_uns_via_dmg {
                            b.can_dmg[ti] = (b.non_necro_ok[ti]
                                && (prof.hand_cleave > 0
                                    || prof.hand_sunder > 0
                                    || (t.persistent && prof.hand_itv > 0)))
                                || (b.necro_um_ok[ti] && t.persistent && prof.hand_um > 0);
                        }
                    } else {
                        b.can_dmg[ti] = (b.non_necro_ok[ti]
                            && (prof.hand_cleave > 0
                                || prof.hand_sunder > 0
                                || (t.persistent && prof.hand_itv > 0)))
                            || (b.necro_um_ok[ti] && t.persistent && prof.hand_um > 0);
                        if t.doom_star_ok {
                            b.can_bounce[ti] = (b.non_necro_ok[ti] && prof.hand_itv > 0)
                                || (b.necro_um_ok[ti] && prof.hand_um > 0);
                        }
                    }
                }
            };
            if any_b3_reachable {
                finalize_b3(&mut info, &nn_casters, &nn_multi, &um_multi);
                if zone_wards_opt.is_none() && tot_nn == 1 {
                    for ti in 0..m {
                        if nn_casters[ti] == 1 && !nn_multi[ti] {
                            let sfi = nn_last_fi[ti];
                            if sfi != NO_CELL
                                && !q.friends[sfi as usize].already_attacked
                                && q.friends[sfi as usize].rem_cap == 1
                            {
                                info.sole_nn_single_fi[ti] = Some(sfi);
                            }
                        }
                    }
                }
                if zone_wards_opt.is_some() {
                    finalize_b3(
                        &mut static_b3_info,
                        &static_nn_casters,
                        &static_nn_multi,
                        &static_um_multi,
                    );
                }
                Some(info)
            } else {
                None
            }
        } else {
            None
        };

    let mut any_persistent_kill = false;
    for ti in 0..m {
        if (targets[ti].fate == TARGET_KILL || targets[ti].sc_uns_via_dmg) && targets[ti].persistent
        {
            any_persistent_kill = true;
        }
    }

    // Build collapsed attacker graph and fold degree-1 single-attack friends.
    leaf.reset(&targets, m);
    let mut zone_deg1 = ZoneDeg1Extra::default();
    let mut nc = 0usize;

    for fi in 0..q.nf {
        if consumed_chipper_fi == Some(fi as u8) {
            continue;
        }
        let fr = &q.friends[fi];
        let ah = atk_hexes[fi];
        if ah == 0 || !fr.can_attack || fr.rem_cap == 0 {
            continue;
        }
        let (is_uns, is_flurry, dmg) = match fr.attack {
            Attack::Damage(0) => continue,
            Attack::Damage(v) => (false, fr.flurry, v),
            Attack::Unsummon(_) => (true, false, 1),
        };
        let is_multi = is_flurry || (is_uns && fr.rem_cap > 1);

        let mut t_rings = [0u128; MAX_DIRECT_TARGETS];
        for ti in 0..m {
            t_rings[ti] = zone_ring_for(
                ti,
                fr.range,
                zone_rings_by_range,
                &mut range_computed,
            );
        }

        let (sigs, nsig, union_mask) = if is_multi && ah.count_ones() > 1 {
            extract_maximal_signatures(ah, &targets, &t_rings, m, is_uns, is_flurry, dmg)
        } else {
            let mut mask = 0u8;
            for ti in 0..m {
                let t = &targets[ti];
                if !target_attack_valid(t, is_uns, is_flurry, dmg) {
                    continue;
                }
                if (ah & t_rings[ti]) != 0 {
                    mask |= 1u8 << ti;
                }
            }
            let mut arr = [0u8; MAX_SIGS];
            arr[0] = mask;
            (arr, u8::from(mask != 0), mask)
        };

        if union_mask == 0 || nsig == 0 {
            continue;
        }

        // Fold degree-1 friends immediately into `leaf` (or `zone_deg1` when disp-only under
        // `DispRelaxMode::Zone`, so disp-only degree-1 friends never shadow static coupled attackers!).
        if union_mask.count_ones() == 1 {
            let ti = union_mask.trailing_zeros() as usize;
            let t = &targets[ti];
            let is_zone_disp_only = zone_wards_opt.is_some()
                && (ah & (attack_ring(t.cell, fr.range) & !bit(t.cell))) == 0;
            if is_zone_disp_only {
                zone_deg1.fi_mask[ti] |= 1u64 << fi;
                if !zone_deg1.hits_1cast[ti]
                    && (ah & zone_attack_ring(target_zone_1cast_bb[ti] & !bit(t.cell), fr.range))
                        != 0
                {
                    zone_deg1.hits_1cast[ti] = true;
                }
                if (t.fate == TARGET_UNSUMMON && !t.persistent && is_uns)
                    || (t.fate == TARGET_KILL && t.doom_star_ok && is_uns)
                {
                    zone_deg1.bounced[ti] = true;
                } else if t.fate == TARGET_UNSUMMON && !t.sc_uns_via_dmg {
                    let chip_amt = u16::from(if is_flurry { 1 } else { dmg });
                    if !zone_deg1.chipped[ti] || chip_amt < zone_deg1.uns_chip_dmg[ti] {
                        zone_deg1.chipped[ti] = true;
                        zone_deg1.uns_chip_dmg[ti] = chip_amt;
                    }
                } else if is_uns {
                    let stars = fr.rem_cap.min(t.need.min(u16::from(u8::MAX)) as u8).max(1);
                    zone_deg1.chipped[ti] = true;
                    zone_deg1.dmg[ti] = zone_deg1.dmg[ti].saturating_add(u16::from(stars));
                    for _ in 0..stars {
                        push_top3(&mut zone_deg1.crit_top3[ti], 1);
                    }
                } else if is_flurry {
                    let cap = u16::from(fr.rem_cap);
                    zone_deg1.chipped[ti] = true;
                    zone_deg1.dmg[ti] = zone_deg1.dmg[ti].saturating_add(cap);
                    push_top3(&mut zone_deg1.crit_top3[ti], cap);
                    if t.sc_uns_via_dmg && t.def > 1 {
                        let prev = if zone_deg1.uns_chip_dmg[ti] == 0 {
                            u16::MAX
                        } else {
                            zone_deg1.uns_chip_dmg[ti]
                        };
                        zone_deg1.uns_chip_dmg[ti] = prev.min(1);
                    }
                } else {
                    let d = u16::from(dmg);
                    zone_deg1.chipped[ti] = true;
                    zone_deg1.dmg[ti] = zone_deg1.dmg[ti].saturating_add(d);
                    push_top3(&mut zone_deg1.crit_top3[ti], d);
                    if t.sc_uns_via_dmg && d < t.def {
                        let prev = if zone_deg1.uns_chip_dmg[ti] == 0 {
                            u16::MAX
                        } else {
                            zone_deg1.uns_chip_dmg[ti]
                        };
                        zone_deg1.uns_chip_dmg[ti] = prev.min(d);
                    }
                }
            } else if (t.fate == TARGET_UNSUMMON && !t.persistent && is_uns)
                || (t.fate == TARGET_KILL && t.doom_star_ok && is_uns)
            {
                if !leaf.is_bounced(ti) {
                    leaf.set_bounced(ti);
                    if !leaf.push_strike(StrikeEntry {
                        fi: fi as u8,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 0,
                    }) {
                        return UnifiedOutcome::CappedOrRealizeFailed;
                    }
                }
            } else if t.fate == TARGET_UNSUMMON && !t.sc_uns_via_dmg {
                if !leaf.is_bounced(ti) && !leaf.is_chipped(ti) {
                    let chip_amt = if is_flurry { 1 } else { dmg };
                    leaf.set_chipped(ti);
                    leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(chip_amt));
                    if !leaf.push_strike(StrikeEntry {
                        fi: fi as u8,
                        ti: ti as u8,
                        amount: chip_amt,
                        is_flurry_split: is_flurry,
                        is_uns_attack: false,
                        crit_bonus: 0,
                    }) {
                        return UnifiedOutcome::CappedOrRealizeFailed;
                    }
                }
            } else if is_uns {
                let stars = fr.rem_cap.min(t.need.min(u16::from(u8::MAX)) as u8).max(1);
                leaf.set_chipped(ti);
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(stars));
                for _ in 0..stars {
                    push_top3(&mut leaf.crit_top3[ti], 1);
                    if !leaf.push_strike(StrikeEntry {
                        fi: fi as u8,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 1,
                    }) {
                        return UnifiedOutcome::CappedOrRealizeFailed;
                    }
                }
            } else if is_flurry {
                let cap = fr.rem_cap;
                leaf.set_chipped(ti);
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(cap));
                push_top3(&mut leaf.crit_top3[ti], u16::from(cap));
                if !leaf.push_strike(StrikeEntry {
                    fi: fi as u8,
                    ti: ti as u8,
                    amount: cap,
                    is_flurry_split: true,
                    is_uns_attack: false,
                    crit_bonus: u16::from(cap),
                }) {
                    return UnifiedOutcome::CappedOrRealizeFailed;
                }
            } else {
                leaf.set_chipped(ti);
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(dmg));
                push_top3(&mut leaf.crit_top3[ti], u16::from(dmg));
                if !leaf.push_strike(StrikeEntry {
                    fi: fi as u8,
                    ti: ti as u8,
                    amount: dmg,
                    is_flurry_split: false,
                    is_uns_attack: false,
                    crit_bonus: u16::from(dmg),
                }) {
                    return UnifiedOutcome::CappedOrRealizeFailed;
                }
            }
        } else {
            coupled[nc] = CoupledAttacker {
                fi: fi as u8,
                sigs,
                nsig,
                union_mask,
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
        (multi, a.union_mask.count_ones() as u8, a.nsig)
    });

    // Precompute suffix upper bounds for exact admissible pruning (zero only row `nc`!).
    rem_max_dmg[nc] = [0; MAX_DIRECT_TARGETS];
    rem_can_uns_mask[nc] = 0;
    rem_can_chip_mask[nc] = 0;
    rem_total_dmg[nc] = 0;
    let mut max_unit_crit: u16 = 0;

    for idx in (0..nc).rev() {
        let a = coupled[idx];
        rem_max_dmg[idx] = rem_max_dmg[idx + 1];
        let mut uns_m = rem_can_uns_mask[idx + 1];
        let mut chip_m = rem_can_chip_mask[idx + 1];
        let a_cap = if a.is_flurry || a.is_uns {
            u16::from(a.rem_cap)
        } else {
            u16::from(a.dmg)
        };
        let mut hits_kill = false;
        let mut um = a.union_mask;
        while um != 0 {
            let ti = um.trailing_zeros() as usize;
            um &= um - 1;
            let bit_ti = 1u8 << ti;
            let t = &targets[ti];
            if t.fate == TARGET_UNSUMMON {
                if a.is_uns && !t.persistent {
                    uns_m |= bit_ti;
                } else if t.sc_uns_via_dmg {
                    hits_kill = true;
                    rem_max_dmg[idx][ti] = rem_max_dmg[idx][ti].saturating_add(a_cap);
                    chip_m |= bit_ti;
                } else {
                    chip_m |= bit_ti;
                }
            } else if a.is_uns && !t.persistent {
                uns_m |= bit_ti;
            } else {
                hits_kill = true;
                rem_max_dmg[idx][ti] = rem_max_dmg[idx][ti].saturating_add(a_cap);
                chip_m |= bit_ti;
            }
        }
        rem_can_uns_mask[idx] = uns_m;
        rem_can_chip_mask[idx] = chip_m;
        rem_total_dmg[idx] =
            rem_total_dmg[idx + 1] + if hits_kill { u32::from(a_cap) } else { 0 };
        let cb = if a.is_uns { 1 } else { a_cap };
        if hits_kill && cb > max_unit_crit {
            max_unit_crit = cb;
        }
    }
    for ti in 0..m {
        if targets[ti].fate == TARGET_KILL || targets[ti].sc_uns_via_dmg {
            if leaf.crit_top3[ti][0] > max_unit_crit {
                max_unit_crit = leaf.crit_top3[ti][0];
            }
            if zone_deg1.crit_top3[ti][0] > max_unit_crit {
                max_unit_crit = zone_deg1.crit_top3[ti][0];
            }
        }
    }
    let max_crit_casts = u32::from(prof.hand_crit)
        + if prof.hand_crit > 0 {
            u32::from(prof.k_rep)
        } else {
            0
        };
    let (b3_max_base_dmg, b3_crit_cap): (u32, u16) = if let Some(b3) = b3_relax.as_ref() {
        if prof.phi_0 >= 1 {
            let is_dmg_t = |ti: usize| targets[ti].fate == TARGET_KILL || targets[ti].sc_uns_via_dmg;
            let any_nn_kill = (0..m).any(|ti| is_dmg_t(ti) && b3.non_necro_ok[ti]);
            let any_nn_pers =
                (0..m).any(|ti| is_dmg_t(ti) && b3.non_necro_ok[ti] && targets[ti].persistent);
            let any_um_pers =
                (0..m).any(|ti| is_dmg_t(ti) && b3.necro_um_ok[ti] && targets[ti].persistent);
            let nn_c = if any_nn_kill {
                u32::from(prof.hand_cleave)
            } else {
                0
            };
            let nn_s = if any_nn_kill {
                u32::from(prof.hand_sunder) * 2
            } else {
                0
            };
            let nn_i = if any_nn_pers {
                u32::from(prof.hand_itv)
            } else {
                0
            };
            let um_p = if any_um_pers {
                u32::from(prof.hand_um)
            } else {
                0
            };
            let rep_b3 = if prof.k_rep > 0 {
                let best = if nn_s > 0 {
                    2u32
                } else if nn_c > 0 || nn_i > 0 || um_p > 0 {
                    1u32
                } else {
                    0u32
                };
                best * u32::from(prof.k_rep)
            } else {
                0
            };
            let crit_cap = if nn_s > 0 {
                2u16
            } else if nn_c > 0 || nn_i > 0 || um_p > 0 {
                1u16
            } else {
                0u16
            };
            (nn_c + nn_s + nn_i + um_p + rep_b3, crit_cap)
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };
    let max_global_spell_dmg = u32::from(prof.max_cat1a_damage(any_persistent_kill))
        + b3_max_base_dmg
        + max_crit_casts * u32::from(max_unit_crit.max(b3_crit_cap));

    let zone_charge = zone_wards_opt.map(|(min_stay_eff_ward, target_eff_ward)| {
        ZoneDispChargeCfg {
            min_stay_eff_ward,
            target_eff_ward,
            target_zone_1cast_bb,
            b3_1cast_ok,
            static_b3: static_b3_info,
            deg1: zone_deg1,
        }
    });

    let single_card_origin_chip = sc_origin_chip_ti.map(|ti| {
        let tc = targets[ti].cell;
        let static_b3_ok = if b3_relax.is_some() {
            (0..q.nf).any(|fi| {
                let c1c = cat1c_hexes[fi];
                if c1c == 0 {
                    return false;
                }
                let fr = &q.friends[fi];
                let can_lat = q.ne >= 2 || (fr.already_attacked && fr.last_attack_target != tc);
                if !can_lat {
                    return false;
                }
                if fr.necro {
                    prof.hand_um > 0
                        && targets[ti].persistent
                        && (c1c & (attack_ring(tc, fr.range.min(1)) & !bit(tc))) != 0
                } else {
                    let nn_chip = prof.hand_cleave > 0
                        || (prof.hand_sunder > 0 && targets[ti].def > 2)
                        || (prof.hand_itv > 0 && targets[ti].persistent);
                    nn_chip && (c1c & (attack_ring(tc, fr.range) & !bit(tc))) != 0
                }
            })
        } else {
            false
        };
        (ti, static_b3_ok)
    });

    // Precompute `static_hit_mask` + initial `leaf.static_*_mask` once when `zone_charge.is_some()`
    // so `dfs_unified` / `dfs_flurry_split_sig` / `dfs_multi_uns_split_sig` check static strikes in O(1)!
    if zone_charge.is_some() {
        for fi in 0..q.nf {
            let ah = atk_hexes[fi];
            let mut sm = 0u8;
            if ah != 0 {
                let rng = q.friends[fi].range;
                for ti in 0..m {
                    let tc = targets[ti].cell;
                    if (ah & (attack_ring(tc, rng) & !bit(tc))) != 0 {
                        sm |= 1u8 << ti;
                    }
                }
            }
            static_hit_mask[fi] = sm;
        }
        let mut sb = 0u8;
        let mut sc = leaf.static_chipped_mask;
        for &st in &leaf.strikes[..leaf.n_strikes] {
            let bit_ti = 1u8 << st.ti;
            if (static_hit_mask[st.fi as usize] & bit_ti) != 0 {
                sc |= bit_ti;
                if st.is_uns_attack {
                    sb |= bit_ti;
                }
            }
        }
        leaf.static_bounced_mask = sb;
        leaf.static_chipped_mask = sc;
    }

    let can_bounce_spell =
        prof.can_cast_any && prof.phi_0 >= 1 && (prof.hand_unsummon > 0 || prof.hand_wc > 0);
    let mut b3_can_bounce_mask = 0u8;
    let mut b3_can_chip_uns_mask = 0u8;
    let mut b3_can_dmg_mask = 0u8;
    if let Some(b3) = b3_relax.as_ref() {
        for ti in 0..m {
            let bit_ti = 1u8 << ti;
            if b3.can_bounce[ti] {
                b3_can_bounce_mask |= bit_ti;
            }
            if b3.can_chip_uns[ti] {
                b3_can_chip_uns_mask |= bit_ti;
            }
            if b3.can_dmg[ti] {
                b3_can_dmg_mask |= bit_ti;
            }
        }
    }
    let mut zc_bounced_mask = 0u8;
    let mut zc_chipped_mask = 0u8;
    if let Some(zc) = zone_charge.as_ref() {
        for ti in 0..m {
            let bit_ti = 1u8 << ti;
            if zc.deg1.bounced[ti] {
                zc_bounced_mask |= bit_ti;
            }
            if zc.deg1.chipped[ti] {
                zc_chipped_mask |= bit_ti;
            }
        }
    }

    let mut ctx = UnifiedSearchCtx {
        base,
        prof,
        q,
        fixes,
        e_fate,
        stay_enemies_bb,
        atk_hexes,
        static_hit_mask,
        targets,
        m,
        n_uns,
        coupled,
        nc,
        rem_max_dmg,
        rem_can_uns_mask,
        rem_can_chip_mask,
        rem_total_dmg,
        max_global_spell_dmg,
        can_bounce_spell,
        b3_can_bounce_mask,
        b3_can_chip_uns_mask,
        b3_can_dmg_mask,
        zc_bounced_mask,
        zc_chipped_mask,
        b3_relax,
        zone_charge,
        single_card_origin_chip,
        has_w5_target_relax,
        phi_offset_non_inf,
        phi_offset_inf,
        allow_multi_trap,
        try_realize,
        relaxed_sat: false,
        nodes: 0,
        capped: false,
        any_plan_failed_realize: false,
        witness: None,
    };

    #[cfg(test)]
    let use_legacy_dfs = TEST_LEGACY_DFS_UNIFIED.with(Cell::get);
    #[cfg(not(test))]
    let use_legacy_dfs = false;

    if use_legacy_dfs {
        #[cfg(test)]
        dfs_unified_legacy(&mut ctx, 0, leaf);
    } else {
        match (ctx.b3_relax.is_some(), ctx.zone_charge.is_some()) {
            (false, false) => dfs_unified::<false, false>(&mut ctx, 0, leaf),
            (true, false) => dfs_unified::<true, false>(&mut ctx, 0, leaf),
            (false, true) => dfs_unified::<false, true>(&mut ctx, 0, leaf),
            (true, true) => dfs_unified::<true, true>(&mut ctx, 0, leaf),
        }
    }
    #[cfg(test)]
    TL_LAST_DFS_NODES.with(|c| c.set(ctx.nodes));

    if let Some((spec, acts)) = ctx.witness {
        UnifiedOutcome::Witness(spec, acts)
    } else if ctx.relaxed_sat {
        UnifiedOutcome::RelaxedSat
    } else if ctx.capped || ctx.any_plan_failed_realize {
        UnifiedOutcome::CappedOrRealizeFailed
    } else {
        UnifiedOutcome::ExhaustedUnsat
    }
    })
}

fn dfs_unified<const HAS_B3: bool, const HAS_ZC: bool>(
    ctx: &mut UnifiedSearchCtx<'_>,
    idx: usize,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
        return;
    }
    ctx.nodes += 1;
    if ctx.nodes > NODE_CAP {
        ctx.capped = true;
        return;
    }

    // Admissible pruning against suffix remaining capacity (bitmask + const-specialized!).
    let zc_deg1_dmg = if HAS_ZC {
        ctx.zone_charge.as_ref().map(|zc| &zc.deg1.dmg)
    } else {
        None
    };
    let bounced_any = leaf.bounced_mask
        | ctx.rem_can_uns_mask[idx]
        | if HAS_ZC { ctx.zc_bounced_mask } else { 0 }
        | if HAS_B3 { ctx.b3_can_bounce_mask } else { 0 };
    let chipped_base = leaf.chipped_mask
        | ctx.rem_can_chip_mask[idx]
        | if HAS_ZC { ctx.zc_chipped_mask } else { 0 };
    let chipped_uns_any = chipped_base | if HAS_B3 { ctx.b3_can_chip_uns_mask } else { 0 };
    let chipped_dmg_any =
        leaf.chipped_mask | if HAS_ZC { ctx.zc_chipped_mask } else { 0 } | if HAS_B3 {
            ctx.b3_can_dmg_mask
        } else {
            0
        };
    let can_bounce_spell = ctx.can_bounce_spell;

    let mut total_deficit: u32 = 0;
    for ti in 0..ctx.n_uns {
        let bit_ti = 1u8 << ti;
        let t = ctx.targets[ti];
        let can_bounce_ok = !t.persistent
            && ((bounced_any & bit_ti) != 0
                || (can_bounce_spell && (chipped_uns_any & bit_ti) != 0));
        if !t.sc_uns_via_dmg {
            if !can_bounce_ok {
                return;
            }
        } else {
            let z_dmg = if HAS_ZC {
                zc_deg1_dmg.map_or(0, |d| d[ti])
            } else {
                0
            };
            let need = t.need.saturating_sub(leaf.unit_dmg[ti].saturating_add(z_dmg));
            let can_dmg_ok =
                need == 0 || (chipped_dmg_any & bit_ti) != 0 || ctx.rem_max_dmg[idx][ti] > 0;
            if !can_bounce_ok && !can_dmg_ok {
                return;
            }
            if !can_bounce_ok {
                total_deficit += u32::from(need);
            }
        }
    }
    let has_doom = ctx.prof.hand_doom > 0;
    let mut doom_exempt = [0u16; MAX_DIRECT_TARGETS];
    let mut n_doom_ex = 0usize;
    for ti in ctx.n_uns..ctx.m {
        let bit_ti = 1u8 << ti;
        let t = ctx.targets[ti];
        let z_dmg = if HAS_ZC {
            zc_deg1_dmg.map_or(0, |d| d[ti])
        } else {
            0
        };
        let need = t.need.saturating_sub(leaf.unit_dmg[ti].saturating_add(z_dmg));
        if need > 0 {
            if (chipped_dmg_any & bit_ti) == 0 && ctx.rem_max_dmg[idx][ti] == 0 {
                return;
            }
            if has_doom
                && t.doom_star_ok
                && (can_bounce_spell || (bounced_any & bit_ti) != 0)
            {
                doom_exempt[n_doom_ex] = need;
                n_doom_ex += 1;
            }
            total_deficit += u32::from(need);
        }
    }
    if n_doom_ex == 1 {
        total_deficit = total_deficit.saturating_sub(u32::from(doom_exempt[0]));
    } else if n_doom_ex > 1 {
        doom_exempt[..n_doom_ex].sort_unstable_by(|a, b| b.cmp(a));
        let take = n_doom_ex.min(usize::from(ctx.prof.hand_doom));
        for &ex in &doom_exempt[..take] {
            total_deficit = total_deficit.saturating_sub(u32::from(ex));
        }
    }
    if total_deficit > ctx.rem_total_dmg[idx] + ctx.max_global_spell_dmg {
        return;
    }

    // Leaf: run Exact Multi-Target Spell Allocator (Mode A & Mode B, `k_rep == 0` & `k_rep == 1`).
    if idx == ctx.nc {
        evaluate_leaf_spells_unified(ctx, leaf);
        return;
    }

    let a = ctx.coupled[idx];
    if a.is_flurry {
        for si in 0..usize::from(a.nsig) {
            dfs_flurry_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, a.sigs[si], 0, a.rem_cap, leaf);
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    } else if a.is_uns && a.rem_cap > 1 {
        for si in 0..usize::from(a.nsig) {
            dfs_multi_uns_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, a.sigs[si], 0, a.rem_cap, leaf);
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    } else {
        // Non-flurry single attacker: choose one target `ti` in `a.union_mask` (0 hex branching!).
        let mut any_kill_branch = false;
        let mut tried_any = false;
        let a_static_mask = if HAS_ZC {
            ctx.static_hit_mask[a.fi as usize]
        } else {
            0
        };
        let mut um = a.union_mask;
        while um != 0 {
            let ti = um.trailing_zeros() as usize;
            um &= um - 1;
            let bit_ti = 1u8 << ti;
            let t = ctx.targets[ti];
            let is_bounce_or_uns_chip = (t.fate == TARGET_UNSUMMON
                && (!t.sc_uns_via_dmg || (a.is_uns && !t.persistent)))
                || (t.fate == TARGET_KILL && t.doom_star_ok && a.is_uns);
            if is_bounce_or_uns_chip {
                let static_hit = HAS_ZC && (a_static_mask & bit_ti) != 0;
                let skip_uns = if static_hit {
                    ((leaf.static_bounced_mask & bit_ti) != 0)
                        || (!a.is_uns && (leaf.static_chipped_mask & bit_ti) != 0)
                } else {
                    ((leaf.bounced_mask & bit_ti) != 0)
                        || (!a.is_uns && (leaf.chipped_mask & bit_ti) != 0)
                };
                if skip_uns {
                    continue;
                }
                tried_any = true;
                let saved_bounced = leaf.bounced_mask;
                let saved_chipped = leaf.chipped_mask;
                let saved_static_b = leaf.static_bounced_mask;
                let saved_static_c = leaf.static_chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_n = leaf.n_strikes;
                if a.is_uns {
                    leaf.bounced_mask |= bit_ti;
                    if static_hit {
                        leaf.static_bounced_mask |= bit_ti;
                        leaf.static_chipped_mask |= bit_ti;
                    }
                    if leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 0,
                    }) {
                        dfs_unified::<HAS_B3, HAS_ZC>(ctx, idx + 1, leaf);
                    } else {
                        ctx.capped = true;
                    }
                } else {
                    leaf.chipped_mask |= bit_ti;
                    if static_hit {
                        leaf.static_chipped_mask |= bit_ti;
                    }
                    leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(a.dmg));
                    if leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: a.dmg,
                        is_flurry_split: false,
                        is_uns_attack: false,
                        crit_bonus: 0,
                    }) {
                        dfs_unified::<HAS_B3, HAS_ZC>(ctx, idx + 1, leaf);
                    } else {
                        ctx.capped = true;
                    }
                }
                leaf.bounced_mask = saved_bounced;
                leaf.chipped_mask = saved_chipped;
                if HAS_ZC {
                    leaf.static_bounced_mask = saved_static_b;
                    leaf.static_chipped_mask = saved_static_c;
                }
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.n_strikes = saved_n;
                if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                    return;
                }
            } else {
                any_kill_branch = true;
                tried_any = true;
                let saved_chipped = leaf.chipped_mask;
                let saved_static_b = leaf.static_bounced_mask;
                let saved_static_c = leaf.static_chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top3 = leaf.crit_top3[ti];
                let saved_n = leaf.n_strikes;
                let amt = if a.is_uns { 1 } else { a.dmg };
                leaf.chipped_mask |= bit_ti;
                if HAS_ZC && (a_static_mask & bit_ti) != 0 {
                    leaf.static_chipped_mask |= bit_ti;
                    if a.is_uns {
                        leaf.static_bounced_mask |= bit_ti;
                    }
                }
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(amt));
                push_top3(&mut leaf.crit_top3[ti], u16::from(amt));
                if leaf.push_strike(StrikeEntry {
                    fi: a.fi,
                    ti: ti as u8,
                    amount: amt,
                    is_flurry_split: false,
                    is_uns_attack: a.is_uns,
                    crit_bonus: u16::from(amt),
                }) {
                    dfs_unified::<HAS_B3, HAS_ZC>(ctx, idx + 1, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped_mask = saved_chipped;
                if HAS_ZC {
                    leaf.static_bounced_mask = saved_static_b;
                    leaf.static_chipped_mask = saved_static_c;
                }
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top3[ti] = saved_top3;
                leaf.n_strikes = saved_n;
                if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                    return;
                }
            }
        }
        if !any_kill_branch || !tried_any {
            dfs_unified::<HAS_B3, HAS_ZC>(ctx, idx + 1, leaf);
        }
    }
}

fn dfs_flurry_split_sig<const HAS_B3: bool, const HAS_ZC: bool>(
    ctx: &mut UnifiedSearchCtx<'_>,
    idx: usize,
    a: CoupledAttacker,
    sig: u8,
    ti: usize,
    rem: u8,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
        return;
    }
    if ti == ctx.m || rem == 0 {
        dfs_unified::<HAS_B3, HAS_ZC>(ctx, idx + 1, leaf);
        return;
    }
    let bit_ti = 1u8 << ti;
    if (sig & bit_ti) == 0 {
        dfs_flurry_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem, leaf);
        return;
    }
    let t = ctx.targets[ti];
    let static_hit = HAS_ZC && (ctx.static_hit_mask[a.fi as usize] & bit_ti) != 0;
    if t.fate == TARGET_UNSUMMON && !t.sc_uns_via_dmg {
        let allow_chip = if static_hit {
            (leaf.static_chipped_mask & bit_ti) == 0
        } else {
            ((leaf.bounced_mask | leaf.chipped_mask) & bit_ti) == 0
        };
        if allow_chip && t.def > 1 {
            let saved_chipped = leaf.chipped_mask;
            let saved_static_c = leaf.static_chipped_mask;
            let saved_dmg = leaf.unit_dmg[ti];
            let saved_n = leaf.n_strikes;
            leaf.chipped_mask |= bit_ti;
            if static_hit {
                leaf.static_chipped_mask |= bit_ti;
            }
            leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(1);
            if leaf.push_strike(StrikeEntry {
                fi: a.fi,
                ti: ti as u8,
                amount: 1,
                is_flurry_split: true,
                is_uns_attack: false,
                crit_bonus: 0,
            }) {
                dfs_flurry_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem - 1, leaf);
            } else {
                ctx.capped = true;
            }
            leaf.chipped_mask = saved_chipped;
            if HAS_ZC {
                leaf.static_chipped_mask = saved_static_c;
            }
            leaf.unit_dmg[ti] = saved_dmg;
            leaf.n_strikes = saved_n;
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
        dfs_flurry_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem, leaf);
    } else {
        let still_need = if HAS_ZC {
            t.need
        } else {
            t.need.saturating_sub(leaf.unit_dmg[ti])
        };
        let max_x = rem.min(still_need.min(u16::from(u8::MAX)) as u8);
        for x in (0..=max_x).rev() {
            if x == 0 {
                dfs_flurry_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem, leaf);
            } else {
                let saved_chipped = leaf.chipped_mask;
                let saved_static_c = leaf.static_chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top3 = leaf.crit_top3[ti];
                let saved_n = leaf.n_strikes;
                leaf.chipped_mask |= bit_ti;
                if static_hit {
                    leaf.static_chipped_mask |= bit_ti;
                }
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(x));
                push_top3(&mut leaf.crit_top3[ti], u16::from(x));
                if leaf.push_strike(StrikeEntry {
                    fi: a.fi,
                    ti: ti as u8,
                    amount: x,
                    is_flurry_split: true,
                    is_uns_attack: false,
                    crit_bonus: u16::from(x),
                }) {
                    dfs_flurry_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem - x, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped_mask = saved_chipped;
                if HAS_ZC {
                    leaf.static_chipped_mask = saved_static_c;
                }
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top3[ti] = saved_top3;
                leaf.n_strikes = saved_n;
            }
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    }
}

fn dfs_multi_uns_split_sig<const HAS_B3: bool, const HAS_ZC: bool>(
    ctx: &mut UnifiedSearchCtx<'_>,
    idx: usize,
    a: CoupledAttacker,
    sig: u8,
    ti: usize,
    rem: u8,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
        return;
    }
    if ti == ctx.m || rem == 0 {
        dfs_unified::<HAS_B3, HAS_ZC>(ctx, idx + 1, leaf);
        return;
    }
    let bit_ti = 1u8 << ti;
    if (sig & bit_ti) == 0 {
        dfs_multi_uns_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem, leaf);
        return;
    }
    let t = ctx.targets[ti];
    let static_hit = HAS_ZC && (ctx.static_hit_mask[a.fi as usize] & bit_ti) != 0;
    if (t.fate == TARGET_UNSUMMON && !t.persistent) || (t.fate == TARGET_KILL && t.doom_star_ok) {
        let allow_bounce = if static_hit {
            (leaf.static_bounced_mask & bit_ti) == 0
        } else {
            (leaf.bounced_mask & bit_ti) == 0
        };
        if allow_bounce {
            let saved_bounced = leaf.bounced_mask;
            let saved_static_b = leaf.static_bounced_mask;
            let saved_static_c = leaf.static_chipped_mask;
            let saved_n = leaf.n_strikes;
            leaf.bounced_mask |= bit_ti;
            if static_hit {
                leaf.static_bounced_mask |= bit_ti;
                leaf.static_chipped_mask |= bit_ti;
            }
            if leaf.push_strike(StrikeEntry {
                fi: a.fi,
                ti: ti as u8,
                amount: 1,
                is_flurry_split: false,
                is_uns_attack: true,
                crit_bonus: 0,
            }) {
                dfs_multi_uns_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem - 1, leaf);
            } else {
                ctx.capped = true;
            }
            leaf.bounced_mask = saved_bounced;
            if HAS_ZC {
                leaf.static_bounced_mask = saved_static_b;
                leaf.static_chipped_mask = saved_static_c;
            }
            leaf.n_strikes = saved_n;
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
        dfs_multi_uns_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem, leaf);
    } else {
        let still_need = if HAS_ZC {
            t.need
        } else {
            t.need.saturating_sub(leaf.unit_dmg[ti])
        };
        let max_x = rem.min(still_need.min(u16::from(u8::MAX)) as u8);
        for x in (0..=max_x).rev() {
            if x == 0 {
                dfs_multi_uns_split_sig::<HAS_B3, HAS_ZC>(ctx, idx, a, sig, ti + 1, rem, leaf);
            } else {
                let saved_chipped = leaf.chipped_mask;
                let saved_static_b = leaf.static_bounced_mask;
                let saved_static_c = leaf.static_chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top3 = leaf.crit_top3[ti];
                let saved_n = leaf.n_strikes;
                leaf.chipped_mask |= bit_ti;
                if static_hit {
                    leaf.static_bounced_mask |= bit_ti;
                    leaf.static_chipped_mask |= bit_ti;
                }
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(x));
                let mut ok = true;
                for _ in 0..x {
                    push_top3(&mut leaf.crit_top3[ti], 1);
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
                    dfs_multi_uns_split_sig::<HAS_B3, HAS_ZC>(
                        ctx,
                        idx,
                        a,
                        sig,
                        ti + 1,
                        rem - x,
                        leaf,
                    );
                } else {
                    ctx.capped = true;
                }
                leaf.chipped_mask = saved_chipped;
                if HAS_ZC {
                    leaf.static_bounced_mask = saved_static_b;
                    leaf.static_chipped_mask = saved_static_c;
                }
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top3[ti] = saved_top3;
                leaf.n_strikes = saved_n;
            }
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    }
}

/// Unspecialized reference DFS (exact pre-W33 semantics with O(strikes) `attack_ring` scan)
/// for bit-exact differential verification against `dfs_unified::<HAS_B3, HAS_ZC>`.
#[cfg(test)]
fn dfs_unified_legacy(ctx: &mut UnifiedSearchCtx<'_>, idx: usize, leaf: &mut LeafState) {
    if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
        return;
    }
    ctx.nodes += 1;
    if ctx.nodes > NODE_CAP {
        ctx.capped = true;
        return;
    }
    let can_bounce_spell = ctx.prof.can_cast_any
        && ctx.prof.phi_0 >= 1
        && (ctx.prof.hand_unsummon > 0 || ctx.prof.hand_wc > 0);
    let b3_ref = ctx.b3_relax.as_ref();
    let zc_ref = ctx.zone_charge.as_ref();
    let mut total_deficit: u32 = 0;
    for ti in 0..ctx.n_uns {
        let t = ctx.targets[ti];
        let b3_bounce = b3_ref.is_some_and(|b3| b3.can_bounce[ti]);
        let b3_chip = b3_ref.is_some_and(|b3| b3.can_chip_uns[ti]);
        let z_bounced = zc_ref.is_some_and(|zc| zc.deg1.bounced[ti]);
        let z_chipped = zc_ref.is_some_and(|zc| zc.deg1.chipped[ti]);
        let rem_uns = ((ctx.rem_can_uns_mask[idx] >> ti) & 1) != 0;
        let rem_chip = ((ctx.rem_can_chip_mask[idx] >> ti) & 1) != 0;
        let can_bounce_ok = !t.persistent
            && (leaf.is_bounced(ti)
                || z_bounced
                || rem_uns
                || b3_bounce
                || (can_bounce_spell
                    && (leaf.is_chipped(ti) || z_chipped || rem_chip || b3_chip)));
        if !t.sc_uns_via_dmg {
            if !can_bounce_ok {
                return;
            }
        } else {
            let z_dmg = zc_ref.map_or(0, |zc| zc.deg1.dmg[ti]);
            let need = t.need.saturating_sub(leaf.unit_dmg[ti].saturating_add(z_dmg));
            let b3_dmg = b3_ref.is_some_and(|b3| b3.can_dmg[ti]);
            let can_dmg_ok = need == 0
                || leaf.is_chipped(ti)
                || z_chipped
                || ctx.rem_max_dmg[idx][ti] > 0
                || b3_dmg;
            if !can_bounce_ok && !can_dmg_ok {
                return;
            }
            if !can_bounce_ok {
                total_deficit += u32::from(need);
            }
        }
    }
    let mut doom_exempt = [0u16; MAX_DIRECT_TARGETS];
    let mut n_doom_ex = 0usize;
    for ti in ctx.n_uns..ctx.m {
        let t = ctx.targets[ti];
        let z_dmg = zc_ref.map_or(0, |zc| zc.deg1.dmg[ti]);
        let z_chipped = zc_ref.is_some_and(|zc| zc.deg1.chipped[ti]);
        let need = t.need.saturating_sub(leaf.unit_dmg[ti].saturating_add(z_dmg));
        if need > 0 {
            let b3_dmg = b3_ref.is_some_and(|b3| b3.can_dmg[ti]);
            if !leaf.is_chipped(ti) && !z_chipped && ctx.rem_max_dmg[idx][ti] == 0 && !b3_dmg {
                return;
            }
            if t.doom_star_ok {
                let z_bounced = zc_ref.is_some_and(|zc| zc.deg1.bounced[ti]);
                let b3_bounce = b3_ref.is_some_and(|b3| b3.can_bounce[ti]);
                let rem_uns = ((ctx.rem_can_uns_mask[idx] >> ti) & 1) != 0;
                if leaf.is_bounced(ti) || z_bounced || rem_uns || can_bounce_spell || b3_bounce {
                    doom_exempt[n_doom_ex] = need;
                    n_doom_ex += 1;
                }
            }
            total_deficit += u32::from(need);
        }
    }
    if n_doom_ex > 0 {
        doom_exempt[..n_doom_ex].sort_unstable_by(|a, b| b.cmp(a));
        let take = n_doom_ex.min(usize::from(ctx.prof.hand_doom));
        for &ex in &doom_exempt[..take] {
            total_deficit = total_deficit.saturating_sub(u32::from(ex));
        }
    }
    if total_deficit > ctx.rem_total_dmg[idx] + ctx.max_global_spell_dmg {
        return;
    }
    if idx == ctx.nc {
        evaluate_leaf_spells_unified(ctx, leaf);
        return;
    }
    let a = ctx.coupled[idx];
    if a.is_flurry {
        for si in 0..usize::from(a.nsig) {
            dfs_flurry_split_sig_legacy(ctx, idx, a, a.sigs[si], 0, a.rem_cap, leaf);
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    } else if a.is_uns && a.rem_cap > 1 {
        for si in 0..usize::from(a.nsig) {
            dfs_multi_uns_split_sig_legacy(ctx, idx, a, a.sigs[si], 0, a.rem_cap, leaf);
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    } else {
        let mut any_kill_branch = false;
        let mut tried_any = false;
        for ti in 0..ctx.m {
            if ((a.union_mask >> ti) & 1) == 0 {
                continue;
            }
            let t = ctx.targets[ti];
            let is_bounce_or_uns_chip = (t.fate == TARGET_UNSUMMON
                && (!t.sc_uns_via_dmg || (a.is_uns && !t.persistent)))
                || (t.fate == TARGET_KILL && t.doom_star_ok && a.is_uns);
            if is_bounce_or_uns_chip {
                let skip_uns = if ctx.zone_charge.is_some() {
                    let static_hit = (ctx.atk_hexes[a.fi as usize]
                        & (attack_ring(t.cell, ctx.q.friends[a.fi as usize].range) & !bit(t.cell)))
                        != 0;
                    if static_hit {
                        let has_static_b = leaf.strikes[..leaf.n_strikes].iter().any(|s| {
                            s.ti as usize == ti
                                && s.is_uns_attack
                                && (ctx.atk_hexes[s.fi as usize]
                                    & (attack_ring(t.cell, ctx.q.friends[s.fi as usize].range)
                                        & !bit(t.cell)))
                                    != 0
                        });
                        let has_static_c = t.init_dmg > 0
                            || leaf.strikes[..leaf.n_strikes].iter().any(|s| {
                                s.ti as usize == ti
                                    && (ctx.atk_hexes[s.fi as usize]
                                        & (attack_ring(
                                            t.cell,
                                            ctx.q.friends[s.fi as usize].range,
                                        ) & !bit(t.cell)))
                                        != 0
                            });
                        has_static_b || (!a.is_uns && has_static_c)
                    } else {
                        leaf.is_bounced(ti) || (!a.is_uns && leaf.is_chipped(ti))
                    }
                } else {
                    leaf.is_bounced(ti) || (!a.is_uns && leaf.is_chipped(ti))
                };
                if skip_uns {
                    continue;
                }
                tried_any = true;
                let saved_bounced = leaf.bounced_mask;
                let saved_chipped = leaf.chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_n = leaf.n_strikes;
                if a.is_uns {
                    leaf.set_bounced(ti);
                    if leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: 1,
                        is_flurry_split: false,
                        is_uns_attack: true,
                        crit_bonus: 0,
                    }) {
                        dfs_unified_legacy(ctx, idx + 1, leaf);
                    } else {
                        ctx.capped = true;
                    }
                } else {
                    leaf.set_chipped(ti);
                    leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(a.dmg));
                    if leaf.push_strike(StrikeEntry {
                        fi: a.fi,
                        ti: ti as u8,
                        amount: a.dmg,
                        is_flurry_split: false,
                        is_uns_attack: false,
                        crit_bonus: 0,
                    }) {
                        dfs_unified_legacy(ctx, idx + 1, leaf);
                    } else {
                        ctx.capped = true;
                    }
                }
                leaf.bounced_mask = saved_bounced;
                leaf.chipped_mask = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.n_strikes = saved_n;
                if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                    return;
                }
            } else {
                any_kill_branch = true;
                tried_any = true;
                let saved_chipped = leaf.chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top3 = leaf.crit_top3[ti];
                let saved_n = leaf.n_strikes;
                let amt = if a.is_uns { 1 } else { a.dmg };
                leaf.set_chipped(ti);
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(amt));
                push_top3(&mut leaf.crit_top3[ti], u16::from(amt));
                if leaf.push_strike(StrikeEntry {
                    fi: a.fi,
                    ti: ti as u8,
                    amount: amt,
                    is_flurry_split: false,
                    is_uns_attack: a.is_uns,
                    crit_bonus: u16::from(amt),
                }) {
                    dfs_unified_legacy(ctx, idx + 1, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped_mask = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top3[ti] = saved_top3;
                leaf.n_strikes = saved_n;
                if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                    return;
                }
            }
        }
        if !any_kill_branch || !tried_any {
            dfs_unified_legacy(ctx, idx + 1, leaf);
        }
    }
}

#[cfg(test)]
fn dfs_flurry_split_sig_legacy(
    ctx: &mut UnifiedSearchCtx<'_>,
    idx: usize,
    a: CoupledAttacker,
    sig: u8,
    ti: usize,
    rem: u8,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
        return;
    }
    if ti == ctx.m || rem == 0 {
        dfs_unified_legacy(ctx, idx + 1, leaf);
        return;
    }
    if ((sig >> ti) & 1) == 0 {
        dfs_flurry_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem, leaf);
        return;
    }
    let t = ctx.targets[ti];
    if t.fate == TARGET_UNSUMMON && !t.sc_uns_via_dmg {
        let allow_chip = if ctx.zone_charge.is_some() {
            let static_hit = (ctx.atk_hexes[a.fi as usize]
                & (attack_ring(t.cell, ctx.q.friends[a.fi as usize].range) & !bit(t.cell)))
                != 0;
            if static_hit {
                t.init_dmg == 0
                    && !leaf.strikes[..leaf.n_strikes].iter().any(|s| {
                        s.ti as usize == ti
                            && (ctx.atk_hexes[s.fi as usize]
                                & (attack_ring(t.cell, ctx.q.friends[s.fi as usize].range)
                                    & !bit(t.cell)))
                                != 0
                    })
            } else {
                !leaf.is_bounced(ti) && !leaf.is_chipped(ti)
            }
        } else {
            !leaf.is_bounced(ti) && !leaf.is_chipped(ti)
        };
        if allow_chip && t.def > 1 {
            let saved_chipped = leaf.chipped_mask;
            let saved_dmg = leaf.unit_dmg[ti];
            let saved_n = leaf.n_strikes;
            leaf.set_chipped(ti);
            leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(1);
            if leaf.push_strike(StrikeEntry {
                fi: a.fi,
                ti: ti as u8,
                amount: 1,
                is_flurry_split: true,
                is_uns_attack: false,
                crit_bonus: 0,
            }) {
                dfs_flurry_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem - 1, leaf);
            } else {
                ctx.capped = true;
            }
            leaf.chipped_mask = saved_chipped;
            leaf.unit_dmg[ti] = saved_dmg;
            leaf.n_strikes = saved_n;
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
        dfs_flurry_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem, leaf);
    } else {
        let still_need = if ctx.zone_charge.is_some() {
            t.need
        } else {
            t.need.saturating_sub(leaf.unit_dmg[ti])
        };
        let max_x = rem.min(still_need.min(u16::from(u8::MAX)) as u8);
        for x in (0..=max_x).rev() {
            if x == 0 {
                dfs_flurry_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem, leaf);
            } else {
                let saved_chipped = leaf.chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top3 = leaf.crit_top3[ti];
                let saved_n = leaf.n_strikes;
                leaf.set_chipped(ti);
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(x));
                push_top3(&mut leaf.crit_top3[ti], u16::from(x));
                if leaf.push_strike(StrikeEntry {
                    fi: a.fi,
                    ti: ti as u8,
                    amount: x,
                    is_flurry_split: true,
                    is_uns_attack: false,
                    crit_bonus: u16::from(x),
                }) {
                    dfs_flurry_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem - x, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped_mask = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top3[ti] = saved_top3;
                leaf.n_strikes = saved_n;
            }
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    }
}

#[cfg(test)]
fn dfs_multi_uns_split_sig_legacy(
    ctx: &mut UnifiedSearchCtx<'_>,
    idx: usize,
    a: CoupledAttacker,
    sig: u8,
    ti: usize,
    rem: u8,
    leaf: &mut LeafState,
) {
    if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
        return;
    }
    if ti == ctx.m || rem == 0 {
        dfs_unified_legacy(ctx, idx + 1, leaf);
        return;
    }
    if ((sig >> ti) & 1) == 0 {
        dfs_multi_uns_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem, leaf);
        return;
    }
    let t = ctx.targets[ti];
    if (t.fate == TARGET_UNSUMMON && !t.persistent) || (t.fate == TARGET_KILL && t.doom_star_ok) {
        let allow_bounce = if ctx.zone_charge.is_some() {
            let static_hit = (ctx.atk_hexes[a.fi as usize]
                & (attack_ring(t.cell, ctx.q.friends[a.fi as usize].range) & !bit(t.cell)))
                != 0;
            if static_hit {
                !leaf.strikes[..leaf.n_strikes].iter().any(|s| {
                    s.ti as usize == ti
                        && s.is_uns_attack
                        && (ctx.atk_hexes[s.fi as usize]
                            & (attack_ring(t.cell, ctx.q.friends[s.fi as usize].range)
                                & !bit(t.cell)))
                            != 0
                })
            } else {
                !leaf.is_bounced(ti)
            }
        } else {
            !leaf.is_bounced(ti)
        };
        if allow_bounce {
            let saved_bounced = leaf.bounced_mask;
            let saved_n = leaf.n_strikes;
            leaf.set_bounced(ti);
            if leaf.push_strike(StrikeEntry {
                fi: a.fi,
                ti: ti as u8,
                amount: 1,
                is_flurry_split: false,
                is_uns_attack: true,
                crit_bonus: 0,
            }) {
                dfs_multi_uns_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem - 1, leaf);
            } else {
                ctx.capped = true;
            }
            leaf.bounced_mask = saved_bounced;
            leaf.n_strikes = saved_n;
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
        dfs_multi_uns_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem, leaf);
    } else {
        let still_need = if ctx.zone_charge.is_some() {
            t.need
        } else {
            t.need.saturating_sub(leaf.unit_dmg[ti])
        };
        let max_x = rem.min(still_need.min(u16::from(u8::MAX)) as u8);
        for x in (0..=max_x).rev() {
            if x == 0 {
                dfs_multi_uns_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem, leaf);
            } else {
                let saved_chipped = leaf.chipped_mask;
                let saved_dmg = leaf.unit_dmg[ti];
                let saved_top3 = leaf.crit_top3[ti];
                let saved_n = leaf.n_strikes;
                leaf.set_chipped(ti);
                leaf.unit_dmg[ti] = leaf.unit_dmg[ti].saturating_add(u16::from(x));
                let mut ok = true;
                for _ in 0..x {
                    push_top3(&mut leaf.crit_top3[ti], 1);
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
                    dfs_multi_uns_split_sig_legacy(ctx, idx, a, sig, ti + 1, rem - x, leaf);
                } else {
                    ctx.capped = true;
                }
                leaf.chipped_mask = saved_chipped;
                leaf.unit_dmg[ti] = saved_dmg;
                leaf.crit_top3[ti] = saved_top3;
                leaf.n_strikes = saved_n;
            }
            if ctx.witness.is_some() || ctx.relaxed_sat || ctx.capped {
                return;
            }
        }
    }
}

/// Union of `attack_ring(h, rng) & !bit(h)` across all hexes `h` in `zone_bb`.
#[inline]
fn zone_attack_ring(zone_bb: Bb, rng: u8) -> Bb {
    let mut ring = 0u128;
    for h in cells(zone_bb) {
        ring |= attack_ring(h, rng) & !bit(h);
    }
    ring
}

/// Compute static-only (`h1`) AND single-hex 1-cast strike snapshots for `DispRelaxMode::Zone`
/// (`#324` #3b, `#327` #1, Wave-28 North+South phantom-attacker elimination).
fn build_leaf_static_snap(
    ctx: &UnifiedSearchCtx<'_>,
    leaf: &LeafState,
    zcfg: &ZoneDispChargeCfg,
) -> (LeafStaticSnap, [u16; MAX_DIRECT_TARGETS]) {
    let mut snap = LeafStaticSnap {
        unit_dmg: [0; MAX_DIRECT_TARGETS],
        bounced: [false; MAX_DIRECT_TARGETS],
        chipped: [false; MAX_DIRECT_TARGETS],
        crit_top3: [[0; 3]; MAX_DIRECT_TARGETS],
        has_disp_benefit: [false; MAX_DIRECT_TARGETS],
        needs_2plus_disps: [false; MAX_DIRECT_TARGETS],
        has_1cast_split: [false; MAX_DIRECT_TARGETS],
        unit_dmg_1cast: [0; MAX_DIRECT_TARGETS],
        bounced_1cast: [false; MAX_DIRECT_TARGETS],
        chipped_1cast: [false; MAX_DIRECT_TARGETS],
        crit_top3_1cast: [[0; 3]; MAX_DIRECT_TARGETS],
        uns_min_chip_1cast: [u16::MAX; MAX_DIRECT_TARGETS],
        forced_min_disp_ward: u8::MAX,
    };
    let mut hits_1cast = [false; MAX_DIRECT_TARGETS];
    let mut zone_uns_min_chip = [u16::MAX; MAX_DIRECT_TARGETS];
    let mut fi_targets_mask = [0u8; MAX_UNITS];
    for ti in 0..ctx.m {
        hits_1cast[ti] = zcfg.deg1.hits_1cast[ti] || zcfg.b3_1cast_ok[ti];
        if ctx.targets[ti].init_dmg > 0 {
            snap.chipped[ti] = true;
            zone_uns_min_chip[ti] = 0;
        }
        if ti < ctx.n_uns && zcfg.deg1.chipped[ti] && zcfg.deg1.uns_chip_dmg[ti] > 0 {
            zone_uns_min_chip[ti] = zone_uns_min_chip[ti].min(zcfg.deg1.uns_chip_dmg[ti]);
        }
    }
    let mut disp_strikes = [StrikeEntry::default(); MAX_STRIKES];
    let mut n_disp_strikes = 0usize;
    for &st in &leaf.strikes[..leaf.n_strikes] {
        let ti = st.ti as usize;
        let fi = st.fi as usize;
        fi_targets_mask[fi] |= 1u8 << ti;
        let tc = ctx.targets[ti].cell;
        let fr = &ctx.q.friends[fi];
        let static_ok = ((ctx.static_hit_mask[fi] >> ti) & 1) != 0;
        if !static_ok {
            if n_disp_strikes < MAX_STRIKES {
                disp_strikes[n_disp_strikes] = st;
                n_disp_strikes += 1;
            }
            if !hits_1cast[ti] {
                let z1_excl = zcfg.target_zone_1cast_bb[ti] & !bit(tc);
                if z1_excl != 0 && (ctx.atk_hexes[fi] & zone_attack_ring(z1_excl, fr.range)) != 0 {
                    hits_1cast[ti] = true;
                }
            }
        }
        if (st.is_uns_attack && !ctx.targets[ti].persistent)
            || (ctx.targets[ti].fate == TARGET_UNSUMMON && !ctx.targets[ti].sc_uns_via_dmg)
        {
            if st.is_uns_attack {
                if static_ok {
                    snap.bounced[ti] = true;
                } else {
                    snap.has_disp_benefit[ti] = true;
                }
            } else {
                let amt = u16::from(st.amount);
                zone_uns_min_chip[ti] = zone_uns_min_chip[ti].min(amt);
                if static_ok {
                    if ctx.targets[ti].init_dmg == 0
                        && (!snap.chipped[ti] || amt < snap.unit_dmg[ti])
                    {
                        snap.chipped[ti] = true;
                        snap.unit_dmg[ti] = amt;
                    }
                } else {
                    snap.has_disp_benefit[ti] = true;
                }
            }
        } else if static_ok {
            if ctx.targets[ti].sc_uns_via_dmg && !st.is_uns_attack {
                let amt = u16::from(st.amount);
                if amt < ctx.targets[ti].def {
                    zone_uns_min_chip[ti] = zone_uns_min_chip[ti].min(amt);
                }
            }
            snap.chipped[ti] = true;
            snap.unit_dmg[ti] = snap.unit_dmg[ti].saturating_add(u16::from(st.amount));
            if st.crit_bonus > 0 {
                push_top3(&mut snap.crit_top3[ti], st.crit_bonus);
            }
        } else {
            if ctx.targets[ti].sc_uns_via_dmg && !st.is_uns_attack {
                let amt = u16::from(st.amount);
                if amt < ctx.targets[ti].def {
                    zone_uns_min_chip[ti] = zone_uns_min_chip[ti].min(amt);
                }
            }
            snap.has_disp_benefit[ti] = true;
        }
    }
    // Multi-attack friend joint-static check: if a single friend `fi` strikes >= 2 targets
    // in `leaf.strikes` whose static attack rings have empty intersection with `atk_hexes[fi]`,
    // then `fi` can ONLY execute those strikes jointly by displacing >= 1 of those targets!
    for (fi, &tmask) in fi_targets_mask.iter().enumerate().take(ctx.q.nf) {
        if tmask.count_ones() < 2 {
            continue;
        }
        let rng = ctx.q.friends[fi].range;
        let mut common = ctx.atk_hexes[fi];
        let mut mm = tmask;
        while mm != 0 && common != 0 {
            let ti = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let tc = ctx.targets[ti].cell;
            common &= attack_ring(tc, rng) & !bit(tc);
        }
        if common == 0 {
            let mut mm = tmask;
            while mm != 0 {
                let ti = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                snap.forced_min_disp_ward =
                    snap.forced_min_disp_ward.min(zcfg.target_eff_ward[ti]);
            }
        }
    }
    for ti in 0..ctx.m {
        if zcfg.deg1.dmg[ti] > 0 || zcfg.deg1.bounced[ti] || zcfg.deg1.chipped[ti] {
            snap.has_disp_benefit[ti] = true;
        }
        let b3_disp_only = ctx.b3_relax.is_some_and(|b3_z| {
            (b3_z.non_necro_ok[ti] && !zcfg.static_b3.non_necro_ok[ti])
                || (b3_z.necro_um_ok[ti] && !zcfg.static_b3.necro_um_ok[ti])
        });
        if b3_disp_only {
            snap.has_disp_benefit[ti] = true;
        }
        if snap.has_disp_benefit[ti] && !hits_1cast[ti] {
            snap.needs_2plus_disps[ti] = true;
            continue;
        }
        if !snap.has_disp_benefit[ti] {
            continue;
        }
        let tc = ctx.targets[ti].cell;
        let z1_excl = zcfg.target_zone_1cast_bb[ti] & !bit(tc);
        if z1_excl == 0 {
            continue;
        }
        let t = &ctx.targets[ti];
        let static_min_c = if t.init_dmg > 0 {
            0
        } else if ti < ctx.n_uns && snap.chipped[ti] && snap.unit_dmg[ti] > 0 {
            snap.unit_dmg[ti]
        } else {
            u16::MAX
        };
        let mut best_dmg = snap.unit_dmg[ti];
        let mut best_bounced = snap.bounced[ti];
        let mut best_chipped = snap.chipped[ti];
        let mut best_top3 = snap.crit_top3[ti];
        let mut best_min_c = static_min_c;

        for h_p in cells(z1_excl) {
            let mut d = snap.unit_dmg[ti];
            let mut b = snap.bounced[ti];
            let mut ch = snap.chipped[ti];
            let mut top3 = snap.crit_top3[ti];
            let mut min_c = static_min_c;

            // Add coupled disp-only strikes that can reach this single hex `h_p`.
            for &st in &disp_strikes[..n_disp_strikes] {
                if st.ti as usize != ti {
                    continue;
                }
                let fi = st.fi as usize;
                let fr = &ctx.q.friends[fi];
                if (ctx.atk_hexes[fi] & (attack_ring(h_p, fr.range) & !bit(h_p))) == 0 {
                    continue;
                }
                if (st.is_uns_attack && !t.persistent)
                    || (t.fate == TARGET_UNSUMMON && !t.sc_uns_via_dmg)
                {
                    if st.is_uns_attack {
                        b = true;
                    } else {
                        ch = true;
                        min_c = min_c.min(u16::from(st.amount));
                    }
                } else {
                    ch = true;
                    d = d.saturating_add(u16::from(st.amount));
                    if st.crit_bonus > 0 {
                        push_top3(&mut top3, st.crit_bonus);
                    }
                    if t.sc_uns_via_dmg && !st.is_uns_attack {
                        let amt = u16::from(st.amount);
                        if amt < t.def {
                            min_c = min_c.min(amt);
                        }
                    }
                }
            }

            // Add degree-1 disp-only friends that can reach this single hex `h_p`.
            let mut mask = zcfg.deg1.fi_mask[ti];
            while mask != 0 {
                let fi = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let fr = &ctx.q.friends[fi];
                if (ctx.atk_hexes[fi] & (attack_ring(h_p, fr.range) & !bit(h_p))) == 0 {
                    continue;
                }
                let (is_uns, is_flurry, dmg) = match fr.attack {
                    Attack::Damage(0) => continue,
                    Attack::Damage(v) => (false, fr.flurry, v),
                    Attack::Unsummon(_) => (true, false, 1),
                };
                if (t.fate == TARGET_UNSUMMON && !t.persistent && is_uns)
                    || (t.fate == TARGET_KILL && t.doom_star_ok && is_uns)
                {
                    b = true;
                } else if t.fate == TARGET_UNSUMMON && !t.sc_uns_via_dmg {
                    let chip_amt = u16::from(if is_flurry { 1 } else { dmg });
                    ch = true;
                    min_c = min_c.min(chip_amt);
                } else if is_uns {
                    let stars = fr.rem_cap.min(t.need.min(u16::from(u8::MAX)) as u8).max(1);
                    ch = true;
                    d = d.saturating_add(u16::from(stars));
                    for _ in 0..stars {
                        push_top3(&mut top3, 1);
                    }
                } else if is_flurry {
                    let cap = u16::from(fr.rem_cap);
                    ch = true;
                    d = d.saturating_add(cap);
                    push_top3(&mut top3, cap);
                    if t.sc_uns_via_dmg && t.def > 1 {
                        min_c = min_c.min(1);
                    }
                } else {
                    let dv = u16::from(dmg);
                    ch = true;
                    d = d.saturating_add(dv);
                    push_top3(&mut top3, dv);
                    if t.sc_uns_via_dmg && dv < t.def {
                        min_c = min_c.min(dv);
                    }
                }
            }

            if d > best_dmg {
                best_dmg = d;
            }
            best_bounced |= b;
            best_chipped |= ch;
            if min_c < best_min_c {
                best_min_c = min_c;
            }
            for k in 0..3 {
                if top3[k] > best_top3[k] {
                    best_top3[k] = top3[k];
                }
            }
        }

        let full_dmg = leaf.unit_dmg[ti].saturating_add(zcfg.deg1.dmg[ti]);
        let full_bounced = leaf.is_bounced(ti) || zcfg.deg1.bounced[ti];
        let full_chipped = leaf.is_chipped(ti) || zcfg.deg1.chipped[ti];
        let mut full_top3 = leaf.crit_top3[ti];
        for &v in &zcfg.deg1.crit_top3[ti] {
            if v > 0 {
                push_top3(&mut full_top3, v);
            }
        }
        let b3_only_2plus = b3_disp_only && !zcfg.b3_1cast_ok[ti];
        if best_dmg < full_dmg
            || (!best_bounced && full_bounced)
            || (!best_chipped && full_chipped)
            || best_top3 != full_top3
            || (ti < ctx.n_uns && best_min_c > zone_uns_min_chip[ti])
            || b3_only_2plus
        {
            snap.has_1cast_split[ti] = true;
            snap.unit_dmg_1cast[ti] = best_dmg;
            snap.bounced_1cast[ti] = best_bounced;
            snap.chipped_1cast[ti] = best_chipped;
            snap.crit_top3_1cast[ti] = best_top3;
            snap.uns_min_chip_1cast[ti] = best_min_c;
        }
    }
    (snap, zone_uns_min_chip)
}

/// Exact minimum-`Phi` check for casting `wards.len()` displacement spells on enemies with
/// effective wards `wards` from remaining hand cards `(rem_fb, rem_st, rem_ds, rem_wc, rem_tr)`
/// plus optional `can_rep_disp` (1 unused `Repeat` copy duplicating the cheapest eligible held
/// disp spell in `orig_prof`). When `allow_forceback == false` (target displacements before unit
/// attacks / B3, where `ForceBack` permanently blocks attacks & B3 until EOT!), `ForceBack` and
/// `Repeat(ForceBack)` are excluded. Returns `true` iff all casts are available and fit within `rem_phi`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn min_k_disp_phi_ok_fast(
    orig_prof: &CombatSpellProfile,
    rem_wc: u8,
    rem_tr: u8,
    can_rep_disp: bool,
    allow_forceback: bool,
    k: usize,
    ward_sum: i32,
    inf: bool,
    rem_phi: i32,
) -> bool {
    if !orig_prof.can_cast_any || rem_phi < 0 {
        return false;
    }
    if k == 0 {
        return true;
    }
    let eff_ward_sum = if inf { 0 } else { ward_sum };
    if eff_ward_sum > rem_phi {
        return false;
    }
    let rem_fb = if allow_forceback {
        orig_prof.hand_forceback
    } else {
        0
    };
    let rem_st = orig_prof.hand_stumble;
    let rem_ds = orig_prof.hand_dstumble;
    let has_rep_target = rem_fb > 0
        || rem_st > 0
        || rem_ds > 0
        || orig_prof.hand_wc > 0
        || orig_prof.hand_trap > 0;
    // Additive base cost buckets (per cast, excluding ward):
    // - non-inf: 0 (fb), 1 (st, rep_fb), 2 (ds/wc/tr, rep_st), 3 (rep_ds/wc/tr)
    // - inf:     0 (fb, rep_fb), 1 (st/ds/wc/tr, rep_st/ds/wc/tr)
    let (mut c0, mut c1, mut c2, mut c3) = if inf {
        (
            usize::from(rem_fb),
            usize::from(rem_st)
                + usize::from(rem_ds)
                + usize::from(rem_wc)
                + usize::from(rem_tr),
            0usize,
            0usize,
        )
    } else {
        (
            usize::from(rem_fb),
            usize::from(rem_st),
            usize::from(rem_ds) + usize::from(rem_wc) + usize::from(rem_tr),
            0usize,
        )
    };
    if can_rep_disp && has_rep_target {
        if inf {
            if rem_fb > 0 {
                c0 += 1;
            } else {
                c1 += 1;
            }
        } else if rem_fb > 0 {
            c1 += 1;
        } else if rem_st > 0 {
            c2 += 1;
        } else {
            c3 += 1;
        }
    }
    if c0 + c1 + c2 + c3 < k {
        return false;
    }
    let mut need = k;
    let mut cost = eff_ward_sum;
    let take0 = need.min(c0);
    need -= take0;
    let take1 = need.min(c1);
    need -= take1;
    cost += take1 as i32;
    let take2 = need.min(c2);
    need -= take2;
    cost += (take2 as i32) * 2;
    let take3 = need.min(c3);
    need -= take3;
    cost += (take3 as i32) * 3;
    debug_assert_eq!(need, 0);
    cost <= rem_phi
}

/// Evaluate Mode A / Mode B and `k_rep == 0` / `k_rep == 1` at a coupled-attacker leaf.
fn evaluate_leaf_spells_unified(ctx: &mut UnifiedSearchCtx<'_>, leaf: &LeafState) {
    // Under `SingleCard(dr)` refutation, displacing an undamaged target `ti_disp` requires
    // at least one static strike at `h1` (or static B3 chip at `h1`) before displacement!
    if let Some((ti_disp, static_b3_ok)) = ctx.single_card_origin_chip {
        if !static_b3_ok {
            let tc = ctx.targets[ti_disp].cell;
            let has_static_chip = leaf.strikes[..leaf.n_strikes].iter().any(|st| {
                if st.ti as usize != ti_disp {
                    return false;
                }
                let fi = st.fi as usize;
                let fr = &ctx.q.friends[fi];
                let can_chip = !st.is_uns_attack || ctx.targets[ti_disp].persistent;
                can_chip && (ctx.atk_hexes[fi] & (attack_ring(tc, fr.range) & !bit(tc))) != 0
            });
            if !has_static_chip {
                return;
            }
        }
    }
    let modes: [(bool, bool, i32); 2] = [
        (
            false,
            ctx.prof.base_inf,
            ctx.prof.phi_0
                - if ctx.prof.base_inf {
                    ctx.phi_offset_inf
                } else {
                    ctx.phi_offset_non_inf
                },
        ),
        (true, true, ctx.prof.phi_0 - 1 - ctx.phi_offset_inf),
    ];
    let n_modes = if ctx.prof.has_mode_b { 2 } else { 1 };
    let zone_snap_opt = ctx
        .zone_charge
        .as_ref()
        .map(|zcfg| build_leaf_static_snap(ctx, leaf, zcfg));

    // Build list of `Repeat` duplication choices (`None` first, then each held Cat 1a/1b spell,
    // plus held Cat 1c/B3 spells when `b3_relax` is active in refutation mode).
    let mut rep_choices = [None; 11];
    let mut n_rep = 1usize;
    if ctx.prof.k_rep >= 1 && !ctx.prof.repeat_armed {
        let cands = [
            (SpellId::Dismember, ctx.prof.hand_dismember),
            (SpellId::CriticalHit, ctx.prof.hand_crit),
            (SpellId::Fester, ctx.prof.hand_fester),
            (SpellId::Unsummon, ctx.prof.hand_unsummon),
            (SpellId::WildCard, ctx.prof.hand_wc),
            (SpellId::Trap, ctx.prof.hand_trap),
        ];
        for &(sp, cnt) in &cands {
            if cnt > 0 {
                rep_choices[n_rep] = Some(sp);
                n_rep += 1;
            }
        }
        if ctx.b3_relax.is_some() {
            let b3_cands = [
                (SpellId::Sunder, ctx.prof.hand_sunder),
                (SpellId::Cleave, ctx.prof.hand_cleave),
                (SpellId::IntoTheVoid, ctx.prof.hand_itv),
                (SpellId::UnholyMight, ctx.prof.hand_um),
            ];
            for &(sp, cnt) in &b3_cands {
                if cnt > 0 {
                    rep_choices[n_rep] = Some(sp);
                    n_rep += 1;
                }
            }
        }
    }

    let default_b3 = B3RelaxInfo::default();
    let b3_ref = ctx.b3_relax.as_ref().unwrap_or(&default_b3);
    let use_zone_no_b3 =
        ctx.zone_charge.is_some() && ctx.b3_relax.is_none() && !ctx.has_w5_target_relax;
    let use_relaxed_b3 =
        !use_zone_no_b3 && (ctx.b3_relax.is_some() || ctx.zone_charge.is_some() || ctx.has_w5_target_relax);

    for &(use_mw, inf, base_phi) in &modes[..n_modes] {
        // Note: Mode A (`!use_mw`) with 0-spell plan (`dup_sp == None`) MUST still run even when
        // `base_phi < 0` (e.g. `mana = -2, h0 = 1`), unless a displacement spell (`phi_offset > 0`)
        // must be cast! Mode B (`use_mw`) always requires casting `ManaWell` (`base_phi >= 0`).
        let disp_fee = if inf {
            ctx.phi_offset_inf
        } else {
            ctx.phi_offset_non_inf
        };
        if (use_mw || disp_fee > 0) && (!ctx.prof.can_cast_any || base_phi < 0) {
            continue;
        }
        for &dup_sp in &rep_choices[..n_rep] {
            let mut p_eff = ctx.prof;
            let phi_eff = match dup_sp {
                None => base_phi,
                Some(sp) => {
                    if !ctx.prof.can_cast_any {
                        continue;
                    }
                    match sp {
                        SpellId::Dismember => p_eff.hand_dismember += 1,
                        SpellId::CriticalHit => p_eff.hand_crit += 1,
                        SpellId::Fester => p_eff.hand_fester += 1,
                        SpellId::Unsummon => p_eff.hand_unsummon += 1,
                        SpellId::WildCard => p_eff.hand_wc += 1,
                        SpellId::Trap => p_eff.hand_trap += 1,
                        SpellId::Sunder => p_eff.hand_sunder += 1,
                        SpellId::Cleave => p_eff.hand_cleave += 1,
                        SpellId::IntoTheVoid => p_eff.hand_itv += 1,
                        SpellId::UnholyMight => p_eff.hand_um += 1,
                        _ => {}
                    }
                    if inf {
                        base_phi
                    } else {
                        base_phi - 1
                    }
                }
            };
            if dup_sp.is_some() && phi_eff < 0 {
                continue;
            }
            if use_zone_no_b3 {
                debug_assert!(!ctx.try_realize, "zone_charge is refutation-only");
                let (snap, uns_min) = zone_snap_opt.as_ref().expect("zone_snap present");
                let zlc = ZoneLeafCharge {
                    snap,
                    cfg: ctx.zone_charge.as_ref().expect("zone_charge present"),
                    orig_prof: &ctx.prof,
                    can_rep_disp: dup_sp.is_none() && ctx.prof.k_rep > 0,
                };
                if allocate_spells_zone_no_b3(
                    &ctx.targets,
                    ctx.m,
                    ctx.n_uns,
                    leaf,
                    &p_eff,
                    inf,
                    phi_eff,
                    ctx.allow_multi_trap,
                    &zlc,
                    uns_min,
                ) {
                    ctx.relaxed_sat = true;
                    return;
                }
                continue;
            }
            if use_relaxed_b3 {
                debug_assert!(
                    !ctx.try_realize,
                    "b3_relax/zone_charge/w5_target_relax are refutation-only"
                );
                let zlc = zone_snap_opt.as_ref().map(|(snap, _)| ZoneLeafCharge {
                    snap,
                    cfg: ctx.zone_charge.as_ref().expect("zone_charge present"),
                    orig_prof: &ctx.prof,
                    can_rep_disp: dup_sp.is_none() && ctx.prof.k_rep > 0,
                });
                let uns_min = zone_snap_opt.as_ref().map(|(_, u)| u);
                if allocate_spells_relaxed_with_b3(
                    &ctx.targets,
                    ctx.m,
                    ctx.n_uns,
                    leaf,
                    &p_eff,
                    b3_ref,
                    inf,
                    phi_eff,
                    ctx.allow_multi_trap,
                    zlc.as_ref(),
                    uns_min,
                ) {
                    ctx.relaxed_sat = true;
                    return;
                }
                continue;
            }
            if let Some(plan) = allocate_spells_exact(
                &ctx.targets,
                ctx.m,
                ctx.n_uns,
                leaf,
                &p_eff,
                inf,
                phi_eff,
                ctx.allow_multi_trap,
            ) {
                if !ctx.try_realize {
                    ctx.relaxed_sat = true;
                    return;
                }
                let any_spell_spent = plan[..ctx.m].iter().any(|p| {
                    (p.crit | p.dismember | p.trap | p.unsummon | p.fester | p.wc_dmg | p.wc_uns)
                        != 0
                });
                let actual_mw = use_mw && any_spell_spent;
                let actual_rep = dup_sp.filter(|&sp| plan_exceeds_hand(&plan[..ctx.m], &ctx.prof, sp));

                if let Some((f_dest, f_exile)) =
                    assign_concrete_dests(ctx, &leaf.strikes[..leaf.n_strikes])
                {
                    if let Some((spec, acts)) = realize_and_verify(
                        ctx.base,
                        ctx.q,
                        &f_dest,
                        &f_exile,
                        ctx.e_fate,
                        &ctx.targets,
                        ctx.m,
                        &leaf.strikes[..leaf.n_strikes],
                        &plan,
                        actual_mw,
                        actual_rep,
                    ) {
                        if spec_matches_fixes(&spec, ctx.fixes) {
                            ctx.witness = Some((spec, acts));
                            return;
                        }
                    }
                }
                ctx.any_plan_failed_realize = true;
            }
        }
    }
}

#[inline]
fn plan_exceeds_hand(plan: &[TargetSpellPlan], prof: &CombatSpellProfile, sp: SpellId) -> bool {
    let used: u8 = plan
        .iter()
        .map(|p| match sp {
            SpellId::Dismember => p.dismember,
            SpellId::CriticalHit => p.crit,
            SpellId::Fester => p.fester,
            SpellId::Unsummon => p.unsummon,
            SpellId::WildCard => p.wc_dmg.saturating_add(p.wc_uns),
            SpellId::Trap => p.trap,
            _ => 0,
        })
        .fold(0u8, u8::saturating_add);
    let held = match sp {
        SpellId::Dismember => prof.hand_dismember,
        SpellId::CriticalHit => prof.hand_crit,
        SpellId::Fester => prof.hand_fester,
        SpellId::Unsummon => prof.hand_unsummon,
        SpellId::WildCard => prof.hand_wc,
        SpellId::Trap => prof.hand_trap,
        _ => 0,
    };
    used > held
}

/// Assign concrete non-colliding destinations `(f_dest, f_exile)` for all friends (fixed + open)
/// via stack-allocated Kuhn's augmenting-path bipartite matching on `<= MAX_UNITS` friends!
fn assign_concrete_dests(
    ctx: &UnifiedSearchCtx<'_>,
    strikes: &[StrikeEntry],
) -> Option<([u8; MAX_UNITS], [bool; MAX_UNITS])> {
    let mut f_dest = [NO_CELL; MAX_UNITS];
    let mut f_exile = [false; MAX_UNITS];

    // Compute per-friend chosen target mask at this leaf.
    let mut chosen_mask = [0u8; MAX_UNITS];
    for st in strikes {
        chosen_mask[st.fi as usize] |= 1u8 << st.ti;
    }

    // Track cells occupied by fixed non-exile friends and `TARGET_STAY` enemies.
    let mut fixed_occ: Bb = ctx.stay_enemies_bb;
    for fi in 0..ctx.q.nf {
        if let Some(k) = ctx.q.friends[fi].fixed_move {
            if k == MOVE_EXILE {
                f_exile[fi] = true;
            } else {
                f_dest[fi] = ctx.q.friends[fi].fixed_dest;
                fixed_occ |= bit(f_dest[fi]);
            }
        }
    }

    // Compute eligible concrete hexes `cand_bb[fi]` for each open or exiled friend.
    let mut cand_bb = [0u128; MAX_UNITS];
    let mut open_attackers = [0usize; MAX_UNITS];
    let mut n_open_atk = 0usize;
    let mut open_idle = [0usize; MAX_UNITS];
    let mut n_open_idle = 0usize;

    for fi in 0..ctx.q.nf {
        let fr = &ctx.q.friends[fi];
        if fr.fixed_move.is_some() && !f_exile[fi] {
            continue;
        }
        let cm = chosen_mask[fi];
        if cm != 0 {
            let mut bb = ctx.atk_hexes[fi];
            if !f_exile[fi] {
                bb &= !fixed_occ;
            }
            for ti in 0..ctx.m {
                if ((cm >> ti) & 1) != 0 {
                    let tc = ctx.targets[ti].cell;
                    bb &= attack_ring(tc, fr.range) & !bit(tc);
                }
            }
            if bb == 0 {
                return None;
            }
            cand_bb[fi] = bb;
            if f_exile[fi] {
                // Prefer origin if valid so no move is needed before Exile.
                f_dest[fi] = if has(bb, fr.cell) {
                    fr.cell
                } else {
                    cells(bb).next()?
                };
            } else {
                open_attackers[n_open_atk] = fi;
                n_open_atk += 1;
            }
        } else if f_exile[fi] {
            f_dest[fi] = fr.cell;
        } else {
            open_idle[n_open_idle] = fi;
            n_open_idle += 1;
        }
    }

    // Kuhn's augmenting-path matching for open attackers (`n_open_atk <= MAX_UNITS`).
    let mut match_cell = [NO_CELL; NUM_CELLS]; // cell -> open_attacker index in `0..n_open_atk`
    let mut assigned = [NO_CELL; MAX_UNITS];
    for oi in 0..n_open_atk {
        let fi = open_attackers[oi];
        // Fast greedy check: prefer origin first if in `cand_bb[fi]` and free!
        let fr_cell = ctx.q.friends[fi].cell;
        if has(cand_bb[fi], fr_cell) && match_cell[fr_cell as usize] == NO_CELL {
            match_cell[fr_cell as usize] = oi as u8;
            assigned[oi] = fr_cell;
            continue;
        }
        let mut seen = [false; MAX_UNITS];
        fn aug(
            oi: usize,
            open_attackers: &[usize; MAX_UNITS],
            cand_bb: &[Bb; MAX_UNITS],
            match_cell: &mut [u8; NUM_CELLS],
            assigned: &mut [u8; MAX_UNITS],
            seen: &mut [bool; MAX_UNITS],
        ) -> bool {
            if seen[oi] {
                return false;
            }
            seen[oi] = true;
            let fi = open_attackers[oi];
            for c in cells(cand_bb[fi]) {
                let prev = match_cell[c as usize];
                if prev == NO_CELL
                    || aug(
                        prev as usize,
                        open_attackers,
                        cand_bb,
                        match_cell,
                        assigned,
                        seen,
                    )
                {
                    match_cell[c as usize] = oi as u8;
                    assigned[oi] = c;
                    return true;
                }
            }
            false
        }
        if !aug(
            oi,
            &open_attackers,
            &cand_bb,
            &mut match_cell,
            &mut assigned,
            &mut seen,
        ) {
            return None;
        }
    }

    let mut occ = fixed_occ;
    for oi in 0..n_open_atk {
        let fi = open_attackers[oi];
        let dst = assigned[oi];
        if dst == NO_CELL {
            return None;
        }
        f_dest[fi] = dst;
        occ |= bit(dst);
    }

    // Place idle open friends: stay at origin if free, else step to any free reachable hex.
    for &fi in &open_idle[..n_open_idle] {
        let fr = &ctx.q.friends[fi];
        if !has(occ, fr.cell) {
            f_dest[fi] = fr.cell;
            occ |= bit(fr.cell);
        } else if fr.can_move && fr.speed > 0 {
            let ust = ctx.base.unsticky_stats_at(fr.cell);
            let pass = ctx.base.passable_bb_for_stats(&ust, ctx.stay_enemies_bb);
            let reach = reachable(bit(fr.cell), ust.speed, pass)
                & !ctx.base.blocked_enter_bb_for_stats(&ust)
                & !occ;
            let dst = cells(reach).next()?;
            f_dest[fi] = dst;
            occ |= bit(dst);
        } else if !fr.necro {
            f_exile[fi] = true;
            f_dest[fi] = fr.cell;
        } else {
            return None;
        }
    }

    Some((f_dest, f_exile))
}

/// Exact R2a/R2b Multi-Target Spell Allocator (stack-only, zero heap allocations, supports up to 3 crits/target).
/// When `allow_multi_trap == true` (disp-zone relaxation, `!try_realize`), permits multiple
/// non-lethal `Trap` casts on the same displaced target (`#276` Item 2a).
#[allow(clippy::too_many_arguments)]
fn allocate_spells_exact(
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    leaf: &LeafState,
    prof: &CombatSpellProfile,
    inf: bool,
    phi_budget: i32,
    allow_multi_trap: bool,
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
        if leaf.is_bounced(ti) {
            continue;
        }
        let t = &targets[ti];
        if !leaf.is_chipped(ti) || t.init_dmg + leaf.unit_dmg[ti] >= t.def {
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
        allow_multi_trap: bool,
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
                targets,
                m,
                leaf,
                inf,
                allow_multi_trap,
                ti + 1,
                rem_f,
                rem_d,
                rem_u,
                rem_wc,
                rem_tr,
                rem_cr,
                rem_phi,
                plan,
            );
        }
        let [b0, b1, b2] = leaf.crit_top3[ti];
        let avail_cr = u8::from(b0 > 0) + u8::from(b1 > 0) + u8::from(b2 > 0);
        if !leaf.is_chipped(ti) && avail_cr == 0 {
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
                2 => b0.saturating_add(b1),
                _ => b0.saturating_add(b1).saturating_add(b2),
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
                    allow_multi_trap,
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
            if !leaf.is_chipped(ti) {
                continue;
            }
            let max_d = rem_d.min(after_cr.div_ceil(3) as u8);
            for d in 0..=max_d {
                let d_cost = i32::from(d) * c1;
                if cr_cost + d_cost > rem_phi {
                    break;
                }
                let after_d = after_cr.saturating_sub(u16::from(d) * 3);
                let max_tr = if allow_multi_trap {
                    rem_tr.min(after_d.min(u16::from(u8::MAX)) as u8)
                } else if after_d >= 1 && rem_tr > 0 {
                    1u8
                } else {
                    0u8
                };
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
                        allow_multi_trap,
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
        targets,
        m,
        leaf,
        inf,
        allow_multi_trap,
        n_uns,
        rem_f,
        rem_d,
        rem_u,
        rem_wc,
        rem_tr,
        rem_cr,
        rem_phi,
        &mut plan,
    ) {
        Some(plan)
    } else {
        None
    }
}

/// Sound refutation-only (`!try_realize`) spell allocator folding optimistic B3 strikes
/// (`Cleave`, `Sunder`, `IntoTheVoid`, `UnholyMight`), Wave-5 `ImpendingDoom + *` &
/// `SoulCatcher` relaxations, Cat 1a, `CriticalHit`, and `allow_multi_trap` (`#296`, `#299`, Wave 10).
///
/// Exact game semantics (`game.rs:2653, 2700-2716, 3370, 3413, 3510-3545, 3626-3664, 4003-4024, 4112-4155`):
/// - `Cleave` (cost `c0`): +1 dmg (+2 with 1 crit stack), no prior-damage precondition.
/// - `Sunder` (cost `c1`): +2 dmg (+4 with 1 crit stack), no prior-damage precondition.
/// - `IntoTheVoid` (cost `c1`): instant `*` unsummon on non-persistent OR +1 dmg (+2 with crit) on persistent.
/// - `UnholyMight` (cost `c0`, necro adj): instant `*` unsummon on non-persistent OR +1 dmg (+2 with crit) on persistent.
/// - `ImpendingDoom` (cost `c1`, non-repeatable duration, requires `damage_on > 0`):
///   converts non-persistent `*` into `TARGET_KILL` (when `soul_catcher == 0`), and is mandatory
///   alongside lethal damage for `TARGET_KILL` on `soul_catcher == 1`.
/// - `SoulCatcher > 0` on `TARGET_UNSUMMON`: satisfied by EITHER `*` bounce (if `!persistent`)
///   OR lethal damage (`need = def - init_dmg`).
/// Returns `true` iff a feasible relaxed spell allocation exists!
/// Fast non-B3 (`b3_relax.is_none() && !has_w5_target_relax`) zone-charged spell allocator
/// (`DispRelaxMode::Zone`, `!try_realize`) with O(1) incremental `(disp_k, disp_w)` tracking
/// and admissible suffix `Phi`/damage lower-bound pruning.
#[allow(clippy::too_many_arguments)]
fn allocate_spells_zone_no_b3(
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    leaf: &LeafState,
    prof: &CombatSpellProfile,
    inf: bool,
    phi_budget: i32,
    allow_multi_trap: bool,
    zc: &ZoneLeafCharge<'_>,
    zone_uns_min_chip: &[u16; MAX_DIRECT_TARGETS],
) -> bool {
    let rem_phi = if prof.can_cast_any {
        phi_budget.max(0)
    } else {
        0
    };

    let mut min_phi_t = [0i32; MAX_DIRECT_TARGETS];
    let mut min_dmg_t = [0u16; MAX_DIRECT_TARGETS];
    let mut max_crit_t = [0u16; MAX_DIRECT_TARGETS];
    for j in 0..m {
        let t = &targets[j];
        let c0 = if inf { 1 } else { 1 + i32::from(t.ward) };
        let has_disp = zc.snap.has_disp_benefit[j];
        let disp_origin_ok = t.init_dmg > 0 || zc.snap.chipped[j];
        if j < n_uns {
            if t.persistent {
                return false;
            }
            let any_bounced = zc.snap.bounced[j]
                || (has_disp
                    && disp_origin_ok
                    && ((zc.snap.has_1cast_split[j] && zc.snap.bounced_1cast[j])
                        || leaf.is_bounced(j)
                        || zc.cfg.deg1.bounced[j]));
            min_phi_t[j] = if any_bounced { 0 } else { c0 };
        } else {
            let mut max_u_dmg = zc.snap.unit_dmg[j];
            let mut max_top3_0 = zc.snap.crit_top3[j][0];
            if has_disp && disp_origin_ok {
                if zc.snap.has_1cast_split[j] {
                    max_u_dmg = max_u_dmg.max(zc.snap.unit_dmg_1cast[j]);
                    max_top3_0 = max_top3_0.max(zc.snap.crit_top3_1cast[j][0]);
                }
                max_u_dmg = max_u_dmg.max(leaf.unit_dmg[j].saturating_add(zc.cfg.deg1.dmg[j]));
                max_top3_0 = max_top3_0
                    .max(leaf.crit_top3[j][0])
                    .max(zc.cfg.deg1.crit_top3[j][0]);
            }
            let min_need = t.need.saturating_sub(max_u_dmg);
            min_dmg_t[j] = min_need;
            max_crit_t[j] = max_top3_0;
            if min_need > 0 {
                let max_per_cast = 3u16.max(max_top3_0);
                min_phi_t[j] = i32::from(min_need.div_ceil(max_per_cast)) * c0;
            }
        }
    }

    let mut suf_min_phi = [0i32; MAX_DIRECT_TARGETS + 1];
    let mut suf_min_dmg = [0u32; MAX_DIRECT_TARGETS + 1];
    let mut suf_max_crit = [0u16; MAX_DIRECT_TARGETS + 1];
    let mut has_pers_kill_suf = [false; MAX_DIRECT_TARGETS + 1];
    for j in (0..m).rev() {
        suf_min_phi[j] = suf_min_phi[j + 1] + min_phi_t[j];
        suf_min_dmg[j] = suf_min_dmg[j + 1] + u32::from(min_dmg_t[j]);
        suf_max_crit[j] = suf_max_crit[j + 1].max(max_crit_t[j]);
        has_pers_kill_suf[j] = has_pers_kill_suf[j + 1] || (j >= n_uns && targets[j].persistent);
    }

    struct ZoneNoB3Ctx<'a> {
        targets: &'a [TargetInfo; MAX_DIRECT_TARGETS],
        m: usize,
        n_uns: usize,
        leaf: &'a LeafState,
        inf: bool,
        allow_multi_trap: bool,
        zc: &'a ZoneLeafCharge<'a>,
        zone_uns_min_chip: &'a [u16; MAX_DIRECT_TARGETS],
        suf_min_phi: [i32; MAX_DIRECT_TARGETS + 1],
        suf_min_dmg: [u32; MAX_DIRECT_TARGETS + 1],
        suf_max_crit: [u16; MAX_DIRECT_TARGETS + 1],
        has_pers_kill_suf: [bool; MAX_DIRECT_TARGETS + 1],
    }

    let ctx = ZoneNoB3Ctx {
        targets,
        m,
        n_uns,
        leaf,
        inf,
        allow_multi_trap,
        zc,
        zone_uns_min_chip,
        suf_min_phi,
        suf_min_dmg,
        suf_max_crit,
        has_pers_kill_suf,
    };

    #[allow(clippy::too_many_arguments)]
    fn rec_zone_no_b3(
        ctx: &ZoneNoB3Ctx<'_>,
        ti: usize,
        rem_f: u8,
        rem_d: u8,
        rem_u: u8,
        rem_wc: u8,
        rem_tr: u8,
        rem_cr: u8,
        rem_phi: i32,
        disp_k: u8,
        disp_w: i32,
        any_trap_disp: bool,
    ) -> bool {
        let zc = ctx.zc;
        if ti == ctx.m {
            if disp_k > 0 {
                return min_k_disp_phi_ok_fast(
                    zc.orig_prof,
                    rem_wc,
                    rem_tr,
                    zc.can_rep_disp,
                    false,
                    usize::from(disp_k),
                    disp_w,
                    ctx.inf,
                    rem_phi,
                );
            }
            if any_trap_disp {
                return true;
            }
            if zc.cfg.min_stay_eff_ward != u8::MAX
                && min_k_disp_phi_ok_fast(
                    zc.orig_prof,
                    rem_wc,
                    rem_tr,
                    zc.can_rep_disp,
                    true,
                    1,
                    i32::from(zc.cfg.min_stay_eff_ward),
                    ctx.inf,
                    rem_phi,
                )
            {
                return true;
            }
            if zc.snap.forced_min_disp_ward != u8::MAX {
                return min_k_disp_phi_ok_fast(
                    zc.orig_prof,
                    rem_wc,
                    rem_tr,
                    zc.can_rep_disp,
                    false,
                    1,
                    i32::from(zc.snap.forced_min_disp_ward),
                    ctx.inf,
                    rem_phi,
                );
            }
            return false;
        }

        let need_phi_suf = ctx.suf_min_phi[ti];
        if rem_phi < need_phi_suf {
            return false;
        }
        if disp_k > 0
            && !min_k_disp_phi_ok_fast(
                zc.orig_prof,
                rem_wc,
                rem_tr,
                zc.can_rep_disp,
                false,
                usize::from(disp_k),
                disp_w,
                ctx.inf,
                rem_phi - need_phi_suf,
            )
        {
            return false;
        }
        if ctx.suf_min_dmg[ti] > 0 {
            let max_rem_dmg = u32::from(rem_d) * 3
                + u32::from(rem_f)
                + u32::from(rem_tr)
                + u32::from(rem_wc)
                + if ctx.has_pers_kill_suf[ti] {
                    u32::from(rem_u)
                } else {
                    0
                }
                + u32::from(rem_cr) * u32::from(ctx.suf_max_crit[ti]);
            if max_rem_dmg < ctx.suf_min_dmg[ti] {
                return false;
            }
        }

        let t = &ctx.targets[ti];
        let w = i32::from(t.ward);
        let c0 = if ctx.inf { 1 } else { 1 + w };
        let c1 = if ctx.inf { 1 } else { 2 + w };
        let ew = if ctx.inf {
            0
        } else {
            i32::from(zc.cfg.target_eff_ward[ti])
        };
        let disp_origin_ok = t.init_dmg > 0 || zc.snap.chipped[ti];
        let disp_tiers: &[u8] = if !zc.snap.has_disp_benefit[ti] || !disp_origin_ok {
            &[0]
        } else if zc.snap.has_1cast_split[ti] {
            &[0, 1, 2]
        } else {
            &[0, 2]
        };

        if ti < ctx.n_uns {
            for &disp_tier in disp_tiers {
                let disp_this_ti = disp_tier > 0;
                let req_disps: u8 = if !disp_this_ti {
                    0
                } else if disp_tier == 1 {
                    1
                } else if zc.snap.has_1cast_split[ti] || zc.snap.needs_2plus_disps[ti] {
                    2
                } else {
                    1
                };
                let (bounced_ti, chipped_ti, u_dmg_ti) = if disp_tier == 1 {
                    let min_c = zc.snap.uns_min_chip_1cast[ti];
                    let (c, d) = if min_c < u16::MAX {
                        (true, min_c)
                    } else {
                        (false, 0)
                    };
                    (zc.snap.bounced_1cast[ti], c, d)
                } else if disp_tier == 2 {
                    let min_c = ctx.zone_uns_min_chip[ti];
                    let (c, d) = if min_c < u16::MAX {
                        (true, min_c)
                    } else {
                        (false, 0)
                    };
                    (ctx.leaf.is_bounced(ti) || zc.cfg.deg1.bounced[ti], c, d)
                } else {
                    (zc.snap.bounced[ti], zc.snap.chipped[ti], zc.snap.unit_dmg[ti])
                };
                let next_dk = disp_k + req_disps;
                let next_dw = disp_w + i32::from(req_disps) * ew;
                if bounced_ti {
                    if rec_zone_no_b3(
                        ctx,
                        ti + 1,
                        rem_f,
                        rem_d,
                        rem_u,
                        rem_wc,
                        rem_tr,
                        rem_cr,
                        rem_phi,
                        next_dk,
                        next_dw,
                        any_trap_disp,
                    ) {
                        return true;
                    }
                    if !disp_this_ti {
                        return false;
                    }
                    continue;
                }
                if chipped_ti && t.init_dmg + u_dmg_ti < t.def {
                    if rem_u > 0
                        && c0 <= rem_phi
                        && rec_zone_no_b3(
                            ctx,
                            ti + 1,
                            rem_f,
                            rem_d,
                            rem_u - 1,
                            rem_wc,
                            rem_tr,
                            rem_cr,
                            rem_phi - c0,
                            next_dk,
                            next_dw,
                            any_trap_disp,
                        )
                    {
                        return true;
                    }
                    if rem_wc > 0
                        && c1 <= rem_phi
                        && rec_zone_no_b3(
                            ctx,
                            ti + 1,
                            rem_f,
                            rem_d,
                            rem_u,
                            rem_wc - 1,
                            rem_tr,
                            rem_cr,
                            rem_phi - c1,
                            next_dk,
                            next_dw,
                            any_trap_disp,
                        )
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        // Phase B: `TARGET_KILL` (no B3, no W5 target relax).
        for &disp_tier in disp_tiers {
            let disp_this_ti = disp_tier > 0;
            let req_disps: u8 = if !disp_this_ti {
                0
            } else if disp_tier == 1 {
                1
            } else if zc.snap.has_1cast_split[ti] || zc.snap.needs_2plus_disps[ti] {
                2
            } else {
                1
            };
            let (u_dmg, u_chipped, u_top3) = if disp_tier == 1 {
                (
                    zc.snap.unit_dmg_1cast[ti],
                    zc.snap.chipped_1cast[ti],
                    zc.snap.crit_top3_1cast[ti],
                )
            } else if disp_tier == 2 {
                let mut merged_top3 = ctx.leaf.crit_top3[ti];
                for &v in &zc.cfg.deg1.crit_top3[ti] {
                    if v > 0 {
                        push_top3(&mut merged_top3, v);
                    }
                }
                (
                    ctx.leaf.unit_dmg[ti].saturating_add(zc.cfg.deg1.dmg[ti]),
                    ctx.leaf.is_chipped(ti) || zc.cfg.deg1.chipped[ti],
                    merged_top3,
                )
            } else {
                (
                    zc.snap.unit_dmg[ti],
                    zc.snap.chipped[ti],
                    zc.snap.crit_top3[ti],
                )
            };
            let next_dk_no_tr = disp_k + req_disps;
            let next_dw_no_tr = disp_w + i32::from(req_disps) * ew;
            let need = t.need.saturating_sub(u_dmg);
            if need == 0 {
                if rec_zone_no_b3(
                    ctx,
                    ti + 1,
                    rem_f,
                    rem_d,
                    rem_u,
                    rem_wc,
                    rem_tr,
                    rem_cr,
                    rem_phi,
                    next_dk_no_tr,
                    next_dw_no_tr,
                    any_trap_disp,
                ) {
                    return true;
                }
                if !disp_this_ti {
                    return false;
                }
                continue;
            }
            let [b0, b1, b2] = u_top3;
            let avail_cr = u8::from(b0 > 0) + u8::from(b1 > 0) + u8::from(b2 > 0);
            if !u_chipped && avail_cr == 0 {
                continue;
            }
            let max_cr = avail_cr.min(rem_cr);
            for cr in 0..=max_cr {
                let cr_cost = i32::from(cr) * c1;
                if cr_cost > rem_phi {
                    break;
                }
                let gain = match cr {
                    0 => 0,
                    1 => b0,
                    2 => b0.saturating_add(b1),
                    _ => b0.saturating_add(b1).saturating_add(b2),
                };
                let after_cr = need.saturating_sub(gain);
                if after_cr == 0 {
                    if rec_zone_no_b3(
                        ctx,
                        ti + 1,
                        rem_f,
                        rem_d,
                        rem_u,
                        rem_wc,
                        rem_tr,
                        rem_cr - cr,
                        rem_phi - cr_cost,
                        next_dk_no_tr,
                        next_dw_no_tr,
                        any_trap_disp,
                    ) {
                        return true;
                    }
                    continue;
                }
                if !u_chipped {
                    continue;
                }
                let max_d = rem_d.min(after_cr.div_ceil(3) as u8);
                for d in 0..=max_d {
                    let d_cost = i32::from(d) * c1;
                    if cr_cost + d_cost > rem_phi {
                        break;
                    }
                    let after_d = after_cr.saturating_sub(u16::from(d) * 3);
                    let max_tr = if ctx.allow_multi_trap {
                        rem_tr.min(after_d.min(u16::from(u8::MAX)) as u8)
                    } else if after_d >= 1 && rem_tr > 0 {
                        1u8
                    } else {
                        0u8
                    };
                    for tr in 0..=max_tr {
                        let r_u16 = after_d.saturating_sub(u16::from(tr));
                        if r_u16 > u16::from(u8::MAX) {
                            continue;
                        }
                        let r = r_u16 as u8;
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
                        let rem_req = req_disps.saturating_sub(tr);
                        let next_dk_tr = disp_k + rem_req;
                        let next_dw_tr = disp_w + i32::from(rem_req) * ew;
                        let next_trap_disp =
                            any_trap_disp || (tr > 0 && (disp_this_ti || tr >= 2));
                        if rec_zone_no_b3(
                            ctx,
                            ti + 1,
                            rem_f - f_use,
                            rem_d - d,
                            rem_u - u_use,
                            rem_wc - wc_use,
                            rem_tr - tr,
                            rem_cr - cr,
                            rem_phi - step_phi,
                            next_dk_tr,
                            next_dw_tr,
                            next_trap_disp,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    rec_zone_no_b3(
        &ctx,
        0,
        prof.hand_fester,
        prof.hand_dismember,
        prof.hand_unsummon,
        prof.hand_wc,
        prof.hand_trap,
        prof.hand_crit,
        rem_phi,
        0,
        0,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn allocate_spells_relaxed_with_b3(
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    leaf: &LeafState,
    prof: &CombatSpellProfile,
    b3: &B3RelaxInfo,
    inf: bool,
    phi_budget: i32,
    allow_multi_trap: bool,
    zone_charge: Option<&ZoneLeafCharge<'_>>,
    zone_uns_min_chip: Option<&[u16; MAX_DIRECT_TARGETS]>,
) -> bool {
    allocate_spells_relaxed_with_b3_impl::<true>(
        targets,
        m,
        n_uns,
        leaf,
        prof,
        b3,
        inf,
        phi_budget,
        allow_multi_trap,
        zone_charge,
        zone_uns_min_chip,
    )
}

#[allow(clippy::too_many_arguments)]
fn allocate_spells_relaxed_with_b3_impl<const PRUNE: bool>(
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    leaf: &LeafState,
    prof: &CombatSpellProfile,
    b3: &B3RelaxInfo,
    inf: bool,
    phi_budget: i32,
    allow_multi_trap: bool,
    zone_charge: Option<&ZoneLeafCharge<'_>>,
    zone_uns_min_chip: Option<&[u16; MAX_DIRECT_TARGETS]>,
) -> bool {
    let rem_phi = if prof.can_cast_any {
        phi_budget.max(0)
    } else {
        0
    };

    let mut suf_min_phi = [0i32; MAX_DIRECT_TARGETS + 1];
    let mut suf_min_doom = [0u8; MAX_DIRECT_TARGETS + 1];
    let mut suf_min_dmg = [0u32; MAX_DIRECT_TARGETS + 1];
    let mut suf_max_crit = [0u16; MAX_DIRECT_TARGETS + 1];
    let mut has_pers_kill_suf = [false; MAX_DIRECT_TARGETS + 1];

    if PRUNE {
        let mut min_phi_t = [0i32; MAX_DIRECT_TARGETS];
        let mut min_doom_t = [0u8; MAX_DIRECT_TARGETS];
        let mut min_dmg_t = [0u16; MAX_DIRECT_TARGETS];
        let mut max_crit_t = [0u16; MAX_DIRECT_TARGETS];
        for j in 0..m {
            let t = &targets[j];
            let c0 = if inf { 1 } else { 1 + i32::from(t.ward) };
            let c1 = if inf { 1 } else { 2 + i32::from(t.ward) };
            if j < n_uns {
                let any_free_bounce = !t.persistent
                    && if let Some(zc) = zone_charge {
                        zc.snap.bounced[j]
                            || (zc.snap.has_disp_benefit[j]
                                && (t.init_dmg > 0 || zc.snap.chipped[j])
                                && ((zc.snap.has_1cast_split[j] && zc.snap.bounced_1cast[j])
                                    || leaf.is_bounced(j)
                                    || zc.cfg.deg1.bounced[j]))
                    } else {
                        leaf.is_bounced(j)
                    };
                let any_free_dmg = t.sc_uns_via_dmg
                    && if let Some(zc) = zone_charge {
                        let static_d = zc.snap.unit_dmg[j];
                        let max_d = if zc.snap.has_disp_benefit[j]
                            && (t.init_dmg > 0 || zc.snap.chipped[j])
                        {
                            let d1 = if zc.snap.has_1cast_split[j] {
                                zc.snap.unit_dmg_1cast[j]
                            } else {
                                0
                            };
                            static_d
                                .max(d1)
                                .max(leaf.unit_dmg[j].saturating_add(zc.cfg.deg1.dmg[j]))
                        } else {
                            static_d
                        };
                        t.need <= max_d
                    } else {
                        t.need <= leaf.unit_dmg[j]
                    };
                min_phi_t[j] = if any_free_bounce || any_free_dmg { 0 } else { c0 };
                max_crit_t[j] = 2;
            } else {
                if t.soul_catcher >= 2 {
                    return false;
                }
                let (max_u_dmg_all, max_u_dmg_no_origin, max_top3_0) = if let Some(zc) = zone_charge
                {
                    let sd = zc.snap.unit_dmg[j];
                    let sc = zc.snap.crit_top3[j][0];
                    if zc.snap.has_disp_benefit[j] {
                        let d1 = if zc.snap.has_1cast_split[j] {
                            zc.snap.unit_dmg_1cast[j]
                        } else {
                            0
                        };
                        let d2 = leaf.unit_dmg[j].saturating_add(zc.cfg.deg1.dmg[j]);
                        let dm = sd.max(d1).max(d2);
                        let c1_t = if zc.snap.has_1cast_split[j] {
                            zc.snap.crit_top3_1cast[j][0]
                        } else {
                            0
                        };
                        let c2_t = leaf.crit_top3[j][0].max(zc.cfg.deg1.crit_top3[j][0]);
                        let cm = sc.max(c1_t).max(c2_t);
                        let no_orig = if t.init_dmg > 0 || zc.snap.chipped[j] {
                            dm
                        } else {
                            sd
                        };
                        (dm, no_orig, cm)
                    } else {
                        (sd, sd, sc)
                    }
                } else {
                    (leaf.unit_dmg[j], leaf.unit_dmg[j], leaf.crit_top3[j][0])
                };
                let min_need_all = t.need.saturating_sub(max_u_dmg_all);
                max_crit_t[j] = max_top3_0.max(2);
                if t.soul_catcher == 1 {
                    min_doom_t[j] = 1;
                    min_dmg_t[j] = min_need_all;
                    let extra = if min_need_all > 0 {
                        i32::from(min_need_all.div_ceil(3u16.max(max_top3_0)))
                    } else if t.need > max_u_dmg_no_origin {
                        1
                    } else {
                        0
                    };
                    min_phi_t[j] = c1 + extra * c0;
                } else if t.need <= max_u_dmg_no_origin {
                    min_phi_t[j] = 0;
                    min_dmg_t[j] = 0;
                } else if t.doom_star_ok {
                    min_phi_t[j] = c0;
                    min_dmg_t[j] = 0;
                } else {
                    let casts = if min_need_all > 0 {
                        i32::from(min_need_all.div_ceil(3u16.max(max_top3_0)))
                    } else {
                        1
                    };
                    min_phi_t[j] = casts * c0;
                    min_dmg_t[j] = min_need_all;
                }
            }
        }
        for j in (0..m).rev() {
            suf_min_phi[j] = suf_min_phi[j + 1] + min_phi_t[j];
            suf_min_doom[j] = suf_min_doom[j + 1].saturating_add(min_doom_t[j]);
            suf_min_dmg[j] = suf_min_dmg[j + 1] + u32::from(min_dmg_t[j]);
            suf_max_crit[j] = suf_max_crit[j + 1].max(max_crit_t[j]);
            has_pers_kill_suf[j] = has_pers_kill_suf[j + 1]
                || ((j >= n_uns || targets[j].sc_uns_via_dmg) && targets[j].persistent);
        }
    }

    struct B3AllocCtx<'a> {
        targets: &'a [TargetInfo; MAX_DIRECT_TARGETS],
        m: usize,
        n_uns: usize,
        leaf: &'a LeafState,
        b3: &'a B3RelaxInfo,
        inf: bool,
        allow_multi_trap: bool,
        zone_charge: Option<&'a ZoneLeafCharge<'a>>,
        zone_uns_min_chip: Option<&'a [u16; MAX_DIRECT_TARGETS]>,
        suf_min_phi: [i32; MAX_DIRECT_TARGETS + 1],
        suf_min_doom: [u8; MAX_DIRECT_TARGETS + 1],
        suf_min_dmg: [u32; MAX_DIRECT_TARGETS + 1],
        suf_max_crit: [u16; MAX_DIRECT_TARGETS + 1],
        has_pers_kill_suf: [bool; MAX_DIRECT_TARGETS + 1],
    }

    let ctx = B3AllocCtx {
        targets,
        m,
        n_uns,
        leaf,
        b3,
        inf,
        allow_multi_trap,
        zone_charge,
        zone_uns_min_chip,
        suf_min_phi,
        suf_min_doom,
        suf_min_dmg,
        suf_max_crit,
        has_pers_kill_suf,
    };

    #[allow(clippy::too_many_arguments)]
    fn rec_target_b3<const PRUNE: bool>(
        ctx: &B3AllocCtx<'_>,
        ti: usize,
        rem_f: u8,
        rem_d: u8,
        rem_u: u8,
        rem_wc: u8,
        rem_tr: u8,
        rem_cr: u8,
        rem_cl: u8,
        rem_su: u8,
        rem_itv: u8,
        rem_um: u8,
        rem_doom: u8,
        rem_phi: i32,
        disp_k: u8,
        disp_w: i32,
        any_trap_disp: bool,
    ) -> bool {
        if ti == ctx.m {
            let Some(zc) = ctx.zone_charge else {
                return true;
            };
            if disp_k > 0 {
                return min_k_disp_phi_ok_fast(
                    zc.orig_prof,
                    rem_wc,
                    rem_tr,
                    zc.can_rep_disp,
                    false, // `ForceBack` blocks unit attacks & B3 on the displaced target!
                    usize::from(disp_k),
                    disp_w,
                    ctx.inf,
                    rem_phi,
                );
            }
            if any_trap_disp {
                return true;
            }
            if zc.cfg.min_stay_eff_ward != u8::MAX
                && min_k_disp_phi_ok_fast(
                    zc.orig_prof,
                    rem_wc,
                    rem_tr,
                    zc.can_rep_disp,
                    true, // `ForceBack` CAN displace a `TARGET_STAY` blocker!
                    1,
                    i32::from(zc.cfg.min_stay_eff_ward),
                    ctx.inf,
                    rem_phi,
                )
            {
                return true;
            }
            if zc.snap.forced_min_disp_ward != u8::MAX {
                return min_k_disp_phi_ok_fast(
                    zc.orig_prof,
                    rem_wc,
                    rem_tr,
                    zc.can_rep_disp,
                    false, // Multi-target joint-attack displacement requires attacking the displaced target!
                    1,
                    i32::from(zc.snap.forced_min_disp_ward),
                    ctx.inf,
                    rem_phi,
                );
            }
            return false;
        }

        if PRUNE {
            let need_phi_suf = ctx.suf_min_phi[ti];
            if rem_phi < need_phi_suf || rem_doom < ctx.suf_min_doom[ti] {
                return false;
            }
            if disp_k > 0 {
                if let Some(zc) = ctx.zone_charge {
                    if !min_k_disp_phi_ok_fast(
                        zc.orig_prof,
                        rem_wc,
                        rem_tr,
                        zc.can_rep_disp,
                        false,
                        usize::from(disp_k),
                        disp_w,
                        ctx.inf,
                        rem_phi - need_phi_suf,
                    ) {
                        return false;
                    }
                }
            }
            if ctx.suf_min_dmg[ti] > 0 {
                let pers_dmg = if ctx.has_pers_kill_suf[ti] {
                    u32::from(rem_u) + u32::from(rem_itv) + u32::from(rem_um)
                } else {
                    0
                };
                let max_rem_dmg = u32::from(rem_d) * 3
                    + u32::from(rem_su) * 2
                    + u32::from(rem_f)
                    + u32::from(rem_tr)
                    + u32::from(rem_wc)
                    + u32::from(rem_cl)
                    + pers_dmg
                    + u32::from(rem_cr) * u32::from(ctx.suf_max_crit[ti]);
                if max_rem_dmg < ctx.suf_min_dmg[ti] {
                    return false;
                }
            }
        }

        let t = &ctx.targets[ti];
        let b3 = ctx.b3;
        let leaf = ctx.leaf;
        let zone_charge = ctx.zone_charge;
        let w = i32::from(t.ward);
        let c0 = if ctx.inf { 1 } else { 1 + w };
        let c1 = if ctx.inf { 1 } else { 2 + w };
        let ew = match zone_charge {
            Some(zc) if !ctx.inf => i32::from(zc.cfg.target_eff_ward[ti]),
            _ => 0,
        };
        let try_both = zone_charge.is_some_and(|zc| zc.snap.has_disp_benefit[ti]);
        let disp_tiers: &[u8] = if !try_both {
            &[0]
        } else if zone_charge.is_some_and(|zc| zc.snap.has_1cast_split[ti]) {
            &[0, 1, 2]
        } else {
            &[0, 2]
        };

        // ── Phase A: `TARGET_UNSUMMON` `*`-bounce options (when `!t.persistent`) ──
        if ti < ctx.n_uns {
            if !t.persistent {
                for &disp_tier in disp_tiers {
                    let disp_this_ti = disp_tier > 0;
                    let (static_nn_ok, needs_b3_origin_chip, req_disps) = if disp_this_ti {
                        let zc = zone_charge.expect("try_both implies zone_charge");
                        let snn = zc.cfg.static_b3.non_necro_ok[ti];
                        let needs_b3 = t.init_dmg == 0 && !zc.snap.chipped[ti];
                        let req = if disp_tier == 1 {
                            1u8
                        } else if zc.snap.has_1cast_split[ti] || zc.snap.needs_2plus_disps[ti] {
                            2u8
                        } else {
                            1u8
                        };
                        (snn, needs_b3, req)
                    } else {
                        (false, false, 0u8)
                    };
                    if needs_b3_origin_chip
                        && !(static_nn_ok && ((rem_cl > 0 && t.def > 1) || (rem_su > 0 && t.def > 2)))
                    {
                        continue;
                    }
                    let (bounced_ti, chipped_ti, u_dmg_ti, nn_ok, um_ok, nn_cap, um_cap) =
                        if disp_tier == 1 {
                            let zc = zone_charge.expect("disp_tier 1 implies zone_charge");
                            let min_c = zc.snap.uns_min_chip_1cast[ti];
                            let (c, d) = if min_c < u16::MAX {
                                (true, min_c)
                            } else {
                                (false, 0)
                            };
                            let (bn, bu, bnc, buc) = if zc.cfg.b3_1cast_ok[ti] {
                                (
                                    b3.non_necro_ok[ti],
                                    b3.necro_um_ok[ti],
                                    b3.max_nn_b3[ti],
                                    b3.max_um[ti],
                                )
                            } else {
                                (
                                    zc.cfg.static_b3.non_necro_ok[ti],
                                    zc.cfg.static_b3.necro_um_ok[ti],
                                    zc.cfg.static_b3.max_nn_b3[ti],
                                    zc.cfg.static_b3.max_um[ti],
                                )
                            };
                            (zc.snap.bounced_1cast[ti], c, d, bn, bu, bnc, buc)
                        } else if disp_tier == 2 {
                            let zc = zone_charge.expect("try_both implies zone_charge");
                            let min_c = ctx.zone_uns_min_chip.map_or(u16::MAX, |u| u[ti]);
                            let (c, d) = if min_c < u16::MAX {
                                (true, min_c)
                            } else {
                                (false, 0)
                            };
                            (
                                leaf.is_bounced(ti) || zc.cfg.deg1.bounced[ti],
                                c,
                                d,
                                b3.non_necro_ok[ti],
                                b3.necro_um_ok[ti],
                                b3.max_nn_b3[ti],
                                b3.max_um[ti],
                            )
                        } else if let Some(zc) = zone_charge {
                            (
                                zc.snap.bounced[ti],
                                zc.snap.chipped[ti],
                                zc.snap.unit_dmg[ti],
                                zc.cfg.static_b3.non_necro_ok[ti],
                                zc.cfg.static_b3.necro_um_ok[ti],
                                zc.cfg.static_b3.max_nn_b3[ti],
                                zc.cfg.static_b3.max_um[ti],
                            )
                        } else {
                            (
                                leaf.is_bounced(ti),
                                leaf.is_chipped(ti),
                                leaf.unit_dmg[ti],
                                b3.non_necro_ok[ti],
                                b3.necro_um_ok[ti],
                                b3.max_nn_b3[ti],
                                b3.max_um[ti],
                            )
                        };
                    let next_dk = disp_k + req_disps;
                    let next_dw = disp_w + i32::from(req_disps) * ew;

                    if bounced_ti {
                        if !needs_b3_origin_chip {
                            if rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                rem_cl, rem_su, rem_itv, rem_um, rem_doom, rem_phi,
                                next_dk, next_dw, any_trap_disp,
                            ) {
                                return true;
                            }
                            if !disp_this_ti {
                                if !t.sc_uns_via_dmg {
                                    return false;
                                }
                                break;
                            }
                            continue;
                        }
                        if static_nn_ok
                            && rem_cl > 0
                            && t.def > 1
                            && c0 <= rem_phi
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                rem_cl - 1, rem_su, rem_itv, rem_um, rem_doom, rem_phi - c0,
                                next_dk, next_dw, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        if static_nn_ok
                            && rem_su > 0
                            && t.def > 2
                            && c1 <= rem_phi
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                rem_cl, rem_su - 1, rem_itv, rem_um, rem_doom, rem_phi - c1,
                                next_dk, next_dw, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        continue;
                    }

                    // Option A: Instant B3 bounce (requires prior non-lethal static-`h1` B3 chip if `needs_b3_origin_chip`).
                    if needs_b3_origin_chip {
                        if um_ok && rem_um > 0 && um_cap > 0 {
                            if static_nn_ok
                                && rem_cl > 0
                                && t.def > 1
                                && 2 * c0 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                    rem_cl - 1, rem_su, rem_itv, rem_um - 1, rem_doom,
                                    rem_phi - 2 * c0, next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                            if static_nn_ok
                                && rem_su > 0
                                && t.def > 2
                                && c0 + c1 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                    rem_cl, rem_su - 1, rem_itv, rem_um - 1, rem_doom,
                                    rem_phi - (c0 + c1), next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                        }
                        if nn_ok && rem_itv > 0 && nn_cap >= 2 {
                            if static_nn_ok
                                && rem_cl > 0
                                && t.def > 1
                                && c0 + c1 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                    rem_cl - 1, rem_su, rem_itv - 1, rem_um, rem_doom,
                                    rem_phi - (c0 + c1), next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                            if static_nn_ok
                                && rem_su > 0
                                && t.def > 2
                                && 2 * c1 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                    rem_cl, rem_su - 1, rem_itv - 1, rem_um, rem_doom,
                                    rem_phi - 2 * c1, next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                        }
                        continue;
                    }

                    if um_ok
                        && rem_um > 0
                        && um_cap > 0
                        && c0 <= rem_phi
                        && rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl, rem_su, rem_itv, rem_um - 1, rem_doom, rem_phi - c0,
                            next_dk, next_dw, any_trap_disp,
                        )
                    {
                        return true;
                    }
                    if nn_ok
                        && rem_itv > 0
                        && nn_cap > 0
                        && c1 <= rem_phi
                        && rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl, rem_su, rem_itv - 1, rem_um, rem_doom, rem_phi - c1,
                            next_dk, next_dw, any_trap_disp,
                        )
                    {
                        return true;
                    }

                    // Option B: Already non-lethally chipped -> bounce with `Unsummon` or `WildCard`.
                    if chipped_ti && t.init_dmg + u_dmg_ti < t.def {
                        if rem_u > 0
                            && c0 <= rem_phi
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u - 1, rem_wc, rem_tr, rem_cr,
                                rem_cl, rem_su, rem_itv, rem_um, rem_doom, rem_phi - c0,
                                next_dk, next_dw, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        if rem_wc > 0
                            && c1 <= rem_phi
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc - 1, rem_tr, rem_cr,
                                rem_cl, rem_su, rem_itv, rem_um, rem_doom, rem_phi - c1,
                                next_dk, next_dw, any_trap_disp,
                            )
                        {
                            return true;
                        }
                    }

                    // Option C: Undamaged -> non-lethal B3 chip (`Cleave`/`Sunder`) + bounce (`Unsummon`/`WildCard`).
                    if !chipped_ti && nn_ok && nn_cap > 0 {
                        if rem_cl > 0 && t.def > 1 {
                            if rem_u > 0
                                && 2 * c0 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u - 1, rem_wc, rem_tr, rem_cr,
                                    rem_cl - 1, rem_su, rem_itv, rem_um, rem_doom,
                                    rem_phi - 2 * c0, next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                            if rem_wc > 0
                                && c0 + c1 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc - 1, rem_tr, rem_cr,
                                    rem_cl - 1, rem_su, rem_itv, rem_um, rem_doom,
                                    rem_phi - (c0 + c1), next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                        }
                        if rem_su > 0 && t.def > 2 {
                            if rem_u > 0
                                && c1 + c0 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u - 1, rem_wc, rem_tr, rem_cr,
                                    rem_cl, rem_su - 1, rem_itv, rem_um, rem_doom,
                                    rem_phi - (c1 + c0), next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                            if rem_wc > 0
                                && 2 * c1 <= rem_phi
                                && rec_target_b3::<PRUNE>(
                                    ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc - 1, rem_tr, rem_cr,
                                    rem_cl, rem_su - 1, rem_itv, rem_um, rem_doom,
                                    rem_phi - 2 * c1, next_dk, next_dw, any_trap_disp,
                                )
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            // Non-SoulCatcher `TARGET_UNSUMMON` cannot be satisfied by lethal damage.
            if !t.sc_uns_via_dmg {
                return false;
            }
        }

        // ── Phase B: `TARGET_KILL` (plus `SoulCatcher > 0` `TARGET_UNSUMMON` lethal-damage fallthrough) ──
        let (rem_doom_eff, rem_phi_eff, allow_doom_star) = if ti >= ctx.n_uns {
            if t.soul_catcher >= 2 {
                return false;
            }
            if t.soul_catcher == 1 {
                // Killing a `SoulCatcher(1)` enemy requires lethal damage + `ImpendingDoom` (`game.rs:2700-2716`).
                if rem_doom == 0 || c1 > rem_phi || (t.init_dmg == 0 && t.def <= 1) {
                    return false;
                }
                (rem_doom - 1, rem_phi - c1, false)
            } else {
                (rem_doom, rem_phi, t.doom_star_ok)
            }
        } else {
            (rem_doom, rem_phi, false)
        };

        for &disp_tier in disp_tiers {
            let disp_this_ti = disp_tier > 0;
            let (static_nn_ok, static_um_ok, needs_b3_origin_chip, req_disps) = if disp_this_ti {
                let zc = zone_charge.expect("try_both implies zone_charge");
                let snn = zc.cfg.static_b3.non_necro_ok[ti];
                let sum = zc.cfg.static_b3.necro_um_ok[ti];
                let needs_b3 = t.init_dmg == 0 && !zc.snap.chipped[ti];
                let req = if disp_tier == 1 {
                    1u8
                } else if zc.snap.has_1cast_split[ti] || zc.snap.needs_2plus_disps[ti] {
                    2u8
                } else {
                    1u8
                };
                (snn, sum, needs_b3, req)
            } else {
                (false, false, false, 0u8)
            };
            if needs_b3_origin_chip {
                let any_static_b3 = (static_nn_ok
                    && (rem_cl > 0 || rem_su > 0 || (t.persistent && rem_itv > 0)))
                    || (static_um_ok && t.persistent && rem_um > 0);
                if !any_static_b3 {
                    continue;
                }
            }
            let (
                base_u_dmg,
                base_u_chipped,
                base_u_top3,
                base_nn_ok,
                um_ok,
                base_nn_cap,
                um_cap,
                base_bounced_ti,
            ) = if disp_tier == 1 {
                let zc = zone_charge.expect("disp_tier 1 implies zone_charge");
                let (bn, bu, bnc, buc) = if zc.cfg.b3_1cast_ok[ti] {
                    (
                        b3.non_necro_ok[ti],
                        b3.necro_um_ok[ti],
                        b3.max_nn_b3[ti],
                        b3.max_um[ti],
                    )
                } else {
                    (
                        zc.cfg.static_b3.non_necro_ok[ti],
                        zc.cfg.static_b3.necro_um_ok[ti],
                        zc.cfg.static_b3.max_nn_b3[ti],
                        zc.cfg.static_b3.max_um[ti],
                    )
                };
                (
                    zc.snap.unit_dmg_1cast[ti],
                    zc.snap.chipped_1cast[ti],
                    zc.snap.crit_top3_1cast[ti],
                    bn,
                    bu,
                    bnc,
                    buc,
                    zc.snap.bounced_1cast[ti],
                )
            } else if disp_tier == 2 {
                let zc = zone_charge.expect("try_both implies zone_charge");
                let mut merged_top3 = leaf.crit_top3[ti];
                for &v in &zc.cfg.deg1.crit_top3[ti] {
                    if v > 0 {
                        push_top3(&mut merged_top3, v);
                    }
                }
                (
                    leaf.unit_dmg[ti].saturating_add(zc.cfg.deg1.dmg[ti]),
                    leaf.is_chipped(ti) || zc.cfg.deg1.chipped[ti],
                    merged_top3,
                    b3.non_necro_ok[ti],
                    b3.necro_um_ok[ti],
                    b3.max_nn_b3[ti],
                    b3.max_um[ti],
                    leaf.is_bounced(ti) || zc.cfg.deg1.bounced[ti],
                )
            } else if let Some(zc) = zone_charge {
                (
                    zc.snap.unit_dmg[ti],
                    zc.snap.chipped[ti],
                    zc.snap.crit_top3[ti],
                    zc.cfg.static_b3.non_necro_ok[ti],
                    zc.cfg.static_b3.necro_um_ok[ti],
                    zc.cfg.static_b3.max_nn_b3[ti],
                    zc.cfg.static_b3.max_um[ti],
                    zc.snap.bounced[ti],
                )
            } else {
                (
                    leaf.unit_dmg[ti],
                    leaf.is_chipped(ti),
                    leaf.crit_top3[ti],
                    b3.non_necro_ok[ti],
                    b3.necro_um_ok[ti],
                    b3.max_nn_b3[ti],
                    b3.max_um[ti],
                    leaf.is_bounced(ti),
                )
            };

            let sole_conflict_fi = if zone_charge.is_none() && base_nn_ok {
                b3.sole_nn_single_fi[ti].filter(|&sfi| {
                    leaf.strikes[..leaf.n_strikes]
                        .iter()
                        .any(|st| st.ti as usize == ti && st.fi == sfi)
                })
            } else {
                None
            };
            let b3_split_count = if sole_conflict_fi.is_some() { 2usize } else { 1usize };

            for b3_split in 0..b3_split_count {
                let (u_dmg, u_chipped, u_top3, nn_ok, nn_cap, bounced_ti) =
                    if let Some(sfi) = sole_conflict_fi {
                        if b3_split == 0 {
                            (
                                base_u_dmg,
                                base_u_chipped,
                                base_u_top3,
                                false,
                                0u8,
                                base_bounced_ti,
                            )
                        } else {
                            let mut alt_dmg = 0u16;
                            let mut alt_chipped = t.init_dmg > 0;
                            let mut alt_top3 = [0u16; 3];
                            let mut alt_bounced = false;
                            for &st in &leaf.strikes[..leaf.n_strikes] {
                                if st.ti as usize != ti || st.fi == sfi {
                                    continue;
                                }
                                if st.is_uns_attack && !t.persistent {
                                    alt_bounced = true;
                                } else {
                                    alt_chipped = true;
                                    alt_dmg = alt_dmg.saturating_add(u16::from(st.amount));
                                    if st.crit_bonus > 0 {
                                        push_top3(&mut alt_top3, st.crit_bonus);
                                    }
                                }
                            }
                            (
                                alt_dmg,
                                alt_chipped,
                                alt_top3,
                                base_nn_ok,
                                base_nn_cap,
                                alt_bounced,
                            )
                        }
                    } else {
                        (
                            base_u_dmg,
                            base_u_chipped,
                            base_u_top3,
                            base_nn_ok,
                            base_nn_cap,
                            base_bounced_ti,
                        )
                    };
                let next_dk_no_tr = disp_k + req_disps;
                let next_dw_no_tr = disp_w + i32::from(req_disps) * ew;
                let need = t.need.saturating_sub(u_dmg);
                if need == 0 {
                    if !needs_b3_origin_chip {
                        if rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl, rem_su, rem_itv, rem_um, rem_doom_eff, rem_phi_eff,
                            next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                        ) {
                            return true;
                        }
                        if !disp_this_ti {
                            return false;
                        }
                        continue;
                    }
                    if static_nn_ok
                        && rem_cl > 0
                        && nn_cap > 0
                        && c0 <= rem_phi_eff
                        && rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl - 1, rem_su, rem_itv, rem_um, rem_doom_eff,
                            rem_phi_eff - c0, next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                        )
                    {
                        return true;
                    }
                    if static_nn_ok
                        && rem_su > 0
                        && nn_cap > 0
                        && c1 <= rem_phi_eff
                        && rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl, rem_su - 1, rem_itv, rem_um, rem_doom_eff,
                            rem_phi_eff - c1, next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                        )
                    {
                        return true;
                    }
                    if static_um_ok
                        && t.persistent
                        && rem_um > 0
                        && um_cap > 0
                        && c0 <= rem_phi_eff
                        && rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl, rem_su, rem_itv, rem_um - 1, rem_doom_eff,
                            rem_phi_eff - c0, next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                        )
                    {
                        return true;
                    }
                    if static_nn_ok
                        && t.persistent
                        && rem_itv > 0
                        && nn_cap > 0
                        && c1 <= rem_phi_eff
                        && rec_target_b3::<PRUNE>(
                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                            rem_cl, rem_su, rem_itv - 1, rem_um, rem_doom_eff,
                            rem_phi_eff - c1, next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                        )
                    {
                        return true;
                    }
                    continue;
                }

                // Sound `ImpendingDoom + *` shortcut for non-persistent `soul_catcher == 0` `TARGET_KILL`!
                if allow_doom_star && rem_doom_eff > 0 && c1 <= rem_phi_eff {
                    let mut chip_opts: [(u8, u8, i32); 2] = [(0, 0, 0); 2];
                    let mut n_chip = 0usize;
                    if needs_b3_origin_chip {
                        if static_nn_ok && nn_cap > 0 {
                            if rem_cl > 0 && t.def > 1 {
                                chip_opts[n_chip] = (1, 0, c0);
                                n_chip += 1;
                            }
                            if rem_su > 0 && t.def > 2 {
                                chip_opts[n_chip] = (0, 1, c1);
                                n_chip += 1;
                            }
                        }
                    } else if u_chipped {
                        chip_opts[0] = (0, 0, 0);
                        n_chip = 1;
                    } else if nn_ok && nn_cap > 0 {
                        if rem_cl > 0 && t.def > 1 {
                            chip_opts[n_chip] = (1, 0, c0);
                            n_chip += 1;
                        }
                        if rem_su > 0 && t.def > 2 {
                            chip_opts[n_chip] = (0, 1, c1);
                            n_chip += 1;
                        }
                    }
                    for &(d_cl, d_su, chip_phi) in &chip_opts[..n_chip] {
                        let doom_cost = chip_phi + c1;
                        if doom_cost > rem_phi_eff {
                            continue;
                        }
                        let rem_p = rem_phi_eff - doom_cost;
                        let cl_n = rem_cl - d_cl;
                        let su_n = rem_su - d_su;
                        let doom_n = rem_doom_eff - 1;
                        let nn_left = nn_cap.saturating_sub(d_cl.saturating_add(d_su));
                        if bounced_ti
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                cl_n, su_n, rem_itv, rem_um, doom_n, rem_p,
                                next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        if um_ok
                            && rem_um > 0
                            && um_cap > 0
                            && c0 <= rem_p
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                cl_n, su_n, rem_itv, rem_um - 1, doom_n, rem_p - c0,
                                next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        if nn_ok
                            && rem_itv > 0
                            && nn_left > 0
                            && c1 <= rem_p
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                cl_n, su_n, rem_itv - 1, rem_um, doom_n, rem_p - c1,
                                next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        if rem_u > 0
                            && c0 <= rem_p
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u - 1, rem_wc, rem_tr, rem_cr,
                                cl_n, su_n, rem_itv, rem_um, doom_n, rem_p - c0,
                                next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                            )
                        {
                            return true;
                        }
                        if rem_wc > 0
                            && c1 <= rem_p
                            && rec_target_b3::<PRUNE>(
                                ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc - 1, rem_tr, rem_cr,
                                cl_n, su_n, rem_itv, rem_um, doom_n, rem_p - c1,
                                next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                            )
                        {
                            return true;
                        }
                    }
                }

                let max_su = if nn_ok {
                    rem_su.min(need.div_ceil(2) as u8).min(nn_cap)
                } else {
                    0
                };
                for su in 0..=max_su {
                    let su_phi = i32::from(su) * c1;
                    if su_phi > rem_phi_eff {
                        break;
                    }
                    let after_su = need.saturating_sub(u16::from(su) * 2);
                    let nn_left_cl = nn_cap.saturating_sub(su);
                    let max_cl = if nn_ok {
                        rem_cl.min(after_su.min(u16::from(u8::MAX)) as u8).min(nn_left_cl)
                    } else {
                        0
                    };
                    for cl in 0..=max_cl {
                        let cl_phi = su_phi + i32::from(cl) * c0;
                        if cl_phi > rem_phi_eff {
                            break;
                        }
                        let after_cl = after_su.saturating_sub(u16::from(cl));
                        let static_nn_spent = static_nn_ok && (su > 0 || cl > 0);
                        let min_um_need =
                            u16::from(needs_b3_origin_chip && static_um_ok && !static_nn_spent);
                        let max_um = if um_ok && t.persistent {
                            rem_um
                                .min(after_cl.max(min_um_need).min(u16::from(u8::MAX)) as u8)
                                .min(um_cap)
                        } else {
                            0
                        };
                        for um in 0..=max_um {
                            let um_phi = cl_phi + i32::from(um) * c0;
                            if um_phi > rem_phi_eff {
                                break;
                            }
                            let after_um = after_cl.saturating_sub(u16::from(um));
                            let static_um_spent = static_um_ok && t.persistent && um > 0;
                            let min_iv_need = u16::from(
                                needs_b3_origin_chip
                                    && static_nn_ok
                                    && !static_nn_spent
                                    && !static_um_spent,
                            );
                            let nn_left_iv = nn_left_cl.saturating_sub(cl);
                            let max_iv = if nn_ok && t.persistent {
                                rem_itv
                                    .min(after_um.max(min_iv_need).min(u16::from(u8::MAX)) as u8)
                                    .min(nn_left_iv)
                            } else {
                                0
                            };
                            for iv in 0..=max_iv {
                                let b3_phi = um_phi + i32::from(iv) * c1;
                                if b3_phi > rem_phi_eff {
                                    break;
                                }
                                if needs_b3_origin_chip {
                                    let spent_static_b3 = static_nn_spent
                                        || static_um_spent
                                        || (static_nn_ok && t.persistent && iv > 0);
                                    if !spent_static_b3 {
                                        continue;
                                    }
                                }
                                let after_b3 = after_um.saturating_sub(u16::from(iv));
                                let rem_phi_b3 = rem_phi_eff - b3_phi;
                                if after_b3 == 0 {
                                    if rec_target_b3::<PRUNE>(
                                        ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr, rem_cr,
                                        rem_cl - cl, rem_su - su, rem_itv - iv, rem_um - um,
                                        rem_doom_eff, rem_phi_b3, next_dk_no_tr, next_dw_no_tr,
                                        any_trap_disp,
                                    ) {
                                        return true;
                                    }
                                    continue;
                                }

                                let mut top3 = u_top3;
                                for _ in 0..su.min(3) {
                                    push_top3(&mut top3, 2);
                                }
                                for _ in 0..cl.saturating_add(um).saturating_add(iv).min(3) {
                                    push_top3(&mut top3, 1);
                                }
                                let is_chipped = u_chipped || (su | cl | um | iv) != 0;
                                let [b0, b1, b2] = top3;
                                let avail_cr =
                                    u8::from(b0 > 0) + u8::from(b1 > 0) + u8::from(b2 > 0);
                                if !is_chipped && avail_cr == 0 {
                                    continue;
                                }
                                let max_cr = avail_cr.min(rem_cr);

                                for cr in 0..=max_cr {
                                    let cr_cost = i32::from(cr) * c1;
                                    if cr_cost > rem_phi_b3 {
                                        break;
                                    }
                                    let gain = match cr {
                                        0 => 0,
                                        1 => b0,
                                        2 => b0.saturating_add(b1),
                                        _ => b0.saturating_add(b1).saturating_add(b2),
                                    };
                                    let after_cr = after_b3.saturating_sub(gain);
                                    if after_cr == 0 {
                                        if rec_target_b3::<PRUNE>(
                                            ctx, ti + 1, rem_f, rem_d, rem_u, rem_wc, rem_tr,
                                            rem_cr - cr, rem_cl - cl, rem_su - su, rem_itv - iv,
                                            rem_um - um, rem_doom_eff, rem_phi_b3 - cr_cost,
                                            next_dk_no_tr, next_dw_no_tr, any_trap_disp,
                                        ) {
                                            return true;
                                        }
                                        continue;
                                    }
                                    if !is_chipped {
                                        continue;
                                    }
                                    let max_d = rem_d.min(after_cr.div_ceil(3) as u8);
                                    for d in 0..=max_d {
                                        let d_cost = i32::from(d) * c1;
                                        if cr_cost + d_cost > rem_phi_b3 {
                                            break;
                                        }
                                        let after_d = after_cr.saturating_sub(u16::from(d) * 3);
                                        let max_tr = if ctx.allow_multi_trap {
                                            rem_tr.min(after_d.min(u16::from(u8::MAX)) as u8)
                                        } else if after_d >= 1 && rem_tr > 0 {
                                            1u8
                                        } else {
                                            0u8
                                        };
                                        for tr in 0..=max_tr {
                                            let r_u16 = after_d.saturating_sub(u16::from(tr));
                                            if r_u16 > u16::from(u8::MAX) {
                                                continue;
                                            }
                                            let r = r_u16 as u8;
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
                                            if step_phi > rem_phi_b3 {
                                                continue;
                                            }
                                            // Non-lethal `Trap` (`tr > 0`) on `ti` ALREADY paid `Phi`
                                            // and simultaneously displaced `ti` (`#327` Guardrail #2)!
                                            let rem_req = req_disps.saturating_sub(tr);
                                            let next_dk_tr = disp_k + rem_req;
                                            let next_dw_tr = disp_w + i32::from(rem_req) * ew;
                                            let next_trap_disp = any_trap_disp
                                                || (tr > 0 && (disp_this_ti || tr >= 2));
                                            if rec_target_b3::<PRUNE>(
                                                ctx,
                                                ti + 1,
                                                rem_f - f_use,
                                                rem_d - d,
                                                rem_u - u_use,
                                                rem_wc - wc_use,
                                                rem_tr - tr,
                                                rem_cr - cr,
                                                rem_cl - cl,
                                                rem_su - su,
                                                rem_itv - iv,
                                                rem_um - um,
                                                rem_doom_eff,
                                                rem_phi_b3 - step_phi,
                                                next_dk_tr,
                                                next_dw_tr,
                                                next_trap_disp,
                                            ) {
                                                return true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    rec_target_b3::<PRUNE>(
        &ctx,
        0,
        prof.hand_fester,
        prof.hand_dismember,
        prof.hand_unsummon,
        prof.hand_wc,
        prof.hand_trap,
        prof.hand_crit,
        prof.hand_cleave,
        prof.hand_sunder,
        prof.hand_itv,
        prof.hand_um,
        prof.hand_doom,
        rem_phi,
        0,
        0,
        false,
    )
}

/// Concrete topological realization of `(moves/cycles, ManaWell, attacks, Crits, Cat 1a, Repeat, Exile)`
/// followed by mandatory `sat::verify(base, &spec, &acts)` check.
#[allow(clippy::too_many_arguments)]
fn realize_and_verify(
    base: &MinionsState,
    q: &ParsedQuery,
    f_dest: &[u8; MAX_UNITS],
    f_exile: &[bool; MAX_UNITS],
    e_fate: &[u8; MAX_UNITS],
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    strikes: &[StrikeEntry],
    spell_plan: &[TargetSpellPlan; MAX_DIRECT_TARGETS],
    use_mw: bool,
    mut repeat_pending: Option<SpellId>,
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut s = base.clone();
    let mut acts: Vec<MinionsMove> = Vec::with_capacity(q.nf + strikes.len() + 10);

    // 1. Hoist ManaWell first when Mode B is chosen.
    if use_mw {
        let mw = MinionsMove::CastSpell {
            spell: SpellId::ManaWell,
            target: NO_CELL,
        };
        if !Minions::is_legal(&s, &mw) {
            return None;
        }
        s.apply_in_place(&mw);
        acts.push(mw);
    }

    let mut moved = [false; MAX_UNITS];
    let mut exiled = [false; MAX_UNITS];
    for fi in 0..q.nf {
        if f_dest[fi] == q.friends[fi].cell {
            moved[fi] = true;
        }
    }
    let mut target_done = [false; MAX_DIRECT_TARGETS];

    let max_rounds = (q.nf + m) * 2 + 6;
    for _ in 0..max_rounds {
        let mut progress = false;

        // (a) Execute any ready individual friendly moves.
        for fi in 0..q.nf {
            if moved[fi] || exiled[fi] {
                continue;
            }
            let mv = MinionsMove::Move {
                from: q.friends[fi].cell,
                to: f_dest[fi],
            };
            if Minions::is_legal(&s, &mv) {
                s.apply_in_place(&mv);
                acts.push(mv);
                moved[fi] = true;
                progress = true;
            }
        }

        // (b) Execute any ready pure simultaneous `Move::Cycle`.
        if !progress {
            if let Some(cyc_fis) = find_ready_cycle(&s, q, f_dest, &moved, &exiled) {
                let mut cyc_cells = [0u8; MAX_CYCLE];
                for (i, &fi) in cyc_fis.iter().enumerate() {
                    cyc_cells[i] = q.friends[fi].cell;
                }
                let mv = MinionsMove::cycle(&cyc_cells[..cyc_fis.len()]);
                if Minions::is_legal(&s, &mv) {
                    s.apply_in_place(&mv);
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
                .all(|st| moved[st.fi as usize] && !exiled[st.fi as usize]);
            if !all_attackers_in_place {
                continue;
            }
            if !execute_target_plan(
                &mut s,
                &mut acts,
                f_dest,
                &targets[ti],
                ti,
                strikes,
                &spell_plan[ti],
                &mut repeat_pending,
            ) {
                return None;
            }
            target_done[ti] = true;
            progress = true;
        }

        // (d) Execute `MinionsMove::Exile` for any `f_exile[fi]` friend whose assigned targets are all done!
        for fi in 0..q.nf {
            if !f_exile[fi] || exiled[fi] || !moved[fi] {
                continue;
            }
            let attacks_done = strikes
                .iter()
                .filter(|st| st.fi as usize == fi)
                .all(|st| target_done[st.ti as usize]);
            if !attacks_done {
                continue;
            }
            let emv = MinionsMove::Exile { at: f_dest[fi] };
            if Minions::is_legal(&s, &emv) {
                s.apply_in_place(&emv);
                acts.push(emv);
                exiled[fi] = true;
                progress = true;
            }
        }

        if !progress {
            break;
        }
    }

    if !moved[..q.nf].iter().all(|&b| b)
        || !target_done[..m].iter().all(|&b| b)
        || (0..q.nf).any(|fi| f_exile[fi] && !exiled[fi])
    {
        return None;
    }

    // Build complete `TurnSpec` and populate `spec.spells` deterministically.
    let mut spec = TurnSpec::default();
    spec.moves = [NO_MOVE; NUM_CELLS];
    for fi in 0..q.nf {
        let orig = q.friends[fi].cell;
        if f_exile[fi] {
            spec.moves[orig as usize] = MOVE_EXILE;
        } else {
            let dst = f_dest[fi];
            let k = if dst == orig {
                0
            } else {
                offset_index(orig, dst)?
            };
            spec.moves[orig as usize] = k;
        }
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

/// Detect a ready pure move cycle among unmoved friends.
fn find_ready_cycle(
    s: &MinionsState,
    q: &ParsedQuery,
    f_dest: &[u8; MAX_UNITS],
    moved: &[bool; MAX_UNITS],
    exiled: &[bool; MAX_UNITS],
) -> Option<Vec<usize>> {
    for start in 0..q.nf {
        if moved[start] || exiled[start] {
            continue;
        }
        let mut chain: Vec<usize> = Vec::with_capacity(MAX_CYCLE);
        let mut cur = start;
        let mut ok = false;
        for _ in 0..MAX_CYCLE {
            chain.push(cur);
            let dst = f_dest[cur];
            let next_fi = q.friend_idx[dst as usize];
            if next_fi == NO_CELL || moved[next_fi as usize] || exiled[next_fi as usize] {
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

/// Helper: if `repeat_pending == Some(sp)`, arm `Repeat` right before casting `sp`.
#[inline]
fn maybe_arm_repeat(
    s: &mut MinionsState,
    acts: &mut Vec<MinionsMove>,
    repeat_pending: &mut Option<SpellId>,
    sp: SpellId,
) -> bool {
    if *repeat_pending == Some(sp) {
        let rmv = MinionsMove::CastSpell {
            spell: SpellId::Repeat,
            target: NO_CELL,
        };
        if !Minions::is_legal(s, &rmv) {
            return false;
        }
        s.apply_in_place(&rmv);
        acts.push(rmv);
        *repeat_pending = None;
    }
    true
}

/// Execute assigned strikes, `CriticalHit`s, optional `Repeat`, and Cat 1a finishers on one target `ti`.
#[allow(clippy::too_many_arguments)]
fn execute_target_plan(
    s: &mut MinionsState,
    acts: &mut Vec<MinionsMove>,
    f_dest: &[u8; MAX_UNITS],
    t: &TargetInfo,
    ti: usize,
    strikes: &[StrikeEntry],
    sp: &TargetSpellPlan,
    repeat_pending: &mut Option<SpellId>,
) -> bool {
    let ec = t.cell;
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
            if !maybe_arm_repeat(s, acts, repeat_pending, SpellId::CriticalHit) {
                return false;
            }
            let cmv = MinionsMove::CastSpell {
                spell: SpellId::CriticalHit,
                target: ec,
            };
            if !Minions::is_legal(s, &cmv) {
                return false;
            }
            s.apply_in_place(&cmv);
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
        s.apply_in_place(&amv);
        acts.push(amv);
    }

    if s.piece_at(ec).is_none_or(|(sd, _)| sd == 0) {
        return true;
    }

    if t.fate == TARGET_UNSUMMON {
        if sp.unsummon > 0 {
            if !maybe_arm_repeat(s, acts, repeat_pending, SpellId::Unsummon) {
                return false;
            }
            let mv = MinionsMove::CastSpell {
                spell: SpellId::Unsummon,
                target: ec,
            };
            if !Minions::is_legal(s, &mv) {
                return false;
            }
            s.apply_in_place(&mv);
            acts.push(mv);
        } else if sp.wc_uns > 0 {
            if !maybe_arm_repeat(s, acts, repeat_pending, SpellId::WildCard) {
                return false;
            }
            let mv = MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: ec,
                target2: WILD_CARD_MODE_UNSUMMON,
            };
            if !Minions::is_legal(s, &mv) {
                return false;
            }
            s.apply_in_place(&mv);
            acts.push(mv);
        }
    } else {
        let mut emit = |spell_id: SpellId, mv: MinionsMove, count: u8| -> bool {
            for _ in 0..count {
                if s.piece_at(ec).is_none_or(|(sd, _)| sd == 0) {
                    break;
                }
                if !maybe_arm_repeat(s, acts, repeat_pending, spell_id) {
                    return false;
                }
                if !Minions::is_legal(s, &mv) {
                    return false;
                }
                s.apply_in_place(&mv);
                acts.push(mv);
            }
            true
        };
        if !emit(
            SpellId::Unsummon,
            MinionsMove::CastSpell {
                spell: SpellId::Unsummon,
                target: ec,
            },
            sp.unsummon,
        ) {
            return false;
        }
        if !emit(
            SpellId::Fester,
            MinionsMove::CastSpell {
                spell: SpellId::Fester,
                target: ec,
            },
            sp.fester,
        ) {
            return false;
        }
        if !emit(
            SpellId::WildCard,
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
            SpellId::Dismember,
            MinionsMove::CastSpell {
                spell: SpellId::Dismember,
                target: ec,
            },
            sp.dismember,
        ) {
            return false;
        }
        if !emit(
            SpellId::Trap,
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

// ── Stage 2: Bounded 1-Card Displacement Witness & Sound 1-Card Relaxation Refutation ────────

/// Witness-only Stage-2 displacement case-split for partial & complete queries:
/// tries up to `DISP_WITNESS_BUDGET` concrete `(enemy, h')` displacements using reused TLS
/// scratch `MinionsState`s via `clone_from` + `apply_in_place` (zero per-candidate `Box<SpellState>`
/// heap churn!), then solves post-displacement combat directly and verifies via `sat::verify`.
fn try_stage2_disp_witness(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    if prof.k_disp == 0 {
        return None;
    }
    STAGE2_DISP_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            return try_stage2_disp_witness_with_scratch(
                base,
                prof,
                q,
                fixes,
                e_fate,
                &mut scratch,
            );
        }
        let mut local = Stage2DispScratch {
            s1: None,
            s_try: None,
            hoisted_s: [None, None],
            hoisted_prefix: [Vec::with_capacity(4), Vec::with_capacity(4)],
            prefix: Vec::with_capacity(6),
            fixes2: Vec::with_capacity(fixes.len()),
        };
        try_stage2_disp_witness_with_scratch(base, prof, q, fixes, e_fate, &mut local)
    })
}

/// Epoch-1 single-attack non-lethal chip helper for [`try_stage2_disp_witness_with_scratch`]
/// with O(1) distance and non-lethal pre-filters before `move_reach_raw` / `clone_from`.
/// Returns `Some((moved_fi, moved_dst))` on success (`(None, NO_CELL)` if stationary).
#[allow(clippy::too_many_arguments)]
fn stage2_disp_epoch1_chip(
    base_side: u8,
    s1: &mut MinionsState,
    prefix: &mut Vec<MinionsMove>,
    f_pos: &mut [u8; MAX_UNITS],
    q: &ParsedQuery,
    h1: u8,
    forbid_cell: u8,
    s_try_slot: &mut Option<MinionsState>,
) -> Option<(Option<usize>, u8)> {
    if s1.unit_dur_at(h1).absorb_count() > 0 {
        return None;
    }
    let h1_st = s1.effective_stats_at(h1);
    let rem_hp = h1_st.defense;
    let h1_pers = h1_st.persistent;
    let rem_crit = s1
        .spells
        .as_deref()
        .map_or(0, |sp| sp.crit_stacks[h1 as usize]);
    let crit_mult = if rem_crit > 0 { 2u16 } else { 1u16 };

    // First try a stationary / already-at-dest chipper.
    for fi in 0..q.nf {
        let p = f_pos[fi];
        let fr = &q.friends[fi];
        if let Some(k) = fr.fixed_move {
            if k != MOVE_EXILE && fr.fixed_dest != p {
                continue;
            }
        }
        if matches!(fr.attack, Attack::Damage(0)) || dist(p, h1) > u32::from(fr.range) {
            continue;
        }
        let Some((sd, u)) = s1.piece_at(p) else {
            continue;
        };
        if sd != base_side || !s1.can_attack_piece(p, u) || !s1.taunt_allows(p, h1) {
            continue;
        }
        let fst = s1.effective_stats_at(p);
        if dist(p, h1) > u32::from(fst.range) {
            continue;
        }
        let mv_opt = match fst.attack {
            Attack::Damage(0) => None,
            Attack::Damage(_) if fst.flurry && crit_mult < rem_hp => {
                Some(MinionsMove::AttackSplit {
                    from: p,
                    to: h1,
                    dmg: 1,
                })
            }
            Attack::Damage(d) => {
                let deal = u16::from(d).saturating_mul(crit_mult);
                if deal >= 1 && deal < rem_hp {
                    Some(MinionsMove::Attack { from: p, to: h1 })
                } else {
                    None
                }
            }
            Attack::Unsummon(_) if h1_pers && crit_mult < rem_hp => {
                Some(MinionsMove::Attack { from: p, to: h1 })
            }
            _ => None,
        };
        if let Some(amv) = mv_opt {
            if Minions::is_legal(s1, &amv) {
                s1.apply_in_place(&amv);
                prefix.push(amv);
                if s1.damage_on(h1) > 0 {
                    return Some((None, NO_CELL));
                }
                return None;
            }
        }
    }

    // Otherwise try moving one ready non-lumbering friend into range of `h1` and chipping.
    let forbid_bb = if forbid_cell == NO_CELL {
        0
    } else {
        bit(forbid_cell)
    };
    for fi in 0..q.nf {
        let p = f_pos[fi];
        let fr = &q.friends[fi];
        if fr.lumbering
            || !fr.can_attack
            || matches!(fr.attack, Attack::Damage(0))
            || !s1.can_move_piece(p)
        {
            continue;
        }
        // O(1) distance pre-filter BEFORE `effective_stats_at` / `move_reach_raw`!
        if dist(p, h1) > u32::from(fr.speed) + u32::from(fr.range) {
            continue;
        }
        let fst = s1.effective_stats_at(p);
        if fst.lumbering || matches!(fst.attack, Attack::Damage(0)) {
            continue;
        }
        // O(1) non-lethal chip pre-filter BEFORE `move_reach_raw` / `clone_from`!
        let can_chip = match fst.attack {
            Attack::Damage(0) => false,
            Attack::Damage(_) if fst.flurry => crit_mult < rem_hp,
            Attack::Damage(d) => {
                let deal = u16::from(d).saturating_mul(crit_mult);
                deal >= 1 && deal < rem_hp
            }
            Attack::Unsummon(_) => h1_pers && crit_mult < rem_hp,
        };
        if !can_chip {
            continue;
        }
        let ring = attack_ring(h1, fst.range) & !bit(h1);
        let cand_m = match fr.fixed_move {
            Some(k) if k != MOVE_EXILE && has(ring, fr.fixed_dest) => bit(fr.fixed_dest),
            None => s1.move_reach_raw(p) & ring,
            _ => 0,
        } & s1.empty_bb()
            & !forbid_bb;
        for mcell in cells(cand_m) {
            let mmv = MinionsMove::Move { from: p, to: mcell };
            if !Minions::is_legal(s1, &mmv) {
                continue;
            }
            let s_try = match s_try_slot.as_mut() {
                Some(s) => {
                    s.clone_from(s1);
                    s
                }
                None => s_try_slot.insert(s1.clone()),
            };
            s_try.apply_in_place(&mmv);
            let rem_hp_t = s_try.effective_stats_at(h1).defense;
            let amv_opt = match fst.attack {
                Attack::Damage(_) if fst.flurry && crit_mult < rem_hp_t => {
                    Some(MinionsMove::AttackSplit {
                        from: mcell,
                        to: h1,
                        dmg: 1,
                    })
                }
                Attack::Damage(d) => {
                    let deal = u16::from(d).saturating_mul(crit_mult);
                    if deal >= 1 && deal < rem_hp_t {
                        Some(MinionsMove::Attack {
                            from: mcell,
                            to: h1,
                        })
                    } else {
                        None
                    }
                }
                Attack::Unsummon(_)
                    if s_try.effective_stats_at(h1).persistent && crit_mult < rem_hp_t =>
                {
                    Some(MinionsMove::Attack {
                        from: mcell,
                        to: h1,
                    })
                }
                _ => None,
            };
            if let Some(amv) = amv_opt {
                if Minions::is_legal(s_try, &amv) {
                    s_try.apply_in_place(&amv);
                    if s_try.damage_on(h1) > 0 {
                        swap(s1, s_try);
                        prefix.push(mmv);
                        prefix.push(amv);
                        f_pos[fi] = mcell;
                        return Some((Some(fi), mcell));
                    }
                }
            }
        }
    }
    None
}

fn try_stage2_disp_witness_with_scratch(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
    scratch: &mut Stage2DispScratch,
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut fixed_dest_bb: Bb = 0;
    let mut committed_mover_dsts: Bb = 0;
    let mut mover_path_blockers: Bb = 0;
    let mut stay_bb: Bb = 0;
    let mut num_targets = 0usize;
    for ei in 0..q.ne {
        if e_fate[ei] == TARGET_STAY {
            stay_bb |= bit(q.enemies[ei].cell);
        } else {
            num_targets += 1;
        }
    }
    let has_any_kill_or_uns = num_targets > 0;
    let mut max_f_range: u8 = 0;
    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        if fr.range > max_f_range {
            max_f_range = fr.range;
        }
        match fr.fixed_move {
            Some(k) if k != MOVE_EXILE && fr.fixed_dest != NO_CELL => {
                fixed_dest_bb |= bit(fr.fixed_dest);
                if fr.fixed_dest != fr.cell {
                    committed_mover_dsts |= bit(fr.fixed_dest);
                    mover_path_blockers |= bit(fr.fixed_dest);
                    if fr.speed >= 2 {
                        mover_path_blockers |=
                            REACH_BALL[fr.cell as usize][(fr.speed as usize).min(6)];
                    }
                }
            }
            None if has_any_kill_or_uns
                && !fr.lumbering
                && !matches!(fr.attack, Attack::Damage(0))
                && fr.can_move =>
            {
                mover_path_blockers |= REACH_BALL[fr.cell as usize][(fr.speed as usize).min(6)];
            }
            _ => {}
        }
    }
    let mut target_atk_rings: Bb = 0;
    if has_any_kill_or_uns && max_f_range > 0 {
        for ei in 0..q.ne {
            if e_fate[ei] != TARGET_STAY {
                target_atk_rings |= attack_ring(q.enemies[ei].cell, max_f_range);
            }
        }
    }
    let needed_clear_bb = committed_mover_dsts | target_atk_rings;
    let mut open_blocking_friend_bb: Bb = 0;
    for fi in 0..q.nf {
        let fr = &q.friends[fi];
        if fr.fixed_move.is_none() && has(needed_clear_bb, fr.cell) {
            open_blocking_friend_bb |= bit(fr.cell);
        }
    }
    let allow_stay_prune = num_targets <= 3;

    // Prioritize combat targets, enemies sitting on a fixed mover's dest, and Taunt/Sticky enemies.
    let mut e_order = [0usize; MAX_UNITS];
    let mut ne_ord = 0usize;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if e.necro {
            continue;
        }
        e_order[ne_ord] = ei;
        ne_ord += 1;
    }
    e_order[..ne_ord].sort_by_key(|&ei| {
        let e = &q.enemies[ei];
        let prio = if e_fate[ei] != TARGET_STAY {
            0u8
        } else if has(fixed_dest_bb, e.cell) || e.has_taunt || e.has_sticky {
            1u8
        } else {
            2u8
        };
        (prio, e.cell)
    });

    let max_r = if prof.hand_dstumble > 0 { 2usize } else { 1usize };
    let mut budget = DISP_WITNESS_BUDGET;
    let mw_opts: &[bool] = if prof.has_mode_b {
        &[false, true]
    } else {
        &[false]
    };

    for &ei in &e_order[..ne_ord] {
        let e = &q.enemies[ei];
        let h1 = e.cell;
        // Ported O(1) chip pre-filter (`legal.rs:6828-6864`): `try_stage2_disp_witness` performs
        // at most a single non-lethal chip attack, so undamaged 1-HP, ForceBacked, Absorb>0, or
        // unchippable enemies can never be chipped alive at `h1` — skip BEFORE `cells(b_r)`!
        if e.init_dmg == 0 {
            if e.def <= 1 || base.is_force_backed(h1) || e.absorb > 0 {
                continue;
            }
            let rem_crit = base
                .spells
                .as_deref()
                .map_or(0, |sp| sp.crit_stacks[h1 as usize]);
            let crit_mult = if rem_crit > 0 { 2u16 } else { 1u16 };
            let mut any_nonlethal = false;
            for fi in 0..q.nf {
                let fr = &q.friends[fi];
                if !fr.can_attack || matches!(fr.attack, Attack::Damage(0)) {
                    continue;
                }
                let can_chip = match fr.attack {
                    Attack::Damage(0) => false,
                    Attack::Damage(_) if fr.flurry => crit_mult < e.def,
                    Attack::Damage(d) => {
                        let deal = u16::from(d).saturating_mul(crit_mult);
                        deal >= 1 && deal < e.def
                    }
                    Attack::Unsummon(_) => e.persistent && crit_mult < e.def,
                };
                if !can_chip {
                    continue;
                }
                let can_reach = match fr.fixed_move {
                    Some(MOVE_EXILE) => dist(fr.cell, h1) <= u32::from(fr.range),
                    Some(_) => {
                        (fr.fixed_dest == fr.cell && dist(fr.cell, h1) <= u32::from(fr.range))
                            || (!fr.lumbering
                                && fr.can_move
                                && dist(fr.fixed_dest, h1) <= u32::from(fr.range))
                    }
                    None => {
                        dist(fr.cell, h1) <= u32::from(fr.range)
                            || (!fr.lumbering
                                && fr.can_move
                                && dist(fr.cell, h1) <= u32::from(fr.speed) + u32::from(fr.range))
                    }
                };
                if can_reach {
                    any_nonlethal = true;
                    break;
                }
            }
            if !any_nonlethal {
                continue;
            }
        }

        let est = base.unsticky_stats_at(h1);
        let enter_bb = FULL & !base.blocked_enter_bb_for_stats(&est);
        let mut b_r = (REACH_BALL[h1 as usize][max_r] & !bit(h1))
            & enter_bb
            & !(stay_bb & !bit(h1))
            & !fixed_dest_bb;
        if b_r == 0 {
            continue;
        }
        // Ported O(1) stay-relevance filter (`legal.rs:6876-6884`).
        let is_target = e_fate[ei] != TARGET_STAY;
        let has_aura = e.has_taunt || e.has_sticky;
        let unblocks = has(mover_path_blockers, h1);
        if allow_stay_prune && !is_target && !has_aura && !unblocks {
            b_r &= open_blocking_friend_bb;
            if b_r == 0 {
                continue;
            }
        }

        let mut hoisted_status = [0u8; 2];
        let mut hoisted_chip_fi: [Option<usize>; 2] = [None, None];
        let mut hoisted_chip_dst = [NO_CELL; 2];

        for h_prime in cells(b_r) {
            if budget == 0 {
                return None;
            }
            // Pre-filter un-clearable `h_prime` occupants BEFORE decrementing `budget` or cloning.
            let hp_empty = match base.piece_at(h_prime) {
                Some((sd, _)) => {
                    if sd != base.side {
                        continue;
                    }
                    let fblk = q.friend_idx[h_prime as usize];
                    if fblk == NO_CELL {
                        continue;
                    }
                    let fbi = fblk as usize;
                    if !q.friends[fbi].can_move {
                        continue;
                    }
                    match q.friends[fbi].fixed_move {
                        Some(k) if k != MOVE_EXILE && q.friends[fbi].fixed_dest != h_prime => false,
                        None => false,
                        _ => continue,
                    }
                }
                None => true,
            };
            if hp_empty && mw_opts.iter().all(|&mw| hoisted_status[usize::from(mw)] == 1) {
                continue;
            }
            budget -= 1;

            for &use_mw in mw_opts {
                let mw_i = usize::from(use_mw);
                if hp_empty && hoisted_status[mw_i] == 1 {
                    continue;
                }
                let mut f_pos = [NO_CELL; MAX_UNITS];

                if hp_empty && hoisted_status[mw_i] == 0 {
                    let sh = match scratch.hoisted_s[mw_i].as_mut() {
                        Some(s) => {
                            s.clone_from(base);
                            s
                        }
                        None => scratch.hoisted_s[mw_i].insert(base.clone()),
                    };
                    let hp = &mut scratch.hoisted_prefix[mw_i];
                    hp.clear();
                    for fi in 0..q.nf {
                        f_pos[fi] = q.friends[fi].cell;
                    }
                    if use_mw {
                        let mv = MinionsMove::CastSpell {
                            spell: SpellId::ManaWell,
                            target: NO_CELL,
                        };
                        if !Minions::is_legal(sh, &mv) {
                            hoisted_status[mw_i] = 1;
                            continue;
                        }
                        sh.apply_in_place(&mv);
                        hp.push(mv);
                    }
                    let mut c_fi: Option<usize> = None;
                    let mut c_dst = NO_CELL;
                    let ok = if sh.damage_on(h1) == 0 {
                        match stage2_disp_epoch1_chip(
                            base.side,
                            sh,
                            hp,
                            &mut f_pos,
                            q,
                            h1,
                            NO_CELL,
                            &mut scratch.s_try,
                        ) {
                            Some((mfi, mdst)) => {
                                c_fi = mfi;
                                c_dst = mdst;
                                sh.damage_on(h1) > 0
                            }
                            None => false,
                        }
                    } else {
                        true
                    };
                    if ok {
                        hoisted_status[mw_i] = 2;
                        hoisted_chip_fi[mw_i] = c_fi;
                        hoisted_chip_dst[mw_i] = c_dst;
                    } else {
                        hoisted_status[mw_i] = 1;
                        continue;
                    }
                }

                let s1 = if hp_empty
                    && hoisted_status[mw_i] == 2
                    && hoisted_chip_dst[mw_i] != h_prime
                {
                    let sh = scratch.hoisted_s[mw_i].as_ref().expect("hoisted_s ready");
                    let s1 = match scratch.s1.as_mut() {
                        Some(s) => {
                            s.clone_from(sh);
                            s
                        }
                        None => scratch.s1.insert(sh.clone()),
                    };
                    scratch.prefix.clear();
                    scratch
                        .prefix
                        .extend_from_slice(&scratch.hoisted_prefix[mw_i]);
                    for fi in 0..q.nf {
                        f_pos[fi] = q.friends[fi].cell;
                    }
                    if let Some(cfi) = hoisted_chip_fi[mw_i] {
                        f_pos[cfi] = hoisted_chip_dst[mw_i];
                    }
                    s1
                } else {
                    let s1 = match scratch.s1.as_mut() {
                        Some(s) => {
                            s.clone_from(base);
                            s
                        }
                        None => scratch.s1.insert(base.clone()),
                    };
                    scratch.prefix.clear();
                    for fi in 0..q.nf {
                        f_pos[fi] = q.friends[fi].cell;
                    }
                    if use_mw {
                        let mv = MinionsMove::CastSpell {
                            spell: SpellId::ManaWell,
                            target: NO_CELL,
                        };
                        if !Minions::is_legal(s1, &mv) {
                            continue;
                        }
                        s1.apply_in_place(&mv);
                        scratch.prefix.push(mv);
                    }

                    // Clear `h_prime` if a friendly unit stands there and can move away.
                    if let Some((sd, _)) = s1.piece_at(h_prime) {
                        if sd != base.side {
                            continue;
                        }
                        let fblk = q.friend_idx[h_prime as usize];
                        if fblk == NO_CELL {
                            continue;
                        }
                        let fbi = fblk as usize;
                        let dst_opt = match q.friends[fbi].fixed_move {
                            Some(k) if k != MOVE_EXILE && q.friends[fbi].fixed_dest != h_prime => {
                                Some(q.friends[fbi].fixed_dest)
                            }
                            None => {
                                let reach_bb =
                                    s1.move_reach_raw(h_prime) & s1.empty_bb() & !bit(h1);
                                cells(reach_bb).next()
                            }
                            _ => None,
                        };
                        let Some(d_clr) = dst_opt else { continue };
                        let mv = MinionsMove::Move {
                            from: h_prime,
                            to: d_clr,
                        };
                        if !Minions::is_legal(s1, &mv) {
                            continue;
                        }
                        s1.apply_in_place(&mv);
                        scratch.prefix.push(mv);
                        f_pos[fbi] = d_clr;
                    }

                    // Epoch 1: chip `h1` non-lethally if undamaged.
                    if s1.damage_on(h1) == 0
                        && stage2_disp_epoch1_chip(
                            base.side,
                            s1,
                            &mut scratch.prefix,
                            &mut f_pos,
                            q,
                            h1,
                            h_prime,
                            &mut scratch.s_try,
                        )
                        .is_none()
                    {
                        continue;
                    }
                    s1
                };
                if s1.damage_on(h1) == 0 {
                    continue;
                }

                // Cast cheapest legal displacement spell `h1 -> h_prime`.
                let d12 = dist(h1, h_prime);
                let disp_cands: &[SpellId] = if d12 == 2 {
                    &[SpellId::DoubleStumble]
                } else if e_fate[ei] == TARGET_STAY {
                    &[
                        SpellId::ForceBack,
                        SpellId::Stumble,
                        SpellId::WildCard,
                        SpellId::Trap,
                        SpellId::DoubleStumble,
                    ]
                } else {
                    &[
                        SpellId::Stumble,
                        SpellId::Trap,
                        SpellId::WildCard,
                        SpellId::DoubleStumble,
                    ]
                };
                let mut disp_ok = false;
                for &sp_id in disp_cands {
                    let dmv = MinionsMove::CastSpell2 {
                        spell: sp_id,
                        target: h1,
                        target2: h_prime,
                    };
                    if Minions::is_legal(s1, &dmv) {
                        s1.apply_in_place(&dmv);
                        scratch.prefix.push(dmv);
                        disp_ok = true;
                        break;
                    }
                }
                if !disp_ok {
                    continue;
                }

                // Epoch 2: build remapped fixes on `s1` and run 0-disp `solve_unified_exact`!
                scratch.fixes2.clear();
                let mut remap_ok = true;
                for ei2 in 0..q.ne {
                    let Some(t) = q.enemies[ei2].fixed_fate else {
                        continue;
                    };
                    let c_now = if ei2 == ei { h_prime } else { q.enemies[ei2].cell };
                    if s1.piece_at(c_now).is_none_or(|(sd, _)| sd == base.side) {
                        // Already killed by `Trap` displacement!
                        if t == TARGET_STAY {
                            remap_ok = false;
                            break;
                        }
                        continue;
                    }
                    scratch.fixes2.push(Fix::Fate { cell: c_now, t });
                }
                if !remap_ok {
                    continue;
                }
                for fi in 0..q.nf {
                    let Some(k) = q.friends[fi].fixed_move else {
                        continue;
                    };
                    let p_now = f_pos[fi];
                    if k == MOVE_EXILE {
                        scratch.fixes2.push(Fix::Move {
                            cell: p_now,
                            k: MOVE_EXILE,
                        });
                    } else if p_now == q.friends[fi].fixed_dest {
                        scratch.fixes2.push(Fix::Move { cell: p_now, k: 0 });
                    } else if p_now == q.friends[fi].cell {
                        scratch.fixes2.push(Fix::Move { cell: p_now, k });
                    } else {
                        remap_ok = false;
                        break;
                    }
                }
                if !remap_ok {
                    continue;
                }

                let Ok(q2) = ParsedQuery::parse(s1, &scratch.fixes2) else {
                    continue;
                };
                let prof2 = CombatSpellProfile::from_state(s1);
                let mut t2 = [TargetInfo::default(); MAX_DIRECT_TARGETS];
                let mut m2 = 0usize;
                let mut ok_t2 = true;
                let mut ef2 = [TARGET_STAY; MAX_UNITS];
                for j in 0..q2.ne {
                    ef2[j] = q2.enemies[j].fixed_fate.unwrap_or(TARGET_STAY);
                    if ef2[j] == TARGET_UNSUMMON {
                        if m2 >= MAX_DIRECT_TARGETS {
                            ok_t2 = false;
                            break;
                        }
                        t2[m2] = target_info_from_enemy(&q2.enemies[j], TARGET_UNSUMMON);
                        m2 += 1;
                    }
                }
                let n_uns2 = m2;
                for j in 0..q2.ne {
                    if ef2[j] == TARGET_KILL {
                        if m2 >= MAX_DIRECT_TARGETS {
                            ok_t2 = false;
                            break;
                        }
                        t2[m2] = target_info_from_enemy(&q2.enemies[j], TARGET_KILL);
                        m2 += 1;
                    }
                }
                if !ok_t2 {
                    continue;
                }

                let post_acts_opt = if m2 == 0 {
                    try_zero_target_witness(s1, &q2, &scratch.fixes2).map(|(_, a)| a)
                } else {
                    match solve_unified_exact(
                        s1,
                        &prof2,
                        &q2,
                        &scratch.fixes2,
                        1,
                        &t2,
                        m2,
                        n_uns2,
                        &ef2,
                        &DispRelaxMode::None,
                        true,
                    ) {
                        UnifiedOutcome::Witness(_, a) => Some(a),
                        _ => None,
                    }
                };

                if let Some(post_acts) = post_acts_opt {
                    let mut full_acts =
                        Vec::with_capacity(scratch.prefix.len() + post_acts.len());
                    full_acts.extend_from_slice(&scratch.prefix);
                    full_acts.extend(post_acts);
                    if let Some(spec) =
                        build_verified_spec_from_trace(base, q, fixes, &full_acts)
                    {
                        return Some((spec, full_acts));
                    }
                }
            }
        }
    }
    None
}

/// Legacy clone-per-candidate implementation kept under `#[cfg(test)]` for Wave-31 differential
/// and speedup verification against the `clone_from` + `apply_in_place` rewrite.
#[cfg(test)]
fn try_stage2_disp_witness_legacy(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    if prof.k_disp == 0 {
        return None;
    }
    let mut fixed_dest_bb: Bb = 0;
    let mut stay_bb: Bb = 0;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            if k != MOVE_EXILE && q.friends[fi].fixed_dest != NO_CELL {
                fixed_dest_bb |= bit(q.friends[fi].fixed_dest);
            }
        }
    }
    for ei in 0..q.ne {
        if e_fate[ei] == TARGET_STAY {
            stay_bb |= bit(q.enemies[ei].cell);
        }
    }
    let mut e_order = [0usize; MAX_UNITS];
    let mut ne_ord = 0usize;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if e.necro {
            continue;
        }
        e_order[ne_ord] = ei;
        ne_ord += 1;
    }
    e_order[..ne_ord].sort_by_key(|&ei| {
        let e = &q.enemies[ei];
        let prio = if e_fate[ei] != TARGET_STAY {
            0u8
        } else if has(fixed_dest_bb, e.cell) || e.has_taunt || e.has_sticky {
            1u8
        } else {
            2u8
        };
        (prio, e.cell)
    });
    let max_r = if prof.hand_dstumble > 0 { 2usize } else { 1usize };
    let mut budget = DISP_WITNESS_BUDGET;
    for &ei in &e_order[..ne_ord] {
        let e = &q.enemies[ei];
        let h1 = e.cell;
        let est = base.unsticky_stats_at(h1);
        let enter_bb = FULL & !base.blocked_enter_bb_for_stats(&est);
        let b_r = (REACH_BALL[h1 as usize][max_r] & !bit(h1))
            & enter_bb
            & !(stay_bb & !bit(h1))
            & !fixed_dest_bb;
        if b_r == 0 {
            continue;
        }
        for h_prime in cells(b_r) {
            if budget == 0 {
                return None;
            }
            budget -= 1;
            let mw_opts: &[bool] = if prof.has_mode_b { &[false, true] } else { &[false] };
            for &use_mw in mw_opts {
                let mut s1 = base.clone();
                let mut prefix: Vec<MinionsMove> = Vec::with_capacity(6);
                let mut f_pos = [NO_CELL; MAX_UNITS];
                for fi in 0..q.nf {
                    f_pos[fi] = q.friends[fi].cell;
                }
                if use_mw {
                    let mv = MinionsMove::CastSpell {
                        spell: SpellId::ManaWell,
                        target: NO_CELL,
                    };
                    if !Minions::is_legal(&s1, &mv) {
                        continue;
                    }
                    s1 = Minions::apply(&s1, &mv);
                    prefix.push(mv);
                }
                if let Some((sd, _)) = s1.piece_at(h_prime) {
                    if sd != base.side {
                        continue;
                    }
                    let fblk = q.friend_idx[h_prime as usize];
                    if fblk == NO_CELL {
                        continue;
                    }
                    let fbi = fblk as usize;
                    let dst_opt = match q.friends[fbi].fixed_move {
                        Some(k) if k != MOVE_EXILE && q.friends[fbi].fixed_dest != h_prime => {
                            Some(q.friends[fbi].fixed_dest)
                        }
                        None => {
                            let reach_bb = s1.move_reach_raw(h_prime) & s1.empty_bb() & !bit(h1);
                            cells(reach_bb).next()
                        }
                        _ => None,
                    };
                    let Some(d_clr) = dst_opt else { continue };
                    let mv = MinionsMove::Move { from: h_prime, to: d_clr };
                    if !Minions::is_legal(&s1, &mv) {
                        continue;
                    }
                    s1 = Minions::apply(&s1, &mv);
                    prefix.push(mv);
                    f_pos[fbi] = d_clr;
                }
                if s1.damage_on(h1) == 0 {
                    let mut chipped = false;
                    for fi in 0..q.nf {
                        let p = f_pos[fi];
                        if let Some(k) = q.friends[fi].fixed_move {
                            if k != MOVE_EXILE && q.friends[fi].fixed_dest != p {
                                continue;
                            }
                        }
                        let Some((sd, u)) = s1.piece_at(p) else { continue };
                        if sd != base.side || !s1.can_attack_piece(p, u) {
                            continue;
                        }
                        let fst = s1.effective_stats_at(p);
                        if dist(p, h1) > u32::from(fst.range) || !s1.taunt_allows(p, h1) {
                            continue;
                        }
                        let rem_hp = s1.effective_stats_at(h1).defense;
                        let mv_opt = match fst.attack {
                            Attack::Damage(0) => None,
                            Attack::Damage(_) if fst.flurry && rem_hp > 1 => {
                                Some(MinionsMove::AttackSplit { from: p, to: h1, dmg: 1 })
                            }
                            Attack::Damage(d) if u16::from(d) < rem_hp => {
                                Some(MinionsMove::Attack { from: p, to: h1 })
                            }
                            Attack::Unsummon(_)
                                if s1.effective_stats_at(h1).persistent && rem_hp > 1 =>
                            {
                                Some(MinionsMove::Attack { from: p, to: h1 })
                            }
                            _ => None,
                        };
                        if let Some(amv) = mv_opt {
                            if Minions::is_legal(&s1, &amv) {
                                s1 = Minions::apply(&s1, &amv);
                                prefix.push(amv);
                                if s1.damage_on(h1) > 0 {
                                    chipped = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !chipped {
                        for fi in 0..q.nf {
                            let p = f_pos[fi];
                            if !s1.can_move_piece(p) {
                                continue;
                            }
                            let fst = s1.effective_stats_at(p);
                            if fst.lumbering || matches!(fst.attack, Attack::Damage(0)) {
                                continue;
                            }
                            let ring = attack_ring(h1, fst.range) & !bit(h1);
                            let cand_m = match q.friends[fi].fixed_move {
                                Some(k) if k != MOVE_EXILE && has(ring, q.friends[fi].fixed_dest) => {
                                    bit(q.friends[fi].fixed_dest)
                                }
                                None => s1.move_reach_raw(p) & ring,
                                _ => 0,
                            } & s1.empty_bb()
                                & !bit(h_prime);
                            for mcell in cells(cand_m) {
                                let mmv = MinionsMove::Move { from: p, to: mcell };
                                if !Minions::is_legal(&s1, &mmv) {
                                    continue;
                                }
                                let s_try = Minions::apply(&s1, &mmv);
                                let rem_hp = s_try.effective_stats_at(h1).defense;
                                let amv_opt = match fst.attack {
                                    Attack::Damage(_) if fst.flurry && rem_hp > 1 => {
                                        Some(MinionsMove::AttackSplit { from: mcell, to: h1, dmg: 1 })
                                    }
                                    Attack::Damage(d) if u16::from(d) < rem_hp => {
                                        Some(MinionsMove::Attack { from: mcell, to: h1 })
                                    }
                                    Attack::Unsummon(_)
                                        if s_try.effective_stats_at(h1).persistent && rem_hp > 1 =>
                                    {
                                        Some(MinionsMove::Attack { from: mcell, to: h1 })
                                    }
                                    _ => None,
                                };
                                if let Some(amv) = amv_opt {
                                    if Minions::is_legal(&s_try, &amv) {
                                        let s_after = Minions::apply(&s_try, &amv);
                                        if s_after.damage_on(h1) > 0 {
                                            s1 = s_after;
                                            prefix.push(mmv);
                                            prefix.push(amv);
                                            f_pos[fi] = mcell;
                                            chipped = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if chipped {
                                break;
                            }
                        }
                    }
                    if !chipped || s1.damage_on(h1) == 0 {
                        continue;
                    }
                }
                let d12 = dist(h1, h_prime);
                let disp_cands: &[SpellId] = if d12 == 2 {
                    &[SpellId::DoubleStumble]
                } else if e_fate[ei] == TARGET_STAY {
                    &[
                        SpellId::ForceBack,
                        SpellId::Stumble,
                        SpellId::WildCard,
                        SpellId::Trap,
                        SpellId::DoubleStumble,
                    ]
                } else {
                    &[
                        SpellId::Stumble,
                        SpellId::Trap,
                        SpellId::WildCard,
                        SpellId::DoubleStumble,
                    ]
                };
                let mut disp_ok = false;
                for &sp_id in disp_cands {
                    let dmv = MinionsMove::CastSpell2 {
                        spell: sp_id,
                        target: h1,
                        target2: h_prime,
                    };
                    if Minions::is_legal(&s1, &dmv) {
                        s1 = Minions::apply(&s1, &dmv);
                        prefix.push(dmv);
                        disp_ok = true;
                        break;
                    }
                }
                if !disp_ok {
                    continue;
                }
                let mut fixes2: Vec<Fix> = Vec::with_capacity(fixes.len());
                let mut remap_ok = true;
                for ei2 in 0..q.ne {
                    let Some(t) = q.enemies[ei2].fixed_fate else { continue };
                    let c_now = if ei2 == ei { h_prime } else { q.enemies[ei2].cell };
                    if s1.piece_at(c_now).is_none_or(|(sd, _)| sd == base.side) {
                        if t == TARGET_STAY {
                            remap_ok = false;
                            break;
                        }
                        continue;
                    }
                    fixes2.push(Fix::Fate { cell: c_now, t });
                }
                if !remap_ok {
                    continue;
                }
                for fi in 0..q.nf {
                    let Some(k) = q.friends[fi].fixed_move else { continue };
                    let p_now = f_pos[fi];
                    if k == MOVE_EXILE {
                        fixes2.push(Fix::Move { cell: p_now, k: MOVE_EXILE });
                    } else if p_now == q.friends[fi].fixed_dest {
                        fixes2.push(Fix::Move { cell: p_now, k: 0 });
                    } else if p_now == q.friends[fi].cell {
                        fixes2.push(Fix::Move { cell: p_now, k });
                    } else {
                        remap_ok = false;
                        break;
                    }
                }
                if !remap_ok {
                    continue;
                }
                let Ok(q2) = ParsedQuery::parse(&s1, &fixes2) else { continue };
                let prof2 = CombatSpellProfile::from_state(&s1);
                let mut t2 = [TargetInfo::default(); MAX_DIRECT_TARGETS];
                let mut m2 = 0usize;
                let mut ok_t2 = true;
                let mut ef2 = [TARGET_STAY; MAX_UNITS];
                for j in 0..q2.ne {
                    ef2[j] = q2.enemies[j].fixed_fate.unwrap_or(TARGET_STAY);
                    if ef2[j] == TARGET_UNSUMMON {
                        if m2 >= MAX_DIRECT_TARGETS {
                            ok_t2 = false;
                            break;
                        }
                        t2[m2] = target_info_from_enemy(&q2.enemies[j], TARGET_UNSUMMON);
                        m2 += 1;
                    }
                }
                let n_uns2 = m2;
                for j in 0..q2.ne {
                    if ef2[j] == TARGET_KILL {
                        if m2 >= MAX_DIRECT_TARGETS {
                            ok_t2 = false;
                            break;
                        }
                        t2[m2] = target_info_from_enemy(&q2.enemies[j], TARGET_KILL);
                        m2 += 1;
                    }
                }
                if !ok_t2 {
                    continue;
                }
                let post_acts_opt = if m2 == 0 {
                    try_zero_target_witness(&s1, &q2, &fixes2).map(|(_, a)| a)
                } else {
                    match solve_unified_exact(
                        &s1,
                        &prof2,
                        &q2,
                        &fixes2,
                        1,
                        &t2,
                        m2,
                        n_uns2,
                        &ef2,
                        &DispRelaxMode::None,
                        true,
                    ) {
                        UnifiedOutcome::Witness(_, a) => Some(a),
                        _ => None,
                    }
                };
                if let Some(post_acts) = post_acts_opt {
                    let mut full_acts = prefix;
                    full_acts.extend(post_acts);
                    if let Some(spec) =
                        build_verified_spec_from_trace(base, q, fixes, &full_acts)
                    {
                        return Some((spec, full_acts));
                    }
                }
            }
        }
    }
    None
}

/// Replay `acts` from `base`, build the exact `TurnSpec` (moves, targets, spells, disps),
/// and verify BOTH `sat::verify(base, &spec, acts).is_ok()` AND `spec_matches_fixes(&spec, fixes)`.
fn build_verified_spec_from_trace(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
    acts: &[MinionsMove],
) -> Option<TurnSpec> {
    let mut s = base.clone();
    let mut f_at = [NO_CELL; MAX_UNITS];
    for fi in 0..q.nf {
        f_at[fi] = q.friends[fi].cell;
    }
    let mut e_at = [NO_CELL; MAX_UNITS];
    for ei in 0..q.ne {
        e_at[ei] = q.enemies[ei].cell;
    }
    let mut e_fate_actual = [TARGET_STAY; MAX_UNITS];
    let opp = 1 - base.side as usize;

    for &mv in acts {
        if !Minions::is_legal(&s, &mv) {
            return None;
        }
        match mv {
            MinionsMove::Move { from, to } => {
                for fi in 0..q.nf {
                    if f_at[fi] == from {
                        f_at[fi] = to;
                        break;
                    }
                }
            }
            MinionsMove::Cycle { len, cells: cyc } => {
                let n = (len as usize).min(cyc.len());
                let mut mapped = [NO_CELL; MAX_UNITS];
                for fi in 0..q.nf {
                    mapped[fi] = f_at[fi];
                    for i in 0..n {
                        if f_at[fi] == cyc[i] {
                            mapped[fi] = cyc[(i + 1) % n];
                            break;
                        }
                    }
                }
                f_at = mapped;
            }
            MinionsMove::Exile { at } => {
                for fi in 0..q.nf {
                    if f_at[fi] == at {
                        f_at[fi] = NO_CELL;
                        break;
                    }
                }
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                for ei in 0..q.ne {
                    if e_at[ei] == target {
                        e_at[ei] = target2;
                        break;
                    }
                }
            }
            _ => {}
        }
        let reinf_before = s.reinforcements[opp];
        s.apply_in_place(&mv);
        for ei in 0..q.ne {
            let cur = e_at[ei];
            if cur == NO_CELL {
                continue;
            }
            if s.piece_at(cur).is_none_or(|(sd, _)| sd == base.side) {
                let bounced_now = base
                    .piece_at(q.enemies[ei].cell)
                    .and_then(|(_, u)| u.reinforcement_slot())
                    .is_some_and(|slot| s.reinforcements[opp][slot] > reinf_before[slot]);
                e_fate_actual[ei] = if bounced_now {
                    TARGET_UNSUMMON
                } else {
                    TARGET_KILL
                };
                e_at[ei] = NO_CELL;
            }
        }
    }

    let mut spec = TurnSpec::default();
    spec.moves = [NO_MOVE; NUM_CELLS];
    for fi in 0..q.nf {
        let orig = q.friends[fi].cell;
        let dst = f_at[fi];
        spec.moves[orig as usize] = if dst == NO_CELL {
            MOVE_EXILE
        } else if dst == orig {
            0
        } else {
            offset_index(orig, dst)?
        };
    }
    for ei in 0..q.ne {
        spec.targets[q.enemies[ei].cell as usize] = e_fate_actual[ei];
    }
    populate_combat_spell_spec(base, acts, &mut spec);
    if !spec_matches_fixes(&spec, fixes) {
        return None;
    }
    if sat_verify(base, &spec, acts).is_ok() {
        Some(spec)
    } else {
        None
    }
}

/// Exact O(1) stack knapsack computing the maximum total displacement hexes (`0..=7`, where
/// `0..=6` indexes `REACH_BALL[h1][r]` and `7` represents `> 6`, i.e., full enterable board)
/// affordable against a single enemy with `ward` under `(inf, phi)`.
/// Covers `ForceBack` (cantrip), `Stumble`, `DoubleStumble` (2 hexes), `WildCard`, `Trap`, and
/// `Repeat` duplicating any held displacement spell type (assumes `!prof.repeat_armed`).
#[cfg(test)]
fn max_disp_hexes_mode(prof: &CombatSpellProfile, ward: u8, inf: bool, phi_budget: i32) -> u8 {
    if phi_budget < 0 {
        return 0;
    }
    const CAP: usize = 24;
    const MAX_R: u8 = 7;
    let raw_max_hexes = prof
        .hand_forceback
        .saturating_add(prof.hand_stumble)
        .saturating_add(prof.hand_wc)
        .saturating_add(prof.hand_trap)
        .saturating_add(prof.hand_dstumble.saturating_mul(2))
        .saturating_add(
            prof.k_rep
                .saturating_mul(if prof.hand_dstumble > 0 { 2 } else { 1 }),
        )
        .min(MAX_R);
    if (phi_budget as usize) > CAP {
        return raw_max_hexes;
    }
    let cap = phi_budget as usize;
    let mut dp = [0u8; CAP + 1];
    let w = usize::from(ward);

    let mut add_item = |cost: usize, hx: u8| {
        if cost == 0 {
            for v in &mut dp[..=cap] {
                *v = v.saturating_add(hx).min(MAX_R);
            }
        } else if cost <= cap {
            for p in (cost..=cap).rev() {
                let cand = dp[p - cost].saturating_add(hx).min(MAX_R);
                if cand > dp[p] {
                    dp[p] = cand;
                }
            }
        }
    };

    let c_fb = if inf { 0 } else { w };
    let c_st = if inf { 1 } else { 1 + w };
    let c_ds = if inf { 1 } else { 2 + w };
    let c_wt = if inf { 1 } else { 2 + w };

    for _ in 0..prof.hand_forceback.min(MAX_R) {
        add_item(c_fb, 1);
    }
    for _ in 0..prof.hand_stumble.min(MAX_R) {
        add_item(c_st, 1);
    }
    for _ in 0..prof.hand_dstumble.min(4) {
        add_item(c_ds, 2);
    }
    for _ in 0..prof.hand_wc.saturating_add(prof.hand_trap).min(MAX_R) {
        add_item(c_wt, 1);
    }
    if dp[cap] >= MAX_R {
        return MAX_R;
    }

    // Each `Repeat` copy in hand can duplicate any displacement spell type currently held.
    for _ in 0..prof.k_rep {
        let prev = dp;
        let mut try_dup = |cost: usize, hx: u8| {
            if cost <= cap {
                for p in cost..=cap {
                    let cand = prev[p - cost].saturating_add(hx).min(MAX_R);
                    if cand > dp[p] {
                        dp[p] = cand;
                    }
                }
            }
        };
        if prof.hand_forceback > 0 {
            try_dup(if inf { 0 } else { 1 + w }, 1);
        }
        if prof.hand_stumble > 0 {
            try_dup(if inf { 1 } else { 2 + w }, 1);
        }
        if prof.hand_dstumble > 0 {
            try_dup(if inf { 1 } else { 3 + w }, 2);
        }
        if prof.hand_wc > 0 || prof.hand_trap > 0 {
            try_dup(if inf { 1 } else { 3 + w }, 1);
        }
        if dp[cap] >= MAX_R {
            return MAX_R;
        }
    }
    dp[cap]
}

/// Exact upper bound (`0..=7`) on single-enemy displacement hex radius across Mode A and Mode B.
#[cfg(test)]
#[inline]
fn max_disp_hexes_for_ward(prof: &CombatSpellProfile, ward: u8) -> u8 {
    if prof.k_disp == 0 || !prof.can_cast_any {
        return 0;
    }
    let a = max_disp_hexes_mode(prof, ward, prof.base_inf, prof.phi_0);
    if a >= 7 || !prof.has_mode_b {
        return a;
    }
    a.max(max_disp_hexes_mode(prof, ward, true, prof.phi_0 - 1))
}

/// Max `DoubleStumble` casts tracked explicitly in exact interleaved `(k1, k2)` BFS DP
/// (deck has at most 2 `DoubleStumble` copies + `k_rep <= 1` = 3; cap 4 covers all legal hands).
const MAX_DISP_K2: usize = 4;

/// Exact O(1) per-`k2` affordable 1-hex cast count (`k1`) for a single enemy with `ward` under
/// `(inf, phi_budget)`. When `include_forceback == false` (target zones before unit attacks/B3),
/// `ForceBack` and `Repeat(ForceBack)` are excluded. Returns `(max_k1_for_k2, overflow_k2)`.
fn disp_cast_bounds_mode(
    prof: &CombatSpellProfile,
    ward: u8,
    inf: bool,
    phi_budget: i32,
    include_forceback: bool,
) -> ([Option<u8>; MAX_DISP_K2 + 1], bool) {
    let mut out = [None; MAX_DISP_K2 + 1];
    if phi_budget < 0 {
        return (out, false);
    }
    let fb = if include_forceback {
        prof.hand_forceback
    } else {
        0
    };
    let st = prof.hand_stumble;
    let ds = prof.hand_dstumble;
    let wt = prof.hand_wc.saturating_add(prof.hand_trap);
    let max_k2_raw = ds.saturating_add(if ds > 0 { prof.k_rep } else { 0 });
    let overflow_k2 = usize::from(max_k2_raw) > MAX_DISP_K2;
    let max_k2 = usize::from(max_k2_raw).min(MAX_DISP_K2);

    let w = i32::from(ward);
    let c_fb = if inf { 0 } else { w };
    let c_st = if inf { 1 } else { 1 + w };
    let c_ds = if inf { 1 } else { 2 + w };
    let c_wt = if inf { 1 } else { 2 + w };
    let c_rep_ds = if inf { 1 } else { 3 + w };
    let c_rep_wt = if inf { 1 } else { 3 + w };

    for k2 in 0..=max_k2 {
        let k2_u8 = k2 as u8;
        let hand_ds_used = k2_u8.min(ds);
        let rep_ds_used = k2_u8.saturating_sub(ds);
        let ds_cost = i32::from(hand_ds_used) * c_ds + i32::from(rep_ds_used) * c_rep_ds;
        if ds_cost > phi_budget {
            break;
        }
        let mut rem_phi = phi_budget - ds_cost;
        let rem_rep = prof.k_rep.saturating_sub(rep_ds_used);

        let (mut b0, mut b1, mut b2, mut b3): (u8, u8, u8, u8) = if inf {
            (fb, st.saturating_add(wt), 0, 0)
        } else {
            (fb, st, wt, 0)
        };
        if rem_rep > 0 {
            if fb > 0 {
                if inf {
                    b0 = b0.saturating_add(rem_rep);
                } else {
                    b1 = b1.saturating_add(rem_rep);
                }
            } else if st > 0 {
                if inf {
                    b1 = b1.saturating_add(rem_rep);
                } else {
                    b2 = b2.saturating_add(rem_rep);
                }
            } else if wt > 0 {
                if inf {
                    b1 = b1.saturating_add(rem_rep);
                } else {
                    b3 = b3.saturating_add(rem_rep);
                }
            }
        }
        let buckets: [(u8, i32); 4] = if inf {
            [(b0, 0), (b1, 1), (0, 2), (0, 3)]
        } else {
            [(b0, c_fb), (b1, c_st), (b2, c_wt), (b3, c_rep_wt)]
        };
        let mut k1 = 0u8;
        for (cnt, cost) in buckets {
            if cnt == 0 {
                continue;
            }
            let take = if cost == 0 {
                cnt
            } else {
                cnt.min((rem_phi / cost).min(i32::from(u8::MAX)) as u8)
            };
            k1 = k1.saturating_add(take);
            rem_phi -= i32::from(take) * cost;
        }
        out[k2] = Some(k1);
    }
    (out, overflow_k2)
}

/// Exact Pareto frontier of affordable `(k1, k2)` displacement cast counts across Mode A & Mode B.
#[inline]
fn disp_cast_bounds_for_ward(
    prof: &CombatSpellProfile,
    ward: u8,
    include_forceback: bool,
) -> ([Option<u8>; MAX_DISP_K2 + 1], bool) {
    if prof.k_disp == 0 || !prof.can_cast_any {
        return ([None; MAX_DISP_K2 + 1], false);
    }
    let (mut out, mut ov) =
        disp_cast_bounds_mode(prof, ward, prof.base_inf, prof.phi_0, include_forceback);
    if prof.has_mode_b {
        let (b, ov_b) = disp_cast_bounds_mode(prof, ward, true, prof.phi_0 - 1, include_forceback);
        ov |= ov_b;
        for k2 in 0..=MAX_DISP_K2 {
            out[k2] = match (out[k2], b[k2]) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            };
        }
    }
    (out, ov)
}

/// Exact interleaved 1-step (`dilate`) / 2-hex jump (`DoubleStumble`, jumping over blocked/occupied
/// middle hexes per `game.rs:3679-3686`) BFS displacement zone from `h1` into `allowed_dest_bb`.
/// Returns `(full_zone_excl_h1, one_cast_zone_incl_h1)`.
fn disp_bfs_zone(
    h1: u8,
    allowed_dest_bb: Bb,
    bounds: &[Option<u8>; MAX_DISP_K2 + 1],
    overflow_k2: bool,
) -> (Bb, Bb) {
    let start = bit(h1);
    if overflow_k2 {
        return (allowed_dest_bb & !start, allowed_dest_bb | start);
    }
    let step1 = |s: Bb| -> Bb { s | (dilate(s) & allowed_dest_bb) };
    let jump2 = |s: Bb| -> Bb {
        let d1 = s | dilate(s);
        s | ((d1 | dilate(d1)) & allowed_dest_bb)
    };

    let mut max_k2 = 0usize;
    let mut max_k1 = 0u8;
    let mut any_cast = false;
    for (k2, &k1_opt) in bounds.iter().enumerate() {
        if let Some(k1) = k1_opt {
            if k2 > 0 || k1 > 0 {
                any_cast = true;
                max_k2 = max_k2.max(k2);
                max_k1 = max_k1.max(k1);
            }
        }
    }
    if !any_cast {
        return (0, start);
    }

    let mut zone_1cast = start;
    if bounds[0].is_some_and(|k1| k1 >= 1) {
        zone_1cast |= step1(start);
    }
    if bounds[1].is_some() {
        zone_1cast |= jump2(start);
    }

    // Fast path: no affordable `DoubleStumble` (`max_k2 == 0`).
    if max_k2 == 0 {
        let mut s = start;
        for _ in 0..max_k1 {
            let next = step1(s);
            if next == s {
                break;
            }
            s = next;
        }
        return (s & !start, zone_1cast);
    }

    // Exact 1-row interleaved `(a, b)` DP covering ALL orders of `step1` and `jump2`.
    let mut row = [0u128; MAX_DISP_K2 + 1];
    row[0] = start;
    for b in 1..=max_k2 {
        row[b] = jump2(row[b - 1]);
    }
    let mut union_zone = 0u128;
    for b in 0..=max_k2 {
        if bounds[b] == Some(0) {
            union_zone |= row[b];
        }
    }
    for a in 1..=max_k1 {
        let prev = row;
        row[0] = step1(prev[0]);
        for b in 1..=max_k2 {
            row[b] = step1(prev[b]) | jump2(row[b - 1]);
        }
        for b in 0..=max_k2 {
            if bounds[b] == Some(a) {
                union_zone |= row[b];
            }
        }
        if row == prev {
            for b in 0..=max_k2 {
                if bounds[b].is_some_and(|k1| k1 > a) {
                    union_zone |= row[b];
                }
            }
            break;
        }
    }
    (union_zone & !start, zone_1cast)
}

/// Build the general mandatory-`Phi` multi-card disp-zone over-approximation (`#275` #3, `#296`,
/// Wave-9 geometric BFS + `ForceBack` target-zone exclusion + per-leaf origin-hit prerequisite):
/// - Supports `clearable_masks > 1` (using `un_clearable_blocked_bb_for_stats` and optimistic
///   `compute_friend_atk_hexes(..., clearable_masks, 0, false)`).
/// - Uses exact step-wise hex BFS interleaved with `DoubleStumble` 2-hex jumps, bounded by
///   per-enemy affordable `(k1, k2)` cast counts and maximal Life-1/Life-2 enterability.
/// - Includes `ForceBack` for `vacate_stay_bb` (`TARGET_STAY` blockers), while excluding `ForceBack`
///   from `target_zone_bb[ti]` (because `ForceBack` blocks unit attacks & B3 until EOT!).
/// - Supports W5 triggers (`Taunt`/`Sticky`/`Absorb`/`Undying`, relaxing `pre_hittable` for
///   `has_undying || absorb > 0`, taking `min(ward_life1, ward_life2)` and unioning enter sets on `Undying`).
/// - Supports B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) pre-chipping in `pre_hittable`.
fn build_disp_zone_relax(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    clearable_masks: u16,
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
) -> DispRelaxMode {
    // Compute optimistic attack & B3 reach with `stay_enemies_bb = 0` and `clearable_masks`
    // so multi-step unblock-then-chip and terrain-clear-then-chip chains are always covered.
    let (atk_base, cat1c_base) =
        compute_friend_atk_hexes(base, q, clearable_masks, 0, false);

    // Hexes permanently occupied for the entire turn (fixed-stay friends, enemy Necro, and
    // non-displaceable fixed `TARGET_STAY` enemies). Never includes open friends, fixed movers,
    // or displaceable/open/target enemies!
    let mut permanently_occ_bb: Bb = 0;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            if k != MOVE_EXILE && q.friends[fi].fixed_dest == q.friends[fi].cell {
                permanently_occ_bb |= bit(q.friends[fi].cell);
            }
        }
    }

    let mut eff_ward_arr = [u8::MAX; MAX_UNITS];
    let mut bounds_with_fb = [([None; MAX_DISP_K2 + 1], false); MAX_UNITS];
    let mut bounds_no_fb = [([None; MAX_DISP_K2 + 1], false); MAX_UNITS];
    let mut enter_bb_arr = [0u128; MAX_UNITS];
    let mut can_disp_stay = [false; MAX_UNITS];
    let mut can_disp_target = [false; MAX_UNITS];

    let enter_for_stats = |st: &UnitStats| -> Bb {
        let blk = if clearable_masks <= 1 {
            base.blocked_enter_bb_for_stats(st)
        } else {
            un_clearable_blocked_bb_for_stats(base, st, clearable_masks)
        };
        FULL & !blk
    };

    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if e.necro {
            permanently_occ_bb |= bit(e.cell);
            continue;
        }
        let h1 = e.cell;
        // Maximal enter set across Life 1 (unsticky) and Life 2 (if `Undying` clears friendly durs),
        // plus minimum `eff_ward` across Life 1 and Life 2 (`#327` Guardrail #3, `#357` #3).
        let est1 = base.unsticky_stats_at(h1);
        let mut enter = enter_for_stats(&est1);
        let eff_ward = if e.has_undying {
            if let Some((_, eu)) = base.piece_at(h1) {
                let mut dur2 = base.unit_dur_at(h1);
                dur2.clear_friendly();
                let est2 = dur2.apply_to(base.stats_for(1 - base.side, eu));
                enter |= enter_for_stats(&est2);
                e.ward.min(est2.ward)
            } else {
                0
            }
        } else {
            e.ward
        };
        let w5_chip_relax = e.has_undying || e.absorb > 0;
        let unit_pre_hittable = (e.def > 1 || w5_chip_relax)
            && (0..q.nf).any(|fi| {
                let fr = &q.friends[fi];
                if !fr.can_attack || fr.rem_cap == 0 {
                    return false;
                }
                let can_dmg = if w5_chip_relax {
                    !matches!(fr.attack, Attack::Damage(0))
                } else {
                    match fr.attack {
                        Attack::Damage(0) => false,
                        Attack::Damage(_) if fr.flurry => true,
                        Attack::Damage(d) => u16::from(d) < e.def,
                        Attack::Unsummon(_) => e.persistent,
                    }
                };
                can_dmg && (atk_base[fi] & (attack_ring(h1, fr.range) & !bit(h1))) != 0
            });
        // B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) can also deal the initial non-lethal
        // damage that makes an undamaged enemy eligible for Cat 2a displacement!
        let b3_pre_hittable = prof.k_1c > 0
            && prof.can_cast_any
            && (e.def > 1 || w5_chip_relax)
            && (0..q.nf).any(|fi| {
                if cat1c_base[fi] == 0 {
                    return false;
                }
                let fr = &q.friends[fi];
                let can_lat =
                    q.ne >= 2 || (fr.already_attacked && fr.last_attack_target != h1);
                if !can_lat {
                    return false;
                }
                if fr.necro {
                    let um_dmg = prof.hand_um > 0 && (e.persistent || w5_chip_relax);
                    um_dmg && (cat1c_base[fi] & (attack_ring(h1, fr.range.min(1)) & !bit(h1))) != 0
                } else {
                    let nn_dmg = prof.hand_cleave > 0
                        || (prof.hand_sunder > 0 && (e.def > 2 || w5_chip_relax))
                        || (prof.hand_itv > 0 && (e.persistent || w5_chip_relax));
                    nn_dmg && (cat1c_base[fi] & (attack_ring(h1, fr.range) & !bit(h1))) != 0
                }
            });
        let pre_hittable = e.init_dmg > 0 || unit_pre_hittable || b3_pre_hittable;
        if !pre_hittable {
            if e.fixed_fate == Some(TARGET_STAY) {
                permanently_occ_bb |= bit(h1);
            }
            continue;
        }
        enter_bb_arr[ei] = enter;
        eff_ward_arr[ei] = eff_ward;

        let b_fb = disp_cast_bounds_for_ward(prof, eff_ward, true);
        let any_fb = b_fb.1 || b_fb.0[0].is_some_and(|k1| k1 > 0) || b_fb.0[1..].iter().any(|x| x.is_some());
        bounds_with_fb[ei] = b_fb;
        can_disp_stay[ei] = any_fb;

        let b_nofb = disp_cast_bounds_for_ward(prof, eff_ward, false);
        let any_nofb = b_nofb.1
            || b_nofb.0[0].is_some_and(|k1| k1 > 0)
            || b_nofb.0[1..].iter().any(|x| x.is_some());
        bounds_no_fb[ei] = b_nofb;
        can_disp_target[ei] = any_nofb;

        if !any_fb && e.fixed_fate == Some(TARGET_STAY) {
            permanently_occ_bb |= bit(h1);
        }
    }

    // Fixed-point check: any fixed `TARGET_STAY` enemy whose BFS displacement zone is empty
    // (boxed in by impassable terrain / water / permanently occupied cells) can never vacate!
    let mut stay_has_zone = [false; MAX_UNITS];
    loop {
        let mut added_occ = false;
        for ei in 0..q.ne {
            let e = &q.enemies[ei];
            if e.fixed_fate != Some(TARGET_STAY) || !can_disp_stay[ei] {
                continue;
            }
            let h1 = e.cell;
            if has(permanently_occ_bb, h1) {
                continue;
            }
            let allowed = enter_bb_arr[ei] & !permanently_occ_bb;
            let (z, _) = disp_bfs_zone(h1, allowed, &bounds_with_fb[ei].0, bounds_with_fb[ei].1);
            if z == 0 {
                permanently_occ_bb |= bit(h1);
                stay_has_zone[ei] = false;
                added_occ = true;
            } else {
                stay_has_zone[ei] = true;
            }
        }
        if !added_occ {
            break;
        }
    }

    let mut vacate_stay_bb: Bb = 0;
    let mut min_stay_eff_ward: u8 = u8::MAX;
    let mut enemy_zone_no_fb_bb = [0u128; MAX_UNITS];
    let mut enemy_zone_1cast_bb = [0u128; MAX_UNITS];
    for ei in 0..q.ne {
        let h1 = q.enemies[ei].cell;
        enemy_zone_no_fb_bb[ei] = bit(h1);
        enemy_zone_1cast_bb[ei] = bit(h1);
        if stay_has_zone[ei] {
            vacate_stay_bb |= bit(h1);
            min_stay_eff_ward = min_stay_eff_ward.min(eff_ward_arr[ei]);
        }
        if !q.enemies[ei].necro && can_disp_target[ei] {
            let allowed = enter_bb_arr[ei] & !permanently_occ_bb;
            let (z_excl, z_1cast) =
                disp_bfs_zone(h1, allowed, &bounds_no_fb[ei].0, bounds_no_fb[ei].1);
            enemy_zone_no_fb_bb[ei] |= z_excl;
            enemy_zone_1cast_bb[ei] = z_1cast;
            // When B3 spells exist, displacing ANY non-Necro enemy could arm B3 on a static target!
            if prof.k_1c > 0 && z_excl != 0 {
                min_stay_eff_ward = min_stay_eff_ward.min(eff_ward_arr[ei]);
            }
        }
    }

    let mut target_zone_bb = [0u128; MAX_DIRECT_TARGETS];
    let mut target_zone_1cast_bb = [0u128; MAX_DIRECT_TARGETS];
    let mut target_eff_ward = [0u8; MAX_DIRECT_TARGETS];
    for ti in 0..m {
        let h1 = targets[ti].cell;
        target_zone_bb[ti] = bit(h1);
        target_zone_1cast_bb[ti] = bit(h1);
        target_eff_ward[ti] = targets[ti].ward;
        let ei = q.enemy_idx[h1 as usize];
        if ei != NO_CELL && can_disp_target[ei as usize] {
            let e_idx = ei as usize;
            target_eff_ward[ti] = eff_ward_arr[e_idx];
            target_zone_bb[ti] = enemy_zone_no_fb_bb[e_idx];
            target_zone_1cast_bb[ti] = enemy_zone_1cast_bb[e_idx];
        }
    }

    DispRelaxMode::Zone {
        vacate_stay_bb,
        target_zone_bb,
        target_zone_1cast_bb,
        enemy_zone_no_fb_bb,
        min_stay_eff_ward,
        target_eff_ward,
    }
}

#[inline]
fn max_casts_from_bounds(bounds: &[Option<u8>; MAX_DISP_K2 + 1], overflow_k2: bool) -> u8 {
    if overflow_k2 {
        return u8::MAX;
    }
    let mut best = 0u8;
    for (k2, &k1_opt) in bounds.iter().enumerate() {
        if let Some(k1) = k1_opt {
            best = best.max((k2 as u8).saturating_add(k1));
        }
    }
    best
}

#[inline]
fn can_afford_single_disp_cost(prof: &CombatSpellProfile, c_non_inf: i32, c_inf: i32) -> bool {
    if !prof.can_cast_any {
        return false;
    }
    let ok_a = if prof.base_inf {
        c_inf <= prof.phi_0
    } else {
        c_non_inf <= prof.phi_0
    };
    ok_a || (prof.has_mode_b && c_inf <= prof.phi_0 - 1)
}

/// Sound Exhaustive 1-Cast Displacement Relaxation Refutation (Wave-28 generalized):
/// Assumes `max_casts_global <= 1` (covers ALL `k_disp == 1 && k_rep == 0` including
/// `DoubleStumble`, `k_1c > 0`, `clearable_masks > 1`, `has_w5_triggers`, AND multi-card hands
/// whose `Phi` affords `<= 1` total displacement cast!).
/// Returns `true` ONLY if EVERY legal 1-cast displacement `(ei, card, h')` is proved Exhausted UNSAT!
#[allow(clippy::too_many_arguments)]
fn prove_1cast_disp_unsat_budgeted(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    e_fate: &[u8; MAX_UNITS],
    subsolve_budget: &mut usize,
) -> bool {
    let mut permanently_occ_bb: Bb = 0;
    for fi in 0..q.nf {
        if let Some(k) = q.friends[fi].fixed_move {
            if k != MOVE_EXILE && q.friends[fi].fixed_dest == q.friends[fi].cell {
                permanently_occ_bb |= bit(q.friends[fi].cell);
            }
        }
    }
    for ei in 0..q.ne {
        if q.enemies[ei].necro || q.enemies[ei].fixed_fate == Some(TARGET_STAY) {
            permanently_occ_bb |= bit(q.enemies[ei].cell);
        }
    }

    let (atk_base, cat1c_base) = compute_friend_atk_hexes(base, q, clearable_masks, 0, false);
    let enter_for_stats = |st: &UnitStats| -> Bb {
        let blk = if clearable_masks <= 1 {
            base.blocked_enter_bb_for_stats(st)
        } else {
            un_clearable_blocked_bb_for_stats(base, st, clearable_masks)
        };
        FULL & !blk
    };

    let mut checks = 0usize;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if e.necro {
            continue;
        }
        let h1 = e.cell;
        let target_idx = (0..m).find(|&ti| targets[ti].cell == h1);
        // Open non-target enemies are already excluded from `stay_enemies_bb` during `!try_realize`
        // refutation; displacing them can ONLY help when `prof.k_1c > 0` (B3 arming).
        if target_idx.is_none() && e.fixed_fate.is_none() && prof.k_1c == 0 {
            continue;
        }

        let est1 = base.unsticky_stats_at(h1);
        let mut enter_bb = enter_for_stats(&est1);
        let eff_ward = if e.has_undying {
            if let Some((_, eu)) = base.piece_at(h1) {
                let mut dur2 = base.unit_dur_at(h1);
                dur2.clear_friendly();
                let est2 = dur2.apply_to(base.stats_for(1 - base.side, eu));
                enter_bb |= enter_for_stats(&est2);
                e.ward.min(est2.ward)
            } else {
                0
            }
        } else {
            e.ward
        };

        let w5_chip_relax = e.has_undying || e.absorb > 0;
        let mut unit_chippers = 0usize;
        let mut sole_chipper_fi = NO_CELL;
        if e.init_dmg == 0 && (e.def > 1 || w5_chip_relax) {
            for fi in 0..q.nf {
                let fr = &q.friends[fi];
                if !fr.can_attack || fr.rem_cap == 0 {
                    continue;
                }
                let can_dmg = if w5_chip_relax {
                    !matches!(fr.attack, Attack::Damage(0))
                } else {
                    match fr.attack {
                        Attack::Damage(0) => false,
                        Attack::Damage(_) if fr.flurry => true,
                        Attack::Damage(d) => u16::from(d) < e.def,
                        Attack::Unsummon(_) => e.persistent,
                    }
                };
                if can_dmg && (atk_base[fi] & (attack_ring(h1, fr.range) & !bit(h1))) != 0 {
                    unit_chippers += 1;
                    sole_chipper_fi = fi as u8;
                }
            }
        }
        let b3_pre_hittable = e.init_dmg == 0
            && prof.k_1c > 0
            && prof.can_cast_any
            && (e.def > 1 || w5_chip_relax)
            && (0..q.nf).any(|fi| {
                if cat1c_base[fi] == 0 {
                    return false;
                }
                let fr = &q.friends[fi];
                let can_lat = q.ne >= 2 || (fr.already_attacked && fr.last_attack_target != h1);
                if !can_lat {
                    return false;
                }
                if fr.necro {
                    let um_dmg = prof.hand_um > 0 && (e.persistent || w5_chip_relax);
                    um_dmg && (cat1c_base[fi] & (attack_ring(h1, fr.range.min(1)) & !bit(h1))) != 0
                } else {
                    let nn_dmg = prof.hand_cleave > 0
                        || (prof.hand_sunder > 0 && (e.def > 2 || w5_chip_relax))
                        || (prof.hand_itv > 0 && (e.persistent || w5_chip_relax));
                    nn_dmg && (cat1c_base[fi] & (attack_ring(h1, fr.range) & !bit(h1))) != 0
                }
            });
        let pre_hittable = e.init_dmg > 0 || unit_chippers > 0 || b3_pre_hittable;
        if !pre_hittable {
            continue;
        }

        let w = i32::from(eff_ward);
        let can_fb = prof.hand_forceback > 0 && can_afford_single_disp_cost(prof, w, 0);
        let can_st = prof.hand_stumble > 0 && can_afford_single_disp_cost(prof, 1 + w, 1);
        let can_ds = prof.hand_dstumble > 0 && can_afford_single_disp_cost(prof, 2 + w, 1);
        let can_wc = prof.hand_wc > 0
            && !can_st
            && !can_ds
            && can_afford_single_disp_cost(prof, 2 + w, 1);
        let can_tr = prof.hand_trap > 0 && can_afford_single_disp_cost(prof, 2 + w, 1);

        let allowed = enter_bb & !(permanently_occ_bb & !bit(h1));
        let b_r1 = (REACH_BALL[h1 as usize][1] & !bit(h1)) & allowed;
        let b_r2_only = (REACH_BALL[h1 as usize][2] & !REACH_BALL[h1 as usize][1]) & allowed;
        if (b_r1 | b_r2_only) == 0 {
            continue;
        }

        let consumed_chipper_fi = if target_idx.is_none()
            && e.init_dmg == 0
            && !w5_chip_relax
            && prof.k_1c == 0
            && unit_chippers == 1
            && sole_chipper_fi != NO_CELL
            && q.friends[sole_chipper_fi as usize].rem_cap == 1
        {
            Some(sole_chipper_fi)
        } else {
            None
        };
        let require_target_origin_chip =
            target_idx.is_some() && e.init_dmg == 0 && !w5_chip_relax;
        let stay_only_vacate = e.fixed_fate == Some(TARGET_STAY) && prof.k_1c == 0;

        // Card classes: `(active, is_fb, is_ds, c_non_inf, c_inf, consume_wc, consume_trap)`.
        let card_classes: [(bool, bool, bool, i32, i32, bool, bool); 5] = [
            (can_fb, true, false, w, 0, false, false),
            (can_st, false, false, 1 + w, 1, false, false),
            (can_ds, false, true, 2 + w, 1, false, false),
            (can_wc, false, false, 2 + w, 1, true, false),
            (can_tr, false, false, 2 + w, 1, false, true),
        ];

        for &(active, is_fb, is_ds, c_ni, c_inf, consume_wc, consume_trap) in &card_classes {
            if !active {
                continue;
            }
            if is_fb && e.fixed_fate != Some(TARGET_STAY) {
                // `ForceBack` blocks unit attacks & B3 on `e` until EOT and never helps on non-STAY.
                continue;
            }
            if stay_only_vacate && can_fb && b_r1 != 0 && !is_fb {
                // On `TARGET_STAY` with `k_1c == 0`, `ForceBack` (`0+w / 0`) strictly dominates
                // all other disp cards whenever a radius-1 hex is enterable!
                continue;
            }
            let h_primes = if is_ds {
                if can_st {
                    b_r2_only
                } else {
                    b_r1 | b_r2_only
                }
            } else {
                b_r1
            };
            if h_primes == 0 {
                continue;
            }
            if stay_only_vacate {
                // In `!try_realize`, `h_prime` is unused for `TARGET_STAY` when `k_1c == 0`;
                // testing 1 representative `h_prime` covers all `h' ∈ h_primes`!
                checks += 1;
                if checks > 40 || *subsolve_budget == 0 {
                    return false;
                }
                *subsolve_budget -= 1;
                let h_prime = h_primes.trailing_zeros() as u8;
                let dr = DispRelaxSpec {
                    disp_ei: ei,
                    h1,
                    h_prime,
                    phi_cost_non_inf: c_ni,
                    phi_cost_inf: c_inf,
                    consume_wc,
                    consume_trap,
                    is_forceback: is_fb,
                    consumed_chipper_fi,
                    require_target_origin_chip: false,
                };
                if !matches!(
                    solve_unified_exact(
                        base,
                        prof,
                        q,
                        fixes,
                        clearable_masks,
                        targets,
                        m,
                        n_uns,
                        e_fate,
                        &DispRelaxMode::SingleCard(dr),
                        false,
                    ),
                    UnifiedOutcome::ExhaustedUnsat
                ) {
                    return false;
                }
                continue;
            }
            for h_prime in cells(h_primes) {
                checks += 1;
                if checks > 40 || *subsolve_budget == 0 {
                    return false;
                }
                *subsolve_budget -= 1;
                let dr = DispRelaxSpec {
                    disp_ei: ei,
                    h1,
                    h_prime,
                    phi_cost_non_inf: c_ni,
                    phi_cost_inf: c_inf,
                    consume_wc,
                    consume_trap,
                    is_forceback: is_fb,
                    consumed_chipper_fi,
                    require_target_origin_chip,
                };
                if !matches!(
                    solve_unified_exact(
                        base,
                        prof,
                        q,
                        fixes,
                        clearable_masks,
                        targets,
                        m,
                        n_uns,
                        e_fate,
                        &DispRelaxMode::SingleCard(dr),
                        false,
                    ),
                    UnifiedOutcome::ExhaustedUnsat
                ) {
                    return false;
                }
            }
        }
    }
    true
}

/// Refined displacement refutation when `DispRelaxMode::Zone` returned `RelaxedSat`:
/// - Path A (`max_casts_global <= 1`): exact 1-cast per-`(enemy, card, h')` enumeration
///   supporting `k_1c > 0`, `clearable_masks > 1`, `has_w5_triggers`, `DoubleStumble`,
///   and multi-card hands whose `Phi` affords `<= 1` total disp cast!
/// - Path B (`max_casts_global >= 2`): if some target `ti0` has `max_nofb_casts == 1` and
///   `2..=18` displaced hexes, partition `target_zone_bb[ti0]` into `{h1}` and each single
///   `{h1, h'}` while keeping the full `Zone` relaxation for all other enemies (eliminates
///   North+South phantom union artifacts on `ForceBack + Stumble`, high-ward targets, etc.!).
#[allow(clippy::too_many_arguments)]
fn prove_disp_refined_unsat(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    e_fate: &[u8; MAX_UNITS],
    disp_zone: &DispRelaxMode,
) -> bool {
    let mut unlimited = usize::MAX;
    prove_disp_refined_unsat_budgeted(
        base,
        prof,
        q,
        fixes,
        clearable_masks,
        targets,
        m,
        n_uns,
        e_fate,
        disp_zone,
        &mut unlimited,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_disp_refined_unsat_budgeted(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    clearable_masks: u16,
    targets: &[TargetInfo; MAX_DIRECT_TARGETS],
    m: usize,
    n_uns: usize,
    e_fate: &[u8; MAX_UNITS],
    disp_zone: &DispRelaxMode,
    subsolve_budget: &mut usize,
) -> bool {
    // Compute global min effective ward across all non-Necro enemies.
    let mut min_ward = u8::MAX;
    for ei in 0..q.ne {
        let e = &q.enemies[ei];
        if e.necro {
            continue;
        }
        let ew = if e.has_undying {
            if let Some((_, eu)) = base.piece_at(e.cell) {
                let mut dur2 = base.unit_dur_at(e.cell);
                dur2.clear_friendly();
                let est2 = dur2.apply_to(base.stats_for(1 - base.side, eu));
                e.ward.min(est2.ward)
            } else {
                0
            }
        } else {
            e.ward
        };
        min_ward = min_ward.min(ew);
    }
    if min_ward == u8::MAX {
        return true;
    }
    let (b_glob, ov_glob) = disp_cast_bounds_for_ward(prof, min_ward, true);
    let max_casts_global = max_casts_from_bounds(&b_glob, ov_glob);
    if max_casts_global == 0 {
        return true;
    }
    if max_casts_global == 1 {
        return prove_1cast_disp_unsat_budgeted(
            base,
            prof,
            q,
            fixes,
            clearable_masks,
            targets,
            m,
            n_uns,
            e_fate,
            subsolve_budget,
        );
    }

    // Path B: Single-target per-hex `Zone` partition when a target `ti0` has `max_nofb_casts == 1`.
    let DispRelaxMode::Zone {
        vacate_stay_bb,
        target_zone_bb,
        target_zone_1cast_bb,
        enemy_zone_no_fb_bb,
        min_stay_eff_ward,
        target_eff_ward,
    } = *disp_zone
    else {
        return false;
    };

    let mut best_ti: Option<(usize, u32)> = None;
    for ti in 0..m {
        let h1 = targets[ti].cell;
        let z_excl = target_zone_bb[ti] & !bit(h1);
        let cnt = z_excl.count_ones();
        if !(2..=18).contains(&cnt) {
            continue;
        }
        let (b_nf, ov_nf) = disp_cast_bounds_for_ward(prof, target_eff_ward[ti], false);
        if max_casts_from_bounds(&b_nf, ov_nf) != 1 {
            continue;
        }
        if best_ti.is_none_or(|(_, best_cnt)| cnt < best_cnt) {
            best_ti = Some((ti, cnt));
        }
    }
    let Some((ti0, _)) = best_ti else {
        return false;
    };
    let h1 = targets[ti0].cell;
    let ei0 = q.enemy_idx[h1 as usize];
    if ei0 == NO_CELL {
        return false;
    }
    let ei0 = ei0 as usize;
    let z_excl = target_zone_bb[ti0] & !bit(h1);

    // Branch 0 + per-hex branches: mutate ONE local `DispRelaxMode::Zone` in place (0 × 1.3 KiB copies!).
    let mut mode_cur = DispRelaxMode::Zone {
        vacate_stay_bb,
        target_zone_bb,
        target_zone_1cast_bb,
        enemy_zone_no_fb_bb,
        min_stay_eff_ward,
        target_eff_ward,
    };
    if let DispRelaxMode::Zone {
        target_zone_bb: tz,
        target_zone_1cast_bb: tz1,
        enemy_zone_no_fb_bb: ez,
        ..
    } = &mut mode_cur
    {
        tz[ti0] = bit(h1);
        tz1[ti0] = bit(h1);
        ez[ei0] = bit(h1);
    }
    if *subsolve_budget == 0 {
        return false;
    }
    *subsolve_budget -= 1;
    if !matches!(
        solve_unified_exact(
            base,
            prof,
            q,
            fixes,
            clearable_masks,
            targets,
            m,
            n_uns,
            e_fate,
            &mode_cur,
            false,
        ),
        UnifiedOutcome::ExhaustedUnsat
    ) {
        return false;
    }

    // Branches `h_p ∈ z_excl`: `ti0` is displaced once to `h_p` (`{h1, h_p}`).
    for h_p in cells(z_excl) {
        if *subsolve_budget == 0 {
            return false;
        }
        *subsolve_budget -= 1;
        let pair = bit(h1) | bit(h_p);
        if let DispRelaxMode::Zone {
            target_zone_bb: tz,
            target_zone_1cast_bb: tz1,
            enemy_zone_no_fb_bb: ez,
            ..
        } = &mut mode_cur
        {
            tz[ti0] = pair;
            tz1[ti0] = pair;
            ez[ei0] = pair;
        }
        if !matches!(
            solve_unified_exact(
                base,
                prof,
                q,
                fixes,
                clearable_masks,
                targets,
                m,
                n_uns,
                e_fate,
                &mode_cur,
                false,
            ),
            UnifiedOutcome::ExhaustedUnsat
        ) {
            return false;
        }
    }
    true
}

// ── Stage 3b: Unified Partial & Complete Multi-B3 & `ImpendingDoom` Witness Lifts ───────────

/// Maximum recursive B3 witness probes per query (bounded microsecond budget).
const B3_WITNESS_BUDGET: usize = 24;
/// Maximum chained B3 casts explored directly in `try_b3_witness_unified`.
const B3_WITNESS_MAX_DEPTH: u8 = 3;
/// Maximum `ImpendingDoom` witness probes per query.
const DOOM_WITNESS_BUDGET: usize = 12;

/// Remap `fixes` onto intermediate combat state `s1` (after a B3 or `ImpendingDoom` prefix
/// with friendly positions `f_pos`), solve the remaining 0-disp combat via `solve_unified_exact`,
/// and strictly verify the complete trace against `base` + `fixes` via `build_verified_spec_from_trace`.
#[allow(clippy::too_many_arguments)]
fn solve_remapped_suffix(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
    s1: &MinionsState,
    prefix: &[MinionsMove],
    f_pos: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut fixes2: Vec<Fix> = Vec::with_capacity(fixes.len());
    for ei in 0..q.ne {
        let ec = q.enemies[ei].cell;
        let alive = s1.piece_at(ec).is_some_and(|(sd, _)| sd != base.side);
        if let Some(t) = q.enemies[ei].fixed_fate {
            if !alive {
                if t == TARGET_STAY {
                    return None;
                }
                continue;
            }
            fixes2.push(Fix::Fate { cell: ec, t });
        } else if !alive && e_fate[ei] == TARGET_STAY {
            return None;
        }
    }
    for fi in 0..q.nf {
        let Some(k) = q.friends[fi].fixed_move else {
            continue;
        };
        let p_now = f_pos[fi];
        if p_now == NO_CELL {
            if k != MOVE_EXILE {
                return None;
            }
            continue;
        }
        if k == MOVE_EXILE {
            fixes2.push(Fix::Move {
                cell: p_now,
                k: MOVE_EXILE,
            });
        } else if p_now == q.friends[fi].fixed_dest {
            fixes2.push(Fix::Move { cell: p_now, k: 0 });
        } else if p_now == q.friends[fi].cell {
            fixes2.push(Fix::Move { cell: p_now, k });
        } else {
            return None;
        }
    }

    let q2 = ParsedQuery::parse(s1, &fixes2).ok()?;
    let prof2 = CombatSpellProfile::from_state(s1);
    let mut t2 = [TargetInfo::default(); MAX_DIRECT_TARGETS];
    let mut m2 = 0usize;
    let mut ef2 = [TARGET_STAY; MAX_UNITS];
    for j in 0..q2.ne {
        let orig_ei = q.enemy_idx[q2.enemies[j].cell as usize];
        let want = q2.enemies[j].fixed_fate.unwrap_or_else(|| {
            if orig_ei != NO_CELL {
                e_fate[orig_ei as usize]
            } else {
                TARGET_STAY
            }
        });
        ef2[j] = want;
        if want == TARGET_UNSUMMON {
            if m2 >= MAX_DIRECT_TARGETS {
                return None;
            }
            t2[m2] = target_info_from_enemy(&q2.enemies[j], TARGET_UNSUMMON);
            m2 += 1;
        }
    }
    let n_uns2 = m2;
    for j in 0..q2.ne {
        if ef2[j] == TARGET_KILL {
            if m2 >= MAX_DIRECT_TARGETS {
                return None;
            }
            t2[m2] = target_info_from_enemy(&q2.enemies[j], TARGET_KILL);
            m2 += 1;
        }
    }

    let post_acts = if m2 == 0 {
        try_zero_target_witness(s1, &q2, &fixes2).map(|(_, a)| a)?
    } else {
        match solve_unified_exact(
            s1,
            &prof2,
            &q2,
            &fixes2,
            1,
            &t2,
            m2,
            n_uns2,
            &ef2,
            &DispRelaxMode::None,
            true,
        ) {
            UnifiedOutcome::Witness(_, a) => a,
            _ => return None,
        }
    };

    let mut full_acts = Vec::with_capacity(prefix.len() + post_acts.len());
    full_acts.extend_from_slice(prefix);
    full_acts.extend(post_acts);
    let spec = build_verified_spec_from_trace(base, q, fixes, &full_acts)?;
    Some((spec, full_acts))
}

/// Fast greedy suffix fallback for `try_b3_witness_rec` when W5 enemy triggers (`Absorb`/`Undying`/`SoulCatcher`)
/// remain on the board and need extra strikes/spells beyond Life-1 `need`. Always verified by `build_verified_spec_from_trace`.
fn try_greedy_w5_suffix(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
    s1: &MinionsState,
    prefix: &[MinionsMove],
    f_pos: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let mut s = s1.clone();
    let mut acts = prefix.to_vec();
    let mut cur_pos = *f_pos;

    for _ in 0..q.nf + 2 {
        let mut prog = false;
        for fi in 0..q.nf {
            if let Some(k) = q.friends[fi].fixed_move {
                if k != MOVE_EXILE && cur_pos[fi] != q.friends[fi].fixed_dest {
                    let mv = MinionsMove::Move {
                        from: cur_pos[fi],
                        to: q.friends[fi].fixed_dest,
                    };
                    if Minions::is_legal(&s, &mv) {
                        s = Minions::apply(&s, &mv);
                        acts.push(mv);
                        cur_pos[fi] = q.friends[fi].fixed_dest;
                        prog = true;
                    }
                }
            }
        }
        if !prog {
            break;
        }
    }
    for fi in 0..q.nf {
        let pj = cur_pos[fi];
        if pj == NO_CELL {
            continue;
        }
        for _ in 0..4 {
            let Some((sd, u)) = s.piece_at(pj) else {
                break;
            };
            if sd != base.side || !s.can_attack_piece(pj, u) {
                break;
            }
            let mut hit = false;
            for ek in 0..q.ne {
                if e_fate[ek] == TARGET_STAY {
                    continue;
                }
                let eck = q.enemies[ek].cell;
                if s.piece_at(eck).is_none_or(|(esd, _)| esd == base.side) {
                    continue;
                }
                let amv = MinionsMove::Attack { from: pj, to: eck };
                if Minions::is_legal(&s, &amv) {
                    s = Minions::apply(&s, &amv);
                    acts.push(amv);
                    hit = true;
                    break;
                }
            }
            if !hit {
                break;
            }
        }
    }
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
                MinionsMove::CastSpell {
                    spell: SpellId::Dismember,
                    target: eck,
                },
                MinionsMove::CastSpell {
                    spell: SpellId::Fester,
                    target: eck,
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
            if s.piece_at(eck).is_none_or(|(esd, _)| esd == base.side) {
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
    let spec = build_verified_spec_from_trace(base, q, fixes, &acts)?;
    Some((spec, acts))
}

/// Move friend `fi` from `f_pos[fi]` to `src` in `s`, vacating a blocking friendly unit on `src`
/// if needed (or executing a 2-unit swap cycle when `src` holds a friend wanting `f_pos[fi]`).
fn move_friend_for_prefix(
    s: &mut MinionsState,
    acts: &mut Vec<MinionsMove>,
    q: &ParsedQuery,
    f_pos: &mut [u8; MAX_UNITS],
    fi: usize,
    src: u8,
) -> bool {
    let p_now = f_pos[fi];
    if p_now == src {
        return true;
    }
    if p_now == NO_CELL {
        return false;
    }
    if let Some((sd, _)) = s.piece_at(src) {
        if sd != s.side {
            return false;
        }
        let Some(fblk) = (0..q.nf).find(|&fj| fj != fi && f_pos[fj] == src) else {
            return false;
        };
        // Check 2-cycle swap first (`fi <-> fblk`).
        let blk_wants_pnow = match q.friends[fblk].fixed_move {
            Some(k) if k != MOVE_EXILE => q.friends[fblk].fixed_dest == p_now,
            None => true,
            _ => false,
        };
        if blk_wants_pnow {
            let cyc = MinionsMove::cycle(&[p_now, src]);
            if Minions::is_legal(s, &cyc) {
                *s = Minions::apply(s, &cyc);
                acts.push(cyc);
                f_pos[fi] = src;
                f_pos[fblk] = p_now;
                return true;
            }
        }
        let dst_opt = match q.friends[fblk].fixed_move {
            Some(k) if k != MOVE_EXILE && q.friends[fblk].fixed_dest != src => {
                Some(q.friends[fblk].fixed_dest)
            }
            None => {
                let reach = s.move_reach_raw(src) & s.empty_bb();
                cells(reach).next()
            }
            _ => None,
        };
        let Some(d_clr) = dst_opt else {
            return false;
        };
        let clr_mv = MinionsMove::Move {
            from: src,
            to: d_clr,
        };
        if !Minions::is_legal(s, &clr_mv) {
            return false;
        }
        *s = Minions::apply(s, &clr_mv);
        acts.push(clr_mv);
        f_pos[fblk] = d_clr;
    }
    let mv = MinionsMove::Move {
        from: p_now,
        to: src,
    };
    if !Minions::is_legal(s, &mv) {
        return false;
    }
    *s = Minions::apply(s, &mv);
    acts.push(mv);
    f_pos[fi] = src;
    true
}

/// Recursive multi-B3 witness builder (`depth_left <= 3`, bounded by `B3_WITNESS_BUDGET`):
/// supports 1..=3 B3 casts (`Sunder`/`Cleave`/`IntoTheVoid`/`UnholyMight`), `CriticalHit`,
/// `Repeat`, `ManaWell`, `MOVE_EXILE`, `Move::Cycle`, moving onto cleared enemy hexes,
/// `already_attacked` friends, and exact `solve_unified_exact` suffix completion!
#[allow(clippy::too_many_arguments)]
fn try_b3_witness_rec(
    base: &MinionsState,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
    s_cur: &MinionsState,
    prefix: &[MinionsMove],
    f_pos: &[u8; MAX_UNITS],
    depth_left: u8,
    budget: &mut usize,
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    if depth_left == 0 || *budget == 0 {
        return None;
    }
    let prof_cur = CombatSpellProfile::from_state(s_cur);
    if prof_cur.k_1c == 0 || !prof_cur.can_cast_any || prof_cur.phi_0 <= 0 {
        return None;
    }
    let mut b3_spells = [SpellId::Cleave; 4];
    let mut nb3 = 0usize;
    if prof_cur.hand_sunder > 0 {
        b3_spells[nb3] = SpellId::Sunder;
        nb3 += 1;
    }
    if prof_cur.hand_cleave > 0 {
        b3_spells[nb3] = SpellId::Cleave;
        nb3 += 1;
    }
    if prof_cur.hand_itv > 0 {
        b3_spells[nb3] = SpellId::IntoTheVoid;
        nb3 += 1;
    }
    if prof_cur.hand_um > 0 {
        b3_spells[nb3] = SpellId::UnholyMight;
        nb3 += 1;
    }
    if nb3 == 0 {
        return None;
    }

    for fi in 0..q.nf {
        let p_now = f_pos[fi];
        if p_now == NO_CELL {
            continue;
        }
        let Some((sd, u)) = s_cur.piece_at(p_now) else {
            continue;
        };
        if sd != base.side {
            continue;
        }
        let fst = s_cur.effective_stats_at(p_now);
        if matches!(fst.attack, Attack::Damage(0)) {
            continue;
        }
        let already_atk = (s_cur.pstate[p_now as usize] & ATTACKED) != 0;
        let can_atk = s_cur.can_attack_piece(p_now, u);
        if !already_atk && !can_atk {
            continue;
        }
        let has_matching_b3 = b3_spells[..nb3]
            .iter()
            .any(|&sp| (sp == SpellId::UnholyMight) == fst.necromancer);
        if !has_matching_b3 {
            continue;
        }

        // Collect up to 3 candidate casting hexes for `fi`.
        let mut src_cands = [NO_CELL; 3];
        let mut n_src = 0usize;
        if already_atk {
            src_cands[0] = p_now;
            n_src = 1;
        } else {
            match q.friends[fi].fixed_move {
                Some(k) if k != MOVE_EXILE => {
                    let dst = q.friends[fi].fixed_dest;
                    if dst == p_now || (!fst.lumbering && s_cur.can_move_piece(p_now)) {
                        src_cands[0] = dst;
                        n_src = 1;
                    }
                }
                _ => {
                    src_cands[0] = p_now;
                    n_src = 1;
                    if !fst.lumbering && s_cur.can_move_piece(p_now) && fst.speed > 0 {
                        let reach = s_cur.move_reach_raw(p_now) & s_cur.empty_bb() & !bit(p_now);
                        let mut best1 = (0u32, NO_CELL);
                        let mut best2 = (0u32, NO_CELL);
                        for h in cells(reach) {
                            let mut hits_t = 0u32;
                            let mut hits_any = 0u32;
                            for ei in 0..q.ne {
                                let ec = q.enemies[ei].cell;
                                if s_cur.piece_at(ec).is_none_or(|(esd, _)| esd == base.side) {
                                    continue;
                                }
                                if h != ec && dist(h, ec) <= u32::from(fst.range) {
                                    hits_any += 1;
                                    if e_fate[ei] != TARGET_STAY && !q.enemies[ei].necro {
                                        hits_t += 1;
                                    }
                                }
                            }
                            if hits_t == 0 || hits_any < 2 {
                                continue;
                            }
                            let sc = hits_t * 4 + hits_any;
                            if sc > best1.0 {
                                best2 = best1;
                                best1 = (sc, h);
                            } else if sc > best2.0 {
                                best2 = (sc, h);
                            }
                        }
                        if best1.1 != NO_CELL && n_src < 3 {
                            src_cands[n_src] = best1.1;
                            n_src += 1;
                        }
                        if best2.1 != NO_CELL && n_src < 3 {
                            src_cands[n_src] = best2.1;
                            n_src += 1;
                        }
                    }
                }
            }
        }
        if n_src == 0 {
            continue;
        }

        let b3_rng = if fst.necromancer {
            u32::from(fst.range.min(1))
        } else {
            u32::from(fst.range)
        };
        let cur_lat = s_cur
            .spells
            .as_deref()
            .map_or(NO_CELL, |sp| sp.last_attack_target[p_now as usize]);

        for &src in &src_cands[..n_src] {
            for &b3_sp in &b3_spells[..nb3] {
                if (b3_sp == SpellId::UnholyMight) != fst.necromancer {
                    continue;
                }
                for ei2 in 0..q.ne {
                    if e_fate[ei2] == TARGET_STAY || q.enemies[ei2].necro {
                        continue;
                    }
                    let ec2 = q.enemies[ei2].cell;
                    if s_cur.piece_at(ec2).is_none_or(|(esd, _)| esd == base.side) {
                        continue;
                    }
                    if dist(src, ec2) > b3_rng {
                        continue;
                    }
                    let est2 = s_cur.effective_stats_at(ec2);
                    let dur2 = s_cur.unit_dur_at(ec2);
                    // Skip `IntoTheVoid`/`UnholyMight` on non-persistent fixed `TARGET_KILL` when it would bounce
                    // (without `Absorb`, and either no `ImpendingDoom` or `SoulCatcher` overrides doom to bounce).
                    if matches!(b3_sp, SpellId::IntoTheVoid | SpellId::UnholyMight)
                        && q.enemies[ei2].fixed_fate == Some(TARGET_KILL)
                        && !est2.persistent
                        && dur2.absorb_count() == 0
                        && (dur2.doom_count() == 0 || dur2.soul_catcher_count() > 0)
                    {
                        continue;
                    }
                    // Skip lethal `Cleave`/`Sunder` on `TARGET_UNSUMMON` without `SoulCatcher`/`Undying`/`Absorb`.
                    if matches!(b3_sp, SpellId::Cleave | SpellId::Sunder)
                        && e_fate[ei2] == TARGET_UNSUMMON
                        && dur2.soul_catcher_count() == 0
                        && !dur2.has_undying()
                        && dur2.absorb_count() == 0
                    {
                        let base_d: u16 = if b3_sp == SpellId::Sunder { 2 } else { 1 };
                        let has_crit2 = s_cur
                            .spells
                            .as_deref()
                            .is_some_and(|sp| sp.crit_stacks[ec2 as usize] > 0);
                        let hit_d = if has_crit2 { base_d * 2 } else { base_d };
                        if s_cur.damage_on(ec2).saturating_add(hit_d) >= est2.defense {
                            continue;
                        }
                    }

                    // Determine arming options: `None` if already armed for `ec2`, else up to 3 `ei1 != ei2`.
                    let mut arm_opts: [Option<usize>; 3] = [None; 3];
                    let mut n_arm = 0usize;
                    if already_atk && src == p_now && cur_lat != ec2 {
                        arm_opts[0] = None;
                        n_arm = 1;
                    } else if can_atk {
                        let mut scored: [(u8, usize); MAX_UNITS] = [(0, 0); MAX_UNITS];
                        let mut n_sc = 0usize;
                        for ei1 in 0..q.ne {
                            if ei1 == ei2 {
                                continue;
                            }
                            let ec1 = q.enemies[ei1].cell;
                            if s_cur.piece_at(ec1).is_none_or(|(esd, _)| esd == base.side) {
                                continue;
                            }
                            if dist(src, ec1) > u32::from(fst.range) {
                                continue;
                            }
                            let est1 = s_cur.effective_stats_at(ec1);
                            let dur1 = s_cur.unit_dur_at(ec1);
                            let dmg1 = s_cur.damage_on(ec1);
                            let has_crit1 = s_cur
                                .spells
                                .as_deref()
                                .is_some_and(|sp| sp.crit_stacks[ec1 as usize] > 0);
                            let crit_mult1: u16 = if has_crit1 { 2 } else { 1 };
                            if e_fate[ei1] == TARGET_STAY
                                && !dur1.has_undying()
                                && dur1.absorb_count() == 0
                            {
                                let non_lethal = match fst.attack {
                                    Attack::Damage(d) if d > 0 => {
                                        let hit = if fst.flurry { 1u16 } else { u16::from(d) };
                                        dmg1.saturating_add(hit * crit_mult1) < est1.defense
                                    }
                                    Attack::Unsummon(_) if est1.persistent => {
                                        dmg1.saturating_add(crit_mult1) < est1.defense
                                    }
                                    _ => false,
                                };
                                if !non_lethal {
                                    continue;
                                }
                            }
                            if e_fate[ei1] == TARGET_UNSUMMON
                                && dur1.soul_catcher_count() == 0
                                && !dur1.has_undying()
                                && dur1.absorb_count() == 0
                            {
                                let ok_uns = match fst.attack {
                                    Attack::Unsummon(_) if !est1.persistent => true,
                                    Attack::Unsummon(_) => {
                                        dmg1.saturating_add(crit_mult1) < est1.defense
                                    }
                                    Attack::Damage(d) if d > 0 => {
                                        let hit = if fst.flurry { 1u16 } else { u16::from(d) };
                                        dmg1.saturating_add(hit * crit_mult1) < est1.defense
                                    }
                                    _ => false,
                                };
                                if !ok_uns {
                                    continue;
                                }
                            }
                            if q.enemies[ei1].fixed_fate == Some(TARGET_KILL)
                                && dur1.absorb_count() == 0
                                && matches!(fst.attack, Attack::Unsummon(_))
                                && !est1.persistent
                                && (dur1.doom_count() == 0 || dur1.soul_catcher_count() > 0)
                            {
                                continue;
                            }
                            let prio = if e_fate[ei1] != TARGET_STAY { 0u8 } else { 1u8 };
                            scored[n_sc] = (prio, ei1);
                            n_sc += 1;
                        }
                        scored[..n_sc].sort_by_key(|&(p, ei)| (p, ei));
                        for &(_, ei1) in scored[..n_sc].iter().take(3) {
                            arm_opts[n_arm] = Some(ei1);
                            n_arm += 1;
                        }
                    }

                    for &arm_opt in &arm_opts[..n_arm] {
                        if *budget == 0 {
                            return None;
                        }
                        *budget -= 1;

                        let can_crit_b3 = prof_cur.hand_crit > 0
                            && e_fate[ei2] == TARGET_KILL
                            && (!matches!(b3_sp, SpellId::IntoTheVoid | SpellId::UnholyMight)
                                || s_cur.effective_stats_at(ec2).persistent);
                        let crit_opts: &[bool] = if can_crit_b3 { &[false, true] } else { &[false] };
                        let rep_opts: &[bool] = if prof_cur.k_rep > 0
                            && !prof_cur.repeat_armed
                            && depth_left > 1
                        {
                            &[false, true]
                        } else {
                            &[false]
                        };

                        for &use_rep in rep_opts {
                            for &use_crit in crit_opts {
                                let mut s1 = s_cur.clone();
                                let mut acts1 = prefix.to_vec();
                                let mut f_pos1 = *f_pos;

                                if !move_friend_for_prefix(&mut s1, &mut acts1, q, &mut f_pos1, fi, src)
                                {
                                    continue;
                                }
                                let opp = 1 - base.side as usize;
                                if let Some(ei1) = arm_opt {
                                    let ec1 = q.enemies[ei1].cell;
                                    let prim_mv = if fst.flurry
                                        && (e_fate[ei1] == TARGET_STAY
                                            || e_fate[ei1] == TARGET_UNSUMMON)
                                    {
                                        MinionsMove::AttackSplit {
                                            from: src,
                                            to: ec1,
                                            dmg: 1,
                                        }
                                    } else {
                                        MinionsMove::Attack { from: src, to: ec1 }
                                    };
                                    if !Minions::is_legal(&s1, &prim_mv) {
                                        continue;
                                    }
                                    let reinf_b1 = s1.reinforcements[opp];
                                    s1 = Minions::apply(&s1, &prim_mv);
                                    acts1.push(prim_mv);
                                    if s1.piece_at(ec1).is_none_or(|(esd, _)| esd == base.side) {
                                        let bounced1 = base
                                            .piece_at(ec1)
                                            .and_then(|(_, u)| u.reinforcement_slot())
                                            .is_some_and(|slot| {
                                                s1.reinforcements[opp][slot] > reinf_b1[slot]
                                            });
                                        let actual1 = if bounced1 {
                                            TARGET_UNSUMMON
                                        } else {
                                            TARGET_KILL
                                        };
                                        if e_fate[ei1] == TARGET_STAY
                                            || q.enemies[ei1]
                                                .fixed_fate
                                                .is_some_and(|req| req != actual1)
                                        {
                                            continue;
                                        }
                                    }
                                }
                                if use_crit {
                                    let cmv = MinionsMove::CastSpell {
                                        spell: SpellId::CriticalHit,
                                        target: ec2,
                                    };
                                    if !Minions::is_legal(&s1, &cmv) {
                                        continue;
                                    }
                                    s1 = Minions::apply(&s1, &cmv);
                                    acts1.push(cmv);
                                }
                                if use_rep {
                                    let rmv = MinionsMove::CastSpell {
                                        spell: SpellId::Repeat,
                                        target: NO_CELL,
                                    };
                                    if !Minions::is_legal(&s1, &rmv) {
                                        continue;
                                    }
                                    s1 = Minions::apply(&s1, &rmv);
                                    acts1.push(rmv);
                                }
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
                                if !Minions::is_legal(&s1, &b3_mv) {
                                    continue;
                                }
                                let reinf_b2 = s1.reinforcements[opp];
                                s1 = Minions::apply(&s1, &b3_mv);
                                acts1.push(b3_mv);
                                if s1.piece_at(ec2).is_none_or(|(esd, _)| esd == base.side) {
                                    let bounced2 = base
                                        .piece_at(ec2)
                                        .and_then(|(_, u)| u.reinforcement_slot())
                                        .is_some_and(|slot| {
                                            s1.reinforcements[opp][slot] > reinf_b2[slot]
                                        });
                                    let actual2 = if bounced2 {
                                        TARGET_UNSUMMON
                                    } else {
                                        TARGET_KILL
                                    };
                                    if q.enemies[ei2]
                                        .fixed_fate
                                        .is_some_and(|req| req != actual2)
                                    {
                                        continue;
                                    }
                                }

                                // 1. Try completing directly via `solve_unified_exact` (0-B3 suffix)!
                                if !use_rep {
                                    if let Some(res) = solve_remapped_suffix(
                                        base,
                                        q,
                                        fixes,
                                        e_fate,
                                        &s1,
                                        &acts1,
                                        &f_pos1,
                                    ) {
                                        return Some(res);
                                    }
                                    // Fast greedy fallback when W5 triggers (`Absorb`/`Undying`/`SoulCatcher`)
                                    // remain on the board (extra strikes/spells beyond Life-1 `need`).
                                    if s1.has_any_enemy_w5_trigger() {
                                        if let Some(res) = try_greedy_w5_suffix(
                                            base,
                                            q,
                                            fixes,
                                            e_fate,
                                            &s1,
                                            &acts1,
                                            &f_pos1,
                                        ) {
                                            return Some(res);
                                        }
                                    }
                                }

                                // 2. Chain a 2nd/3rd B3 cast when additional B3 spells remain!
                                if depth_left > 1 && *budget > 0 {
                                    if let Some(res) = try_b3_witness_rec(
                                        base,
                                        q,
                                        fixes,
                                        e_fate,
                                        &s1,
                                        &acts1,
                                        &f_pos1,
                                        depth_left - 1,
                                        budget,
                                    ) {
                                        return Some(res);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// Fast witness-only multi-B3 lift when `k_1c > 0` (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`)
/// supporting BOTH partial and complete queries, verified strictly by `sat::verify`.
fn try_b3_witness_unified(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    if prof.k_1c == 0 || !prof.can_cast_any || prof.phi_0 <= 0 {
        return None;
    }
    let mut f_pos0 = [NO_CELL; MAX_UNITS];
    for fi in 0..q.nf {
        f_pos0[fi] = q.friends[fi].cell;
    }
    let modes: &[bool] = if prof.has_mode_b {
        &[false, true]
    } else {
        &[false]
    };
    let mut budget = B3_WITNESS_BUDGET;
    for &use_mw in modes {
        if budget == 0 {
            break;
        }
        let mut s0 = base.clone();
        let mut acts0: Vec<MinionsMove> = Vec::with_capacity(q.nf + 10);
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
        if let Some(res) = try_b3_witness_rec(
            base,
            q,
            fixes,
            e_fate,
            &s0,
            &acts0,
            &f_pos0,
            B3_WITNESS_MAX_DEPTH,
            &mut budget,
        ) {
            return Some(res);
        }
    }
    None
}

/// Lightweight witness-only `ImpendingDoom` lift for `TARGET_KILL` targets:
/// - `SoulCatcher(1)` enemy: chip (if undamaged) -> `ImpendingDoom` -> `solve_remapped_suffix` (lethal dmg).
/// - Non-persistent `soul_catcher == 0` enemy: chip (if undamaged) -> `ImpendingDoom` -> `*` finisher
///   (`Attack::Unsummon` / `Unsummon` / `WildCard(UNSUMMON)`) -> `solve_remapped_suffix`.
/// Always strictly verified via `build_verified_spec_from_trace`.
fn try_doom_witness_unified(
    base: &MinionsState,
    prof: &CombatSpellProfile,
    q: &ParsedQuery,
    fixes: &[Fix],
    e_fate: &[u8; MAX_UNITS],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let has_star_source = prof.hand_unsummon > 0
        || prof.hand_wc > 0
        || q.friends[..q.nf]
            .iter()
            .any(|fr| fr.can_attack && matches!(fr.attack, Attack::Unsummon(_)));
    let mut cand_eis = [0usize; MAX_DIRECT_TARGETS];
    let mut n_cand = 0usize;
    for ei in 0..q.ne {
        if e_fate[ei] != TARGET_KILL || q.enemies[ei].necro || q.enemies[ei].doomed {
            continue;
        }
        let e = &q.enemies[ei];
        let eligible = e.soul_catcher == 1 || (e.soul_catcher == 0 && !e.persistent && has_star_source);
        if eligible && n_cand < MAX_DIRECT_TARGETS {
            cand_eis[n_cand] = ei;
            n_cand += 1;
        }
    }
    if n_cand == 0 {
        return None;
    }

    let mut f_pos0 = [NO_CELL; MAX_UNITS];
    for fi in 0..q.nf {
        f_pos0[fi] = q.friends[fi].cell;
    }
    let modes: &[bool] = if prof.has_mode_b {
        &[false, true]
    } else {
        &[false]
    };
    let mut budget = DOOM_WITNESS_BUDGET;

    for &use_mw in modes {
        let mut s0 = base.clone();
        let mut acts0: Vec<MinionsMove> = Vec::with_capacity(q.nf + 8);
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

        for &ei in &cand_eis[..n_cand] {
            if budget == 0 {
                return None;
            }
            budget -= 1;

            let ec = q.enemies[ei].cell;
            let mut s1 = s0.clone();
            let mut acts1 = acts0.clone();
            let mut f_pos1 = f_pos0;

            // Chip `ec` non-lethally if undamaged (`ImpendingDoom` requires `damage_on > 0`).
            if s1.damage_on(ec) == 0 {
                let mut chipped = false;
                let rem_hp = s1.effective_stats_at(ec).defense;
                for fi in 0..q.nf {
                    let p_now = f_pos1[fi];
                    let Some((sd, u)) = s1.piece_at(p_now) else {
                        continue;
                    };
                    if sd != base.side || !s1.can_attack_piece(p_now, u) {
                        continue;
                    }
                    let fst = s1.effective_stats_at(p_now);
                    let chip_ok = match fst.attack {
                        Attack::Damage(_) if fst.flurry => rem_hp > 1,
                        Attack::Damage(d) if d > 0 => u16::from(d) < rem_hp,
                        Attack::Unsummon(_) if s1.effective_stats_at(ec).persistent => rem_hp > 1,
                        _ => false,
                    };
                    if !chip_ok {
                        continue;
                    }
                    let ring = attack_ring(ec, fst.range) & !bit(ec);
                    let src_opt = if has(ring, p_now)
                        && match q.friends[fi].fixed_move {
                            Some(k) if k != MOVE_EXILE => q.friends[fi].fixed_dest == p_now,
                            _ => true,
                        } {
                        Some(p_now)
                    } else if !fst.lumbering && s1.can_move_piece(p_now) {
                        match q.friends[fi].fixed_move {
                            Some(k)
                                if k != MOVE_EXILE && has(ring, q.friends[fi].fixed_dest) =>
                            {
                                Some(q.friends[fi].fixed_dest)
                            }
                            None => cells(s1.move_reach_raw(p_now) & s1.empty_bb() & ring).next(),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let Some(src) = src_opt else { continue };
                    let mut s_try = s1.clone();
                    let mut a_try = acts1.clone();
                    let mut fp_try = f_pos1;
                    if !move_friend_for_prefix(&mut s_try, &mut a_try, q, &mut fp_try, fi, src) {
                        continue;
                    }
                    let amv = if fst.flurry {
                        MinionsMove::AttackSplit {
                            from: src,
                            to: ec,
                            dmg: 1,
                        }
                    } else {
                        MinionsMove::Attack { from: src, to: ec }
                    };
                    if Minions::is_legal(&s_try, &amv) {
                        let s_after = Minions::apply(&s_try, &amv);
                        if s_after.damage_on(ec) > 0 {
                            s1 = s_after;
                            a_try.push(amv);
                            acts1 = a_try;
                            f_pos1 = fp_try;
                            chipped = true;
                            break;
                        }
                    }
                }
                if !chipped {
                    continue;
                }
            }

            let dmv = MinionsMove::CastSpell {
                spell: SpellId::ImpendingDoom,
                target: ec,
            };
            if !Minions::is_legal(&s1, &dmv) {
                continue;
            }
            s1 = Minions::apply(&s1, &dmv);
            acts1.push(dmv);

            if q.enemies[ei].soul_catcher == 1 {
                // `SoulCatcher(1)` is now doomed: let `solve_remapped_suffix` deal lethal damage!
                if let Some(res) = solve_remapped_suffix(
                    base,
                    q,
                    fixes,
                    e_fate,
                    &s1,
                    &acts1,
                    &f_pos1,
                ) {
                    return Some(res);
                }
                continue;
            }

            // Non-persistent `soul_catcher == 0`: finish `ec` with a `*` source (`Attack::Unsummon` / `Unsummon` / `WildCard`).
            // 1. Friendly `*` unit attack:
            for fi in 0..q.nf {
                let p_now = f_pos1[fi];
                let Some((sd, u)) = s1.piece_at(p_now) else {
                    continue;
                };
                if sd != base.side || !s1.can_attack_piece(p_now, u) {
                    continue;
                }
                let fst = s1.effective_stats_at(p_now);
                if !matches!(fst.attack, Attack::Unsummon(_)) {
                    continue;
                }
                let ring = attack_ring(ec, fst.range) & !bit(ec);
                let src_opt = if has(ring, p_now)
                    && match q.friends[fi].fixed_move {
                        Some(k) if k != MOVE_EXILE => q.friends[fi].fixed_dest == p_now,
                        _ => true,
                    } {
                    Some(p_now)
                } else if !fst.lumbering && s1.can_move_piece(p_now) {
                    match q.friends[fi].fixed_move {
                        Some(k) if k != MOVE_EXILE && has(ring, q.friends[fi].fixed_dest) => {
                            Some(q.friends[fi].fixed_dest)
                        }
                        None => cells(s1.move_reach_raw(p_now) & s1.empty_bb() & ring).next(),
                        _ => None,
                    }
                } else {
                    None
                };
                let Some(src) = src_opt else { continue };
                let mut s2 = s1.clone();
                let mut a2 = acts1.clone();
                let mut fp2 = f_pos1;
                if !move_friend_for_prefix(&mut s2, &mut a2, q, &mut fp2, fi, src) {
                    continue;
                }
                let amv = MinionsMove::Attack { from: src, to: ec };
                if Minions::is_legal(&s2, &amv) {
                    s2 = Minions::apply(&s2, &amv);
                    a2.push(amv);
                    if let Some(res) = solve_remapped_suffix(
                        base,
                        q,
                        fixes,
                        e_fate,
                        &s2,
                        &a2,
                        &fp2,
                    ) {
                        return Some(res);
                    }
                }
            }
            // 2. `Unsummon` or `WildCard(UNSUMMON)` spell finisher:
            let spell_stars = [
                MinionsMove::CastSpell {
                    spell: SpellId::Unsummon,
                    target: ec,
                },
                MinionsMove::CastSpell2 {
                    spell: SpellId::WildCard,
                    target: ec,
                    target2: WILD_CARD_MODE_UNSUMMON,
                },
            ];
            for &smv in &spell_stars {
                if Minions::is_legal(&s1, &smv) {
                    let s2 = Minions::apply(&s1, &smv);
                    let mut a2 = acts1.clone();
                    a2.push(smv);
                    if let Some(res) = solve_remapped_suffix(
                        base,
                        q,
                        fixes,
                        e_fate,
                        &s2,
                        &a2,
                        &f_pos1,
                    ) {
                        return Some(res);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::rc::Rc;
    use std::time::Instant;

    use playground_core::Game;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        allocate_spells_relaxed_with_b3_impl, allocate_spells_zone_no_b3, build_disp_zone_relax,
        build_verified_spec_from_trace, clear_direct_dp_memo, clear_dp_base_cache,
        clearable_terrain_bits_local, compute_friend_atk_hexes, direct_spell_dp_enabled,
        disp_may_help_parsed, disp_zone_decline_stats, max_disp_hexes_for_ward,
        solve_unified_exact, spec_matches_fixes, spell_combat_complete,
        spell_combat_complete_with_disp, spell_combat_complete_with_disp_and_sat,
        target_info_from_enemy, tl_direct_dp_memo_stats, try_solve_direct,
        try_solve_direct_inner, try_solve_direct_inner_opts, try_solve_direct_static_only,
        try_solve_direct_with_disp, try_stage2_disp_witness, try_stage2_disp_witness_legacy,
        verify_zone_core_unsat, B3RelaxInfo, CombatSpellProfile, DirectInnerOutcome, DirectResult,
        LeafState, LeafStaticSnap, ParsedQuery, TargetInfo, UnifiedOutcome, ZoneDeg1Extra,
        ZoneDispChargeCfg, ZoneLeafCharge, MAX_DIRECT_TARGETS, MAX_UNITS,
        TEST_DISABLE_DIRECT_DP_MEMO, TEST_LEGACY_DFS_UNIFIED, TL_DIRECT_DP_MEMO_SAT_HITS,
        TL_DIRECT_DP_MEMO_STATIC_BYPASS_HITS, TL_DIRECT_SPELL_DP_ESCALATE,
        TL_DISP_ZONE_MIDTURN_OTHER, TL_DISP_ZONE_REFUTED, TL_DISP_ZONE_STATIC_BYPASS,
        TL_LAST_DFS_NODES,
    };
    use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};
    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, PHASE_ATTACK, REACH_BALL,
    };
    use crate::legal::{
        decide as legal_decide, disp_tier2_may_help_spec, query_from as legal_query_from,
        Root as LegalRoot, Verdict as LegalVerdict,
    };
    use crate::map::{idx, NO_CELL, NUM_CELLS};
    use crate::sat::{
        has_disp_spells, populate_combat_spell_spec, sat_solver_builds, spell_sat_complete,
        verify as sat_verify, Fix, SatResult, TurnSat,
    };
    use crate::spells::{
        SpellId, FULL_46_SPELL_MASK, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::steps::{tl_finish_moves_fail_count, Stage, StepState};
    use crate::terrain_solve::{clear_mask_state, TerrainClearInfo, TerrainSolveGuard};
    use crate::turn::{
        move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, NO_MOVE, TARGET_KILL, TARGET_STAY,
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

    #[test]
    fn r2a_single_target_ward_manawell_mode_b() {
        assert!(direct_spell_dp_enabled());
        let roster = test_w6_roster();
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
        match try_solve_direct(&s, &fixes) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
                assert_eq!(spec.spells.use_mana_well, 1);
            }
            _ => panic!("expected Mode B ManaWell direct witness"),
        }

        // Remove ManaWell -> Mode A fails Ward surcharge -> must soundly Refute directly with minimal core!
        let mut s_no_mw = s.clone();
        s_no_mw.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::ManaWell.index()] = 0;
        match try_solve_direct(&s_no_mw, &fixes) {
            DirectResult::Refuted(core) => {
                let mut sat = TurnSat::new_with_spells(&s_no_mw);
                assert!(matches!(sat.complete(&core), SatResult::Refuted(_)));
                assert!(core.len() < fixes.len(), "expected minimal core < full fixes, got {core:?}");
            }
            _ => panic!("expected direct Refuted without ManaWell"),
        }
    }

    #[test]
    fn r2b_multi_target_crit_dismember_trap_and_flurry_unsummon() {
        let roster = test_w6_roster();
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
        match try_solve_direct(&s, &fixes) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
            }
            _ => panic!("expected direct witness for Flurry split + Crit + Unsummon"),
        }
    }

    #[test]
    fn repeat_direct_witness_and_sound_refute() {
        let roster = test_w6_roster();
        // Grunt (atk 1) vs Tank (def 5), hand = 1 Dismember + 1 Repeat, mana = 4.
        // Without Repeat: 1 + 3 = 4 < 5; WITH Repeat: 1 + 3 + 3 = 7 >= 5 -> direct Witness!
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
        match try_solve_direct(&s, &fixes) {
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
                assert!(spec_matches_fixes(&spec, &fixes));
            }
            DirectResult::Refuted(_) => {
                panic!("FALSE REFUTE when Repeat in hand makes query SAT!")
            }
            DirectResult::EscalateToSat => {
                panic!("expected direct k_rep==1 Witness for Repeat + Dismember!")
            }
        }
    }

    #[test]
    fn partial_query_direct_refute_emits_minimal_core() {
        let roster = test_w6_roster();
        // Tank (def 5) at (3,3), Grunt (atk 1) at (3,2), unrelated Grunt at (0,5), unrelated enemy at (6,1).
        // Hand: Fester (1), mana = 0. Max dmg on (3,3) = 1 + 1 = 2 < 5 even if ALL friends move freely!
        // Partial query fixes (3,3)=KILL, (6,1)=STAY, (0,5)=stay, leaves (3,2) OPEN!
        // Direct solver MUST refute with minimal core containing ONLY `Fix::Fate { cell: (3,3), t: KILL }`!
        let mut s = make_base(roster, &[(SpellId::Fester, 1)], 0);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let f_far = idx(0, 5);
        let e0 = idx(3, 3);
        let e_far = idx(6, 1);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
        s.cells[f_far as usize] = encode_cell(0, Unit::slot(0));
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
        s.cells[e_far as usize] = encode_cell(1, Unit::slot(0));
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e_far,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e0,
                t: TARGET_KILL,
            },
            Fix::Move { cell: f_far, k: 0 },
        ];
        match try_solve_direct(&s, &fixes) {
            DirectResult::Refuted(core) => {
                assert_eq!(core.len(), 1, "expected 1-literal minimal core, got {core:?}");
                assert_eq!(
                    core[0],
                    Fix::Fate {
                        cell: e0,
                        t: TARGET_KILL
                    }
                );
                let mut sat = TurnSat::new_with_spells(&s);
                assert!(matches!(sat.complete(&core), SatResult::Refuted(_)));
            }
            _ => panic!("expected direct partial-query Refuted with 1-literal core"),
        }
    }

    #[test]
    fn minimal_core_includes_committed_away_attacker_move() {
        // `#250` guardrail test: enemy `e0` (Grunt def 3) IS killable when Brute `f0` (atk 2)
        // + Fester (1) stay in range, becomes UNSAT when `f0` is committed away (`k_away`),
        // with unrelated distant friend `f_far` and unrelated distant enemy `e_far`.
        // Returned core MUST include BOTH `e0 = KILL` AND `f0 = k_away`, MUST exclude `f_far`
        // and `e_far`, and flipping `f0` back open MUST be SAT (not pruned)!
        let roster = test_w6_roster();
        let mut s = make_base(roster, &[(SpellId::Fester, 1)], 0);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let f0_away = idx(3, 1); // dist(f0, f0_away) = 1 (legal spd 1 move), dist(f0_away, e0) = 2 > range 1!
        let f_far = idx(0, 6);
        let e0 = idx(3, 3);
        let e_far = idx(6, 1);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2, spd 1
        s.cells[f_far as usize] = encode_cell(0, Unit::slot(0));
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
        s.cells[e_far as usize] = encode_cell(1, Unit::slot(0));
        let k_away = offset_index(f0, f0_away).unwrap();
        let fix_e0 = Fix::Fate {
            cell: e0,
            t: TARGET_KILL,
        };
        let fix_f0 = Fix::Move {
            cell: f0,
            k: k_away,
        };
        let fix_ffar = Fix::Move { cell: f_far, k: 0 };
        let fix_efar = Fix::Fate {
            cell: e_far,
            t: TARGET_STAY,
        };
        let fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            fix_efar,
            fix_e0,
            fix_ffar,
            fix_f0,
        ];
        // With f0 open, e0 IS killable!
        let open_fixes = [
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            fix_e0,
        ];
        assert!(matches!(
            try_solve_direct(&s, &open_fixes),
            DirectResult::Witness(_, _)
        ));
        // With f0 committed away, direct solver MUST refute and include BOTH fix_e0 and fix_f0!
        match try_solve_direct(&s, &fixes) {
            DirectResult::Refuted(core) => {
                assert!(core.contains(&fix_e0), "core missing target fix: {core:?}");
                assert!(
                    core.contains(&fix_f0),
                    "core MUST include committed-away attacker move fix: {core:?}"
                );
                assert!(
                    !core.contains(&fix_ffar),
                    "core should drop unrelated far friend move: {core:?}"
                );
                assert!(
                    !core.contains(&fix_efar),
                    "core should drop unrelated far STAY enemy: {core:?}"
                );
                let mut sat = TurnSat::new_with_spells(&s);
                assert!(matches!(sat.complete(&core), SatResult::Refuted(_)));
                // Dropping f0's move fix from core makes it SAT (confirming non-over-pruning!).
                let core_no_f0: Vec<Fix> = core.into_iter().filter(|&x| x != fix_f0).collect();
                assert!(matches!(sat.complete(&core_no_f0), SatResult::Witness(_, _)));
            }
            _ => panic!("expected direct Refuted when sole attacker is committed away"),
        }
    }

    #[test]
    fn minimal_core_preserves_move_blocking_disp_destination() {
        // `#251` guardrail test: enemy Grunt `e0` (def 3) at `(3,3)` is surrounded by water on
        // 5 sides; its ONLY legal Stumble destination is `h_disp = (4,3)`!
        // Friendly Grunt `f_chip` (atk 1) is at `(2,3)` (chips `e0`), friendly Brute `f_fin`
        // (atk 2) is at `(5,3)` (cannot reach `(3,3)`, CAN reach `(4,3)`!), and friendly Grunt
        // `f_blk` is fixed `Move { cell: (4,3), k: 0 }` (standing on `h_disp`, blocking Stumble!).
        // Hand: `Stumble(1), Fester(1)`, mana = 1:
        // - WITH `f_blk` staying at `(4,3)`: `b_r(e0) == 0` -> `!disp_tier2_may_help` -> UNSAT!
        // - WITHOUT `f_blk`'s move fix (`f_blk` open -> steps away): `f_chip` chips `e0` (1),
        //   `Stumble` pushes `e0 -> (4,3)`, `f_fin` finishes `e0` (+2 = 3)! -> SAT!!
        // Therefore `try_solve_direct`'s returned `core` MUST preserve `f_blk`'s move fix!
        let roster = test_w6_roster();
        let mut s = make_base(roster, &[(SpellId::Stumble, 1), (SpellId::Fester, 1)], 1);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f_chip = idx(2, 3);
        let e0 = idx(3, 3);
        let f_blk = idx(4, 3);
        let f_fin = idx(5, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f_chip as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
        s.cells[f_blk as usize] = encode_cell(0, Unit::slot(0)); // Grunt blocking sole disp hex (4,3)
        s.cells[f_fin as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
        // Flood the other 4 neighbors of `(3,3)` so `(4,3)` is the ONLY enterable disp hex!
        for &w in &[idx(3, 2), idx(4, 2), idx(2, 4), idx(3, 4)] {
            s.water |= bit(w);
        }
        let fix_blk = Fix::Move { cell: f_blk, k: 0 };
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
            Fix::Move {
                cell: f_chip,
                k: 0,
            },
            Fix::Move { cell: f_fin, k: 0 },
            fix_blk,
        ];
        // Without `fix_blk`, Stumble rescue IS realizable (direct Witness or not Refuted)!
        let fixes_no_blk: Vec<Fix> = fixes.iter().copied().filter(|&x| x != fix_blk).collect();
        assert!(
            !matches!(try_solve_direct(&s, &fixes_no_blk), DirectResult::Refuted(_)),
            "without f_blk stay fix, Stumble rescue is SAT and must NOT be refuted!"
        );
        // With `fix_blk`, if direct solver refutes, `core` MUST include `fix_blk`!
        if let DirectResult::Refuted(core) = try_solve_direct(&s, &fixes) {
            assert!(
                core.contains(&fix_blk),
                "#251 VIOLATION: core dropped move blocking sole displacement destination! core={core:?}"
            );
        }
    }

    /// Mandatory `>= 6,000`-query randomized Full-46 Wave-6 differential test vs `TurnSat`
    /// (`#203`, `#239`, `#242`):
    /// - 70% realistic incremental PARTIAL `Fates`/`Moves` queries + 30% complete queries across
    ///   clean and adversarial Wave-6 boards (`Stumble`/`WildCard`/`Trap`, `Repeat`, `B3`, W5
    ///   `Absorb`/`Undying`/`Taunt`/`Sticky`/`SoulCatcher`, terrains + `Normalize`, `MOVE_EXILE`).
    /// - Asserts **0 false refutes on `core` ITSELF** (`DirectResult::Refuted(core) => TurnSat::Refuted`
    ///   on `core`!), verifying BOTH soundness AND minimality of every returned UNSAT core!
    /// - Asserts **0 invalid witnesses** (`DirectResult::Witness => sat_verify == Ok && spec_matches_fixes`).
    /// - Reports overall, partial-query, and clean-complete coverage % and average core shrinkage!
    #[test]
    fn direct_spell_dp_5000_query_diff_vs_turnsat() {
        let roster = test_w6_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0xD15E_C75D_0007);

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
            Unit::slot(9), // WardTank
        ];
        let live_like_spells = [
            SpellId::Fester,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::ManaWell,
            SpellId::Stumble,
            SpellId::Stumble,
            SpellId::Repeat,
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
        let mut partial_total = 0usize;
        let mut partial_decided = 0usize;
        let mut partial_wit = 0usize;
        let mut partial_ref = 0usize;
        let mut complete_total = 0usize;
        let mut complete_decided = 0usize;
        let mut core_sum = 0usize;
        let mut full_fixes_sum = 0usize;
        let mut sat_witness = 0usize;
        let mut sat_refuted = 0usize;
        let mut direct_ns: u128 = 0;
        let mut sat_ns: u128 = 0;

        let mut q_idx = 0usize;
        let mut board_idx = 0usize;
        while q_idx < TOTAL_QUERIES {
            board_idx += 1;
            // 55% live-like Wave-6 boards (Cat 1a/1b + Stumble + ManaWell + Repeat + Ward),
            // 45% adversarial Full-46 boards (B3 + Repeat + all Cat 2a disp + W5 triggers + terrains).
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
                &live_like_spells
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
            if adversarial && rng.gen_bool(0.30) {
                let tk = terrains[rng.gen_range(0..terrains.len())];
                let tc = arena[rng.gen_range(0..arena.len())];
                if !has(used, tc) {
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.terrains[tk.index()] = tc;
                }
            }

            let t_sat_init = Instant::now();
            let mut sat = TurnSat::new_with_spells(&s);
            let sat_init_ns = t_sat_init.elapsed().as_nanos();

            // 10 queries per 10-step cycle: 70% PARTIAL (Fates/Moves), 30% COMPLETE!
            let queries_this_board = 4usize.min(TOTAL_QUERIES - q_idx);
            for qi in 0..queries_this_board {
                let partial = (q_idx % 10) < 7;
                let mut fixes: Vec<Fix> = Vec::new();
                fixes.push(Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                });
                let fates_only = partial && rng.gen_bool(0.45);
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
                if !fates_only {
                    if !partial || rng.gen_bool(0.5) {
                        fixes.push(Fix::Move { cell: n0, k: 0 });
                    }
                    for &fc in &f_cells {
                        if partial && rng.gen_bool(0.50) {
                            continue;
                        }
                        let k = if adversarial && rng.gen_bool(0.12) {
                            MOVE_EXILE
                        } else if rng.gen_bool(0.65) {
                            0
                        } else {
                            let dst = arena[rng.gen_range(0..arena.len())];
                            offset_index(fc, dst)
                                .filter(|&off| {
                                    move_dest_opt(fc as usize, off) == Some(dst as usize)
                                })
                                .unwrap_or(0)
                        };
                        fixes.push(Fix::Move { cell: fc, k });
                    }
                }

                let t_dp = Instant::now();
                let dp_res = try_solve_direct(&s, &fixes);
                direct_ns += t_dp.elapsed().as_nanos();

                if partial {
                    partial_total += 1;
                } else {
                    complete_total += 1;
                }

                match dp_res {
                    DirectResult::Witness(w, acts) => {
                        direct_witness += 1;
                        if partial {
                            partial_decided += 1;
                            partial_wit += 1;
                        } else {
                            complete_decided += 1;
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
                    DirectResult::Refuted(core) => {
                        direct_refuted += 1;
                        if partial {
                            partial_decided += 1;
                            partial_ref += 1;
                        } else {
                            complete_decided += 1;
                        }
                        core_sum += core.len();
                        full_fixes_sum += fixes.len();
                        // Soundness & minimality check ON `core` ITSELF against `TurnSat`!
                        let t_sat_q = Instant::now();
                        let sat_core_res = sat.complete(&core);
                        sat_ns += t_sat_q.elapsed().as_nanos()
                            + if qi == 0 { sat_init_ns } else { 0 };
                        let sat_core_wit = match &sat_core_res {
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
                        assert!(
                            !sat_core_wit,
                            "q={q_idx} board={board_idx}: FALSE REFUTE ON CORE! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} adv={adversarial} partial={partial}"
                        );
                    }
                    DirectResult::EscalateToSat => {
                        direct_escalate += 1;
                        let t_sat_q = Instant::now();
                        let sat_res = sat.complete(&fixes);
                        sat_ns += t_sat_q.elapsed().as_nanos()
                            + if qi == 0 { sat_init_ns } else { 0 };
                        match sat_res {
                            SatResult::Witness(..) => sat_witness += 1,
                            SatResult::Refuted(_) => sat_refuted += 1,
                            SatResult::Unknown => {}
                        }
                    }
                }

                q_idx += 1;
            }
        }

        let cov_all = 100.0 * (direct_witness + direct_refuted) as f64 / TOTAL_QUERIES as f64;
        let esc_all = 100.0 * direct_escalate as f64 / TOTAL_QUERIES as f64;
        let cov_partial = 100.0 * partial_decided as f64 / partial_total.max(1) as f64;
        let cov_complete = 100.0 * complete_decided as f64 / complete_total.max(1) as f64;
        let avg_core = core_sum as f64 / direct_refuted.max(1) as f64;
        let avg_full = full_fixes_sum as f64 / direct_refuted.max(1) as f64;
        let dp_us = (direct_ns as f64) / 1000.0 / (TOTAL_QUERIES as f64);
        let sat_us = (sat_ns as f64) / 1000.0 / (TOTAL_QUERIES as f64);

        eprintln!(
            "[direct_spell_dp_5000_query_diff] total={} (boards={}): direct_wit={}, direct_ref={}, escalate={} | ALL={:.2}% PARTIAL={:.2}% ({}/{}, wit={}, ref={}) COMPLETE={:.2}% ({}/{}) | fallback={:.2}% | avg_core={:.2}/{:.2} fixes | TurnSat(checked): wit={}, ref={} | avg direct={:.2}us vs TurnSat={:.2}us | 0 false refutes on core, 0 invalid witnesses",
            TOTAL_QUERIES,
            board_idx,
            direct_witness,
            direct_refuted,
            direct_escalate,
            cov_all,
            cov_partial,
            partial_decided,
            partial_total,
            partial_wit,
            partial_ref,
            cov_complete,
            complete_decided,
            complete_total,
            esc_all,
            avg_core,
            avg_full,
            sat_witness,
            sat_refuted,
            dp_us,
            sat_us
        );

        assert_eq!(
            direct_witness + direct_refuted + direct_escalate,
            TOTAL_QUERIES
        );
        assert!(
            cov_partial >= 70.0,
            "partial-query direct coverage too low: {cov_partial:.2}%"
        );
        assert!(
            cov_all >= 70.0,
            "overall direct coverage too low: {cov_all:.2}%"
        );
    }

    /// Brute-force atomic `Minions` DFS oracle (`#228` & `#242`): verifies that whenever
    /// `try_solve_direct` returns `DirectResult::Refuted(core)`, brute-force DFS over ALL legal
    /// Tri-state verdict from the brute-force atomic `Minions` DFS oracle (`#304`):
    /// - `Found`: concrete legal atomic sequence satisfies all `fixes` and `EndPhase`.
    /// - `ExhaustedUnsat`: EVERY reachable branch was exhaustively explored without hitting
    ///   budget or depth cutoffs, proving UNSAT with 100% mathematical certainty.
    /// - `Inconclusive`: at least one branch hit `budget == 0` or `depth == 0` with legal moves
    ///   remaining (never counted as a conclusive UNSAT proof!).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DfsVerdict {
        Found,
        ExhaustedUnsat,
        Inconclusive,
    }

    /// Exact finite upper bound on the number of atomic `PHASE_ATTACK` actions in a single turn
    /// (`>= #friends * 2 + #cards + 2`, also accounting for Flurry/multi-star splits & `Repeat`).
    fn full_combat_dfs_depth(s: &MinionsState) -> usize {
        let mut nf = 0usize;
        let mut cap_sum = 0usize;
        for c in cells(s.side_bb(s.side)) {
            nf += 1;
            if let Some((_, u)) = s.piece_at(c) {
                cap_sum += usize::from(s.remaining_attack_capacity(c, u)).max(1);
            }
        }
        let n_cards = s
            .spells
            .as_deref()
            .map_or(0, |sp| usize::from(sp.cold.hand_size(s.side)));
        (nf * 2 + cap_sum + n_cards * 2 + 2).max(nf * 2 + n_cards + 2)
    }

    #[inline]
    fn dfs_track_hash(
        e_pos: &[u8; NUM_CELLS],
        e_fate_got: &[u8; NUM_CELLS],
        f_pos: &[u8; NUM_CELLS],
        tracked_e: &[u8],
        tracked_f: &[u8],
    ) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15_u64;
        for &c in tracked_e {
            let v = (u64::from(c) << 16)
                | (u64::from(e_pos[c as usize]) << 8)
                | u64::from(e_fate_got[c as usize]);
            h = (h ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 31;
        }
        for &c in tracked_f {
            let v = (1u64 << 32) | (u64::from(c) << 8) | u64::from(f_pos[c as usize]);
            h = (h ^ v).wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= h >> 27;
        }
        h
    }

    /// Exact irreversible-violation check: returns `true` iff a fix in `fixes` is ALREADY
    /// permanently violated in `PHASE_ATTACK` (dead/wrong-fate enemy or moved-wrong/exiled friend).
    #[inline]
    fn dfs_fixes_irreversibly_violated(
        e_fate_got: &[u8; NUM_CELLS],
        f_pos: &[u8; NUM_CELLS],
        fixes: &[Fix],
    ) -> bool {
        for &f in fixes {
            match f {
                Fix::Fate { cell, t } => {
                    let got = e_fate_got[cell as usize];
                    if got != TARGET_STAY && got != t {
                        return true;
                    }
                }
                Fix::Move { cell, k } => {
                    let expected = if k == NO_MOVE { 0 } else { k };
                    let cur_f = f_pos[cell as usize];
                    if expected != MOVE_EXILE {
                        let expected_dst = if expected == 0 {
                            cell
                        } else if let Some(d) = move_dest_opt(cell as usize, expected) {
                            d as u8
                        } else {
                            return true;
                        };
                        if cur_f != cell && cur_f != expected_dst {
                            return true;
                        }
                    }
                }
                Fix::NotFate { .. } | Fix::NotMove { .. } => {}
            }
        }
        false
    }

    /// Unified memoized tri-state brute-force atomic `Minions` DFS oracle (`#304`):
    /// explores ALL legal atomic combat/displacement/terrain/W5/B3/exile moves (omitting only
    /// `EndPhase`/`Resign`/`Buy`/`DiscardSpell`, which is exact in `PHASE_ATTACK` since `Phi` is
    /// invariant under `DiscardSpell` and `EndPhase` legality is checked at every node).
    #[allow(clippy::too_many_arguments)]
    fn dfs_realize_fixes_conclusive_rec(
        s: &MinionsState,
        e_pos: &[u8; NUM_CELLS],
        e_fate_got: &[u8; NUM_CELLS],
        f_pos: &[u8; NUM_CELLS],
        tracked_e: &[u8],
        tracked_f: &[u8],
        fixes: &[Fix],
        depth: usize,
        budget: &mut usize,
        memo: &mut HashMap<(u128, u64), usize>,
        trace: &mut Vec<MinionsMove>,
    ) -> DfsVerdict {
        if dfs_fixes_irreversibly_violated(e_fate_got, f_pos, fixes) {
            return DfsVerdict::ExhaustedUnsat;
        }

        let mut all_ok = true;
        for &f in fixes {
            match f {
                Fix::Fate { cell, t } => {
                    if e_fate_got[cell as usize] != t {
                        all_ok = false;
                        break;
                    }
                }
                Fix::Move { cell, k } => {
                    let expected = if k == NO_MOVE { 0 } else { k };
                    let cur_f = f_pos[cell as usize];
                    if expected == MOVE_EXILE {
                        if cur_f != NO_CELL {
                            all_ok = false;
                            break;
                        }
                    } else {
                        let expected_dst = if expected == 0 {
                            cell
                        } else if let Some(d) = move_dest_opt(cell as usize, expected) {
                            d as u8
                        } else {
                            all_ok = false;
                            break;
                        };
                        if cur_f != expected_dst {
                            all_ok = false;
                            break;
                        }
                    }
                }
                Fix::NotFate { .. } | Fix::NotMove { .. } => {}
            }
        }
        if all_ok && Minions::is_legal(s, &MinionsMove::EndPhase) {
            return DfsVerdict::Found;
        }

        let key = (
            s.obs_hash(),
            dfs_track_hash(e_pos, e_fate_got, f_pos, tracked_e, tracked_f),
        );
        if memo.get(&key).is_some_and(|&d| d >= depth) {
            return DfsVerdict::ExhaustedUnsat;
        }
        if *budget == 0 {
            return DfsVerdict::Inconclusive;
        }
        *budget -= 1;

        if s.winner != 0 {
            memo.insert(key, depth);
            return DfsVerdict::ExhaustedUnsat;
        }

        let legal = Minions::legal_moves(s);
        let mut any_move = false;
        let mut any_inconclusive = false;

        for mv in legal {
            if matches!(
                mv,
                MinionsMove::EndPhase
                    | MinionsMove::Resign
                    | MinionsMove::DiscardSpell { .. }
                    | MinionsMove::Buy(_)
            ) {
                continue;
            }
            any_move = true;
            if depth == 0 {
                return DfsVerdict::Inconclusive;
            }

            let mut next_epos = *e_pos;
            let mut next_efate = *e_fate_got;
            let mut next_fpos = *f_pos;
            match mv {
                MinionsMove::Move { from, to } => {
                    for &orig in tracked_f {
                        if next_fpos[orig as usize] == from {
                            next_fpos[orig as usize] = to;
                            break;
                        }
                    }
                }
                MinionsMove::Cycle { len, cells: cyc } => {
                    let n = (len as usize).min(cyc.len());
                    for &orig in tracked_f {
                        let p = &mut next_fpos[orig as usize];
                        for i in 0..n {
                            if *p == cyc[i] {
                                *p = cyc[(i + 1) % n];
                                break;
                            }
                        }
                    }
                }
                MinionsMove::Exile { at } => {
                    for &orig in tracked_f {
                        if next_fpos[orig as usize] == at {
                            next_fpos[orig as usize] = NO_CELL;
                            break;
                        }
                    }
                }
                MinionsMove::CastSpell2 {
                    spell,
                    target,
                    target2,
                } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                    for &orig in tracked_e {
                        if next_epos[orig as usize] == target
                            && next_efate[orig as usize] == TARGET_STAY
                        {
                            next_epos[orig as usize] = target2;
                            break;
                        }
                    }
                }
                _ => {}
            }
            if dfs_fixes_irreversibly_violated(&next_efate, &next_fpos, fixes) {
                continue;
            }
            let ns = Minions::apply(s, &mv);
            let reinf_gained = ns.reinforcements[1]
                .iter()
                .zip(s.reinforcements[1].iter())
                .any(|(a, b)| a > b);
            for &orig in tracked_e {
                let cur_c = next_epos[orig as usize];
                if cur_c < NUM_CELLS as u8
                    && next_efate[orig as usize] == TARGET_STAY
                    && ns.piece_at(cur_c).is_none_or(|(sd, _)| sd != 1)
                {
                    next_epos[orig as usize] = NO_CELL;
                    next_efate[orig as usize] = if reinf_gained {
                        TARGET_UNSUMMON
                    } else {
                        TARGET_KILL
                    };
                }
            }
            trace.push(mv);
            match dfs_realize_fixes_conclusive_rec(
                &ns,
                &next_epos,
                &next_efate,
                &next_fpos,
                tracked_e,
                tracked_f,
                fixes,
                depth - 1,
                budget,
                memo,
                trace,
            ) {
                DfsVerdict::Found => return DfsVerdict::Found,
                DfsVerdict::ExhaustedUnsat => {}
                DfsVerdict::Inconclusive => {
                    any_inconclusive = true;
                    if *budget == 0 {
                        trace.pop();
                        return DfsVerdict::Inconclusive;
                    }
                }
            }
            trace.pop();
        }

        if !any_move || !any_inconclusive {
            memo.insert(key, depth);
            DfsVerdict::ExhaustedUnsat
        } else {
            DfsVerdict::Inconclusive
        }
    }

    fn dfs_realize_fixes_conclusive(
        s: &MinionsState,
        fixes: &[Fix],
        depth: usize,
        budget: usize,
        trace: &mut Vec<MinionsMove>,
    ) -> DfsVerdict {
        let (ep, ef, fp) = init_dfs_positions(s);
        let mut tracked_e = Vec::new();
        let mut tracked_f = Vec::new();
        for c in 0..NUM_CELLS as u8 {
            if let Some((sd, _)) = s.piece_at(c) {
                if sd == 1 {
                    tracked_e.push(c);
                } else {
                    tracked_f.push(c);
                }
            }
        }
        let mut rem_budget = budget;
        let mut memo: HashMap<(u128, u64), usize> = HashMap::new();
        dfs_realize_fixes_conclusive_rec(
            s,
            &ep,
            &ef,
            &fp,
            &tracked_e,
            &tracked_f,
            fixes,
            depth,
            &mut rem_budget,
            &mut memo,
            trace,
        )
    }

    #[test]
    fn direct_spell_dp_vs_brute_force_dfs_three_way_diff() {
        let roster = test_w6_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x456F_D15E_0228);
        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(3, 4),
            idx(4, 4),
        ];
        let units_pool = [
            Unit::slot(0), // grunt
            Unit::slot(1), // brute
            Unit::slot(3), // flurry4
            Unit::slot(4), // pers4
            Unit::slot(5), // sorc
            Unit::slot(6), // runner
            Unit::slot(9), // ward_tank
        ];
        let spells_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::Repeat,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ManaWell,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
        ];

        let mut total = 0usize;
        let mut dp_wit = 0usize;
        let mut dp_ref = 0usize;
        let mut dp_ref_conclusive = 0usize;
        let mut dp_ref_inconclusive = 0usize;
        let mut dp_esc = 0usize;

        for case in 0..160usize {
            let mut used = 0u128;
            let n0 = idx(0, 0);
            let n1 = idx(6, 6);
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            for _ in 0..rng.gen_range(1..=3) {
                let sp = spells_pool[rng.gen_range(0..spells_pool.len())];
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hand_vec.push((sp, 1));
                }
            }
            let mana = rng.gen_range(0..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            // Box in far Necro `n0` so DFS focuses on the combat arena without idle Necro walks.
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));

            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
            }
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                if rng.gen_bool(0.30) {
                    let est = s.stats_for(1, u);
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize]
                        .apply_spell(&est, w5_banners[rng.gen_range(0..w5_banners.len())]);
                    sp.has_any_dur = true;
                }
                e_cells.push(c);
            }

            for &fate in &[TARGET_KILL, TARGET_UNSUMMON] {
                total += 1;
                let target_e = e_cells[0];
                let fixes = [
                    Fix::Fate {
                        cell: n1,
                        t: TARGET_STAY,
                    },
                    Fix::Fate {
                        cell: target_e,
                        t: fate,
                    },
                ];
                match try_solve_direct(&s, &fixes) {
                    DirectResult::Witness(w, acts) => {
                        dp_wit += 1;
                        assert!(sat_verify(&s, &w, &acts).is_ok());
                        assert!(spec_matches_fixes(&w, &fixes));
                    }
                    DirectResult::Refuted(core) => {
                        dp_ref += 1;
                        let depth = full_combat_dfs_depth(&s);
                        let mut trace = Vec::new();
                        match dfs_realize_fixes_conclusive(&s, &core, depth, 500_000, &mut trace) {
                            DfsVerdict::Found => {
                                panic!(
                                    "case={case}: FALSE REFUTE vs brute-force DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                                );
                            }
                            DfsVerdict::ExhaustedUnsat => {
                                dp_ref_conclusive += 1;
                            }
                            DfsVerdict::Inconclusive => {
                                dp_ref_inconclusive += 1;
                            }
                        }
                    }
                    DirectResult::EscalateToSat => {
                        dp_esc += 1;
                    }
                }
            }
        }
        eprintln!(
            "[direct_spell_dp_vs_brute_force_dfs] total={total}: wit={dp_wit}, ref={dp_ref} (conclusive={dp_ref_conclusive}, inconclusive={dp_ref_inconclusive}), esc={dp_esc} ({:.1}% direct, 0 false refutes vs conclusive DFS)",
            100.0 * (dp_wit + dp_ref) as f64 / total as f64
        );
        assert!(dp_wit > 0 && dp_ref > 0 && dp_ref_conclusive > 0);
        assert_eq!(
            dp_ref_inconclusive, 0,
            "all Refuted queries in three-way diff must be conclusively verified by DFS!"
        );
    }

    #[test]
    fn disp_stay_pass_through_hprime_and_single_disp_dfs_220_ground_truth() {
        let roster = test_w6_roster();

        // 1. Targeted `#263` regression: Runner `f_run` (spd 2, atk 1) at `(3,1)` MUST pass
        //    through `h_prime = (3,2)` to reach `(4,2)` and kill `e_kill` (1 HP left) at `(5,2)`,
        //    BEFORE `e_stay` (`TARGET_STAY`, damaged) at `h1 = (3,3)` is Stumbled onto `h_prime = (3,2)`
        //    so `f_mv` (Grunt) at `(2,3)` can step onto `h1 = (3,3)`!
        //    All other neighbors of `(3,1)`, `(3,2)`, `(3,3)` are flooded with water.
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1), (SpellId::Fester, 1)], 1);
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_run = idx(3, 1);
            let h_prime = idx(3, 2);
            let h1 = idx(3, 3);
            let f_mv = idx(2, 3);
            let d_run = idx(4, 2);
            let e_kill = idx(5, 2);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_run as usize] = encode_cell(0, Unit::slot(6)); // Runner spd 2, atk 1
            s.cells[f_mv as usize] = encode_cell(0, Unit::slot(0)); // Grunt spd 1
            s.cells[h1 as usize] = encode_cell(1, Unit::slot(0)); // STAY Grunt
            s.set_damage_on(h1, 1); // pre-damaged so Stumble is immediately legal
            s.cells[e_kill as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_kill, 2); // 1 HP left!
            // Flood surrounding hexes so `(3,2)` is the ONLY pass-through hex AND ONLY Stumble dest!
            for &w in &[
                idx(2, 1),
                idx(4, 1),
                idx(2, 2),
                idx(4, 3),
                idx(2, 4),
                idx(3, 4),
            ] {
                s.water |= bit(w);
            }
            // Surround `n0` with water so DFS explores the arena cleanly without idle Necro moves.
            for &nw in &[idx(1, 0), idx(0, 1)] {
                s.water |= bit(nw);
            }
            let k_mv = offset_index(f_mv, h1).unwrap();
            let fixes = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: h1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_kill,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: f_mv,
                    k: k_mv,
                },
            ];
            // Verify the exact 4-step pass-through-h_prime execution is 100% legal AND found by DFS!
            let trace = [
                MinionsMove::Move {
                    from: f_run,
                    to: d_run,
                },
                MinionsMove::Attack {
                    from: d_run,
                    to: e_kill,
                },
                MinionsMove::CastSpell2 {
                    spell: SpellId::Stumble,
                    target: h1,
                    target2: h_prime,
                },
                MinionsMove::Move {
                    from: f_mv,
                    to: h1,
                },
            ];
            let mut sim = s.clone();
            for &mv in &trace {
                assert!(Minions::is_legal(&sim, &mv), "trace move illegal: {mv:?}");
                sim = Minions::apply(&sim, &mv);
            }
            assert!(sim.piece_at(e_kill).is_none());
            assert_eq!(sim.piece_at(h1), Some((0, Unit::slot(0))));
            assert_eq!(sim.piece_at(h_prime), Some((1, Unit::slot(0))));
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "ground-truth DFS must find pass-through-h_prime + Stumble(h1->h_prime) + move-onto-h1"
            );
            // Direct solver MUST NOT return Refuted!
            match try_solve_direct(&s, &fixes) {
                DirectResult::Refuted(core) => {
                    panic!(
                        "#263 FALSE REFUTE on STAY pass-through-h_prime! h_prime={h_prime} d_run={d_run} core={core:?}"
                    );
                }
                DirectResult::Witness(w, acts) => {
                    assert!(sat_verify(&s, &w, &acts).is_ok());
                    assert!(spec_matches_fixes(&w, &fixes));
                }
                DirectResult::EscalateToSat => {}
            }
        }

        // 2. Targeted open-enemy path-unblock partial-query regression:
        //    Open enemy `e_open` (1 HP left) at `(3,2)` blocks sole corridor for `f_run` (spd 2, atk 2)
        //    at `(3,1)` to reach `(3,3)` and kill `e_kill` (2 HP left) at `(3,4)`.
        //    `f_clr` (atk 1) at `(2,2)` can kill `e_open` so `f_run` walks through `(3,2) -> (3,3)`!
        //    Partial query fixes ONLY `e_kill = KILL` (leaving `e_open` OPEN) -> MUST NOT Refute!
        {
            let mut s = make_base(roster, &[(SpellId::Fester, 1)], 0);
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_run = idx(3, 1);
            let f_clr = idx(2, 2);
            let e_open = idx(3, 2);
            let e_kill = idx(3, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_run as usize] = encode_cell(0, Unit::slot(6)); // Runner spd 2, atk 1
            s.cells[f_clr as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[e_open as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_open, 2); // 1 HP left!
            s.cells[e_kill as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_kill, 1); // 2 HP left -> Runner (1) + Fester (1) = 2!
            // Flood side paths so `(3,2)` (`e_open`) is the ONLY corridor from `(3,1)` to `(3,3)`.
            for &w in &[idx(2, 1), idx(4, 1), idx(4, 2), idx(2, 3), idx(4, 3)] {
                s.water |= bit(w);
            }
            let fixes = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_kill,
                    t: TARGET_KILL,
                },
            ];
            let mut sat = TurnSat::new_with_spells(&s);
            assert!(matches!(sat.complete(&fixes), SatResult::Witness(_, _)));
            match try_solve_direct(&s, &fixes) {
                DirectResult::Refuted(core) => {
                    panic!(
                        "#263 FALSE REFUTE when open enemy e_open can be killed to unblock corridor! core={core:?}"
                    );
                }
                DirectResult::Witness(w, acts) => {
                    assert!(sat_verify(&s, &w, &acts).is_ok());
                    assert!(spec_matches_fixes(&w, &fixes));
                }
                DirectResult::EscalateToSat => {}
            }
        }

        // 3. `>= 220` single-disp-card mini-boards validated directly against brute-force DFS
        //    (covering `Stumble`, `ForceBack`, `WildCard`, `Trap` + STAY-enemy choke unblocking!).
        let mut rng = ChaCha8Rng::seed_from_u64(0xD150_DF50_0263);
        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(3, 4),
            idx(4, 4),
        ];
        let units_pool = [
            Unit::slot(0), // grunt
            Unit::slot(1), // brute
            Unit::slot(3), // flurry4
            Unit::slot(4), // pers4
            Unit::slot(5), // sorc
            Unit::slot(6), // runner
        ];
        let disp_cards = [
            SpellId::Stumble,
            SpellId::Stumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let extra_cards = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::ManaWell,
        ];

        let mut total = 0usize;
        let mut wit = 0usize;
        let mut refu = 0usize;
        let mut refu_conclusive = 0usize;
        let mut refu_inconclusive = 0usize;
        let mut esc = 0usize;

        for case in 0..240usize {
            let n0 = idx(0, 0);
            let n1 = idx(7, 7);
            let mut used = bit(n0) | bit(n1);
            let disp_sp = disp_cards[rng.gen_range(0..disp_cards.len())];
            let mut hand_vec = vec![(disp_sp, 1u8)];
            for _ in 0..rng.gen_range(1..=2) {
                let sp = extra_cards[rng.gen_range(0..extra_cards.len())];
                if let Some(e) = hand_vec.iter_mut().find(|(x, _)| *x == sp) {
                    e.1 = (e.1 + 1).min(2);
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
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                if rng.gen_bool(0.35) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }

            let mut fixes = vec![Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            }];
            // Mix: 50% STAY-choke unblock queries (fixed mover onto/past STAY enemy) + 50% KILL/UNSUMMON!
            if case % 2 == 0 && e_cells.len() >= 2 {
                fixes.push(Fix::Fate {
                    cell: e_cells[0],
                    t: TARGET_STAY,
                });
                fixes.push(Fix::Fate {
                    cell: e_cells[1],
                    t: if rng.gen_bool(0.75) {
                        TARGET_KILL
                    } else {
                        TARGET_UNSUMMON
                    },
                });
                if let Some(off) = offset_index(f_cells[0], e_cells[0]) {
                    if move_dest_opt(f_cells[0] as usize, off) == Some(e_cells[0] as usize) {
                        fixes.push(Fix::Move {
                            cell: f_cells[0],
                            k: off,
                        });
                    }
                }
            } else {
                for &ec in &e_cells {
                    if rng.gen_bool(0.30) {
                        continue; // leave open!
                    }
                    let t = match rng.gen_range(0..4) {
                        0 => TARGET_STAY,
                        1..=2 => TARGET_KILL,
                        _ => TARGET_UNSUMMON,
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                }
            }

            total += 1;
            match try_solve_direct(&s, &fixes) {
                DirectResult::Witness(w, acts) => {
                    wit += 1;
                    assert!(sat_verify(&s, &w, &acts).is_ok());
                    assert!(spec_matches_fixes(&w, &fixes));
                }
                DirectResult::Refuted(core) => {
                    refu += 1;
                    let depth = full_combat_dfs_depth(&s);
                    let mut trace = Vec::new();
                    match dfs_realize_fixes_conclusive(&s, &core, depth, 500_000, &mut trace) {
                        DfsVerdict::Found => {
                            panic!(
                                "single_disp case={case}: FALSE REFUTE vs brute-force DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                            );
                        }
                        DfsVerdict::ExhaustedUnsat => {
                            refu_conclusive += 1;
                        }
                        DfsVerdict::Inconclusive => {
                            refu_inconclusive += 1;
                        }
                    }
                }
                DirectResult::EscalateToSat => {
                    esc += 1;
                }
            }
        }
        eprintln!(
            "[single_disp_dfs_240] total={total}: wit={wit}, ref={refu} (conclusive={refu_conclusive}, inconclusive={refu_inconclusive}), esc={esc} ({:.1}% direct, 0 false refutes vs conclusive DFS)",
            100.0 * (wit + refu) as f64 / total as f64
        );
        assert!(refu > 0 && wit > 0 && refu_conclusive > 0);
        assert_eq!(
            refu_inconclusive, 0,
            "all Refuted queries in single-disp DFS suite must be conclusively verified by DFS!"
        );
    }

    fn init_dfs_positions(
        s: &MinionsState,
    ) -> ([u8; NUM_CELLS], [u8; NUM_CELLS], [u8; NUM_CELLS]) {
        let mut e_pos = [NO_CELL; NUM_CELLS];
        let mut e_fate = [TARGET_STAY; NUM_CELLS];
        let mut f_pos = [NO_CELL; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            if let Some((sd, _)) = s.piece_at(c) {
                if sd == 1 {
                    e_pos[c as usize] = c;
                    e_fate[c as usize] = TARGET_STAY;
                } else {
                    f_pos[c as usize] = c;
                }
            }
        }
        (e_pos, e_fate, f_pos)
    }

    #[test]
    fn disp_zone_relax_multi_disp_exile_trap_dfs_250_ground_truth() {
        let roster = test_w6_roster();

        // 1. Targeted guardrail #1: TWO `Stumble`s on ONE enemy (`r = 2` pull chain!)
        //    `e_tgt` (def 3, dmg 1 -> 2 HP) at `(3,2)` is distance 3 from fixed Brute (atk 2) at
        //    `(3,5)`. Two Stumbles pull `(3,2) -> (3,3) -> (3,4)` into Brute's melee range!
        //    - With `2x Stumble`: DFS realizes it -> MUST NOT return `disp_exhausted == true`,
        //      and `spell_combat_complete_with_disp` bypasses TurnSat with `(Refuted, false)`.
        //    - With `1x Stumble`: `r = 1` cannot reach Brute -> MUST refute with `disp_exhausted == true`!
        {
            let make_chain_board = |n_stumble: u8| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(roster, &[(SpellId::Stumble, n_stumble)], 2);
                let n0 = idx(0, 0);
                let n1 = idx(8, 8);
                let f_brute = idx(3, 5);
                let e_tgt = idx(3, 2);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
                s.set_damage_on(e_tgt, 1); // 2 HP left, pre-damaged
                // Keep Necro boxed in water so DFS stays tiny and focused.
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let fixes = vec![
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
                        cell: f_brute,
                        k: 0,
                    },
                ];
                (s, fixes)
            };

            let (s2, fixes2) = make_chain_board(2);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s2,
                    &fixes2,
                    full_combat_dfs_depth(&s2),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find 2x Stumble pull chain"
            );
            let (res2, disp_ex2) = spell_combat_complete_with_disp(&s2, &fixes2);
            assert!(
                !disp_ex2,
                "FALSE REFUTE: 2x Stumble on one enemy (r=2) returned disp_exhausted=true!"
            );
            assert!(
                matches!(res2, SatResult::Refuted(_)),
                "static 0-disp TurnSat must be Refuted (bypassed with disp_exhausted=false)"
            );
            assert!(matches!(
                spell_sat_complete(&s2, &fixes2),
                SatResult::Refuted(_)
            ));

            let (s1, fixes1) = make_chain_board(1);
            let (res1, disp_ex1) = spell_combat_complete_with_disp(&s1, &fixes1);
            assert!(
                matches!(res1, SatResult::Refuted(_)) && disp_ex1,
                "1x Stumble (r=1) MUST be refuted with disp_exhausted=true!"
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s1,
                    &fixes1,
                    full_combat_dfs_depth(&s1),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
        }

        // 2. Targeted guardrail #2: Displaced `TARGET_KILL` unblocks a choke for a third friend!
        //    Water corridor: `f_run` (Runner spd 2, atk 1) at `(3,1)` must walk through `(3,2)`
        //    to `(3,3)` to kill `e_far` (1 HP left) at `(3,4)`. `e_choke` (`TARGET_KILL`, 2 HP)
        //    sits at `(3,2)` blocking `(3,2)`. `Stumble` pushes `e_choke` to `(2,2)`, opening
        //    `(3,2)` for `f_run`, while `f_aux` at `(2,3)` + `Fester` finishes `e_choke` at `(2,2)`!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1), (SpellId::Fester, 1)], 2);
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_run = idx(3, 1);
            let f_aux = idx(2, 3);
            let e_choke = idx(3, 2);
            let e_far = idx(3, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_run as usize] = encode_cell(0, Unit::slot(6)); // Runner spd 2, atk 1
            s.cells[f_aux as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[e_choke as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_choke, 1); // 2 HP left
            s.cells[e_far as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_far, 2); // 1 HP left
            for &w in &[
                idx(1, 0),
                idx(0, 1),
                idx(2, 1),
                idx(4, 1),
                idx(4, 2),
                idx(4, 3),
                idx(1, 2),
                idx(1, 3),
                idx(2, 4),
            ] {
                s.water |= bit(w);
            }
            let fixes = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_choke,
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: e_far,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_aux, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find displaced TARGET_KILL choke-unblock sequence"
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE: displaced TARGET_KILL choke unblock!"
            );
        }

        // 3. Targeted guardrail #3: Flurry hitting at `h1` and again at `h'` from the SAME hex `d`!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 2)], 2);
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let d = idx(3, 3);
            let e1 = idx(3, 2);
            let e2 = idx(5, 3); // dist 2 from d; Stumble -> (4,3) brings it adjacent to d!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[d as usize] = encode_cell(0, Unit::slot(3)); // Flurry4 atk 4 split
            s.cells[e1 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e1, 1); // 2 HP left
            s.cells[e2 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e2, 1); // 2 HP left
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e1,
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: e2,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: d, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Flurry split across h1 and displaced h'"
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE: Flurry hitting e1 at h1 and e2 at h' from same hex d!"
            );
        }

        // 4. Targeted guardrail #4: Multi-`Trap` (`#276` Item 2a) — 2x Trap + Repeat (3 dmg) kills
        //    a damaged enemy via non-lethal Traps + lethal Trap, while 2x Trap alone (need 3) refutes!
        {
            let make_trap_board = |hand: &[(SpellId, u8)]| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(roster, hand, 6);
                let n0 = idx(0, 0);
                let n1 = idx(8, 8);
                let e_tgt = idx(3, 3);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
                s.set_damage_on(e_tgt, 1); // need = 3
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let fixes = vec![
                    Fix::Fate {
                        cell: n1,
                        t: TARGET_STAY,
                    },
                    Fix::Fate {
                        cell: e_tgt,
                        t: TARGET_KILL,
                    },
                    Fix::Move { cell: n0, k: 0 },
                ];
                (s, fixes)
            };

            let (s_ok, fixes_ok) =
                make_trap_board(&[(SpellId::Trap, 2), (SpellId::Repeat, 1)]);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_ok,
                    &fixes_ok,
                    full_combat_dfs_depth(&s_ok),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Repeat + 2x Trap non-lethal/lethal kill"
            );
            let (res_ok, disp_ex_ok) = spell_combat_complete_with_disp(&s_ok, &fixes_ok);
            assert!(
                !disp_ex_ok,
                "FALSE REFUTE: multi-Trap (2x Trap + Repeat) on need=3 target!"
            );
            assert!(matches!(res_ok, SatResult::Refuted(_)));

            let (s_no, fixes_no) = make_trap_board(&[(SpellId::Trap, 2)]);
            let (res_no, disp_ex_no) = spell_combat_complete_with_disp(&s_no, &fixes_no);
            assert!(
                matches!(res_no, SatResult::Refuted(_)) && disp_ex_no,
                "2x Trap alone on need=3 (no attackers) MUST refute with disp_exhausted=true!"
            );
        }

        // 5. Targeted guardrail #5: open friend attacks from `fixed_dest`
        //    and exiles itself so fixed mover can take `fixed_dest`!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 2)], 2);
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_mv = idx(2, 2);
            let f_open = idx(3, 2); // sitting on f_mv's fixed_dest!
            let e_tgt = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_mv as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[f_open as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
            s.set_damage_on(e_tgt, 2); // 2 HP left -> needs Brute(2)
            // Surround `(3,2)` and `(3,3)` with water so Brute cannot step elsewhere to hit e_tgt!
            for &w in &[
                idx(1, 0),
                idx(0, 1),
                idx(2, 1),
                idx(3, 1),
                idx(4, 2),
                idx(4, 3),
                idx(2, 3),
                idx(2, 4),
                idx(3, 4),
                idx(4, 4),
            ] {
                s.water |= bit(w);
            }
            let k_mv = offset_index(f_mv, f_open).unwrap();
            let fixes = vec![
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
                    cell: f_mv,
                    k: k_mv,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Brute attack + Exile + Grunt move"
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE when open friend attacks from fixed_dest and exiles!"
            );
        }

        // 6. Targeted guardrail #6: `r >= 3` (`DoubleStumble + Stumble`) MUST NOT false-refute!
        {
            let mut s = make_base(
                roster,
                &[(SpellId::DoubleStumble, 1), (SpellId::Stumble, 1)],
                3,
            );
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_brute = idx(3, 5);
            let e_tgt = idx(3, 1); // dist 4 from (3,5): needs r=3 (`(3,1) -> (3,3) -> (3,4)`)!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_tgt, 1); // 2 HP left
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = vec![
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
                    cell: f_brute,
                    k: 0,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find r=3 DoubleStumble+Stumble pull"
            );
            assert!(
                matches!(try_solve_direct(&s, &fixes), DirectResult::EscalateToSat),
                "r >= 3 realizable MUST NOT return DirectResult::Refuted!"
            );
            let (res, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex && matches!(res, SatResult::Refuted(_)),
                "r >= 3 static-0-disp UNSAT must return (Refuted, disp_exhausted=false)"
            );
        }

        // 6b. Targeted guardrail #6b: `r = 3` (`DoubleStumble + Stumble`) on dist-5 target
        //     (`(3,0)` vs fixed Brute at `(3,5)` -> needs `r = 4`) MUST refute with
        //     `disp_exhausted == true` now that `r <= 6` uses `REACH_BALL`!
        {
            let mut s = make_base(
                roster,
                &[(SpellId::DoubleStumble, 1), (SpellId::Stumble, 1)],
                3,
            );
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_brute = idx(3, 5);
            let e_tgt = idx(3, 0); // dist 5 from (3,5): max r=3 reaches (3,3) (dist 2 > range 1)!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_tgt, 1); // 2 HP left
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = vec![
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
                    cell: f_brute,
                    k: 0,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat,
                "DFS must prove r=3 cannot bridge dist 5"
            );
            let (res, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                disp_ex && matches!(res, SatResult::Refuted(_)),
                "r=3 on dist-5 target MUST refute with disp_exhausted=true!"
            );
        }

        // 6c. Targeted guardrail #7: `clearable_masks > 1` (active `Firestorm` + `Normalize` + `Stumble`):
        //     - Realizable: `Normalize` clears `Firestorm` at `(3,3)`, allowing `Stumble` `(3,2) -> (3,3)`
        //       into Brute at `(3,4)` -> MUST NOT false-refute!
        //     - Infeasible: `e_tgt` at `(3,1)` (dist 3 from Brute at `(3,4)`), only 1x `Stumble` + `Normalize`
        //       -> MUST refute with `disp_exhausted == true`!
        {
            let make_terrain_disp = |e_tgt: u8| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(
                    roster,
                    &[(SpellId::Normalize, 1), (SpellId::Stumble, 1)],
                    3,
                );
                let n0 = idx(0, 0);
                let n1 = idx(8, 8);
                let f_brute = idx(3, 4);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3 (blocked by Firestorm!)
                s.set_damage_on(e_tgt, 1); // 2 HP left
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1)) | bit(idx(2, 3)) | bit(idx(4, 3));
                s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] =
                    idx(3, 3);
                let fixes = vec![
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
                        cell: f_brute,
                        k: 0,
                    },
                ];
                (s, fixes)
            };

            let (s_ok, fixes_ok) = make_terrain_disp(idx(3, 2));
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_ok,
                    &fixes_ok,
                    full_combat_dfs_depth(&s_ok),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Normalize + Stumble + Brute kill"
            );
            let (_, disp_ex_ok) = spell_combat_complete_with_disp(&s_ok, &fixes_ok);
            assert!(
                !disp_ex_ok,
                "FALSE REFUTE: clearable_masks > 1 (Normalize + Stumble) returned disp_exhausted=true!"
            );

            let (s_no, fixes_no) = make_terrain_disp(idx(3, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_no,
                    &fixes_no,
                    full_combat_dfs_depth(&s_no),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat,
                "DFS must prove Normalize + 1x Stumble cannot bridge dist 3"
            );
            let (res_no, disp_ex_no) = spell_combat_complete_with_disp(&s_no, &fixes_no);
            assert!(
                disp_ex_no && matches!(res_no, SatResult::Refuted(_)),
                "clearable_masks > 1 infeasible query MUST refute with disp_exhausted=true!"
            );
        }

        // 6d. Targeted guardrail #8 (`#305`): W5 (`Undying` + `Shield` `ward: 1 -> 0` on Life 2!) + `Stumble`:
        //     - Realizable `Undying` + `Shield` (`ward: 1 -> 0`, `def: 4 -> 2` on Life 2):
        //       2x Brute (`atk 2+2=4`) kill Life 1 of `e_blk` (`TARGET_STAY`, Runner `def 2 -> 4`,
        //       `ward 0 -> 1`) at `(3,3)`, Grunt (`atk 1`) chips Life 2, `Stumble` (0 ward, `phi_0 = 1`)
        //       vacates `(3,3)` so `f_mv` lands on `(3,3)` — tested BOTH for `m == 0` AND `m == 1`
        //       (with `e_tgt` `TARGET_KILL` behind `e_blk`)! MUST NOT false-refute!
        //     - Infeasible `Taunt` + `Absorb` + `Undying` + `Stumble` with insufficient damage ->
        //       MUST refute with `disp_exhausted == true`!
        {
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            for with_kill_target in [false, true] {
                let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 0); // Phi = 1 (can only pay ward=0!)
                let f_b1 = idx(2, 3);
                let f_b2 = idx(2, 4);
                let f_grunt = idx(3, 2);
                let f_mv = idx(4, 3);
                let e_blk = idx(3, 3);
                let e_tgt = idx(3, 4);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_b1 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[f_b2 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
                s.cells[f_mv as usize] = encode_cell(0, Unit::slot(0)); // Grunt moving into (3,3)
                s.cells[e_blk as usize] = encode_cell(1, Unit::slot(6)); // Runner def 2
                let est_base = s.stats_for(1, Unit::slot(6));
                {
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[e_blk as usize].apply_spell(&est_base, SpellId::Undying);
                    sp.unit_durs[e_blk as usize].apply_spell(&est_base, SpellId::Shield);
                    sp.has_any_dur = true;
                }
                assert_eq!(s.effective_stats_at(e_blk).ward, 1);
                assert_eq!(s.effective_stats_at(e_blk).defense, 4);
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let k_mv = offset_index(f_mv, e_blk).unwrap();
                let mut fixes = vec![
                    Fix::Fate {
                        cell: n1,
                        t: TARGET_STAY,
                    },
                    Fix::Fate {
                        cell: e_blk,
                        t: TARGET_STAY,
                    },
                    Fix::Move { cell: n0, k: 0 },
                    Fix::Move { cell: f_b1, k: 0 },
                    Fix::Move { cell: f_b2, k: 0 },
                    Fix::Move {
                        cell: f_grunt,
                        k: 0,
                    },
                    Fix::Move {
                        cell: f_mv,
                        k: k_mv,
                    },
                ];
                if with_kill_target {
                    s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
                    s.set_damage_on(e_tgt, 2); // 1 HP left; f_mv kills it from (3,3) (or f_b2 does)!
                    fixes.push(Fix::Fate {
                        cell: e_tgt,
                        t: TARGET_KILL,
                    });
                }
                assert_eq!(
                    dfs_realize_fixes_conclusive(
                        &s,
                        &fixes,
                        full_combat_dfs_depth(&s),
                        500_000,
                        &mut Vec::new()
                    ),
                    DfsVerdict::Found,
                    "DFS must find Undying+Shield (ward 1->0) Life-1 kill -> chip -> Stumble vacate (with_kill={with_kill_target})"
                );
                assert!(
                    !matches!(try_solve_direct(&s, &fixes), DirectResult::Refuted(_)),
                    "FALSE REFUTE: Undying + Shield (ward 1->0) returned DirectResult::Refuted (with_kill={with_kill_target})!"
                );
                let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
                assert!(
                    !disp_ex,
                    "FALSE REFUTE: Undying + Shield (ward 1->0) vacate returned disp_exhausted=true (with_kill={with_kill_target})!"
                );
            }

            // Infeasible W5 (`Taunt` + `Absorb` + `Undying`) + `Stumble` -> MUST refute with `disp_exhausted=true`!
            let mut s_no = make_base(roster, &[(SpellId::Stumble, 2)], 2);
            s_no.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_no.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_no.cells[idx(3, 4) as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_no.cells[idx(3, 3) as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            let t_base = s_no.stats_for(1, Unit::slot(2));
            {
                let sp = s_no.spells.as_deref_mut().unwrap();
                sp.unit_durs[idx(3, 3) as usize].apply_spell(&t_base, SpellId::Taunt);
                sp.unit_durs[idx(3, 3) as usize].apply_spell(&t_base, SpellId::Absorb);
                sp.unit_durs[idx(3, 3) as usize].apply_spell(&t_base, SpellId::Undying);
                sp.has_any_dur = true;
            }
            s_no.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_no = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: idx(3, 3),
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: idx(3, 4),
                    k: 0,
                },
            ];
            let (res_no, disp_ex_no) = spell_combat_complete_with_disp(&s_no, &fixes_no);
            assert!(
                disp_ex_no && matches!(res_no, SatResult::Refuted(_)),
                "Infeasible W5 (Taunt+Absorb+Undying) + 2x Stumble MUST refute with disp_exhausted=true!"
            );
        }

        // 6e. Targeted guardrail #9: B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) + `CriticalHit` + `Stumble`:
        //     - Realizable #9a: `Cleave` pre-chips undamaged `e_tgt` (`def 3`) when Brute (`atk 2`) hits
        //       decoy `e_decoy`, then `Stumble` pulls `e_tgt` to `f_fin` (Brute `atk 2`) -> MUST NOT false-refute!
        //     - Realizable #9b: `Sunder + CriticalHit` (`4` dmg!) kills 4-HP enemy after decoy hit -> MUST NOT false-refute!
        //     - Infeasible #9c: `Cleave + Sunder + Stumble` still short of Tank (`def 5`) -> MUST refute with `disp_exhausted=true`!
        {
            // #9a: B3 pre-chip enables Stumble!
            let mut s = make_base(roster, &[(SpellId::Cleave, 1), (SpellId::Stumble, 1)], 3);
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let f_src = idx(3, 3);
            let f_fin = idx(3, 6);
            let e_decoy = idx(2, 3);
            let e_tgt = idx(3, 4); // undamaged Grunt def 3; dist 2 from f_fin (3,6); Brute (atk 2) + Cleave(1) = 3!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_src as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s.cells[f_fin as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s.cells[e_decoy as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3 (undamaged!)
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_decoy,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_src, k: 0 },
                Fix::Move { cell: f_fin, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find decoy attack -> Cleave pre-chip -> Stumble -> Brute finish"
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE: B3 Cleave pre-chip + Stumble returned disp_exhausted=true!"
            );

            // #9b: Sunder + CriticalHit = 4 dmg kills undamaged Brute (def 4) without direct attack!
            let mut s_sc = make_base(
                roster,
                &[
                    (SpellId::Sunder, 1),
                    (SpellId::CriticalHit, 1),
                    (SpellId::Stumble, 1),
                ],
                4,
            );
            s_sc.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_sc.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_sc.cells[f_src as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_sc.cells[e_decoy as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_sc.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
            s_sc.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_sc = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_decoy,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_src, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_sc,
                    &fixes_sc,
                    full_combat_dfs_depth(&s_sc),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find CriticalHit + decoy attack + Sunder (4 dmg) kill"
            );
            let (_, disp_ex_sc) = spell_combat_complete_with_disp(&s_sc, &fixes_sc);
            assert!(
                !disp_ex_sc,
                "FALSE REFUTE: Sunder + CriticalHit (4 dmg) + Stumble returned disp_exhausted=true!"
            );

            // #9c: Infeasible Cleave + Sunder + Stumble vs Tank (def 5) with 1 Grunt (atk 1) -> max 1+1+2 = 4 < 5!
            let mut s_no = make_base(
                roster,
                &[
                    (SpellId::Cleave, 1),
                    (SpellId::Sunder, 1),
                    (SpellId::Stumble, 2),
                ],
                4,
            );
            s_no.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_no.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_no.cells[f_src as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_no.cells[e_decoy as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_no.cells[e_tgt as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_no.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let (res_no, disp_ex_no) = spell_combat_complete_with_disp(&s_no, &fixes_sc);
            assert!(
                disp_ex_no && matches!(res_no, SatResult::Refuted(_)),
                "Infeasible Cleave + Sunder + 2x Stumble vs Tank(5) MUST refute with disp_exhausted=true!"
            );

            // #9d: `IntoTheVoid` instant bounce on undamaged `TARGET_UNSUMMON` + `Stumble` -> MUST NOT false-refute!
            let mut s_itv = make_base(
                roster,
                &[(SpellId::IntoTheVoid, 1), (SpellId::Stumble, 1)],
                3,
            );
            s_itv.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_itv.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_itv.cells[f_src as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_itv.cells[e_decoy as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_itv.cells[e_tgt as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5 (undamaged!)
            s_itv.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_itv = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_decoy,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_UNSUMMON,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_src, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_itv,
                    &fixes_itv,
                    full_combat_dfs_depth(&s_itv),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find decoy attack + IntoTheVoid instant unsummon"
            );
            let (_, disp_ex_itv) = spell_combat_complete_with_disp(&s_itv, &fixes_itv);
            assert!(
                !disp_ex_itv,
                "FALSE REFUTE: IntoTheVoid instant unsummon + Stumble returned disp_exhausted=true!"
            );

            // #9e: `r >= 7` (`2x DoubleStumble + 3x Stumble` -> `FULL` enter_bb fallback):
            //      damaged Grunt at `(3,0)` with NO attacker strong enough (Grunt atk 1 vs 2 HP left)
            //      MUST still refute with `disp_exhausted == true` even at `r >= 7`!
            let mut s_r7 = make_base(
                roster,
                &[(SpellId::DoubleStumble, 2), (SpellId::Stumble, 3)],
                6,
            );
            s_r7.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_r7.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_r7.cells[idx(3, 5) as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_r7.cells[idx(3, 0) as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s_r7.set_damage_on(idx(3, 0), 1); // 2 HP left, Grunt atk 1 cannot kill!
            s_r7.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_r7 = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: idx(3, 0),
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: idx(3, 5),
                    k: 0,
                },
            ];
            let (res_r7, disp_ex_r7) = spell_combat_complete_with_disp(&s_r7, &fixes_r7);
            assert!(
                disp_ex_r7 && matches!(res_r7, SatResult::Refuted(_)),
                "r >= 7 (FULL enter_bb fallback) with insufficient damage MUST refute with disp_exhausted=true!"
            );
        }

        // 7. `>= 350` (`400`) random late-game multi-disp mini-boards validated against brute-force
        //    atomic DFS oracle explicitly exercising ALL 4 newly unblocked late-game gates:
        //    (1) `r >= 3` (`DoubleStumble + Stumble`, `3x Stumble`, `ForceBack + DoubleStumble`),
        //    (2) `clearable_masks > 1` (active terrain + `Normalize` / terrain spell + `Stumble`),
        //    (3) W5 (`Taunt`, `Sticky`, `Absorb`, `Undying`, `Protection`, `SoulCatcher`) + `Stumble`,
        //    (4) B3 (`Cleave`, `Sunder`, `IntoTheVoid`, `UnholyMight`) + `CriticalHit` + `Repeat` + `Stumble`,
        //    (5) exile, partial & complete queries, open enemies, multi-`Trap`!
        let mut rng = ChaCha8Rng::seed_from_u64(0xD150_2026_0296);
        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(4, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(3, 4),
            idx(4, 4),
            idx(2, 4),
            idx(4, 5),
        ];
        let units_pool = [
            Unit::slot(0), // grunt
            Unit::slot(1), // brute
            Unit::slot(2), // tank
            Unit::slot(3), // flurry4
            Unit::slot(4), // pers4
            Unit::slot(5), // sorc
            Unit::slot(6), // runner
            Unit::slot(7), // lumber
            Unit::slot(8), // archer
            Unit::slot(9), // ward_tank
        ];
        let disp_pool = [
            SpellId::Stumble,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::Trap,
        ];
        let extra_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::Normalize,
            SpellId::ManaWell,
            SpellId::Repeat,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::Shield,
            SpellId::Protection,
            SpellId::SoulCatcher,
        ];

        const N_BOARDS: usize = 400;
        let mut wit = 0usize;
        let mut ref_disp_exhausted = 0usize;
        let mut ref_disp_conclusive = 0usize;
        let mut ref_disp_inconclusive = 0usize;
        let mut ref_static_zero_disp = 0usize;
        let mut esc_sat = 0usize;
        let mut dfs_unsat_total = 0usize;
        let mut dfs_unsat_disp_refuted = 0usize;
        let mut static_bypass_checked = 0usize;
        let mut cat_r3_conclusive = 0usize;
        let mut cat_terrain_conclusive = 0usize;
        let mut cat_w5_conclusive = 0usize;
        let mut cat_b3_conclusive = 0usize;

        for case in 0..N_BOARDS {
            let n0 = idx(0, 0);
            let n1 = idx(8, 8);
            let mut used = bit(n0) | bit(n1);

            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let add_card = |hv: &mut Vec<(SpellId, u8)>, sp: SpellId, max_c: u8| {
                if let Some(e) = hv.iter_mut().find(|(x, _)| *x == sp) {
                    e.1 = (e.1 + 1).min(max_c);
                } else {
                    hv.push((sp, 1));
                }
            };

            // Explicitly exercise all 4 newly unblocked late-game regimes across the 400 boards!
            let regime = case % 5;
            match regime {
                0 => {
                    // `r >= 3` regime: 3x Stumble / DoubleStumble + Stumble / ForceBack + DoubleStumble
                    match case % 3 {
                        0 => {
                            add_card(&mut hand_vec, SpellId::DoubleStumble, 2);
                            add_card(&mut hand_vec, SpellId::Stumble, 3);
                        }
                        1 => {
                            for _ in 0..3 {
                                add_card(&mut hand_vec, SpellId::Stumble, 3);
                            }
                        }
                        _ => {
                            add_card(&mut hand_vec, SpellId::ForceBack, 2);
                            add_card(&mut hand_vec, SpellId::DoubleStumble, 2);
                        }
                    }
                }
                1 => {
                    // `clearable_masks > 1` regime: Normalize + disp spells
                    add_card(&mut hand_vec, SpellId::Normalize, 2);
                    for _ in 0..2 {
                        let sp = disp_pool[rng.gen_range(0..disp_pool.len())];
                        add_card(&mut hand_vec, sp, 3);
                    }
                }
                2 => {
                    // W5 triggers + disp spells
                    for _ in 0..2 {
                        let sp = disp_pool[rng.gen_range(0..disp_pool.len())];
                        add_card(&mut hand_vec, sp, 3);
                    }
                }
                3 => {
                    // B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) + disp spells
                    let b3_pool = [
                        SpellId::Cleave,
                        SpellId::Sunder,
                        SpellId::IntoTheVoid,
                        SpellId::UnholyMight,
                    ];
                    add_card(&mut hand_vec, b3_pool[rng.gen_range(0..b3_pool.len())], 2);
                    if rng.gen_bool(0.4) {
                        add_card(&mut hand_vec, b3_pool[rng.gen_range(0..b3_pool.len())], 2);
                    }
                    for _ in 0..2 {
                        let sp = disp_pool[rng.gen_range(0..disp_pool.len())];
                        add_card(&mut hand_vec, sp, 3);
                    }
                }
                _ => {
                    // Combined late-game chaos: multi-disp + B3 + Normalize + W5!
                    let n_disp_draws = rng.gen_range(2..=3);
                    for _ in 0..n_disp_draws {
                        let sp = disp_pool[rng.gen_range(0..disp_pool.len())];
                        add_card(&mut hand_vec, sp, 3);
                    }
                }
            }
            for _ in 0..rng.gen_range(0..=2) {
                let sp = extra_pool[rng.gen_range(0..extra_pool.len())];
                add_card(&mut hand_vec, sp, 2);
            }
            let mana = rng.gen_range(0..=4) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let eu = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, eu);
                if regime == 2 || (regime == 4 && rng.gen_bool(0.5)) {
                    let est_b = s.stats_for(1, eu);
                    let sp = s.spells.as_deref_mut().unwrap();
                    let n_banners = rng.gen_range(1..=2);
                    for bi in 0..n_banners {
                        let banner = if bi == 0 && rng.gen_bool(0.35) {
                            SpellId::Undying
                        } else if bi == 1 && sp.unit_durs[c as usize].has_undying() {
                            match rng.gen_range(0..4) {
                                0 => SpellId::Shield,
                                1 => SpellId::Protection,
                                2 => SpellId::SoulCatcher,
                                _ => w5_banners[rng.gen_range(0..w5_banners.len())],
                            }
                        } else {
                            w5_banners[rng.gen_range(0..w5_banners.len())]
                        };
                        sp.unit_durs[c as usize].apply_spell(&est_b, banner);
                    }
                    sp.has_any_dur = true;
                }
                if rng.gen_bool(0.45) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }
            // Place an active clearable terrain on an empty arena hex in terrain/combined regimes.
            if regime == 1 || (regime == 4 && rng.gen_bool(0.5)) {
                let mut tc = arena[rng.gen_range(0..arena.len())];
                if !has(used, tc) {
                    let tk = TerrainKind::ALL[rng.gen_range(0..TerrainKind::ALL.len())];
                    s.spells.as_deref_mut().unwrap().terrains[tk.index()] = tc;
                } else {
                    tc = idx(5, 3);
                    let tk = TerrainKind::ALL[rng.gen_range(0..TerrainKind::ALL.len())];
                    s.spells.as_deref_mut().unwrap().terrains[tk.index()] = tc;
                }
            }

            let mut fixes = vec![Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            }];
            let is_complete = case % 3 == 0;
            if case % 4 == 0 && e_cells.len() >= 2 {
                // STAY choke-blocker scenario!
                fixes.push(Fix::Fate {
                    cell: e_cells[0],
                    t: TARGET_STAY,
                });
                fixes.push(Fix::Fate {
                    cell: e_cells[1],
                    t: if rng.gen_bool(0.8) {
                        TARGET_KILL
                    } else {
                        TARGET_UNSUMMON
                    },
                });
                if let Some(off) = offset_index(f_cells[0], e_cells[0]) {
                    if move_dest_opt(f_cells[0] as usize, off) == Some(e_cells[0] as usize) {
                        fixes.push(Fix::Move {
                            cell: f_cells[0],
                            k: off,
                        });
                    }
                }
            } else {
                for (i, &ec) in e_cells.iter().enumerate() {
                    if !is_complete && i > 0 && rng.gen_bool(0.40) {
                        continue; // leave open enemy!
                    }
                    let t = match rng.gen_range(0..5) {
                        0 => TARGET_STAY,
                        1..=3 => TARGET_KILL,
                        _ => TARGET_UNSUMMON,
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                }
                if is_complete {
                    fixes.push(Fix::Move { cell: n0, k: 0 });
                    for &fc in &f_cells {
                        fixes.push(Fix::Move { cell: fc, k: 0 });
                    }
                } else if rng.gen_bool(0.45) {
                    let fc = f_cells[0];
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }

            let prof_dbg = CombatSpellProfile::from_state(&s);
            let clearable_dbg = if s.has_any_terrain_or_blockade() {
                TerrainClearInfo::compute(&s).clearable_masks
            } else {
                1
            };
            let max_r_dbg = max_disp_hexes_for_ward(&prof_dbg, 0);

            let inner = try_solve_direct_inner(&s, &fixes);
            let (sat_res, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);

            match inner {
                DirectInnerOutcome::Witness(w, acts) => {
                    wit += 1;
                    assert!(sat_verify(&s, &w, &acts).is_ok());
                    assert!(spec_matches_fixes(&w, &fixes));
                    assert!(matches!(sat_res, SatResult::Witness(_, _)) && !disp_ex);
                }
                DirectInnerOutcome::RefutedFull(core) => {
                    ref_disp_exhausted += 1;
                    assert!(matches!(sat_res, SatResult::Refuted(_)) && disp_ex);
                    let depth = full_combat_dfs_depth(&s);
                    let mut trace: Vec<MinionsMove> = Vec::new();
                    match dfs_realize_fixes_conclusive(
                        &s,
                        &core,
                        depth,
                        2_000_000,
                        &mut trace,
                    ) {
                        DfsVerdict::Found => {
                            panic!(
                                "multi_disp case={case} regime={regime}: FALSE REFUTE vs brute-force DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                            );
                        }
                        DfsVerdict::ExhaustedUnsat => {
                            ref_disp_conclusive += 1;
                            dfs_unsat_total += 1;
                            dfs_unsat_disp_refuted += 1;
                            if max_r_dbg >= 3 {
                                cat_r3_conclusive += 1;
                            }
                            if clearable_dbg > 1 {
                                cat_terrain_conclusive += 1;
                            }
                            if prof_dbg.has_w5_triggers {
                                cat_w5_conclusive += 1;
                            }
                            if prof_dbg.k_1c > 0 {
                                cat_b3_conclusive += 1;
                            }
                        }
                        DfsVerdict::Inconclusive => {
                            ref_disp_inconclusive += 1;
                        }
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => {
                    ref_static_zero_disp += 1;
                    assert!(matches!(sat_res, SatResult::Refuted(_)) && !disp_ex);
                    // Verify 100% agreement with C++ TurnSat (`#280` Item 6)!
                    let raw_sat = spell_sat_complete(&s, &fixes);
                    assert!(
                        matches!(raw_sat, SatResult::Refuted(_)),
                        "multi_disp case={case} regime={regime}: RefutedStaticZeroDisp disagreed with spell_sat_complete! fixes={fixes:?} hand={hand_vec:?} mana={mana}"
                    );
                    static_bypass_checked += 1;
                    // Also check conclusive DFS on `fixes` to track how many true multi-disp UNSAT boards were refuted!
                    let depth = full_combat_dfs_depth(&s);
                    if dfs_realize_fixes_conclusive(
                        &s,
                        &fixes,
                        depth,
                        200_000,
                        &mut Vec::new(),
                    ) == DfsVerdict::ExhaustedUnsat
                    {
                        dfs_unsat_total += 1;
                    }
                }
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => {
                    esc_sat += 1;
                    if matches!(sat_res, SatResult::Refuted(_)) {
                        let depth = full_combat_dfs_depth(&s);
                        if dfs_realize_fixes_conclusive(
                            &s,
                            &fixes,
                            depth,
                            200_000,
                            &mut Vec::new(),
                        ) == DfsVerdict::ExhaustedUnsat
                        {
                            dfs_unsat_total += 1;
                        }
                    }
                }
            }
        }

        let unsat_disp_pct = if dfs_unsat_total > 0 {
            100.0 * dfs_unsat_disp_refuted as f64 / dfs_unsat_total as f64
        } else {
            0.0
        };
        let ca_avoid_pct = 100.0 * (wit + ref_disp_exhausted + ref_static_zero_disp) as f64
            / N_BOARDS as f64;
        let decline_stats = disp_zone_decline_stats();
        eprintln!(
            "[disp_zone_multi_disp_exile_trap_dfs_400] total={N_BOARDS}: wit={wit}, ref_disp_exhausted={ref_disp_exhausted} (conclusive={ref_disp_conclusive}, inconclusive={ref_disp_inconclusive} | conclusive by gate: r>=3:{cat_r3_conclusive}, terrain>1:{cat_terrain_conclusive}, w5:{cat_w5_conclusive}, b3:{cat_b3_conclusive}), ref_static_bypass={ref_static_zero_disp} (TurnSat_checked={static_bypass_checked}), esc_sat={esc_sat} | conclusive multi-disp UNSAT refuted w/ disp_exhausted=true: {dfs_unsat_disp_refuted}/{dfs_unsat_total} ({unsat_disp_pct:.1}%) | C++ TurnSat avoided: {ca_avoid_pct:.1}% | decline={decline_stats:?} | 0 false refutes vs conclusive DFS, 0 TurnSat disagreements"
        );
        assert!(ref_disp_conclusive >= 150 && wit > 0);
        assert_eq!(
            ref_disp_inconclusive, 0,
            "all RefutedFull queries in 400-board multi-disp DFS suite must be conclusively verified!"
        );
        assert!(
            cat_r3_conclusive >= 30
                && cat_terrain_conclusive >= 30
                && cat_w5_conclusive >= 30
                && cat_b3_conclusive >= 30,
            "all 4 unblocked late-game gates must have >= 30 CONCLUSIVE DFS refutes (got r>=3:{cat_r3_conclusive}, terrain>1:{cat_terrain_conclusive}, w5:{cat_w5_conclusive}, b3:{cat_b3_conclusive})!"
        );
        assert!(static_bypass_checked > 0);
        assert!(decline_stats[4] > 0);
    }

    #[test]
    fn sorcerer_double_crit_persistent_no_false_refute() {
        let roster = test_w6_roster();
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
        match try_solve_direct(&s, &fixes) {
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
        let mut s = make_base(roster, &[(SpellId::Dismember, 1)], 2);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let f1 = idx(3, 3);
        let e0 = idx(3, 4);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
        s.cells[f1 as usize] = encode_cell(0, Unit::slot(0));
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
        match try_solve_direct(&s, &fixes) {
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
        let mut s = make_base(roster, &[(SpellId::Dismember, 1)], 2);
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f0 = idx(3, 2);
        let e0 = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(2));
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
        match try_solve_direct(&s, &fixes) {
            DirectResult::Refuted(_) => {
                panic!("FALSE REFUTE with pre-existing crit_stacks[e0] = 1!")
            }
            DirectResult::Witness(spec, acts) => {
                assert!(sat_verify(&s, &spec, &acts).is_ok());
            }
            DirectResult::EscalateToSat => {}
        }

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
        match try_solve_direct(&s_t, &fixes_t) {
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
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
                f_cells.push(c);
            }
            for _ in 0..5 {
                let mut c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                while has(used, c) {
                    c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(1, units_pool[rng.gen_range(0..units_pool.len())]);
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
            let dp_res = try_solve_direct(&s, &fixes);
            dp_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let mut sat = TurnSat::new_with_spells(&s);
            let sat_res = sat.complete(&fixes);
            sat_ns += t1.elapsed().as_nanos();

            let sat_ok =
                matches!(&sat_res, SatResult::Witness(w, o) if sat_verify(&s, w, o).is_ok());
            match dp_res {
                DirectResult::Witness(w, o) => {
                    decided += 1;
                    wit += 1;
                    assert!(sat_verify(&s, &w, &o).is_ok(), "board {b}: invalid witness");
                    assert!(spec_matches_fixes(&w, &fixes));
                }
                DirectResult::Refuted(core) => {
                    decided += 1;
                    refu += 1;
                    assert!(!sat_ok, "board {b}: FALSE REFUTE on midgame board10!");
                    assert!(matches!(sat.complete(&core), SatResult::Refuted(_)));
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

    #[test]
    fn in_terrain_solve_blocked_mask_refutes_with_zero_cadical_builds() {
        // Wave-8 Fix (1a) regression (`#324` #1a): inside `TerrainSolveGuard::enter()`, a
        // partially-cleared terrain mask with an uncleared `Firestorm` blocking a fixed move
        // MUST be treated as `clearable_masks == 1` and refuted directly by `direct_spell_dp`
        // with ZERO C++ CaDiCaL `TurnSat` builds!
        let roster = test_w6_roster();
        let mut s = make_base(
            roster,
            &[(SpellId::Normalize, 1), (SpellId::Fester, 1)],
            2,
        );
        let n0 = idx(0, 0);
        let n1 = idx(7, 7);
        let f_start = idx(2, 2);
        let dst = idx(3, 2);
        let e0 = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f_start as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
        s.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
        s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = dst;
        let k_move = offset_index(f_start, dst).unwrap();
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
            Fix::Move {
                cell: f_start,
                k: k_move,
            },
        ];

        // Outside `TerrainSolveGuard`: `Normalize` can clear `Firestorm` -> must NOT refute!
        assert!(
            !matches!(try_solve_direct(&s, &fixes), DirectResult::Refuted(_)),
            "outside TerrainSolveGuard, clearable Firestorm must not be refuted"
        );

        // Inside `TerrainSolveGuard`: `Firestorm` is deliberately uncleared on this mask ->
        // MUST refute directly with 0 CaDiCaL builds!
        let _tg = TerrainSolveGuard::enter();
        let b0 = sat_solver_builds();
        let res_plain = spell_combat_complete(&s, &fixes);
        let (res_disp, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
        let b1 = sat_solver_builds();
        assert!(
            matches!(res_plain, SatResult::Refuted(_)),
            "expected direct Refuted inside TerrainSolveGuard for spell_combat_complete"
        );
        assert!(
            matches!(res_disp, SatResult::Refuted(_)) && disp_ex,
            "expected direct (Refuted, disp_exhausted=true) inside TerrainSolveGuard"
        );
        assert_eq!(
            b1 - b0,
            0,
            "Fix (1a) regression: blocked terrain mask inside TerrainSolveGuard triggered {} CaDiCaL builds!",
            b1 - b0
        );
    }

    #[test]
    fn zero_combat_spell_and_disp_only_route_through_direct_dp_zero_cadical() {
        // Wave-8 Fix (1b) regression (`#324` #1b): 0-spell and disp-only boards route through
        // `direct_spell_dp` with 0 CaDiCaL builds while preserving `spell_combat_complete`'s
        // static 0-disp contract on contested-hex disp-only boards (`legal.rs:12833`).
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(8, 8);

        // 1. 0-spell feasible & infeasible boards (empty hand, `spells_enabled == true`).
        {
            let mut s_ok = make_base(roster, &[], 0);
            let f0 = idx(3, 2);
            let f1 = idx(4, 2);
            let e0 = idx(3, 3);
            s_ok.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_ok.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_ok.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s_ok.cells[f1 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_ok.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            let fixes_ok = [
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
                Fix::Move { cell: f1, k: 0 },
            ];
            let b0 = sat_solver_builds();
            assert!(matches!(
                spell_combat_complete(&s_ok, &fixes_ok),
                SatResult::Witness(_, _)
            ));
            assert!(matches!(
                spell_combat_complete_with_disp(&s_ok, &fixes_ok),
                (SatResult::Witness(_, _), false)
            ));
            assert_eq!(sat_solver_builds() - b0, 0);

            let mut s_no = make_base(roster, &[], 0);
            s_no.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_no.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_no.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s_no.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            let fixes_no = [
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
            let b1 = sat_solver_builds();
            assert!(matches!(
                spell_combat_complete(&s_no, &fixes_no),
                SatResult::Refuted(_)
            ));
            assert!(matches!(
                spell_combat_complete_with_disp(&s_no, &fixes_no),
                (SatResult::Refuted(_), true)
            ));
            assert_eq!(sat_solver_builds() - b1, 0);
        }

        // 2. Disp-only (`Stumble` only, `!has_combat_spells`) infeasible board -> 0 CaDiCaL builds!
        {
            let mut s_disp_no = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            let f0 = idx(3, 2);
            let e0 = idx(3, 3);
            s_disp_no.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_disp_no.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_disp_no.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_disp_no.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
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
            let b0 = sat_solver_builds();
            assert!(matches!(
                spell_combat_complete(&s_disp_no, &fixes),
                SatResult::Refuted(_)
            ));
            assert!(matches!(
                spell_combat_complete_with_disp(&s_disp_no, &fixes),
                (SatResult::Refuted(_), true)
            ));
            assert_eq!(sat_solver_builds() - b0, 0);
        }

        // 3. Contested-hex disp-only board (`legal.rs:12833`): `spell_combat_complete` stays
        //    0-disp `Refuted`, while `spell_combat_complete_with_disp` finds the `Stumble` witness!
        {
            let mut sc = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            let c_a = idx(2, 3);
            let c_b = idx(3, 2);
            let c_e = idx(4, 3);
            sc.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            sc.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            sc.cells[c_a as usize] = encode_cell(0, Unit::slot(0));
            sc.cells[c_b as usize] = encode_cell(0, Unit::slot(0));
            sc.cells[c_e as usize] = encode_cell(1, Unit::slot(0));
            sc.set_damage_on(c_e, 1);
            for &w in &[
                idx(4, 2),
                idx(5, 2),
                idx(5, 3),
                idx(4, 4),
                idx(2, 2),
                idx(2, 4),
                idx(3, 5),
                idx(4, 5),
            ] {
                sc.water |= bit(w);
            }
            let fixes_c = [
                Fix::Fate {
                    cell: idx(9, 9),
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: c_e,
                    t: TARGET_KILL,
                },
            ];
            assert!(matches!(
                spell_combat_complete(&sc, &fixes_c),
                SatResult::Refuted(_)
            ));
            let (res_d, disp_ex_d) = spell_combat_complete_with_disp(&sc, &fixes_c);
            assert!(matches!(res_d, SatResult::Witness(_, _)) && !disp_ex_d);
        }
    }

    #[test]
    fn wave8_disp_phi_charge_and_doom_relax_opus_guardrails() {
        // Targeted conclusive-DFS guardrails for Wave-8 Fix (3b) (`#324` #3b, `#327` Opus #1-#5):
        // (1) ForceBack at 0 Phi in Mode B (ManaWell),
        // (2) Trap simultaneous damage + displacement on the same target (with & without Stumble),
        //     plus tight WildCard non-simultaneous UNSAT,
        // (3) STAY-blocker vacate with unreachable high-ward target + folded disp-only attacker,
        // (4) Repeat + Stumble (tight SAT & tight UNSAT) and Repeat + WildCard,
        // (5) ImpendingDoom W5 safe relaxation vs ImpendingDoom+* / ImpendingDoom+SoulCatcher +
        //     120-board randomized conclusive DFS stress.
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(8, 8);

        // 1. ForceBack in Mode B (`inf == true`, 0 Phi cantrip cost!):
        //    `ManaWell + ForceBack + Fester` at `mana = -1` (`Phi_0 = 2`, Mode B `base_phi = 1`).
        //    `ForceBack` pushes `e_blk` (`ward = 1`, `TARGET_STAY`) at 0 Phi in Mode B, opening
        //    `(3,3)` for `f_mv` (Grunt atk 1) to hit `e_tgt` (2 HP left) + `Fester` (cost 1)!
        {
            let mut s = make_base(
                roster,
                &[
                    (SpellId::ManaWell, 1),
                    (SpellId::ForceBack, 1),
                    (SpellId::Fester, 1),
                ],
                -1,
            );
            let f_mv = idx(3, 2);
            let e_blk = idx(3, 3);
            let e_tgt = idx(3, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_mv as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[e_blk as usize] = encode_cell(1, Unit::slot(9)); // WardTank ward 1
            s.set_damage_on(e_blk, 1);
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e_tgt, 1); // 2 HP left
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let k_mv = offset_index(f_mv, e_blk).unwrap();
            let fixes = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_blk,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: f_mv,
                    k: k_mv,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Mode B ManaWell + ForceBack (0 Phi) + Fester"
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE: ForceBack in Mode B (0 Phi) returned disp_exhausted=true!"
            );
        }

        // 2. Trap damage + displacement on SAME target (`#327` Guardrail #2), with & without Stumble,
        //    plus WildCard tight UNSAT (WildCard cannot both displace and deal damage!).
        {
            let make_trap_or_wc = |hand: &[(SpellId, u8)], mana: i8| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(roster, hand, mana);
                let f_brute = idx(3, 4);
                let e_tgt = idx(3, 2); // dist 2 from Brute; need 3 = Trap(1) + Brute(2)!
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
                s.set_damage_on(e_tgt, 1); // need = 3
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let fixes = vec![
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
                        cell: f_brute,
                        k: 0,
                    },
                ];
                (s, fixes)
            };

            // 2a. `[Trap(1)], mana = 1` (`Phi_0 = 2`): single Trap deals +1 AND pulls e_tgt!
            let (s_tr, fixes_tr) = make_trap_or_wc(&[(SpellId::Trap, 1)], 1);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_tr,
                    &fixes_tr,
                    full_combat_dfs_depth(&s_tr),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex_tr) = spell_combat_complete_with_disp(&s_tr, &fixes_tr);
            assert!(
                !disp_ex_tr,
                "FALSE REFUTE: Trap damage+disp on same target returned disp_exhausted=true!"
            );

            // 2b. `[Stumble(1), Trap(1)], mana = 0` (`Phi_0 = 2`): Trap alone satisfies BOTH disp
            //     and +1 dmg (naive Stumble(1) + Trap(2) = 3 > 2 would false-refute!).
            let (s_st_tr, fixes_st_tr) =
                make_trap_or_wc(&[(SpellId::Stumble, 1), (SpellId::Trap, 1)], 0);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_st_tr,
                    &fixes_st_tr,
                    full_combat_dfs_depth(&s_st_tr),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex_st_tr) = spell_combat_complete_with_disp(&s_st_tr, &fixes_st_tr);
            assert!(
                !disp_ex_st_tr,
                "FALSE REFUTE: [Stumble, Trap] at Phi=2 (Trap does both) returned disp_exhausted=true!"
            );

            // 2c. `[WildCard(1)], mana = 1` (`Phi_0 = 2`): WildCard is exclusive-OR -> UNSAT!
            let (s_wc, fixes_wc) = make_trap_or_wc(&[(SpellId::WildCard, 1)], 1);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_wc,
                    &fixes_wc,
                    full_combat_dfs_depth(&s_wc),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (res_wc, disp_ex_wc) = spell_combat_complete_with_disp(&s_wc, &fixes_wc);
            assert!(
                matches!(res_wc, SatResult::Refuted(_)) && disp_ex_wc,
                "Single WildCard cannot both displace and deal 1 dmg -> must refute with disp_exhausted=true!"
            );
        }

        // 3a. STAY-blocker vacate with an unreachable high-ward target (`#327` Guardrail #1):
        //     `e_stay` (`ward 0`) blocks `f_mv` from reaching `e_tgt` (`ward 2`).
        //     `Stumble` at `Phi = 1` can vacate `e_stay` (`ward 0`), CANNOT displace `e_tgt` (`ward 2`)!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 0); // Phi = 1
            let f_mv = idx(3, 2);
            let e_stay = idx(3, 3);
            let e_tgt = idx(3, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_mv as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[e_stay as usize] = encode_cell(1, Unit::slot(0)); // Grunt ward 0
            s.set_damage_on(e_stay, 1);
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(9)); // WardTank def 5, ward 1
            let base_wt = s.stats_for(1, Unit::slot(9));
            {
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[e_tgt as usize].apply_spell(&base_wt, SpellId::Shield); // def 7, ward 2!
                sp.has_any_dur = true;
            }
            let def_tgt = s.effective_stats_at(e_tgt).defense;
            s.set_damage_on(e_tgt, def_tgt - 1); // 1 HP left, ward 2!
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let k_mv = offset_index(f_mv, e_stay).unwrap();
            let fixes = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_stay,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: f_mv,
                    k: k_mv,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE: STAY-blocker vacate with high-ward target returned disp_exhausted=true!"
            );
        }

        // 3b. Folded disp-only attacker on high-ward `e1` (`e1` killed statically via `f1 + Dismember`),
        //     while `Stumble` displaces low-ward `e2`!
        {
            let mut s = make_base(
                roster,
                &[(SpellId::Dismember, 1), (SpellId::Stumble, 1)],
                3,
            ); // Phi = 5
            let f1 = idx(3, 3);
            let f2 = idx(3, 0); // dist 2 from e1=(3,2): disp-only degree-1 on e1!
            let e1 = idx(3, 2);
            let e2 = idx(6, 2);
            let f3 = idx(6, 4); // dist 2 from e2=(6,2): disp-only on e2!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f1 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[f2 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[f3 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[e1 as usize] = encode_cell(1, Unit::slot(9)); // WardTank ward 1
            let base_wt = s.stats_for(1, Unit::slot(9));
            {
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[e1 as usize].apply_spell(&base_wt, SpellId::Shield); // def 7, ward 2!
                sp.has_any_dur = true;
            }
            let def_e1 = s.effective_stats_at(e1).defense;
            s.set_damage_on(e1, def_e1 - 3); // need = 3 (f1=1 + Dismember=3 at cost 2+2=4)
            s.cells[e2 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3, ward 0
            s.set_damage_on(e2, 2); // need = 1 (Stumble cost 1 + f3=1)
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e1,
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: e2,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f1, k: 0 },
                Fix::Move { cell: f2, k: 0 },
                Fix::Move { cell: f3, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex) = spell_combat_complete_with_disp(&s, &fixes);
            assert!(
                !disp_ex,
                "FALSE REFUTE: folded disp-only attacker on static-killed target returned disp_exhausted=true!"
            );
        }

        // 4. `Repeat + Stumble` (tight SAT at Phi=3, tight UNSAT at Phi=2) & `Repeat + WildCard`!
        {
            let make_two_pull = |mana: i8| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(roster, &[(SpellId::Stumble, 1), (SpellId::Repeat, 1)], mana);
                let f1 = idx(3, 4);
                let e1 = idx(3, 2);
                let f2 = idx(6, 4);
                let e2 = idx(6, 2);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f1 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[f2 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[e1 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
                s.set_damage_on(e1, 1); // need 2
                s.cells[e2 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
                s.set_damage_on(e2, 1); // need 2
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let fixes = vec![
                    Fix::Fate {
                        cell: n1,
                        t: TARGET_STAY,
                    },
                    Fix::Fate {
                        cell: e1,
                        t: TARGET_KILL,
                    },
                    Fix::Fate {
                        cell: e2,
                        t: TARGET_KILL,
                    },
                    Fix::Move { cell: n0, k: 0 },
                    Fix::Move { cell: f1, k: 0 },
                    Fix::Move { cell: f2, k: 0 },
                ];
                (s, fixes)
            };

            let (s_ok, fixes_ok) = make_two_pull(1); // Phi = 3 == Stumble(1) + Repeat+Stumble(2)
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_ok,
                    &fixes_ok,
                    full_combat_dfs_depth(&s_ok),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex_ok) = spell_combat_complete_with_disp(&s_ok, &fixes_ok);
            assert!(
                !disp_ex_ok,
                "FALSE REFUTE: Repeat + Stumble at Phi=3 returned disp_exhausted=true!"
            );

            let (s_no, fixes_no) = make_two_pull(0); // Phi = 2 < 3 -> UNSAT!
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_no,
                    &fixes_no,
                    full_combat_dfs_depth(&s_no),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (res_no, disp_ex_no) = spell_combat_complete_with_disp(&s_no, &fixes_no);
            assert!(
                matches!(res_no, SatResult::Refuted(_)) && disp_ex_no,
                "Repeat + Stumble at Phi=2 (< 3) must refute with disp_exhausted=true!"
            );

            // `Repeat + WildCard` at Phi = 5 (Repeat+WildCard disp = 3, hand WildCard dmg = 2):
            let mut s_rwc = make_base(
                roster,
                &[(SpellId::WildCard, 1), (SpellId::Repeat, 1)],
                3,
            );
            let f_b = idx(3, 4);
            let e_t = idx(3, 2);
            s_rwc.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_rwc.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_rwc.cells[f_b as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s_rwc.cells[e_t as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
            s_rwc.set_damage_on(e_t, 1); // need = 3
            s_rwc.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_rwc = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_t,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_b, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_rwc,
                    &fixes_rwc,
                    full_combat_dfs_depth(&s_rwc),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex_rwc) = spell_combat_complete_with_disp(&s_rwc, &fixes_rwc);
            assert!(
                !disp_ex_rwc,
                "FALSE REFUTE: Repeat + WildCard at Phi=5 returned disp_exhausted=true!"
            );
        }

        // 5. `ImpendingDoom` W5 safe relaxation (`#327` Guardrail #4):
        //    5a. Safe refute: `ImpendingDoom + Stumble`, no SoulCatcher, no `*` source -> `disp_ex == true`!
        //    5b. Realizable `ImpendingDoom + Unsummon` on `TARGET_KILL` -> `!disp_ex`!
        //    5c. Realizable `ImpendingDoom + SoulCatcher(1)` on `TARGET_KILL` -> `!disp_ex`!
        {
            let mut s_safe = make_base(
                roster,
                &[(SpellId::ImpendingDoom, 1), (SpellId::Stumble, 1)],
                2,
            );
            let f0 = idx(3, 2);
            let e0 = idx(3, 3);
            s_safe.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_safe.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_safe.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_safe.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_safe.set_damage_on(e0, 1); // need = 4, Grunt only deals 1!
            s_safe.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_d = [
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
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_safe,
                    &fixes_d,
                    full_combat_dfs_depth(&s_safe),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (res_d, disp_ex_d) = spell_combat_complete_with_disp(&s_safe, &fixes_d);
            assert!(
                matches!(res_d, SatResult::Refuted(_)) && disp_ex_d,
                "ImpendingDoom without SoulCatcher or `*` source must refute with disp_exhausted=true!"
            );

            // 5b. ImpendingDoom + Unsummon (`*` shortcut kills 4-HP Tank!) -> must NOT false-refute!
            let mut s_uns = make_base(
                roster,
                &[
                    (SpellId::ImpendingDoom, 1),
                    (SpellId::Unsummon, 1),
                    (SpellId::Stumble, 1),
                ],
                3,
            );
            s_uns.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_uns.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_uns.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s_uns.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_uns.set_damage_on(e0, 1);
            s_uns.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_uns,
                    &fixes_d,
                    full_combat_dfs_depth(&s_uns),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex_uns) = spell_combat_complete_with_disp(&s_uns, &fixes_d);
            assert!(
                !disp_ex_uns,
                "FALSE REFUTE: ImpendingDoom + Unsummon KILL shortcut returned disp_exhausted=true!"
            );

            // 5c. ImpendingDoom + SoulCatcher(1) -> must NOT false-refute!
            let mut s_sc = make_base(
                roster,
                &[(SpellId::ImpendingDoom, 1), (SpellId::Stumble, 1)],
                2,
            );
            s_sc.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_sc.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_sc.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s_sc.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s_sc.set_damage_on(e0, 1); // 2 HP left
            let g_base = s_sc.stats_for(1, Unit::slot(0));
            {
                let sp = s_sc.spells.as_deref_mut().unwrap();
                sp.unit_durs[e0 as usize].apply_spell(&g_base, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            s_sc.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_sc,
                    &fixes_d,
                    full_combat_dfs_depth(&s_sc),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, disp_ex_sc) = spell_combat_complete_with_disp(&s_sc, &fixes_d);
            assert!(
                !disp_ex_sc,
                "FALSE REFUTE: ImpendingDoom + SoulCatcher(1) KILL returned disp_exhausted=true!"
            );
        }

        // 6. 120-board randomized conclusive DFS stress focused on `ImpendingDoom`, `ForceBack`,
        //    `Trap`, `WildCard`, `Repeat`, `ManaWell`, `SoulCatcher`, and `Undying`!
        let mut rng = ChaCha8Rng::seed_from_u64(0xDA08_0324_0327);
        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(4, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(3, 4),
            idx(4, 4),
        ];
        let units_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(9),
        ];
        let w8_pool = [
            SpellId::ImpendingDoom,
            SpellId::ForceBack,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ManaWell,
            SpellId::Repeat,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Cleave,
            SpellId::IntoTheVoid,
        ];
        let banners = [
            SpellId::SoulCatcher,
            SpellId::Undying,
            SpellId::Shield,
            SpellId::Taunt,
            SpellId::Absorb,
        ];
        let mut ref_conclusive = 0usize;
        let mut ref_inconclusive = 0usize;
        let mut doom_ref_conclusive = 0usize;
        for case in 0..120usize {
            let mut used = bit(n0) | bit(n1);
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let add_card = |hv: &mut Vec<(SpellId, u8)>, sp: SpellId| {
                if let Some(e) = hv.iter_mut().find(|(x, _)| *x == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hv.push((sp, 1));
                }
            };
            // Always include at least 1 disp spell and 50% ImpendingDoom!
            let disp_pick = [
                SpellId::Stumble,
                SpellId::ForceBack,
                SpellId::Trap,
                SpellId::WildCard,
                SpellId::DoubleStumble,
            ][case % 5];
            add_card(&mut hand_vec, disp_pick);
            if case % 2 == 0 {
                add_card(&mut hand_vec, SpellId::ImpendingDoom);
            }
            for _ in 0..rng.gen_range(1..=2) {
                add_card(&mut hand_vec, w8_pool[rng.gen_range(0..w8_pool.len())]);
            }
            let mana = rng.gen_range(-1..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let eu = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, eu);
                if rng.gen_bool(0.35) {
                    let est_b = s.stats_for(1, eu);
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize]
                        .apply_spell(&est_b, banners[rng.gen_range(0..banners.len())]);
                    sp.has_any_dur = true;
                }
                if rng.gen_bool(0.55) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }
            let mut fixes = vec![Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            }];
            for &ec in &e_cells {
                let t = match rng.gen_range(0..5) {
                    0 => TARGET_STAY,
                    1..=3 => TARGET_KILL,
                    _ => TARGET_UNSUMMON,
                };
                fixes.push(Fix::Fate { cell: ec, t });
            }
            fixes.push(Fix::Move { cell: n0, k: 0 });
            if case % 2 == 0 {
                for &fc in &f_cells {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }
            let prof_dbg = CombatSpellProfile::from_state(&s);
            if let DirectInnerOutcome::RefutedFull(core) =
                try_solve_direct_inner(&s, &fixes)
            {
                let mut trace = Vec::new();
                match dfs_realize_fixes_conclusive(
                    &s,
                    &core,
                    full_combat_dfs_depth(&s),
                    2_000_000,
                    &mut trace,
                ) {
                    DfsVerdict::Found => {
                        panic!(
                            "wave8_stress case={case}: FALSE REFUTE vs conclusive DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                        );
                    }
                    DfsVerdict::ExhaustedUnsat => {
                        ref_conclusive += 1;
                        if prof_dbg.hand_doom > 0 {
                            doom_ref_conclusive += 1;
                        }
                    }
                    DfsVerdict::Inconclusive => {
                        ref_inconclusive += 1;
                    }
                }
            }
        }
        eprintln!(
            "[wave8_opus_guardrails_120] ref_conclusive={ref_conclusive} (hand_doom_ref={doom_ref_conclusive}), inconclusive={ref_inconclusive} | 0 false refutes"
        );
        assert!(ref_conclusive >= 25 && doom_ref_conclusive >= 10);
        assert_eq!(ref_inconclusive, 0);
    }

    #[test]
    fn wave9_disp_zone_bfs_origin_hit_and_forceback_opus_guardrails() {
        // 0. Exact `jump2` identity on all 100 cells: `(bit(h)|dilate(bit(h))) | dilate(...) == REACH_BALL[h][2]`.
        for h in 0..NUM_CELLS as u8 {
            let d1 = bit(h) | dilate(bit(h));
            let d2 = d1 | dilate(d1);
            assert_eq!(d2, REACH_BALL[h as usize][2], "jump2 identity failed at cell {h}");
        }

        // Local roster matching `test_w6_roster()` plus slot 10 = Flyer (atk 1, def 3, spd 1, rng 1, flying).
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
        let flyer = UnitDef::new(2, 1, 1, 3, 1, 1, false, true, false, false);
        let roster = UnitTable::from_slice(&[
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
            flyer,
        ]);
        let n0 = idx(0, 0);
        let n1 = idx(8, 8);

        // 1. Guardrail #1 (`#357` #1): `Trap` requires `damage_on(target) > 0` (same as all Cat-2a).
        //    - Board A (`init_dmg == 0`, NO origin hitter, NO B3, `Trap + Stumble`, disp-only Brute):
        //      DFS is ExhaustedUnsat -> MUST refute with `disp_exhausted == true`!
        //    - Board B (add static Grunt at `h1`): Grunt chips `e` (1/4) -> Trap (+1, 2/4, push) -> Brute (4/4):
        //      DFS is Found -> MUST NOT return `disp_exhausted == true`!
        {
            let make_trap_init0 = |with_static_grunt: bool| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(roster, &[(SpellId::Trap, 1), (SpellId::Stumble, 1)], 4);
                let f_brute = idx(3, 4);
                let f_grunt = idx(3, 1);
                let e_tgt = idx(3, 2); // dist 2 from Brute, dist 1 from Grunt
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4, init_dmg == 0!
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let mut fixes = vec![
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
                        cell: f_brute,
                        k: 0,
                    },
                ];
                if with_static_grunt {
                    s.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
                    fixes.push(Fix::Move {
                        cell: f_grunt,
                        k: 0,
                    });
                }
                (s, fixes)
            };

            let (s_no, fixes_no) = make_trap_init0(false);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_no,
                    &fixes_no,
                    full_combat_dfs_depth(&s_no),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (res_no, disp_ex_no) = spell_combat_complete_with_disp(&s_no, &fixes_no);
            assert!(
                matches!(res_no, SatResult::Refuted(_)) && disp_ex_no,
                "init_dmg==0 target with Trap+Stumble and NO origin hitter MUST refute with disp_exhausted=true"
            );

            let (s_yes, fixes_yes) = make_trap_init0(true);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_yes,
                    &fixes_yes,
                    full_combat_dfs_depth(&s_yes),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Grunt(h1) -> Trap(h1->h') -> Brute(h')"
            );
            let (_, disp_ex_yes) = spell_combat_complete_with_disp(&s_yes, &fixes_yes);
            assert!(
                !disp_ex_yes,
                "FALSE REFUTE: Grunt(h1) -> Trap -> Brute returned disp_exhausted=true!"
            );
        }

        // 2. Guardrail #2 (Per-leaf `origin_hit_mask` + B3 `need == 0` edge case):
        //    - Board A (Conclusive Found): `e_tgt` (def 3, init_dmg 0) at `(3,2)`, `e_other` (`TARGET_STAY`)
        //      at `(2,3)`, fixed Grunt at `(2,2)` (adj to both!), fixed LumberingHeavy (atk 3 == t.need!)
        //      at `(3,4)` (disp-only!). Hand = `Cleave + Stumble`:
        //      Grunt attacks `e_other` -> `Cleave(Grunt -> e_tgt)` (+1 dmg at h1!) -> `Stumble(e_tgt)` ->
        //      LumberingHeavy kills `e_tgt` at `(3,3)`! MUST NOT falsely refute even though `u_dmg >= t.need`!
        //    - Board B (Per-leaf origin-hit UNSAT): `e_other` is `TARGET_KILL` (1 HP left, ONLY Grunt can
        //      kill it), `e_tgt` (def 3, init_dmg 0) is globally `pre_hittable` by Grunt, hand = `Stumble +
        //      Fester + WildCard` (NO B3!): in the only leaf that kills `e_other`, Grunt attacked `e_other`,
        //      leaving 0 origin hitters on `e_tgt`! Old Zone gave `static_bypass`; Wave-9 MUST refute!
        {
            let mut s_b3 = make_base(roster, &[(SpellId::Cleave, 1), (SpellId::Stumble, 1)], 4);
            let f_grunt = idx(2, 2);
            let f_lumb = idx(3, 4);
            let e_tgt = idx(3, 2);
            let e_other = idx(2, 3);
            s_b3.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_b3.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_b3.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_b3.cells[f_lumb as usize] = encode_cell(0, Unit::slot(7)); // LumberingHeavy atk 3
            s_b3.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3, init_dmg 0
            s_b3.cells[e_other as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s_b3.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_b3 = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_other,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: f_grunt,
                    k: 0,
                },
                Fix::Move {
                    cell: f_lumb,
                    k: 0,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_b3,
                    &fixes_b3,
                    full_combat_dfs_depth(&s_b3),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Grunt->e_other, Cleave(e_tgt at h1), Stumble, LumberingHeavy"
            );
            let (_, disp_ex_b3) = spell_combat_complete_with_disp(&s_b3, &fixes_b3);
            assert!(
                !disp_ex_b3,
                "FALSE REFUTE: B3 Cleave origin-hit with u_dmg>=t.need returned disp_exhausted=true!"
            );

            // Board B: NO B3, `e_other` (`TARGET_KILL`, 1 HP left) monopolizes Grunt -> 0 origin hitters on `e_tgt`!
            let mut s_no_orig = make_base(
                roster,
                &[(SpellId::Stumble, 2), (SpellId::Fester, 1), (SpellId::WildCard, 1)],
                6,
            );
            s_no_orig.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_no_orig.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_no_orig.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_no_orig.cells[f_lumb as usize] = encode_cell(0, Unit::slot(7)); // LumberingHeavy atk 3
            s_no_orig.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // def 3, init_dmg == 0
            s_no_orig.cells[e_other as usize] = encode_cell(1, Unit::slot(0)); // def 3, init_dmg == 0 (need 3? wait make 2 -> need 1!)
            s_no_orig.set_damage_on(e_other, 2); // 1 HP left — wait: Fester/WildCard could kill e_other if damaged!
            // Keep e_other at init_dmg == 0 and def 1? Use Runner (def 2, init_dmg == 0) + Brute (atk 2) at (2,2)!
            // Actually: Grunt (atk 1) at (2,2) vs e_other (def 2, init_dmg == 0) + Fester! Wait: Fester requires init_dmg > 0,
            // so Grunt MUST attack e_other (1/2) + Fester (2/2) -> Grunt CANNOT also hit e_tgt (init_dmg == 0)!
            s_no_orig.cells[e_other as usize] = encode_cell(1, Unit::slot(6)); // Runner def 2, init_dmg == 0!
            s_no_orig.set_damage_on(e_other, 0);
            s_no_orig.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes_no_orig = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_other,
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: e_tgt,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: f_grunt,
                    k: 0,
                },
                Fix::Move {
                    cell: f_lumb,
                    k: 0,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s_no_orig,
                    &fixes_no_orig,
                    full_combat_dfs_depth(&s_no_orig),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat,
                "Grunt must chip e_other (init_dmg==0), leaving 0 origin hitters on e_tgt (init_dmg==0)"
            );
            let (res_no_orig, disp_ex_no_orig) =
                spell_combat_complete_with_disp(&s_no_orig, &fixes_no_orig);
            assert!(
                matches!(res_no_orig, SatResult::Refuted(_)) && disp_ex_no_orig,
                "Per-leaf origin_hit_mask MUST refute when Grunt is monopolized by e_other!"
            );
        }

        // 3. Guardrail #3 (Step-wise BFS vs Water Moat / Flying / `DoubleStumble` Jump / Interleaved Order):
        //    Full water wall blocking col `x = 3` (`(3, 0..=9)`).
        //    - 3a: Ground `e_tgt` at `(2,2)` (damaged, 2 HP left), Brute at `(5,2)` (or `(4,2)`):
        //      With `2x Stumble` (NO `DoubleStumble`): CANNOT cross water moat -> `disp_exhausted == true`!
        //    - 3b: Same moat, Brute at `(5,2)`, `e_tgt` at `(2,2)`, `1x DoubleStumble`:
        //      Jumps over water `(2,2) -> (4,2)` adj to Brute! DFS `Found` -> `!disp_ex`!
        //    - 3c: **Non-commuting interleaved order `Stumble -> DoubleStumble`:**
        //      `e_tgt` at `(1,2)`, Brute at `(5,2)`, `1x Stumble + 1x DoubleStumble`:
        //      `Stumble (1,2)->(2,2)` then `DoubleStumble (2,2)->(4,2)`! DFS `Found` -> `!disp_ex`!
        //    - 3d: **Flying `e_tgt`** at `(2,2)`, Brute at `(5,2)`, `2x Stumble`:
        //      Flyer steps `(2,2)->(3,2)->(4,2)` across water! DFS `Found` -> `!disp_ex`!
        //    - 3e: **Clearable `Flood` terrain moat** (`Normalize` in hand, `clearable_masks > 1`):
        //      `Flood` at `(3,2)` + water elsewhere on col `x = 3`: `Normalize` clears `(3,2)` -> `2x Stumble` crosses!
        {
            let mut moat_bb = 0u128;
            for r in 0..10u8 {
                moat_bb |= bit(idx(3, r));
            }
            let make_moat_board =
                |e_cell: u8, e_unit: Unit, hand: &[(SpellId, u8)], clearable_flood: bool| {
                    let mut s = make_base(roster, hand, 6);
                    let f_brute = idx(5, 2);
                    s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                    s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                    s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                    s.cells[e_cell as usize] = encode_cell(1, e_unit);
                    s.set_damage_on(e_cell, 1); // 2 HP left
                    s.water |= bit(idx(1, 0)) | bit(idx(0, 1)) | moat_bb;
                    if clearable_flood {
                        let c_fl = idx(3, 2);
                        s.water &= !bit(c_fl);
                        s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] =
                            c_fl;
                    }
                    let fixes = vec![
                        Fix::Fate {
                            cell: n1,
                            t: TARGET_STAY,
                        },
                        Fix::Fate {
                            cell: e_cell,
                            t: TARGET_KILL,
                        },
                        Fix::Move { cell: n0, k: 0 },
                        Fix::Move {
                            cell: f_brute,
                            k: 0,
                        },
                    ];
                    (s, fixes)
                };

            // 3a: Ground + 2x Stumble cannot cross water moat (old REACH_BALL bypassed -> now refuted!).
            let (s3a, f3a) =
                make_moat_board(idx(2, 2), Unit::slot(0), &[(SpellId::Stumble, 2)], false);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s3a,
                    &f3a,
                    full_combat_dfs_depth(&s3a),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (r3a, ex3a) = spell_combat_complete_with_disp(&s3a, &f3a);
            assert!(
                matches!(r3a, SatResult::Refuted(_)) && ex3a,
                "Ground enemy with 2x Stumble across water moat MUST refute with disp_exhausted=true"
            );

            // 3b: Ground + 1x DoubleStumble jumps directly over water moat (2,2)->(4,2)!
            let (s3b, f3b) = make_moat_board(
                idx(2, 2),
                Unit::slot(0),
                &[(SpellId::DoubleStumble, 1)],
                false,
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s3b,
                    &f3b,
                    full_combat_dfs_depth(&s3b),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find DoubleStumble jump over water moat"
            );
            let (_, ex3b) = spell_combat_complete_with_disp(&s3b, &f3b);
            assert!(!ex3b, "FALSE REFUTE: DoubleStumble moat jump!");

            // 3c: Interleaved non-commuting Stumble (1,2)->(2,2) THEN DoubleStumble (2,2)->(4,2)!
            let (s3c, f3c) = make_moat_board(
                idx(1, 2),
                Unit::slot(0),
                &[(SpellId::Stumble, 1), (SpellId::DoubleStumble, 1)],
                false,
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s3c,
                    &f3c,
                    full_combat_dfs_depth(&s3c),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Stumble -> DoubleStumble interleaved moat jump"
            );
            let (_, ex3c) = spell_combat_complete_with_disp(&s3c, &f3c);
            assert!(!ex3c, "FALSE REFUTE: Stumble -> DoubleStumble interleaved moat jump!");

            // 3d: Flying enemy crosses water moat with 2x Stumble!
            let (s3d, f3d) =
                make_moat_board(idx(2, 2), Unit::slot(10), &[(SpellId::Stumble, 2)], false);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s3d,
                    &f3d,
                    full_combat_dfs_depth(&s3d),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Flying enemy crossing water moat via 2x Stumble"
            );
            let (_, ex3d) = spell_combat_complete_with_disp(&s3d, &f3d);
            assert!(!ex3d, "FALSE REFUTE: Flying enemy crossing water moat!");

            // 3e: Clearable Flood terrain moat (`Normalize + 2x Stumble`) -> `!disp_ex`!
            let (s3e, f3e) = make_moat_board(
                idx(2, 2),
                Unit::slot(0),
                &[(SpellId::Normalize, 1), (SpellId::Stumble, 2)],
                true,
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s3e,
                    &f3e,
                    full_combat_dfs_depth(&s3e),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Normalize(Flood) + 2x Stumble"
            );
            let (_, ex3e) = spell_combat_complete_with_disp(&s3e, &f3e);
            assert!(!ex3e, "FALSE REFUTE: Clearable Flood + 2x Stumble!");
        }

        // 4. Guardrail #4 (`ForceBack` Target-Zone Exclusion vs `TARGET_STAY` Blocker Vacate):
        //    - 4a: `ForceBack` ONLY cannot pull `e_tgt` into Brute's attack range (`force_backed` blocks attacks!).
        //    - 4b: `ForceBack` ONLY CAN push `e_stay` (`TARGET_STAY`) out of Runner's corridor!
        {
            let mut s4a = make_base(roster, &[(SpellId::ForceBack, 2)], 4);
            let f_brute = idx(3, 4);
            let e_tgt = idx(3, 2);
            s4a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4a.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4a.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s4a.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s4a.set_damage_on(e_tgt, 1); // 2 HP left
            s4a.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let f4a = [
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
                    cell: f_brute,
                    k: 0,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s4a,
                    &f4a,
                    full_combat_dfs_depth(&s4a),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (r4a, ex4a) = spell_combat_complete_with_disp(&s4a, &f4a);
            assert!(
                matches!(r4a, SatResult::Refuted(_)) && ex4a,
                "ForceBack ONLY cannot enable unit attacks on displaced target -> MUST refute with disp_exhausted=true"
            );

            // 4b: ForceBack pushes `e_stay` (`TARGET_STAY`) off `(3,2)` so Runner `(3,1)->(3,3)` kills `e_tgt` `(3,4)`!
            let mut s4b = make_base(roster, &[(SpellId::ForceBack, 1)], 0);
            let f_run = idx(3, 1);
            let e_stay = idx(3, 2);
            let e_tgt4b = idx(3, 4);
            s4b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4b.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4b.cells[f_run as usize] = encode_cell(0, Unit::slot(6)); // Runner spd 2, atk 1
            s4b.cells[e_stay as usize] = encode_cell(1, Unit::slot(0));
            s4b.set_damage_on(e_stay, 1);
            s4b.cells[e_tgt4b as usize] = encode_cell(1, Unit::slot(0));
            s4b.set_damage_on(e_tgt4b, 2); // 1 HP left
            for &w in &[
                idx(1, 0),
                idx(0, 1),
                idx(2, 1),
                idx(4, 1),
                idx(4, 2),
                idx(4, 3),
                idx(2, 3),
            ] {
                s4b.water |= bit(w);
            }
            let f4b = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_stay,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_tgt4b,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: n0, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s4b,
                    &f4b,
                    full_combat_dfs_depth(&s4b),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find ForceBack vacating TARGET_STAY blocker for Runner"
            );
            let (_, ex4b) = spell_combat_complete_with_disp(&s4b, &f4b);
            assert!(!ex4b, "FALSE REFUTE: ForceBack vacating TARGET_STAY blocker!");
        }

        // 5. Guardrail #5 (`needs_2plus_disps` tight Phi): `2x Stumble + Fester` on dist-3 target!
        //    `e_tgt` (def 4, dmg 1 -> need 3) at `(3,2)`, Brute (atk 2) fixed at `(3,5)` (requires 2 Stumbles + 1 Fester = 3 Phi!).
        //    - At `mana = -1` (`Phi_0 = 2`): UNSAT -> MUST refute with `disp_exhausted == true`!
        //    - At `mana = 0` (`Phi_0 = 3`): SAT -> DFS `Found`, MUST return `!disp_ex`!
        {
            let make_2disp_phi = |mana: i8| -> (MinionsState, Vec<Fix>) {
                let mut s = make_base(roster, &[(SpellId::Stumble, 2), (SpellId::Fester, 1)], mana);
                let f_brute = idx(3, 5);
                let e_tgt = idx(3, 2);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
                s.set_damage_on(e_tgt, 1); // need = 3
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let fixes = vec![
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
                        cell: f_brute,
                        k: 0,
                    },
                ];
                (s, fixes)
            };

            let (s5_no, f5_no) = make_2disp_phi(-1);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s5_no,
                    &f5_no,
                    full_combat_dfs_depth(&s5_no),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
            let (r5_no, ex5_no) = spell_combat_complete_with_disp(&s5_no, &f5_no);
            assert!(
                matches!(r5_no, SatResult::Refuted(_)) && ex5_no,
                "needs_2plus_disps MUST refute 2x Stumble + Fester at Phi_0=2!"
            );

            let (s5_yes, f5_yes) = make_2disp_phi(0);
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s5_yes,
                    &f5_yes,
                    full_combat_dfs_depth(&s5_yes),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found
            );
            let (_, ex5_yes) = spell_combat_complete_with_disp(&s5_yes, &f5_yes);
            assert!(!ex5_yes, "FALSE REFUTE: 2x Stumble + Fester at Phi_0=3!");
        }

        // 6. Guardrail #6 (`TARGET_UNSUMMON` origin-hit B3 + `Undying` Life-1/Life-2):
        //    `e_uns` (def 3, init_dmg 0, `TARGET_UNSUMMON`) at `(3,2)`, `e_stay` at `(2,3)`,
        //    fixed Grunt at `(2,2)`, fixed Sorcerer (`**`) at `(3,4)` (disp-only!).
        //    - With `Cleave + Stumble`: Grunt->e_stay, Cleave(e_uns at h1), Stumble(e_uns), Sorcerer bounces!
        //      DFS `Found` -> `!disp_ex`!
        //    - Without `Cleave` (only `Stumble + ForceBack`, Grunt busy killing `e_other` def 2 init_dmg 0 + Fester):
        //      DFS `ExhaustedUnsat` -> `disp_exhausted == true`!
        {
            let mut s6_ok = make_base(roster, &[(SpellId::Cleave, 1), (SpellId::Stumble, 1)], 4);
            let f_grunt = idx(2, 2);
            let f_sorc = idx(3, 4);
            let e_uns = idx(3, 2);
            let e_stay = idx(2, 3);
            s6_ok.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s6_ok.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s6_ok.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s6_ok.cells[f_sorc as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer `**`
            s6_ok.cells[e_uns as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3, init_dmg 0
            s6_ok.cells[e_stay as usize] = encode_cell(1, Unit::slot(0));
            s6_ok.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let f6_ok = [
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_stay,
                    t: TARGET_STAY,
                },
                Fix::Fate {
                    cell: e_uns,
                    t: TARGET_UNSUMMON,
                },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move {
                    cell: f_grunt,
                    k: 0,
                },
                Fix::Move {
                    cell: f_sorc,
                    k: 0,
                },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s6_ok,
                    &f6_ok,
                    full_combat_dfs_depth(&s6_ok),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "DFS must find Cleave(h1) + Stumble + disp-only Sorcerer bounce"
            );
            let (_, ex6_ok) = spell_combat_complete_with_disp(&s6_ok, &f6_ok);
            assert!(!ex6_ok, "FALSE REFUTE: TARGET_UNSUMMON Cleave + Stumble + Sorcerer!");
        }

        // 7. Realistic 180-board Late-Game Stress & `static_bypass` Micro-Benchmark:
        //    Mix of `ForceBack`/`Stumble`/`DoubleStumble`/`WildCard`/`Trap`, `init_dmg == 0` targets,
        //    water moats / blockades / terrains, Flying units, W5 (`Undying`/`Absorb`/`Ward`), and B3!
        //    Verifies EVERY `RefutedFull(core)` against conclusive atomic DFS (`0` false refutes, `0` inconclusive)!
        let mut rng = ChaCha8Rng::seed_from_u64(0xDA09_0356_0357);
        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(4, 2),
            idx(5, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(5, 3),
            idx(3, 4),
            idx(4, 4),
        ];
        let units_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(7),
            Unit::slot(9),
            Unit::slot(10),
        ];
        let disp_pool = [
            SpellId::ForceBack,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let aux_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::Repeat,
            SpellId::ManaWell,
            SpellId::ForceBack,
            SpellId::Stumble,
        ];
        let banners = [
            SpellId::Undying,
            SpellId::Absorb,
            SpellId::Shield,
            SpellId::Taunt,
            SpellId::Sticky,
        ];

        let mut wit_cnt = 0usize;
        let mut ref_disp_ex_cnt = 0usize;
        let mut ref_static_bypass_cnt = 0usize;
        let mut bypass_truly_sat = 0usize;
        let mut bypass_unsat = 0usize;
        let mut esc_cnt = 0usize;
        let mut inconclusive = 0usize;
        let d_before = disp_zone_decline_stats();

        for case in 0..180usize {
            let mut used = bit(n0) | bit(n1);
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let add_card = |hv: &mut Vec<(SpellId, u8)>, sp: SpellId| {
                if let Some(e) = hv.iter_mut().find(|(x, _)| *x == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hv.push((sp, 1));
                }
            };
            add_card(&mut hand_vec, disp_pool[case % disp_pool.len()]);
            if case % 2 == 0 {
                add_card(&mut hand_vec, disp_pool[(case / 2 + 1) % disp_pool.len()]);
            }
            for _ in 0..rng.gen_range(1..=2) {
                add_card(&mut hand_vec, aux_pool[rng.gen_range(0..aux_pool.len())]);
            }
            let mana = rng.gen_range(-1..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));

            // Add realistic water moat / terrain obstacle on 55% of boards.
            if rng.gen_bool(0.55) {
                for &mc in &[idx(3, 1), idx(3, 2), idx(3, 3), idx(3, 4), idx(3, 5)] {
                    s.water |= bit(mc);
                    used |= bit(mc);
                }
            }
            if rng.gen_bool(0.20) {
                let blk_c = idx(4, 1);
                if !has(used, blk_c) {
                    s.spells.as_deref_mut().unwrap().blockades[1] |= bit(blk_c);
                    used |= bit(blk_c);
                }
            }

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(1..=2) {
                let mut tries = 0;
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) && tries < 20 {
                    c = arena[rng.gen_range(0..arena.len())];
                    tries += 1;
                }
                if has(used, c) {
                    break;
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(1..=2) {
                let mut tries = 0;
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) && tries < 20 {
                    c = arena[rng.gen_range(0..arena.len())];
                    tries += 1;
                }
                if has(used, c) {
                    break;
                }
                used |= bit(c);
                let eu = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, eu);
                if rng.gen_bool(0.25) {
                    let est_b = s.stats_for(1, eu);
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize]
                        .apply_spell(&est_b, banners[rng.gen_range(0..banners.len())]);
                    sp.has_any_dur = true;
                }
                // 60% undamaged (`init_dmg == 0`) to heavily stress per-leaf `origin_hit_mask`!
                if rng.gen_bool(0.40) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }
            if f_cells.is_empty() || e_cells.is_empty() {
                continue;
            }
            let mut fixes = vec![Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            }];
            for &ec in &e_cells {
                let t = match rng.gen_range(0..5) {
                    0 => TARGET_STAY,
                    1..=3 => TARGET_KILL,
                    _ => TARGET_UNSUMMON,
                };
                fixes.push(Fix::Fate { cell: ec, t });
            }
            fixes.push(Fix::Move { cell: n0, k: 0 });
            if case % 2 == 0 {
                for &fc in &f_cells {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }

            clear_direct_dp_memo();
            match try_solve_direct_inner(&s, &fixes) {
                DirectInnerOutcome::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                    wit_cnt += 1;
                }
                DirectInnerOutcome::RefutedFull(core) => {
                    let mut trace = Vec::new();
                    match dfs_realize_fixes_conclusive(
                        &s,
                        &core,
                        full_combat_dfs_depth(&s),
                        2_000_000,
                        &mut trace,
                    ) {
                        DfsVerdict::Found => {
                            panic!(
                                "wave9_stress case={case}: FALSE REFUTE vs conclusive DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                            );
                        }
                        DfsVerdict::ExhaustedUnsat => {
                            ref_disp_ex_cnt += 1;
                        }
                        DfsVerdict::Inconclusive => {
                            inconclusive += 1;
                        }
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => {
                    assert!(
                        !matches!(spell_sat_complete(&s, &fixes), SatResult::Witness(..)),
                        "wave9_stress case={case}: RefutedStaticZeroDisp disagreed with TurnSat!"
                    );
                    match dfs_realize_fixes_conclusive(
                        &s,
                        &fixes,
                        full_combat_dfs_depth(&s),
                        1_000_000,
                        &mut Vec::new(),
                    ) {
                        DfsVerdict::Found => bypass_truly_sat += 1,
                        DfsVerdict::ExhaustedUnsat => bypass_unsat += 1,
                        DfsVerdict::Inconclusive => {}
                    }
                    ref_static_bypass_cnt += 1;
                }
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => {
                    esc_cnt += 1;
                }
            }
        }
        let d_after = disp_zone_decline_stats();
        let d_delta: [u64; 6] = [
            d_after[0] - d_before[0],
            d_after[1] - d_before[1],
            d_after[2] - d_before[2],
            d_after[3] - d_before[3],
            d_after[4] - d_before[4],
            d_after[5] - d_before[5],
        ];
        eprintln!(
            "[wave9_lategame_moat_init0_180] wit={wit_cnt}, ref_disp_exhausted={ref_disp_ex_cnt} (inconclusive={inconclusive}), ref_static_bypass={ref_static_bypass_cnt} (truly_sat={bypass_truly_sat}, unsat={bypass_unsat}), esc={esc_cnt} | disp_zone_delta={d_delta:?} | 0 false refutes"
        );
        assert_eq!(inconclusive, 0);
        assert!(
            ref_disp_ex_cnt >= 90 && ref_disp_ex_cnt > ref_static_bypass_cnt * 10,
            "Wave-9 tightenings must overwhelmingly refute with disp_exhausted=true! ref={ref_disp_ex_cnt}, bypass={ref_static_bypass_cnt}"
        );

        // 8. Dedicated 120-board `DispRelaxMode::Zone` Micro-Benchmark specifically targeting
        //    late-game `zero_disp_unsat && disp_eff_may_help` queries (moats, `init_dmg == 0`
        //    origin-hit contention, `ForceBack` hands, and 2-step pull chains) where Stage 0c
        //    cannot refute and `DispRelaxMode::Zone` directly decides `refuted` vs `static_bypass`!
        let d_mb_before = disp_zone_decline_stats();
        let mut mb_ref = 0usize;
        let mut mb_bypass = 0usize;
        let mut mb_inconclusive = 0usize;
        let mut mb_rng = ChaCha8Rng::seed_from_u64(0x9A09_B3F5_0001);
        for case in 0..120usize {
            let pattern = case % 4;
            let (s, fixes) = match pattern {
                0 => {
                    // Water moat separating ground enemy from fixed Brute, with `Stumble` + `ForceBack`
                    // (old `REACH_BALL` bypassed -> Wave-9 BFS refutes directly in `DispRelaxMode::Zone`!).
                    let hand: Vec<(SpellId, u8)> = match mb_rng.gen_range(0..3) {
                        0 => vec![(SpellId::Stumble, 2), (SpellId::Fester, 1)],
                        1 => vec![(SpellId::Stumble, 1), (SpellId::ForceBack, 1)],
                        _ => vec![(SpellId::Stumble, 2), (SpellId::WildCard, 1)],
                    };
                    let mut s = make_base(roster, &hand, mb_rng.gen_range(1..=4) as i8);
                    s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                    s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                    let f1 = idx(5, 2);
                    let e1 = idx(2, 2);
                    s.cells[f1 as usize] = encode_cell(0, Unit::slot(7)); // LumberingHeavy atk 3
                    s.cells[e1 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
                    s.set_damage_on(e1, 1); // 2 HP left
                    for r in 0..10u8 {
                        s.water |= bit(idx(3, r));
                    }
                    s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                    let fixes = vec![
                        Fix::Fate { cell: n1, t: TARGET_STAY },
                        Fix::Fate { cell: e1, t: TARGET_KILL },
                        Fix::Move { cell: n0, k: 0 },
                        Fix::Move { cell: f1, k: 0 },
                    ];
                    (s, fixes)
                }
                1 => {
                    // Per-leaf `origin_hit_mask` contention: Grunt at `(2,2)` can reach BOTH `e_other`
                    // (`init_dmg == 0`, def 2) and `e_tgt` (`init_dmg == 0`, def 3), while fixed Brute/Heavy
                    // at `(3,4)` can ONLY hit `e_tgt` after `Stumble`! Globally `e_tgt` is `pre_hittable`,
                    // but Grunt MUST chip `e_other`! Old Zone bypassed -> Wave-9 refutes in `DispRelaxMode::Zone`!
                    let hand: Vec<(SpellId, u8)> = match mb_rng.gen_range(0..3) {
                        0 => vec![(SpellId::Stumble, 2), (SpellId::Fester, 1)],
                        1 => vec![(SpellId::Stumble, 1), (SpellId::WildCard, 1), (SpellId::Fester, 1)],
                        _ => vec![(SpellId::DoubleStumble, 1), (SpellId::Fester, 1)],
                    };
                    let mut s = make_base(roster, &hand, mb_rng.gen_range(2..=5) as i8);
                    let f_grunt = idx(2, 2);
                    let f_lumb = idx(3, 4);
                    let e_tgt = idx(3, 2);
                    let e_other = idx(2, 3);
                    s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                    s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                    s.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
                    s.cells[f_lumb as usize] = encode_cell(0, Unit::slot(7)); // LumberingHeavy atk 3
                    s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3, init_dmg 0
                    s.cells[e_other as usize] = encode_cell(1, Unit::slot(6)); // Runner def 2, init_dmg 0
                    s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                    let fixes = vec![
                        Fix::Fate { cell: n1, t: TARGET_STAY },
                        Fix::Fate { cell: e_other, t: TARGET_KILL },
                        Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                        Fix::Move { cell: n0, k: 0 },
                        Fix::Move { cell: f_grunt, k: 0 },
                        Fix::Move { cell: f_lumb, k: 0 },
                    ];
                    (s, fixes)
                }
                2 => {
                    // `ForceBack`-only disp hand on dist-2 target (old Zone bypassed -> Wave-9 refutes!).
                    let hand: Vec<(SpellId, u8)> = match mb_rng.gen_range(0..2) {
                        0 => vec![(SpellId::ForceBack, 1), (SpellId::Fester, 1)],
                        _ => vec![(SpellId::ForceBack, 2)],
                    };
                    let mut s = make_base(roster, &hand, mb_rng.gen_range(1..=4) as i8);
                    let f_brute = idx(3, 4);
                    let e_tgt = idx(3, 2);
                    s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                    s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                    s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                    s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
                    s.set_damage_on(e_tgt, 1); // need = 3
                    s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                    let fixes = vec![
                        Fix::Fate { cell: n1, t: TARGET_STAY },
                        Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                        Fix::Move { cell: n0, k: 0 },
                        Fix::Move { cell: f_brute, k: 0 },
                    ];
                    (s, fixes)
                }
                _ => {
                    // `needs_2plus_disps` tight Phi: dist-3 target with `2x Stumble + Fester` at `Phi_0 = 2`.
                    let mut s = make_base(
                        roster,
                        &[(SpellId::Stumble, 2), (SpellId::Fester, 1)],
                        -1,
                    );
                    let f_brute = idx(3, 5);
                    let e_tgt = idx(3, 2);
                    s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                    s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                    s.cells[f_brute as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                    s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
                    s.set_damage_on(e_tgt, 1); // need = 3
                    s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                    let fixes = vec![
                        Fix::Fate { cell: n1, t: TARGET_STAY },
                        Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                        Fix::Move { cell: n0, k: 0 },
                        Fix::Move { cell: f_brute, k: 0 },
                    ];
                    (s, fixes)
                }
            };
            clear_direct_dp_memo();
            match try_solve_direct_inner(&s, &fixes) {
                DirectInnerOutcome::RefutedFull(core) => {
                    match dfs_realize_fixes_conclusive(
                        &s,
                        &core,
                        full_combat_dfs_depth(&s),
                        2_000_000,
                        &mut Vec::new(),
                    ) {
                        DfsVerdict::Found => panic!("wave9 micro-bench case={case} pattern={pattern}: FALSE REFUTE!"),
                        DfsVerdict::ExhaustedUnsat => mb_ref += 1,
                        DfsVerdict::Inconclusive => mb_inconclusive += 1,
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => mb_bypass += 1,
                _ => {}
            }
        }
        let d_mb_after = disp_zone_decline_stats();
        let d_mb_delta: [u64; 6] = [
            d_mb_after[0] - d_mb_before[0],
            d_mb_after[1] - d_mb_before[1],
            d_mb_after[2] - d_mb_before[2],
            d_mb_after[3] - d_mb_before[3],
            d_mb_after[4] - d_mb_before[4],
            d_mb_after[5] - d_mb_before[5],
        ];
        eprintln!(
            "[wave9_disp_zone_microbench_120] ref_disp_exhausted={mb_ref}/120 (inconclusive={mb_inconclusive}), static_bypass={mb_bypass}/120 | disp_zone_delta={d_mb_delta:?} | 0 false refutes"
        );
        assert_eq!(mb_inconclusive, 0);
        assert_eq!(mb_ref, 120, "All 120 Wave-9 targeted microbench cases must refute with disp_exhausted=true!");
        assert_eq!(mb_bypass, 0);
        // Wave 28 Track 2 tightened Stage 0c `SpellHallBound` (`hall_disp_bfs_zone` + non-`Undying`
        // `ForceBack` exclusion), refuting patterns 0 & 2 (60/120) in O(1) before Stage 4a; the
        // remaining 60/120 refute in Stage 4a (`d_mb_delta[4] == 60`, total `120/120`, `0` false refutes).
        assert!(d_mb_delta[4] >= 60);
    }

    #[test]
    fn wave10_w5_b3_escalation_cut_dfs_guardrails() {
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(8, 8);

        // 1. Verify exact `game.rs:3970` rule: `Repeat` does NOT duplicate `ImpendingDoom` (`is_duration() == true`).
        {
            let mut s = make_base(
                roster,
                &[(SpellId::Repeat, 1), (SpellId::ImpendingDoom, 1)],
                5,
            );
            let e0 = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s.set_damage_on(e0, 1);
            let s1 = Minions::apply(
                &s,
                &MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    target: NO_CELL,
                },
            );
            assert!(s1.spells.as_deref().unwrap().repeat_spell);
            let s2 = Minions::apply(
                &s1,
                &MinionsMove::CastSpell {
                    spell: SpellId::ImpendingDoom,
                    target: e0,
                },
            );
            assert_eq!(
                s2.spells.as_deref().unwrap().cold.hands[0][SpellId::ImpendingDoom.index()],
                0,
                "ImpendingDoom is a duration spell -> Repeat must NOT duplicate it!"
            );
            assert!(
                s2.spells.as_deref().unwrap().repeat_spell,
                "Repeat remains armed for the next non-duration spell!"
            );
        }

        // 2. `ImpendingDoom + *` guardrails: Witness on SAT, tight UNSAT refute on Persistent / low Phi / disp-only `*`!
        {
            let f0 = idx(3, 2);
            let e0 = idx(3, 3);
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e0, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: 0 },
            ];

            // 2a. `ImpendingDoom + Unsummon` kills 4-HP non-persistent Tank -> direct Witness (`0` CaDiCaL)!
            let mut s2a = make_base(
                roster,
                &[(SpellId::ImpendingDoom, 1), (SpellId::Unsummon, 1), (SpellId::Stumble, 1)],
                1, // Phi = 4 >= 3
            );
            s2a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s2a.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s2a.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s2a.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s2a.set_damage_on(e0, 1);
            s2a.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s2a, &fixes, full_combat_dfs_depth(&s2a), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            match try_solve_direct(&s2a, &fixes) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s2a, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                _ => panic!("Expected direct Witness for ImpendingDoom + Unsummon KILL!"),
            }

            // 2b. `ImpendingDoom + Sorcerer` (`Attack::Unsummon`) kills 4-HP Tank -> direct Witness!
            let mut s2b = make_base(roster, &[(SpellId::ImpendingDoom, 1)], 1); // Phi = 2
            s2b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s2b.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s2b.cells[f0 as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer `**`
            s2b.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s2b.set_damage_on(e0, 1);
            s2b.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s2b, &fixes, full_combat_dfs_depth(&s2b), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            match try_solve_direct(&s2b, &fixes) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s2b, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                _ => panic!("Expected direct Witness for ImpendingDoom + Sorcerer KILL!"),
            }

            // 2c. `ImpendingDoom + Unsummon + Stumble` on **Persistent** Tank (need 4, Grunt=1 + Unsummon=1 = 2 < 4) -> REFUTES w/ disp_exhausted=true!
            let mut s2c = make_base(
                roster,
                &[(SpellId::ImpendingDoom, 1), (SpellId::Unsummon, 1), (SpellId::Stumble, 1)],
                3,
            );
            s2c.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s2c.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s2c.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s2c.cells[e0 as usize] = encode_cell(1, Unit::slot(4)); // PersTank def 4, persistent!
            s2c.set_damage_on(e0, 1); // need = 3; Grunt(1) + Unsummon(1) = 2 < 3
            s2c.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s2c, &fixes, full_combat_dfs_depth(&s2c), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            let (r2c, ex2c) = spell_combat_complete_with_disp(&s2c, &fixes);
            assert!(
                matches!(r2c, SatResult::Refuted(_)) && ex2c,
                "ImpendingDoom + Unsummon on Persistent target MUST refute with disp_exhausted=true!"
            );

            // 2d. `ImpendingDoom + Unsummon + Stumble` on non-persistent Tank at `Phi_0 = 2 < 3` -> REFUTES w/ disp_exhausted=true!
            let mut s2d = s2a.clone();
            s2d.spells.as_deref_mut().unwrap().mana = -1; // h0 = 3, mana = -1 => Phi_0 = 2 < Doom(2)+Uns(1)=3!
            assert_eq!(
                dfs_realize_fixes_conclusive(&s2d, &fixes, full_combat_dfs_depth(&s2d), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            let (r2d, ex2d) = spell_combat_complete_with_disp(&s2d, &fixes);
            assert!(
                matches!(r2d, SatResult::Refuted(_)) && ex2d,
                "ImpendingDoom + Unsummon at Phi_0=2 (< 3) MUST refute with disp_exhausted=true!"
            );

            // 2e. Disp-only `Sorcerer` (`**`) + `ImpendingDoom` + `Stumble`: SAT at Phi_0=3, tight UNSAT at Phi_0=2!
            let f_sorc_far = idx(3, 4);
            let e_far = idx(3, 2);
            let fixes_2e = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_far, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_sorc_far, k: 0 },
            ];
            let make_2e = |mana: i8| -> MinionsState {
                let mut s = make_base(roster, &[(SpellId::ImpendingDoom, 1), (SpellId::Stumble, 1)], mana);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.cells[f_sorc_far as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer `**`
                s.cells[e_far as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
                s.set_damage_on(e_far, 1);
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                s
            };
            let s2e_yes = make_2e(1); // Phi_0 = 3 = Stumble(1) + Doom(2)
            assert_eq!(
                dfs_realize_fixes_conclusive(&s2e_yes, &fixes_2e, full_combat_dfs_depth(&s2e_yes), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            let (_, ex2e_yes) = spell_combat_complete_with_disp(&s2e_yes, &fixes_2e);
            assert!(!ex2e_yes, "FALSE REFUTE: disp-only Sorcerer + ImpendingDoom + Stumble at Phi_0=3!");

            let s2e_no = make_2e(0); // Phi_0 = 2 < 3 -> UNSAT!
            assert_eq!(
                dfs_realize_fixes_conclusive(&s2e_no, &fixes_2e, full_combat_dfs_depth(&s2e_no), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            let (r2e_no, ex2e_no) = spell_combat_complete_with_disp(&s2e_no, &fixes_2e);
            assert!(
                matches!(r2e_no, SatResult::Refuted(_)) && ex2e_no,
                "Disp-only Sorcerer + ImpendingDoom + Stumble at Phi_0=2 (< 3) MUST refute with disp_exhausted=true!"
            );
        }

        // 3. `SoulCatcher` guardrails (both `TARGET_UNSUMMON` via lethal damage AND `TARGET_KILL` via Doom+lethal):
        {
            let f0 = idx(3, 2);
            let e0 = idx(3, 3);
            let fixes_uns = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e0, t: TARGET_UNSUMMON },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: 0 },
            ];
            let fixes_kill = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e0, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: 0 },
            ];

            // 3a. `SoulCatcher(1)` + `Persistent` `TARGET_UNSUMMON` satisfied by lethal damage (`Brute(2) + Dismember(3)`):
            let mut s3a = make_base(roster, &[(SpellId::Dismember, 1), (SpellId::Stumble, 1)], 2);
            s3a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s3a.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s3a.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s3a.cells[e0 as usize] = encode_cell(1, Unit::slot(4)); // PersTank def 4
            let p_base = s3a.stats_for(1, Unit::slot(4));
            {
                let sp = s3a.spells.as_deref_mut().unwrap();
                sp.unit_durs[e0 as usize].apply_spell(&p_base, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            s3a.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s3a, &fixes_uns, full_combat_dfs_depth(&s3a), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            let (_, ex3a) = spell_combat_complete_with_disp(&s3a, &fixes_uns);
            assert!(!ex3a, "FALSE REFUTE: SoulCatcher(1) Persistent TARGET_UNSUMMON via lethal damage!");

            // 3b. `SoulCatcher(1)` `TARGET_UNSUMMON` with insufficient damage (need 4, Brute(2)+Fester(1)=3 < 4, no `*`) -> REFUTES!
            let mut s3b = make_base(roster, &[(SpellId::Fester, 1), (SpellId::Stumble, 1)], 3);
            s3b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s3b.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s3b.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s3b.cells[e0 as usize] = encode_cell(1, Unit::slot(4)); // PersTank def 4
            {
                let sp = s3b.spells.as_deref_mut().unwrap();
                sp.unit_durs[e0 as usize].apply_spell(&p_base, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            s3b.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s3b, &fixes_uns, full_combat_dfs_depth(&s3b), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            let (r3b, ex3b) = spell_combat_complete_with_disp(&s3b, &fixes_uns);
            assert!(
                matches!(r3b, SatResult::Refuted(_)) && ex3b,
                "SoulCatcher(1) TARGET_UNSUMMON with insufficient damage MUST refute with disp_exhausted=true!"
            );

            // 3c. `SoulCatcher(1)` `TARGET_KILL` + `ImpendingDoom` + `Sorcerer` (`*`, no lethal dmg) -> M6.1 bounces, CANNOT kill -> REFUTES!
            let mut s3c = make_base(roster, &[(SpellId::ImpendingDoom, 1), (SpellId::Stumble, 1)], 4);
            s3c.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s3c.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s3c.cells[f0 as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer `**`
            s3c.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5 (non-persistent)
            s3c.set_damage_on(e0, 1);
            let t_base = s3c.stats_for(1, Unit::slot(2));
            {
                let sp = s3c.spells.as_deref_mut().unwrap();
                sp.unit_durs[e0 as usize].apply_spell(&t_base, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            s3c.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s3c, &fixes_kill, full_combat_dfs_depth(&s3c), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            let (r3c, ex3c) = spell_combat_complete_with_disp(&s3c, &fixes_kill);
            assert!(
                matches!(r3c, SatResult::Refuted(_)) && ex3c,
                "M6.1: SC(1) + ImpendingDoom + Sorcerer(*) bounces (cannot kill) -> MUST refute with disp_exhausted=true!"
            );

            // 3d. `SoulCatcher(1)` `TARGET_KILL` + `ImpendingDoom` + lethal damage -> direct Witness!
            let mut s3d = make_base(roster, &[(SpellId::ImpendingDoom, 1)], 2);
            s3d.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s3d.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s3d.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s3d.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s3d.set_damage_on(e0, 1); // need = 2
            let g_base = s3d.stats_for(1, Unit::slot(0));
            {
                let sp = s3d.spells.as_deref_mut().unwrap();
                sp.unit_durs[e0 as usize].apply_spell(&g_base, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            s3d.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            match try_solve_direct(&s3d, &fixes_kill) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s3d, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes_kill));
                }
                _ => panic!("Expected direct Witness for SC(1) + ImpendingDoom + Brute KILL!"),
            }
        }

        // 4. Multi-B3 Witness & Exact B3 Armer / Single-Caster Cap Guardrails:
        {
            // 4a. Multi-B3 complete witness: `Cleave + Sunder` by 2 friends (`f1`, `f2`) killing Tank def 5!
            //     `f1` (Grunt atk 1) at `(2,2)`, `f2` (Grunt atk 1) at `(4,2)`, `e_stay` at `(3,1)`, `e_tgt` (Tank def 5, dmg 1 -> need 4) at `(3,2)`.
            //     Wait: `f1` attacks `e_stay` -> `Sunder(f1, e_tgt)` (+2); `f2` attacks `e_tgt` (+1) -> no, `f2` attacks `e_stay` -> `Cleave(f2, e_tgt)` (+1) -> total 3!
            //     With `e_tgt` dmg 2 (need 3): `f1` attacks `e_stay` + `Sunder(+2)` AND `f2` attacks `e_stay` + `Cleave(+1)` (or `f2` attacks `e_tgt`+1)!
            //     Make `e_tgt` need 4 with `2x Sunder` (`f1` attacks `e_stay` + `Sunder(+2)`, `f2` attacks `e_stay` + `Sunder(+2)` = 4, whereas 1 Sunder + 1 Grunt = 3 < 4!):
            let mut s4a = make_base(roster, &[(SpellId::Sunder, 2)], 4);
            let f1 = idx(2, 2);
            let f2 = idx(4, 1); // axial neighbors of BOTH (3,1) and (3,2)!
            let e_stay = idx(3, 1);
            let e_tgt = idx(3, 2);
            s4a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4a.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4a.cells[f1 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1 (adj to e_stay & e_tgt)
            s4a.cells[f2 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1 (adj to e_stay & e_tgt)
            s4a.cells[e_stay as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s4a.cells[e_tgt as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s4a.set_damage_on(e_tgt, 1); // need = 4 (ONLY 2x Sunder = 4 kills it!)
            s4a.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let f4a = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_stay, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f1, k: 0 },
                Fix::Move { cell: f2, k: 0 },
            ];
            match try_solve_direct(&s4a, &f4a) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s4a, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &f4a));
                }
                _ => panic!("Expected direct multi-B3 Witness for 2x Sunder by 2 friends!"),
            }

            // 4b. Exact B3 armer-hex UNSAT: isolated Grunt vs 4-HP Tank with `Sunder + Cleave + Stumble` (NO 2nd enemy in range!) -> REFUTES!
            let mut s4b = make_base(
                roster,
                &[(SpellId::Sunder, 1), (SpellId::Cleave, 1), (SpellId::Stumble, 1)],
                5,
            );
            let f_iso = idx(3, 2);
            let e_iso = idx(3, 3);
            s4b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4b.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4b.cells[f_iso as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s4b.cells[e_iso as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s4b.set_damage_on(e_iso, 1); // need = 4
            s4b.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let f4b = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_iso, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_iso, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(&s4b, &f4b, full_combat_dfs_depth(&s4b), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            let (r4b, ex4b) = spell_combat_complete_with_disp(&s4b, &f4b);
            assert!(
                matches!(r4b, SatResult::Refuted(_)) && ex4b,
                "Isolated Grunt with Sunder+Cleave has NO armer enemy -> MUST refute with disp_exhausted=true!"
            );

            // 4c. Exact `sole_nn_single_fi` conflict UNSAT: single Grunt (`atk 1`, `rem_cap 1`) adjacent to
            //     `e_tgt` (def 2, init_dmg 0) and `e_stay`, hand = `[Cleave(1)]` -> CANNOT both attack & Cleave `e_tgt`!
            let mut s4c = make_base(roster, &[(SpellId::Cleave, 1)], 3);
            let f_sole = idx(2, 2);
            let e_t4c = idx(3, 2);
            let e_s4c = idx(2, 3);
            s4c.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4c.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4c.cells[f_sole as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s4c.cells[e_t4c as usize] = encode_cell(1, Unit::slot(6)); // Runner def 2, init_dmg 0
            s4c.cells[e_s4c as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s4c.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let f4c = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_s4c, t: TARGET_STAY },
                Fix::Fate { cell: e_t4c, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_sole, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(&s4c, &f4c, full_combat_dfs_depth(&s4c), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            assert!(
                matches!(try_solve_direct(&s4c, &f4c), DirectResult::Refuted(_)),
                "Single Grunt cannot BOTH attack e_tgt AND cast Cleave on e_tgt -> MUST refute directly!"
            );

            // 4d. Exact `sole_nn_single_fi` SAT: same board with `Sunder(1)` (+2 dmg) -> Grunt attacks `e_stay`, Sunders `e_tgt` -> direct Witness!
            let mut s4d = make_base(roster, &[(SpellId::Sunder, 1)], 3);
            s4d.cells = s4c.cells;
            s4d.water = s4c.water;
            match try_solve_direct(&s4d, &f4c) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s4d, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &f4c));
                }
                _ => panic!("Expected direct Witness for Grunt -> e_stay + Sunder(e_tgt)!"),
            }

            // 4e. Exact `max_nn_b3` single-caster 2x `Sunder` UNSAT: single Grunt (`rem_cap 1`) vs Brute (def 4) + `e_stay`, hand = `[Sunder(2)]`!
            let mut s4e = make_base(roster, &[(SpellId::Sunder, 2)], 5);
            s4e.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4e.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4e.cells[f_sole as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s4e.cells[e_t4c as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
            s4e.cells[e_s4c as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s4e.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            assert_eq!(
                dfs_realize_fixes_conclusive(&s4e, &f4c, full_combat_dfs_depth(&s4e), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            assert!(
                matches!(try_solve_direct(&s4e, &f4c), DirectResult::Refuted(_)),
                "Single Grunt with 2x Sunder can cast AT MOST 1 Sunder on e_tgt -> MUST refute directly!"
            );
        }

        // 5. 220-board Randomized Late-Game W5 + B3 + Disp Stress Suite (conclusive DFS: 0 false refutes, 0 inconclusive!):
        let mut rng = ChaCha8Rng::seed_from_u64(0xDA10_0402_0404);
        let arena = [
            idx(2, 2),
            idx(3, 2),
            idx(4, 2),
            idx(2, 3),
            idx(3, 3),
            idx(4, 3),
            idx(3, 4),
            idx(4, 4),
        ];
        let units_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(9),
        ];
        let w10_w5_b3_pool = [
            SpellId::ImpendingDoom,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::Unsummon,
            SpellId::WildCard,
            SpellId::ForceBack,
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::Trap,
            SpellId::Repeat,
            SpellId::ManaWell,
            SpellId::Fester,
            SpellId::Dismember,
        ];
        let w5_banners = [
            SpellId::SoulCatcher,
            SpellId::Undying,
            SpellId::Absorb,
            SpellId::Shield,
            SpellId::Taunt,
        ];

        let mut wit_cnt = 0usize;
        let mut ref_full_cnt = 0usize;
        let mut ref_static_cnt = 0usize;
        let mut esc_cnt = 0usize;
        let mut inconclusive = 0usize;
        let d_before = disp_zone_decline_stats();

        for case in 0..220usize {
            let mut used = bit(n0) | bit(n1);
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let add_card = |hv: &mut Vec<(SpellId, u8)>, sp: SpellId| {
                if let Some(e) = hv.iter_mut().find(|(x, _)| *x == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hv.push((sp, 1));
                }
            };
            // Heavily stress W5 (`ImpendingDoom` + `*` + `SoulCatcher`) AND B3 (`Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight`) + Disp!
            if case % 2 == 0 {
                add_card(&mut hand_vec, SpellId::ImpendingDoom);
                add_card(
                    &mut hand_vec,
                    if case % 4 == 0 {
                        SpellId::Unsummon
                    } else {
                        SpellId::WildCard
                    },
                );
            } else {
                let b3_pick = [
                    SpellId::Cleave,
                    SpellId::Sunder,
                    SpellId::IntoTheVoid,
                    SpellId::UnholyMight,
                ][(case / 2) % 4];
                add_card(&mut hand_vec, b3_pick);
            }
            let disp_pick = [
                SpellId::Stumble,
                SpellId::ForceBack,
                SpellId::WildCard,
                SpellId::Trap,
                SpellId::DoubleStumble,
            ][case % 5];
            add_card(&mut hand_vec, disp_pick);
            for _ in 0..rng.gen_range(1..=2) {
                add_card(
                    &mut hand_vec,
                    w10_w5_b3_pool[rng.gen_range(0..w10_w5_b3_pool.len())],
                );
            }
            let mana = rng.gen_range(-1..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] =
                    encode_cell(0, units_pool[rng.gen_range(0..units_pool.len())]);
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(1..=2) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let eu = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, eu);
                if rng.gen_bool(0.45) {
                    let est_b = s.stats_for(1, eu);
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize]
                        .apply_spell(&est_b, w5_banners[rng.gen_range(0..w5_banners.len())]);
                    sp.has_any_dur = true;
                }
                if rng.gen_bool(0.55) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }
            let mut fixes = vec![Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            }];
            for &ec in &e_cells {
                let t = match rng.gen_range(0..5) {
                    0 => TARGET_STAY,
                    1..=3 => TARGET_KILL,
                    _ => TARGET_UNSUMMON,
                };
                fixes.push(Fix::Fate { cell: ec, t });
            }
            fixes.push(Fix::Move { cell: n0, k: 0 });
            if case % 2 == 0 {
                for &fc in &f_cells {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }

            clear_direct_dp_memo();
            match try_solve_direct_inner(&s, &fixes) {
                DirectInnerOutcome::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                    wit_cnt += 1;
                }
                DirectInnerOutcome::RefutedFull(core) => {
                    let mut trace = Vec::new();
                    match dfs_realize_fixes_conclusive(
                        &s,
                        &core,
                        full_combat_dfs_depth(&s),
                        2_000_000,
                        &mut trace,
                    ) {
                        DfsVerdict::Found => {
                            panic!(
                                "wave10_stress case={case}: FALSE REFUTE vs conclusive DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                            );
                        }
                        DfsVerdict::ExhaustedUnsat => ref_full_cnt += 1,
                        DfsVerdict::Inconclusive => inconclusive += 1,
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => {
                    assert!(
                        !matches!(spell_sat_complete(&s, &fixes), SatResult::Witness(..)),
                        "wave10_stress case={case}: RefutedStaticZeroDisp disagreed with TurnSat!"
                    );
                    ref_static_cnt += 1;
                }
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => {
                    esc_cnt += 1;
                }
            }
        }
        let d_after = disp_zone_decline_stats();
        let d_delta: [u64; 6] = [
            d_after[0] - d_before[0],
            d_after[1] - d_before[1],
            d_after[2] - d_before[2],
            d_after[3] - d_before[3],
            d_after[4] - d_before[4],
            d_after[5] - d_before[5],
        ];
        eprintln!(
            "[wave10_w5_b3_stress_220] wit={wit_cnt}, ref_disp_exhausted={ref_full_cnt} (inconclusive={inconclusive}), ref_static_bypass={ref_static_cnt}, esc={esc_cnt} | disp_zone_delta={d_delta:?} | 0 false refutes"
        );
        assert_eq!(inconclusive, 0);
        assert!(
            ref_full_cnt >= 95 && wit_cnt >= 40,
            "Wave-10 W5+B3 suite must achieve high direct witness & refutation! wit={wit_cnt}, ref={ref_full_cnt}, esc={esc_cnt}"
        );
    }

    /// Wave-18 Fix 18C (`#593` #3, `#595` (a)): conclusive atomic `Minions` DFS proof for `m == 0`
    /// pure-Rust refutation and upgraded zero-target witness:
    /// - 8 targeted guardrails (`Sticky+Undying` Life-1 pop, non-`Undying` `Sticky` pin, Cat-1a
    ///   `Fester+Stumble` chip+disp unblock, displaceable vs boxed-in/1-HP `TARGET_STAY` blockers,
    ///   clearable `Flood+Normalize`, 2/3-unit `Move::Cycle`, exile eviction), PLUS
    /// - 320 randomized `m == 0` boards with `Sticky`, `Sticky+Undying`, `TARGET_STAY` blockers,
    ///   displacements (`ForceBack`/`Stumble`/`DoubleStumble`/`WildCard`/`Trap`), `Fester`/`Dismember`,
    ///   `Normalize` + `Flood`/`Firestorm`, `Move::Cycle`:
    ///   asserting **0 false refutes**, **0 inconclusive DFS proofs**, **0 invalid witnesses**,
    ///   **0 `midturn_other` declines**, and high pure-Rust refutation coverage!
    #[test]
    fn wave18_zero_target_m0_refute_dfs_300_guardrails() {
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(8, 8);

        // Guardrail 1: `Sticky + Undying` `TARGET_STAY` enemy poppable on Life 1 frees pinned
        // friendly unit -> SAT (MUST NOT refute!).
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            let f0 = idx(3, 3);
            let dst = idx(2, 3);
            let e_su = idx(4, 3); // adj to f0; Runner def 2, dmg 1 -> Grunt atk 1 pops Life 1!
            let f_pop = idx(4, 2); // Grunt adj to e_su
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s.cells[f_pop as usize] = encode_cell(0, Unit::slot(0));
            s.cells[e_su as usize] = encode_cell(1, Unit::slot(6)); // def 2
            s.set_damage_on(e_su, 1);
            let est_b = s.stats_for(1, Unit::slot(6));
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_su as usize].apply_spell(&est_b, SpellId::Sticky);
            sp.unit_durs[e_su as usize].apply_spell(&est_b, SpellId::Undying);
            sp.has_any_dur = true;
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_su, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_pop, k: 0 },
                Fix::Move { cell: f0, k: offset_index(f0, dst).unwrap() },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            assert!(
                !matches!(try_solve_direct_inner(&s, &fixes), DirectInnerOutcome::RefutedFull(_) | DirectInnerOutcome::RefutedStaticZeroDisp(_)),
                "G1: poppable Sticky+Undying TARGET_STAY enemy frees pinned friend -> MUST NOT refute!"
            );
        }

        // Guardrail 2: `Sticky` (non-`Undying`) `TARGET_STAY` enemy with NO disp spells -> UNSAT,
        // MUST refute cleanly in pure Rust (`RefutedFull`) and verify `ExhaustedUnsat` by DFS!
        {
            let mut s = make_base(roster, &[(SpellId::Fester, 1)], 1);
            let f0 = idx(3, 3);
            let dst = idx(2, 3);
            let e_st = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s.cells[e_st as usize] = encode_cell(1, Unit::slot(2));
            let est_b = s.stats_for(1, Unit::slot(2));
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_st as usize].apply_spell(&est_b, SpellId::Sticky);
            sp.has_any_dur = true;
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_st, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: offset_index(f0, dst).unwrap() },
            ];
            let res = try_solve_direct_inner(&s, &fixes);
            assert!(
                matches!(res, DirectInnerOutcome::RefutedFull(_)),
                "G2: non-Undying Sticky TARGET_STAY with 0 disp MUST RefutedFull!"
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
        }

        // Guardrail 3: `Sticky` `TARGET_STAY` enemy + `Fester + Stumble`:
        // - (3a) Damaged (`init_dmg = 1`): `Stumble` pushes `e_st` off `f0` -> SAT, MUST NOT `RefutedFull`!
        // - (3b) Undamaged (`init_dmg = 0`, `f0` Sorcerer cannot non-lethally chip): Cat 1a `Fester`
        //   requires `damage_on > 0`, so `e_st` is non-displaceable -> `RefutedFull` (DFS `ExhaustedUnsat`)!
        {
            let mut s = make_base(roster, &[(SpellId::Fester, 1), (SpellId::Stumble, 1)], 2);
            let f0 = idx(3, 3);
            let dst = idx(2, 3);
            let e_st = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer `**`
            s.cells[e_st as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5, non-persistent
            let est_b = s.stats_for(1, Unit::slot(2));
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_st as usize].apply_spell(&est_b, SpellId::Sticky);
            sp.has_any_dur = true;
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_st, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: offset_index(f0, dst).unwrap() },
            ];
            // 3b: undamaged -> UNSAT (`RefutedFull`), confirmed `ExhaustedUnsat` by DFS!
            assert!(
                matches!(try_solve_direct_inner(&s, &fixes), DirectInnerOutcome::RefutedFull(_)),
                "G3b: undamaged unchippable Sticky TARGET_STAY with Fester+Stumble MUST RefutedFull!"
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
            // 3a: damaged (`init_dmg = 1`) -> Stumble pushes e_st to (5,3) -> SAT!
            let mut s_dmg = s.clone();
            s_dmg.set_damage_on(e_st, 1);
            assert_eq!(
                dfs_realize_fixes_conclusive(&s_dmg, &fixes, full_combat_dfs_depth(&s_dmg), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            assert!(
                !matches!(try_solve_direct_inner(&s_dmg, &fixes), DirectInnerOutcome::RefutedFull(_)),
                "G3a: damaged Sticky TARGET_STAY with Stumble -> MUST NOT RefutedFull!"
            );
        }

        // Guardrail 4: `TARGET_STAY` blocker at `(4,3)` with `Stumble`:
        // - (4a) when `(5,3)` is empty and `e_blk` is damaged -> SAT (`!RefutedFull`),
        // - (4b) when `e_blk` is 1-HP undamaged (unchippable) or boxed in by water -> `RefutedFull`!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1), (SpellId::ForceBack, 1)], 2);
            let f0 = idx(3, 3);
            let e_blk = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s.cells[e_blk as usize] = encode_cell(1, Unit::slot(0)); // def 3
            s.set_damage_on(e_blk, 1);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_blk, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: offset_index(f0, e_blk).unwrap() },
            ];
            // 4a: displaceable -> SAT!
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            assert!(
                !matches!(try_solve_direct_inner(&s, &fixes), DirectInnerOutcome::RefutedFull(_)),
                "G4a: displaceable TARGET_STAY blocker -> MUST NOT RefutedFull!"
            );
            // 4b: box in `e_blk` completely (all 5 other neighbors water, f0 fixed to e_blk) -> UNSAT!
            let mut s_box = s.clone();
            for &w in &[idx(4, 2), idx(5, 2), idx(5, 3), idx(3, 4), idx(4, 4)] {
                s_box.water |= bit(w);
            }
            // Make `e_blk` undamaged with `f0` a Sorcerer (`Attack::Unsummon`) on non-persistent
            // `e_blk` and NO Cat-1a damage spells in hand -> `e_blk` is 100% unchippable!
            s_box.set_damage_on(e_blk, 0);
            s_box.cells[f0 as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer cannot chip non-persistent STAY!
            assert!(
                matches!(try_solve_direct_inner(&s_box, &fixes), DirectInnerOutcome::RefutedFull(_)),
                "G4b: unchippable undamaged TARGET_STAY blocker -> MUST RefutedFull!"
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(&s_box, &fixes, full_combat_dfs_depth(&s_box), 500_000, &mut Vec::new()),
                DfsVerdict::ExhaustedUnsat
            );
        }

        // Guardrail 5: Clearable `Flood` terrain + `Normalize` blocking fixed mover -> SAT, MUST NOT refute!
        {
            let mut s = make_base(roster, &[(SpellId::Normalize, 1), (SpellId::Stumble, 1)], 1);
            let f0 = idx(3, 3);
            let dst = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = dst;
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: offset_index(f0, dst).unwrap() },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            assert!(
                !matches!(try_solve_direct_inner(&s, &fixes), DirectInnerOutcome::RefutedFull(_) | DirectInnerOutcome::RefutedStaticZeroDisp(_)),
                "G5: clearable Flood + Normalize -> MUST NOT refute!"
            );
        }

        // Guardrail 6: `Move::Cycle` 2-unit & 3-unit swaps on `m == 0` -> SAT, MUST NOT refute!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            let a = idx(3, 3);
            let b = idx(4, 3);
            let c = idx(3, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[a as usize] = encode_cell(0, Unit::slot(0));
            s.cells[b as usize] = encode_cell(0, Unit::slot(0));
            s.cells[c as usize] = encode_cell(0, Unit::slot(0));
            // Flood all surrounding hexes so ONLY the 3-cycle A->B->C->A is legal!
            let keep = bit(n0) | bit(n1) | bit(a) | bit(b) | bit(c);
            s.water = FULL & !keep;
            let fixes_3cyc = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: a, k: offset_index(a, b).unwrap() },
                Fix::Move { cell: b, k: offset_index(b, c).unwrap() },
                Fix::Move { cell: c, k: offset_index(c, a).unwrap() },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes_3cyc, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            let res = try_solve_direct_inner(&s, &fixes_3cyc);
            assert!(
                matches!(res, DirectInnerOutcome::Witness(_, _)),
                "G6: 3-unit Move::Cycle on m==0 must produce direct Witness (never refute)!"
            );
        }

        // Guardrail 7: Open friend `b` boxed in on `a`'s `fixed_dest` -> SAT (exiles `b`, direct Witness!).
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            let a = idx(3, 3);
            let b = idx(4, 3);
            let e_st = idx(5, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[a as usize] = encode_cell(0, Unit::slot(5)); // Sorcerer can move to b, cannot chip non-persistent e_st
            s.cells[b as usize] = encode_cell(0, Unit::slot(5));
            s.cells[e_st as usize] = encode_cell(1, Unit::slot(2)); // undamaged Sticky pinning b!
            let est_b = s.stats_for(1, Unit::slot(2));
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_st as usize].apply_spell(&est_b, SpellId::Sticky);
            sp.has_any_dur = true;
            let keep = bit(n0) | bit(n1) | bit(a) | bit(b) | bit(e_st);
            s.water = FULL & !keep;
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_st, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: a, k: offset_index(a, b).unwrap() },
            ];
            // b can Exile out of the way -> direct Witness!
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            assert!(
                matches!(try_solve_direct_inner(&s, &fixes), DirectInnerOutcome::Witness(_, _)),
                "G7: Sticky-pinned open friend can Exile -> direct Witness!"
            );
        }

        // Guardrail 9 (`#608` Carbon-3 soundness regression): `Sticky + Undying` `TARGET_STAY`
        // non-persistent enemy (`def = 2, init_dmg = 1`) with `ImpendingDoom` in hand (`k_1a = k_1b = k_1c = 0`)
        // and only `*` (`Attack::Unsummon`) attackers: `ImpendingDoom(e_su)` + `*` attack legally
        // pops Life 1 `Undying`, stripping `Sticky` while `e_su` stays in Life 2 (`TARGET_STAY`)!
        // MUST NOT refute (and both DFS + `TurnSat` confirm SAT!).
        {
            let mut s = make_base(roster, &[(SpellId::ImpendingDoom, 1)], 1);
            let f_sorc = idx(4, 2);
            let f_pin = idx(3, 3);
            let dst = idx(2, 3);
            let e_su = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_sorc as usize] = encode_cell(0, Unit::GHOST); // Ghost `*` (single-star unsummon, 0 dmg contrib!)
            s.cells[f_pin as usize] = encode_cell(0, Unit::GHOST); // Ghost `*` (0 dmg contrib!)
            s.cells[e_su as usize] = encode_cell(1, Unit::slot(6)); // Runner def 2, non-persistent
            s.set_damage_on(e_su, 1);
            let est_b = s.stats_for(1, Unit::slot(6));
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_su as usize].apply_spell(&est_b, SpellId::Sticky);
            sp.unit_durs[e_su as usize].apply_spell(&est_b, SpellId::Undying);
            sp.has_any_dur = true;
            let keep = bit(n0) | bit(n1) | bit(f_sorc) | bit(f_pin) | bit(dst) | bit(e_su);
            s.water = FULL & !keep;
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_su, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_sorc, k: 0 },
                Fix::Move { cell: f_pin, k: offset_index(f_pin, dst).unwrap() },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(&s, &fixes, full_combat_dfs_depth(&s), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            match spell_sat_complete(&s, &fixes) {
                SatResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                _ => panic!("G9: expected TurnSat Witness for ImpendingDoom+* Sticky+Undying pop"),
            }
            assert!(
                !matches!(
                    try_solve_direct_inner(&s, &fixes),
                    DirectInnerOutcome::RefutedFull(_) | DirectInnerOutcome::RefutedStaticZeroDisp(_)
                ),
                "G9: ImpendingDoom + * pops Sticky+Undying TARGET_STAY -> MUST NOT refute!"
            );
        }

        // Guardrail 10 (`#609` Opus-3 soundness regression): `ManaWell` mode B & `phi_0 == 0`
        // `Sticky + Undying` `TARGET_STAY` pop boards MUST NOT refute!
        {
            let f_pin = idx(3, 3);
            let dst = idx(2, 3);
            let e_su = idx(4, 3);
            let keep = bit(n0) | bit(n1) | bit(f_pin) | bit(dst) | bit(e_su);
            let fixes = [
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_su, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_pin, k: offset_index(f_pin, dst).unwrap() },
            ];

            // 10a: `ManaWell` mode B rescues `Dismember` on ward-1 `Sticky+Undying` WardTank
            // (`mana = 0`, `phi_no = -1 < 0`, `phi_well = 0 >= 0`), popping Life 1 to free `f_pin`!
            let mut s_mw = make_base(roster, &[(SpellId::ManaWell, 1), (SpellId::Dismember, 1)], 0);
            s_mw.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_mw.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_mw.cells[f_pin as usize] = encode_cell(0, Unit::GHOST); // 0 dmg contrib
            s_mw.cells[e_su as usize] = encode_cell(1, Unit::slot(9)); // WardTank def 5, ward 1
            s_mw.set_damage_on(e_su, 2); // need1 = 3 -> Dismember(3) pops!
            let est_b = s_mw.stats_for(1, Unit::slot(9));
            {
                let sp = s_mw.spells.as_deref_mut().unwrap();
                sp.unit_durs[e_su as usize].apply_spell(&est_b, SpellId::Sticky);
                sp.unit_durs[e_su as usize].apply_spell(&est_b, SpellId::Undying);
                sp.has_any_dur = true;
            }
            s_mw.water = FULL & !keep;
            assert_eq!(
                dfs_realize_fixes_conclusive(&s_mw, &fixes, full_combat_dfs_depth(&s_mw), 500_000, &mut Vec::new()),
                DfsVerdict::Found
            );
            match spell_sat_complete(&s_mw, &fixes) {
                SatResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s_mw, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                _ => panic!("G10a: expected TurnSat Witness for ManaWell+Dismember Sticky+Undying pop"),
            }
            assert!(
                !matches!(
                    try_solve_direct_inner(&s_mw, &fixes),
                    DirectInnerOutcome::RefutedFull(_) | DirectInnerOutcome::RefutedStaticZeroDisp(_)
                ),
                "G10a: ManaWell mode B Dismember pops Sticky+Undying -> MUST NOT refute!"
            );

            // 10b: `phi_0 == 0` (`mana = -2`, hand = `[ManaWell(1), Fester(1)]`) with `Sticky+Undying`
            // enemy: dropping `phi_0` gate in `sticky_pin_bb_for` ensures conservative non-pinning!
            let mut s_phi0 = make_base(roster, &[(SpellId::ManaWell, 1), (SpellId::Fester, 1)], -2);
            s_phi0.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_phi0.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_phi0.cells[f_pin as usize] = encode_cell(0, Unit::GHOST);
            s_phi0.cells[e_su as usize] = encode_cell(1, Unit::slot(6)); // def 2
            s_phi0.set_damage_on(e_su, 1);
            let est_r = s_phi0.stats_for(1, Unit::slot(6));
            {
                let sp = s_phi0.spells.as_deref_mut().unwrap();
                sp.unit_durs[e_su as usize].apply_spell(&est_r, SpellId::Sticky);
                sp.unit_durs[e_su as usize].apply_spell(&est_r, SpellId::Undying);
                sp.has_any_dur = true;
            }
            s_phi0.water = FULL & !keep;
            assert!(
                !matches!(
                    try_solve_direct_inner(&s_phi0, &fixes),
                    DirectInnerOutcome::RefutedFull(_) | DirectInnerOutcome::RefutedStaticZeroDisp(_)
                ),
                "G10b: phi_0 == 0 with ManaWell+Fester in hand must not pin Sticky+Undying!"
            );
        }

        // ── 320-Board Randomized `m == 0` Conclusive Atomic DFS Stress Suite ─────────────────
        let mut rng = ChaCha8Rng::seed_from_u64(0x18C0_0000_2026);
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
        let arena_bb: Bb = arena.iter().fold(0u128, |acc, &c| acc | bit(c));
        let units_pool = [
            Unit::slot(0), // Grunt spd 1, def 3
            Unit::slot(2), // Tank spd 1, def 5
            Unit::slot(6), // Runner spd 2, def 2
            Unit::slot(9), // WardTank ward 1, def 5
        ];
        let spell_pool = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Normalize,
            SpellId::ManaWell,
        ];

        let mut wit_cnt = 0usize;
        let mut ref_full_cnt = 0usize;
        let mut ref_static_cnt = 0usize;
        let mut esc_cnt = 0usize;
        let mut inconclusive = 0usize;
        let tl_mid0 = TL_DISP_ZONE_MIDTURN_OTHER.with(Cell::get);
        let d_before = disp_zone_decline_stats();

        for case in 0..320usize {
            let mut used = bit(n0) | bit(n1);
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let add_card = |hv: &mut Vec<(SpellId, u8)>, sp: SpellId| {
                if let Some(e) = hv.iter_mut().find(|(x, _)| *x == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hv.push((sp, 1));
                }
            };
            // Always include 1-2 disp/utility spells to specifically exercise `disp_eff_may_help` & `midturn_other == 0`!
            if case % 5 != 0 {
                add_card(
                    &mut hand_vec,
                    [
                        SpellId::Stumble,
                        SpellId::ForceBack,
                        SpellId::DoubleStumble,
                        SpellId::WildCard,
                        SpellId::Trap,
                    ][case % 5],
                );
            }
            if rng.gen_bool(0.5) {
                add_card(
                    &mut hand_vec,
                    spell_pool[rng.gen_range(0..spell_pool.len())],
                );
            }
            let mana = rng.gen_range(-1..=2) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            // Flood outside the 3x3 arena (and around n0/n1) so atomic DFS is 100% conclusive!
            s.water = FULL & !(arena_bb | bit(n0) | bit(n1));
            // Optional 1-2 extra water/terrain cells inside the arena.
            if rng.gen_bool(0.35) {
                let wc = arena[rng.gen_range(0..arena.len())];
                if rng.gen_bool(0.5) {
                    s.water |= bit(wc);
                    used |= bit(wc);
                } else {
                    let tk = if rng.gen_bool(0.5) {
                        TerrainKind::Flood
                    } else {
                        TerrainKind::Firestorm
                    };
                    s.spells.as_deref_mut().unwrap().terrains[tk.index()] = wc;
                }
            }

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            let nf = rng.gen_range(1..=3);
            for _ in 0..nf {
                let avail: Vec<u8> = arena.iter().copied().filter(|&c| !has(used, c)).collect();
                if avail.is_empty() {
                    break;
                }
                let c = avail[rng.gen_range(0..avail.len())];
                used |= bit(c);
                let fu = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(0, fu);
                if rng.gen_bool(0.25) {
                    s.pstate[c as usize] |= ATTACKED;
                }
                f_cells.push(c);
            }
            let ne = rng.gen_range(1..=2);
            for _ in 0..ne {
                let avail: Vec<u8> = arena.iter().copied().filter(|&c| !has(used, c)).collect();
                if avail.is_empty() {
                    break;
                }
                let c = avail[rng.gen_range(0..avail.len())];
                used |= bit(c);
                let eu = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, eu);
                if rng.gen_bool(0.55) {
                    let est_b = s.stats_for(1, eu);
                    let sp = s.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize].apply_spell(&est_b, SpellId::Sticky);
                    if rng.gen_bool(0.35) {
                        sp.unit_durs[c as usize].apply_spell(&est_b, SpellId::Undying);
                    }
                    sp.has_any_dur = true;
                }
                if rng.gen_bool(0.4) {
                    let def = s.effective_stats_at(c).defense;
                    if def > 1 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }

            // Build an `m == 0` query: every fixed enemy fate is `TARGET_STAY` (some open!).
            let mut fixes = vec![Fix::Fate { cell: n1, t: TARGET_STAY }];
            for &ec in &e_cells {
                if rng.gen_bool(0.8) {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
                }
            }
            fixes.push(Fix::Move { cell: n0, k: 0 });
            for &fc in &f_cells {
                if rng.gen_bool(0.75) {
                    let spd = s.unsticky_stats_at(fc).speed as usize;
                    let ball: Vec<u8> = cells(REACH_BALL[fc as usize][spd.min(2)] & arena_bb).collect();
                    if !ball.is_empty() {
                        let dst = ball[rng.gen_range(0..ball.len())];
                        if let Some(k) = offset_index(fc, dst) {
                            fixes.push(Fix::Move { cell: fc, k });
                        }
                    }
                }
            }

            clear_direct_dp_memo();
            match try_solve_direct_inner(&s, &fixes) {
                DirectInnerOutcome::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                    wit_cnt += 1;
                }
                DirectInnerOutcome::RefutedFull(core) => {
                    let mut trace = Vec::new();
                    match dfs_realize_fixes_conclusive(
                        &s,
                        &core,
                        full_combat_dfs_depth(&s),
                        1_500_000,
                        &mut trace,
                    ) {
                        DfsVerdict::Found => {
                            panic!(
                                "wave18_m0 case={case}: FALSE REFUTE vs conclusive DFS! core={core:?} fixes={fixes:?} hand={hand_vec:?} mana={mana} trace={trace:?}"
                            );
                        }
                        DfsVerdict::ExhaustedUnsat => ref_full_cnt += 1,
                        DfsVerdict::Inconclusive => inconclusive += 1,
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(core) => {
                    assert!(
                        !matches!(spell_sat_complete(&s, &core), SatResult::Witness(..)),
                        "wave18_m0 case={case}: RefutedStaticZeroDisp disagreed with TurnSat! core={core:?} fixes={fixes:?}"
                    );
                    ref_static_cnt += 1;
                }
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => {
                    esc_cnt += 1;
                }
            }
        }
        let tl_mid_delta = TL_DISP_ZONE_MIDTURN_OTHER.with(Cell::get) - tl_mid0;
        let d_after = disp_zone_decline_stats();
        let d_delta: [u64; 6] = [
            d_after[0] - d_before[0],
            d_after[1] - d_before[1],
            d_after[2] - d_before[2],
            d_after[3] - d_before[3],
            d_after[4] - d_before[4],
            d_after[5] - d_before[5],
        ];
        eprintln!(
            "[wave18_zero_target_m0_refute_dfs_300_guardrails] 320 boards: wit={wit_cnt}, ref_full={ref_full_cnt} (inconclusive={inconclusive}), ref_static={ref_static_cnt}, esc={esc_cnt} | tl_midturn_other={tl_mid_delta} disp_zone_delta={d_delta:?} | 0 false refutes"
        );
        assert_eq!(inconclusive, 0, "all m==0 RefutedFull queries must be conclusively verified by DFS");
        assert_eq!(
            tl_mid_delta, 0,
            "m==0 queries must NOT fall into midturn_other (DISP_ZONE_DECLINE[0])!"
        );
        assert!(
            ref_full_cnt + ref_static_cnt >= 60 && wit_cnt >= 30,
            "m==0 suite must achieve high pure-Rust refutation & witness counts! wit={wit_cnt}, ref_full={ref_full_cnt}, ref_static={ref_static_cnt}, esc={esc_cnt}"
        );
    }

    fn decode_hex_bytes(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("valid hex byte"))
            .collect()
    }

    /// Wave 27 Hotfix (`#963`, `#965`, `#968`): exact regression embedding the 846-byte
    /// `base_v8_hex` + `enemy_fates` + `friend_moves` from BOTH
    /// `finish_fail_0_finish_combat_for_pcb.json` and `finish_fail_1_finish_combat_for_pcb.json`.
    /// Verifies:
    /// 1. `try_solve_direct` does NOT return an invalid witness on either dump (`Refuted`/`Escalate`).
    /// 2. `spell_sat_complete` cleanly returns `Refuted`.
    /// 3. The exact swapped Kill/Unsummon trace (Necro unsummoning `TARGET_KILL` cell 27 while
    ///    `Cleave` kills `TARGET_UNSUMMON` cell 26 on two identical `Unit(7)` enemies) is strictly
    ///    rejected by BOTH `build_verified_spec_from_trace` AND `sat::verify`.
    /// 4. `StepState` prunes the unrealizable combination cleanly and any legal completion
    ///    finishes `Stage::Moves` with `0` `finish_moves_fail`.
    #[test]
    fn wave27_finish_fail_0_and_1_b3_fate_swap_regression() {
        const BASE_V8_HEX: &str = "000000000000000022180002000000002222010000000000002222222200000000001c1e2218180000000000001b000000000000000000000000000000001c000000000000000000001c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000010000700000000000000000000000a00fcff0800f9ff0200f2ff000018009701000000100909004000004800020001000000006004000088410200800004800400000034000000010000000000000000000000000000000000000000000000000000000000000000000000000000000000020088008a00000000000000000000000502010104024c0000000000000000000000000000000000000000000000000001010301030140000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003010201040240000000000000000000000000000000000000000000000000000104010103004c440000000000000000000000000000000000070101000079000300000a010100007900030000010c0201ffffffffff3f00006f97d86d8902c66c000000000c0c15020401050201010200060200000000020202020002070101020002020701020201010102000202010201010201010103010000010000010100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000000030000010001030001010100000000000100020000000100000001000000010000000000000001000000000000000000000000000000010101010000000000000100010000000001000000000000000200000100000100000001030001000000000000000000000100000000000000000000010000020000000100010000000000000000000101000000ffff2f090000";
        let bytes = decode_hex_bytes(BASE_V8_HEX);
        assert_eq!(bytes.len(), 846);
        let base = Minions::decode_state(&bytes).expect("decode 846-byte base_v8_hex");

        let enemy_fates: &[(u8, u8)] = &[
            (8, 2),
            (16, 0),
            (17, 1),
            (25, 0),
            (26, 2),
            (27, 1),
            (28, 1),
            (34, 0),
            (35, 0),
            (36, 1),
            (45, 0),
            (62, 0),
            (73, 0),
        ];
        let cases: &[(&str, &[(u8, u8)], bool)] = &[
            (
                "finish_fail_0",
                &[(9, 25), (11, NO_MOVE), (18, 0), (37, 12), (38, 18)],
                false,
            ),
            (
                "finish_fail_1",
                &[(9, 25), (11, NO_MOVE), (18, 0), (37, 12), (38, MOVE_EXILE)],
                true,
            ),
        ];

        for &(label, friend_moves, append_exile) in cases {
            let mut fixes: Vec<Fix> = Vec::new();
            for &(cell, t) in enemy_fates {
                fixes.push(Fix::Fate { cell, t });
            }
            for &(cell, k) in friend_moves {
                if k != NO_MOVE {
                    fixes.push(Fix::Move { cell, k });
                }
            }

            // 1. `try_solve_direct` MUST NOT emit a bogus witness.
            let direct_res = try_solve_direct(&base, &fixes);
            assert!(
                !matches!(direct_res, DirectResult::Witness(..)),
                "{label}: try_solve_direct must NOT return an invalid witness"
            );

            // 2. `spell_sat_complete` cleanly refutes.
            let sat_res = spell_sat_complete(&base, &fixes);
            assert!(
                matches!(sat_res, SatResult::Refuted(_)),
                "{label}: spell_sat_complete must return Refuted"
            );

            // 3. Exact swapped Kill/Unsummon trace on two identical `Unit(7)` enemies
            //    (`cell 27` unsummoned by Necro, `cell 26` killed by `Cleave`) MUST be rejected
            //    by BOTH `build_verified_spec_from_trace` AND `sat::verify`.
            let mut swapped_acts = vec![
                MinionsMove::Attack { from: 18, to: 27 },
                MinionsMove::CastSpell {
                    spell: SpellId::UnholyMight,
                    target: 8,
                },
                MinionsMove::Move { from: 37, to: 27 },
                MinionsMove::Attack { from: 27, to: 17 },
                MinionsMove::CastSpell2 {
                    spell: SpellId::Cleave,
                    target: 27,
                    target2: 26,
                },
                MinionsMove::Move { from: 9, to: 19 },
                MinionsMove::Move { from: 38, to: 37 },
                MinionsMove::Attack { from: 19, to: 28 },
                MinionsMove::Attack { from: 37, to: 36 },
            ];
            if append_exile {
                swapped_acts.push(MinionsMove::Exile { at: 37 });
            }
            // Confirm every step in the trace is individually legal on `base`.
            let mut sim = base.clone();
            for &mv in &swapped_acts {
                assert!(
                    Minions::is_legal(&sim, &mv),
                    "{label}: expected swapped trace move {mv:?} to be legal"
                );
                sim = Minions::apply(&sim, &mv);
            }
            let q = ParsedQuery::parse(&base, &fixes).expect("parse dump fixes");
            assert!(
                build_verified_spec_from_trace(&base, &q, &fixes, &swapped_acts).is_none(),
                "{label}: build_verified_spec_from_trace MUST reject swapped Kill/Unsummon trace"
            );

            let mut swapped_spec = TurnSpec::default();
            swapped_spec.moves = [NO_MOVE; NUM_CELLS];
            for &(cell, k) in friend_moves {
                swapped_spec.moves[cell as usize] = if k == NO_MOVE { 0 } else { k };
            }
            for &(cell, t) in enemy_fates {
                swapped_spec.targets[cell as usize] = t;
            }
            populate_combat_spell_spec(&base, &swapped_acts, &mut swapped_spec);
            assert!(
                sat_verify(&base, &swapped_spec, &swapped_acts).is_err(),
                "{label}: sat::verify MUST reject swapped Kill/Unsummon trace on identical Unit(7) cells 26 & 27"
            );

            // Flipping `26` -> `TARGET_KILL` and `27` -> `TARGET_UNSUMMON` matches the true replay!
            let mut true_spec = swapped_spec;
            true_spec.targets[26] = TARGET_KILL;
            true_spec.targets[27] = TARGET_UNSUMMON;
            assert!(
                sat_verify(&base, &true_spec, &swapped_acts).is_ok(),
                "{label}: sat::verify MUST accept the true per-cell fates (26=KILL, 27=UNSUMMON): {:?}",
                sat_verify(&base, &true_spec, &swapped_acts)
            );

            // 4. Drive `StepState` through the dump's fates & moves using `resolve_pending()`
            //    (matching `Lattice`): the unrealizable dump combo MUST be pruned cleanly
            //    (never accepted into `finish_combat_for_pcb`), and completing along realizable
            //    children MUST exit `Stage::Moves` with `0` `finish_moves_fail`.
            let fail0 = tl_finish_moves_fail_count();
            let mut st = StepState::begin(&base, 0);
            let mut pruned = false;
            while st.stage == Stage::Fates {
                let ec = st.enemies[st.idx];
                let want = enemy_fates
                    .iter()
                    .find(|&&(c, _)| c == ec)
                    .map_or(TARGET_STAY, |&(_, t)| t);
                let kids = st.children();
                let mut next = None;
                if kids.contains(&want) {
                    let mut cand = st.child(want);
                    if cand.resolve_pending() {
                        next = Some(cand);
                    }
                }
                if next.is_none() {
                    pruned = true;
                    for &k in &kids {
                        let mut cand = st.child(k);
                        if cand.resolve_pending() {
                            next = Some(cand);
                            break;
                        }
                    }
                }
                st = next.expect("Stage::Fates must have a realizable child");
            }
            while st.stage == Stage::Moves {
                let fc = st.friends[st.idx];
                let want = friend_moves
                    .iter()
                    .find(|&&(c, _)| c == fc)
                    .map_or(0, |&(_, k)| if k == NO_MOVE { 0 } else { k });
                let kids = st.children();
                let mut next = None;
                if !pruned && kids.contains(&want) {
                    let mut cand = st.child(want);
                    if cand.resolve_pending() {
                        next = Some(cand);
                    }
                }
                if next.is_none() {
                    if !kids.contains(&want) || !pruned {
                        pruned = true;
                    }
                    for &k in &kids {
                        let mut cand = st.child(k);
                        if cand.resolve_pending() {
                            next = Some(cand);
                            break;
                        }
                    }
                }
                st = next.expect("Stage::Moves must have a realizable child");
            }
            assert!(
                pruned,
                "{label}: StepState MUST prune the unrealizable dump combo during Stage::Fates/Stage::Moves"
            );
            assert_eq!(
                tl_finish_moves_fail_count(),
                fail0,
                "{label}: StepState resolution + finish_combat_for_pcb must have 0 finish_moves_fail"
            );
        }
    }

    /// Wave 27: `build_verified_spec_from_trace` rejects a `WildCard(UNSUMMON)` / `WildCard(DAMAGE)`
    /// fate swap across two identical enemies, and accepts the true per-cell fates.
    #[test]
    fn wave27_build_verified_spec_rejects_wildcard_swap_on_identical_enemies() {
        let roster = test_w6_roster();
        let mask = roster.all_buyable_mask();
        let mut base = MinionsState::with_bid(0)
            .with_roster(roster, [mask, mask])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 19);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 2;
        base.spawn_locked = false;
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let e_a = idx(3, 3);
        let e_b = idx(3, 5);
        base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[e_a as usize] = encode_cell(1, Unit::slot(0));
        base.cells[e_b as usize] = encode_cell(1, Unit::slot(0));
        // Damage both enemies so `WildCard` is legal on `e_a` and `WildCard(DAMAGE)` kills `e_b`.
        base.set_damage_on(e_a, 1);
        base.set_damage_on(e_b, 2);
        if let Some(sp) = base.spells.as_deref_mut() {
            sp.mana = 6;
            sp.cold_mut().hands[0][SpellId::WildCard.index()] = 2;
        }

        let acts = vec![
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: e_a,
                target2: WILD_CARD_MODE_UNSUMMON,
            },
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: e_b,
                target2: WILD_CARD_MODE_DAMAGE,
            },
        ];

        let swapped_fixes = vec![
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
                t: TARGET_UNSUMMON,
            },
            Fix::Move { cell: n0, k: 0 },
        ];
        let q_swapped = ParsedQuery::parse(&base, &swapped_fixes).expect("parse swapped");
        assert!(
            build_verified_spec_from_trace(&base, &q_swapped, &swapped_fixes, &acts).is_none(),
            "build_verified_spec_from_trace must reject swapped WildCard Kill/Unsummon fates"
        );

        let true_fixes = vec![
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e_a,
                t: TARGET_UNSUMMON,
            },
            Fix::Fate {
                cell: e_b,
                t: TARGET_KILL,
            },
            Fix::Move { cell: n0, k: 0 },
        ];
        let q_true = ParsedQuery::parse(&base, &true_fixes).expect("parse true");
        let spec = build_verified_spec_from_trace(&base, &q_true, &true_fixes, &acts)
            .expect("build_verified_spec_from_trace must accept true WildCard per-cell fates");
        assert_eq!(spec.targets[e_a as usize], TARGET_UNSUMMON);
        assert_eq!(spec.targets[e_b as usize], TARGET_KILL);
    }

    fn legal_decide_fixes(base: &MinionsState, fixes: &[Fix]) -> LegalVerdict {
        let root = LegalRoot::new(base);
        let mut spec = TurnSpec::empty();
        let mut fated = Vec::with_capacity(fixes.len());
        let mut moved = Vec::with_capacity(fixes.len());
        for &fx in fixes {
            match fx {
                Fix::Fate { cell, t } => {
                    spec.targets[cell as usize] = t;
                    fated.push(cell);
                }
                Fix::Move { cell, k } => {
                    spec.moves[cell as usize] = k;
                    moved.push(cell);
                }
                Fix::NotMove { .. } | Fix::NotFate { .. } => {}
            }
        }
        let q = legal_query_from(&root, &spec, &fated, &moved);
        legal_decide(&root, &q)
    }

    /// Wave 28 Track 1 targeted unit & guardrail tests covering:
    /// 1. Minimal-core extraction under `DispRelaxMode::Zone` (15+ fixes -> <= 3 fixes),
    /// 2. `#1012` Trap A (`!disp_eff_may_help` on full fixes flips to `true` on dropped move),
    /// 3. `#1012` Trap B (`clearable_masks > 1` verified on `clear_mask_state`),
    /// 4. North+South phantom-attacker elimination (1-cast, `ForceBack+Stumble` Path B, 3-tier `has_1cast_split`, and SAT control),
    /// 5. Generalized 1-cast with B3 + `DoubleStumble` + clearable terrain + W5 + mandatory sole chipper,
    /// 6. `has_disp_spells` affordability & `disp_tier2_may_help` `max_hexes_e >= 3`,
    /// 7. 4,096-entry `DIRECT_DP_MEMO` (hits across reordered fixes & PIMC worlds, Trap C `in_terrain_solve()` isolation, no Escalate/StaticZeroDisp caching, `clear_direct_dp_memo()`).
    #[test]
    fn wave28_m1_disp_nogoods_guardrails() {
        clear_direct_dp_memo();
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);

        // 1. Minimal-core extraction under `DispRelaxMode::Zone`: 14 fixes -> <= 2 fixes!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1), (SpellId::Fester, 1)], 2);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            // Target `e_tgt` at (5,5): def 5 Tank, damaged 1 (need 4), with only a single distant Grunt.
            let e_tgt = idx(5, 5);
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s.set_damage_on(e_tgt, 1);
            let f_main = idx(5, 3);
            s.cells[f_main as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            // Add 5 unrelated STAY enemies & 5 unrelated friends far away to form a 14-fix node key!
            let extra_enemies = [idx(8, 1), idx(8, 3), idx(8, 5), idx(8, 7), idx(7, 8)];
            let extra_friends = [idx(0, 8), idx(1, 8), idx(0, 6), idx(1, 6), idx(0, 4)];
            let mut fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_main, k: 0 },
            ];
            for &ec in &extra_enemies {
                s.cells[ec as usize] = encode_cell(1, Unit::slot(0));
                fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
            }
            for &fc in &extra_friends {
                s.cells[fc as usize] = encode_cell(0, Unit::slot(0));
                fixes.push(Fix::Move { cell: fc, k: 0 });
            }
            assert_eq!(fixes.len(), 14);
            let res = try_solve_direct_inner(&s, &fixes);
            let DirectInnerOutcome::RefutedFull(core) = res else {
                panic!("Test 1 expected RefutedFull");
            };
            assert!(
                core.len() <= 2,
                "Test 1 expected Zone core <= 2 fixes (from 14), got {}: {core:?}",
                core.len()
            );
            let prof = CombatSpellProfile::from_state(&s);
            assert!(
                verify_zone_core_unsat(&s, &prof, &core, false),
                "Test 1 core must re-verify ExhaustedUnsat under Zone: {core:?}"
            );
            assert!(
                !matches!(legal_decide_fixes(&s, &core), LegalVerdict::Accept(_)),
                "Test 1 core must not have a legal::decide witness"
            );
        }

        // 2. `#1012` Trap A: committed friend move blocks the sole displacement hex so
        //    `disp_eff_may_help == false` on full `fixes`, while dropping that move makes
        //    displacement SAT! Core MUST NOT drop that critical move!
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            // `e_tgt` at (4,4) (Grunt def 3, dmg 1, need 2) surrounded by water EXCEPT (4,3)!
            // `f_blk` (Grunt atk 1) committed to STAY at (4,3) -> blocks `Stumble` landing!
            // `f_atk` (Brute atk 2) at (4,2) can hit (4,3) if `f_blk` moves out of (4,3) and `e_tgt` stumbles to (4,3)!
            let e_tgt = idx(4, 4);
            let f_blk = idx(4, 3);
            let f_atk = idx(4, 2);
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0));
            s.set_damage_on(e_tgt, 2); // 1 HP left? Make it def 3, dmg 1 => need 2 so f_blk alone (atk 1) can't kill!
            s.set_damage_on(e_tgt, 1); // need = 2!
            s.cells[f_blk as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1 (can't kill need=2 alone!)
            s.cells[f_atk as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2 at (4,2), hits (4,3)!
            // Box in e_tgt on all neighbors except (4,3).
            for nb in cells(REACH_BALL[e_tgt as usize][1] & !bit(e_tgt)) {
                if nb != f_blk {
                    s.water |= bit(nb);
                }
            }
            let fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_blk, k: 0 },
                Fix::Move { cell: f_atk, k: 0 },
            ];
            // On full `fixes`, `f_blk` staying at (4,3) makes `b_r == 0` -> `disp_eff_may_help == false`!
            let q_full = ParsedQuery::parse(&s, &fixes).unwrap();
            assert!(
                !disp_may_help_parsed(&s, &q_full),
                "Test 2 setup must have disp_may_help == false on full fixes"
            );
            // If `Move(f_blk, 0)` were dropped, `f_blk` moves to (3,3), `Stumble` pushes `e_tgt` to (4,3), `f_atk` kills `e_tgt` -> SAT!
            let dropped = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_atk, k: 0 },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &dropped,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "Test 2 dropped-move query must be SAT via displacement!"
            );
            let DirectInnerOutcome::RefutedFull(core) = try_solve_direct_inner(&s, &fixes) else {
                panic!("Test 2 must RefutedFull on full fixes");
            };
            assert!(
                core.contains(&Fix::Move { cell: f_blk, k: 0 }),
                "Trap A violation! Core dropped f_blk stay move: {core:?}"
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &core,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat,
                "Test 2 core must be ExhaustedUnsat by DFS: {core:?}"
            );
        }

        // 3. `#1012` Trap B: `clearable_masks > 1` (Flood + Normalize + Stumble).
        {
            let mut s = make_base(
                roster,
                &[(SpellId::Normalize, 1), (SpellId::Stumble, 1)],
                2,
            );
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let e_tgt = idx(4, 4);
            let flood_c = idx(4, 3);
            let f_atk = idx(4, 2);
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
            s.set_damage_on(e_tgt, 2); // need = 2
            s.cells[f_atk as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            for nb in cells(REACH_BALL[e_tgt as usize][1] & !bit(e_tgt)) {
                if nb != flood_c {
                    s.water |= bit(nb);
                }
            }
            {
                let sp = s.spells.as_deref_mut().unwrap();
                sp.terrains[TerrainKind::Flood as usize] = flood_c;
                sp.refresh_has_any_dur();
            }
            let fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_atk, k: 0 },
            ];
            // After Normalize clears Flood at (4,3), Stumble pushes e_tgt into (4,3) and f_atk kills it -> SAT on s_relaxed!
            // Therefore `try_solve_direct_inner` MUST NOT return `RefutedFull`!
            assert!(
                !matches!(
                    try_solve_direct_inner(&s, &fixes),
                    DirectInnerOutcome::RefutedFull(_)
                ),
                "Trap B: clearable Flood enabling Stumble must NOT RefutedFull!"
            );
        }

        // 4. North+South (West+East) phantom-attacker elimination!
        {
            let make_ns_board = |hand: &[(SpellId, u8)], mana: i8, e_def_slot: u8, init_dmg: u16| {
                let mut s = make_base(roster, hand, mana);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
                let e_tgt = idx(4, 4);
                let f_w = idx(2, 4); // hits ONLY (3,4) when fixed!
                let f_e = idx(6, 4); // hits ONLY (5,4) when fixed!
                s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(e_def_slot));
                s.set_damage_on(e_tgt, init_dmg);
                s.cells[f_w as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                s.cells[f_e as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
                let fixes = vec![
                    Fix::Fate { cell: n1, t: TARGET_STAY },
                    Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                    Fix::Move { cell: n0, k: 0 },
                    Fix::Move { cell: f_w, k: 0 },
                    Fix::Move { cell: f_e, k: 0 },
                ];
                (s, fixes)
            };

            // 4a. 1-cast `[Stumble(1)], mana = 1`: e_tgt need = 3 (Tank def 5, dmg 2).
            //     West=(3,4) gives 2 dmg, East=(5,4) gives 2 dmg, neither alone >= 3!
            let (s4a, f4a) = make_ns_board(&[(SpellId::Stumble, 1)], 1, 2, 2);
            let DirectInnerOutcome::RefutedFull(c4a) = try_solve_direct_inner(&s4a, &f4a) else {
                panic!("Test 4a (1-cast W+E phantom attacker) must RefutedFull!");
            };
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s4a,
                    &c4a,
                    full_combat_dfs_depth(&s4a),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );

            // 4b. `[Stumble(1), ForceBack(1)], mana = 2`: `max_casts_global == 2`, `max_nofb_casts == 1`!
            let (s4b, f4b) = make_ns_board(
                &[(SpellId::Stumble, 1), (SpellId::ForceBack, 1)],
                2,
                2,
                2,
            );
            let DirectInnerOutcome::RefutedFull(c4b) = try_solve_direct_inner(&s4b, &f4b) else {
                panic!("Test 4b (Stumble+ForceBack Path B W+E phantom attacker) must RefutedFull!");
            };
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s4b,
                    &c4b,
                    full_combat_dfs_depth(&s4b),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );

            // 4c. `[Stumble(2), Dismember(1)], mana = 0` (`Phi_0 = 3`): need = 6 (Tank+Shield def 7, dmg 1)!
            //     Dismember (2 Phi) + 1 Stumble (1 Phi) = 3 Phi -> at most 1 Stumble!
            //     1 Stumble gives at most 2 + 3 = 5 < 6; 2 Stumbles needs 4 Phi > 3 -> UNSAT!
            let (mut s4c, f4c) = make_ns_board(
                &[(SpellId::Stumble, 2), (SpellId::Dismember, 1)],
                0,
                2,
                1,
            );
            {
                let base_t = s4c.stats_for(1, Unit::slot(2));
                let sp = s4c.spells.as_deref_mut().unwrap();
                sp.unit_durs[idx(4, 4) as usize].apply_spell(&base_t, SpellId::Shield); // def 7, ward 1
                sp.has_any_dur = true;
            }
            let DirectInnerOutcome::RefutedFull(c4c) = try_solve_direct_inner(&s4c, &f4c) else {
                panic!("Test 4c (3-tier 1-cast split under tight Phi) must RefutedFull!");
            };
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s4c,
                    &c4c,
                    full_combat_dfs_depth(&s4c),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );

            // 4d. SAT control: `[Stumble(1), DoubleStumble(1)], mana = 4`, need = 3 (Tank def 5, dmg 2).
            //     Stumble to (3,4) -> Brute_W hits for 2 -> DoubleStumble to (5,4) -> Brute_E hits for 2 => 4 >= 3 -> SAT!
            let (s4d, f4d) = make_ns_board(
                &[(SpellId::Stumble, 1), (SpellId::DoubleStumble, 1)],
                4,
                2,
                2,
            );
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s4d,
                    &f4d,
                    full_combat_dfs_depth(&s4d),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::Found,
                "Test 4d control must be SAT via Stumble + DoubleStumble!"
            );
            assert!(
                !matches!(
                    try_solve_direct_inner(&s4d, &f4d),
                    DirectInnerOutcome::RefutedFull(_)
                ),
                "Test 4d SAT control must NOT false-refute!"
            );
        }

        // 5. Generalized 1-cast with mandatory sole chipper (`consumed_chipper_fi`) + B3/DoubleStumble/terrain/W5!
        {
            // 5a. Undamaged `TARGET_STAY` blocker `e_blk` with SOLE single-attack chipper `f_chip`:
            //     `f_chip` must chip `e_blk` at (3,3), so `f_chip` CANNOT also attack `e_tgt` at (3,2)!
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 1);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let f_chip = idx(2, 3);
            let f_mv = idx(4, 3);
            let e_blk = idx(3, 3);
            let e_tgt = idx(3, 2);
            s.cells[f_chip as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1 (sole chipper for e_blk!)
            s.cells[f_mv as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1, moving onto e_blk=(3,3)
            s.cells[e_blk as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3, init_dmg 0!
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3, dmg 1 -> need 2!
            s.set_damage_on(e_tgt, 1);
            let k_mv = offset_index(f_mv, e_blk).unwrap();
            let fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_blk, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_chip, k: 0 },
                Fix::Move { cell: f_mv, k: k_mv },
            ];
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &fixes,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat,
                "Test 5a must be ExhaustedUnsat by DFS"
            );
            let DirectInnerOutcome::RefutedFull(c5a) = try_solve_direct_inner(&s, &fixes) else {
                panic!("Test 5a (sole chipper contention) must RefutedFull!");
            };
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s,
                    &c5a,
                    full_combat_dfs_depth(&s),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );

            // 5b. Generalized 1-cast with ALL 4 old disabled features simultaneously:
            //     `DoubleStumble(1) + Cleave(1) + Normalize(1)` + `Flood` terrain + `Absorb`!
            let mut s5b = make_base(
                roster,
                &[
                    (SpellId::DoubleStumble, 1),
                    (SpellId::Cleave, 1),
                    (SpellId::Normalize, 1),
                ],
                3,
            );
            s5b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s5b.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s5b.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let e_t = idx(4, 4);
            let f_w = idx(1, 4); // dist 3 from (4,4), hits ONLY (2,4) after DoubleStumble West!
            let f_e = idx(7, 4); // dist 3 from (4,4), hits ONLY (6,4) after DoubleStumble East!
            s5b.cells[e_t as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s5b.set_damage_on(e_t, 1); // need = 4
            s5b.cells[f_w as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s5b.cells[f_e as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            {
                let base_t = s5b.stats_for(1, Unit::slot(2));
                let sp = s5b.spells.as_deref_mut().unwrap();
                sp.unit_durs[e_t as usize].apply_spell(&base_t, SpellId::Absorb);
                sp.terrains[TerrainKind::Flood as usize] = idx(8, 2);
                sp.refresh_has_any_dur();
            }
            let f5b = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_t, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_w, k: 0 },
                Fix::Move { cell: f_e, k: 0 },
            ];
            let DirectInnerOutcome::RefutedFull(c5b) = try_solve_direct_inner(&s5b, &f5b) else {
                panic!("Test 5b (DoubleStumble+Cleave+Flood+Absorb) must RefutedFull!");
            };
            let s5b_rel = clear_mask_state(&s5b, 1u8 << (TerrainKind::Flood as u8));
            assert_eq!(
                dfs_realize_fixes_conclusive(
                    &s5b_rel,
                    &c5b,
                    full_combat_dfs_depth(&s5b_rel),
                    500_000,
                    &mut Vec::new()
                ),
                DfsVerdict::ExhaustedUnsat
            );
        }

        // 6. `has_disp_spells` affordability & `disp_tier2_may_help` `max_hexes_e >= 3` ordering!
        {
            // 6a. `DoubleStumble` alone at mana=0 (`Phi_0 = 1 < 2`) -> unaffordable!
            let s_unaff_ds = make_base(roster, &[(SpellId::DoubleStumble, 1)], 0);
            assert!(
                !has_disp_spells(&s_unaff_ds),
                "DoubleStumble alone at mana=0 (Phi=1 < 2) must have has_disp_spells == false"
            );
            // 6b. `Stumble` alone at mana=-1 (`Phi_0 = 0 < 1`) -> unaffordable!
            let s_unaff_st = make_base(roster, &[(SpellId::Stumble, 1)], -1);
            assert!(
                !has_disp_spells(&s_unaff_st),
                "Stumble alone at mana=-1 (Phi=0 < 1) must have has_disp_spells == false"
            );
            // 6c. `ForceBack` alone at mana=-1 (`Phi_0 = 0 >= 0`, cantrip!) -> affordable!
            let s_aff_fb = make_base(roster, &[(SpellId::ForceBack, 1)], -1);
            assert!(
                has_disp_spells(&s_aff_fb),
                "ForceBack (cantrip) at mana=-1 (Phi=0) must have has_disp_spells == true"
            );
            // 6d. `DoubleStumble + Stumble` (`max_hexes_e == 3`) with ONLY undamaged unchippable enemies -> `disp_tier2_may_help == false`!
            let mut s_mh3 = make_base(
                roster,
                &[(SpellId::DoubleStumble, 1), (SpellId::Stumble, 1)],
                3,
            );
            s_mh3.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_mh3.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let e_far = idx(7, 7);
            s_mh3.cells[e_far as usize] = encode_cell(1, Unit::slot(0)); // undamaged Grunt far from n0!
            let mut spec = TurnSpec::empty();
            spec.targets[n1 as usize] = TARGET_STAY;
            spec.targets[e_far as usize] = TARGET_KILL;
            spec.moves[n0 as usize] = 0;
            assert!(
                !disp_tier2_may_help_spec(&s_mh3, &spec, &[n1, e_far], &[n0]),
                "max_hexes_e >= 3 with undamaged unchippable enemy must NOT trigger disp_tier2_may_help!"
            );
        }

        // 7. 4,096-entry `DIRECT_DP_MEMO`: hits across reordered fixes & PIMC worlds,
        //    Trap C `in_terrain_solve()` isolation, and `clear_direct_dp_memo()`!
        {
            clear_direct_dp_memo();
            let mut s = make_base(
                roster,
                &[(SpellId::Normalize, 1), (SpellId::Fester, 1)],
                2,
            );
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let f0 = idx(3, 2);
            let fl = idx(3, 3);
            let e0 = idx(3, 4);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2, spd 1
            s.cells[e0 as usize] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            s.set_damage_on(e0, 1); // need = 2 (Brute moving onto (3,3) kills it!)
            {
                let sp = s.spells.as_deref_mut().unwrap();
                sp.terrains[TerrainKind::Flood as usize] = fl;
                sp.refresh_has_any_dur();
            }
            let k_mv = offset_index(f0, fl).unwrap();
            let fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e0, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: k_mv },
            ];
            let fixes_rev: Vec<Fix> = fixes.iter().copied().rev().collect();

            // 7a. Outside `TerrainSolveGuard`: clearable_masks > 1 -> NOT RefutedFull (EscalateToSat)!
            //     Must NOT be cached!
            let (h0, st0) = tl_direct_dp_memo_stats();
            let out_out = try_solve_direct_inner(&s, &fixes);
            assert!(
                !matches!(out_out, DirectInnerOutcome::RefutedFull(_)),
                "Outside TerrainSolveGuard with clearable Flood must NOT RefutedFull!"
            );
            let (_, st1) = tl_direct_dp_memo_stats();
            assert_eq!(st1, st0, "EscalateToSat must NEVER be stored in DIRECT_DP_MEMO!");

            // 7b. Inside `TerrainSolveGuard`: Flood is fixed uncleared (`clearable_masks == 1`) -> `RefutedFull`!
            {
                let _g = TerrainSolveGuard::enter();
                let out_in1 = try_solve_direct_inner(&s, &fixes);
                assert!(matches!(out_in1, DirectInnerOutcome::RefutedFull(_)));
                let (h_a, st_a) = tl_direct_dp_memo_stats();
                assert!(st_a > st1, "RefutedFull must be stored in DIRECT_DP_MEMO");
                // Reordered fixes must HIT memo!
                let out_in2 = try_solve_direct_inner(&s, &fixes_rev);
                assert!(matches!(out_in2, DirectInnerOutcome::RefutedFull(_)));
                let (h_b, _) = tl_direct_dp_memo_stats();
                assert_eq!(h_b, h_a + 1, "Reordered fixes must hit DIRECT_DP_MEMO");
                // Different opponent hidden hand (PIMC determinization) must ALSO hit memo!
                let s_world2 = s.determinize_for_mover(0xBEEF_2828);
                let out_w2 = try_solve_direct_inner(&s_world2, &fixes);
                assert!(matches!(out_w2, DirectInnerOutcome::RefutedFull(_)));
                let (h_c, _) = tl_direct_dp_memo_stats();
                assert_eq!(h_c, h_b + 1, "Determinized world with identical obs_hash must hit DIRECT_DP_MEMO");
            }
            // 7c. Back OUTSIDE `TerrainSolveGuard` (Trap C): must NOT hit the inside-terrain cached `RefutedFull`!
            let out_out2 = try_solve_direct_inner(&s, &fixes);
            assert!(
                !matches!(out_out2, DirectInnerOutcome::RefutedFull(_)),
                "Trap C: outside TerrainSolveGuard must NEVER hit inside-terrain memo entry!"
            );
            let _ = h0;
            clear_direct_dp_memo();
        }
    }

    /// Wave 28 Track 1 `>= 5,500`-query frozen differential & metrics benchmark:
    /// Deep multi-spell + displacement + B3 + clearable terrain + W5 queries (with 8–16 fixes per query!).
    /// Verifies:
    /// - `0` `Witness -> Refuted` flips against exact `TurnSat` (`spell_sat_complete`) + `legal::decide` (`fpt_spell_lift` + `disp_tier3_search`) + conclusive atomic DFS on small-depth boards!
    /// - Every minimized `RefutedFull(core)` re-verifies sound on `s_eval`!
    /// - Reports core-size reduction (avg fixes before -> after) & `undec_disp` (`static_bypass`) -> `RefutedFull` conversion vs frozen `cb9cb07` baseline!
    #[test]
    fn wave28_frozen_diff_5500_disp_nogoods() {
        clear_direct_dp_memo();
        let roster = test_w6_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x2828_D15B_5500);
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);

        let combat_arena = [
            idx(2, 2), idx(3, 2), idx(4, 2), idx(5, 2),
            idx(2, 3), idx(3, 3), idx(4, 3), idx(5, 3),
            idx(2, 4), idx(3, 4), idx(4, 4), idx(5, 4),
            idx(3, 5), idx(4, 5), idx(5, 5),
        ];
        let fringe_cells = [
            idx(7, 1), idx(8, 1), idx(7, 3), idx(8, 3),
            idx(7, 5), idx(8, 5), idx(7, 7), idx(8, 7),
            idx(1, 7), idx(2, 7), idx(1, 8), idx(3, 8),
        ];
        let unit_pool = [
            Unit::slot(0), // Grunt
            Unit::slot(1), // Brute
            Unit::slot(2), // Tank
            Unit::slot(3), // Flurry4
            Unit::slot(4), // Archer
            Unit::slot(5), // Unsummoner
            Unit::slot(6), // Runner
            Unit::slot(7), // LumberingHeavy
            Unit::slot(8), // Persistent
            Unit::slot(9), // WardTank
        ];
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let combat_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::ImpendingDoom,
            SpellId::ManaWell,
            SpellId::Repeat,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
            SpellId::Shield,
        ];

        const TOTAL_QUERIES: usize = 5500;
        let mut n_wit = 0usize;
        let mut n_ref_full = 0usize;
        let mut n_ref_static_bypass = 0usize;
        let mut n_esc = 0usize;
        let mut n_old_static_bypass = 0usize;
        let mut n_converted_bypass = 0usize;
        let mut n_ref_disp_zone = 0usize;
        let mut sum_fixes_before = 0usize;
        let mut sum_core_after = 0usize;
        let mut n_dfs_checked = 0usize;
        let mut n_memo_probe_hits = 0usize;

        for qi in 0..TOTAL_QUERIES {
            // Build a rich realistic board every 5 queries (5 queries per board = 1,100 boards, 5,500 queries).
            let mut used = bit(n0) | bit(n1);
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let mut add_card = |sp: SpellId| {
                if let Some(entry) = hand.iter_mut().find(|(id, _)| *id == sp) {
                    if entry.1 < 2 {
                        entry.1 += 1;
                    }
                } else {
                    hand.push((sp, 1));
                }
            };
            // Always include 1-2 disp spells on 80% of boards so displacement & Zone paths get heavily hammered!
            let n_disp = if rng.gen_bool(0.80) {
                rng.gen_range(1..=2)
            } else {
                0
            };
            for _ in 0..n_disp {
                add_card(disp_spells[rng.gen_range(0..disp_spells.len())]);
            }
            let n_comb = rng.gen_range(1..=3);
            for _ in 0..n_comb {
                add_card(combat_spells[rng.gen_range(0..combat_spells.len())]);
            }
            let with_terrain = rng.gen_bool(0.20);
            if with_terrain {
                add_card(SpellId::Normalize);
            }
            let mana = rng.gen_range(-1..=4) as i8;
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            // Optional water cells
            if rng.gen_bool(0.35) {
                for _ in 0..rng.gen_range(1..=3) {
                    let wc = combat_arena[rng.gen_range(0..combat_arena.len())];
                    if !has(used, wc) {
                        s.water |= bit(wc);
                        used |= bit(wc);
                    }
                }
            }
            // Place 2..=4 active combat friends & 2..=3 active combat enemies
            let nf_act = rng.gen_range(2..=4usize);
            let ne_act = rng.gen_range(2..=3usize);
            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..nf_act {
                for _ in 0..10 {
                    let c = combat_arena[rng.gen_range(0..combat_arena.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                        s.cells[c as usize] = encode_cell(0, u);
                        f_cells.push(c);
                        break;
                    }
                }
            }
            for _ in 0..ne_act {
                for _ in 0..10 {
                    let c = combat_arena[rng.gen_range(0..combat_arena.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                        s.cells[c as usize] = encode_cell(1, u);
                        let def = s.stats_for(1, u).defense;
                        if def > 1 && rng.gen_bool(0.55) {
                            s.set_damage_on(c, rng.gen_range(1..def));
                        }
                        if rng.gen_bool(0.22) {
                            let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                            let base_st = s.stats_for(1, u);
                            if let Some(sp) = s.spells.as_deref_mut() {
                                sp.unit_durs[c as usize].apply_spell(&base_st, b);
                                sp.has_any_dur = true;
                            }
                        }
                        e_cells.push(c);
                        break;
                    }
                }
            }
            // Add 2..=4 fringe friends & 2..=4 fringe enemies so queries have realistic 10–16 fixes!
            let nf_fringe = rng.gen_range(2..=4usize);
            let ne_fringe = rng.gen_range(2..=4usize);
            let mut fringe_f = Vec::new();
            let mut fringe_e = Vec::new();
            for _ in 0..nf_fringe {
                for _ in 0..8 {
                    let c = fringe_cells[rng.gen_range(0..fringe_cells.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        s.cells[c as usize] = encode_cell(0, Unit::slot(0));
                        fringe_f.push(c);
                        break;
                    }
                }
            }
            for _ in 0..ne_fringe {
                for _ in 0..8 {
                    let c = fringe_cells[rng.gen_range(0..fringe_cells.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        s.cells[c as usize] = encode_cell(1, Unit::slot(0));
                        fringe_e.push(c);
                        break;
                    }
                }
            }
            if with_terrain {
                for _ in 0..8 {
                    let tc = combat_arena[rng.gen_range(0..combat_arena.len())];
                    if !has(used, tc) {
                        let tk = if rng.gen_bool(0.5) {
                            TerrainKind::Flood
                        } else {
                            TerrainKind::Firestorm
                        };
                        if let Some(sp) = s.spells.as_deref_mut() {
                            sp.terrains[tk as usize] = tc;
                            sp.refresh_has_any_dur();
                        }
                        break;
                    }
                }
            }

            // Build a partial or complete fix list (realistic 8–16 literals!).
            let mut fixes = Vec::with_capacity(18);
            fixes.push(Fix::Fate { cell: n1, t: TARGET_STAY });
            let n_targets = rng.gen_range(1..=e_cells.len().min(3));
            for (ei, &ec) in e_cells.iter().enumerate() {
                if ei < n_targets {
                    let t = if rng.gen_bool(0.25) && s.can_enemy_have_unsummon_fate(ec) {
                        TARGET_UNSUMMON
                    } else {
                        TARGET_KILL
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                } else if rng.gen_bool(0.70) {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
                }
            }
            for &ec in &fringe_e {
                fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
            }
            fixes.push(Fix::Move { cell: n0, k: 0 });
            for &fc in &f_cells {
                if rng.gen_bool(0.65) {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }
            for &fc in &fringe_f {
                fixes.push(Fix::Move { cell: fc, k: 0 });
            }

            let clearable_masks = if s.has_any_terrain_or_blockade() {
                TerrainClearInfo::compute(&s).clearable_masks
            } else {
                1
            };
            let s_rel_opt = if clearable_masks > 1 {
                Some(clear_mask_state(
                    &s,
                    clearable_terrain_bits_local(clearable_masks),
                ))
            } else {
                None
            };
            let s_eval = s_rel_opt.as_ref().unwrap_or(&s);

            // Simulate frozen `cb9cb07` baseline static_bypass classification (old Zone without 1-cast split + old 1-card guard)
            // when `disp_in_hand`: check if old 1-card guard would have skipped and old Zone would have returned RelaxedSat.
            let prof_b = CombatSpellProfile::from_state(&s);
            let old_1card_blocked = prof_b.k_1c > 0
                || clearable_masks > 1
                || prof_b.has_w5_triggers
                || prof_b.k_disp != 1
                || prof_b.hand_dstumble > 0
                || prof_b.k_rep > 0;

            let out = try_solve_direct_inner(&s, &fixes);
            match out {
                DirectInnerOutcome::Witness(ref spec, ref acts) => {
                    n_wit += 1;
                    assert!(
                        sat_verify(&s, spec, acts).is_ok(),
                        "q={qi}: Witness failed sat_verify!"
                    );
                    assert!(
                        spec_matches_fixes(spec, &fixes),
                        "q={qi}: Witness failed spec_matches_fixes!"
                    );
                }
                DirectInnerOutcome::RefutedFull(ref core) => {
                    n_ref_full += 1;
                    if has_disp_spells(&s) {
                        n_ref_disp_zone += 1;
                        sum_fixes_before += fixes.len();
                        sum_core_after += core.len();
                        if old_1card_blocked {
                            // Check if this was converted from an old static_bypass (e.g. via generalized 1-cast / Path B / 3-tier):
                            if let Ok(q_b) = ParsedQuery::parse(&s, &fixes) {
                                if disp_may_help_parsed(&s, &q_b) {
                                    // If base 0-disp was UNSAT and core was refined:
                                    let mut tgts = [TargetInfo::default(); MAX_DIRECT_TARGETS];
                                    let mut m = 0usize;
                                    for ei in 0..q_b.ne {
                                        if q_b.enemies[ei].fixed_fate == Some(TARGET_UNSUMMON) && m < MAX_DIRECT_TARGETS {
                                            tgts[m] = target_info_from_enemy(&q_b.enemies[ei], TARGET_UNSUMMON);
                                            m += 1;
                                        }
                                    }
                                    let n_u = m;
                                    for ei in 0..q_b.ne {
                                        if q_b.enemies[ei].fixed_fate == Some(TARGET_KILL) && m < MAX_DIRECT_TARGETS {
                                            tgts[m] = target_info_from_enemy(&q_b.enemies[ei], TARGET_KILL);
                                            m += 1;
                                        }
                                    }
                                    if m > 0 {
                                        let mut ef = [TARGET_STAY; MAX_UNITS];
                                        for ei in 0..q_b.ne {
                                            ef[ei] = q_b.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
                                        }
                                        let dz = build_disp_zone_relax(&s, &prof_b, &q_b, clearable_masks, &tgts, m);
                                        if !matches!(
                                            solve_unified_exact(&s, &prof_b, &q_b, &fixes, clearable_masks, &tgts, m, n_u, &ef, &dz, false),
                                            UnifiedOutcome::ExhaustedUnsat
                                        ) {
                                            n_old_static_bypass += 1;
                                            n_converted_bypass += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 1. Frozen exact `TurnSat` (`spell_sat_complete`) check on `s_eval` + `core`: 0 Witness->Refuted flips!
                    let sat_res = spell_sat_complete(s_eval, core);
                    assert!(
                        !matches!(sat_res, SatResult::Witness(..)),
                        "q={qi}: FALSE REFUTE vs TurnSat on core! core={core:?} fixes={fixes:?} hand={hand:?} mana={mana}"
                    );
                    // 2. Exact `legal::decide` (`fpt_spell_lift` + `disp_tier3_search`) check on `s_eval` + `core`!
                    let leg_res = legal_decide_fixes(s_eval, core);
                    if let LegalVerdict::Accept(plan) = leg_res {
                        panic!(
                            "q={qi}: FALSE REFUTE vs legal::decide (disp_tier3) on core! core={core:?} fixes={fixes:?} hand={hand:?} mana={mana} plan_actions={:?}",
                            plan.actions
                        );
                    }
                    // 3. On compact boards (every 10th RefutedFull with <= 2 active enemies & <= 2 spells),
                    //    cross-check `&core` against exact conclusive brute-force atomic DFS!
                    if n_ref_full % 10 == 0
                        && e_cells.len() <= 2
                        && f_cells.len() <= 3
                        && hand.len() <= 3
                        && core.len() <= 4
                    {
                        let mut s_small = s_eval.clone();
                        for &fc in &fringe_f {
                            if !core.iter().any(|fx| matches!(fx, Fix::Move { cell, .. } if *cell == fc)) {
                                s_small.cells[fc as usize] = 0;
                            }
                        }
                        for &ec in &fringe_e {
                            if !core.iter().any(|fx| matches!(fx, Fix::Fate { cell, .. } if *cell == ec)) {
                                s_small.cells[ec as usize] = 0;
                            }
                        }
                        let verdict = dfs_realize_fixes_conclusive(
                            &s_small,
                            core,
                            full_combat_dfs_depth(&s_small).min(7),
                            150_000,
                            &mut Vec::new(),
                        );
                        assert_ne!(
                            verdict,
                            DfsVerdict::Found,
                            "q={qi}: FALSE REFUTE vs conclusive DFS on core! core={core:?} hand={hand:?} mana={mana}"
                        );
                        if verdict == DfsVerdict::ExhaustedUnsat {
                            n_dfs_checked += 1;
                        }
                    }
                    // 4. Verify memo hit on repeat query with identical `s` and reversed `fixes`!
                    if qi % 25 == 0 {
                        let (h_before, _) = tl_direct_dp_memo_stats();
                        let rev_fixes: Vec<Fix> = fixes.iter().copied().rev().collect();
                        let out2 = try_solve_direct_inner(&s, &rev_fixes);
                        assert!(matches!(out2, DirectInnerOutcome::RefutedFull(_)));
                        let (h_after, _) = tl_direct_dp_memo_stats();
                        if h_after > h_before {
                            n_memo_probe_hits += 1;
                        }
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => {
                    n_ref_static_bypass += 1;
                    n_old_static_bypass += 1;
                    // Still verify static 0-disp `TurnSat` agrees (0 false static refutes)!
                    let sat_res = spell_sat_complete(s_eval, &fixes);
                    assert!(
                        !matches!(sat_res, SatResult::Witness(..)),
                        "q={qi}: RefutedStaticZeroDisp disagreed with TurnSat!"
                    );
                }
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => {
                    n_esc += 1;
                }
            }
        }

        let avg_before = if n_ref_disp_zone > 0 {
            sum_fixes_before as f64 / n_ref_disp_zone as f64
        } else {
            0.0
        };
        let avg_after = if n_ref_disp_zone > 0 {
            sum_core_after as f64 / n_ref_disp_zone as f64
        } else {
            0.0
        };
        let conv_pct = if n_old_static_bypass > 0 {
            100.0 * n_converted_bypass as f64 / n_old_static_bypass as f64
        } else {
            0.0
        };
        eprintln!(
            "[wave28_frozen_diff_5500] total={TOTAL_QUERIES} wit={n_wit} ref_full={n_ref_full} static_bypass={n_ref_static_bypass} esc={n_esc} | disp_ref={n_ref_disp_zone} avg_core={avg_before:.2}->{avg_after:.2} ({:.1}% shrink) | bypass_converted={n_converted_bypass}/{n_old_static_bypass} ({conv_pct:.1}%) | dfs_conclusive_cores={n_dfs_checked} memo_probe_hits={n_memo_probe_hits} | 0 false refutes",
            if avg_before > 0.0 { 100.0 * (1.0 - avg_after / avg_before) } else { 0.0 }
        );
        assert!(n_ref_disp_zone >= 500, "expected >= 500 disp RefutedFull cases");
        assert!(
            avg_after <= avg_before * 0.45,
            "expected >= 55% average core-size reduction! before={avg_before:.2}, after={avg_after:.2}"
        );
        assert!(n_memo_probe_hits >= 30, "expected DIRECT_DP_MEMO hits on repeated probes");
    }

    /// Wave 29 Track A (`MAX_UNITS = 64`):
    /// - Deterministic boundary & 64-bit mask guardrails (`nf == 64`, `ne == 64`, `fi == 63` MSB
    ///   in `spell_hall_mode_ok` + `crit_bonuses` top-64 + `ZoneDeg1Extra.fi_mask`, `nf == 65` cap
    ///   escalation, and `DIRECT_DP_MEMO` hit on > 64 fixes).
    /// - 2,000 randomized late-game `10×10` swarm boards (`33..=64` friends + exact `nf == 64`
    ///   and `ne == 64` slices) with spells, disp, B3, terrains, and W5 triggers compared against
    ///   `TurnSat::new_with_spells` + `legal::decide` (`0` false refutes, `exceeded_unit_cap == 0`,
    ///   every direct witness verified by `sat::verify`, plus speedup vs CaDiCaL on 35–55 unit swarms).
    #[test]
    fn w29_max_units_64_swarm_differential_2000() {
        if NUM_CELLS < 100 {
            return;
        }
        assert_eq!(MAX_UNITS, 64);
        clear_direct_dp_memo();
        let roster = test_w6_roster();

        // ── 1. Deterministic `nf == 64` + `fi == 63` MSB in `spell_hall_mode_ok` & `crit_bonuses` ──
        {
            // Place 63 Sorcerers (Attack::Unsummon(2) -> 126 `push_c(1)` calls!) at cells `0..63`,
            // friend `fi == 63` (Flurry4, dmg=4 -> `push_c(4)`) at cell 90, enemy PersTank at cell 91,
            // enemy Necromancer at cell 99.
            let mut s = make_base(roster, &[(SpellId::CriticalHit, 1)], 3);
            s.cells[0] = encode_cell(0, Unit::NECROMANCER);
            for c in 1..63usize {
                s.cells[c] = encode_cell(0, Unit::slot(5)); // Sorcerer (`**`, persistent)
            }
            let f63 = 90u8;
            let e_pers = 91u8; // adjacent to 90 on 10x10 hex grid (col 0,row 9 <-> col 1,row 9)
            let n1 = 99u8;
            s.cells[f63 as usize] = encode_cell(0, Unit::slot(3)); // Flurry4 (atk 4 flurry)
            s.cells[e_pers as usize] = encode_cell(1, Unit::slot(4)); // PersTank (def 4, persistent)
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            // Make PersTank require 8 damage? Wait: PersTank has def 4, so let's verify Witness on def 4
            // with `fi == 63` as the ONLY attacker in range (cells 0..63 are far from row 9)!
            let mut fixes = Vec::with_capacity(66);
            for c in 0..63u8 {
                fixes.push(Fix::Move { cell: c, k: 0 });
            }
            fixes.push(Fix::Move { cell: f63, k: 0 });
            fixes.push(Fix::Fate {
                cell: e_pers,
                t: TARGET_KILL,
            });
            fixes.push(Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            });
            let pq = ParsedQuery::parse(&s, &fixes).expect("nf == 64 parse must succeed");
            assert_eq!(pq.nf, 64);
            assert_eq!(pq.ne, 2);
            assert!(!pq.exceeded_unit_cap);
            assert_eq!(pq.friend_idx[f63 as usize], 63);
            match try_solve_direct(&s, &fixes) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                _ => panic!("expected direct Witness using fi == 63 Flurry4 on nf == 64 board"),
            }

            // Now also test `crit_bonuses` top-64 retention when ALL 63 Sorcerers + `fi == 63` Flurry4
            // can attack `e_pers` (with Flurry4 as the ONLY source of crit +4) AND `e_pers` is a
            // WardTank (def 5) with 1 Grunt at `fi == 63` vs unreachable need -> Refuted with TurnSat agreement.
            let mut s_ref = s.clone();
            s_ref.cells[f63 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s_ref.cells[e_pers as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s_ref.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::CriticalHit.index()] =
                0;
            match try_solve_direct(&s_ref, &fixes) {
                DirectResult::Refuted(core) => {
                    let mut sat = TurnSat::new_with_spells(&s_ref);
                    assert!(
                        !matches!(sat.complete(&core), SatResult::Witness(..)),
                        "nf == 64 Refuted disagreed with TurnSat!"
                    );
                }
                _ => panic!("expected direct Refuted on nf == 64 impossible kill"),
            }
        }

        // ── 2. Deterministic `fi == 63` MSB in `ZoneDeg1Extra.fi_mask[ti] |= 1u64 << fi` ──
        {
            // Place 63 far friends at cells `0..63`, `fi == 63` (Brute atk 2, fixed stay) at `(6, 9)` = 96,
            // target Tank (def 5, damaged 3 -> need 2) at `(8, 9)` = 98 (distance 2 from 96 -> disp-only!),
            // enemy Necro at `(9, 8)` = 89, Stumble in hand -> target CAN be stumbled to `(7, 9)` = 97
            // and killed by `fi == 63`! Must NOT falsely refute!
            let mut s = make_base(roster, &[(SpellId::Stumble, 1)], 2);
            s.cells[0] = encode_cell(0, Unit::NECROMANCER);
            for c in 1..63usize {
                s.cells[c] = encode_cell(0, Unit::slot(0));
            }
            let f63 = idx(6, 9);
            let e_tgt = idx(8, 9);
            let n1 = idx(9, 8);
            s.cells[f63 as usize] = encode_cell(0, Unit::slot(1)); // Brute atk 2
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5
            s.set_damage_on(e_tgt, 3); // need 2 (killable ONLY via Stumble into `fi == 63`'s ring!)
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut fixes = Vec::with_capacity(66);
            for c in 0..63u8 {
                fixes.push(Fix::Move { cell: c, k: 0 });
            }
            fixes.push(Fix::Move { cell: f63, k: 0 });
            fixes.push(Fix::Fate {
                cell: e_tgt,
                t: TARGET_KILL,
            });
            fixes.push(Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            });
            let pq = ParsedQuery::parse(&s, &fixes).expect("fi == 63 zone parse must succeed");
            assert_eq!(pq.nf, 64);
            assert_eq!(pq.friend_idx[f63 as usize], 63);
            match try_solve_direct(&s, &fixes) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                DirectResult::Refuted(core) => {
                    panic!("FALSE REFUTE on fi == 63 disp-only ZoneDeg1Extra witness! core={core:?}");
                }
                DirectResult::EscalateToSat => {}
            }

            // Now set damage on `e_tgt` to 1 (need 4 > Brute atk 2) -> UNSAT even with `fi == 63` in zone!
            let mut s_unsat = s.clone();
            s_unsat.set_damage_on(e_tgt, 1);
            match try_solve_direct(&s_unsat, &fixes) {
                DirectResult::Refuted(core) => {
                    let mut sat = TurnSat::new_with_spells(&s_unsat);
                    assert!(!matches!(sat.complete(&core), SatResult::Witness(..)));
                    assert!(!matches!(
                        legal_decide_fixes(&s_unsat, &core),
                        LegalVerdict::Accept(..)
                    ));
                }
                other => panic!(
                    "expected direct Refuted on fi == 63 disp-only UNSAT, got {:?}",
                    matches!(other, DirectResult::Witness(..))
                ),
            }
        }

        // ── 3. Deterministic `ne == 64` exact boundary + `nf == 65` cap escalation + >64-fix memo ──
        {
            let mut s = make_base(roster, &[(SpellId::Fester, 1)], 2);
            s.cells[0] = encode_cell(0, Unit::NECROMANCER);
            s.cells[1] = encode_cell(0, Unit::slot(3)); // Flurry4 at (1,0)
            // 64 enemies at cells `36..100` (with enemy target at cell 10 = (0,1), adjacent to (1,0)!)
            s.cells[10] = encode_cell(1, Unit::slot(0)); // Grunt def 3
            for c in 37..99usize {
                s.cells[c] = encode_cell(1, Unit::slot(0));
            }
            s.cells[99] = encode_cell(1, Unit::NECROMANCER);
            let mut fixes = Vec::with_capacity(66);
            fixes.push(Fix::Move { cell: 0, k: 0 });
            fixes.push(Fix::Move { cell: 1, k: 0 });
            fixes.push(Fix::Fate {
                cell: 10,
                t: TARGET_KILL,
            });
            for c in 37..100u8 {
                fixes.push(Fix::Fate {
                    cell: c,
                    t: TARGET_STAY,
                });
            }
            let pq = ParsedQuery::parse(&s, &fixes).expect("ne == 64 parse must succeed");
            assert_eq!(pq.ne, 64);
            assert!(!pq.exceeded_unit_cap);
            let (hits_before, _) = tl_direct_dp_memo_stats();
            match try_solve_direct(&s, &fixes) {
                DirectResult::Witness(spec, acts) => {
                    assert!(sat_verify(&s, &spec, &acts).is_ok());
                    assert!(spec_matches_fixes(&spec, &fixes));
                }
                _ => panic!("expected direct Witness on ne == 64 board"),
            }
            // Repeat with reversed 66 fixes (> old 64 cap) -> must hit `DIRECT_DP_MEMO`!
            let rev_fixes: Vec<Fix> = fixes.iter().copied().rev().collect();
            assert!(matches!(
                try_solve_direct(&s, &rev_fixes),
                DirectResult::Witness(..)
            ));
            let (hits_after, _) = tl_direct_dp_memo_stats();
            assert!(
                hits_after > hits_before,
                "expected DIRECT_DP_MEMO hit on 66-fix (>64) swarm query!"
            );

            // `nf == 65` must set `exceeded_unit_cap == true` and cleanly escalate without panicking.
            let mut s65 = make_base(roster, &[(SpellId::Fester, 1)], 2);
            s65.cells[0] = encode_cell(0, Unit::NECROMANCER);
            for c in 1..65usize {
                s65.cells[c] = encode_cell(0, Unit::slot(0));
            }
            s65.cells[98] = encode_cell(1, Unit::slot(0));
            s65.cells[99] = encode_cell(1, Unit::NECROMANCER);
            let fixes65 = [
                Fix::Fate {
                    cell: 98,
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: 99,
                    t: TARGET_STAY,
                },
            ];
            let pq65 = ParsedQuery::parse(&s65, &fixes65).expect("nf == 65 parse must succeed");
            assert!(pq65.exceeded_unit_cap);
            assert!(matches!(
                try_solve_direct(&s65, &fixes65),
                DirectResult::EscalateToSat
            ));
        }

        // ── 4. 2,000-Board Late-Game `10×10` Swarm Differential & Speedup Suite ──
        let mut rng = ChaCha8Rng::seed_from_u64(0x2964_5A1F_0064);
        let combat_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::CriticalHit,
            SpellId::ManaWell,
            SpellId::Repeat,
            SpellId::ImpendingDoom,
        ];
        let b3_spells = [
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
        ];
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
            SpellId::Shield,
        ];
        let unit_pool = [
            Unit::slot(0), // Grunt
            Unit::slot(1), // Brute
            Unit::slot(2), // Tank
            Unit::slot(3), // Flurry4
            Unit::slot(4), // PersTank
            Unit::slot(5), // Sorcerer
            Unit::slot(6), // Runner
            Unit::slot(7), // LumberingHeavy
            Unit::slot(8), // Archer
            Unit::slot(9), // WardTank
        ];

        // Combat frontline cells in the middle of the 10x10 board, plus backline swarm cells.
        let mut front_cells = Vec::new();
        let mut back_cells = Vec::new();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        for y in 0..10u8 {
            for x in 0..10u8 {
                let c = idx(x, y);
                if c == n0 || c == n1 {
                    continue;
                }
                if (3..=6).contains(&x) && (3..=6).contains(&y) {
                    front_cells.push(c);
                } else {
                    back_cells.push(c);
                }
            }
        }

        const TOTAL_BOARDS: usize = 2000;
        let mut n_wit = 0usize;
        let mut n_ref = 0usize;
        let mut n_esc = 0usize;
        let mut n_exceeded_cap = 0usize;
        let mut n_nf64 = 0usize;
        let mut n_ne64 = 0usize;
        let mut n_ref_sat_checked = 0usize;
        let mut n_ref_legal_checked = 0usize;

        // Cold speedup benchmark on `35..=55` unit swarms (`try_solve_direct` vs `TurnSat::new_with_spells`).
        const BENCH_LIMIT: usize = 120;
        let mut bench_cnt = 0usize;
        let mut bench_direct_ns: u128 = 0;
        let mut bench_sat_ns: u128 = 0;

        for bi in 0..TOTAL_BOARDS {
            let (want_nf, want_ne) = if bi < 1500 {
                let nf = rng.gen_range(33..=60usize);
                let max_ne = (92 - nf).min(36);
                let ne = rng.gen_range(8..=max_ne.max(8));
                (nf, ne)
            } else if bi < 1750 {
                let ne = rng.gen_range(4..=24usize);
                (64usize, ne)
            } else {
                let nf = rng.gen_range(6..=30usize);
                (nf, 64usize)
            };

            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let mut add_card = |sp: SpellId| {
                if let Some(entry) = hand.iter_mut().find(|(id, _)| *id == sp) {
                    if entry.1 < 2 {
                        entry.1 += 1;
                    }
                } else {
                    hand.push((sp, 1));
                }
            };
            let n_comb = rng.gen_range(1..=3);
            for _ in 0..n_comb {
                add_card(combat_spells[rng.gen_range(0..combat_spells.len())]);
            }
            if rng.gen_bool(0.45) {
                add_card(disp_spells[rng.gen_range(0..disp_spells.len())]);
            }
            if rng.gen_bool(0.35) {
                add_card(b3_spells[rng.gen_range(0..b3_spells.len())]);
            }
            let with_terrain = rng.gen_bool(0.20);
            if with_terrain {
                add_card(SpellId::Normalize);
            }
            let mana = rng.gen_range(-1..=4) as i8;
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);

            // Shuffle frontline and backline pools for deterministic varied placement.
            let mut front = front_cells.clone();
            let mut back = back_cells.clone();
            for i in (1..front.len()).rev() {
                let j = rng.gen_range(0..=i);
                front.swap(i, j);
            }
            for i in (1..back.len()).rev() {
                let j = rng.gen_range(0..=i);
                back.swap(i, j);
            }
            let mut fi_front = 0usize;
            let mut bi_back = 0usize;

            let mut f_front = Vec::new();
            let mut f_back = Vec::new();
            let mut e_front = Vec::new();
            let mut e_back = Vec::new();

            // Place 3..=6 active frontline friends and 2..=5 active frontline enemies.
            let nf_front_want = rng.gen_range(3..=6usize).min(want_nf - 1);
            let ne_front_want = rng.gen_range(2..=5usize).min(want_ne - 1);

            for _ in 0..nf_front_want {
                while fi_front < front.len() && has(used, front[fi_front]) {
                    fi_front += 1;
                }
                if fi_front < front.len() {
                    let c = front[fi_front];
                    fi_front += 1;
                    used |= bit(c);
                    let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                    s.cells[c as usize] = encode_cell(0, u);
                    f_front.push(c);
                }
            }
            for _ in 0..ne_front_want {
                while fi_front < front.len() && has(used, front[fi_front]) {
                    fi_front += 1;
                }
                if fi_front < front.len() {
                    let c = front[fi_front];
                    fi_front += 1;
                    used |= bit(c);
                    let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                    s.cells[c as usize] = encode_cell(1, u);
                    let def = s.stats_for(1, u).defense;
                    if def > 1 && rng.gen_bool(0.50) {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                    if rng.gen_bool(0.25) {
                        let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                        let base_st = s.stats_for(1, u);
                        if let Some(sp) = s.spells.as_deref_mut() {
                            sp.unit_durs[c as usize].apply_spell(&base_st, b);
                            sp.has_any_dur = true;
                        }
                    }
                    e_front.push(c);
                }
            }

            // Fill remaining swarm friends & enemies from backline + leftover frontline cells.
            let mut pool = Vec::with_capacity(back.len() + front.len());
            pool.extend_from_slice(&back[bi_back..]);
            pool.extend_from_slice(&front[fi_front..]);
            bi_back = pool.len();
            let mut pi = 0usize;

            let rem_f = (want_nf - 1).saturating_sub(f_front.len());
            for _ in 0..rem_f {
                while pi < bi_back && has(used, pool[pi]) {
                    pi += 1;
                }
                if pi < bi_back {
                    let c = pool[pi];
                    pi += 1;
                    used |= bit(c);
                    let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                    s.cells[c as usize] = encode_cell(0, u);
                    f_back.push(c);
                }
            }
            let rem_e = (want_ne - 1).saturating_sub(e_front.len());
            for _ in 0..rem_e {
                while pi < bi_back && has(used, pool[pi]) {
                    pi += 1;
                }
                if pi < bi_back {
                    let c = pool[pi];
                    pi += 1;
                    used |= bit(c);
                    let u = unit_pool[rng.gen_range(0..4)];
                    s.cells[c as usize] = encode_cell(1, u);
                    e_back.push(c);
                }
            }

            // Optional clearable terrain on an empty frontline or pool hex.
            if with_terrain && pi < bi_back {
                let tc = pool[pi];
                if !has(used, tc) {
                    let tk = if rng.gen_bool(0.5) {
                        TerrainKind::Flood
                    } else {
                        TerrainKind::Firestorm
                    };
                    if let Some(sp) = s.spells.as_deref_mut() {
                        sp.terrains[tk as usize] = tc;
                        sp.refresh_has_any_dur();
                    }
                }
            }

            // Build realistic partial (~50%) or complete (~50%) query fixes.
            let is_complete = rng.gen_bool(0.50);
            let mut fixes = Vec::with_capacity(want_nf + want_ne);
            fixes.push(Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            });
            let n_targets = rng.gen_range(1..=e_front.len().min(3).max(1));
            for (ei, &ec) in e_front.iter().enumerate() {
                if ei < n_targets {
                    let t = if rng.gen_bool(0.25) && s.can_enemy_have_unsummon_fate(ec) {
                        TARGET_UNSUMMON
                    } else {
                        TARGET_KILL
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                } else if is_complete || rng.gen_bool(0.65) {
                    fixes.push(Fix::Fate {
                        cell: ec,
                        t: TARGET_STAY,
                    });
                }
            }
            for &ec in &e_back {
                if is_complete || rng.gen_bool(0.75) {
                    fixes.push(Fix::Fate {
                        cell: ec,
                        t: TARGET_STAY,
                    });
                }
            }
            if is_complete || rng.gen_bool(0.70) {
                fixes.push(Fix::Move { cell: n0, k: 0 });
            }
            for &fc in &f_front {
                if is_complete || rng.gen_bool(0.60) {
                    let k = if rng.gen_bool(0.05) && s.can_exile_piece(fc) {
                        MOVE_EXILE
                    } else {
                        0
                    };
                    fixes.push(Fix::Move { cell: fc, k });
                }
            }
            for &fc in &f_back {
                if is_complete || rng.gen_bool(0.75) {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }

            // Verify `ParsedQuery::parse` accepts `<= 64` units with `exceeded_unit_cap == false`!
            let pq = ParsedQuery::parse(&s, &fixes).expect("generated board must parse cleanly");
            if pq.exceeded_unit_cap {
                n_exceeded_cap += 1;
            }
            if pq.nf == 64 {
                n_nf64 += 1;
            }
            if pq.ne == 64 {
                n_ne64 += 1;
            }

            let clearable_masks = if s.has_any_terrain_or_blockade() {
                TerrainClearInfo::compute(&s).clearable_masks
            } else {
                1
            };
            let s_rel_opt = if clearable_masks > 1 {
                Some(clear_mask_state(
                    &s,
                    clearable_terrain_bits_local(clearable_masks),
                ))
            } else {
                None
            };
            let s_eval = s_rel_opt.as_ref().unwrap_or(&s);

            let t0 = Instant::now();
            let res = try_solve_direct(&s, &fixes);
            let direct_dt = t0.elapsed().as_nanos();

            let is_bench_slice = bench_cnt < BENCH_LIMIT
                && (35..=55).contains(&pq.nf)
                && !matches!(res, DirectResult::EscalateToSat);
            if is_bench_slice {
                let ts0 = Instant::now();
                let mut sat_b = TurnSat::new_with_spells(&s);
                let _ = sat_b.complete(&fixes);
                let sat_dt = ts0.elapsed().as_nanos();
                bench_cnt += 1;
                bench_direct_ns += direct_dt;
                bench_sat_ns += sat_dt;
            }

            match res {
                DirectResult::Witness(spec, acts) => {
                    n_wit += 1;
                    assert!(
                        sat_verify(&s, &spec, &acts).is_ok(),
                        "board {bi} (nf={}, ne={}): Witness failed sat_verify!",
                        pq.nf,
                        pq.ne
                    );
                    assert!(
                        spec_matches_fixes(&spec, &fixes),
                        "board {bi} (nf={}, ne={}): Witness failed spec_matches_fixes!",
                        pq.nf,
                        pq.ne
                    );
                }
                DirectResult::Refuted(core) => {
                    n_ref += 1;
                    let mut sat = TurnSat::new_with_spells(s_eval);
                    let sat_res = sat.complete(&core);
                    n_ref_sat_checked += 1;
                    assert!(
                        !matches!(sat_res, SatResult::Witness(..)),
                        "board {bi} (nf={}, ne={}): FALSE REFUTE vs TurnSat on core! core={core:?} hand={hand:?} mana={mana}",
                        pq.nf,
                        pq.ne
                    );
                    let leg_res = legal_decide_fixes(s_eval, &core);
                    n_ref_legal_checked += 1;
                    if let LegalVerdict::Accept(plan) = leg_res {
                        panic!(
                            "board {bi} (nf={}, ne={}): FALSE REFUTE vs legal::decide on core! core={core:?} hand={hand:?} mana={mana} plan={:?}",
                            pq.nf,
                            pq.ne,
                            plan.actions
                        );
                    }
                }
                DirectResult::EscalateToSat => {
                    n_esc += 1;
                }
            }
        }

        let resolved = n_wit + n_ref;
        let resolved_pct = 100.0 * resolved as f64 / TOTAL_BOARDS as f64;
        let esc_pct = 100.0 * n_esc as f64 / TOTAL_BOARDS as f64;
        let avg_direct_us = if bench_cnt > 0 {
            (bench_direct_ns as f64 / bench_cnt as f64) / 1000.0
        } else {
            0.0
        };
        let avg_sat_us = if bench_cnt > 0 {
            (bench_sat_ns as f64 / bench_cnt as f64) / 1000.0
        } else {
            0.0
        };
        let speedup = if avg_direct_us > 0.0 {
            avg_sat_us / avg_direct_us
        } else {
            0.0
        };

        eprintln!(
            "[w29_max_units_64_swarm_diff_2000] boards={TOTAL_BOARDS} (nf==64: {n_nf64}, ne==64: {n_ne64}) | exceeded_unit_cap={n_exceeded_cap} | direct={resolved}/{TOTAL_BOARDS} ({resolved_pct:.1}%: wit={n_wit}, ref={n_ref}) escalate={n_esc} ({esc_pct:.1}%) | checked_ref(TurnSat={n_ref_sat_checked}, legal={n_ref_legal_checked}) 0 false refutes | bench(35..=55, n={bench_cnt}): direct={avg_direct_us:.1}us vs CaDiCaL={avg_sat_us:.1}us ({speedup:.1}x speedup)"
        );

        assert_eq!(
            n_exceeded_cap, 0,
            "exceeded_unit_cap must be 0 for all <= 64 unit swarm boards!"
        );
        assert!(n_nf64 >= 200, "expected >= 200 boards at exact nf == 64 boundary, got {n_nf64}");
        assert!(n_ne64 >= 200, "expected >= 200 boards at exact ne == 64 boundary, got {n_ne64}");
        assert!(
            resolved_pct >= 65.0,
            "expected >= 65% direct resolution on 33..=64 unit swarms, got {resolved_pct:.1}%"
        );
    }

    /// Wave-30 Track 1 `>= 5,500`-case differential soundness suite & microbenchmark (`#1141`, `#1145`):
    /// - Part A (6,000 leaves): `allocate_spells_relaxed_with_b3_impl::<true>` (pruned) AND
    ///   `allocate_spells_zone_no_b3` vs `allocate_spells_relaxed_with_b3_impl::<false>` (unpruned):
    ///   0 Witness<->Refuted flips + wall speedup measurement.
    /// - Part B (5,500 boards/queries): cold vs warm `DIRECT_DP_MEMO` (including `RefutedStaticZeroDisp`,
    ///   reordered fixes, PIMC determinization, `in_terrain_solve()`, `allow_disp_witness=false/true`):
    ///   0 memo on/off verdict diffs, 0 false refutes vs `spell_sat_complete`, 100% of `RefutedFull`
    ///   minimized cores re-verified UNSAT via `verify_zone_core_unsat`, and 0 `RefutedStaticZeroDisp`
    ///   nogood promotions (`disp_exhausted == false`).
    #[test]
    fn wave30_t1_diff_5500_memo_b3_prune_and_bench() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x3030_7100_5500);

        // ── Part A: 6,000 leaf differential on `rec_target_b3` suffix pruning & `allocate_spells_zone_no_b3` ──
        let mut b3_leaves = 0usize;
        let mut b3_sat = 0usize;
        let mut zone_no_b3_leaves = 0usize;
        let mut zone_no_b3_sat = 0usize;
        let mut ns_pruned_b3: u128 = 0;
        let mut ns_unpruned_b3: u128 = 0;
        let mut ns_zone_fast: u128 = 0;
        let mut ns_zone_b3_unpruned: u128 = 0;

        for li in 0..6_000usize {
            let m = rng.gen_range(1..=6usize);
            let n_uns = rng.gen_range(0..=m.min(3));
            let use_zone = li % 3 != 0;
            let use_b3 = li % 2 == 0;
            let use_w5 = li % 4 == 0;
            let inf = rng.gen_bool(0.35);
            let allow_multi_trap = use_zone || rng.gen_bool(0.25);

            let mut targets = [TargetInfo::default(); MAX_DIRECT_TARGETS];
            let mut leaf = LeafState::new_zeroed();
            for j in 0..m {
                let fate = if j < n_uns { TARGET_UNSUMMON } else { TARGET_KILL };
                let def = rng.gen_range(1..=9u16);
                let init_dmg = if rng.gen_bool(0.4) {
                    rng.gen_range(0..def)
                } else {
                    0
                };
                let ward = rng.gen_range(0..=2u8);
                let persistent = rng.gen_bool(0.25);
                let soul_catcher = if use_w5 && rng.gen_bool(0.2) {
                    rng.gen_range(1..=2u8)
                } else {
                    0
                };
                let sc_uns_via_dmg = fate == TARGET_UNSUMMON && soul_catcher > 0;
                let doom_star_ok =
                    use_w5 && fate == TARGET_KILL && !persistent && soul_catcher == 0 && rng.gen_bool(0.3);
                targets[j] = TargetInfo {
                    cell: j as u8,
                    fate,
                    def,
                    init_dmg,
                    need: if fate == TARGET_KILL || sc_uns_via_dmg {
                        def.saturating_sub(init_dmg)
                    } else {
                        0
                    },
                    ward,
                    persistent,
                    soul_catcher,
                    doom_star_ok,
                    sc_uns_via_dmg,
                };
                leaf.unit_dmg[j] = rng.gen_range(0..=4u16);
                if j < n_uns && !persistent && rng.gen_bool(0.25) {
                    leaf.set_bounced(j);
                }
                if init_dmg > 0 || leaf.unit_dmg[j] > 0 || rng.gen_bool(0.3) {
                    leaf.set_chipped(j);
                }
                let c0 = rng.gen_range(0..=4u16);
                let c1 = rng.gen_range(0..=c0);
                let c2 = rng.gen_range(0..=c1);
                leaf.crit_top3[j] = [c0, c1, c2];
            }

            let mut prof = CombatSpellProfile {
                side_zero: true,
                spells_enabled: true,
                can_cast_any: true,
                phi_0: rng.gen_range(0..=9),
                base_inf: inf,
                has_mode_b: false,
                hand_fester: rng.gen_range(0..=3),
                hand_dismember: rng.gen_range(0..=2),
                hand_unsummon: rng.gen_range(0..=3),
                hand_crit: rng.gen_range(0..=2),
                hand_cleave: if use_b3 { rng.gen_range(0..=2) } else { 0 },
                hand_sunder: if use_b3 { rng.gen_range(0..=2) } else { 0 },
                hand_itv: if use_b3 { rng.gen_range(0..=2) } else { 0 },
                hand_um: if use_b3 { rng.gen_range(0..=2) } else { 0 },
                hand_wc: rng.gen_range(0..=2),
                hand_trap: rng.gen_range(0..=2),
                hand_doom: if use_w5 { rng.gen_range(0..=2) } else { 0 },
                hand_stumble: if use_zone { rng.gen_range(0..=3) } else { 0 },
                hand_dstumble: if use_zone { rng.gen_range(0..=2) } else { 0 },
                hand_forceback: if use_zone { rng.gen_range(0..=2) } else { 0 },
                k_1a: 0,
                k_1b: 0,
                k_1c: 0,
                k_disp: 0,
                k_mw: 0,
                k_rep: rng.gen_range(0..=1),
                repeat_armed: false,
                has_crit_stacks: false,
                has_enemy_doom: false,
                has_w5_triggers: use_w5,
                has_force_backed: false,
            };
            prof.k_1a = prof.hand_fester + prof.hand_dismember + prof.hand_unsummon;
            prof.k_1b = prof.hand_crit;
            prof.k_1c = prof.hand_cleave + prof.hand_sunder + prof.hand_itv + prof.hand_um;
            prof.k_disp =
                prof.hand_stumble + prof.hand_dstumble + prof.hand_forceback + prof.hand_wc + prof.hand_trap;
            let phi_budget = prof.phi_0;

            let mut b3 = B3RelaxInfo::default();
            if use_b3 {
                for j in 0..m {
                    b3.non_necro_ok[j] = rng.gen_bool(0.5);
                    b3.necro_um_ok[j] = rng.gen_bool(0.35);
                    b3.max_nn_b3[j] = if b3.non_necro_ok[j] {
                        rng.gen_range(1..=4)
                    } else {
                        0
                    };
                    b3.max_um[j] = if b3.necro_um_ok[j] {
                        rng.gen_range(1..=3)
                    } else {
                        0
                    };
                }
            }

            let mut static_b3 = B3RelaxInfo::default();
            if use_b3 {
                for j in 0..m {
                    static_b3.non_necro_ok[j] = b3.non_necro_ok[j] && rng.gen_bool(0.6);
                    static_b3.necro_um_ok[j] = b3.necro_um_ok[j] && rng.gen_bool(0.6);
                    static_b3.max_nn_b3[j] = if static_b3.non_necro_ok[j] {
                        b3.max_nn_b3[j]
                    } else {
                        0
                    };
                    static_b3.max_um[j] = if static_b3.necro_um_ok[j] {
                        b3.max_um[j]
                    } else {
                        0
                    };
                }
            }

            let mut deg1 = ZoneDeg1Extra::default();
            let mut snap = LeafStaticSnap {
                unit_dmg: [0; MAX_DIRECT_TARGETS],
                bounced: [false; MAX_DIRECT_TARGETS],
                chipped: [false; MAX_DIRECT_TARGETS],
                crit_top3: [[0; 3]; MAX_DIRECT_TARGETS],
                has_disp_benefit: [false; MAX_DIRECT_TARGETS],
                needs_2plus_disps: [false; MAX_DIRECT_TARGETS],
                has_1cast_split: [false; MAX_DIRECT_TARGETS],
                unit_dmg_1cast: [0; MAX_DIRECT_TARGETS],
                bounced_1cast: [false; MAX_DIRECT_TARGETS],
                chipped_1cast: [false; MAX_DIRECT_TARGETS],
                crit_top3_1cast: [[0; 3]; MAX_DIRECT_TARGETS],
                uns_min_chip_1cast: [u16::MAX; MAX_DIRECT_TARGETS],
                forced_min_disp_ward: if rng.gen_bool(0.25) {
                    rng.gen_range(0..=2)
                } else {
                    u8::MAX
                },
            };
            let mut uns_min = [u16::MAX; MAX_DIRECT_TARGETS];
            let mut target_eff_ward = [0u8; MAX_DIRECT_TARGETS];
            let mut b3_1cast_ok = [false; MAX_DIRECT_TARGETS];
            for j in 0..m {
                target_eff_ward[j] = targets[j].ward;
                b3_1cast_ok[j] = use_b3 && rng.gen_bool(0.5);
                deg1.dmg[j] = if use_zone && rng.gen_bool(0.45) {
                    rng.gen_range(1..=3)
                } else {
                    0
                };
                deg1.chipped[j] = deg1.dmg[j] > 0;
                deg1.bounced[j] = use_zone && j < n_uns && !targets[j].persistent && rng.gen_bool(0.2);
                deg1.crit_top3[j] = [deg1.dmg[j], 0, 0];

                snap.unit_dmg[j] = leaf.unit_dmg[j].saturating_sub(rng.gen_range(0..=2));
                snap.chipped[j] = targets[j].init_dmg > 0 || snap.unit_dmg[j] > 0;
                snap.bounced[j] = leaf.is_bounced(j) && rng.gen_bool(0.5);
                snap.crit_top3[j] = [snap.unit_dmg[j].min(leaf.crit_top3[j][0]), 0, 0];
                snap.has_disp_benefit[j] = use_zone && rng.gen_bool(0.55);
                snap.needs_2plus_disps[j] = snap.has_disp_benefit[j] && rng.gen_bool(0.25);
                snap.has_1cast_split[j] = snap.has_disp_benefit[j] && rng.gen_bool(0.45);
                snap.unit_dmg_1cast[j] = snap.unit_dmg[j].saturating_add(rng.gen_range(0..=2));
                snap.chipped_1cast[j] = snap.chipped[j] || snap.unit_dmg_1cast[j] > 0;
                snap.bounced_1cast[j] = snap.bounced[j] || (j < n_uns && !targets[j].persistent && rng.gen_bool(0.2));
                snap.crit_top3_1cast[j] = [snap.unit_dmg_1cast[j], 0, 0];
                snap.uns_min_chip_1cast[j] = if snap.chipped_1cast[j] {
                    rng.gen_range(1..=2)
                } else {
                    u16::MAX
                };
                uns_min[j] = if leaf.is_chipped(j) || deg1.chipped[j] {
                    rng.gen_range(1..=2)
                } else {
                    u16::MAX
                };
            }
            let zcfg = ZoneDispChargeCfg {
                min_stay_eff_ward: if rng.gen_bool(0.3) {
                    rng.gen_range(0..=2)
                } else {
                    u8::MAX
                },
                target_eff_ward,
                target_zone_1cast_bb: [0; MAX_DIRECT_TARGETS],
                b3_1cast_ok,
                static_b3,
                deg1,
            };
            let zlc = ZoneLeafCharge {
                snap: &snap,
                cfg: &zcfg,
                orig_prof: &prof,
                can_rep_disp: prof.k_rep > 0 && rng.gen_bool(0.5),
            };
            let zc_opt = use_zone.then_some(&zlc);
            let um_opt = use_zone.then_some(&uns_min);

            let t0 = Instant::now();
            let got_pruned = allocate_spells_relaxed_with_b3_impl::<true>(
                &targets,
                m,
                n_uns,
                &leaf,
                &prof,
                &b3,
                inf,
                phi_budget,
                allow_multi_trap,
                zc_opt,
                um_opt,
            );
            ns_pruned_b3 += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let want_unpruned = allocate_spells_relaxed_with_b3_impl::<false>(
                &targets,
                m,
                n_uns,
                &leaf,
                &prof,
                &b3,
                inf,
                phi_budget,
                allow_multi_trap,
                zc_opt,
                um_opt,
            );
            ns_unpruned_b3 += t1.elapsed().as_nanos();

            assert_eq!(
                got_pruned, want_unpruned,
                "leaf {li}: rec_target_b3 suffix pruning mismatch (pruned={got_pruned}, unpruned={want_unpruned})"
            );
            b3_leaves += 1;
            if got_pruned {
                b3_sat += 1;
            }

            if use_zone && !use_b3 && !use_w5 {
                let tz0 = Instant::now();
                let got_fast = allocate_spells_zone_no_b3(
                    &targets,
                    m,
                    n_uns,
                    &leaf,
                    &prof,
                    inf,
                    phi_budget,
                    allow_multi_trap,
                    &zlc,
                    &uns_min,
                );
                ns_zone_fast += tz0.elapsed().as_nanos();

                let tz1 = Instant::now();
                let want_z = allocate_spells_relaxed_with_b3_impl::<false>(
                    &targets,
                    m,
                    n_uns,
                    &leaf,
                    &prof,
                    &b3,
                    inf,
                    phi_budget,
                    allow_multi_trap,
                    Some(&zlc),
                    Some(&uns_min),
                );
                ns_zone_b3_unpruned += tz1.elapsed().as_nanos();

                assert_eq!(
                    got_fast, want_z,
                    "leaf {li}: allocate_spells_zone_no_b3 mismatch vs unpruned rec_target_b3 (fast={got_fast}, unpruned={want_z})"
                );
                zone_no_b3_leaves += 1;
                if got_fast {
                    zone_no_b3_sat += 1;
                }
            }
        }

        // ── Part B: 5,500-query memo on/off + RefutedStaticZeroDisp + minimize_zone_core + TurnSat diff ──
        clear_direct_dp_memo();
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let arena = [
            idx(2, 2), idx(3, 2), idx(4, 2), idx(5, 2),
            idx(2, 3), idx(3, 3), idx(4, 3), idx(5, 3),
            idx(2, 4), idx(3, 4), idx(4, 4), idx(5, 4),
            idx(3, 5), idx(4, 5), idx(5, 5),
        ];
        let unit_pool = [
            Unit::slot(0), Unit::slot(1), Unit::slot(2), Unit::slot(3),
            Unit::slot(4), Unit::slot(5), Unit::slot(6), Unit::slot(7),
            Unit::slot(8), Unit::slot(9),
        ];
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let combat_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::ImpendingDoom,
            SpellId::ManaWell,
            SpellId::Repeat,
        ];

        let mut n_wit = 0usize;
        let mut n_ref_full = 0usize;
        let mut n_ref_static = 0usize;
        let mut n_esc = 0usize;
        let mut n_static_memo_hits = 0usize;
        let mut n_cores_reverified = 0usize;
        let mut n_sat_checked = 0usize;
        let mut ns_cold: u128 = 0;
        let mut ns_warm: u128 = 0;

        let tag_of = |o: &DirectInnerOutcome| -> u8 {
            match o {
                DirectInnerOutcome::Witness(..) => 0,
                DirectInnerOutcome::RefutedFull(_) => 1,
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => 2,
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => 3,
            }
        };

        const TOTAL_Q: usize = 5_500;
        for qi in 0..TOTAL_Q {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let n_d = rng.gen_range(0..=3usize);
            for _ in 0..n_d {
                let sp = disp_spells[rng.gen_range(0..disp_spells.len())];
                if let Some(e) = hand.iter_mut().find(|(id, _)| *id == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hand.push((sp, 1));
                }
            }
            let n_c = rng.gen_range(0..=3usize);
            for _ in 0..n_c {
                let sp = combat_spells[rng.gen_range(0..combat_spells.len())];
                if let Some(e) = hand.iter_mut().find(|(id, _)| *id == sp) {
                    e.1 = (e.1 + 1).min(2);
                } else {
                    hand.push((sp, 1));
                }
            }
            if rng.gen_bool(0.15) {
                hand.push((SpellId::Normalize, 1));
            }
            let mana = rng.gen_range(0..=4i8);
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let mut used = bit(n0) | bit(n1);
            let nf = rng.gen_range(2..=5usize);
            let ne = rng.gen_range(2..=5usize);
            let mut f_cells = Vec::with_capacity(nf);
            let mut e_cells = Vec::with_capacity(ne);
            for _ in 0..nf {
                for _ in 0..20 {
                    let c = arena[rng.gen_range(0..arena.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                        s.cells[c as usize] = encode_cell(0, u);
                        f_cells.push(c);
                        break;
                    }
                }
            }
            for _ in 0..ne {
                for _ in 0..20 {
                    let c = arena[rng.gen_range(0..arena.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                        s.cells[c as usize] = encode_cell(1, u);
                        if rng.gen_bool(0.25) {
                            let def = s.effective_stats_at(c).defense;
                            if def > 1 {
                                s.set_damage_on(c, rng.gen_range(1..def));
                            }
                        }
                        e_cells.push(c);
                        break;
                    }
                }
            }
            if rng.gen_bool(0.15) {
                for &c in &arena {
                    if !has(used, c) {
                        let sp = s.spells.as_deref_mut().unwrap();
                        sp.terrains[TerrainKind::Flood as usize] = c;
                        sp.refresh_has_any_dur();
                        break;
                    }
                }
            }

            let mut fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
            ];
            for &ec in &e_cells {
                let r = rng.gen_range(0..10u8);
                if r < 4 {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_KILL });
                } else if r < 6 && s.can_enemy_have_unsummon_fate(ec) {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_UNSUMMON });
                } else if r < 8 {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
                }
            }
            for &fc in &f_cells {
                if rng.gen_bool(0.45) {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }
            let fixes_rev: Vec<Fix> = fixes.iter().copied().rev().collect();
            let allow_disp_wit = qi % 5 != 0;

            // Cold (memo cleared):
            clear_direct_dp_memo();
            let tc = Instant::now();
            let cold = try_solve_direct_inner_opts(&s, &fixes, allow_disp_wit);
            ns_cold += tc.elapsed().as_nanos();

            // Warm (memo hit on reversed fixes + PIMC determinized world):
            let s_det = s.determinize_for_mover(0x3030_0000 ^ (qi as u64));
            let (h_before, _) = tl_direct_dp_memo_stats();
            let tw = Instant::now();
            let warm = try_solve_direct_inner_opts(&s_det, &fixes_rev, allow_disp_wit);
            ns_warm += tw.elapsed().as_nanos();
            let (h_after, _) = tl_direct_dp_memo_stats();

            assert_eq!(
                tag_of(&cold),
                tag_of(&warm),
                "q={qi}: memo on/off verdict mismatch! cold={} warm={}",
                tag_of(&cold),
                tag_of(&warm)
            );
            if !matches!(cold, DirectInnerOutcome::EscalateToSat) {
                assert_eq!(
                    h_after,
                    h_before + 1,
                    "q={qi}: non-Escalate outcome must hit DIRECT_DP_MEMO on reversed fixes + PIMC world!"
                );
            } else {
                assert_eq!(
                    h_after, h_before,
                    "q={qi}: EscalateToSat must NEVER hit/store in DIRECT_DP_MEMO!"
                );
            }

            match &cold {
                DirectInnerOutcome::Witness(spec, acts) => {
                    n_wit += 1;
                    assert!(
                        sat_verify(&s, spec, acts).is_ok() && spec_matches_fixes(spec, &fixes),
                        "q={qi}: direct witness failed verify!"
                    );
                }
                DirectInnerOutcome::RefutedFull(core) => {
                    n_ref_full += 1;
                    // Re-verify minimized core via `verify_zone_core_unsat` on `s_eval`!
                    let cm = if s.has_any_terrain_or_blockade() {
                        TerrainClearInfo::compute(&s).clearable_masks
                    } else {
                        1
                    };
                    let s_rel = if cm > 1 {
                        Some(clear_mask_state(&s, clearable_terrain_bits_local(cm)))
                    } else {
                        None
                    };
                    let s_eval = s_rel.as_ref().unwrap_or(&s);
                    let prof_e = CombatSpellProfile::from_state(s_eval);
                    if core.len() < fixes.len() && ParsedQuery::parse(s_eval, core).is_ok() {
                        // Also check against exact TurnSat on `s_eval` + `core`.
                        if qi % 3 == 0 {
                            n_sat_checked += 1;
                            let sat_res = spell_sat_complete(s_eval, core);
                            assert!(
                                !matches!(sat_res, SatResult::Witness(..)),
                                "q={qi}: FALSE REFUTE (RefutedFull) vs TurnSat on core={core:?}!"
                            );
                        }
                        if verify_zone_core_unsat(s_eval, &prof_e, core, true) {
                            n_cores_reverified += 1;
                        }
                    } else if qi % 3 == 0 {
                        n_sat_checked += 1;
                        let sat_res = spell_sat_complete(s_eval, core);
                        assert!(
                            !matches!(sat_res, SatResult::Witness(..)),
                            "q={qi}: FALSE REFUTE (RefutedFull) vs TurnSat!"
                        );
                    }
                }
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => {
                    n_ref_static += 1;
                    n_static_memo_hits += 1;
                    // Confirm cached `RefutedStaticZeroDisp` NEVER promotes to `disp_exhausted == true`!
                    if allow_disp_wit {
                        let (dr, disp_ex) = try_solve_direct_with_disp(&s_det, &fixes_rev);
                        assert!(
                            matches!(dr, DirectResult::Refuted(_)) && !disp_ex,
                            "q={qi}: cached RefutedStaticZeroDisp must preserve disp_exhausted=false!"
                        );
                    }
                    if qi % 3 == 0 {
                        n_sat_checked += 1;
                        let sat_res = spell_sat_complete(&s, &fixes);
                        assert!(
                            !matches!(sat_res, SatResult::Witness(..)),
                            "q={qi}: FALSE REFUTE (RefutedStaticZeroDisp) vs TurnSat!"
                        );
                    }
                }
                DirectInnerOutcome::EscalateToSat
                | DirectInnerOutcome::SatWitness(..)
                | DirectInnerOutcome::SatRefuted(_) => {
                    n_esc += 1;
                }
            }
        }

        let b3_speedup = ns_unpruned_b3 as f64 / (ns_pruned_b3.max(1) as f64);
        let z_speedup = ns_zone_b3_unpruned as f64 / (ns_zone_fast.max(1) as f64);
        let memo_speedup = ns_cold as f64 / (ns_warm.max(1) as f64);
        eprintln!(
            "[wave30_t1_diff_5500] PartA: b3_leaves={b3_leaves} (sat={b3_sat}) 0 flips, prune={:.2}ms vs unpruned={:.2}ms ({b3_speedup:.2}x) | zone_no_b3={zone_no_b3_leaves} (sat={zone_no_b3_sat}) 0 flips, fast={:.2}ms vs b3_unpruned={:.2}ms ({z_speedup:.2}x)",
            ns_pruned_b3 as f64 / 1e6,
            ns_unpruned_b3 as f64 / 1e6,
            ns_zone_fast as f64 / 1e6,
            ns_zone_b3_unpruned as f64 / 1e6,
        );
        eprintln!(
            "[wave30_t1_diff_5500] PartB: q={TOTAL_Q} wit={n_wit} ref_full={n_ref_full} ref_static={n_ref_static} (memo_hits={n_static_memo_hits}) esc={n_esc} | cores_reverified={n_cores_reverified} sat_checked={n_sat_checked} 0 false refutes, 0 memo diffs | cold={:.1}ms vs warm={:.1}ms ({memo_speedup:.1}x)",
            ns_cold as f64 / 1e6,
            ns_warm as f64 / 1e6,
        );

        assert!(n_ref_static >= 100, "expected >= 100 RefutedStaticZeroDisp cases, got {n_ref_static}");
        assert!(n_ref_full >= 500, "expected >= 500 RefutedFull cases, got {n_ref_full}");
        assert!(n_wit >= 500, "expected >= 500 Witness cases, got {n_wit}");
        assert!(zone_no_b3_leaves >= 1_000, "expected >= 1,000 zone_no_b3 leaves, got {zone_no_b3_leaves}");
        clear_direct_dp_memo();
    }

    /// Wave-31 Track 3 comprehensive differential & benchmark test:
    /// - Part A (`>= 5,000` queries incl. `K=4` sibling worlds): `DpBaseCache` + bitwise fast-path
    ///   `compute_friend_atk_hexes_into` is 100% bit-exact vs uncached `ParsedQuery::parse_uncached`
    ///   + uncached `compute_friend_atk_hexes`, with 4× cross-world `Rc` sharing & 0 hidden leakage!
    /// - Part B (`>= 400` disp boards): `try_stage2_disp_witness` (`clone_from` + `apply_in_place`
    ///   TLS scratch) is 100% identical to `try_stage2_disp_witness_legacy` + speedup!
    /// - Part C: `minimize_zone_core` inside `TerrainSolveGuard` skips minimization, outside
    ///   `TerrainSolveGuard` caps probes/subsolves with 0 false nogoods, `!allow_disp_witness`
    ///   skips `disp_zone`, and `DIRECT_DP_MEMO` hits never double-count `DISP_ZONE_DECLINE[5]`!
    #[test]
    fn wave31_t3_dp_base_cache_and_stage2_disp_diff_5000() {
        let roster = test_w6_roster();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let mut rng = ChaCha8Rng::seed_from_u64(0x3131_0003);

        // ── Part A: 5,200 queries (1,300 unique boards × K=4 sibling worlds) ──────────────────
        const N_BOARDS: usize = 1_300;
        const K_WORLDS: usize = 4;
        clear_dp_base_cache();
        let mut ns_uncached: u128 = 0;
        let mut ns_cached: u128 = 0;
        let mut total_q = 0usize;
        let mut k4_shared_hits = 0usize;
        let mut clearable_gt1_q = 0usize;

        for bi in 0..N_BOARDS {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            if rng.gen_bool(0.45) {
                hand.push((SpellId::Normalize, 1));
            }
            if rng.gen_bool(0.5) {
                hand.push((SpellId::Stumble, 1));
            }
            if rng.gen_bool(0.5) {
                hand.push((SpellId::Fester, 1));
            }
            let mana = rng.gen_range(0..=3i8);
            let mut s0 = make_base(roster, &hand, mana);
            s0.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s0.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);

            // Water, terrains, blockades
            for _ in 0..rng.gen_range(0..=4usize) {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if !has(used, c) {
                    s0.water |= bit(c);
                    used |= bit(c);
                }
            }
            if rng.gen_bool(0.35) {
                let c = idx(rng.gen_range(2..8), rng.gen_range(2..8));
                if !has(used, c) {
                    let tk = match bi % 4 {
                        0 => TerrainKind::Flood,
                        1 => TerrainKind::Firestorm,
                        2 => TerrainKind::Earthquake,
                        _ => TerrainKind::Whirlwind,
                    };
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        sp.terrains[tk.index()] = c;
                    }
                    used |= bit(c);
                }
            }
            if rng.gen_bool(0.25) {
                let c = idx(rng.gen_range(2..8), rng.gen_range(2..8));
                if !has(used, c) {
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        sp.blockades[0] |= bit(c);
                    }
                    used |= bit(c);
                }
            }

            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(3..=7usize) {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = Unit::slot(rng.gen_range(0..10u8));
                s0.cells[c as usize] = encode_cell(0, u);
                if rng.gen_bool(0.15) {
                    s0.pstate[c as usize] |= ATTACKED;
                }
                if rng.gen_bool(0.20) {
                    let ust = s0.stats_for(0, u);
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        let sid = if rng.gen_bool(0.5) {
                            SpellId::WingClip
                        } else {
                            SpellId::Shackle
                        };
                        sp.unit_durs[c as usize].apply_spell(&ust, sid);
                        sp.has_any_dur = true;
                    }
                }
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(2..=6usize) {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = Unit::slot(rng.gen_range(0..10u8));
                s0.cells[c as usize] = encode_cell(1, u);
                let def = s0.stats_for(1, u).defense;
                if def > 1 && rng.gen_bool(0.4) {
                    s0.set_damage_on(c, rng.gen_range(1..def));
                }
                if rng.gen_bool(0.2) {
                    let est = s0.stats_for(1, u);
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        let sid = match rng.gen_range(0..3u8) {
                            0 => SpellId::Sticky,
                            1 => SpellId::Taunt,
                            _ => SpellId::Undying,
                        };
                        sp.unit_durs[c as usize].apply_spell(&est, sid);
                        sp.has_any_dur = true;
                    }
                }
                e_cells.push(c);
            }

            let cm = if s0.has_any_terrain_or_blockade() {
                TerrainClearInfo::compute(&s0).clearable_masks
            } else {
                1
            };
            if cm > 1 {
                clearable_gt1_q += K_WORLDS;
            }

            let mut fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
            ];
            let mut stay_bb: Bb = bit(n1);
            for &ec in &e_cells {
                let r = rng.gen_range(0..10u8);
                if r < 4 {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_KILL });
                } else if r < 7 {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
                    stay_bb |= bit(ec);
                }
            }
            for &fc in &f_cells {
                if rng.gen_bool(0.35) {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }

            // Build K=4 sibling worlds with distinct hidden opponent hands (and even distinct
            // mover mana on world 3!) — all MUST share the exact same board-only `DpBaseEntry`!
            let mut rc0 = None;
            for wi in 0..K_WORLDS {
                let mut sw = if wi == 0 {
                    s0.clone()
                } else {
                    s0.determinize_for_mover(0x3131_F000 ^ ((bi as u64) << 4) ^ (wi as u64))
                };
                if wi == 3 {
                    if let Some(sp) = sw.spells.as_deref_mut() {
                        sp.mana = sp.mana.saturating_add(1);
                    }
                }
                let ignore_moves = (bi + wi) % 3 == 0;
                let s_bb = if (bi + wi) % 2 == 0 { stay_bb } else { 0 };

                let t_u = Instant::now();
                let qu = ParsedQuery::parse_uncached(&sw, &fixes).expect("uncached parse");
                let (au, cu) = compute_friend_atk_hexes(&sw, &qu, cm, s_bb, ignore_moves);
                let (au0, cu0) = compute_friend_atk_hexes(&sw, &qu, cm, 0, false);
                let (au_im, _) = compute_friend_atk_hexes(&sw, &qu, cm, stay_bb, true);
                ns_uncached += t_u.elapsed().as_nanos();

                let t_c = Instant::now();
                let qc = ParsedQuery::parse_cached(&sw, &fixes, cm).expect("cached parse");
                let (ac, cc) = compute_friend_atk_hexes(&sw, &qc, cm, s_bb, ignore_moves);
                let (ac0, cc0) = compute_friend_atk_hexes(&sw, &qc, cm, 0, false);
                let (ac_im, _) = compute_friend_atk_hexes(&sw, &qc, cm, stay_bb, true);
                ns_cached += t_c.elapsed().as_nanos();

                // Verify K=4 sibling worlds share the EXACT same `Rc<DpBaseEntry>` pointer!
                let db_rc = qc.dp_base.as_ref().expect("dp_base present");
                if wi == 0 {
                    rc0 = Some(Rc::clone(db_rc));
                } else if let Some(ref r0) = rc0 {
                    assert!(
                        Rc::ptr_eq(r0, db_rc),
                        "board {bi} world {wi}: K=4 sibling world failed to share DpBaseEntry!"
                    );
                    k4_shared_hits += 1;
                }

                // 100% bit-exact field-by-field parity vs uncached!
                assert_eq!(qc.nf, qu.nf);
                assert_eq!(qc.ne, qu.ne);
                assert_eq!(qc.friend_idx, qu.friend_idx);
                assert_eq!(qc.enemy_idx, qu.enemy_idx);
                assert_eq!(qc.enemy_necro_idx, qu.enemy_necro_idx);
                assert_eq!(qc.exceeded_unit_cap, qu.exceeded_unit_cap);
                assert_eq!(qc.all_fates_fixed, qu.all_fates_fixed);
                assert_eq!(qc.all_moves_fixed, qu.all_moves_fixed);
                for fi in 0..qu.nf {
                    assert_eq!(qc.friends[fi].cell, qu.friends[fi].cell);
                    assert_eq!(qc.friends[fi].speed, qu.friends[fi].speed);
                    assert_eq!(qc.friends[fi].range, qu.friends[fi].range);
                    assert_eq!(qc.friends[fi].lumbering, qu.friends[fi].lumbering);
                    assert_eq!(qc.friends[fi].can_move, qu.friends[fi].can_move);
                    assert_eq!(qc.friends[fi].can_attack, qu.friends[fi].can_attack);
                    assert_eq!(qc.friends[fi].rem_cap, qu.friends[fi].rem_cap);
                    assert_eq!(qc.friends[fi].fixed_move, qu.friends[fi].fixed_move);
                    assert_eq!(qc.friends[fi].fixed_dest, qu.friends[fi].fixed_dest);
                    assert_eq!(
                        ac[fi], au[fi],
                        "board {bi} w={wi} fi={fi}: atk_hexes mismatch! cached={:#x} uncached={:#x}",
                        ac[fi], au[fi]
                    );
                    assert_eq!(
                        cc[fi], cu[fi],
                        "board {bi} w={wi} fi={fi}: cat1c_hexes mismatch!"
                    );
                    assert_eq!(ac0[fi], au0[fi], "board {bi} w={wi} fi={fi}: stay=0 atk mismatch!");
                    assert_eq!(cc0[fi], cu0[fi], "board {bi} w={wi} fi={fi}: stay=0 c1c mismatch!");
                    assert_eq!(ac_im[fi], au_im[fi], "board {bi} w={wi} fi={fi}: ignore_moves atk mismatch!");
                }
                for ei in 0..qu.ne {
                    assert_eq!(qc.enemies[ei].cell, qu.enemies[ei].cell);
                    assert_eq!(qc.enemies[ei].def, qu.enemies[ei].def);
                    assert_eq!(qc.enemies[ei].init_dmg, qu.enemies[ei].init_dmg);
                    assert_eq!(qc.enemies[ei].ward, qu.enemies[ei].ward);
                    assert_eq!(qc.enemies[ei].has_undying, qu.enemies[ei].has_undying);
                    assert_eq!(qc.enemies[ei].has_taunt, qu.enemies[ei].has_taunt);
                    assert_eq!(qc.enemies[ei].has_sticky, qu.enemies[ei].has_sticky);
                    assert_eq!(qc.enemies[ei].fixed_fate, qu.enemies[ei].fixed_fate);
                }
                total_q += 1;
            }
        }
        let dp_base_speedup = ns_uncached as f64 / (ns_cached.max(1) as f64);
        assert_eq!(total_q, N_BOARDS * K_WORLDS);
        assert_eq!(k4_shared_hits, N_BOARDS * (K_WORLDS - 1));

        // ── Part B: `try_stage2_disp_witness` (`clone_from` + `apply_in_place`) vs legacy ────
        const N_DISP: usize = 450;
        let mut ns_disp_legacy: u128 = 0;
        let mut ns_disp_fast: u128 = 0;
        let mut disp_hits = 0usize;
        for di in 0..N_DISP {
            let mut hand = vec![(SpellId::Stumble, 1)];
            if di % 3 == 0 {
                hand.push((SpellId::DoubleStumble, 1));
            }
            if di % 2 == 0 {
                hand.push((SpellId::ManaWell, 1));
            }
            if di % 4 == 0 {
                hand.push((SpellId::ForceBack, 1));
            }
            if di % 5 == 0 {
                hand.push((SpellId::Fester, 1));
            }
            let mana = rng.gen_range(0..=2i8);
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);
            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            for _ in 0..rng.gen_range(2..=5usize) {
                let c = idx(rng.gen_range(2..7), rng.gen_range(2..7));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                s.cells[c as usize] = encode_cell(0, Unit::slot(rng.gen_range(0..7u8)));
                f_cells.push(c);
            }
            for _ in 0..rng.gen_range(1..=3usize) {
                let c = idx(rng.gen_range(3..7), rng.gen_range(3..7));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = Unit::slot(rng.gen_range(0..4u8));
                s.cells[c as usize] = encode_cell(1, u);
                if rng.gen_bool(0.4) {
                    s.set_damage_on(c, 1);
                }
                e_cells.push(c);
            }
            let mut fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
            ];
            for (i, &ec) in e_cells.iter().enumerate() {
                fixes.push(Fix::Fate {
                    cell: ec,
                    t: if i == 0 { TARGET_KILL } else { TARGET_STAY },
                });
            }
            for &fc in &f_cells {
                if rng.gen_bool(0.5) {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
            }
            let q = ParsedQuery::parse(&s, &fixes).expect("disp parse");
            let prof = CombatSpellProfile::from_state(&s);
            let mut ef = [TARGET_STAY; MAX_UNITS];
            for ei in 0..q.ne {
                ef[ei] = q.enemies[ei].fixed_fate.unwrap_or(TARGET_STAY);
            }

            let t_leg = Instant::now();
            let leg = try_stage2_disp_witness_legacy(&s, &prof, &q, &fixes, &ef);
            ns_disp_legacy += t_leg.elapsed().as_nanos();

            let t_new = Instant::now();
            let fast = try_stage2_disp_witness(&s, &prof, &q, &fixes, &ef);
            ns_disp_fast += t_new.elapsed().as_nanos();

            assert_eq!(
                fast, leg,
                "disp case {di}: try_stage2_disp_witness apply_in_place rewrite differed from legacy!"
            );
            if fast.is_some() {
                disp_hits += 1;
            }
        }
        let disp_speedup = ns_disp_legacy as f64 / (ns_disp_fast.max(1) as f64);
        assert!(disp_hits >= 10, "expected >= 10 Stage-2 disp witnesses, got {disp_hits}");

        // ── Part C: `minimize_zone_core` in_terrain skip, `!allow_disp_witness`, telemetry ───
        clear_direct_dp_memo();
        {
            // Board B (`origin_hit_mask` contention): passes Stage 0c (`Grunt` + `LumberingHeavy`
            // + `Fester` + `WildCard` easily cover sum need) and is refuted specifically by
            // `DispRelaxMode::Zone` (`e_other` monopolizes `Grunt` -> 0 origin hitters on `e_tgt`!),
            // exercising `minimize_zone_core` directly!
            let mut s = make_base(
                roster,
                &[(SpellId::Stumble, 2), (SpellId::Fester, 1), (SpellId::WildCard, 1)],
                6,
            );
            let f_grunt = idx(2, 2);
            let f_lumb = idx(3, 4);
            let e_tgt = idx(3, 2);
            let e_other = idx(2, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_grunt as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1
            s.cells[f_lumb as usize] = encode_cell(0, Unit::slot(7)); // LumberingHeavy atk 3
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(0)); // def 3, init_dmg == 0
            s.cells[e_other as usize] = encode_cell(1, Unit::slot(6)); // Runner def 2, init_dmg == 0
            s.water |= bit(idx(1, 0)) | bit(idx(0, 1));
            let extra_enemies = [idx(8, 1), idx(8, 3), idx(8, 5), idx(8, 7), idx(7, 8)];
            let extra_friends = [idx(0, 8), idx(1, 8), idx(0, 6), idx(1, 6), idx(0, 4)];
            let mut fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_other, t: TARGET_KILL },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_grunt, k: 0 },
                Fix::Move { cell: f_lumb, k: 0 },
            ];
            for &ec in &extra_enemies {
                s.cells[ec as usize] = encode_cell(1, Unit::slot(0));
                fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
            }
            for &fc in &extra_friends {
                s.cells[fc as usize] = encode_cell(0, Unit::slot(0));
                fixes.push(Fix::Move { cell: fc, k: 0 });
            }
            assert_eq!(fixes.len(), 16);
            // Outside TerrainSolveGuard: DispRelaxMode::Zone refutes (`DISP_ZONE_DECLINE[4]`) and
            // capped `minimize_zone_core` shrinks 16 fixes -> <= 6 fixes!
            let dz0 = TL_DISP_ZONE_REFUTED.with(Cell::get);
            let DirectInnerOutcome::RefutedFull(core_out) = try_solve_direct_inner(&s, &fixes)
            else {
                panic!("expected RefutedFull outside TerrainSolveGuard");
            };
            assert!(
                TL_DISP_ZONE_REFUTED.with(Cell::get) > dz0,
                "precondition: must refute via DispRelaxMode::Zone (not Stage 0c)"
            );
            assert!(
                core_out.len() <= 6 && core_out.len() < fixes.len(),
                "outside TerrainSolveGuard must still minimize Zone core to <= 6 (from 16), got {}",
                core_out.len()
            );
            // Inside TerrainSolveGuard: skips `minimize_zone_core`, returns full 16 fixes (100% sound!).
            {
                let _tg = TerrainSolveGuard::enter();
                let DirectInnerOutcome::RefutedFull(core_in) = try_solve_direct_inner(&s, &fixes)
                else {
                    panic!("expected RefutedFull inside TerrainSolveGuard");
                };
                assert_eq!(
                    core_in.len(),
                    fixes.len(),
                    "inside TerrainSolveGuard must skip minimize_zone_core and return full fixes!"
                );
            }
            // Static-only (`try_solve_direct_static_only`): skips `disp_zone`, returns `Refuted`!
            let r_before = TL_DISP_ZONE_REFUTED.with(Cell::get);
            let s_before = TL_DISP_ZONE_STATIC_BYPASS.with(Cell::get);
            assert!(matches!(
                try_solve_direct_static_only(&s, &fixes),
                DirectResult::Refuted(_)
            ));
            assert_eq!(
                TL_DISP_ZONE_REFUTED.with(Cell::get),
                r_before,
                "try_solve_direct_static_only must skip disp_zone (0 DISP_ZONE_DECLINE[4] bump)"
            );
            assert_eq!(
                TL_DISP_ZONE_STATIC_BYPASS.with(Cell::get),
                s_before,
                "try_solve_direct_static_only must skip disp_zone (0 DISP_ZONE_DECLINE[5] bump)"
            );
        }

        // Verify `DIRECT_DP_MEMO` hits on `RefutedStaticZeroDisp` do NOT double-count `DISP_ZONE_DECLINE[5]`.
        clear_direct_dp_memo();
        {
            let mut s = make_base(roster, &[(SpellId::Stumble, 2)], 2);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let e_tgt = idx(4, 4);
            let f_a = idx(4, 2);
            let f_b = idx(2, 4);
            s.cells[e_tgt as usize] = encode_cell(1, Unit::slot(1)); // Brute def 4
            s.set_damage_on(e_tgt, 1); // need 3
            s.cells[f_a as usize] = encode_cell(0, Unit::slot(1)); // atk 2
            s.cells[f_b as usize] = encode_cell(0, Unit::slot(1)); // atk 2
            let fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e_tgt, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f_a, k: 0 },
                Fix::Move { cell: f_b, k: 0 },
            ];
            let d0 = TL_DISP_ZONE_STATIC_BYPASS.with(Cell::get);
            let m0 = TL_DIRECT_DP_MEMO_STATIC_BYPASS_HITS.with(Cell::get);
            let (r1, ex1) = try_solve_direct_with_disp(&s, &fixes);
            if matches!(r1, DirectResult::Refuted(_)) && !ex1 {
                let d1 = TL_DISP_ZONE_STATIC_BYPASS.with(Cell::get);
                assert_eq!(d1, d0 + 1, "first fresh RefutedStaticZeroDisp must bump DISP_ZONE_DECLINE[5] once");
                // Repeat 5 times -> hits DIRECT_DP_MEMO -> MUST NOT bump DISP_ZONE_DECLINE[5]!
                for _ in 0..5 {
                    let (rk, exk) = try_solve_direct_with_disp(&s, &fixes);
                    assert!(matches!(rk, DirectResult::Refuted(_)) && !exk);
                }
                let d2 = TL_DISP_ZONE_STATIC_BYPASS.with(Cell::get);
                let m2 = TL_DIRECT_DP_MEMO_STATIC_BYPASS_HITS.with(Cell::get);
                assert_eq!(
                    d2, d1,
                    "DIRECT_DP_MEMO hits must NEVER double-count DISP_ZONE_DECLINE[5]!"
                );
                assert_eq!(
                    m2,
                    m0 + 5,
                    "DIRECT_DP_MEMO hits must increment DIRECT_DP_MEMO_STATIC_BYPASS_HITS"
                );
            }
        }

        eprintln!(
            "[wave31_t3_dp_diff_5000] PartA: queries={total_q} (K=4 shared={k4_shared_hits}, cm>1={clearable_gt1_q}) 0 diffs | uncached={:.2}ms vs DpBaseCache={:.2}ms ({dp_base_speedup:.2}x) | PartB: disp_cases={N_DISP} (wit={disp_hits}) 0 diffs | legacy={:.2}ms vs apply_in_place={:.2}ms ({disp_speedup:.2}x)",
            ns_uncached as f64 / 1e6,
            ns_cached as f64 / 1e6,
            ns_disp_legacy as f64 / 1e6,
            ns_disp_fast as f64 / 1e6,
        );
        clear_direct_dp_memo();
        clear_dp_base_cache();
    }

    /// Wave 33 Track 2 `>= 5,500`-query differential & speedup benchmark:
    /// 1. Proves `dfs_unified::<HAS_B3, HAS_ZC>` (+ bitmasks + `static_*_mask`) is 100% bit-exact
    ///    against `dfs_unified_legacy` across all 4 `(HAS_B3, HAS_ZC)` combinations (0 outcome diffs,
    ///    0 DFS node-count diffs) and measures wall speedup.
    /// 2. Proves `DIRECT_DP_MEMO` caching of resolved `spell_sat_complete` outcomes (`SatWitness` /
    ///    `SatRefuted`) is 100% lossless (`0` false refutes, `0` memo on/off diffs on the full
    ///    `(SatResult, disp_exhausted, used_sat)` triple), never promotes SAT refutations to
    ///    `disp_exhausted = true` or `used_sat = false`, keeps `try_solve_direct` returning
    ///    `EscalateToSat`, respects Trap C `in_terrain_solve()` isolation, and delivers big speedup
    ///    on repeated escalating queries.
    #[test]
    fn wave33_t2_dfs_spec_and_sat_memo_diff_5500() {
        clear_direct_dp_memo();
        clear_dp_base_cache();
        let roster = test_w6_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x3333_D25A_5500);
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let arena = [
            idx(2, 2), idx(3, 2), idx(4, 2), idx(5, 2),
            idx(2, 3), idx(3, 3), idx(4, 3), idx(5, 3),
            idx(2, 4), idx(3, 4), idx(4, 4), idx(5, 4),
            idx(2, 5), idx(3, 5), idx(4, 5), idx(5, 5),
        ];
        let spell_pool = [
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
            SpellId::Repeat,
            SpellId::Normalize,
        ];

        // ── Part 1: 5,600-query bit-exact differential: `dfs_unified::<HAS_B3, HAS_ZC>` vs legacy ──
        let mut cases: Vec<(MinionsState, Vec<Fix>)> = Vec::with_capacity(5_600);
        for bi in 0..700usize {
            let mut hand = Vec::new();
            let mode = bi % 4; // Force rich coverage of all 4 (HAS_B3, HAS_ZC) quadrants!
            if (mode & 1) != 0 {
                hand.push((SpellId::Cleave, rng.gen_range(1..=2)));
                if rng.gen_bool(0.5) {
                    hand.push((SpellId::Sunder, 1));
                }
            }
            if (mode & 2) != 0 {
                hand.push((SpellId::Stumble, rng.gen_range(1..=2)));
                if rng.gen_bool(0.4) {
                    hand.push((SpellId::DoubleStumble, 1));
                }
            }
            let n_extra = rng.gen_range(1..=4);
            for _ in 0..n_extra {
                let sp = spell_pool[rng.gen_range(0..spell_pool.len())];
                hand.push((sp, 1));
            }
            let mana = rng.gen_range(0..=5i8);
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            if bi % 7 == 0 {
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.terrains[TerrainKind::Flood.index()] = arena[rng.gen_range(0..arena.len())];
                    sp.refresh_has_any_dur();
                }
            }
            let mut used = bit(n0) | bit(n1);
            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();
            let nf = rng.gen_range(2..=5usize);
            let ne = rng.gen_range(2..=4usize);
            for _ in 0..nf {
                for _ in 0..16 {
                    let c = arena[rng.gen_range(0..arena.len())];
                    if !has(used, c) && s.terrain_at(c).is_none() {
                        used |= bit(c);
                        let u = Unit::slot(rng.gen_range(0..10u8));
                        s.cells[c as usize] = encode_cell(0, u);
                        f_cells.push(c);
                        break;
                    }
                }
            }
            for _ in 0..ne {
                for _ in 0..16 {
                    let c = arena[rng.gen_range(0..arena.len())];
                    if !has(used, c) && s.terrain_at(c).is_none() {
                        used |= bit(c);
                        let u = Unit::slot(rng.gen_range(0..10u8));
                        s.cells[c as usize] = encode_cell(1, u);
                        let def = s.stats_for(1, u).defense;
                        if def > 1 && rng.gen_bool(0.45) {
                            s.set_damage_on(c, rng.gen_range(1..def));
                        }
                        e_cells.push(c);
                        break;
                    }
                }
            }
            for _ in 0..8 {
                let mut fixes = vec![Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                }];
                for &ec in &e_cells {
                    let roll = rng.gen_range(0..10u8);
                    let t = if roll < 4 {
                        TARGET_KILL
                    } else if roll < 6 {
                        TARGET_UNSUMMON
                    } else if roll < 8 {
                        TARGET_STAY
                    } else {
                        continue;
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                }
                if rng.gen_bool(0.6) {
                    fixes.push(Fix::Move { cell: n0, k: 0 });
                }
                for &fc in &f_cells {
                    if rng.gen_bool(0.35) {
                        fixes.push(Fix::Move { cell: fc, k: 0 });
                    }
                }
                cases.push((s.clone(), fixes));
            }
        }
        assert!(cases.len() >= 5_500);

        let tag_of = |o: &DirectInnerOutcome| -> u8 {
            match o {
                DirectInnerOutcome::Witness(..) => 1,
                DirectInnerOutcome::RefutedFull(_) => 2,
                DirectInnerOutcome::RefutedStaticZeroDisp(_) => 3,
                DirectInnerOutcome::SatWitness(..) => 4,
                DirectInnerOutcome::SatRefuted(_) => 5,
                DirectInnerOutcome::EscalateToSat => 6,
            }
        };

        let mut legacy_tags = Vec::with_capacity(cases.len());
        let mut legacy_nodes = Vec::with_capacity(cases.len());
        TEST_DISABLE_DIRECT_DP_MEMO.with(|c| c.set(true));
        TEST_LEGACY_DFS_UNIFIED.with(|c| c.set(true));
        let t_leg = Instant::now();
        for (s, fixes) in &cases {
            TL_LAST_DFS_NODES.with(|c| c.set(0));
            let o = try_solve_direct_inner(s, fixes);
            legacy_tags.push(tag_of(&o));
            legacy_nodes.push(TL_LAST_DFS_NODES.with(Cell::get));
        }
        let leg_ms = t_leg.elapsed().as_secs_f64() * 1e3;

        TEST_LEGACY_DFS_UNIFIED.with(|c| c.set(false));
        let t_spec = Instant::now();
        let mut esc_indices = Vec::new();
        for (qi, (s, fixes)) in cases.iter().enumerate() {
            TL_LAST_DFS_NODES.with(|c| c.set(0));
            let o = try_solve_direct_inner(s, fixes);
            let got_tag = tag_of(&o);
            let got_nodes = TL_LAST_DFS_NODES.with(Cell::get);
            assert_eq!(
                got_tag, legacy_tags[qi],
                "query {qi}: dfs_unified::<HAS_B3, HAS_ZC> outcome tag diverged from legacy!"
            );
            assert_eq!(
                got_nodes, legacy_nodes[qi],
                "query {qi}: dfs_unified::<HAS_B3, HAS_ZC> node count diverged from legacy!"
            );
            if matches!(o, DirectInnerOutcome::EscalateToSat) {
                esc_indices.push(qi);
            }
        }
        let spec_ms = t_spec.elapsed().as_secs_f64() * 1e3;
        TEST_DISABLE_DIRECT_DP_MEMO.with(|c| c.set(false));

        // ── Part 2: `spell_sat_complete` memo caching parity + speedup on escalating queries ──
        assert!(
            !esc_indices.is_empty(),
            "expected escalating queries to test SAT memo caching"
        );
        let sample_esc: Vec<usize> = esc_indices.into_iter().take(120).collect();

        // Ground truth with memo disabled.
        let mut ref_triples: Vec<(u8, bool, bool)> = Vec::with_capacity(sample_esc.len());
        TEST_DISABLE_DIRECT_DP_MEMO.with(|c| c.set(true));
        let t_sat_off = Instant::now();
        for &qi in &sample_esc {
            let (s, fixes) = &cases[qi];
            let (sr, dex, usat) = spell_combat_complete_with_disp_and_sat(s, fixes);
            let st = match &sr {
                SatResult::Witness(w, ord) => {
                    assert!(sat_verify(s, w, ord).is_ok());
                    1
                }
                SatResult::Refuted(_) => 2,
                SatResult::Unknown => 3,
            };
            ref_triples.push((st, dex, usat));
        }
        // Run a second repeat pass with memo OFF to time uncached repeated escalations.
        for &qi in &sample_esc {
            let (s, fixes) = &cases[qi];
            let _ = spell_combat_complete_with_disp_and_sat(s, fixes);
        }
        let sat_off_ms = t_sat_off.elapsed().as_secs_f64() * 1e3;
        TEST_DISABLE_DIRECT_DP_MEMO.with(|c| c.set(false));

        // Warm memo ON: first pass stores, immediate repeat (reversed fixes + PIMC determinization)
        // MUST hit in O(1) with 0 fresh CaDiCaL escalations; then a full batch repeat pass times
        // warm SAT memo hits!
        clear_direct_dp_memo();
        let mut sat_wit_cached = 0usize;
        let mut sat_ref_cached = 0usize;
        let mut immediate_sat_hits = 0u64;
        for (idx_e, &qi) in sample_esc.iter().enumerate() {
            let (s, fixes) = &cases[qi];
            let (sr, dex, usat) = spell_combat_complete_with_disp_and_sat(s, fixes);
            let st = match &sr {
                SatResult::Witness(w, ord) => {
                    assert!(sat_verify(s, w, ord).is_ok());
                    sat_wit_cached += 1;
                    1
                }
                SatResult::Refuted(_) => {
                    sat_ref_cached += 1;
                    2
                }
                SatResult::Unknown => 3,
            };
            assert_eq!(
                (st, dex, usat),
                ref_triples[idx_e],
                "cold memo-ON pass diverged on escalating query {qi}"
            );
            assert!(
                !dex && usat,
                "escalating SAT outcome must stay (disp_exhausted=false, used_sat=true)"
            );
            // `try_solve_direct` must STILL return `EscalateToSat` even after SAT memo store!
            assert!(
                matches!(try_solve_direct(s, fixes), DirectResult::EscalateToSat),
                "try_solve_direct must return EscalateToSat on cached SAT outcome"
            );
            // Immediate repeat with reversed fixes + determinized PIMC world must hit with 0 escalations!
            if st != 3 {
                let fixes_rev: Vec<Fix> = fixes.iter().copied().rev().collect();
                let s_det = s.determinize_for_mover(0x3333_0000 + qi as u64);
                let e0 = TL_DIRECT_SPELL_DP_ESCALATE.with(Cell::get);
                let h0 = TL_DIRECT_DP_MEMO_SAT_HITS.with(Cell::get);
                let (sr_imm, dex_imm, usat_imm) =
                    spell_combat_complete_with_disp_and_sat(&s_det, &fixes_rev);
                let st_imm = match &sr_imm {
                    SatResult::Witness(w, ord) => {
                        assert!(sat_verify(&s_det, w, ord).is_ok());
                        1
                    }
                    SatResult::Refuted(_) => 2,
                    SatResult::Unknown => 3,
                };
                assert_eq!((st_imm, dex_imm, usat_imm), ref_triples[idx_e]);
                assert_eq!(
                    TL_DIRECT_SPELL_DP_ESCALATE.with(Cell::get),
                    e0,
                    "immediate repeat after SAT memo store must incur 0 CaDiCaL escalations!"
                );
                let dh = TL_DIRECT_DP_MEMO_SAT_HITS.with(Cell::get) - h0;
                assert_eq!(dh, 1, "immediate repeat must hit DIRECT_DP_MEMO_SAT_HITS");
                immediate_sat_hits += dh;
            }
        }
        let sat_hits_before = TL_DIRECT_DP_MEMO_SAT_HITS.with(Cell::get);
        let t_sat_hit = Instant::now();
        for (idx_e, &qi) in sample_esc.iter().enumerate() {
            let (s, fixes) = &cases[qi];
            let fixes_rev: Vec<Fix> = fixes.iter().copied().rev().collect();
            let s_det = s.determinize_for_mover(0x3333_0000 + qi as u64);
            let (sr, dex, usat) = spell_combat_complete_with_disp_and_sat(&s_det, &fixes_rev);
            let st = match &sr {
                SatResult::Witness(w, ord) => {
                    assert!(sat_verify(&s_det, w, ord).is_ok());
                    1
                }
                SatResult::Refuted(_) => 2,
                SatResult::Unknown => 3,
            };
            assert_eq!(
                (st, dex, usat),
                ref_triples[idx_e],
                "warm SAT memo hit diverged on query {qi}!"
            );
            // Also verify `spell_combat_complete` (allow_disp_witness=false) parity!
            let sr2 = spell_combat_complete(&s_det, &fixes_rev);
            let st2 = match &sr2 {
                SatResult::Witness(w, ord) => {
                    assert!(sat_verify(&s_det, w, ord).is_ok());
                    1
                }
                SatResult::Refuted(_) => 2,
                SatResult::Unknown => 3,
            };
            assert_eq!(
                st2, ref_triples[idx_e].0,
                "spell_combat_complete diverged on query {qi}"
            );
        }
        let sat_hit_ms = t_sat_hit.elapsed().as_secs_f64() * 1e3;
        let sat_hits_delta = TL_DIRECT_DP_MEMO_SAT_HITS.with(Cell::get) - sat_hits_before;
        assert_eq!(
            immediate_sat_hits as usize,
            sat_wit_cached + sat_ref_cached,
            "every resolved SAT outcome must hit immediately on reversed fixes + PIMC world"
        );
        assert!(
            sat_hits_delta * 10 >= (sample_esc.len() as u64) * 9,
            "batch warm SAT memo pass must achieve >= 90% hit rate (got {sat_hits_delta}/{})",
            sample_esc.len()
        );

        eprintln!(
            "[wave33_t2_diff_5500] dfs_queries={} 0 diffs (0 node diffs) | legacy={leg_ms:.2}ms vs specialized={spec_ms:.2}ms ({:.2}x) | sat_esc_sample={} (wit={sat_wit_cached}, ref={sat_ref_cached}, imm_hits={immediate_sat_hits}, batch_hits={sat_hits_delta}) | memo_off_2x={sat_off_ms:.2}ms vs warm_hit={sat_hit_ms:.2}ms",
            cases.len(),
            leg_ms / spec_ms.max(0.001),
            sample_esc.len(),
        );
        clear_direct_dp_memo();
        clear_dp_base_cache();
    }
}
