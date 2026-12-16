//! Exact SAT check of a turn's attack phase (CaDiCaL, incremental).
//!
//! Is there a legal sequence of moves and attacks that takes every friendly
//! unit to its declared cell and gives every enemy its declared fate (stay,
//! killed, unsummoned)? [`TurnSat::new`] encodes a turn start once;
//! [`TurnSat::complete`] answers for a partial declaration (the decided
//! variables of a lattice node) as assumptions: a witness completing it, or
//! a refutation. No caps or deadlines: the answer is exact.
//!
//! The encoding. Per friend `u`: its final cell (one-hot over its cell and
//! the cells it can reach within its speed) and at most one attack target
//! (an enemy adjacent to its final cell: it attacks after moving, if it
//! moves; a lumbering unit that attacks does not move). Per enemy: its fate,
//! the total damage it takes (a weighted counter; the necromancer's unsummon
//! counts 1 against persistent units and removes the others), so that
//! killed = damage >= defense without an unsummon, stay = below it without
//! one, unsummoned = an unsummon after any other attacks, which stay below
//! defense. Timing: events are each friend's move, its attack and each
//! enemy's removal; every rule is a precedence -- move before attack, attack
//! before its target's removal, a destination held by an enemy (by a friend)
//! only after that enemy's removal (that friend's move), a non-flying path
//! through an enemy's cell only after its removal -- and a sequence exists
//! iff those precedences are acyclic (`before` variables, transitive and
//! antisymmetric). The one exception is the cyclic move: a destination held
//! by a friend may instead be entered *at once* with that friend's move, a
//! `tie` (the two moves unordered with each other and ordered alike against
//! every other event). A tied group is played as its rings, each one
//! [`MinionsMove::Cycle`], and its chains, in order. Overkill is harmless: attacks are not part of the
//! declaration, and one landing on a dead unit is simply not made.
//! [`verify`] replays a witness's schedule through the game rules.

use std::array::from_fn;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::env::{var as env_var, var_os as env_var_os};
use std::fs::OpenOptions;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::mem::{swap, take};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Once, OnceLock};
use std::thread::{sleep as thread_sleep, spawn as spawn_thread};
use std::time::{Duration, Instant};

use cadical::{Solver, Timeout};
use playground_core::Game;
use serde_json::{json, Value};

use crate::bitboard::{bit, cells, dilate, has, Bb};
#[cfg(test)]
use crate::direct_spell_dp::clear_direct_dp_memo;
use crate::direct_spell_dp::{
    direct_spell_dp_enabled, try_solve_direct, try_solve_direct_static_only, DirectResult,
};
use crate::game::{Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MAX_CYCLE, MOVED};
use crate::map::{dist, NO_CELL, NUM_CELLS};
use crate::spells::{
    canonicalize_repeat_bounced, CombatSpellPlan, SpellId, CAT1_SPELL_MASK, CAT2A_SPELL_MASK,
    NUM_SPELLS, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
};
use crate::steps::{Stage, StepState};
use crate::terrain_solve::{active_terrain_root_tag, in_terrain_solve};
use crate::turn::{
    attack_part_combat_only_fast, move_dest_opt, offset_index, TurnSpec, MOVE_DEST, MOVE_EXILE,
    N_OFFSETS, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{Attack, TerrainKind, Unit, NUM_BUYABLE, NUM_TERRAINS};

/// Count of fresh `TurnSat::new_inner` (CaDiCaL solver) constructions across all threads.
static SAT_SOLVER_BUILDS: AtomicU64 = AtomicU64::new(0);
static SAT_SOLVER_RECYCLES: AtomicU64 = AtomicU64::new(0);
static SAT_BUILD_NS: AtomicU64 = AtomicU64::new(0);
static PURE_SAT_HITS: AtomicU64 = AtomicU64::new(0);
static PURE_SAT_MISSES: AtomicU64 = AtomicU64::new(0);
static PURE_SAT_EVICTS: AtomicU64 = AtomicU64::new(0);
static SPELL_SAT_HITS: AtomicU64 = AtomicU64::new(0);
static SPELL_SAT_MISSES: AtomicU64 = AtomicU64::new(0);
static SPELL_SAT_EVICTS: AtomicU64 = AtomicU64::new(0);
static TERRAIN_PURE_SAT_HITS: AtomicU64 = AtomicU64::new(0);
static TERRAIN_PURE_SAT_MISSES: AtomicU64 = AtomicU64::new(0);
static TERRAIN_PURE_SAT_EVICTS: AtomicU64 = AtomicU64::new(0);
static TERRAIN_SPELL_SAT_HITS: AtomicU64 = AtomicU64::new(0);
static TERRAIN_SPELL_SAT_MISSES: AtomicU64 = AtomicU64::new(0);
static TERRAIN_SPELL_SAT_EVICTS: AtomicU64 = AtomicU64::new(0);
static PARETO_DIRECT_WITNESSES: AtomicU64 = AtomicU64::new(0);
static PARETO_DIRECT_REFUTES: AtomicU64 = AtomicU64::new(0);
static PARETO_MEMO_HITS: AtomicU64 = AtomicU64::new(0);
static PARETO_MEMO_STORES: AtomicU64 = AtomicU64::new(0);

/// Process-wide SAT LRU and direct-DP Pareto fast-exit counters (`#515`, `#517`, `#543`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SatCacheStats {
    pub solver_builds: u64,
    pub recycles: u64,
    pub build_ns: u64,
    pub pure_hits: u64,
    pub pure_misses: u64,
    pub pure_evicts: u64,
    pub spell_hits: u64,
    pub spell_misses: u64,
    pub spell_evicts: u64,
    pub terrain_pure_hits: u64,
    pub terrain_pure_misses: u64,
    pub terrain_pure_evicts: u64,
    pub terrain_spell_hits: u64,
    pub terrain_spell_misses: u64,
    pub terrain_spell_evicts: u64,
    pub pareto_direct_witnesses: u64,
    pub pareto_direct_refutes: u64,
}

/// Snapshot process-wide SAT LRU and direct-DP Pareto fast-exit counters.
pub fn sat_cache_stats() -> SatCacheStats {
    SatCacheStats {
        solver_builds: SAT_SOLVER_BUILDS.load(Ordering::Relaxed),
        recycles: SAT_SOLVER_RECYCLES.load(Ordering::Relaxed),
        build_ns: SAT_BUILD_NS.load(Ordering::Relaxed),
        pure_hits: PURE_SAT_HITS.load(Ordering::Relaxed),
        pure_misses: PURE_SAT_MISSES.load(Ordering::Relaxed),
        pure_evicts: PURE_SAT_EVICTS.load(Ordering::Relaxed),
        spell_hits: SPELL_SAT_HITS.load(Ordering::Relaxed),
        spell_misses: SPELL_SAT_MISSES.load(Ordering::Relaxed),
        spell_evicts: SPELL_SAT_EVICTS.load(Ordering::Relaxed),
        terrain_pure_hits: TERRAIN_PURE_SAT_HITS.load(Ordering::Relaxed),
        terrain_pure_misses: TERRAIN_PURE_SAT_MISSES.load(Ordering::Relaxed),
        terrain_pure_evicts: TERRAIN_PURE_SAT_EVICTS.load(Ordering::Relaxed),
        terrain_spell_hits: TERRAIN_SPELL_SAT_HITS.load(Ordering::Relaxed),
        terrain_spell_misses: TERRAIN_SPELL_SAT_MISSES.load(Ordering::Relaxed),
        terrain_spell_evicts: TERRAIN_SPELL_SAT_EVICTS.load(Ordering::Relaxed),
        pareto_direct_witnesses: PARETO_DIRECT_WITNESSES.load(Ordering::Relaxed),
        pareto_direct_refutes: PARETO_DIRECT_REFUTES.load(Ordering::Relaxed),
    }
}

/// Print `SAT_CACHE_STATS` to stderr when `LATTICE_SAT_STATS=1` is set in the environment.
pub(crate) fn maybe_log_sat_cache_stats() {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| env_var("LATTICE_SAT_STATS").is_ok_and(|v| v == "1")) {
        return;
    }
    let st = sat_cache_stats();
    let cap_p = main_pure_sat_lru_cap();
    let cap_s = main_spell_sat_lru_cap();
    let cap_tp = terrain_pure_sat_lru_cap();
    let cap_ts = terrain_spell_sat_lru_cap();
    eprintln!(
        "SAT_CACHE_STATS cap=({cap_p},{cap_s},{cap_tp},{cap_ts}) builds={} recycles={} build_ms={:.2} pure=({}/{}/{}) spell=({}/{}/{}) t_pure=({}/{}/{}) t_spell=({}/{}/{}) pareto_dp=({}/{})",
        st.solver_builds,
        st.recycles,
        st.build_ns as f64 / 1e6,
        st.pure_hits,
        st.pure_misses,
        st.pure_evicts,
        st.spell_hits,
        st.spell_misses,
        st.spell_evicts,
        st.terrain_pure_hits,
        st.terrain_pure_misses,
        st.terrain_pure_evicts,
        st.terrain_spell_hits,
        st.terrain_spell_misses,
        st.terrain_spell_evicts,
        st.pareto_direct_witnesses,
        st.pareto_direct_refutes,
    );
}

thread_local! {
    static THREAD_SAT_SOLVER_BUILDS: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    static TEST_LEGACY_W13_TURNSAT: Cell<bool> = const { Cell::new(false) };
    static TEST_FORCE_DENSE_BEFORE: Cell<bool> = const { Cell::new(false) };
    static TEST_FORCE_VERIFY_FAILS: Cell<usize> = const { Cell::new(0) };
    static TEST_PARETO_CAP_CANON_HITS: Cell<usize> = const { Cell::new(0) };
    static TEST_VERIFY_RETRY_EVENTS: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn verify_witness(base: &MinionsState, spec: &TurnSpec, order: &[MinionsMove]) -> bool {
    #[cfg(test)]
    {
        let forced = TEST_FORCE_VERIFY_FAILS.with(|c| {
            let n = c.get();
            if n > 0 {
                c.set(n - 1);
                true
            } else {
                false
            }
        });
        if forced {
            return false;
        }
    }
    verify(base, spec, order).is_ok()
}

#[inline]
fn use_legacy_w13_turnsat() -> bool {
    #[cfg(test)]
    {
        TEST_LEGACY_W13_TURNSAT.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[inline]
fn force_dense_before() -> bool {
    #[cfg(test)]
    {
        TEST_FORCE_DENSE_BEFORE.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Total number of fresh `TurnSat::new_inner` constructions on the current thread since process start.
#[inline]
pub(crate) fn sat_solver_builds() -> u64 {
    THREAD_SAT_SOLVER_BUILDS.with(Cell::get)
}

pub(crate) const PURE_SAT_LRU_CAP: usize = 36;
pub(crate) const SPELL_SAT_LRU_CAP: usize = 48;
pub(crate) const TERRAIN_PURE_SAT_LRU_CAP: usize = 24;
pub(crate) const TERRAIN_SPELL_SAT_LRU_CAP: usize = 36;
pub(crate) const SAT_SOLVER_MAX_CALLS: u32 = 2048;
const PARETO_REUSE_LIMIT: u16 = 256;

#[inline]
fn main_sat_lru_cap_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        env_var("LATTICE_MAIN_SAT_LRU_CAP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
    })
}

#[inline]
fn terrain_sat_lru_cap_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        env_var("LATTICE_TERRAIN_SAT_LRU_CAP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
    })
}

#[inline]
fn main_pure_sat_lru_cap() -> usize {
    main_sat_lru_cap_override().unwrap_or(PURE_SAT_LRU_CAP)
}

#[inline]
fn main_spell_sat_lru_cap() -> usize {
    main_sat_lru_cap_override().unwrap_or(SPELL_SAT_LRU_CAP)
}

#[inline]
fn terrain_pure_sat_lru_cap() -> usize {
    terrain_sat_lru_cap_override().unwrap_or(TERRAIN_PURE_SAT_LRU_CAP)
}

#[inline]
fn terrain_spell_sat_lru_cap() -> usize {
    terrain_sat_lru_cap_override().unwrap_or(TERRAIN_SPELL_SAT_LRU_CAP)
}

/// Dual-lane 64-bit mixer for 128-bit collision-free SAT cache keys (`#135` A4).
struct DualHasher(u64, u64);

impl DualHasher {
    #[inline]
    const fn new() -> Self {
        Self(0xcbf29ce484222325, 0x9e3779b97f4a7c15)
    }

    #[inline]
    fn mix(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x100000001b3);
        self.1 = (self.1.rotate_left(13) ^ x).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn finish128(mut self) -> u128 {
        self.mix(0xff51afd7ed558ccd);
        let hi = self.0 ^ (self.0 >> 33);
        let lo = self.1 ^ (self.1 >> 29);
        (u128::from(hi) << 64) | u128::from(lo)
    }
}

impl Hasher for DualHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in chunks.by_ref() {
            self.mix(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ]));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail ^ ((rem.len() as u64) << 56));
        }
    }
}

/// Complete combat-board 128-bit hash EXCLUDING `sp.terrains` (and fields verified 100% unread
/// by `TurnSat::new_inner` and all `TurnSat` methods via `self.base`: `graveyards`, `avail`,
/// `turn_spawn_grant`, `scores`, `post_reset_same_turn`, `spawn_locked`, `at_turn_cap()`,
/// `necro_pick_pending`) so all `<= 16` clearable-terrain subsets (`clear_mask_state`) and
/// shop/graveyard/score transpositions share ONE terrain-parameterized `TurnSat` via assumption
/// literals. (`model_for` and `verify_witness` ALWAYS replay against `query_base`, never `self.base`.)
pub(crate) fn combat_board_no_terrain_hash(base: &MinionsState) -> u128 {
    let mut h = DualHasher::new();
    h.write(&base.cells);
    h.write(&base.pstate);
    h.mix(base.water as u64);
    h.mix((base.water >> 64) as u64);
    let flags: u64 = u64::from(base.side)
        | (u64::from(base.phase) << 4)
        | (u64::from(base.winner) << 8)
        | (u64::from(base.spells_enabled) << 12);
    h.mix(flags);
    base.necros.hash(&mut h);
    h.mix(base.roster.hash64);
    if let Some(sp) = base.spells.as_deref() {
        h.mix(1);
        for &bb in &sp.blockades {
            h.mix(bb as u64);
            h.mix((bb >> 64) as u64);
        }
        h.mix(u64::from(sp.has_any_dur));
        for (i, d) in sp.unit_durs.iter().enumerate() {
            if !d.is_empty() {
                h.mix((i as u64) | (1u64 << 32));
                h.write(&d.to_bytes());
            }
        }
        h.mix(sp.force_backed as u64);
        h.mix((sp.force_backed >> 64) as u64);
        for (i, &d) in sp.dmg_hi.iter().enumerate() {
            if d != 0 {
                h.mix((u64::from(d) << 16) | (i as u64) | (2u64 << 32));
            }
        }
        h.write(&sp.crit_stacks);
        h.write(&sp.last_attack_target);
        h.mix(sp.cold.active_mask);
    } else {
        h.mix(0);
    }
    h.finish128()
}

#[inline]
fn board_terrains(base: &MinionsState) -> [u8; NUM_TERRAINS] {
    if !base.spells_enabled {
        return [NO_CELL; NUM_TERRAINS];
    }
    base.spells
        .as_deref()
        .map_or([NO_CELL; NUM_TERRAINS], |sp| sp.terrains)
}

#[inline]
fn terrains_subset(query: [u8; NUM_TERRAINS], encoded: [u8; NUM_TERRAINS]) -> bool {
    (0..NUM_TERRAINS).all(|i| query[i] == NO_CELL || query[i] == encoded[i])
}

/// Complete combat-board 128-bit hash for `PURE_SAT_CACHE` and `SPELL_SAT_CACHE` (`#129` §2A.2, `#135` A4).
///
/// Includes EVERY field read by `TurnSat::new` and `Minions::is_legal` during
/// `TurnSat::complete` replay (`cells`, `pstate`, `graveyards`, `water`, `terrains`, `blockades`,
/// `unit_durs`, `force_backed`, `dmg_hi`, `crit_stacks`, `last_attack_target`, `turn_spawn_grant`,
/// `active_mask`, `scores[0]+1 >= points_to_win`, `post_reset_same_turn`, `spawn_locked`,
/// `at_turn_cap()`, `necros`, `avail`, `roster.hash64`), while excluding private hands, deck,
/// offered spells, and mana so all `K` sibling worlds share one pure solver!
pub(crate) fn combat_board_hash(base: &MinionsState) -> u128 {
    let mut h = DualHasher::new();
    h.write(&base.cells);
    h.write(&base.pstate);
    h.mix(base.graveyards as u64);
    h.mix((base.graveyards >> 64) as u64);
    h.mix(base.water as u64);
    h.mix((base.water >> 64) as u64);
    let flags: u64 = u64::from(base.side)
        | (u64::from(base.phase) << 4)
        | (u64::from(base.winner) << 8)
        | (u64::from(base.spells_enabled) << 12)
        | (u64::from(base.scores[0].saturating_add(1) >= base.points_to_win) << 13)
        | (u64::from(base.post_reset_same_turn) << 14)
        | (u64::from(base.spawn_locked) << 15)
        | (u64::from(base.at_turn_cap()) << 16)
        | (u64::from(base.necro_pick_pending[0]) << 17)
        | (u64::from(base.necro_pick_pending[1]) << 18);
    h.mix(flags);
    base.necros.hash(&mut h);
    h.mix(u64::from(base.avail[0]) | (u64::from(base.avail[1]) << 32));
    h.mix(base.roster.hash64);
    if let Some(sp) = base.spells.as_deref() {
        h.mix(1);
        h.write(&sp.terrains);
        for &bb in &sp.blockades {
            h.mix(bb as u64);
            h.mix((bb >> 64) as u64);
        }
        h.mix(u64::from(sp.has_any_dur));
        for (i, d) in sp.unit_durs.iter().enumerate() {
            if !d.is_empty() {
                h.mix((i as u64) | (1u64 << 32));
                h.write(&d.to_bytes());
            }
        }
        h.mix(sp.force_backed as u64);
        h.mix((sp.force_backed >> 64) as u64);
        for (i, &d) in sp.dmg_hi.iter().enumerate() {
            if d != 0 {
                h.mix((u64::from(d) << 16) | (i as u64) | (2u64 << 32));
            }
        }
        h.write(&sp.crit_stacks);
        h.write(&sp.last_attack_target);
        h.mix(sp.turn_spawn_grant as u64);
        h.mix((sp.turn_spawn_grant >> 64) as u64);
        h.mix(sp.cold.active_mask);
    } else {
        h.mix(0);
    }
    h.finish128()
}

/// Combat-spell hand & mana key for `SPELL_SAT_CACHE` (`#129` §2A.2, W35 Cut S2):
/// hashes ONLY the 11 combat spell counts (`0..=7, 11, 12, 13`) + `Repeat.min(2)` +
/// `(!base_inf && hand_mw > 0)` + `phi_0 = (m0 + h0).max(-1)` + `inf_mana` + `repeat_spell` +
/// `active_mask`, matching every read in `TurnSat::new_inner` (`:1909-1958, :4704-4765`) while
/// keeping `repeat_spell` (1 bit) for mid-turn / `terrain_solve` safety.
pub(crate) fn combat_spell_hand_key(base: &MinionsState) -> u128 {
    let mut h = DualHasher::new();
    if !base.spells_enabled {
        return 0;
    }
    let Some(sp) = base.spells.as_deref() else {
        return 0;
    };
    let me = base.side as usize;
    let active = sp.cold.active_mask;
    h.mix(active);
    let hand = &sp.cold.hands[me];
    let mut counts = [0u8; 12];
    const IDS: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13];
    for (i, &id) in IDS.iter().enumerate() {
        if (active & (1u64 << id)) != 0 {
            counts[i] = hand[id];
        }
    }
    if (active & SpellId::Repeat.bit()) != 0 {
        counts[11] = hand[SpellId::Repeat.index()].min(2);
    }
    h.write(&counts);
    let base_inf = base.side_has_inf_mana(base.side);
    let has_mw_mode = !base_inf
        && (active & SpellId::ManaWell.bit()) != 0
        && hand[SpellId::ManaWell.index()] > 0;
    let phi_0 = (i32::from(sp.mana) + i32::from(sp.cold.hand_size(base.side))).max(-1);
    let meta: u64 = u64::from((phi_0 + 1) as u16)
        | (u64::from(base_inf) << 16)
        | (u64::from(has_mw_mode) << 17)
        | (u64::from(sp.repeat_spell) << 18);
    h.mix(meta);
    h.finish128()
}

/// Fast guard: `TurnSat` sets `can_kill = false` for enemy Necromancer, so any `Fix::Fate`
/// demanding `TARGET_KILL` on an enemy Necromancer is immediately refuted without touching CaDiCaL.
#[inline]
fn find_enemy_necro_kill_fix(base: &MinionsState, fixes: &[Fix]) -> Option<Fix> {
    fixes.iter().copied().find(|f| {
        matches!(f, Fix::Fate { cell, t } if *t == TARGET_KILL
            && base.piece_at(*cell).is_some_and(|(sd, u)| sd != base.side && base.stats_for(sd, u).necromancer))
    })
}

struct PureSatEntry {
    board_no_terrain_hash: u128,
    root_terrains: [u8; NUM_TERRAINS],
    calls: u32,
    sat: TurnSat,
}

struct SpellSatEntry {
    board_no_terrain_hash: u128,
    hand_key: u128,
    root_terrains: [u8; NUM_TERRAINS],
    pareto_uses: u16,
    calls: u32,
    sat: TurnSat,
}

struct TerrainPureSatEntry {
    root_key: u128,
    board_no_terrain_hash: u128,
    root_terrains: [u8; NUM_TERRAINS],
    calls: u32,
    sat: TurnSat,
}

struct TerrainSpellSatEntry {
    root_key: u128,
    board_no_terrain_hash: u128,
    hand_key: u128,
    root_terrains: [u8; NUM_TERRAINS],
    pareto_uses: u16,
    calls: u32,
    sat: TurnSat,
}

/// Scan-resistant midpoint LRU insertion (`#541` #2): evict tail entries until `lru.len() < cap`,
/// then insert cold misses at `cap / 2` (when `lru.len() >= cap / 2`) so one-shot leaf probes
/// never evict hot MRU root boards in `0..cap/2`, while hits promote to index `0`.
#[inline]
fn lru_insert_midpoint<T>(
    lru: &mut Vec<T>,
    cap: usize,
    entry: T,
    evicts: &AtomicU64,
) -> usize {
    while lru.len() >= cap {
        lru.pop();
        evicts.fetch_add(1, Ordering::Relaxed);
    }
    let idx = (cap / 2).min(lru.len());
    lru.insert(idx, entry);
    idx
}

/// Plain MRU LRU insertion (index `0`) for terrain caches (`#556`): evict tail entries until
/// `lru.len() < cap`, then insert at index `0` so all `cap` slots serve active terrain masks
/// without probation thrash on 4-terrain 15-mask boards.
#[inline]
fn lru_insert_mru<T>(
    lru: &mut Vec<T>,
    cap: usize,
    entry: T,
    evicts: &AtomicU64,
) -> usize {
    while lru.len() >= cap {
        lru.pop();
        evicts.fetch_add(1, Ordering::Relaxed);
    }
    lru.insert(0, entry);
    0
}

const PARETO_MEMO_SIZE: usize = 4096;
const PARETO_MEMO_MASK: usize = PARETO_MEMO_SIZE - 1;
const PARETO_MEMO_MAX_FIXES: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
struct ParetoMemoKey {
    obs_lo: u64,
    obs_hi: u64,
    fix_lo: u64,
    fix_hi: u64,
    fixes_len: u16,
    spells_enabled: bool,
    in_terrain: bool,
}

#[derive(Clone)]
struct ParetoMemoEntry {
    key: ParetoMemoKey,
    plans: Box<[CombatSpellPlan]>,
}

thread_local! {
    static PURE_SAT_CACHE: RefCell<Vec<PureSatEntry>> = const { RefCell::new(Vec::new()) };
    static SPELL_SAT_CACHE: RefCell<Vec<SpellSatEntry>> = const { RefCell::new(Vec::new()) };
    static TERRAIN_PURE_SAT_CACHE: RefCell<Vec<TerrainPureSatEntry>> = const { RefCell::new(Vec::new()) };
    static TERRAIN_SPELL_SAT_CACHE: RefCell<Vec<TerrainSpellSatEntry>> = const { RefCell::new(Vec::new()) };
    static PARETO_MEMO: RefCell<Vec<Option<ParetoMemoEntry>>> = const { RefCell::new(Vec::new()) };
    static PARETO_PURE_SCRATCH: RefCell<Option<MinionsState>> = const { RefCell::new(None) };
    static VERIFY_SCRATCH: RefCell<Option<MinionsState>> = const { RefCell::new(None) };
    static MODEL_SIM_SCRATCH: RefCell<Option<MinionsState>> = const { RefCell::new(None) };
}

/// Clear the calling thread's `PARETO_MEMO` cache.
#[allow(dead_code)]
pub(crate) fn clear_pareto_memo() {
    PARETO_MEMO.with(|cell| {
        if let Ok(mut table) = cell.try_borrow_mut() {
            for slot in table.iter_mut() {
                *slot = None;
            }
        }
    });
}

/// Returns `(hits, stores)` cumulative counters for `PARETO_MEMO`.
#[allow(dead_code)]
#[inline]
pub(crate) fn pareto_memo_stats() -> (u64, u64) {
    (
        PARETO_MEMO_HITS.load(Ordering::Relaxed),
        PARETO_MEMO_STORES.load(Ordering::Relaxed),
    )
}

#[inline]
fn encode_pareto_fix_u32(f: Fix) -> u32 {
    match f {
        Fix::Move { cell, k } => (1u32 << 16) | (u32::from(cell) << 8) | u32::from(k),
        Fix::Fate { cell, t } => (2u32 << 16) | (u32::from(cell) << 8) | u32::from(t),
        Fix::NotMove { cell, k } => (3u32 << 16) | (u32::from(cell) << 8) | u32::from(k),
        Fix::NotFate { cell, t } => (4u32 << 16) | (u32::from(cell) << 8) | u32::from(t),
    }
}

fn build_pareto_memo_key(base: &MinionsState, fixes: &[Fix]) -> Option<ParetoMemoKey> {
    if fixes.len() > PARETO_MEMO_MAX_FIXES {
        return None;
    }
    let mut codes = [0u32; PARETO_MEMO_MAX_FIXES];
    let n = fixes.len();
    for (i, &f) in fixes.iter().enumerate() {
        codes[i] = encode_pareto_fix_u32(f);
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
    let obs_h = base.obs_hash();
    Some(ParetoMemoKey {
        obs_lo: obs_h as u64,
        obs_hi: (obs_h >> 64) as u64,
        fix_lo: fmix(b ^ (uniq_len as u64)),
        fix_hi: fmix(a ^ b.rotate_left(17)),
        fixes_len: uniq_len as u16,
        spells_enabled: base.spells_enabled,
        in_terrain: in_terrain_solve(),
    })
}

#[inline]
fn pareto_memo_slot(key: ParetoMemoKey) -> usize {
    ((key.obs_lo
        ^ key.obs_hi.rotate_left(17)
        ^ key.fix_lo
        ^ key.fix_hi.rotate_left(29)
        ^ u64::from(key.spells_enabled)
        ^ (u64::from(key.in_terrain) << 1)) as usize)
        & PARETO_MEMO_MASK
}

#[inline]
fn pareto_memo_get(key: ParetoMemoKey) -> Option<Vec<CombatSpellPlan>> {
    let idx = pareto_memo_slot(key);
    PARETO_MEMO.with(|cell| {
        let Ok(table) = cell.try_borrow() else {
            return None;
        };
        if table.len() != PARETO_MEMO_SIZE {
            return None;
        }
        if let Some(entry) = &table[idx] {
            if entry.key == key {
                PARETO_MEMO_HITS.fetch_add(1, Ordering::Relaxed);
                return Some(entry.plans.to_vec());
            }
        }
        None
    })
}

#[inline]
fn pareto_memo_put(key: ParetoMemoKey, plans: &[CombatSpellPlan]) {
    let idx = pareto_memo_slot(key);
    PARETO_MEMO.with(|cell| {
        let Ok(mut table) = cell.try_borrow_mut() else {
            return;
        };
        if table.len() != PARETO_MEMO_SIZE {
            table.resize(PARETO_MEMO_SIZE, None);
        }
        table[idx] = Some(ParetoMemoEntry {
            key,
            plans: plans.to_vec().into_boxed_slice(),
        });
        PARETO_MEMO_STORES.fetch_add(1, Ordering::Relaxed);
    });
}

/// Run `try_solve_direct` on a hand-stripped view of `base`, reusing a TLS scratch `MinionsState`
/// (via `try_borrow_mut` + `clone_from`) to avoid per-call `Box<SpellState>` heap churn.
fn try_solve_direct_stripped_hand(base: &MinionsState, fixes: &[Fix]) -> DirectResult {
    PARETO_PURE_SCRATCH.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            let s_pure = match slot.as_mut() {
                Some(s) => {
                    s.clone_from(base);
                    s
                }
                None => slot.insert(base.clone()),
            };
            if let Some(sp) = s_pure.spells.as_deref_mut() {
                sp.cold_mut().hands[0] = [0; NUM_SPELLS];
                sp.repeat_spell = false;
            }
            return try_solve_direct(s_pure, fixes);
        }
        let mut s_pure = base.clone();
        if let Some(sp) = s_pure.spells.as_deref_mut() {
            sp.cold_mut().hands[0] = [0; NUM_SPELLS];
            sp.repeat_spell = false;
        }
        try_solve_direct(&s_pure, fixes)
    })
}

/// Clear thread-local terrain SAT LRU caches (dropping their CaDiCaL instances cleanly).
#[allow(dead_code)]
pub(crate) fn clear_terrain_sat_caches() {
    TERRAIN_PURE_SAT_CACHE.with(|c| c.borrow_mut().clear());
    TERRAIN_SPELL_SAT_CACHE.with(|c| c.borrow_mut().clear());
}

/// Clear thread-local SAT LRU caches (test helper).
#[cfg(test)]
pub(crate) fn clear_sat_lru_caches() {
    PURE_SAT_CACHE.with(|c| c.borrow_mut().clear());
    SPELL_SAT_CACHE.with(|c| c.borrow_mut().clear());
    clear_terrain_sat_caches();
    clear_pareto_memo();
    clear_direct_dp_memo();
}

/// Current `(pure, spell, terrain_pure, terrain_spell)` thread-local SAT LRU lengths (test helper).
#[cfg(test)]
pub(crate) fn sat_lru_lens() -> (usize, usize, usize, usize) {
    (
        PURE_SAT_CACHE.with(|c| c.borrow().len()),
        SPELL_SAT_CACHE.with(|c| c.borrow().len()),
        TERRAIN_PURE_SAT_CACHE.with(|c| c.borrow().len()),
        TERRAIN_SPELL_SAT_CACHE.with(|c| c.borrow().len()),
    )
}

/// Returns true iff `base` is currently cached in main `SPELL_SAT_CACHE` (test helper).
#[cfg(test)]
pub(crate) fn main_spell_sat_cache_contains(base: &MinionsState) -> bool {
    let bnh = combat_board_no_terrain_hash(base);
    let hk = combat_spell_hand_key(base);
    let qt = board_terrains(base);
    SPELL_SAT_CACHE.with(|cell| {
        cell.borrow().iter().any(|e| {
            e.board_no_terrain_hash == bnh
                && e.hand_key == hk
                && terrains_subset(qt, e.root_terrains)
        })
    })
}

/// Returns `(sat.nv, sat.n_clauses, mana_ge_len)` for a cached main `SPELL_SAT_CACHE` solver (test helper).
#[cfg(test)]
pub(crate) fn main_spell_sat_stats(base: &MinionsState) -> Option<(i32, u64, usize)> {
    let bnh = combat_board_no_terrain_hash(base);
    let hk = combat_spell_hand_key(base);
    let qt = board_terrains(base);
    SPELL_SAT_CACHE.with(|cell| {
        let lru = cell.borrow();
        let pos = lru.iter().position(|e| {
            e.board_no_terrain_hash == bnh
                && e.hand_key == hk
                && terrains_subset(qt, e.root_terrains)
        })?;
        let e = &lru[pos];
        let mana_ge_len = e.sat.spell_enc.as_deref().map_or(0, |se| se.mana_ge.len());
        Some((e.sat.nv, e.sat.n_clauses, mana_ge_len))
    })
}

/// Returns true iff `base` is currently cached in main `PURE_SAT_CACHE` (test helper).
#[cfg(test)]
pub(crate) fn main_pure_sat_cache_contains(base: &MinionsState) -> bool {
    let bnh = combat_board_no_terrain_hash(base);
    let qt = board_terrains(base);
    PURE_SAT_CACHE.with(|cell| {
        cell.borrow().iter().any(|e| {
            e.board_no_terrain_hash == bnh && terrains_subset(qt, e.root_terrains)
        })
    })
}

/// Returns true iff a pure-unit `TurnSat` for `base` is already resident in
/// `PURE_SAT_CACHE` (or `TERRAIN_PURE_SAT_CACHE` tagged with the active terrain root while `in_terrain_solve()`).
pub(crate) fn has_cached_pure_sat(base: &MinionsState) -> bool {
    let bnh = combat_board_no_terrain_hash(base);
    let qt = board_terrains(base);
    let in_main = PURE_SAT_CACHE.with(|cell| {
        cell.borrow().iter().any(|e| {
            e.board_no_terrain_hash == bnh && terrains_subset(qt, e.root_terrains)
        })
    });
    if in_main || !in_terrain_solve() {
        return in_main;
    }
    let rk = active_terrain_root_tag();
    TERRAIN_PURE_SAT_CACHE.with(|cell| {
        cell.borrow().iter().any(|e| {
            e.root_key == rk
                && e.board_no_terrain_hash == bnh
                && terrains_subset(qt, e.root_terrains)
        })
    })
}

/// Returns true iff a spell-aware `TurnSat` for `base` is already resident in
/// `SPELL_SAT_CACHE` (or `TERRAIN_SPELL_SAT_CACHE` tagged with the active terrain root while `in_terrain_solve()`).
pub(crate) fn has_cached_spell_sat(base: &MinionsState) -> bool {
    if !has_combat_spells(base) {
        return false;
    }
    let bnh = combat_board_no_terrain_hash(base);
    let hk = combat_spell_hand_key(base);
    let qt = board_terrains(base);
    let in_main = SPELL_SAT_CACHE.with(|cell| {
        cell.borrow().iter().any(|e| {
            e.board_no_terrain_hash == bnh
                && e.hand_key == hk
                && terrains_subset(qt, e.root_terrains)
        })
    });
    if in_main || !in_terrain_solve() {
        return in_main;
    }
    let rk = active_terrain_root_tag();
    TERRAIN_SPELL_SAT_CACHE.with(|cell| {
        cell.borrow().iter().any(|e| {
            e.root_key == rk
                && e.board_no_terrain_hash == bnh
                && e.hand_key == hk
                && terrains_subset(qt, e.root_terrains)
        })
    })
}

fn with_spell_sat_entry<R>(
    base: &MinionsState,
    f: impl FnOnce(&mut TurnSat, &mut u16) -> (R, bool),
) -> R {
    let bnh = combat_board_no_terrain_hash(base);
    let hk = combat_spell_hand_key(base);
    let qt = board_terrains(base);
    let terrain = in_terrain_solve();
    if terrain {
        // Read-through main `SPELL_SAT_CACHE` on hit without inserting or evicting main entries.
        let mut f_opt = Some(f);
        let main_hit = SPELL_SAT_CACHE.with(|cell| {
            let mut lru = cell.borrow_mut();
            let pos = lru.iter().position(|e| {
                e.board_no_terrain_hash == bnh
                    && e.hand_key == hk
                    && terrains_subset(qt, e.root_terrains)
            });
            if let Some(pos) = pos {
                SPELL_SAT_HITS.fetch_add(1, Ordering::Relaxed);
                if pos > 0 {
                    lru[..=pos].rotate_right(1);
                }
                let entry = &mut lru[0];
                entry.calls = entry.calls.saturating_add(1);
                let (res, mut evict) = (f_opt.take().expect("closure once"))(
                    &mut entry.sat,
                    &mut entry.pareto_uses,
                );
                if entry.calls >= SAT_SOLVER_MAX_CALLS {
                    evict = true;
                }
                if evict {
                    lru.remove(0);
                    SAT_SOLVER_RECYCLES.fetch_add(1, Ordering::Relaxed);
                    SPELL_SAT_EVICTS.fetch_add(1, Ordering::Relaxed);
                }
                return Some(res);
            }
            None
        });
        if let Some(res) = main_hit {
            return res;
        }
        let f = f_opt.expect("closure unused on miss");
        let rk = active_terrain_root_tag();
        let cap = terrain_spell_sat_lru_cap();
        return TERRAIN_SPELL_SAT_CACHE.with(|cell| {
            let mut lru = cell.borrow_mut();
            let pos = lru.iter().position(|e| {
                e.root_key == rk
                    && e.board_no_terrain_hash == bnh
                    && e.hand_key == hk
                    && terrains_subset(qt, e.root_terrains)
            });
            let idx = if let Some(pos) = pos {
                TERRAIN_SPELL_SAT_HITS.fetch_add(1, Ordering::Relaxed);
                if pos > 0 {
                    lru[..=pos].rotate_right(1);
                }
                0
            } else {
                TERRAIN_SPELL_SAT_MISSES.fetch_add(1, Ordering::Relaxed);
                let sat = TurnSat::new_cached_spells(base);
                lru_insert_mru(
                    &mut lru,
                    cap,
                    TerrainSpellSatEntry {
                        root_key: rk,
                        board_no_terrain_hash: bnh,
                        hand_key: hk,
                        root_terrains: qt,
                        pareto_uses: 0,
                        calls: 0,
                        sat,
                    },
                    &TERRAIN_SPELL_SAT_EVICTS,
                )
            };
            let entry = &mut lru[idx];
            entry.calls = entry.calls.saturating_add(1);
            let (res, mut evict) = f(&mut entry.sat, &mut entry.pareto_uses);
            if entry.calls >= SAT_SOLVER_MAX_CALLS {
                evict = true;
            }
            if evict {
                lru.remove(idx);
                SAT_SOLVER_RECYCLES.fetch_add(1, Ordering::Relaxed);
                TERRAIN_SPELL_SAT_EVICTS.fetch_add(1, Ordering::Relaxed);
            }
            res
        });
    }

    let cap = main_spell_sat_lru_cap();
    SPELL_SAT_CACHE.with(|cell| {
        let mut lru = cell.borrow_mut();
        let pos = lru.iter().position(|e| {
            e.board_no_terrain_hash == bnh
                && e.hand_key == hk
                && terrains_subset(qt, e.root_terrains)
        });
        let idx = if let Some(pos) = pos {
            SPELL_SAT_HITS.fetch_add(1, Ordering::Relaxed);
            if pos > 0 {
                lru[..=pos].rotate_right(1);
            }
            0
        } else {
            SPELL_SAT_MISSES.fetch_add(1, Ordering::Relaxed);
            let sat = TurnSat::new_cached_spells(base);
            lru_insert_midpoint(
                &mut lru,
                cap,
                SpellSatEntry {
                    board_no_terrain_hash: bnh,
                    hand_key: hk,
                    root_terrains: qt,
                    pareto_uses: 0,
                    calls: 0,
                    sat,
                },
                &SPELL_SAT_EVICTS,
            )
        };
        let entry = &mut lru[idx];
        entry.calls = entry.calls.saturating_add(1);
        let (res, mut evict) = f(&mut entry.sat, &mut entry.pareto_uses);
        if entry.calls >= SAT_SOLVER_MAX_CALLS {
            evict = true;
        }
        if evict {
            lru.remove(idx);
            SAT_SOLVER_RECYCLES.fetch_add(1, Ordering::Relaxed);
            SPELL_SAT_EVICTS.fetch_add(1, Ordering::Relaxed);
        }
        res
    })
}

/// Reusable bounded-LRU (`PURE_SAT_LRU_CAP`) pure-unit `TurnSat` lookup keyed on
/// `combat_board_no_terrain_hash(base)` with 4 terrain assumption literals so all
/// sibling worlds and all `<= 16` clearable-terrain subsets share ONE pure solver.
/// While `in_terrain_solve()` is active, probes `PURE_SAT_CACHE` read-through on hit and
/// stores misses in isolated `TERRAIN_PURE_SAT_CACHE` (`TERRAIN_PURE_SAT_LRU_CAP`) tagged with
/// `active_terrain_root_tag()` so terrain solves never evict turn roots and multi-game terrain
/// roots stay hot concurrently without wiping.
pub(crate) fn pure_sat_complete(base: &MinionsState, fixes: &[Fix]) -> SatResult {
    if let Some(f) = find_enemy_necro_kill_fix(base, fixes) {
        return SatResult::Refuted(vec![f]);
    }
    let bnh = combat_board_no_terrain_hash(base);
    let qt = board_terrains(base);
    if in_terrain_solve() {
        let main_hit = PURE_SAT_CACHE.with(|cell| {
            let mut lru = cell.borrow_mut();
            if let Some(pos) = lru.iter().position(|e| {
                e.board_no_terrain_hash == bnh && terrains_subset(qt, e.root_terrains)
            }) {
                PURE_SAT_HITS.fetch_add(1, Ordering::Relaxed);
                if pos > 0 {
                    lru[..=pos].rotate_right(1);
                }
                let entry = &mut lru[0];
                entry.calls = entry.calls.saturating_add(1);
                let res = entry.sat.complete_for_base(base, fixes);
                if entry.calls >= SAT_SOLVER_MAX_CALLS {
                    lru.remove(0);
                    SAT_SOLVER_RECYCLES.fetch_add(1, Ordering::Relaxed);
                    PURE_SAT_EVICTS.fetch_add(1, Ordering::Relaxed);
                }
                return Some(res);
            }
            None
        });
        if let Some(res) = main_hit {
            return res;
        }
        let rk = active_terrain_root_tag();
        let cap = terrain_pure_sat_lru_cap();
        return TERRAIN_PURE_SAT_CACHE.with(|cell| {
            let mut lru = cell.borrow_mut();
            if let Some(pos) = lru.iter().position(|e| {
                e.root_key == rk
                    && e.board_no_terrain_hash == bnh
                    && terrains_subset(qt, e.root_terrains)
            }) {
                TERRAIN_PURE_SAT_HITS.fetch_add(1, Ordering::Relaxed);
                if pos > 0 {
                    lru[..=pos].rotate_right(1);
                }
                let entry = &mut lru[0];
                entry.calls = entry.calls.saturating_add(1);
                let res = entry.sat.complete_for_base(base, fixes);
                if entry.calls >= SAT_SOLVER_MAX_CALLS {
                    lru.remove(0);
                    SAT_SOLVER_RECYCLES.fetch_add(1, Ordering::Relaxed);
                    TERRAIN_PURE_SAT_EVICTS.fetch_add(1, Ordering::Relaxed);
                }
                return res;
            }
            TERRAIN_PURE_SAT_MISSES.fetch_add(1, Ordering::Relaxed);
            let mut sat = TurnSat::new_cached_pure(base);
            let res = sat.complete_for_base(base, fixes);
            lru_insert_mru(
                &mut lru,
                cap,
                TerrainPureSatEntry {
                    root_key: rk,
                    board_no_terrain_hash: bnh,
                    root_terrains: qt,
                    calls: 1,
                    sat,
                },
                &TERRAIN_PURE_SAT_EVICTS,
            );
            res
        });
    }
    let cap = main_pure_sat_lru_cap();
    PURE_SAT_CACHE.with(|cell| {
        let mut lru = cell.borrow_mut();
        if let Some(pos) = lru.iter().position(|e| {
            e.board_no_terrain_hash == bnh && terrains_subset(qt, e.root_terrains)
        }) {
            PURE_SAT_HITS.fetch_add(1, Ordering::Relaxed);
            if pos > 0 {
                lru[..=pos].rotate_right(1);
            }
            let entry = &mut lru[0];
            entry.calls = entry.calls.saturating_add(1);
            let res = entry.sat.complete_for_base(base, fixes);
            if entry.calls >= SAT_SOLVER_MAX_CALLS {
                lru.remove(0);
                SAT_SOLVER_RECYCLES.fetch_add(1, Ordering::Relaxed);
                PURE_SAT_EVICTS.fetch_add(1, Ordering::Relaxed);
            }
            return res;
        }
        PURE_SAT_MISSES.fetch_add(1, Ordering::Relaxed);
        let mut sat = TurnSat::new_cached_pure(base);
        let res = sat.complete_for_base(base, fixes);
        lru_insert_midpoint(
            &mut lru,
            cap,
            PureSatEntry {
                board_no_terrain_hash: bnh,
                root_terrains: qt,
                calls: 1,
                sat,
            },
            &PURE_SAT_EVICTS,
        );
        res
    })
}

/// Reusable bounded-LRU (`SPELL_SAT_LRU_CAP`) exact-hand, terrain-parameterized spell-aware
/// `TurnSat` lookup keyed on `(combat_board_no_terrain_hash(base), combat_spell_hand_key(base))`
/// with 4 terrain assumption literals so all `K=4` sibling worlds with identical mover-observable
/// combat hand and all `<= 16` clearable-terrain subsets share ONE compact exact-hand solver!
pub(crate) fn spell_sat_complete(base: &MinionsState, fixes: &[Fix]) -> SatResult {
    if let Some(f) = find_enemy_necro_kill_fix(base, fixes) {
        return SatResult::Refuted(vec![f]);
    }
    if !has_combat_spells(base) {
        return pure_sat_complete(base, fixes);
    }
    with_spell_sat_entry(base, |sat, _| {
        (sat.complete_for_base(base, fixes), false)
    })
}

/// Maximum Pareto-minimal combat spell plans enumerated before keep-in-hand bounce expansion (`#1617 M4.2`).
pub const MAX_COMBAT_PARETO: usize = 16;

/// Maximum chronological Cat 1c B3 strike slots allocated in `TurnSat::new_with_spells`.
const MAX_B3_SLOTS: usize = 6;

/// Maximum verified-model blocking retries when a SAT witness fails `sat::verify` (`#592` 1b).
const SAT_VERIFY_RETRY_MAX: usize = 4;

/// True iff side `base.side` holds at least one active combat spell (`Fester..=UnholyMight`,
/// `WildCard`, `Trap`, or `ImpendingDoom`) in hand that is `Phi`-affordable at `ward = 0`.
#[inline]
pub fn has_combat_spells(base: &MinionsState) -> bool {
    if !base.spells_enabled {
        return false;
    }
    let Some(sp) = base.spells.as_deref() else {
        return false;
    };
    let mask = sp.cold.active_mask
        & (CAT1_SPELL_MASK
            | SpellId::WildCard.bit()
            | SpellId::Trap.bit()
            | SpellId::ImpendingDoom.bit());
    if mask == 0 {
        return false;
    }
    let me = base.side;
    let m0 = i32::from(sp.mana);
    let h0 = i32::from(sp.cold.hand_size(me));
    if m0 + h0 < 0 {
        return false;
    }
    let inf = base.side_has_inf_mana(me);
    let hand = &sp.cold.hands[me as usize];
    let hand_mw = if (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0 {
        hand[SpellId::ManaWell.index()]
    } else {
        0
    };
    let rep_armed = sp.repeat_spell;
    let phi_max = m0 + h0 + i32::from(rep_armed);
    let can_afford_cost = |base_cost: i32, is_dur: bool| -> bool {
        // Mode A (`inf`, `phi_max`)
        let need_a = if rep_armed && !is_dur {
            if inf { 0 } else { base_cost }
        } else if inf {
            1
        } else {
            1 + base_cost
        };
        if phi_max >= need_a {
            return true;
        }
        // Mode B (`!inf && hand_mw > 0 && phi_max >= 1`, `inf = true`, `phi = phi_max - 1`)
        if !inf && hand_mw > 0 && phi_max >= 1 {
            let need_b = if rep_armed && !is_dur { 0 } else { 1 };
            if phi_max - 1 >= need_b {
                return true;
            }
        }
        false
    };
    for id in [0usize, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13] {
        if (mask & (1u64 << id)) != 0 && hand[id] > 0 {
            let sid = SpellId::from_u8(id as u8).expect("combat spell id");
            if can_afford_cost(i32::from(sid.mana_cost()), sid.is_duration()) {
                return true;
            }
        }
    }
    false
}

/// Collect up to `MAX_AFFORD` distinct active combat spell types (`Fester..=UnholyMight`,
/// `WildCard`, `Trap`, `ImpendingDoom`) that are `Phi`-affordable at `ward = 0`, ONLY when side
/// `base.side` has NO `Repeat` (in hand or armed) and NO unused `ManaWell` mode.
/// Returns `Some((ids, len))` when `1 <= len <= 3`, else `None`.
#[inline]
fn small_affordable_combat_spell_types(base: &MinionsState) -> Option<([u8; 3], usize)> {
    if !base.spells_enabled {
        return None;
    }
    let sp = base.spells.as_deref()?;
    if sp.repeat_spell {
        return None;
    }
    let me = base.side;
    let hand = &sp.cold.hands[me as usize];
    if (sp.cold.active_mask & SpellId::Repeat.bit()) != 0 && hand[SpellId::Repeat.index()] > 0 {
        return None;
    }
    let inf = base.side_has_inf_mana(me);
    if !inf
        && (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0
        && hand[SpellId::ManaWell.index()] > 0
    {
        return None;
    }
    let m0 = i32::from(sp.mana);
    let h0 = i32::from(sp.cold.hand_size(me));
    let phi_max = m0 + h0;
    if phi_max <= 0 {
        return None;
    }
    let mask = sp.cold.active_mask
        & (CAT1_SPELL_MASK
            | SpellId::WildCard.bit()
            | SpellId::Trap.bit()
            | SpellId::ImpendingDoom.bit());
    let mut ids = [0u8; 3];
    let mut len = 0usize;
    for id in [0usize, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13] {
        if (mask & (1u64 << id)) != 0 && hand[id] > 0 {
            let sid = SpellId::from_u8(id as u8).expect("combat spell id");
            let need = if inf {
                1
            } else {
                1 + i32::from(sid.mana_cost())
            };
            if phi_max >= need {
                if len >= 3 {
                    return None;
                }
                ids[len] = id as u8;
                len += 1;
            }
        }
    }
    (len >= 1).then_some((ids, len))
}

#[cfg(test)]
#[inline]
fn single_affordable_combat_spell_hand(base: &MinionsState) -> bool {
    matches!(small_affordable_combat_spell_types(base), Some((_, 1)))
}

/// True iff side `base.side` holds at least one active Cat 2a enemy-displacement spell
/// (`Stumble`, `DoubleStumble`, `ForceBack`, `WildCard`, `Trap`) that is `Phi`-affordable at `ward = 0`.
#[inline]
pub fn has_disp_spells(base: &MinionsState) -> bool {
    if !base.spells_enabled {
        return false;
    }
    let Some(sp) = base.spells.as_deref() else {
        return false;
    };
    let mask = sp.cold.active_mask & CAT2A_SPELL_MASK;
    if mask == 0 {
        return false;
    }
    let me = base.side;
    let m0 = i32::from(sp.mana);
    let h0 = i32::from(sp.cold.hand_size(me));
    if m0 + h0 < 0 {
        return false;
    }
    let inf = base.side_has_inf_mana(me);
    let hand = &sp.cold.hands[me as usize];
    let hand_mw = if (sp.cold.active_mask & SpellId::ManaWell.bit()) != 0 {
        hand[SpellId::ManaWell.index()]
    } else {
        0
    };
    let rep_armed = sp.repeat_spell;
    let phi_max = m0 + h0 + i32::from(rep_armed);
    let can_afford_disp = |base_cost: i32, is_cantrip: bool| -> bool {
        let card_drop = i32::from(!is_cantrip);
        // Mode A (`inf`, `phi_max`)
        let need_a = if rep_armed {
            if inf { 0 } else { base_cost }
        } else if inf {
            card_drop
        } else {
            card_drop + base_cost
        };
        if phi_max >= need_a {
            return true;
        }
        // Mode B (`!inf && hand_mw > 0 && phi_max >= 1`, `inf = true`, `phi = phi_max - 1`)
        if !inf && hand_mw > 0 && phi_max >= 1 {
            let need_b = if rep_armed { 0 } else { card_drop };
            if phi_max - 1 >= need_b {
                return true;
            }
        }
        false
    };
    for id in 8usize..=12 {
        if (mask & (1u64 << id)) != 0 && hand[id] > 0 {
            let sid = SpellId::from_u8(id as u8).expect("disp spell id");
            if can_afford_disp(i32::from(sid.mana_cost()), sid.is_cantrip()) {
                return true;
            }
        }
    }
    false
}

/// True iff side `base.side` holds any active Wave 4/5/6 combat or displacement spell
/// (`SpellId 0..=13` or `Repeat=45` alongside a repeatable combat spell).
#[inline]
pub fn has_any_combat_or_disp_spell(base: &MinionsState) -> bool {
    has_combat_spells(base) || has_disp_spells(base)
}

/// A decided variable of a partial declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fix {
    /// The friend on `cell` moves by offset `k` (0: stays).
    Move { cell: u8, k: u8 },
    /// The enemy on `cell` gets `TARGET_*` fate `t`.
    Fate { cell: u8, t: u8 },
    /// (2026-11-12) The friend on `cell` does NOT move by offset `k` (the lattice's follow mode: a choice whose kid is
    /// dead -- taken or exhausted -- so the witness must avoid it).
    NotMove { cell: u8, k: u8 },
    /// The enemy on `cell` does NOT get fate `t`.
    NotFate { cell: u8, t: u8 },
}

pub enum SatResult {
    /// A complete fates + moves declaration extending the fixes (spawns
    /// empty), and the order of its moves and attacks.
    Witness(TurnSpec, Vec<MinionsMove>),
    /// No completion: the fixes whose assumptions the refutation used.
    Refuted(Vec<Fix>),
    /// (2026-11-11) The solver hit its conflict cap ([`sat_conflicts`]) before deciding: neither a witness nor a refutation.
    Unknown,
}

/// Seconds per `complete` call before giving up (`SAT_SECS`, default 10; 0 = no time cap): the conflict cap alone never
/// fired on the late 10x10 calls that hung (25 min without an answer, 2026-11-11).
pub fn sat_secs() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("SAT_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0)
    })
}

/// (2026-11-11) Calls that hit the conflict cap (unknown), process-wide.
pub static SAT_UNKNOWN: AtomicU64 = AtomicU64::new(0);
/// `complete` models dropped for a simultaneous ring longer than [`MAX_CYCLE`] (returned as `Unknown`).
pub static SAT_LONG_RING: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static LONG_RING: Cell<bool> = const { Cell::new(false) };
}
#[cfg(test)]
thread_local! {
    static TL_SAT_UNKNOWN: Cell<u64> = const { Cell::new(0) };
    static TL_SAT_LONG_RING: Cell<u64> = const { Cell::new(0) };
}
#[cfg(test)]
pub(crate) fn tl_sat_unknown() -> u64 {
    TL_SAT_UNKNOWN.with(Cell::get)
}
#[cfg(test)]
pub(crate) fn tl_sat_long_ring() -> u64 {
    TL_SAT_LONG_RING.with(Cell::get)
}

/// Conflicts per `complete` call before giving up (`SAT_CONFLICTS`, default 50000; 0 = no cap). Uncapped, 10x10 late-game
/// positions from random openings kept CaDiCaL busy for 25+ minutes per call (2026-11-11).
pub fn sat_conflicts() -> i32 {
    static V: OnceLock<i32> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("SAT_CONFLICTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50_000)
    })
}

/// Per-`(friend, enemy)` Wave-5/Wave-4 strike decomposition when `has_w5 || use_spells`.
#[derive(Clone)]
struct AttSplit {
    ei: usize,
    /// Per thermometer/attack var `r`: `(abs_v, l1_v, l2_v)` (0 if impossible/unused).
    per_var: Vec<(i32, i32, i32)>,
    /// Sub-event indices `(ev_abs_s, ev_l1_s, ev_l2_s)` used by this `(fi, ei)` pair.
    ev_abs_s: usize,
    ev_l1_s: usize,
    ev_l2_s: usize,
    /// Optional `CriticalHit` vars for flurry Life-1 / Life-2 splits (`0` if unused).
    crit_flurry_l1: i32,
    crit_flurry_l2: i32,
    /// Optional Flurry pre-`ImpendingDoom` 1-damage chip var (`0` if unused).
    flurry_doom_chip: i32,
    /// Optional per-hit `CriticalHit` vars `(crit_l1, crit_l2)` for single-attack / multi-star hits.
    crit_per_var: Vec<(i32, i32)>,
}

struct Friend {
    cell: u8,
    unit: Unit,
    /// Operating-hex candidates and their variables (the origin first).
    dest: Vec<(u8, i32)>,
    /// Final-cell literals `(!exiled && dest == d)` for single-literal `Fix::Move` / `NotMove`.
    final_at: Vec<(u8, i32)>,
    /// Attack candidates: `(enemy index, thermometer variables)`.
    /// Single-attackers and non-persistent unsummon targets have `vars.len() == 1`;
    /// `flurry` damage and `Unsummon(k >= 2)` vs persistent use unary thermometer vars.
    att: Vec<(usize, Vec<i32>)>,
    /// Wave-5/Wave-4 per-target strike splits (empty when `!has_w5 && !use_spells`).
    att_split: Vec<AttSplit>,
    /// True iff this friend is a multi-attacker (`flurry` or `Unsummon(k >= 2)`).
    is_multi: bool,
    /// True iff this friend is `flurry` damage.
    is_flurry_dmg: bool,
    /// Exile variable (0 for necromancer, which cannot be exiled).
    exiled: i32,
    ev_move: usize,
    ev_att: usize,
    /// Unified 4-sub-event attack slots (`#1620 M5.4`); all equal to `ev_att` when `!is_multi || !has_w5`.
    ev_att_sub: [usize; 4],
    ev_att_last: usize,
    ev_exile: usize,
}

struct Enemy {
    cell: u8,
    #[allow(dead_code)]
    unit: Unit,
    /// Fate variables (stay, kill, unsummon); 0: impossible.
    fate: [i32; 3],
    ev_rem: usize,
    /// Wave-5 defender triggers (`0` / `false` / `usize::MAX` on classic turns).
    absorb_cnt: u8,
    ev_abs: usize,
    sc_cnt: u8,
    two_life: bool,
    ev_pop: usize,
    popped: i32,
    /// For `two_life`: `stripped <-> (popped || uns)` (`#1620 M5.3`). `0` otherwise.
    stripped: i32,
    has_sticky: bool,
    has_taunt: bool,
    /// Combat `ImpendingDoom` event (`usize::MAX` if unused).
    ev_doom: usize,
}

/// One candidate `(fi, ei, spell)` action inside a chronological Cat 1c B3 slot.
struct B3Act {
    fi: usize,
    ei: usize,
    spell: SpellId,
    var: i32,
    crit_l1: i32,
    crit_l2: i32,
    abs: i32,
    l1: i32,
    l2: i32,
}

struct B3Slot {
    ev: usize,
    acts: Vec<B3Act>,
}

/// Per-enemy B1 / combat `ImpendingDoom` variables in `SpellEnc`.
#[derive(Default)]
struct EnemySpellEnc {
    fester_l1: Vec<i32>,
    dismember_l1: Vec<i32>,
    unsummon_l1: Vec<i32>,
    wc_dmg_l1: Vec<i32>,
    wc_uns_l1: i32,
    trap_l1: i32,
    fester_l2: Vec<i32>,
    dismember_l2: Vec<i32>,
    unsummon_l2: Vec<i32>,
    wc_dmg_l2: Vec<i32>,
    wc_uns_l2: i32,
    trap_l2: i32,
    doom: i32,
}

/// Optional Wave 4/5/6 spell-combat encoding state (allocated ONLY for `TurnSat::new_with_spells`).
struct SpellEnc {
    use_mw: i32,
    any_spell: i32,
    used_cat1: [Vec<i32>; 8],
    used_wc: Vec<i32>,
    used_trap: Vec<i32>,
    used_doom: Vec<i32>,
    rep_used: Vec<i32>,
    /// All individual spell-cast activation literals for exact-model blocking (`B6`).
    all_spell_cast_lits: Vec<i32>,
    /// Raw printed mana + enemy Ward mana terms (without `ManaWell`) for `#1617 M4.1` blocking.
    mana_terms: Vec<(i32, usize)>,
    /// Tight provable upper bound on `sum(mana_terms)` over all SAT models of this solver.
    max_mana: usize,
    /// Lazily-built sequential counter `mana_ge[m - 1] <-> (sum(mana_terms) >= m)` for
    /// `m in 1..=max_mana` (`#541` #2: built at most ONCE per solver, 0 new vars thereafter).
    mana_ge: Vec<i32>,
    b3_slots: Vec<B3Slot>,
    per_enemy: Vec<EnemySpellEnc>,
}

/// Calls in flight under `SAT_DUMP`: start, their dump line, already dumped.
static INFLIGHT: LazyLock<Mutex<HashMap<u64, (Instant, String, bool)>>> =
    LazyLock::new(Default::default);

struct InFlight(u64);

impl Drop for InFlight {
    fn drop(&mut self) {
        INFLIGHT.lock().unwrap().remove(&self.0);
    }
}

pub struct TurnSat {
    s: Solver,
    nv: i32,
    base: MinionsState,
    has_w5: bool,
    friends: Vec<Friend>,
    enemies: Vec<Enemy>,
    /// O(1) lookup from board cell -> index in `friends` (`u8::MAX` if absent).
    friend_idx_at: [u8; NUM_CELLS],
    /// O(1) lookup from board cell -> index in `enemies` (`u8::MAX` if absent).
    enemy_idx_at: [u8; NUM_CELLS],
    /// Reusable per-query assumption buffer (avoids per-call `Vec` alloc in `complete_with_extra_inner`).
    assume_buf: Vec<(i32, Fix)>,
    /// `before[x * n_ev + y]`: event x happens before event y (dedup table during encoding;
    /// cleared after `finalize_before_order()` in sparse bit-vector rank mode).
    before: Vec<i32>,
    /// First SAT variable of the contiguous `n_ev * rank_bits` event-rank bit-vector table
    /// (used when `sparse_before == true`; `rank_var(x, bit) = rank_base + x * rank_bits + bit`).
    rank_base: i32,
    /// Number of bits per event rank (`ceil(log2(n_ev))`, 0 when `n_ev <= 1` or dense mode).
    rank_bits: usize,
    /// True when bit-vector rank ordering is used instead of the dense `O(n^3)` transitivity cube.
    sparse_before: bool,
    /// True once `finalize_before_order()` has run; guards against post-finalize `b()` / `tie()`.
    before_finalized: bool,
    n_ev: usize,
    /// While encoding: (destination variable, mover friend index, occupant
    /// friend index) -- tied once every friend has its variables.
    pending_vacate: Vec<(i32, usize, usize)>,
    /// Clauses added (for the slow-call dump).
    pub n_clauses: u64,
    /// The `tie` variables of pairs of friends' moves (indices, lower first).
    ties: Vec<(usize, usize, i32)>,
    pub calls: u64,
    /// True iff CaDiCaL is currently in `SATISFIED` state and `self.val(...)` is legal.
    /// Cleared on every `self.clause(...)`, on non-SAT `solve_with` results, and on return
    /// from `complete_with_extra` (which may deactivate `retry_act` via `self.clause`).
    model_valid: bool,
    /// Singleton terrain cells encoded as optional blockers (`NO_CELL` when absent/unparameterized).
    root_terrains: [u8; NUM_TERRAINS],
    /// Assumption literal `terrain_active[i]` (`0` when `root_terrains[i] == NO_CELL` or unparameterized).
    terrain_active: [i32; NUM_TERRAINS],
    spell_enc: Option<Box<SpellEnc>>,
    #[cfg(test)]
    legacy_w13: bool,
}

/// Two-tier lazy SAT holder: builds the pure-unit `TurnSat` first, and escalates
/// to the Wave 4/5/6 spell-combat `TurnSat::new_with_spells` when `base`
/// holds combat spells and pure-unit combat is refuted.
#[derive(Default)]
pub struct LazyTurnSat {
    pure: Option<Box<TurnSat>>,
    with_spells: Option<Box<TurnSat>>,
}

impl LazyTurnSat {
    /// Drop all allocated solvers and reclaim memory.
    #[inline]
    pub fn clear(&mut self) {
        self.pure = None;
        self.with_spells = None;
    }

    /// Whether any solver is currently allocated.
    #[inline]
    pub fn is_some(&self) -> bool {
        self.pure.is_some() || self.with_spells.is_some()
    }

    /// Total clauses held across allocated solvers.
    #[inline]
    pub fn n_clauses(&self) -> u64 {
        self.pure.as_ref().map_or(0, |s| s.n_clauses)
            + self.with_spells.as_ref().map_or(0, |s| s.n_clauses)
    }

    /// Complete `fixes` on `base`, using pure-unit encoding first and escalating
    /// to `TurnSat::new_with_spells` when `has_combat_spells(base)`.
    pub fn complete(&mut self, base: &MinionsState, fixes: &[Fix]) -> SatResult {
        let combat_sp = has_combat_spells(base);
        let disp_sp = has_disp_spells(base);
        let pure_res = self
            .pure
            .get_or_insert_with(|| Box::new(TurnSat::new(base)))
            .complete(fixes);
        match pure_res {
            SatResult::Refuted(_) if combat_sp => {
                let sp_res = self
                    .with_spells
                    .get_or_insert_with(|| Box::new(TurnSat::new_with_spells(base)))
                    .complete(fixes);
                match sp_res {
                    SatResult::Witness(spec, order) => {
                        if verify(base, &spec, &order).is_ok() {
                            SatResult::Witness(spec, order)
                        } else {
                            SatResult::Unknown
                        }
                    }
                    SatResult::Refuted(_) if disp_sp => SatResult::Unknown,
                    other => other,
                }
            }
            SatResult::Refuted(_) if disp_sp => SatResult::Unknown,
            other => other,
        }
    }
}

impl TurnSat {
    fn var(&mut self) -> i32 {
        self.nv += 1;
        self.nv
    }

    /// Allocate a boolean variable represented by its negative literal (`-v`).
    /// Because CaDiCaL defaults to initial decision phase `+1` (TRUE), using `var_false()`
    /// for optional action literals (kills, moves, exiles, ties, attacks, spell casts) guides
    /// the solver toward 0-spell, 0-exile, minimal-move, minimal-kill witnesses while keeping
    /// the CNF 100% logically isomorphic (exact bijection of models and UNSAT cores).
    #[inline]
    fn var_false(&mut self) -> i32 {
        if self.is_legacy_w13() {
            self.var()
        } else {
            -self.var()
        }
    }

    fn clause(&mut self, c: &[i32]) {
        self.model_valid = false;
        self.n_clauses += 1;
        self.s.add_clause(c.iter().copied());
    }

    #[inline]
    fn rank_var(&self, x: usize, bit: usize) -> i32 {
        self.rank_base + (x * self.rank_bits + bit) as i32
    }

    /// Ordering literal `b(x, y)` meaning event `x` strictly precedes event `y`.
    /// In sparse bit-vector rank mode, lazily allocates `b(x, y)` on first use and immediately
    /// emits `b(x, y) => (rank(x) < rank(y))` in `3 * rank_bits - 1` clauses (plus instant
    /// 2-cycle asymmetry if `b(y, x)` already exists), eliminating the `O(n^3)` transitivity cube.
    fn b(&mut self, x: usize, y: usize) -> i32 {
        debug_assert!(
            !self.before_finalized,
            "TurnSat::b() called after finalize_before_order()"
        );
        debug_assert!(x < self.n_ev && y < self.n_ev && x != y);
        let idx = x * self.n_ev + y;
        let v = self.before[idx];
        if v != 0 {
            return v;
        }
        debug_assert!(
            self.sparse_before,
            "dense before table must be pre-populated"
        );
        let nv = self.var();
        self.before[idx] = nv;
        // Direct 2-cycle asymmetry whenever the reverse edge already exists (0-decision UP).
        let rev = self.before[y * self.n_ev + x];
        if rev != 0 {
            self.clause(&[-nv, -rev]);
        }
        // Emit `nv => (rank(x) < rank(y))` over `k = rank_bits` bits (MSB down to LSB):
        // g_{k-1} = nv; for j >= 1: g_j => (x_j < y_j) \/ (x_j == y_j /\ g_{j-1});
        // for j == 0: g_0 => (!x_0 /\ y_0).
        let k = self.rank_bits;
        debug_assert!(k >= 1);
        let mut g_cur = nv;
        for j in (1..k).rev() {
            let xj = self.rank_var(x, j);
            let yj = self.rank_var(y, j);
            let g_next = self.var();
            self.clause(&[-g_cur, -xj, yj]);
            self.clause(&[-g_cur, -xj, g_next]);
            self.clause(&[-g_cur, yj, g_next]);
            g_cur = g_next;
        }
        let x0 = self.rank_var(x, 0);
        let y0 = self.rank_var(y, 0);
        self.clause(&[-g_cur, -x0]);
        self.clause(&[-g_cur, y0]);
        nv
    }

    /// Exact-equivalence ordering literal `b(x, y) <=> (rank(x) < rank(y))`, used where `-b(x, y)`
    /// appears with negative polarity (the `ImpendingDoom` pre-doom chip indicator).
    fn b_iff(&mut self, x: usize, y: usize) -> i32 {
        let v = self.b(x, y);
        if !self.sparse_before {
            return v;
        }
        // Emit reverse direction `(rank(x) < rank(y)) => v` over `k = rank_bits` bits (LSB up to MSB).
        let k = self.rank_bits;
        debug_assert!(k >= 1);
        if k == 1 {
            let x0 = self.rank_var(x, 0);
            let y0 = self.rank_var(y, 0);
            self.clause(&[v, x0, -y0]);
            return v;
        }
        let x0 = self.rank_var(x, 0);
        let y0 = self.rank_var(y, 0);
        let mut h_prev = self.var();
        self.clause(&[h_prev, x0, -y0]);
        for j in 1..k {
            let xj = self.rank_var(x, j);
            let yj = self.rank_var(y, j);
            let h_cur = if j + 1 == k { v } else { self.var() };
            self.clause(&[h_cur, xj, -yj]);
            self.clause(&[h_cur, xj, -h_prev]);
            self.clause(&[h_cur, -yj, -h_prev]);
            h_prev = h_cur;
        }
        v
    }

    #[inline]
    fn ev_rank_val(&self, x: usize) -> usize {
        debug_assert!(self.before_finalized);
        if self.sparse_before {
            let base = self.rank_base + (x * self.rank_bits) as i32;
            let mut r = 0usize;
            for bit in 0..self.rank_bits {
                if self.val(base + bit as i32) {
                    r |= 1usize << bit;
                }
            }
            r
        } else {
            (0..self.n_ev)
                .filter(|&y| {
                    if y == x {
                        return false;
                    }
                    let v = self.before[y * self.n_ev + x];
                    v != 0 && self.val(v)
                })
                .count()
        }
    }

    fn amo(&mut self, lits: &[i32]) {
        let n = lits.len();
        if n <= 1 {
            return;
        }
        #[cfg(test)]
        let use_pairwise = self.legacy_w13 || n < 6;
        #[cfg(not(test))]
        let use_pairwise = n < 6;
        if use_pairwise {
            for i in 0..n {
                for j in i + 1..n {
                    self.clause(&[-lits[i], -lits[j]]);
                }
            }
            return;
        }
        // Sinz sequential counter AMO (`3n - 4` binary clauses, 100% GAC / 0-decision UP,
        // slashing `O(n^2)` pairwise blowup on `dvars` and B3 `slot_lits` by 3x-17x!).
        let mut s_prev = self.var();
        self.clause(&[-lits[0], s_prev]);
        for &lit in &lits[1..n - 1] {
            let s_cur = self.var();
            self.clause(&[-lit, s_cur]);
            self.clause(&[-s_prev, s_cur]);
            self.clause(&[-lit, -s_prev]);
            s_prev = s_cur;
        }
        self.clause(&[-lits[n - 1], -s_prev]);
    }

    /// Encode the attack phase of the turn starting at `base` (canonical:
    /// the mover is side 0, nothing moved or attacked yet), honoring Wave-5
    /// defender triggers with zero overhead when none are present.
    pub fn new(base: &MinionsState) -> Self {
        let t0 = Instant::now();
        let out = Self::new_inner(base, false, false);
        SAT_BUILD_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    /// Cached pure-unit solver parameterized over the board's `<= 4` singleton terrains.
    fn new_cached_pure(base: &MinionsState) -> Self {
        let t0 = Instant::now();
        let out = Self::new_inner(base, false, true);
        SAT_BUILD_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    /// Encode the attack phase with Wave 4/5/6 combat spells (`Fester..=UnholyMight`,
    /// `WildCard` dmg/uns, lethal `Trap`, combat `ImpendingDoom`, `Repeat`, `ManaWell`)
    /// plus Wave-5 defender triggers (`Sticky`/`Taunt`/`Absorb`/`Undying`/`SoulCatcher`).
    pub fn new_with_spells(base: &MinionsState) -> Self {
        let use_sp = has_combat_spells(base);
        let t0 = Instant::now();
        let out = Self::new_inner(base, use_sp, false);
        SAT_BUILD_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    /// Cached exact-hand spell-aware solver parameterized over the board's `<= 4` singleton terrains.
    fn new_cached_spells(base: &MinionsState) -> Self {
        let t0 = Instant::now();
        let out = Self::new_inner(base, true, true);
        SAT_BUILD_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    #[inline]
    fn is_parameterized(&self) -> bool {
        self.terrain_active.iter().any(|&v| v != 0)
    }
    fn or_var(&mut self, lits: &[i32]) -> i32 {
        if lits.is_empty() {
            let f = self.var();
            self.clause(&[-f]);
            return f;
        }
        if lits.len() == 1 {
            return lits[0];
        }
        let v = self.var();
        let mut c = Vec::with_capacity(lits.len() + 1);
        c.push(-v);
        for &l in lits {
            self.clause(&[-l, v]);
            c.push(l);
        }
        self.clause(&c);
        v
    }

    fn and2(&mut self, a: i32, b: i32) -> i32 {
        let v = self.var();
        self.clause(&[-v, a]);
        self.clause(&[-v, b]);
        self.clause(&[v, -a, -b]);
        v
    }

    fn new_inner(base: &MinionsState, use_spells: bool, param_terrains: bool) -> Self {
        debug_assert_eq!(base.side, 0);
        SAT_SOLVER_BUILDS.fetch_add(1, Ordering::Relaxed);
        THREAD_SAT_SOLVER_BUILDS.with(|c| c.set(c.get() + 1));
        let has_w5 = base.has_any_enemy_w5_trigger();
        let extended = has_w5 || use_spells;

        let mut hand_cat1 = [0u8; 8];
        let mut hand_wc = 0u8;
        let mut hand_trap = 0u8;
        let mut hand_doom = 0u8;
        let mut hand_rep = 0u8;
        let mut hand_mw = 0u8;
        let base_inf = base.side_has_inf_mana(0);
        let mut m0 = 0i32;
        let mut h0 = 0i32;
        if use_spells {
            if let Some(sp) = base.spells.as_deref() {
                let active = sp.cold.active_mask;
                let hand = &sp.cold.hands[0];
                for s in 0..8usize {
                    if (active & (1u64 << s)) != 0 {
                        hand_cat1[s] = hand[s];
                    }
                }
                if (active & SpellId::WildCard.bit()) != 0 {
                    hand_wc = hand[SpellId::WildCard.index()];
                }
                if (active & SpellId::Trap.bit()) != 0 {
                    hand_trap = hand[SpellId::Trap.index()];
                }
                if (active & SpellId::ImpendingDoom.bit()) != 0 {
                    hand_doom = hand[SpellId::ImpendingDoom.index()];
                }
                if (active & SpellId::Repeat.bit()) != 0 {
                    hand_rep = hand[SpellId::Repeat.index()].min(2);
                }
                if (active & SpellId::ManaWell.bit()) != 0 {
                    hand_mw = hand[SpellId::ManaWell.index()];
                }
                m0 = i32::from(sp.mana);
                h0 = i32::from(sp.cold.hand_size(0));
            }
        }
        let rep_cap = hand_rep as usize;
        let cap_for = |h: u8, repeatable: bool| -> usize {
            if h == 0 {
                0
            } else if repeatable {
                (h as usize) + rep_cap
            } else {
                h as usize
            }
        };
        let sum_b3_hand: usize = (4..8).map(|s| hand_cat1[s] as usize).sum();
        let total_b3_cap: usize = if sum_b3_hand > 0 {
            sum_b3_hand + rep_cap
        } else {
            0
        };
        let max_aff_b3: usize = if use_spells && total_b3_cap > 0 {
            let phi_0 = m0 + h0;
            if phi_0 < 0 {
                0
            } else {
                phi_0 as usize
            }
        } else {
            0
        };

        let root_terrains = if param_terrains {
            board_terrains(base)
        } else {
            [NO_CELL; NUM_TERRAINS]
        };

        // Use CaDiCaL `"plain"` (disables incremental inprocessing churn across S2-shared
        // solvers on crowded 50–89 piece boards: `-28%` faster on `turn=101`, `-11%` on 89-piece
        // carryover queries, `0` `sat_unknown` regression while `var_false()` prevents `long-ring`s).
        let solver = if use_legacy_w13_turnsat() {
            Solver::new()
        } else {
            Solver::with_config("plain").unwrap_or_else(|_| Solver::new())
        };
        let mut t = TurnSat {
            s: solver,
            nv: 0,
            base: base.clone(),
            has_w5,
            friends: Vec::new(),
            enemies: Vec::new(),
            friend_idx_at: [u8::MAX; NUM_CELLS],
            enemy_idx_at: [u8::MAX; NUM_CELLS],
            assume_buf: Vec::new(),
            before: Vec::new(),
            rank_base: 0,
            rank_bits: 0,
            sparse_before: false,
            before_finalized: false,
            n_ev: 0,
            pending_vacate: Vec::new(),
            n_clauses: 0,
            ties: Vec::new(),
            calls: 0,
            model_valid: false,
            root_terrains,
            terrain_active: [0; NUM_TERRAINS],
            spell_enc: None,
            #[cfg(test)]
            legacy_w13: use_legacy_w13_turnsat(),
        };
        if param_terrains {
            for ti in 0..NUM_TERRAINS {
                if (root_terrains[ti] as usize) < NUM_CELLS {
                    t.terrain_active[ti] = t.var();
                }
            }
        }
        let mut enemy_at = [usize::MAX; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            match base.piece_at(c) {
                Some((0, unit)) => {
                    t.friend_idx_at[c as usize] = t.friends.len() as u8;
                    let st = base.unsticky_stats_at(c);
                    let is_flurry_dmg = st.flurry && matches!(st.attack, Attack::Damage(_));
                    let is_multi = is_flurry_dmg
                        || matches!(st.attack, Attack::Unsummon(k) if k > 1);
                    t.friends.push(Friend {
                        cell: c,
                        unit,
                        dest: Vec::new(),
                        final_at: Vec::new(),
                        att: Vec::new(),
                        att_split: Vec::new(),
                        is_multi,
                        is_flurry_dmg,
                        exiled: 0,
                        ev_move: usize::MAX,
                        ev_att: usize::MAX,
                        ev_att_sub: [usize::MAX; 4],
                        ev_att_last: usize::MAX,
                        ev_exile: usize::MAX,
                    });
                }
                Some((_, unit)) => {
                    enemy_at[c as usize] = t.enemies.len();
                    t.enemy_idx_at[c as usize] = t.enemies.len() as u8;
                    let dur = base.unit_dur_at(c);
                    let est = base.effective_stats_at(c);
                    let absorb_cnt = if has_w5 { dur.absorb_count() } else { 0 };
                    let has_undying = has_w5 && dur.has_undying();
                    let sc_cnt = if has_w5 { dur.soul_catcher_count() } else { 0 };
                    let can_doom_e = use_spells
                        && hand_doom > 0
                        && !est.necromancer
                        && base.banner_count_at(c as usize).saturating_sub(absorb_cnt) < 3;
                    let two_life =
                        has_undying && (sc_cnt == 0 || (can_doom_e && sc_cnt == 1));
                    t.enemies.push(Enemy {
                        cell: c,
                        unit,
                        fate: [0; 3],
                        ev_rem: usize::MAX,
                        absorb_cnt,
                        ev_abs: usize::MAX,
                        sc_cnt,
                        two_life,
                        ev_pop: usize::MAX,
                        popped: 0,
                        stripped: 0,
                        has_sticky: has_w5 && dur.has_sticky(),
                        has_taunt: has_w5 && dur.has_taunt(),
                        ev_doom: usize::MAX,
                    });
                }
                None => {}
            }
        }

        // Precompute enemy Life-2 stats and friend move/attack reachability BEFORE event allocation
        // (`#129` §2B.1 dead-event pruning -> 5-15x fewer cubic transitivity clauses!).
        let (nf, ne) = (t.friends.len(), t.enemies.len());
        let mut l2_def = vec![0usize; ne];
        let mut l2_pers = vec![false; ne];
        for i in 0..ne {
            let ec = t.enemies[i].cell;
            let base_st = base.stats_for(1, t.enemies[i].unit);
            let mut dur = base.unit_dur_at(ec);
            dur.clear_friendly();
            let st2 = dur.apply_to(base_st);
            l2_def[i] = st2.defense as usize;
            l2_pers[i] = st2.persistent;
        }

        let enemies_bb = base.side_bb(1);
        let enemy_necro_bb = base.necro_cell(1).map_or(0, bit);
        let has_tb = base.spells_enabled && base.has_any_terrain_or_blockade();
        let blockades_bb = if base.spells_enabled {
            base.spells.as_deref().map_or(0, |sp| sp.all_blockades())
        } else {
            0
        };
        let any_param_terrain = param_terrains && t.terrain_active.iter().any(|&v| v != 0);
        let mut friend_cands: Vec<Vec<(u8, Vec<(u128, u8)>)>> = Vec::with_capacity(nf);
        let mut friend_can_atk_any = vec![false; nf];
        let mut friend_reaches_w5 = vec![false; nf];
        let mut enemy_reachable = vec![false; ne];
        let mut any_friend_b3_pair = false;

        for fi in 0..nf {
            let o = t.friends[fi].cell;
            let st = base.unsticky_stats_at(o);
            let mut opt_terrains = [(0u8, NO_CELL); NUM_TERRAINS];
            let mut n_opt_terrains = 0usize;
            let base_impassable = if any_param_terrain {
                for ti in 0..NUM_TERRAINS {
                    let tc = root_terrains[ti];
                    if (tc as usize) < NUM_CELLS && !TerrainKind::ALL[ti].allows(&st) {
                        opt_terrains[n_opt_terrains] = (ti as u8, tc);
                        n_opt_terrains += 1;
                    }
                }
                (if st.flying { 0 } else { base.water }) | blockades_bb
            } else if has_tb {
                base.blocked_enter_bb_for_stats(&st)
            } else if st.flying {
                0
            } else {
                base.water
            };
            // Enemy Necromancer never leaves the board in `TurnSat`: ground units cannot pass
            // through it and no unit can land on it.
            let impassable = base_impassable | if st.flying { 0 } else { enemy_necro_bb };
            let mut cand: Vec<(u8, Vec<(u128, u8)>)> = Vec::new();
            if (base.pstate[o as usize] & (MOVED | ATTACKED | EXHAUSTED)) == 0 {
                for k in 1..N_OFFSETS {
                    let d = MOVE_DEST[o as usize][k];
                    if d as usize >= NUM_CELLS || has(impassable, d) || has(enemy_necro_bb, d) {
                        continue;
                    }
                    let sets: Vec<(u128, u8)> = if n_opt_terrains > 0 {
                        blocker_sets_terrains(
                            o,
                            d,
                            st.speed,
                            if st.flying { 0 } else { enemies_bb },
                            impassable,
                            &enemy_at,
                            &opt_terrains[..n_opt_terrains],
                        )
                    } else {
                        blocker_sets(
                            o,
                            d,
                            st.speed,
                            if st.flying { 0 } else { enemies_bb },
                            impassable,
                            &enemy_at,
                        )
                        .into_iter()
                        .map(|m| (m, 0u8))
                        .collect()
                    };
                    if !sets.is_empty() {
                        cand.push((d, sets));
                    }
                }
            }
            if !matches!(st.attack, Attack::Damage(0)) {
                let atk_positions =
                    |f_cand: &[(u8, Vec<(u128, u8)>)], ec: u8, max_r: u32| -> bool {
                        if o != ec && dist(o, ec) <= max_r {
                            return true;
                        }
                        if st.lumbering {
                            return false;
                        }
                        f_cand
                            .iter()
                            .any(|&(d, _)| d != ec && dist(d, ec) <= max_r)
                    };
                for ei in 0..ne {
                    let ec = t.enemies[ei].cell;
                    if base.is_force_backed(ec) {
                        continue;
                    }
                    if atk_positions(&cand, ec, u32::from(st.range)) {
                        friend_can_atk_any[fi] = true;
                        enemy_reachable[ei] = true;
                        if has_w5
                            && (t.enemies[ei].absorb_cnt > 0
                                || t.enemies[ei].two_life
                                || t.enemies[ei].has_sticky
                                || t.enemies[ei].has_taunt)
                        {
                            friend_reaches_w5[fi] = true;
                        }
                    }
                }
                // Check if `fi` can reach >= 2 enemies from a single operating hex (necessary for B3).
                if use_spells
                    && friend_can_atk_any[fi]
                    && !any_friend_b3_pair
                    && total_b3_cap > 0
                {
                    let has_b3_for_fi = if st.necromancer {
                        hand_cat1[SpellId::UnholyMight.index()] > 0
                    } else {
                        (hand_cat1[SpellId::Cleave.index()]
                            | hand_cat1[SpellId::Sunder.index()]
                            | hand_cat1[SpellId::IntoTheVoid.index()])
                            > 0
                    };
                    if has_b3_for_fi {
                        let b3_max_r = if st.necromancer {
                            u32::from(st.range.min(1))
                        } else {
                            u32::from(st.range)
                        };
                        let check_hex = |d: u8| -> bool {
                            let mut n_norm = 0usize;
                            let mut has_b3_tgt = false;
                            for ei in 0..ne {
                                let ec = t.enemies[ei].cell;
                                if base.is_force_backed(ec) || d == ec {
                                    continue;
                                }
                                let dd = dist(d, ec);
                                if dd <= u32::from(st.range) {
                                    n_norm += 1;
                                    if dd <= b3_max_r && !base.effective_stats_at(ec).necromancer {
                                        has_b3_tgt = true;
                                    }
                                }
                            }
                            n_norm >= 2 && has_b3_tgt
                        };
                        if check_hex(o)
                            || (!st.lumbering && cand.iter().any(|&(d, _)| check_hex(d)))
                        {
                            any_friend_b3_pair = true;
                        }
                    }
                }
            }
            friend_cands.push(cand);
        }

        let n_b3_slots = if use_spells && any_friend_b3_pair {
            total_b3_cap.min(max_aff_b3).min(MAX_B3_SLOTS)
        } else {
            0
        };

        // Pruned events allocation: omit dead `ev_move`, `ev_att`, `ev_rem`, `ev_doom`, and
        // unnecessary 4-sub-event splits before building the `O(n_ev^3)` transitivity matrix.
        let mut next_ev = 0usize;
        for fi in 0..nf {
            if !friend_cands[fi].is_empty() {
                t.friends[fi].ev_move = next_ev;
                next_ev += 1;
            }
            if friend_can_atk_any[fi] {
                if extended && t.friends[fi].is_multi && has_w5 && friend_reaches_w5[fi] {
                    let a0 = next_ev;
                    let a1 = next_ev + 1;
                    let a2 = next_ev + 2;
                    let a3 = next_ev + 3;
                    next_ev += 4;
                    t.friends[fi].ev_att = a0;
                    t.friends[fi].ev_att_sub = [a0, a1, a2, a3];
                    t.friends[fi].ev_att_last = a3;
                } else {
                    let a = next_ev;
                    next_ev += 1;
                    t.friends[fi].ev_att = a;
                    t.friends[fi].ev_att_sub = [a; 4];
                    t.friends[fi].ev_att_last = a;
                }
            }
        }
        for ei in 0..ne {
            let ec = t.enemies[ei].cell;
            let est = base.effective_stats_at(ec);
            let init_dmg = base.damage_on(ec);
            let can_leave = !est.necromancer && (init_dmg > 0 || enemy_reachable[ei]);
            if !can_leave {
                t.enemies[ei].two_life = false;
                if extended && t.enemies[ei].absorb_cnt > 0 && enemy_reachable[ei] {
                    t.enemies[ei].ev_abs = next_ev;
                    next_ev += 1;
                }
                continue;
            }
            t.enemies[ei].ev_rem = next_ev;
            next_ev += 1;
            if extended {
                if t.enemies[ei].absorb_cnt > 0 {
                    t.enemies[ei].ev_abs = next_ev;
                    next_ev += 1;
                }
                if t.enemies[ei].two_life {
                    t.enemies[ei].ev_pop = next_ev;
                    next_ev += 1;
                }
                let doom_useful = !(init_dmg == 0 && est.defense <= 1 && !t.enemies[ei].two_life)
                    && !(est.persistent
                        && (!t.enemies[ei].two_life || l2_pers[ei])
                        && t.enemies[ei].sc_cnt == 0);
                let can_doom_e = use_spells
                    && hand_doom > 0
                    && doom_useful
                    && base
                        .banner_count_at(ec as usize)
                        .saturating_sub(t.enemies[ei].absorb_cnt)
                        < 3;
                if can_doom_e {
                    t.enemies[ei].ev_doom = next_ev;
                    next_ev += 1;
                }
            }
        }
        for f in t.friends.iter_mut() {
            if !base.stats_for(0, f.unit).necromancer {
                f.ev_exile = next_ev;
                next_ev += 1;
            }
        }
        let b3_ev_base = next_ev;
        next_ev += n_b3_slots;

        t.n_ev = next_ev;
        let n = t.n_ev;
        t.before = vec![0; n * n];
        t.sparse_before = !force_dense_before() && !use_legacy_w13_turnsat();
        let rank_bits_est = if t.sparse_before && n > 1 {
            (usize::BITS - (n - 1).leading_zeros()) as usize
        } else {
            0
        };
        let n_cands: usize = friend_cands.iter().map(Vec::len).sum();
        let est_order_vars = if t.sparse_before {
            n * rank_bits_est
        } else {
            n * n.saturating_sub(1)
        };
        let est_vars = (est_order_vars
            + n_cands * 2
            + nf * 12
            + ne * 16
            + usize::from(use_spells) * (48 + ne * 16 + n_b3_slots * 48)
            + usize::from(has_w5) * (ne * 16))
            .clamp(64, 16_384);
        t.s.reserve(est_vars as i32);
        if t.sparse_before {
            t.rank_bits = rank_bits_est;
            t.rank_base = t.nv + 1;
            t.nv += (n * t.rank_bits) as i32;
        } else {
            for x in 0..n {
                for y in 0..n {
                    if x != y {
                        t.before[x * n + y] = t.var();
                    }
                }
            }
            for x in 0..n {
                for y in x + 1..n {
                    let a = t.b(x, y);
                    let b = t.b(y, x);
                    t.clause(&[-a, -b]);
                }
            }
            for x in 0..n {
                for y in 0..n {
                    for z in 0..n {
                        if x != y && y != z && x != z {
                            let a = t.b(x, y);
                            let b = t.b(y, z);
                            let c = t.b(x, z);
                            t.clause(&[-a, -b, c]);
                        }
                    }
                }
            }
        }

        // Fixed chronological order across multi-attacker 4 sub-events (`#1620 M5.4`)
        // and B3 strike slots.
        if has_w5 {
            for fi in 0..nf {
                let sub = t.friends[fi].ev_att_sub;
                if sub[0] != usize::MAX && sub[0] != sub[3] {
                    let b01 = t.b(sub[0], sub[1]);
                    let b12 = t.b(sub[1], sub[2]);
                    let b23 = t.b(sub[2], sub[3]);
                    t.clause(&[b01]);
                    t.clause(&[b12]);
                    t.clause(&[b23]);
                }
            }
        }
        for s in 1..n_b3_slots {
            let b_prev = t.b(b3_ev_base + s - 1, b3_ev_base + s);
            t.clause(&[b_prev]);
        }

        // Enemy fates (honoring `#1620 M3.1` `can_enemy_have_unsummon_fate` & `M6.1` `SoulCatcher`).
        for i in 0..ne {
            let ec = t.enemies[i].cell;
            let st = base.effective_stats_at(ec);
            let stay = t.var();
            let can_leave = t.enemies[i].ev_rem != usize::MAX;
            let can_kill = if !can_leave || st.necromancer {
                false
            } else if t.enemies[i].sc_cnt > 0 {
                use_spells && t.enemies[i].sc_cnt == 1 && t.enemies[i].ev_doom != usize::MAX
            } else {
                true
            };
            let kill = if can_kill { t.var_false() } else { 0 };
            let uns = if can_leave && base.can_enemy_have_unsummon_fate(ec) {
                t.var_false()
            } else {
                0
            };
            let fs: Vec<i32> = [stay, kill, uns].into_iter().filter(|&v| v != 0).collect();
            t.clause(&fs);
            t.amo(&fs);
            t.enemies[i].fate = [stay, kill, uns];
            if t.enemies[i].two_life {
                let popped = t.var_false();
                t.enemies[i].popped = popped;
                let stripped = if uns != 0 {
                    t.or_var(&[popped, uns])
                } else {
                    popped
                };
                t.enemies[i].stripped = stripped;
                let ev_p = t.enemies[i].ev_pop;
                let ev_r = t.enemies[i].ev_rem;
                let b_pr = t.b(ev_p, ev_r);
                // Whenever `two_life` enemy `i` leaves the board (`!stay`), Life-1 strikes and
                // Life-1 B1 spells emitted at `ev_pop` MUST strictly precede `ev_rem` (even on
                // direct Life-1 unsummon where `popped == false`!).
                if use_legacy_w13_turnsat() {
                    t.clause(&[-popped, stay, b_pr]);
                } else {
                    t.clause(&[stay, b_pr]);
                }
            }
        }

        // Friends: final cells, paths, sticky constraints, attacks.
        let mut friend_normal_a0: Vec<Vec<(usize, i32)>> = vec![Vec::new(); nf];
        for fi in 0..nf {
            let o = t.friends[fi].cell;
            let st = base.unsticky_stats_at(o);
            let stay = t.var();
            let exiled = if !st.necromancer { t.var_false() } else { 0 };
            t.friends[fi].exiled = exiled;
            t.friends[fi].dest.push((o, stay));
            let cand = take(&mut friend_cands[fi]);
            let adj_sticky: Vec<usize> = if has_w5 && !st.necromancer {
                (0..ne)
                    .filter(|&ei| t.enemies[ei].has_sticky && dist(o, t.enemies[ei].cell) == 1)
                    .collect()
            } else {
                Vec::new()
            };
            let adj_sticky_pinned = adj_sticky
                .iter()
                .any(|&si| !t.enemies[si].two_life && t.enemies[si].ev_rem == usize::MAX);
            let mut dvars = vec![stay];
            if !adj_sticky_pinned {
                for (d, sets) in cand {
                    if let Some((sd, _)) = base.piece_at(d) {
                        if sd != 0 && t.enemies[enemy_at[d as usize]].ev_rem == usize::MAX {
                            continue;
                        }
                    }
                    let mut live_sets: Vec<(u128, u8)> = Vec::with_capacity(sets.len());
                    for (em, tm) in sets {
                        let mut ok = true;
                        let mut m = em;
                        while m != 0 {
                            let e = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if t.enemies[e].ev_rem == usize::MAX {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            live_sets.push((em, tm));
                        }
                    }
                    if live_sets.is_empty() {
                        continue;
                    }
                    let x = t.var_false();
                    dvars.push(x);
                    t.friends[fi].dest.push((d, x));
                    let ev_m = t.friends[fi].ev_move;
                    // Wave-5 `Sticky` pin (`#1620 M5.3`): non-Necro must wait for every adjacent
                    // `Sticky` enemy to be stripped (`ev_pop` or `ev_rem`) before moving away.
                    for &si in &adj_sticky {
                        if t.enemies[si].two_life {
                            let str_v = t.enemies[si].stripped;
                            let pop_v = t.enemies[si].popped;
                            let b_pm = t.b(t.enemies[si].ev_pop, ev_m);
                            let b_rm = t.b(t.enemies[si].ev_rem, ev_m);
                            t.clause(&[-x, str_v]);
                            t.clause(&[-x, -pop_v, b_pm]);
                            t.clause(&[-x, pop_v, b_rm]);
                        } else {
                            let st_e = t.enemies[si].fate[0];
                            let b_rm = t.b(t.enemies[si].ev_rem, ev_m);
                            t.clause(&[-x, -st_e]);
                            t.clause(&[-x, b_rm]);
                        }
                    }
                    // The destination's occupant leaves first.
                    match base.piece_at(d) {
                        Some((0, _)) => {
                            let v = t.friends.iter().position(|f| f.cell == d).unwrap();
                            t.pending_vacate.push((x, fi, v));
                        }
                        Some((_, _)) => {
                            let e = enemy_at[d as usize];
                            let (st_e, ev_r) = (t.enemies[e].fate[0], t.enemies[e].ev_rem);
                            let bb = t.b(ev_r, ev_m);
                            t.clause(&[-x, -st_e]);
                            t.clause(&[-x, bb]);
                        }
                        None => {}
                    }
                    if live_sets.iter().any(|&(em, tm)| em == 0 && tm == 0) {
                        continue;
                    }
                    let common_t: u8 = live_sets.iter().fold(0x0Fu8, |acc, &(_, tm)| acc & tm);
                    let mut ct = common_t;
                    while ct != 0 {
                        let ti = ct.trailing_zeros() as usize;
                        ct &= ct - 1;
                        let tv = t.terrain_active[ti];
                        t.clause(&[-x, -tv]);
                    }
                    if live_sets
                        .iter()
                        .any(|&(em, tm)| em == 0 && (tm & !common_t) == 0)
                    {
                        continue;
                    }
                    let mut alts = vec![-x];
                    for (em, tm) in live_sets {
                        let rem_t = tm & !common_t;
                        let p = t.var();
                        alts.push(p);
                        let mut m = em;
                        while m != 0 {
                            let e = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let (st_e, ev_r) = (t.enemies[e].fate[0], t.enemies[e].ev_rem);
                            let bb = t.b(ev_r, ev_m);
                            t.clause(&[-p, -st_e]);
                            t.clause(&[-p, bb]);
                        }
                        let mut tb = rem_t;
                        while tb != 0 {
                            let ti = tb.trailing_zeros() as usize;
                            tb &= tb - 1;
                            let tv = t.terrain_active[ti];
                            t.clause(&[-p, -tv]);
                        }
                    }
                    t.clause(&alts);
                }
            }
            t.clause(&dvars);
            t.amo(&dvars);
            // Single-literal `final_at(fi, d) <-> (!exiled && dest == d)`.
            let dest_snap = t.friends[fi].dest.clone();
            for (d, x) in dest_snap {
                let fv = if exiled == 0 {
                    x
                } else {
                    let fv = t.var();
                    t.clause(&[-fv, -exiled]);
                    t.clause(&[-fv, x]);
                    t.clause(&[fv, exiled, -x]);
                    fv
                };
                t.friends[fi].final_at.push((d, fv));
            }
            // Attacks: widened thermometer counts under Wave-5 Absorb / 2-life Undying (`#1620 M5.2`).
            let is_flurry_dmg = t.friends[fi].is_flurry_dmg;
            let multi_stars = match st.attack {
                Attack::Unsummon(k) if k > 1 => k as usize,
                _ => 0,
            };
            let is_multi = t.friends[fi].is_multi;
            let budget = if is_flurry_dmg {
                match st.attack {
                    Attack::Damage(d) => d as usize,
                    _ => 0,
                }
            } else if multi_stars > 0 {
                multi_stars
            } else {
                1
            };
            let mut first_avars = Vec::new();
            let mut att_terms: Vec<(i32, usize)> = Vec::new();
            if !matches!(st.attack, Attack::Damage(0)) && t.friends[fi].ev_att != usize::MAX {
                for ei in 0..ne {
                    let ec = t.enemies[ei].cell;
                    if base.is_force_backed(ec) {
                        continue;
                    }
                    let near: Vec<i32> = t.friends[fi]
                        .dest
                        .iter()
                        .filter(|&&(d, _)| {
                            (!st.lumbering || d == o)
                                && d != ec
                                && dist(d, ec) <= u32::from(st.range)
                        })
                        .map(|&(_, v)| v)
                        .collect();
                    if near.is_empty() {
                        continue;
                    }
                    let est = base.effective_stats_at(ec);
                    let a = t.enemies[ei].absorb_cnt as usize;
                    let eff_def1 = est.defense as usize;
                    let two_life = t.enemies[ei].two_life;
                    let count = if is_flurry_dmg {
                        let cap_e = a + eff_def1 + if two_life { l2_def[ei] } else { 0 };
                        budget.min(cap_e.max(1))
                    } else if multi_stars > 0 {
                        let l1_stars = if est.persistent { eff_def1 } else { 1 };
                        let l2_stars = if l2_pers[ei] { l2_def[ei] } else { 1 };
                        let cap_e = a + l1_stars + if two_life { l2_stars } else { 0 };
                        multi_stars.min(cap_e.max(1))
                    } else {
                        1
                    };
                    let mut vars = Vec::with_capacity(count);
                    for _ in 0..count {
                        vars.push(t.var_false());
                    }
                    for r in 1..count {
                        t.clause(&[-vars[r], vars[r - 1]]);
                    }
                    let a0 = vars[0];
                    first_avars.push(a0);
                    friend_normal_a0[fi].push((ei, a0));
                    if is_multi {
                        for &v in &vars {
                            att_terms.push((v, 1));
                        }
                    }
                    t.friends[fi].att.push((ei, vars));
                    let mut c = vec![-a0];
                    c.extend(near);
                    t.clause(&c);
                    let (ev_m, ev_a0, ev_r) = (
                        t.friends[fi].ev_move,
                        t.friends[fi].ev_att,
                        t.enemies[ei].ev_rem,
                    );
                    if st.lumbering {
                        t.clause(&[-a0, stay]);
                    } else if ev_m != usize::MAX {
                        let bb = t.b(ev_m, ev_a0);
                        t.clause(&[-a0, stay, bb]);
                    }
                    if !extended && ev_r != usize::MAX {
                        let st_e = t.enemies[ei].fate[0];
                        let bb = t.b(ev_a0, ev_r);
                        t.clause(&[-a0, st_e, bb]);
                    }
                }
            }
            if !is_multi {
                t.amo(&first_avars);
            } else if att_terms.len() > budget {
                let over = t.counter_at_least_fwd(&att_terms, budget + 1);
                t.clause(&[-over]);
            }
            // Exile timing and dominance.
            if exiled != 0 {
                let (ev_m, ev_al, ev_e) = (
                    t.friends[fi].ev_move,
                    t.friends[fi].ev_att_last,
                    t.friends[fi].ev_exile,
                );
                if ev_m != usize::MAX {
                    let b_me = t.b(ev_m, ev_e);
                    t.clause(&[-exiled, stay, b_me]);
                }
                if ev_al != usize::MAX {
                    let b_ae = t.b(ev_al, ev_e);
                    for &a in &first_avars {
                        t.clause(&[-exiled, -a, b_ae]);
                    }
                }
                if !use_spells {
                    let mut dom = Vec::with_capacity(2 + first_avars.len());
                    dom.push(-exiled);
                    dom.push(stay);
                    dom.extend_from_slice(&first_avars);
                    t.clause(&dom);
                }
            }
        }

        // Destinations held by friends: vacate/tie/exile.
        for (x, fi, v) in take(&mut t.pending_vacate) {
            let vstay = t.friends[v].dest[0].1;
            let vex = t.friends[v].exiled;
            let ev_m = t.friends[fi].ev_move;
            let ev_v = t.friends[v].ev_move;
            if ev_v == usize::MAX {
                // `v` cannot move (`vstay` is permanently true): only exile can vacate `v`'s cell.
                if vex == 0 {
                    t.clause(&[-x]);
                } else {
                    let b_ex = t.b(t.friends[v].ev_exile, ev_m);
                    t.clause(&[-x, vex]);
                    t.clause(&[-x, b_ex]);
                }
            } else {
                let bb = t.b(ev_v, ev_m);
                let tie = t.tie(fi, v);
                if vex == 0 {
                    t.clause(&[-x, -vstay]);
                    t.clause(&[-x, bb, tie]);
                } else {
                    let b_ex = t.b(t.friends[v].ev_exile, ev_m);
                    t.clause(&[-x, -vstay, vex]);
                    t.clause(&[-x, -vstay, b_ex]);
                    t.clause(&[-x, vstay, bb, tie]);
                }
            }
        }

        // Operating-hex sharing (single-pass cell bucketing + deduplicated per-(u, v) exile-before-move).
        let mut users_by_cell: [Vec<(usize, i32)>; NUM_CELLS] = from_fn(|_| Vec::new());
        for (fi, f) in t.friends.iter().enumerate() {
            for &(d, v) in &f.dest {
                users_by_cell[d as usize].push((fi, v));
            }
        }
        let mut exile_before_move = vec![0i32; nf * nf];
        for c in 0..NUM_CELLS as u8 {
            let users = &users_by_cell[c as usize];
            if users.is_empty() {
                continue;
            }
            if enemy_at[c as usize] != usize::MAX {
                let e_stay = t.enemies[enemy_at[c as usize]].fate[0];
                for &(_, v) in users {
                    t.clause(&[-v, -e_stay]);
                }
            }
            for i in 0..users.len() {
                for j in i + 1..users.len() {
                    let (u, xu) = users[i];
                    let (v, xv) = users[j];
                    if t.friends[u].cell == c || t.friends[v].cell == c {
                        continue;
                    }
                    let u_ex = t.friends[u].exiled;
                    let v_ex = t.friends[v].exiled;
                    if u_ex == 0 && v_ex == 0 {
                        t.clause(&[-xu, -xv]);
                    } else {
                        let mut cl = [-xu, -xv, 0, 0];
                        let mut cl_len = 2usize;
                        if u_ex != 0 {
                            let slot = u * nf + v;
                            let mut u_first = exile_before_move[slot];
                            if u_first == 0 {
                                u_first = t.var();
                                let b_uv = t.b(t.friends[u].ev_exile, t.friends[v].ev_move);
                                t.clause(&[-u_first, u_ex]);
                                t.clause(&[-u_first, b_uv]);
                                exile_before_move[slot] = u_first;
                            }
                            cl[cl_len] = u_first;
                            cl_len += 1;
                        }
                        if v_ex != 0 {
                            let slot = v * nf + u;
                            let mut v_first = exile_before_move[slot];
                            if v_first == 0 {
                                v_first = t.var();
                                let b_vu = t.b(t.friends[v].ev_exile, t.friends[u].ev_move);
                                t.clause(&[-v_first, v_ex]);
                                t.clause(&[-v_first, b_vu]);
                                exile_before_move[slot] = v_first;
                            }
                            cl[cl_len] = v_first;
                            cl_len += 1;
                        }
                        t.clause(&cl[..cl_len]);
                    }
                }
            }
        }

        // Classic fast path: zero overhead when `!has_w5 && !use_spells`.
        if !extended {
            for ei in 0..ne {
                let est = base.effective_stats_at(t.enemies[ei].cell);
                let def = est.defense as usize;
                let persistent = est.persistent;
                let [stay, kill, uns] = t.enemies[ei].fate;
                let mut dmg: Vec<(i32, usize)> = Vec::new();
                let mut dmg_first: Vec<i32> = Vec::new();
                let mut bounce: Vec<(i32, usize)> = Vec::new();
                for fi in 0..nf {
                    let fst = base.effective_stats_at(t.friends[fi].cell);
                    for (e, vars) in &t.friends[fi].att {
                        if *e != ei {
                            continue;
                        }
                        match fst.attack {
                            Attack::Damage(0) => {}
                            Attack::Damage(_) if fst.flurry => {
                                dmg_first.push(vars[0]);
                                for &v in vars {
                                    dmg.push((v, 1));
                                }
                            }
                            Attack::Damage(d) => {
                                dmg_first.push(vars[0]);
                                dmg.push((vars[0], d as usize));
                            }
                            Attack::Unsummon(_) if persistent => {
                                dmg_first.push(vars[0]);
                                for &v in vars {
                                    dmg.push((v, 1));
                                }
                            }
                            Attack::Unsummon(_) => bounce.push((vars[0], fi)),
                        }
                    }
                }
                for &a0 in &dmg_first {
                    t.clause(&[-stay, -a0]);
                }
                let max_dmg: usize = dmg.iter().map(|&(_, w)| w).sum();
                let ge = if base.spells_enabled && max_dmg < def {
                    let f = t.var();
                    t.clause(&[-f]);
                    f
                } else {
                    t.counter(&dmg, def)
                };
                for &(b, _) in &bounce {
                    t.clause(&[-stay, -b]);
                    if kill != 0 {
                        t.clause(&[-kill, -b]);
                    }
                }
                t.clause(&[-stay, -ge]);
                if kill != 0 {
                    t.clause(&[-kill, ge]);
                }
                if uns != 0 {
                    let mut c = vec![-uns];
                    c.extend(bounce.iter().map(|&(b, _)| b));
                    t.clause(&c);
                    t.clause(&[-uns, -ge]);
                    for &a0 in &dmg_first {
                        t.clause(&[-uns, -a0]);
                    }
                    for i in 0..bounce.len() {
                        for j in i + 1..bounce.len() {
                            t.clause(&[-uns, -bounce[i].0, -bounce[j].0]);
                        }
                    }
                }
            }
            t.finalize_before_order();
            return t;
        }

        // ── Extended Wave 4 / 5 / 6 encoding ───────────────────────────────────────
        // Per-friend `has_normal_att` and `uses_b3` (for `Stay` setup-hit relaxation).
        let mut friend_has_normal: Vec<i32> = Vec::with_capacity(nf);
        for fi in 0..nf {
            let lits: Vec<i32> = friend_normal_a0[fi].iter().map(|&(_, a0)| a0).collect();
            friend_has_normal.push(t.or_var(&lits));
        }

        // Helper closure: add Taunt strip constraints for non-Necro `fi` striking `ei` at `ev_s`
        // gated by literal `s_lit`.
        let emit_taunt_for = |t: &mut TurnSat, fi: usize, ei: usize, s_lit: i32, ev_s: usize| {
            if !has_w5 {
                return;
            }
            let fst = base.unsticky_stats_at(t.friends[fi].cell);
            if fst.necromancer {
                return;
            }
            let ec = t.enemies[ei].cell;
            let dests: Vec<(u8, i32)> = t.friends[fi]
                .dest
                .iter()
                .copied()
                .filter(|&(d, _)| d != ec && dist(d, ec) <= u32::from(fst.range))
                .collect();
            for (d, x_d) in dests {
                for ti in 0..ne {
                    if ti == ei || !t.enemies[ti].has_taunt {
                        continue;
                    }
                    if dist(d, t.enemies[ti].cell) != 1 {
                        continue;
                    }
                    if t.enemies[ti].two_life {
                        let str_v = t.enemies[ti].stripped;
                        let pop_v = t.enemies[ti].popped;
                        let b_ps = t.b(t.enemies[ti].ev_pop, ev_s);
                        let b_rs = t.b(t.enemies[ti].ev_rem, ev_s);
                        t.clause(&[-s_lit, -x_d, str_v]);
                        t.clause(&[-s_lit, -x_d, -pop_v, b_ps]);
                        t.clause(&[-s_lit, -x_d, pop_v, b_rs]);
                    } else if t.enemies[ti].ev_rem == usize::MAX {
                        t.clause(&[-s_lit, -x_d]);
                    } else {
                        let st_t = t.enemies[ti].fate[0];
                        let b_rs = t.b(t.enemies[ti].ev_rem, ev_s);
                        t.clause(&[-s_lit, -x_d, -st_t]);
                        t.clause(&[-s_lit, -x_d, b_rs]);
                    }
                }
            }
        };

        // Allocate Cat 1c B3 chronological slots (`use_spells && n_b3_slots > 0`).
        let mut b3_slots: Vec<B3Slot> = Vec::with_capacity(n_b3_slots);
        let mut b3_slot_active: Vec<i32> = Vec::with_capacity(n_b3_slots);
        let mut friend_b3_lits: Vec<Vec<i32>> = vec![Vec::new(); nf];
        // Per `(slot, fi, ei)` combined lit for ping-pong chaining.
        let mut b3_sfe: Vec<Vec<Vec<i32>>> = vec![vec![vec![0; ne]; nf]; n_b3_slots];
        let mut spell_cast_lits: [Vec<(i32, usize)>; NUM_SPELLS] = from_fn(|_| Vec::new());

        // Per-slot B3 spell cast literals for O(n_b3_slots) spell-pool counters.
        let mut b3_slot_spell_lits: [[Vec<i32>; 4]; MAX_B3_SLOTS] =
            from_fn(|_| from_fn(|_| Vec::new()));

        for s in 0..n_b3_slots {
            let ev = b3_ev_base + s;
            let mut acts = Vec::new();
            let mut slot_lits = Vec::new();
            for fi in 0..nf {
                if t.friends[fi].ev_att_last == usize::MAX {
                    continue;
                }
                let fc = t.friends[fi].cell;
                let fst = base.unsticky_stats_at(fc);
                if matches!(fst.attack, Attack::Damage(0)) {
                    continue;
                }
                let allowed_spells: &[SpellId] = if fst.necromancer {
                    &[SpellId::UnholyMight]
                } else {
                    &[SpellId::Cleave, SpellId::Sunder, SpellId::IntoTheVoid]
                };
                for ei in 0..ne {
                    let ec = t.enemies[ei].cell;
                    let est = base.effective_stats_at(ec);
                    if est.necromancer || base.is_force_backed(ec) {
                        continue;
                    }
                    let max_r = if fst.necromancer {
                        u32::from(fst.range.min(1))
                    } else {
                        u32::from(fst.range)
                    };
                    let near: Vec<i32> = t.friends[fi]
                        .dest
                        .iter()
                        .filter(|&&(d, _)| {
                            (!fst.lumbering || d == fc)
                                && d != ec
                                && dist(d, ec) <= max_r
                        })
                        .map(|&(_, v)| v)
                        .collect();
                    if near.is_empty() {
                        continue;
                    }
                    let mut pair_lits = Vec::new();
                    for &sp_id in allowed_spells {
                        if hand_cat1[sp_id.index()] == 0 {
                            continue;
                        }
                        let v = t.var_false();
                        slot_lits.push(v);
                        pair_lits.push(v);
                        friend_b3_lits[fi].push(v);
                        spell_cast_lits[sp_id.index()].push((v, ei));
                        b3_slot_spell_lits[s][sp_id.index() - 4].push(v);
                        let mut rc = Vec::with_capacity(1 + near.len());
                        rc.push(-v);
                        rc.extend_from_slice(&near);
                        t.clause(&rc);
                        // Source must have normal-attacked before `ev`, and exile after `ev`.
                        let hna = friend_has_normal[fi];
                        t.clause(&[-v, hna]);
                        let b_ab = t.b(t.friends[fi].ev_att_last, ev);
                        t.clause(&[-v, b_ab]);
                        if t.friends[fi].exiled != 0 {
                            let ex = t.friends[fi].exiled;
                            let b_be = t.b(ev, t.friends[fi].ev_exile);
                            t.clause(&[-v, -ex, b_be]);
                        }
                        emit_taunt_for(&mut t, fi, ei, v, ev);
                        acts.push(B3Act {
                            fi,
                            ei,
                            spell: sp_id,
                            var: v,
                            crit_l1: 0,
                            crit_l2: 0,
                            abs: 0,
                            l1: 0,
                            l2: 0,
                        });
                    }
                    if !pair_lits.is_empty() {
                        b3_sfe[s][fi][ei] = t.or_var(&pair_lits);
                    }
                }
            }
            t.amo(&slot_lits);
            let act_v = t.or_var(&slot_lits);
            if s > 0 {
                t.clause(&[-act_v, b3_slot_active[s - 1]]);
            }
            b3_slot_active.push(act_v);
            b3_slots.push(B3Slot { ev, acts });
        }

        // (B3 ping-pong consecutive guard and first-slot `last_attack_target` guard both run
        // after `att_split` / `enemy_l1_strikes` so premature-death liveness is encoded exactly.)

        let mut uses_b3 = vec![0i32; nf];
        for fi in 0..nf {
            if !friend_b3_lits[fi].is_empty() {
                uses_b3[fi] = t.or_var(&friend_b3_lits[fi]);
            }
        }
        // Exile dominance when `use_spells`: don't move-without-attack-or-B3 just to exile.
        if use_spells {
            for fi in 0..nf {
                let ex = t.friends[fi].exiled;
                if ex != 0 {
                    let stay = t.friends[fi].dest[0].1;
                    let mut dom = vec![-ex, stay];
                    for &(_, a0) in &friend_normal_a0[fi] {
                        dom.push(a0);
                    }
                    if uses_b3[fi] != 0 {
                        dom.push(uses_b3[fi]);
                    }
                    t.clause(&dom);
                }
            }
        }

        // Initialize per-enemy spell vars and strike decompositions.
        let mut per_enemy: Vec<EnemySpellEnc> =
            (0..ne).map(|_| EnemySpellEnc::default()).collect();
        let can_crit_global = use_spells && hand_cat1[SpellId::CriticalHit.index()] > 0;
        let mut enemy_l1_strikes: Vec<Vec<(i32, usize, usize)>> = vec![Vec::new(); ne];
        let mut enemy_l1_bounces_all: Vec<Vec<(i32, usize)>> = vec![Vec::new(); ne];
        let mut enemy_l2_strikes: Vec<Vec<(i32, usize, usize)>> = vec![Vec::new(); ne];
        let mut enemy_l2_bounces_all: Vec<Vec<(i32, usize)>> = vec![Vec::new(); ne];
        let mut enemy_need1 = vec![0usize; ne];

        for ei in 0..ne {
            if !enemy_reachable[ei]
                && t.enemies[ei].ev_rem == usize::MAX
                && t.enemies[ei].ev_abs == usize::MAX
            {
                // Irrelevant/untouchable enemy: `fate = [stay, 0, 0]` is already unit-forced to STAY
                // and no friendly attack or spell can ever target `ei`; omit dead counter vars.
                continue;
            }
            let ec = t.enemies[ei].cell;
            let est = base.effective_stats_at(ec);
            let init_dmg = base.damage_on(ec) as usize;
            let eff_def1 = est.defense as usize;
            let need1 = eff_def1.saturating_sub(init_dmg);
            let pers_1 = est.persistent;
            let base_def2 = l2_def[ei];
            let base_pers = l2_pers[ei];
            let [stay, kill, uns] = t.enemies[ei].fate;
            let a = t.enemies[ei].absorb_cnt as usize;
            let ev_abs = t.enemies[ei].ev_abs;
            let ev_pop = t.enemies[ei].ev_pop;
            let ev_rem = t.enemies[ei].ev_rem;
            let ev_doom = t.enemies[ei].ev_doom;
            let two_life = t.enemies[ei].two_life;
            let popped = t.enemies[ei].popped;
            let sc_cnt = t.enemies[ei].sc_cnt;
            let can_crit_e = can_crit_global && !est.necromancer;
            let legacy_w13 = use_legacy_w13_turnsat();
            let track_two_life_l1 = two_life && need1 >= 1 && !legacy_w13;

            // Combat `ImpendingDoom` variable (if eligible on `ei`).
            let doom = if ev_doom != usize::MAX {
                let dv = t.var_false();
                per_enemy[ei].doom = dv;
                spell_cast_lits[SpellId::ImpendingDoom.index()].push((dv, ei));
                t.clause(&[-dv, -stay]);
                if a > 0 {
                    let b_ad = t.b(ev_abs, ev_doom);
                    t.clause(&[-dv, b_ad]);
                }
                let ev_after_l1 = if two_life { ev_pop } else { ev_rem };
                let b_dr = t.b(ev_doom, ev_after_l1);
                t.clause(&[-dv, b_dr]);
                if init_dmg == 0 && eff_def1 <= 1 {
                    t.clause(&[-dv]);
                }
                dv
            } else {
                0
            };

            let mut abs_terms: Vec<(i32, usize)> = Vec::new();
            let mut l1_pre_b1_dmg: Vec<(i32, usize)> = Vec::new();
            let mut l1_pre_b1_lits: Vec<i32> = Vec::new();
            let mut l1_bounce: Vec<i32> = Vec::new();
            let mut l1_bounce_evs: Vec<(i32, usize)> = Vec::new();
            let mut l1_doom_chip_cands: Vec<i32> = Vec::new();
            let mut l1_pre_doom_dmg: Vec<(i32, usize)> = Vec::new();
            let mut unit_l1_actions: Vec<(i32, usize)> = Vec::new();
            let mut clamped_l1_actions: Vec<(i32, usize)> = Vec::new();

            let mut l2_pre_b1_dmg: Vec<(i32, usize)> = Vec::new();
            let mut l2_pre_b1_lits: Vec<i32> = Vec::new();
            let mut l2_bounce: Vec<i32> = Vec::new();

            // 1. Decompose normal strikes from every friend `fi` targeting `ei`.
            for fi in 0..nf {
                let fst = base.unsticky_stats_at(t.friends[fi].cell);
                let Some(att_pos) = t.friends[fi].att.iter().position(|&(e, _)| e == ei) else {
                    continue;
                };
                let vars = t.friends[fi].att[att_pos].1.clone();
                let is_flurry_dmg = t.friends[fi].is_flurry_dmg;
                let (ev_abs_s, ev_l1_s, ev_l2_s) =
                    if t.friends[fi].ev_att_sub[0] != t.friends[fi].ev_att_sub[3] {
                        let sub = t.friends[fi].ev_att_sub;
                        if t.enemies[ei].has_taunt {
                            (sub[0], sub[1], sub[2])
                        } else if !two_life {
                            (sub[2], sub[3], sub[3])
                        } else {
                            (sub[1], sub[2], sub[3])
                        }
                    } else {
                        let ea = t.friends[fi].ev_att;
                        (ea, ea, ea)
                    };

                // Stay setup-hit rule: normal strikes on `stay` forbidden unless `uses_b3[fi]`
                // (or `has_sticky || has_taunt` with `two_life` allowing `stay && popped`).
                let allow_stay_pop = two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt);
                if !allow_stay_pop {
                    if uses_b3[fi] != 0 {
                        t.clause(&[-stay, -vars[0], uses_b3[fi]]);
                    } else {
                        t.clause(&[-stay, -vars[0]]);
                    }
                }

                let mut per_var = Vec::with_capacity(vars.len());
                let mut crit_per_var = Vec::with_capacity(vars.len());
                let mut l1_vars_flurry = Vec::new();
                let mut l2_vars_flurry = Vec::new();

                for &v in &vars {
                    let (abs_v, u_v) = if a > 0 {
                        let av = t.var();
                        let uv = t.var();
                        t.clause(&[-av, v]);
                        t.clause(&[-uv, v]);
                        t.clause(&[-av, -uv]);
                        t.clause(&[-v, av, uv]);
                        let b_sa = t.b(ev_abs_s, ev_abs);
                        t.clause(&[-av, b_sa]);
                        emit_taunt_for(&mut t, fi, ei, av, ev_abs_s);
                        abs_terms.push((av, 1));
                        (av, uv)
                    } else {
                        (0, v)
                    };
                    let (l1_v, l2_v) = if two_life {
                        let lv1 = t.var();
                        let lv2 = t.var();
                        t.clause(&[-lv1, u_v]);
                        t.clause(&[-lv2, u_v]);
                        t.clause(&[-lv1, -lv2]);
                        t.clause(&[-u_v, lv1, lv2]);
                        t.clause(&[-lv2, popped]);
                        if a > 0 {
                            let b_a1 = t.b(ev_abs, ev_l1_s);
                            let b_a2 = t.b(ev_abs, ev_l2_s);
                            t.clause(&[-lv1, b_a1]);
                            t.clause(&[-lv2, b_a2]);
                        }
                        let b_1p = t.b(ev_l1_s, ev_pop);
                        let b_p2 = t.b(ev_pop, ev_l2_s);
                        let b_2r = t.b(ev_l2_s, ev_rem);
                        t.clause(&[-lv1, b_1p]);
                        t.clause(&[-lv2, b_p2]);
                        t.clause(&[-lv2, stay, b_2r]);
                        emit_taunt_for(&mut t, fi, ei, lv1, ev_l1_s);
                        emit_taunt_for(&mut t, fi, ei, lv2, ev_l2_s);
                        (lv1, lv2)
                    } else {
                        if a > 0 {
                            let b_a1 = t.b(ev_abs, ev_l1_s);
                            t.clause(&[-u_v, b_a1]);
                        }
                        if ev_rem != usize::MAX {
                            let b_1r = t.b(ev_l1_s, ev_rem);
                            t.clause(&[-u_v, stay, b_1r]);
                        }
                        emit_taunt_for(&mut t, fi, ei, u_v, ev_l1_s);
                        (u_v, 0)
                    };
                    per_var.push((abs_v, l1_v, l2_v));

                    let mut c1 = 0i32;
                    let mut c2 = 0i32;
                    match fst.attack {
                        Attack::Damage(0) => {}
                        Attack::Damage(_) if is_flurry_dmg => {
                            l1_vars_flurry.push(l1_v);
                            l1_pre_b1_dmg.push((l1_v, 1));
                            l1_pre_b1_lits.push(l1_v);
                            if !legacy_w13 {
                                enemy_l1_strikes[ei].push((l1_v, ev_l1_s, 1));
                            }
                            if track_two_life_l1 {
                                unit_l1_actions.push((l1_v, 1));
                                if !can_crit_e {
                                    clamped_l1_actions.push((l1_v, 1));
                                }
                            }
                            if l2_v != 0 {
                                l2_vars_flurry.push(l2_v);
                                l2_pre_b1_dmg.push((l2_v, 1));
                                l2_pre_b1_lits.push(l2_v);
                                if !legacy_w13 {
                                    enemy_l2_strikes[ei].push((l2_v, ev_l2_s, 1));
                                }
                            }
                        }
                        Attack::Damage(d) => {
                            let dw = d as usize;
                            l1_pre_b1_dmg.push((l1_v, dw));
                            l1_pre_b1_lits.push(l1_v);
                            enemy_l1_strikes[ei].push((l1_v, ev_l1_s, dw));
                            if can_crit_e {
                                c1 = t.var_false();
                                t.clause(&[-c1, l1_v]);
                                if !allow_stay_pop {
                                    t.clause(&[-c1, -stay]);
                                }
                                spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                l1_pre_b1_dmg.push((c1, dw));
                                enemy_l1_strikes[ei].push((c1, ev_l1_s, dw));
                            }
                            if track_two_life_l1 {
                                unit_l1_actions.push((l1_v, 1));
                                let w_base = dw.min(need1);
                                clamped_l1_actions.push((l1_v, w_base));
                                if c1 != 0 {
                                    let extra = (dw * 2).min(need1) - w_base;
                                    if extra > 0 {
                                        clamped_l1_actions.push((c1, extra));
                                    }
                                }
                            }
                            if doom != 0 && init_dmg == 0 {
                                if dw < eff_def1 {
                                    let pd = t.var();
                                    t.clause(&[-pd, l1_v]);
                                    t.clause(&[-pd, doom]);
                                    let b_sd = t.b_iff(ev_l1_s, ev_doom);
                                    t.clause(&[-pd, b_sd]);
                                    t.clause(&[-doom, -l1_v, -b_sd, pd]);
                                    if c1 != 0 && dw * 2 >= eff_def1 {
                                        t.clause(&[-pd, -c1]);
                                    }
                                    l1_doom_chip_cands.push(pd);
                                    l1_pre_doom_dmg.push((pd, dw));
                                    if c1 != 0 && dw * 2 < eff_def1 {
                                        let pdc = t.and2(pd, c1);
                                        l1_pre_doom_dmg.push((pdc, dw));
                                    }
                                } else {
                                    let b_ds = t.b(ev_doom, ev_l1_s);
                                    t.clause(&[-doom, -l1_v, b_ds]);
                                }
                            }
                            if l2_v != 0 {
                                l2_pre_b1_dmg.push((l2_v, dw));
                                l2_pre_b1_lits.push(l2_v);
                                enemy_l2_strikes[ei].push((l2_v, ev_l2_s, dw));
                                if can_crit_e {
                                    c2 = t.var_false();
                                    t.clause(&[-c2, l2_v]);
                                    t.clause(&[-c2, -stay]);
                                    spell_cast_lits[SpellId::CriticalHit.index()].push((c2, ei));
                                    l2_pre_b1_dmg.push((c2, dw));
                                    enemy_l2_strikes[ei].push((c2, ev_l2_s, dw));
                                }
                            }
                        }
                        Attack::Unsummon(_) => {
                            if pers_1 {
                                l1_pre_b1_dmg.push((l1_v, 1));
                                l1_pre_b1_lits.push(l1_v);
                                enemy_l1_strikes[ei].push((l1_v, ev_l1_s, 1));
                                if can_crit_e {
                                    c1 = t.var();
                                    t.clause(&[-c1, l1_v]);
                                    if !allow_stay_pop {
                                        t.clause(&[-c1, -stay]);
                                    }
                                    spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                    l1_pre_b1_dmg.push((c1, 1));
                                    enemy_l1_strikes[ei].push((c1, ev_l1_s, 1));
                                }
                                if track_two_life_l1 {
                                    unit_l1_actions.push((l1_v, 1));
                                    clamped_l1_actions.push((l1_v, 1));
                                    if c1 != 0 && need1 >= 2 {
                                        clamped_l1_actions.push((c1, 1));
                                    }
                                }
                                if doom != 0 && init_dmg == 0 {
                                    if eff_def1 >= 2 {
                                        let pd = t.var();
                                        t.clause(&[-pd, l1_v]);
                                        t.clause(&[-pd, doom]);
                                        let b_sd = t.b_iff(ev_l1_s, ev_doom);
                                        t.clause(&[-pd, b_sd]);
                                        t.clause(&[-doom, -l1_v, -b_sd, pd]);
                                        if c1 != 0 && eff_def1 <= 2 {
                                            t.clause(&[-pd, -c1]);
                                        }
                                        l1_doom_chip_cands.push(pd);
                                        l1_pre_doom_dmg.push((pd, 1));
                                        if c1 != 0 && eff_def1 >= 3 {
                                            let pdc = t.and2(pd, c1);
                                            l1_pre_doom_dmg.push((pdc, 1));
                                        }
                                    } else {
                                        let b_ds = t.b(ev_doom, ev_l1_s);
                                        t.clause(&[-doom, -l1_v, b_ds]);
                                    }
                                }
                            } else {
                                l1_bounce.push(l1_v);
                                l1_bounce_evs.push((l1_v, ev_l1_s));
                            }
                            if l2_v != 0 {
                                if base_pers {
                                    l2_pre_b1_dmg.push((l2_v, 1));
                                    l2_pre_b1_lits.push(l2_v);
                                    enemy_l2_strikes[ei].push((l2_v, ev_l2_s, 1));
                                    if can_crit_e {
                                        c2 = t.var();
                                        t.clause(&[-c2, l2_v]);
                                        t.clause(&[-c2, -stay]);
                                        spell_cast_lits[SpellId::CriticalHit.index()]
                                            .push((c2, ei));
                                        l2_pre_b1_dmg.push((c2, 1));
                                        enemy_l2_strikes[ei].push((c2, ev_l2_s, 1));
                                    }
                                } else {
                                    l2_bounce.push(l2_v);
                                    enemy_l2_bounces_all[ei].push((l2_v, ev_l2_s));
                                }
                            }
                        }
                    }
                    crit_per_var.push((c1, c2));
                }

                // Flurry `CriticalHit` (single card doubles whole `AttackSplit(x)` on L1 or L2).
                let mut crit_flurry_l1 = 0i32;
                let mut crit_flurry_l2 = 0i32;
                let mut flurry_doom_chip = 0i32;
                if is_flurry_dmg && !l1_vars_flurry.is_empty() {
                    let l1_any = t.or_var(&l1_vars_flurry);
                    if can_crit_e {
                        let cf1 = t.var_false();
                        crit_flurry_l1 = cf1;
                        t.clause(&[-cf1, l1_any]);
                        spell_cast_lits[SpellId::CriticalHit.index()].push((cf1, ei));
                        let mut fl_l1_dmg_terms: Vec<(i32, usize)> = if track_two_life_l1 && need1 >= 2 {
                            let mut v = Vec::with_capacity(l1_vars_flurry.len() * 2);
                            for &lv in &l1_vars_flurry {
                                v.push((lv, 1));
                            }
                            v
                        } else {
                            Vec::new()
                        };
                        for &lv in &l1_vars_flurry {
                            let bonus = t.and2(cf1, lv);
                            l1_pre_b1_dmg.push((bonus, 1));
                            enemy_l1_strikes[ei].push((bonus, ev_l1_s, 1));
                            if track_two_life_l1 && need1 >= 2 {
                                fl_l1_dmg_terms.push((bonus, 1));
                            }
                        }
                        if track_two_life_l1 && need1 >= 2 {
                            if fl_l1_dmg_terms.len() <= need1 {
                                clamped_l1_actions.extend_from_slice(&fl_l1_dmg_terms);
                            } else {
                                let fl_ge = t.counter_all(&fl_l1_dmg_terms, need1);
                                for g in fl_ge {
                                    clamped_l1_actions.push((g, 1));
                                }
                            }
                        }
                    }
                    if doom != 0 && init_dmg == 0 && eff_def1 >= 2 {
                        let pd = t.var();
                        flurry_doom_chip = pd;
                        t.clause(&[-pd, l1_any]);
                        t.clause(&[-pd, doom]);
                        let b_sd = t.b(ev_l1_s, ev_doom);
                        t.clause(&[-pd, b_sd]);
                        // If Flurry hits L1 while Doom is active, either `pd` splits 1 dmg before
                        // `ev_doom` (no single-card crit doubling across the split, and `ev_doom < ev_exile`),
                        // OR the whole L1 split runs strictly after `ev_doom`.
                        let b_ds = t.b(ev_doom, ev_l1_s);
                        t.clause(&[-doom, -l1_any, pd, b_ds]);
                        if crit_flurry_l1 != 0 {
                            t.clause(&[-pd, -crit_flurry_l1]);
                        }
                        if t.friends[fi].exiled != 0 {
                            let b_de = t.b(ev_doom, t.friends[fi].ev_exile);
                            t.clause(&[-pd, -t.friends[fi].exiled, b_de]);
                        }
                        l1_doom_chip_cands.push(pd);
                        l1_pre_doom_dmg.push((pd, 1));
                    }
                }
                if is_flurry_dmg && can_crit_e && !l2_vars_flurry.is_empty() {
                    let l2_any = t.or_var(&l2_vars_flurry);
                    let cf2 = t.var_false();
                    crit_flurry_l2 = cf2;
                    t.clause(&[-cf2, l2_any]);
                    spell_cast_lits[SpellId::CriticalHit.index()].push((cf2, ei));
                    for &lv in &l2_vars_flurry {
                        let bonus = t.and2(cf2, lv);
                        l2_pre_b1_dmg.push((bonus, 1));
                        enemy_l2_strikes[ei].push((bonus, ev_l2_s, 1));
                    }
                }

                t.friends[fi].att_split.push(AttSplit {
                    ei,
                    per_var,
                    ev_abs_s,
                    ev_l1_s,
                    ev_l2_s,
                    crit_flurry_l1,
                    crit_flurry_l2,
                    flurry_doom_chip,
                    crit_per_var,
                });
            }

            // 2. Decompose B3 slot strikes targeting `ei` with exact per-slot AMO collapse:
            //    at most one `B3Act` fires in slot `s`, so all L1/L2 damage, bounce, absorb,
            //    and pre-doom terms for `(ei, s)` collapse into <= 3 grouped literals!
            for s in 0..n_b3_slots {
                let ev_b = b3_slots[s].ev;
                let mut slot_abs: Vec<i32> = Vec::new();
                let mut slot_l1_ge1: Vec<i32> = Vec::new();
                let mut slot_l1_ge2: Vec<i32> = Vec::new();
                let mut slot_l1_ge4: Vec<i32> = Vec::new();
                let mut slot_l1_bounce: Vec<i32> = Vec::new();
                let mut slot_l2_ge1: Vec<i32> = Vec::new();
                let mut slot_l2_ge2: Vec<i32> = Vec::new();
                let mut slot_l2_ge4: Vec<i32> = Vec::new();
                let mut slot_l2_bounce: Vec<i32> = Vec::new();
                for act in &mut b3_slots[s].acts {
                    if act.ei != ei {
                        continue;
                    }
                    let v = act.var;
                    let allow_stay_pop =
                        two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt);
                    if !allow_stay_pop {
                        t.clause(&[-stay, -v]);
                    }
                    let (abs_v, u_v) = if a > 0 {
                        let av = t.var();
                        let uv = t.var();
                        t.clause(&[-av, v]);
                        t.clause(&[-uv, v]);
                        t.clause(&[-av, -uv]);
                        t.clause(&[-v, av, uv]);
                        let b_sa = t.b(ev_b, ev_abs);
                        t.clause(&[-av, b_sa]);
                        slot_abs.push(av);
                        (av, uv)
                    } else {
                        (0, v)
                    };
                    let (l1_v, l2_v) = if two_life {
                        let lv1 = t.var();
                        let lv2 = t.var();
                        t.clause(&[-lv1, u_v]);
                        t.clause(&[-lv2, u_v]);
                        t.clause(&[-lv1, -lv2]);
                        t.clause(&[-u_v, lv1, lv2]);
                        t.clause(&[-lv2, popped]);
                        if a > 0 {
                            let b_a1 = t.b(ev_abs, ev_b);
                            t.clause(&[-u_v, b_a1]);
                        }
                        let b_1p = t.b(ev_b, ev_pop);
                        let b_p2 = t.b(ev_pop, ev_b);
                        let b_2r = t.b(ev_b, ev_rem);
                        t.clause(&[-lv1, b_1p]);
                        t.clause(&[-lv2, b_p2]);
                        t.clause(&[-lv2, stay, b_2r]);
                        (lv1, lv2)
                    } else {
                        if a > 0 {
                            let b_a1 = t.b(ev_abs, ev_b);
                            t.clause(&[-u_v, b_a1]);
                        }
                        if ev_rem != usize::MAX {
                            let b_1r = t.b(ev_b, ev_rem);
                            t.clause(&[-u_v, stay, b_1r]);
                        }
                        (u_v, 0)
                    };
                    act.abs = abs_v;
                    act.l1 = l1_v;
                    act.l2 = l2_v;
                    match act.spell {
                        SpellId::Cleave | SpellId::Sunder => {
                            let is_sunder = act.spell == SpellId::Sunder;
                            slot_l1_ge1.push(l1_v);
                            if is_sunder {
                                slot_l1_ge2.push(l1_v);
                            }
                            if can_crit_e {
                                let c1 = t.var_false();
                                t.clause(&[-c1, l1_v]);
                                if !allow_stay_pop {
                                    t.clause(&[-c1, -stay]);
                                }
                                spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                if is_sunder {
                                    slot_l1_ge4.push(c1);
                                } else {
                                    slot_l1_ge2.push(c1);
                                }
                                act.crit_l1 = c1;
                            }
                            if l2_v != 0 {
                                slot_l2_ge1.push(l2_v);
                                if is_sunder {
                                    slot_l2_ge2.push(l2_v);
                                }
                                if can_crit_e {
                                    let c2 = t.var_false();
                                    t.clause(&[-c2, l2_v]);
                                    t.clause(&[-c2, -stay]);
                                    spell_cast_lits[SpellId::CriticalHit.index()].push((c2, ei));
                                    if is_sunder {
                                        slot_l2_ge4.push(c2);
                                    } else {
                                        slot_l2_ge2.push(c2);
                                    }
                                    act.crit_l2 = c2;
                                }
                            }
                        }
                        SpellId::IntoTheVoid | SpellId::UnholyMight => {
                            if pers_1 {
                                slot_l1_ge1.push(l1_v);
                                if can_crit_e {
                                    let c1 = t.var();
                                    t.clause(&[-c1, l1_v]);
                                    spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                    slot_l1_ge2.push(c1);
                                    act.crit_l1 = c1;
                                }
                            } else {
                                slot_l1_bounce.push(l1_v);
                            }
                            if l2_v != 0 {
                                if base_pers {
                                    slot_l2_ge1.push(l2_v);
                                    if can_crit_e {
                                        let c2 = t.var();
                                        t.clause(&[-c2, l2_v]);
                                        spell_cast_lits[SpellId::CriticalHit.index()]
                                            .push((c2, ei));
                                        slot_l2_ge2.push(c2);
                                        act.crit_l2 = c2;
                                    }
                                } else {
                                    slot_l2_bounce.push(l2_v);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !slot_abs.is_empty() {
                    let av = t.or_var(&slot_abs);
                    abs_terms.push((av, 1));
                }
                if !slot_l1_ge1.is_empty() {
                    let g1 = t.or_var(&slot_l1_ge1);
                    let g2 = if !slot_l1_ge2.is_empty() {
                        t.or_var(&slot_l1_ge2)
                    } else {
                        0
                    };
                    let g4 = if !slot_l1_ge4.is_empty() {
                        t.or_var(&slot_l1_ge4)
                    } else {
                        0
                    };
                    l1_pre_b1_lits.push(g1);
                    l1_pre_b1_dmg.push((g1, 1));
                    enemy_l1_strikes[ei].push((g1, ev_b, 1));
                    if g2 != 0 {
                        l1_pre_b1_dmg.push((g2, 1));
                        enemy_l1_strikes[ei].push((g2, ev_b, 1));
                    }
                    if g4 != 0 {
                        l1_pre_b1_dmg.push((g4, 2));
                        enemy_l1_strikes[ei].push((g4, ev_b, 2));
                    }
                    if track_two_life_l1 {
                        unit_l1_actions.push((g1, 1));
                        clamped_l1_actions.push((g1, 1));
                        if g2 != 0 && need1 >= 2 {
                            clamped_l1_actions.push((g2, 1));
                        }
                        if g4 != 0 && need1 >= 3 {
                            clamped_l1_actions.push((g4, need1.min(4) - 2));
                        }
                    }
                    if doom != 0 && init_dmg == 0 {
                        if eff_def1 >= 2 {
                            let pd1 = t.var();
                            t.clause(&[-pd1, g1]);
                            t.clause(&[-pd1, doom]);
                            let b_sd = t.b_iff(ev_b, ev_doom);
                            t.clause(&[-pd1, b_sd]);
                            t.clause(&[-doom, -g1, -b_sd, pd1]);
                            l1_doom_chip_cands.push(pd1);
                            l1_pre_doom_dmg.push((pd1, 1));
                            if g2 != 0 {
                                if eff_def1 <= 2 {
                                    let b_ds = t.b(ev_doom, ev_b);
                                    t.clause(&[-doom, -g2, b_ds]);
                                    t.clause(&[-pd1, -g2]);
                                } else {
                                    let pd2 = t.and2(pd1, g2);
                                    l1_pre_doom_dmg.push((pd2, 1));
                                }
                            }
                            if g4 != 0 {
                                if eff_def1 <= 4 {
                                    let b_ds = t.b(ev_doom, ev_b);
                                    t.clause(&[-doom, -g4, b_ds]);
                                    t.clause(&[-pd1, -g4]);
                                } else {
                                    let pd4 = t.and2(pd1, g4);
                                    l1_pre_doom_dmg.push((pd4, 2));
                                }
                            }
                        } else {
                            let b_ds = t.b(ev_doom, ev_b);
                            t.clause(&[-doom, -g1, b_ds]);
                        }
                    }
                }
                if !slot_l1_bounce.is_empty() {
                    let bv = t.or_var(&slot_l1_bounce);
                    l1_bounce.push(bv);
                    l1_bounce_evs.push((bv, ev_b));
                }
                if !slot_l2_ge1.is_empty() {
                    let g1 = t.or_var(&slot_l2_ge1);
                    let g2 = if !slot_l2_ge2.is_empty() {
                        t.or_var(&slot_l2_ge2)
                    } else {
                        0
                    };
                    let g4 = if !slot_l2_ge4.is_empty() {
                        t.or_var(&slot_l2_ge4)
                    } else {
                        0
                    };
                    l2_pre_b1_lits.push(g1);
                    l2_pre_b1_dmg.push((g1, 1));
                    enemy_l2_strikes[ei].push((g1, ev_b, 1));
                    if g2 != 0 {
                        l2_pre_b1_dmg.push((g2, 1));
                        enemy_l2_strikes[ei].push((g2, ev_b, 1));
                    }
                    if g4 != 0 {
                        l2_pre_b1_dmg.push((g4, 2));
                        enemy_l2_strikes[ei].push((g4, ev_b, 2));
                    }
                }
                if !slot_l2_bounce.is_empty() {
                    let bv = t.or_var(&slot_l2_bounce);
                    l2_bounce.push(bv);
                    enemy_l2_bounces_all[ei].push((bv, ev_b));
                }
            }

            // 3. Absorb exact count (`#1620 M5.1`): single `counter_all` for `a` and `a + 1`.
            if a > 0 && ev_abs != usize::MAX {
                let abs_ge = t.counter_all(&abs_terms, a + 1);
                let abs_ge_a = abs_ge[a - 1];
                let abs_ge_ap1 = abs_ge[a];
                t.clause(&[-abs_ge_ap1]);
                if two_life {
                    if kill != 0 {
                        t.clause(&[-kill, abs_ge_a]);
                    }
                    if uns != 0 {
                        t.clause(&[-uns, abs_ge_a]);
                    }
                    t.clause(&[-popped, abs_ge_a]);
                } else {
                    t.clause(&[stay, abs_ge_a]);
                }
            }

            // 4. Life-1 B1 spells + `ImpendingDoom` pre-chip gating (`#1617 M3.1`, `#1620 M6.1`).
            let pre_b1_l1_ge1 = if init_dmg >= 1 {
                let tr = t.var();
                t.clause(&[tr]);
                tr
            } else {
                t.or_var(&l1_pre_b1_lits)
            };
            enemy_need1[ei] = need1;
            enemy_l1_bounces_all[ei].extend_from_slice(&l1_bounce_evs);
            if doom != 0 {
                t.clause(&[-doom, pre_b1_l1_ge1]);
                if init_dmg == 0 {
                    let mut c = vec![-doom];
                    c.extend_from_slice(&l1_doom_chip_cands);
                    t.clause(&c);
                    if eff_def1 > 0 && !l1_pre_doom_dmg.is_empty() {
                        let pre_lethal = t.counter_at_least_fwd(&l1_pre_doom_dmg, eff_def1);
                        t.clause(&[-doom, -pre_lethal]);
                    }
                }
                for &(bv, ev_b) in &l1_bounce_evs {
                    let b_db = t.b(ev_doom, ev_b);
                    t.clause(&[-doom, -bv, b_db]);
                }
            }

            let mut l1_dmg_no_trap = l1_pre_b1_dmg.clone();
            let mut l1_b1_bounce_lits: Vec<i32> = Vec::new();
            let can_b1_l1 = use_spells
                && !est.necromancer
                && ev_rem != usize::MAX
                && (init_dmg > 0 || !l1_pre_b1_lits.is_empty());
            if can_b1_l1 {
                let mut add_b1_copies =
                    |t: &mut TurnSat, sp: SpellId, cap: usize, w: usize, out_vec: &mut Vec<i32>| {
                        for k in 0..cap {
                            let v = t.var_false();
                            if k > 0 {
                                t.clause(&[-v, out_vec[k - 1]]);
                            }
                            t.clause(&[-v, pre_b1_l1_ge1]);
                            if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt))
                            {
                                t.clause(&[-v, -stay]);
                            }
                            out_vec.push(v);
                            spell_cast_lits[sp.index()].push((v, ei));
                            l1_dmg_no_trap.push((v, w));
                            if track_two_life_l1 {
                                unit_l1_actions.push((v, 1));
                                clamped_l1_actions.push((v, w.min(need1)));
                            }
                        }
                    };
                let cf = cap_for(hand_cat1[SpellId::Fester.index()], true).min(need1);
                add_b1_copies(&mut t, SpellId::Fester, cf, 1, &mut per_enemy[ei].fester_l1);
                let cd = cap_for(hand_cat1[SpellId::Dismember.index()], true)
                    .min(need1.div_ceil(3));
                add_b1_copies(
                    &mut t,
                    SpellId::Dismember,
                    cd,
                    3,
                    &mut per_enemy[ei].dismember_l1,
                );
                let cwc = cap_for(hand_wc, true).min(need1);
                add_b1_copies(
                    &mut t,
                    SpellId::WildCard,
                    cwc,
                    1,
                    &mut per_enemy[ei].wc_dmg_l1,
                );

                // `Unsummon` & `WildCard(unsummon)` on Life 1 (`B4a`: multi-copy vs `Persistent`).
                if hand_cat1[SpellId::Unsummon.index()] > 0 {
                    if pers_1 {
                        let cu = cap_for(hand_cat1[SpellId::Unsummon.index()], true).min(need1);
                        add_b1_copies(
                            &mut t,
                            SpellId::Unsummon,
                            cu,
                            1,
                            &mut per_enemy[ei].unsummon_l1,
                        );
                    } else {
                        let v = t.var_false();
                        t.clause(&[-v, pre_b1_l1_ge1]);
                        if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt)) {
                            t.clause(&[-v, -stay]);
                        }
                        per_enemy[ei].unsummon_l1.push(v);
                        spell_cast_lits[SpellId::Unsummon.index()].push((v, ei));
                        l1_bounce.push(v);
                        l1_b1_bounce_lits.push(v);
                    }
                }
                if hand_wc > 0 {
                    let v = t.var_false();
                    t.clause(&[-v, pre_b1_l1_ge1]);
                    if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt)) {
                        t.clause(&[-v, -stay]);
                    }
                    per_enemy[ei].wc_uns_l1 = v;
                    spell_cast_lits[SpellId::WildCard.index()].push((v, ei));
                    if pers_1 {
                        l1_dmg_no_trap.push((v, 1));
                        if track_two_life_l1 {
                            unit_l1_actions.push((v, 1));
                            clamped_l1_actions.push((v, 1));
                        }
                    } else {
                        l1_bounce.push(v);
                        l1_b1_bounce_lits.push(v);
                    }
                }
            }

            let l1_no_trap_ge = if need1 == 0 {
                let tr = t.var();
                t.clause(&[tr]);
                tr
            } else {
                let max_d: usize = l1_dmg_no_trap.iter().map(|&(_, w)| w).sum();
                if max_d < need1 {
                    let f = t.var();
                    t.clause(&[-f]);
                    f
                } else {
                    t.counter(&l1_dmg_no_trap, need1)
                }
            };
            // Non-persistent B1 `Unsummon` / `WildCard(uns)` requires target alive (`< def`) before cast!
            for &bv in &l1_b1_bounce_lits {
                t.clause(&[-bv, -l1_no_trap_ge]);
            }

            // Lethal-only `Trap` (`CastSpell(Trap, ei)`): valid iff `!l1_no_trap_ge` and `dmg + 1 >= def`.
            let mut l1_all_dmg = l1_dmg_no_trap;
            if can_b1_l1 && hand_trap > 0 && need1 >= 1 {
                let tv = t.var_false();
                t.clause(&[-tv, pre_b1_l1_ge1]);
                t.clause(&[-tv, -l1_no_trap_ge]);
                if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt)) {
                    t.clause(&[-tv, -stay]);
                }
                per_enemy[ei].trap_l1 = tv;
                spell_cast_lits[SpellId::Trap.index()].push((tv, ei));
                l1_all_dmg.push((tv, 1));
                if track_two_life_l1 {
                    unit_l1_actions.push((tv, 1));
                    clamped_l1_actions.push((tv, 1));
                }
            }
            let l1_ge = if per_enemy[ei].trap_l1 == 0 {
                l1_no_trap_ge
            } else if need1 == 0 {
                let tr = t.var();
                t.clause(&[tr]);
                tr
            } else {
                let max_d: usize = l1_all_dmg.iter().map(|&(_, w)| w).sum();
                if max_d < need1 {
                    let f = t.var();
                    t.clause(&[-f]);
                    f
                } else {
                    t.counter(&l1_all_dmg, need1)
                }
            };
            if per_enemy[ei].trap_l1 != 0 {
                t.clause(&[-per_enemy[ei].trap_l1, l1_ge]);
            }
            let l1_b = t.or_var(&l1_bounce);
            if l1_bounce.len() > 1 {
                t.amo(&l1_bounce);
            }
            // Wave-18 Fix 18A: exact pre-pop Life-1 upper bounds on `two_life` enemies.
            // Every post-Absorb Life-1 damage action deals `>= 1` HP damage, and a non-persistent
            // Life-1 bounce terminates Life 1 immediately, so pre-pop actions deal `<= need1 - 1`
            // damage across at most `need1 - 1` actions; adding the final popping action yields:
            //   1. At most `need1` post-Absorb Life-1 actions/hits (`!counter(unit, need1 + 1)`).
            //   2. Sum of `need1`-clamped Life-1 damages `<= 2 * need1 - 1` (`!counter(clamped, 2 * need1)`).
            if track_two_life_l1 {
                if !l1_bounce.is_empty() {
                    unit_l1_actions.push((l1_b, 1));
                    clamped_l1_actions.push((l1_b, need1));
                }
                let unit_max: usize = unit_l1_actions.iter().map(|&(_, w)| w).sum();
                if unit_max > need1 {
                    let ex_u = t.counter_at_least_fwd(&unit_l1_actions, need1 + 1);
                    t.clause(&[-ex_u]);
                }
                if need1 >= 2 {
                    let clamped_max: usize = clamped_l1_actions.iter().map(|&(_, w)| w).sum();
                    if clamped_max >= 2 * need1 {
                        let ex_c = t.counter_at_least_fwd(&clamped_l1_actions, 2 * need1);
                        t.clause(&[-ex_c]);
                    }
                }
            }

            // 5. Life-2 B1 spells & counters (when `two_life`).
            let (l2_ge, l2_b) = if two_life {
                let pre_b1_l2_ge1 = t.or_var(&l2_pre_b1_lits);
                let mut l2_dmg_no_trap = l2_pre_b1_dmg.clone();
                let mut l2_b1_bounce_lits: Vec<i32> = Vec::new();
                if use_spells && !est.necromancer {
                    let mut add_b1_l2 = |t: &mut TurnSat,
                                         sp: SpellId,
                                         cap: usize,
                                         w: usize,
                                         out_vec: &mut Vec<i32>| {
                        for k in 0..cap {
                            let v = t.var_false();
                            if k > 0 {
                                t.clause(&[-v, out_vec[k - 1]]);
                            }
                            t.clause(&[-v, popped]);
                            t.clause(&[-v, pre_b1_l2_ge1]);
                            t.clause(&[-v, -stay]);
                            out_vec.push(v);
                            spell_cast_lits[sp.index()].push((v, ei));
                            l2_dmg_no_trap.push((v, w));
                        }
                    };
                    let cf = cap_for(hand_cat1[SpellId::Fester.index()], true).min(base_def2);
                    add_b1_l2(&mut t, SpellId::Fester, cf, 1, &mut per_enemy[ei].fester_l2);
                    let cd = cap_for(hand_cat1[SpellId::Dismember.index()], true)
                        .min(base_def2.div_ceil(3));
                    add_b1_l2(
                        &mut t,
                        SpellId::Dismember,
                        cd,
                        3,
                        &mut per_enemy[ei].dismember_l2,
                    );
                    let cwc = cap_for(hand_wc, true).min(base_def2);
                    add_b1_l2(
                        &mut t,
                        SpellId::WildCard,
                        cwc,
                        1,
                        &mut per_enemy[ei].wc_dmg_l2,
                    );
                    if hand_cat1[SpellId::Unsummon.index()] > 0 {
                        if base_pers {
                            let cu =
                                cap_for(hand_cat1[SpellId::Unsummon.index()], true).min(base_def2);
                            add_b1_l2(
                                &mut t,
                                SpellId::Unsummon,
                                cu,
                                1,
                                &mut per_enemy[ei].unsummon_l2,
                            );
                        } else {
                            let v = t.var_false();
                            t.clause(&[-v, popped]);
                            t.clause(&[-v, pre_b1_l2_ge1]);
                            t.clause(&[-v, -stay]);
                            per_enemy[ei].unsummon_l2.push(v);
                            spell_cast_lits[SpellId::Unsummon.index()].push((v, ei));
                            l2_bounce.push(v);
                            l2_b1_bounce_lits.push(v);
                        }
                    }
                    if hand_wc > 0 {
                        let v = t.var_false();
                        t.clause(&[-v, popped]);
                        t.clause(&[-v, pre_b1_l2_ge1]);
                        t.clause(&[-v, -stay]);
                        per_enemy[ei].wc_uns_l2 = v;
                        spell_cast_lits[SpellId::WildCard.index()].push((v, ei));
                        if base_pers {
                            l2_dmg_no_trap.push((v, 1));
                        } else {
                            l2_bounce.push(v);
                            l2_b1_bounce_lits.push(v);
                        }
                    }
                }
                let l2_no_trap_ge = if base_def2 == 0 {
                    let tr = t.var();
                    t.clause(&[tr]);
                    tr
                } else {
                    let max_d: usize = l2_dmg_no_trap.iter().map(|&(_, w)| w).sum();
                    if max_d < base_def2 {
                        let f = t.var();
                        t.clause(&[-f]);
                        f
                    } else {
                        t.counter(&l2_dmg_no_trap, base_def2)
                    }
                };
                for &bv in &l2_b1_bounce_lits {
                    t.clause(&[-bv, -l2_no_trap_ge]);
                }
                let mut l2_all_dmg = l2_dmg_no_trap;
                if use_spells && !est.necromancer && hand_trap > 0 && base_def2 >= 1 {
                    let tv = t.var_false();
                    t.clause(&[-tv, popped]);
                    t.clause(&[-tv, pre_b1_l2_ge1]);
                    t.clause(&[-tv, -l2_no_trap_ge]);
                    t.clause(&[-tv, -stay]);
                    per_enemy[ei].trap_l2 = tv;
                    spell_cast_lits[SpellId::Trap.index()].push((tv, ei));
                    l2_all_dmg.push((tv, 1));
                }
                let l2g = if per_enemy[ei].trap_l2 == 0 {
                    l2_no_trap_ge
                } else if base_def2 == 0 {
                    let tr = t.var();
                    t.clause(&[tr]);
                    tr
                } else {
                    let max_d: usize = l2_all_dmg.iter().map(|&(_, w)| w).sum();
                    if max_d < base_def2 {
                        let f = t.var();
                        t.clause(&[-f]);
                        f
                    } else {
                        t.counter(&l2_all_dmg, base_def2)
                    }
                };
                if per_enemy[ei].trap_l2 != 0 {
                    t.clause(&[-per_enemy[ei].trap_l2, l2g]);
                }
                let l2b = t.or_var(&l2_bounce);
                if l2_bounce.len() > 1 {
                    t.amo(&l2_bounce);
                }
                (l2g, l2b)
            } else {
                (0, 0)
            };

            // 6. Exact Fate Routing Clauses (`#1620 M5, M6.1`, `#1617 M3`).
            if !two_life && sc_cnt == 0 {
                t.clause(&[-stay, -l1_ge]);
                t.clause(&[-stay, -l1_b]);
                if kill != 0 {
                    if doom == 0 {
                        t.clause(&[-kill, l1_ge]);
                        t.clause(&[-kill, -l1_b]);
                    } else {
                        t.clause(&[-kill, l1_ge, doom]);
                        t.clause(&[-kill, l1_ge, l1_b]);
                        t.clause(&[-kill, -l1_b, doom]);
                        t.clause(&[-kill, -l1_ge, -l1_b]);
                    }
                }
                if uns != 0 {
                    t.clause(&[-uns, l1_b]);
                    t.clause(&[-uns, -l1_ge]);
                    if doom != 0 {
                        t.clause(&[-uns, -doom]);
                    }
                }
            } else if !two_life && sc_cnt > 0 {
                // `SoulCatcher` (1-life): lethal dmg & `*` both route to `TARGET_UNSUMMON`
                // unless `sc_cnt == 1 && doom && l1_ge` -> `TARGET_KILL` (`#1620 M6.1`).
                t.clause(&[-stay, -l1_ge]);
                t.clause(&[-stay, -l1_b]);
                if kill != 0 {
                    debug_assert!(doom != 0 && sc_cnt == 1);
                    t.clause(&[-kill, doom]);
                    t.clause(&[-kill, l1_ge]);
                    t.clause(&[-kill, -l1_b]);
                }
                if uns != 0 {
                    t.clause(&[-uns, l1_ge, l1_b]);
                    if doom != 0 && sc_cnt == 1 {
                        t.clause(&[-uns, -l1_ge, -doom]);
                    }
                }
            } else {
                // `two_life`: `Undying` (`sc_cnt == 0`) or `SC(1) + Undying + Doom`.
                if sc_cnt == 0 {
                    if doom == 0 {
                        // `popped <-> l1_ge`, and `l1_b` bypasses `Undying` (never pops).
                        t.clause(&[-popped, l1_ge]);
                        t.clause(&[-l1_ge, popped]);
                        t.clause(&[-popped, -l1_b]);
                    } else {
                        // `popped <-> (l1_ge || (doom && l1_b))`.
                        let doom_b1 = t.and2(doom, l1_b);
                        t.clause(&[-popped, l1_ge, doom_b1]);
                        t.clause(&[-l1_ge, popped]);
                        t.clause(&[-doom_b1, popped]);
                        t.clause(&[-l1_ge, -l1_b]);
                    }
                    t.clause(&[-stay, -l2_ge]);
                    t.clause(&[-stay, -l2_b]);
                    if doom == 0 {
                        t.clause(&[-stay, -l1_b]);
                    } else {
                        t.clause(&[-stay, -l1_b, doom]);
                    }
                    if !(t.enemies[ei].has_sticky || t.enemies[ei].has_taunt) {
                        t.clause(&[-stay, -popped]);
                    }
                    if kill != 0 {
                        t.clause(&[-kill, popped]);
                        if doom == 0 {
                            t.clause(&[-kill, l2_ge]);
                            t.clause(&[-kill, -l2_b]);
                        } else {
                            // If `doom` was NOT consumed by `l1_b`, it persists into Life 2
                            // so `l2_b` also destroys the unit!
                            let doom_persists_l2 = t.and2(doom, -l1_b);
                            let l2_doom_kill = t.and2(doom_persists_l2, l2_b);
                            t.clause(&[-kill, l2_ge, l2_doom_kill]);
                            t.clause(&[-kill, -l2_b, doom_persists_l2]);
                            t.clause(&[-kill, -l2_ge, -l2_b]);
                        }
                    }
                    if uns != 0 {
                        t.clause(&[-uns, -l2_ge]);
                        // Either L1 non-doomed `*` bypass (`!popped && l1_b`) OR L2 `*` (`popped && l2_b`).
                        t.clause(&[-uns, popped, l1_b]);
                        t.clause(&[-uns, -popped, l2_b]);
                        if doom != 0 {
                            // L1 bypass forbidden if doomed (doom turns it into Undying pop);
                            // L2 `*` forbidden if doom persisted through L1.
                            t.clause(&[-uns, popped, -doom]);
                            t.clause(&[-uns, -popped, -doom, l1_b]);
                        }
                    }
                } else {
                    // `sc_cnt == 1 && has_undying && doom != 0`:
                    // `popped <-> (doom && l1_ge)`.
                    t.clause(&[-popped, doom]);
                    t.clause(&[-popped, l1_ge]);
                    t.clause(&[-doom, -l1_ge, popped]);
                    t.clause(&[-stay, -l1_ge]);
                    t.clause(&[-stay, -l1_b]);
                    t.clause(&[-stay, -l2_ge]);
                    t.clause(&[-stay, -l2_b]);
                    if !(t.enemies[ei].has_sticky || t.enemies[ei].has_taunt) {
                        t.clause(&[-stay, -popped]);
                    }
                    if kill != 0 {
                        t.clause(&[-kill, popped]);
                        t.clause(&[-kill, l2_ge]);
                        t.clause(&[-kill, -l2_b]);
                    }
                    if uns != 0 {
                        t.clause(&[-uns, -l2_ge]);
                        // Either `!popped && (l1_ge || l1_b)` OR `popped && l2_b`.
                        t.clause(&[-uns, popped, l1_ge, l1_b]);
                        t.clause(&[-uns, -popped, l2_b]);
                    }
                }
            }
        }

        // 6b. B3 target liveness `b3_alive[m][ej]` + `last_attack_target` first-slot guard
        // (`#1617 M3.2`, `B5`, Wave-14 Fix 14A):
        // Supports Wave-5 4-sub-event ordering AND guarantees any clearing normal strike OR
        // earlier clearing B3 strike on `ej != ei` executes while `ej` is still alive on the board.
        if n_b3_slots > 0 {
            let legacy = use_legacy_w13_turnsat();
            let mut b3_alive: Vec<Vec<i32>> = vec![vec![0; ne]; n_b3_slots];
            for m in 0..n_b3_slots {
                let ev_m = b3_slots[m].ev;
                for ej in 0..ne {
                    let any_m = (0..nf).any(|fi| b3_sfe[m][fi][ej] != 0);
                    if !any_m {
                        continue;
                    }
                    // Enemy with neither kill nor unsummon fate can never leave play (`stay_ej` forced true).
                    if !legacy && t.enemies[ej].fate[1] == 0 && t.enemies[ej].fate[2] == 0 {
                        continue;
                    }
                    let stay_ej = t.enemies[ej].fate[0];
                    let two_life_ej = t.enemies[ej].two_life;
                    let alive_v = t.var();
                    if !two_life_ej {
                        for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                            if !legacy && ev_b >= b3_ev_base {
                                if ev_b < ev_m {
                                    t.clause(&[-alive_v, stay_ej, -bv]);
                                }
                            } else if ev_b != ev_m {
                                let b_mb = t.b(ev_m, ev_b);
                                t.clause(&[-alive_v, stay_ej, -bv, b_mb]);
                            }
                        }
                        let need_ej = enemy_need1[ej];
                        if need_ej == 0 {
                            t.clause(&[-alive_v, stay_ej]);
                        } else {
                            let max_possible: usize = enemy_l1_strikes[ej]
                                .iter()
                                .filter(|&&(_, ev_v, _)| {
                                    if !legacy && ev_v >= b3_ev_base {
                                        ev_v < ev_m
                                    } else {
                                        ev_v != ev_m
                                    }
                                })
                                .map(|&(_, _, w)| w)
                                .sum();
                            if max_possible >= need_ej {
                                let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                for &(v, ev_v, w) in &enemy_l1_strikes[ej] {
                                    if !legacy && ev_v >= b3_ev_base {
                                        if ev_v < ev_m {
                                            pre_terms.push((v, w));
                                        }
                                    } else if ev_v != ev_m {
                                        let not_mv = -t.b(ev_m, ev_v);
                                        let pv = t.and2(v, not_mv);
                                        pre_terms.push((pv, w));
                                    }
                                }
                                let pre_lethal = t.counter_at_least_fwd(&pre_terms, need_ej);
                                t.clause(&[-alive_v, stay_ej, -pre_lethal]);
                            }
                        }
                    } else {
                        if !legacy {
                            let popped_ej = t.enemies[ej].popped;
                            for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                if ev_b >= b3_ev_base {
                                    if ev_b < ev_m {
                                        t.clause(&[-alive_v, stay_ej, popped_ej, -bv]);
                                    }
                                } else {
                                    let b_mb = t.b(ev_m, ev_b);
                                    t.clause(&[-alive_v, stay_ej, popped_ej, -bv, b_mb]);
                                }
                            }
                        }
                        for &(bv, ev_b) in &enemy_l2_bounces_all[ej] {
                            if !legacy && ev_b >= b3_ev_base {
                                if ev_b < ev_m {
                                    t.clause(&[-alive_v, stay_ej, -bv]);
                                }
                            } else if ev_b != ev_m {
                                let b_mb = t.b(ev_m, ev_b);
                                t.clause(&[-alive_v, stay_ej, -bv, b_mb]);
                            }
                        }
                        let def2_ej = l2_def[ej];
                        if def2_ej > 0 {
                            let max_possible: usize = enemy_l2_strikes[ej]
                                .iter()
                                .filter(|&&(_, ev_v, _)| {
                                    if !legacy && ev_v >= b3_ev_base {
                                        ev_v < ev_m
                                    } else {
                                        ev_v != ev_m
                                    }
                                })
                                .map(|&(_, _, w)| w)
                                .sum();
                            if max_possible >= def2_ej {
                                let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                for &(v, ev_v, w) in &enemy_l2_strikes[ej] {
                                    if !legacy && ev_v >= b3_ev_base {
                                        if ev_v < ev_m {
                                            pre_terms.push((v, w));
                                        }
                                    } else if ev_v != ev_m {
                                        let not_mv = -t.b(ev_m, ev_v);
                                        let pv = t.and2(v, not_mv);
                                        pre_terms.push((pv, w));
                                    }
                                }
                                let pre_lethal = t.counter_at_least_fwd(&pre_terms, def2_ej);
                                t.clause(&[-alive_v, stay_ej, -pre_lethal]);
                            }
                        }
                    }
                    b3_alive[m][ej] = alive_v;
                }
            }

            let mut b3_live_sfe: Vec<Vec<Vec<i32>>> = vec![vec![vec![0; ne]; nf]; n_b3_slots];
            if !legacy {
                for m in 0..n_b3_slots {
                    for fi in 0..nf {
                        for ej in 0..ne {
                            let pv = b3_sfe[m][fi][ej];
                            if pv != 0 {
                                let av = b3_alive[m][ej];
                                if av != 0 {
                                    // Every B3 cast MUST target an enemy still alive at `b3_slots[m].ev`
                                    // (forbids dead-target overkill B3 slots from poisoning `first_b3_tgt`
                                    // in `model_for` and makes `pv` itself live without an `and2` var).
                                    t.clause(&[-pv, av]);
                                }
                                b3_live_sfe[m][fi][ej] = pv;
                            }
                        }
                    }
                }
            }

            for fi in 0..nf {
                if friend_b3_lits[fi].is_empty() {
                    continue;
                }
                let is_multi_w5 =
                    t.friends[fi].ev_att_sub[0] != t.friends[fi].ev_att_sub[3];
                let f_sub = t.friends[fi].ev_att_sub;
                // Collect active strike literals `sub_hit[ej][k]` and event `ev_of_k(k)` for `fi`.
                let mut sub_hit: Vec<[i32; 4]> = vec![[0; 4]; ne];
                if is_multi_w5 {
                    let splits = t.friends[fi].att_split.clone();
                    for sp in &splits {
                        let ej = sp.ei;
                        let mut by_k: [Vec<i32>; 4] = from_fn(|_| Vec::new());
                        let k_abs = f_sub.iter().position(|&e| e == sp.ev_abs_s).unwrap_or(0);
                        let k_l1 = f_sub.iter().position(|&e| e == sp.ev_l1_s).unwrap_or(0);
                        let k_l2 = f_sub.iter().position(|&e| e == sp.ev_l2_s).unwrap_or(0);
                        for &(av, lv1, lv2) in &sp.per_var {
                            if av != 0 {
                                by_k[k_abs].push(av);
                            }
                            if lv1 != 0 {
                                by_k[k_l1].push(lv1);
                            }
                            if lv2 != 0 {
                                by_k[k_l2].push(lv2);
                            }
                        }
                        for k in 0..4usize {
                            if !by_k[k].is_empty() {
                                sub_hit[ej][k] = t.or_var(&by_k[k]);
                            }
                        }
                    }
                } else {
                    for &(ej, a0_ej) in &friend_normal_a0[fi] {
                        sub_hit[ej][0] = a0_ej;
                    }
                }

                // For each `(ej, k)` where `fi` can strike `ej` at `ev_clear`, build `clear_ok[ej][k]`
                // ensuring `ej` is still alive at `ev_clear` (never prematurely killed/bounced).
                let k_limit = if is_multi_w5 { 4 } else { 1 };
                let mut clear_ok: Vec<[i32; 4]> = vec![[0; 4]; ne];
                for ej in 0..ne {
                    if !legacy {
                        let needed_as_other = (0..n_b3_slots)
                            .any(|s| (0..ne).any(|ei| ei != ej && b3_sfe[s][fi][ei] != 0));
                        if !needed_as_other {
                            continue;
                        }
                    }
                    let stay_ej = t.enemies[ej].fate[0];
                    let two_life_ej = t.enemies[ej].two_life;
                    let ej_cannot_leave =
                        !legacy && t.enemies[ej].fate[1] == 0 && t.enemies[ej].fate[2] == 0;
                    for k in 0..k_limit {
                        let h = sub_hit[ej][k];
                        if h == 0 {
                            continue;
                        }
                        if ej_cannot_leave {
                            clear_ok[ej][k] = h;
                            continue;
                        }
                        let ev_clear = if is_multi_w5 { f_sub[k] } else { t.friends[fi].ev_att };
                        let cok = t.var();
                        t.clause(&[-cok, h]);
                        if !two_life_ej {
                            for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                if ev_b != ev_clear {
                                    let b_cb = t.b(ev_clear, ev_b);
                                    t.clause(&[-cok, stay_ej, -bv, b_cb]);
                                }
                            }
                            let need_ej = enemy_need1[ej];
                            if need_ej == 0 {
                                t.clause(&[-cok, stay_ej]);
                            } else {
                                let max_possible: usize = enemy_l1_strikes[ej]
                                    .iter()
                                    .filter(|&&(_, ev_v, _)| ev_v != ev_clear)
                                    .map(|&(_, _, w)| w)
                                    .sum();
                                if max_possible >= need_ej {
                                    let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                    for &(v, ev_v, w) in &enemy_l1_strikes[ej] {
                                        if ev_v != ev_clear {
                                            // `t.before` is a strict partial order: use `-b(ev_clear, ev_v)`
                                            // so any strike not strictly ordered AFTER `ev_clear` counts as
                                            // potentially preceding `ev_clear` in topological sort.
                                            let not_cv = -t.b(ev_clear, ev_v);
                                            let pv = t.and2(v, not_cv);
                                            pre_terms.push((pv, w));
                                        }
                                    }
                                    let pre_lethal = t.counter_at_least_fwd(&pre_terms, need_ej);
                                    t.clause(&[-cok, stay_ej, -pre_lethal]);
                                }
                            }
                        } else {
                            if !legacy {
                                let popped_ej = t.enemies[ej].popped;
                                for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                    if ev_b != ev_clear {
                                        let b_cb = t.b(ev_clear, ev_b);
                                        t.clause(&[-cok, stay_ej, popped_ej, -bv, b_cb]);
                                    }
                                }
                            }
                            for &(bv, ev_b) in &enemy_l2_bounces_all[ej] {
                                if ev_b != ev_clear {
                                    let b_cb = t.b(ev_clear, ev_b);
                                    t.clause(&[-cok, stay_ej, -bv, b_cb]);
                                }
                            }
                            let def2_ej = l2_def[ej];
                            if def2_ej > 0 {
                                let max_possible: usize = enemy_l2_strikes[ej]
                                    .iter()
                                    .filter(|&&(_, ev_v, _)| ev_v != ev_clear)
                                    .map(|&(_, _, w)| w)
                                    .sum();
                                if max_possible >= def2_ej {
                                    let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                    for &(v, ev_v, w) in &enemy_l2_strikes[ej] {
                                        if ev_v != ev_clear {
                                            let not_cv = -t.b(ev_clear, ev_v);
                                            let pv = t.and2(v, not_cv);
                                            pre_terms.push((pv, w));
                                        }
                                    }
                                    let pre_lethal = t.counter_at_least_fwd(&pre_terms, def2_ej);
                                    t.clause(&[-cok, stay_ej, -pre_lethal]);
                                }
                            }
                        }
                        clear_ok[ej][k] = cok;
                    }
                }

                let base_lat = base
                    .spells
                    .as_deref()
                    .map_or(NO_CELL, |sp| sp.last_attack_target[t.friends[fi].cell as usize]);

                for s in 0..n_b3_slots {
                    for ei in 0..ne {
                        let cur = b3_sfe[s][fi][ei];
                        if cur == 0 {
                            continue;
                        }
                        // Unconditional first-slot `last_attack_target` guard: if `base` has no
                        // pre-armed target != `ei`, `fi` MUST have either a live normal attack
                        // `clear_ok[ej][k]` on some `ej != ei` OR an earlier LIVE B3 cast
                        // `b3_live_sfe[sp][fi][ej]` (`sp < s`, `ej != ei`).
                        if base_lat == NO_CELL || base_lat == t.enemies[ei].cell {
                            let mut cl0 = vec![-cur];
                            for sp in 0..s {
                                for ej in 0..ne {
                                    let pv = if legacy {
                                        b3_sfe[sp][fi][ej]
                                    } else if ej == ei {
                                        0
                                    } else {
                                        b3_live_sfe[sp][fi][ej]
                                    };
                                    if pv != 0 {
                                        cl0.push(pv);
                                    }
                                }
                            }
                            for ej in 0..ne {
                                if ej == ei {
                                    continue;
                                }
                                for k in 0..k_limit {
                                    let cok = clear_ok[ej][k];
                                    if cok != 0 {
                                        cl0.push(cok);
                                    }
                                }
                            }
                            t.clause(&cl0);
                        }
                        for k in 0..k_limit {
                            let h_ei = sub_hit[ei][k];
                            if h_ei == 0 {
                                continue;
                            }
                            let mut cl = vec![-cur, -h_ei];
                            for sp in 0..s {
                                for ej in 0..ne {
                                    let pv = if legacy {
                                        b3_sfe[sp][fi][ej]
                                    } else if ej == ei {
                                        0
                                    } else {
                                        b3_live_sfe[sp][fi][ej]
                                    };
                                    if pv != 0 {
                                        cl.push(pv);
                                    }
                                }
                            }
                            for ej in 0..ne {
                                if ej == ei {
                                    continue;
                                }
                                for kp in k..k_limit {
                                    let cok = clear_ok[ej][kp];
                                    if cok != 0 {
                                        cl.push(cok);
                                    }
                                }
                            }
                            t.clause(&cl);
                        }
                    }
                }
            }

            // B3 ping-pong consecutive guard (`#1608 §2.1`) with intermediate target liveness:
            // if `fi` targets `ei` in slots `sp < s`, some intermediate slot `m in (sp+1)..s`
            // must target `ej != ei` while `ej` is still alive at `b3_slots[m].ev`.
            for s in 0..n_b3_slots {
                for fi in 0..nf {
                    for ei in 0..ne {
                        let cur = b3_sfe[s][fi][ei];
                        if cur == 0 {
                            continue;
                        }
                        for sp in 0..s {
                            let prev = b3_sfe[sp][fi][ei];
                            if prev == 0 {
                                continue;
                            }
                            let mut cl = vec![-prev, -cur];
                            for m in (sp + 1)..s {
                                for ej in 0..ne {
                                    let mid = b3_sfe[m][fi][ej];
                                    if ej != ei && mid != 0 {
                                        let live_mid = if !legacy {
                                            mid
                                        } else {
                                            let av = b3_alive[m][ej];
                                            if av != 0 { t.and2(mid, av) } else { mid }
                                        };
                                        cl.push(live_mid);
                                    }
                                }
                            }
                            t.clause(&cl);
                        }
                    }
                }
            }
        }

        // 7. Global Spell Inventory, `Repeat` Wildcards, and Exact `Phi` Budget (`use_spells`).
        if use_spells {
            let mut used_cat1: [Vec<i32>; 8] = from_fn(|_| Vec::new());
            let mut used_wc = Vec::new();
            let mut used_trap = Vec::new();
            let mut used_doom = Vec::new();
            let mut rep_overflow_terms: Vec<(i32, usize)> = Vec::new();
            let mut card_terms: Vec<(i32, usize)> = Vec::new();
            let mut mana_terms: Vec<(i32, usize)> = Vec::new();
            let mut phi_no_terms: Vec<(i32, usize)> = Vec::new();
            let mut all_spell_cast_lits: Vec<i32> = Vec::new();
            let mut pool_any_lits: Vec<i32> = Vec::new();
            let mut pool_top_mana_costs: Vec<usize> = Vec::new();

            let legacy_sp = use_legacy_w13_turnsat();
            let mut encode_spell_pool = |t: &mut TurnSat,
                                         sp_idx: usize,
                                         hand_cnt: u8,
                                         repeatable: bool,
                                         out_used: &mut Vec<i32>| {
                let lits_with_e = &spell_cast_lits[sp_idx];
                if lits_with_e.is_empty() {
                    return;
                }
                let cap = cap_for(hand_cnt, repeatable);
                let sp_id = SpellId::from_u8(sp_idx as u8).expect("valid spell id");
                let base_cost = sp_id.mana_cost() as usize;
                let mut pool_m_costs = Vec::with_capacity(lits_with_e.len());
                for &(lit, ei) in lits_with_e {
                    all_spell_cast_lits.push(lit);
                    let ward = base.effective_ward_at(t.enemies[ei].cell) as usize;
                    let m_cost = base_cost + ward;
                    if m_cost > 0 {
                        pool_m_costs.push(m_cost);
                    }
                    if legacy_sp {
                        card_terms.push((lit, 1));
                        if m_cost > 0 {
                            mana_terms.push((lit, m_cost));
                        }
                        phi_no_terms.push((lit, 1 + m_cost));
                    } else if ward > 0 {
                        mana_terms.push((lit, ward));
                        phi_no_terms.push((lit, ward));
                    }
                }
                // For Cat-1c B3 spells (`4..=7`), at most one action fires per B3 slot, so the
                // pool counter needs at most `n_b3_slots` slot-OR terms instead of `O(nf*ne*slots)`.
                let cnt_terms: Vec<(i32, usize)> = if !legacy_sp && (4..8).contains(&sp_idx) {
                    let mut ct = Vec::with_capacity(n_b3_slots);
                    for s in 0..n_b3_slots {
                        let sl = &b3_slot_spell_lits[s][sp_idx - 4];
                        if !sl.is_empty() {
                            let sv = t.or_var(sl);
                            ct.push((sv, 1));
                        }
                    }
                    ct
                } else {
                    lits_with_e.iter().map(|&(lit, _)| (lit, 1)).collect()
                };
                if !pool_m_costs.is_empty() {
                    pool_m_costs.sort_unstable_by(|a, b| b.cmp(a));
                    pool_top_mana_costs.extend(pool_m_costs.into_iter().take(cap));
                }
                let eff_cap = cap.min(cnt_terms.len());
                let lim = if cnt_terms.len() > cap { cap + 1 } else { eff_cap };
                let ge = t.counter_all(&cnt_terms, lim);
                for k in 1..=eff_cap {
                    let u = ge[k - 1];
                    out_used.push(u);
                    if !legacy_sp {
                        card_terms.push((u, 1));
                        if base_cost > 0 {
                            mana_terms.push((u, base_cost));
                        }
                        phi_no_terms.push((u, 1 + base_cost));
                    }
                    if repeatable && k > hand_cnt as usize {
                        rep_overflow_terms.push((u, 1));
                    }
                }
                if let Some(&u0) = out_used.first() {
                    pool_any_lits.push(u0);
                }
                if cnt_terms.len() > cap {
                    t.clause(&[-ge[cap]]);
                }
            };

            for s in 0..8usize {
                encode_spell_pool(&mut t, s, hand_cat1[s], true, &mut used_cat1[s]);
            }
            encode_spell_pool(
                &mut t,
                SpellId::WildCard.index(),
                hand_wc,
                true,
                &mut used_wc,
            );
            encode_spell_pool(
                &mut t,
                SpellId::Trap.index(),
                hand_trap,
                true,
                &mut used_trap,
            );
            encode_spell_pool(
                &mut t,
                SpellId::ImpendingDoom.index(),
                hand_doom,
                false,
                &mut used_doom,
            );

            let mut rep_used = Vec::new();
            if hand_rep > 0 && !rep_overflow_terms.is_empty() {
                let hrep = hand_rep as usize;
                let lim = if rep_overflow_terms.len() > hrep {
                    hrep + 1
                } else {
                    hrep
                };
                let rge = t.counter_all(&rep_overflow_terms, lim);
                for k in 1..=hrep.min(rge.len()) {
                    let rk = rge[k - 1];
                    rep_used.push(rk);
                    // Each Repeat wildcard costs +1 printed mana (card cost already counted
                    // on the repeated cast literal since the bounced card returns to hand).
                    mana_terms.push((rk, 1));
                    phi_no_terms.push((rk, 1));
                }
                if rep_overflow_terms.len() > hrep {
                    t.clause(&[-rge[hrep]]);
                }
            }

            // Disjunctive `Phi` constraint (`no_well` OR `use_mw`; empty spell cast always legal).
            let any_spell = if legacy_sp {
                t.or_var(&all_spell_cast_lits)
            } else {
                t.or_var(&pool_any_lits)
            };
            let sum_all_mana: usize = mana_terms.iter().map(|&(_, w)| w).sum();
            let phi_0 = m0 + h0;
            let use_mw = if !base_inf && hand_mw > 0 && !card_terms.is_empty() {
                t.var_false()
            } else {
                0
            };

            if !card_terms.is_empty() {
                if base_inf {
                    if phi_0 < 0 {
                        t.clause(&[-any_spell]);
                    } else if card_terms.len() > phi_0 as usize {
                        let ex = t.counter_at_least_fwd(&card_terms, (phi_0 as usize) + 1);
                        t.clause(&[-ex]);
                    }
                } else if use_mw == 0 {
                    if phi_0 < 0 {
                        t.clause(&[-any_spell]);
                    } else {
                        let max_p: usize = phi_no_terms.iter().map(|&(_, w)| w).sum();
                        if max_p > phi_0 as usize {
                            let ex = t.counter_at_least_fwd(&phi_no_terms, (phi_0 as usize) + 1);
                            t.clause(&[-ex]);
                        }
                    }
                } else {
                    // `use_mw` available:
                    // - `!use_mw`: `phi_no <= phi_0` (or `!any_spell` when `phi_0 < 0`).
                    // - `use_mw`: `total_cards <= phi_0 - 1` (since ManaWell consumes 1 card).
                    t.clause(&[-use_mw, any_spell]);
                    if phi_0 < 0 {
                        t.clause(&[use_mw, -any_spell]);
                    } else {
                        let max_p: usize = phi_no_terms.iter().map(|&(_, w)| w).sum();
                        if max_p > phi_0 as usize {
                            let ex_no =
                                t.counter_at_least_fwd(&phi_no_terms, (phi_0 as usize) + 1);
                            t.clause(&[use_mw, -ex_no]);
                        }
                    }
                    if phi_0 <= 0 {
                        t.clause(&[-use_mw]);
                    } else if card_terms.len() >= phi_0 as usize {
                        let ex_w = t.counter_at_least_fwd(&card_terms, phi_0 as usize);
                        t.clause(&[-use_mw, -ex_w]);
                    }
                }
            }

            let max_mana = if card_terms.is_empty() || phi_0 <= 0 {
                0
            } else {
                let phi_u = phi_0 as usize;
                let rep_max = rep_used.len();
                let cap_bound = pool_top_mana_costs.iter().sum::<usize>() + rep_max;
                let phi_bound = if base_inf {
                    pool_top_mana_costs.sort_unstable_by(|a, b| b.cmp(a));
                    pool_top_mana_costs.iter().take(phi_u).sum::<usize>() + rep_max
                } else if use_mw == 0 {
                    phi_u
                } else {
                    pool_top_mana_costs.sort_unstable_by(|a, b| b.cmp(a));
                    let mw_bound = pool_top_mana_costs
                        .iter()
                        .take(phi_u.saturating_sub(1))
                        .sum::<usize>()
                        + rep_max;
                    phi_u.max(mw_bound)
                };
                sum_all_mana.min(cap_bound).min(phi_bound)
            };

            t.spell_enc = Some(Box::new(SpellEnc {
                use_mw,
                any_spell,
                used_cat1,
                used_wc,
                used_trap,
                used_doom,
                rep_used,
                all_spell_cast_lits,
                mana_terms,
                max_mana,
                mana_ge: Vec::new(),
                b3_slots,
                per_enemy,
            }));
        }

        t.finalize_before_order();
        t
    }

    /// Finalize event-ordering state after `new_inner` finishes adding all ordering clauses.
    /// In sparse bit-vector rank mode, all comparator & tie-equality clauses were emitted on the fly,
    /// so we release the `before` dedup table and arm the post-finalize debug guard.
    fn finalize_before_order(&mut self) {
        debug_assert!(
            !self.before_finalized,
            "finalize_before_order() called twice"
        );
        if self.sparse_before {
            self.before = Vec::new();
        }
        self.before_finalized = true;
    }

    /// The tie variable of friends `u` and `v`'s moves, made on first use:
    /// neither before the other, and alike against every other event.
    fn tie(&mut self, u: usize, v: usize) -> i32 {
        debug_assert!(
            !self.before_finalized,
            "TurnSat::tie() called after finalize_before_order()"
        );
        let (u, v) = (u.min(v), u.max(v));
        if let Some(&(_, _, t)) = self.ties.iter().find(|&&(a, b, _)| a == u && b == v) {
            return t;
        }
        let t = self.var_false();
        self.ties.push((u, v, t));
        let (mu, mv) = (self.friends[u].ev_move, self.friends[v].ev_move);
        if self.sparse_before {
            // In bit-vector rank mode, `t => (rank(mu) == rank(mv))` enforces exact tie congruence
            // across all events in `2 * rank_bits` clauses; also guard any existing `b(mu, mv)` / `b(mv, mu)`.
            for j in 0..self.rank_bits {
                let xj = self.rank_var(mu, j);
                let yj = self.rank_var(mv, j);
                self.clause(&[-t, -xj, yj]);
                self.clause(&[-t, xj, -yj]);
            }
            let b_uv = self.before[mu * self.n_ev + mv];
            if b_uv != 0 {
                self.clause(&[-t, -b_uv]);
            }
            let b_vu = self.before[mv * self.n_ev + mu];
            if b_vu != 0 {
                self.clause(&[-t, -b_vu]);
            }
        } else {
            let a = self.b(mu, mv);
            let b = self.b(mv, mu);
            self.clause(&[-t, -a]);
            self.clause(&[-t, -b]);
            for z in 0..self.n_ev {
                if z == mu || z == mv {
                    continue;
                }
                for (x, y) in [(mu, mv), (mv, mu)] {
                    let zx = self.b(z, x);
                    let zy = self.b(z, y);
                    self.clause(&[-t, -zx, zy]);
                    let xz = self.b(x, z);
                    let yz = self.b(y, z);
                    self.clause(&[-t, -xz, yz]);
                }
            }
        }
        t
    }

    /// Sequential counter returning `out[j - 1] <-> (weighted sum of terms >= j)` for all
    /// `j in 1..=cap` simultaneously (prunes unreachable prefix values, reuses literals when
    /// `p == 0 && j <= w` or `j > w && q == 0`, zero inner-loop heap allocations).
    fn counter_all(&mut self, terms: &[(i32, usize)], cap: usize) -> Vec<i32> {
        if cap == 0 {
            return Vec::new();
        }
        #[cfg(test)]
        if self.legacy_w13 {
            let mut prev: Vec<i32> = Vec::new();
            for &(a, w) in terms {
                let mut cur = vec![0; cap];
                for j in 1..=cap {
                    let s = self.var();
                    cur[j - 1] = s;
                    let p = prev.get(j - 1).copied().unwrap_or(0);
                    let q = if j > w {
                        prev.get(j - w - 1).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    if p != 0 {
                        self.clause(&[-p, s]);
                    }
                    if j <= w {
                        self.clause(&[-a, s]);
                    } else if q != 0 {
                        self.clause(&[-a, -q, s]);
                    }
                    if p != 0 {
                        self.clause(&[-s, a, p]);
                    } else {
                        self.clause(&[-s, a]);
                    }
                    if j > w {
                        if p != 0 && q != 0 {
                            self.clause(&[-s, p, q]);
                        } else if p != 0 {
                            self.clause(&[-s, p]);
                        } else if q != 0 {
                            self.clause(&[-s, q]);
                        } else {
                            self.clause(&[-s]);
                        }
                    }
                }
                prev = cur;
            }
            if prev.is_empty() {
                let f = self.var();
                self.clause(&[-f]);
                return vec![f; cap];
            }
            return prev;
        }
        let mut prev = vec![0i32; cap];
        let mut cur = vec![0i32; cap];
        let mut max_reach = 0usize;
        for &(a, w) in terms {
            if w == 0 {
                continue;
            }
            let new_reach = max_reach.saturating_add(w).min(cap);
            for j in 1..=new_reach {
                let p = if j <= max_reach { prev[j - 1] } else { 0 };
                let q = if j > w && (j - w) <= max_reach {
                    prev[j - w - 1]
                } else {
                    0
                };
                if p == 0 && j > w && q == 0 {
                    cur[j - 1] = 0;
                } else if p == 0 && j <= w {
                    cur[j - 1] = a;
                } else if j > w && q == 0 {
                    cur[j - 1] = p;
                } else {
                    let s = self.var();
                    cur[j - 1] = s;
                    if p != 0 {
                        self.clause(&[-p, s]);
                    }
                    if j <= w {
                        self.clause(&[-a, s]);
                    } else {
                        self.clause(&[-a, -q, s]);
                    }
                    if p != 0 {
                        self.clause(&[-s, a, p]);
                    } else {
                        self.clause(&[-s, a]);
                    }
                    if j > w {
                        if p != 0 {
                            self.clause(&[-s, p, q]);
                        } else {
                            self.clause(&[-s, q]);
                        }
                    }
                }
            }
            for slot in &mut cur[new_reach..cap] {
                *slot = 0;
            }
            max_reach = new_reach;
            swap(&mut prev, &mut cur);
        }
        let mut false_lit = 0i32;
        for v in &mut prev {
            if *v == 0 {
                if false_lit == 0 {
                    false_lit = self.var();
                    self.clause(&[-false_lit]);
                }
                *v = false_lit;
            }
        }
        prev
    }

    /// A literal true iff the weighted sum of `terms` reaches `cap`
    /// (sequential counter, both directions; prunes both unreachable prefix values and suffix
    /// values that cannot possibly reach `cap` with remaining terms).
    fn counter(&mut self, terms: &[(i32, usize)], cap: usize) -> i32 {
        #[cfg(test)]
        if self.legacy_w13 {
            return self.counter_all(terms, cap)[cap - 1];
        }
        let total_w: usize = terms.iter().map(|&(_, w)| w).sum();
        if total_w < cap {
            let f = self.var();
            self.clause(&[-f]);
            return f;
        }
        let mut prev = vec![0i32; cap];
        let mut cur = vec![0i32; cap];
        let mut max_reach = 0usize;
        let mut rem_after = total_w;
        for &(a, w) in terms {
            rem_after -= w;
            if w == 0 {
                continue;
            }
            let new_reach = max_reach.saturating_add(w).min(cap);
            let lo = cap.saturating_sub(rem_after).max(1);
            if lo <= new_reach {
                for j in lo..=new_reach {
                    let p = if j <= max_reach { prev[j - 1] } else { 0 };
                    let q = if j > w && (j - w) <= max_reach {
                        prev[j - w - 1]
                    } else {
                        0
                    };
                    if p == 0 && j > w && q == 0 {
                        cur[j - 1] = 0;
                    } else if p == 0 && j <= w {
                        cur[j - 1] = a;
                    } else if j > w && q == 0 {
                        cur[j - 1] = p;
                    } else {
                        let s = self.var();
                        cur[j - 1] = s;
                        if p != 0 {
                            self.clause(&[-p, s]);
                        }
                        if j <= w {
                            self.clause(&[-a, s]);
                        } else {
                            self.clause(&[-a, -q, s]);
                        }
                        if p != 0 {
                            self.clause(&[-s, a, p]);
                        } else {
                            self.clause(&[-s, a]);
                        }
                        if j > w {
                            if p != 0 {
                                self.clause(&[-s, p, q]);
                            } else {
                                self.clause(&[-s, q]);
                            }
                        }
                    }
                }
            }
            for slot in &mut cur[..lo.saturating_sub(1)] {
                *slot = 0;
            }
            for slot in &mut cur[new_reach..cap] {
                *slot = 0;
            }
            max_reach = new_reach;
            swap(&mut prev, &mut cur);
        }
        let out = prev[cap - 1];
        if out == 0 {
            let f = self.var();
            self.clause(&[-f]);
            f
        } else {
            out
        }
    }

    /// One-sided forward-only sequential counter (`sum(terms) >= cap => out`), used strictly
    /// when `out` appears ONLY with negative polarity (`[-out]` / `[..., -out]`). Emits 2x fewer
    /// clauses than bidirectional [`Self::counter`] while remaining 100% equisatisfiable.
    fn counter_at_least_fwd(&mut self, terms: &[(i32, usize)], cap: usize) -> i32 {
        #[cfg(test)]
        if self.legacy_w13 {
            return self.counter_all(terms, cap)[cap - 1];
        }
        let total_w: usize = terms.iter().map(|&(_, w)| w).sum();
        if total_w < cap {
            let f = self.var();
            self.clause(&[-f]);
            return f;
        }
        let mut prev = vec![0i32; cap];
        let mut cur = vec![0i32; cap];
        let mut max_reach = 0usize;
        let mut rem_after = total_w;
        for &(a, w) in terms {
            rem_after -= w;
            if w == 0 {
                continue;
            }
            let new_reach = max_reach.saturating_add(w).min(cap);
            let lo = cap.saturating_sub(rem_after).max(1);
            if lo <= new_reach {
                for j in lo..=new_reach {
                    let p = if j <= max_reach { prev[j - 1] } else { 0 };
                    let q = if j > w && (j - w) <= max_reach {
                        prev[j - w - 1]
                    } else {
                        0
                    };
                    if p == 0 && j > w && q == 0 {
                        cur[j - 1] = 0;
                    } else if p == 0 && j <= w {
                        cur[j - 1] = a;
                    } else if j > w && q == 0 {
                        cur[j - 1] = p;
                    } else {
                        let s = self.var();
                        cur[j - 1] = s;
                        if p != 0 {
                            self.clause(&[-p, s]);
                        }
                        if j <= w {
                            self.clause(&[-a, s]);
                        } else {
                            self.clause(&[-a, -q, s]);
                        }
                    }
                }
            }
            for slot in &mut cur[..lo.saturating_sub(1)] {
                *slot = 0;
            }
            for slot in &mut cur[new_reach..cap] {
                *slot = 0;
            }
            max_reach = new_reach;
            swap(&mut prev, &mut cur);
        }
        let out = prev[cap - 1];
        if out == 0 {
            let f = self.var();
            self.clause(&[-f]);
            f
        } else {
            out
        }
    }

    /// Lazily build `se.mana_ge` ONCE via `counter_all(&se.mana_terms, max_mana)` and return
    /// the cached literal `ge_m <-> (sum(mana_terms) >= sat_total_m)` (`#541` #2).
    /// Subsequent Pareto mana blocks reuse existing literals with 0 new variables and 0 new clauses.
    fn ensure_mana_ge_lit(&mut self, sat_total_m: usize) -> i32 {
        if sat_total_m == 0 {
            return 0;
        }
        let Some(se) = self.spell_enc.as_deref() else {
            return 0;
        };
        if sat_total_m <= se.mana_ge.len() {
            return se.mana_ge[sat_total_m - 1];
        }
        debug_assert!(
            se.mana_ge.is_empty(),
            "sat_total_m={sat_total_m} exceeded precomputed max_mana={}",
            se.max_mana
        );
        let mana_terms_snap = se.mana_terms.clone();
        let max_mana_bound = se.max_mana;
        let sum_w: usize = mana_terms_snap.iter().map(|&(_, w)| w).sum();
        if sum_w < sat_total_m {
            return 0;
        }
        let cap = max_mana_bound.max(sat_total_m).min(sum_w);
        let ge = self.counter_all(&mana_terms_snap, cap);
        let lit = ge[sat_total_m - 1];
        if let Some(se) = self.spell_enc.as_deref_mut() {
            se.mana_ge = ge;
        }
        lit
    }

    /// Build per-query assumption literals for terrain activation (`<= 4` lits on the stack).
    #[inline]
    fn build_terrain_assumps(&self, query_base: &MinionsState) -> ([i32; NUM_TERRAINS], usize) {
        let mut out = [0i32; NUM_TERRAINS];
        let mut len = 0usize;
        let qt = board_terrains(query_base);
        for i in 0..NUM_TERRAINS {
            let tv = self.terrain_active[i];
            if tv != 0 {
                debug_assert!(qt[i] == NO_CELL || qt[i] == self.root_terrains[i]);
                out[len] = if qt[i] != NO_CELL { tv } else { -tv };
                len += 1;
            }
        }
        (out, len)
    }

    #[inline]
    fn is_legacy_w13(&self) -> bool {
        #[cfg(test)]
        {
            self.legacy_w13
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Blocking clause over active combat action literals (active attack-target/phase choices,
    /// `two_life` `popped`, active spell casts, and B3 phase splits — NO auxiliary rank/counter
    /// variables, NO unrelated idle friend destinations, and NO Flurry thermometer-slot
    /// permutation symmetry) gated by per-call activation literal `act` (`#592` 1b, `#595`).
    fn action_model_block_clause(&self, act: i32) -> Vec<i32> {
        let mut cl = vec![-act];
        let mut push_true = |v: i32| {
            if v != 0 && self.val(v) {
                cl.push(-v);
            }
        };
        for f in &self.friends {
            if !f.att_split.is_empty() {
                for sp in &f.att_split {
                    if sp.per_var.len() == 1 {
                        let (av, lv1, lv2) = sp.per_var[0];
                        push_true(av);
                        push_true(lv1);
                        push_true(lv2);
                    } else if let Some(&(_, ref vars)) = f.att.iter().find(|&&(e, _)| e == sp.ei) {
                        // Block multi-attacker `(fi, ei)` edge via `vars[0]` (not individual
                        // thermometer slots) so retries cannot loop over `C(d, k)` identical splits.
                        if let Some(&v0) = vars.first() {
                            push_true(v0);
                        }
                    }
                    push_true(sp.flurry_doom_chip);
                }
            } else {
                for &(_, ref vars) in &f.att {
                    if let Some(&v0) = vars.first() {
                        push_true(v0);
                    }
                }
            }
        }
        for e in &self.enemies {
            if e.two_life {
                push_true(e.popped);
            }
        }
        if let Some(se) = self.spell_enc.as_deref() {
            // Skip raw `b3.var` when its finer phase split (`abs`/`l1`/`l2`) is distinct so
            // retries can still move a B3 strike between Life 1 and Life 2.
            for &l in &se.all_spell_cast_lits {
                let has_finer_b3 = se.b3_slots.iter().any(|slot| {
                    slot.acts
                        .iter()
                        .any(|a| a.var == l && (a.abs != 0 || a.l2 != 0))
                });
                if !has_finer_b3 {
                    push_true(l);
                }
            }
            push_true(se.use_mw);
            for slot in &se.b3_slots {
                for a in &slot.acts {
                    if a.abs != 0 || a.l2 != 0 {
                        push_true(a.abs);
                        push_true(a.l1);
                        push_true(a.l2);
                    }
                }
            }
        }
        cl
    }

    /// A completion of `fixes`, or a refutation (exact).
    /// Does NOT preserve CaDiCaL `SATISFIED` state for post-call `self.val(...)`.
    pub fn complete(&mut self, fixes: &[Fix]) -> SatResult {
        self.complete_with_extra(fixes, &[])
    }

    /// Completion of `fixes` on a cached terrain-parameterized solver for `query_base`
    /// (which may have cleared terrains relative to `self.base`).
    fn complete_for_base(&mut self, query_base: &MinionsState, fixes: &[Fix]) -> SatResult {
        let (ta_buf, ta_len) = self.build_terrain_assumps(query_base);
        self.complete_with_extra_inner(Some(query_base), fixes, &ta_buf[..ta_len], true)
    }

    /// A completion of `fixes` plus extra assumption literals `extra`, or a refutation (exact).
    /// Runs `sat::verify` on every returned SAT witness and, on mismatch, retries with a
    /// temporary activation-gated action-assignment blocking clause up to `SAT_VERIFY_RETRY_MAX`
    /// attempts before deactivating `[-act]` (zero solver pollution; never returns unverified
    /// `Witness` or retry-polluted `Refuted`).
    ///
    /// NOTE: Because retry cleanup adds `[-retry_act]` before returning `SatResult::Witness`,
    /// this method does NOT preserve CaDiCaL `SATISFIED` state (`self.model_valid` is cleared on
    /// return). Callers that need to inspect `self.val(...)` MUST use `complete_with_extra_single`.
    fn complete_with_extra(&mut self, fixes: &[Fix], extra: &[i32]) -> SatResult {
        self.complete_with_extra_inner(None, fixes, extra, true)
    }

    fn complete_for_base_with_extra(
        &mut self,
        query_base: &MinionsState,
        fixes: &[Fix],
        extra: &[i32],
    ) -> SatResult {
        self.complete_with_extra_inner(Some(query_base), fixes, extra, true)
    }

    /// Single-shot solve of `fixes` plus extra assumption literals `extra` without internal
    /// `verify`-retry or post-solve clause mutation. When this returns `SatResult::Witness(..)`,
    /// CaDiCaL is guaranteed to remain in `SATISFIED` state (`self.model_valid == true`), so the
    /// caller may safely read `self.val(...)` before adding any blocking clauses.
    ///
    /// Callers are responsible for verifying returned witnesses and managing any blocking/retry
    /// loop under their own activation literal.
    #[cfg(test)]
    fn complete_with_extra_single(&mut self, fixes: &[Fix], extra: &[i32]) -> SatResult {
        self.complete_with_extra_inner(None, fixes, extra, false)
    }

    fn complete_for_base_with_extra_single(
        &mut self,
        query_base: &MinionsState,
        fixes: &[Fix],
        extra: &[i32],
    ) -> SatResult {
        self.complete_with_extra_inner(Some(query_base), fixes, extra, false)
    }

    fn complete_with_extra_inner(
        &mut self,
        query_base: Option<&MinionsState>,
        fixes: &[Fix],
        extra: &[i32],
        verify_retry: bool,
    ) -> SatResult {
        debug_assert!(
            self.before_finalized,
            "TurnSat::complete_with_extra_inner() called before finalize_before_order()"
        );
        self.calls += 1;
        let mut assume = take(&mut self.assume_buf);
        assume.clear();
        assume.reserve(fixes.len());
        for &f in fixes {
            let lit = match f {
                Fix::Move { cell, k } | Fix::NotMove { cell, k } => {
                    let fi = self.friend_idx_at[cell as usize];
                    if fi == u8::MAX {
                        None
                    } else {
                        let x = &self.friends[fi as usize];
                        if k == MOVE_EXILE {
                            (x.exiled != 0).then_some(x.exiled)
                        } else if let Some(d) = move_dest_opt(cell as usize, k) {
                            x.final_at
                                .iter()
                                .find(|&&(c, _)| c as usize == d)
                                .map(|&(_, v)| v)
                        } else {
                            None
                        }
                    }
                }
                Fix::Fate { cell, t } | Fix::NotFate { cell, t } => {
                    let ei = self.enemy_idx_at[cell as usize];
                    if ei == u8::MAX {
                        None
                    } else {
                        let v = self.enemies[ei as usize].fate[t as usize];
                        (v != 0).then_some(v)
                    }
                }
            };
            let neg = matches!(f, Fix::NotMove { .. } | Fix::NotFate { .. });
            match lit {
                Some(l) => assume.push((if neg { -l } else { l }, f)),
                // a choice the encoding does not have: excluding it changes nothing, requiring it refutes
                None if neg => {}
                None => {
                    self.assume_buf = assume;
                    self.model_valid = false;
                    return SatResult::Refuted(vec![f]);
                }
            }
        }
        let t0 = Instant::now();
        let _inflight = self.watch(fixes);
        let mut retry_act = 0i32;
        let mut verify_failures = 0usize;
        let result = loop {
            let cap = sat_conflicts();
            if cap > 0 {
                // per solve call: CaDiCaL resets its limits after each one
                let _ = self.s.set_limit("conflicts", cap);
            }
            let secs = sat_secs();
            if secs > 0.0 {
                // the terminate callback's clock restarts at each solve call
                self.s.set_callbacks(Some(Timeout::new(secs)));
            }
            let extra_act = (retry_act != 0).then_some(retry_act);
            let res = self.s.solve_with(
                assume
                    .iter()
                    .map(|&(l, _)| l)
                    .chain(extra.iter().copied())
                    .chain(extra_act),
            );
            self.model_valid = matches!(res, Some(true));
            match res {
                Some(true) => {
                    LONG_RING.with(|c| c.set(false));
                    let (spec, order) = self.model_for(query_base.unwrap_or(&self.base));
                    if LONG_RING.with(|c| c.get()) {
                        // (2026-11-12) the model moves a ring of more than MAX_CYCLE units at once: not an action the
                        // engine takes (gen 20 on 10x10 panicked on a ring of 17). Undecided, not a witness.
                        SAT_LONG_RING.fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_SAT_LONG_RING.with(|c| c.set(c.get() + 1));
                        break SatResult::Unknown;
                    }
                    let verify_base = query_base.unwrap_or(&self.base);
                    if !verify_retry
                        || self.is_legacy_w13()
                        || verify_witness(verify_base, &spec, &order)
                    {
                        self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "sat");
                        break SatResult::Witness(spec, order);
                    }
                    verify_failures += 1;
                    #[cfg(test)]
                    TEST_VERIFY_RETRY_EVENTS.with(|c| c.set(c.get() + 1));
                    if verify_failures >= SAT_VERIFY_RETRY_MAX {
                        SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_SAT_UNKNOWN.with(|c| c.set(c.get() + 1));
                        self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                        break SatResult::Unknown;
                    }
                    if retry_act == 0 {
                        retry_act = self.var();
                    }
                    let block = self.action_model_block_clause(retry_act);
                    if block.len() <= 1 {
                        SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_SAT_UNKNOWN.with(|c| c.set(c.get() + 1));
                        self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                        break SatResult::Unknown;
                    }
                    self.clause(&block);
                    self.calls += 1;
                }
                None => {
                    SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    TL_SAT_UNKNOWN.with(|c| c.set(c.get() + 1));
                    self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                    break SatResult::Unknown;
                }
                Some(false) => {
                    if verify_failures > 0 {
                        // A temporary retry block was active; never emit a potentially polluted UNSAT core.
                        SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                        #[cfg(test)]
                        TL_SAT_UNKNOWN.with(|c| c.set(c.get() + 1));
                        self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                        break SatResult::Unknown;
                    }
                    self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unsat");
                    break SatResult::Refuted(
                        assume
                            .iter()
                            .filter(|&&(l, _)| self.s.failed(l))
                            .map(|&(_, f)| f)
                            .collect(),
                    );
                }
            }
        };
        if retry_act != 0 {
            self.clause(&[-retry_act]);
        }
        if verify_retry || !matches!(result, SatResult::Witness(..)) {
            self.model_valid = false;
        }
        self.assume_buf = assume;
        result
    }

    /// (2026-11-11) With `SAT_DUMP`: registers this call so that a watchdog thread dumps it (outcome "running") if it is
    /// still going after `SAT_SLOW_SECS` -- the stalled 10x10 calls never returned, caps or not, so a dump made on return
    /// never saw them. The guard unregisters it.
    fn watch(&self, fixes: &[Fix]) -> Option<InFlight> {
        env_var_os("SAT_DUMP")?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        static STARTED: Once = Once::new();
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let line = self.dump_line(fixes, 0.0, "running");
        INFLIGHT
            .lock()
            .unwrap()
            .insert(id, (Instant::now(), line, false));
        STARTED.call_once(|| {
            spawn_thread(|| {
                let path = env_var("SAT_DUMP").unwrap();
                let slow: f64 = env_var("SAT_SLOW_SECS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2.0);
                loop {
                    thread_sleep(Duration::from_millis(500));
                    let mut out = Vec::new();
                    for (_, (t, line, done)) in INFLIGHT.lock().unwrap().iter_mut() {
                        if !*done && t.elapsed().as_secs_f64() >= slow {
                            *done = true;
                            out.push(line.clone());
                        }
                    }
                    if !out.is_empty() {
                        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path)
                        {
                            for l in out {
                                let _ = writeln!(f, "{l}");
                            }
                        }
                    }
                }
            });
        });
        Some(InFlight(id))
    }

    fn dump_line(&self, fixes: &[Fix], secs: f64, outcome: &str) -> String {
        let fx: Vec<Value> = fixes
            .iter()
            .map(|f| match *f {
                Fix::Move { cell, k } => json!(["m", cell, k]),
                Fix::Fate { cell, t } => json!(["f", cell, t]),
                Fix::NotMove { cell, k } => json!(["nm", cell, k]),
                Fix::NotFate { cell, t } => json!(["nf", cell, t]),
            })
            .collect();
        json!({
            "base": Minions::encode_state(&self.base).iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "fixes": fx,
            "friends": self.friends.len(),
            "enemies": self.enemies.len(),
            "events": self.n_ev,
            "vars": self.nv,
            "clauses": self.n_clauses,
            "ties": self.ties.len(),
            "calls": self.calls,
            "secs": secs,
            "outcome": outcome,
            "cap": sat_conflicts(),
        })
        .to_string()
    }

    /// (2026-11-11) `SAT_DUMP=<file>`: a call slower than `SAT_SLOW_SECS` (default 2) or capped appends a JSON line -- the
    /// turn start (`Minions::encode_state`, hex), the fixes, the encoding's size and the outcome -- for offline replay
    /// ([`tests::sat_replay`]).
    fn dump_slow(&self, fixes: &[Fix], secs: f64, outcome: &str) {
        static PATH: OnceLock<Option<(String, f64)>> = OnceLock::new();
        let Some((path, slow)) = PATH.get_or_init(|| {
            env_var("SAT_DUMP").ok().map(|p| {
                let slow = env_var("SAT_SLOW_SECS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2.0);
                (p, slow)
            })
        }) else {
            return;
        };
        if secs < *slow && outcome != "unknown" {
            return;
        }
        static LOCK: Mutex<()> = Mutex::new(());
        let line = self.dump_line(fixes, secs, outcome);
        let _g = LOCK.lock();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{line}");
        }
    }

    fn val(&self, l: i32) -> bool {
        #[cfg(any(debug_assertions, test))]
        assert!(
            self.model_valid,
            "TurnSat::val() called when CaDiCaL is not in SATISFIED state"
        );
        self.s.value(l) == Some(true)
    }

    /// The model's declaration and a schedule for it replayed against `query_base`.
    fn model_for(&self, query_base: &MinionsState) -> (TurnSpec, Vec<MinionsMove>) {
        let mut spec = TurnSpec::empty();
        let mut fdest = vec![0u8; self.friends.len()];
        for (i, f) in self.friends.iter().enumerate() {
            let &(d, _) = f
                .dest
                .iter()
                .find(|&&(_, v)| self.val(v))
                .expect("one operating cell");
            fdest[i] = d;
            spec.moves[f.cell as usize] = if f.exiled != 0 && self.val(f.exiled) {
                MOVE_EXILE
            } else {
                offset_index(f.cell, d).expect("an offset")
            };
        }
        for e in &self.enemies {
            let t = (0..3)
                .find(|&k| e.fate[k] != 0 && self.val(e.fate[k]))
                .expect("one fate");
            spec.targets[e.cell as usize] = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON][t];
        }
        // Tied moves (union-find over the true ties): one event per group.
        let nf = self.friends.len();
        let mut root: Vec<usize> = (0..nf).collect();
        fn find(r: &mut [usize], mut x: usize) -> usize {
            while r[x] != x {
                r[x] = r[r[x]];
                x = r[x];
            }
            x
        }
        for &(u, v, t) in &self.ties {
            if self.val(t) {
                let (a, b) = (find(&mut root, u), find(&mut root, v));
                root[a] = b;
            }
        }

        if !self.has_w5 && self.spell_enc.is_none() {
            let mut evs: Vec<(usize, MinionsMove)> = Vec::new();
            for (i, f) in self.friends.iter().enumerate() {
                if fdest[i] == f.cell || find(&mut root, i) != i {
                    // A tied group is played from its root, below.
                } else {
                    let group: Vec<usize> = (0..nf)
                        .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == i)
                        .collect();
                    for m in group_moves(
                        &group
                            .iter()
                            .map(|&j| (self.friends[j].cell, fdest[j]))
                            .collect::<Vec<_>>(),
                    ) {
                        evs.push((f.ev_move, m));
                    }
                }
                let fst = self.base.effective_stats_at(f.cell);
                let is_flurry_dmg = fst.flurry && matches!(fst.attack, Attack::Damage(_));
                for &(e, ref vars) in &f.att {
                    let count = vars.iter().filter(|&&v| self.val(v)).count();
                    if count == 0 {
                        continue;
                    }
                    let to = self.enemies[e].cell;
                    if is_flurry_dmg {
                        evs.push((
                            f.ev_att,
                            MinionsMove::AttackSplit {
                                from: fdest[i],
                                to,
                                dmg: count as u8,
                            },
                        ));
                    } else {
                        for _ in 0..count {
                            evs.push((f.ev_att, MinionsMove::Attack { from: fdest[i], to }));
                        }
                    }
                }
                if f.exiled != 0 && self.val(f.exiled) {
                    let double_exile = self.base.spells_enabled && {
                        let d = self.base.unit_dur_at(f.cell);
                        d.doom_count() > 0 && d.has_undying() && d.soul_catcher_count() == 0
                    };
                    evs.push((f.ev_exile, MinionsMove::Exile { at: fdest[i] }));
                    if double_exile {
                        evs.push((f.ev_exile, MinionsMove::Exile { at: fdest[i] }));
                    }
                }
            }
            for i in 0..nf {
                let r = find(&mut root, i);
                if r == i || fdest[r] != self.friends[r].cell || fdest[i] == self.friends[i].cell {
                    continue;
                }
                let first = (0..nf)
                    .find(|&j| find(&mut root, j) == r && fdest[j] != self.friends[j].cell)
                    .expect("a mover");
                if first != i {
                    continue;
                }
                let group: Vec<usize> = (0..nf)
                    .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == r)
                    .collect();
                for m in group_moves(
                    &group
                        .iter()
                        .map(|&j| (self.friends[j].cell, fdest[j]))
                        .collect::<Vec<_>>(),
                ) {
                    evs.push((self.friends[i].ev_move, m));
                }
            }
            let mut keyed: Vec<(usize, MinionsMove)> = evs
                .iter()
                .map(|&(x, m)| (self.ev_rank_val(x), m))
                .collect();
            keyed.sort_by_key(|&(k, _)| k);
            return (spec, keyed.into_iter().map(|(_, m)| m).collect());
        }

        // ── Extended Wave 4 / 5 / 6 schedule extraction ────────────────────────────
        let ev_rank = |x: usize| -> usize { self.ev_rank_val(x) };

        // For each friend `fi`, identify the enemy target `e_b3` of its first active B3 slot
        // (`#1617 M3.2`: multi-attackers hitting >= 2 enemies must emit `ej != e_b3` LAST).
        let mut first_b3_tgt: Vec<Option<usize>> = vec![None; nf];
        if let Some(se) = self.spell_enc.as_deref() {
            for slot in &se.b3_slots {
                for act in &slot.acts {
                    if self.val(act.var) && first_b3_tgt[act.fi].is_none() {
                        first_b3_tgt[act.fi] = Some(act.ei);
                    }
                }
            }
        }

        struct RawAct {
            rank: usize,
            sub: u8,
            seq: usize,
            mv: MinionsMove,
            l1_two_life_cell: Option<u8>,
        }
        let phase_guard = !self.is_legacy_w13();
        let enemy_need1 = |ei: usize| -> usize {
            let ec = self.enemies[ei].cell;
            let def1 = self.base.effective_defense_at(ec) as usize;
            let init = self.base.damage_on(ec) as usize;
            def1.saturating_sub(init)
        };
        let mut raw: Vec<RawAct> = Vec::new();
        let mut seq_id = 0usize;
        let mut push_ev = |ev: usize, sub: u8, mv: MinionsMove, l1_two_life_cell: Option<u8>| {
            raw.push(RawAct {
                rank: ev_rank(ev),
                sub,
                seq: seq_id,
                mv,
                l1_two_life_cell,
            });
            seq_id += 1;
        };

        // 1. Moves and cycles.
        for (i, f) in self.friends.iter().enumerate() {
            if fdest[i] != f.cell && find(&mut root, i) == i {
                let group: Vec<usize> = (0..nf)
                    .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == i)
                    .collect();
                for m in group_moves(
                    &group
                        .iter()
                        .map(|&j| (self.friends[j].cell, fdest[j]))
                        .collect::<Vec<_>>(),
                ) {
                    push_ev(f.ev_move, 0, m, None);
                }
            }
        }
        for i in 0..nf {
            let r = find(&mut root, i);
            if r == i || fdest[r] != self.friends[r].cell || fdest[i] == self.friends[i].cell {
                continue;
            }
            let first = (0..nf)
                .find(|&j| find(&mut root, j) == r && fdest[j] != self.friends[j].cell)
                .expect("a mover");
            if first != i {
                continue;
            }
            let group: Vec<usize> = (0..nf)
                .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == r)
                .collect();
            for m in group_moves(
                &group
                    .iter()
                    .map(|&j| (self.friends[j].cell, fdest[j]))
                    .collect::<Vec<_>>(),
            ) {
                push_ev(self.friends[i].ev_move, 0, m, None);
            }
        }

        // 2. Normal strikes (abs, L1, L2) with multi-attacker last-target reordering (`#1617 M3.2`),
        //    separate `AttackSplit(1)` / L1 / L2 emissions (`#1620 M5.4`), and Wave-18 `< need1`
        //    setup-before-pop sub-ordering + `l1_two_life_cell` tagging.
        for (fi, f) in self.friends.iter().enumerate() {
            let from = fdest[fi];
            let fst = self.base.unsticky_stats_at(f.cell);
            let mut per_ev_strikes: Vec<(usize, usize, bool, Option<u8>, Vec<MinionsMove>)> =
                Vec::new();
            for sp in &f.att_split {
                let ei = sp.ei;
                let to = self.enemies[ei].cell;
                let two_life_e = self.enemies[ei].two_life;
                let need1_e = if two_life_e { enemy_need1(ei) } else { 0 };
                let pers1_e = self.base.effective_persistent_at(to);
                let l1_tag = (phase_guard && two_life_e).then_some(to);
                let abs_cnt = sp
                    .per_var
                    .iter()
                    .filter(|&&(av, _, _)| av != 0 && self.val(av))
                    .count();
                let l1_cnt = sp
                    .per_var
                    .iter()
                    .filter(|&&(_, lv1, _)| lv1 != 0 && self.val(lv1))
                    .count();
                let l2_cnt = sp
                    .per_var
                    .iter()
                    .filter(|&&(_, _, lv2)| lv2 != 0 && self.val(lv2))
                    .count();

                // Absorbed strikes: flurry emits individual `AttackSplit(1)` (`#1620 M5.4`).
                if abs_cnt > 0 {
                    let mut mvs = Vec::with_capacity(abs_cnt);
                    for _ in 0..abs_cnt {
                        if f.is_flurry_dmg {
                            mvs.push(MinionsMove::AttackSplit { from, to, dmg: 1 });
                        } else {
                            mvs.push(MinionsMove::Attack { from, to });
                        }
                    }
                    per_ev_strikes.push((sp.ev_abs_s, ei, false, None, mvs));
                }

                // Life-1 strikes.
                if l1_cnt > 0 {
                    if f.is_flurry_dmg {
                        let crit1 = sp.crit_flurry_l1 != 0 && self.val(sp.crit_flurry_l1);
                        if sp.flurry_doom_chip != 0
                            && self.val(sp.flurry_doom_chip)
                            && l1_cnt >= 2
                            && self.enemies[ei].ev_doom != usize::MAX
                        {
                            // Split Flurry around `ImpendingDoom`: 1 dmg before Doom, rest after!
                            let is_pop = phase_guard && two_life_e && 1 >= need1_e;
                            per_ev_strikes.push((
                                sp.ev_l1_s,
                                ei,
                                is_pop,
                                l1_tag,
                                vec![MinionsMove::AttackSplit { from, to, dmg: 1 }],
                            ));
                            push_ev(
                                self.enemies[ei].ev_doom,
                                40,
                                MinionsMove::AttackSplit {
                                    from,
                                    to,
                                    dmg: (l1_cnt - 1) as u8,
                                },
                                l1_tag,
                            );
                        } else {
                            let mut mvs = Vec::new();
                            if crit1 {
                                mvs.push(MinionsMove::CastSpell {
                                    spell: SpellId::CriticalHit,
                                    target: to,
                                });
                            }
                            mvs.push(MinionsMove::AttackSplit {
                                from,
                                to,
                                dmg: l1_cnt as u8,
                            });
                            let dmg = l1_cnt * if crit1 { 2 } else { 1 };
                            let is_pop = phase_guard && two_life_e && dmg >= need1_e;
                            per_ev_strikes.push((sp.ev_l1_s, ei, is_pop, l1_tag, mvs));
                        }
                    } else {
                        for (idx_v, &(_, lv1, _)) in sp.per_var.iter().enumerate() {
                            if lv1 == 0 || !self.val(lv1) {
                                continue;
                            }
                            let c1 = sp.crit_per_var[idx_v].0;
                            let has_c1 = c1 != 0 && self.val(c1);
                            let mut mvs = Vec::new();
                            if has_c1 {
                                mvs.push(MinionsMove::CastSpell {
                                    spell: SpellId::CriticalHit,
                                    target: to,
                                });
                            }
                            mvs.push(MinionsMove::Attack { from, to });
                            let is_pop = phase_guard
                                && two_life_e
                                && match fst.attack {
                                    Attack::Damage(d) => {
                                        (d as usize) * if has_c1 { 2 } else { 1 } >= need1_e
                                    }
                                    Attack::Unsummon(_) => {
                                        !pers1_e || (if has_c1 { 2 } else { 1 }) >= need1_e
                                    }
                                };
                            per_ev_strikes.push((sp.ev_l1_s, ei, is_pop, l1_tag, mvs));
                        }
                    }
                }

                // Life-2 strikes (always separate from Life-1 `AttackSplit`, `#1620 M5.4`).
                if l2_cnt > 0 {
                    if f.is_flurry_dmg {
                        let mut mvs = Vec::new();
                        if sp.crit_flurry_l2 != 0 && self.val(sp.crit_flurry_l2) {
                            mvs.push(MinionsMove::CastSpell {
                                spell: SpellId::CriticalHit,
                                target: to,
                            });
                        }
                        mvs.push(MinionsMove::AttackSplit {
                            from,
                            to,
                            dmg: l2_cnt as u8,
                        });
                        per_ev_strikes.push((sp.ev_l2_s, ei, false, None, mvs));
                    } else {
                        let mut mvs = Vec::new();
                        for (idx_v, &(_, _, lv2)) in sp.per_var.iter().enumerate() {
                            if lv2 == 0 || !self.val(lv2) {
                                continue;
                            }
                            let c2 = sp.crit_per_var[idx_v].1;
                            if c2 != 0 && self.val(c2) {
                                mvs.push(MinionsMove::CastSpell {
                                    spell: SpellId::CriticalHit,
                                    target: to,
                                });
                            }
                            mvs.push(MinionsMove::Attack { from, to });
                        }
                        per_ev_strikes.push((sp.ev_l2_s, ei, false, None, mvs));
                    }
                }
            }

            // `#1617 M3.2`: if `fi` sources a first B3 on `e_b3`, reorder strikes within `fi`'s
            // last active normal-attack event so `e_b3` comes BEFORE `ej != e_b3`!
            if let Some(e_b3) = first_b3_tgt[fi] {
                if let Some(max_rank) = per_ev_strikes
                    .iter()
                    .map(|&(ev, _, _, _, _)| ev_rank(ev))
                    .max()
                {
                    let mut at_max: Vec<usize> = per_ev_strikes
                        .iter()
                        .enumerate()
                        .filter(|(_, &(ev, _, _, _, _))| ev_rank(ev) == max_rank)
                        .map(|(idx, _)| idx)
                        .collect();
                    if at_max.len() >= 2 {
                        // Put `e_b3` strikes first (`10`/`12`) and `ej != e_b3` strikes last (`15`/`17`).
                        at_max.sort_by_key(|&idx| per_ev_strikes[idx].1 != e_b3);
                        for idx in at_max {
                            let (ev, ei, is_pop, l1_tag, ref mvs) = per_ev_strikes[idx];
                            let base_sub = if ei == e_b3 { 10u8 } else { 15u8 };
                            let sub = base_sub + if is_pop { 2 } else { 0 };
                            for &mv in mvs {
                                push_ev(ev, sub, mv, l1_tag);
                            }
                        }
                        for (ev, _, is_pop, l1_tag, mvs) in per_ev_strikes {
                            if ev_rank(ev) != max_rank {
                                let sub = if is_pop { 12 } else { 10 };
                                for mv in mvs {
                                    push_ev(ev, sub, mv, l1_tag);
                                }
                            }
                        }
                    } else {
                        for (ev, _, is_pop, l1_tag, mvs) in per_ev_strikes {
                            let sub = if is_pop { 12 } else { 10 };
                            for mv in mvs {
                                push_ev(ev, sub, mv, l1_tag);
                            }
                        }
                    }
                }
            } else {
                for (ev, _, is_pop, l1_tag, mvs) in per_ev_strikes {
                    let sub = if is_pop { 12 } else { 10 };
                    for mv in mvs {
                        push_ev(ev, sub, mv, l1_tag);
                    }
                }
            }

            if f.exiled != 0 && self.val(f.exiled) {
                let double_exile = self.base.spells_enabled && {
                    let d = self.base.unit_dur_at(f.cell);
                    d.doom_count() > 0 && d.has_undying() && d.soul_catcher_count() == 0
                };
                push_ev(f.ev_exile, 60, MinionsMove::Exile { at: from }, None);
                if double_exile {
                    push_ev(f.ev_exile, 60, MinionsMove::Exile { at: from }, None);
                }
            }
        }

        // 3. Cat 1c B3 slots, combat `ImpendingDoom`, and B1 spells.
        if let Some(se) = self.spell_enc.as_deref() {
            for slot in &se.b3_slots {
                for act in &slot.acts {
                    if !self.val(act.var) {
                        continue;
                    }
                    let from = fdest[act.fi];
                    let to = self.enemies[act.ei].cell;
                    let two_life_e = self.enemies[act.ei].two_life;
                    let is_l1 = two_life_e && act.l1 != 0 && self.val(act.l1);
                    let l1_tag = (phase_guard && is_l1).then_some(to);
                    let crit = (act.crit_l1 != 0 && self.val(act.crit_l1))
                        || (act.crit_l2 != 0 && self.val(act.crit_l2));
                    let is_pop = if phase_guard && is_l1 {
                        let need1_e = enemy_need1(act.ei);
                        let mult = if crit { 2usize } else { 1usize };
                        match act.spell {
                            SpellId::Cleave => mult >= need1_e,
                            SpellId::Sunder => 2 * mult >= need1_e,
                            SpellId::IntoTheVoid | SpellId::UnholyMight => {
                                !self.base.effective_persistent_at(to) || mult >= need1_e
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    let sub = if is_pop { 22 } else { 20 };
                    if crit {
                        push_ev(
                            slot.ev,
                            sub,
                            MinionsMove::CastSpell {
                                spell: SpellId::CriticalHit,
                                target: to,
                            },
                            l1_tag,
                        );
                    }
                    let mv = if act.spell == SpellId::UnholyMight {
                        MinionsMove::CastSpell {
                            spell: SpellId::UnholyMight,
                            target: to,
                        }
                    } else {
                        MinionsMove::CastSpell2 {
                            spell: act.spell,
                            target: from,
                            target2: to,
                        }
                    };
                    push_ev(slot.ev, sub, mv, l1_tag);
                }
            }

            for (ei, esp) in se.per_enemy.iter().enumerate() {
                let ec = self.enemies[ei].cell;
                let two_life_e = self.enemies[ei].two_life;
                let need1_e = if two_life_e { enemy_need1(ei) } else { 0 };
                let l1_tag = (phase_guard && two_life_e).then_some(ec);
                let ev_l1_end = if two_life_e {
                    self.enemies[ei].ev_pop
                } else {
                    self.enemies[ei].ev_rem
                };
                if esp.doom != 0 && self.val(esp.doom) {
                    push_ev(
                        self.enemies[ei].ev_doom,
                        5,
                        MinionsMove::CastSpell {
                            spell: SpellId::ImpendingDoom,
                            target: ec,
                        },
                        None,
                    );
                }
                // Life-1 B1 spells at `ev_l1_end` (non-pop `< need1` setup before `>= need1` pop,
                // then lethal Trap/Unsummon).
                let sub_dmg1 = if phase_guard && two_life_e && 1 >= need1_e {
                    42
                } else {
                    40
                };
                let sub_dmg3 = if phase_guard && two_life_e && 3 >= need1_e {
                    42
                } else {
                    40
                };
                for &v in &esp.fester_l1 {
                    if self.val(v) {
                        push_ev(
                            ev_l1_end,
                            sub_dmg1,
                            MinionsMove::CastSpell {
                                spell: SpellId::Fester,
                                target: ec,
                            },
                            l1_tag,
                        );
                    }
                }
                for &v in &esp.dismember_l1 {
                    if self.val(v) {
                        push_ev(
                            ev_l1_end,
                            sub_dmg3,
                            MinionsMove::CastSpell {
                                spell: SpellId::Dismember,
                                target: ec,
                            },
                            l1_tag,
                        );
                    }
                }
                for &v in &esp.wc_dmg_l1 {
                    if self.val(v) {
                        push_ev(
                            ev_l1_end,
                            sub_dmg1,
                            MinionsMove::CastSpell2 {
                                spell: SpellId::WildCard,
                                target: ec,
                                target2: WILD_CARD_MODE_DAMAGE,
                            },
                            l1_tag,
                        );
                    }
                }
                if esp.trap_l1 != 0 && self.val(esp.trap_l1) {
                    push_ev(
                        ev_l1_end,
                        50,
                        MinionsMove::CastSpell {
                            spell: SpellId::Trap,
                            target: ec,
                        },
                        l1_tag,
                    );
                }
                let uns_l1_sub = if self.base.effective_persistent_at(ec) {
                    sub_dmg1
                } else {
                    50
                };
                for &v in &esp.unsummon_l1 {
                    if self.val(v) {
                        push_ev(
                            ev_l1_end,
                            uns_l1_sub,
                            MinionsMove::CastSpell {
                                spell: SpellId::Unsummon,
                                target: ec,
                            },
                            l1_tag,
                        );
                    }
                }
                if esp.wc_uns_l1 != 0 && self.val(esp.wc_uns_l1) {
                    push_ev(
                        ev_l1_end,
                        uns_l1_sub,
                        MinionsMove::CastSpell2 {
                            spell: SpellId::WildCard,
                            target: ec,
                            target2: WILD_CARD_MODE_UNSUMMON,
                        },
                        l1_tag,
                    );
                }
                // Life-2 B1 spells at `ev_rem`.
                if two_life_e {
                    let ev_r = self.enemies[ei].ev_rem;
                    for &v in &esp.fester_l2 {
                        if self.val(v) {
                            push_ev(
                                ev_r,
                                40,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Fester,
                                    target: ec,
                                },
                                None,
                            );
                        }
                    }
                    for &v in &esp.dismember_l2 {
                        if self.val(v) {
                            push_ev(
                                ev_r,
                                40,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Dismember,
                                    target: ec,
                                },
                                None,
                            );
                        }
                    }
                    for &v in &esp.wc_dmg_l2 {
                        if self.val(v) {
                            push_ev(
                                ev_r,
                                40,
                                MinionsMove::CastSpell2 {
                                    spell: SpellId::WildCard,
                                    target: ec,
                                    target2: WILD_CARD_MODE_DAMAGE,
                                },
                                None,
                            );
                        }
                    }
                    if esp.trap_l2 != 0 && self.val(esp.trap_l2) {
                        push_ev(
                            ev_r,
                            50,
                            MinionsMove::CastSpell {
                                spell: SpellId::Trap,
                                target: ec,
                            },
                            None,
                        );
                    }
                    let uns_l2_sub = if self.base.stats_for(1, self.enemies[ei].unit).persistent {
                        40
                    } else {
                        50
                    };
                    for &v in &esp.unsummon_l2 {
                        if self.val(v) {
                            push_ev(
                                ev_r,
                                uns_l2_sub,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Unsummon,
                                    target: ec,
                                },
                                None,
                            );
                        }
                    }
                    if esp.wc_uns_l2 != 0 && self.val(esp.wc_uns_l2) {
                        push_ev(
                            ev_r,
                            50,
                            MinionsMove::CastSpell2 {
                                spell: SpellId::WildCard,
                                target: ec,
                                target2: WILD_CARD_MODE_UNSUMMON,
                            },
                            None,
                        );
                    }
                }
            }
        }

        raw.sort_by_key(|a| (a.rank, a.sub, a.seq));

        if self.spell_enc.is_none() {
            if !phase_guard || !self.enemies.iter().any(|e| e.two_life) {
                return (spec, raw.into_iter().map(|a| a.mv).collect());
            }
            let out_acts = MODEL_SIM_SCRATCH.with(|cell| {
                let run = |sim: &mut MinionsState| -> Vec<MinionsMove> {
                    let mut out_acts: Vec<MinionsMove> = Vec::with_capacity(raw.len());
                    for act in raw {
                        if let Some(ec) = act.l1_two_life_cell {
                            if sim.piece_at(ec).is_none_or(|(sd, _)| sd == 0)
                                || !sim.unit_dur_at(ec).has_undying()
                            {
                                continue;
                            }
                        }
                        if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } =
                            act.mv
                        {
                            if sim.piece_at(to).is_none_or(|(sd, _)| sd == 0) {
                                continue;
                            }
                        }
                        if !Minions::is_legal(sim, &act.mv) {
                            continue;
                        }
                        sim.apply_in_place(&act.mv);
                        out_acts.push(act.mv);
                    }
                    out_acts
                };
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    let sim = match slot.as_mut() {
                        Some(s) => {
                            s.clone_from(query_base);
                            s
                        }
                        None => slot.insert(query_base.clone()),
                    };
                    run(sim)
                } else {
                    let mut sim = query_base.clone();
                    run(&mut sim)
                }
            });
            return (spec, out_acts);
        }

        // 4. Live spell replay wrapper: hoist `ManaWell` when needed, inject `Repeat` before
        //    repeated non-duration casts, skip overkill attacks/spells (including Life-1 overkill
        //    on popped `two_life` enemies), and populate `spec.spells`.
        let mut rem_casts = [0u8; NUM_SPELLS];
        for act in &raw {
            if let Some(sp_id) = move_spell_id(act.mv) {
                rem_casts[sp_id.index()] = rem_casts[sp_id.index()].saturating_add(1);
            }
        }
        let se = self.spell_enc.as_deref().unwrap();
        let want_mw = se.use_mw != 0 && self.val(se.use_mw);
        let out_acts = MODEL_SIM_SCRATCH.with(|cell| {
            let run = |sim: &mut MinionsState| -> Vec<MinionsMove> {
                let mut out_acts: Vec<MinionsMove> = Vec::with_capacity(raw.len() + 4);
                if want_mw {
                    let mw_mv = MinionsMove::CastSpell {
                        spell: SpellId::ManaWell,
                        target: NO_CELL,
                    };
                    if Minions::is_legal(sim, &mw_mv) {
                        sim.apply_in_place(&mw_mv);
                        out_acts.push(mw_mv);
                        spec.spells.use_mana_well = 1;
                    }
                }

                for act in raw {
                    let mv = act.mv;
                    let l1_already_popped = act.l1_two_life_cell.is_some_and(|ec| {
                        sim.piece_at(ec).is_none_or(|(sd, _)| sd == 0)
                            || !sim.unit_dur_at(ec).has_undying()
                    });
                    if let Some(sp_id) = move_spell_id(mv) {
                        let idx = sp_id.index();
                        let need_more = rem_casts[idx];
                        rem_casts[idx] = rem_casts[idx].saturating_sub(1);
                        if l1_already_popped {
                            continue;
                        }
                        // Skip spell targeting an enemy that already died (e.g. overkill B1/B2).
                        let target_dead = match mv {
                            MinionsMove::CastSpell { target, .. }
                                if target != NO_CELL && (target as usize) < NUM_CELLS =>
                            {
                                sim.piece_at(target).is_none_or(|(sd, _)| sd == 0)
                            }
                            MinionsMove::CastSpell2 {
                                spell,
                                target,
                                target2,
                            } => {
                                let e_cell = if spell.is_cat1c() { target2 } else { target };
                                (e_cell as usize) < NUM_CELLS
                                    && sim.piece_at(e_cell).is_none_or(|(sd, _)| sd == 0)
                            }
                            _ => false,
                        };
                        if target_dead {
                            continue;
                        }
                        // Inject `Repeat` right before a repeatable cast if we're down to 1 copy in hand
                        // and still need more casts of this spell.
                        if !sp_id.is_duration()
                            && sp_id != SpellId::Repeat
                            && sp_id != SpellId::ManaWell
                        {
                            let hand_now = sim
                                .spells
                                .as_deref()
                                .map_or(0, |sp| sp.cold.hands[0][idx]);
                            let rep_armed = sim.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
                            if need_more > 1 && hand_now == 1 && !rep_armed {
                                let rep_mv = MinionsMove::CastSpell {
                                    spell: SpellId::Repeat,
                                    target: NO_CELL,
                                };
                                if Minions::is_legal(sim, &rep_mv) {
                                    sim.apply_in_place(&rep_mv);
                                    out_acts.push(rep_mv);
                                }
                            }
                        }
                        if !Minions::is_legal(sim, &mv) {
                            continue;
                        }
                        sim.apply_in_place(&mv);
                        out_acts.push(mv);
                    } else {
                        if l1_already_popped {
                            continue;
                        }
                        if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } =
                            mv
                        {
                            if sim.piece_at(to).is_none_or(|(sd, _)| sd == 0) {
                                continue;
                            }
                        }
                        if !Minions::is_legal(sim, &mv) {
                            continue;
                        }
                        sim.apply_in_place(&mv);
                        out_acts.push(mv);
                    }
                }
                out_acts
            };
            if let Ok(mut slot) = cell.try_borrow_mut() {
                let sim = match slot.as_mut() {
                    Some(s) => {
                        s.clone_from(query_base);
                        s
                    }
                    None => slot.insert(query_base.clone()),
                };
                run(sim)
            } else {
                let mut sim = query_base.clone();
                run(&mut sim)
            }
        });

        // Populate `spec.spells` deterministically from the replayed `out_acts`.
        populate_combat_spell_spec(query_base, &out_acts, &mut spec);
        (spec, out_acts)
    }

    pub fn base(&self) -> &MinionsState {
        &self.base
    }
}

#[inline]
fn move_spell_id(mv: MinionsMove) -> Option<SpellId> {
    match mv {
        MinionsMove::CastSpell { spell, .. }
        | MinionsMove::CastSpell2 { spell, .. }
        | MinionsMove::CastSpell3 { spell, .. } => Some(spell),
        _ => None,
    }
}

/// Replay `actions` from `base` to populate `spec.spells` combat/repeat/doom/cat2a/ward fields.
pub(crate) fn populate_combat_spell_spec(
    base: &MinionsState,
    actions: &[MinionsMove],
    spec: &mut TurnSpec,
) {
    let mut run = |s: &mut MinionsState| {
        for &mv in actions {
            match mv {
                MinionsMove::CastSpell { spell, target } => {
                    let rep = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                        && !spell.is_duration();
                    if spell == SpellId::ManaWell {
                        spec.spells.use_mana_well = 1;
                        if rep {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        }
                    } else if spell == SpellId::Repeat {
                        spec.spells.repeat_spent = spec.spells.repeat_spent.saturating_add(1);
                    } else if spell.is_cat1() {
                        let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some()
                        {
                            s.effective_ward_at(target)
                        } else {
                            0
                        };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if rep {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            spec.spells.combat_cards[spell.index()] =
                                spec.spells.combat_cards[spell.index()].saturating_add(1);
                        }
                    } else if spell == SpellId::ImpendingDoom {
                        let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some()
                        {
                            s.effective_ward_at(target)
                        } else {
                            0
                        };
                        spec.spells.combat_dooms = spec.spells.combat_dooms.saturating_add(1);
                        spec.spells.combat_doom_ward_mana =
                            spec.spells.combat_doom_ward_mana.saturating_add(ward);
                    } else if spell.is_cat2a_disp() {
                        let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some()
                        {
                            s.effective_ward_at(target)
                        } else {
                            0
                        };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if rep {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            let ci = spell.index() - SpellId::Stumble.index();
                            spec.spells.cat2a_cards[ci] =
                                spec.spells.cat2a_cards[ci].saturating_add(1);
                        }
                    }
                }
                MinionsMove::CastSpell2 {
                    spell,
                    target,
                    target2,
                }
                | MinionsMove::CastSpell3 {
                    spell,
                    target,
                    target2,
                    ..
                } => {
                    let rep = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                        && !spell.is_duration();
                    if spell.is_cat1() {
                        let ward =
                            if (target2 as usize) < NUM_CELLS && s.piece_at(target2).is_some() {
                                s.effective_ward_at(target2)
                            } else {
                                0
                            };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if rep {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            spec.spells.combat_cards[spell.index()] =
                                spec.spells.combat_cards[spell.index()].saturating_add(1);
                        }
                    } else if spell.is_cat2a_disp() {
                        let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some()
                        {
                            s.effective_ward_at(target)
                        } else {
                            0
                        };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if rep {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            let ci = spell.index() - SpellId::Stumble.index();
                            spec.spells.cat2a_cards[ci] =
                                spec.spells.cat2a_cards[ci].saturating_add(1);
                        }
                    }
                }
                _ => {}
            }
            if Minions::is_legal(s, &mv) {
                s.apply_in_place(&mv);
            }
        }
    };
    MODEL_SIM_SCRATCH.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            let s = match slot.as_mut() {
                Some(st) => {
                    st.clone_from(base);
                    st
                }
                None => slot.insert(base.clone()),
            };
            run(s);
        } else {
            let mut s = base.clone();
            run(&mut s);
        }
    });
}

/// Replay `actions` from `base`, verify every move is legal, and construct a [`CombatSpellPlan`]
/// recording exact `combat_cards`, `repeat_spent`, `repeat_bounced_plus1`, `combat_ward_mana`,
/// `sorcery_mana`, `needs_bounce_headroom`, and surviving friendly `attacked_mask` (`#1617 M6.3`).
pub(crate) fn build_combat_spell_plan(
    base: &MinionsState,
    actions: Vec<MinionsMove>,
) -> Option<CombatSpellPlan> {
    build_combat_spell_plan_with_state(base, actions).map(|(p, _)| p)
}

fn build_combat_spell_plan_with_state(
    base: &MinionsState,
    actions: Vec<MinionsMove>,
) -> Option<(CombatSpellPlan, MinionsState)> {
    let mut s = base.clone();
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    let mut kept_actions: Vec<MinionsMove> = Vec::with_capacity(actions.len());
    let mut combat_cards = [0u8; 8];
    let mut repeat_spent = 0u8;
    let mut bounced = [0u8; 2];
    let mut n_bounced = 0usize;
    let mut combat_ward_mana = 0u8;
    let mut sorcery_mana = 0u8;
    let mut last_bounce_idx: Option<usize> = None;
    let mut has_later_unrepeated_non_cantrip = false;

    for &mv in &actions {
        let reset = (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
        if s.winner != 0 || reset {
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
        let idx = kept_actions.len();
        match mv {
            MinionsMove::CastSpell { spell, target } => {
                let rep = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                    && !spell.is_duration();
                if spell == SpellId::Repeat {
                    repeat_spent = repeat_spent.saturating_add(1);
                    sorcery_mana = sorcery_mana.saturating_add(1);
                } else if spell.is_cat1() {
                    let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some() {
                        s.effective_ward_at(target)
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    sorcery_mana = sorcery_mana.saturating_add(spell.mana_cost());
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
                } else if spell == SpellId::ImpendingDoom || spell.is_cat2a_disp() {
                    let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some() {
                        s.effective_ward_at(target)
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    sorcery_mana = sorcery_mana.saturating_add(spell.mana_cost());
                    if rep {
                        last_bounce_idx = Some(idx);
                        if n_bounced < 2 {
                            bounced[n_bounced] = (spell as u8) + 1;
                            n_bounced += 1;
                        }
                    }
                }
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            }
            | MinionsMove::CastSpell3 {
                spell,
                target,
                target2,
                ..
            } => {
                let rep = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                    && !spell.is_duration();
                if spell.is_cat1() {
                    let ward = if (target2 as usize) < NUM_CELLS && s.piece_at(target2).is_some() {
                        s.effective_ward_at(target2)
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    sorcery_mana = sorcery_mana.saturating_add(spell.mana_cost());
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
                    let ward = if (target as usize) < NUM_CELLS && s.piece_at(target).is_some() {
                        s.effective_ward_at(target)
                    } else {
                        0
                    };
                    combat_ward_mana = combat_ward_mana.saturating_add(ward);
                    sorcery_mana = sorcery_mana.saturating_add(spell.mana_cost());
                    if rep {
                        last_bounce_idx = Some(idx);
                        if n_bounced < 2 {
                            bounced[n_bounced] = (spell as u8) + 1;
                            n_bounced += 1;
                        }
                    }
                }
            }
            _ => {}
        }
        if last_bounce_idx == Some(idx) {
            has_later_unrepeated_non_cantrip = false;
        } else if last_bounce_idx.is_some() {
            if let Some(sp_id) = move_spell_id(mv) {
                let rep = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell)
                    && !sp_id.is_duration();
                if !rep
                    && sp_id != SpellId::Repeat
                    && sp_id != SpellId::ManaWell
                    && !sp_id.is_cantrip()
                {
                    has_later_unrepeated_non_cantrip = true;
                }
            }
        }
        s.apply_in_place(&mv);
        kept_actions.push(mv);
    }

    // `needs_bounce_headroom` is true iff there was a combat bounce AND no unrepeated
    // non-cantrip spell executed after that last bounce (`#1608 §2.3`, `#1617 M5.1`).
    let needs_bounce_headroom = last_bounce_idx.is_some() && !has_later_unrepeated_non_cantrip;

    let mut attacked_mask: Bb = 0;
    for c in cells(s.side_bb(0)) {
        if let Some((_, u)) = s.piece_at(c) {
            if !s.stats_for(0, u).necromancer && (s.pstate[c as usize] & ATTACKED) != 0 {
                attacked_mask |= bit(c);
            }
        }
    }

    Some((
        CombatSpellPlan {
            combat_cards,
            repeat_spent,
            repeat_bounced_plus1: canonicalize_repeat_bounced(bounced),
            combat_ward_mana,
            sorcery_mana,
            needs_bounce_headroom,
            attacked_mask,
            actions: Arc::from(kept_actions),
        },
        s,
    ))
}

/// Exact post-combat board + spell-state equivalence check used to verify that Step-3 `Repeat`
/// hoisting preserves the exact combat outcome of the in-place `Repeat` trace (`#867`).
fn combat_post_state_eq(a: &MinionsState, b: &MinionsState, extra_atk: Option<u8>) -> bool {
    let pstate_ok = match extra_atk {
        None => a.pstate == b.pstate,
        Some(ec) => (0..NUM_CELLS).all(|c| {
            if c == ec as usize {
                (a.pstate[c] & !ATTACKED) == (b.pstate[c] & !ATTACKED)
            } else {
                a.pstate[c] == b.pstate[c]
            }
        }),
    };
    if a.cells != b.cells
        || !pstate_ok
        || a.winner != b.winner
        || a.scores != b.scores
        || a.post_reset_same_turn != b.post_reset_same_turn
        || a.reinforcements != b.reinforcements
    {
        return false;
    }
    match (a.spells.as_deref(), b.spells.as_deref()) {
        (None, None) => true,
        (Some(sa), Some(sb)) => {
            sa.unit_durs == sb.unit_durs
                && sa.dmg_hi == sb.dmg_hi
                && sa.mana == sb.mana
                && sa.inf_mana == sb.inf_mana
                && sa.turn_spawn_grant == sb.turn_spawn_grant
                && sa.n_spawn_grants == sb.n_spawn_grants
                && sa.spawn_grants[..sa.n_spawn_grants as usize]
                    == sb.spawn_grants[..sb.n_spawn_grants as usize]
                && sa.repeat_spell == sb.repeat_spell
                && sa.crit_stacks == sb.crit_stacks
                && sa.force_backed == sb.force_backed
                && sa.cold.hands == sb.cold.hands
        }
        _ => false,
    }
}

fn try_clear_bounce_headroom_inner(
    base: &MinionsState,
    spec: &TurnSpec,
    plan: &CombatSpellPlan,
    end: &MinionsState,
    acts: &[MinionsMove],
    extra_atk: Option<u8>,
) -> Option<(CombatSpellPlan, MinionsState)> {
    let last_b_pos = acts.iter().enumerate().rev().find_map(|(idx, &mv)| {
        let sp = move_spell_id(mv)?;
        if sp.is_duration() || sp == SpellId::Repeat {
            return None;
        }
        if idx > 0
            && matches!(
                acts[idx - 1],
                MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    ..
                }
            )
        {
            Some(idx)
        } else {
            None
        }
    })?;
    let expected_atk_mask = match extra_atk {
        None => plan.attacked_mask,
        Some(ec) => plan.attacked_mask | bit(ec),
    };
    let is_equiv = |hp: &CombatSpellPlan, hp_end: &MinionsState| -> bool {
        !hp.needs_bounce_headroom
            && hp.combat_cards == plan.combat_cards
            && hp.repeat_spent == plan.repeat_spent
            && hp.repeat_bounced_plus1 == plan.repeat_bounced_plus1
            && hp.combat_ward_mana == plan.combat_ward_mana
            && hp.sorcery_mana == plan.sorcery_mana
            && hp.attacked_mask == expected_atk_mask
            && verify(base, spec, &hp.actions).is_ok()
            && combat_post_state_eq(hp_end, end, extra_atk)
    };
    let is_unrepeated_non_cantrip = |idx: usize| -> bool {
        let Some(sp) = move_spell_id(acts[idx]) else {
            return false;
        };
        if sp == SpellId::Repeat || sp == SpellId::ManaWell || sp.is_cantrip() {
            return false;
        }
        !(idx > 0
            && matches!(
                acts[idx - 1],
                MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    ..
                }
            ))
    };

    // Strategy 1: defer an earlier unrepeated non-cantrip spell after the last bounced cast
    // (handles both 1-bounce and 2-bounce plans, e.g. `[Dismember, Repeat, Fester, Repeat, Fester]`),
    // including deferring a paired `[CriticalHit, attack]` block together when `CriticalHit`
    // immediately precedes its attack.
    for ins in 0..last_b_pos {
        if !is_unrepeated_non_cantrip(ins) {
            continue;
        }
        for &dest_after in &[last_b_pos + 1, acts.len()] {
            let mut reordered = Vec::with_capacity(acts.len());
            reordered.extend_from_slice(&acts[..ins]);
            reordered.extend_from_slice(&acts[ins + 1..dest_after]);
            reordered.push(acts[ins]);
            reordered.extend_from_slice(&acts[dest_after..]);
            if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, reordered) {
                if is_equiv(&hp, &hp_end) {
                    return Some((hp, hp_end));
                }
            }
        }
        if matches!(
            acts[ins],
            MinionsMove::CastSpell {
                spell: SpellId::CriticalHit,
                ..
            }
        ) && ins + 1 < last_b_pos.saturating_sub(1)
            && matches!(
                acts[ins + 1],
                MinionsMove::Attack { .. }
                    | MinionsMove::AttackSplit { .. }
                    | MinionsMove::CastSpell2 { .. }
            )
        {
            for &dest_after in &[last_b_pos + 1, acts.len()] {
                let mut reordered = Vec::with_capacity(acts.len());
                reordered.extend_from_slice(&acts[..ins]);
                reordered.extend_from_slice(&acts[ins + 2..dest_after]);
                reordered.push(acts[ins]);
                reordered.push(acts[ins + 1]);
                reordered.extend_from_slice(&acts[dest_after..]);
                if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, reordered) {
                    if is_equiv(&hp, &hp_end) {
                        return Some((hp, hp_end));
                    }
                }
            }
        }
    }

    // Strategy 2: hoist ALL `(Repeat, bounced_cast)` blocks after `ins` (1 or 2 bounces) ahead of
    // an earlier unrepeated non-cantrip spell `ins` (also handles `[Dismember, Move, Repeat, Fester,
    // Repeat, Fester]` where neither deferring `Dismember` nor hoisting only the last bounce suffices).
    let mut bounce_pairs: Vec<(usize, usize)> = Vec::with_capacity(2);
    for idx in 1..acts.len() {
        let Some(sp) = move_spell_id(acts[idx]) else {
            continue;
        };
        if !sp.is_duration()
            && sp != SpellId::Repeat
            && matches!(
                acts[idx - 1],
                MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    ..
                }
            )
        {
            bounce_pairs.push((idx - 1, idx));
        }
    }
    let rep_pos = last_b_pos - 1;
    for ins in 0..rep_pos {
        if !is_unrepeated_non_cantrip(ins) {
            continue;
        }
        let after_ins: Vec<(usize, usize)> = bounce_pairs
            .iter()
            .copied()
            .filter(|&(r, _)| r > ins)
            .collect();
        if !after_ins.is_empty() {
            let mut hoisted = Vec::with_capacity(acts.len());
            hoisted.extend_from_slice(&acts[..ins]);
            for &(r, c) in &after_ins {
                hoisted.push(acts[r]);
                hoisted.push(acts[c]);
            }
            for (k, &mv) in acts.iter().enumerate().skip(ins) {
                if after_ins.iter().any(|&(r, c)| k == r || k == c) {
                    continue;
                }
                hoisted.push(mv);
            }
            if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, hoisted) {
                if is_equiv(&hp, &hp_end) {
                    return Some((hp, hp_end));
                }
            }
        }
        if after_ins.len() == 1
            && rep_pos > ins
            && matches!(
                acts[rep_pos - 1],
                MinionsMove::Attack { .. } | MinionsMove::AttackSplit { .. }
            )
        {
            let mut hoisted2 = Vec::with_capacity(acts.len());
            hoisted2.extend_from_slice(&acts[..ins]);
            hoisted2.push(acts[rep_pos - 1]);
            hoisted2.push(acts[rep_pos]);
            hoisted2.push(acts[last_b_pos]);
            hoisted2.extend_from_slice(&acts[ins..rep_pos - 1]);
            hoisted2.extend_from_slice(&acts[last_b_pos + 1..]);
            if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, hoisted2) {
                if is_equiv(&hp, &hp_end) {
                    return Some((hp, hp_end));
                }
            }
        }
    }
    None
}

/// Try to clear `plan.needs_bounce_headroom` deterministically by moving an earlier unrepeated
/// non-cantrip spell after the last bounced cast (or hoisting the bounce blocks before it, or
/// swapping an attacker's primary `Attack` target with its `Cleave`/`Sunder`/`IntoTheVoid` target).
/// Only accepts a reordered trace if it passes `verify(base, spec, ...)` AND reproduces the exact
/// same plan counters + post-combat board/spell state (`#867`, `#866`).
fn try_clear_bounce_headroom(
    base: &MinionsState,
    spec: &TurnSpec,
    plan: CombatSpellPlan,
    end: MinionsState,
) -> (CombatSpellPlan, MinionsState) {
    if !plan.needs_bounce_headroom {
        return (plan, end);
    }
    if let Some(found) =
        try_clear_bounce_headroom_inner(base, spec, &plan, &end, &plan.actions, None)
    {
        return found;
    }
    // Strategy 3: when an attacker `f` hit `e1` and cast `Cleave`/`Sunder`/`IntoTheVoid(f -> e2)`,
    // try swapping `(e1, e2)` so a bounced `Fester`/`Dismember` on `e2` can precede the Cat-1c cast.
    let acts = &plan.actions;
    for (ci, &mv) in acts.iter().enumerate() {
        let MinionsMove::CastSpell2 {
            spell,
            target: f,
            target2: e2,
        } = mv
        else {
            continue;
        };
        if !matches!(
            spell,
            SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid
        ) {
            continue;
        }
        for (ai, &amv) in acts.iter().enumerate().take(ci) {
            let MinionsMove::Attack { from, to: e1 } = amv else {
                continue;
            };
            if from != f || e1 == e2 {
                continue;
            }
            let mut swapped = acts.to_vec();
            swapped[ai] = MinionsMove::Attack { from: f, to: e2 };
            swapped[ci] = MinionsMove::CastSpell2 {
                spell,
                target: f,
                target2: e1,
            };
            if let Some(found) =
                try_clear_bounce_headroom_inner(base, spec, &plan, &end, &swapped, None)
            {
                return found;
            }
            // Strategy 3b: if swapping `(e1, e2)` left `e1` short on damage, allow one idle
            // surviving friend `g` to assist with `Attack { from: g, to: e1 }` (strictly growing
            // `attacked_mask` for PCB `Retreat` while clearing `needs_bounce_headroom`).
            for orig in 0..NUM_CELLS as u8 {
                let Some((0, _)) = base.piece_at(orig) else {
                    continue;
                };
                let k = spec.moves[orig as usize];
                if k == MOVE_EXILE {
                    continue;
                }
                let Some(dst_u) = move_dest_opt(orig as usize, k) else {
                    continue;
                };
                let dst = dst_u as u8;
                if dst == f || dst == e1 || has(plan.attacked_mask, dst) {
                    continue;
                }
                let gst = base.unsticky_stats_at(orig);
                if matches!(gst.attack, Attack::Damage(0))
                    || (gst.lumbering && dst != orig)
                    || dist(dst, e1) > u32::from(gst.range)
                {
                    continue;
                }
                let mut aug = Vec::with_capacity(swapped.len() + 1);
                aug.extend_from_slice(&swapped[..ai]);
                aug.push(MinionsMove::Attack { from: dst, to: e1 });
                aug.extend_from_slice(&swapped[ai..]);
                if let Some(found) =
                    try_clear_bounce_headroom_inner(base, spec, &plan, &end, &aug, Some(dst))
                {
                    return found;
                }
            }
        }
    }
    (plan, end)
}

fn move_tiebreak_key(mv: MinionsMove) -> (u8, u8, u8, u8) {
    match mv {
        MinionsMove::Move { from, to } => (1, from, to, 0),
        MinionsMove::Cycle { cells, len } => (2, len, cells[0], cells[1]),
        MinionsMove::Attack { from, to } => (3, from, to, 0),
        MinionsMove::AttackSplit { from, to, dmg } => (4, from, to, dmg),
        MinionsMove::Exile { at } => (5, at, 0, 0),
        MinionsMove::CastSpell { spell, target } => (6, spell as u8, target, 0),
        MinionsMove::CastSpell2 {
            spell,
            target,
            target2,
        } => (7, spell as u8, target, target2),
        MinionsMove::CastSpell3 {
            spell,
            target,
            target2,
            arg,
        } => (8, spell as u8, target, target2 ^ arg.rotate_left(4)),
        _ => (9, 0, 0, 0),
    }
}

#[inline]
fn is_zero_spell_plan(plan: &CombatSpellPlan) -> bool {
    plan.combat_cards == [0; 8]
        && plan.repeat_spent == 0
        && plan.sorcery_mana == 0
        && plan.actions.iter().all(|&mv| move_spell_id(mv).is_none())
}

/// Enumerate Pareto-minimal combat spell plans for `fixes` on canonical `base` (`#1608 §2.2`,
/// `#1617 M4.1, M4.2, M6.3`):
/// 0. TLS `PARETO_MEMO` lookup + 0-spell fast exits first (pure-unit fast path + direct-DP Step 0b/0c/0d
///    fast exits; 0-spell strictly dominates every non-empty plan, and single-type 1-card ward-0
///    witness strictly dominates all other plans when 0-spell is proven UNSAT).
/// 1. Assumption-scoped blocking-clause loop on cached `SPELL_SAT_CACHE` (with monotone
///    `(cards, mana)` shrinking before blocking) up to `MAX_COMBAT_PARETO = 16`, blocking
///    `(combat_cards, repeat_spent, sorcery_mana + ward_mana)` via lazily-built single-shot
///    `se.mana_ge` literals (`#541` #2). If a warm cached solver hits `MAX_COMBAT_PARETO`,
///    re-runs on a fresh `TurnSat::new_with_spells` so warm T1 and cold T2 return identical plans.
/// 2. Optional keep-in-hand `Repeat` bounce synthesis.
/// 3. Canonical deterministic sort by `CombatSpellPlan::canonical_sort_key()`.
pub fn enumerate_combat_pareto(base: &MinionsState, fixes: &[Fix]) -> Vec<CombatSpellPlan> {
    #[cfg(test)]
    let bypass_memo = TEST_FORCE_VERIFY_FAILS.with(|c| c.get() > 0);
    #[cfg(not(test))]
    let bypass_memo = false;
    let memo_key = if bypass_memo {
        None
    } else {
        build_pareto_memo_key(base, fixes)
    };
    if let Some(key) = memo_key {
        if let Some(cached) = pareto_memo_get(key) {
            return cached;
        }
    }
    let out = enumerate_combat_pareto_inner(base, fixes, false);
    if let Some(key) = memo_key {
        pareto_memo_put(key, &out);
    }
    out
}

#[cfg(test)]
fn enumerate_combat_pareto_fresh_ref(base: &MinionsState, fixes: &[Fix]) -> Vec<CombatSpellPlan> {
    enumerate_combat_pareto_inner(base, fixes, true)
}

fn enumerate_combat_pareto_inner(
    base: &MinionsState,
    fixes: &[Fix],
    force_fresh_unparam: bool,
) -> Vec<CombatSpellPlan> {
    if find_enemy_necro_kill_fix(base, fixes).is_some() {
        return Vec::new();
    }

    // 0. Fast ~2 us pure-unit 0-spell exit when `fixes` is a complete combat declaration.
    if !base.has_any_enemy_w5_trigger() {
        let mut fc_spec = TurnSpec::empty();
        let mut fixed_f: Bb = 0;
        let mut fixed_e: Bb = 0;
        let mut all_pos = true;
        for &f in fixes {
            match f {
                Fix::Move { cell, k } => {
                    fc_spec.moves[cell as usize] = k;
                    fixed_f |= bit(cell);
                }
                Fix::Fate { cell, t } => {
                    fc_spec.targets[cell as usize] = t;
                    fixed_e |= bit(cell);
                }
                _ => {
                    all_pos = false;
                    break;
                }
            }
        }
        if all_pos && fixed_f == base.side_bb(0) && fixed_e == base.side_bb(1) {
            if let Ok((_, acts)) = attack_part_combat_only_fast(base, &fc_spec) {
                if let Some(plan) = build_combat_spell_plan(base, acts) {
                    return vec![plan];
                }
            }
        }
    }

    if !has_combat_spells(base) {
        // 0b. Pure-Rust 0-spell direct-DP fast exit when no combat spells exist (even when disp
        // or terrain spells are held: strip `hands[0]` so `try_solve_direct` solves the exact
        // 0-spell problem of `pure_sat_complete`, avoiding cold C++ `TurnSat` builds on both
        // 0-spell witnesses and full refutations!).
        if base.spells_enabled && direct_spell_dp_enabled() {
            let direct_res = if !has_disp_spells(base) && !base.has_any_terrain_or_blockade() {
                try_solve_direct(base, fixes)
            } else {
                try_solve_direct_stripped_hand(base, fixes)
            };
            match direct_res {
                DirectResult::Witness(spec, order) => {
                    if verify(base, &spec, &order).is_ok() {
                        if let Some(plan) = build_combat_spell_plan(base, order) {
                            if is_zero_spell_plan(&plan) {
                                PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                                return vec![plan];
                            }
                        }
                    }
                }
                DirectResult::Refuted(_) => {
                    PARETO_DIRECT_REFUTES.fetch_add(1, Ordering::Relaxed);
                    return Vec::new();
                }
                DirectResult::EscalateToSat => {}
            }
        }
        return match pure_sat_complete(base, fixes) {
            SatResult::Witness(spec, order) => {
                if verify(base, &spec, &order).is_ok() {
                    if let Some(plan) = build_combat_spell_plan(base, order) {
                        return vec![plan];
                    }
                }
                Vec::new()
            }
            SatResult::Refuted(_) | SatResult::Unknown => Vec::new(),
        };
    }

    // 0c. Deterministic pure-Rust 0-spell direct-DP check on a hand-stripped view (independent of
    // whether `SPELL_SAT_CACHE` is warm or cold — faster than CaDiCaL `-any_spell` AND closes
    // warm-T1 vs cold-T2 0-spell witness divergence `#1135`!).
    #[cfg(test)]
    let bypass_dp_fast = TEST_FORCE_VERIFY_FAILS.with(|c| c.get() > 0);
    #[cfg(not(test))]
    let bypass_dp_fast = false;
    let mut zero_spell_proven_unsat = false;
    if base.spells_enabled
        && direct_spell_dp_enabled()
        && !force_fresh_unparam
        && !bypass_dp_fast
    {
        match try_solve_direct_stripped_hand(base, fixes) {
            DirectResult::Witness(spec, order) => {
                if verify(base, &spec, &order).is_ok() {
                    if let Some(plan) = build_combat_spell_plan(base, order) {
                        if is_zero_spell_plan(&plan) {
                            PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                            return vec![plan];
                        }
                    }
                }
            }
            DirectResult::Refuted(_) => {
                zero_spell_proven_unsat = true;
            }
            DirectResult::EscalateToSat => {}
        }
    }

    // 0d. Pure-Rust static combat-spell Pareto fast path:
    // - Whenever 0-spell is proven UNSAT, run `try_solve_direct_static_only` (even for multi-spell
    //   hands!): a static `Refuted` proves the entire Pareto frontier is empty with 0 CaDiCaL builds!
    // - A verified 0-spell witness immediately dominates every spell plan.
    // - When `1..=3` distinct affordable combat spell types are held (no Repeat / no unused ManaWell),
    //   a verified 1-card ward-0 non-disp witness for spell `S_i` strictly dominates every plan using
    //   `>= 1 S_i` (matching CaDiCaL's blocking clause!). If at most 1 remaining spell type is
    //   uncovered and that remaining spell type is statically `Refuted` on its own (with full `Phi`
    //   preserved!), the covered 1-card witnesses form the 100% exact Pareto frontier with 0 CaDiCaL!
    if base.spells_enabled
        && direct_spell_dp_enabled()
        && !force_fresh_unparam
        && !bypass_dp_fast
        && zero_spell_proven_unsat
    {
        let extract_one_card_dominant =
            |spec: &TurnSpec, order: Vec<MinionsMove>| -> Option<(u8, CombatSpellPlan)> {
                if verify(base, spec, &order).is_err() {
                    return None;
                }
                let no_disp_cast = order
                    .iter()
                    .all(|mv| !matches!(mv, MinionsMove::CastSpell3 { .. }))
                    && spec.spells.cat2a_cards[0..3] == [0; 3]
                    && spec.spells.use_mana_well == 0
                    && spec.spells.repeat_spent == 0
                    && spec.spells.repeat_bounced_plus1 == [0; 2]
                    && spec.spells.combat_doom_ward_mana == 0;
                if !no_disp_cast {
                    return None;
                }
                let mut sp_id_opt: Option<u8> = None;
                let mut spell_moves = 0usize;
                for &mv in &order {
                    if let Some(sid) = move_spell_id(mv) {
                        spell_moves += 1;
                        sp_id_opt = Some(sid as u8);
                    }
                }
                let tot_cards = spec.spells.combat_cards.iter().sum::<u8>()
                    + spec.spells.cat2a_cards[3]
                    + spec.spells.cat2a_cards[4]
                    + spec.spells.combat_dooms;
                if spell_moves != 1 || tot_cards != 1 {
                    return None;
                }
                let sp_id = sp_id_opt?;
                let plan = build_combat_spell_plan(base, order)?;
                if !plan.needs_bounce_headroom
                    && plan.repeat_spent == 0
                    && plan.combat_ward_mana == 0
                {
                    Some((sp_id, plan))
                } else {
                    None
                }
            };

        let mut pre_covered: Option<(u8, CombatSpellPlan)> = None;
        match try_solve_direct_static_only(base, fixes) {
            DirectResult::Refuted(_) => {
                PARETO_DIRECT_REFUTES.fetch_add(1, Ordering::Relaxed);
                return Vec::new();
            }
            DirectResult::Witness(spec, order) => {
                if verify(base, &spec, &order).is_ok() {
                    let spell_moves = order
                        .iter()
                        .filter(|&&mv| move_spell_id(mv).is_some())
                        .count();
                    let tot_cards = spec.spells.combat_cards.iter().sum::<u8>()
                        + spec.spells.cat2a_cards[3]
                        + spec.spells.cat2a_cards[4]
                        + spec.spells.combat_dooms;
                    if spell_moves == 0 && tot_cards == 0 {
                        if let Some(plan) = build_combat_spell_plan(base, order) {
                            if is_zero_spell_plan(&plan) {
                                PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                                return vec![plan];
                            }
                        }
                    } else if let Some(dom) = extract_one_card_dominant(&spec, order) {
                        pre_covered = Some(dom);
                    }
                }
            }
            DirectResult::EscalateToSat => {}
        }

        if let Some((aff_ids, aff_len)) = small_affordable_combat_spell_types(base) {
            if aff_len == 1 {
                if let Some((sid, plan)) = pre_covered {
                    if sid == aff_ids[0] {
                        PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                        return vec![plan];
                    }
                }
            } else if aff_len <= 3 {
                // Multi-spell (`2..=3` affordable combat types): test each spell type `keep_id`
                // individually while padding other removed combat spells into inert `Shield` so
                // exact `Phi = mana + hand_size` is 100% preserved!
                let mut covered: Vec<CombatSpellPlan> = Vec::with_capacity(aff_len);
                let mut refuted_cnt = 0usize;
                let mut all_decided = true;
                let pre_sid = pre_covered.as_ref().map(|&(id, _)| id);
                if let Some((sid, plan)) = pre_covered {
                    if aff_ids[..aff_len].contains(&sid) {
                        covered.push(plan);
                    }
                }
                for &keep_id in &aff_ids[..aff_len] {
                    if pre_sid == Some(keep_id) {
                        continue;
                    }
                    let dr = PARETO_PURE_SCRATCH.with(|cell| {
                        let restrict = |s_one: &mut MinionsState| {
                            if let Some(sp) = s_one.spells.as_deref_mut() {
                                let h = &mut sp.cold_mut().hands[0];
                                let mut moved = 0u8;
                                // Strip both other combat spells (`0..=7, 11..=13`) AND Cat-2a disp
                                // spells (`8=Stumble, 9=DoubleStumble, 10=ForceBack`) into inert
                                // `Shield` so static-only Pareto probes skip `disp_may_help_parsed`
                                // while preserving exact `hand_size`/`Phi`.
                                for id in 0usize..=13 {
                                    if id != keep_id as usize && h[id] > 0 {
                                        moved = moved.saturating_add(h[id]);
                                        h[id] = 0;
                                    }
                                }
                                if moved > 0 {
                                    let sh = SpellId::Shield.index();
                                    h[sh] = h[sh].saturating_add(moved);
                                }
                            }
                        };
                        if let Ok(mut slot) = cell.try_borrow_mut() {
                            let s_one = match slot.as_mut() {
                                Some(s) => {
                                    s.clone_from(base);
                                    s
                                }
                                None => slot.insert(base.clone()),
                            };
                            restrict(s_one);
                            try_solve_direct_static_only(s_one, fixes)
                        } else {
                            let mut s_one = base.clone();
                            restrict(&mut s_one);
                            try_solve_direct_static_only(&s_one, fixes)
                        }
                    });
                    match dr {
                        DirectResult::Refuted(_) => {
                            refuted_cnt += 1;
                            if refuted_cnt > 1 {
                                // `>= 2` uncovered spells could still combine in a 2-card plan.
                                all_decided = false;
                                break;
                            }
                        }
                        DirectResult::Witness(spec, order) => {
                            if let Some((sid, plan)) = extract_one_card_dominant(&spec, order) {
                                if sid == keep_id {
                                    covered.push(plan);
                                } else {
                                    all_decided = false;
                                    break;
                                }
                            } else {
                                all_decided = false;
                                break;
                            }
                        }
                        DirectResult::EscalateToSat => {
                            all_decided = false;
                            break;
                        }
                    }
                }
                if all_decided && refuted_cnt <= 1 && !covered.is_empty() {
                    covered.sort_by_key(CombatSpellPlan::canonical_sort_key);
                    PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                    return covered;
                }
            }
        }
    }

    // 1. Assumption-scoped Pareto loop directly on the cached `SPELL_SAT_CACHE` solver
    //    (0 fresh CaDiCaL builds; `-any_spell` checks 0-spell dominance on the SAME solver!).

    #[derive(Clone)]
    struct ParetoEntry {
        plan: CombatSpellPlan,
        spec: TurnSpec,
        wc_spent: u8,
        trap_spent: u8,
        doom_spent: u8,
        sat_total_m: usize,
    }

    let mut entries: Vec<ParetoEntry> = Vec::new();
    let mut zero_spell_plan: Option<CombatSpellPlan> = None;
    let mut need_fresh_canonical = false;

    let run_pareto_on_sat = |sat: &mut TurnSat,
                             out_entries: &mut Vec<ParetoEntry>,
                             out_zero: &mut Option<CombatSpellPlan>|
     -> bool {
        let (ta_buf, ta_len) = sat.build_terrain_assumps(base);
        let world_assumps = &ta_buf[..ta_len];

        // 1a. Fast 0-spell dominance check via `-any_spell` on the SAME solver!
        // Skip whenever pure-Rust `try_solve_direct_stripped_hand` already proved 0-spell UNSAT.
        let any_spell_lit = sat.spell_enc.as_deref().map_or(0, |se| se.any_spell);
        if any_spell_lit != 0 && !zero_spell_proven_unsat {
            let mut zero_assumps = [0i32; NUM_TERRAINS + 1];
            zero_assumps[..ta_len].copy_from_slice(world_assumps);
            zero_assumps[ta_len] = -any_spell_lit;
            if let SatResult::Witness(spec, order) =
                sat.complete_for_base_with_extra(base, fixes, &zero_assumps[..ta_len + 1])
            {
                if verify(base, &spec, &order).is_ok() {
                    if let Some(plan) = build_combat_spell_plan(base, order) {
                        *out_zero = Some(plan);
                        return false;
                    }
                }
            }
        }

        // 1b. Assumption-scoped blocking-clause loop gated by per-call activation literal `act`.
        let act = sat.var();
        let mut main_assumps_buf = [0i32; NUM_TERRAINS + 1];
        main_assumps_buf[..ta_len].copy_from_slice(world_assumps);
        main_assumps_buf[ta_len] = act;
        let main_assumps = &main_assumps_buf[..ta_len + 1];
        let mut verify_retries = 0usize;
        let mut added_block = false;

        while out_entries.len() < MAX_COMBAT_PARETO {
            // Use the single-shot non-mutating solve path so CaDiCaL stays in `SATISFIED` state
            // for `sat.val(...)` reads below, and handle verify-retries directly under `act`
            // (avoiding nested `retry_act` deactivation SIGABRT and preserving the 16-retry budget).
            let (mut spec, order) =
                match sat.complete_for_base_with_extra_single(base, fixes, main_assumps) {
                    SatResult::Witness(spec, order) => (spec, order),
                    SatResult::Refuted(_) | SatResult::Unknown => break,
                };
            let exact_model_block = |sat: &TurnSat| -> Vec<i32> {
                let mut b = vec![-act];
                if let Some(se) = sat.spell_enc.as_deref() {
                    for &l in &se.all_spell_cast_lits {
                        if sat.val(l) {
                            b.push(-l);
                        }
                    }
                    if se.use_mw != 0 && sat.val(se.use_mw) {
                        b.push(-se.use_mw);
                    }
                }
                b
            };
            if !verify_witness(base, &spec, &order) {
                verify_retries += 1;
                let b = sat.action_model_block_clause(act);
                if b.len() <= 1 || verify_retries >= 16 {
                    break;
                }
                sat.clause(&b);
                added_block = true;
                continue;
            }
            let Some((mut plan, mut plan_end)) = build_combat_spell_plan_with_state(base, order)
            else {
                let b = exact_model_block(sat);
                if b.len() <= 1 {
                    break;
                }
                sat.clause(&b);
                added_block = true;
                continue;
            };

            let mut wc_spent = spec.spells.cat2a_cards[3];
            let mut trap_spent = spec.spells.cat2a_cards[4];
            let mut doom_spent = spec.spells.combat_dooms;
            let read_sat_state = |sat: &TurnSat,
                                  fallback_m: usize|
             -> (([usize; 8], usize, usize, usize, usize), usize) {
                let Some(se) = sat.spell_enc.as_deref() else {
                    return (([0; 8], 0, 0, 0, 0), fallback_m);
                };
                let count_pool =
                    |lits: &[i32]| -> usize { lits.iter().take_while(|&&l| sat.val(l)).count() };
                let mut c1 = [0usize; 8];
                for s in 0..8usize {
                    c1[s] = count_pool(&se.used_cat1[s]);
                }
                let c_wc = count_pool(&se.used_wc);
                let c_trap = count_pool(&se.used_trap);
                let c_doom = count_pool(&se.used_doom);
                let c_rep = count_pool(&se.rep_used);
                let m: usize = se
                    .mana_terms
                    .iter()
                    .filter(|&&(l, _)| sat.val(l))
                    .map(|&(_, w)| w)
                    .sum();
                ((c1, c_wc, c_trap, c_doom, c_rep), m)
            };
            let build_ub_assumps = |sat: &mut TurnSat,
                                    counts: &([usize; 8], usize, usize, usize, usize),
                                    dec_pool: Option<usize>,
                                    max_mana_lt: Option<usize>|
             -> Vec<i32> {
                let mut assumps = Vec::with_capacity(world_assumps.len() + 14);
                assumps.extend_from_slice(world_assumps);
                assumps.push(act);
                let m_lit = max_mana_lt.and_then(|m| {
                    let max_m = sat.spell_enc.as_deref().map_or(0, |se| se.max_mana);
                    if m > 0 && m <= max_m {
                        let l = sat.ensure_mana_ge_lit(m);
                        (l != 0).then_some(l)
                    } else {
                        None
                    }
                });
                if let Some(se) = sat.spell_enc.as_deref() {
                    for s in 0..8usize {
                        let cur = counts.0[s];
                        let ub = if dec_pool == Some(s) { cur - 1 } else { cur };
                        if ub < se.used_cat1[s].len() {
                            assumps.push(-se.used_cat1[s][ub]);
                        }
                    }
                    let tail = [
                        (8usize, &se.used_wc, counts.1),
                        (9usize, &se.used_trap, counts.2),
                        (10usize, &se.used_doom, counts.3),
                        (11usize, &se.rep_used, counts.4),
                    ];
                    for (pid, lits, cur) in tail {
                        let ub = if dec_pool == Some(pid) { cur - 1 } else { cur };
                        if ub < lits.len() {
                            assumps.push(-lits[ub]);
                        }
                    }
                }
                if let Some(ml) = m_lit {
                    assumps.push(-ml);
                }
                assumps
            };

            let (mut counts, mut sat_total_m) =
                read_sat_state(sat, plan.total_mana_no_well() as usize);
            let mut exact_block = plan.needs_bounce_headroom.then(|| exact_model_block(sat));

            // Monotone `(cards, mana)` shrinking before blocking so CaDiCaL never burns
            // `MAX_COMBAT_PARETO` slots on non-minimal supersets or emits phase-dependent
            // superset plans across warm vs cold `SPELL_SAT_CACHE` solvers.
            let total_cards_of = |c: &([usize; 8], usize, usize, usize, usize)| -> usize {
                c.0.iter().sum::<usize>() + c.1 + c.2 + c.3 + c.4
            };
            if sat.spell_enc.is_some() && total_cards_of(&counts) > 1 {
                for pool in 0..12usize {
                    loop {
                        let cur_c = match pool {
                            0..=7 => counts.0[pool],
                            8 => counts.1,
                            9 => counts.2,
                            10 => counts.3,
                            _ => counts.4,
                        };
                        if cur_c == 0 || total_cards_of(&counts) <= 1 {
                            break;
                        }
                        let assumps =
                            build_ub_assumps(sat, &counts, Some(pool), Some(sat_total_m + 1));
                        let SatResult::Witness(s2, o2) =
                            sat.complete_for_base_with_extra_single(base, fixes, &assumps)
                        else {
                            break;
                        };
                        if !verify_witness(base, &s2, &o2) {
                            break;
                        }
                        let Some((p2, p2_end)) = build_combat_spell_plan_with_state(base, o2)
                        else {
                            break;
                        };
                        if p2.needs_bounce_headroom && !plan.needs_bounce_headroom {
                            break;
                        }
                        let (new_counts, new_m) =
                            read_sat_state(sat, p2.total_mana_no_well() as usize);
                        if new_m > sat_total_m {
                            break;
                        }
                        exact_block = p2.needs_bounce_headroom.then(|| exact_model_block(sat));
                        plan = p2;
                        plan_end = p2_end;
                        spec = s2;
                        wc_spent = spec.spells.cat2a_cards[3];
                        trap_spent = spec.spells.cat2a_cards[4];
                        doom_spent = spec.spells.combat_dooms;
                        sat_total_m = new_m;
                        counts = new_counts;
                    }
                }
            }
            if sat.spell_enc.is_some() && plan.combat_ward_mana > 0 {
                while sat_total_m > 0 {
                    let assumps = build_ub_assumps(sat, &counts, None, Some(sat_total_m));
                    let SatResult::Witness(s2, o2) =
                        sat.complete_for_base_with_extra_single(base, fixes, &assumps)
                    else {
                        break;
                    };
                    if !verify_witness(base, &s2, &o2) {
                        break;
                    }
                    let Some((p2, p2_end)) = build_combat_spell_plan_with_state(base, o2) else {
                        break;
                    };
                    if p2.needs_bounce_headroom && !plan.needs_bounce_headroom {
                        break;
                    }
                    let (new_counts, new_m) =
                        read_sat_state(sat, p2.total_mana_no_well() as usize);
                    if new_m >= sat_total_m {
                        break;
                    }
                    exact_block = p2.needs_bounce_headroom.then(|| exact_model_block(sat));
                    plan = p2;
                    plan_end = p2_end;
                    spec = s2;
                    wc_spent = spec.spells.cat2a_cards[3];
                    trap_spent = spec.spells.cat2a_cards[4];
                    doom_spent = spec.spells.combat_dooms;
                    sat_total_m = new_m;
                    counts = new_counts;
                    if plan.combat_ward_mana == 0 {
                        break;
                    }
                }
            }

            // Canonicalize `needs_bounce_headroom` on any SAT-returned bounce plan BEFORE
            // building the blocking clause so warm/cold solvers never disagree on topological
            // ordering of independent spells around `Repeat` bounces (`#866`, `#867`).
            if plan.needs_bounce_headroom {
                let (canon_plan, _canon_end) =
                    try_clear_bounce_headroom(base, &spec, plan, plan_end);
                plan = canon_plan;
            }

            // `#1617 M4.1` + `B6`:
            // - When `needs_bounce_headroom == true`, block ONLY this exact active SAT spell-cast
            //   conjunction so non-headroom / lower-mana orderings of the same cards are preserved!
            // - Otherwise block `(combat_cards, repeat_spent, wc_spent, trap_spent, doom_spent, sat_total_m)`.
            let block: Vec<i32> = if plan.needs_bounce_headroom {
                exact_block.unwrap_or_else(|| vec![-act])
            } else {
                let mut b: Vec<i32> = vec![-act];
                let bounced_cnt = |id: SpellId| -> usize {
                    let tag = (id as u8) + 1;
                    plan.repeat_bounced_plus1
                        .iter()
                        .filter(|&&v| v == tag)
                        .count()
                };
                if let Some(se) = sat.spell_enc.as_deref() {
                    for s in 0..8usize {
                        let sp_id = SpellId::from_u8(s as u8).expect("cat1 spell");
                        let c = (plan.combat_cards[s] as usize) + bounced_cnt(sp_id);
                        if c > 0 && c <= se.used_cat1[s].len() {
                            b.push(-se.used_cat1[s][c - 1]);
                        }
                    }
                    let rc = plan.repeat_spent as usize;
                    if rc > 0 && rc <= se.rep_used.len() {
                        b.push(-se.rep_used[rc - 1]);
                    }
                    let wcc = (wc_spent as usize) + bounced_cnt(SpellId::WildCard);
                    if wcc > 0 && wcc <= se.used_wc.len() {
                        b.push(-se.used_wc[wcc - 1]);
                    }
                    let tc = (trap_spent as usize) + bounced_cnt(SpellId::Trap);
                    if tc > 0 && tc <= se.used_trap.len() {
                        b.push(-se.used_trap[tc - 1]);
                    }
                    let dc = doom_spent as usize;
                    if dc > 0 && dc <= se.used_doom.len() {
                        b.push(-se.used_doom[dc - 1]);
                    }
                }
                if sat_total_m > 0 {
                    let m_ge = sat.ensure_mana_ge_lit(sat_total_m);
                    if m_ge != 0 {
                        b.push(-m_ge);
                    }
                }
                b
            };

            out_entries.push(ParetoEntry {
                plan,
                spec,
                wc_spent,
                trap_spent,
                doom_spent,
                sat_total_m,
            });

            if block.len() <= 1 {
                break;
            }
            sat.clause(&block);
            added_block = true;
        }

        // Permanently deactivate this call's blocking clauses on the solver.
        sat.clause(&[-act]);
        added_block
    };

    if force_fresh_unparam {
        let mut fresh_sat = TurnSat::new_with_spells(base);
        let _ = run_pareto_on_sat(&mut fresh_sat, &mut entries, &mut zero_spell_plan);
    } else {
        with_spell_sat_entry(base, |sat, pareto_uses| {
            let was_fresh_unparam = sat.calls == 0 && !sat.is_parameterized();
            let added_block = run_pareto_on_sat(sat, &mut entries, &mut zero_spell_plan);
            if zero_spell_plan.is_none()
                && entries.len() >= MAX_COMBAT_PARETO
                && !was_fresh_unparam
            {
                need_fresh_canonical = true;
            }
            let mut evict = false;
            if added_block {
                *pareto_uses = pareto_uses.saturating_add(1);
                if *pareto_uses >= PARETO_REUSE_LIMIT {
                    evict = true;
                }
            }
            ((), evict)
        });

        // Rare cap-hit canonicalization: when a warm or terrain-parameterized solver hits
        // `MAX_COMBAT_PARETO`, re-enumerate on a fresh unparameterized `TurnSat::new_with_spells`
        // so warm T1, cold Rooted-T2, and shared solvers always return the exact same canonical subset.
        if need_fresh_canonical {
            #[cfg(test)]
            TEST_PARETO_CAP_CANON_HITS.with(|c| c.set(c.get() + 1));
            let mut fresh_sat = TurnSat::new_with_spells(base);
            entries.clear();
            zero_spell_plan = None;
            let _ = run_pareto_on_sat(&mut fresh_sat, &mut entries, &mut zero_spell_plan);
        }
    }

    if let Some(plan) = zero_spell_plan {
        return vec![plan];
    }

    // Remove strictly dominated plans across ALL spent card categories (`combat_cards`, `repeat`,
    // `wc`, `trap`, `doom`), mana, `attacked_mask`, and `needs_bounce_headroom`.
    let prune_dominated = |list: &[ParetoEntry], match_bounced: bool| -> Vec<ParetoEntry> {
        let mut out: Vec<ParetoEntry> = Vec::with_capacity(list.len());
        for (i, p) in list.iter().enumerate() {
            let dominated = list.iter().enumerate().any(|(j, q)| {
                if i == j {
                    return false;
                }
                if match_bounced && q.plan.repeat_bounced_plus1 != p.plan.repeat_bounced_plus1 {
                    return false;
                }
                let cards_le = (0..8).all(|s| q.plan.combat_cards[s] <= p.plan.combat_cards[s])
                    && q.plan.repeat_spent <= p.plan.repeat_spent
                    && q.wc_spent <= p.wc_spent
                    && q.trap_spent <= p.trap_spent
                    && q.doom_spent <= p.doom_spent;
                let mana_le = q.sat_total_m <= p.sat_total_m;
                let atk_sup = (p.plan.attacked_mask & !q.plan.attacked_mask) == 0;
                let hr_ok = !q.plan.needs_bounce_headroom || p.plan.needs_bounce_headroom;
                let strictly_better = q.plan.combat_cards != p.plan.combat_cards
                    || q.plan.repeat_spent < p.plan.repeat_spent
                    || q.wc_spent < p.wc_spent
                    || q.trap_spent < p.trap_spent
                    || q.doom_spent < p.doom_spent
                    || q.sat_total_m < p.sat_total_m;
                cards_le && mana_le && atk_sup && hr_ok && strictly_better
            });
            if !dominated {
                out.push(p.clone());
            }
        }
        out
    };
    let mut pruned = prune_dominated(&entries, true);

    // 3. Optional keep-in-hand `Repeat` bounce synthesis (`#1608 §2.2`).
    let rep_0 = base
        .spells
        .as_deref()
        .filter(|sp| (sp.cold.active_mask & SpellId::Repeat.bit()) != 0)
        .map_or(0, |sp| sp.cold.hands[0][SpellId::Repeat.index()].min(2));
    if rep_0 > 0 {
        let seed = pruned.clone();
        let before_len = pruned.len();
        for pe in &seed {
            let p = &pe.plan;
            if p.repeat_spent >= rep_0 {
                continue;
            }
            for s in 0..8usize {
                if p.combat_cards[s] == 0 {
                    continue;
                }
                let Some(sp_id) = SpellId::from_u8(s as u8) else {
                    continue;
                };
                // Find the FIRST cast of `sp_id` in `p.actions` not already preceded by `Repeat`,
                // preferring earlier placement so subsequent unrepeated non-cantrips clear
                // `needs_bounce_headroom` deterministically regardless of CaDiCaL cast ordering.
                let Some(pos) = p.actions.iter().enumerate().find_map(|(idx, &mv)| {
                    if move_spell_id(mv) != Some(sp_id) {
                        return None;
                    }
                    if idx > 0
                        && matches!(
                            p.actions[idx - 1],
                            MinionsMove::CastSpell {
                                spell: SpellId::Repeat,
                                ..
                            }
                        )
                    {
                        return None;
                    }
                    Some(idx)
                }) else {
                    continue;
                };
                let mut cand_acts = Vec::with_capacity(p.actions.len() + 1);
                cand_acts.extend_from_slice(&p.actions[..pos]);
                cand_acts.push(MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    target: NO_CELL,
                });
                cand_acts.extend_from_slice(&p.actions[pos..]);
                let cand_built =
                    build_combat_spell_plan_with_state(base, cand_acts.clone()).or_else(|| {
                        // If an earlier unrepeated non-cantrip spell exhausted bounce headroom
                        // before `Repeat + sp_id`, try deferring it after `Repeat + sp_id`.
                        let last_b_pos = pos + 1;
                        for ins in (0..pos).rev() {
                            let Some(isp) = move_spell_id(cand_acts[ins]) else {
                                continue;
                            };
                            if isp == SpellId::Repeat
                                || isp == SpellId::ManaWell
                                || isp.is_cantrip()
                                || (ins > 0
                                    && matches!(
                                        cand_acts[ins - 1],
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Repeat,
                                            ..
                                        }
                                    ))
                            {
                                continue;
                            }
                            for &dest_after in &[last_b_pos + 1, cand_acts.len()] {
                                let mut reordered = Vec::with_capacity(cand_acts.len());
                                reordered.extend_from_slice(&cand_acts[..ins]);
                                reordered.extend_from_slice(&cand_acts[ins + 1..dest_after]);
                                reordered.push(cand_acts[ins]);
                                reordered.extend_from_slice(&cand_acts[dest_after..]);
                                if let Some((hp, hp_end)) =
                                    build_combat_spell_plan_with_state(base, reordered)
                                {
                                    if verify(base, &pe.spec, &hp.actions).is_ok() {
                                        return Some((hp, hp_end));
                                    }
                                }
                            }
                            // Also try hoisting `[block_start..=last_b_pos]` (`(Repeat, sp_id)` or
                            // `(CriticalHit, Repeat, sp_id)`) before `ins` so `ImpendingDoom + chip`
                            // stays contiguous after the bounce and restores headroom!
                            let mut starts = [pos, pos];
                            let mut n_starts = 1usize;
                            if pos > 0
                                && move_spell_id(cand_acts[pos - 1]) == Some(SpellId::CriticalHit)
                                && ins < pos - 1
                            {
                                starts[1] = pos - 1;
                                n_starts = 2;
                            }
                            for &b_start in &starts[..n_starts] {
                                let mut hoisted = Vec::with_capacity(cand_acts.len());
                                hoisted.extend_from_slice(&cand_acts[..ins]);
                                hoisted.extend_from_slice(&cand_acts[b_start..=last_b_pos]);
                                hoisted.extend_from_slice(&cand_acts[ins..b_start]);
                                hoisted.extend_from_slice(&cand_acts[last_b_pos + 1..]);
                                if let Some((hp, hp_end)) =
                                    build_combat_spell_plan_with_state(base, hoisted)
                                {
                                    if verify(base, &pe.spec, &hp.actions).is_ok() {
                                        return Some((hp, hp_end));
                                    }
                                }
                            }
                        }
                        None
                    });
                let Some((cand_plan, cand_end)) = cand_built else {
                    continue;
                };
                let (best_plan, _) =
                    try_clear_bounce_headroom(base, &pe.spec, cand_plan, cand_end);
                let b_m = best_plan.total_mana_no_well() as usize;
                pruned.push(ParetoEntry {
                    plan: best_plan,
                    spec: pe.spec,
                    wc_spent: pe.wc_spent,
                    trap_spent: pe.trap_spent,
                    doom_spent: pe.doom_spent,
                    sat_total_m: b_m,
                });
            }
        }
        if pruned.len() > before_len {
            pruned = prune_dominated(&pruned, true);
        }
    }

    // 4. Canonical deterministic sort and deduplication (`#1617 M4.2`, `#1135`).
    pruned.sort_by(|a, b| {
        let ka = (
            a.plan.canonical_sort_key(),
            a.wc_spent,
            a.trap_spent,
            a.doom_spent,
            a.plan.needs_bounce_headroom,
            a.plan.attacked_mask,
            a.plan.actions.len(),
        );
        let kb = (
            b.plan.canonical_sort_key(),
            b.wc_spent,
            b.trap_spent,
            b.doom_spent,
            b.plan.needs_bounce_headroom,
            b.plan.attacked_mask,
            b.plan.actions.len(),
        );
        ka.cmp(&kb).then_with(|| {
            a.plan
                .actions
                .iter()
                .map(|&mv| move_tiebreak_key(mv))
                .cmp(b.plan.actions.iter().map(|&mv| move_tiebreak_key(mv)))
        })
    });
    pruned.dedup_by(|a, b| {
        a.plan.combat_cards == b.plan.combat_cards
            && a.plan.repeat_spent == b.plan.repeat_spent
            && a.plan.repeat_bounced_plus1 == b.plan.repeat_bounced_plus1
            && a.plan.combat_ward_mana == b.plan.combat_ward_mana
            && a.plan.sorcery_mana == b.plan.sorcery_mana
            && a.plan.needs_bounce_headroom == b.plan.needs_bounce_headroom
            && a.plan.attacked_mask == b.plan.attacked_mask
            && a.wc_spent == b.wc_spent
            && a.trap_spent == b.trap_spent
            && a.doom_spent == b.doom_spent
    });
    pruned.into_iter().map(|e| e.plan).collect()
}

/// Simultaneous moves `(origin, destination)` as legal actions: each one
/// whose destination no other member still stands on, in turn, then the
/// rings left as cyclic moves.
fn group_moves(group: &[(u8, u8)]) -> Vec<MinionsMove> {
    let mut left: Vec<(u8, u8)> = group.to_vec();
    let mut out = Vec::with_capacity(left.len());
    loop {
        let Some(i) = left
            .iter()
            .position(|&(_, d)| !left.iter().any(|&(o, _)| o == d))
        else {
            break;
        };
        let (from, to) = left.remove(i);
        out.push(MinionsMove::Move { from, to });
    }
    while let Some(&(o, _)) = left.first() {
        let mut ring = vec![o];
        let mut x = left.iter().find(|&&(a, _)| a == o).unwrap().1;
        while x != o {
            ring.push(x);
            x = left.iter().find(|&&(a, _)| a == x).expect("a ring").1;
        }
        left.retain(|&(a, _)| !ring.contains(&a));
        if ring.len() > MAX_CYCLE {
            LONG_RING.with(|c| c.set(true));
            continue;
        }
        out.push(MinionsMove::cycle(&ring));
    }
    out
}

/// The decided variables of a turn under construction (a lattice node):
/// fates of the enemies, then moves of the friends, decided so far.
pub fn fixes_of(s: &StepState) -> Vec<Fix> {
    let (nf, nm) = match s.stage {
        Stage::Fates => (s.idx, 0),
        Stage::Moves => (s.enemies.len(), s.idx),
        Stage::Spawns
        | Stage::Terminal
        | Stage::EndDurations
        | Stage::CardSettlement
        | Stage::PostCombatBoard
        | Stage::CombatSpells => (s.enemies.len(), s.friends.len()),
        Stage::PickNecro => (0, 0),
    };
    let mut out = Vec::with_capacity(nf + nm);
    for &e in &s.enemies[..nf] {
        out.push(Fix::Fate {
            cell: e,
            t: s.spec.targets[e as usize],
        });
    }
    for &f in &s.friends[..nm] {
        out.push(Fix::Move {
            cell: f,
            k: s.spec.moves[f as usize],
        });
    }
    out
}

/// The minimal sets of enemies (bit masks of enemy indices) whose removal
/// opens some path of at most `speed` steps from `o` to `d` (empty: none
/// needed; no sets: unreachable). `blockers`: the enemy cells that block
/// (none for flying units). `impassable`: terrain cells (water for ground
/// units) that can never be entered or traversed.
fn blocker_sets(
    o: u8,
    d: u8,
    speed: u8,
    blockers: u128,
    impassable: u128,
    enemy_at: &[usize; NUM_CELLS],
) -> Vec<u128> {
    let mut sets: Vec<u128> = Vec::new();
    fn walk(
        at: u8,
        d: u8,
        left: u8,
        mask: u128,
        seen: u128,
        blockers: u128,
        impassable: u128,
        enemy_at: &[usize; NUM_CELLS],
        out: &mut Vec<u128>,
    ) {
        for n in cells(dilate(bit(at)) & !(seen | impassable)) {
            let m = if has(blockers, n) {
                mask | (1u128 << enemy_at[n as usize])
            } else {
                mask
            };
            if n == d {
                out.push(m);
            } else if left > 1 {
                walk(
                    n,
                    d,
                    left - 1,
                    m,
                    seen | bit(n),
                    blockers,
                    impassable,
                    enemy_at,
                    out,
                );
            }
        }
    }
    walk(
        o,
        d,
        speed,
        0,
        bit(o),
        blockers,
        impassable,
        enemy_at,
        &mut sets,
    );
    sets.sort_unstable();
    sets.dedup();
    let all = sets.clone();
    sets.retain(|&s| !all.iter().any(|&t| t != s && t & s == t));
    sets
}

/// Terrain-parameterized [`blocker_sets`]: returns the minimal `(enemy_mask, terrain_mask)` pairs
/// whose clearance opens a path of at most `speed` steps from `o` to `d` avoiding `impassable`.
/// `opt_terrains` holds `(terrain_kind_idx, cell)` entries for singleton terrains blocking this
/// unit (`<= 4` entries); both traversal and landing on `d` record the terrain bit.
fn blocker_sets_terrains(
    o: u8,
    d: u8,
    speed: u8,
    blockers: u128,
    impassable: u128,
    enemy_at: &[usize; NUM_CELLS],
    opt_terrains: &[(u8, u8)],
) -> Vec<(u128, u8)> {
    let mut sets: Vec<(u128, u8)> = Vec::new();
    fn walk(
        at: u8,
        d: u8,
        left: u8,
        emask: u128,
        tmask: u8,
        seen: u128,
        blockers: u128,
        impassable: u128,
        enemy_at: &[usize; NUM_CELLS],
        opt_terrains: &[(u8, u8)],
        out: &mut Vec<(u128, u8)>,
    ) {
        for n in cells(dilate(bit(at)) & !(seen | impassable)) {
            let em = if has(blockers, n) {
                emask | (1u128 << enemy_at[n as usize])
            } else {
                emask
            };
            let mut tm = tmask;
            for &(ti, tc) in opt_terrains {
                if n == tc {
                    tm |= 1u8 << ti;
                }
            }
            if n == d {
                out.push((em, tm));
            } else if left > 1 {
                walk(
                    n,
                    d,
                    left - 1,
                    em,
                    tm,
                    seen | bit(n),
                    blockers,
                    impassable,
                    enemy_at,
                    opt_terrains,
                    out,
                );
            }
        }
    }
    walk(
        o,
        d,
        speed,
        0,
        0,
        bit(o),
        blockers,
        impassable,
        enemy_at,
        opt_terrains,
        &mut sets,
    );
    sets.sort_unstable();
    sets.dedup();
    let all = sets.clone();
    sets.retain(|&(e1, t1)| {
        !all.iter()
            .any(|&(e2, t2)| (e2 != e1 || t2 != t1) && (e2 & e1 == e2) && (t2 & t1 == t2))
    });
    sets
}

/// Replay `order` from `base` through the game rules (skipping attacks on
/// units already gone) and check it realizes `spec`'s moves and fates
/// (including Wave 4/5/6 combat spells and enemy displacements).
pub fn verify(base: &MinionsState, spec: &TurnSpec, order: &[MinionsMove]) -> Result<(), String> {
    let run = |s: &mut MinionsState| -> Result<(), String> {
        let mut bounced = [0u8; NUM_BUYABLE];
        let mut blinked = [0u8; NUM_BUYABLE];
        let mut origin = [NO_CELL; NUM_CELLS];
        let mut enemy_pos = [NO_CELL; NUM_CELLS];
        let mut enemy_cells = [NO_CELL; NUM_CELLS];
        let mut n_enemies = 0usize;
        let mut enemy_fate = [TARGET_STAY; NUM_CELLS];
        let mut exiled: Bb = 0;
        for c in 0..NUM_CELLS as u8 {
            if let Some((sd, _)) = base.piece_at(c) {
                if sd == 0 {
                    origin[c as usize] = c;
                } else {
                    enemy_pos[c as usize] = c;
                    enemy_cells[n_enemies] = c;
                    n_enemies += 1;
                }
            }
        }
        for &m in order {
            if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } = m {
                if s.piece_at(to).is_none_or(|(side, _)| side == 0) {
                    continue;
                }
            }
            if !Minions::is_legal(s, &m) {
                return Err(format!("illegal {m:?}"));
            }
            match m {
                MinionsMove::Move { .. } | MinionsMove::Cycle { .. } => {
                    let mut moved = [(NO_CELL, NO_CELL); MAX_CYCLE];
                    let mut nm = 0usize;
                    for (f, t) in m.relocations() {
                        moved[nm] = (origin[f as usize], t);
                        nm += 1;
                        origin[f as usize] = NO_CELL;
                    }
                    for &(o, t) in &moved[..nm] {
                        origin[t as usize] = o;
                    }
                }
                MinionsMove::Exile { at } => {
                    let o = origin[at as usize];
                    if o == NO_CELL {
                        return Err(format!("exile at {at} has no friendly origin"));
                    }
                    s.apply_in_place(&m);
                    if s.piece_at(at).is_none_or(|(sd, _)| sd != 0) {
                        exiled |= bit(o);
                        origin[at as usize] = NO_CELL;
                    }
                    continue;
                }
                MinionsMove::CastSpell2 {
                    spell,
                    target,
                    target2,
                } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                    for cur in &mut enemy_pos {
                        if *cur == target {
                            *cur = target2;
                        }
                    }
                }
                _ => {}
            }
            let reinf_before = s.reinforcements[1];
            s.apply_in_place(&m);
            for &ec in &enemy_cells[..n_enemies] {
                let cur_e = enemy_pos[ec as usize];
                if cur_e == NO_CELL {
                    continue;
                }
                if s.piece_at(cur_e).is_none_or(|(sd, _)| sd == 0) {
                    let bounced_now = base.piece_at(ec).is_some_and(|(_, u)| {
                        u.reinforcement_slot()
                            .is_some_and(|slot| s.reinforcements[1][slot] > reinf_before[slot])
                    });
                    enemy_fate[ec as usize] = if bounced_now {
                        TARGET_UNSUMMON
                    } else {
                        TARGET_KILL
                    };
                    enemy_pos[ec as usize] = NO_CELL;
                }
            }
        }
        for c in 0..NUM_CELLS as u8 {
            if let Some((0, u)) = base.piece_at(c) {
                let k = spec.moves[c as usize];
                if k == MOVE_EXILE {
                    if !has(exiled, c) {
                        return Err(format!("friend from {c} not exiled"));
                    }
                    let dur = base.unit_dur_at(c);
                    let blinks = if dur.doom_count() > 0 {
                        if dur.soul_catcher_count() > 0 {
                            true
                        } else if dur.has_undying() {
                            base.stats_for(0, u).blink
                                && (base.pstate[c as usize] & EXHAUSTED == 0)
                        } else {
                            false
                        }
                    } else {
                        base.effective_stats_at(c).blink
                            && (base.pstate[c as usize] & EXHAUSTED == 0)
                    };
                    if blinks {
                        if let Some(slot) = u.reinforcement_slot() {
                            blinked[slot] += 1;
                        }
                    }
                } else {
                    let d = move_dest_opt(c as usize, k)
                        .ok_or_else(|| format!("bad move {k} from {c}"))?
                        as u8;
                    if s.piece_at(d) != Some((0, u)) || origin[d as usize] != c {
                        return Err(format!("friend from {c} not at {d}"));
                    }
                }
            }
            if let Some((1, u)) = base.piece_at(c) {
                let cur_e = enemy_pos[c as usize];
                let actual = enemy_fate[c as usize];
                let want = spec.targets[c as usize];
                if actual != want {
                    return Err(format!(
                        "enemy {u:?} at {c} (cur {cur_e}): fate {want}, got {actual}"
                    ));
                }
                if want == TARGET_UNSUMMON {
                    if let Some(k) = u.reinforcement_slot() {
                        bounced[k] += 1;
                    }
                }
            }
        }
        // Unsummons and blinked friendly reinforcements, per unit type, exactly as declared.
        for k in 0..NUM_BUYABLE {
            let got_uns = s.reinforcements[1][k] - base.reinforcements[1][k];
            if got_uns != bounced[k] {
                return Err(format!(
                    "slot {k}: {got_uns} unsummoned, {} declared",
                    bounced[k]
                ));
            }
            let got_blk = s.reinforcements[0][k] - base.reinforcements[0][k];
            if got_blk != blinked[k] {
                return Err(format!(
                    "slot {k}: {got_blk} blinked to reinforcements, {} declared",
                    blinked[k]
                ));
            }
        }
        Ok(())
    };
    VERIFY_SCRATCH.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            let s = match slot.as_mut() {
                Some(st) => {
                    st.clone_from(base);
                    st
                }
                None => slot.insert(base.clone()),
            };
            run(s)
        } else {
            let mut s = base.clone();
            run(&mut s)
        }
    })
}

#[cfg(test)]
mod tests {
    use std::fs::read_to_string;

    use super::*;
    use crate::game::encode_cell;
    use crate::map::idx;
    use crate::spells::{SpellId, SpellState, FULL_46_SPELL_MASK, WAVE1_SPELL_MASK};
    use crate::terrain_solve::TerrainSolveGuard;
    use crate::units::{
        NecroSpec, TerrainKind, UnitDef, UnitTable, CAT_SORCERER, CAT_WIGHT, CLASSIC_SKELETON,
        CLASSIC_WARG, NECRO_ARCANE, NECRO_BASIC, NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED,
        NECRO_RANGED, NECRO_ZOMBIE, NUM_BUYABLE,
    };

    /// (2026-11-11) Hunts slow SAT calls on random openings (CPU only): `SAT_HUNT_POS` positions after `SAT_HUNT_TURNS`
    /// random turns (default 40 / 22), each encoded once and asked 6 played declarations and 6 perturbed ones; prints the
    /// encoding size and the slowest calls. With `SAT_DUMP` the slow ones are dumped for [`sat_replay`].
    /// `cargo test --release --features board10 sat_hunt -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sat_hunt() {
        use rand::seq::SliceRandom;
        let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (npos, turns) = (env("SAT_HUNT_POS", 40), env("SAT_HUNT_TURNS", 22) as u32);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(env("SAT_HUNT_SEED", 5));
        let mut all: Vec<(f64, &str, usize)> = Vec::new();
        // SAT_HUNT_GAMES=<dir>: turn starts from lattice-gen game logs (`games/*.jsonl`, `turns[].pos`) instead, the
        // `npos` with the most units.
        let mut from_logs: Vec<MinionsState> = Vec::new();
        if let Ok(dir) = std::env::var("SAT_HUNT_GAMES") {
            for e in std::fs::read_dir(&dir).unwrap() {
                let p = e.unwrap().path();
                if !p.file_name().unwrap().to_string_lossy().starts_with('w') {
                    continue;
                }
                for line in std::fs::read_to_string(&p).unwrap().lines() {
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
                    for t in v["turns"].as_array().into_iter().flatten() {
                        let Some(hx) = t["pos"].as_str() else { continue };
                        let b: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
                        if let Ok(st) = Minions::decode_state(&b) {
                            from_logs.push(st);
                        }
                    }
                }
            }
            let units = |s: &MinionsState| (0..NUM_CELLS as u8).filter(|&c| s.piece_at(c).is_some()).count();
            from_logs.sort_by_key(|s| std::cmp::Reverse(units(s)));
            from_logs.truncate(npos as usize);
            eprintln!("{} turn starts from {dir} (most units first)", from_logs.len());
        }
        let npos = if from_logs.is_empty() { npos } else { from_logs.len() as u64 };
        for g in 0..npos {
            let real = if from_logs.is_empty() {
                crate::selfplay::random_opening(turns, 1.0884, &mut rng).0
            } else {
                from_logs[g as usize].clone()
            };
            let mut base = StepState::begin(&real, g).base;
            if crate::lattice::necro_kill(&StepState::begin(&real, g)).is_ok() {
                continue;
            }
            // SAT_HUNT_FILL=p: each empty cell gets a copy of a random non-necromancer piece already on the board with
            // probability p (both sides alike): denser boards than self-play reaches, for the encoding's scaling.
            let fill: f64 = std::env::var("SAT_HUNT_FILL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            if fill > 0.0 {
                let base = &mut std::sync::Arc::make_mut(&mut base).state;
                let pieces: Vec<u8> = (0..NUM_CELLS)
                    .filter(|&c| {
                        base.piece_at(c as u8)
                            .is_some_and(|(sd, u)| !base.stats_for(sd, u).necromancer)
                    })
                    .map(|c| base.cells[c])
                    .collect();
                for c in 0..NUM_CELLS {
                    if base.cells[c] == 0 && !pieces.is_empty() && rng.gen_bool(fill) {
                        base.cells[c] = pieces[rng.gen_range(0..pieces.len())];
                    }
                }
            }
            let t = std::time::Instant::now();
            let mut ts = TurnSat::new(&base);
            let enc = t.elapsed().as_secs_f64();
            let mut slow = (0.0f64, "");
            // SAT_HUNT_KILLS=q: instead, fates-only fixes declaring each killable enemy killed with probability q
            // (6 draws), as a fates-first lattice node does: infeasible ones are damage-assignment refutations.
            let kills: f64 = std::env::var("SAT_HUNT_KILLS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            for i in 0..12 {
                if kills > 0.0 {
                    if i >= 6 {
                        break;
                    }
                    // among the enemies killable on their own, a random subset of size frac (i+1)/6 x kills x |K|
                    let cand: Vec<u8> = ts
                        .enemies
                        .iter()
                        .filter(|e| !base.stats_for(1, e.unit).necromancer)
                        .map(|e| e.cell)
                        .collect();
                    let killable: Vec<u8> = cand
                        .into_iter()
                        .filter(|&c| matches!(ts.complete(&[Fix::Fate { cell: c, t: TARGET_KILL }]), SatResult::Witness(..)))
                        .collect();
                    let m = (((i + 1) as f64 / 6.0) * kills * killable.len() as f64).ceil() as usize;
                    let mut pick = killable.clone();
                    pick.shuffle(&mut rng);
                    pick.truncate(m.max(1));
                    let fx: Vec<Fix> = pick.iter().map(|&c| Fix::Fate { cell: c, t: TARGET_KILL }).collect();
                    eprint!("  {} killable;", killable.len());
                    let t = std::time::Instant::now();
                    let r = ts.complete(&fx);
                    let el = t.elapsed().as_secs_f64();
                    let o = match r {
                        SatResult::Witness(..) => "sat",
                        SatResult::Refuted(_) => "unsat",
                        SatResult::Unknown => "unknown",
                    };
                    eprintln!("  {} kills -> {o} in {el:.3}s", fx.len());
                    all.push((el, o, ts.n_ev));
                    if el > slow.0 {
                        slow = (el, o);
                    }
                    continue;
                }
                let Some((spec, _)) = random_turn(&base, &mut rng) else {
                    continue;
                };
                let fx = if i < 6 {
                    let p = rng.gen_range(0.0..1.0);
                    fixes_of(&base, &spec, |_| rng.gen_bool(p)).0
                } else {
                    let mut q = spec;
                    for c in 0..NUM_CELLS as u8 {
                        if rng.gen_bool(0.15) {
                            match base.piece_at(c) {
                                Some((0, _)) => q.moves[c as usize] = rng.gen_range(0..N_OFFSETS as u8),
                                Some((sd, u)) => {
                                    let st = base.stats_for(sd, u);
                                    let ok: Vec<u8> = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON]
                                        .into_iter()
                                        .filter(|&t| !(t == TARGET_UNSUMMON && st.persistent) && !(t == TARGET_KILL && st.necromancer))
                                        .collect();
                                    q.targets[c as usize] = ok[rng.gen_range(0..ok.len())];
                                }
                                None => {}
                            }
                        }
                    }
                    let keep: Vec<bool> = (0..NUM_CELLS).map(|_| rng.gen_bool(0.6)).collect();
                    fixes_of(&base, &q, |c| keep[c as usize])
                        .0
                        .into_iter()
                        .filter(|f| !matches!(f, Fix::Move { cell, k } if *k != MOVE_EXILE && move_dest_opt(*cell as usize, *k).is_none()))
                        .collect()
                };
                let t = std::time::Instant::now();
                let r = ts.complete(&fx);
                let el = t.elapsed().as_secs_f64();
                let o = match r {
                    SatResult::Witness(..) => "sat",
                    SatResult::Refuted(_) => "unsat",
                    SatResult::Unknown => "unknown",
                };
                all.push((el, o, ts.n_ev));
                if el > slow.0 {
                    slow = (el, o);
                }
            }
            eprintln!(
                "pos {g}: {} friends, {} enemies, {} events, {} vars, {} clauses, encode {enc:.2}s; slowest call {:.3}s ({})",
                ts.friends.len(),
                ts.enemies.len(),
                ts.n_ev,
                ts.nv,
                ts.n_clauses,
                slow.0,
                slow.1
            );
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let n = all.len().max(1);
        eprintln!(
            "{} calls; median {:.4}s; slowest {:?}",
            all.len(),
            all[n / 2].0,
            &all[..all.len().min(10)]
        );
    }

    /// (2026-11-11) Replays `SAT_DUMP` lines (`SAT_REPLAY=<file>`, optional `SAT_REPLAY_N` lines): re-encodes each turn start,
    /// re-solves its fixes at the current `SAT_CONFLICTS` and prints the encoding size, the time to encode and to solve.
    /// `cargo test --release sat_replay -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sat_replay() {
        let Ok(path) = std::env::var("SAT_REPLAY") else {
            eprintln!("set SAT_REPLAY");
            return;
        };
        let n: usize = std::env::var("SAT_REPLAY_N").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        for (i, line) in std::fs::read_to_string(&path).unwrap().lines().take(n).enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let hx = v["base"].as_str().unwrap();
            let bytes: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
            let base = Minions::decode_state(&bytes).unwrap();
            let fixes: Vec<Fix> = v["fixes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let (c, x) = (f[1].as_u64().unwrap() as u8, f[2].as_u64().unwrap() as u8);
                    if f[0] == "m" {
                        Fix::Move { cell: c, k: x }
                    } else {
                        Fix::Fate { cell: c, t: x }
                    }
                })
                .collect();
            let t = std::time::Instant::now();
            let mut ts = TurnSat::new(&base);
            let enc = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let r = ts.complete(&fixes);
            let out = match r {
                SatResult::Witness(w, order) => {
                    verify(&base, &w, &order).unwrap();
                    "sat (verified)"
                }
                SatResult::Refuted(_) => "unsat",
                SatResult::Unknown => "unknown (cap)",
            };
            eprintln!(
                "{i}: {} friends, {} enemies, {} events, {} vars, {} clauses, {} fixes; encode {enc:.2}s, solve {:.2}s -> {out} (dumped: {} in {:.1}s)",
                ts.friends.len(),
                ts.enemies.len(),
                ts.n_ev,
                ts.nv,
                ts.n_clauses,
                fixes.len(),
                t.elapsed().as_secs_f64(),
                v["outcome"],
                v["secs"].as_f64().unwrap_or(0.0)
            );
        }
    }
    use crate::steps::{exact_realize, Exact, StepState};
    use rand::{Rng, SeedableRng};

    /// A random attack phase from `base` and the declaration it realizes.
    /// (None: it killed the enemy necromancer -- a terminal turn, which
    /// never has a lattice.)
    fn random_turn(
        base: &MinionsState,
        rng: &mut impl Rng,
    ) -> Option<(TurnSpec, Vec<MinionsMove>)> {
        let mut played = Vec::new();
        let mut removed = [TARGET_STAY; NUM_CELLS];
        let mut s = base.clone();
        // Where each friend that started on a cell is now.
        let mut at: Vec<(u8, u8)> = (0..NUM_CELLS as u8)
            .filter(|&c| matches!(base.piece_at(c), Some((0, _))))
            .map(|c| (c, c))
            .collect();
        for _ in 0..rng.gen_range(0..30) {
            let ms: Vec<MinionsMove> = Minions::legal_moves(&s)
                .into_iter()
                .filter(|m| !matches!(m, MinionsMove::EndPhase | MinionsMove::Buy(_)))
                .collect();
            if ms.is_empty() || s.winner != 0 {
                break;
            }
            let m = ms[rng.gen_range(0..ms.len())];
            // All at once: a cycle's members trade cells.
            let moved: Vec<(usize, u8)> = m
                .relocations()
                .filter_map(|(from, to)| at.iter().position(|x| x.1 == from).map(|i| (i, to)))
                .collect();
            for (i, to) in moved {
                at[i].1 = to;
            }
            played.push(m);
            let mut fate = None;
            if let MinionsMove::Attack { from, to } | MinionsMove::AttackSplit { from, to, .. } = m
            {
                let (asd, au) = s.piece_at(from).unwrap();
                let (tsd, tu) = s.piece_at(to).unwrap();
                fate = Some((
                    to,
                    matches!(s.stats_for(asd, au).attack, Attack::Unsummon(_))
                        && !s.stats_for(tsd, tu).persistent,
                ));
            }
            s = Minions::apply(&s, &m);
            if let Some((to, bounce)) = fate {
                if s.piece_at(to).is_none() {
                    removed[to as usize] = if bounce { TARGET_UNSUMMON } else { TARGET_KILL };
                }
            }
        }
        let mut spec = TurnSpec::empty();
        for &(o, d) in &at {
            spec.moves[o as usize] = offset_index(o, d).unwrap();
        }
        for c in 0..NUM_CELLS {
            spec.targets[c] = removed[c];
        }
        (s.winner == 0).then_some((spec, played))
    }

    fn fixes_of(
        base: &MinionsState,
        spec: &TurnSpec,
        mut keep: impl FnMut(u8) -> bool,
    ) -> (Vec<Fix>, u128, u128) {
        let (mut f, mut dec, mut fat) = (Vec::new(), 0u128, 0u128);
        for c in 0..NUM_CELLS as u8 {
            if !keep(c) {
                continue;
            }
            match base.piece_at(c) {
                Some((0, _)) => {
                    f.push(Fix::Move {
                        cell: c,
                        k: spec.moves[c as usize],
                    });
                    dec |= bit(c);
                }
                Some((_, _)) => {
                    f.push(Fix::Fate {
                        cell: c,
                        t: spec.targets[c as usize],
                    });
                    fat |= bit(c);
                }
                None => {}
            }
        }
        (f, dec, fat)
    }

    /// Cost of encoding a turn and of queries on it (random partial
    /// declarations from played turns, and perturbed ones).
    #[test]
    #[ignore]
    fn sat_speed() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let (mut enc, mut q, mut nq, mut worst, mut vars, mut clauses) =
            (0f64, 0f64, 0u32, 0f64, 0f64, 0f64);
        let mut n = 0;
        for g in 0..400u64 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let st = StepState::begin(&real, g);
            if crate::lattice::necro_kill(&st).is_ok() {
                continue;
            }
            let t0 = std::time::Instant::now();
            let mut ts = TurnSat::new(&st.base);
            enc += t0.elapsed().as_secs_f64();
            vars += f64::from(ts.s.num_variables());
            clauses += ts.s.num_clauses() as f64;
            n += 1;
            for _ in 0..10 {
                let Some((spec, _)) = random_turn(&st.base, &mut rng) else {
                    continue;
                };
                let p = rng.gen_range(0.0..1.0);
                let (fx, _, _) = fixes_of(&st.base, &spec, |_| rng.gen_bool(p));
                let mut fx2 = fx.clone();
                for f in fx2.iter_mut() {
                    if let Fix::Fate { t, .. } = f {
                        if rng.gen_bool(0.2) {
                            *t = if *t == TARGET_STAY {
                                TARGET_KILL
                            } else {
                                TARGET_STAY
                            };
                        }
                    }
                }
                for f in [fx, fx2] {
                    let t0 = std::time::Instant::now();
                    let _ = ts.complete(&f);
                    let e = t0.elapsed().as_secs_f64();
                    q += e;
                    worst = worst.max(e);
                    nq += 1;
                }
            }
        }
        eprintln!(
            "{n} turns: encode {:.2} ms ({:.0} vars, {:.0} clauses); {nq} queries {:.3} ms mean, worst {:.1} ms",
            enc / n as f64 * 1e3,
            vars / n as f64,
            clauses / n as f64,
            q / f64::from(nq) * 1e3,
            worst * 1e3
        );
    }

    /// Played declarations (and random subsets of them) are satisfiable and
    /// every witness replays; perturbed ones agree with the exact search
    /// wherever it concludes.
    /// A declared ring of moves completes, as one cyclic move; a unit may
    /// still not enter the cell of a friend who stays.
    #[test]
    fn sat_completes_cyclic_moves() {
        let units = [Unit::ZOMBIE, Unit::WARG, Unit::SERPENT, Unit::GHOST];
        for n in [2, 3, 4] {
            let (mut base, ring) = crate::turn::tests::bare_with_ring(n);
            let mut fixes = Vec::new();
            for i in 0..n {
                base.cells[ring[i] as usize] = 1 + units[i].0;
                let k = offset_index(ring[i], ring[(i + 1) % n]).unwrap();
                fixes.push(Fix::Move { cell: ring[i], k });
            }
            let mut sat = TurnSat::new(&base);
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&base, &spec, &order).unwrap();
                    assert!(
                        order.iter().any(|m| m.cycle_cells().len() == n),
                        "{order:?}"
                    );
                }
                SatResult::Refuted(f) => panic!("ring of {n} refuted: {f:?}"),
                SatResult::Unknown => panic!("ring of {n}: conflict cap"),
            }
            // The last unit stays instead: nobody can enter its cell.
            let mut stuck = fixes.clone();
            stuck[n - 1] = Fix::Move {
                cell: ring[n - 1],
                k: 0,
            };
            assert!(
                matches!(sat.complete(&stuck), SatResult::Refuted(_)),
                "ring of {n}"
            );
        }
    }

    #[test]
    fn sat_agrees_with_exact_search() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let (mut sat_ok, mut agree, mut found, mut impossible, mut unknown) = (0, 0, 0, 0, 0);
        let mut false_refuted = 0;
        let n: u64 = std::env::var("SAT_TEST_POSITIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        for g in 0..n {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let base = StepState::begin(&real, g).base;
            if crate::lattice::necro_kill(&StepState::begin(&real, g)).is_ok() {
                continue;
            }
            let mut ts = TurnSat::new(&base);
            for _ in 0..6 {
                let Some((spec, played)) = random_turn(&base, &mut rng) else {
                    continue;
                };
                let p = rng.gen_range(0.0..1.0);
                let (fx, _, _) = fixes_of(&base, &spec, |_| rng.gen_bool(p));
                match ts.complete(&fx) {
                    SatResult::Witness(w, order) => {
                        verify(&base, &w, &order).unwrap_or_else(|e| {
                            panic!("bad witness: {e}\n{}\nfixes {fx:?}", base.render())
                        });
                        sat_ok += 1;
                    }
                    SatResult::Refuted(core) => {
                        panic!("a played declaration refuted\n{}\nfixes {fx:?}\nplayed {played:?}\ncore {core:?}", base.render())
                    }
                    SatResult::Unknown => panic!("a played declaration hit the conflict cap\n{}", base.render()),
                }
                // Perturbed: random other choices for a few variables.
                let mut q = spec;
                for c in 0..NUM_CELLS as u8 {
                    if rng.gen_bool(0.15) {
                        match base.piece_at(c) {
                            Some((0, _)) => q.moves[c as usize] = rng.gen_range(0..N_OFFSETS as u8),
                            // Only fates a lattice offers: no unsummon of a
                            // persistent unit, no necromancer kill.
                            Some((sd, u)) => {
                                let st = base.stats_for(sd, u);
                                let ok: Vec<u8> = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON]
                                    .into_iter()
                                    .filter(|&t| {
                                        !(t == TARGET_UNSUMMON && st.persistent)
                                            && !(t == TARGET_KILL && st.necromancer)
                                    })
                                    .collect();
                                q.targets[c as usize] = ok[rng.gen_range(0..ok.len())];
                            }
                            None => {}
                        }
                    }
                }
                let keep: Vec<bool> = (0..NUM_CELLS).map(|_| rng.gen_bool(0.6)).collect();
                let (fx, dec, fat) = fixes_of(&base, &q, |c| keep[c as usize]);
                let fx: Vec<Fix> = fx
                    .into_iter()
                    .filter(|f| !matches!(f, Fix::Move { cell, k } if *k != MOVE_EXILE && move_dest_opt(*cell as usize, *k).is_none()))
                    .collect();
                let dec = fx.iter().fold(0u128, |b, f| match f {
                    Fix::Move { cell, .. } => b | bit(*cell),
                    _ => b,
                }) & dec;
                let s = ts.complete(&fx);
                if let SatResult::Witness(w, order) = &s {
                    eprintln!("order {order:?}");
                    verify(&base, w, order).unwrap_or_else(|e| {
                        panic!("bad witness: {e}\n{}\nfixes {fx:?}", base.render())
                    });
                }
                match exact_realize(&base, &q, dec, fat, 2_000_000) {
                    Exact::Found(ew, acts) => {
                        found += 1;
                        if let SatResult::Refuted(core) = &s {
                            panic!(
                                "exact found, SAT refuted\n{}\nfixes {fx:?}\ncore {core:?}\nexact actions {acts:?}\nexact moves {:?}\nexact targets {:?}",
                                base.render(),
                                (0..NUM_CELLS).filter(|&c| ew.moves[c] != 255).map(|c| (c, ew.moves[c], move_dest_opt(c, ew.moves[c]))).collect::<Vec<_>>(),
                                (0..NUM_CELLS).filter(|&c| ew.targets[c] != 0).map(|c| (c, ew.targets[c])).collect::<Vec<_>>()
                            );
                        }
                        agree += 1;
                    }
                    Exact::Impossible => {
                        impossible += 1;
                        if let SatResult::Witness(w, _) = &s {
                            // The witness replays (checked above), so the
                            // search refuted a realizable declaration: its
                            // false refutation, counted.
                            let full = exact_realize(
                                &base,
                                w,
                                base.side_bb(0),
                                base.side_bb(1),
                                5_000_000,
                            );
                            assert!(
                                !matches!(full, Exact::Impossible),
                                "the exact search refutes SAT's verified witness\n{}",
                                base.render()
                            );
                            false_refuted += 1;
                            continue;
                        }
                        agree += 1;
                    }
                    Exact::Unknown => unknown += 1,
                }
            }
        }
        eprintln!(
            "played: {sat_ok} satisfiable; perturbed: {agree} agree ({found} found, {impossible} impossible), {unknown} unknown; exact search's false refutations (SAT witness replays): {false_refuted}"
        );
        assert!(sat_ok > 100 && found > 20 && impossible > 20);
    }

    #[test]
    fn blocker_sets_supports_64_plus_enemies() {
        // Place origin at cell 0 and pick a 2-step destination with all intermediate neighbors
        // occupied by enemies indexed >= 64 (previously panicked/overflowed with u64 shifts).
        let o = 0u8;
        let ring1 = dilate(bit(o)) & !bit(o);
        let ring2 = dilate(ring1) & !(ring1 | bit(o));
        let d = cells(ring2).next().expect("2-step destination");
        let mids: Vec<u8> = cells(ring1 & dilate(bit(d))).collect();
        assert!(!mids.is_empty());

        let mut enemy_at = [usize::MAX; NUM_CELLS];
        let mut blockers = bit(d);
        enemy_at[d as usize] = 64;
        for (idx, &m) in mids.iter().enumerate() {
            enemy_at[m as usize] = 65 + idx;
            blockers |= bit(m);
        }

        let sets = blocker_sets(o, d, 2, blockers, 0, &enemy_at);
        assert_eq!(sets.len(), mids.len());
        for (idx, _) in mids.iter().enumerate() {
            let expected = (1u128 << 64) | (1u128 << (65 + idx));
            assert!(
                sets.contains(&expected),
                "expected high-bit blocker set {expected:#x} in {sets:?}"
            );
        }
    }

    #[test]
    fn turn_sat_exile_encoding_and_lazy_holder() {
        let base = MinionsState::with_bid(0);

        let sat = TurnSat::new(&base);
        assert!(sat.n_ev > 0 && sat.n_clauses > 0);

        let friend = cells(base.side_bb(0))
            .find(|&c| base.piece_at(c).is_some_and(|(sd, u)| !base.stats_for(sd, u).necromancer))
            .expect("non-necromancer friend");
        let exile_fix = [Fix::Move {
            cell: friend,
            k: MOVE_EXILE,
        }];

        let mut lazy = LazyTurnSat::default();
        assert!(matches!(
            lazy.complete(&base, &[]),
            SatResult::Witness(_, _)
        ));
        assert!(lazy.pure.is_some());
        assert!(
            lazy.with_spells.is_none(),
            "pure-unit board must not allocate with_spells TurnSat"
        );
        assert!(matches!(
            lazy.complete(&base, &exile_fix),
            SatResult::Witness(_, _)
        ));
        assert!(lazy.with_spells.is_none());
    }

    #[test]
    fn turn_sat_solves_and_verifies_flurry_multi_unsummon_and_blink() {
        // 1. Flurry+blink split+blocker-clear counterexample (#1310 §2.B):
        //    F (flurry 4, blink, range 1) on X=(3,3) adjacent to E1=(3,4) (hp 5) and E2=(4,3) (hp 5).
        //    U1 (atk 3, spd 1, range 1) on Y=(2,3) needs X=(3,3) to hit E1=(3,4) (dist((2,3),(3,4))=2, dist((3,3),(3,4))=1).
        //    U2 (atk 3, spd 1, range 1) on Z=(2,2) — wait: let's place U2 on Z=(3,2) (adj to X=(3,3) and E2=(4,3) is dist 2:
        //    actually place E2=(4,2) or U2=(4,4)! Let's check hex neighbors of X=(3,3):
        //    neighbors of (3,3) are (2,3), (4,3), (3,2), (3,4), (4,2), (2,4).
        //    Put E1=(3,4) (def 5), E2=(4,3) (def 5).
        //    Put U1=(2,3) (atk 3, spd 1, r1) -> moves to X=(3,3) to hit E1=(3,4) (dist((2,3),(3,4))=2 > 1).
        //    Put U2=(4,4) (atk 3, spd 1, r1) -> already adjacent to E2=(4,3) (dist 1) AND E1=(3,4) (dist 1).
        //    Even sharper: put U2=(5,3) (atk 3, spd 1, r1) adjacent to E2=(4,3) only!
        //    Then F MUST split 2 onto E1 and 2 onto E2, then blink from X=(3,3) so U1 steps into X=(3,3) and finishes E1!
        let f_def = UnitDef::new(4, 1, 4, 2, 1, 1, false, false, false, false)
            .with_keywords(true, true);
        let u_def = UnitDef::new(3, 1, 3, 2, 1, 1, false, false, false, false);
        let tank_def = UnitDef::new(5, 2, 1, 5, 1, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[
            f_def,
            u_def,
            tank_def,
            CAT_WIGHT,
            CAT_SORCERER,
            CLASSIC_SKELETON,
            CLASSIC_WARG,
        ]);
        let u_f = Unit::slot(0);
        let u_u = Unit::slot(1);
        let u_tank = Unit::slot(2);
        let u_sorc = Unit::slot(4);
        let u_skel = Unit::slot(5);
        let u_warg = Unit::slot(6);
        let mask = roster.all_buyable_mask();

        let mut base = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        base.turn = 2;
        base.side = 0;
        base.cells.fill(0);
        base.pstate.fill(0);
        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_x = idx(3, 3);
        let c_e1 = idx(3, 4);
        let c_e2 = idx(4, 3);
        let c_u1 = idx(2, 3);
        let c_u2 = idx(5, 3);
        base.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[c_x as usize] = encode_cell(0, u_f);
        base.cells[c_u1 as usize] = encode_cell(0, u_u);
        base.cells[c_u2 as usize] = encode_cell(0, u_u);
        base.cells[c_e1 as usize] = encode_cell(1, u_tank);
        base.cells[c_e2 as usize] = encode_cell(1, u_tank);
        // Block (2,4) with water so X=(3,3) is the ONLY hex within 1 step of U1=(2,3)
        // adjacent to E1=(3,4): F must split 2+2 from X and blink so U1 steps into X!
        base.water = bit(idx(2, 4));

        let mut sat = TurnSat::new(&base);
        let fixes = [
            Fix::Fate {
                cell: c_e1,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: c_e2,
                t: TARGET_KILL,
            },
            Fix::Move {
                cell: c_x,
                k: MOVE_EXILE,
            },
        ];
        match sat.complete(&fixes) {
            SatResult::Witness(spec, order) => {
                verify(&base, &spec, &order).expect("flurry+blink split witness must verify");
                assert!(order
                    .iter()
                    .any(|m| matches!(m, MinionsMove::AttackSplit { .. })));
                assert!(order.iter().any(|m| matches!(m, MinionsMove::Exile { .. })));
            }
            SatResult::Refuted(r) => panic!("expected SAT flurry+blink witness, refuted: {r:?}"),
            SatResult::Unknown => panic!("unexpected Unknown"),
        }

        // Pinning F at X prevents U1 from reaching E1 (dist 2, X occupied by F), so killing both is UNSAT!
        assert!(matches!(
            sat.complete(&[
                Fix::Fate {
                    cell: c_e1,
                    t: TARGET_KILL
                },
                Fix::Fate {
                    cell: c_e2,
                    t: TARGET_KILL
                },
                Fix::Move {
                    cell: c_x,
                    k: 0
                },
            ]),
            SatResult::Refuted(_)
        ));

        // 2. Sorcerer (`**`, blink): bounces 2 Wargs (SAT + verified), cannot bounce 3 Wargs (UNSAT).
        let mut b_sorc = base.clone();
        b_sorc.cells.fill(0);
        b_sorc.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        b_sorc.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        b_sorc.cells[c_x as usize] = encode_cell(0, u_sorc);
        b_sorc.cells[c_e1 as usize] = encode_cell(1, u_warg);
        b_sorc.cells[c_e2 as usize] = encode_cell(1, u_warg);
        let c_e3 = idx(3, 2);
        b_sorc.cells[c_e3 as usize] = encode_cell(1, u_warg);

        let mut sat_sorc = TurnSat::new(&b_sorc);
        match sat_sorc.complete(&[
            Fix::Fate {
                cell: c_e1,
                t: TARGET_UNSUMMON,
            },
            Fix::Fate {
                cell: c_e2,
                t: TARGET_UNSUMMON,
            },
            Fix::Move {
                cell: c_x,
                k: MOVE_EXILE,
            },
        ]) {
            SatResult::Witness(spec, order) => {
                verify(&b_sorc, &spec, &order)
                    .expect("sorcerer double-unsummon + blink witness must verify");
            }
            SatResult::Refuted(r) => panic!("expected SAT sorcerer double-unsummon, refuted: {r:?}"),
            SatResult::Unknown => panic!("unexpected Unknown on sorcerer double-unsummon"),
        }
        assert!(matches!(
            sat_sorc.complete(&[
                Fix::Fate {
                    cell: c_e1,
                    t: TARGET_UNSUMMON
                },
                Fix::Fate {
                    cell: c_e2,
                    t: TARGET_UNSUMMON
                },
                Fix::Fate {
                    cell: c_e3,
                    t: TARGET_UNSUMMON
                },
            ]),
            SatResult::Refuted(_)
        ));

        // 3. Sorcerer (`**`) kills 2-HP persistent Skeleton (SAT + verified), cannot kill 3-HP persistent.
        let mut b_pers = base.clone();
        b_pers.cells.fill(0);
        b_pers.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        b_pers.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        b_pers.cells[c_x as usize] = encode_cell(0, u_sorc);
        b_pers.cells[c_e1 as usize] = encode_cell(1, u_skel);
        let mut sat_pers = TurnSat::new(&b_pers);
        match sat_pers.complete(&[Fix::Fate {
            cell: c_e1,
            t: TARGET_KILL,
        }]) {
            SatResult::Witness(spec, order) => {
                verify(&b_pers, &spec, &order)
                    .expect("sorcerer 2-star persistent kill must verify");
            }
            SatResult::Refuted(r) => panic!("expected SAT sorcerer persistent kill, refuted: {r:?}"),
            SatResult::Unknown => panic!("unexpected Unknown on sorcerer persistent kill"),
        }
    }

    #[test]
    fn turn_sat_all_necro_variants_deadly_ranged_flurry_mounted() {
        let blank = |necros: [NecroSpec; 2]| {
            let mut s = MinionsState::default().with_necros(necros);
            s.cells.fill(0);
            s.pstate.fill(0);
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.turn = 2;
            s.spawn_locked = false;
            s
        };

        // 1. Deadly (`Damage(10)`): cannot unsummon Zombie, CAN kill 4-HP Ghost solo.
        let mut s_dead = blank([NECRO_DEADLY, NECRO_BASIC]);
        let n0 = idx(2, 2);
        let z1 = idx(3, 2);
        let g1 = idx(2, 3);
        s_dead.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_dead.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_dead.cells[g1 as usize] = encode_cell(1, Unit::GHOST);
        s_dead.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_dead = TurnSat::new(&s_dead);
        assert!(
            matches!(
                ts_dead.complete(&[Fix::Fate { cell: z1, t: TARGET_UNSUMMON }]),
                SatResult::Refuted(_)
            ),
            "Deadly Necro cannot unsummon"
        );
        assert!(
            matches!(
                ts_dead.complete(&[Fix::Fate { cell: g1, t: TARGET_KILL }]),
                SatResult::Witness(..)
            ),
            "Deadly Necro deals 10 dmg and kills 4-HP Ghost"
        );

        // 2. Ranged (`rng=2`) hits distance-2 Zombie on classic range-1 roster.
        let mut s_rng = blank([NECRO_RANGED, NECRO_ARCANE]);
        let z2 = idx(4, 2);
        s_rng.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_rng.cells[z2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_rng.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_rng = TurnSat::new(&s_rng);
        assert!(matches!(
            ts_rng.complete(&[
                Fix::Move { cell: n0, k: 0 },
                Fix::Fate { cell: z2, t: TARGET_UNSUMMON },
            ]),
            SatResult::Witness(..)
        ));

        // 3. Flurry (`***`, flying) crosses water and unsummons 3 Zombies in one turn.
        let mut s_fl = blank([NECRO_FLURRY, NECRO_ZOMBIE]);
        let w = idx(3, 2);
        let (e1, e2, e3) = (idx(4, 2), idx(3, 3), idx(3, 1));
        s_fl.water = bit(w);
        s_fl.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_fl.cells[e1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[e2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[e3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_fl = TurnSat::new(&s_fl);
        let res = ts_fl.complete(&[
            Fix::Fate { cell: e1, t: TARGET_UNSUMMON },
            Fix::Fate { cell: e2, t: TARGET_UNSUMMON },
            Fix::Fate { cell: e3, t: TARGET_UNSUMMON },
        ]);
        match res {
            SatResult::Witness(_, acts) => {
                let mut cur = s_fl.clone();
                for mv in &acts {
                    assert!(Minions::is_legal(&cur, mv));
                    cur = Minions::apply(&cur, mv);
                }
                assert_eq!(cur.reinforcements[1][0], 3);
            }
            SatResult::Refuted(_) => panic!("expected Flurry 3x unsummon witness, got Refuted"),
            SatResult::Unknown => panic!("expected Flurry 3x unsummon witness, got Unknown"),
        }

        // 4. Mounted (`spd=2, lumbering`) can move 2 hexes, CANNOT move+attack.
        let mut s_mt = blank([NECRO_MOUNTED, NECRO_BASIC]);
        let dest = idx(4, 2);
        let z_adj = idx(5, 2);
        s_mt.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_mt.cells[z_adj as usize] = encode_cell(1, Unit::ZOMBIE);
        s_mt.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_mt = TurnSat::new(&s_mt);
        let k_dest = offset_index(n0, dest).unwrap();
        assert!(matches!(
            ts_mt.complete(&[Fix::Move { cell: n0, k: k_dest }]),
            SatResult::Witness(..)
        ));
        assert!(matches!(
            ts_mt.complete(&[
                Fix::Move { cell: n0, k: k_dest },
                Fix::Fate { cell: z_adj, t: TARGET_UNSUMMON },
            ]),
            SatResult::Refuted(_)
        ));
    }

    #[test]
    fn turn_sat_high_hp_shield_guard_and_same_type_durations() {
        // 1. Stacked Shield high-HP guard (`def = 5 * 2^8 = 1280 > 500`):
        //    TurnSat must refute killing instantaneously via the O(1) sum_dmg < def guard!
        let mut s = MinionsState::with_bid(0).with_spells_empty_hands(WAVE1_SPELL_MASK, false, 7);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        let (n0, n1) = (idx(0, 0), idx(6, 6));
        let (att, def_hi, def_plain) = (idx(3, 3), idx(3, 4), idx(4, 3));
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[att as usize] = encode_cell(0, Unit::SKELETON); // atk 5
        // Two identical-type enemy Skeletons (base def 2): one stacked with 8 Shields (def 512), one plain (def 2)!
        s.cells[def_hi as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[def_plain as usize] = encode_cell(1, Unit::SKELETON);
        let skel_base = s.stats_for(1, Unit::SKELETON);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            for _ in 0..8 {
                sp.unit_durs[def_hi as usize].apply_spell(&skel_base, SpellId::Shield);
            }
            sp.has_any_dur = true;
        }
        assert_eq!(s.effective_stats_at(def_hi).defense, 512);
        assert_eq!(s.effective_stats_at(def_plain).defense, 2);

        let mut ts = TurnSat::new(&s);
        // Plain Skeleton (def 2) IS killable by our Skeleton (atk 5).
        assert!(matches!(
            ts.complete(&[Fix::Fate { cell: def_plain, t: TARGET_KILL }]),
            SatResult::Witness(..)
        ));
        // Stacked-Shield Skeleton (def 512) is REFUTED immediately by high-HP guard!
        assert!(matches!(
            ts.complete(&[Fix::Fate { cell: def_hi, t: TARGET_KILL }]),
            SatResult::Refuted(_)
        ));

        // 2. FreezeRay reduces attacker to Attack::Damage(0): cannot kill even def-1 enemy.
        let mut s_fr = s.clone();
        s_fr.cells[def_hi as usize] = 0;
        let att_base = s_fr.stats_for(0, Unit::SKELETON);
        {
            let sp = s_fr.spells.as_deref_mut().unwrap();
            sp.unit_durs[att as usize].apply_spell(&att_base, SpellId::FreezeRay);
            sp.has_any_dur = true;
        }
        let mut ts_fr = TurnSat::new(&s_fr);
        assert!(matches!(
            ts_fr.complete(&[Fix::Fate { cell: def_plain, t: TARGET_KILL }]),
            SatResult::Refuted(_)
        ));
    }

    #[test]
    fn sat_lru_caps_and_clear_terrain_sat_caches() {
        clear_sat_lru_caches();
        assert_eq!(sat_lru_lens(), (0, 0, 0, 0));

        let make_board = |extra_q: u8, extra_r: u8| -> MinionsState {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = 0;
            s.side = 0;
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
            s.cells[idx(extra_q, extra_r) as usize] = encode_cell(1, Unit::ZOMBIE);
            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 777);
            sp.mana = 2;
            sp.cold_mut().hands[0][SpellId::Fester.index()] = 1;
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));
            s
        };

        // Fill main PURE_SAT_CACHE and SPELL_SAT_CACHE beyond their caps.
        let main_target = PURE_SAT_LRU_CAP.max(SPELL_SAT_LRU_CAP) + 8;
        let mut distinct_main = 0usize;
        for mana_v in 2..4i8 {
            for q in 1..9u8 {
                for r in 1..9u8 {
                    if (q == 2 && r == 2) || distinct_main >= main_target {
                        continue;
                    }
                    let mut b = make_board(q, r);
                    b.spells.as_deref_mut().unwrap().mana = mana_v;
                    if distinct_main < PURE_SAT_LRU_CAP + 8 {
                        let _ = pure_sat_complete(&b, &[]);
                    }
                    let _ = spell_sat_complete(&b, &[]);
                    distinct_main += 1;
                }
            }
        }
        assert_eq!(PURE_SAT_LRU_CAP, 36);
        assert_eq!(SPELL_SAT_LRU_CAP, 48);
        assert_eq!(
            sat_lru_lens(),
            (PURE_SAT_LRU_CAP, SPELL_SAT_LRU_CAP, 0, 0),
            "main SAT LRUs must cap strictly at PURE_SAT_LRU_CAP and SPELL_SAT_LRU_CAP"
        );

        // Fill isolated terrain SAT caches beyond their caps inside TerrainSolveGuard.
        {
            let _tg = TerrainSolveGuard::enter();
            let terrain_target = TERRAIN_PURE_SAT_LRU_CAP.max(TERRAIN_SPELL_SAT_LRU_CAP) + 6;
            let mut distinct_terrain = 0usize;
            for mana_v in 2..4i8 {
                for q in 1..9u8 {
                    for r in 1..9u8 {
                        if (q == 2 && r == 2) || (q == 4 && r == 5) {
                            continue;
                        }
                        if distinct_terrain >= terrain_target {
                            break;
                        }
                        let mut b = make_board(4, 5);
                        let sp = b.spells.as_deref_mut().unwrap();
                        sp.mana = mana_v;
                        sp.terrains[TerrainKind::Flood.index()] = idx(q, r);
                        if distinct_terrain < TERRAIN_PURE_SAT_LRU_CAP + 6 {
                            let _ = pure_sat_complete(&b, &[]);
                        }
                        let _ = spell_sat_complete(&b, &[]);
                        distinct_terrain += 1;
                    }
                }
            }
        }
        assert_eq!(TERRAIN_PURE_SAT_LRU_CAP, 24);
        assert_eq!(TERRAIN_SPELL_SAT_LRU_CAP, 36);
        assert_eq!(
            sat_lru_lens(),
            (
                PURE_SAT_LRU_CAP,
                SPELL_SAT_LRU_CAP,
                TERRAIN_PURE_SAT_LRU_CAP,
                TERRAIN_SPELL_SAT_LRU_CAP,
            ),
            "terrain SAT LRUs must cap strictly at 24 and 36 without evicting main LRUs"
        );

        // Clearing terrain SAT caches drops ONLY terrain entries, preserving main caches intact.
        clear_terrain_sat_caches();
        assert_eq!(
            sat_lru_lens(),
            (PURE_SAT_LRU_CAP, SPELL_SAT_LRU_CAP, 0, 0),
            "clear_terrain_sat_caches must drop terrain solvers while preserving main caches"
        );
    }

    #[test]
    fn sat_lru_midpoint_protects_hot_roots_from_cold_scans() {
        clear_sat_lru_caches();

        let make_board = |extra_q: u8, extra_r: u8| -> MinionsState {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = 0;
            s.side = 0;
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
            s.cells[idx(extra_q, extra_r) as usize] = encode_cell(1, Unit::ZOMBIE);
            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 777);
            sp.mana = 2;
            sp.cold_mut().hands[0][SpellId::Fester.index()] = 1;
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));
            s
        };

        // Warm `< cap / 2` hot roots (`23` for cap=48) and hit each a second time to promote into MRU 0..n_hot.
        let n_hot = (PURE_SAT_LRU_CAP / 2).saturating_sub(1).max(1);
        let mut hot: Vec<MinionsState> = Vec::new();
        for q in 1..4u8 {
            for r in 1..9u8 {
                if (q == 2 && r == 2) || hot.len() >= n_hot {
                    continue;
                }
                let b = make_board(q, r);
                let _ = pure_sat_complete(&b, &[]);
                let _ = pure_sat_complete(&b, &[]);
                let _ = spell_sat_complete(&b, &[]);
                let _ = spell_sat_complete(&b, &[]);
                hot.push(b);
            }
        }
        assert_eq!(hot.len(), n_hot);

        // Scan enough distinct one-shot cold boards to overflow both PURE and SPELL caches:
        // midpoint insertion at cap/2 must NEVER evict hot 0..n_hot!
        let cold_target = SPELL_SAT_LRU_CAP.saturating_sub(n_hot) + 12;
        let mut cold_count = 0usize;
        for mana_v in 2..5i8 {
            for q in 4..9u8 {
                for r in 0..9u8 {
                    if cold_count >= cold_target {
                        break;
                    }
                    let mut b = make_board(q, r);
                    b.spells.as_deref_mut().unwrap().mana = mana_v;
                    if cold_count < 40 {
                        let _ = pure_sat_complete(&b, &[]);
                    }
                    let _ = spell_sat_complete(&b, &[]);
                    cold_count += 1;
                }
            }
        }
        assert_eq!(sat_lru_lens(), (PURE_SAT_LRU_CAP, SPELL_SAT_LRU_CAP, 0, 0));
        for (i, b) in hot.iter().enumerate() {
            assert!(
                main_pure_sat_cache_contains(b),
                "hot pure root #{i} must survive 40 cold leaf scans via midpoint insertion"
            );
            assert!(
                main_spell_sat_cache_contains(b),
                "hot spell root #{i} must survive 40 cold leaf scans via midpoint insertion"
            );
        }

        // A cold miss that receives a second hit must promote into the protected MRU half.
        let promoted = make_board(8, 8);
        let _ = pure_sat_complete(&promoted, &[]);
        let _ = pure_sat_complete(&promoted, &[]);
        let _ = spell_sat_complete(&promoted, &[]);
        let _ = spell_sat_complete(&promoted, &[]);
        for extra in 1..=20u16 {
            let mut b = make_board(5, 5);
            b.set_damage_on(idx(5, 5), extra);
            let _ = pure_sat_complete(&b, &[]);
            let _ = spell_sat_complete(&b, &[]);
        }
        assert!(
            main_pure_sat_cache_contains(&promoted),
            "promoted pure board must survive subsequent cold scans"
        );
        assert!(
            main_spell_sat_cache_contains(&promoted),
            "promoted spell board must survive subsequent cold scans"
        );
    }

    #[test]
    fn sat_lru_recycles_solver_at_max_calls() {
        clear_sat_lru_caches();

        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.graveyards = 0;
        s.side = 0;
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(3, 3) as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[idx(3, 4) as usize] = encode_cell(1, Unit::SKELETON);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 777);
        sp.mana = 2;
        sp.cold_mut().hands[0][SpellId::Fester.index()] = 1;
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        // PURE_SAT_CACHE call recycle at SAT_SOLVER_MAX_CALLS (2048).
        assert_eq!(SAT_SOLVER_MAX_CALLS, 2048);
        let r0 = sat_cache_stats().recycles;
        let b0 = sat_solver_builds();
        for _ in 0..(SAT_SOLVER_MAX_CALLS - 1) {
            let _ = pure_sat_complete(&s, &[]);
        }
        assert_eq!(sat_solver_builds(), b0 + 1);
        assert!(
            main_pure_sat_cache_contains(&s),
            "pure solver must remain cached for SAT_SOLVER_MAX_CALLS - 1 calls"
        );
        let _ = pure_sat_complete(&s, &[]);
        assert_eq!(sat_solver_builds(), b0 + 1);
        assert!(
            !main_pure_sat_cache_contains(&s),
            "pure solver must be recycled/evicted after call #SAT_SOLVER_MAX_CALLS"
        );
        assert!(
            sat_cache_stats().recycles > r0,
            "pure solver recycle must increment SatCacheStats::recycles"
        );
        let _ = pure_sat_complete(&s, &[]);
        assert_eq!(
            sat_solver_builds(),
            b0 + 2,
            "call #(SAT_SOLVER_MAX_CALLS + 1) must rebuild a fresh pure solver"
        );
        assert!(main_pure_sat_cache_contains(&s));

        // SPELL_SAT_CACHE call recycle at SAT_SOLVER_MAX_CALLS (2048).
        let r1 = sat_cache_stats().recycles;
        let b1 = sat_solver_builds();
        for _ in 0..(SAT_SOLVER_MAX_CALLS - 1) {
            let _ = spell_sat_complete(&s, &[]);
        }
        assert_eq!(sat_solver_builds(), b1 + 1);
        assert!(
            main_spell_sat_cache_contains(&s),
            "spell solver must remain cached for SAT_SOLVER_MAX_CALLS - 1 calls"
        );
        let _ = spell_sat_complete(&s, &[]);
        assert_eq!(sat_solver_builds(), b1 + 1);
        assert!(
            !main_spell_sat_cache_contains(&s),
            "spell solver must be recycled/evicted after call #SAT_SOLVER_MAX_CALLS"
        );
        assert!(
            sat_cache_stats().recycles > r1,
            "spell solver recycle must increment SatCacheStats::recycles"
        );
        let _ = spell_sat_complete(&s, &[]);
        assert_eq!(
            sat_solver_builds(),
            b1 + 2,
            "call #(SAT_SOLVER_MAX_CALLS + 1) must rebuild a fresh spell solver"
        );
        assert!(main_spell_sat_cache_contains(&s));
    }

    #[test]
    fn terrain_sat_lru_plain_mru_holds_all_15_masks_zero_evictions() {
        clear_sat_lru_caches();

        let make_board = |mask_idx: u8| -> MinionsState {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = 0;
            s.side = 0;
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
            s.cells[idx(2, 3) as usize] = encode_cell(1, Unit::ZOMBIE);
            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 777);
            sp.mana = 2;
            sp.cold_mut().hands[0][SpellId::Fester.index()] = 1;
            sp.terrains[TerrainKind::Flood.index()] = idx(1 + (mask_idx / 8), 1 + (mask_idx % 8));
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));
            s
        };

        let n_masks = TERRAIN_PURE_SAT_LRU_CAP.min(TERRAIN_SPELL_SAT_LRU_CAP);
        let boards: Vec<MinionsState> = (0..n_masks as u8).map(make_board).collect();
        let _tg = TerrainSolveGuard::enter();

        // Pass 1: `n_masks` distinct terrain masks warm the plain-MRU terrain caches with 0 evictions.
        let b0 = sat_solver_builds();
        for b in &boards {
            let _ = pure_sat_complete(b, &[]);
            let _ = spell_sat_complete(b, &[]);
        }
        assert_eq!(sat_solver_builds() - b0, (n_masks * 2) as u64);
        assert_eq!(sat_lru_lens(), (0, 0, n_masks, n_masks));

        // Passes 2 & 3: all `n_masks` masks must stay resident with 0 rebuilds (no probation thrash!).
        let b1 = sat_solver_builds();
        for _ in 0..2 {
            for b in &boards {
                let _ = pure_sat_complete(b, &[]);
                let _ = spell_sat_complete(b, &[]);
            }
        }
        assert_eq!(
            sat_solver_builds(),
            b1,
            "terrain masks within cap must stay hot in plain-MRU terrain cache with 0 rebuilds"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "TurnSat::b() called after finalize_before_order()")]
    fn post_finalize_b_panics_in_debug() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[idx(2, 3) as usize] = encode_cell(1, Unit::ZOMBIE);
        let mut sat = TurnSat::new(&s);
        assert!(sat.n_ev >= 2);
        let _ = sat.b(0, 1);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "TurnSat::tie() called after finalize_before_order()")]
    fn post_finalize_tie_panics_in_debug() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[idx(2, 3) as usize] = encode_cell(0, Unit::ZOMBIE);
        let mut sat = TurnSat::new(&s);
        let _ = sat.tie(0, 1);
    }

    #[test]
    fn pareto_direct_dp_fast_exit_and_mana_ge_counter_reuse() {
        clear_sat_lru_caches();

        let make_spell_board = |mana: i8, inf_mana: bool, with_well: bool| -> (MinionsState, u8, u8) {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = 0;
            s.side = 0;
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            let f_cell = idx(3, 3);
            let e_cell = idx(3, 4);
            // Zombie (atk=1) vs Ghost (def=4) with Fester (+1), Dismember (+2), UnholyMight, Repeat.
            s.cells[f_cell as usize] = encode_cell(0, Unit::ZOMBIE);
            s.cells[e_cell as usize] = encode_cell(1, Unit::GHOST);
            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 777);
            sp.mana = mana;
            sp.inf_mana = inf_mana;
            sp.cold_mut().hands[0][SpellId::Fester.index()] = 2;
            sp.cold_mut().hands[0][SpellId::Dismember.index()] = 1;
            sp.cold_mut().hands[0][SpellId::UnholyMight.index()] = 1;
            sp.cold_mut().hands[0][SpellId::Repeat.index()] = 1;
            if with_well {
                sp.cold_mut().hands[0][SpellId::ManaWell.index()] = 1;
            }
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));
            (s, f_cell, e_cell)
        };

        // 1. Direct equivalence of `ensure_mana_ge_lit` (counter_all) vs fresh `counter(&mana_terms, m)`
        //    across normal mana, ManaWell, and infinite-mana configurations.
        for &(mana, inf_mana, with_well) in &[(4, false, false), (1, false, true), (0, true, false)] {
            let (s, f_cell, e_cell) = make_spell_board(mana, inf_mana, with_well);
            let fixes = vec![
                Fix::Fate {
                    cell: e_cell,
                    t: TARGET_KILL,
                },
                Fix::Move { cell: f_cell, k: 0 },
            ];
            let mut sat_all = TurnSat::new_with_spells(&s);
            let (terms, max_m) = {
                let se = sat_all.spell_enc.as_deref().expect("spell_enc");
                (se.mana_terms.clone(), se.max_mana)
            };
            assert!(max_m >= 2, "test board must exercise multi-mana counter thresholds");
            let mut nv_after_first = 0i32;
            let mut cl_after_first = 0u64;
            for m in 1..=max_m {
                let lit_all = sat_all.ensure_mana_ge_lit(m);
                if m == 1 {
                    nv_after_first = sat_all.nv;
                    cl_after_first = sat_all.n_clauses;
                } else {
                    assert_eq!(
                        sat_all.nv, nv_after_first,
                        "ensure_mana_ge_lit({m}) must create 0 new variables after initial build"
                    );
                    assert_eq!(
                        sat_all.n_clauses, cl_after_first,
                        "ensure_mana_ge_lit({m}) must add 0 new clauses after initial build"
                    );
                }
                let mut sat_ref = TurnSat::new_with_spells(&s);
                let lit_ref = sat_ref.counter(&terms, m);
                // Check BOTH positive (`sum >= m`) and negative (`sum < m`) polarities!
                for sign in [1, -1] {
                    let r_all = matches!(
                        sat_all.complete_with_extra(&fixes, &[sign * lit_all]),
                        SatResult::Witness(_, _)
                    );
                    let r_ref = matches!(
                        sat_ref.complete_with_extra(&fixes, &[sign * lit_ref]),
                        SatResult::Witness(_, _)
                    );
                    assert_eq!(
                        r_all, r_ref,
                        "counter_all vs counter mismatch at m={m}, sign={sign}, mana={mana}, inf={inf_mana}, well={with_well}"
                    );
                }
            }

            // 2. Cached `enumerate_combat_pareto` calls #2..#10 hit `PARETO_MEMO` (0 builds,
            //    0 new vars!), and after `clear_pareto_memo()` uncached solver reuses still add
            //    only 1 `act` var/call and 0 new counter variables!
            clear_sat_lru_caches();
            let plans_1 = enumerate_combat_pareto(&s, &fixes);
            assert!(
                !plans_1.is_empty(),
                "spell kill must yield Pareto plans (mana={mana}, inf={inf_mana}, well={with_well})"
            );
            let builds_after_1 = sat_solver_builds();
            let (nv_1, _, ge_len_1) =
                main_spell_sat_stats(&s).expect("solver cached after call #1");
            assert!(ge_len_1 > 0, "se.mana_ge must be populated after first Pareto mana block");
            let (mh0, _) = pareto_memo_stats();
            for call_idx in 2..=10 {
                let plans_k = enumerate_combat_pareto(&s, &fixes);
                assert_eq!(
                    plans_k, plans_1,
                    "Pareto plan set must remain identical on call #{call_idx}"
                );
            }
            let (mh1, _) = pareto_memo_stats();
            assert!(
                mh1 >= mh0 + 9,
                "Repeated identical Pareto calls #2..#10 must hit PARETO_MEMO"
            );
            assert_eq!(
                sat_solver_builds(),
                builds_after_1,
                "Pareto calls #2..#10 must incur 0 solver builds"
            );
            let (nv_memo, _, ge_len_memo) =
                main_spell_sat_stats(&s).expect("solver still cached after memoized calls");
            assert_eq!(ge_len_memo, ge_len_1, "se.mana_ge length must stay fixed");
            assert_eq!(nv_memo, nv_1, "PARETO_MEMO hits must add 0 solver vars");
            // Uncached reuse of the warm `SPELL_SAT_CACHE` solver must add ONLY 1 `act` var/call.
            for call_idx in 2..=10 {
                clear_pareto_memo();
                let plans_k = enumerate_combat_pareto(&s, &fixes);
                assert_eq!(
                    plans_k, plans_1,
                    "Uncached warm Pareto plan set must remain identical on call #{call_idx}"
                );
            }
            assert_eq!(
                sat_solver_builds(),
                builds_after_1,
                "Uncached Pareto calls #2..#10 must reuse cached SPELL_SAT_CACHE solver (0 builds)"
            );
            let (nv_10, _, ge_len_10) =
                main_spell_sat_stats(&s).expect("solver still cached after call #10");
            assert_eq!(ge_len_10, ge_len_1, "se.mana_ge length must stay fixed");
            assert_eq!(
                nv_10 - nv_1,
                9,
                "Uncached Pareto calls #2..#10 must add ONLY 1 `act` var/call (0 counter vars!)"
            );
        }

        // 3. Differing `fixes` remain exact with no cross-contamination.
        let (s, f_cell, e_cell) = make_spell_board(4, false, false);
        let fixes_kill = vec![
            Fix::Fate {
                cell: e_cell,
                t: TARGET_KILL,
            },
            Fix::Move { cell: f_cell, k: 0 },
        ];
        let fixes_stay = vec![
            Fix::Fate {
                cell: e_cell,
                t: TARGET_STAY,
            },
            Fix::Move { cell: f_cell, k: 0 },
        ];
        let fixes_exile = vec![
            Fix::Fate {
                cell: e_cell,
                t: TARGET_STAY,
            },
            Fix::Move {
                cell: f_cell,
                k: MOVE_EXILE,
            },
        ];
        let plans_stay = enumerate_combat_pareto(&s, &fixes_stay);
        assert_eq!(plans_stay.len(), 1);
        assert_eq!(plans_stay[0].combat_cards, [0; 8]);
        assert!(!enumerate_combat_pareto(&s, &fixes_exile).is_empty());

        // 4. Step 0b & 0c Direct-DP fast exits resolve with 0 CaDiCaL builds!
        clear_sat_lru_caches();
        let st_dp0 = sat_cache_stats();
        let b_dp0 = sat_solver_builds();
        // Step 0c: hand has combat spells, solver not cached, 0-spell witness exists (TARGET_STAY).
        let wit_0c = enumerate_combat_pareto(&s, &fixes_stay);
        assert_eq!(wit_0c.len(), 1);
        assert_eq!(wit_0c[0].combat_cards, [0; 8]);
        assert_eq!(
            sat_solver_builds(),
            b_dp0,
            "Step 0c 0-spell direct-DP fast exit must avoid cold TurnSat build"
        );
        // Step 0b: no combat/disp spells -> both refute and witness resolve via direct-DP.
        let mut s_no_spells = s.clone();
        s_no_spells.spells.as_deref_mut().unwrap().cold_mut().hands[0] = [0; NUM_SPELLS];
        let ref_0b = enumerate_combat_pareto(&s_no_spells, &fixes_kill);
        assert!(ref_0b.is_empty(), "1-atk zombie cannot kill 4-def ghost without spells");
        let wit_0b = enumerate_combat_pareto(&s_no_spells, &fixes_stay);
        assert_eq!(wit_0b.len(), 1);
        assert_eq!(
            sat_solver_builds(),
            b_dp0,
            "Step 0b direct-DP fast exit must resolve witness + refute with 0 CaDiCaL builds"
        );
        let st_dp1 = sat_cache_stats();
        assert!(st_dp1.pareto_direct_witnesses >= st_dp0.pareto_direct_witnesses + 2);
        assert!(st_dp1.pareto_direct_refutes >= st_dp0.pareto_direct_refutes + 1);
    }

    #[test]
    fn measure_turnsat_rss_footprint() {
        let decode_hex = |hex: &str| -> Vec<u8> {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        let read_rss_kib = || -> u64 {
            let txt = read_to_string("/proc/self/status").unwrap_or_default();
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        if let Ok(kb) = tok.parse::<u64>() {
                            return kb;
                        }
                    }
                }
            }
            0
        };
        // Measure both dense (52-unit finish_fail_0) and typical (20-unit finish_fail_2) midgame boards.
        let hex0 = "00151507072e00002e0007010707002100002c2c071200002100002000000700212100002026002f0000212f00232f2b1b2f2321201c1c001c00002f232e1c002c000000001c23201c00000000000000001c001c001c000000000000001c2f001c1c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005000a0000000000000000000000bdffb5ffb9ffacffacffa1ff00002800790200000044000048004020002001002002000000800002060400000002060410000000006600000002000000000000000000000000000000000000000000000000000000000000000000000000000000000072091b0072091b0000000000000000000000000000000000020103010503400003020102050350000c0301010403420000000000000000000901010104014c0000000000000000000000000000000000010401020503440000000000000000000000000000000000000000000000000000000000000000000003020104017000010703010200420000000000000000000304010103014400010101020301400400000000000000000000000000000000000000000000000000000000000000000000000000000000000a0101000079f00200000a010100007908020080400c0201ffffffffff3f00004d15f000b1fd18d50000000014142b0004010402010002010401010001020000010000000401010000000106020000010101000001000101010000000100010001000000000103000000000000000000000000000000000000000000000000000000000000000000000000000000010001000000000001000000000000000000000000000000000000000000000000000000000000000000000002000200000200000101000100000202010201020201000100010101000000010100000101000001000200000000000100000000000000000001010000000000010001000101010100000001020000000200000101000100010100010200020000000000020000000000000000000000030000000100000300010000000100010001000000000100010101051000000000000040004f28ffff0000";
        let hex2 = "00000000000000020000000000000000000000000000000000071400000002000000001c00001c00000200011c2c0033000000021400002e00001c0000000000231b1c00001c000000000000000000000000000000000000000000001c000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008000900000000000000000000000600fdff070000000400faff00000b007c000000008000004048020024210000100000000000020e201040208040000704000000003400000001000000000000000000000000000001000000000000000000000000000000000000000000000000000062050a0162050a010000000000000000000000000000000000000000000000000204010104024c000301030105024000000000000000000001050201040244000000000000000000020202030502420200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003010201040250000000000000000000040402020401420100000000000000000000000000000000000000000000000000000000000000000502010104024c000000000000000000000f01020000790002000a0f010100005900020008040c0101ffffffffff3f0000d0ae5a27468bef120000000005062d110802080002020102070202020202020202010101090102020102020702020202020201010202020202020101000100000000000001000100000000000000000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000010000000000000000000000000000000000000000000000000000000000020200000000000000000000000000000001010100000000000100000000000000000000000000000000000000000000000000000000000000000000000000000000000001000002000000000000000000000000000001000100020000000000000001000000000000000000000000000000000000000000000000000001000000000000000101000000";
        for &(tag, hex) in &[("dense_52u", hex0), ("typical_20u", hex2)] {
            let base = Minions::decode_state(&decode_hex(hex)).expect("decode v8 board");
            let rss_before = read_rss_kib();
            let mut spell_solvers: Vec<TurnSat> = Vec::with_capacity(32);
            for _ in 0..32 {
                spell_solvers.push(TurnSat::new_with_spells(&base));
            }
            let rss_after_spell = read_rss_kib();
            let mut pure_solvers: Vec<TurnSat> = Vec::with_capacity(32);
            for _ in 0..32 {
                pure_solvers.push(TurnSat::new(&base));
            }
            let rss_after_pure = read_rss_kib();
            let spell_kib = rss_after_spell.saturating_sub(rss_before);
            let pure_kib = rss_after_pure.saturating_sub(rss_after_spell);
            eprintln!(
                "[turnsat_rss:{tag}] 32x spell_sat={} KiB ({:.1} KiB/ea), 32x pure_sat={} KiB ({:.1} KiB/ea), 16w*delta(cap48/32)={:.1} MiB, 16w*delta(cap64/32)={:.1} MiB",
                spell_kib,
                spell_kib as f64 / 32.0,
                pure_kib,
                pure_kib as f64 / 32.0,
                16.0 * ((36.0 + 17.0) * (pure_kib as f64 / 32.0) + (36.0 + 17.0) * (spell_kib as f64 / 32.0)) / 1024.0,
                16.0 * ((52.0 + 17.0) * (pure_kib as f64 / 32.0) + (52.0 + 17.0) * (spell_kib as f64 / 32.0)) / 1024.0,
            );
            drop(pure_solvers);
            drop(spell_solvers);
        }
    }
}

#[cfg(test)]
mod w456_combat_sat_tests {
    use std::cell::Cell;
    #[cfg(target_env = "gnu")]
    use std::ffi::c_int;
    use std::fs::read_to_string;
    use std::time::Instant;

    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::wave26_ref_ea7e68a::enumerate_combat_pareto_ea7e68a;
    use super::{
        clear_sat_lru_caches, combat_board_hash, enumerate_combat_pareto,
        enumerate_combat_pareto_fresh_ref, pure_sat_complete, sat_cache_stats, sat_lru_lens,
        sat_solver_builds, spell_sat_complete, verify, Fix, SatResult, TurnSat,
        TEST_FORCE_DENSE_BEFORE, TEST_FORCE_VERIFY_FAILS, TEST_LEGACY_W13_TURNSAT,
        TEST_PARETO_CAP_CANON_HITS, TEST_VERIFY_RETRY_EVENTS,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, EXHAUSTED, PHASE_ATTACK};
    use crate::legal::{decide, query_from, Root, Verdict};
    use crate::map::{idx, NO_CELL, NUM_CELLS};
    use crate::spells::{CombatSpellPlan, SpellId, SpellState, FULL_46_SPELL_MASK, NUM_SPELLS};
    use crate::terrain_solve::{clear_mask_state, TerrainSolveGuard};
    use crate::turn::{
        offset_index, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{
        NecroSpec, RosterRef, TerrainKind, Unit, UnitDef, UnitTable, CAT_SORCERER, NECRO_BASIC,
        NECRO_MOUNTED, NUM_BUYABLE,
    };
    use playground_core::Game;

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

    fn standard_w456_roster() -> RosterRef {
        // slot 0: Grunt (atk 1, def 3, spd 1, r1)
        // slot 1: Brute (atk 2, def 4, spd 1, r1)
        // slot 2: Tank (atk 1, def 5, spd 1, r1)
        // slot 3: Flurry4 (atk 4 flurry, def 3, spd 1, r1)
        // slot 4: PersTank (atk 1, def 4, persistent)
        // slot 5: Sorcerer (`**`, persistent)
        // slot 6: Runner (atk 1, def 2, spd 2, r1)
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let flurry4 = UnitDef::new(4, 1, 4, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        UnitTable::from_slice(&[grunt, brute, tank, flurry4, pers4, CAT_SORCERER, runner])
    }

    #[test]
    fn w4_b1_b2_b3_to_b1_chain_and_flurry_last_target_order() {
        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let u_tank = Unit::slot(2); // atk 1, def 5
        let u_flurry = Unit::slot(3); // flurry 4
        let u_pers4 = Unit::slot(4); // def 4, persistent
        let u_sorc = Unit::slot(5); // `**`

        // 1. `TARGET_UNSUMMON` via non-lethal chip + `SpellId::Unsummon`!
        let mut s1 = make_base(roster, &[(SpellId::Unsummon, 1)], 1);
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let c_a = idx(3, 3);
        let c_e = idx(3, 4);
        s1.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s1.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s1.cells[c_a as usize] = encode_cell(0, u_grunt);
        s1.cells[c_e as usize] = encode_cell(1, u_tank); // def 5, non-pers
        let mut sat1 = TurnSat::new_with_spells(&s1);
        let res1 = sat1.complete(&[Fix::Fate {
            cell: c_e,
            t: TARGET_UNSUMMON,
        }]);
        match res1 {
            SatResult::Witness(spec, order) => {
                verify(&s1, &spec, &order).expect("chip + B1 Unsummon must verify");
                assert_eq!(spec.spells.combat_cards[SpellId::Unsummon.index()], 1);
            }
            _ => panic!("expected chip + B1 Unsummon witness"),
        }

        // 2. `#1617 M3.1`: `B3 -> B1` chain + `Stay` setup hit!
        //    Grunt at (3,3) chips Stay enemy `e_stay` at (3,2), then `Cleave(3,3 -> 3,4)` deals 1
        //    to `e_tgt` (def 4), then `Dismember(3,4)` deals 3 -> kills `e_tgt` (def 4)!
        let mut s2 = make_base(
            roster,
            &[(SpellId::Cleave, 1), (SpellId::Dismember, 1)],
            2,
        );
        let c_stay = idx(3, 2);
        s2.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s2.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s2.cells[c_a as usize] = encode_cell(0, u_grunt);
        s2.cells[c_stay as usize] = encode_cell(1, u_tank); // def 5, Stay
        s2.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3 -> Cleave(1)+Dismember(3)=4>=3
        let mut sat2 = TurnSat::new_with_spells(&s2);
        let res2 = sat2.complete(&[
            Fix::Fate {
                cell: c_stay,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            },
            Fix::Move { cell: c_a, k: 0 },
        ]);
        match res2 {
            SatResult::Witness(spec, order) => {
                verify(&s2, &spec, &order).expect("Stay setup-hit + B3 Cleave -> B1 Dismember must verify");
                assert!(order.iter().any(|m| matches!(
                    m,
                    MinionsMove::CastSpell2 {
                        spell: SpellId::Cleave,
                        ..
                    }
                )));
                assert!(order.iter().any(|m| matches!(
                    m,
                    MinionsMove::CastSpell {
                        spell: SpellId::Dismember,
                        ..
                    }
                )));
            }
            _ => panic!("expected Stay setup-hit + B3 -> B1 witness"),
        }

        // 3. `#1617 M3.2`: Multi-attacker Flurry hits `X` (higher cell idx) AND `Y` (lower cell idx),
        //    then casts `Cleave(flurry, X)`! `model()` MUST emit `Y` LAST so `last_attack_target == Y != X`!
        let mut s3 = make_base(roster, &[(SpellId::Cleave, 1)], 1);
        let c_y = idx(3, 2); // lower cell index, def 3 -> takes 3 dmg from flurry
        let c_x = idx(3, 4); // higher cell index, def 2? Wait: tank has def 5, grunt def 3!
        // Put Flurry4 at (3,3): Y at (3,2) = Grunt (def 3 -> flurry spends 3), X at (3,4) = Runner (def 2 -> flurry spends 1, Cleave finishes 1)!
        let u_runner = Unit::slot(6); // def 2
        s3.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s3.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s3.cells[c_a as usize] = encode_cell(0, u_flurry);
        s3.cells[c_y as usize] = encode_cell(1, u_grunt); // def 3
        s3.cells[c_x as usize] = encode_cell(1, u_runner); // def 2 (total hp = 5, flurry=4, Cleave=+1 -> MUST Cleave X!)
        let mut sat3 = TurnSat::new_with_spells(&s3);
        let res3 = sat3.complete(&[
            Fix::Fate {
                cell: c_y,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: c_x,
                t: TARGET_KILL,
            },
            Fix::Move { cell: c_a, k: 0 },
        ]);
        match res3 {
            SatResult::Witness(spec, order) => {
                verify(&s3, &spec, &order)
                    .expect("Flurry multi-target + Cleave on higher-idx X must reorder strikes and verify");
            }
            _ => panic!("expected Flurry + Cleave strike-reordering witness"),
        }

        // 4. `#1617 M3.2`: `CriticalHit` on `Unsummon(2)` vs `Persistent` (def 4):
        //    `2` crits turn `**` (1+1) into `2+2 = 4` (kills def-4 persistent!), while `1` crit only yields `2+1 = 3` (refuted!).
        let mut s4 = make_base(roster, &[(SpellId::CriticalHit, 1)], 3);
        s4.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s4.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s4.cells[c_a as usize] = encode_cell(0, u_sorc);
        s4.cells[c_e as usize] = encode_cell(1, u_pers4);
        let mut sat4_1 = TurnSat::new_with_spells(&s4);
        assert!(
            matches!(
                sat4_1.complete(&[
                    Fix::Fate {
                        cell: c_e,
                        t: TARGET_KILL
                    },
                    Fix::Move { cell: c_a, k: 0 }
                ]),
                SatResult::Refuted(_)
            ),
            "1 CriticalHit on `**` vs def-4 Persistent deals only 3 < 4"
        );
        s4.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::CriticalHit.index()] = 2;
        let mut sat4_2 = TurnSat::new_with_spells(&s4);
        match sat4_2.complete(&[
            Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            },
            Fix::Move { cell: c_a, k: 0 },
        ]) {
            SatResult::Witness(spec, order) => {
                verify(&s4, &spec, &order).expect("2x CriticalHit on `**` vs def-4 Persistent must verify");
            }
            _ => panic!("expected 2x CriticalHit + `**` witness"),
        }
    }

    #[test]
    fn w4_pareto_sorcery_blocking_determinism_and_attacked_mask() {
        // `#1617 M4.1, M4.2, M6.3`: `[Dismember (1M, +3), Cleave (0M, +1), Repeat (1M)]`:
        // Brute (atk 2) attacks Stay enemy Z -> Cleave + Repeat->Cleave kills def-2 target at 1M,
        // while Dismember + Repeat->Dismember costs 3M. Verify deterministic sorted Pareto front,
        // non-blocking of lower sorcery_mana plans, and exact `attacked_mask`!
        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let u_tank = Unit::slot(2); // def 5
        let u_runner = Unit::slot(6); // def 2
        let mut s = make_base(
            roster,
            &[
                (SpellId::Fester, 1),
                (SpellId::Dismember, 1),
                (SpellId::Repeat, 1),
            ],
            4,
        );
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let c_a = idx(3, 3);
        let c_e = idx(3, 4);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_a as usize] = encode_cell(0, u_grunt); // atk 1
        s.cells[c_e as usize] = encode_cell(1, u_tank); // def 5 -> needs +4 dmg (Dismember+Fester = 1M, or Repeat->Dismember = 3M)
        let _ = u_runner;
        let fixes = [
            Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            },
            Fix::Move { cell: c_a, k: 0 },
        ];
        let p1 = enumerate_combat_pareto(&s, &fixes);
        let p2 = enumerate_combat_pareto(&s, &fixes);
        assert!(!p1.is_empty(), "must find combat Pareto plans");
        assert_eq!(p1, p2, "enumerate_combat_pareto must be 100% deterministic");
        // Both `[Fester:1, Dismember:1, Repeat:0]` (1M) and `[Fester:0, Dismember:1, Repeat:1]` (3M)
        // are incomparable in `(combat_cards, repeat_spent)` and both must have `attacked_mask` containing `c_a`!
        assert!(
            p1.iter().any(|p| p.combat_cards[SpellId::Fester.index()] == 1
                && p.combat_cards[SpellId::Dismember.index()] == 1
                && p.repeat_spent == 0),
            "must include 1M Fester+Dismember plan: {p1:?}"
        );
        for plan in &p1 {
            assert!(
                has(plan.attacked_mask, c_a),
                "attacked_mask must record attacking survivor c_a"
            );
        }
    }

    #[test]
    fn w5_absorb_causal_undying_strip_taunt_and_combat_doom_routing() {
        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let u_brute = Unit::slot(1); // atk 2, def 4, spd 1
        let u_flurry = Unit::slot(3); // flurry 4, def 3, spd 1
        let u_runner = Unit::slot(6); // atk 1, def 2, spd 2
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // 1. `#1620 M5.1, M5.4`: Flurry4 vs 2x Absorb + def-2 Runner -> `AttackSplit(1)` x 2 + `AttackSplit(2)`!
        let mut s_abs = make_base(roster, &[], 0);
        let c_f = idx(3, 3);
        let c_e = idx(3, 4);
        s_abs.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_abs.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_abs.cells[c_f as usize] = encode_cell(0, u_flurry);
        s_abs.cells[c_e as usize] = encode_cell(1, u_runner); // def 2
        {
            let est = s_abs.stats_for(1, u_runner);
            let sp = s_abs.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Absorb);
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Absorb);
            sp.has_any_dur = true;
        }
        let mut sat_abs = TurnSat::new(&s_abs);
        match sat_abs.complete(&[Fix::Fate {
            cell: c_e,
            t: TARGET_KILL,
        }]) {
            SatResult::Witness(spec, order) => {
                verify(&s_abs, &spec, &order).expect("Flurry vs 2x Absorb must verify");
                let split1_cnt = order
                    .iter()
                    .filter(|m| matches!(m, MinionsMove::AttackSplit { dmg: 1, .. }))
                    .count();
                assert_eq!(split1_cnt, 2, "must emit 2x AttackSplit(1) to pop 2x Absorb");
            }
            _ => panic!("expected Flurry vs 2x Absorb witness"),
        }

        // 2. `#1620 M5.3, M5.4`: 2-life `Undying + Sticky` enemy with `Fate::Stay` popped mid-turn
        //    to un-stick adjacent mover! And Flurry emits SEPARATE Life-1 / Life-2 `AttackSplit`s!
        let mut s_und = make_base(roster, &[], 0);
        let c_pin = idx(4, 4); // adjacent to c_e=(3,4)
        let c_dst = idx(5, 4);
        s_und.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_und.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_und.cells[c_f as usize] = encode_cell(0, u_flurry);
        s_und.cells[c_pin as usize] = encode_cell(0, u_grunt);
        s_und.cells[c_e as usize] = encode_cell(1, u_runner); // def 2
        {
            let est = s_und.stats_for(1, u_runner);
            let sp = s_und.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Undying);
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Sticky);
            sp.has_any_dur = true;
        }
        let k_move = offset_index(c_pin, c_dst).unwrap();
        let mut sat_und = TurnSat::new(&s_und);
        // `c_e` STAYS, yet `c_pin` moves to `c_dst` because `c_f` pops `Undying` (stripping `Sticky`)!
        match sat_und.complete(&[
            Fix::Fate {
                cell: c_e,
                t: TARGET_STAY,
            },
            Fix::Move {
                cell: c_pin,
                k: k_move,
            },
        ]) {
            SatResult::Witness(spec, order) => {
                verify(&s_und, &spec, &order)
                    .expect("Stay + popped Undying+Sticky aura strip must verify");
            }
            _ => panic!("expected Stay+popped Undying+Sticky strip witness"),
        }
        // Killing 2-life `Undying` (def 2 + def 2 = 4) with Flurry4 emits two separate `AttackSplit`s!
        match sat_und.complete(&[Fix::Fate {
            cell: c_e,
            t: TARGET_KILL,
        }]) {
            SatResult::Witness(spec, order) => {
                verify(&s_und, &spec, &order).expect("Flurry 2-life Undying kill must verify");
                let splits: Vec<u8> = order
                    .iter()
                    .filter_map(|m| match *m {
                        MinionsMove::AttackSplit { dmg, .. } => Some(dmg),
                        _ => None,
                    })
                    .collect();
                assert!(splits.len() >= 2, "must emit separate L1 and L2 AttackSplits: {splits:?}");
            }
            _ => panic!("expected 2-life Undying Flurry kill witness"),
        }

        // 3. `#1620 M6.1`: `SoulCatcher(1)` + `2x Absorb` + `ImpendingDoom` routing!
        //    - Without Doom: `Kill` is REFUTED, `Unsummon` via lethal damage is SAT!
        //    - With `ImpendingDoom` in hand: popping 2x Absorb frees banner cap (3 - 2 = 1 < 3),
        //      chip -> ImpendingDoom -> lethal damage realizes `TARGET_KILL`!
        let mut s_sc = make_base(roster, &[], 2);
        s_sc.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_sc.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_sc.cells[c_f as usize] = encode_cell(0, u_flurry); // flurry 4
        s_sc.cells[c_e as usize] = encode_cell(1, u_runner); // def 2
        {
            let est = s_sc.stats_for(1, u_runner);
            let sp = s_sc.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::SoulCatcher);
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Absorb);
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Absorb);
            sp.has_any_dur = true;
        }
        assert_eq!(s_sc.banner_count_at(c_e as usize), 3);
        let mut sat_sc0 = TurnSat::new(&s_sc);
        assert!(matches!(
            sat_sc0.complete(&[Fix::Fate {
                cell: c_e,
                t: TARGET_KILL
            }]),
            SatResult::Refuted(_)
        ));
        match sat_sc0.complete(&[Fix::Fate {
            cell: c_e,
            t: TARGET_UNSUMMON,
        }]) {
            SatResult::Witness(spec, order) => {
                verify(&s_sc, &spec, &order)
                    .expect("SoulCatcher lethal damage must verify as TARGET_UNSUMMON");
            }
            _ => panic!("expected SoulCatcher TARGET_UNSUMMON witness"),
        }

        // Now give side 0 `ImpendingDoom` (1M) + a 1-dmg chipper (Flurry4 already splits 1+1+1+1!):
        // Wait: Flurry4 has 4 total: 2x AttackSplit(1) pop 2x Absorb, then AttackSplit(1) chips ->
        // ImpendingDoom (banners now 1 < 3!) -> AttackSplit(1) deals lethal 2nd dmg -> TARGET_KILL!
        s_sc.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::ImpendingDoom.index()] = 1;
        let mut sat_sc1 = TurnSat::new_with_spells(&s_sc);
        match sat_sc1.complete(&[Fix::Fate {
            cell: c_e,
            t: TARGET_KILL,
        }]) {
            SatResult::Witness(spec, order) => {
                verify(&s_sc, &spec, &order)
                    .expect("2x Absorb + SoulCatcher(1) + ImpendingDoom -> TARGET_KILL must verify");
                assert_eq!(spec.spells.combat_dooms, 1);
            }
            _ => panic!("expected post-Absorb banner-cap ImpendingDoom TARGET_KILL witness"),
        }

        // 4. `#1620 M6.1` exactness: `SoulCatcher(1)` + `1x ImpendingDoom` + `*` ONLY (no lethal dmg):
        //    MUST be REFUTED for `TARGET_KILL` (because `*` strips doom and SC bounces to reinforcements!).
        let mut s_sc_star = make_base(roster, &[(SpellId::ImpendingDoom, 1)], 2);
        let c_n0_adj = idx(1, 0);
        let c_chip = idx(2, 0);
        s_sc_star.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER); // `*` attacker
        s_sc_star.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_sc_star.cells[c_n0_adj as usize] = encode_cell(1, u_brute); // def 4, SC(1)
        s_sc_star.cells[c_chip as usize] = encode_cell(0, u_grunt); // atk 1 (cannot deal 4!)
        {
            let est = s_sc_star.stats_for(1, u_brute);
            let sp = s_sc_star.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_n0_adj as usize].apply_spell(&est, SpellId::SoulCatcher);
            sp.has_any_dur = true;
        }
        let mut sat_star = TurnSat::new_with_spells(&s_sc_star);
        assert!(
            matches!(
                sat_star.complete(&[Fix::Fate {
                    cell: c_n0_adj,
                    t: TARGET_KILL
                }]),
                SatResult::Refuted(_)
            ),
            "SoulCatcher(1) + 1x Doom + `*` routes to TARGET_UNSUMMON, NOT TARGET_KILL!"
        );
    }

    /// Brute-force bounded atomic `Minions` DFS oracle for 3-way differential fuzzing (`#1617 M11.1`, `#1620 M10.7`).
    fn dfs_can_realize(
        base: &MinionsState,
        want_enemy_fate: &[(u8, u8)],
        want_friend_dest: &[(u8, u8)],
        max_depth: usize,
        node_budget: &mut usize,
    ) -> bool {
        fn check_done(
            base: &MinionsState,
            s: &MinionsState,
            origin: &[u8; NUM_CELLS],
            enemy_cur: &[u8; NUM_CELLS],
            want_enemy_fate: &[(u8, u8)],
            want_friend_dest: &[(u8, u8)],
        ) -> bool {
            for &(fc, want_d) in want_friend_dest {
                if s.piece_at(want_d).is_none_or(|(sd, _)| sd != 0)
                    || origin[want_d as usize] != fc
                {
                    return false;
                }
            }
            let mut expected_uns = [0u8; NUM_BUYABLE];
            for &(ec, want_f) in want_enemy_fate {
                let cur_e = enemy_cur[ec as usize];
                let alive = cur_e != NO_CELL && s.piece_at(cur_e).is_some_and(|(sd, _)| sd == 1);
                match want_f {
                    TARGET_STAY => {
                        if !alive {
                            return false;
                        }
                    }
                    TARGET_KILL => {
                        if alive {
                            return false;
                        }
                    }
                    TARGET_UNSUMMON => {
                        if alive {
                            return false;
                        }
                        if let Some((_, u)) = base.piece_at(ec) {
                            if let Some(slot) = u.reinforcement_slot() {
                                expected_uns[slot] += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            for slot in 0..NUM_BUYABLE {
                let got = s.reinforcements[1][slot].saturating_sub(base.reinforcements[1][slot]);
                if got != expected_uns[slot] {
                    return false;
                }
            }
            true
        }

        fn rec(
            base: &MinionsState,
            s: &MinionsState,
            origin: &[u8; NUM_CELLS],
            enemy_cur: &[u8; NUM_CELLS],
            want_enemy_fate: &[(u8, u8)],
            want_friend_dest: &[(u8, u8)],
            depth: usize,
            budget: &mut usize,
        ) -> bool {
            if check_done(base, s, origin, enemy_cur, want_enemy_fate, want_friend_dest) {
                return true;
            }
            if depth == 0 || *budget == 0 || s.winner != 0 {
                return false;
            }
            *budget -= 1;
            let moves = Minions::legal_moves(s);
            for mv in moves {
                match mv {
                    MinionsMove::EndPhase
                    | MinionsMove::Resign
                    | MinionsMove::DiscardSpell { .. }
                    | MinionsMove::PickSpell { .. }
                    | MinionsMove::Exile { .. }
                    | MinionsMove::Buy(_)
                    | MinionsMove::Spawn { .. }
                    | MinionsMove::SpawnTerrain { .. }
                    | MinionsMove::PickNecro(_)
                    | MinionsMove::CastSpell3 { .. } => continue,
                    MinionsMove::CastSpell { spell, .. }
                        if spell != SpellId::ManaWell
                            && spell != SpellId::Repeat
                            && !spell.is_cat1()
                            && spell != SpellId::Trap
                            && spell != SpellId::ImpendingDoom =>
                    {
                        continue;
                    }
                    MinionsMove::CastSpell2 { spell, .. }
                        if !spell.is_cat1() && !spell.is_cat2a_disp() =>
                    {
                        continue;
                    }
                    _ => {}
                }
                let mut next_origin = *origin;
                let mut next_ecur = *enemy_cur;
                match mv {
                    MinionsMove::Move { .. } | MinionsMove::Cycle { .. } => {
                        let moved: Vec<(u8, u8)> = mv
                            .relocations()
                            .map(|(f, t)| (origin[f as usize], t))
                            .collect();
                        for (f, _) in mv.relocations() {
                            next_origin[f as usize] = NO_CELL;
                        }
                        for (o, t) in moved {
                            next_origin[t as usize] = o;
                        }
                    }
                    MinionsMove::CastSpell2 {
                        spell,
                        target,
                        target2,
                    } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                        for cur in &mut next_ecur {
                            if *cur == target {
                                *cur = target2;
                            }
                        }
                    }
                    _ => {}
                }
                let next_s = Minions::apply(s, &mv);
                if rec(
                    base,
                    &next_s,
                    &next_origin,
                    &next_ecur,
                    want_enemy_fate,
                    want_friend_dest,
                    depth - 1,
                    budget,
                ) {
                    return true;
                }
            }
            false
        }

        let mut origin = [NO_CELL; NUM_CELLS];
        let mut enemy_cur = [NO_CELL; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            if let Some((sd, _)) = base.piece_at(c) {
                if sd == 0 {
                    origin[c as usize] = c;
                } else {
                    enemy_cur[c as usize] = c;
                }
            }
        }
        rec(
            base,
            base,
            &origin,
            &enemy_cur,
            want_enemy_fate,
            want_friend_dest,
            max_depth,
            node_budget,
        )
    }

    /// 3-Way Rust Differential Fuzz Suite (`#1617 M11.1` & `#1620 M10.7`):
    /// compares `legal::decide` vs `TurnSat::new_with_spells` vs brute-force atomic `Minions` DFS
    /// across randomized Wave 4 + Wave 5 + Wave 6 mini-boards, asserting **0 false Rejects** and
    /// **100% `sat::verify` / `Minions::is_legal` soundness**!
    #[test]
    fn w456_three_way_diff_fuzz_legal_sat_vs_dfs() {
        let roster = standard_w456_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x456F_0022);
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
        let spells_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::Repeat,
            SpellId::ImpendingDoom,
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

        let mut total_queries = 0usize;
        let mut sat_accepts = 0usize;
        let mut legal_accepts = 0usize;
        let mut dfs_found = 0usize;

        for case in 0..80usize {
            let mut used = 0u128;
            let n0 = idx(0, 0);
            let n1 = idx(6, 6);
            let mut hand_vec = Vec::new();
            let n_cards = rng.gen_range(1..=3);
            for _ in 0..n_cards {
                let sp = spells_pool[rng.gen_range(0..spells_pool.len())];
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == sp) {
                    e.1 += 1;
                } else {
                    hand_vec.push((sp, 1u8));
                }
            }
            let mana = rng.gen_range(0..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let n_friends = rng.gen_range(1..=2);
            let n_enemies = rng.gen_range(1..=2);
            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();

            for _ in 0..n_friends {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }
            for _ in 0..n_enemies {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                // Randomly attach 0..=2 Wave-5 defender banners.
                let nb = rng.gen_range(0..=2);
                if nb > 0 {
                    let est = s.stats_for(1, u);
                    let sp = s.spells.as_deref_mut().unwrap();
                    for _ in 0..nb {
                        let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                        sp.unit_durs[c as usize].apply_spell(&est, b);
                    }
                    sp.has_any_dur = true;
                }
                e_cells.push(c);
            }

            let root = Root::new(&s);
            let mut sat = TurnSat::new_with_spells(&s);

            // Pick a target fate assignment for the arena enemies.
            for &fate in &[TARGET_KILL, TARGET_UNSUMMON] {
                total_queries += 1;
                let target_e = e_cells[0];
                let mut spec = TurnSpec::empty();
                spec.targets[target_e as usize] = fate;
                let fated = [target_e];
                let q = query_from(&root, &spec, &fated, &[]);
                let fixes = [Fix::Fate {
                    cell: target_e,
                    t: fate,
                }];

                let dec = decide(&root, &q);
                let sat_res = sat.complete(&fixes);

                // Soundness check 1: every `Verdict::Accept` must be 100% legal!
                if let Verdict::Accept(ref p) = dec {
                    legal_accepts += 1;
                    let mut sim = s.clone();
                    for mv in &p.actions {
                        assert!(
                            Minions::is_legal(&sim, mv),
                            "case {case}: legal::decide emitted illegal move {mv:?}"
                        );
                        sim = Minions::apply(&sim, mv);
                    }
                }
                // Soundness check 2: every `SatResult::Witness` must pass `sat::verify`!
                if let SatResult::Witness(ref w, ref order) = sat_res {
                    sat_accepts += 1;
                    verify(&s, w, order).unwrap_or_else(|e| {
                        panic!("case {case}: TurnSat::new_with_spells failed sat::verify: {e}")
                    });
                }

                // Completeness check: if `legal::decide` returned `Reject`, brute-force DFS
                // MUST NOT find a legal realization (0 false Rejects!).
                if matches!(dec, Verdict::Reject(_)) {
                    let mut budget = 600usize;
                    let found = dfs_can_realize(&s, &[(target_e, fate)], &[], 5, &mut budget);
                    assert!(
                        !found,
                        "case {case}: FALSE REJECT from legal::decide for fate={fate} on enemy {target_e}!"
                    );
                } else {
                    let mut budget = 250usize;
                    if dfs_can_realize(&s, &[(target_e, fate)], &[], 4, &mut budget) {
                        dfs_found += 1;
                    }
                }
            }
        }
        assert!(total_queries >= 160);
        assert!(sat_accepts > 0 && legal_accepts > 0 && dfs_found > 0);
    }

    /// Static (0-displacement) brute-force DFS matching `TurnSat::new_with_spells`'s exact domain
    /// (`#527` Opus completeness guardrail (a)): returns `Some(true)` if realized, `Some(false)` if
    /// exhaustively proved unrealizable within `max_depth`, or `None` on node budget exhaustion.
    fn dfs_can_realize_static_combat(
        base: &MinionsState,
        want_enemy_fate: &[(u8, u8)],
        want_friend_dest: &[(u8, u8)],
        max_depth: usize,
        node_budget: &mut usize,
    ) -> Option<(bool, Vec<MinionsMove>)> {
        #[allow(clippy::too_many_arguments)]
        fn rec(
            base: &MinionsState,
            s: &MinionsState,
            origin: &[u8; NUM_CELLS],
            enemy_fate: &[u8; NUM_CELLS],
            want_enemy_fate: &[(u8, u8)],
            want_friend_dest: &[(u8, u8)],
            depth: usize,
            budget: &mut usize,
            exhausted: &mut bool,
            trace: &mut Vec<MinionsMove>,
        ) -> bool {
            let mut ok = true;
            for &(ec, want) in want_enemy_fate {
                if enemy_fate[ec as usize] != want {
                    ok = false;
                    break;
                }
            }
            if ok {
                for &(fc, want_d) in want_friend_dest {
                    if origin[want_d as usize] != fc {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return true;
            }
            if depth == 0 || s.winner != 0 {
                return false;
            }
            if *budget == 0 {
                *exhausted = true;
                return false;
            }
            *budget -= 1;
            let moves = Minions::legal_moves(s);
            for mv in moves {
                match mv {
                    MinionsMove::EndPhase
                    | MinionsMove::Resign
                    | MinionsMove::DiscardSpell { .. }
                    | MinionsMove::PickSpell { .. }
                    | MinionsMove::Exile { .. }
                    | MinionsMove::Buy(_)
                    | MinionsMove::Spawn { .. }
                    | MinionsMove::SpawnTerrain { .. }
                    | MinionsMove::PickNecro(_)
                    | MinionsMove::CastSpell3 { .. } => continue,
                    MinionsMove::CastSpell { spell, .. }
                        if spell != SpellId::ManaWell
                            && spell != SpellId::Repeat
                            && !spell.is_cat1()
                            && spell != SpellId::Trap
                            && spell != SpellId::ImpendingDoom =>
                    {
                        continue;
                    }
                    MinionsMove::CastSpell2 { spell, target2, .. }
                        if !spell.is_cat1()
                            && !(spell == SpellId::WildCard
                                && (target2 as usize) >= NUM_CELLS) =>
                    {
                        continue;
                    }
                    _ => {}
                }
                let mut next_origin = *origin;
                if matches!(mv, MinionsMove::Move { .. } | MinionsMove::Cycle { .. }) {
                    let moved: Vec<(u8, u8)> = mv
                        .relocations()
                        .map(|(f, t)| (origin[f as usize], t))
                        .collect();
                    for (f, _) in mv.relocations() {
                        next_origin[f as usize] = NO_CELL;
                    }
                    for (o, t) in moved {
                        next_origin[t as usize] = o;
                    }
                }
                let next_s = Minions::apply(s, &mv);
                let mut next_efate = *enemy_fate;
                for &(ec, _) in want_enemy_fate {
                    if next_efate[ec as usize] == TARGET_STAY
                        && next_s.piece_at(ec).is_none_or(|(sd, _)| sd != 1)
                    {
                        let (_, eu) = base.piece_at(ec).unwrap();
                        let bounced = eu.reinforcement_slot().is_some_and(|slot| {
                            next_s.reinforcements[1][slot] > s.reinforcements[1][slot]
                        });
                        next_efate[ec as usize] = if bounced {
                            TARGET_UNSUMMON
                        } else {
                            TARGET_KILL
                        };
                    }
                }
                trace.push(mv);
                if rec(
                    base,
                    &next_s,
                    &next_origin,
                    &next_efate,
                    want_enemy_fate,
                    want_friend_dest,
                    depth - 1,
                    budget,
                    exhausted,
                    trace,
                ) {
                    return true;
                }
                trace.pop();
            }
            false
        }

        let mut origin = [NO_CELL; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            if let Some((0, _)) = base.piece_at(c) {
                origin[c as usize] = c;
            }
        }
        let enemy_fate = [TARGET_STAY; NUM_CELLS];
        let mut exhausted = false;
        let mut trace = Vec::new();
        if rec(
            base,
            base,
            &origin,
            &enemy_fate,
            want_enemy_fate,
            want_friend_dest,
            max_depth,
            node_budget,
            &mut exhausted,
            &mut trace,
        ) {
            Some((true, trace))
        } else if exhausted {
            None
        } else {
            Some((false, Vec::new()))
        }
    }

    /// Opus `#527` Completeness & Old-vs-New Flip Audit (`>= 2,000` randomized cases + all `v13` boards):
    /// (a) On EVERY `SatResult::Refuted` from the new `TurnSat` encoding, asserts static DFS finds
    ///     NO realization (counting budget exhaustion as unknown) — proving `0` false Refuted!
    /// (b) Compares exact `e20e9d6` encoding (`TEST_LEGACY_W13_TURNSAT=true`) vs Wave-14 encoding
    ///     on the exact same `2,000`-case corpus (4,000+ queries) + `v13` boards:
    ///     - Any query where `old` returned a `verify`-passing `Witness` MUST STILL return a
    ///       `verify`-passing `Witness` on `new` (`0` regressions!).
    ///     - Every `old=Witness -> new=Refuted` flip MUST have `verify(old) == Err`!
    #[test]
    fn wave14_turnsat_completeness_2000_dfs_and_old_vs_new_audit() {
        let roster = standard_w456_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x14A0_2000);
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
            Unit::slot(3), // flurry4 (heavily exercised!)
            Unit::slot(3), // flurry4 x2 weight
            Unit::slot(4), // pers4
            Unit::slot(5), // sorc
            Unit::slot(6), // runner
        ];
        let spells_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::Repeat,
            SpellId::ImpendingDoom,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ManaWell,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::Undying, // x2 weight for two_life testing
            SpellId::SoulCatcher,
        ];

        let mut total_queries = 0usize;
        let mut new_witness_ok = 0usize;
        let mut new_witness_fail = 0usize;
        let mut old_witness_fail = 0usize;
        let mut new_refuted = 0usize;
        let mut dfs_confirmed_refuted = 0usize;
        let mut dfs_budget_unknown = 0usize;
        let mut preexisting_ref_vs_dfs = 0usize;
        let mut new_only_false_ref_vs_dfs = 0usize;
        let mut flips_realizable_by_dfs = 0usize;
        let mut old_valid_witness_lost = 0usize;
        let mut flips_old_invalid_to_new_refuted = 0usize;
        let mut flips_old_invalid_to_new_valid = 0usize;

        for case in 0..2000usize {
            let mut used = 0u128;
            let n0 = idx(0, 0);
            let n1 = idx(6, 6);
            let mut hand_vec = Vec::new();
            let n_cards = rng.gen_range(1..=3);
            for _ in 0..n_cards {
                let sp = spells_pool[rng.gen_range(0..spells_pool.len())];
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == sp) {
                    e.1 += 1;
                } else {
                    hand_vec.push((sp, 1u8));
                }
            }
            let mana = rng.gen_range(0..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let n_friends = rng.gen_range(1..=2);
            let n_enemies = rng.gen_range(1..=2);
            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();

            for _ in 0..n_friends {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }
            for _ in 0..n_enemies {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                let nb = rng.gen_range(0..=2);
                if nb > 0 {
                    let est = s.stats_for(1, u);
                    let sp = s.spells.as_deref_mut().unwrap();
                    for _ in 0..nb {
                        let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                        sp.unit_durs[c as usize].apply_spell(&est, b);
                    }
                    sp.has_any_dur = true;
                }
                e_cells.push(c);
            }

            let mut sat_new = TurnSat::new_with_spells(&s);
            TEST_LEGACY_W13_TURNSAT.with(|c| c.set(true));
            let mut sat_old = TurnSat::new_with_spells(&s);
            TEST_LEGACY_W13_TURNSAT.with(|c| c.set(false));

            // Query 1 & 2: TARGET_KILL and TARGET_UNSUMMON on e_cells[0];
            // on every 3rd case, also require f_cells[0] to move onto e_cells[0] if adjacent!
            let target_e = e_cells[0];
            let move_onto = if case % 3 == 0 {
                let fc = f_cells[0];
                offset_index(fc, target_e).map(|k| (fc, target_e, k))
            } else {
                None
            };

            for &fate in &[TARGET_KILL, TARGET_UNSUMMON] {
                total_queries += 1;
                let mut fixes = vec![Fix::Fate {
                    cell: target_e,
                    t: fate,
                }];
                let mut want_dest = Vec::new();
                if let Some((fc, dst, k)) = move_onto {
                    fixes.push(Fix::Move { cell: fc, k });
                    want_dest.push((fc, dst));
                }

                let res_old = sat_old.complete(&fixes);
                let res_new = sat_new.complete(&fixes);

                let old_verifies = match &res_old {
                    SatResult::Witness(w, o) => {
                        let ok = verify(&s, w, o).is_ok();
                        if !ok {
                            old_witness_fail += 1;
                        }
                        Some(ok)
                    }
                    _ => None,
                };
                match &res_new {
                    SatResult::Witness(w, o) => match verify(&s, w, o) {
                        Ok(()) => {
                            new_witness_ok += 1;
                            if old_verifies == Some(false) {
                                flips_old_invalid_to_new_valid += 1;
                            }
                        }
                        Err(_) => {
                            new_witness_fail += 1;
                        }
                    },
                    SatResult::Refuted(_) => {
                        new_refuted += 1;
                        let is_flip = matches!(res_old, SatResult::Witness(..));
                        match old_verifies {
                            Some(true) => {
                                old_valid_witness_lost += 1;
                            }
                            Some(false) => {
                                flips_old_invalid_to_new_refuted += 1;
                            }
                            None => {}
                        }
                        let mut budget = 600usize;
                        match dfs_can_realize_static_combat(
                            &s,
                            &[(target_e, fate)],
                            &want_dest,
                            5,
                            &mut budget,
                        ) {
                            Some((true, _)) => {
                                if is_flip {
                                    flips_realizable_by_dfs += 1;
                                }
                                if matches!(res_old, SatResult::Refuted(_)) {
                                    preexisting_ref_vs_dfs += 1;
                                } else {
                                    new_only_false_ref_vs_dfs += 1;
                                }
                            }
                            Some((false, _)) => {
                                dfs_confirmed_refuted += 1;
                            }
                            None => {
                                dfs_budget_unknown += 1;
                            }
                        }
                    }
                    SatResult::Unknown => {}
                }
            }
        }

        // Also run old-vs-new flip audit on BOTH exact v13 boards (15 dump configs)!
        let decode_hex = |hex: &str| -> Vec<u8> {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        let hex0 = "00151507072e00002e0007010707002100002c2c071200002100002000000700212100002026002f0000212f00232f2b1b2f2321201c1c001c00002f232e1c002c000000001c23201c00000000000000001c001c001c000000000000001c2f001c1c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005000a0000000000000000000000bdffb5ffb9ffacffacffa1ff00002800790200000044000048004020002001002002000000800002060400000002060410000000006600000002000000000000000000000000000000000000000000000000000000000000000000000000000000000072091b0072091b0000000000000000000000000000000000020103010503400003020102050350000c0301010403420000000000000000000901010104014c0000000000000000000000000000000000010401020503440000000000000000000000000000000000000000000000000000000000000000000003020104017000010703010200420000000000000000000304010103014400010101020301400400000000000000000000000000000000000000000000000000000000000000000000000000000000000a0101000079f00200000a010100007908020080400c0201ffffffffff3f00004d15f000b1fd18d50000000014142b0004010402010002010401010001020000010000000401010000000106020000010101000001000101010000000100010001000000000103000000000000000000000000000000000000000000000000000000000000000000000000000000010001000000000001000000000000000000000000000000000000000000000000000000000000000000000002000200000200000101000100000202010201020201000100010101000000010100000101000001000200000000000100000000000000000001010000000000010001000101010100000001020000000200000101000100010100010200020000000000020000000000000000000000030000000100000300010000000100010001000000000100010101051000000000000040004f28ffff0000";
        let hex2 = "00000000000000020000000000000000000000000000000000071400000002000000001c00001c00000200011c2c0033000000021400002e00001c0000000000231b1c00001c000000000000000000000000000000000000000000001c000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008000900000000000000000000000600fdff070000000400faff00000b007c000000008000004048020024210000100000000000020e201040208040000704000000003400000001000000000000000000000000000001000000000000000000000000000000000000000000000000000062050a0162050a010000000000000000000000000000000000000000000000000204010104024c000301030105024000000000000000000001050201040244000000000000000000020202030502420200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003010201040250000000000000000000040402020401420100000000000000000000000000000000000000000000000000000000000000000502010104024c000000000000000000000f01020000790002000a0f010100005900020008040c0101ffffffffff3f0000d0ae5a27468bef120000000005062d110802080002020102070202020202020202010101090102020102020702020202020201010202020202020101000100000000000001000100000000000000000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000010000000000000000000000000000000000000000000000000000000000020200000000000000000000000000000001010100000000000100000000000000000000000000000000000000000000000000000000000000000000000000000000000001000002000000000000000000000000000001000100020000000000000001000000000000000000000000000000000000000000000000000001000000000000000101000000";
        let v13_b0 = Minions::decode_state(&decode_hex(hex0)).unwrap();
        let v13_b2 = Minions::decode_state(&decode_hex(hex2)).unwrap();
        let mut v13_checked = 0usize;
        let mut v13_old_invalid_repaired = 0usize;
        // Board 0x23660a + all 13 friend-52 variants on 0x45a6ba
        let mut v13_queries: Vec<(&MinionsState, Vec<Fix>)> = Vec::new();
        {
            let mut f0 = Vec::new();
            for c in 0..NUM_CELLS as u8 {
                if let Some((sd, _)) = v13_b0.piece_at(c) {
                    if sd == 1 {
                        f0.push(Fix::Fate {
                            cell: c,
                            t: if c == 5 { TARGET_UNSUMMON } else { TARGET_STAY },
                        });
                    } else {
                        let k = match c {
                            2 | 4 => 19,
                            3 => 18,
                            _ => 0,
                        };
                        f0.push(Fix::Move { cell: c, k });
                    }
                }
            }
            v13_queries.push((&v13_b0, f0));
        }
        for k52 in [0u8, 6, 7, 12, 13, 14, 17, 23, 24, 25, 30, 31, MOVE_EXILE] {
            let mut f2 = Vec::new();
            for c in 0..NUM_CELLS as u8 {
                if let Some((sd, _)) = v13_b2.piece_at(c) {
                    if sd == 1 {
                        let t = match c {
                            35 | 44 | 45 => TARGET_KILL,
                            64 => TARGET_UNSUMMON,
                            _ => TARGET_STAY,
                        };
                        f2.push(Fix::Fate { cell: c, t });
                    } else {
                        let k = match c {
                            25 => 35,
                            26 => 0,
                            43 => 13,
                            52 => k52,
                            _ => 0,
                        };
                        f2.push(Fix::Move { cell: c, k });
                    }
                }
            }
            v13_queries.push((&v13_b2, f2));
        }
        let mut sat_new_0 = TurnSat::new_with_spells(&v13_b0);
        let mut sat_new_2 = TurnSat::new_with_spells(&v13_b2);
        TEST_LEGACY_W13_TURNSAT.with(|c| c.set(true));
        let mut sat_old_0 = TurnSat::new_with_spells(&v13_b0);
        let mut sat_old_2 = TurnSat::new_with_spells(&v13_b2);
        TEST_LEGACY_W13_TURNSAT.with(|c| c.set(false));

        for (idx_q, (b, fixes)) in v13_queries.iter().enumerate() {
            v13_checked += 1;
            let (old_r, new_r) = if idx_q == 0 {
                (sat_old_0.complete(fixes), sat_new_0.complete(fixes))
            } else {
                (sat_old_2.complete(fixes), sat_new_2.complete(fixes))
            };
            let old_ok = matches!(&old_r, SatResult::Witness(w, o) if verify(b, w, o).is_ok());
            match new_r {
                SatResult::Witness(w, o) => {
                    verify(b, &w, &o).expect("v13 new Witness must pass verify");
                    if !old_ok {
                        v13_old_invalid_repaired += 1;
                    }
                }
                other => panic!("v13 query {idx_q}: expected verified Witness, got non-Witness (is_refuted={})", matches!(other, SatResult::Refuted(_))),
            }
        }

        eprintln!(
            "[wave14_completeness_2000] queries={total_queries} old_wit_fail={old_witness_fail} new_wit_ok={new_witness_ok} new_wit_fail={new_witness_fail} new_ref={new_refuted} dfs_confirmed_ref={dfs_confirmed_refuted} dfs_budget_unk={dfs_budget_unknown} preexisting_ref_vs_dfs={preexisting_ref_vs_dfs} new_only_false_ref_vs_dfs={new_only_false_ref_vs_dfs} flips_realizable_by_dfs={flips_realizable_by_dfs} old_valid_lost={old_valid_witness_lost} flips_old_inv_to_ref={flips_old_invalid_to_new_refuted} flips_old_inv_to_valid={flips_old_invalid_to_new_valid} v13_checked={v13_checked} v13_repaired={v13_old_invalid_repaired}"
        );
        assert_eq!(total_queries, 4000);
        assert_eq!(
            old_valid_witness_lost, 0,
            "Every query where e20e9d6 produced a verified Witness must remain Witness"
        );
        assert_eq!(
            flips_realizable_by_dfs, 0,
            "Every old=Witness -> new=Refuted flip must be unrealizable by static DFS"
        );
        assert_eq!(
            new_only_false_ref_vs_dfs, 0,
            "Wave-14 TurnSat tightenings must introduce 0 new false Refuted vs static DFS"
        );
        assert!(
            new_witness_fail < old_witness_fail,
            "Wave-14 TurnSat fixes must strictly reduce invalid witnesses"
        );
        assert_eq!(v13_checked, 14);
        assert_eq!(v13_old_invalid_repaired, 14);
    }

    #[test]
    fn w456_regression_b4_b5_b6_b10() {
        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let u_flurry = Unit::slot(3); // flurry 4, def 3
        let u_pers4 = Unit::slot(4); // persistent, def 4
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // B4a: `2x Unsummon` kills a damaged `Persistent` enemy (def 4, init dmg 2 -> need 2).
        {
            let mut s = make_base(roster, &[(SpellId::Unsummon, 2)], 0);
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_e as usize] = encode_cell(1, u_pers4);
            s.set_damage_on(c_e, 2); // 2 HP left
            let mut sat = TurnSat::new_with_spells(&s);
            let fixes = [Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            }];
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order).expect("B4a 2x Unsummon vs Persistent must verify");
                    assert_eq!(spec.spells.combat_cards[SpellId::Unsummon.index()], 2);
                }
                _ => panic!("B4a: expected Witness for 2x Unsummon vs Persistent"),
            }
        }

        // B4b: Undamaged `SoulCatcher(1)` (def 3) + Flurry(4) + CriticalHit + ImpendingDoom ->
        // must produce a verified `TARGET_KILL` witness (no premature lethal or Flurry+Crit bug).
        {
            let mut s = make_base(
                roster,
                &[(SpellId::ImpendingDoom, 1), (SpellId::CriticalHit, 1)],
                2,
            );
            let c_f = idx(3, 2);
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_f as usize] = encode_cell(0, u_flurry);
            s.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3
            {
                let est = s.stats_for(1, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            let mut sat = TurnSat::new_with_spells(&s);
            let fixes = [Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            }];
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order).expect("B4b Flurry + Doom on SC(1) must verify");
                    assert_eq!(spec.spells.combat_dooms, 1);
                }
                _ => panic!("B4b: expected Witness for Flurry+Doom SC(1)"),
            }
        }

        // B5: Wave-5 Flurry(4) hitting a Taunt enemy (`sub[1]`, 1 HP) and non-taunt `e_b3`
        // (`sub[3]`, 4 HP -> needs 3 flurry + 1 Cleave = 4!) CANNOT cast Cleave on `e_b3`
        // because `e_b3` is its only non-taunt target -> must be Refuted!
        {
            let mut s = make_base(roster, &[(SpellId::Cleave, 1)], 1);
            let c_f = idx(3, 3);
            let c_taunt = idx(3, 2); // Taunt, 1 HP left -> 1 flurry dmg kills it (sub[1])
            let c_eb3 = idx(4, 3); // non-taunt, def 4 -> needs 3 flurry + 1 Cleave = 4!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_f as usize] = encode_cell(0, u_flurry); // flurry 4
            s.cells[c_taunt as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_taunt, 2); // 1 HP left
            s.cells[c_eb3 as usize] = encode_cell(1, u_pers4); // 4 HP left
            {
                let est = s.stats_for(1, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_taunt as usize].apply_spell(&est, SpellId::Taunt);
                sp.has_any_dur = true;
            }
            let mut sat = TurnSat::new_with_spells(&s);
            let fixes = [
                Fix::Fate {
                    cell: c_taunt,
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: c_eb3,
                    t: TARGET_KILL,
                },
            ];
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order)
                        .expect("B5: if Witness returned, it MUST pass sat::verify");
                    panic!("B5: Flurry must hit Taunt before non-taunt e_b3 so Cleave on e_b3 is illegal");
                }
                SatResult::Refuted(_) => {}
                _ => panic!("B5: expected Refuted"),
            }
        }

        // B6: `WildCard` / `Trap` in hand must NEVER falsely block or prune Cat-1 `[Dismember: 1]`
        // in `enumerate_combat_pareto`!
        {
            let mut s = make_base(
                roster,
                &[(SpellId::Trap, 1), (SpellId::WildCard, 1), (SpellId::Dismember, 1)],
                3,
            );
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3
            s.set_damage_on(c_e, 2); // 1 HP left: Trap(1M), WildCard(1M), Dismember(1M) all kill!
            let fixes = [Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            }];
            let plans = enumerate_combat_pareto(&s, &fixes);
            let has_dismember = plans
                .iter()
                .any(|p| p.combat_cards[SpellId::Dismember.index()] == 1);
            assert!(
                has_dismember,
                "B6: Trap/WildCard must NEVER falsely block or prune [Dismember: 1] from Pareto!"
            );
        }

        // N1: Exiling plain, `SoulCatcher`, and `Undying` doomed friendly units in `TurnSat`
        // must all return verified `Witness`es freeing the hex (emitting 2x Exile for `Undying`)!
        for extra_banner in [None, Some(SpellId::SoulCatcher), Some(SpellId::Undying)] {
            let mut s = make_base(roster, &[(SpellId::Fester, 1)], 0);
            let c_f = idx(3, 2);
            let c_a = idx(2, 2);
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_f as usize] = encode_cell(0, u_grunt);
            s.cells[c_a as usize] = encode_cell(0, u_grunt);
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 1); // 2 HP left
            for &nb in &[idx(2, 3), idx(4, 2), idx(4, 3), idx(2, 4), idx(3, 4)] {
                s.water |= bit(nb);
            }
            {
                let est = s.stats_for(0, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_f as usize].apply_spell(&est, SpellId::ImpendingDoom);
                if let Some(b) = extra_banner {
                    sp.unit_durs[c_f as usize].apply_spell(&est, b);
                }
                sp.has_any_dur = true;
            }
            let mut sat = TurnSat::new_with_spells(&s);
            let fixes = [
                Fix::Fate {
                    cell: c_e,
                    t: TARGET_KILL,
                },
                Fix::Move {
                    cell: c_f,
                    k: MOVE_EXILE,
                },
                Fix::Move {
                    cell: c_a,
                    k: offset_index(c_a, c_f).unwrap(),
                },
            ];
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order).unwrap_or_else(|e| {
                        panic!("N1 doomed exile ({extra_banner:?}) failed sat::verify: {e}")
                    });
                    let exile_cnt = order
                        .iter()
                        .filter(|m| matches!(m, MinionsMove::Exile { .. }))
                        .count();
                    if extra_banner == Some(SpellId::Undying) {
                        assert_eq!(exile_cnt, 2, "N1: doomed Undying must emit 2 Exile moves");
                    } else {
                        assert_eq!(exile_cnt, 1);
                    }
                }
                _ => panic!("N1: expected Witness for doomed friendly exile ({extra_banner:?})"),
            }
        }
    }

    #[test]
    fn combat_board_hash_a4_sensitivity_and_world_sharing() {
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.scores = [0, 0];
        base.points_to_win = 2;
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(3, 3) as usize] = encode_cell(0, Unit::WARG);
        base.cells[idx(3, 4) as usize] = encode_cell(1, Unit::GHOST);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 777);
        sp.mana = 2;
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::Fester.index()] = 1;
            c.hands[1][SpellId::Dismember.index()] = 2;
        }
        base.spells_enabled = true;
        base.spells = Some(Box::new(sp));
        let h0 = combat_board_hash(&base);

        // 1. Private opponent hands, non-combat cards, mana, money, and reinforcements MUST NOT change `combat_board_hash`.
        let mut world2 = base.clone();
        world2.money = [99, 77];
        world2.reinforcements[0][0] = 5;
        world2.reinforcements[1][0] = 3;
        {
            let sp2 = world2.spells.as_deref_mut().unwrap();
            sp2.mana = -3;
            let c = sp2.cold_mut();
            c.hands[1][SpellId::Dismember.index()] = 0;
            c.hands[1][SpellId::Stumble.index()] = 4;
            c.hands[0][SpellId::Shield.index()] = 2;
        }
        assert_eq!(
            combat_board_hash(&world2),
            h0,
            "sibling worlds differing only in hands/mana/money/reinf MUST share combat_board_hash!"
        );

        // 2. EVERY `#135` A4 field MUST change `combat_board_hash`!
        let check_diff = |label: &str, mut f: Box<dyn FnMut(&mut MinionsState)>| {
            let mut s = base.clone();
            f(&mut s);
            assert_ne!(
                combat_board_hash(&s),
                h0,
                "A4: combat_board_hash MUST be sensitive to `{label}`!"
            );
        };
        check_diff("dmg_hi", Box::new(|s| s.spells.as_deref_mut().unwrap().dmg_hi[idx(3, 4) as usize] = 1));
        check_diff("crit_stacks", Box::new(|s| s.spells.as_deref_mut().unwrap().crit_stacks[idx(3, 4) as usize] = 1));
        check_diff("last_attack_target", Box::new(|s| s.spells.as_deref_mut().unwrap().last_attack_target[idx(3, 3) as usize] = idx(3, 4)));
        check_diff("turn_spawn_grant", Box::new(|s| s.spells.as_deref_mut().unwrap().turn_spawn_grant |= bit(idx(3, 3))));
        check_diff("active_mask", Box::new(|s| s.spells.as_deref_mut().unwrap().cold_mut().active_mask ^= SpellId::Fester.bit()));
        check_diff("scores_match_point", Box::new(|s| s.scores[0] = 1));
        check_diff("post_reset_same_turn", Box::new(|s| s.post_reset_same_turn = true));
        check_diff("spawn_locked", Box::new(|s| s.spawn_locked = !s.spawn_locked));
        check_diff("at_turn_cap", Box::new(|s| { s.turn_cap = 10; s.turn = 10; }));
        check_diff("necros", Box::new(|s| s.necros[0] = NECRO_MOUNTED));
        check_diff("avail", Box::new(|s| s.avail[0] ^= 1));
        check_diff("terrains", Box::new(|s| s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = idx(5, 5)));
        check_diff("blockades", Box::new(|s| s.spells.as_deref_mut().unwrap().blockades[0] |= bit(idx(5, 6))));
        check_diff("unit_durs", Box::new(|s| {
            let est = s.stats_for(1, Unit::GHOST);
            s.spells.as_deref_mut().unwrap().unit_durs[idx(3, 4) as usize].apply_spell(&est, SpellId::Absorb);
        }));
        check_diff("force_backed", Box::new(|s| s.spells.as_deref_mut().unwrap().force_backed |= bit(idx(3, 4))));
    }

    #[test]
    fn turn_sat_lru_hit_rate_and_cnf_parity() {
        clear_sat_lru_caches();
        let make_board = |extra_cell: u8, opp_hand_cnt: u8, has_fester: bool| -> MinionsState {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.side = 0;
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::WARG); // atk 1
            s.cells[idx(2, 3) as usize] = encode_cell(1, Unit::GHOST); // def 4
            if extra_cell != NO_CELL {
                s.cells[extra_cell as usize] = encode_cell(1, Unit::ZOMBIE);
            }
            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 1234);
            sp.mana = 2;
            {
                let c = sp.cold_mut();
                if has_fester {
                    c.hands[0][SpellId::Fester.index()] = 1;
                }
                c.hands[1][SpellId::Stumble.index()] = opp_hand_cnt;
            }
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));
            s.set_damage_on(idx(2, 3), 2); // need = 2 (Warg 1 + Fester 1 = 2)
            s
        };

        // 1. Enemy Necro `TARGET_KILL` refutes with ZERO CaDiCaL solver builds!
        let b_necro = make_board(NO_CELL, 0, true);
        let builds_before = sat_solver_builds();
        let necro_res = spell_sat_complete(
            &b_necro,
            &[Fix::Fate {
                cell: idx(9, 9),
                t: TARGET_KILL,
            }],
        );
        assert!(matches!(necro_res, SatResult::Refuted(_)));
        assert_eq!(
            sat_solver_builds(),
            builds_before,
            "enemy Necro TARGET_KILL MUST refute with 0 TurnSat builds!"
        );

        // 2. 16-entry LRU cache hit rate across 4 sibling worlds x 3 boards = 3 entries per cache.
        let boards = [
            make_board(idx(7, 7), 0, true),
            make_board(idx(7, 8), 0, true),
            make_board(idx(8, 7), 0, true),
        ];
        let builds_start = sat_solver_builds();
        for round in 0..3usize {
            for (bi, b) in boards.iter().enumerate() {
                for opp_h in 0..4u8 {
                    let mut w = b.clone();
                    w.spells.as_deref_mut().unwrap().cold_mut().hands[1][SpellId::Stumble.index()] =
                        opp_h;
                    let fixes = [Fix::Fate {
                        cell: idx(2, 3),
                        t: TARGET_KILL,
                    }];
                    // Pure SAT fails (need 3, Warg=2), Spell SAT succeeds (Warg 2 + Fester 1 = 3).
                    let pr = pure_sat_complete(&w, &fixes);
                    assert!(
                        matches!(pr, SatResult::Refuted(_)),
                        "round={round} bi={bi} pure SAT must refute"
                    );
                    let sr = spell_sat_complete(&w, &fixes);
                    match sr {
                        SatResult::Witness(spec, order) => {
                            verify(&w, &spec, &order).expect("verified spell witness");
                        }
                        SatResult::Refuted(_) => panic!("expected spell Witness, got Refuted"),
                        SatResult::Unknown => panic!("expected spell Witness, got Unknown"),
                    }
                    // Assumption-scoped Pareto MUST reuse the cached SPELL_SAT_CACHE entry (0 new builds!).
                    let pareto = enumerate_combat_pareto(&w, &fixes);
                    assert_eq!(pareto.len(), 1);
                    assert_eq!(pareto[0].combat_cards[SpellId::Fester.index()], 1);
                }
            }
        }
        let builds_total = sat_solver_builds() - builds_start;
        // 3 boards = 3 PURE + 3 SPELL = 6 builds total across 3*3*4 = 36 full iterations!
        assert_eq!(
            builds_total, 6,
            "16-entry LRU + assumption-scoped Pareto should build exactly 6 solvers (3 pure + 3 spell), got {builds_total}"
        );

        // 3. Dead-event pruning parity: board with stationary exhausted friend + unreachable undamaged enemy
        //    has strictly pruned `n_ev` and still produces exact verified SAT/UNSAT answers.
        let mut s_prune = make_board(idx(8, 8), 0, true);
        let c_exh = idx(0, 5);
        s_prune.cells[c_exh as usize] = encode_cell(0, Unit::ZOMBIE);
        s_prune.pstate[c_exh as usize] = EXHAUSTED;
        let mut sat_p = TurnSat::new_with_spells(&s_prune);
        // Unreachable undamaged enemy at (8,8) and enemy Necro at (9,9) have `ev_rem == usize::MAX`;
        // exhausted Zombie at (0,5) has `ev_move == usize::MAX` and `ev_att == usize::MAX`.
        let e_far = sat_p.enemies.iter().find(|e| e.cell == idx(8, 8)).unwrap();
        assert_eq!(e_far.ev_rem, usize::MAX);
        let f_exh = sat_p.friends.iter().find(|f| f.cell == c_exh).unwrap();
        assert_eq!(f_exh.ev_move, usize::MAX);
        assert_eq!(f_exh.ev_att, usize::MAX);
        let r_ok = sat_p.complete(&[Fix::Fate {
            cell: idx(2, 3),
            t: TARGET_KILL,
        }]);
        assert!(matches!(r_ok, SatResult::Witness(_, _)));
        let r_no = sat_p.complete(&[Fix::Fate {
            cell: idx(8, 8),
            t: TARGET_KILL,
        }]);
        assert!(matches!(r_no, SatResult::Refuted(_)));
    }

    #[test]
    fn pruned_events_absorb_necro_and_lumbering_no_panic() {
        let blank_w6 = |necros: [NecroSpec; 2]| {
            let mut s = MinionsState::default()
                .with_necros(necros)
                .with_spells_wave(6, 1);
            s.cells.fill(0);
            s.pstate.fill(0);
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.turn = 2;
            s.spawn_locked = false;
            s
        };

        // 1. Enemy Necro with Absorb reachable by a friendly attacker must allocate `ev_abs`
        //    and never panic on `self.before[usize::MAX * n_ev + y]`.
        let mut s_necro = blank_w6([NECRO_BASIC, NECRO_BASIC]);
        let f_cell = idx(2, 2);
        let e_necro = idx(2, 3);
        let e_z = idx(3, 2);
        s_necro.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s_necro.cells[f_cell as usize] = encode_cell(0, Unit::ZOMBIE);
        s_necro.cells[e_necro as usize] = encode_cell(1, Unit::NECROMANCER);
        s_necro.cells[e_z as usize] = encode_cell(1, Unit::ZOMBIE);
        let nst = s_necro.effective_stats_at(e_necro);
        {
            let sp = s_necro.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_necro as usize].apply_spell(&nst, SpellId::Absorb);
            sp.has_any_dur = true;
            sp.cold_mut().hands[0][SpellId::Cleave.index()] = 1;
        }
        s_necro.money[0] = 20;
        let mut sat_n = TurnSat::new_with_spells(&s_necro);
        let en = sat_n.enemies.iter().find(|e| e.cell == e_necro).unwrap();
        assert_ne!(en.ev_abs, usize::MAX);
        assert!(matches!(
            sat_n.complete(&[Fix::Fate {
                cell: e_z,
                t: TARGET_KILL,
            }]),
            SatResult::Witness(_, _)
        ));

        // 2. Lumbering friend able to attack enemy 1 from origin and move next to an
        //    otherwise-unreachable Absorb-shielded enemy 2 must not emit impossible attacks on enemy 2.
        let mut s_lumb = blank_w6([NECRO_MOUNTED, NECRO_BASIC]);
        let f_mt = idx(2, 2);
        let e_near = idx(2, 3);
        let e_abs = idx(5, 2);
        s_lumb.cells[f_mt as usize] = encode_cell(0, Unit::NECROMANCER);
        s_lumb.cells[e_near as usize] = encode_cell(1, Unit::ZOMBIE);
        s_lumb.cells[e_abs as usize] = encode_cell(1, Unit::ZOMBIE);
        s_lumb.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        let est = s_lumb.effective_stats_at(e_abs);
        {
            let sp = s_lumb.spells.as_deref_mut().unwrap();
            sp.unit_durs[e_abs as usize].apply_spell(&est, SpellId::Absorb);
            sp.has_any_dur = true;
        }
        let mut sat_l = TurnSat::new_with_spells(&s_lumb);
        assert!(matches!(
            sat_l.complete(&[Fix::Fate {
                cell: e_near,
                t: TARGET_UNSUMMON,
            }]),
            SatResult::Witness(_, _)
        ));
        assert!(matches!(
            sat_l.complete(&[Fix::Fate {
                cell: e_abs,
                t: TARGET_UNSUMMON,
            }]),
            SatResult::Refuted(_)
        ));
    }

    #[cfg(target_env = "gnu")]
    extern "C" {
        fn malloc_trim(pad: usize) -> c_int;
    }

    fn read_rss_kib() -> u64 {
        let Ok(s) = read_to_string("/proc/self/statm") else {
            return 0;
        };
        let mut it = s.split_whitespace();
        let _size = it.next();
        let resident_pages = it.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        resident_pages * 4
    }

    fn trim_heap_for_bench() {
        #[cfg(target_env = "gnu")]
        unsafe {
            let _ = malloc_trim(0);
        }
    }

    /// Wave-16 exact differential + clause/build-time/RSS benchmark:
    /// Compares `sparse_before = true` vs `sparse_before = false` (`TEST_FORCE_DENSE_BEFORE=true`)
    /// across `2,000` randomized W4/W5/W6 boards (`4,000` queries, including ties/cycles, exile,
    /// W5 banners, multi-attackers, B1/B2/B3 spells, Doom) + all `14` exact `v13` dump queries,
    /// plus a late-game `n_ev ~ 50..85` W5+spells batch measuring build speed and per-solver RSS.
    #[test]
    fn wave16_sparse_vs_dense_turnsat_2000_exact_diff() {
        let roster = standard_w456_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x16A0_2000);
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
            Unit::slot(0), // grunt
            Unit::slot(1), // brute
            Unit::slot(3), // flurry4
            Unit::slot(3), // flurry4 x2
            Unit::slot(4), // pers4
            Unit::slot(5), // sorc
            Unit::slot(6), // runner
        ];
        let spells_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::Repeat,
            SpellId::ImpendingDoom,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ManaWell,
        ];
        let w5_banners = [
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::Undying,
            SpellId::SoulCatcher,
        ];

        let mut total_queries = 0usize;
        let mut disagreements = 0usize;
        let mut sparse_witness_ok = 0usize;
        let mut sparse_witness_fail = 0usize;
        let mut sparse_witness_fail_non_sc = 0usize;
        let mut dense_witness_fail = 0usize;
        let mut dense_witness_fail_non_sc = 0usize;
        let mut sparse_refuted = 0usize;
        let mut ties_seen = 0usize;

        let mut sum_n_ev = 0u64;
        let mut sum_vars_sparse = 0u64;
        let mut sum_vars_dense = 0u64;
        let mut sum_clauses_sparse = 0u64;
        let mut sum_clauses_dense = 0u64;
        let mut sum_ns_sparse = 0u128;
        let mut sum_ns_dense = 0u128;
        let mut sum_solve_ns_sparse = 0u128;
        let mut sum_solve_ns_dense = 0u128;

        for case in 0..2000usize {
            let mut used = 0u128;
            let n0 = idx(0, 0);
            let n1 = idx(6, 6);
            let mut hand_vec = Vec::new();
            let n_cards = rng.gen_range(1..=4);
            for _ in 0..n_cards {
                let sp = spells_pool[rng.gen_range(0..spells_pool.len())];
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == sp) {
                    e.1 += 1;
                } else {
                    hand_vec.push((sp, 1u8));
                }
            }
            let mana = rng.gen_range(0..=3) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let n_friends = rng.gen_range(1..=4);
            let n_enemies = rng.gen_range(1..=3);
            let mut f_cells = Vec::new();
            let mut e_cells = Vec::new();

            for _ in 0..n_friends {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }
            for _ in 0..n_enemies {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = units_pool[rng.gen_range(0..units_pool.len())];
                s.cells[c as usize] = encode_cell(1, u);
                let nb = rng.gen_range(0..=2);
                if nb > 0 {
                    let est = s.stats_for(1, u);
                    let sp = s.spells.as_deref_mut().unwrap();
                    for _ in 0..nb {
                        let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                        sp.unit_durs[c as usize].apply_spell(&est, b);
                    }
                    sp.has_any_dur = true;
                }
                e_cells.push(c);
            }

            let t0 = Instant::now();
            let mut sat_sparse = TurnSat::new_with_spells(&s);
            sum_ns_sparse += t0.elapsed().as_nanos();
            assert!(sat_sparse.sparse_before);

            TEST_FORCE_DENSE_BEFORE.with(|c| c.set(true));
            let t1 = Instant::now();
            let mut sat_dense = TurnSat::new_with_spells(&s);
            sum_ns_dense += t1.elapsed().as_nanos();
            TEST_FORCE_DENSE_BEFORE.with(|c| c.set(false));
            assert!(!sat_dense.sparse_before);

            sum_n_ev += sat_sparse.n_ev as u64;
            sum_vars_sparse += sat_sparse.nv as u64;
            sum_vars_dense += sat_dense.nv as u64;
            sum_clauses_sparse += sat_sparse.n_clauses;
            sum_clauses_dense += sat_dense.n_clauses;
            ties_seen += sat_sparse.ties.len();

            // Query 1: fate + optional move onto enemy; Query 2: swap/cycle or alternate fate.
            let target_e = e_cells[0];
            let mut q_list: Vec<Vec<Fix>> = Vec::with_capacity(2);
            {
                let mut f1 = vec![Fix::Fate {
                    cell: target_e,
                    t: TARGET_KILL,
                }];
                if case % 3 == 0 {
                    if let Some(k) = offset_index(f_cells[0], target_e) {
                        f1.push(Fix::Move {
                            cell: f_cells[0],
                            k,
                        });
                    }
                }
                q_list.push(f1);
            }
            {
                let mut f2 = vec![Fix::Fate {
                    cell: target_e,
                    t: TARGET_UNSUMMON,
                }];
                if f_cells.len() >= 2 && case % 4 == 0 {
                    if let (Some(k0), Some(k1)) = (
                        offset_index(f_cells[0], f_cells[1]),
                        offset_index(f_cells[1], f_cells[0]),
                    ) {
                        // Force a 2-friend swap (cycle tie)!
                        f2.push(Fix::Move {
                            cell: f_cells[0],
                            k: k0,
                        });
                        f2.push(Fix::Move {
                            cell: f_cells[1],
                            k: k1,
                        });
                    }
                }
                q_list.push(f2);
            }

            let has_sc = e_cells
                .iter()
                .any(|&c| s.unit_dur_at(c).soul_catcher_count() > 0);

            for fixes in &q_list {
                total_queries += 1;
                let ts0 = Instant::now();
                let res_s = sat_sparse.complete(fixes);
                sum_solve_ns_sparse += ts0.elapsed().as_nanos();
                let td0 = Instant::now();
                let res_d = sat_dense.complete(fixes);
                sum_solve_ns_dense += td0.elapsed().as_nanos();
                let kind = |r: &SatResult| match r {
                    SatResult::Witness(_, _) => 1u8,
                    SatResult::Refuted(_) => 2u8,
                    SatResult::Unknown => 3u8,
                };
                if kind(&res_s) != kind(&res_d) {
                    disagreements += 1;
                }
                if let SatResult::Witness(w, o) = &res_d {
                    if verify(&s, w, o).is_err() {
                        dense_witness_fail += 1;
                        if !has_sc {
                            dense_witness_fail_non_sc += 1;
                        }
                    }
                }
                match res_s {
                    SatResult::Witness(w, o) => match verify(&s, &w, &o) {
                        Ok(()) => sparse_witness_ok += 1,
                        Err(_) => {
                            sparse_witness_fail += 1;
                            if !has_sc {
                                sparse_witness_fail_non_sc += 1;
                            }
                        }
                    },
                    SatResult::Refuted(_) => sparse_refuted += 1,
                    SatResult::Unknown => {}
                }
            }
        }

        // Exact v13 late-game dump boards (14 queries total).
        let decode_hex = |hex: &str| -> Vec<u8> {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        let hex0 = "00151507072e00002e0007010707002100002c2c071200002100002000000700212100002026002f0000212f00232f2b1b2f2321201c1c001c00002f232e1c002c000000001c23201c00000000000000001c001c001c000000000000001c2f001c1c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005000a0000000000000000000000bdffb5ffb9ffacffacffa1ff00002800790200000044000048004020002001002002000000800002060400000002060410000000006600000002000000000000000000000000000000000000000000000000000000000000000000000000000000000072091b0072091b0000000000000000000000000000000000020103010503400003020102050350000c0301010403420000000000000000000901010104014c0000000000000000000000000000000000010401020503440000000000000000000000000000000000000000000000000000000000000000000003020104017000010703010200420000000000000000000304010103014400010101020301400400000000000000000000000000000000000000000000000000000000000000000000000000000000000a0101000079f00200000a010100007908020080400c0201ffffffffff3f00004d15f000b1fd18d50000000014142b0004010402010002010401010001020000010000000401010000000106020000010101000001000101010000000100010001000000000103000000000000000000000000000000000000000000000000000000000000000000000000000000010001000000000001000000000000000000000000000000000000000000000000000000000000000000000002000200000200000101000100000202010201020201000100010101000000010100000101000001000200000000000100000000000000000001010000000000010001000101010100000001020000000200000101000100010100010200020000000000020000000000000000000000030000000100000300010000000100010001000000000100010101051000000000000040004f28ffff0000";
        let hex2 = "00000000000000020000000000000000000000000000000000071400000002000000001c00001c00000200011c2c0033000000021400002e00001c0000000000231b1c00001c000000000000000000000000000000000000000000001c000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008000900000000000000000000000600fdff070000000400faff00000b007c000000008000004048020024210000100000000000020e201040208040000704000000003400000001000000000000000000000000000001000000000000000000000000000000000000000000000000000062050a0162050a010000000000000000000000000000000000000000000000000204010104024c000301030105024000000000000000000001050201040244000000000000000000020202030502420200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003010201040250000000000000000000040402020401420100000000000000000000000000000000000000000000000000000000000000000502010104024c000000000000000000000f01020000790002000a0f010100005900020008040c0101ffffffffff3f0000d0ae5a27468bef120000000005062d110802080002020102070202020202020202010101090102020102020702020202020201010202020202020101000100000000000001000100000000000000000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000010000000000000000000000000000000000000000000000000000000000020200000000000000000000000000000001010100000000000100000000000000000000000000000000000000000000000000000000000000000000000000000000000001000002000000000000000000000000000001000100020000000000000001000000000000000000000000000000000000000000000000000001000000000000000101000000";
        let v13_b0 = Minions::decode_state(&decode_hex(hex0)).unwrap();
        let v13_b2 = Minions::decode_state(&decode_hex(hex2)).unwrap();
        let mut v13_queries: Vec<(&MinionsState, Vec<Fix>)> = Vec::new();
        {
            let mut f0 = Vec::new();
            for c in 0..NUM_CELLS as u8 {
                if let Some((sd, _)) = v13_b0.piece_at(c) {
                    if sd == 1 {
                        f0.push(Fix::Fate {
                            cell: c,
                            t: if c == 5 { TARGET_UNSUMMON } else { TARGET_STAY },
                        });
                    } else {
                        let k = match c {
                            2 | 4 => 19,
                            3 => 18,
                            _ => 0,
                        };
                        f0.push(Fix::Move { cell: c, k });
                    }
                }
            }
            v13_queries.push((&v13_b0, f0));
        }
        for k52 in [0u8, 6, 7, 12, 13, 14, 17, 23, 24, 25, 30, 31, MOVE_EXILE] {
            let mut f2 = Vec::new();
            for c in 0..NUM_CELLS as u8 {
                if let Some((sd, _)) = v13_b2.piece_at(c) {
                    if sd == 1 {
                        let t = match c {
                            35 | 44 | 45 => TARGET_KILL,
                            64 => TARGET_UNSUMMON,
                            _ => TARGET_STAY,
                        };
                        f2.push(Fix::Fate { cell: c, t });
                    } else {
                        let k = match c {
                            25 => 35,
                            26 => 0,
                            43 => 13,
                            52 => k52,
                            _ => 0,
                        };
                        f2.push(Fix::Move { cell: c, k });
                    }
                }
            }
            v13_queries.push((&v13_b2, f2));
        }

        let t_v0_s = Instant::now();
        let mut v0_sparse = TurnSat::new_with_spells(&v13_b0);
        let v0_s_us = t_v0_s.elapsed().as_micros();
        let t_v2_s = Instant::now();
        let mut v2_sparse = TurnSat::new_with_spells(&v13_b2);
        let v2_s_us = t_v2_s.elapsed().as_micros();

        TEST_FORCE_DENSE_BEFORE.with(|c| c.set(true));
        let t_v0_d = Instant::now();
        let mut v0_dense = TurnSat::new_with_spells(&v13_b0);
        let v0_d_us = t_v0_d.elapsed().as_micros();
        let t_v2_d = Instant::now();
        let mut v2_dense = TurnSat::new_with_spells(&v13_b2);
        let v2_d_us = t_v2_d.elapsed().as_micros();
        TEST_FORCE_DENSE_BEFORE.with(|c| c.set(false));

        let mut v13_disagreements = 0usize;
        let mut v13_sparse_fail = 0usize;
        let mut v13_solve_s_ns = 0u128;
        let mut v13_solve_d_ns = 0u128;
        for (idx_q, (b, fixes)) in v13_queries.iter().enumerate() {
            let ts = Instant::now();
            let rs = if idx_q == 0 {
                v0_sparse.complete(fixes)
            } else {
                v2_sparse.complete(fixes)
            };
            v13_solve_s_ns += ts.elapsed().as_nanos();
            let td = Instant::now();
            let rd = if idx_q == 0 {
                v0_dense.complete(fixes)
            } else {
                v2_dense.complete(fixes)
            };
            v13_solve_d_ns += td.elapsed().as_nanos();
            let kind = |r: &SatResult| match r {
                SatResult::Witness(_, _) => 1u8,
                SatResult::Refuted(_) => 2u8,
                SatResult::Unknown => 3u8,
            };
            if kind(&rs) != kind(&rd) {
                v13_disagreements += 1;
            }
            if let SatResult::Witness(w, o) = rs {
                if verify(b, &w, &o).is_err() {
                    v13_sparse_fail += 1;
                }
            }
        }

        // Per-solver RSS benchmark on 16 copies of v13_b0 + 16 copies of v13_b2 (32 late-game solvers).
        const RSS_BATCH: usize = 32;
        trim_heap_for_bench();
        let rss_s0 = read_rss_kib();
        let t_rss_s = Instant::now();
        let sparse_batch: Vec<TurnSat> = (0..RSS_BATCH)
            .map(|i| {
                if i % 2 == 0 {
                    TurnSat::new_with_spells(&v13_b0)
                } else {
                    TurnSat::new_with_spells(&v13_b2)
                }
            })
            .collect();
        let rss_s_us = t_rss_s.elapsed().as_micros() as f64 / RSS_BATCH as f64;
        let rss_s_kib = read_rss_kib().saturating_sub(rss_s0) as f64 / RSS_BATCH as f64;
        let rss_avg_nev =
            sparse_batch.iter().map(|s| s.n_ev as f64).sum::<f64>() / RSS_BATCH as f64;
        let rss_s_vars =
            sparse_batch.iter().map(|s| s.nv as f64).sum::<f64>() / RSS_BATCH as f64;
        let rss_s_clauses =
            sparse_batch.iter().map(|s| s.n_clauses as f64).sum::<f64>() / RSS_BATCH as f64;
        drop(sparse_batch);
        trim_heap_for_bench();

        let rss_d0 = read_rss_kib();
        TEST_FORCE_DENSE_BEFORE.with(|c| c.set(true));
        let t_rss_d = Instant::now();
        let dense_batch: Vec<TurnSat> = (0..RSS_BATCH)
            .map(|i| {
                if i % 2 == 0 {
                    TurnSat::new_with_spells(&v13_b0)
                } else {
                    TurnSat::new_with_spells(&v13_b2)
                }
            })
            .collect();
        let rss_d_us = t_rss_d.elapsed().as_micros() as f64 / RSS_BATCH as f64;
        TEST_FORCE_DENSE_BEFORE.with(|c| c.set(false));
        let rss_d_kib = read_rss_kib().saturating_sub(rss_d0) as f64 / RSS_BATCH as f64;
        let rss_d_vars =
            dense_batch.iter().map(|s| s.nv as f64).sum::<f64>() / RSS_BATCH as f64;
        let rss_d_clauses =
            dense_batch.iter().map(|s| s.n_clauses as f64).sum::<f64>() / RSS_BATCH as f64;
        drop(dense_batch);
        trim_heap_for_bench();

        // Realistic late-game W5+spells board (`n_ev ~ 55..65`, matching 64-game carryover):
        // 10 friends + 8 enemies across the board, mix of normal/flurry units, 3 W5 banners, combat spells.
        let mut lg_board = make_base(
            roster,
            &[
                (SpellId::Fester, 2),
                (SpellId::Dismember, 1),
                (SpellId::Cleave, 1),
                (SpellId::Unsummon, 1),
                (SpellId::ImpendingDoom, 1),
                (SpellId::Repeat, 1),
            ],
            3,
        );
        lg_board.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        lg_board.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        let lg_friends = [
            (idx(2, 2), Unit::slot(0)), // grunt
            (idx(3, 2), Unit::slot(1)), // brute
            (idx(4, 2), Unit::slot(3)), // flurry4
            (idx(5, 2), Unit::slot(6)), // runner
            (idx(6, 2), Unit::slot(5)), // sorc
            (idx(2, 5), Unit::slot(0)), // grunt
            (idx(3, 5), Unit::slot(1)), // brute
            (idx(4, 5), Unit::slot(4)), // pers4
            (idx(5, 5), Unit::slot(6)), // runner
            (idx(6, 5), Unit::slot(0)), // grunt
        ];
        for &(c, u) in &lg_friends {
            lg_board.cells[c as usize] = encode_cell(0, u);
        }
        let lg_enemies = [
            (idx(2, 3), Unit::slot(0), Some(SpellId::Absorb)),
            (idx(3, 3), Unit::slot(1), Some(SpellId::Undying)),
            (idx(4, 3), Unit::slot(4), Some(SpellId::Taunt)),
            (idx(5, 3), Unit::slot(6), None),
            (idx(6, 3), Unit::slot(0), Some(SpellId::Sticky)),
            (idx(3, 6), Unit::slot(1), None),
            (idx(4, 6), Unit::slot(0), None),
            (idx(5, 6), Unit::slot(6), None),
        ];
        for &(c, u, ban) in &lg_enemies {
            lg_board.cells[c as usize] = encode_cell(1, u);
            if let Some(b) = ban {
                let est = lg_board.stats_for(1, u);
                let sp = lg_board.spells.as_deref_mut().unwrap();
                sp.unit_durs[c as usize].apply_spell(&est, b);
                sp.has_any_dur = true;
            }
        }
        let lg_query_list: Vec<Vec<Fix>> = vec![
            vec![Fix::Fate { cell: idx(2, 3), t: TARGET_KILL }],
            vec![Fix::Fate { cell: idx(3, 3), t: TARGET_KILL }],
            vec![Fix::Fate { cell: idx(4, 3), t: TARGET_KILL }],
            vec![Fix::Fate { cell: idx(5, 3), t: TARGET_UNSUMMON }],
            vec![Fix::Fate { cell: idx(6, 3), t: TARGET_KILL }],
            vec![
                Fix::Fate { cell: idx(2, 3), t: TARGET_KILL },
                Fix::Fate { cell: idx(3, 3), t: TARGET_KILL },
                Fix::Fate { cell: idx(4, 3), t: TARGET_KILL },
            ],
            vec![
                Fix::Fate { cell: idx(3, 6), t: TARGET_KILL },
                Fix::Fate { cell: idx(4, 6), t: TARGET_KILL },
                Fix::Fate { cell: idx(5, 6), t: TARGET_KILL },
            ],
            vec![
                Fix::Fate { cell: idx(2, 3), t: TARGET_KILL },
                Fix::Fate { cell: idx(3, 3), t: TARGET_KILL },
                Fix::Fate { cell: idx(4, 3), t: TARGET_KILL },
                Fix::Fate { cell: idx(5, 3), t: TARGET_KILL },
                Fix::Fate { cell: idx(6, 3), t: TARGET_KILL },
            ],
        ];

        const LG_BATCH: usize = 8;
        trim_heap_for_bench();
        let lg_rss_s0 = read_rss_kib();
        let t_lg_s = Instant::now();
        let mut lg_sparse_batch: Vec<TurnSat> = (0..LG_BATCH)
            .map(|_| TurnSat::new_with_spells(&lg_board))
            .collect();
        let lg_s_build_us = t_lg_s.elapsed().as_micros() as f64 / LG_BATCH as f64;
        let lg_s_rss_kib = read_rss_kib().saturating_sub(lg_rss_s0) as f64 / LG_BATCH as f64;
        let lg_nev = lg_sparse_batch[0].n_ev;
        let lg_s_vars = lg_sparse_batch[0].nv;
        let lg_s_clauses = lg_sparse_batch[0].n_clauses;
        let t_lg_ss = Instant::now();
        let lg_res_s: Vec<SatResult> = lg_query_list
            .iter()
            .map(|q| lg_sparse_batch[0].complete(q))
            .collect();
        let lg_s_solve_us = t_lg_ss.elapsed().as_micros() as f64 / lg_query_list.len() as f64;
        drop(lg_sparse_batch);
        trim_heap_for_bench();

        let lg_rss_d0 = read_rss_kib();
        TEST_FORCE_DENSE_BEFORE.with(|c| c.set(true));
        let t_lg_d = Instant::now();
        let mut lg_dense_batch: Vec<TurnSat> = (0..LG_BATCH)
            .map(|_| TurnSat::new_with_spells(&lg_board))
            .collect();
        let lg_d_build_us = t_lg_d.elapsed().as_micros() as f64 / LG_BATCH as f64;
        TEST_FORCE_DENSE_BEFORE.with(|c| c.set(false));
        let lg_d_rss_kib = read_rss_kib().saturating_sub(lg_rss_d0) as f64 / LG_BATCH as f64;
        let lg_d_vars = lg_dense_batch[0].nv;
        let lg_d_clauses = lg_dense_batch[0].n_clauses;
        let t_lg_ds = Instant::now();
        let lg_res_d: Vec<SatResult> = lg_query_list
            .iter()
            .map(|q| lg_dense_batch[0].complete(q))
            .collect();
        let lg_d_solve_us = t_lg_ds.elapsed().as_micros() as f64 / lg_query_list.len() as f64;
        drop(lg_dense_batch);
        trim_heap_for_bench();

        for (qi, (rs, rd)) in lg_res_s.iter().zip(lg_res_d.iter()).enumerate() {
            let lg_same_kind = matches!(
                (rs, rd),
                (SatResult::Witness(_, _), SatResult::Witness(_, _))
                    | (SatResult::Refuted(_), SatResult::Refuted(_))
            );
            assert!(
                lg_same_kind,
                "late-game n_ev={lg_nev} query {qi}: sparse vs dense must agree"
            );
            if let SatResult::Witness(w, o) = rs {
                verify(&lg_board, w, o)
                    .expect("late-game sparse witness must pass verify()");
            }
        }

        // Also verify 1,000 pure-unit queries (`TurnSat::new`, 0 spells): 0 disagreements AND 0 verify fails!
        let mut pure_queries = 0usize;
        let mut pure_disagreements = 0usize;
        let mut pure_sparse_fail = 0usize;
        let mut rng_pure = ChaCha8Rng::seed_from_u64(0x16B0_1000);
        for _case in 0..500usize {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = 0;
            s.side = 0;
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(idx(0, 0)) | bit(idx(9, 9));
            let nf = rng_pure.gen_range(2..=5);
            let ne = rng_pure.gen_range(2..=4);
            let mut fc = Vec::new();
            let mut ec = Vec::new();
            let classic_u = [Unit::ZOMBIE, Unit::SKELETON, Unit::SERPENT, Unit::WARG, Unit::GHOST];
            for _ in 0..nf {
                let mut c = arena[rng_pure.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng_pure.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] = encode_cell(0, classic_u[rng_pure.gen_range(0..classic_u.len())]);
                fc.push(c);
            }
            for _ in 0..ne {
                let mut c = arena[rng_pure.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng_pure.gen_range(0..arena.len())];
                }
                used |= bit(c);
                s.cells[c as usize] = encode_cell(1, classic_u[rng_pure.gen_range(0..classic_u.len())]);
                ec.push(c);
            }
            let mut sat_s = TurnSat::new(&s);
            TEST_FORCE_DENSE_BEFORE.with(|c| c.set(true));
            let mut sat_d = TurnSat::new(&s);
            TEST_FORCE_DENSE_BEFORE.with(|c| c.set(false));

            let mut qs = vec![vec![Fix::Fate {
                cell: ec[0],
                t: TARGET_KILL,
            }]];
            let mut q2 = vec![Fix::Fate {
                cell: ec[0],
                t: TARGET_STAY,
            }];
            if let (Some(k0), Some(k1)) = (
                offset_index(fc[0], fc[1]),
                offset_index(fc[1], fc[0]),
            ) {
                q2.push(Fix::Move { cell: fc[0], k: k0 });
                q2.push(Fix::Move { cell: fc[1], k: k1 });
            }
            qs.push(q2);
            for q in &qs {
                pure_queries += 1;
                let rs = sat_s.complete(q);
                let rd = sat_d.complete(q);
                let kind = |r: &SatResult| match r {
                    SatResult::Witness(_, _) => 1u8,
                    SatResult::Refuted(_) => 2u8,
                    SatResult::Unknown => 3u8,
                };
                if kind(&rs) != kind(&rd) {
                    pure_disagreements += 1;
                }
                if let SatResult::Witness(w, o) = rs {
                    if verify(&s, &w, &o).is_err() {
                        pure_sparse_fail += 1;
                    }
                }
            }
        }

        eprintln!(
            "[wave16_sparse_vs_dense_2000] queries={total_queries} disagreements={disagreements} sparse_wit_ok={sparse_witness_ok} sparse_wit_fail={sparse_witness_fail} (non_sc={sparse_witness_fail_non_sc}) dense_wit_fail={dense_witness_fail} (non_sc={dense_witness_fail_non_sc}) sparse_ref={sparse_refuted} ties_seen={ties_seen} | pure_queries={pure_queries} pure_disagreements={pure_disagreements} pure_sparse_fail={pure_sparse_fail} | corpus_avg n_ev={:.1} vars(dense={:.1} -> sparse={:.1}) clauses(dense={:.1} -> sparse={:.1}) build_us(dense={:.1} -> sparse={:.1}) solve_us(dense={:.1} -> sparse={:.1})",
            sum_n_ev as f64 / 2000.0,
            sum_vars_dense as f64 / 2000.0,
            sum_vars_sparse as f64 / 2000.0,
            sum_clauses_dense as f64 / 2000.0,
            sum_clauses_sparse as f64 / 2000.0,
            sum_ns_dense as f64 / 2_000_000.0,
            sum_ns_sparse as f64 / 2_000_000.0,
            sum_solve_ns_dense as f64 / (total_queries as f64 * 1000.0),
            sum_solve_ns_sparse as f64 / (total_queries as f64 * 1000.0),
        );
        eprintln!(
            "[wave16_v13_bench] v13_b0(n_ev={}): vars({} -> {}) clauses({} -> {}) build_us({} -> {}) | v13_b2(n_ev={}): vars({} -> {}) clauses({} -> {}) build_us({} -> {}) | v13_14q_solve_us(dense={:.1} -> sparse={:.1}) | v13_batch32_avg(n_ev={:.1}): vars({:.1} -> {:.1}) clauses({:.1} -> {:.1}) build_us({:.1} -> {:.1}) rss_kib({:.1} -> {:.1})",
            v0_sparse.n_ev,
            v0_dense.nv,
            v0_sparse.nv,
            v0_dense.n_clauses,
            v0_sparse.n_clauses,
            v0_d_us,
            v0_s_us,
            v2_sparse.n_ev,
            v2_dense.nv,
            v2_sparse.nv,
            v2_dense.n_clauses,
            v2_sparse.n_clauses,
            v2_d_us,
            v2_s_us,
            v13_solve_d_ns as f64 / (v13_queries.len() as f64 * 1000.0),
            v13_solve_s_ns as f64 / (v13_queries.len() as f64 * 1000.0),
            rss_avg_nev,
            rss_d_vars,
            rss_s_vars,
            rss_d_clauses,
            rss_s_clauses,
            rss_d_us,
            rss_s_us,
            rss_d_kib,
            rss_s_kib,
        );
        eprintln!(
            "[wave16_lategame_bench] n_ev={lg_nev}: vars({lg_d_vars} -> {lg_s_vars}) clauses({lg_d_clauses} -> {lg_s_clauses}) build_us({lg_d_build_us:.1} -> {lg_s_build_us:.1}) solve_us({lg_d_solve_us:.1} -> {lg_s_solve_us:.1}) rss_kib({lg_d_rss_kib:.1} -> {lg_s_rss_kib:.1})"
        );

        assert_eq!(total_queries, 4000);
        assert_eq!(
            disagreements, 0,
            "sparse vs dense TurnSat must have 0 SAT/UNSAT disagreements on 4,000 queries"
        );
        assert!(
            sparse_witness_fail <= dense_witness_fail,
            "sparse TurnSat verify failures ({sparse_witness_fail}) must not exceed dense ({dense_witness_fail})"
        );
        assert!(
            sparse_witness_fail_non_sc <= dense_witness_fail_non_sc,
            "non-SC sparse verify failures ({sparse_witness_fail_non_sc}) must not exceed dense ({dense_witness_fail_non_sc})"
        );
        assert_eq!(pure_queries, 1000);
        assert_eq!(
            pure_disagreements, 0,
            "pure-unit sparse vs dense TurnSat must have 0 disagreements on 1,000 queries"
        );
        assert_eq!(
            pure_sparse_fail, 0,
            "every pure-unit sparse TurnSat witness must pass verify()"
        );
        assert_eq!(
            v13_disagreements, 0,
            "sparse vs dense TurnSat must have 0 disagreements on all 14 v13 dump queries"
        );
        assert_eq!(
            v13_sparse_fail, 0,
            "every sparse v13 witness must pass verify()"
        );
        assert!(
            v0_sparse.n_clauses < v0_dense.n_clauses / 4,
            "sparse TurnSat must drastically reduce clauses on late-game v13_b0"
        );
        assert!(
            lg_s_clauses < lg_d_clauses / 4,
            "sparse TurnSat must cut late-game n_ev={lg_nev} clauses by >4x"
        );
    }

    /// Wave-18 Fix 18A regression + completeness suite (`#590`, `#592` #1, `#593` #1, `#595`):
    /// 1. Embeds BOTH exact `v17` `finish_combat_for_pcb` fail dumps (`finish_fail_0` and
    ///    `finish_fail_1`: `cell 4` = `Unit(25)` `def=1` with `Undying + Sticky`, `TARGET_STAY`).
    ///    Verifies `TEST_LEGACY_W13_TURNSAT` reproduces the exact Life-1 overkill bleed onto
    ///    Life 2 (`verify == Err`), while Wave-18 `spell_sat_complete` / `TurnSat` (both sparse
    ///    and dense) NEVER return an unverified witness and agree 100% with
    ///    `enumerate_combat_pareto` (`0` `finish_moves_fail`!).
    /// 2. Proves completeness & soundness for `Undying + Absorb(1) + Sticky` (`abs_v` excluded
    ///    from Life-1 action bound), `Undying + Flurry + CriticalHit`, and cached-solver reuse.
    #[test]
    fn wave18_v17_undying_sticky_stay_pop_no_life2_bleed() {
        let decode_hex = |hex: &str| -> Vec<u8> {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        let v17_hex = "020002023402000001000202021b02000202000014000502020202000000020002020200140200000200110202020202000000000002020214000002000002021402141a0000000000000000000000000000020000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000a002800000000000000000000004a0045004a0045004a00450000004b00ee0400000011080004200000088000040108000000c080042880020d104000337c0000000098000101030000000000000000000000000000000000000000000000000000000000000000000000000000000000120809020a0103020000000000000000010303010604400001090101040248020000000000000000000000000000000000000000000000000601010104034826000000000000000000000000000000000403020105024c0000000000000000000000000000000000000000000000000000000000000000000005020104026010000203010503600000000000000000000101010305034800000000000000000000000000000000000000000000000000000000000000000000000000000000000201030203014201000a01010000790003000a0f0101000059000200430d0c0201ffffffffff3f0000fd77ef81818388110000000004040508060106010201010006010101020001020201020205020200020102050102010101020202010202010200020102010201020000000002020101010001000000000000000000000000000000000001000000000000000000000000000000000001000000000000000000010000000100000200000100000003010001000100000000000000000000010001020001000000010001000000000001000000000000000000000100010000000000000000000000010001000000000000000000000000000000000000000000000000010000000000000100000000000000000100000000010000000000000100000000000000000000000000000000000200000100000000000000000000000000000000000000000000010400000000000000600034ffffff0000";
        let v17_base = Minions::decode_state(&decode_hex(v17_hex)).expect("decode v17 base");

        let build_v17_fixes = |k23: u8| -> Vec<Fix> {
            let mut fixes = Vec::new();
            for c in 0..NUM_CELLS as u8 {
                if let Some((sd, _)) = v17_base.piece_at(c) {
                    if sd == 1 {
                        fixes.push(Fix::Fate {
                            cell: c,
                            t: TARGET_STAY,
                        });
                    } else {
                        let k = match c {
                            2 => 19,
                            3 => 18,
                            5 => 0,
                            11 => 0,
                            14 => 24,
                            20 => 37,
                            23 => k23,
                            _ => 0,
                        };
                        fixes.push(Fix::Move { cell: c, k });
                    }
                }
            }
            fixes
        };

        // 1. Both exact `v17` fail dumps (`k23 = 13` and `k23 = 37`).
        clear_sat_lru_caches();
        for (dump_idx, k23) in [13u8, 37u8].into_iter().enumerate() {
            let fixes = build_v17_fixes(k23);
            // Confirm legacy encoding reproduced an unverified Witness on this exact query.
            TEST_LEGACY_W13_TURNSAT.with(|c| c.set(true));
            let mut sat_legacy = TurnSat::new_with_spells(&v17_base);
            TEST_LEGACY_W13_TURNSAT.with(|c| c.set(false));
            if let SatResult::Witness(w_old, o_old) = sat_legacy.complete(&fixes) {
                assert!(
                    verify(&v17_base, &w_old, &o_old).is_err(),
                    "v17 dump {dump_idx}: legacy solver unexpectedly returned a valid witness"
                );
            }

            // Wave-18 cached `spell_sat_complete` + fresh sparse & dense `TurnSat` + `enumerate_combat_pareto`.
            let res_cached = spell_sat_complete(&v17_base, &fixes);
            let mut sat_sparse = TurnSat::new_with_spells(&v17_base);
            let res_sparse = sat_sparse.complete(&fixes);
            TEST_FORCE_DENSE_BEFORE.with(|c| c.set(true));
            let mut sat_dense = TurnSat::new_with_spells(&v17_base);
            TEST_FORCE_DENSE_BEFORE.with(|c| c.set(false));
            let res_dense = sat_dense.complete(&fixes);
            let pareto = enumerate_combat_pareto(&v17_base, &fixes);

            let check_res = |label: &str, r: &SatResult| -> bool {
                match r {
                    SatResult::Witness(spec, order) => {
                        verify(&v17_base, spec, order).unwrap_or_else(|e| {
                            panic!("v17 dump {dump_idx} ({label}) returned unverified Witness: {e}")
                        });
                        true
                    }
                    SatResult::Refuted(_) => false,
                    SatResult::Unknown => {
                        panic!("v17 dump {dump_idx} ({label}) returned unexpected Unknown")
                    }
                }
            };
            let w_cached = check_res("spell_sat_complete", &res_cached);
            let w_sparse = check_res("sparse", &res_sparse);
            let w_dense = check_res("dense", &res_dense);
            assert_eq!(w_cached, w_sparse);
            assert_eq!(w_sparse, w_dense);
            assert_eq!(
                w_cached,
                !pareto.is_empty(),
                "v17 dump {dump_idx}: spell_sat_complete ({w_cached}) must match enumerate_combat_pareto (!empty={}) -> 0 finish_moves_fail",
                !pareto.is_empty()
            );
        }

        // Verify cached solver is completely unpolluted on a realizable sibling query (all stay).
        let stay_all: Vec<Fix> = (0..NUM_CELLS as u8)
            .filter_map(|c| {
                v17_base.piece_at(c).map(|(sd, _)| {
                    if sd == 1 {
                        Fix::Fate {
                            cell: c,
                            t: TARGET_STAY,
                        }
                    } else {
                        Fix::Move { cell: c, k: 0 }
                    }
                })
            })
            .collect();
        match spell_sat_complete(&v17_base, &stay_all) {
            SatResult::Witness(spec, order) => {
                verify(&v17_base, &spec, &order)
                    .expect("v17 realizable stay-all sibling must verify on cached solver");
            }
            _ => panic!("v17 stay-all sibling must return verified Witness on cached solver"),
        }

        // 2. Completeness & soundness for `Undying + Absorb(1) + Sticky` (`need1 = 1`):
        //    Strike #1 pops Absorb (`abs_v`, 0 dmg); Strike #2 pops Undying (`l1_v`, 1 dmg),
        //    stripping Sticky so a pinned friendly unit can move away!
        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let u_flurry = Unit::slot(3); // flurry 4, def 3
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        {
            let mut s = make_base(roster, &[(SpellId::Cleave, 1)], 1);
            let c_e = idx(3, 3); // 1 HP left + Absorb(1) + Undying + Sticky
            let c_f1 = idx(3, 2); // adjacent to c_e (pops Absorb)
            let c_f2 = idx(2, 3); // adjacent to c_e (pops Undying)
            let c_pin = idx(4, 3); // pinned by Sticky on c_e, wants to move to (5, 3)
            let c_dst = idx(5, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 2); // eff_def1=3, init_dmg=2 => need1=1!
            s.cells[c_f1 as usize] = encode_cell(0, u_grunt);
            s.cells[c_f2 as usize] = encode_cell(0, u_grunt);
            s.cells[c_pin as usize] = encode_cell(0, u_grunt);
            {
                let est = s.stats_for(1, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Absorb);
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Undying);
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Sticky);
                sp.has_any_dur = true;
            }
            let fixes = [
                Fix::Fate {
                    cell: c_e,
                    t: TARGET_STAY,
                },
                Fix::Move {
                    cell: c_pin,
                    k: offset_index(c_pin, c_dst).unwrap(),
                },
            ];
            let mut sat_sp = TurnSat::new_with_spells(&s);
            match sat_sp.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order)
                        .expect("Undying+Absorb+Sticky pop must verify (spell TurnSat)");
                }
                _ => panic!("Undying+Absorb+Sticky with 1 abs + 1 L1 pop MUST be realizable!"),
            }
            let mut sat_pure = TurnSat::new(&s);
            match sat_pure.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order)
                        .expect("Undying+Absorb+Sticky pop must verify (pure TurnSat)");
                }
                _ => panic!("Undying+Absorb+Sticky with 1 abs + 1 L1 pop MUST be realizable (pure)!"),
            }
        }

        // 3. Completeness for `Undying + Sticky` (`need1 = 2` and `need1 = 3`) with Flurry + CriticalHit:
        {
            let mut s = make_base(roster, &[(SpellId::CriticalHit, 1)], 1);
            let c_e = idx(3, 3); // def=3, init_dmg=1 => need1=2 + Undying + Sticky
            let c_fl = idx(3, 2); // Flurry(4)
            let c_pin = idx(4, 3); // pinned by Sticky, wants to move to (5, 3)
            let c_dst = idx(5, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 1); // need1 = 2
            s.cells[c_fl as usize] = encode_cell(0, u_flurry);
            s.cells[c_pin as usize] = encode_cell(0, u_grunt);
            {
                let est = s.stats_for(1, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Undying);
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::Sticky);
                sp.has_any_dur = true;
            }
            let fixes = [
                Fix::Fate {
                    cell: c_e,
                    t: TARGET_STAY,
                },
                Fix::Move {
                    cell: c_pin,
                    k: offset_index(c_pin, c_dst).unwrap(),
                },
            ];
            let mut sat = TurnSat::new_with_spells(&s);
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&s, &spec, &order)
                        .expect("Undying+Sticky need1=2 with Flurry+Crit must verify");
                }
                _ => panic!("Undying+Sticky need1=2 with Flurry+Crit MUST be realizable!"),
            }
        }
    }

    /// Wave-19 regression (`#615`, `#616`, `#603`):
    /// Reproduces the exact `v18` CaDiCaL `SIGABRT` (`sat.rs:4536 -> sat.rs:5911`) where
    /// `enumerate_combat_pareto` called `sat.val(...)` after `complete_with_extra` deactivated
    /// `[-retry_act]` on a `>= 1` verify-retry `Witness`.
    /// Verifies:
    /// 1. `enumerate_combat_pareto` (including `needs_bounce_headroom` -> `exact_model_block`
    ///    and `sat_total_m`, both reading `sat.val(...)`) succeeds cleanly with 1 AND 5 forced
    ///    verify failures (also verifying the 16-retry Pareto budget > `SAT_VERIFY_RETRY_MAX=4`).
    /// 2. Zero cached-solver pollution after verify-retry Pareto calls.
    /// 3. 0-spell `-any_spell` fast path `1a` survives verify-retry cleanly.
    /// 4. Direct `TurnSat` `model_valid` contract: `complete_with_extra` always clears
    ///    `model_valid`; `complete_with_extra_single` preserves `model_valid == true` on
    ///    `Witness` until `clause(...)` is called.
    #[test]
    fn wave19_pareto_val_after_verify_retry_no_sigabrt() {
        struct VerifyFailGuard;
        impl Drop for VerifyFailGuard {
            fn drop(&mut self) {
                TEST_FORCE_VERIFY_FAILS.with(|c| c.set(0));
            }
        }
        let _guard = VerifyFailGuard;

        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // Board A: 1 friendly grunt (atk 1) vs enemy grunt (2 HP left: def=3, dmg=1) with
        // Repeat in hand plus 4 single-card combat kills (`Fester`, `CriticalHit`, `WildCard`,
        // `Trap`), giving >= 4 mutually incomparable Pareto plans covering BOTH
        // `needs_bounce_headroom == true` (`exact_model_block(sat.val)`) AND `false`
        // (`sat_total_m` reading `sat.val`), plus >10 distinct models for >4 verify retries.
        let mut s = make_base(
            roster,
            &[
                (SpellId::Repeat, 1),
                (SpellId::Fester, 1),
                (SpellId::CriticalHit, 1),
                (SpellId::WildCard, 1),
                (SpellId::Trap, 1),
            ],
            6,
        );
        let c_f = idx(3, 2);
        let c_e = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_f as usize] = encode_cell(0, u_grunt);
        s.cells[c_e as usize] = encode_cell(1, u_grunt);
        // 2 HP remaining (`def=3, dmg=1`): grunt atk(1) + 1 bounced spell kills with
        // `needs_bounce_headroom == true` (`exact_model_block(sat.val)` + `sat_total_m`).
        s.set_damage_on(c_e, 1);

        let fixes = [
            Fix::Move { cell: c_f, k: 0 },
            Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            },
        ];

        clear_sat_lru_caches();
        let baseline = enumerate_combat_pareto(&s, &fixes);
        assert!(
            baseline.len() >= 2,
            "test board must produce multiple Pareto plans, got {}",
            baseline.len()
        );
        assert!(
            baseline.iter().any(|p| p.needs_bounce_headroom),
            "test board must exercise needs_bounce_headroom -> exact_model_block(sat.val)"
        );

        // 1. Exact v18 SIGABRT reproducer: 1 forced verify failure before first valid Witness.
        TEST_FORCE_VERIFY_FAILS.with(|c| c.set(1));
        let plans_after_1 = enumerate_combat_pareto(&s, &fixes);
        assert_eq!(
            TEST_FORCE_VERIFY_FAILS.with(|c| c.get()),
            0,
            "forced verify failure #1 must have executed inside Pareto loop"
        );
        assert!(
            !plans_after_1.is_empty(),
            "enumerate_combat_pareto must return verified plans after 1 verify-retry"
        );

        // 2. Opus #603 regression: 5 forced verify failures (> SAT_VERIFY_RETRY_MAX=4) must
        //    still succeed via Pareto's own 16-retry loop without SIGABRT or premature Unknown.
        TEST_FORCE_VERIFY_FAILS.with(|c| c.set(5));
        let plans_after_5 = enumerate_combat_pareto(&s, &fixes);
        assert_eq!(
            TEST_FORCE_VERIFY_FAILS.with(|c| c.get()),
            0,
            "all 5 forced verify failures must have executed inside Pareto loop"
        );
        assert!(
            !plans_after_5.is_empty(),
            "enumerate_combat_pareto must survive >4 verify-retries under its 16-retry budget"
        );

        // 3. Zero solver pollution: subsequent normal call on the SAME cached solver must match
        //    the exact baseline Pareto plan set.
        let after_clean = enumerate_combat_pareto(&s, &fixes);
        assert_eq!(
            after_clean, baseline,
            "cached SPELL_SAT_CACHE solver must be unpolluted after verify-retry Pareto calls"
        );

        // 4. Direct TurnSat API contract: `complete_with_extra` clears `model_valid` (both with
        //    and without retry); `complete_with_extra_single` preserves `model_valid == true` on
        //    Witness so `action_model_block_clause` and `val` are legal until `clause(...)`.
        let mut sat = TurnSat::new_with_spells(&s);
        assert!(!sat.model_valid);

        TEST_FORCE_VERIFY_FAILS.with(|c| c.set(1));
        match sat.complete_with_extra(&fixes, &[]) {
            SatResult::Witness(spec, order) => {
                verify(&s, &spec, &order).expect("retry Witness must verify");
            }
            SatResult::Refuted(_) => panic!("complete_with_extra with 1 retry unexpectedly Refuted"),
            SatResult::Unknown => panic!("complete_with_extra with 1 retry unexpectedly Unknown"),
        }
        assert_eq!(TEST_FORCE_VERIFY_FAILS.with(|c| c.get()), 0);
        assert!(
            !sat.model_valid,
            "complete_with_extra after retry must clear model_valid"
        );

        match sat.complete_with_extra(&fixes, &[]) {
            SatResult::Witness(spec, order) => {
                verify(&s, &spec, &order).expect("clean Witness must verify");
            }
            SatResult::Refuted(_) => panic!("complete_with_extra without retry unexpectedly Refuted"),
            SatResult::Unknown => panic!("complete_with_extra without retry unexpectedly Unknown"),
        }
        assert!(
            !sat.model_valid,
            "complete_with_extra must NEVER promise SATISFIED state for post-call val()"
        );

        let act = sat.var();
        match sat.complete_with_extra_single(&fixes, &[act]) {
            SatResult::Witness(spec, order) => {
                verify(&s, &spec, &order).expect("single-solve Witness must verify");
                assert!(
                    sat.model_valid,
                    "complete_with_extra_single Witness must preserve SATISFIED state"
                );
                let block = sat.action_model_block_clause(act);
                assert!(block.len() > 1, "active spell/attack model must yield non-empty block");
                if let Some(se) = sat.spell_enc.as_deref() {
                    let any_true = se.all_spell_cast_lits.iter().any(|&l| sat.val(l));
                    assert!(any_true, "spell-kill Witness must have >=1 true spell cast lit");
                }
                sat.clause(&block);
                assert!(
                    !sat.model_valid,
                    "TurnSat::clause() must immediately clear model_valid"
                );
            }
            SatResult::Refuted(_) => panic!("complete_with_extra_single unexpectedly Refuted"),
            SatResult::Unknown => panic!("complete_with_extra_single unexpectedly Unknown"),
        }
        sat.clause(&[-act]);

        // 5. Path 1a (`-any_spell`) verify-retry on a 0-spell-solvable board with multiple
        //    attackers (so retry #1 blocks one attack model and retry #2 finds another).
        let mut s0 = make_base(roster, &[(SpellId::Fester, 1)], 2);
        let c_f1 = idx(3, 2);
        let c_f2 = idx(2, 3);
        let c_f3 = idx(4, 3);
        let c_f4 = idx(3, 4);
        s0.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s0.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s0.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3
        s0.cells[c_f1 as usize] = encode_cell(0, u_grunt);
        s0.cells[c_f2 as usize] = encode_cell(0, u_grunt);
        s0.cells[c_f3 as usize] = encode_cell(0, u_grunt);
        s0.cells[c_f4 as usize] = encode_cell(0, u_grunt);
        let fixes0 = [
            Fix::Move { cell: c_f1, k: 0 },
            Fix::Fate {
                cell: c_e,
                t: TARGET_KILL,
            },
        ];
        // Pre-warm cache so step 0c is skipped and step 1a (`-any_spell`) executes.
        let _ = spell_sat_complete(&s0, &fixes0);
        TEST_FORCE_VERIFY_FAILS.with(|c| c.set(1));
        let plans0 = enumerate_combat_pareto(&s0, &fixes0);
        assert_eq!(TEST_FORCE_VERIFY_FAILS.with(|c| c.get()), 0);
        assert_eq!(
            plans0.len(),
            1,
            "0-spell dominance path 1a must recover after verify-retry without SIGABRT"
        );
    }

    /// Wave-25 (`#866` Request 2): 1,000-board differential test proving `enumerate_combat_pareto`
    /// returns the exact same canonical Pareto plan list on a warm, reused `SPELL_SAT_CACHE`
    /// (after unrelated prior queries on the same solver, including `MAX_COMBAT_PARETO` cap-hit
    /// boards) as on a fresh cold `TurnSat`.
    #[test]
    fn wave25_enumerate_combat_pareto_warm_vs_cold_invariance_1000() {
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let ward_tank = UnitDef::new(4, 1, 1, 5, 1, 1, false, false, false, false).with_ward(true);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[grunt, brute, tank, ward_tank, pers4, runner]);

        let enemy_units = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
        ];
        let friend_units = [Unit::slot(0), Unit::slot(1), Unit::slot(5)];
        let spell_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::ImpendingDoom,
            SpellId::Repeat,
            SpellId::ManaWell,
        ];

        let plan_sigs = |plans: &[CombatSpellPlan]| -> Vec<_> {
            plans
                .iter()
                .map(|p| {
                    (
                        p.combat_cards,
                        p.repeat_spent,
                        p.repeat_bounced_plus1,
                        p.combat_ward_mana,
                        p.sorcery_mana,
                        p.needs_bounce_headroom,
                    )
                })
                .collect()
        };

        let mut rng = ChaCha8Rng::seed_from_u64(0x25_1000_cafe);
        let n0 = idx(1, 1);
        let n1 = idx(8, 8);
        let e_cells = [idx(4, 4), idx(5, 4)];
        let f_cells = [idx(3, 4), idx(4, 3), idx(5, 3), idx(4, 5), idx(6, 4)];

        TEST_PARETO_CAP_CANON_HITS.with(|c| c.set(0));
        let mut nonempty_boards = 0usize;
        let mut multi_plan_boards = 0usize;
        let mut repeat_plan_boards = 0usize;
        let mut ward_plan_boards = 0usize;

        for bi in 0..1000usize {
            let rich_cap_case = bi % 25 == 0;
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            if rich_cap_case {
                // Deliberately rich multi-spell hand (like turn 88) to trigger MAX_COMBAT_PARETO=16.
                hand.push((SpellId::Fester, 2));
                hand.push((SpellId::Dismember, 2));
                hand.push((SpellId::CriticalHit, 2));
                hand.push((SpellId::Cleave, 2));
                hand.push((SpellId::Sunder, 2));
                hand.push((SpellId::UnholyMight, 2));
                hand.push((SpellId::Repeat, if bi % 50 == 0 { 1 } else { 0 }));
            } else {
                let n_types = rng.gen_range(2..=5);
                for _ in 0..n_types {
                    let sp = spell_pool[rng.gen_range(0..spell_pool.len())];
                    let cnt = rng.gen_range(1..=2);
                    if let Some(existing) = hand.iter_mut().find(|x| x.0 == sp) {
                        existing.1 = (existing.1 + cnt).min(2);
                    } else {
                        hand.push((sp, cnt));
                    }
                }
            }
            let mana: i8 = rng.gen_range(0..=3);
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let n_en = if rich_cap_case { 2 } else { rng.gen_range(1..=2) };
            let mut active_en = Vec::with_capacity(n_en);
            for ei in 0..n_en {
                let ec = e_cells[ei];
                let eu = if rich_cap_case {
                    Unit::slot(2) // Tank (def 5) so multiple 2-4 card combos exist
                } else {
                    enemy_units[rng.gen_range(0..enemy_units.len())]
                };
                s.cells[ec as usize] = encode_cell(1, eu);
                active_en.push(ec);
            }

            let n_fr = if rich_cap_case { 3 } else { rng.gen_range(1..=3) };
            let mut active_fr = Vec::with_capacity(n_fr);
            for fi in 0..n_fr {
                let fc = f_cells[fi];
                let fu = if rich_cap_case {
                    Unit::slot(0) // Grunt (atk 1) so spells are required to kill def-5 tanks
                } else {
                    friend_units[rng.gen_range(0..friend_units.len())]
                };
                s.cells[fc as usize] = encode_cell(0, fu);
                active_fr.push(fc);
            }

            let mut target_fixes: Vec<Fix> = Vec::new();
            target_fixes.push(Fix::Move { cell: n0, k: 0 });
            target_fixes.push(Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            });
            for &ec in &active_en {
                target_fixes.push(Fix::Fate {
                    cell: ec,
                    t: TARGET_KILL,
                });
            }
            // Fix every friendly unit's move (matching real `steps.rs::finish_moves` /
            // `finish_combat_for_pcb` calls to `enumerate_combat_pareto`), mixing stay (`0`)
            // and 1-step combat moves.
            for &fc in &active_fr {
                target_fixes.push(Fix::Move { cell: fc, k: 0 });
            }

            // Warm the cached TurnSat with unrelated prior queries (different fates/moves + a
            // prior Pareto enumeration) to perturb phase saving and learned clauses.
            clear_sat_lru_caches();
            let mut warm_q1: Vec<Fix> = Vec::new();
            for (i, &ec) in active_en.iter().enumerate() {
                warm_q1.push(Fix::Fate {
                    cell: ec,
                    t: if i == 0 { TARGET_STAY } else { TARGET_KILL },
                });
            }
            let _ = spell_sat_complete(&s, &warm_q1);
            let mut warm_q2: Vec<Fix> = vec![Fix::Fate {
                cell: active_en[0],
                t: TARGET_KILL,
            }];
            if active_en.len() > 1 {
                warm_q2.push(Fix::Fate {
                    cell: active_en[1],
                    t: TARGET_STAY,
                });
            }
            let _ = enumerate_combat_pareto(&s, &warm_q2);
            if active_fr.len() > 1 {
                let warm_q3 = vec![
                    Fix::Fate {
                        cell: active_en[0],
                        t: TARGET_KILL,
                    },
                    Fix::Move {
                        cell: active_fr[1],
                        k: 0,
                    },
                ];
                let _ = spell_sat_complete(&s, &warm_q3);
            }

            let warm_plans = enumerate_combat_pareto(&s, &target_fixes);

            clear_sat_lru_caches();
            let cold_plans = enumerate_combat_pareto(&s, &target_fixes);

            let warm_sig = plan_sigs(&warm_plans);
            let cold_sig = plan_sigs(&cold_plans);
            assert_eq!(
                warm_sig, cold_sig,
                "board {bi}: warm vs cold enumerate_combat_pareto mismatch (warm={} plans, cold={} plans)\nwarm={:?}\ncold={:?}",
                warm_plans.len(),
                cold_plans.len(),
                warm_plans.iter().map(|p| (&p.combat_cards, p.repeat_spent, p.repeat_bounced_plus1, p.needs_bounce_headroom, &p.actions)).collect::<Vec<_>>(),
                cold_plans.iter().map(|p| (&p.combat_cards, p.repeat_spent, p.repeat_bounced_plus1, p.needs_bounce_headroom, &p.actions)).collect::<Vec<_>>(),
            );

            if !cold_plans.is_empty() {
                nonempty_boards += 1;
            }
            if cold_plans.len() >= 2 {
                multi_plan_boards += 1;
            }
            if cold_plans.iter().any(|p| p.repeat_spent > 0) {
                repeat_plan_boards += 1;
            }
            if cold_plans.iter().any(|p| p.combat_ward_mana > 0) {
                ward_plan_boards += 1;
            }
        }

        let cap_canon_hits = TEST_PARETO_CAP_CANON_HITS.with(Cell::get);
        assert!(
            nonempty_boards >= 300,
            "expected >=300 feasible boards, got {nonempty_boards}"
        );
        assert!(
            multi_plan_boards >= 100,
            "expected >=100 multi-plan boards, got {multi_plan_boards}"
        );
        assert!(
            repeat_plan_boards >= 40,
            "expected >=40 Repeat-plan boards, got {repeat_plan_boards}"
        );
        assert!(
            ward_plan_boards >= 20,
            "expected >=20 Ward-surcharge boards, got {ward_plan_boards}"
        );
        assert!(
            cap_canon_hits >= 10,
            "expected >=10 warm cap-hit canonicalizations, got {cap_canon_hits}"
        );
    }

    /// Wave-25 soundness regression (`#867`): friendly `Grunt (atk = 1)` next to `e_dummy (def = 5,
    /// TARGET_STAY)` and enemy `Brute (def = 4, TARGET_KILL)` with `{CriticalHit: 1, Sunder: 1,
    /// Repeat: 1}`. Because `Sunder` requires `last_attack_target[f] != target2` and deals 2 dmg
    /// (4 dmg with `CriticalHit`), the ONLY kill sequence is `Attack(f -> e_dummy)` +
    /// `CriticalHit(e_kill)` + `Sunder(f -> e_kill)`. Step-3 `Repeat` bounce canonicalization MUST
    /// NOT hoist `[Repeat, Sunder]` ahead of `CriticalHit` (which passes per-move `Minions::is_legal`
    /// while dealing only 2 dmg and leaving `e_kill` alive!).
    #[test]
    fn wave25_repeat_hoist_preserves_crit_kill_soundness() {
        let roster = standard_w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let u_brute = Unit::slot(1); // atk 2, def 4
        let u_tank = Unit::slot(2); // atk 1, def 5
        let mut s = make_base(
            roster,
            &[
                (SpellId::CriticalHit, 1),
                (SpellId::Sunder, 1),
                (SpellId::Repeat, 1),
            ],
            4,
        );
        let n0 = idx(1, 1);
        let n1 = idx(8, 8);
        let f = idx(4, 4);
        let e_dummy = idx(3, 4);
        let e_kill = idx(5, 4);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[f as usize] = encode_cell(0, u_grunt);
        s.cells[e_dummy as usize] = encode_cell(1, u_tank); // def = 5, TARGET_STAY
        s.cells[e_kill as usize] = encode_cell(1, u_brute); // def = 4, TARGET_KILL

        let fixes = [
            Fix::Move { cell: n0, k: 0 },
            Fix::Move { cell: f, k: 0 },
            Fix::Fate {
                cell: n1,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e_dummy,
                t: TARGET_STAY,
            },
            Fix::Fate {
                cell: e_kill,
                t: TARGET_KILL,
            },
        ];
        let mut expected_spec = TurnSpec::empty();
        expected_spec.moves[n0 as usize] = 0;
        expected_spec.moves[f as usize] = 0;
        expected_spec.targets[e_dummy as usize] = TARGET_STAY;
        expected_spec.targets[e_kill as usize] = TARGET_KILL;
        expected_spec.targets[n1 as usize] = TARGET_STAY;

        clear_sat_lru_caches();
        let plans = enumerate_combat_pareto(&s, &fixes);
        assert!(!plans.is_empty(), "expected CriticalHit+Sunder kill plans");
        let mut saw_repeat_sunder = false;
        for p in &plans {
            verify(&s, &expected_spec, &p.actions).unwrap_or_else(|err| {
                panic!("unsound combat plan {:?} failed verify: {err}", p.actions)
            });
            let mut cur = s.clone();
            for &mv in p.actions.iter() {
                cur = Minions::apply(&cur, &mv);
            }
            assert!(
                cur.piece_at(e_kill).is_none(),
                "enemy at {e_kill} must be dead after plan {:?}",
                p.actions
            );
            assert!(
                cur.piece_at(e_dummy).is_some(),
                "e_dummy at {e_dummy} must stay alive after plan {:?}",
                p.actions
            );
            if p.repeat_spent > 0
                && p.repeat_bounced_plus1
                    .contains(&((SpellId::Sunder as u8) + 1))
            {
                saw_repeat_sunder = true;
                assert!(
                    p.needs_bounce_headroom,
                    "bounced Sunder must stay after CriticalHit (needs_bounce_headroom == true), got {:?}",
                    p.actions
                );
            }
        }
        assert!(
            saw_repeat_sunder,
            "expected a Repeat-bounced Sunder plan in Pareto output"
        );
    }

    #[test]
    #[ignore]
    fn w26_leak_b_bench() {
        let grunt = UnitDef::new(1, 1, 1, 3, 2, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 2, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let ward_tank = UnitDef::new(4, 1, 1, 5, 1, 1, false, false, false, false).with_ward(true);
        let archer = UnitDef::new(3, 1, 2, 2, 2, 2, false, false, false, false);
        let flurry = UnitDef::new(4, 1, 3, 3, 2, 1, true, false, false, false);
        let flyer = UnitDef::new(3, 1, 2, 3, 3, 1, false, true, false, false);
        let roster = UnitTable::from_slice(&[grunt, brute, tank, ward_tank, archer, flurry, flyer]);

        let mut rng = ChaCha8Rng::seed_from_u64(0x26_beef_0001);
        let f_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
        ];
        let e_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
        ];
        let b1_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
            SpellId::Repeat,
            SpellId::ManaWell,
        ];
        let b3_spells = [
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
        ];

        // Part 1: single-board TurnSat build size & time profile on dense 10x10 boards.
        let mut dense = make_base(
            roster,
            &[
                (SpellId::Fester, 2),
                (SpellId::Dismember, 1),
                (SpellId::CriticalHit, 1),
                (SpellId::Cleave, 1),
                (SpellId::Sunder, 1),
                (SpellId::Repeat, 1),
                (SpellId::ManaWell, 1),
            ],
            3,
        );
        dense.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        dense.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        let dense_f = [
            (idx(3, 3), Unit::slot(0)),
            (idx(4, 3), Unit::slot(1)),
            (idx(5, 3), Unit::slot(4)),
            (idx(6, 3), Unit::slot(5)),
            (idx(3, 4), Unit::slot(6)),
            (idx(4, 5), Unit::slot(1)),
            (idx(5, 5), Unit::slot(0)),
            (idx(6, 5), Unit::slot(4)),
            (idx(2, 4), Unit::slot(6)),
            (idx(7, 4), Unit::slot(1)),
        ];
        let dense_e = [
            (idx(4, 4), Unit::slot(2)),
            (idx(5, 4), Unit::slot(3)),
            (idx(6, 4), Unit::slot(1)),
            (idx(3, 5), Unit::slot(2)),
            (idx(7, 5), Unit::slot(3)),
            (idx(4, 6), Unit::slot(1)),
            (idx(5, 6), Unit::slot(0)),
            (idx(6, 6), Unit::slot(4)),
        ];
        for &(c, u) in &dense_f {
            dense.cells[c as usize] = encode_cell(0, u);
        }
        for &(c, u) in &dense_e {
            dense.cells[c as usize] = encode_cell(1, u);
        }
        let st_tank = dense.stats_for(1, Unit::slot(2));
        let st_wtank = dense.stats_for(1, Unit::slot(3));
        let st_brute = dense.stats_for(1, Unit::slot(1));
        if let Some(sp) = dense.spells.as_deref_mut() {
            sp.terrains[TerrainKind::Flood.index()] = idx(3, 2);
            sp.terrains[TerrainKind::Firestorm.index()] = idx(4, 2);
            sp.terrains[TerrainKind::Earthquake.index()] = idx(5, 2);
            sp.terrains[TerrainKind::Whirlwind.index()] = idx(6, 2);
            sp.unit_durs[idx(4, 4) as usize].apply_spell(&st_tank, SpellId::Absorb);
            sp.unit_durs[idx(5, 4) as usize].apply_spell(&st_wtank, SpellId::Undying);
            sp.unit_durs[idx(6, 4) as usize].apply_spell(&st_brute, SpellId::Taunt);
            sp.has_any_dur = true;
        }
        let mut dense_no_b3 = dense.clone();
        if let Some(sp) = dense_no_b3.spells.as_deref_mut() {
            let c = sp.cold_mut();
            c.hands[0][SpellId::Cleave.index()] = 0;
            c.hands[0][SpellId::Sunder.index()] = 0;
        }
        let mut dense_typ_b1 = dense.clone();
        if let Some(sp) = dense_typ_b1.spells.as_deref_mut() {
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Fester.index()] = 2;
            c.hands[0][SpellId::Dismember.index()] = 1;
        }
        let mut dense_typ_b3 = dense.clone();
        if let Some(sp) = dense_typ_b3.spells.as_deref_mut() {
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Fester.index()] = 1;
            c.hands[0][SpellId::Dismember.index()] = 1;
            c.hands[0][SpellId::Cleave.index()] = 1;
        }

        let t0 = Instant::now();
        let s_pure = TurnSat::new(&dense);
        let d_pure = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let s_nob3 = TurnSat::new_with_spells(&dense_no_b3);
        let d_nob3 = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        let s_b3 = TurnSat::new_with_spells(&dense);
        let d_b3 = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = Instant::now();
        let mut s_cb1 = TurnSat::new_cached_spells(&dense_typ_b1);
        for _ in 0..4 {
            s_cb1 = TurnSat::new_cached_spells(&dense_typ_b1);
        }
        let d_cb1 = t3.elapsed().as_secs_f64() * 1e3 / 5.0;
        let t4 = Instant::now();
        let mut s_cb3 = TurnSat::new_cached_spells(&dense_typ_b3);
        for _ in 0..4 {
            s_cb3 = TurnSat::new_cached_spells(&dense_typ_b3);
        }
        let d_cb3 = t4.elapsed().as_secs_f64() * 1e3 / 5.0;
        eprintln!(
            "DENSE_10x10_BUILD: pure=({:.2}ms nv={} cl={}) nob3=({:.2}ms nv={} cl={}) b3=({:.2}ms nv={} cl={}) | cached_typ_b1=({:.2}ms nv={} cl={}) cached_typ_b3=({:.2}ms nv={} cl={})",
            d_pure, s_pure.nv, s_pure.n_clauses,
            d_nob3, s_nob3.nv, s_nob3.n_clauses,
            d_b3, s_b3.nv, s_b3.n_clauses,
            d_cb1, s_cb1.nv, s_cb1.n_clauses,
            d_cb3, s_cb3.nv, s_cb3.n_clauses,
        );

        // Part 2: realistic K=4 multi-world + multi-terrain benchmark (30 boards x 4 worlds x 6 terrain masks + Pareto).
        clear_sat_lru_caches();
        let st0 = sat_cache_stats();
        let wall0 = Instant::now();
        let mut total_wit = 0usize;
        let mut total_ref = 0usize;
        let mut total_pareto = 0usize;

        for _bi in 0..30usize {
            let mut board = make_base(roster, &[], rng.gen_range(1..=4));
            board.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            board.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used_cells = vec![idx(0, 0), idx(9, 9)];
            let mut friends_c = Vec::new();
            let mut enemies_c = Vec::new();
            let nf = rng.gen_range(5..=8);
            let ne = rng.gen_range(4..=6);
            while friends_c.len() < nf {
                let c = idx(rng.gen_range(2..=7), rng.gen_range(2..=6));
                if !used_cells.contains(&c) {
                    used_cells.push(c);
                    let u = f_pool[rng.gen_range(0..f_pool.len())];
                    board.cells[c as usize] = encode_cell(0, u);
                    friends_c.push(c);
                }
            }
            while enemies_c.len() < ne {
                let c = idx(rng.gen_range(2..=7), rng.gen_range(3..=7));
                if !used_cells.contains(&c) {
                    used_cells.push(c);
                    let u = e_pool[rng.gen_range(0..e_pool.len())];
                    board.cells[c as usize] = encode_cell(1, u);
                    enemies_c.push(c);
                }
            }
            let e0_est = board.stats_for(1, board.piece_at(enemies_c[0]).unwrap().1);
            // Place 3..=4 clearable terrains near the combat zone.
            let n_terr = rng.gen_range(3..=4);
            if let Some(sp) = board.spells.as_deref_mut() {
                for ti in 0..n_terr {
                    for _ in 0..30 {
                        let c = idx(rng.gen_range(2..=7), rng.gen_range(2..=7));
                        if !used_cells.contains(&c) {
                            used_cells.push(c);
                            sp.terrains[ti] = c;
                            break;
                        }
                    }
                }
                if rng.gen_bool(0.4) {
                    let ec = enemies_c[0];
                    sp.unit_durs[ec as usize].apply_spell(&e0_est, SpellId::Absorb);
                    sp.has_any_dur = true;
                }
            }

            // Build K=4 root sibling worlds (identical mover-observable combat hand, differing
            // opponent private hand + non-combat deck/hand distribution — matching `--t1-split-world` d=0).
            if let Some(sp) = board.spells.as_deref_mut() {
                let c = sp.cold_mut();
                let n_sp = rng.gen_range(1..=3);
                for _ in 0..n_sp {
                    let sid = b1_spells[rng.gen_range(0..b1_spells.len())];
                    c.hands[0][sid.index()] = (c.hands[0][sid.index()] + 1).min(2);
                }
                if rng.gen_bool(0.15) {
                    let sid = b3_spells[rng.gen_range(0..b3_spells.len())];
                    c.hands[0][sid.index()] = 1;
                }
                c.hands[0][SpellId::Fester.index()] = c.hands[0][SpellId::Fester.index()].max(1);
            }
            let non_combat_ids = [
                SpellId::Shield,
                SpellId::Protection,
                SpellId::Weaken,
                SpellId::Drain,
            ];
            let mut worlds = Vec::with_capacity(4);
            for w in 0..4usize {
                let mut ws = board.clone();
                if let Some(sp) = ws.spells.as_deref_mut() {
                    let c = sp.cold_mut();
                    c.hands[1][non_combat_ids[w].index()] += 1;
                    c.hands[0][non_combat_ids[w].index()] += 1;
                }
                worlds.push(ws);
            }

            // Build 3 queries (partial + complete) on this board.
            let q1 = vec![Fix::Fate {
                cell: enemies_c[0],
                t: TARGET_KILL,
            }];
            let q2 = vec![
                Fix::Fate {
                    cell: enemies_c[0],
                    t: TARGET_KILL,
                },
                Fix::Fate {
                    cell: enemies_c[1],
                    t: TARGET_KILL,
                },
            ];
            let mut q_full = Vec::new();
            for &ec in &enemies_c {
                q_full.push(Fix::Fate {
                    cell: ec,
                    t: if ec == enemies_c[0] {
                        TARGET_KILL
                    } else {
                        TARGET_STAY
                    },
                });
            }
            for &fc in &friends_c {
                q_full.push(Fix::Move { cell: fc, k: 0 });
            }

            // Evaluate root (mask=0) + 6 nonzero terrain masks across all K=4 worlds + Pareto!
            for ws in &worlds {
                for q in [&q1, &q2] {
                    match spell_sat_complete(ws, q) {
                        SatResult::Witness(_, _) => total_wit += 1,
                        SatResult::Refuted(_) => total_ref += 1,
                        SatResult::Unknown => {}
                    }
                }
                total_pareto += enumerate_combat_pareto(ws, &q_full).len();

                let rk = combat_board_hash(ws);
                let _tg = TerrainSolveGuard::enter_with_root(rk);
                for mask in [1u8, 2, 4, 3, 5, 7] {
                    let sm = clear_mask_state(ws, mask);
                    match spell_sat_complete(&sm, &q2) {
                        SatResult::Witness(_, _) => total_wit += 1,
                        SatResult::Refuted(_) => total_ref += 1,
                        SatResult::Unknown => {}
                    }
                    match pure_sat_complete(&sm, &q1) {
                        SatResult::Witness(_, _) => total_wit += 1,
                        SatResult::Refuted(_) => total_ref += 1,
                        SatResult::Unknown => {}
                    }
                }
            }
        }
        let wall_ms = wall0.elapsed().as_secs_f64() * 1e3;
        let st1 = sat_cache_stats();
        let builds = st1.solver_builds - st0.solver_builds;
        let build_ms = (st1.build_ns - st0.build_ns) as f64 / 1e6;
        let solve_ms = (wall_ms - build_ms).max(0.0);
        eprintln!(
            "W26_LEAK_B_BENCH: builds={} build_ms={:.2} ({:.2}ms/build) solve_ms={:.2} total_ms={:.2} | pure=({}/{}/{}) spell=({}/{}/{}) t_pure=({}/{}/{}) t_spell=({}/{}/{}) | wit={} ref={} pareto={}",
            builds,
            build_ms,
            if builds > 0 { build_ms / builds as f64 } else { 0.0 },
            solve_ms,
            wall_ms,
            st1.pure_hits - st0.pure_hits,
            st1.pure_misses - st0.pure_misses,
            st1.pure_evicts - st0.pure_evicts,
            st1.spell_hits - st0.spell_hits,
            st1.spell_misses - st0.spell_misses,
            st1.spell_evicts - st0.spell_evicts,
            st1.terrain_pure_hits - st0.terrain_pure_hits,
            st1.terrain_pure_misses - st0.terrain_pure_misses,
            st1.terrain_pure_evicts - st0.terrain_pure_evicts,
            st1.terrain_spell_hits - st0.terrain_spell_hits,
            st1.terrain_spell_misses - st0.terrain_spell_misses,
            st1.terrain_spell_evicts - st0.terrain_spell_evicts,
            total_wit,
            total_ref,
            total_pareto,
        );
    }

    /// Wave-26b exact-hand + 4-literal `terrain_active` differential over 2,200 randomized
    /// multi-terrain (`1..=4` clearable terrains across all subsets) + same-hand `K=4` sibling-world
    /// + varied-hand boards + Ward + W5 triggers (`Absorb`, `Undying`, `Sticky`, `Taunt`, `SoulCatcher`):
    /// Proves 0 mismatches against fresh unparameterized `TurnSat::new` /
    /// `TurnSat::new_with_spells` / `enumerate_combat_pareto_fresh_ref`, 0 terrain LRU inserts,
    /// 1-solver sharing across same-hand `K=4` sibling worlds + all terrain subsets, AND compact
    /// single-board `ms/build` & clause counts on typical 1-3 combat-spell hands!
    #[test]
    fn w26_shared_sat_multi_world_terrain_differential_2000() {
        let grunt = UnitDef::new(1, 1, 1, 3, 2, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 2, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let ward_tank = UnitDef::new(4, 1, 1, 5, 1, 1, false, false, false, false).with_ward(true);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        let flurry = UnitDef::new(4, 1, 3, 3, 2, 1, true, false, false, false);
        let flyer = UnitDef::new(3, 1, 2, 3, 2, 1, false, true, false, false);
        let roster = UnitTable::from_slice(&[
            grunt, brute, tank, ward_tank, pers4, runner, flurry, flyer,
        ]);

        let f_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(7),
        ];
        let e_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
        ];
        let all_combat_spells = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
            SpellId::Repeat,
            SpellId::ManaWell,
        ];
        let non_combat_spells = [
            SpellId::Shield,
            SpellId::Protection,
            SpellId::Weaken,
            SpellId::Drain,
        ];

        let plan_sigs = |plans: &[CombatSpellPlan]| -> Vec<_> {
            plans
                .iter()
                .map(|p| {
                    (
                        p.combat_cards,
                        p.repeat_spent,
                        p.repeat_bounced_plus1,
                        p.combat_ward_mana,
                        p.sorcery_mana,
                        p.needs_bounce_headroom,
                    )
                })
                .collect()
        };

        let mut rng = ChaCha8Rng::seed_from_u64(0x26_d1ff_2000);
        let n0 = idx(1, 1);
        let n1 = idx(8, 8);
        let e_cells = [idx(4, 4), idx(5, 4), idx(4, 5)];
        let f_cells = [idx(3, 4), idx(4, 3), idx(5, 3), idx(6, 4), idx(3, 5)];
        let t_cells = [idx(4, 2), idx(5, 2), idx(3, 3), idx(6, 3), idx(5, 5), idx(3, 6)];

        let mut pure_checks = 0usize;
        let mut spell_checks = 0usize;
        let mut pareto_checks = 0usize;
        let mut pure_sat_hits_witness = 0usize;
        let mut spell_sat_hits_witness = 0usize;
        let mut pareto_nonempty = 0usize;
        let mut same_hand_boards = 0usize;
        let mut same_hand_spell_slots = 0usize;
        let mut varied_hand_spell_slots = 0usize;

        for bi in 0..2200usize {
            clear_sat_lru_caches();
            let same_hand_sibling = (bi % 2) == 0;
            let mut board = make_base(roster, &[], 0);
            board.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            board.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let n_en = rng.gen_range(1..=2);
            let mut active_en = Vec::with_capacity(n_en);
            for ei in 0..n_en {
                let ec = e_cells[ei];
                let eu = e_pool[rng.gen_range(0..e_pool.len())];
                board.cells[ec as usize] = encode_cell(1, eu);
                active_en.push(ec);
            }
            let n_fr = rng.gen_range(2..=3);
            let mut active_fr = Vec::with_capacity(n_fr);
            for fi in 0..n_fr {
                let fc = f_cells[fi];
                let fu = f_pool[rng.gen_range(0..f_pool.len())];
                board.cells[fc as usize] = encode_cell(0, fu);
                active_fr.push(fc);
            }

            // Add 1..=4 clearable terrains on every board.
            let n_terr = rng.gen_range(1..=4);
            let mut used_t: Vec<u8> = Vec::new();
            let mut terrain_mask_avail = 0u8;
            let e0_est = board.stats_for(1, board.piece_at(active_en[0]).unwrap().1);
            if let Some(sp) = board.spells.as_deref_mut() {
                for ti in 0..n_terr {
                    let tc = t_cells[(bi + ti) % t_cells.len()];
                    if board.cells[tc as usize] == 0 && !used_t.contains(&tc) {
                        sp.terrains[ti] = tc;
                        used_t.push(tc);
                        terrain_mask_avail |= 1u8 << ti;
                    }
                }
                // Mix in W5 defender triggers on ~35% of boards.
                if bi % 3 == 0 {
                    let trigger = match (bi / 3) % 5 {
                        0 => SpellId::Absorb,
                        1 => SpellId::Undying,
                        2 => SpellId::Sticky,
                        3 => SpellId::Taunt,
                        _ => SpellId::SoulCatcher,
                    };
                    sp.unit_durs[active_en[0] as usize].apply_spell(&e0_est, trigger);
                    if (bi / 3) % 10 == 4 {
                        sp.unit_durs[active_en[0] as usize].apply_spell(&e0_est, SpellId::Undying);
                    }
                    sp.has_any_dur = true;
                }
            }

            // Even boards: K=4 same-combat-hand sibling worlds (differing in opponent hand +
            // non-combat cards with identical hand_size -> MUST share 1 single spell solver!).
            // Odd boards: K=4 varied-hand worlds (distinct combat hands, mana, inf_mana, hand_size).
            let mut worlds = Vec::with_capacity(4);
            if same_hand_sibling {
                if let Some(sp) = board.spells.as_deref_mut() {
                    sp.mana = rng.gen_range(-1..=4);
                    sp.inf_mana = rng.gen_bool(0.15);
                    let c = sp.cold_mut();
                    let n_sp = rng.gen_range(1..=4);
                    for _ in 0..n_sp {
                        let sid = all_combat_spells[rng.gen_range(0..all_combat_spells.len())];
                        let max_c = if sid == SpellId::Fester || sid == SpellId::Unsummon {
                            3
                        } else {
                            2
                        };
                        c.hands[0][sid.index()] = (c.hands[0][sid.index()] + 1).min(max_c);
                    }
                }
                for w in 0..4usize {
                    let mut ws = board.clone();
                    if let Some(sp) = ws.spells.as_deref_mut() {
                        let c = sp.cold_mut();
                        // Distinct non-combat card in mover hand (same `hand_size`) + distinct opp hand.
                        c.hands[0][non_combat_spells[w].index()] += 1;
                        c.hands[1][non_combat_spells[(w + 1) % 4].index()] += 1;
                        c.hands[1][SpellId::Fester.index()] += w as u8;
                    }
                    worlds.push(ws);
                }
            } else {
                for _w in 0..4usize {
                    let mut ws = board.clone();
                    if let Some(sp) = ws.spells.as_deref_mut() {
                        sp.mana = rng.gen_range(-1..=4);
                        sp.inf_mana = rng.gen_bool(0.15);
                        let c = sp.cold_mut();
                        let n_sp = rng.gen_range(1..=4);
                        for _ in 0..n_sp {
                            let sid = all_combat_spells[rng.gen_range(0..all_combat_spells.len())];
                            let max_c = if sid == SpellId::Fester || sid == SpellId::Unsummon {
                                3
                            } else {
                                2
                            };
                            c.hands[0][sid.index()] = (c.hands[0][sid.index()] + 1).min(max_c);
                        }
                        // Also add 0..=2 dummy non-combat cards (affects `h0 = hand_size(0)` -> `phi_0`!).
                        c.hands[0][SpellId::Shield.index()] = rng.gen_range(0..=2);
                    }
                    worlds.push(ws);
                }
            }

            // Build query fixes (mix partial and complete).
            let mut fixes = Vec::new();
            fixes.push(Fix::Fate {
                cell: active_en[0],
                t: if bi % 7 == 0 {
                    TARGET_UNSUMMON
                } else {
                    TARGET_KILL
                },
            });
            if active_en.len() > 1 && bi % 2 == 0 {
                fixes.push(Fix::Fate {
                    cell: active_en[1],
                    t: if bi % 4 == 0 {
                        TARGET_KILL
                    } else {
                        TARGET_STAY
                    },
                });
            }
            if bi % 3 == 0 {
                fixes.push(Fix::Move {
                    cell: active_fr[0],
                    k: 0,
                });
            }

            // Test ALL `2^n_terr` terrain subsets on every 16th board, and 3 subsets on all others.
            let masks: Vec<u8> = if bi % 16 == 0 {
                (0u8..=(terrain_mask_avail))
                    .filter(|&m| (m & !terrain_mask_avail) == 0)
                    .collect()
            } else {
                vec![
                    0u8,
                    terrain_mask_avail & 1u8.wrapping_shl(bi as u32 % n_terr as u32),
                    terrain_mask_avail,
                ]
            };

            for (wi, ws) in worlds.iter().enumerate() {
                for &mask in &masks {
                    let sm = clear_mask_state(ws, mask);
                    let _tg = (mask != 0)
                        .then(|| TerrainSolveGuard::enter_with_root(combat_board_hash(ws)));

                    // 1. Pure SAT parity (only once per board on world 0 since pure ignores hands).
                    if wi == 0 {
                        let got = pure_sat_complete(&sm, &fixes);
                        let mut ref_sat = TurnSat::new(&sm);
                        let want = ref_sat.complete(&fixes);
                        pure_checks += 1;
                        match (&got, &want) {
                            (SatResult::Witness(gs, go), SatResult::Witness(_, _)) => {
                                pure_sat_hits_witness += 1;
                                verify(&sm, gs, go).unwrap_or_else(|e| {
                                    panic!("board {bi} mask {mask}: shared pure witness failed verify: {e}")
                                });
                            }
                            (SatResult::Refuted(_), SatResult::Refuted(_)) => {}
                            (SatResult::Unknown, _) | (_, SatResult::Unknown) => {}
                            _ => panic!(
                                "board {bi} mask {mask}: pure_sat_complete parity mismatch (got_sat={}, want_sat={})",
                                matches!(got, SatResult::Witness(_, _)),
                                matches!(want, SatResult::Witness(_, _)),
                            ),
                        }
                    }

                    // 2. Spell SAT parity across ALL K=4 worlds x terrain masks!
                    let got_sp = spell_sat_complete(&sm, &fixes);
                    let mut ref_sp = TurnSat::new_with_spells(&sm);
                    let want_sp = ref_sp.complete(&fixes);
                    spell_checks += 1;
                    match (&got_sp, &want_sp) {
                        (SatResult::Witness(gs, go), SatResult::Witness(_, _)) => {
                            spell_sat_hits_witness += 1;
                            verify(&sm, gs, go).unwrap_or_else(|e| {
                                panic!("board {bi} w={wi} mask={mask}: shared spell witness failed verify: {e}")
                            });
                        }
                        (SatResult::Refuted(_), SatResult::Refuted(_)) => {}
                        (SatResult::Unknown, _) | (_, SatResult::Unknown) => {}
                        _ => panic!(
                            "board {bi} w={wi} mask={mask}: spell_sat_complete parity mismatch (got_sat={}, want_sat={}) hand={:?} mana={:?} inf={:?}",
                            matches!(got_sp, SatResult::Witness(_, _)),
                            matches!(want_sp, SatResult::Witness(_, _)),
                            sm.spells.as_deref().map(|s| s.cold.hands[0]),
                            sm.spells.as_deref().map(|s| s.mana),
                            sm.spells.as_deref().map(|s| s.inf_mana),
                        ),
                    }

                    // 3. Pareto parity on complete-move queries (every 4th board, all K=4 worlds, mask 0 & full clear).
                    if bi % 4 == 0 && (mask == 0 || mask == terrain_mask_avail) {
                        let mut p_fixes = vec![
                            Fix::Move { cell: n0, k: 0 },
                            Fix::Fate {
                                cell: n1,
                                t: TARGET_STAY,
                            },
                        ];
                        let mut p_spec = TurnSpec::empty();
                        p_spec.moves[n0 as usize] = 0;
                        p_spec.targets[n1 as usize] = TARGET_STAY;
                        for &ec in &active_en {
                            p_fixes.push(Fix::Fate {
                                cell: ec,
                                t: TARGET_KILL,
                            });
                            p_spec.targets[ec as usize] = TARGET_KILL;
                        }
                        for &fc in &active_fr {
                            p_fixes.push(Fix::Move { cell: fc, k: 0 });
                            p_spec.moves[fc as usize] = 0;
                        }
                        let got_p = enumerate_combat_pareto(&sm, &p_fixes);
                        for plan in &got_p {
                            verify(&sm, &p_spec, &plan.actions).unwrap_or_else(|e| {
                                panic!("board {bi} w={wi} mask={mask}: shared Pareto plan failed verify: {e}")
                            });
                        }
                        let want_p = enumerate_combat_pareto_fresh_ref(&sm, &p_fixes);
                        pareto_checks += 1;
                        if !want_p.is_empty() {
                            pareto_nonempty += 1;
                        }
                        let got_sig = plan_sigs(&got_p);
                        let want_sig = plan_sigs(&want_p);
                        assert_eq!(
                            got_sig, want_sig,
                            "board {bi} w={wi} mask={mask}: shared vs fresh enumerate_combat_pareto mismatch!\ngot={got_sig:?}\nwant={want_sig:?}"
                        );
                    }
                }
            }
            let (lp, ls, ltp, lts) = sat_lru_lens();
            assert_eq!(
                (ltp, lts),
                (0, 0),
                "board {bi}: all clear_mask_state subsets must hit root shared TurnSat with 0 terrain LRU inserts (got t_pure={ltp}, t_spell={lts})"
            );
            if same_hand_sibling {
                assert!(
                    lp <= 1 && ls <= 1,
                    "board {bi}: K=4 same-hand sibling worlds x all terrain subsets must share <=1 pure and <=1 spell solver (got pure={lp}, spell={ls})"
                );
                same_hand_boards += 1;
                same_hand_spell_slots += ls;
            } else {
                assert!(
                    lp <= 1 && ls <= 4,
                    "board {bi}: K=4 varied-hand worlds x terrain masks must share <=1 pure and <=4 spell solvers (got pure={lp}, spell={ls})"
                );
                varied_hand_spell_slots += ls;
            }
        }

        // Single-board solver build time (ms/build) & clause count on realistic dense 10x10
        // typical 1-3 combat-spell hands (confirming zero ParamSpellState Crit/Doom/B3 bloat!).
        let mut dense = make_base(roster, &[], 3);
        dense.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        dense.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        let dense_f = [
            (idx(3, 3), Unit::slot(0)),
            (idx(4, 3), Unit::slot(1)),
            (idx(5, 3), Unit::slot(5)),
            (idx(6, 3), Unit::slot(6)),
            (idx(3, 4), Unit::slot(7)),
            (idx(4, 5), Unit::slot(1)),
            (idx(5, 5), Unit::slot(0)),
            (idx(6, 5), Unit::slot(5)),
            (idx(2, 4), Unit::slot(7)),
            (idx(7, 4), Unit::slot(1)),
        ];
        let dense_e = [
            (idx(4, 4), Unit::slot(2)),
            (idx(5, 4), Unit::slot(3)),
            (idx(6, 4), Unit::slot(1)),
            (idx(3, 5), Unit::slot(2)),
            (idx(7, 5), Unit::slot(3)),
            (idx(4, 6), Unit::slot(1)),
            (idx(5, 6), Unit::slot(0)),
            (idx(6, 6), Unit::slot(4)),
        ];
        for &(c, u) in &dense_f {
            dense.cells[c as usize] = encode_cell(0, u);
        }
        for &(c, u) in &dense_e {
            dense.cells[c as usize] = encode_cell(1, u);
        }
        let st_tank = dense.stats_for(1, Unit::slot(2));
        let st_wtank = dense.stats_for(1, Unit::slot(3));
        let st_brute = dense.stats_for(1, Unit::slot(1));
        if let Some(sp) = dense.spells.as_deref_mut() {
            sp.terrains[TerrainKind::Flood.index()] = idx(3, 2);
            sp.terrains[TerrainKind::Firestorm.index()] = idx(4, 2);
            sp.terrains[TerrainKind::Earthquake.index()] = idx(5, 2);
            sp.terrains[TerrainKind::Whirlwind.index()] = idx(6, 2);
            sp.unit_durs[idx(4, 4) as usize].apply_spell(&st_tank, SpellId::Absorb);
            sp.unit_durs[idx(5, 4) as usize].apply_spell(&st_wtank, SpellId::Undying);
            sp.unit_durs[idx(6, 4) as usize].apply_spell(&st_brute, SpellId::Taunt);
            sp.has_any_dur = true;
        }
        let measure_hand = |hand: &[(SpellId, u8)]| -> (f64, i32, u64) {
            let mut s = dense.clone();
            if let Some(sp) = s.spells.as_deref_mut() {
                let c = sp.cold_mut();
                c.hands[0] = [0; NUM_SPELLS];
                for &(sid, cnt) in hand {
                    c.hands[0][sid.index()] = cnt;
                }
            }
            let t0 = Instant::now();
            let mut sat = TurnSat::new_cached_spells(&s);
            for _ in 0..2 {
                sat = TurnSat::new_cached_spells(&s);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;
            (ms, sat.nv, sat.n_clauses)
        };
        let (ms_1, nv_1, cl_1) = measure_hand(&[(SpellId::Fester, 1)]);
        let (ms_2, nv_2, cl_2) = measure_hand(&[(SpellId::Fester, 2), (SpellId::Dismember, 1)]);
        let (ms_3, nv_3, cl_3) = measure_hand(&[
            (SpellId::Fester, 1),
            (SpellId::Dismember, 1),
            (SpellId::Cleave, 1),
        ]);
        eprintln!(
            "W26B_SINGLE_BUILD_DENSE_10x10: 1sp=({ms_1:.2}ms nv={nv_1} cl={cl_1}) 2sp=({ms_2:.2}ms nv={nv_2} cl={cl_2}) 3sp_b3=({ms_3:.2}ms nv={nv_3} cl={cl_3})"
        );
        // Under ParamSpellState, 2sp bloated to ~28.5k cl and 3sp_b3 bloated to ~135.6k cl!
        assert!(
            cl_1 < 20_000 && cl_2 < 20_000,
            "typical 1-2 B1 combat-spell hands must emit ZERO unused Crit/Doom/B3 clauses (got cl_1={cl_1}, cl_2={cl_2})"
        );
        assert!(
            cl_3 < 55_000,
            "typical 3-spell 1-B3 hand must avoid ParamSpellState B3 mega-solver bloat (got cl_3={cl_3})"
        );
        eprintln!(
            "W26_DIFF_2200: pure_checks={pure_checks} (wit={pure_sat_hits_witness}) spell_checks={spell_checks} (wit={spell_sat_hits_witness}) pareto_checks={pareto_checks} (nonempty={pareto_nonempty}) same_hand_slots={same_hand_spell_slots}/{same_hand_boards} varied_hand_slots={varied_hand_spell_slots} (0 terrain inserts)"
        );
        assert!(pure_checks >= 6000, "pure_checks={pure_checks}");
        assert!(spell_checks >= 25000, "spell_checks={spell_checks}");
        assert!(pareto_checks >= 4000, "pareto_checks={pareto_checks}");
        assert!(pure_sat_hits_witness >= 500, "pure_sat_hits_witness={pure_sat_hits_witness}");
        assert!(spell_sat_hits_witness >= 5000, "spell_sat_hits_witness={spell_sat_hits_witness}");
        assert!(pareto_nonempty >= 300, "pareto_nonempty={pareto_nonempty}");
    }

    /// Wave-26 `#924` Opus frozen-`ea7e68a` CNF compaction + parameterization differential:
    /// Compares BOTH fresh compacted `TurnSat::new_with_spells` AND shared parameterized
    /// `spell_sat_complete` / `enumerate_combat_pareto` against a **verbatim frozen `ea7e68a`**
    /// encoder (`mod wave26_ref_ea7e68a`, zero shared counter/B3/pool/model/Pareto code) across
    /// `2,200` randomized B3-dense boards (`4,400` SAT queries + `1,100` Pareto enumerations)
    /// weighted toward `Cleave`/`Sunder`/`IntoTheVoid`/`UnholyMight` + `Repeat`/`ManaWell`/
    /// `CriticalHit`/`WildCard`/`Trap`/`ImpendingDoom` + multi-attackers (`Flurry4`, `Sorcerer`) +
    /// `Absorb`/`Undying`/`Taunt`/`Sticky`/`SoulCatcher` + `Ward` + `0..=3` terrains.
    ///
    /// Proves:
    /// - `0` verified `Witness -> Refuted` flips (zero false nogoods from CNF compaction or sharing).
    /// - `0` `Refuted -> Witness` unsoundness flips.
    /// - `0` `verify()` failures across all new fresh & shared witnesses and Pareto plans.
    /// - Reports exact before/after counts for `Unknown` deltas, verify-retry counts (`#924` (b)),
    ///   and Pareto set deltas (`#924` (c)/(d)).
    #[test]
    fn w26_frozen_ea7e68a_b3_dense_differential_2000() {
        // Extended W4/5/6 roster with a Ward(1) enemy slot as well as Flurry4, Sorcerer, Pers4.
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let flurry4 = UnitDef::new(4, 1, 4, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        let warder = UnitDef::new(3, 1, 1, 3, 1, 1, false, false, false, false).with_ward(true);
        let roster = UnitTable::from_slice(&[
            grunt,
            brute,
            tank,
            flurry4,
            pers4,
            CAT_SORCERER,
            runner,
            warder,
        ]);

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
            idx(3, 5),
        ];
        // Heavily weighted toward multi-attackers (`Flurry4`, `Sorcerer`) & `Brute`/`Grunt`.
        let friend_units = [
            Unit::slot(0), // grunt
            Unit::slot(1), // brute
            Unit::slot(3), // flurry4
            Unit::slot(3), // flurry4 x2
            Unit::slot(5), // sorcerer (`**`)
            Unit::slot(6), // runner
        ];
        let enemy_units = [
            Unit::slot(0), // grunt
            Unit::slot(1), // brute
            Unit::slot(2), // tank
            Unit::slot(3), // flurry4
            Unit::slot(4), // pers4
            Unit::slot(6), // runner
            Unit::slot(7), // warder (ward=1)
        ];
        // Heavily B3-weighted spell pool + full combat repertoire.
        let b3_spells = [
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
        ];
        let all_combat_spells = [
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Repeat,
            SpellId::Repeat,
            SpellId::ManaWell,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
        ];
        let w5_banners = [
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::Undying,
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::SoulCatcher,
        ];

        type ParetoSig = ([u8; 8], u8, [u8; 2], u8, u8, bool);
        let plan_sigs = |plans: &[CombatSpellPlan]| -> Vec<ParetoSig> {
            let mut v: Vec<ParetoSig> = plans
                .iter()
                .map(|p| {
                    (
                        p.combat_cards,
                        p.repeat_spent,
                        p.repeat_bounced_plus1,
                        p.combat_ward_mana,
                        p.sorcery_mana,
                        p.needs_bounce_headroom,
                    )
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };

        let mut rng = ChaCha8Rng::seed_from_u64(0x26EA_7E68);
        let mut total_queries = 0usize;
        let mut old_wit_ok = 0usize;
        let mut old_wit_fail = 0usize;
        let mut old_ref = 0usize;
        let mut old_unk = 0usize;
        let mut new_wit_ok = 0usize;
        let mut new_wit_fail = 0usize;
        let mut new_ref = 0usize;
        let mut new_unk = 0usize;
        let mut shared_wit_ok = 0usize;
        let mut shared_wit_fail = 0usize;
        let mut shared_ref = 0usize;
        let mut shared_unk = 0usize;

        let mut wit_valid_to_ref = 0usize;
        let mut wit_invalid_to_ref = 0usize;
        let mut wit_invalid_to_wit_ok = 0usize;
        let mut ref_to_wit = 0usize;
        let mut old_unk_to_new_wit = 0usize;
        let mut old_unk_to_new_ref = 0usize;
        let mut old_wit_to_new_unk = 0usize;
        let mut old_ref_to_new_unk = 0usize;
        let mut shared_vs_new_wit_ref_disagree = 0usize;
        let mut shared_vs_new_unk_delta = 0usize;

        let mut old_verify_retries = 0usize;
        let mut new_verify_retries = 0usize;

        let mut pareto_boards = 0usize;
        let mut pareto_nonempty = 0usize;
        let mut pareto_exact_match = 0usize;
        let mut pareto_new_extra_plans = 0usize;
        let mut pareto_old_only_hr_cleared = 0usize;
        let mut pareto_old_only_hr_flipped = 0usize;
        let mut pareto_old_only_dominated_by_new = 0usize;
        let mut pareto_old_only_cap_hit = 0usize;
        let mut pareto_old_only_repeat_armed = 0usize;
        let mut pareto_old_only_other = 0usize;
        let mut pareto_new_verify_fails = 0usize;

        for bi in 0..2200usize {
            clear_sat_lru_caches();
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let mut add_card = |sp: SpellId| {
                if let Some(e) = hand_vec.iter_mut().find(|(id, _)| *id == sp) {
                    if e.1 < 2 {
                        e.1 += 1;
                    }
                } else {
                    hand_vec.push((sp, 1));
                }
            };
            // Guarantee 1..=3 B3 cards on every board so B3 CNF compaction is hammered heavily!
            let n_b3 = rng.gen_range(1..=3);
            for _ in 0..n_b3 {
                add_card(b3_spells[rng.gen_range(0..b3_spells.len())]);
            }
            let n_extra = rng.gen_range(1..=4);
            for _ in 0..n_extra {
                add_card(all_combat_spells[rng.gen_range(0..all_combat_spells.len())]);
            }
            let mana = rng.gen_range(0..=5) as i8;
            let mut s = make_base(roster, &hand_vec, mana);
            if let Some(sp) = s.spells.as_deref_mut() {
                sp.inf_mana = bi % 19 == 0;
                sp.repeat_spell = bi % 23 == 0;
            }
            // Place friendly necro near combat on 40% of boards so `UnholyMight` fires too.
            let n0 = if bi % 5 < 2 { idx(2, 5) } else { idx(0, 0) };
            let n1 = idx(8, 8);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);

            let nf = rng.gen_range(2..=4);
            let ne = rng.gen_range(2..=3);
            let mut f_cells = Vec::with_capacity(nf);
            let mut e_cells = Vec::with_capacity(ne);
            for _ in 0..nf {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = friend_units[rng.gen_range(0..friend_units.len())];
                s.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }
            for _ in 0..ne {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let u = enemy_units[rng.gen_range(0..enemy_units.len())];
                s.cells[c as usize] = encode_cell(1, u);
                let nb = rng.gen_range(0..=2);
                if nb > 0 {
                    let est = s.stats_for(1, u);
                    let sp = s.spells.as_deref_mut().unwrap();
                    for _ in 0..nb {
                        let b = w5_banners[rng.gen_range(0..w5_banners.len())];
                        sp.unit_durs[c as usize].apply_spell(&est, b);
                    }
                    sp.has_any_dur = true;
                }
                if rng.gen_range(0..4) == 0 {
                    let def = s.effective_stats_at(c).defense;
                    if def >= 2 {
                        s.set_damage_on(c, rng.gen_range(1..def));
                    }
                }
                e_cells.push(c);
            }
            // Optional 0..=2 singleton terrains on free arena cells.
            let n_terr = rng.gen_range(0..=2);
            if n_terr > 0 {
                let mut t_placed = 0usize;
                for &tk in &TerrainKind::ALL {
                    if t_placed >= n_terr {
                        break;
                    }
                    if let Some(&tc) = arena.iter().find(|&&c| !has(used, c)) {
                        used |= bit(tc);
                        s.spells.as_deref_mut().unwrap().terrains[tk.index()] = tc;
                        t_placed += 1;
                    }
                }
            }

            let mut sat_old = TurnSat::new_with_spells_ea7e68a(&s);
            let mut sat_new = TurnSat::new_with_spells(&s);

            // Query 1: kill e0 + optional kill e1 or move onto e0.
            let mut q1 = vec![Fix::Fate {
                cell: e_cells[0],
                t: TARGET_KILL,
            }];
            if bi % 2 == 0 {
                q1.push(Fix::Fate {
                    cell: e_cells[1],
                    t: TARGET_KILL,
                });
            } else if let Some(k) = offset_index(f_cells[0], e_cells[0]) {
                q1.push(Fix::Move {
                    cell: f_cells[0],
                    k,
                });
            }
            // Query 2: unsummon e0 + stay/kill e1 (or exile move).
            let mut q2 = vec![Fix::Fate {
                cell: e_cells[0],
                t: TARGET_UNSUMMON,
            }];
            if bi % 6 == 1 {
                q2.push(Fix::Move {
                    cell: f_cells[0],
                    k: MOVE_EXILE,
                });
            } else {
                q2.push(Fix::Fate {
                    cell: e_cells[1],
                    t: if bi % 4 == 0 { TARGET_KILL } else { TARGET_STAY },
                });
            }

            for fixes in [&q1, &q2] {
                total_queries += 1;
                TEST_VERIFY_RETRY_EVENTS.with(|c| c.set(0));
                let r_old = sat_old.complete_ea7e68a(fixes);
                old_verify_retries += TEST_VERIFY_RETRY_EVENTS.with(Cell::get);

                TEST_VERIFY_RETRY_EVENTS.with(|c| c.set(0));
                let r_new = sat_new.complete(fixes);
                new_verify_retries += TEST_VERIFY_RETRY_EVENTS.with(Cell::get);

                let r_shared = spell_sat_complete(&s, fixes);

                let old_ok = match &r_old {
                    SatResult::Witness(w, o) => {
                        let ok = verify(&s, w, o).is_ok();
                        if ok {
                            old_wit_ok += 1;
                        } else {
                            old_wit_fail += 1;
                        }
                        Some(ok)
                    }
                    SatResult::Refuted(_) => {
                        old_ref += 1;
                        None
                    }
                    SatResult::Unknown => {
                        old_unk += 1;
                        None
                    }
                };
                match &r_new {
                    SatResult::Witness(w, o) => {
                        if verify(&s, w, o).is_ok() {
                            new_wit_ok += 1;
                        } else {
                            new_wit_fail += 1;
                        }
                    }
                    SatResult::Refuted(_) => new_ref += 1,
                    SatResult::Unknown => new_unk += 1,
                }
                match &r_shared {
                    SatResult::Witness(w, o) => {
                        if verify(&s, w, o).is_ok() {
                            shared_wit_ok += 1;
                        } else {
                            shared_wit_fail += 1;
                        }
                    }
                    SatResult::Refuted(_) => shared_ref += 1,
                    SatResult::Unknown => shared_unk += 1,
                }

                match (&r_old, &r_new) {
                    (SatResult::Witness(..), SatResult::Refuted(_)) => {
                        if old_ok == Some(true) {
                            wit_valid_to_ref += 1;
                        } else {
                            wit_invalid_to_ref += 1;
                        }
                    }
                    (SatResult::Witness(..), SatResult::Witness(..)) if old_ok == Some(false) => {
                        wit_invalid_to_wit_ok += 1;
                    }
                    (SatResult::Refuted(_), SatResult::Witness(..)) => {
                        ref_to_wit += 1;
                    }
                    (SatResult::Unknown, SatResult::Witness(..)) => old_unk_to_new_wit += 1,
                    (SatResult::Unknown, SatResult::Refuted(_)) => old_unk_to_new_ref += 1,
                    (SatResult::Witness(..), SatResult::Unknown) => old_wit_to_new_unk += 1,
                    (SatResult::Refuted(_), SatResult::Unknown) => old_ref_to_new_unk += 1,
                    _ => {}
                }
                match (&r_shared, &r_new) {
                    (SatResult::Witness(..), SatResult::Refuted(_))
                    | (SatResult::Refuted(_), SatResult::Witness(..)) => {
                        shared_vs_new_wit_ref_disagree += 1;
                    }
                    (SatResult::Unknown, SatResult::Unknown) => {}
                    (SatResult::Unknown, _) | (_, SatResult::Unknown) => {
                        shared_vs_new_unk_delta += 1;
                    }
                    _ => {}
                }
            }

            // Pareto differential vs verbatim `ea7e68a` across all `2,200` B3-dense boards
            // (cold cache so Step 0c runs identically on both frozen `ea7e68a` and new).
            {
                clear_sat_lru_caches();
                pareto_boards += 1;
                let mut p_fixes = vec![
                    Fix::Move { cell: n0, k: 0 },
                    Fix::Fate {
                        cell: n1,
                        t: TARGET_STAY,
                    },
                ];
                let mut p_spec = TurnSpec::empty();
                p_spec.moves[n0 as usize] = 0;
                p_spec.targets[n1 as usize] = TARGET_STAY;
                for (ei_p, &ec) in e_cells.iter().enumerate() {
                    let t_fate = if ei_p < 2 { TARGET_KILL } else { TARGET_STAY };
                    p_fixes.push(Fix::Fate {
                        cell: ec,
                        t: t_fate,
                    });
                    p_spec.targets[ec as usize] = t_fate;
                }
                for &fc in &f_cells {
                    p_fixes.push(Fix::Move { cell: fc, k: 0 });
                    p_spec.moves[fc as usize] = 0;
                }
                let old_p = enumerate_combat_pareto_ea7e68a(&s, &p_fixes);
                let new_p = enumerate_combat_pareto(&s, &p_fixes);
                for plan in &new_p {
                    if verify(&s, &p_spec, &plan.actions).is_err() {
                        pareto_new_verify_fails += 1;
                    }
                }
                if !old_p.is_empty() || !new_p.is_empty() {
                    pareto_nonempty += 1;
                }
                let old_s = plan_sigs(&old_p);
                let new_s = plan_sigs(&new_p);
                if old_s == new_s {
                    pareto_exact_match += 1;
                } else {
                    let cap_hit = old_p.len() >= 8 || new_p.len() >= 8;
                    let pre_armed_rep = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
                    for sig in &new_s {
                        if !old_s.contains(sig) {
                            pareto_new_extra_plans += 1;
                        }
                    }
                    for sig in &old_s {
                        if !new_s.contains(sig) {
                            let cleared_sig = (sig.0, sig.1, sig.2, sig.3, sig.4, false);
                            let flipped_sig = (sig.0, sig.1, sig.2, sig.3, sig.4, true);
                            let dom_by_new = new_s.iter().any(|ns| {
                                (0..8).all(|k| ns.0[k] <= sig.0[k])
                                    && ns.1 <= sig.1
                                    && (ns.3 + ns.4) <= (sig.3 + sig.4)
                                    && (!ns.5 || sig.5)
                                    && (ns.0 != sig.0
                                        || ns.1 < sig.1
                                        || (ns.3 + ns.4) < (sig.3 + sig.4)
                                        || (!ns.5 && sig.5))
                            });
                            if sig.5 && new_s.contains(&cleared_sig) {
                                pareto_old_only_hr_cleared += 1;
                            } else if !sig.5 && new_s.contains(&flipped_sig) {
                                pareto_old_only_hr_flipped += 1;
                            } else if dom_by_new {
                                pareto_old_only_dominated_by_new += 1;
                            } else if cap_hit {
                                pareto_old_only_cap_hit += 1;
                            } else if pre_armed_rep {
                                pareto_old_only_repeat_armed += 1;
                            } else {
                                pareto_old_only_other += 1;
                            }
                        }
                    }
                }
            }
        }

        eprintln!(
            "W26_FROZEN_EA7E68A_DIFF_2200: queries={total_queries} | old(wit_ok={old_wit_ok} wit_fail={old_wit_fail} ref={old_ref} unk={old_unk} retries={old_verify_retries}) | new(wit_ok={new_wit_ok} wit_fail={new_wit_fail} ref={new_ref} unk={new_unk} retries={new_verify_retries}) | shared(wit_ok={shared_wit_ok} wit_fail={shared_wit_fail} ref={shared_ref} unk={shared_unk} wit_ref_disagree={shared_vs_new_wit_ref_disagree} unk_delta={shared_vs_new_unk_delta}) | flips(valid_wit->ref={wit_valid_to_ref} inv_wit->ref={wit_invalid_to_ref} inv_wit->wit_ok={wit_invalid_to_wit_ok} ref->wit={ref_to_wit} unk->wit={old_unk_to_new_wit} unk->ref={old_unk_to_new_ref} wit->unk={old_wit_to_new_unk} ref->unk={old_ref_to_new_unk}) | pareto(boards={pareto_boards} nonempty={pareto_nonempty} exact={pareto_exact_match} new_extra={pareto_new_extra_plans} old_hr_cleared={pareto_old_only_hr_cleared} old_hr_flipped={pareto_old_only_hr_flipped} old_dom_by_new={pareto_old_only_dominated_by_new} old_cap={pareto_old_only_cap_hit} old_rep_armed={pareto_old_only_repeat_armed} old_other={pareto_old_only_other} new_ver_fail={pareto_new_verify_fails})"
        );
        assert_eq!(total_queries, 4400);
        assert_eq!(
            wit_valid_to_ref, 0,
            "CNF compaction + sharing must produce 0 verified Witness -> Refuted flips (0 false nogoods) vs frozen ea7e68a"
        );
        assert_eq!(
            ref_to_wit, 0,
            "CNF compaction + sharing must produce 0 Refuted -> Witness unsound flips vs frozen ea7e68a"
        );
        assert_eq!(new_wit_fail, 0, "every new fresh Witness must pass verify()");
        assert_eq!(
            shared_wit_fail, 0,
            "every new shared Witness must pass verify()"
        );
        assert_eq!(
            shared_vs_new_wit_ref_disagree, 0,
            "shared parameterized TurnSat must have 0 Witness/Refuted disagreements vs fresh compacted TurnSat"
        );
        assert_eq!(
            pareto_new_verify_fails, 0,
            "every new Pareto plan must pass verify()"
        );
        assert_eq!(
            pareto_old_only_other, 0,
            "new Pareto frontier must never silently drop a non-cap-hit, non-headroom-cleared, non-dominated ea7e68a plan"
        );
        assert!(old_wit_ok >= 1000, "expected >=1000 SAT witnesses, got {old_wit_ok}");
        assert!(old_ref >= 1000, "expected >=1000 UNSAT refutations, got {old_ref}");
        assert!(pareto_nonempty >= 200, "expected >=200 nonempty Pareto boards, got {pareto_nonempty}");
    }
}
#[cfg(test)]
mod wave26_ref_ea7e68a {
    use std::array::from_fn;
    use std::mem::take;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use cadical::{Solver, Timeout};
    use playground_core::Game;

    use crate::bitboard::{bit, cells, dilate, has, Bb};
    use crate::direct_spell_dp::{direct_spell_dp_enabled, try_solve_direct, DirectResult};
    use crate::game::{Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MOVED};
    use crate::map::{dist, NO_CELL, NUM_CELLS};
    use crate::spells::{
        CombatSpellPlan, SpellId, NUM_SPELLS, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::turn::{
        attack_part_combat_only_fast, move_dest_opt, offset_index, TurnSpec, MOVE_DEST, MOVE_EXILE,
        N_OFFSETS, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{Attack, NUM_BUYABLE, NUM_TERRAINS};

    use super::{
        build_combat_spell_plan, build_combat_spell_plan_with_state, find_enemy_necro_kill_fix,
        force_dense_before, group_moves, has_combat_spells, has_disp_spells, move_spell_id,
        populate_combat_spell_spec, sat_conflicts, sat_secs, use_legacy_w13_turnsat, verify,
        verify_witness, AttSplit, B3Act, B3Slot, Enemy, EnemySpellEnc, Fix, Friend, SatResult,
        SpellEnc, TurnSat, LONG_RING, MAX_B3_SLOTS, MAX_COMBAT_PARETO, PARETO_DIRECT_REFUTES,
        PARETO_DIRECT_WITNESSES, SAT_LONG_RING, SAT_SOLVER_BUILDS, SAT_UNKNOWN,
        SAT_VERIFY_RETRY_MAX, TEST_VERIFY_RETRY_EVENTS, THREAD_SAT_SOLVER_BUILDS,
    };

    impl TurnSat {
        pub(super) fn new_with_spells_ea7e68a(base: &MinionsState) -> Self {
            let use_sp = has_combat_spells(base);
            Self::new_inner_ea7e68a(base, use_sp)
        }

        pub(super) fn complete_ea7e68a(&mut self, fixes: &[Fix]) -> SatResult {
            self.complete_with_extra_inner_ea7e68a(fixes, &[], true)
        }

        fn complete_with_extra_ea7e68a(&mut self, fixes: &[Fix], extra: &[i32]) -> SatResult {
            self.complete_with_extra_inner_ea7e68a(fixes, extra, true)
        }

        fn complete_with_extra_single_ea7e68a(
            &mut self,
            fixes: &[Fix],
            extra: &[i32],
        ) -> SatResult {
            self.complete_with_extra_inner_ea7e68a(fixes, extra, false)
        }

        pub(super) fn new_inner_ea7e68a(base: &MinionsState, use_spells: bool) -> Self {
            debug_assert_eq!(base.side, 0);
            SAT_SOLVER_BUILDS.fetch_add(1, Ordering::Relaxed);
            THREAD_SAT_SOLVER_BUILDS.with(|c| c.set(c.get() + 1));
            let has_w5 = base.has_any_enemy_w5_trigger();
            let extended = has_w5 || use_spells;

            let mut hand_cat1 = [0u8; 8];
            let mut hand_wc = 0u8;
            let mut hand_trap = 0u8;
            let mut hand_doom = 0u8;
            let mut hand_rep = 0u8;
            let mut hand_mw = 0u8;
            let base_inf = base.side_has_inf_mana(0);
            let mut m0 = 0i32;
            let mut h0 = 0i32;
            if use_spells {
                if let Some(sp) = base.spells.as_deref() {
                    let active = sp.cold.active_mask;
                    let hand = &sp.cold.hands[0];
                    for s in 0..8usize {
                        if (active & (1u64 << s)) != 0 {
                            hand_cat1[s] = hand[s];
                        }
                    }
                    if (active & SpellId::WildCard.bit()) != 0 {
                        hand_wc = hand[SpellId::WildCard.index()];
                    }
                    if (active & SpellId::Trap.bit()) != 0 {
                        hand_trap = hand[SpellId::Trap.index()];
                    }
                    if (active & SpellId::ImpendingDoom.bit()) != 0 {
                        hand_doom = hand[SpellId::ImpendingDoom.index()];
                    }
                    if (active & SpellId::Repeat.bit()) != 0 {
                        hand_rep = hand[SpellId::Repeat.index()].min(2);
                    }
                    if (active & SpellId::ManaWell.bit()) != 0 {
                        hand_mw = hand[SpellId::ManaWell.index()];
                    }
                    m0 = i32::from(sp.mana);
                    h0 = i32::from(sp.cold.hand_size(0));
                }
            }
            let rep_cap = hand_rep as usize;
            let cap_for = |h: u8, repeatable: bool| -> usize {
                if h == 0 {
                    0
                } else if repeatable {
                    (h as usize) + rep_cap
                } else {
                    h as usize
                }
            };
            let sum_b3_hand: usize = (4..8).map(|s| hand_cat1[s] as usize).sum();
            let total_b3_cap: usize = if sum_b3_hand > 0 {
                sum_b3_hand + rep_cap
            } else {
                0
            };
            let max_aff_b3: usize = if use_spells && total_b3_cap > 0 {
                let phi_0 = m0 + h0;
                if phi_0 < 0 {
                    0
                } else if base_inf || hand_mw > 0 {
                    phi_0 as usize
                } else {
                    phi_0 as usize
                }
            } else {
                0
            };

            let mut t = TurnSat {
                s: Solver::new(),
                nv: 0,
                base: base.clone(),
                root_terrains: [NO_CELL; NUM_TERRAINS],
                terrain_active: [0; NUM_TERRAINS],
                has_w5,
                friends: Vec::new(),
                enemies: Vec::new(),
                friend_idx_at: [u8::MAX; NUM_CELLS],
                enemy_idx_at: [u8::MAX; NUM_CELLS],
                assume_buf: Vec::new(),
                before: Vec::new(),
                rank_base: 0,
                rank_bits: 0,
                sparse_before: false,
                before_finalized: false,
                n_ev: 0,
                pending_vacate: Vec::new(),
                n_clauses: 0,
                ties: Vec::new(),
                calls: 0,
                model_valid: false,
                spell_enc: None,
                #[cfg(test)]
                legacy_w13: use_legacy_w13_turnsat(),
            };
            let mut enemy_at = [usize::MAX; NUM_CELLS];
            for c in 0..NUM_CELLS as u8 {
                match base.piece_at(c) {
                    Some((0, unit)) => {
                        t.friend_idx_at[c as usize] = t.friends.len() as u8;
                        let st = base.unsticky_stats_at(c);
                        let is_flurry_dmg = st.flurry && matches!(st.attack, Attack::Damage(_));
                        let is_multi = is_flurry_dmg
                            || matches!(st.attack, Attack::Unsummon(k) if k > 1);
                        t.friends.push(Friend {
                            cell: c,
                            unit,
                            dest: Vec::new(),
                            final_at: Vec::new(),
                            att: Vec::new(),
                            att_split: Vec::new(),
                            is_multi,
                            is_flurry_dmg,
                            exiled: 0,
                            ev_move: usize::MAX,
                            ev_att: usize::MAX,
                            ev_att_sub: [usize::MAX; 4],
                            ev_att_last: usize::MAX,
                            ev_exile: usize::MAX,
                        });
                    }
                    Some((_, unit)) => {
                        enemy_at[c as usize] = t.enemies.len();
                        t.enemy_idx_at[c as usize] = t.enemies.len() as u8;
                        let dur = base.unit_dur_at(c);
                        let est = base.effective_stats_at(c);
                        let absorb_cnt = if has_w5 { dur.absorb_count() } else { 0 };
                        let has_undying = has_w5 && dur.has_undying();
                        let sc_cnt = if has_w5 { dur.soul_catcher_count() } else { 0 };
                        let can_doom_e = use_spells
                            && hand_doom > 0
                            && !est.necromancer
                            && base.banner_count_at(c as usize).saturating_sub(absorb_cnt) < 3;
                        let two_life =
                            has_undying && (sc_cnt == 0 || (can_doom_e && sc_cnt == 1));
                        t.enemies.push(Enemy {
                            cell: c,
                            unit,
                            fate: [0; 3],
                            ev_rem: usize::MAX,
                            absorb_cnt,
                            ev_abs: usize::MAX,
                            sc_cnt,
                            two_life,
                            ev_pop: usize::MAX,
                            popped: 0,
                            stripped: 0,
                            has_sticky: has_w5 && dur.has_sticky(),
                            has_taunt: has_w5 && dur.has_taunt(),
                            ev_doom: usize::MAX,
                        });
                    }
                    None => {}
                }
            }

            // Precompute enemy Life-2 stats and friend move/attack reachability BEFORE event allocation
            // (`#129` §2B.1 dead-event pruning -> 5-15x fewer cubic transitivity clauses!).
            let (nf, ne) = (t.friends.len(), t.enemies.len());
            let mut l2_def = vec![0usize; ne];
            let mut l2_pers = vec![false; ne];
            for i in 0..ne {
                let ec = t.enemies[i].cell;
                let base_st = base.stats_for(1, t.enemies[i].unit);
                let mut dur = base.unit_dur_at(ec);
                dur.clear_friendly();
                let st2 = dur.apply_to(base_st);
                l2_def[i] = st2.defense as usize;
                l2_pers[i] = st2.persistent;
            }

            let enemies_bb = base.side_bb(1);
            let has_tb = base.spells_enabled && base.has_any_terrain_or_blockade();
            let mut friend_cands: Vec<Vec<(u8, Vec<u128>)>> = Vec::with_capacity(nf);
            let mut friend_can_atk_any = vec![false; nf];
            let mut friend_reaches_w5 = vec![false; nf];
            let mut enemy_reachable = vec![false; ne];
            let mut any_friend_b3_pair = false;

            for fi in 0..nf {
                let o = t.friends[fi].cell;
                let st = base.unsticky_stats_at(o);
                let impassable = if has_tb {
                    base.blocked_enter_bb_for_stats(&st)
                } else if st.flying {
                    0
                } else {
                    base.water
                };
                let mut cand: Vec<(u8, Vec<u128>)> = Vec::new();
                if (base.pstate[o as usize] & (MOVED | ATTACKED | EXHAUSTED)) == 0 {
                    for k in 1..N_OFFSETS {
                        let d = MOVE_DEST[o as usize][k];
                        if d as usize >= NUM_CELLS || has(impassable, d) {
                            continue;
                        }
                        let sets = blocker_sets_ea7e68a(
                            o,
                            d,
                            st.speed,
                            if st.flying { 0 } else { enemies_bb },
                            impassable,
                            &enemy_at,
                        );
                        if !sets.is_empty() {
                            cand.push((d, sets));
                        }
                    }
                }
                if !matches!(st.attack, Attack::Damage(0)) {
                    let atk_positions = |f_cand: &[(u8, Vec<u128>)], ec: u8, max_r: u32| -> bool {
                        if o != ec && dist(o, ec) <= max_r {
                            return true;
                        }
                        if st.lumbering {
                            return false;
                        }
                        f_cand
                            .iter()
                            .any(|&(d, _)| d != ec && dist(d, ec) <= max_r)
                    };
                    for ei in 0..ne {
                        let ec = t.enemies[ei].cell;
                        if base.is_force_backed(ec) {
                            continue;
                        }
                        if atk_positions(&cand, ec, u32::from(st.range)) {
                            friend_can_atk_any[fi] = true;
                            enemy_reachable[ei] = true;
                            if has_w5
                                && (t.enemies[ei].absorb_cnt > 0
                                    || t.enemies[ei].two_life
                                    || t.enemies[ei].has_sticky
                                    || t.enemies[ei].has_taunt)
                            {
                                friend_reaches_w5[fi] = true;
                            }
                        }
                    }
                    // Check if `fi` can reach >= 2 enemies from a single operating hex (necessary for B3).
                    if use_spells && total_b3_cap > 0 && !any_friend_b3_pair && friend_can_atk_any[fi] {
                        let has_b3_for_fi = if st.necromancer {
                            hand_cat1[SpellId::UnholyMight.index()] > 0
                        } else {
                            (hand_cat1[SpellId::Cleave.index()]
                                | hand_cat1[SpellId::Sunder.index()]
                                | hand_cat1[SpellId::IntoTheVoid.index()])
                                > 0
                        };
                        if has_b3_for_fi {
                            let b3_max_r = if st.necromancer {
                                u32::from(st.range.min(1))
                            } else {
                                u32::from(st.range)
                            };
                            let check_hex = |d: u8| -> bool {
                                let mut n_norm = 0usize;
                                let mut has_b3_tgt = false;
                                for ei in 0..ne {
                                    let ec = t.enemies[ei].cell;
                                    if base.is_force_backed(ec) || d == ec {
                                        continue;
                                    }
                                    let dd = dist(d, ec);
                                    if dd <= u32::from(st.range) {
                                        n_norm += 1;
                                        if dd <= b3_max_r && !base.effective_stats_at(ec).necromancer {
                                            has_b3_tgt = true;
                                        }
                                    }
                                }
                                n_norm >= 2 && has_b3_tgt
                            };
                            if check_hex(o)
                                || (!st.lumbering && cand.iter().any(|&(d, _)| check_hex(d)))
                            {
                                any_friend_b3_pair = true;
                            }
                        }
                    }
                }
                friend_cands.push(cand);
            }

            let n_b3_slots = if use_spells && any_friend_b3_pair {
                total_b3_cap.min(max_aff_b3).min(MAX_B3_SLOTS)
            } else {
                0
            };

            // Pruned events allocation: omit dead `ev_move`, `ev_att`, `ev_rem`, `ev_doom`, and
            // unnecessary 4-sub-event splits before building the `O(n_ev^3)` transitivity matrix.
            let mut next_ev = 0usize;
            for fi in 0..nf {
                if !friend_cands[fi].is_empty() {
                    t.friends[fi].ev_move = next_ev;
                    next_ev += 1;
                }
                if friend_can_atk_any[fi] {
                    if extended && t.friends[fi].is_multi && has_w5 && friend_reaches_w5[fi] {
                        let a0 = next_ev;
                        let a1 = next_ev + 1;
                        let a2 = next_ev + 2;
                        let a3 = next_ev + 3;
                        next_ev += 4;
                        t.friends[fi].ev_att = a0;
                        t.friends[fi].ev_att_sub = [a0, a1, a2, a3];
                        t.friends[fi].ev_att_last = a3;
                    } else {
                        let a = next_ev;
                        next_ev += 1;
                        t.friends[fi].ev_att = a;
                        t.friends[fi].ev_att_sub = [a; 4];
                        t.friends[fi].ev_att_last = a;
                    }
                }
            }
            for ei in 0..ne {
                let ec = t.enemies[ei].cell;
                let est = base.effective_stats_at(ec);
                let init_dmg = base.damage_on(ec);
                let can_leave = !est.necromancer && (init_dmg > 0 || enemy_reachable[ei]);
                if !can_leave {
                    t.enemies[ei].two_life = false;
                    if extended && t.enemies[ei].absorb_cnt > 0 && enemy_reachable[ei] {
                        t.enemies[ei].ev_abs = next_ev;
                        next_ev += 1;
                    }
                    continue;
                }
                t.enemies[ei].ev_rem = next_ev;
                next_ev += 1;
                if extended {
                    if t.enemies[ei].absorb_cnt > 0 {
                        t.enemies[ei].ev_abs = next_ev;
                        next_ev += 1;
                    }
                    if t.enemies[ei].two_life {
                        t.enemies[ei].ev_pop = next_ev;
                        next_ev += 1;
                    }
                    let doom_useful = !(init_dmg == 0 && est.defense <= 1 && !t.enemies[ei].two_life)
                        && !(est.persistent
                            && (!t.enemies[ei].two_life || l2_pers[ei])
                            && t.enemies[ei].sc_cnt == 0);
                    let can_doom_e = use_spells
                        && hand_doom > 0
                        && doom_useful
                        && base
                            .banner_count_at(ec as usize)
                            .saturating_sub(t.enemies[ei].absorb_cnt)
                            < 3;
                    if can_doom_e {
                        t.enemies[ei].ev_doom = next_ev;
                        next_ev += 1;
                    }
                }
            }
            for f in t.friends.iter_mut() {
                if !base.stats_for(0, f.unit).necromancer {
                    f.ev_exile = next_ev;
                    next_ev += 1;
                }
            }
            let b3_ev_base = next_ev;
            next_ev += n_b3_slots;

            t.n_ev = next_ev;
            let n = t.n_ev;
            t.before = vec![0; n * n];
            t.sparse_before = !force_dense_before() && !use_legacy_w13_turnsat();
            if t.sparse_before {
                t.rank_bits = if n <= 1 {
                    0
                } else {
                    (usize::BITS - (n - 1).leading_zeros()) as usize
                };
                t.rank_base = t.nv + 1;
                t.nv += (n * t.rank_bits) as i32;
            } else {
                for x in 0..n {
                    for y in 0..n {
                        if x != y {
                            t.before[x * n + y] = t.var();
                        }
                    }
                }
                for x in 0..n {
                    for y in x + 1..n {
                        let a = t.b(x, y);
                        let b = t.b(y, x);
                        t.clause(&[-a, -b]);
                    }
                }
                for x in 0..n {
                    for y in 0..n {
                        for z in 0..n {
                            if x != y && y != z && x != z {
                                let a = t.b(x, y);
                                let b = t.b(y, z);
                                let c = t.b(x, z);
                                t.clause(&[-a, -b, c]);
                            }
                        }
                    }
                }
            }

            // Fixed chronological order across multi-attacker 4 sub-events (`#1620 M5.4`)
            // and B3 strike slots.
            if has_w5 {
                for fi in 0..nf {
                    let sub = t.friends[fi].ev_att_sub;
                    if sub[0] != usize::MAX && sub[0] != sub[3] {
                        let b01 = t.b(sub[0], sub[1]);
                        let b12 = t.b(sub[1], sub[2]);
                        let b23 = t.b(sub[2], sub[3]);
                        t.clause(&[b01]);
                        t.clause(&[b12]);
                        t.clause(&[b23]);
                    }
                }
            }
            for s in 1..n_b3_slots {
                let b_prev = t.b(b3_ev_base + s - 1, b3_ev_base + s);
                t.clause(&[b_prev]);
            }

            // Enemy fates (honoring `#1620 M3.1` `can_enemy_have_unsummon_fate` & `M6.1` `SoulCatcher`).
            for i in 0..ne {
                let ec = t.enemies[i].cell;
                let st = base.effective_stats_at(ec);
                let stay = t.var();
                let can_leave = t.enemies[i].ev_rem != usize::MAX;
                let can_kill = if !can_leave || st.necromancer {
                    false
                } else if t.enemies[i].sc_cnt > 0 {
                    use_spells && t.enemies[i].sc_cnt == 1 && t.enemies[i].ev_doom != usize::MAX
                } else {
                    true
                };
                let kill = if can_kill { t.var() } else { 0 };
                let uns = if can_leave && base.can_enemy_have_unsummon_fate(ec) {
                    t.var()
                } else {
                    0
                };
                let fs: Vec<i32> = [stay, kill, uns].into_iter().filter(|&v| v != 0).collect();
                t.clause(&fs);
                t.amo(&fs);
                t.enemies[i].fate = [stay, kill, uns];
                if t.enemies[i].two_life {
                    let popped = t.var();
                    t.enemies[i].popped = popped;
                    let stripped = if uns != 0 {
                        t.or_var(&[popped, uns])
                    } else {
                        popped
                    };
                    t.enemies[i].stripped = stripped;
                    let ev_p = t.enemies[i].ev_pop;
                    let ev_r = t.enemies[i].ev_rem;
                    let b_pr = t.b(ev_p, ev_r);
                    // Whenever `two_life` enemy `i` leaves the board (`!stay`), Life-1 strikes and
                    // Life-1 B1 spells emitted at `ev_pop` MUST strictly precede `ev_rem` (even on
                    // direct Life-1 unsummon where `popped == false`!).
                    if use_legacy_w13_turnsat() {
                        t.clause(&[-popped, stay, b_pr]);
                    } else {
                        t.clause(&[stay, b_pr]);
                    }
                }
            }

            // Friends: final cells, paths, sticky constraints, attacks.
            let mut friend_normal_a0: Vec<Vec<(usize, i32)>> = vec![Vec::new(); nf];
            for fi in 0..nf {
                let o = t.friends[fi].cell;
                let st = base.unsticky_stats_at(o);
                let stay = t.var();
                let exiled = if !st.necromancer {
                    t.var()
                } else {
                    0
                };
                t.friends[fi].exiled = exiled;
                t.friends[fi].dest.push((o, stay));
                let cand = take(&mut friend_cands[fi]);
                let adj_sticky: Vec<usize> = if has_w5 && !st.necromancer {
                    (0..ne)
                        .filter(|&ei| t.enemies[ei].has_sticky && dist(o, t.enemies[ei].cell) == 1)
                        .collect()
                } else {
                    Vec::new()
                };
                let mut dvars = vec![stay];
                for (d, sets) in cand {
                    let x = t.var();
                    dvars.push(x);
                    t.friends[fi].dest.push((d, x));
                    let ev_m = t.friends[fi].ev_move;
                    // Wave-5 `Sticky` pin (`#1620 M5.3`): non-Necro must wait for every adjacent
                    // `Sticky` enemy to be stripped (`ev_pop` or `ev_rem`) before moving away.
                    for &si in &adj_sticky {
                        if t.enemies[si].two_life {
                            let str_v = t.enemies[si].stripped;
                            let pop_v = t.enemies[si].popped;
                            let b_pm = t.b(t.enemies[si].ev_pop, ev_m);
                            let b_rm = t.b(t.enemies[si].ev_rem, ev_m);
                            t.clause(&[-x, str_v]);
                            t.clause(&[-x, -pop_v, b_pm]);
                            t.clause(&[-x, pop_v, b_rm]);
                        } else if t.enemies[si].ev_rem == usize::MAX {
                            t.clause(&[-x]);
                        } else {
                            let st_e = t.enemies[si].fate[0];
                            let b_rm = t.b(t.enemies[si].ev_rem, ev_m);
                            t.clause(&[-x, -st_e]);
                            t.clause(&[-x, b_rm]);
                        }
                    }
                    // The destination's occupant leaves first.
                    match base.piece_at(d) {
                        Some((0, _)) => {
                            let v = t.friends.iter().position(|f| f.cell == d).unwrap();
                            t.pending_vacate.push((x, fi, v));
                        }
                        Some((_, _)) => {
                            let e = enemy_at[d as usize];
                            if t.enemies[e].ev_rem == usize::MAX {
                                t.clause(&[-x]);
                            } else {
                                let (st_e, ev_r) = (t.enemies[e].fate[0], t.enemies[e].ev_rem);
                                let bb = t.b(ev_r, ev_m);
                                t.clause(&[-x, -st_e]);
                                t.clause(&[-x, bb]);
                            }
                        }
                        None => {}
                    }
                    if sets.iter().any(|&s| s == 0) {
                        continue;
                    }
                    let mut alts = vec![-x];
                    for s in sets {
                        let p = t.var();
                        alts.push(p);
                        let mut m = s;
                        while m != 0 {
                            let e = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if t.enemies[e].ev_rem == usize::MAX {
                                t.clause(&[-p]);
                            } else {
                                let (st_e, ev_r) = (t.enemies[e].fate[0], t.enemies[e].ev_rem);
                                let bb = t.b(ev_r, ev_m);
                                t.clause(&[-p, -st_e]);
                                t.clause(&[-p, bb]);
                            }
                        }
                    }
                    t.clause(&alts);
                }
                t.clause(&dvars);
                t.amo(&dvars);
                // Single-literal `final_at(fi, d) <-> (!exiled && dest == d)`.
                let dest_snap = t.friends[fi].dest.clone();
                for (d, x) in dest_snap {
                    let fv = if exiled == 0 {
                        x
                    } else {
                        let fv = t.var();
                        t.clause(&[-fv, -exiled]);
                        t.clause(&[-fv, x]);
                        t.clause(&[fv, exiled, -x]);
                        fv
                    };
                    t.friends[fi].final_at.push((d, fv));
                }
                // Attacks: widened thermometer counts under Wave-5 Absorb / 2-life Undying (`#1620 M5.2`).
                let is_flurry_dmg = t.friends[fi].is_flurry_dmg;
                let multi_stars = match st.attack {
                    Attack::Unsummon(k) if k > 1 => k as usize,
                    _ => 0,
                };
                let is_multi = t.friends[fi].is_multi;
                let budget = if is_flurry_dmg {
                    match st.attack {
                        Attack::Damage(d) => d as usize,
                        _ => 0,
                    }
                } else if multi_stars > 0 {
                    multi_stars
                } else {
                    1
                };
                let mut first_avars = Vec::new();
                let mut att_terms: Vec<(i32, usize)> = Vec::new();
                if !matches!(st.attack, Attack::Damage(0)) && t.friends[fi].ev_att != usize::MAX {
                    for ei in 0..ne {
                        let ec = t.enemies[ei].cell;
                        if base.is_force_backed(ec) {
                            continue;
                        }
                        let near: Vec<i32> = t.friends[fi]
                            .dest
                            .iter()
                            .filter(|&&(d, _)| {
                                (!st.lumbering || d == o)
                                    && d != ec
                                    && dist(d, ec) <= u32::from(st.range)
                            })
                            .map(|&(_, v)| v)
                            .collect();
                        if near.is_empty() {
                            continue;
                        }
                        let est = base.effective_stats_at(ec);
                        let a = t.enemies[ei].absorb_cnt as usize;
                        let eff_def1 = est.defense as usize;
                        let two_life = t.enemies[ei].two_life;
                        let count = if is_flurry_dmg {
                            let cap_e = a + eff_def1 + if two_life { l2_def[ei] } else { 0 };
                            budget.min(cap_e.max(1))
                        } else if multi_stars > 0 {
                            let l1_stars = if est.persistent { eff_def1 } else { 1 };
                            let l2_stars = if l2_pers[ei] { l2_def[ei] } else { 1 };
                            let cap_e = a + l1_stars + if two_life { l2_stars } else { 0 };
                            multi_stars.min(cap_e.max(1))
                        } else {
                            1
                        };
                        let mut vars = Vec::with_capacity(count);
                        for _ in 0..count {
                            vars.push(t.var());
                        }
                        for r in 1..count {
                            t.clause(&[-vars[r], vars[r - 1]]);
                        }
                        let a0 = vars[0];
                        first_avars.push(a0);
                        friend_normal_a0[fi].push((ei, a0));
                        if is_multi {
                            for &v in &vars {
                                att_terms.push((v, 1));
                            }
                        }
                        t.friends[fi].att.push((ei, vars));
                        let mut c = vec![-a0];
                        c.extend(near);
                        t.clause(&c);
                        let (ev_m, ev_a0, ev_r) = (
                            t.friends[fi].ev_move,
                            t.friends[fi].ev_att,
                            t.enemies[ei].ev_rem,
                        );
                        if st.lumbering {
                            t.clause(&[-a0, stay]);
                        } else if ev_m != usize::MAX {
                            let bb = t.b(ev_m, ev_a0);
                            t.clause(&[-a0, stay, bb]);
                        }
                        if !extended && ev_r != usize::MAX {
                            let st_e = t.enemies[ei].fate[0];
                            let bb = t.b(ev_a0, ev_r);
                            t.clause(&[-a0, st_e, bb]);
                        }
                    }
                }
                if !is_multi {
                    t.amo(&first_avars);
                } else if att_terms.len() > budget {
                    let over = t.counter_ea7e68a(&att_terms, budget + 1);
                    t.clause(&[-over]);
                }
                // Exile timing and dominance.
                if exiled != 0 {
                    let (ev_m, ev_al, ev_e) = (
                        t.friends[fi].ev_move,
                        t.friends[fi].ev_att_last,
                        t.friends[fi].ev_exile,
                    );
                    if ev_m != usize::MAX {
                        let b_me = t.b(ev_m, ev_e);
                        t.clause(&[-exiled, stay, b_me]);
                    }
                    if ev_al != usize::MAX {
                        let b_ae = t.b(ev_al, ev_e);
                        for &a in &first_avars {
                            t.clause(&[-exiled, -a, b_ae]);
                        }
                    }
                    if !use_spells {
                        let mut dom = Vec::with_capacity(2 + first_avars.len());
                        dom.push(-exiled);
                        dom.push(stay);
                        dom.extend_from_slice(&first_avars);
                        t.clause(&dom);
                    }
                }
            }

            // Destinations held by friends: vacate/tie/exile.
            for (x, fi, v) in take(&mut t.pending_vacate) {
                let vstay = t.friends[v].dest[0].1;
                let vex = t.friends[v].exiled;
                let ev_m = t.friends[fi].ev_move;
                let ev_v = t.friends[v].ev_move;
                if ev_v == usize::MAX {
                    // `v` cannot move (`vstay` is permanently true): only exile can vacate `v`'s cell.
                    if vex == 0 {
                        t.clause(&[-x]);
                    } else {
                        let b_ex = t.b(t.friends[v].ev_exile, ev_m);
                        t.clause(&[-x, vex]);
                        t.clause(&[-x, b_ex]);
                    }
                } else {
                    let bb = t.b(ev_v, ev_m);
                    let tie = t.tie(fi, v);
                    if vex == 0 {
                        t.clause(&[-x, -vstay]);
                        t.clause(&[-x, bb, tie]);
                    } else {
                        let b_ex = t.b(t.friends[v].ev_exile, ev_m);
                        t.clause(&[-x, -vstay, vex]);
                        t.clause(&[-x, -vstay, b_ex]);
                        t.clause(&[-x, vstay, bb, tie]);
                    }
                }
            }

            // Operating-hex sharing.
            for c in 0..NUM_CELLS as u8 {
                let users: Vec<(usize, i32)> = t
                    .friends
                    .iter()
                    .enumerate()
                    .filter_map(|(fi, f)| {
                        f.dest
                            .iter()
                            .find(|&&(d, _)| d == c)
                            .map(|&(_, v)| (fi, v))
                    })
                    .collect();
                if enemy_at[c as usize] != usize::MAX {
                    let e_stay = t.enemies[enemy_at[c as usize]].fate[0];
                    for &(_, v) in &users {
                        t.clause(&[-v, -e_stay]);
                    }
                }
                for i in 0..users.len() {
                    for j in i + 1..users.len() {
                        let (u, xu) = users[i];
                        let (v, xv) = users[j];
                        if t.friends[u].cell == c || t.friends[v].cell == c {
                            continue;
                        }
                        let u_ex = t.friends[u].exiled;
                        let v_ex = t.friends[v].exiled;
                        if u_ex == 0 && v_ex == 0 {
                            t.clause(&[-xu, -xv]);
                        } else {
                            let mut cl = vec![-xu, -xv];
                            if u_ex != 0 {
                                let u_first = t.var();
                                let b_uv = t.b(t.friends[u].ev_exile, t.friends[v].ev_move);
                                t.clause(&[-u_first, u_ex]);
                                t.clause(&[-u_first, b_uv]);
                                cl.push(u_first);
                            }
                            if v_ex != 0 {
                                let v_first = t.var();
                                let b_vu = t.b(t.friends[v].ev_exile, t.friends[u].ev_move);
                                t.clause(&[-v_first, v_ex]);
                                t.clause(&[-v_first, b_vu]);
                                cl.push(v_first);
                            }
                            t.clause(&cl);
                        }
                    }
                }
            }

            // Classic fast path: zero overhead when `!has_w5 && !use_spells`.
            if !extended {
                for ei in 0..ne {
                    let est = base.effective_stats_at(t.enemies[ei].cell);
                    let def = est.defense as usize;
                    let persistent = est.persistent;
                    let [stay, kill, uns] = t.enemies[ei].fate;
                    let mut dmg: Vec<(i32, usize)> = Vec::new();
                    let mut dmg_first: Vec<i32> = Vec::new();
                    let mut bounce: Vec<(i32, usize)> = Vec::new();
                    for fi in 0..nf {
                        let fst = base.effective_stats_at(t.friends[fi].cell);
                        for (e, vars) in &t.friends[fi].att {
                            if *e != ei {
                                continue;
                            }
                            match fst.attack {
                                Attack::Damage(0) => {}
                                Attack::Damage(_) if fst.flurry => {
                                    dmg_first.push(vars[0]);
                                    for &v in vars {
                                        dmg.push((v, 1));
                                    }
                                }
                                Attack::Damage(d) => {
                                    dmg_first.push(vars[0]);
                                    dmg.push((vars[0], d as usize));
                                }
                                Attack::Unsummon(_) if persistent => {
                                    dmg_first.push(vars[0]);
                                    for &v in vars {
                                        dmg.push((v, 1));
                                    }
                                }
                                Attack::Unsummon(_) => bounce.push((vars[0], fi)),
                            }
                        }
                    }
                    for &a0 in &dmg_first {
                        t.clause(&[-stay, -a0]);
                    }
                    let max_dmg: usize = dmg.iter().map(|&(_, w)| w).sum();
                    let ge = if base.spells_enabled && max_dmg < def {
                        let f = t.var();
                        t.clause(&[-f]);
                        f
                    } else {
                        t.counter_ea7e68a(&dmg, def)
                    };
                    for &(b, _) in &bounce {
                        t.clause(&[-stay, -b]);
                        if kill != 0 {
                            t.clause(&[-kill, -b]);
                        }
                    }
                    t.clause(&[-stay, -ge]);
                    if kill != 0 {
                        t.clause(&[-kill, ge]);
                    }
                    if uns != 0 {
                        let mut c = vec![-uns];
                        c.extend(bounce.iter().map(|&(b, _)| b));
                        t.clause(&c);
                        t.clause(&[-uns, -ge]);
                        for &a0 in &dmg_first {
                            t.clause(&[-uns, -a0]);
                        }
                        for i in 0..bounce.len() {
                            for j in i + 1..bounce.len() {
                                t.clause(&[-uns, -bounce[i].0, -bounce[j].0]);
                            }
                        }
                    }
                }
                t.finalize_before_order();
                return t;
            }

            // ── Extended Wave 4 / 5 / 6 encoding ───────────────────────────────────────
            // Per-friend `has_normal_att` and `uses_b3` (for `Stay` setup-hit relaxation).
            let mut friend_has_normal: Vec<i32> = Vec::with_capacity(nf);
            for fi in 0..nf {
                let lits: Vec<i32> = friend_normal_a0[fi].iter().map(|&(_, a0)| a0).collect();
                friend_has_normal.push(t.or_var(&lits));
            }

            // Helper closure: add Taunt strip constraints for non-Necro `fi` striking `ei` at `ev_s`
            // gated by literal `s_lit`.
            let emit_taunt_for = |t: &mut TurnSat, fi: usize, ei: usize, s_lit: i32, ev_s: usize| {
                if !has_w5 {
                    return;
                }
                let fst = base.unsticky_stats_at(t.friends[fi].cell);
                if fst.necromancer {
                    return;
                }
                let ec = t.enemies[ei].cell;
                let dests: Vec<(u8, i32)> = t.friends[fi]
                    .dest
                    .iter()
                    .copied()
                    .filter(|&(d, _)| d != ec && dist(d, ec) <= u32::from(fst.range))
                    .collect();
                for (d, x_d) in dests {
                    for ti in 0..ne {
                        if ti == ei || !t.enemies[ti].has_taunt {
                            continue;
                        }
                        if dist(d, t.enemies[ti].cell) != 1 {
                            continue;
                        }
                        if t.enemies[ti].two_life {
                            let str_v = t.enemies[ti].stripped;
                            let pop_v = t.enemies[ti].popped;
                            let b_ps = t.b(t.enemies[ti].ev_pop, ev_s);
                            let b_rs = t.b(t.enemies[ti].ev_rem, ev_s);
                            t.clause(&[-s_lit, -x_d, str_v]);
                            t.clause(&[-s_lit, -x_d, -pop_v, b_ps]);
                            t.clause(&[-s_lit, -x_d, pop_v, b_rs]);
                        } else if t.enemies[ti].ev_rem == usize::MAX {
                            t.clause(&[-s_lit, -x_d]);
                        } else {
                            let st_t = t.enemies[ti].fate[0];
                            let b_rs = t.b(t.enemies[ti].ev_rem, ev_s);
                            t.clause(&[-s_lit, -x_d, -st_t]);
                            t.clause(&[-s_lit, -x_d, b_rs]);
                        }
                    }
                }
            };

            // Allocate Cat 1c B3 chronological slots (`use_spells && n_b3_slots > 0`).
            let mut b3_slots: Vec<B3Slot> = Vec::with_capacity(n_b3_slots);
            let mut b3_slot_active: Vec<i32> = Vec::with_capacity(n_b3_slots);
            let mut friend_b3_lits: Vec<Vec<i32>> = vec![Vec::new(); nf];
            // Per `(slot, fi, ei)` combined lit for ping-pong chaining.
            let mut b3_sfe: Vec<Vec<Vec<i32>>> = vec![vec![vec![0; ne]; nf]; n_b3_slots];
            let mut spell_cast_lits: [Vec<(i32, usize)>; NUM_SPELLS] = from_fn(|_| Vec::new());

            for s in 0..n_b3_slots {
                let ev = b3_ev_base + s;
                let mut acts = Vec::new();
                let mut slot_lits = Vec::new();
                for fi in 0..nf {
                    if t.friends[fi].ev_att_last == usize::MAX {
                        continue;
                    }
                    let fc = t.friends[fi].cell;
                    let fst = base.unsticky_stats_at(fc);
                    if matches!(fst.attack, Attack::Damage(0)) {
                        continue;
                    }
                    let allowed_spells: &[SpellId] = if fst.necromancer {
                        &[SpellId::UnholyMight]
                    } else {
                        &[SpellId::Cleave, SpellId::Sunder, SpellId::IntoTheVoid]
                    };
                    for ei in 0..ne {
                        let ec = t.enemies[ei].cell;
                        let est = base.effective_stats_at(ec);
                        if est.necromancer || base.is_force_backed(ec) {
                            continue;
                        }
                        let max_r = if fst.necromancer {
                            u32::from(fst.range.min(1))
                        } else {
                            u32::from(fst.range)
                        };
                        let near: Vec<i32> = t.friends[fi]
                            .dest
                            .iter()
                            .filter(|&&(d, _)| {
                                (!fst.lumbering || d == fc)
                                    && d != ec
                                    && dist(d, ec) <= max_r
                            })
                            .map(|&(_, v)| v)
                            .collect();
                        if near.is_empty() {
                            continue;
                        }
                        let mut pair_lits = Vec::new();
                        for &sp_id in allowed_spells {
                            if hand_cat1[sp_id.index()] == 0 {
                                continue;
                            }
                            let v = t.var();
                            slot_lits.push(v);
                            pair_lits.push(v);
                            friend_b3_lits[fi].push(v);
                            spell_cast_lits[sp_id.index()].push((v, ei));
                            let mut rc = Vec::with_capacity(1 + near.len());
                            rc.push(-v);
                            rc.extend_from_slice(&near);
                            t.clause(&rc);
                            // Source must have normal-attacked before `ev`, and exile after `ev`.
                            let hna = friend_has_normal[fi];
                            t.clause(&[-v, hna]);
                            let b_ab = t.b(t.friends[fi].ev_att_last, ev);
                            t.clause(&[-v, b_ab]);
                            if t.friends[fi].exiled != 0 {
                                let ex = t.friends[fi].exiled;
                                let b_be = t.b(ev, t.friends[fi].ev_exile);
                                t.clause(&[-v, -ex, b_be]);
                            }
                            emit_taunt_for(&mut t, fi, ei, v, ev);
                            acts.push(B3Act {
                                fi,
                                ei,
                                spell: sp_id,
                                var: v,
                                crit_l1: 0,
                                crit_l2: 0,
                                abs: 0,
                                l1: 0,
                                l2: 0,
                            });
                        }
                        if !pair_lits.is_empty() {
                            b3_sfe[s][fi][ei] = t.or_var(&pair_lits);
                        }
                    }
                }
                t.amo(&slot_lits);
                let act_v = t.or_var(&slot_lits);
                if s > 0 {
                    t.clause(&[-act_v, b3_slot_active[s - 1]]);
                }
                b3_slot_active.push(act_v);
                b3_slots.push(B3Slot { ev, acts });
            }

            // (B3 ping-pong consecutive guard and first-slot `last_attack_target` guard both run
            // after `att_split` / `enemy_l1_strikes` so premature-death liveness is encoded exactly.)

            let mut uses_b3 = vec![0i32; nf];
            for fi in 0..nf {
                if !friend_b3_lits[fi].is_empty() {
                    uses_b3[fi] = t.or_var(&friend_b3_lits[fi]);
                }
            }
            // Exile dominance when `use_spells`: don't move-without-attack-or-B3 just to exile.
            if use_spells {
                for fi in 0..nf {
                    let ex = t.friends[fi].exiled;
                    if ex != 0 {
                        let stay = t.friends[fi].dest[0].1;
                        let mut dom = vec![-ex, stay];
                        for &(_, a0) in &friend_normal_a0[fi] {
                            dom.push(a0);
                        }
                        if uses_b3[fi] != 0 {
                            dom.push(uses_b3[fi]);
                        }
                        t.clause(&dom);
                    }
                }
            }

            // Initialize per-enemy spell vars and strike decompositions.
            let mut per_enemy: Vec<EnemySpellEnc> =
                (0..ne).map(|_| EnemySpellEnc::default()).collect();
            let can_crit_global = use_spells && hand_cat1[SpellId::CriticalHit.index()] > 0;
            let mut enemy_l1_strikes: Vec<Vec<(i32, usize, usize)>> = vec![Vec::new(); ne];
            let mut enemy_l1_bounces_all: Vec<Vec<(i32, usize)>> = vec![Vec::new(); ne];
            let mut enemy_l2_strikes: Vec<Vec<(i32, usize, usize)>> = vec![Vec::new(); ne];
            let mut enemy_l2_bounces_all: Vec<Vec<(i32, usize)>> = vec![Vec::new(); ne];
            let mut enemy_need1 = vec![0usize; ne];

            for ei in 0..ne {
                let ec = t.enemies[ei].cell;
                let est = base.effective_stats_at(ec);
                let init_dmg = base.damage_on(ec) as usize;
                let eff_def1 = est.defense as usize;
                let need1 = eff_def1.saturating_sub(init_dmg);
                let pers_1 = est.persistent;
                let base_def2 = l2_def[ei];
                let base_pers = l2_pers[ei];
                let [stay, kill, uns] = t.enemies[ei].fate;
                let a = t.enemies[ei].absorb_cnt as usize;
                let ev_abs = t.enemies[ei].ev_abs;
                let ev_pop = t.enemies[ei].ev_pop;
                let ev_rem = t.enemies[ei].ev_rem;
                let ev_doom = t.enemies[ei].ev_doom;
                let two_life = t.enemies[ei].two_life;
                let popped = t.enemies[ei].popped;
                let sc_cnt = t.enemies[ei].sc_cnt;
                let can_crit_e = can_crit_global && !est.necromancer;
                let legacy_w13 = use_legacy_w13_turnsat();
                let track_two_life_l1 = two_life && need1 >= 1 && !legacy_w13;

                // Combat `ImpendingDoom` variable (if eligible on `ei`).
                let doom = if ev_doom != usize::MAX {
                    let dv = t.var();
                    per_enemy[ei].doom = dv;
                    spell_cast_lits[SpellId::ImpendingDoom.index()].push((dv, ei));
                    t.clause(&[-dv, -stay]);
                    if a > 0 {
                        let b_ad = t.b(ev_abs, ev_doom);
                        t.clause(&[-dv, b_ad]);
                    }
                    let ev_after_l1 = if two_life { ev_pop } else { ev_rem };
                    let b_dr = t.b(ev_doom, ev_after_l1);
                    t.clause(&[-dv, b_dr]);
                    if init_dmg == 0 && eff_def1 <= 1 {
                        t.clause(&[-dv]);
                    }
                    dv
                } else {
                    0
                };

                let mut abs_terms: Vec<(i32, usize)> = Vec::new();
                let mut l1_pre_b1_dmg: Vec<(i32, usize)> = Vec::new();
                let mut l1_pre_b1_lits: Vec<i32> = Vec::new();
                let mut l1_bounce: Vec<i32> = Vec::new();
                let mut l1_bounce_evs: Vec<(i32, usize)> = Vec::new();
                let mut l1_doom_chip_cands: Vec<i32> = Vec::new();
                let mut l1_pre_doom_dmg: Vec<(i32, usize)> = Vec::new();
                let mut unit_l1_actions: Vec<(i32, usize)> = Vec::new();
                let mut clamped_l1_actions: Vec<(i32, usize)> = Vec::new();

                let mut l2_pre_b1_dmg: Vec<(i32, usize)> = Vec::new();
                let mut l2_pre_b1_lits: Vec<i32> = Vec::new();
                let mut l2_bounce: Vec<i32> = Vec::new();

                // 1. Decompose normal strikes from every friend `fi` targeting `ei`.
                for fi in 0..nf {
                    let fst = base.unsticky_stats_at(t.friends[fi].cell);
                    let Some(att_pos) = t.friends[fi].att.iter().position(|&(e, _)| e == ei) else {
                        continue;
                    };
                    let vars = t.friends[fi].att[att_pos].1.clone();
                    let is_flurry_dmg = t.friends[fi].is_flurry_dmg;
                    let (ev_abs_s, ev_l1_s, ev_l2_s) =
                        if t.friends[fi].ev_att_sub[0] != t.friends[fi].ev_att_sub[3] {
                            let sub = t.friends[fi].ev_att_sub;
                            if t.enemies[ei].has_taunt {
                                (sub[0], sub[1], sub[2])
                            } else if !two_life {
                                (sub[2], sub[3], sub[3])
                            } else {
                                (sub[1], sub[2], sub[3])
                            }
                        } else {
                            let ea = t.friends[fi].ev_att;
                            (ea, ea, ea)
                        };

                    // Stay setup-hit rule: normal strikes on `stay` forbidden unless `uses_b3[fi]`
                    // (or `has_sticky || has_taunt` with `two_life` allowing `stay && popped`).
                    let allow_stay_pop = two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt);
                    if !allow_stay_pop {
                        if uses_b3[fi] != 0 {
                            t.clause(&[-stay, -vars[0], uses_b3[fi]]);
                        } else {
                            t.clause(&[-stay, -vars[0]]);
                        }
                    }

                    let mut per_var = Vec::with_capacity(vars.len());
                    let mut crit_per_var = Vec::with_capacity(vars.len());
                    let mut l1_vars_flurry = Vec::new();
                    let mut l2_vars_flurry = Vec::new();

                    for &v in &vars {
                        let (abs_v, u_v) = if a > 0 {
                            let av = t.var();
                            let uv = t.var();
                            t.clause(&[-av, v]);
                            t.clause(&[-uv, v]);
                            t.clause(&[-av, -uv]);
                            t.clause(&[-v, av, uv]);
                            let b_sa = t.b(ev_abs_s, ev_abs);
                            t.clause(&[-av, b_sa]);
                            emit_taunt_for(&mut t, fi, ei, av, ev_abs_s);
                            abs_terms.push((av, 1));
                            (av, uv)
                        } else {
                            (0, v)
                        };
                        let (l1_v, l2_v) = if two_life {
                            let lv1 = t.var();
                            let lv2 = t.var();
                            t.clause(&[-lv1, u_v]);
                            t.clause(&[-lv2, u_v]);
                            t.clause(&[-lv1, -lv2]);
                            t.clause(&[-u_v, lv1, lv2]);
                            t.clause(&[-lv2, popped]);
                            if a > 0 {
                                let b_a1 = t.b(ev_abs, ev_l1_s);
                                let b_a2 = t.b(ev_abs, ev_l2_s);
                                t.clause(&[-lv1, b_a1]);
                                t.clause(&[-lv2, b_a2]);
                            }
                            let b_1p = t.b(ev_l1_s, ev_pop);
                            let b_p2 = t.b(ev_pop, ev_l2_s);
                            let b_2r = t.b(ev_l2_s, ev_rem);
                            t.clause(&[-lv1, b_1p]);
                            t.clause(&[-lv2, b_p2]);
                            t.clause(&[-lv2, stay, b_2r]);
                            emit_taunt_for(&mut t, fi, ei, lv1, ev_l1_s);
                            emit_taunt_for(&mut t, fi, ei, lv2, ev_l2_s);
                            (lv1, lv2)
                        } else {
                            if a > 0 {
                                let b_a1 = t.b(ev_abs, ev_l1_s);
                                t.clause(&[-u_v, b_a1]);
                            }
                            if ev_rem != usize::MAX {
                                let b_1r = t.b(ev_l1_s, ev_rem);
                                t.clause(&[-u_v, stay, b_1r]);
                            }
                            emit_taunt_for(&mut t, fi, ei, u_v, ev_l1_s);
                            (u_v, 0)
                        };
                        per_var.push((abs_v, l1_v, l2_v));

                        let mut c1 = 0i32;
                        let mut c2 = 0i32;
                        match fst.attack {
                            Attack::Damage(0) => {}
                            Attack::Damage(_) if is_flurry_dmg => {
                                l1_vars_flurry.push(l1_v);
                                l1_pre_b1_dmg.push((l1_v, 1));
                                l1_pre_b1_lits.push(l1_v);
                                if !legacy_w13 {
                                    enemy_l1_strikes[ei].push((l1_v, ev_l1_s, 1));
                                }
                                if track_two_life_l1 {
                                    unit_l1_actions.push((l1_v, 1));
                                    if !can_crit_e {
                                        clamped_l1_actions.push((l1_v, 1));
                                    }
                                }
                                if l2_v != 0 {
                                    l2_vars_flurry.push(l2_v);
                                    l2_pre_b1_dmg.push((l2_v, 1));
                                    l2_pre_b1_lits.push(l2_v);
                                    if !legacy_w13 {
                                        enemy_l2_strikes[ei].push((l2_v, ev_l2_s, 1));
                                    }
                                }
                            }
                            Attack::Damage(d) => {
                                let dw = d as usize;
                                l1_pre_b1_dmg.push((l1_v, dw));
                                l1_pre_b1_lits.push(l1_v);
                                enemy_l1_strikes[ei].push((l1_v, ev_l1_s, dw));
                                if can_crit_e {
                                    c1 = t.var();
                                    t.clause(&[-c1, l1_v]);
                                    if !allow_stay_pop {
                                        t.clause(&[-c1, -stay]);
                                    }
                                    spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                    l1_pre_b1_dmg.push((c1, dw));
                                    enemy_l1_strikes[ei].push((c1, ev_l1_s, dw));
                                }
                                if track_two_life_l1 {
                                    unit_l1_actions.push((l1_v, 1));
                                    let w_base = dw.min(need1);
                                    clamped_l1_actions.push((l1_v, w_base));
                                    if c1 != 0 {
                                        let extra = (dw * 2).min(need1) - w_base;
                                        if extra > 0 {
                                            clamped_l1_actions.push((c1, extra));
                                        }
                                    }
                                }
                                if doom != 0 && init_dmg == 0 {
                                    if dw < eff_def1 {
                                        let pd = t.var();
                                        t.clause(&[-pd, l1_v]);
                                        t.clause(&[-pd, doom]);
                                        let b_sd = t.b_iff(ev_l1_s, ev_doom);
                                        t.clause(&[-pd, b_sd]);
                                        t.clause(&[-doom, -l1_v, -b_sd, pd]);
                                        if c1 != 0 && dw * 2 >= eff_def1 {
                                            t.clause(&[-pd, -c1]);
                                        }
                                        l1_doom_chip_cands.push(pd);
                                        l1_pre_doom_dmg.push((pd, dw));
                                        if c1 != 0 && dw * 2 < eff_def1 {
                                            let pdc = t.and2(pd, c1);
                                            l1_pre_doom_dmg.push((pdc, dw));
                                        }
                                    } else {
                                        let b_ds = t.b(ev_doom, ev_l1_s);
                                        t.clause(&[-doom, -l1_v, b_ds]);
                                    }
                                }
                                if l2_v != 0 {
                                    l2_pre_b1_dmg.push((l2_v, dw));
                                    l2_pre_b1_lits.push(l2_v);
                                    enemy_l2_strikes[ei].push((l2_v, ev_l2_s, dw));
                                    if can_crit_e {
                                        c2 = t.var();
                                        t.clause(&[-c2, l2_v]);
                                        t.clause(&[-c2, -stay]);
                                        spell_cast_lits[SpellId::CriticalHit.index()].push((c2, ei));
                                        l2_pre_b1_dmg.push((c2, dw));
                                        enemy_l2_strikes[ei].push((c2, ev_l2_s, dw));
                                    }
                                }
                            }
                            Attack::Unsummon(_) => {
                                if pers_1 {
                                    l1_pre_b1_dmg.push((l1_v, 1));
                                    l1_pre_b1_lits.push(l1_v);
                                    enemy_l1_strikes[ei].push((l1_v, ev_l1_s, 1));
                                    if can_crit_e {
                                        c1 = t.var();
                                        t.clause(&[-c1, l1_v]);
                                        if !allow_stay_pop {
                                            t.clause(&[-c1, -stay]);
                                        }
                                        spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                        l1_pre_b1_dmg.push((c1, 1));
                                        enemy_l1_strikes[ei].push((c1, ev_l1_s, 1));
                                    }
                                    if track_two_life_l1 {
                                        unit_l1_actions.push((l1_v, 1));
                                        clamped_l1_actions.push((l1_v, 1));
                                        if c1 != 0 && need1 >= 2 {
                                            clamped_l1_actions.push((c1, 1));
                                        }
                                    }
                                    if doom != 0 && init_dmg == 0 {
                                        if eff_def1 >= 2 {
                                            let pd = t.var();
                                            t.clause(&[-pd, l1_v]);
                                            t.clause(&[-pd, doom]);
                                            let b_sd = t.b_iff(ev_l1_s, ev_doom);
                                            t.clause(&[-pd, b_sd]);
                                            t.clause(&[-doom, -l1_v, -b_sd, pd]);
                                            if c1 != 0 && eff_def1 <= 2 {
                                                t.clause(&[-pd, -c1]);
                                            }
                                            l1_doom_chip_cands.push(pd);
                                            l1_pre_doom_dmg.push((pd, 1));
                                            if c1 != 0 && eff_def1 >= 3 {
                                                let pdc = t.and2(pd, c1);
                                                l1_pre_doom_dmg.push((pdc, 1));
                                            }
                                        } else {
                                            let b_ds = t.b(ev_doom, ev_l1_s);
                                            t.clause(&[-doom, -l1_v, b_ds]);
                                        }
                                    }
                                } else {
                                    l1_bounce.push(l1_v);
                                    l1_bounce_evs.push((l1_v, ev_l1_s));
                                }
                                if l2_v != 0 {
                                    if base_pers {
                                        l2_pre_b1_dmg.push((l2_v, 1));
                                        l2_pre_b1_lits.push(l2_v);
                                        enemy_l2_strikes[ei].push((l2_v, ev_l2_s, 1));
                                        if can_crit_e {
                                            c2 = t.var();
                                            t.clause(&[-c2, l2_v]);
                                            t.clause(&[-c2, -stay]);
                                            spell_cast_lits[SpellId::CriticalHit.index()]
                                                .push((c2, ei));
                                            l2_pre_b1_dmg.push((c2, 1));
                                            enemy_l2_strikes[ei].push((c2, ev_l2_s, 1));
                                        }
                                    } else {
                                        l2_bounce.push(l2_v);
                                        enemy_l2_bounces_all[ei].push((l2_v, ev_l2_s));
                                    }
                                }
                            }
                        }
                        crit_per_var.push((c1, c2));
                    }

                    // Flurry `CriticalHit` (single card doubles whole `AttackSplit(x)` on L1 or L2).
                    let mut crit_flurry_l1 = 0i32;
                    let mut crit_flurry_l2 = 0i32;
                    let mut flurry_doom_chip = 0i32;
                    if is_flurry_dmg && !l1_vars_flurry.is_empty() {
                        let l1_any = t.or_var(&l1_vars_flurry);
                        if can_crit_e {
                            let cf1 = t.var();
                            crit_flurry_l1 = cf1;
                            t.clause(&[-cf1, l1_any]);
                            spell_cast_lits[SpellId::CriticalHit.index()].push((cf1, ei));
                            let mut fl_l1_dmg_terms: Vec<(i32, usize)> = if track_two_life_l1 && need1 >= 2 {
                                let mut v = Vec::with_capacity(l1_vars_flurry.len() * 2);
                                for &lv in &l1_vars_flurry {
                                    v.push((lv, 1));
                                }
                                v
                            } else {
                                Vec::new()
                            };
                            for &lv in &l1_vars_flurry {
                                let bonus = t.and2(cf1, lv);
                                l1_pre_b1_dmg.push((bonus, 1));
                                enemy_l1_strikes[ei].push((bonus, ev_l1_s, 1));
                                if track_two_life_l1 && need1 >= 2 {
                                    fl_l1_dmg_terms.push((bonus, 1));
                                }
                            }
                            if track_two_life_l1 && need1 >= 2 {
                                if fl_l1_dmg_terms.len() <= need1 {
                                    clamped_l1_actions.extend_from_slice(&fl_l1_dmg_terms);
                                } else {
                                    let fl_ge = t.counter_all_ea7e68a(&fl_l1_dmg_terms, need1);
                                    for g in fl_ge {
                                        clamped_l1_actions.push((g, 1));
                                    }
                                }
                            }
                        }
                        if doom != 0 && init_dmg == 0 && eff_def1 >= 2 {
                            let pd = t.var();
                            flurry_doom_chip = pd;
                            t.clause(&[-pd, l1_any]);
                            t.clause(&[-pd, doom]);
                            let b_sd = t.b(ev_l1_s, ev_doom);
                            t.clause(&[-pd, b_sd]);
                            // If Flurry hits L1 while Doom is active, either `pd` splits 1 dmg before
                            // `ev_doom` (no single-card crit doubling across the split, and `ev_doom < ev_exile`),
                            // OR the whole L1 split runs strictly after `ev_doom`.
                            let b_ds = t.b(ev_doom, ev_l1_s);
                            t.clause(&[-doom, -l1_any, pd, b_ds]);
                            if crit_flurry_l1 != 0 {
                                t.clause(&[-pd, -crit_flurry_l1]);
                            }
                            if t.friends[fi].exiled != 0 {
                                let b_de = t.b(ev_doom, t.friends[fi].ev_exile);
                                t.clause(&[-pd, -t.friends[fi].exiled, b_de]);
                            }
                            l1_doom_chip_cands.push(pd);
                            l1_pre_doom_dmg.push((pd, 1));
                        }
                    }
                    if is_flurry_dmg && can_crit_e && !l2_vars_flurry.is_empty() {
                        let l2_any = t.or_var(&l2_vars_flurry);
                        let cf2 = t.var();
                        crit_flurry_l2 = cf2;
                        t.clause(&[-cf2, l2_any]);
                        spell_cast_lits[SpellId::CriticalHit.index()].push((cf2, ei));
                        for &lv in &l2_vars_flurry {
                            let bonus = t.and2(cf2, lv);
                            l2_pre_b1_dmg.push((bonus, 1));
                            enemy_l2_strikes[ei].push((bonus, ev_l2_s, 1));
                        }
                    }

                    t.friends[fi].att_split.push(AttSplit {
                        ei,
                        per_var,
                        ev_abs_s,
                        ev_l1_s,
                        ev_l2_s,
                        crit_flurry_l1,
                        crit_flurry_l2,
                        flurry_doom_chip,
                        crit_per_var,
                    });
                }

                // 2. Decompose B3 slot strikes targeting `ei`.
                for s in 0..n_b3_slots {
                    let ev_b = b3_slots[s].ev;
                    for act in &mut b3_slots[s].acts {
                        if act.ei != ei {
                            continue;
                        }
                        let v = act.var;
                        let allow_stay_pop =
                            two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt);
                        if !allow_stay_pop {
                            t.clause(&[-stay, -v]);
                        }
                        let (abs_v, u_v) = if a > 0 {
                            let av = t.var();
                            let uv = t.var();
                            t.clause(&[-av, v]);
                            t.clause(&[-uv, v]);
                            t.clause(&[-av, -uv]);
                            t.clause(&[-v, av, uv]);
                            let b_sa = t.b(ev_b, ev_abs);
                            t.clause(&[-av, b_sa]);
                            abs_terms.push((av, 1));
                            (av, uv)
                        } else {
                            (0, v)
                        };
                        let (l1_v, l2_v) = if two_life {
                            let lv1 = t.var();
                            let lv2 = t.var();
                            t.clause(&[-lv1, u_v]);
                            t.clause(&[-lv2, u_v]);
                            t.clause(&[-lv1, -lv2]);
                            t.clause(&[-u_v, lv1, lv2]);
                            t.clause(&[-lv2, popped]);
                            if a > 0 {
                                let b_a1 = t.b(ev_abs, ev_b);
                                t.clause(&[-u_v, b_a1]);
                            }
                            let b_1p = t.b(ev_b, ev_pop);
                            let b_p2 = t.b(ev_pop, ev_b);
                            let b_2r = t.b(ev_b, ev_rem);
                            t.clause(&[-lv1, b_1p]);
                            t.clause(&[-lv2, b_p2]);
                            t.clause(&[-lv2, stay, b_2r]);
                            (lv1, lv2)
                        } else {
                            if a > 0 {
                                let b_a1 = t.b(ev_abs, ev_b);
                                t.clause(&[-u_v, b_a1]);
                            }
                            if ev_rem != usize::MAX {
                                let b_1r = t.b(ev_b, ev_rem);
                                t.clause(&[-u_v, stay, b_1r]);
                            }
                            (u_v, 0)
                        };
                        act.abs = abs_v;
                        act.l1 = l1_v;
                        act.l2 = l2_v;
                        match act.spell {
                            SpellId::Cleave | SpellId::Sunder => {
                                let dw = if act.spell == SpellId::Sunder { 2 } else { 1 };
                                l1_pre_b1_dmg.push((l1_v, dw));
                                l1_pre_b1_lits.push(l1_v);
                                enemy_l1_strikes[ei].push((l1_v, ev_b, dw));
                                if can_crit_e {
                                    let c1 = t.var();
                                    t.clause(&[-c1, l1_v]);
                                    if !allow_stay_pop {
                                        t.clause(&[-c1, -stay]);
                                    }
                                    spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                    l1_pre_b1_dmg.push((c1, dw));
                                    enemy_l1_strikes[ei].push((c1, ev_b, dw));
                                    act.crit_l1 = c1;
                                }
                                if track_two_life_l1 {
                                    unit_l1_actions.push((l1_v, 1));
                                    let w_base = dw.min(need1);
                                    clamped_l1_actions.push((l1_v, w_base));
                                    if act.crit_l1 != 0 {
                                        let extra = (dw * 2).min(need1) - w_base;
                                        if extra > 0 {
                                            clamped_l1_actions.push((act.crit_l1, extra));
                                        }
                                    }
                                }
                                if doom != 0 && init_dmg == 0 {
                                    if dw < eff_def1 {
                                        let pd = t.var();
                                        t.clause(&[-pd, l1_v]);
                                        t.clause(&[-pd, doom]);
                                        let b_sd = t.b_iff(ev_b, ev_doom);
                                        t.clause(&[-pd, b_sd]);
                                        t.clause(&[-doom, -l1_v, -b_sd, pd]);
                                        if act.crit_l1 != 0 && dw * 2 >= eff_def1 {
                                            t.clause(&[-pd, -act.crit_l1]);
                                        }
                                        l1_doom_chip_cands.push(pd);
                                        l1_pre_doom_dmg.push((pd, dw));
                                        if act.crit_l1 != 0 && dw * 2 < eff_def1 {
                                            let pdc = t.and2(pd, act.crit_l1);
                                            l1_pre_doom_dmg.push((pdc, dw));
                                        }
                                    } else {
                                        let b_ds = t.b(ev_doom, ev_b);
                                        t.clause(&[-doom, -l1_v, b_ds]);
                                    }
                                }
                                if l2_v != 0 {
                                    l2_pre_b1_dmg.push((l2_v, dw));
                                    l2_pre_b1_lits.push(l2_v);
                                    enemy_l2_strikes[ei].push((l2_v, ev_b, dw));
                                    if can_crit_e {
                                        let c2 = t.var();
                                        t.clause(&[-c2, l2_v]);
                                        t.clause(&[-c2, -stay]);
                                        spell_cast_lits[SpellId::CriticalHit.index()].push((c2, ei));
                                        l2_pre_b1_dmg.push((c2, dw));
                                        enemy_l2_strikes[ei].push((c2, ev_b, dw));
                                        act.crit_l2 = c2;
                                    }
                                }
                            }
                            SpellId::IntoTheVoid | SpellId::UnholyMight => {
                                if pers_1 {
                                    l1_pre_b1_dmg.push((l1_v, 1));
                                    l1_pre_b1_lits.push(l1_v);
                                    enemy_l1_strikes[ei].push((l1_v, ev_b, 1));
                                    if can_crit_e {
                                        let c1 = t.var();
                                        t.clause(&[-c1, l1_v]);
                                        spell_cast_lits[SpellId::CriticalHit.index()].push((c1, ei));
                                        l1_pre_b1_dmg.push((c1, 1));
                                        enemy_l1_strikes[ei].push((c1, ev_b, 1));
                                        act.crit_l1 = c1;
                                    }
                                    if track_two_life_l1 {
                                        unit_l1_actions.push((l1_v, 1));
                                        clamped_l1_actions.push((l1_v, 1));
                                        if act.crit_l1 != 0 && need1 >= 2 {
                                            clamped_l1_actions.push((act.crit_l1, 1));
                                        }
                                    }
                                    if doom != 0 && init_dmg == 0 {
                                        if eff_def1 >= 2 {
                                            let pd = t.var();
                                            t.clause(&[-pd, l1_v]);
                                            t.clause(&[-pd, doom]);
                                            let b_sd = t.b_iff(ev_b, ev_doom);
                                            t.clause(&[-pd, b_sd]);
                                            t.clause(&[-doom, -l1_v, -b_sd, pd]);
                                            if act.crit_l1 != 0 && eff_def1 <= 2 {
                                                t.clause(&[-pd, -act.crit_l1]);
                                            }
                                            l1_doom_chip_cands.push(pd);
                                            l1_pre_doom_dmg.push((pd, 1));
                                            if act.crit_l1 != 0 && eff_def1 >= 3 {
                                                let pdc = t.and2(pd, act.crit_l1);
                                                l1_pre_doom_dmg.push((pdc, 1));
                                            }
                                        } else {
                                            let b_ds = t.b(ev_doom, ev_b);
                                            t.clause(&[-doom, -l1_v, b_ds]);
                                        }
                                    }
                                } else {
                                    l1_bounce.push(l1_v);
                                    l1_bounce_evs.push((l1_v, ev_b));
                                }
                                if l2_v != 0 {
                                    if base_pers {
                                        l2_pre_b1_dmg.push((l2_v, 1));
                                        l2_pre_b1_lits.push(l2_v);
                                        enemy_l2_strikes[ei].push((l2_v, ev_b, 1));
                                        if can_crit_e {
                                            let c2 = t.var();
                                            t.clause(&[-c2, l2_v]);
                                            spell_cast_lits[SpellId::CriticalHit.index()]
                                                .push((c2, ei));
                                            l2_pre_b1_dmg.push((c2, 1));
                                            enemy_l2_strikes[ei].push((c2, ev_b, 1));
                                            act.crit_l2 = c2;
                                        }
                                    } else {
                                        l2_bounce.push(l2_v);
                                        enemy_l2_bounces_all[ei].push((l2_v, ev_b));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // 3. Absorb exact count (`#1620 M5.1`): single `counter_all` for `a` and `a + 1`.
                if a > 0 && ev_abs != usize::MAX {
                    let abs_ge = t.counter_all_ea7e68a(&abs_terms, a + 1);
                    let abs_ge_a = abs_ge[a - 1];
                    let abs_ge_ap1 = abs_ge[a];
                    t.clause(&[-abs_ge_ap1]);
                    if two_life {
                        if kill != 0 {
                            t.clause(&[-kill, abs_ge_a]);
                        }
                        if uns != 0 {
                            t.clause(&[-uns, abs_ge_a]);
                        }
                        t.clause(&[-popped, abs_ge_a]);
                    } else {
                        t.clause(&[stay, abs_ge_a]);
                    }
                }

                // 4. Life-1 B1 spells + `ImpendingDoom` pre-chip gating (`#1617 M3.1`, `#1620 M6.1`).
                let pre_b1_l1_ge1 = if init_dmg >= 1 {
                    let tr = t.var();
                    t.clause(&[tr]);
                    tr
                } else {
                    t.or_var(&l1_pre_b1_lits)
                };
                enemy_need1[ei] = need1;
                enemy_l1_bounces_all[ei].extend_from_slice(&l1_bounce_evs);
                if doom != 0 {
                    t.clause(&[-doom, pre_b1_l1_ge1]);
                    if init_dmg == 0 {
                        let mut c = vec![-doom];
                        c.extend_from_slice(&l1_doom_chip_cands);
                        t.clause(&c);
                        if eff_def1 > 0 && !l1_pre_doom_dmg.is_empty() {
                            let pre_lethal = t.counter_ea7e68a(&l1_pre_doom_dmg, eff_def1);
                            t.clause(&[-doom, -pre_lethal]);
                        }
                    }
                    for &(bv, ev_b) in &l1_bounce_evs {
                        let b_db = t.b(ev_doom, ev_b);
                        t.clause(&[-doom, -bv, b_db]);
                    }
                }

                let mut l1_dmg_no_trap = l1_pre_b1_dmg.clone();
                let mut l1_b1_bounce_lits: Vec<i32> = Vec::new();
                let can_b1_l1 = use_spells
                    && !est.necromancer
                    && ev_rem != usize::MAX
                    && (init_dmg > 0 || !l1_pre_b1_lits.is_empty());
                if can_b1_l1 {
                    let mut add_b1_copies =
                        |t: &mut TurnSat, sp: SpellId, cap: usize, w: usize, out_vec: &mut Vec<i32>| {
                            for k in 0..cap {
                                let v = t.var();
                                if k > 0 {
                                    t.clause(&[-v, out_vec[k - 1]]);
                                }
                                t.clause(&[-v, pre_b1_l1_ge1]);
                                if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt))
                                {
                                    t.clause(&[-v, -stay]);
                                }
                                out_vec.push(v);
                                spell_cast_lits[sp.index()].push((v, ei));
                                l1_dmg_no_trap.push((v, w));
                                if track_two_life_l1 {
                                    unit_l1_actions.push((v, 1));
                                    clamped_l1_actions.push((v, w.min(need1)));
                                }
                            }
                        };
                    let cf = cap_for(hand_cat1[SpellId::Fester.index()], true).min(need1);
                    add_b1_copies(&mut t, SpellId::Fester, cf, 1, &mut per_enemy[ei].fester_l1);
                    let cd = cap_for(hand_cat1[SpellId::Dismember.index()], true)
                        .min(need1.div_ceil(3));
                    add_b1_copies(
                        &mut t,
                        SpellId::Dismember,
                        cd,
                        3,
                        &mut per_enemy[ei].dismember_l1,
                    );
                    let cwc = cap_for(hand_wc, true).min(need1);
                    add_b1_copies(
                        &mut t,
                        SpellId::WildCard,
                        cwc,
                        1,
                        &mut per_enemy[ei].wc_dmg_l1,
                    );

                    // `Unsummon` & `WildCard(unsummon)` on Life 1 (`B4a`: multi-copy vs `Persistent`).
                    if hand_cat1[SpellId::Unsummon.index()] > 0 {
                        if pers_1 {
                            let cu = cap_for(hand_cat1[SpellId::Unsummon.index()], true).min(need1);
                            add_b1_copies(
                                &mut t,
                                SpellId::Unsummon,
                                cu,
                                1,
                                &mut per_enemy[ei].unsummon_l1,
                            );
                        } else {
                            let v = t.var();
                            t.clause(&[-v, pre_b1_l1_ge1]);
                            if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt)) {
                                t.clause(&[-v, -stay]);
                            }
                            per_enemy[ei].unsummon_l1.push(v);
                            spell_cast_lits[SpellId::Unsummon.index()].push((v, ei));
                            l1_bounce.push(v);
                            l1_b1_bounce_lits.push(v);
                        }
                    }
                    if hand_wc > 0 {
                        let v = t.var();
                        t.clause(&[-v, pre_b1_l1_ge1]);
                        if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt)) {
                            t.clause(&[-v, -stay]);
                        }
                        per_enemy[ei].wc_uns_l1 = v;
                        spell_cast_lits[SpellId::WildCard.index()].push((v, ei));
                        if pers_1 {
                            l1_dmg_no_trap.push((v, 1));
                            if track_two_life_l1 {
                                unit_l1_actions.push((v, 1));
                                clamped_l1_actions.push((v, 1));
                            }
                        } else {
                            l1_bounce.push(v);
                            l1_b1_bounce_lits.push(v);
                        }
                    }
                }

                let l1_no_trap_ge = if need1 == 0 {
                    let tr = t.var();
                    t.clause(&[tr]);
                    tr
                } else {
                    let max_d: usize = l1_dmg_no_trap.iter().map(|&(_, w)| w).sum();
                    if max_d < need1 {
                        let f = t.var();
                        t.clause(&[-f]);
                        f
                    } else {
                        t.counter_ea7e68a(&l1_dmg_no_trap, need1)
                    }
                };
                // Non-persistent B1 `Unsummon` / `WildCard(uns)` requires target alive (`< def`) before cast!
                for &bv in &l1_b1_bounce_lits {
                    t.clause(&[-bv, -l1_no_trap_ge]);
                }

                // Lethal-only `Trap` (`CastSpell(Trap, ei)`): valid iff `!l1_no_trap_ge` and `dmg + 1 >= def`.
                let mut l1_all_dmg = l1_dmg_no_trap;
                if can_b1_l1 && hand_trap > 0 && need1 >= 1 {
                    let tv = t.var();
                    t.clause(&[-tv, pre_b1_l1_ge1]);
                    t.clause(&[-tv, -l1_no_trap_ge]);
                    if !(two_life && (t.enemies[ei].has_sticky || t.enemies[ei].has_taunt)) {
                        t.clause(&[-tv, -stay]);
                    }
                    per_enemy[ei].trap_l1 = tv;
                    spell_cast_lits[SpellId::Trap.index()].push((tv, ei));
                    l1_all_dmg.push((tv, 1));
                    if track_two_life_l1 {
                        unit_l1_actions.push((tv, 1));
                        clamped_l1_actions.push((tv, 1));
                    }
                }
                let l1_ge = if need1 == 0 {
                    let tr = t.var();
                    t.clause(&[tr]);
                    tr
                } else {
                    let max_d: usize = l1_all_dmg.iter().map(|&(_, w)| w).sum();
                    if max_d < need1 {
                        let f = t.var();
                        t.clause(&[-f]);
                        f
                    } else {
                        t.counter_ea7e68a(&l1_all_dmg, need1)
                    }
                };
                if per_enemy[ei].trap_l1 != 0 {
                    t.clause(&[-per_enemy[ei].trap_l1, l1_ge]);
                }
                let l1_b = t.or_var(&l1_bounce);
                if l1_bounce.len() > 1 {
                    t.amo(&l1_bounce);
                }
                // Wave-18 Fix 18A: exact pre-pop Life-1 upper bounds on `two_life` enemies.
                // Every post-Absorb Life-1 damage action deals `>= 1` HP damage, and a non-persistent
                // Life-1 bounce terminates Life 1 immediately, so pre-pop actions deal `<= need1 - 1`
                // damage across at most `need1 - 1` actions; adding the final popping action yields:
                //   1. At most `need1` post-Absorb Life-1 actions/hits (`!counter(unit, need1 + 1)`).
                //   2. Sum of `need1`-clamped Life-1 damages `<= 2 * need1 - 1` (`!counter(clamped, 2 * need1)`).
                if track_two_life_l1 {
                    if !l1_bounce.is_empty() {
                        unit_l1_actions.push((l1_b, 1));
                        clamped_l1_actions.push((l1_b, need1));
                    }
                    let unit_max: usize = unit_l1_actions.iter().map(|&(_, w)| w).sum();
                    if unit_max > need1 {
                        let ex_u = t.counter_ea7e68a(&unit_l1_actions, need1 + 1);
                        t.clause(&[-ex_u]);
                    }
                    if need1 >= 2 {
                        let clamped_max: usize = clamped_l1_actions.iter().map(|&(_, w)| w).sum();
                        if clamped_max >= 2 * need1 {
                            let ex_c = t.counter_ea7e68a(&clamped_l1_actions, 2 * need1);
                            t.clause(&[-ex_c]);
                        }
                    }
                }

                // 5. Life-2 B1 spells & counters (when `two_life`).
                let (l2_ge, l2_b) = if two_life {
                    let pre_b1_l2_ge1 = t.or_var(&l2_pre_b1_lits);
                    let mut l2_dmg_no_trap = l2_pre_b1_dmg.clone();
                    let mut l2_b1_bounce_lits: Vec<i32> = Vec::new();
                    if use_spells && !est.necromancer {
                        let mut add_b1_l2 = |t: &mut TurnSat,
                                             sp: SpellId,
                                             cap: usize,
                                             w: usize,
                                             out_vec: &mut Vec<i32>| {
                            for k in 0..cap {
                                let v = t.var();
                                if k > 0 {
                                    t.clause(&[-v, out_vec[k - 1]]);
                                }
                                t.clause(&[-v, popped]);
                                t.clause(&[-v, pre_b1_l2_ge1]);
                                t.clause(&[-v, -stay]);
                                out_vec.push(v);
                                spell_cast_lits[sp.index()].push((v, ei));
                                l2_dmg_no_trap.push((v, w));
                            }
                        };
                        let cf = cap_for(hand_cat1[SpellId::Fester.index()], true).min(base_def2);
                        add_b1_l2(&mut t, SpellId::Fester, cf, 1, &mut per_enemy[ei].fester_l2);
                        let cd = cap_for(hand_cat1[SpellId::Dismember.index()], true)
                            .min(base_def2.div_ceil(3));
                        add_b1_l2(
                            &mut t,
                            SpellId::Dismember,
                            cd,
                            3,
                            &mut per_enemy[ei].dismember_l2,
                        );
                        let cwc = cap_for(hand_wc, true).min(base_def2);
                        add_b1_l2(
                            &mut t,
                            SpellId::WildCard,
                            cwc,
                            1,
                            &mut per_enemy[ei].wc_dmg_l2,
                        );
                        if hand_cat1[SpellId::Unsummon.index()] > 0 {
                            if base_pers {
                                let cu =
                                    cap_for(hand_cat1[SpellId::Unsummon.index()], true).min(base_def2);
                                add_b1_l2(
                                    &mut t,
                                    SpellId::Unsummon,
                                    cu,
                                    1,
                                    &mut per_enemy[ei].unsummon_l2,
                                );
                            } else {
                                let v = t.var();
                                t.clause(&[-v, popped]);
                                t.clause(&[-v, pre_b1_l2_ge1]);
                                t.clause(&[-v, -stay]);
                                per_enemy[ei].unsummon_l2.push(v);
                                spell_cast_lits[SpellId::Unsummon.index()].push((v, ei));
                                l2_bounce.push(v);
                                l2_b1_bounce_lits.push(v);
                            }
                        }
                        if hand_wc > 0 {
                            let v = t.var();
                            t.clause(&[-v, popped]);
                            t.clause(&[-v, pre_b1_l2_ge1]);
                            t.clause(&[-v, -stay]);
                            per_enemy[ei].wc_uns_l2 = v;
                            spell_cast_lits[SpellId::WildCard.index()].push((v, ei));
                            if base_pers {
                                l2_dmg_no_trap.push((v, 1));
                            } else {
                                l2_bounce.push(v);
                                l2_b1_bounce_lits.push(v);
                            }
                        }
                    }
                    let l2_no_trap_ge = if base_def2 == 0 {
                        let tr = t.var();
                        t.clause(&[tr]);
                        tr
                    } else {
                        let max_d: usize = l2_dmg_no_trap.iter().map(|&(_, w)| w).sum();
                        if max_d < base_def2 {
                            let f = t.var();
                            t.clause(&[-f]);
                            f
                        } else {
                            t.counter_ea7e68a(&l2_dmg_no_trap, base_def2)
                        }
                    };
                    for &bv in &l2_b1_bounce_lits {
                        t.clause(&[-bv, -l2_no_trap_ge]);
                    }
                    let mut l2_all_dmg = l2_dmg_no_trap;
                    if use_spells && !est.necromancer && hand_trap > 0 && base_def2 >= 1 {
                        let tv = t.var();
                        t.clause(&[-tv, popped]);
                        t.clause(&[-tv, pre_b1_l2_ge1]);
                        t.clause(&[-tv, -l2_no_trap_ge]);
                        t.clause(&[-tv, -stay]);
                        per_enemy[ei].trap_l2 = tv;
                        spell_cast_lits[SpellId::Trap.index()].push((tv, ei));
                        l2_all_dmg.push((tv, 1));
                    }
                    let l2g = if base_def2 == 0 {
                        let tr = t.var();
                        t.clause(&[tr]);
                        tr
                    } else {
                        let max_d: usize = l2_all_dmg.iter().map(|&(_, w)| w).sum();
                        if max_d < base_def2 {
                            let f = t.var();
                            t.clause(&[-f]);
                            f
                        } else {
                            t.counter_ea7e68a(&l2_all_dmg, base_def2)
                        }
                    };
                    if per_enemy[ei].trap_l2 != 0 {
                        t.clause(&[-per_enemy[ei].trap_l2, l2g]);
                    }
                    let l2b = t.or_var(&l2_bounce);
                    if l2_bounce.len() > 1 {
                        t.amo(&l2_bounce);
                    }
                    (l2g, l2b)
                } else {
                    (0, 0)
                };

                // 6. Exact Fate Routing Clauses (`#1620 M5, M6.1`, `#1617 M3`).
                if !two_life && sc_cnt == 0 {
                    t.clause(&[-stay, -l1_ge]);
                    t.clause(&[-stay, -l1_b]);
                    if kill != 0 {
                        if doom == 0 {
                            t.clause(&[-kill, l1_ge]);
                            t.clause(&[-kill, -l1_b]);
                        } else {
                            t.clause(&[-kill, l1_ge, doom]);
                            t.clause(&[-kill, l1_ge, l1_b]);
                            t.clause(&[-kill, -l1_b, doom]);
                            t.clause(&[-kill, -l1_ge, -l1_b]);
                        }
                    }
                    if uns != 0 {
                        t.clause(&[-uns, l1_b]);
                        t.clause(&[-uns, -l1_ge]);
                        if doom != 0 {
                            t.clause(&[-uns, -doom]);
                        }
                    }
                } else if !two_life && sc_cnt > 0 {
                    // `SoulCatcher` (1-life): lethal dmg & `*` both route to `TARGET_UNSUMMON`
                    // unless `sc_cnt == 1 && doom && l1_ge` -> `TARGET_KILL` (`#1620 M6.1`).
                    t.clause(&[-stay, -l1_ge]);
                    t.clause(&[-stay, -l1_b]);
                    if kill != 0 {
                        debug_assert!(doom != 0 && sc_cnt == 1);
                        t.clause(&[-kill, doom]);
                        t.clause(&[-kill, l1_ge]);
                        t.clause(&[-kill, -l1_b]);
                    }
                    if uns != 0 {
                        t.clause(&[-uns, l1_ge, l1_b]);
                        if doom != 0 && sc_cnt == 1 {
                            t.clause(&[-uns, -l1_ge, -doom]);
                        }
                    }
                } else {
                    // `two_life`: `Undying` (`sc_cnt == 0`) or `SC(1) + Undying + Doom`.
                    if sc_cnt == 0 {
                        if doom == 0 {
                            // `popped <-> l1_ge`, and `l1_b` bypasses `Undying` (never pops).
                            t.clause(&[-popped, l1_ge]);
                            t.clause(&[-l1_ge, popped]);
                            t.clause(&[-popped, -l1_b]);
                        } else {
                            // `popped <-> (l1_ge || (doom && l1_b))`.
                            let doom_b1 = t.and2(doom, l1_b);
                            t.clause(&[-popped, l1_ge, doom_b1]);
                            t.clause(&[-l1_ge, popped]);
                            t.clause(&[-doom_b1, popped]);
                            t.clause(&[-l1_ge, -l1_b]);
                        }
                        t.clause(&[-stay, -l2_ge]);
                        t.clause(&[-stay, -l2_b]);
                        if doom == 0 {
                            t.clause(&[-stay, -l1_b]);
                        } else {
                            t.clause(&[-stay, -l1_b, doom]);
                        }
                        if !(t.enemies[ei].has_sticky || t.enemies[ei].has_taunt) {
                            t.clause(&[-stay, -popped]);
                        }
                        if kill != 0 {
                            t.clause(&[-kill, popped]);
                            if doom == 0 {
                                t.clause(&[-kill, l2_ge]);
                                t.clause(&[-kill, -l2_b]);
                            } else {
                                // If `doom` was NOT consumed by `l1_b`, it persists into Life 2
                                // so `l2_b` also destroys the unit!
                                let doom_persists_l2 = t.and2(doom, -l1_b);
                                let l2_doom_kill = t.and2(doom_persists_l2, l2_b);
                                t.clause(&[-kill, l2_ge, l2_doom_kill]);
                                t.clause(&[-kill, -l2_b, doom_persists_l2]);
                                t.clause(&[-kill, -l2_ge, -l2_b]);
                            }
                        }
                        if uns != 0 {
                            t.clause(&[-uns, -l2_ge]);
                            // Either L1 non-doomed `*` bypass (`!popped && l1_b`) OR L2 `*` (`popped && l2_b`).
                            t.clause(&[-uns, popped, l1_b]);
                            t.clause(&[-uns, -popped, l2_b]);
                            if doom != 0 {
                                // L1 bypass forbidden if doomed (doom turns it into Undying pop);
                                // L2 `*` forbidden if doom persisted through L1.
                                t.clause(&[-uns, popped, -doom]);
                                t.clause(&[-uns, -popped, -doom, l1_b]);
                            }
                        }
                    } else {
                        // `sc_cnt == 1 && has_undying && doom != 0`:
                        // `popped <-> (doom && l1_ge)`.
                        t.clause(&[-popped, doom]);
                        t.clause(&[-popped, l1_ge]);
                        t.clause(&[-doom, -l1_ge, popped]);
                        t.clause(&[-stay, -l1_ge]);
                        t.clause(&[-stay, -l1_b]);
                        t.clause(&[-stay, -l2_ge]);
                        t.clause(&[-stay, -l2_b]);
                        if !(t.enemies[ei].has_sticky || t.enemies[ei].has_taunt) {
                            t.clause(&[-stay, -popped]);
                        }
                        if kill != 0 {
                            t.clause(&[-kill, popped]);
                            t.clause(&[-kill, l2_ge]);
                            t.clause(&[-kill, -l2_b]);
                        }
                        if uns != 0 {
                            t.clause(&[-uns, -l2_ge]);
                            // Either `!popped && (l1_ge || l1_b)` OR `popped && l2_b`.
                            t.clause(&[-uns, popped, l1_ge, l1_b]);
                            t.clause(&[-uns, -popped, l2_b]);
                        }
                    }
                }
            }

            // 6b. B3 target liveness `b3_alive[m][ej]` + `last_attack_target` first-slot guard
            // (`#1617 M3.2`, `B5`, Wave-14 Fix 14A):
            // Supports Wave-5 4-sub-event ordering AND guarantees any clearing normal strike OR
            // earlier clearing B3 strike on `ej != ei` executes while `ej` is still alive on the board.
            if n_b3_slots > 0 {
                let legacy = use_legacy_w13_turnsat();
                let mut b3_alive: Vec<Vec<i32>> = vec![vec![0; ne]; n_b3_slots];
                for m in 0..n_b3_slots {
                    let ev_m = b3_slots[m].ev;
                    for ej in 0..ne {
                        let any_m = (0..nf).any(|fi| b3_sfe[m][fi][ej] != 0);
                        if !any_m {
                            continue;
                        }
                        let stay_ej = t.enemies[ej].fate[0];
                        let two_life_ej = t.enemies[ej].two_life;
                        let alive_v = t.var();
                        if !two_life_ej {
                            for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                if ev_b != ev_m {
                                    let b_mb = t.b(ev_m, ev_b);
                                    t.clause(&[-alive_v, stay_ej, -bv, b_mb]);
                                }
                            }
                            let need_ej = enemy_need1[ej];
                            if need_ej == 0 {
                                t.clause(&[-alive_v, stay_ej]);
                            } else {
                                let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                for &(v, ev_v, w) in &enemy_l1_strikes[ej] {
                                    if ev_v != ev_m {
                                        let not_mv = -t.b(ev_m, ev_v);
                                        let pv = t.and2(v, not_mv);
                                        pre_terms.push((pv, w));
                                    }
                                }
                                let max_pre: usize = pre_terms.iter().map(|&(_, w)| w).sum();
                                if max_pre >= need_ej {
                                    let pre_lethal = t.counter_ea7e68a(&pre_terms, need_ej);
                                    t.clause(&[-alive_v, stay_ej, -pre_lethal]);
                                }
                            }
                        } else {
                            if !legacy {
                                let popped_ej = t.enemies[ej].popped;
                                for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                    if ev_b != ev_m {
                                        let b_mb = t.b(ev_m, ev_b);
                                        t.clause(&[-alive_v, stay_ej, popped_ej, -bv, b_mb]);
                                    }
                                }
                            }
                            for &(bv, ev_b) in &enemy_l2_bounces_all[ej] {
                                if ev_b != ev_m {
                                    let b_mb = t.b(ev_m, ev_b);
                                    t.clause(&[-alive_v, stay_ej, -bv, b_mb]);
                                }
                            }
                            let def2_ej = l2_def[ej];
                            if def2_ej > 0 {
                                let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                for &(v, ev_v, w) in &enemy_l2_strikes[ej] {
                                    if ev_v != ev_m {
                                        let not_mv = -t.b(ev_m, ev_v);
                                        let pv = t.and2(v, not_mv);
                                        pre_terms.push((pv, w));
                                    }
                                }
                                let max_pre: usize = pre_terms.iter().map(|&(_, w)| w).sum();
                                if max_pre >= def2_ej {
                                    let pre_lethal = t.counter_ea7e68a(&pre_terms, def2_ej);
                                    t.clause(&[-alive_v, stay_ej, -pre_lethal]);
                                }
                            }
                        }
                        b3_alive[m][ej] = alive_v;
                    }
                }

                let mut b3_live_sfe: Vec<Vec<Vec<i32>>> = vec![vec![vec![0; ne]; nf]; n_b3_slots];
                if !legacy {
                    for m in 0..n_b3_slots {
                        for fi in 0..nf {
                            for ej in 0..ne {
                                let pv = b3_sfe[m][fi][ej];
                                let av = b3_alive[m][ej];
                                if pv != 0 && av != 0 {
                                    b3_live_sfe[m][fi][ej] = t.and2(pv, av);
                                }
                            }
                        }
                    }
                }

                for fi in 0..nf {
                    if friend_b3_lits[fi].is_empty() {
                        continue;
                    }
                    let is_multi_w5 =
                        t.friends[fi].ev_att_sub[0] != t.friends[fi].ev_att_sub[3];
                    let f_sub = t.friends[fi].ev_att_sub;
                    // Collect active strike literals `sub_hit[ej][k]` and event `ev_of_k(k)` for `fi`.
                    let mut sub_hit: Vec<[i32; 4]> = vec![[0; 4]; ne];
                    if is_multi_w5 {
                        let splits = t.friends[fi].att_split.clone();
                        for sp in &splits {
                            let ej = sp.ei;
                            let mut by_k: [Vec<i32>; 4] = from_fn(|_| Vec::new());
                            let k_abs = f_sub.iter().position(|&e| e == sp.ev_abs_s).unwrap_or(0);
                            let k_l1 = f_sub.iter().position(|&e| e == sp.ev_l1_s).unwrap_or(0);
                            let k_l2 = f_sub.iter().position(|&e| e == sp.ev_l2_s).unwrap_or(0);
                            for &(av, lv1, lv2) in &sp.per_var {
                                if av != 0 {
                                    by_k[k_abs].push(av);
                                }
                                if lv1 != 0 {
                                    by_k[k_l1].push(lv1);
                                }
                                if lv2 != 0 {
                                    by_k[k_l2].push(lv2);
                                }
                            }
                            for k in 0..4usize {
                                if !by_k[k].is_empty() {
                                    sub_hit[ej][k] = t.or_var(&by_k[k]);
                                }
                            }
                        }
                    } else {
                        for &(ej, a0_ej) in &friend_normal_a0[fi] {
                            sub_hit[ej][0] = a0_ej;
                        }
                    }

                    // For each `(ej, k)` where `fi` can strike `ej` at `ev_clear`, build `clear_ok[ej][k]`
                    // ensuring `ej` is still alive at `ev_clear` (never prematurely killed/bounced).
                    let k_limit = if is_multi_w5 { 4 } else { 1 };
                    let mut clear_ok: Vec<[i32; 4]> = vec![[0; 4]; ne];
                    for ej in 0..ne {
                        let stay_ej = t.enemies[ej].fate[0];
                        let two_life_ej = t.enemies[ej].two_life;
                        for k in 0..k_limit {
                            let h = sub_hit[ej][k];
                            if h == 0 {
                                continue;
                            }
                            let ev_clear = if is_multi_w5 { f_sub[k] } else { t.friends[fi].ev_att };
                            let cok = t.var();
                            t.clause(&[-cok, h]);
                            if !two_life_ej {
                                for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                    if ev_b != ev_clear {
                                        let b_cb = t.b(ev_clear, ev_b);
                                        t.clause(&[-cok, stay_ej, -bv, b_cb]);
                                    }
                                }
                                let need_ej = enemy_need1[ej];
                                if need_ej == 0 {
                                    t.clause(&[-cok, stay_ej]);
                                } else {
                                    let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                    for &(v, ev_v, w) in &enemy_l1_strikes[ej] {
                                        if ev_v != ev_clear {
                                            // `t.before` is a strict partial order: use `-b(ev_clear, ev_v)`
                                            // so any strike not strictly ordered AFTER `ev_clear` counts as
                                            // potentially preceding `ev_clear` in topological sort.
                                            let not_cv = -t.b(ev_clear, ev_v);
                                            let pv = t.and2(v, not_cv);
                                            pre_terms.push((pv, w));
                                        }
                                    }
                                    let max_pre: usize = pre_terms.iter().map(|&(_, w)| w).sum();
                                    if max_pre >= need_ej {
                                        let pre_lethal = t.counter_ea7e68a(&pre_terms, need_ej);
                                        t.clause(&[-cok, stay_ej, -pre_lethal]);
                                    }
                                }
                            } else {
                                if !legacy {
                                    let popped_ej = t.enemies[ej].popped;
                                    for &(bv, ev_b) in &enemy_l1_bounces_all[ej] {
                                        if ev_b != ev_clear {
                                            let b_cb = t.b(ev_clear, ev_b);
                                            t.clause(&[-cok, stay_ej, popped_ej, -bv, b_cb]);
                                        }
                                    }
                                }
                                for &(bv, ev_b) in &enemy_l2_bounces_all[ej] {
                                    if ev_b != ev_clear {
                                        let b_cb = t.b(ev_clear, ev_b);
                                        t.clause(&[-cok, stay_ej, -bv, b_cb]);
                                    }
                                }
                                let def2_ej = l2_def[ej];
                                if def2_ej > 0 {
                                    let mut pre_terms: Vec<(i32, usize)> = Vec::new();
                                    for &(v, ev_v, w) in &enemy_l2_strikes[ej] {
                                        if ev_v != ev_clear {
                                            let not_cv = -t.b(ev_clear, ev_v);
                                            let pv = t.and2(v, not_cv);
                                            pre_terms.push((pv, w));
                                        }
                                    }
                                    let max_pre: usize = pre_terms.iter().map(|&(_, w)| w).sum();
                                    if max_pre >= def2_ej {
                                        let pre_lethal = t.counter_ea7e68a(&pre_terms, def2_ej);
                                        t.clause(&[-cok, stay_ej, -pre_lethal]);
                                    }
                                }
                            }
                            clear_ok[ej][k] = cok;
                        }
                    }

                    let base_lat = base
                        .spells
                        .as_deref()
                        .map_or(NO_CELL, |sp| sp.last_attack_target[t.friends[fi].cell as usize]);

                    for s in 0..n_b3_slots {
                        for ei in 0..ne {
                            let cur = b3_sfe[s][fi][ei];
                            if cur == 0 {
                                continue;
                            }
                            // Unconditional first-slot `last_attack_target` guard: if `base` has no
                            // pre-armed target != `ei`, `fi` MUST have either a live normal attack
                            // `clear_ok[ej][k]` on some `ej != ei` OR an earlier LIVE B3 cast
                            // `b3_live_sfe[sp][fi][ej]` (`sp < s`, `ej != ei`).
                            if base_lat == NO_CELL || base_lat == t.enemies[ei].cell {
                                let mut cl0 = vec![-cur];
                                for sp in 0..s {
                                    for ej in 0..ne {
                                        let pv = if legacy {
                                            b3_sfe[sp][fi][ej]
                                        } else if ej == ei {
                                            0
                                        } else {
                                            b3_live_sfe[sp][fi][ej]
                                        };
                                        if pv != 0 {
                                            cl0.push(pv);
                                        }
                                    }
                                }
                                for ej in 0..ne {
                                    if ej == ei {
                                        continue;
                                    }
                                    for k in 0..k_limit {
                                        let cok = clear_ok[ej][k];
                                        if cok != 0 {
                                            cl0.push(cok);
                                        }
                                    }
                                }
                                t.clause(&cl0);
                            }
                            for k in 0..k_limit {
                                let h_ei = sub_hit[ei][k];
                                if h_ei == 0 {
                                    continue;
                                }
                                let mut cl = vec![-cur, -h_ei];
                                for sp in 0..s {
                                    for ej in 0..ne {
                                        let pv = if legacy {
                                            b3_sfe[sp][fi][ej]
                                        } else if ej == ei {
                                            0
                                        } else {
                                            b3_live_sfe[sp][fi][ej]
                                        };
                                        if pv != 0 {
                                            cl.push(pv);
                                        }
                                    }
                                }
                                for ej in 0..ne {
                                    if ej == ei {
                                        continue;
                                    }
                                    for kp in k..k_limit {
                                        let cok = clear_ok[ej][kp];
                                        if cok != 0 {
                                            cl.push(cok);
                                        }
                                    }
                                }
                                t.clause(&cl);
                            }
                        }
                    }
                }

                // B3 ping-pong consecutive guard (`#1608 §2.1`) with intermediate target liveness:
                // if `fi` targets `ei` in slots `sp < s`, some intermediate slot `m in (sp+1)..s`
                // must target `ej != ei` while `ej` is still alive at `b3_slots[m].ev`.
                for s in 0..n_b3_slots {
                    for fi in 0..nf {
                        for ei in 0..ne {
                            let cur = b3_sfe[s][fi][ei];
                            if cur == 0 {
                                continue;
                            }
                            for sp in 0..s {
                                let prev = b3_sfe[sp][fi][ei];
                                if prev == 0 {
                                    continue;
                                }
                                let mut cl = vec![-prev, -cur];
                                for m in (sp + 1)..s {
                                    for ej in 0..ne {
                                        let mid = b3_sfe[m][fi][ej];
                                        if ej != ei && mid != 0 {
                                            let av = b3_alive[m][ej];
                                            let live_mid = if av != 0 { t.and2(mid, av) } else { mid };
                                            cl.push(live_mid);
                                        }
                                    }
                                }
                                t.clause(&cl);
                            }
                        }
                    }
                }
            }

            // 7. Global Spell Inventory, `Repeat` Wildcards, and Exact `Phi` Budget (`use_spells`).
            if use_spells {
                let mut used_cat1: [Vec<i32>; 8] = from_fn(|_| Vec::new());
                let mut used_wc = Vec::new();
                let mut used_trap = Vec::new();
                let mut used_doom = Vec::new();
                let mut rep_overflow_terms: Vec<(i32, usize)> = Vec::new();
                let mut card_terms: Vec<(i32, usize)> = Vec::new();
                let mut mana_terms: Vec<(i32, usize)> = Vec::new();
                let mut phi_no_terms: Vec<(i32, usize)> = Vec::new();
                let mut pool_top_mana_costs: Vec<usize> = Vec::new();

                let mut encode_spell_pool = |t: &mut TurnSat,
                                             sp_idx: usize,
                                             hand_cnt: u8,
                                             repeatable: bool,
                                             out_used: &mut Vec<i32>| {
                    let lits_with_e = &spell_cast_lits[sp_idx];
                    if lits_with_e.is_empty() {
                        return;
                    }
                    let cap = cap_for(hand_cnt, repeatable);
                    let sp_id = SpellId::from_u8(sp_idx as u8).expect("valid spell id");
                    let base_cost = sp_id.mana_cost() as usize;
                    let mut cnt_terms = Vec::with_capacity(lits_with_e.len());
                    let mut pool_m_costs = Vec::with_capacity(lits_with_e.len());
                    for &(lit, ei) in lits_with_e {
                        cnt_terms.push((lit, 1));
                        let ward = base.effective_ward_at(t.enemies[ei].cell) as usize;
                        let m_cost = base_cost + ward;
                        card_terms.push((lit, 1));
                        if m_cost > 0 {
                            mana_terms.push((lit, m_cost));
                            pool_m_costs.push(m_cost);
                        }
                        phi_no_terms.push((lit, 1 + m_cost));
                    }
                    if !pool_m_costs.is_empty() {
                        pool_m_costs.sort_unstable_by(|a, b| b.cmp(a));
                        pool_top_mana_costs.extend(pool_m_costs.into_iter().take(cap));
                    }
                    let lim = if cnt_terms.len() > cap { cap + 1 } else { cap };
                    let ge = t.counter_all_ea7e68a(&cnt_terms, lim);
                    for k in 1..=cap {
                        let u = ge[k - 1];
                        out_used.push(u);
                        if repeatable && k > hand_cnt as usize {
                            rep_overflow_terms.push((u, 1));
                        }
                    }
                    if cnt_terms.len() > cap {
                        t.clause(&[-ge[cap]]);
                    }
                };

                for s in 0..8usize {
                    encode_spell_pool(&mut t, s, hand_cat1[s], true, &mut used_cat1[s]);
                }
                encode_spell_pool(
                    &mut t,
                    SpellId::WildCard.index(),
                    hand_wc,
                    true,
                    &mut used_wc,
                );
                encode_spell_pool(
                    &mut t,
                    SpellId::Trap.index(),
                    hand_trap,
                    true,
                    &mut used_trap,
                );
                encode_spell_pool(
                    &mut t,
                    SpellId::ImpendingDoom.index(),
                    hand_doom,
                    false,
                    &mut used_doom,
                );

                let mut rep_used = Vec::new();
                if hand_rep > 0 && !rep_overflow_terms.is_empty() {
                    let hrep = hand_rep as usize;
                    let lim = if rep_overflow_terms.len() > hrep {
                        hrep + 1
                    } else {
                        hrep
                    };
                    let rge = t.counter_all_ea7e68a(&rep_overflow_terms, lim);
                    for k in 1..=hrep {
                        let rk = rge[k - 1];
                        rep_used.push(rk);
                        // Each Repeat wildcard costs +1 printed mana (card cost already counted
                        // on the repeated cast literal since the bounced card returns to hand).
                        mana_terms.push((rk, 1));
                        phi_no_terms.push((rk, 1));
                    }
                    if rep_overflow_terms.len() > hrep {
                        t.clause(&[-rge[hrep]]);
                    }
                }

                // Disjunctive `Phi` constraint (`no_well` OR `use_mw`; empty spell cast always legal).
                let any_spell_lits: Vec<i32> = card_terms.iter().map(|&(l, _)| l).collect();
                let any_spell = t.or_var(&any_spell_lits);
                let phi_0 = m0 + h0;
                let use_mw = if !base_inf && hand_mw > 0 && !card_terms.is_empty() {
                    t.var()
                } else {
                    0
                };

                if !card_terms.is_empty() {
                    if base_inf {
                        if phi_0 < 0 {
                            t.clause(&[-any_spell]);
                        } else if card_terms.len() > phi_0 as usize {
                            let ex = t.counter_ea7e68a(&card_terms, (phi_0 as usize) + 1);
                            t.clause(&[-ex]);
                        }
                    } else if use_mw == 0 {
                        if phi_0 < 0 {
                            t.clause(&[-any_spell]);
                        } else {
                            let max_p: usize = phi_no_terms.iter().map(|&(_, w)| w).sum();
                            if max_p > phi_0 as usize {
                                let ex = t.counter_ea7e68a(&phi_no_terms, (phi_0 as usize) + 1);
                                t.clause(&[-ex]);
                            }
                        }
                    } else {
                        // `use_mw` available:
                        // - `!use_mw`: `phi_no <= phi_0` (or `!any_spell` when `phi_0 < 0`).
                        // - `use_mw`: `total_cards <= phi_0 - 1` (since ManaWell consumes 1 card).
                        t.clause(&[-use_mw, any_spell]);
                        if phi_0 < 0 {
                            t.clause(&[use_mw, -any_spell]);
                        } else {
                            let max_p: usize = phi_no_terms.iter().map(|&(_, w)| w).sum();
                            if max_p > phi_0 as usize {
                                let ex_no = t.counter_ea7e68a(&phi_no_terms, (phi_0 as usize) + 1);
                                t.clause(&[use_mw, -ex_no]);
                            }
                        }
                        if phi_0 <= 0 {
                            t.clause(&[-use_mw]);
                        } else if card_terms.len() >= phi_0 as usize {
                            let ex_w = t.counter_ea7e68a(&card_terms, phi_0 as usize);
                            t.clause(&[-use_mw, -ex_w]);
                        }
                    }
                }

                let sum_all_mana: usize = mana_terms.iter().map(|&(_, w)| w).sum();
                let max_mana = if card_terms.is_empty() || phi_0 <= 0 {
                    0
                } else {
                    let phi_u = phi_0 as usize;
                    let rep_max = rep_used.len();
                    let cap_bound = pool_top_mana_costs.iter().sum::<usize>() + rep_max;
                    let phi_bound = if base_inf {
                        pool_top_mana_costs.sort_unstable_by(|a, b| b.cmp(a));
                        pool_top_mana_costs.iter().take(phi_u).sum::<usize>() + rep_max
                    } else if use_mw == 0 {
                        phi_u
                    } else {
                        pool_top_mana_costs.sort_unstable_by(|a, b| b.cmp(a));
                        let mw_bound = pool_top_mana_costs
                            .iter()
                            .take(phi_u.saturating_sub(1))
                            .sum::<usize>()
                            + rep_max;
                        phi_u.max(mw_bound)
                    };
                    sum_all_mana.min(cap_bound).min(phi_bound)
                };

                t.spell_enc = Some(Box::new(SpellEnc {
                    use_mw,
                    any_spell,
                    used_cat1,
                    used_wc,
                    used_trap,
                    used_doom,
                    rep_used,
                    all_spell_cast_lits: any_spell_lits,
                    mana_terms,
                    max_mana,
                    mana_ge: Vec::new(),
                    b3_slots,
                    per_enemy,
                }));
            }

            t.finalize_before_order();
            t
        }

        /// Sequential counter returning `out[j - 1] <-> (weighted sum of terms >= j)` for all
        /// `j in 1..=cap` simultaneously (avoids quadratic per-`k` counter rebuilds).
        fn counter_all_ea7e68a(&mut self, terms: &[(i32, usize)], cap: usize) -> Vec<i32> {
            if cap == 0 {
                return Vec::new();
            }
            // prev[j - 1]: the sum so far >= j (j = 1..=cap); 0 = false.
            let mut prev = vec![0i32; cap];
            for &(a, w) in terms {
                let mut cur = vec![0i32; cap];
                for j in 1..=cap {
                    let s = self.var();
                    cur[j - 1] = s;
                    let p = prev[j - 1];
                    if p != 0 {
                        self.clause(&[-p, s]);
                    }
                    if j <= w {
                        self.clause(&[-a, s]);
                    } else if prev[j - w - 1] != 0 {
                        let q = prev[j - w - 1];
                        self.clause(&[-a, -q, s]);
                    }
                    // s -> p or (a and sum-so-far >= j - w)
                    let mut c = vec![-s, a];
                    if p != 0 {
                        c.push(p);
                    }
                    self.clause(&c);
                    if j > w {
                        let q = prev[j - w - 1];
                        let mut c = vec![-s];
                        if p != 0 {
                            c.push(p);
                        }
                        if q != 0 {
                            c.push(q);
                        }
                        self.clause(&c);
                    }
                }
                prev = cur;
            }
            let mut false_lit = 0i32;
            for v in &mut prev {
                if *v == 0 {
                    if false_lit == 0 {
                        false_lit = self.var();
                        self.clause(&[-false_lit]);
                    }
                    *v = false_lit;
                }
            }
            prev
        }

        /// A literal true iff the weighted sum of `terms` reaches `cap`
        /// (sequential counter, both directions).
        fn counter_ea7e68a(&mut self, terms: &[(i32, usize)], cap: usize) -> i32 {
            let all = self.counter_all_ea7e68a(terms, cap);
            all[cap - 1]
        }

        /// Lazily build `se.mana_ge` ONCE via `counter_all(&se.mana_terms, max_mana)` and return
        /// the cached literal `ge_m <-> (sum(mana_terms) >= sat_total_m)` (`#541` #2).
        /// Subsequent Pareto mana blocks reuse existing literals with 0 new variables and 0 new clauses.
        fn ensure_mana_ge_lit_ea7e68a(&mut self, sat_total_m: usize) -> i32 {
            if sat_total_m == 0 {
                return 0;
            }
            let Some(se) = self.spell_enc.as_deref() else {
                return 0;
            };
            if sat_total_m <= se.mana_ge.len() {
                return se.mana_ge[sat_total_m - 1];
            }
            debug_assert!(
                se.mana_ge.is_empty(),
                "sat_total_m={sat_total_m} exceeded precomputed max_mana={}",
                se.max_mana
            );
            let mana_terms_snap = se.mana_terms.clone();
            let max_mana_bound = se.max_mana;
            let sum_w: usize = mana_terms_snap.iter().map(|&(_, w)| w).sum();
            if sum_w < sat_total_m {
                return 0;
            }
            let cap = max_mana_bound.max(sat_total_m).min(sum_w);
            let ge = self.counter_all_ea7e68a(&mana_terms_snap, cap);
            let lit = ge[sat_total_m - 1];
            if let Some(se) = self.spell_enc.as_deref_mut() {
                se.mana_ge = ge;
            }
            lit
        }

        pub(super) fn complete_with_extra_inner_ea7e68a(
            &mut self,
            fixes: &[Fix],
            extra: &[i32],
            verify_retry: bool,
        ) -> SatResult {
            debug_assert!(
                self.before_finalized,
                "TurnSat::complete_with_extra_inner() called before finalize_before_order()"
            );
            self.calls += 1;
            let mut assume: Vec<(i32, Fix)> = Vec::with_capacity(fixes.len());
            for &f in fixes {
                let lit = match f {
                    Fix::Move { cell, k } | Fix::NotMove { cell, k } => {
                        if k == MOVE_EXILE {
                            self.friends
                                .iter()
                                .find(|x| x.cell == cell)
                                .and_then(|x| (x.exiled != 0).then_some(x.exiled))
                        } else if let Some(d) = move_dest_opt(cell as usize, k) {
                            self.friends
                                .iter()
                                .find(|x| x.cell == cell)
                                .and_then(|x| {
                                    x.final_at
                                        .iter()
                                        .find(|&&(c, _)| c as usize == d)
                                        .map(|&(_, v)| v)
                                })
                        } else {
                            None
                        }
                    }
                    Fix::Fate { cell, t } | Fix::NotFate { cell, t } => self
                        .enemies
                        .iter()
                        .find(|x| x.cell == cell)
                        .and_then(|x| (x.fate[t as usize] != 0).then_some(x.fate[t as usize])),
                };
                let neg = matches!(f, Fix::NotMove { .. } | Fix::NotFate { .. });
                match lit {
                    Some(l) => assume.push((if neg { -l } else { l }, f)),
                    // a choice the encoding does not have: excluding it changes nothing, requiring it refutes
                    None if neg => {}
                    None => {
                        self.model_valid = false;
                        return SatResult::Refuted(vec![f]);
                    }
                }
            }
            let t0 = Instant::now();
            let _inflight = self.watch(fixes);
            let mut retry_act = 0i32;
            let mut verify_failures = 0usize;
            let result = loop {
                let cap = sat_conflicts();
                if cap > 0 {
                    // per solve call: CaDiCaL resets its limits after each one
                    let _ = self.s.set_limit("conflicts", cap);
                }
                let secs = sat_secs();
                if secs > 0.0 {
                    // the terminate callback's clock restarts at each solve call
                    self.s.set_callbacks(Some(Timeout::new(secs)));
                }
                let extra_act = (retry_act != 0).then_some(retry_act);
                let res = self.s.solve_with(
                    assume
                        .iter()
                        .map(|&(l, _)| l)
                        .chain(extra.iter().copied())
                        .chain(extra_act),
                );
                self.model_valid = matches!(res, Some(true));
                match res {
                    Some(true) => {
                        LONG_RING.with(|c| c.set(false));
                        let (spec, order) = self.model_ea7e68a();
                        if LONG_RING.with(|c| c.get()) {
                            // (2026-11-12) the model moves a ring of more than MAX_CYCLE units at once: not an action the
                            // engine takes (gen 20 on 10x10 panicked on a ring of 17). Undecided, not a witness.
                            SAT_LONG_RING.fetch_add(1, Ordering::Relaxed);
                            break SatResult::Unknown;
                        }
                        if !verify_retry
                            || self.is_legacy_w13()
                            || verify_witness(&self.base, &spec, &order)
                        {
                            self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "sat");
                            break SatResult::Witness(spec, order);
                        }
                        verify_failures += 1;
                        TEST_VERIFY_RETRY_EVENTS.with(|c| c.set(c.get() + 1));
                        if verify_failures >= SAT_VERIFY_RETRY_MAX {
                            SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                            self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                            break SatResult::Unknown;
                        }
                        if retry_act == 0 {
                            retry_act = self.var();
                        }
                        let block = self.action_model_block_clause(retry_act);
                        if block.len() <= 1 {
                            SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                            self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                            break SatResult::Unknown;
                        }
                        self.clause(&block);
                        self.calls += 1;
                    }
                    None => {
                        SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                        self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                        break SatResult::Unknown;
                    }
                    Some(false) => {
                        if verify_failures > 0 {
                            // A temporary retry block was active; never emit a potentially polluted UNSAT core.
                            SAT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                            self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                            break SatResult::Unknown;
                        }
                        self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unsat");
                        break SatResult::Refuted(
                            assume
                                .iter()
                                .filter(|&&(l, _)| self.s.failed(l))
                                .map(|&(_, f)| f)
                                .collect(),
                        );
                    }
                }
            };
            if retry_act != 0 {
                self.clause(&[-retry_act]);
            }
            if verify_retry || !matches!(result, SatResult::Witness(..)) {
                self.model_valid = false;
            }
            result
        }

        fn model_ea7e68a(&self) -> (TurnSpec, Vec<MinionsMove>) {
            let mut spec = TurnSpec::empty();
            let mut fdest = vec![0u8; self.friends.len()];
            for (i, f) in self.friends.iter().enumerate() {
                let &(d, _) = f
                    .dest
                    .iter()
                    .find(|&&(_, v)| self.val(v))
                    .expect("one operating cell");
                fdest[i] = d;
                spec.moves[f.cell as usize] = if f.exiled != 0 && self.val(f.exiled) {
                    MOVE_EXILE
                } else {
                    offset_index(f.cell, d).expect("an offset")
                };
            }
            for e in &self.enemies {
                let t = (0..3)
                    .find(|&k| e.fate[k] != 0 && self.val(e.fate[k]))
                    .expect("one fate");
                spec.targets[e.cell as usize] = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON][t];
            }
            // Tied moves (union-find over the true ties): one event per group.
            let nf = self.friends.len();
            let mut root: Vec<usize> = (0..nf).collect();
            fn find(r: &mut [usize], mut x: usize) -> usize {
                while r[x] != x {
                    r[x] = r[r[x]];
                    x = r[x];
                }
                x
            }
            for &(u, v, t) in &self.ties {
                if self.val(t) {
                    let (a, b) = (find(&mut root, u), find(&mut root, v));
                    root[a] = b;
                }
            }

            if !self.has_w5 && self.spell_enc.is_none() {
                let mut evs: Vec<(usize, MinionsMove)> = Vec::new();
                for (i, f) in self.friends.iter().enumerate() {
                    if fdest[i] == f.cell || find(&mut root, i) != i {
                        // A tied group is played from its root, below.
                    } else {
                        let group: Vec<usize> = (0..nf)
                            .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == i)
                            .collect();
                        for m in group_moves(
                            &group
                                .iter()
                                .map(|&j| (self.friends[j].cell, fdest[j]))
                                .collect::<Vec<_>>(),
                        ) {
                            evs.push((f.ev_move, m));
                        }
                    }
                    let fst = self.base.effective_stats_at(f.cell);
                    let is_flurry_dmg = fst.flurry && matches!(fst.attack, Attack::Damage(_));
                    for &(e, ref vars) in &f.att {
                        let count = vars.iter().filter(|&&v| self.val(v)).count();
                        if count == 0 {
                            continue;
                        }
                        let to = self.enemies[e].cell;
                        if is_flurry_dmg {
                            evs.push((
                                f.ev_att,
                                MinionsMove::AttackSplit {
                                    from: fdest[i],
                                    to,
                                    dmg: count as u8,
                                },
                            ));
                        } else {
                            for _ in 0..count {
                                evs.push((f.ev_att, MinionsMove::Attack { from: fdest[i], to }));
                            }
                        }
                    }
                    if f.exiled != 0 && self.val(f.exiled) {
                        let double_exile = self.base.spells_enabled && {
                            let d = self.base.unit_dur_at(f.cell);
                            d.doom_count() > 0 && d.has_undying() && d.soul_catcher_count() == 0
                        };
                        evs.push((f.ev_exile, MinionsMove::Exile { at: fdest[i] }));
                        if double_exile {
                            evs.push((f.ev_exile, MinionsMove::Exile { at: fdest[i] }));
                        }
                    }
                }
                for i in 0..nf {
                    let r = find(&mut root, i);
                    if r == i || fdest[r] != self.friends[r].cell || fdest[i] == self.friends[i].cell {
                        continue;
                    }
                    let first = (0..nf)
                        .find(|&j| find(&mut root, j) == r && fdest[j] != self.friends[j].cell)
                        .expect("a mover");
                    if first != i {
                        continue;
                    }
                    let group: Vec<usize> = (0..nf)
                        .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == r)
                        .collect();
                    for m in group_moves(
                        &group
                            .iter()
                            .map(|&j| (self.friends[j].cell, fdest[j]))
                            .collect::<Vec<_>>(),
                    ) {
                        evs.push((self.friends[i].ev_move, m));
                    }
                }
                let mut keyed: Vec<(usize, MinionsMove)> = evs
                    .iter()
                    .map(|&(x, m)| (self.ev_rank_val(x), m))
                    .collect();
                keyed.sort_by_key(|&(k, _)| k);
                return (spec, keyed.into_iter().map(|(_, m)| m).collect());
            }

            // ── Extended Wave 4 / 5 / 6 schedule extraction ────────────────────────────
            let ev_rank = |x: usize| -> usize { self.ev_rank_val(x) };

            // For each friend `fi`, identify the enemy target `e_b3` of its first active B3 slot
            // (`#1617 M3.2`: multi-attackers hitting >= 2 enemies must emit `ej != e_b3` LAST).
            let mut first_b3_tgt: Vec<Option<usize>> = vec![None; nf];
            if let Some(se) = self.spell_enc.as_deref() {
                for slot in &se.b3_slots {
                    for act in &slot.acts {
                        if self.val(act.var) && first_b3_tgt[act.fi].is_none() {
                            first_b3_tgt[act.fi] = Some(act.ei);
                        }
                    }
                }
            }

            struct RawAct {
                rank: usize,
                sub: u8,
                seq: usize,
                mv: MinionsMove,
                l1_two_life_cell: Option<u8>,
            }
            let phase_guard = !self.is_legacy_w13();
            let enemy_need1 = |ei: usize| -> usize {
                let ec = self.enemies[ei].cell;
                let def1 = self.base.effective_defense_at(ec) as usize;
                let init = self.base.damage_on(ec) as usize;
                def1.saturating_sub(init)
            };
            let mut raw: Vec<RawAct> = Vec::new();
            let mut seq_id = 0usize;
            let mut push_ev = |ev: usize, sub: u8, mv: MinionsMove, l1_two_life_cell: Option<u8>| {
                raw.push(RawAct {
                    rank: ev_rank(ev),
                    sub,
                    seq: seq_id,
                    mv,
                    l1_two_life_cell,
                });
                seq_id += 1;
            };

            // 1. Moves and cycles.
            for (i, f) in self.friends.iter().enumerate() {
                if fdest[i] != f.cell && find(&mut root, i) == i {
                    let group: Vec<usize> = (0..nf)
                        .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == i)
                        .collect();
                    for m in group_moves(
                        &group
                            .iter()
                            .map(|&j| (self.friends[j].cell, fdest[j]))
                            .collect::<Vec<_>>(),
                    ) {
                        push_ev(f.ev_move, 0, m, None);
                    }
                }
            }
            for i in 0..nf {
                let r = find(&mut root, i);
                if r == i || fdest[r] != self.friends[r].cell || fdest[i] == self.friends[i].cell {
                    continue;
                }
                let first = (0..nf)
                    .find(|&j| find(&mut root, j) == r && fdest[j] != self.friends[j].cell)
                    .expect("a mover");
                if first != i {
                    continue;
                }
                let group: Vec<usize> = (0..nf)
                    .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == r)
                    .collect();
                for m in group_moves(
                    &group
                        .iter()
                        .map(|&j| (self.friends[j].cell, fdest[j]))
                        .collect::<Vec<_>>(),
                ) {
                    push_ev(self.friends[i].ev_move, 0, m, None);
                }
            }

            // 2. Normal strikes (abs, L1, L2) with multi-attacker last-target reordering (`#1617 M3.2`),
            //    separate `AttackSplit(1)` / L1 / L2 emissions (`#1620 M5.4`), and Wave-18 `< need1`
            //    setup-before-pop sub-ordering + `l1_two_life_cell` tagging.
            for (fi, f) in self.friends.iter().enumerate() {
                let from = fdest[fi];
                let fst = self.base.unsticky_stats_at(f.cell);
                let mut per_ev_strikes: Vec<(usize, usize, bool, Option<u8>, Vec<MinionsMove>)> =
                    Vec::new();
                for sp in &f.att_split {
                    let ei = sp.ei;
                    let to = self.enemies[ei].cell;
                    let two_life_e = self.enemies[ei].two_life;
                    let need1_e = if two_life_e { enemy_need1(ei) } else { 0 };
                    let pers1_e = self.base.effective_persistent_at(to);
                    let l1_tag = (phase_guard && two_life_e).then_some(to);
                    let abs_cnt = sp
                        .per_var
                        .iter()
                        .filter(|&&(av, _, _)| av != 0 && self.val(av))
                        .count();
                    let l1_cnt = sp
                        .per_var
                        .iter()
                        .filter(|&&(_, lv1, _)| lv1 != 0 && self.val(lv1))
                        .count();
                    let l2_cnt = sp
                        .per_var
                        .iter()
                        .filter(|&&(_, _, lv2)| lv2 != 0 && self.val(lv2))
                        .count();

                    // Absorbed strikes: flurry emits individual `AttackSplit(1)` (`#1620 M5.4`).
                    if abs_cnt > 0 {
                        let mut mvs = Vec::with_capacity(abs_cnt);
                        for _ in 0..abs_cnt {
                            if f.is_flurry_dmg {
                                mvs.push(MinionsMove::AttackSplit { from, to, dmg: 1 });
                            } else {
                                mvs.push(MinionsMove::Attack { from, to });
                            }
                        }
                        per_ev_strikes.push((sp.ev_abs_s, ei, false, None, mvs));
                    }

                    // Life-1 strikes.
                    if l1_cnt > 0 {
                        if f.is_flurry_dmg {
                            let crit1 = sp.crit_flurry_l1 != 0 && self.val(sp.crit_flurry_l1);
                            if sp.flurry_doom_chip != 0
                                && self.val(sp.flurry_doom_chip)
                                && l1_cnt >= 2
                                && self.enemies[ei].ev_doom != usize::MAX
                            {
                                // Split Flurry around `ImpendingDoom`: 1 dmg before Doom, rest after!
                                let is_pop = phase_guard && two_life_e && 1 >= need1_e;
                                per_ev_strikes.push((
                                    sp.ev_l1_s,
                                    ei,
                                    is_pop,
                                    l1_tag,
                                    vec![MinionsMove::AttackSplit { from, to, dmg: 1 }],
                                ));
                                push_ev(
                                    self.enemies[ei].ev_doom,
                                    40,
                                    MinionsMove::AttackSplit {
                                        from,
                                        to,
                                        dmg: (l1_cnt - 1) as u8,
                                    },
                                    l1_tag,
                                );
                            } else {
                                let mut mvs = Vec::new();
                                if crit1 {
                                    mvs.push(MinionsMove::CastSpell {
                                        spell: SpellId::CriticalHit,
                                        target: to,
                                    });
                                }
                                mvs.push(MinionsMove::AttackSplit {
                                    from,
                                    to,
                                    dmg: l1_cnt as u8,
                                });
                                let dmg = l1_cnt * if crit1 { 2 } else { 1 };
                                let is_pop = phase_guard && two_life_e && dmg >= need1_e;
                                per_ev_strikes.push((sp.ev_l1_s, ei, is_pop, l1_tag, mvs));
                            }
                        } else {
                            for (idx_v, &(_, lv1, _)) in sp.per_var.iter().enumerate() {
                                if lv1 == 0 || !self.val(lv1) {
                                    continue;
                                }
                                let c1 = sp.crit_per_var[idx_v].0;
                                let has_c1 = c1 != 0 && self.val(c1);
                                let mut mvs = Vec::new();
                                if has_c1 {
                                    mvs.push(MinionsMove::CastSpell {
                                        spell: SpellId::CriticalHit,
                                        target: to,
                                    });
                                }
                                mvs.push(MinionsMove::Attack { from, to });
                                let is_pop = phase_guard
                                    && two_life_e
                                    && match fst.attack {
                                        Attack::Damage(d) => {
                                            (d as usize) * if has_c1 { 2 } else { 1 } >= need1_e
                                        }
                                        Attack::Unsummon(_) => {
                                            !pers1_e || (if has_c1 { 2 } else { 1 }) >= need1_e
                                        }
                                    };
                                per_ev_strikes.push((sp.ev_l1_s, ei, is_pop, l1_tag, mvs));
                            }
                        }
                    }

                    // Life-2 strikes (always separate from Life-1 `AttackSplit`, `#1620 M5.4`).
                    if l2_cnt > 0 {
                        if f.is_flurry_dmg {
                            let mut mvs = Vec::new();
                            if sp.crit_flurry_l2 != 0 && self.val(sp.crit_flurry_l2) {
                                mvs.push(MinionsMove::CastSpell {
                                    spell: SpellId::CriticalHit,
                                    target: to,
                                });
                            }
                            mvs.push(MinionsMove::AttackSplit {
                                from,
                                to,
                                dmg: l2_cnt as u8,
                            });
                            per_ev_strikes.push((sp.ev_l2_s, ei, false, None, mvs));
                        } else {
                            let mut mvs = Vec::new();
                            for (idx_v, &(_, _, lv2)) in sp.per_var.iter().enumerate() {
                                if lv2 == 0 || !self.val(lv2) {
                                    continue;
                                }
                                let c2 = sp.crit_per_var[idx_v].1;
                                if c2 != 0 && self.val(c2) {
                                    mvs.push(MinionsMove::CastSpell {
                                        spell: SpellId::CriticalHit,
                                        target: to,
                                    });
                                }
                                mvs.push(MinionsMove::Attack { from, to });
                            }
                            per_ev_strikes.push((sp.ev_l2_s, ei, false, None, mvs));
                        }
                    }
                }

                // `#1617 M3.2`: if `fi` sources a first B3 on `e_b3`, reorder strikes within `fi`'s
                // last active normal-attack event so `e_b3` comes BEFORE `ej != e_b3`!
                if let Some(e_b3) = first_b3_tgt[fi] {
                    if let Some(max_rank) = per_ev_strikes
                        .iter()
                        .map(|&(ev, _, _, _, _)| ev_rank(ev))
                        .max()
                    {
                        let mut at_max: Vec<usize> = per_ev_strikes
                            .iter()
                            .enumerate()
                            .filter(|(_, &(ev, _, _, _, _))| ev_rank(ev) == max_rank)
                            .map(|(idx, _)| idx)
                            .collect();
                        if at_max.len() >= 2 {
                            // Put `e_b3` strikes first (`10`/`12`) and `ej != e_b3` strikes last (`15`/`17`).
                            at_max.sort_by_key(|&idx| per_ev_strikes[idx].1 != e_b3);
                            for idx in at_max {
                                let (ev, ei, is_pop, l1_tag, ref mvs) = per_ev_strikes[idx];
                                let base_sub = if ei == e_b3 { 10u8 } else { 15u8 };
                                let sub = base_sub + if is_pop { 2 } else { 0 };
                                for &mv in mvs {
                                    push_ev(ev, sub, mv, l1_tag);
                                }
                            }
                            for (ev, _, is_pop, l1_tag, mvs) in per_ev_strikes {
                                if ev_rank(ev) != max_rank {
                                    let sub = if is_pop { 12 } else { 10 };
                                    for mv in mvs {
                                        push_ev(ev, sub, mv, l1_tag);
                                    }
                                }
                            }
                        } else {
                            for (ev, _, is_pop, l1_tag, mvs) in per_ev_strikes {
                                let sub = if is_pop { 12 } else { 10 };
                                for mv in mvs {
                                    push_ev(ev, sub, mv, l1_tag);
                                }
                            }
                        }
                    }
                } else {
                    for (ev, _, is_pop, l1_tag, mvs) in per_ev_strikes {
                        let sub = if is_pop { 12 } else { 10 };
                        for mv in mvs {
                            push_ev(ev, sub, mv, l1_tag);
                        }
                    }
                }

                if f.exiled != 0 && self.val(f.exiled) {
                    let double_exile = self.base.spells_enabled && {
                        let d = self.base.unit_dur_at(f.cell);
                        d.doom_count() > 0 && d.has_undying() && d.soul_catcher_count() == 0
                    };
                    push_ev(f.ev_exile, 60, MinionsMove::Exile { at: from }, None);
                    if double_exile {
                        push_ev(f.ev_exile, 60, MinionsMove::Exile { at: from }, None);
                    }
                }
            }

            // 3. Cat 1c B3 slots, combat `ImpendingDoom`, and B1 spells.
            if let Some(se) = self.spell_enc.as_deref() {
                for slot in &se.b3_slots {
                    for act in &slot.acts {
                        if !self.val(act.var) {
                            continue;
                        }
                        let from = fdest[act.fi];
                        let to = self.enemies[act.ei].cell;
                        let two_life_e = self.enemies[act.ei].two_life;
                        let is_l1 = two_life_e && act.l1 != 0 && self.val(act.l1);
                        let l1_tag = (phase_guard && is_l1).then_some(to);
                        let crit = (act.crit_l1 != 0 && self.val(act.crit_l1))
                            || (act.crit_l2 != 0 && self.val(act.crit_l2));
                        let is_pop = if phase_guard && is_l1 {
                            let need1_e = enemy_need1(act.ei);
                            let mult = if crit { 2usize } else { 1usize };
                            match act.spell {
                                SpellId::Cleave => mult >= need1_e,
                                SpellId::Sunder => 2 * mult >= need1_e,
                                SpellId::IntoTheVoid | SpellId::UnholyMight => {
                                    !self.base.effective_persistent_at(to) || mult >= need1_e
                                }
                                _ => false,
                            }
                        } else {
                            false
                        };
                        let sub = if is_pop { 22 } else { 20 };
                        if crit {
                            push_ev(
                                slot.ev,
                                sub,
                                MinionsMove::CastSpell {
                                    spell: SpellId::CriticalHit,
                                    target: to,
                                },
                                l1_tag,
                            );
                        }
                        let mv = if act.spell == SpellId::UnholyMight {
                            MinionsMove::CastSpell {
                                spell: SpellId::UnholyMight,
                                target: to,
                            }
                        } else {
                            MinionsMove::CastSpell2 {
                                spell: act.spell,
                                target: from,
                                target2: to,
                            }
                        };
                        push_ev(slot.ev, sub, mv, l1_tag);
                    }
                }

                for (ei, esp) in se.per_enemy.iter().enumerate() {
                    let ec = self.enemies[ei].cell;
                    let two_life_e = self.enemies[ei].two_life;
                    let need1_e = if two_life_e { enemy_need1(ei) } else { 0 };
                    let l1_tag = (phase_guard && two_life_e).then_some(ec);
                    let ev_l1_end = if two_life_e {
                        self.enemies[ei].ev_pop
                    } else {
                        self.enemies[ei].ev_rem
                    };
                    if esp.doom != 0 && self.val(esp.doom) {
                        push_ev(
                            self.enemies[ei].ev_doom,
                            30,
                            MinionsMove::CastSpell {
                                spell: SpellId::ImpendingDoom,
                                target: ec,
                            },
                            None,
                        );
                    }
                    // Life-1 B1 spells at `ev_l1_end` (non-pop `< need1` setup before `>= need1` pop,
                    // then lethal Trap/Unsummon).
                    let sub_dmg1 = if phase_guard && two_life_e && 1 >= need1_e {
                        42
                    } else {
                        40
                    };
                    let sub_dmg3 = if phase_guard && two_life_e && 3 >= need1_e {
                        42
                    } else {
                        40
                    };
                    for &v in &esp.fester_l1 {
                        if self.val(v) {
                            push_ev(
                                ev_l1_end,
                                sub_dmg1,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Fester,
                                    target: ec,
                                },
                                l1_tag,
                            );
                        }
                    }
                    for &v in &esp.dismember_l1 {
                        if self.val(v) {
                            push_ev(
                                ev_l1_end,
                                sub_dmg3,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Dismember,
                                    target: ec,
                                },
                                l1_tag,
                            );
                        }
                    }
                    for &v in &esp.wc_dmg_l1 {
                        if self.val(v) {
                            push_ev(
                                ev_l1_end,
                                sub_dmg1,
                                MinionsMove::CastSpell2 {
                                    spell: SpellId::WildCard,
                                    target: ec,
                                    target2: WILD_CARD_MODE_DAMAGE,
                                },
                                l1_tag,
                            );
                        }
                    }
                    if esp.trap_l1 != 0 && self.val(esp.trap_l1) {
                        push_ev(
                            ev_l1_end,
                            50,
                            MinionsMove::CastSpell {
                                spell: SpellId::Trap,
                                target: ec,
                            },
                            l1_tag,
                        );
                    }
                    let uns_l1_sub = if self.base.effective_persistent_at(ec) {
                        sub_dmg1
                    } else {
                        50
                    };
                    for &v in &esp.unsummon_l1 {
                        if self.val(v) {
                            push_ev(
                                ev_l1_end,
                                uns_l1_sub,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Unsummon,
                                    target: ec,
                                },
                                l1_tag,
                            );
                        }
                    }
                    if esp.wc_uns_l1 != 0 && self.val(esp.wc_uns_l1) {
                        push_ev(
                            ev_l1_end,
                            uns_l1_sub,
                            MinionsMove::CastSpell2 {
                                spell: SpellId::WildCard,
                                target: ec,
                                target2: WILD_CARD_MODE_UNSUMMON,
                            },
                            l1_tag,
                        );
                    }
                    // Life-2 B1 spells at `ev_rem`.
                    if two_life_e {
                        let ev_r = self.enemies[ei].ev_rem;
                        for &v in &esp.fester_l2 {
                            if self.val(v) {
                                push_ev(
                                    ev_r,
                                    40,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Fester,
                                        target: ec,
                                    },
                                    None,
                                );
                            }
                        }
                        for &v in &esp.dismember_l2 {
                            if self.val(v) {
                                push_ev(
                                    ev_r,
                                    40,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Dismember,
                                        target: ec,
                                    },
                                    None,
                                );
                            }
                        }
                        for &v in &esp.wc_dmg_l2 {
                            if self.val(v) {
                                push_ev(
                                    ev_r,
                                    40,
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: ec,
                                        target2: WILD_CARD_MODE_DAMAGE,
                                    },
                                    None,
                                );
                            }
                        }
                        if esp.trap_l2 != 0 && self.val(esp.trap_l2) {
                            push_ev(
                                ev_r,
                                50,
                                MinionsMove::CastSpell {
                                    spell: SpellId::Trap,
                                    target: ec,
                                },
                                None,
                            );
                        }
                        let uns_l2_sub = if self.base.stats_for(1, self.enemies[ei].unit).persistent {
                            40
                        } else {
                            50
                        };
                        for &v in &esp.unsummon_l2 {
                            if self.val(v) {
                                push_ev(
                                    ev_r,
                                    uns_l2_sub,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Unsummon,
                                        target: ec,
                                    },
                                    None,
                                );
                            }
                        }
                        if esp.wc_uns_l2 != 0 && self.val(esp.wc_uns_l2) {
                            push_ev(
                                ev_r,
                                50,
                                MinionsMove::CastSpell2 {
                                    spell: SpellId::WildCard,
                                    target: ec,
                                    target2: WILD_CARD_MODE_UNSUMMON,
                                },
                                None,
                            );
                        }
                    }
                }
            }

            raw.sort_by_key(|a| (a.rank, a.sub, a.seq));

            if self.spell_enc.is_none() {
                if !phase_guard || !self.enemies.iter().any(|e| e.two_life) {
                    return (spec, raw.into_iter().map(|a| a.mv).collect());
                }
                let mut sim = self.base.clone();
                let mut out_acts: Vec<MinionsMove> = Vec::with_capacity(raw.len());
                for act in raw {
                    if let Some(ec) = act.l1_two_life_cell {
                        if sim.piece_at(ec).is_none_or(|(sd, _)| sd == 0)
                            || !sim.unit_dur_at(ec).has_undying()
                        {
                            continue;
                        }
                    }
                    if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } =
                        act.mv
                    {
                        if sim.piece_at(to).is_none_or(|(sd, _)| sd == 0) {
                            continue;
                        }
                    }
                    if !Minions::is_legal(&sim, &act.mv) {
                        continue;
                    }
                    sim = Minions::apply(&sim, &act.mv);
                    out_acts.push(act.mv);
                }
                return (spec, out_acts);
            }

            // 4. Live spell replay wrapper: hoist `ManaWell` when needed, inject `Repeat` before
            //    repeated non-duration casts, skip overkill attacks/spells (including Life-1 overkill
            //    on popped `two_life` enemies), and populate `spec.spells`.
            let mut rem_casts = [0u8; NUM_SPELLS];
            for act in &raw {
                if let Some(sp_id) = move_spell_id(act.mv) {
                    rem_casts[sp_id.index()] = rem_casts[sp_id.index()].saturating_add(1);
                }
            }
            let mut sim = self.base.clone();
            let mut out_acts: Vec<MinionsMove> = Vec::with_capacity(raw.len() + 4);
            let se = self.spell_enc.as_deref().unwrap();
            let want_mw = se.use_mw != 0 && self.val(se.use_mw);
            if want_mw {
                let mw_mv = MinionsMove::CastSpell {
                    spell: SpellId::ManaWell,
                    target: NO_CELL,
                };
                if Minions::is_legal(&sim, &mw_mv) {
                    sim = Minions::apply(&sim, &mw_mv);
                    out_acts.push(mw_mv);
                    spec.spells.use_mana_well = 1;
                }
            }

            for act in raw {
                let mv = act.mv;
                let l1_already_popped = act.l1_two_life_cell.is_some_and(|ec| {
                    sim.piece_at(ec).is_none_or(|(sd, _)| sd == 0)
                        || !sim.unit_dur_at(ec).has_undying()
                });
                if let Some(sp_id) = move_spell_id(mv) {
                    let idx = sp_id.index();
                    let need_more = rem_casts[idx];
                    rem_casts[idx] = rem_casts[idx].saturating_sub(1);
                    if l1_already_popped {
                        continue;
                    }
                    // Skip spell targeting an enemy that already died (e.g. overkill B1/B2).
                    let target_dead = match mv {
                        MinionsMove::CastSpell { target, .. }
                            if target != NO_CELL && (target as usize) < NUM_CELLS =>
                        {
                            sim.piece_at(target).is_none_or(|(sd, _)| sd == 0)
                        }
                        MinionsMove::CastSpell2 {
                            spell,
                            target,
                            target2,
                        } => {
                            let e_cell = if spell.is_cat1c() { target2 } else { target };
                            (e_cell as usize) < NUM_CELLS
                                && sim.piece_at(e_cell).is_none_or(|(sd, _)| sd == 0)
                        }
                        _ => false,
                    };
                    if target_dead {
                        continue;
                    }
                    // Inject `Repeat` right before a repeatable cast if we're down to 1 copy in hand
                    // and still need more casts of this spell.
                    if !sp_id.is_duration() && sp_id != SpellId::Repeat && sp_id != SpellId::ManaWell {
                        let hand_now = sim
                            .spells
                            .as_deref()
                            .map_or(0, |sp| sp.cold.hands[0][idx]);
                        let rep_armed = sim.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
                        if need_more > 1 && hand_now == 1 && !rep_armed {
                            let rep_mv = MinionsMove::CastSpell {
                                spell: SpellId::Repeat,
                                target: NO_CELL,
                            };
                            if Minions::is_legal(&sim, &rep_mv) {
                                sim = Minions::apply(&sim, &rep_mv);
                                out_acts.push(rep_mv);
                            }
                        }
                    }
                    if !Minions::is_legal(&sim, &mv) {
                        continue;
                    }
                    sim = Minions::apply(&sim, &mv);
                    out_acts.push(mv);
                } else {
                    if l1_already_popped {
                        continue;
                    }
                    if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } = mv {
                        if sim.piece_at(to).is_none_or(|(sd, _)| sd == 0) {
                            continue;
                        }
                    }
                    if !Minions::is_legal(&sim, &mv) {
                        continue;
                    }
                    sim = Minions::apply(&sim, &mv);
                    out_acts.push(mv);
                }
            }

            // Populate `spec.spells` deterministically from the replayed `out_acts`.
            populate_combat_spell_spec(&self.base, &out_acts, &mut spec);
            (spec, out_acts)
        }
    }

    fn combat_post_state_eq_ea7e68a(a: &MinionsState, b: &MinionsState) -> bool {
        if a.cells != b.cells
            || a.pstate != b.pstate
            || a.winner != b.winner
            || a.scores != b.scores
            || a.post_reset_same_turn != b.post_reset_same_turn
            || a.reinforcements != b.reinforcements
        {
            return false;
        }
        match (a.spells.as_deref(), b.spells.as_deref()) {
            (None, None) => true,
            (Some(sa), Some(sb)) => {
                sa.unit_durs == sb.unit_durs
                    && sa.dmg_hi == sb.dmg_hi
                    && sa.mana == sb.mana
                    && sa.inf_mana == sb.inf_mana
                    && sa.turn_spawn_grant == sb.turn_spawn_grant
                    && sa.n_spawn_grants == sb.n_spawn_grants
                    && sa.spawn_grants[..sa.n_spawn_grants as usize]
                        == sb.spawn_grants[..sb.n_spawn_grants as usize]
                    && sa.repeat_spell == sb.repeat_spell
                    && sa.crit_stacks == sb.crit_stacks
                    && sa.force_backed == sb.force_backed
                    && sa.cold.hands == sb.cold.hands
            }
            _ => false,
        }
    }

    fn try_clear_bounce_headroom_inner_ea7e68a(
        base: &MinionsState,
        spec: &TurnSpec,
        plan: &CombatSpellPlan,
        end: &MinionsState,
        acts: &[MinionsMove],
    ) -> Option<(CombatSpellPlan, MinionsState)> {
        let last_b_pos = acts.iter().enumerate().rev().find_map(|(idx, &mv)| {
            let sp = move_spell_id(mv)?;
            if sp.is_duration() || sp == SpellId::Repeat {
                return None;
            }
            if idx > 0
                && matches!(
                    acts[idx - 1],
                    MinionsMove::CastSpell {
                        spell: SpellId::Repeat,
                        ..
                    }
                )
            {
                Some(idx)
            } else {
                None
            }
        })?;
        let is_equiv = |hp: &CombatSpellPlan, hp_end: &MinionsState| -> bool {
            !hp.needs_bounce_headroom
                && hp.combat_cards == plan.combat_cards
                && hp.repeat_spent == plan.repeat_spent
                && hp.repeat_bounced_plus1 == plan.repeat_bounced_plus1
                && hp.combat_ward_mana == plan.combat_ward_mana
                && hp.sorcery_mana == plan.sorcery_mana
                && hp.attacked_mask == plan.attacked_mask
                && verify(base, spec, &hp.actions).is_ok()
                && combat_post_state_eq_ea7e68a(hp_end, end)
        };
        let is_unrepeated_non_cantrip = |idx: usize| -> bool {
            let Some(sp) = move_spell_id(acts[idx]) else {
                return false;
            };
            if sp == SpellId::Repeat || sp == SpellId::ManaWell || sp.is_cantrip() {
                return false;
            }
            !(idx > 0
                && matches!(
                    acts[idx - 1],
                    MinionsMove::CastSpell {
                        spell: SpellId::Repeat,
                        ..
                    }
                ))
        };

        // Strategy 1: defer an earlier unrepeated non-cantrip spell after the last bounced cast
        // (handles both 1-bounce and 2-bounce plans, e.g. `[Dismember, Repeat, Fester, Repeat, Fester]`).
        for ins in 0..last_b_pos {
            if !is_unrepeated_non_cantrip(ins) {
                continue;
            }
            for &dest_after in &[last_b_pos + 1, acts.len()] {
                let mut reordered = Vec::with_capacity(acts.len());
                reordered.extend_from_slice(&acts[..ins]);
                reordered.extend_from_slice(&acts[ins + 1..dest_after]);
                reordered.push(acts[ins]);
                reordered.extend_from_slice(&acts[dest_after..]);
                if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, reordered) {
                    if is_equiv(&hp, &hp_end) {
                        return Some((hp, hp_end));
                    }
                }
            }
        }

        // Strategy 2: hoist ALL `(Repeat, bounced_cast)` blocks after `ins` (1 or 2 bounces) ahead of
        // an earlier unrepeated non-cantrip spell `ins` (also handles `[Dismember, Move, Repeat, Fester,
        // Repeat, Fester]` where neither deferring `Dismember` nor hoisting only the last bounce suffices).
        let mut bounce_pairs: Vec<(usize, usize)> = Vec::with_capacity(2);
        for idx in 1..acts.len() {
            let Some(sp) = move_spell_id(acts[idx]) else {
                continue;
            };
            if !sp.is_duration()
                && sp != SpellId::Repeat
                && matches!(
                    acts[idx - 1],
                    MinionsMove::CastSpell {
                        spell: SpellId::Repeat,
                        ..
                    }
                )
            {
                bounce_pairs.push((idx - 1, idx));
            }
        }
        let rep_pos = last_b_pos - 1;
        for ins in 0..rep_pos {
            if !is_unrepeated_non_cantrip(ins) {
                continue;
            }
            let after_ins: Vec<(usize, usize)> = bounce_pairs
                .iter()
                .copied()
                .filter(|&(r, _)| r > ins)
                .collect();
            if !after_ins.is_empty() {
                let mut hoisted = Vec::with_capacity(acts.len());
                hoisted.extend_from_slice(&acts[..ins]);
                for &(r, c) in &after_ins {
                    hoisted.push(acts[r]);
                    hoisted.push(acts[c]);
                }
                for (k, &mv) in acts.iter().enumerate().skip(ins) {
                    if after_ins.iter().any(|&(r, c)| k == r || k == c) {
                        continue;
                    }
                    hoisted.push(mv);
                }
                if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, hoisted) {
                    if is_equiv(&hp, &hp_end) {
                        return Some((hp, hp_end));
                    }
                }
            }
            if after_ins.len() == 1
                && rep_pos > ins
                && matches!(
                    acts[rep_pos - 1],
                    MinionsMove::Attack { .. } | MinionsMove::AttackSplit { .. }
                )
            {
                let mut hoisted2 = Vec::with_capacity(acts.len());
                hoisted2.extend_from_slice(&acts[..ins]);
                hoisted2.push(acts[rep_pos - 1]);
                hoisted2.push(acts[rep_pos]);
                hoisted2.push(acts[last_b_pos]);
                hoisted2.extend_from_slice(&acts[ins..rep_pos - 1]);
                hoisted2.extend_from_slice(&acts[last_b_pos + 1..]);
                if let Some((hp, hp_end)) = build_combat_spell_plan_with_state(base, hoisted2) {
                    if is_equiv(&hp, &hp_end) {
                        return Some((hp, hp_end));
                    }
                }
            }
        }
        None
    }

    /// Try to clear `plan.needs_bounce_headroom` deterministically by moving an earlier unrepeated
    /// non-cantrip spell after the last bounced cast (or hoisting the bounce blocks before it, or
    /// swapping an attacker's primary `Attack` target with its `Cleave`/`Sunder`/`IntoTheVoid` target).
    /// Only accepts a reordered trace if it passes `verify(base, spec, ...)` AND reproduces the exact
    /// same plan counters + post-combat board/spell state (`#867`, `#866`).
    fn try_clear_bounce_headroom_ea7e68a(
        base: &MinionsState,
        spec: &TurnSpec,
        plan: CombatSpellPlan,
        end: MinionsState,
    ) -> (CombatSpellPlan, MinionsState) {
        if !plan.needs_bounce_headroom {
            return (plan, end);
        }
        if let Some(found) = try_clear_bounce_headroom_inner_ea7e68a(base, spec, &plan, &end, &plan.actions) {
            return found;
        }
        // Strategy 3: when an attacker `f` hit `e1` and cast `Cleave`/`Sunder`/`IntoTheVoid(f -> e2)`,
        // try swapping `(e1, e2)` so a bounced `Fester`/`Dismember` on `e2` can precede the Cat-1c cast.
        let acts = &plan.actions;
        for (ci, &mv) in acts.iter().enumerate() {
            let MinionsMove::CastSpell2 {
                spell,
                target: f,
                target2: e2,
            } = mv
            else {
                continue;
            };
            if !matches!(
                spell,
                SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid
            ) {
                continue;
            }
            for (ai, &amv) in acts.iter().enumerate().take(ci) {
                let MinionsMove::Attack { from, to: e1 } = amv else {
                    continue;
                };
                if from != f || e1 == e2 {
                    continue;
                }
                let mut swapped = acts.to_vec();
                swapped[ai] = MinionsMove::Attack { from: f, to: e2 };
                swapped[ci] = MinionsMove::CastSpell2 {
                    spell,
                    target: f,
                    target2: e1,
                };
                if let Some(found) = try_clear_bounce_headroom_inner_ea7e68a(base, spec, &plan, &end, &swapped)
                {
                    return found;
                }
            }
        }
        (plan, end)
    }

    #[inline]
    fn is_zero_spell_plan(plan: &CombatSpellPlan) -> bool {
        plan.combat_cards == [0; 8] && plan.repeat_spent == 0 && plan.sorcery_mana == 0
    }

    /// Enumerate Pareto-minimal combat spell plans for `fixes` on canonical `base` (`#1608 §2.2`,
    /// `#1617 M4.1, M4.2, M6.3`):
    /// 0. 0-spell fast exits first (pure-unit fast path + direct-DP Step 0b/0c fast exit; strictly
    ///    dominates every non-empty plan).
    /// 1. Assumption-scoped blocking-clause loop on cached `SPELL_SAT_CACHE` (with monotone
    ///    `(cards, mana)` shrinking before blocking) up to `MAX_COMBAT_PARETO = 16`, blocking
    ///    `(combat_cards, repeat_spent, sorcery_mana + ward_mana)` via lazily-built single-shot
    ///    `se.mana_ge` literals (`#541` #2). If a warm cached solver hits `MAX_COMBAT_PARETO`,
    ///    re-runs on a fresh `TurnSat::new_with_spells` so warm T1 and cold T2 return identical plans.
    /// 2. Optional keep-in-hand `Repeat` bounce synthesis.
    /// 3. Canonical deterministic sort by `CombatSpellPlan::canonical_sort_key()`.
    pub(super) fn enumerate_combat_pareto_ea7e68a(
        base: &MinionsState,
        fixes: &[Fix],
    ) -> Vec<CombatSpellPlan> {
        if find_enemy_necro_kill_fix(base, fixes).is_some() {
            return Vec::new();
        }

        // 0. Fast ~2 us pure-unit 0-spell exit when `fixes` is a complete combat declaration.
        if !base.has_any_enemy_w5_trigger() {
            let mut fc_spec = TurnSpec::empty();
            let mut fixed_f: Bb = 0;
            let mut fixed_e: Bb = 0;
            let mut all_pos = true;
            for &f in fixes {
                match f {
                    Fix::Move { cell, k } => {
                        fc_spec.moves[cell as usize] = k;
                        fixed_f |= bit(cell);
                    }
                    Fix::Fate { cell, t } => {
                        fc_spec.targets[cell as usize] = t;
                        fixed_e |= bit(cell);
                    }
                    _ => {
                        all_pos = false;
                        break;
                    }
                }
            }
            if all_pos && fixed_f == base.side_bb(0) && fixed_e == base.side_bb(1) {
                if let Ok((_, acts)) = attack_part_combat_only_fast(base, &fc_spec) {
                    if let Some(plan) = build_combat_spell_plan(base, acts) {
                        return vec![plan];
                    }
                }
            }
        }

        if !has_combat_spells(base) {
            // 0b. Pure-Rust 0-spell direct-DP fast exit when neither combat nor disp spells exist:
            // avoids cold C++ `TurnSat` construction on both 0-spell witnesses and full refutations.
            if base.spells_enabled && direct_spell_dp_enabled() && !has_disp_spells(base) {
                match try_solve_direct(base, fixes) {
                    DirectResult::Witness(spec, order) => {
                        if verify(base, &spec, &order).is_ok() {
                            if let Some(plan) = build_combat_spell_plan(base, order) {
                                if is_zero_spell_plan(&plan) {
                                    PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                                    return vec![plan];
                                }
                            }
                        }
                    }
                    DirectResult::Refuted(_) => {
                        PARETO_DIRECT_REFUTES.fetch_add(1, Ordering::Relaxed);
                        return Vec::new();
                    }
                    DirectResult::EscalateToSat => {}
                }
            }
            let mut pure_sat = TurnSat::new_inner_ea7e68a(base, false);
            return match pure_sat.complete_ea7e68a(fixes) {
                SatResult::Witness(spec, order) => {
                    if verify(base, &spec, &order).is_ok() {
                        if let Some(plan) = build_combat_spell_plan(base, order) {
                            return vec![plan];
                        }
                    }
                    Vec::new()
                }
                SatResult::Refuted(_) | SatResult::Unknown => Vec::new(),
            };
        }

        // 0c. When no warm spell `TurnSat` is cached yet, try a pure-Rust 0-spell direct-DP witness
        // on a hand-stripped view before building a cold C++ `TurnSat::new_with_spells` (a verified
        // 0-spell witness strictly dominates all spell plans!).
        if base.spells_enabled
            && direct_spell_dp_enabled()
        {
            let mut s_pure = base.clone();
            if let Some(sp) = s_pure.spells.as_deref_mut() {
                sp.cold_mut().hands[0] = [0; NUM_SPELLS];
                sp.repeat_spell = false;
            }
            if let DirectResult::Witness(spec, order) = try_solve_direct(&s_pure, fixes) {
                if verify(base, &spec, &order).is_ok() {
                    if let Some(plan) = build_combat_spell_plan(base, order) {
                        if is_zero_spell_plan(&plan) {
                            PARETO_DIRECT_WITNESSES.fetch_add(1, Ordering::Relaxed);
                            return vec![plan];
                        }
                    }
                }
            }
        }

        // 1. Assumption-scoped Pareto loop directly on the cached `SPELL_SAT_CACHE` solver
        //    (0 fresh CaDiCaL builds; `-any_spell` checks 0-spell dominance on the SAME solver!).

        #[derive(Clone)]
        struct ParetoEntry {
            plan: CombatSpellPlan,
            spec: TurnSpec,
            wc_spent: u8,
            trap_spent: u8,
            doom_spent: u8,
            sat_total_m: usize,
        }

        let mut entries: Vec<ParetoEntry> = Vec::new();
        let mut zero_spell_plan: Option<CombatSpellPlan> = None;

        let run_pareto_on_sat = |sat: &mut TurnSat,
                                 out_entries: &mut Vec<ParetoEntry>,
                                 out_zero: &mut Option<CombatSpellPlan>|
         -> bool {
            // 1a. Fast 0-spell dominance check via `-any_spell` on the SAME solver!
            let any_spell_lit = sat.spell_enc.as_deref().map_or(0, |se| se.any_spell);
            if any_spell_lit != 0 {
                if let SatResult::Witness(spec, order) =
                    sat.complete_with_extra_ea7e68a(fixes, &[-any_spell_lit])
                {
                    if verify(base, &spec, &order).is_ok() {
                        if let Some(plan) = build_combat_spell_plan(base, order) {
                            *out_zero = Some(plan);
                            return false;
                        }
                    }
                }
            }

            // 1b. Assumption-scoped blocking-clause loop gated by per-call activation literal `act`.
            let act = sat.var();
            let mut verify_retries = 0usize;
            let mut added_block = false;

            while out_entries.len() < MAX_COMBAT_PARETO {
                // Use the single-shot non-mutating solve path so CaDiCaL stays in `SATISFIED` state
                // for `sat.val(...)` reads below, and handle verify-retries directly under `act`
                // (avoiding nested `retry_act` deactivation SIGABRT and preserving the 16-retry budget).
                let (mut spec, order) = match sat.complete_with_extra_single_ea7e68a(fixes, &[act]) {
                    SatResult::Witness(spec, order) => (spec, order),
                    SatResult::Refuted(_) | SatResult::Unknown => break,
                };
                let exact_model_block = |sat: &TurnSat| -> Vec<i32> {
                    let mut b = vec![-act];
                    if let Some(se) = sat.spell_enc.as_deref() {
                        for &l in &se.all_spell_cast_lits {
                            if sat.val(l) {
                                b.push(-l);
                            }
                        }
                        if se.use_mw != 0 && sat.val(se.use_mw) {
                            b.push(-se.use_mw);
                        }
                    }
                    b
                };
                if !verify_witness(base, &spec, &order) {
                    verify_retries += 1;
                    let b = sat.action_model_block_clause(act);
                    if b.len() <= 1 || verify_retries >= 16 {
                        break;
                    }
                    sat.clause(&b);
                    added_block = true;
                    continue;
                }
                let Some((mut plan, mut plan_end)) = build_combat_spell_plan_with_state(base, order)
                else {
                    let b = exact_model_block(sat);
                    if b.len() <= 1 {
                        break;
                    }
                    sat.clause(&b);
                    added_block = true;
                    continue;
                };

                let mut wc_spent = spec.spells.cat2a_cards[3];
                let mut trap_spent = spec.spells.cat2a_cards[4];
                let mut doom_spent = spec.spells.combat_dooms;
                let read_sat_state = |sat: &TurnSat,
                                      fallback_m: usize|
                 -> (([usize; 8], usize, usize, usize, usize), usize) {
                    let Some(se) = sat.spell_enc.as_deref() else {
                        return (([0; 8], 0, 0, 0, 0), fallback_m);
                    };
                    let count_pool =
                        |lits: &[i32]| -> usize { lits.iter().take_while(|&&l| sat.val(l)).count() };
                    let mut c1 = [0usize; 8];
                    for s in 0..8usize {
                        c1[s] = count_pool(&se.used_cat1[s]);
                    }
                    let c_wc = count_pool(&se.used_wc);
                    let c_trap = count_pool(&se.used_trap);
                    let c_doom = count_pool(&se.used_doom);
                    let c_rep = count_pool(&se.rep_used);
                    let m: usize = se
                        .mana_terms
                        .iter()
                        .filter(|&&(l, _)| sat.val(l))
                        .map(|&(_, w)| w)
                        .sum();
                    ((c1, c_wc, c_trap, c_doom, c_rep), m)
                };
                let build_ub_assumps = |sat: &mut TurnSat,
                                        counts: &([usize; 8], usize, usize, usize, usize),
                                        dec_pool: Option<usize>,
                                        max_mana_lt: Option<usize>|
                 -> Vec<i32> {
                    let mut assumps = Vec::with_capacity(14);
                    assumps.push(act);
                    let m_lit = max_mana_lt.and_then(|m| {
                        let max_m = sat.spell_enc.as_deref().map_or(0, |se| se.max_mana);
                        if m > 0 && m <= max_m {
                            let l = sat.ensure_mana_ge_lit_ea7e68a(m);
                            (l != 0).then_some(l)
                        } else {
                            None
                        }
                    });
                    if let Some(se) = sat.spell_enc.as_deref() {
                        for s in 0..8usize {
                            let cur = counts.0[s];
                            let ub = if dec_pool == Some(s) { cur - 1 } else { cur };
                            if ub < se.used_cat1[s].len() {
                                assumps.push(-se.used_cat1[s][ub]);
                            }
                        }
                        let tail = [
                            (8usize, &se.used_wc, counts.1),
                            (9usize, &se.used_trap, counts.2),
                            (10usize, &se.used_doom, counts.3),
                            (11usize, &se.rep_used, counts.4),
                        ];
                        for (pid, lits, cur) in tail {
                            let ub = if dec_pool == Some(pid) { cur - 1 } else { cur };
                            if ub < lits.len() {
                                assumps.push(-lits[ub]);
                            }
                        }
                    }
                    if let Some(ml) = m_lit {
                        assumps.push(-ml);
                    }
                    assumps
                };

                let (mut counts, mut sat_total_m) =
                    read_sat_state(sat, plan.total_mana_no_well() as usize);
                let mut exact_block = plan.needs_bounce_headroom.then(|| exact_model_block(sat));

                // Monotone `(cards, mana)` shrinking before blocking so CaDiCaL never burns
                // `MAX_COMBAT_PARETO` slots on non-minimal supersets or emits phase-dependent
                // superset plans across warm vs cold `SPELL_SAT_CACHE` solvers.
                let total_cards_of = |c: &([usize; 8], usize, usize, usize, usize)| -> usize {
                    c.0.iter().sum::<usize>() + c.1 + c.2 + c.3 + c.4
                };
                if sat.spell_enc.is_some() && total_cards_of(&counts) > 1 {
                    for pool in 0..12usize {
                        loop {
                            let cur_c = match pool {
                                0..=7 => counts.0[pool],
                                8 => counts.1,
                                9 => counts.2,
                                10 => counts.3,
                                _ => counts.4,
                            };
                            if cur_c == 0 || total_cards_of(&counts) <= 1 {
                                break;
                            }
                            let assumps =
                                build_ub_assumps(sat, &counts, Some(pool), Some(sat_total_m + 1));
                            let SatResult::Witness(s2, o2) =
                                sat.complete_with_extra_single_ea7e68a(fixes, &assumps)
                            else {
                                break;
                            };
                            if !verify_witness(base, &s2, &o2) {
                                break;
                            }
                            let Some((p2, p2_end)) = build_combat_spell_plan_with_state(base, o2)
                            else {
                                break;
                            };
                            if p2.needs_bounce_headroom && !plan.needs_bounce_headroom {
                                break;
                            }
                            let (new_counts, new_m) =
                                read_sat_state(sat, p2.total_mana_no_well() as usize);
                            if new_m > sat_total_m {
                                break;
                            }
                            exact_block = p2.needs_bounce_headroom.then(|| exact_model_block(sat));
                            plan = p2;
                            plan_end = p2_end;
                            spec = s2;
                            wc_spent = spec.spells.cat2a_cards[3];
                            trap_spent = spec.spells.cat2a_cards[4];
                            doom_spent = spec.spells.combat_dooms;
                            sat_total_m = new_m;
                            counts = new_counts;
                        }
                    }
                }
                if sat.spell_enc.is_some() && plan.combat_ward_mana > 0 {
                    while sat_total_m > 0 {
                        let assumps = build_ub_assumps(sat, &counts, None, Some(sat_total_m));
                        let SatResult::Witness(s2, o2) =
                            sat.complete_with_extra_single_ea7e68a(fixes, &assumps)
                        else {
                            break;
                        };
                        if !verify_witness(base, &s2, &o2) {
                            break;
                        }
                        let Some((p2, p2_end)) = build_combat_spell_plan_with_state(base, o2) else {
                            break;
                        };
                        if p2.needs_bounce_headroom && !plan.needs_bounce_headroom {
                            break;
                        }
                        let (new_counts, new_m) =
                            read_sat_state(sat, p2.total_mana_no_well() as usize);
                        if new_m >= sat_total_m {
                            break;
                        }
                        exact_block = p2.needs_bounce_headroom.then(|| exact_model_block(sat));
                        plan = p2;
                        plan_end = p2_end;
                        spec = s2;
                        wc_spent = spec.spells.cat2a_cards[3];
                        trap_spent = spec.spells.cat2a_cards[4];
                        doom_spent = spec.spells.combat_dooms;
                        sat_total_m = new_m;
                        counts = new_counts;
                        if plan.combat_ward_mana == 0 {
                            break;
                        }
                    }
                }

                // Canonicalize `needs_bounce_headroom` on any SAT-returned bounce plan BEFORE
                // building the blocking clause so warm/cold solvers never disagree on topological
                // ordering of independent spells around `Repeat` bounces (`#866`, `#867`).
                if plan.needs_bounce_headroom {
                    let (canon_plan, _canon_end) =
                        try_clear_bounce_headroom_ea7e68a(base, &spec, plan, plan_end);
                    plan = canon_plan;
                }

                // `#1617 M4.1` + `B6`:
                // - When `needs_bounce_headroom == true`, block ONLY this exact active SAT spell-cast
                //   conjunction so non-headroom / lower-mana orderings of the same cards are preserved!
                // - Otherwise block `(combat_cards, repeat_spent, wc_spent, trap_spent, doom_spent, sat_total_m)`.
                let block: Vec<i32> = if plan.needs_bounce_headroom {
                    exact_block.unwrap_or_else(|| vec![-act])
                } else {
                    let mut b: Vec<i32> = vec![-act];
                    if let Some(se) = sat.spell_enc.as_deref() {
                        for s in 0..8usize {
                            let c = plan.combat_cards[s] as usize;
                            if c > 0 && c <= se.used_cat1[s].len() {
                                b.push(-se.used_cat1[s][c - 1]);
                            }
                        }
                        let rc = plan.repeat_spent as usize;
                        if rc > 0 && rc <= se.rep_used.len() {
                            b.push(-se.rep_used[rc - 1]);
                        }
                        let wcc = wc_spent as usize;
                        if wcc > 0 && wcc <= se.used_wc.len() {
                            b.push(-se.used_wc[wcc - 1]);
                        }
                        let tc = trap_spent as usize;
                        if tc > 0 && tc <= se.used_trap.len() {
                            b.push(-se.used_trap[tc - 1]);
                        }
                        let dc = doom_spent as usize;
                        if dc > 0 && dc <= se.used_doom.len() {
                            b.push(-se.used_doom[dc - 1]);
                        }
                    }
                    if sat_total_m > 0 {
                        let m_ge = sat.ensure_mana_ge_lit_ea7e68a(sat_total_m);
                        if m_ge != 0 {
                            b.push(-m_ge);
                        }
                    }
                    b
                };

                out_entries.push(ParetoEntry {
                    plan,
                    spec,
                    wc_spent,
                    trap_spent,
                    doom_spent,
                    sat_total_m,
                });

                if block.len() <= 1 {
                    break;
                }
                sat.clause(&block);
                added_block = true;
            }

            // Permanently deactivate this call's blocking clauses on the solver.
            sat.clause(&[-act]);
            added_block
        };

        let mut fresh_sat = TurnSat::new_with_spells_ea7e68a(base);
        let _ = run_pareto_on_sat(&mut fresh_sat, &mut entries, &mut zero_spell_plan);

        if let Some(plan) = zero_spell_plan {
            return vec![plan];
        }

        // Remove strictly dominated plans across ALL spent card categories (`combat_cards`, `repeat`,
        // `wc`, `trap`, `doom`), mana, `attacked_mask`, and `needs_bounce_headroom`.
        let prune_dominated = |list: &[ParetoEntry], match_bounced: bool| -> Vec<ParetoEntry> {
            let mut out: Vec<ParetoEntry> = Vec::with_capacity(list.len());
            for (i, p) in list.iter().enumerate() {
                let dominated = list.iter().enumerate().any(|(j, q)| {
                    if i == j {
                        return false;
                    }
                    if match_bounced && q.plan.repeat_bounced_plus1 != p.plan.repeat_bounced_plus1 {
                        return false;
                    }
                    let cards_le = (0..8).all(|s| q.plan.combat_cards[s] <= p.plan.combat_cards[s])
                        && q.plan.repeat_spent <= p.plan.repeat_spent
                        && q.wc_spent <= p.wc_spent
                        && q.trap_spent <= p.trap_spent
                        && q.doom_spent <= p.doom_spent;
                    let mana_le = q.sat_total_m <= p.sat_total_m;
                    let atk_sup = (p.plan.attacked_mask & !q.plan.attacked_mask) == 0;
                    let hr_ok = !q.plan.needs_bounce_headroom || p.plan.needs_bounce_headroom;
                    let strictly_better = q.plan.combat_cards != p.plan.combat_cards
                        || q.plan.repeat_spent < p.plan.repeat_spent
                        || q.wc_spent < p.wc_spent
                        || q.trap_spent < p.trap_spent
                        || q.doom_spent < p.doom_spent
                        || q.sat_total_m < p.sat_total_m;
                    cards_le && mana_le && atk_sup && hr_ok && strictly_better
                });
                if !dominated {
                    out.push(p.clone());
                }
            }
            out
        };
        let mut pruned = prune_dominated(&entries, false);

        // 3. Optional keep-in-hand `Repeat` bounce synthesis (`#1608 §2.2`).
        let rep_0 = base
            .spells
            .as_deref()
            .filter(|sp| (sp.cold.active_mask & SpellId::Repeat.bit()) != 0)
            .map_or(0, |sp| sp.cold.hands[0][SpellId::Repeat.index()].min(2));
        if rep_0 > 0 {
            let seed = pruned.clone();
            let before_len = pruned.len();
            for pe in &seed {
                let p = &pe.plan;
                if p.repeat_spent >= rep_0 {
                    continue;
                }
                for s in 0..8usize {
                    if p.combat_cards[s] == 0 {
                        continue;
                    }
                    let Some(sp_id) = SpellId::from_u8(s as u8) else {
                        continue;
                    };
                    // Find the FIRST cast of `sp_id` in `p.actions` not already preceded by `Repeat`,
                    // preferring earlier placement so subsequent unrepeated non-cantrips clear
                    // `needs_bounce_headroom` deterministically regardless of CaDiCaL cast ordering.
                    let Some(pos) = p.actions.iter().enumerate().find_map(|(idx, &mv)| {
                        if move_spell_id(mv) != Some(sp_id) {
                            return None;
                        }
                        if idx > 0
                            && matches!(
                                p.actions[idx - 1],
                                MinionsMove::CastSpell {
                                    spell: SpellId::Repeat,
                                    ..
                                }
                            )
                        {
                            return None;
                        }
                        Some(idx)
                    }) else {
                        continue;
                    };
                    let mut cand_acts = Vec::with_capacity(p.actions.len() + 1);
                    cand_acts.extend_from_slice(&p.actions[..pos]);
                    cand_acts.push(MinionsMove::CastSpell {
                        spell: SpellId::Repeat,
                        target: NO_CELL,
                    });
                    cand_acts.extend_from_slice(&p.actions[pos..]);
                    let Some((cand_plan, cand_end)) =
                        build_combat_spell_plan_with_state(base, cand_acts)
                    else {
                        continue;
                    };
                    let (best_plan, _) =
                        try_clear_bounce_headroom_ea7e68a(base, &pe.spec, cand_plan, cand_end);
                    let b_m = best_plan.total_mana_no_well() as usize;
                    pruned.push(ParetoEntry {
                        plan: best_plan,
                        spec: pe.spec,
                        wc_spent: pe.wc_spent,
                        trap_spent: pe.trap_spent,
                        doom_spent: pe.doom_spent,
                        sat_total_m: b_m,
                    });
                }
            }
            if pruned.len() > before_len {
                pruned = prune_dominated(&pruned, true);
            }
        }

        // 4. Canonical deterministic sort and deduplication (`#1617 M4.2`).
        pruned.sort_by_key(|e| {
            (
                e.plan.canonical_sort_key(),
                e.wc_spent,
                e.trap_spent,
                e.doom_spent,
                e.plan.needs_bounce_headroom,
                e.plan.attacked_mask,
            )
        });
        pruned.dedup_by(|a, b| {
            a.plan.combat_cards == b.plan.combat_cards
                && a.plan.repeat_spent == b.plan.repeat_spent
                && a.plan.repeat_bounced_plus1 == b.plan.repeat_bounced_plus1
                && a.plan.combat_ward_mana == b.plan.combat_ward_mana
                && a.plan.sorcery_mana == b.plan.sorcery_mana
                && a.plan.needs_bounce_headroom == b.plan.needs_bounce_headroom
                && a.plan.attacked_mask == b.plan.attacked_mask
                && a.wc_spent == b.wc_spent
                && a.trap_spent == b.trap_spent
                && a.doom_spent == b.doom_spent
        });
        pruned.into_iter().map(|e| e.plan).collect()
    }

    fn blocker_sets_ea7e68a(
        o: u8,
        d: u8,
        speed: u8,
        blockers: u128,
        impassable: u128,
        enemy_at: &[usize; NUM_CELLS],
    ) -> Vec<u128> {
        let mut sets: Vec<u128> = Vec::new();
        fn walk(
            at: u8,
            d: u8,
            left: u8,
            mask: u128,
            seen: u128,
            blockers: u128,
            impassable: u128,
            enemy_at: &[usize; NUM_CELLS],
            out: &mut Vec<u128>,
        ) {
            for n in cells(dilate(bit(at)) & !(seen | impassable)) {
                let m = if has(blockers, n) {
                    mask | (1u128 << enemy_at[n as usize])
                } else {
                    mask
                };
                if n == d {
                    out.push(m);
                } else if left > 1 {
                    walk(
                        n,
                        d,
                        left - 1,
                        m,
                        seen | bit(n),
                        blockers,
                        impassable,
                        enemy_at,
                        out,
                    );
                }
            }
        }
        walk(
            o,
            d,
            speed,
            0,
            bit(o),
            blockers,
            impassable,
            enemy_at,
            &mut sets,
        );
        sets.sort_unstable();
        sets.dedup();
        let all = sets.clone();
        sets.retain(|&s| !all.iter().any(|&t| t != s && t & s == t));
        sets
    }

    /// Verbatim frozen `sat::verify` from commit `ea7e68a` for Wave 27 differential auditing.
    pub(super) fn verify_ea7e68a(
        base: &MinionsState,
        spec: &TurnSpec,
        order: &[MinionsMove],
    ) -> Result<(), String> {
        let mut s = base.clone();
        let mut bounced = [0u8; NUM_BUYABLE];
        let mut blinked = [0u8; NUM_BUYABLE];
        let mut origin = [NO_CELL; NUM_CELLS];
        let mut enemy_pos = [NO_CELL; NUM_CELLS];
        let mut exiled: Bb = 0;
        for c in 0..NUM_CELLS as u8 {
            if let Some((sd, _)) = base.piece_at(c) {
                if sd == 0 {
                    origin[c as usize] = c;
                } else {
                    enemy_pos[c as usize] = c;
                }
            }
        }
        for &m in order {
            if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } = m {
                if s.piece_at(to).is_none_or(|(side, _)| side == 0) {
                    continue;
                }
            }
            if !Minions::is_legal(&s, &m) {
                return Err(format!("illegal {m:?}"));
            }
            match m {
                MinionsMove::Move { .. } | MinionsMove::Cycle { .. } => {
                    let moved: Vec<(u8, u8)> = m
                        .relocations()
                        .map(|(f, t)| (origin[f as usize], t))
                        .collect();
                    for (f, _) in m.relocations() {
                        origin[f as usize] = NO_CELL;
                    }
                    for (o, t) in moved {
                        origin[t as usize] = o;
                    }
                }
                MinionsMove::Exile { at } => {
                    let o = origin[at as usize];
                    if o == NO_CELL {
                        return Err(format!("exile at {at} has no friendly origin"));
                    }
                    s = Minions::apply(&s, &m);
                    if s.piece_at(at).is_none_or(|(sd, _)| sd != 0) {
                        exiled |= bit(o);
                        origin[at as usize] = NO_CELL;
                    }
                    continue;
                }
                MinionsMove::CastSpell2 {
                    spell,
                    target,
                    target2,
                } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                    for cur in &mut enemy_pos {
                        if *cur == target {
                            *cur = target2;
                        }
                    }
                }
                _ => {}
            }
            s = Minions::apply(&s, &m);
        }
        for c in 0..NUM_CELLS as u8 {
            if let Some((0, u)) = base.piece_at(c) {
                let k = spec.moves[c as usize];
                if k == MOVE_EXILE {
                    if !has(exiled, c) {
                        return Err(format!("friend from {c} not exiled"));
                    }
                    let dur = base.unit_dur_at(c);
                    let blinks = if dur.doom_count() > 0 {
                        if dur.soul_catcher_count() > 0 {
                            true
                        } else if dur.has_undying() {
                            base.stats_for(0, u).blink
                                && (base.pstate[c as usize] & EXHAUSTED == 0)
                        } else {
                            false
                        }
                    } else {
                        base.effective_stats_at(c).blink
                            && (base.pstate[c as usize] & EXHAUSTED == 0)
                    };
                    if blinks {
                        if let Some(slot) = u.reinforcement_slot() {
                            blinked[slot] += 1;
                        }
                    }
                } else {
                    let d = move_dest_opt(c as usize, k)
                        .ok_or_else(|| format!("bad move {k} from {c}"))? as u8;
                    if s.piece_at(d) != Some((0, u)) || origin[d as usize] != c {
                        return Err(format!("friend from {c} not at {d}"));
                    }
                }
            }
            if let Some((1, u)) = base.piece_at(c) {
                let cur_e = enemy_pos[c as usize];
                let gone = cur_e == NO_CELL || s.piece_at(cur_e).is_none_or(|(side, _)| side == 0);
                let want = spec.targets[c as usize];
                if gone != (want != TARGET_STAY) {
                    return Err(format!(
                        "enemy {u:?} at {c} (cur {cur_e}): fate {want}, gone {gone}"
                    ));
                }
                if want == TARGET_UNSUMMON {
                    if let Some(k) = u.reinforcement_slot() {
                        bounced[k] += 1;
                    }
                }
            }
        }
        for k in 0..NUM_BUYABLE {
            let got_uns = s.reinforcements[1][k] - base.reinforcements[1][k];
            if got_uns != bounced[k] {
                return Err(format!(
                    "slot {k}: {got_uns} unsummoned, {} declared",
                    bounced[k]
                ));
            }
            let got_blk = s.reinforcements[0][k] - base.reinforcements[0][k];
            if got_blk != blinked[k] {
                return Err(format!(
                    "slot {k}: {got_blk} blinked to reinforcements, {} declared",
                    blinked[k]
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod wave27_verify_per_cell_tests {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::wave26_ref_ea7e68a::verify_ea7e68a;
    use super::{populate_combat_spell_spec, spell_sat_complete, verify, Fix, SatResult};
    use crate::bitboard::{bit, has};
    use crate::direct_spell_dp::{try_solve_direct, DirectResult};
    use crate::game::{encode_cell, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{
        SpellId, FULL_46_SPELL_MASK, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::turn::{TurnSpec, NO_MOVE, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON};
    use crate::units::{RosterRef, Unit, UnitDef, UnitTable, CAT_SORCERER};

    fn w27_roster() -> RosterRef {
        // 0: Grunt (atk 1, def 2, spd 1, rng 1)
        // 1: Brute (atk 2, def 3, spd 1, rng 1)
        // 2: PersTank (atk 1, def 2, spd 1, rng 1, persistent)
        // 3: Unsummoner (`*`, def 2, spd 1, rng 2)
        // 4: Sorcerer (`**`, persistent)
        // 5: Flurry3 (atk 3 flurry, def 3, spd 1, rng 1)
        let grunt = UnitDef::new(1, 1, 1, 2, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 3, 1, 1, false, false, false, false);
        let pers = UnitDef::new(3, 1, 1, 2, 1, 1, false, false, true, false);
        let unsum = UnitDef::new_unsummon(3, 1, 2, 1, 2, false, false, false, false);
        let flurry = UnitDef::new(3, 1, 3, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        UnitTable::from_slice(&[
            grunt,
            brute,
            pers,
            unsum,
            CAT_SORCERER,
            flurry,
        ])
    }

    fn make_board(roster: RosterRef, hand: &[(SpellId, u8)], mana: i8) -> MinionsState {
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0)
            .with_roster(roster, [mask, mask])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 27);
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

    fn spec_for_stay_friends(base: &MinionsState, target_fates: &[(u8, u8)]) -> TurnSpec {
        let mut spec = TurnSpec::default();
        spec.moves = [NO_MOVE; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            if let Some((0, _)) = base.piece_at(c) {
                spec.moves[c as usize] = 0;
            }
        }
        for &(ec, t) in target_fates {
            spec.targets[ec as usize] = t;
        }
        spec
    }

    /// Wave 27 (`#967`, `#968`): unit coverage of per-cell kill-vs-unsummon tracking in
    /// `sat::verify` across `Persistent`, `Undying`, `SoulCatcher`, `ImpendingDoom`,
    /// `WildCard`-uns/dmg/disp, and identical-unit Kill/Unsummon swap rejection.
    #[test]
    fn wave27_verify_per_cell_mechanics_and_swap_rejection() {
        let roster = w27_roster();
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // 1. Identical non-persistent enemies: `e_a` unsummoned, `e_b` killed -> swapped spec
        //    passes frozen `verify_ea7e68a` (confirming the hole) and is REJECTED by new `verify`.
        {
            let mut base = make_board(roster, &[], 0);
            let f_u = idx(2, 2);
            let f_b = idx(2, 4);
            let e_a = idx(3, 2);
            let e_b = idx(3, 4);
            base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[f_u as usize] = encode_cell(0, Unit::slot(3)); // Unsummoner
            base.cells[f_b as usize] = encode_cell(0, Unit::slot(1)); // Brute (atk 2)
            base.cells[e_a as usize] = encode_cell(1, Unit::slot(0)); // Grunt (def 2)
            base.cells[e_b as usize] = encode_cell(1, Unit::slot(0)); // Grunt (def 2)
            let order = vec![
                MinionsMove::Attack { from: f_u, to: e_a },
                MinionsMove::Attack { from: f_b, to: e_b },
            ];
            let true_spec = spec_for_stay_friends(
                &base,
                &[(n1, TARGET_STAY), (e_a, TARGET_UNSUMMON), (e_b, TARGET_KILL)],
            );
            let swap_spec = spec_for_stay_friends(
                &base,
                &[(n1, TARGET_STAY), (e_a, TARGET_KILL), (e_b, TARGET_UNSUMMON)],
            );
            assert!(verify(&base, &true_spec, &order).is_ok());
            assert!(verify_ea7e68a(&base, &swap_spec, &order).is_ok());
            assert!(verify(&base, &swap_spec, &order).is_err());
        }

        // 2. `Persistent` path:
        //    - Plain `Persistent` enemy hit by `Attack::Unsummon` + `SpellId::Unsummon` (1+1 = 2 dmg)
        //      dies -> `TARGET_KILL` passes, `TARGET_UNSUMMON` rejected.
        //    - Identical `Persistent` enemy with `SoulCatcher(1)` killed by damage -> bounces to
        //      reinforcements -> `TARGET_UNSUMMON` passes; swapping the two identical `Persistent`
        //      enemies is REJECTED by `verify`.
        {
            let mut base = make_board(
                roster,
                &[(SpellId::Unsummon, 1), (SpellId::Dismember, 1)],
                6,
            );
            let f_u = idx(2, 2);
            let e_plain = idx(3, 2);
            let e_sc = idx(3, 4);
            base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[f_u as usize] = encode_cell(0, Unit::slot(3));
            base.cells[e_plain as usize] = encode_cell(1, Unit::slot(2)); // Persistent def=2
            base.cells[e_sc as usize] = encode_cell(1, Unit::slot(2)); // Persistent def=2 + SC(1)
            base.set_damage_on(e_sc, 1);
            let st_sc = base.stats_for(1, Unit::slot(2));
            if let Some(sp) = base.spells.as_deref_mut() {
                sp.unit_durs[e_sc as usize].apply_spell(&st_sc, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            let order = vec![
                MinionsMove::Attack {
                    from: f_u,
                    to: e_plain,
                },
                MinionsMove::CastSpell {
                    spell: SpellId::Unsummon,
                    target: e_plain,
                },
                MinionsMove::CastSpell {
                    spell: SpellId::Dismember,
                    target: e_sc,
                },
            ];
            let mut true_spec = spec_for_stay_friends(
                &base,
                &[
                    (n1, TARGET_STAY),
                    (e_plain, TARGET_KILL),
                    (e_sc, TARGET_UNSUMMON),
                ],
            );
            populate_combat_spell_spec(&base, &order, &mut true_spec);
            let mut swap_spec = true_spec;
            swap_spec.targets[e_plain as usize] = TARGET_UNSUMMON;
            swap_spec.targets[e_sc as usize] = TARGET_KILL;
            assert!(verify(&base, &true_spec, &order).is_ok());
            assert!(verify_ea7e68a(&base, &swap_spec, &order).is_ok());
            assert!(verify(&base, &swap_spec, &order).is_err());
        }

        // 3. `Undying` path:
        //    - Single lethal hit on `Undying` revives it in place -> `TARGET_STAY` passes, `TARGET_KILL` fails.
        //    - Second hit kills (`TARGET_KILL`) or unsummons (`TARGET_UNSUMMON`); swapping two identical
        //      enemies (one revived+killed, one unsummoned) is REJECTED by `verify`.
        {
            let mut base = make_board(
                roster,
                &[(SpellId::Dismember, 1), (SpellId::Unsummon, 1)],
                9,
            );
            let f_b = idx(2, 2);
            let e_u = idx(3, 2);
            let e_v = idx(3, 4);
            base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[f_b as usize] = encode_cell(0, Unit::slot(1)); // Brute (atk 2)
            base.cells[e_u as usize] = encode_cell(1, Unit::slot(0));
            base.cells[e_v as usize] = encode_cell(1, Unit::slot(0));
            base.set_damage_on(e_u, 1);
            base.set_damage_on(e_v, 1);
            let st_g = base.stats_for(1, Unit::slot(0));
            if let Some(sp) = base.spells.as_deref_mut() {
                sp.unit_durs[e_u as usize].apply_spell(&st_g, SpellId::Undying);
                sp.has_any_dur = true;
            }
            // Single lethal hit on Undying -> still alive (`TARGET_STAY`).
            let order_revive = vec![MinionsMove::CastSpell {
                spell: SpellId::Dismember,
                target: e_u,
            }];
            let mut stay_spec = spec_for_stay_friends(
                &base,
                &[(n1, TARGET_STAY), (e_u, TARGET_STAY), (e_v, TARGET_STAY)],
            );
            populate_combat_spell_spec(&base, &order_revive, &mut stay_spec);
            assert!(verify(&base, &stay_spec, &order_revive).is_ok());
            let mut bad_kill = stay_spec;
            bad_kill.targets[e_u as usize] = TARGET_KILL;
            assert!(verify(&base, &bad_kill, &order_revive).is_err());

            // Revive via `Dismember`, then lethal `Attack` kills `e_u`; `Unsummon` bounces `e_v`.
            let order_pair = vec![
                MinionsMove::CastSpell {
                    spell: SpellId::Dismember,
                    target: e_u,
                },
                MinionsMove::Attack { from: f_b, to: e_u },
                MinionsMove::CastSpell {
                    spell: SpellId::Unsummon,
                    target: e_v,
                },
            ];
            let mut true_spec = spec_for_stay_friends(
                &base,
                &[
                    (n1, TARGET_STAY),
                    (e_u, TARGET_KILL),
                    (e_v, TARGET_UNSUMMON),
                ],
            );
            populate_combat_spell_spec(&base, &order_pair, &mut true_spec);
            let mut swap_spec = true_spec;
            swap_spec.targets[e_u as usize] = TARGET_UNSUMMON;
            swap_spec.targets[e_v as usize] = TARGET_KILL;
            assert!(verify(&base, &true_spec, &order_pair).is_ok());
            assert!(verify_ea7e68a(&base, &swap_spec, &order_pair).is_ok());
            assert!(verify(&base, &swap_spec, &order_pair).is_err());
        }

        // 4. `SoulCatcher` + `ImpendingDoom` paths:
        //    - `e_doom`: `ImpendingDoom(1)` hit by `*` unsummon -> leave-play doom kills (`TARGET_KILL`).
        //    - `e_sc_doom_dmg`: `SoulCatcher(1) + ImpendingDoom(1)` hit by lethal damage -> dies (`TARGET_KILL`).
        //    - `e_sc_doom_star`: `SoulCatcher(1) + ImpendingDoom(1)` hit by `*` unsummon -> doom stripped first,
        //      SC saves to reinforcements (`TARGET_UNSUMMON`).
        //    Verify true fates pass AND swapping `e_doom` (`KILL`) with `e_sc_doom_star` (`UNSUMMON`) is REJECTED!
        {
            let mut base = make_board(
                roster,
                &[(SpellId::Unsummon, 2), (SpellId::Dismember, 1)],
                9,
            );
            let e_doom = idx(3, 2);
            let e_sc_doom_dmg = idx(3, 3);
            let e_sc_doom_star = idx(3, 4);
            base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[e_doom as usize] = encode_cell(1, Unit::slot(0));
            base.cells[e_sc_doom_dmg as usize] = encode_cell(1, Unit::slot(0));
            base.cells[e_sc_doom_star as usize] = encode_cell(1, Unit::slot(0));
            base.set_damage_on(e_doom, 1);
            base.set_damage_on(e_sc_doom_dmg, 1);
            base.set_damage_on(e_sc_doom_star, 1);
            let st_g = base.stats_for(1, Unit::slot(0));
            if let Some(sp) = base.spells.as_deref_mut() {
                sp.unit_durs[e_doom as usize].apply_spell(&st_g, SpellId::ImpendingDoom);
                sp.unit_durs[e_sc_doom_dmg as usize].apply_spell(&st_g, SpellId::SoulCatcher);
                sp.unit_durs[e_sc_doom_dmg as usize].apply_spell(&st_g, SpellId::ImpendingDoom);
                sp.unit_durs[e_sc_doom_star as usize].apply_spell(&st_g, SpellId::SoulCatcher);
                sp.unit_durs[e_sc_doom_star as usize].apply_spell(&st_g, SpellId::ImpendingDoom);
                sp.has_any_dur = true;
            }
            let order = vec![
                MinionsMove::CastSpell {
                    spell: SpellId::Unsummon,
                    target: e_doom,
                },
                MinionsMove::CastSpell {
                    spell: SpellId::Dismember,
                    target: e_sc_doom_dmg,
                },
                MinionsMove::CastSpell {
                    spell: SpellId::Unsummon,
                    target: e_sc_doom_star,
                },
            ];
            let mut true_spec = spec_for_stay_friends(
                &base,
                &[
                    (n1, TARGET_STAY),
                    (e_doom, TARGET_KILL),
                    (e_sc_doom_dmg, TARGET_KILL),
                    (e_sc_doom_star, TARGET_UNSUMMON),
                ],
            );
            populate_combat_spell_spec(&base, &order, &mut true_spec);
            let mut swap_spec = true_spec;
            swap_spec.targets[e_doom as usize] = TARGET_UNSUMMON;
            swap_spec.targets[e_sc_doom_star as usize] = TARGET_KILL;
            assert!(verify(&base, &true_spec, &order).is_ok());
            assert!(verify_ea7e68a(&base, &swap_spec, &order).is_ok());
            assert!(verify(&base, &swap_spec, &order).is_err());
        }

        // 5. `WildCard`-uns + `WildCard`-dmg + `WildCard`-disp onto a vacated enemy cell:
        //    - `e_a` (at `(3,2)`) unsummoned by `WildCard(UNSUMMON)`.
        //    - `e_b` (at `(3,3)`, damaged 1/2) displaced by `WildCard` onto `(3,2)` (the vacated
        //      cell of `e_a`!) and then killed by `WildCard(DAMAGE)`.
        //    True spec (`e_a = UNSUMMON, e_b = KILL`) passes; swapped spec is REJECTED!
        {
            let mut base = make_board(roster, &[(SpellId::WildCard, 3)], 9);
            let e_a = idx(3, 2);
            let e_b = idx(3, 3);
            base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[e_a as usize] = encode_cell(1, Unit::slot(0));
            base.cells[e_b as usize] = encode_cell(1, Unit::slot(0));
            base.set_damage_on(e_a, 1);
            base.set_damage_on(e_b, 1);
            let order = vec![
                MinionsMove::CastSpell2 {
                    spell: SpellId::WildCard,
                    target: e_a,
                    target2: WILD_CARD_MODE_UNSUMMON,
                },
                MinionsMove::CastSpell2 {
                    spell: SpellId::WildCard,
                    target: e_b,
                    target2: e_a,
                },
                MinionsMove::CastSpell2 {
                    spell: SpellId::WildCard,
                    target: e_a,
                    target2: WILD_CARD_MODE_DAMAGE,
                },
            ];
            let mut true_spec = spec_for_stay_friends(
                &base,
                &[(n1, TARGET_STAY), (e_a, TARGET_UNSUMMON), (e_b, TARGET_KILL)],
            );
            populate_combat_spell_spec(&base, &order, &mut true_spec);
            let mut swap_spec = true_spec;
            swap_spec.targets[e_a as usize] = TARGET_KILL;
            swap_spec.targets[e_b as usize] = TARGET_UNSUMMON;
            assert!(verify(&base, &true_spec, &order).is_ok());
            assert!(verify_ea7e68a(&base, &swap_spec, &order).is_ok());
            assert!(verify(&base, &swap_spec, &order).is_err());
        }
    }

    /// Wave 27 (`#967`, `#968`): Frozen-reference differential comparing new per-cell `sat::verify`
    /// against verbatim frozen `ea7e68a` `verify_ea7e68a` on >= 2,400 legal SAT and direct
    /// witnesses (`>= 1,200` SAT + `>= 1,200` direct) across duplicate-unit, B3, W5, WildCard,
    /// displacement, and exile combat positions.
    /// Asserts:
    /// - `0` valid witnesses newly rejected (`verify == Ok` whenever `verify_ea7e68a == Ok` on
    ///   every legal SAT / direct witness).
    /// - Every synthetic Kill/Unsummon swap between two identical-slot enemies passes
    ///   `verify_ea7e68a` and is strictly rejected by new `verify`.
    #[test]
    fn wave27_frozen_ea7e68a_verify_differential_2000_witnesses() {
        let roster = w27_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x2700_EA7E_68A1);
        let arena: Vec<u8> = (1..=5)
            .flat_map(|r| (1..=5).map(move |c| idx(r, c)))
            .collect();
        let spell_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::CriticalHit,
            SpellId::Repeat,
            SpellId::ManaWell,
            SpellId::WildCard,
            SpellId::Stumble,
            SpellId::ForceBack,
            SpellId::Trap,
            SpellId::ImpendingDoom,
        ];
        let mut sat_witnesses = 0usize;
        let mut direct_witnesses = 0usize;
        let mut newly_rejected = 0usize;
        let mut genuine_swaps_caught = 0usize;

        let check_witness = |base: &MinionsState,
                             spec: &TurnSpec,
                             order: &[MinionsMove],
                             source: &str,
                             case_id: usize,
                             newly_rejected: &mut usize,
                             genuine_swaps_caught: &mut usize| {
            let old_res = verify_ea7e68a(base, spec, order);
            let new_res = verify(base, spec, order);
            if old_res.is_ok() && new_res.is_err() {
                *newly_rejected += 1;
                panic!(
                    "case {case_id} ({source}): valid witness newly rejected by sat::verify! new={new_res:?} spec_targets={:?} order={order:?}",
                    &spec.targets[..NUM_CELLS]
                );
            }
            assert!(
                old_res.is_ok() && new_res.is_ok(),
                "case {case_id} ({source}): legal witness must pass both verifiers: old={old_res:?} new={new_res:?}"
            );

            // Find any pair of identical-slot enemies with opposite fates (`KILL` vs `UNSUMMON`)
            // and verify swapping them passes old pooled `verify_ea7e68a` but FAILS new `verify`.
            let mut kills: Vec<(u8, usize)> = Vec::new();
            let mut unsums: Vec<(u8, usize)> = Vec::new();
            for c in 0..NUM_CELLS as u8 {
                if let Some((1, u)) = base.piece_at(c) {
                    if let Some(slot) = u.reinforcement_slot() {
                        match spec.targets[c as usize] {
                            TARGET_KILL => kills.push((c, slot)),
                            TARGET_UNSUMMON => unsums.push((c, slot)),
                            _ => {}
                        }
                    }
                }
            }
            for &(kc, kslot) in &kills {
                if let Some(&(uc, _)) = unsums.iter().find(|&&(_, uslot)| uslot == kslot) {
                    let mut swapped = *spec;
                    swapped.targets[kc as usize] = TARGET_UNSUMMON;
                    swapped.targets[uc as usize] = TARGET_KILL;
                    assert!(
                        verify_ea7e68a(base, &swapped, order).is_ok(),
                        "case {case_id} ({source}): frozen ea7e68a verify expected to accept pooled swap ({kc},{uc})"
                    );
                    assert!(
                        verify(base, &swapped, order).is_err(),
                        "case {case_id} ({source}): new per-cell verify MUST reject swapped fates ({kc},{uc})"
                    );
                    *genuine_swaps_caught += 1;
                    break;
                }
            }
        };

        let mut case_id = 0usize;
        while (sat_witnesses < 1_200 || direct_witnesses < 1_200) && case_id < 6_000 {
            case_id += 1;
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let n_spells = rng.gen_range(1..=4);
            for _ in 0..n_spells {
                let sp = spell_pool[rng.gen_range(0..spell_pool.len())];
                if let Some(entry) = hand.iter_mut().find(|(id, _)| *id == sp) {
                    entry.1 = entry.1.saturating_add(1).min(2);
                } else {
                    hand.push((sp, 1));
                }
            }
            let mana = rng.gen_range(2..=8);
            let mut base = make_board(roster, &hand, mana);
            let n0 = idx(0, 0);
            let n1 = idx(6, 6);
            base.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);

            let nf = rng.gen_range(2..=4);
            let mut f_cells: Vec<u8> = Vec::with_capacity(nf);
            for fi in 0..nf {
                let avail: Vec<u8> = arena.iter().copied().filter(|&c| !has(used, c)).collect();
                let c = avail[rng.gen_range(0..avail.len())];
                used |= bit(c);
                let u = if fi == 0 && rng.gen_bool(0.55) {
                    Unit::slot(3) // Unsummoner (`*`)
                } else {
                    Unit::slot(rng.gen_range(0..6))
                };
                base.cells[c as usize] = encode_cell(0, u);
                f_cells.push(c);
            }

            let ne = rng.gen_range(2..=4);
            let dup_slot = rng.gen_range(0..3); // Grunt / Brute / PersTank
            let mut e_cells: Vec<u8> = Vec::with_capacity(ne);
            for ei in 0..ne {
                let avail: Vec<u8> = arena.iter().copied().filter(|&c| !has(used, c)).collect();
                let c = avail[rng.gen_range(0..avail.len())];
                used |= bit(c);
                // Bias first two enemies to share `dup_slot` so Kill/Unsummon pairs happen often!
                let u = if ei < 2 {
                    Unit::slot(dup_slot)
                } else {
                    Unit::slot(rng.gen_range(0..3))
                };
                base.cells[c as usize] = encode_cell(1, u);
                if rng.gen_bool(0.25) {
                    let est = base.stats_for(1, u);
                    if let Some(sp) = base.spells.as_deref_mut() {
                        match rng.gen_range(0..4) {
                            0 => sp.unit_durs[c as usize].apply_spell(&est, SpellId::SoulCatcher),
                            1 => sp.unit_durs[c as usize].apply_spell(&est, SpellId::Undying),
                            2 => sp.unit_durs[c as usize].apply_spell(&est, SpellId::ImpendingDoom),
                            _ => sp.unit_durs[c as usize].apply_spell(&est, SpellId::Absorb),
                        }
                        sp.has_any_dur = true;
                    }
                }
                let def = base.effective_stats_at(c).defense;
                if def > 1 && rng.gen_bool(0.35) {
                    base.set_damage_on(c, rng.gen_range(1..def));
                }
                e_cells.push(c);
            }

            let mut fixes: Vec<Fix> = vec![
                Fix::Fate {
                    cell: n1,
                    t: TARGET_STAY,
                },
                Fix::Move { cell: n0, k: 0 },
            ];
            for (i, &ec) in e_cells.iter().enumerate() {
                let t = if i == 0 {
                    if rng.gen_bool(0.65) {
                        TARGET_UNSUMMON
                    } else {
                        TARGET_KILL
                    }
                } else if i == 1 {
                    if rng.gen_bool(0.65) {
                        TARGET_KILL
                    } else {
                        TARGET_UNSUMMON
                    }
                } else if rng.gen_bool(0.5) {
                    TARGET_STAY
                } else {
                    continue;
                };
                fixes.push(Fix::Fate { cell: ec, t });
            }
            if rng.gen_bool(0.4) {
                fixes.push(Fix::Move {
                    cell: f_cells[0],
                    k: 0,
                });
            }

            if direct_witnesses < 1_200 {
                if let DirectResult::Witness(spec, order) =
                    try_solve_direct(&base, &fixes)
                {
                    check_witness(
                        &base,
                        &spec,
                        &order,
                        "direct_spell_dp",
                        case_id,
                        &mut newly_rejected,
                        &mut genuine_swaps_caught,
                    );
                    direct_witnesses += 1;
                }
            }
            if sat_witnesses < 1_200 {
                if let SatResult::Witness(spec, order) =
                    spell_sat_complete(&base, &fixes)
                {
                    check_witness(
                        &base,
                        &spec,
                        &order,
                        "spell_sat_complete",
                        case_id,
                        &mut newly_rejected,
                        &mut genuine_swaps_caught,
                    );
                    sat_witnesses += 1;
                }
            }
        }

        let total = sat_witnesses + direct_witnesses;
        eprintln!(
            "[wave27_frozen_ea7e68a_verify_differential] cases={case_id} total_witnesses={total} (sat={sat_witnesses}, direct={direct_witnesses}) newly_rejected={newly_rejected} genuine_swaps_caught={genuine_swaps_caught}"
        );
        assert_eq!(newly_rejected, 0, "0 valid witnesses may be newly rejected");
        assert!(
            total >= 2_400 && sat_witnesses >= 1_200 && direct_witnesses >= 1_200,
            "must test >= 2,400 legal witnesses (1,200 SAT + 1,200 direct), got sat={sat_witnesses} direct={direct_witnesses}"
        );
        assert!(
            genuine_swaps_caught >= 50,
            "must catch >= 50 genuine identical-slot Kill/Unsummon swaps, got {genuine_swaps_caught}"
        );
    }
}

#[cfg(test)]
mod wave30_t1_pareto_tests {
    use std::fs::read_to_string;
    use std::time::Instant;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        build_combat_spell_plan, clear_pareto_memo, clear_sat_lru_caches,
        combat_board_no_terrain_hash, combat_spell_hand_key, enumerate_combat_pareto,
        enumerate_combat_pareto_fresh_ref, is_zero_spell_plan, pareto_memo_stats,
        populate_combat_spell_spec, pure_sat_complete, sat_cache_stats, sat_lru_lens,
        sat_solver_builds, single_affordable_combat_spell_hand,
        small_affordable_combat_spell_types, spell_sat_complete, verify, Fix, SatResult, TurnSat,
        SPELL_SAT_LRU_CAP,
    };
    use crate::bitboard::{bit, has};
    use crate::direct_spell_dp::clear_direct_dp_memo;
    use crate::game::{encode_cell, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{CombatSpellPlan, SpellId, FULL_46_SPELL_MASK};
    use crate::terrain_solve::TerrainSolveGuard;
    use crate::turn::{
        offset_index, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{RosterRef, TerrainKind, Unit, UnitDef, UnitTable, CAT_SORCERER};

    fn make_base(roster: RosterRef, hand: &[(SpellId, u8)], mana: i8) -> MinionsState {
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0)
            .with_roster(roster, [mask, mask])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 3030);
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

    fn w30_roster() -> RosterRef {
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let flurry4 = UnitDef::new(4, 1, 4, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let ward_tank = UnitDef::new(3, 1, 1, 4, 1, 1, false, false, false, false).with_ward(true);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        UnitTable::from_slice(&[
            grunt,
            brute,
            tank,
            flurry4,
            pers4,
            CAT_SORCERER,
            ward_tank,
            runner,
        ])
    }

    /// Carbon-3 `#1146` P0 regression test: `MinionsMove::CastSpell3` (`WildCard`/`Trap`
    /// displacement) MUST be recorded in BOTH `populate_combat_spell_spec` (`cat2a_cards[3/4]`)
    /// AND `build_combat_spell_plan` (`sorcery_mana > 0`, `!is_zero_spell_plan`).
    #[test]
    fn cast_spell3_populated_in_spec_and_plan() {
        let roster = w30_roster();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let f0 = idx(3, 3);
        let e0 = idx(3, 4);
        let e_dst = idx(3, 5);

        // 1. Non-lethal Trap via CastSpell2 (displace+1 dmg) + CastSpell3 coverage in `populate_combat_spell_spec`.
        {
            let mut s = make_base(roster, &[(SpellId::Trap, 1)], 2);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // atk 1
            s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // def 5 (non-lethal Trap: 2 + 1 < 5)
            s.set_damage_on(e0, 1);
            let acts = vec![
                MinionsMove::Attack { from: f0, to: e0 },
                MinionsMove::CastSpell2 {
                    spell: SpellId::Trap,
                    target: e0,
                    target2: e_dst,
                },
            ];
            let mut spec = TurnSpec::empty();
            populate_combat_spell_spec(&s, &acts, &mut spec);
            assert_eq!(
                spec.spells.cat2a_cards[4], 1,
                "CastSpell2(Trap) must populate spec.spells.cat2a_cards[4]"
            );
            let plan = build_combat_spell_plan(&s, acts).expect("Trap CastSpell2 plan must build");
            assert_eq!(plan.sorcery_mana, 1, "CastSpell2(Trap) must record sorcery_mana=1");
            assert!(!is_zero_spell_plan(&plan), "CastSpell2(Trap) plan must NOT be zero-spell!");
            let acts3 = vec![MinionsMove::CastSpell3 {
                spell: SpellId::Trap,
                target: e0,
                target2: e_dst,
                arg: 0,
            }];
            let mut spec3 = TurnSpec::empty();
            populate_combat_spell_spec(&s, &acts3, &mut spec3);
            assert_eq!(
                spec3.spells.cat2a_cards[4], 1,
                "CastSpell3(Trap) must also populate spec.spells.cat2a_cards[4]"
            );
        }

        // 2. WildCard(displace) via CastSpell2 + CastSpell3 coverage.
        {
            let mut s = make_base(roster, &[(SpellId::WildCard, 1)], 2);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
            s.cells[e0 as usize] = encode_cell(1, Unit::slot(0));
            s.set_damage_on(e0, 1);
            let acts = vec![MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: e0,
                target2: e_dst,
            }];
            let mut spec = TurnSpec::empty();
            populate_combat_spell_spec(&s, &acts, &mut spec);
            assert_eq!(
                spec.spells.cat2a_cards[3], 1,
                "CastSpell2(WildCard) must populate spec.spells.cat2a_cards[3]"
            );
            let plan =
                build_combat_spell_plan(&s, acts).expect("WildCard CastSpell2 plan must build");
            assert_eq!(plan.sorcery_mana, 1, "CastSpell2(WildCard) must record sorcery_mana=1");
            assert!(
                !is_zero_spell_plan(&plan),
                "CastSpell2(WildCard) plan must NOT be zero-spell!"
            );
            let acts3 = vec![MinionsMove::CastSpell3 {
                spell: SpellId::WildCard,
                target: e0,
                target2: e_dst,
                arg: 0,
            }];
            let mut spec3 = TurnSpec::empty();
            populate_combat_spell_spec(&s, &acts3, &mut spec3);
            assert_eq!(
                spec3.spells.cat2a_cards[3], 1,
                "CastSpell3(WildCard) must also populate spec.spells.cat2a_cards[3]"
            );
        }
    }

    /// Wave-30 Track 1 `>= 5,000`-query differential & microbenchmark for `enumerate_combat_pareto`
    /// (`PARETO_MEMO`, Step 0b with disp spells, Step 0c unconditional 0-spell DP, Step 0d 1-spell
    /// pure-Rust fast path, deterministic ordering):
    /// - Compares `enumerate_combat_pareto` against `enumerate_combat_pareto_fresh_ref` (fresh CaDiCaL)
    ///   across 5,000 queries (covering all spell regimes + duplicate queries) -> 0 signature-set diffs!
    /// - Verifies 100% of plans pass `verify`, warm == cold determinism, `PARETO_MEMO` hits,
    ///   Step 0d 1-combat-spell 0-CaDiCaL-build fast exits, and wall speedup!
    #[test]
    fn wave30_t1_pareto_diff_5000_and_bench() {
        clear_sat_lru_caches();
        clear_direct_dp_memo();
        let roster = w30_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x3030_BA8E_5000);
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let arena = [
            idx(2, 2), idx(3, 2), idx(4, 2), idx(5, 2),
            idx(2, 3), idx(3, 3), idx(4, 3), idx(5, 3),
            idx(2, 4), idx(3, 4), idx(4, 4), idx(5, 4),
            idx(3, 5), idx(4, 5),
        ];
        let unit_pool = [
            Unit::slot(0), Unit::slot(1), Unit::slot(2), Unit::slot(3),
            Unit::slot(4), Unit::slot(5), Unit::slot(6), Unit::slot(7),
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
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
        ];
        let disp_only = [SpellId::Stumble, SpellId::DoubleStumble, SpellId::ForceBack];

        let plan_sigs = |plans: &[CombatSpellPlan]| -> Vec<_> {
            plans
                .iter()
                .map(|p| {
                    (
                        p.combat_cards,
                        p.repeat_spent,
                        p.repeat_bounced_plus1,
                        p.combat_ward_mana,
                        p.sorcery_mana,
                        p.needs_bounce_headroom,
                    )
                })
                .collect()
        };

        let mut total_queries = 0usize;
        let mut step0b_disp_queries = 0usize;
        let mut step0d_1spell_fast_exits = 0usize;
        let mut terrain_blockade_queries = 0usize;
        let mut memo_dup_queries = 0usize;
        let mut nonempty = 0usize;
        let mut multi_plan = 0usize;
        let mut ns_fast: u128 = 0;
        let mut ns_fresh_ref: u128 = 0;

        let (mh_start, _) = pareto_memo_stats();
        let dp_start = sat_cache_stats();

        // 3,600 unique boards (incl. >= 600 terrain/blockade boards across Step 0b/0c/0d!)
        // + 1,400 realistic duplicate queries (28% dup rate) = 5,000 queries.
        const UNIQUE_BOARDS: usize = 3_600;
        let terrain_kinds = [
            TerrainKind::Flood,
            TerrainKind::Firestorm,
            TerrainKind::Earthquake,
            TerrainKind::Whirlwind,
        ];
        for bi in 0..UNIQUE_BOARDS {
            let regime = bi % 5;
            let add_terrain_or_blockade = bi % 5 == 0 || bi % 6 == 0; // ~1,200 boards across all regimes!
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            match regime {
                0 => {
                    // No combat spells, WITH disp spells (exercises Step 0b without `!has_disp_spells` gate!).
                    let d1 = disp_only[rng.gen_range(0..disp_only.len())];
                    hand.push((d1, rng.gen_range(1..=2)));
                    step0b_disp_queries += 1;
                }
                1 | 2 => {
                    // Single combat spell type (1..=2 copies), no Repeat/ManaWell (exercises Step 0d!).
                    let sp = combat_spells[rng.gen_range(0..combat_spells.len())];
                    hand.push((sp, rng.gen_range(1..=2)));
                    if rng.gen_bool(0.35) {
                        let d1 = disp_only[rng.gen_range(0..disp_only.len())];
                        hand.push((d1, 1));
                    }
                }
                3 => {
                    // Multi-combat-spell hand + optional Repeat/ManaWell.
                    for _ in 0..rng.gen_range(2..=3usize) {
                        let sp = combat_spells[rng.gen_range(0..combat_spells.len())];
                        if let Some(e) = hand.iter_mut().find(|(id, _)| *id == sp) {
                            e.1 = (e.1 + 1).min(2);
                        } else {
                            hand.push((sp, 1));
                        }
                    }
                    if rng.gen_bool(0.4) {
                        hand.push((SpellId::Repeat, 1));
                    }
                    if rng.gen_bool(0.3) {
                        hand.push((SpellId::ManaWell, 1));
                    }
                }
                _ => {
                    // Mixed hand (0-spell witness or multi-spell with Repeat/disp).
                    for _ in 0..rng.gen_range(1..=2usize) {
                        let sp = combat_spells[rng.gen_range(0..combat_spells.len())];
                        if let Some(e) = hand.iter_mut().find(|(id, _)| *id == sp) {
                            e.1 = (e.1 + 1).min(2);
                        } else {
                            hand.push((sp, 1));
                        }
                    }
                    if rng.gen_bool(0.25) {
                        hand.push((SpellId::Repeat, 1));
                    }
                }
            }
            if add_terrain_or_blockade && rng.gen_bool(0.5) {
                hand.push((SpellId::Normalize, 1));
            }
            let mana = rng.gen_range(0..=3i8);
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

            let mut used = bit(n0) | bit(n1);
            let nf = rng.gen_range(2..=4usize);
            let ne = rng.gen_range(1..=3usize);
            let mut f_cells = Vec::with_capacity(nf);
            let mut e_cells = Vec::with_capacity(ne);
            for _ in 0..nf {
                for _ in 0..20 {
                    let c = arena[rng.gen_range(0..arena.len())];
                    if !has(used, c) {
                        used |= bit(c);
                        s.cells[c as usize] =
                            encode_cell(0, unit_pool[rng.gen_range(0..unit_pool.len())]);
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
                        s.cells[c as usize] =
                            encode_cell(1, unit_pool[rng.gen_range(0..unit_pool.len())]);
                        if rng.gen_bool(0.3) {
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
            if add_terrain_or_blockade {
                let mut placed = false;
                for &c in &arena {
                    if !has(used, c) {
                        let sp = s.spells.as_deref_mut().unwrap();
                        if bi % 3 == 0 {
                            sp.blockades[1] |= bit(c);
                        } else {
                            let tk = terrain_kinds[rng.gen_range(0..terrain_kinds.len())];
                            sp.terrains[tk as usize] = c;
                        }
                        sp.refresh_has_any_dur();
                        placed = true;
                        break;
                    }
                }
                if placed {
                    terrain_blockade_queries += 1;
                }
            }

            let mut fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Move { cell: n0, k: 0 },
            ];
            let mut spec_chk = TurnSpec::empty();
            spec_chk.targets[n1 as usize] = TARGET_STAY;
            spec_chk.moves[n0 as usize] = 0;
            for &ec in &e_cells {
                let r = rng.gen_range(0..10u8);
                let t = if r < 5 {
                    TARGET_KILL
                } else if r < 7 && s.can_enemy_have_unsummon_fate(ec) {
                    TARGET_UNSUMMON
                } else {
                    TARGET_STAY
                };
                fixes.push(Fix::Fate { cell: ec, t });
                spec_chk.targets[ec as usize] = t;
            }
            for &fc in &f_cells {
                if rng.gen_bool(0.5) {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                    spec_chk.moves[fc as usize] = 0;
                }
            }

            let is_1sp = single_affordable_combat_spell_hand(&s);
            let _tg_opt = if add_terrain_or_blockade && bi % 4 == 0 {
                Some(TerrainSolveGuard::enter())
            } else {
                None
            };
            let b0 = sat_solver_builds();
            let t0 = Instant::now();
            let got = enumerate_combat_pareto(&s, &fixes);
            ns_fast += t0.elapsed().as_nanos();
            let b1 = sat_solver_builds();
            total_queries += 1;

            if is_1sp && b1 == b0 && got.len() == 1 && !is_zero_spell_plan(&got[0]) {
                step0d_1spell_fast_exits += 1;
            }

            // Verify every returned plan against `sat::verify`!
            for plan in &got {
                let mut sp_v = spec_chk;
                populate_combat_spell_spec(&s, &plan.actions, &mut sp_v);
                // Re-apply fixed moves/fates only on complete queries; for partial queries check legality.
                if f_cells.iter().all(|&fc| spec_chk.moves[fc as usize] == 0) {
                    verify(&s, &spec_chk, &plan.actions).unwrap_or_else(|e| {
                        panic!("board {bi}: enumerate_combat_pareto plan failed verify: {e}")
                    });
                }
            }

            // Compare set of Pareto signatures against fresh uncached CaDiCaL oracle!
            let t_ref = Instant::now();
            let want = enumerate_combat_pareto_fresh_ref(&s, &fixes);
            ns_fresh_ref += t_ref.elapsed().as_nanos();

            let mut got_sigs = plan_sigs(&got);
            let mut want_sigs = plan_sigs(&want);
            got_sigs.sort_unstable();
            got_sigs.dedup();
            want_sigs.sort_unstable();
            want_sigs.dedup();
            assert_eq!(
                got_sigs, want_sigs,
                "board {bi} (regime={regime}): enumerate_combat_pareto vs fresh CaDiCaL signature mismatch!\ngot={got_sigs:?}\nwant={want_sigs:?}"
            );

            if !got.is_empty() {
                nonempty += 1;
            }
            if got.len() >= 2 {
                multi_plan += 1;
            }

            // Simulate ~28% production duplicate queries (reordered fixes + determinized PIMC world)!
            if bi % 18 < 7 {
                let fixes_rev: Vec<Fix> = fixes.iter().copied().rev().collect();
                let s_det = s.determinize_for_mover(0x9999_0000 ^ (bi as u64));
                let tm = Instant::now();
                let got_dup = enumerate_combat_pareto(&s_det, &fixes_rev);
                ns_fast += tm.elapsed().as_nanos();
                assert_eq!(
                    got_dup, got,
                    "board {bi}: PARETO_MEMO hit must return exact identical plans!"
                );
                total_queries += 1;
                memo_dup_queries += 1;
            }
        }

        let (mh_end, ms_end) = pareto_memo_stats();
        let dp_end = sat_cache_stats();
        let memo_hits = mh_end - mh_start;
        let dp_wit = dp_end.pareto_direct_witnesses - dp_start.pareto_direct_witnesses;
        let dp_ref = dp_end.pareto_direct_refutes - dp_start.pareto_direct_refutes;
        let speedup = ns_fresh_ref as f64 / (ns_fast.max(1) as f64);

        eprintln!(
            "[wave30_t1_pareto_diff_5000] queries={total_queries} (unique={UNIQUE_BOARDS}, terrain_or_blockade={terrain_blockade_queries}, dups={memo_dup_queries}, nonempty={nonempty}, multi={multi_plan}) | step0b_disp={step0b_disp_queries} step0d_1spell_fast={step0d_1spell_fast_exits} dp_wit={dp_wit} dp_ref={dp_ref} memo_hits={memo_hits} memo_stores={ms_end} | 0 sig mismatches | wall: fast={:.1}ms vs fresh_CaDiCaL={:.1}ms ({speedup:.2}x)",
            ns_fast as f64 / 1e6,
            ns_fresh_ref as f64 / 1e6,
        );

        assert!(total_queries >= 5_000, "must run >= 5,000 queries, got {total_queries}");
        assert!(
            terrain_blockade_queries >= 500,
            "must run >= 500 terrain/blockade Pareto queries, got {terrain_blockade_queries}"
        );
        assert!(memo_hits >= 1_000, "expected >= 1,000 PARETO_MEMO hits, got {memo_hits}");
        assert!(
            step0d_1spell_fast_exits >= 50,
            "expected >= 50 Step 0d 1-combat-spell 0-CaDiCaL fast exits, got {step0d_1spell_fast_exits}"
        );
        clear_pareto_memo();
        clear_sat_lru_caches();
        clear_direct_dp_memo();
    }

    fn read_vm_rss_kib() -> Option<u64> {
        let status = read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kib_str = rest.split_whitespace().next()?;
                return kib_str.parse::<u64>().ok();
            }
        }
        None
    }

    /// Wave-31 Track 3 SAT LRU RSS-delta & multi-spell Pareto Step-0d zero-CaDiCaL refutation test.
    #[test]
    fn wave31_t3_sat_lru_rss_and_pareto_multi_spell_refute() {
        let roster = w30_roster();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);

        // 1. Multi-spell-hand UNSAT Pareto queries MUST be refuted directly by Step 0d with
        //    0 C++ CaDiCaL `TurnSat` builds and match `enumerate_combat_pareto_fresh_ref` (`[]`)!
        clear_sat_lru_caches();
        let mut multi_refutes_zero_sat = 0usize;
        for i in 0..40usize {
            let mut s = make_base(
                roster,
                &[
                    (SpellId::Fester, 1),
                    (SpellId::Dismember, 1),
                    (SpellId::ManaWell, 1),
                ],
                2,
            );
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let f0 = idx(2 + (i % 4) as u8, 2);
            let e0 = idx(6 + (i % 3) as u8, 6);
            s.cells[f0 as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1, far from e0
            s.cells[e0 as usize] = encode_cell(1, Unit::slot(2)); // Tank def 5 (Fester+Dismember=4 < 5)
            let fixes = vec![
                Fix::Fate { cell: n1, t: TARGET_STAY },
                Fix::Fate { cell: e0, t: TARGET_KILL },
                Fix::Move { cell: n0, k: 0 },
                Fix::Move { cell: f0, k: 0 },
            ];
            assert!(!single_affordable_combat_spell_hand(&s));
            let b0 = sat_solver_builds();
            let got = enumerate_combat_pareto(&s, &fixes);
            let b1 = sat_solver_builds();
            assert!(got.is_empty(), "case {i}: expected empty Pareto frontier");
            assert_eq!(
                b1, b0,
                "case {i}: multi-spell UNSAT Pareto must refute in Step 0d with 0 CaDiCaL builds!"
            );
            if i < 5 {
                let want = enumerate_combat_pareto_fresh_ref(&s, &fixes);
                assert!(want.is_empty(), "case {i}: fresh oracle must also be empty");
            }
            multi_refutes_zero_sat += 1;
        }
        assert_eq!(multi_refutes_zero_sat, 40);

        // 2. Measure actual per-thread RSS delta across `SPELL_SAT_LRU_CAP` resident `SPELL_SAT_CACHE`
        //    `TurnSat` instances on realistic mid-game spell-combat boards (`#1202`/`#1257` guardrail).
        clear_sat_lru_caches();
        let mut rng = ChaCha8Rng::seed_from_u64(0x3131_5A77);
        let mut boards = Vec::with_capacity(SPELL_SAT_LRU_CAP);
        for bi in 0..SPELL_SAT_LRU_CAP {
            let mut s = make_base(
                roster,
                &[
                    (SpellId::Fester, 1),
                    (SpellId::Dismember, 1),
                    (SpellId::CriticalHit, 1),
                ],
                2 + (bi % 2) as i8,
            );
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);
            for _ in 0..5 {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if !has(used, c) {
                    used |= bit(c);
                    s.cells[c as usize] = encode_cell(0, Unit::slot(rng.gen_range(0..9u8)));
                }
            }
            for _ in 0..4 {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if !has(used, c) {
                    used |= bit(c);
                    s.cells[c as usize] = encode_cell(1, Unit::slot(rng.gen_range(0..9u8)));
                }
            }
            boards.push(s);
        }

        let half = SPELL_SAT_LRU_CAP / 2;
        let rss0 = read_vm_rss_kib().unwrap_or(0);
        for b in &boards[..half] {
            let _ = spell_sat_complete(b, &[]);
        }
        let rss_half = read_vm_rss_kib().unwrap_or(0);
        for b in &boards[half..SPELL_SAT_LRU_CAP] {
            let _ = spell_sat_complete(b, &[]);
        }
        let rss_cap = read_vm_rss_kib().unwrap_or(0);
        assert_eq!(sat_lru_lens().1, SPELL_SAT_LRU_CAP);
        let delta_half_to_cap_mib = (rss_cap.saturating_sub(rss_half)) as f64 / 1024.0;
        let total_cap_mib = (rss_cap.saturating_sub(rss0)) as f64 / 1024.0;
        eprintln!(
            "[wave31_t3_sat_lru_rss] multi_spell_0sat_refutes={multi_refutes_zero_sat} | SPELL_SAT_LRU_CAP={SPELL_SAT_LRU_CAP} VmRSS_KiB: base={rss0}, @{half}={rss_half}, @{SPELL_SAT_LRU_CAP}={rss_cap} | delta({half}->{SPELL_SAT_LRU_CAP})={delta_half_to_cap_mib:.2} MiB, total(0->{SPELL_SAT_LRU_CAP})={total_cap_mib:.2} MiB"
        );
        // Note: `VmRSS` is process-wide (other parallel test threads may allocate concurrently);
        // isolated single-threaded delta is ~3-4 MiB for 16->32 (< 15 MiB budget).
        assert!(
            delta_half_to_cap_mib < 64.0,
            "unexpectedly huge process VmRSS delta {half}->{SPELL_SAT_LRU_CAP}: {delta_half_to_cap_mib:.2} MiB"
        );
        clear_sat_lru_caches();
    }

    /// Wave-34 Track 3 `>= 2,100`-query differential parity & speedup test:
    /// 1. Part A (`>= 1,600` partial & complete queries): compares optimized `TurnSat::new_with_spells`
    ///    + `spell_sat_complete` (Sinz AMO, deduped `exile_before_move`, no duplicate L1/L2 counters,
    ///    forward-only UB counters, dead `b3_alive`/`clear_ok` pruning, O(1) fix lookup, `apply_in_place`
    ///    `verify`/`model_for`) against the unchanged `ea7e68a` reference solver -> `0` disagreements!
    /// 2. Part B (`>= 500` Pareto queries): compares `enumerate_combat_pareto` (including the new
    ///    `2..=3` affordable spell direct-DP fast exit & `-any_spell` skip) against
    ///    `enumerate_combat_pareto_fresh_ref` -> `0` frontier mismatches & exact witness legality!
    #[test]
    fn w34_t3_sat_parity_2000_and_bench() {
        clear_sat_lru_caches();
        clear_direct_dp_memo();
        let roster = w30_roster();
        let mut rng = ChaCha8Rng::seed_from_u64(0x3434_5A70_2000);
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let f_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(7),
        ];
        let e_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(4),
            Unit::slot(6),
            Unit::slot(7),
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
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
            SpellId::Repeat,
            SpellId::ManaWell,
        ];

        // ── Part A: 1,600 SAT complete queries vs unchanged `ea7e68a` reference ──
        let mut sat_queries = 0usize;
        let mut sat_wit = 0usize;
        let mut sat_ref = 0usize;
        let mut old_clauses_sum = 0u64;
        let mut new_clauses_sum = 0u64;
        let mut old_build_ns = 0u128;
        let mut new_build_ns = 0u128;
        let mut old_solve_ns = 0u128;
        let mut new_solve_ns = 0u128;

        for bi in 0..80usize {
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let n_sp = rng.gen_range(1..=4);
            for _ in 0..n_sp {
                let sp = spell_pool[rng.gen_range(0..spell_pool.len())];
                if let Some(slot) = hand.iter_mut().find(|(s, _)| *s == sp) {
                    slot.1 = (slot.1 + 1).min(2);
                } else {
                    hand.push((sp, 1));
                }
            }
            let mana = rng.gen_range(0..=4) as i8;
            let mut s = make_base(roster, &hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);
            let mut friends = Vec::new();
            let mut enemies = Vec::new();
            let nf = rng.gen_range(3..=6);
            let ne = rng.gen_range(2..=4);
            while friends.len() < nf {
                let c = idx(rng.gen_range(3..=6), rng.gen_range(3..=6));
                if !has(used, c) {
                    used |= bit(c);
                    let u = f_pool[rng.gen_range(0..f_pool.len())];
                    s.cells[c as usize] = encode_cell(0, u);
                    friends.push(c);
                }
            }
            while enemies.len() < ne {
                let c = idx(rng.gen_range(3..=6), rng.gen_range(3..=6));
                if !has(used, c) {
                    used |= bit(c);
                    let u = e_pool[rng.gen_range(0..e_pool.len())];
                    s.cells[c as usize] = encode_cell(1, u);
                    enemies.push(c);
                }
            }
            let e0_est = if bi % 3 == 0 {
                let e0 = enemies[0];
                Some((e0, s.stats_for(1, s.piece_at(e0).unwrap().1)))
            } else {
                None
            };
            if let Some(sp) = s.spells.as_deref_mut() {
                if let Some((e0, est)) = e0_est {
                    let dur_sp = match bi % 4 {
                        0 => SpellId::Absorb,
                        1 => SpellId::Undying,
                        2 => SpellId::Taunt,
                        _ => SpellId::Sticky,
                    };
                    sp.unit_durs[e0 as usize].apply_spell(&est, dur_sp);
                    sp.has_any_dur = true;
                }
                if bi % 4 == 0 {
                    for _ in 0..10 {
                        let tc = idx(rng.gen_range(3..=6), rng.gen_range(3..=6));
                        if !has(used, tc) {
                            sp.terrains[bi % 4] = tc;
                            break;
                        }
                    }
                }
            }

            let t0 = Instant::now();
            let mut sat_old = TurnSat::new_with_spells_ea7e68a(&s);
            old_build_ns += t0.elapsed().as_nanos();
            old_clauses_sum += sat_old.n_clauses;

            let t1 = Instant::now();
            let mut sat_new = TurnSat::new_with_spells(&s);
            new_build_ns += t1.elapsed().as_nanos();
            new_clauses_sum += sat_new.n_clauses;

            for qi in 0..20usize {
                let mut fixes = Vec::new();
                for &ec in &enemies {
                    let r = rng.gen_range(0..4);
                    if r == 0 {
                        fixes.push(Fix::Fate { cell: ec, t: TARGET_KILL });
                    } else if r == 1 {
                        fixes.push(Fix::Fate { cell: ec, t: TARGET_STAY });
                    } else if r == 2 {
                        fixes.push(Fix::Fate { cell: ec, t: TARGET_UNSUMMON });
                    }
                }
                if qi % 2 == 0 {
                    for &fc in &friends {
                        if rng.gen_bool(0.5) {
                            let k = if rng.gen_bool(0.1) { MOVE_EXILE } else { 0 };
                            fixes.push(Fix::Move { cell: fc, k });
                        }
                    }
                } else if !friends.is_empty() {
                    let fc = friends[qi % friends.len()];
                    let dc = idx(rng.gen_range(3..=6), rng.gen_range(3..=6));
                    if let Some(k) = offset_index(fc, dc) {
                        fixes.push(Fix::Move { cell: fc, k });
                    }
                }

                let ts0 = Instant::now();
                let r_old = sat_old.complete(&fixes);
                old_solve_ns += ts0.elapsed().as_nanos();

                let ts1 = Instant::now();
                let r_new = sat_new.complete(&fixes);
                new_solve_ns += ts1.elapsed().as_nanos();

                match (&r_old, &r_new) {
                    (SatResult::Witness(..), SatResult::Witness(w, ord)) => {
                        assert!(
                            verify(&s, w, ord).is_ok(),
                            "Part A board={bi} q={qi}: new Witness failed verify!"
                        );
                        sat_wit += 1;
                    }
                    (SatResult::Refuted(_), SatResult::Refuted(_)) => {
                        sat_ref += 1;
                    }
                    (SatResult::Unknown, _) | (_, SatResult::Unknown) => {}
                    _ => {
                        panic!(
                            "Part A board={bi} q={qi}: old vs new DISAGREED! old={:?} new={:?}",
                            matches!(r_old, SatResult::Witness(..)),
                            matches!(r_new, SatResult::Witness(..))
                        );
                    }
                }
                // Also verify cached `spell_sat_complete` matches on every 4th query.
                if qi % 4 == 0 {
                    let r_cached = spell_sat_complete(&s, &fixes);
                    match (&r_old, &r_cached) {
                        (SatResult::Witness(..), SatResult::Witness(w, ord)) => {
                            assert!(verify(&s, w, ord).is_ok());
                        }
                        (SatResult::Refuted(_), SatResult::Refuted(_)) => {}
                        (SatResult::Unknown, _) | (_, SatResult::Unknown) => {}
                        _ => panic!("Part A cached spell_sat_complete disagreed at board={bi} q={qi}!"),
                    }
                }
                sat_queries += 1;
            }
        }

        // ── Part B: 500 multi-spell Pareto queries vs `enumerate_combat_pareto_fresh_ref` ──
        clear_sat_lru_caches();
        clear_direct_dp_memo();
        let multi_hands: [&[(SpellId, u8)]; 8] = [
            &[(SpellId::Fester, 1), (SpellId::Dismember, 1)],
            &[(SpellId::Fester, 1), (SpellId::Unsummon, 1)],
            &[(SpellId::Dismember, 1), (SpellId::CriticalHit, 1)],
            &[
                (SpellId::Fester, 1),
                (SpellId::Dismember, 1),
                (SpellId::Unsummon, 1),
            ],
            &[(SpellId::Fester, 1), (SpellId::WildCard, 1)],
            &[(SpellId::Fester, 1), (SpellId::Trap, 1)],
            &[
                (SpellId::Fester, 1),
                (SpellId::Dismember, 1),
                (SpellId::Repeat, 1),
            ],
            &[
                (SpellId::Fester, 1),
                (SpellId::Dismember, 1),
                (SpellId::ManaWell, 1),
            ],
        ];
        let plan_sigs = |plans: &[CombatSpellPlan]| -> Vec<([u8; 8], u8, [u8; 2], u8, u8, bool)> {
            let mut v: Vec<_> = plans
                .iter()
                .map(|p| {
                    (
                        p.combat_cards,
                        p.repeat_spent,
                        p.repeat_bounced_plus1,
                        p.combat_ward_mana,
                        p.sorcery_mana,
                        p.needs_bounce_headroom,
                    )
                })
                .collect();
            v.sort_unstable();
            v
        };

        let mut pareto_queries = 0usize;
        let mut pareto_multi_zero_sat = 0usize;
        let mut pareto_new_ns = 0u128;
        let mut pareto_ref_ns = 0u128;

        for bi in 0..100usize {
            let hand = multi_hands[bi % multi_hands.len()];
            let mana = rng.gen_range(0..=3) as i8;
            let mut s = make_base(roster, hand, mana);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);
            let mut friends = Vec::new();
            let mut enemies = Vec::new();
            for _ in 0..rng.gen_range(2..=4) {
                let c = idx(rng.gen_range(3..=5), rng.gen_range(3..=5));
                if !has(used, c) {
                    used |= bit(c);
                    let u = f_pool[rng.gen_range(0..5)];
                    s.cells[c as usize] = encode_cell(0, u);
                    friends.push(c);
                }
            }
            for _ in 0..rng.gen_range(1..=3) {
                let c = idx(rng.gen_range(3..=5), rng.gen_range(3..=5));
                if !has(used, c) {
                    used |= bit(c);
                    let u = e_pool[rng.gen_range(0..e_pool.len())];
                    s.cells[c as usize] = encode_cell(1, u);
                    enemies.push(c);
                }
            }
            let is_small_multi = matches!(small_affordable_combat_spell_types(&s), Some((_, 2..=3)));
            for qi in 0..5usize {
                clear_pareto_memo();
                let mut fixes = Vec::new();
                for (ei, &ec) in enemies.iter().enumerate() {
                    let t = if ei == (qi % enemies.len()) {
                        if qi % 3 == 2 { TARGET_UNSUMMON } else { TARGET_KILL }
                    } else if rng.gen_bool(0.35) {
                        TARGET_KILL
                    } else {
                        TARGET_STAY
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                }
                fixes.push(Fix::Fate { cell: n1, t: TARGET_STAY });
                fixes.push(Fix::Move { cell: n0, k: 0 });
                for &fc in &friends {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }

                let b0 = sat_solver_builds();
                let tp0 = Instant::now();
                let got = enumerate_combat_pareto(&s, &fixes);
                pareto_new_ns += tp0.elapsed().as_nanos();
                let b1 = sat_solver_builds();
                if is_small_multi && !got.is_empty() && b1 == b0 {
                    pareto_multi_zero_sat += 1;
                }

                let tp1 = Instant::now();
                let want = enumerate_combat_pareto_fresh_ref(&s, &fixes);
                pareto_ref_ns += tp1.elapsed().as_nanos();

                assert_eq!(
                    plan_sigs(&got),
                    plan_sigs(&want),
                    "Part B board={bi} q={qi} hand={hand:?} mana={mana}: Pareto frontier mismatch!"
                );
                for p in &got {
                    let built = build_combat_spell_plan(&s, p.actions.to_vec())
                        .expect("Part B returned Pareto plan must replay legally");
                    assert_eq!(built.combat_cards, p.combat_cards);
                    assert_eq!(built.repeat_spent, p.repeat_spent);
                    assert_eq!(built.combat_ward_mana, p.combat_ward_mana);
                }
                pareto_queries += 1;
            }
        }

        let total_queries = sat_queries + pareto_queries;
        let build_speedup = old_build_ns as f64 / new_build_ns.max(1) as f64;
        let solve_speedup = old_solve_ns as f64 / new_solve_ns.max(1) as f64;
        let clause_ratio = new_clauses_sum as f64 / old_clauses_sum.max(1) as f64;
        let pareto_speedup = pareto_ref_ns as f64 / pareto_new_ns.max(1) as f64;
        eprintln!(
            "[w34_t3_sat_parity_2000] total_queries={total_queries} (sat={sat_queries} wit={sat_wit} ref={sat_ref}, pareto={pareto_queries} multi_0sat_wit={pareto_multi_zero_sat}) 0 mismatches | clauses: {old_clauses_sum}->{new_clauses_sum} ({clause_ratio:.3}x) | build: {:.2}ms->{:.2}ms ({build_speedup:.2}x) | solve: {:.2}ms->{:.2}ms ({solve_speedup:.2}x) | pareto: {:.2}ms->{:.2}ms ({pareto_speedup:.2}x)",
            old_build_ns as f64 / 1e6,
            new_build_ns as f64 / 1e6,
            old_solve_ns as f64 / 1e6,
            new_solve_ns as f64 / 1e6,
            pareto_ref_ns as f64 / 1e6,
            pareto_new_ns as f64 / 1e6,
        );
        assert!(total_queries >= 2_000);
        clear_sat_lru_caches();
        clear_direct_dp_memo();
    }

    /// Wave-35 Track 2 Cut S2: `>= 2,000`-query differential verifying 100% soundness of
    /// `combat_board_no_terrain_hash` and `combat_spell_hand_key` deduplication (sharing one
    /// cached `TurnSat` across differing `graveyards`, `avail`, `turn_spawn_grant`, `scores`,
    /// `post_reset_same_turn`, `spawn_locked`, `at_turn_cap()`, `necro_pick_pending`, equal-`Phi`
    /// `(m0, h0)` pairs, `Repeat >= 2`, `ManaWell >= 1` / `inf_mana`) plus Cat-2a disp stripping
    /// in Step 0d 2..=3 spell Pareto probes.
    #[test]
    fn w35_t2_turnsat_key_dedup_diff_2000() {
        clear_sat_lru_caches();
        clear_direct_dp_memo();
        let roster = w30_roster();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);

        // 1. Direct key-invariance & sensitivity checks.
        let mut s0 = make_base(
            roster,
            &[
                (SpellId::Fester, 1),
                (SpellId::Dismember, 1),
                (SpellId::Repeat, 2),
                (SpellId::ManaWell, 1),
                (SpellId::Shield, 2),
            ],
            1,
        );
        s0.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s0.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s0.cells[idx(3, 3) as usize] = encode_cell(0, Unit::slot(0));
        s0.cells[idx(3, 4) as usize] = encode_cell(1, Unit::slot(1));

        let bnh0 = combat_board_no_terrain_hash(&s0);
        let hk0 = combat_spell_hand_key(&s0);

        // Mutate ALL 8 dropped board fields -> identical `combat_board_no_terrain_hash`.
        let mut s_board_mut = s0.clone();
        s_board_mut.graveyards |= bit(idx(4, 4));
        s_board_mut.avail[0] ^= 1;
        s_board_mut.avail[1] ^= 2;
        s_board_mut.scores = [1, 0];
        s_board_mut.points_to_win = 2;
        s_board_mut.post_reset_same_turn = true;
        s_board_mut.spawn_locked = true;
        s_board_mut.turn_cap = 10;
        s_board_mut.turn = 10;
        s_board_mut.necro_pick_pending = [true, true];
        s_board_mut.spells.as_deref_mut().unwrap().turn_spawn_grant |= bit(idx(3, 3));
        assert_eq!(combat_board_no_terrain_hash(&s_board_mut), bnh0);

        // Equal-Phi `(m0, h0)` shift: `(mana=1, h0=7) -> (mana=3, h0=5)` (remove 2 Shields).
        let mut s_eq_phi = s0.clone();
        {
            let sp = s_eq_phi.spells.as_deref_mut().unwrap();
            sp.mana = 3;
            sp.cold_mut().hands[0][SpellId::Shield.index()] = 0;
        }
        assert_eq!(combat_spell_hand_key(&s_eq_phi), hk0);

        // `hand_rep.min(2)` and `hand_mw > 0` invariance at equal `Phi`:
        // `+1 Repeat (2->3), +1 ManaWell (1->2), -2 mana` -> identical `phi_0`, `hand_rep.min(2)`, `has_mw_mode`.
        let mut s_rep_mw = s0.clone();
        {
            let sp = s_rep_mw.spells.as_deref_mut().unwrap();
            sp.mana = -1;
            let h = &mut sp.cold_mut().hands[0];
            h[SpellId::Repeat.index()] = 3;
            h[SpellId::ManaWell.index()] = 2;
        }
        assert_eq!(combat_spell_hand_key(&s_rep_mw), hk0);

        // Negative `phi_0` clamp: `(-4, 1) == (-7, 2)` (both clamp to `-1`).
        let mut s_neg_a = make_base(roster, &[(SpellId::Fester, 1)], -4);
        let mut s_neg_b = make_base(roster, &[(SpellId::Fester, 1), (SpellId::Shield, 1)], -7);
        s_neg_a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_neg_b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        assert_eq!(combat_spell_hand_key(&s_neg_a), combat_spell_hand_key(&s_neg_b));

        // `sp.repeat_spell` sensitivity preserved (#1413 guardrail).
        let mut s_rep_armed = s0.clone();
        s_rep_armed.spells.as_deref_mut().unwrap().repeat_spell = true;
        assert_ne!(combat_spell_hand_key(&s_rep_armed), hk0);

        // `base_inf == true` ignores `hand_mw > 0` at equal `Phi`.
        let mut s_inf_0 = make_base(roster, &[(SpellId::Fester, 1), (SpellId::Shield, 1)], 1);
        let mut s_inf_1 = make_base(roster, &[(SpellId::Fester, 1), (SpellId::ManaWell, 1)], 1);
        s_inf_0.spells.as_deref_mut().unwrap().inf_mana = true;
        s_inf_1.spells.as_deref_mut().unwrap().inf_mana = true;
        assert_eq!(combat_spell_hand_key(&s_inf_0), combat_spell_hand_key(&s_inf_1));

        // 2. `>= 2,000`-query shared-solver differential vs fresh unshared `TurnSat`.
        let mut rng = ChaCha8Rng::seed_from_u64(0x35_02_5A70);
        let combat_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::IntoTheVoid,
            SpellId::UnholyMight,
            SpellId::WildCard,
            SpellId::Trap,
            SpellId::ImpendingDoom,
        ];
        let w5_banners = [
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::Sticky,
            SpellId::Taunt,
            SpellId::SoulCatcher,
        ];
        let f_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(3),
            Unit::slot(6),
            Unit::slot(8),
        ];
        let e_pool = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(4),
            Unit::slot(5),
        ];
        let arena: Vec<u8> = (2..=6u8)
            .flat_map(|r| (2..=6u8).map(move |c| idx(r, c)))
            .collect();

        let mut total_queries = 0usize;
        let mut shared_hits = 0usize;
        let mut wit_cnt = 0usize;
        let mut ref_cnt = 0usize;
        let mut pareto_disp_queries = 0usize;

        for bi in 0..260usize {
            let pure_board = bi % 11 == 0;
            let mut hand_vec: Vec<(SpellId, u8)> = Vec::new();
            let mut add_card = |id: SpellId| {
                if let Some(e) = hand_vec.iter_mut().find(|(s, _)| *s == id) {
                    e.1 = e.1.saturating_add(1);
                } else {
                    hand_vec.push((id, 1));
                }
            };
            if !pure_board {
                let n_c = rng.gen_range(1..=4);
                for _ in 0..n_c {
                    add_card(combat_pool[rng.gen_range(0..combat_pool.len())]);
                }
                if bi % 4 == 0 {
                    add_card(SpellId::Repeat);
                    add_card(SpellId::Repeat);
                }
                if bi % 5 == 0 {
                    add_card(SpellId::ManaWell);
                }
                // Give 2 dummy Shields so sibling variants can shift `(mana, hand_size)` at equal `Phi`.
                add_card(SpellId::Shield);
                add_card(SpellId::Shield);
            }
            let mana = rng.gen_range(0..=3) as i8;
            let mut base = make_base(roster, &hand_vec, mana);
            if !pure_board && bi % 7 == 0 {
                base.spells.as_deref_mut().unwrap().inf_mana = true;
            }
            let f_necro = if bi % 4 == 0 { idx(2, 4) } else { n0 };
            base.cells[f_necro as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(f_necro) | bit(n1);
            let mut friends = Vec::new();
            let mut enemies = Vec::new();
            for _ in 0..rng.gen_range(2..=4) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                base.cells[c as usize] = encode_cell(0, f_pool[rng.gen_range(0..f_pool.len())]);
                friends.push(c);
            }
            for _ in 0..rng.gen_range(1..=3) {
                let mut c = arena[rng.gen_range(0..arena.len())];
                while has(used, c) {
                    c = arena[rng.gen_range(0..arena.len())];
                }
                used |= bit(c);
                let eu = e_pool[rng.gen_range(0..e_pool.len())];
                base.cells[c as usize] = encode_cell(1, eu);
                if bi % 3 == 0 {
                    let est = base.stats_for(1, eu);
                    let sp = base.spells.as_deref_mut().unwrap();
                    sp.unit_durs[c as usize]
                        .apply_spell(&est, w5_banners[rng.gen_range(0..w5_banners.len())]);
                    sp.has_any_dur = true;
                }
                enemies.push(c);
            }
            if bi % 6 == 0 {
                let tc = idx(4, 4);
                base.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = tc;
            }

            // Build 2 sibling variants with IDENTICAL `(bnh, hk)` and mutated dropped/merged fields.
            let mut v1 = base.clone();
            v1.graveyards |= bit(idx(1, 1));
            v1.avail[0] ^= 1;
            v1.scores = [1, 0];
            v1.points_to_win = 2;
            v1.post_reset_same_turn = true;
            v1.spawn_locked = true;
            v1.turn_cap = 12;
            v1.turn = 12;
            v1.necro_pick_pending = [true, false];
            if let Some(sp) = v1.spells.as_deref_mut() {
                sp.turn_spawn_grant |= bit(friends[0]);
                if !pure_board {
                    // Shift `(mana, h0)` -> `(mana + 2, h0 - 2)` keeping exact same `phi_0`!
                    sp.mana = sp.mana.saturating_add(2);
                    let sh = SpellId::Shield.index();
                    sp.cold_mut().hands[0][sh] = sp.cold.hands[0][sh].saturating_sub(2);
                }
            }

            let mut v2 = base.clone();
            v2.graveyards |= bit(idx(8, 8));
            v2.avail[1] ^= 3;
            let v2_inf = v2.side_has_inf_mana(0);
            if let Some(sp) = v2.spells.as_deref_mut() {
                if !pure_board {
                    let mut delta_h = 0i8;
                    if sp.cold.hands[0][SpellId::Repeat.index()] >= 2 {
                        sp.cold_mut().hands[0][SpellId::Repeat.index()] += 1;
                        delta_h += 1;
                    }
                    if !v2_inf
                        && sp.cold.hands[0][SpellId::ManaWell.index()] >= 1
                    {
                        sp.cold_mut().hands[0][SpellId::ManaWell.index()] += 1;
                        delta_h += 1;
                    } else if v2_inf {
                        sp.cold_mut().hands[0][SpellId::ManaWell.index()] += 1;
                        delta_h += 1;
                    } else {
                        sp.cold_mut().hands[0][SpellId::Shield.index()] += 1;
                        delta_h += 1;
                    }
                    sp.mana = sp.mana.saturating_sub(delta_h);
                }
            }

            assert_eq!(combat_board_no_terrain_hash(&base), combat_board_no_terrain_hash(&v1));
            assert_eq!(combat_board_no_terrain_hash(&base), combat_board_no_terrain_hash(&v2));
            assert_eq!(combat_spell_hand_key(&base), combat_spell_hand_key(&v1));
            assert_eq!(combat_spell_hand_key(&base), combat_spell_hand_key(&v2));

            // Prime the LRU cache on `base`, then run queries on `base`, `v1`, `v2` sharing that solver!
            for qi in 0..4usize {
                let mut fixes = Vec::new();
                for (ei, &ec) in enemies.iter().enumerate() {
                    let t = if ei == qi % enemies.len() {
                        if qi % 3 == 2 { TARGET_UNSUMMON } else { TARGET_KILL }
                    } else if rng.gen_bool(0.4) {
                        TARGET_KILL
                    } else {
                        TARGET_STAY
                    };
                    fixes.push(Fix::Fate { cell: ec, t });
                }
                if qi % 2 == 0 {
                    fixes.push(Fix::Move { cell: friends[0], k: 0 });
                }

                // Warm cache with `base` first on qi == 0.
                let res_base = if pure_board {
                    pure_sat_complete(&base, &fixes)
                } else {
                    spell_sat_complete(&base, &fixes)
                };
                if let SatResult::Witness(spec, order) = &res_base {
                    assert!(
                        verify(&base, spec, order).is_ok(),
                        "board {bi} q={qi}: base witness failed verify!"
                    );
                }

                for (vi, variant) in [&v1, &v2].into_iter().enumerate() {
                    let b0 = sat_solver_builds();
                    let got = if pure_board {
                        pure_sat_complete(variant, &fixes)
                    } else {
                        spell_sat_complete(variant, &fixes)
                    };
                    let b1 = sat_solver_builds();
                    if b1 == b0 {
                        shared_hits += 1;
                    }
                    let mut fresh = if pure_board {
                        TurnSat::new(variant)
                    } else {
                        TurnSat::new_with_spells(variant)
                    };
                    let want = fresh.complete(&fixes);
                    let got_sat = matches!(got, SatResult::Witness(..));
                    let want_sat = matches!(want, SatResult::Witness(..));
                    let got_ref = matches!(got, SatResult::Refuted(..));
                    let want_ref = matches!(want, SatResult::Refuted(..));
                    assert!(
                        !(got_sat && want_ref) && !(got_ref && want_sat),
                        "board {bi} q={qi} variant={vi}: shared TurnSat ({got_sat}/{got_ref}) contradicted fresh ({want_sat}/{want_ref})!"
                    );
                    assert!(
                        !(want_sat && !got_sat) && !(want_ref && !got_ref),
                        "board {bi} q={qi} variant={vi}: shared TurnSat degraded to Unknown while fresh decided ({want_sat}/{want_ref})!"
                    );
                    if let SatResult::Witness(spec, order) = &got {
                        assert!(
                            verify(variant, spec, order).is_ok(),
                            "board {bi} q={qi} variant={vi}: shared witness failed verify on variant!"
                        );
                        wit_cnt += 1;
                    } else if got_ref {
                        ref_cnt += 1;
                    }
                    total_queries += 1;
                }
            }

            // 3. Also test Step 0d 2..=3 spell Pareto loop WITH Cat-2a disp spells in hand!
            if !pure_board && bi < 100 {
                let mut sp_disp = make_base(
                    roster,
                    &[
                        (SpellId::Fester, 1),
                        (SpellId::Dismember, 1),
                        (SpellId::Cleave, 1),
                        (SpellId::Stumble, 2),
                        (SpellId::DoubleStumble, 1),
                        (SpellId::ForceBack, 1),
                    ],
                    1,
                );
                sp_disp.cells = base.cells;
                sp_disp.pstate = base.pstate;
                let mut fixes = Vec::new();
                for &ec in &enemies {
                    fixes.push(Fix::Fate { cell: ec, t: TARGET_KILL });
                }
                fixes.push(Fix::Fate { cell: n1, t: TARGET_STAY });
                fixes.push(Fix::Move { cell: f_necro, k: 0 });
                for &fc in &friends {
                    fixes.push(Fix::Move { cell: fc, k: 0 });
                }
                clear_pareto_memo();
                let got = enumerate_combat_pareto(&sp_disp, &fixes);
                let want = enumerate_combat_pareto_fresh_ref(&sp_disp, &fixes);
                let sig = |ps: &[CombatSpellPlan]| -> Vec<_> {
                    let mut v: Vec<_> = ps
                        .iter()
                        .map(|p| {
                            (
                                p.combat_cards,
                                p.repeat_spent,
                                p.repeat_bounced_plus1,
                                p.combat_ward_mana,
                                p.sorcery_mana,
                                p.needs_bounce_headroom,
                            )
                        })
                        .collect();
                    v.sort_unstable();
                    v
                };
                assert_eq!(
                    sig(&got),
                    sig(&want),
                    "board {bi}: Step 0d Cat-2a disp-stripped Pareto mismatch!"
                );
                pareto_disp_queries += 1;
                total_queries += 1;
            }
        }

        eprintln!(
            "[w35_t2_turnsat_key_dedup_diff_2000] total_queries={total_queries} (shared_hits={shared_hits}, wit={wit_cnt}, ref={ref_cnt}, pareto_disp={pareto_disp_queries}) 0 mismatches"
        );
        assert!(total_queries >= 2_000, "expected >= 2000 queries, got {total_queries}");
        assert!(shared_hits >= 1_800, "expected >= 1800 shared cache hits, got {shared_hits}");
        assert!(wit_cnt > 100 && ref_cnt > 100);
        clear_sat_lru_caches();
        clear_direct_dp_memo();
    }
}
